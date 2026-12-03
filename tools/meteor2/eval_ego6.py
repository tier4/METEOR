#!/usr/bin/env python3
"""Open-loop ego path accuracy of a METEORite checkpoint at 3 s and 6 s.

Validation list: first 240 scenes x up to 24 frames, valid frames only, the candidate chosen by the model's own score.
  ade3 / fde3 : 6 points at 0.5 .. 3.0 s
  ade6 / far / fde6 : 12 points at 0.5 .. 6.0 s (frames with a valid 6 s target), the 3.5 .. 6.0 s part, the last point;
                      cv6 = the 3 s path extended at constant velocity, for reference
The 6 s numbers are also given per speed band and for turning frames.

Environment (the same switches as in training):
  METEOR_EGO_EXT=1        6 s targets in the ego vector (ego_motion_6s.npz, tools/meteor2/make_ego_6s.py)
  METEOR_ROUTE_PTS=1      route points for a --ego-kin-route checkpoint; METEOR_ROUTE_EVAL_OFF=1 feeds zeros (no route)
  METEOR_KIN_REPLACE=1    the 6 s head's path replaces the extension points of the ego output
  METEOR_KIN_STOP_GATE=v  stopped-ego switch of the 6 s head [m/s] (e.g. 0.3)
  METEOR_RMAP=1 [METEOR_RMAP_HIST_ONLY=1]  inputs of a route / map conditioned checkpoint
  METEOR_BEV_ROOT, METEOR_VAL_LIST, METEOR_HR_ROOT, METEOR_IMG_SCALE  data location

    python3 tools/meteor2/eval_ego6.py NAME=CKPT [NAME=CKPT ...]
"""
import os
import sys

import numpy as np
import torch

B = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, B)
from bevlane.closed_loop_eval import sel_wp                   # noqa: E402
from bevlane.dataset import BevLaneDataset, rmap_env          # noqa: E402
from bevlane.probe_net import load_full                       # noqa: E402

torch.multiprocessing.set_sharing_strategy("file_system")


def run(name, ckpt, ds):
    m = load_full(ckpt)
    net = getattr(m, "net", m)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=int(os.environ.get("METEOR_EVAL_WORKERS", "16")),
                                     collate_fn=lambda x: x, prefetch_factor=4)
    ade, fde, ego6 = [], [], []
    for b in dl:
        if b is None or float(b[4][16]) <= 0:
            continue
        e = b[4]
        m._acc = e[17][None].cuda()                                    # causal current acceleration
        if os.environ.get("METEOR_ROUTE_PTS", "0") == "1" and len(e) >= 84:
            net._route = None if os.environ.get("METEOR_ROUTE_EVAL_OFF") == "1" else e[71:84][None].cuda().float()
        if rmap_env("", "0") == "1":                                   # route / map conditioned checkpoint: last 2 items of the sample
            net._rm_hist, net._rm_ras = b[-2][None].cuda().float(), b[-1][None].cuda().float()
            if rmap_env("_HIST_ONLY") == "1":
                net._rm_ras = None
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            out = m(b[0][None].cuda(), b[1][None].cuda(), b[2][None].cuda(), e[12][None].cuda())
        o = out[7].float()[0].cpu().numpy()
        wp, _ = sel_wp(o)
        gt = e[:12].view(6, 2).numpy()
        d = np.linalg.norm(wp - gt, axis=1); ade.append(d.mean()); fde.append(d[-1])
        if len(e) >= 43 and float(e[42]) > 0:
            k = int(np.argmax(o[36:39])); g12 = e[18:42].view(12, 2).numpy()
            cv = np.concatenate([wp, wp[5] + np.arange(1, 7)[:, None] * (wp[5] - wp[4])])
            p12 = o[-72:].reshape(3, 12, 2)[k] if (getattr(net, "ego_kin_anchor", 0) and len(o) >= 42 + 72) else cv
            ego6.append([np.linalg.norm(p12 - g12, axis=1).mean(), np.linalg.norm(p12[6:] - g12[6:], axis=1).mean(), np.linalg.norm(p12[-1] - g12[-1]),
                         np.linalg.norm(cv - g12, axis=1).mean(), np.linalg.norm(g12[0]) / 0.5,
                         abs(np.degrees(np.arctan2(g12[-1, 1], max(g12[-1, 0], 1e-3)))) if np.linalg.norm(g12[-1]) > 4 else 0.0])
    print(f"EGO3 {name} ade3={np.mean(ade):.3f} fde3={np.mean(fde):.3f} n={len(ade)}", flush=True)
    if ego6:
        q = np.array(ego6)
        tb = lambda mk: (" ".join(f"{v:.3f}" for v in q[mk, :4].mean(0)) + f" n={int(mk.sum())}") if mk.any() else "-"
        print(f"EGO6 {name} [ade6 far(3.5-6s) fde6 cv6] all {tb(np.ones(len(q), bool))} | stopped(<0.5m/s) {tb(q[:, 4] < 0.5)} | "
              f"slow(<5) {tb((q[:, 4] >= 0.5) & (q[:, 4] < 5))} | mid(5-10) {tb((q[:, 4] >= 5) & (q[:, 4] < 10))} | fast(>=10) {tb(q[:, 4] >= 10)} | "
              f"turn>15deg {tb(q[:, 5] > 15)}", flush=True)
    del m
    torch.cuda.empty_cache()


def main():
    scenes = [l.strip() for l in open(os.environ.get("METEOR_VAL_LIST", "val.lst")) if l.strip()]
    hr = dict(hr_root=os.environ.get("METEOR_HR_ROOT") or None, img_scale=float(os.environ.get("METEOR_IMG_SCALE", "1")))
    ds = BevLaneDataset(os.environ.get("METEOR_BEV_ROOT", "out/bevlane"), scenes[:240], gt_key="gt_cons", with_ego=True,
                        n_cams=int(os.environ.get("METEOR_N_CAMS", "8") or 8), max_per_scene=24, trim_start=3, trim_end=10, **hr)
    print(f"ego frames {len(ds)}", flush=True)
    for a in sys.argv[1:]:
        name, ck = a.split("=", 1)
        run(name, ck, ds)


if __name__ == "__main__":
    main()
