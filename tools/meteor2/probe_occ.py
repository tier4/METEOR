#!/usr/bin/env python3
"""3D occupancy (OCC) accuracy of a METEORite checkpoint with the OCC head.

Validation list, N frames per scene, voxels with GT != 255: per-class IoU (argmax), mean over the classes present,
binary occupied IoU (argmax != free), and the same after the demo gating (occupied when 1 - p(free) > 0.55,
vegetation / building > 0.92).

    METEOR_BEV_ROOT=out/bevlane METEOR_VAL_LIST=val.lst [METEOR_HR_ROOT=... METEOR_IMG_SCALE=1.5] \
        python3 tools/meteor2/probe_occ.py NAME=CKPT [N_PER_SCENE=2]
"""
import os
import sys

import numpy as np
import torch

B = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, B)
from bevlane.dataset import BevLaneDataset     # noqa: E402
from bevlane.probe_net import load_full        # noqa: E402

NAMES = ["free", "obstacle", "vehicle", "2wheel", "pedestrian", "road", "sidewalk", "vegetation", "building", "pole/sign"]


def main():
    name, ck = sys.argv[1].split("=", 1); n_per = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    scenes = [l.strip() for l in open(os.environ.get("METEOR_VAL_LIST", os.path.join(B, "val.lst"))) if l.strip()]
    hr = dict(hr_root=os.environ.get("METEOR_HR_ROOT") or None, img_scale=float(os.environ.get("METEOR_IMG_SCALE", "1")))
    ds = BevLaneDataset(os.environ.get("METEOR_BEV_ROOT", os.path.join(B, "out/bevlane")), scenes, gt_key="gt_cons", with_occ=True,
                        max_per_scene=n_per, n_cams=8, trim_start=3, trim_end=10, **hr)
    m = load_full(ck, verbose=False); C = len(NAMES)
    inter = np.zeros(C); union = np.zeros(C); gtn = np.zeros(C); bi = bu = 0; done = 0
    gi = np.zeros(C); gu = np.zeros(C); gbi = gbu = 0
    for i in range(len(ds)):
        b = ds[i]
        if b is None:
            continue
        g = b[4].cuda()
        if (g != 255).sum() == 0:
            continue
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            m(b[0][None].cuda(), b[1][None].cuda(), b[2][None].cuda(), torch.zeros(1, device="cuda"))
        lo = m._o["occ"][0].float(); lo = lo.view(C, -1, *lo.shape[-2:])
        assert lo.shape[1:] == g.shape, (lo.shape, g.shape)
        p = lo.argmax(0); ok = g != 255
        for c in range(C):
            a_, b_ = (p == c) & ok, (g == c) & ok
            inter[c] += (a_ & b_).sum().item(); union[c] += (a_ | b_).sum().item(); gtn[c] += b_.sum().item()
        a_, b_ = (p != 0) & ok, (g != 0) & ok
        bi += (a_ & b_).sum().item(); bu += (a_ | b_).sum().item(); done += 1
        op = lo.softmax(0); conf = 1.0 - op[0]; cl = op[1:].argmax(0) + 1
        pg = torch.where(conf > torch.where((cl == 7) | (cl == 8), 0.92, 0.55), cl, torch.zeros_like(cl))
        for c in range(C):
            a_, b_ = (pg == c) & ok, (g == c) & ok
            gi[c] += (a_ & b_).sum().item(); gu[c] += (a_ | b_).sum().item()
        a_, b_ = (pg != 0) & ok, (g != 0) & ok
        gbi += (a_ & b_).sum().item(); gbu += (a_ | b_).sum().item()
    iou = inter / np.maximum(union, 1); pres = gtn > 0; nf = pres & (np.arange(C) > 0); giou = gi / np.maximum(gu, 1)
    print(f"OCC {name} frames={done} " + " ".join(f"{n}={v:.3f}" for n, v, k in zip(NAMES, iou, pres) if k)
          + f" | mIoU(present, with free)={iou[pres].mean():.3f} mIoU(no free)={iou[nf].mean():.3f} occupied={bi / max(bu, 1):.3f}"
          + f" | GATED mIoU(no free)={giou[nf].mean():.3f} occupied={gbi / max(gbu, 1):.3f} "
          + " ".join(f"{n}={v:.3f}" for n, v, k in zip(NAMES, giou, pres) if k), flush=True)


if __name__ == "__main__":
    main()
