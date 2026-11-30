#!/usr/bin/env python3
"""6-second ego path targets.

ego_motion.npz stores the 3 s target `wp` [F,6,2] (0.5 s steps) and the per-frame pose `pose` [F,3] (x, y, yaw; 5 Hz).
This writes ego_motion_6s.npz next to it (the original file is not touched):
    wp12    [F,12,2]  future path at 0.5 .. 6.0 s in each frame's ego frame, rebuilt from the raw poses
                      (0.2 s grid, linear interpolation, no smoothing)
    valid12 [F]       1 when (a) the frame's 3 s target is valid, (b) all poses up to +6 s exist and are non-zero, and
                      (c) the rebuilt first 6 points agree with the stored `wp` within TOL (uneven keyframe timing otherwise)
The dataset appends wp12 (24 values) + valid12 to the ego vector when METEOR_EGO_EXT=1; the 3 s target stays the stored `wp`.

    python3 tools/meteor2/make_ego_6s.py --root out/bevlane --list train.lst --list val.lst [--workers 32]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

FDT, NP_, TOL = 0.2, 12, 0.15
OUT = "ego_motion_6s.npz"


def build(P, valid, wp):
    F = len(P)
    t = np.arange(F) * FDT
    ok = np.abs(P).sum(1) > 0
    out = np.zeros((F, NP_, 2), np.float32); v12 = np.zeros(F, np.float32)
    n_tol = 0
    for i in range(F):
        if valid[i] < 0.5 or not ok[i]:
            continue
        tq = t[i] + 0.5 * np.arange(1, NP_ + 1)
        if tq[-1] > t[-1] + 1e-6:
            continue
        j = int(round(tq[-1] / FDT))
        if not ok[i:j + 1].all():
            continue
        xq, yq = np.interp(tq, t, P[:, 0]), np.interp(tq, t, P[:, 1])
        c, s = np.cos(P[i, 2]), np.sin(P[i, 2])
        dx, dy = xq - P[i, 0], yq - P[i, 1]
        out[i, :, 0] = c * dx + s * dy
        out[i, :, 1] = -s * dx + c * dy
        if np.abs(out[i, :6] - wp[i]).max() > TOL:
            n_tol += 1
            continue
        v12[i] = 1.0
    return out, v12, n_tol


def one(a):
    root, s, force = a
    d = os.path.join(root, s); p = os.path.join(d, "ego_motion.npz"); o = os.path.join(d, OUT)
    if not os.path.exists(p):
        return s, -1, 0, 0, 0
    if os.path.exists(o) and not force:
        z = np.load(o); return s, len(z["valid12"]), -1, int(z["valid12"].sum()), 0
    z = np.load(p)
    if "pose" not in z.files:
        return s, -2, 0, 0, 0
    wp = z["wp"].reshape(len(z["v0"]), 6, 2).astype(np.float32)
    w12, v12, n_tol = build(z["pose"].astype(np.float64), z["valid"], wp)
    tmp = o + ".tmp.npz"
    np.savez_compressed(tmp, wp12=w12, valid12=v12)
    os.replace(tmp, o)
    return s, len(v12), int((z["valid"] > 0.5).sum()), int(v12.sum()), n_tol


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="out/bevlane")
    ap.add_argument("--list", action="append", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--force", type=int, default=0)
    a = ap.parse_args()
    sc = []
    for l in a.list:
        sc += [x.strip() for x in open(l) if x.strip() and not x.startswith("#")]
    sc = sorted(set(sc))
    nf = nv3 = nv6 = nt = miss = nopose = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (s, F, v3, v6, tol) in enumerate(ex.map(one, [(a.root, s, a.force) for s in sc], chunksize=16)):
            if F == -1: miss += 1; continue
            if F == -2: nopose += 1; continue
            nf += F; nv6 += v6; nt += tol
            if v3 >= 0: nv3 += v3
            if k % 2000 == 0: print(f"[{k}/{len(sc)}] {s[:40]} F={F} valid3={v3} valid6={v6} tol_rejects={tol}", flush=True)
    print(f"DONE scenes={len(sc)} missing_ego={miss} no_pose={nopose} frames={nf} valid3s={nv3} valid6s={nv6} "
          f"({100.0 * nv6 / max(nv3, 1):.1f}% of valid3s) tol_rejects={nt}", flush=True)
