"""Dataset over extracted bevlane samples (6 cams + ego-centric BEV GT)."""
import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CAMS = ["CAM_FRONT_WIDE", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
        "CAM_BACK_WIDE", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
        "CAM_FRONT_NARROW", "CAM_BACK_NARROW"]
# pose donor for a camera a recording does not carry
_CAM_FALLBACK = {"CAM_BACK_NARROW": "CAM_BACK_WIDE",
                 "CAM_FRONT_NARROW": "CAM_FRONT_WIDE",
                 "CAM_BACK_WIDE": "CAM_BACK_LEFT",
                 "CAM_FRONT_WIDE": "CAM_FRONT_NARROW"}


def _kd_teacher(root, s, fi, cache):
    """Box-heatmap distillation into the single-camera model: teacher logits of (scene, frame) from <root>/<scene>.npz (arrays `frames`, `hm`).
    Frames without a teacher give zeros and flag 0 (excluded from the loss). Each worker keeps the last 8 scenes."""
    z = cache.get(s)
    if z is None:
        p = os.path.join(root, f"{s}.npz")
        z = None
        if os.path.exists(p):
            try:
                d = np.load(p); z = (dict(zip(d["frames"].tolist(), range(len(d["frames"])))), d["hm"])
            except Exception:
                z = None
        z = z or ({}, None)
        if len(cache) >= 8:
            cache.pop(next(iter(cache)))
        cache[s] = z
    j = z[0].get(fi)
    if j is None:
        return [torch.zeros(2, 200, 128), torch.tensor(0.0)]
    return [torch.from_numpy(z[1][j].astype(np.float32)), torch.tensor(1.0)]


def causal_acc(z, fi, n=2):
    """Current acceleration for use as an INPUT, computed from past samples only.
    ego_motion.npz "acc" uses a central difference + symmetric smoothing (extract_ego.py; looks up to 0.6 s
    ahead), so it is used only as a supervision target. Here: n-frame backward difference of the causal v0
    (mean backward difference over the past 0.5 s): (v0[fi] - v0[fi-n]) / (n*dt).
    The frame interval dt is estimated per scene as the median of pose displacement / v0 over moving frames
    and cached in z["_dt"] (0.2 s if it cannot be estimated).
    Returns 0 when invalid (first n frames, missing v0). z is a dict (the dataset's _ego_cache) or equivalent."""
    v = z["v0"]
    if fi - n < 0 or fi >= len(v):
        return 0.0
    dt = z.get("_dt")
    if dt is None:
        dt = 0.2
        p = z.get("pose")
        if p is not None and len(p) == len(v):
            p = np.asarray(p, np.float64); vv = np.asarray(v[1:], np.float64)
            d = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])); ok = (vv > 3.0) & np.isfinite(d)
            if ok.sum() >= 5:
                dt = float(np.clip(np.median(d[ok] / vv[ok]), 0.05, 1.0))
        z["_dt"] = dt
    a = (float(v[fi]) - float(v[fi - n])) / (n * dt)
    return float(np.clip(a, -8.0, 8.0)) if np.isfinite(a) else 0.0



def rmap_env(suffix="", default=""):
    """METEOR_RMAP<suffix> (route / map conditioning switches)."""
    v = os.environ.get("METEOR_RMAP" + suffix)
    return v if v is not None else os.environ.get("METEOR_AE2E" + suffix, default)   # legacy env names


RMAP = rmap_env("", "0") == "1"
RMAP_RES, RMAP_H, RMAP_W = 0.8, 200, 125          # map / route raster (rows x +80..-80 m, cols y +50..-50 m; same orientation as the GT png)
# Environment switches of the route / map conditioned variant (all optional):
#   METEOR_RMAP_HIST=past64     : ego history of 64 past steps (6.4 s) @10 Hz x (speed / long. accel / yaw rate / curvature)
#                                 = 256 values, derived from the raw 10 Hz poses (poses10.txt). Row k holds the sample at
#                                 a-1-k (strictly past; the acceleration of row 0, which would need pose a+1, is zeroed).
#                                 Default: the 32-value history of the base recipe.
#   METEOR_RMAP_ROUTE_DENY=<f>  : scenes listed in <f> get no route (route + destination channels left empty; the map stays),
#                                 e.g. scenes whose route a stricter matcher rejects.
#   METEOR_RMAP_NOMAP=1         : empty HD-map channels 0-7 (route + destination stay): the "no HD map" variant.
#   METEOR_RMAP_NOROUTE=1       : empty route + destination channels (ablation).
#   METEOR_KITS_BOX=1           : read 3D box auto-labels of KITScenes scenes (tools/kitscenes/kits_box_gt.py) as box GT.
RMAP_HIST_PAST = rmap_env("_HIST") == "past64"
KITS_BOX = os.environ.get("METEOR_KITS_BOX", "") == "1"
RMAP_HIST_DIM = 256 if RMAP_HIST_PAST else 32
_RMAP_DENY = set(l.strip() for l in open(rmap_env("_ROUTE_DENY")) if l.strip()) if rmap_env("_ROUTE_DENY") else set()


def _rmap_hist_past64(root, s, f, c):
    """Ego history from the raw 10 Hz poses (poses10.txt): speed, longitudinal acceleration, yaw rate and curvature are
    differentiated over the whole scene; the 64 steps strictly before the current 10 Hz index (= 2 x our frame number) are
    stacked newest first. Out of range = 0. Normalisation as in the 32-value history (/10, /3, /0.5, /0.1)."""
    if "eg10" not in c:
        from scipy.spatial.transform import Rotation
        P = np.loadtxt(os.path.join(root, s, "poses10.txt"))
        t = P[:, 0]; vxy = np.gradient(P[:, 1:3], t, axis=0); sp = np.linalg.norm(vxy, axis=1)
        ac = np.gradient(sp, t); yaw = Rotation.from_quat(P[:, 4:8]).as_euler("ZYX")[:, 0]
        yr = np.gradient(np.unwrap(yaw), t); cu = yr / np.maximum(sp, 0.1)
        c["eg10"] = np.stack([sp / 10.0, np.clip(ac, -8, 8) / 3.0, np.clip(yr, -2, 2) / 0.5, np.clip(cu, -0.5, 0.5) / 0.1], 1).astype(np.float32)
    e = c["eg10"]; a = 2 * int(f["frame"])
    a0 = a - 1                                    # row k = e[a-1-k]: central differences at a-1 use poses up to a only
    h = np.zeros((64, 4), np.float32)
    for k in range(64):
        if 0 <= a0 - k < len(e):
            h[k] = e[a0 - k]
    h[0, 1] = 0.0                                 # d(speed)/dt at a-1 would use speed at a, i.e. pose a+1
    return h.reshape(-1)


def rmap_inputs(root, s, f, cache):
    """Optional route / map conditioning inputs, so HD-map scenes (e.g. KITScenes) can be trained / evaluated with
    an HD map, a navigation route and the ego-motion history.
      hist [32] : past 4 s of ego motion, 8 rows at 0.5 s x (speed/10, long. accel/3, yaw rate/0.5, curvature/0.1).
                  Row 0 = [t-0.5, t]. Uses poses up to now only (causal). With METEOR_RMAP_HIST=past64 it is
                  [256] instead: 64 past steps at 10 Hz from the raw poses (see _rmap_hist_past64).
      ras [10,200,125] (0.8 m) : ch0-7 = HD map (classes 1..8 of the Lanelet2-derived GT png; 0 for scenes without
                  a map, e.g. Co-MLOps) / ch8 = route corridor, 3.5 m wide, cut 10 m behind the ego / ch9 = destination
                  (last pose of the scene, radius 2 m). Route source: METEOR_RMAP_ROUTE=lanelet -> lane-level corridor of
                  the Lanelet2 lanelets matched to the scene's driven trajectory (bevlane/route_corridor.py); default "trace"
                  -> the driven trajectory itself. Both are rebuilt from the recorded trajectory (a navigation oracle)."""
    c = cache.get(s)
    if c is None:
        z = np.load(os.path.join(root, s, "ego_motion.npz")); pose = np.asarray(z["pose"], np.float64); v = np.asarray(z["v0"], np.float64)
        d = np.hypot(np.diff(pose[:, 0]), np.diff(pose[:, 1])); ok = (v[1:] > 3.0) & np.isfinite(d)
        dt = float(np.clip(np.median(d[ok] / v[1:][ok]), 0.05, 1.0)) if ok.sum() >= 5 else 0.2
        try:
            man = json.load(open(os.path.join(root, s, "manifest.json"))); has_map = _hdmap_scene(s) and not man.get("no_map", False)
        except Exception:
            has_map = False
        c = cache[s] = {"pose": pose, "dt": dt, "map": has_map}
    pose, dt = c["pose"], c["dt"]; fi = int(f["frame"])
    hist = np.zeros((8, 4), np.float32)
    def at(t):                                         # pose at t s (<= 0), linearly interpolated; None if out of range
        x = fi + t / dt
        if x < 0 or fi >= len(pose):
            return None
        i0 = int(np.floor(x)); i1 = min(i0 + 1, len(pose) - 1); r = x - i0
        p = pose[i0] * (1 - r) + pose[i1] * r
        p[2] = pose[i0, 2] + r * np.arctan2(np.sin(pose[i1, 2] - pose[i0, 2]), np.cos(pose[i1, 2] - pose[i0, 2]))
        return p
    P = [at(-0.5 * k) for k in range(10)]
    vel = [None] * 9
    for k in range(9):
        if P[k] is not None and P[k + 1] is not None:
            vel[k] = (np.hypot(*(P[k][:2] - P[k + 1][:2])) / 0.5, np.arctan2(np.sin(P[k][2] - P[k + 1][2]), np.cos(P[k][2] - P[k + 1][2])) / 0.5)
    for k in range(8):
        if vel[k] is None:
            continue
        sp, yr = vel[k]; ac = (sp - vel[k + 1][0]) / 0.5 if vel[k + 1] is not None else 0.0
        hist[k] = (sp / 10.0, np.clip(ac, -8, 8) / 3.0, np.clip(yr, -2, 2) / 0.5, np.clip(yr / max(sp, 0.1), -0.5, 0.5) / 0.1)
    if "hfile" not in c:
        _hp = os.path.join(root, s, "ae2e_hist.npz")
        c["hfile"] = np.load(_hp)["hist"] if os.path.isfile(_hp) else None
    if c["hfile"] is not None:
        hist = c["hfile"][fi].astype(np.float32).copy()
    if rmap_env("_ZERO_HIST") == "1":
        hist[:] = 0
    elif float(rmap_env("_HIST_DROP", "0") or 0) > 0 and np.random.rand() < float(rmap_env("_HIST_DROP", "0")):
        hist[:] = 0
    ras = np.zeros((10, RMAP_H, RMAP_W), np.float32)
    if c["map"] and f.get("gt"):
        g = cv2.imread(os.path.join(root, s, f["gt"]), 0)
        if g is not None and g.shape == (800, 500):
            for k in range(8):
                ras[k] = (g == k + 1).reshape(RMAP_H, 4, RMAP_W, 4).max(axis=(1, 3))
    if rmap_env("_NOMAP") == "1":                # "no HD map" variant: empty HD-map channels 0-7 (route + destination stay)
        ras[:8] = 0
    elif float(rmap_env("_MAP_DROP", "0") or 0) > 0 and np.random.rand() < float(rmap_env("_MAP_DROP", "0")):
        ras[:8] = 0
    if rmap_env("_HIST_ONLY") == "1":
        ras[:] = 0
    elif s in _RMAP_DENY or rmap_env("_NOROUTE") == "1":
        pass                                                       # no route: route + destination channels stay empty (the map stays)
    elif fi < len(pose) and rmap_env("_ROUTE", "trace") == "lanelet":
        # lane-level Lanelet2 corridor (bevlane/route_corridor.py); scenes without a valid route leave ch8/ch9 empty
        if "route" not in c:
            from bevlane.route_corridor import scene_route
            c["route"] = scene_route(os.path.join(root, s)) if c["map"] else {"valid": False}   # no route for scenes without a map (e.g. Co-MLOps)
        rt = c["route"]
        if rt["valid"]:
            x0, y0, h0 = pose[fi]; cc, ss = np.cos(h0), np.sin(h0)
            def ego_px(xy):
                dx, dy = xy[:, 0] - x0, xy[:, 1] - y0
                return np.stack([(50.0 - (-ss * dx + cc * dy)) / RMAP_RES, (80.0 - (cc * dx + ss * dy)) / RMAP_RES], 1)
            m8 = np.zeros((RMAP_H, RMAP_W), np.uint8); pts = ego_px(rt["pts"])
            for a, b in zip(rt["off"][:-1], rt["off"][1:]):
                if b - a >= 2:
                    cv2.polylines(m8, [np.round(pts[a:b] * 4).astype(np.int32)], False, 1, max(1, int(round(3.5 / RMAP_RES))), lineType=cv2.LINE_8, shift=2)
            m8[int(np.ceil((80.0 + 10.0) / RMAP_RES - 0.5)):] = 0          # nothing beyond 10 m behind the ego
            ras[8] = m8
            m9 = np.zeros((RMAP_H, RMAP_W), np.uint8); d = ego_px(np.asarray(rt["dest"], np.float64)[None])[0]
            cv2.circle(m9, (int(round(d[0])), int(round(d[1]))), max(1, int(round(2.0 / RMAP_RES))), 1, -1)
            ras[9] = m9
    elif fi < len(pose):
        x0, y0, h0 = pose[fi]; cc, ss = np.cos(h0), np.sin(h0)
        dx, dy = pose[:, 0] - x0, pose[:, 1] - y0
        ex, ey = cc * dx + ss * dy, -ss * dx + cc * dy
        keep = np.arange(len(pose)) >= fi
        back = np.where(np.arange(len(pose)) < fi)[0]
        keep[back[ex[back] >= -10.0]] = True           # keep up to 10 m behind
        col = (50.0 - ey) / RMAP_RES; row = (80.0 - ex) / RMAP_RES
        pts = np.stack([col[keep], row[keep]], 1)
        m8 = np.zeros((RMAP_H, RMAP_W), np.uint8)
        if len(pts) >= 2:
            cv2.polylines(m8, [np.round(pts * 4).astype(np.int32)], False, 1, max(1, int(round(3.5 / RMAP_RES))), lineType=cv2.LINE_8, shift=2)
        ras[8] = m8
        m9 = np.zeros((RMAP_H, RMAP_W), np.uint8)
        cv2.circle(m9, (int(round(col[-1])), int(round(row[-1]))), max(1, int(round(2.0 / RMAP_RES))), 1, -1)
        ras[9] = m9
    if RMAP_HIST_PAST:
        hist = _rmap_hist_past64(root, s, f, c)
    return torch.from_numpy(hist.reshape(-1)), torch.from_numpy(ras)

_TEACH = {}
# Scenes whose GT comes from an HD map (no yaw correction; map/route rasters available) are
# recognised by a name prefix, set with METEOR_HDMAP_PREFIX (default "KITS_" = scenes converted by
# tools/kitscenes/kitscenes_to_bevlane.py; empty = no such scenes).
HDMAP_PREFIX = os.environ.get("METEOR_HDMAP_PREFIX", "KITS_")
def nav_cmd(pose, i):
    """Turn instruction of frame i, derived from the driven path: a turn = heading change
    of more than 40 deg within 30 m of path, looked for up to 60 m ahead. Returns (side 0 none / 1 left / 2 right, distance to the turn in m, rounded to 10 m, min 10)."""
    p = np.asarray(pose[i:], np.float64)
    if len(p) < 2:
        return 0, 0.0
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    dy = np.unwrap(p[:, 2]) - p[0, 2]
    for j in range(len(p)):
        if d[j] > 60:
            break
        k = np.searchsorted(d, d[j] + 30.0)
        if k < len(p) and abs(dy[k] - dy[j]) > np.radians(40):
            return (1 if dy[k] - dy[j] > 0 else 2), float(max(int(round(d[j] / 10.0)) * 10, 10))
    return 0, 0.0


def _hdmap_scene(s):
    return bool(HDMAP_PREFIX) and s.startswith(HDMAP_PREFIX)
_TLIN = {}
def tl_in_vec(root, scene):
    """Optional traffic-light vector of a scene from an external recogniser: <root>/<scene>/tl_in.npz `vec` float32 [F, 24] (row = manifest frame id), None when the file is
    missing or unreadable. Loaded once per scene per process."""
    k = (root, scene)
    if k not in _TLIN:
        if len(_TLIN) > 4096:                     # bound the per-worker memory (about 15 kB per scene)
            _TLIN.clear()
        try:
            with np.load(os.path.join(root, scene, "tl_in.npz"), allow_pickle=False) as z_:
                v = np.asarray(z_["vec"], np.float32)
            _TLIN[k] = v if v.ndim == 2 and v.shape[1] == 24 else None
        except Exception:
            _TLIN[k] = None
    return _TLIN[k]


ROUTE_D = (5.0, 10.0, 15.0, 20.0, 30.0, 50.0)
def route_pts(pose, i):
    """Route points of frame i: the points 5, 10, 15, 20, 30, 50 m of
    arc length ahead along the DRIVEN path (pose[i:], x y yaw in the world), in the ego frame of frame i (x forward, y left), divided by 10. Past the end of the
    recorded path the route goes on straight along its last course (no flag: a flag would tell how far the car gets, i.e. its future speed). Returns float32 [12]."""
    p = np.asarray(pose[i:], np.float64)
    xy = p[:, :2] - p[0, :2]; c, s = np.cos(p[0, 2]), np.sin(p[0, 2])
    loc = np.stack([c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1]], 1)
    seg = np.linalg.norm(np.diff(loc, axis=0), axis=1) if len(loc) > 1 else np.zeros(0)
    keep = np.r_[True, seg > 0.05]; loc = loc[keep]                       # drop the points of a standstill
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loc, axis=0), axis=1))] if len(loc) > 1 else np.zeros(1)
    if len(loc) > 1 and d[-1] > 1.0:
        j = np.searchsorted(d, d[-1] - 1.0); u = loc[-1] - loc[max(min(j, len(loc) - 2), 0)]; u = u / max(np.linalg.norm(u), 1e-6)
    else:
        u = np.array([1.0, 0.0])                                          # no path: straight ahead
    out = np.zeros((len(ROUTE_D), 2), np.float32)
    for k, r in enumerate(ROUTE_D):
        if r <= d[-1]:
            out[k] = [np.interp(r, d, loc[:, 0]), np.interp(r, d, loc[:, 1])]
        else:
            out[k] = loc[-1] + u * (r - d[-1])
    return (out / 10.0).reshape(-1)


_GPREV = {}
def gprev_table():
    """METEOR_GPREV=<dir with g.npy [n, D] float16 and keys.npy 'scene:frame'>: pooled planner feature of
    stored frames. Returns (index dict, memmap) or None."""
    d = os.environ.get("METEOR_GPREV", "")
    if not d:
        return None
    if d not in _GPREV:
        k = np.load(os.path.join(d, "keys.npy")); _GPREV[d] = ({str(x): i for i, x in enumerate(k)}, np.load(os.path.join(d, "g.npy"), mmap_mode="r"))
    return _GPREV[d]


def teacher_paths():
    """METEOR_EGO_TEACHER=<dir of shard_*.jsonl with one JSON object per line: scene, frame, p12, nav>: {(scene, frame): p12 [12,2] float32} (0.5..6.0 s, raw ego frame).
    METEOR_EGO_TEACHER_NOTURN=1 drops the frames whose navigation text is not a straight instruction (the teacher followed a route the student cannot see)."""
    d = os.environ.get("METEOR_EGO_TEACHER", "")
    if not d:
        return None
    if d not in _TEACH:
        import glob, json
        noturn = os.environ.get("METEOR_EGO_TEACHER_NOTURN", "0") == "1"; t = {}
        for p in sorted(glob.glob(os.path.join(d, "shard_*.jsonl"))):
            for l in open(p):
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if r.get("p12") is None or len(r["p12"]) != 12:
                    continue
                if noturn and "straight" not in str(r.get("nav") or "straight").lower():
                    continue
                t[(r["scene"], int(r["frame"]))] = np.asarray(r["p12"], np.float32)
        _TEACH[d] = t
    return _TEACH[d]


class BevLaneDataset(Dataset):
    def __init__(self, root, scenes, max_per_scene=None, gt_key="gt",
                 dontcare_sidewalk=False, with_depth=False, augment=False,
                 with_seg2d=False, depth_hw=None, with_box=False,
                 with_boxdet=False, trim_start=0, trim_end=0,
                 min_cov_core=0.0, min_cov_fwd=0.0, seg2d_key="seg2d",
                 with_bbox2d=False, with_ego=False, with_occ=False,
                 gt_optional=False,
                 with_agenttraj=False, with_temporal=False, with_tl=False,
                 with_risk=False, with_lanegraph=False, temporal_hist=0,
                 with_unknown=False, with_lidarbev=False,
                 with_unknown_v2=False, unk2_key="unknown_v2",
                 with_sdmap=False, with_tlin=False, cam_drop=0.0,
                 n_cams=len(CAMS), img_scale=1, yaw_fix_deg=0.0,
                 front_mask="",
                 use_gt_valid=False, ego_mask_prefix=None, hr_root=None, depth_key="depth4"):
        # img_scale=2: R7 resolution axis, phase "upsample-first" -- the
        # stored 432x768 jpgs are bicubic-upsampled on load and K is scaled
        # to match, so the x2/stride-8 model trains BEFORE the true-res
        # re-ingest exists. 2D GT (depth/seg2d at 108x192) needs no change:
        # the s8 fuse lands on the same feature grid. bbox2d pixel coords
        # are scaled here.
        self.img_scale = float(img_scale) if float(img_scale) != int(img_scale) else int(img_scale)
        # Native-resolution input (hr720: 1280x720 re-extraction): read hr_root/<scene>/img/<file> when present,
        # otherwise fall back to the 768 image under root (mixing per scene / per camera is fine). Both are resized
        # to hw x img_scale (hr: INTER_AREA down, 768: INTER_CUBIC up), so K / 2D boxes scale by img_scale only.
        # Example: img_scale 1.5 -> 648x1152.
        self.hr_root = hr_root or None
        self.depth_key = depth_key or "depth4"   # finer depth target (e.g. depth_hr = 180x320) if present, else depth4 (108x192)
        if self.hr_root:
            nh = sum(os.path.isfile(os.path.join(self.hr_root, sc, "HR_OK.json")) for sc in scenes)
            print(f"[data] hr_root {self.hr_root}: {nh}/{len(scenes)} scenes have true-res images (others fall back to {root})", flush=True)
        self.root = root
        self.with_lidarbev = with_lidarbev
        self.gt_key = gt_key
        self.gt_optional = gt_optional
        self.use_gt_valid = bool(use_gt_valid)
        # v131 design (2026-08-27): synthetic domain (cosmos) trains perception GT only
        # and is excluded from the ego (E2E) loss. Just zero the valid flag for prefix-
        # matched scenes; the existing valid gate in ego_loss does the rest.
        self.ego_mask_prefix = ego_mask_prefix
        # Inter-layer GT rotation fix (2026-08-19). Pose-derived GT (BEV rasters, ego
        # trajectory wp) is rotated ~0.72 deg clockwise relative to calib-derived GT
        # (3D boxes, depth) (self-calibrated via box-to-lane-center offset vs distance, out/yawfix_plan.md).
        # A positive angle rotates back CCW about the ego origin (row400,col250).
        # occ/risk/agent are handled in the next stage (after the A/B gate passes).
        self.yaw_fix_deg = float(yaw_fix_deg)
        # METEOR-Nano: supervise only a front sector, e.g. "0,80,-25,25" (x0,x1,y0,y1 metres).
        # BEV rasters outside the sector become ignore/background, box lists are filtered.
        self.front_mask = None
        if front_mask:
            fm_ = front_mask.split(",")
            self.front_mask_rect = len(fm_) > 4 and fm_[4] == "rect"
            x0, x1, y0, y1 = [float(v) for v in fm_[:4]]
            r0, r1 = int((80 - x1) / 0.2), int((80 - x0) / 0.2)   # rows: x1(top)..x0
            c0, c1 = int((50 - y1) / 0.2), int((50 - y0) / 0.2)   # cols: y1(left)..y0
            self.front_mask = (x0, x1, y0, y1, max(r0, 0), min(r1, 800), max(c0, 0), min(c1, 500))
        self._fovcache = {}
        self._yaw_M = (cv2.getRotationMatrix2D((250.0, 400.0),
                                               self.yaw_fix_deg, 1.0)
                       if self.yaw_fix_deg else None)
        self.dontcare_sidewalk = dontcare_sidewalk
        self.with_depth = with_depth
        self.with_seg2d = with_seg2d
        self.seg2d_key = seg2d_key   # "seg2d" (12cls) or "seg2d21" (csv 21cls)
        self.depth_hw = depth_hw     # (H,W): resize all depth to this (mixed-res safe)
        self.with_box = with_box
        self.with_boxdet = with_boxdet
        self.with_agenttraj = with_agenttraj
        self.with_temporal = with_temporal
        self._byfi = {}
        self.with_bbox2d = with_bbox2d
        self.with_ego = with_ego
        self.with_occ = with_occ
        self.with_tl = with_tl
        self.with_risk = with_risk
        self.with_lanegraph = with_lanegraph
        self.with_unknown = with_unknown
        self.with_unknown_v2 = with_unknown_v2
        self.unk2_key = unk2_key
        self.with_sdmap = with_sdmap
        self.n_cams = int(n_cams)
        _cs = os.environ.get("METEOR_CAM_SEL", "")
        self.cam_sel = [int(c) for c in _cs.split(",") if c.strip()] or None
        if self.cam_sel is not None:
            assert len(self.cam_sel) == self.n_cams and self.cam_sel == sorted(self.cam_sel), (self.cam_sel, self.n_cams)
        self.with_tlin = with_tlin
        self._unk_cache = {}
        self.temporal_hist = temporal_hist   # v29: N history slots
        self._tl_cache = {}
        self._ego_cache = {}
        self.augment = augment
        self.items = []
        self.calib = {}
        # Cameras a recording simply does not have (x2gen2 is a 7-camera
        # J6Gen2 set: no CAM_BACK_NARROW). Its per-camera arrays are already
        # written in the 8-slot layout with slot 7 empty (depth4n ch1 zeros,
        # seg2d ch7 255, bbox2d counts[7] 0), so only the manifest `cams`
        # entry and the jpg are missing -> synthesise those instead of
        # discarding the recording.
        self.absent = {}
        self.hw = {}
        # Scenes whose 3D-box conversion NEVER RAN (out/nobox_scenes.txt =
        # the x2gen2 corpus). This is a provenance list, deliberately NOT a
        # measured "is it empty" test: 1,404 Japanese scenes are genuinely
        # object-free in all 147 frames (quiet rural roads) and that IS valid
        # negative supervision the detector needs; only x2gen2's boxes were
        # never produced (2D boxes are present there, the BEV/3D stage is
        # missing). out/empty_box_scenes_diag.txt holds the measured scan for
        # reference.
        # Empty files there taught the detector to stay silent on that rig
        # (heatmap 0.919 on the Japanese rig vs 0.080 on x2gen2, zero boxes over
        # the demo threshold). Read from a list, never probed per scene --
        # opening ~10 npz per scene made the dataset scan take hours across
        # 8 ranks and hung r49 twice.
        self.nobox = set()
        for _p in ("out/nobox_scenes.txt",
                   os.path.join(os.path.dirname(os.path.abspath(
                       root.rstrip("/"))), "nobox_scenes.txt")):
            if os.path.exists(_p):
                self.nobox = {l.strip() for l in open(_p) if l.strip()}
                break
        self.cam_drop = cam_drop
        for s in scenes:
            mf = os.path.join(root, s, "manifest.json")
            if not os.path.exists(mf):
                continue
            try:                       # robust to concurrent manifest writes
                m = json.load(open(mf))
            except Exception:
                continue
            miss = [c for c in CAMS if c not in m["cams"]]
            if len(miss) > int(os.environ.get("METEOR_MAX_MISSING_CAMS", "3")):
                continue
            # Geometry for an absent camera: borrow the analogous present one.
            # The image fed there is all zeros, so only the pose has to be
            # sane -- a bogus K would splat the zero features anywhere.
            sub = {}
            for c in miss:
                for cand in (_CAM_FALLBACK.get(c), *CAMS):
                    if cand in m["cams"]:
                        sub[c] = cand
                        break
            K = np.stack([np.array(m["cams"][sub.get(c, c)]["K"], np.float32)
                          for c in CAMS])
            if self.img_scale != 1:
                K = K.copy()
                K[:, :2] *= self.img_scale      # fx fy cx cy follow the pixels
            Tc = np.stack([np.linalg.inv(
                np.array(m["cams"][sub.get(c, c)]["T_ego_cam"], np.float32))
                for c in CAMS])
            _sky = list(CAMS) if os.environ.get("METEOR_CAM_OFF") == "1" else miss
            if os.environ.get("METEOR_SKY_CAMS"):
                _sky = sorted(set(_sky) | {CAMS[int(x)] for x in os.environ["METEOR_SKY_CAMS"].split(",") if x})
            if _sky and (os.environ.get("METEOR_ABSENT_SKY") == "1" or os.environ.get("METEOR_CAM_OFF") == "1" or os.environ.get("METEOR_SKY_CAMS")):
                for c in _sky:
                    Te = np.eye(4, dtype=np.float32); Te[2, 3] = 1000.0
                    Tc[CAMS.index(c)] = np.linalg.inv(Te)
            self.calib[s] = (K, Tc)
            self.hw[s] = tuple(m.get("img_hw", (432, 768)))
            # Scenes whose 3D-box annotation was never produced. x2gen2 ships
            # bev_box_p / agent_traj files that are EMPTY in every frame (2D
            # boxes are present, only the BEV/3D conversion never ran), and an
            # empty file is indistinguishable from "no objects here" -- it
            # trains the detector to stay silent on that whole domain. Measured
            # on r48: heatmap score 0.919 on the Japanese rig vs 0.080 on
            # x2gen2, zero boxes over the 0.25 demo threshold in 0 % of frames.
            # Probe up to 5 frames spread over the scene; the Japanese corpus
            # has boxes in 93 % of frames, so 5 empty probes is not chance.
            if miss:
                self.absent[s] = tuple(CAMS.index(c) for c in miss)
            have = [c for c in CAMS if c in m["cams"]]
            # A frame that falls back to `gt` must actually HAVE that file:
            # scene 6yb9g3aj_..._475 lists gt for frames 74-146 whose PNGs were
            # never written (74 of 147), and 73 consecutive unreadable samples
            # defeated the 64-try loop and killed the refiner six times.
            # os.path.exists only runs on fallback frames, so scenes with
            # gt_cons pay nothing.
            def _gt_ok(f):
                if gt_key in f:
                    return True
                p = f.get("gt")
                return bool(p) and os.path.exists(os.path.join(root, s, p))

            frames = [f for f in m["frames"]
                      if _gt_ok(f)
                      # one US scene ships a frame whose imgs dict lacks
                      # CAM_BACK_NARROW: a KeyError deep in the dataloader
                      # killed the whole 8-GPU round (r47, 2026-08-01).
                      # Judged against the scene's OWN camera set so that a
                      # 7-camera recording is not thrown away wholesale.
                      and not (set(have) - set(f.get("imgs", {})))
                      and (not with_depth or "depth4" in f or "depth" in f)

                      and (not with_box or "bev_box" in f)
                      and (not with_boxdet or "bev_box_p" in f)
                      and (min_cov_core <= 0 or "gtcov" not in f
                           or (f["gtcov"][0] >= min_cov_core
                               and f["gtcov"][1] >= min_cov_fwd))]
            # scene ends lack accumulated LiDAR ahead/behind -> weak GT there
            if (trim_start or trim_end) and \
                    len(frames) > trim_start + trim_end + 10:
                stop = len(frames) - trim_end if trim_end else len(frames)
                frames = frames[trim_start:stop]
            if max_per_scene:
                frames = frames[:max_per_scene]
            if augment and os.environ.get("METEOR_EGO_TEACHER_ONLY", "0") == "1" and teacher_paths() is not None:   # training on the teacher frames only
                _tp = teacher_paths(); frames = [f for f in frames if (s, int(f["frame"])) in _tp]
            # METEOR_KITS_BOX=1: KITScenes scenes read the 3D box auto-labels (bev_box_c / agent_traj_c written by
            # tools/kitscenes/kits_box_gt.py) as box GT and leave the no-box list. Default: KITScenes scenes have no box GT.
            if KITS_BOX and s.startswith("KITS_") and os.path.isdir(os.path.join(root, s, "bev_box_c")):
                self.nobox.discard(s)
                frames = [dict(f, bev_box=f"bev_box_c/{f['frame']:04d}.png", bev_box_p=f"bev_box_c/{f['frame']:04d}.npz",
                               agent_traj=f"agent_traj_c/{f['frame']:04d}.npz") for f in frames]
            for f in frames:
                self.items.append((s, f))
            if with_temporal:
                self._byfi[s] = {fr["frame"]: fr for fr in m["frames"]}

    def _fov_front(self, s):
        """Per-scene visibility of the front sector from CAM_FRONT_WIDE (Nano).
        Returns (ground_vis, mid_vis): booleans over the front-mask sub-grid, computed by projecting
        each cell centre at z=0 (road surface -> lane GT) and z=1 m (vehicle mid-height -> box GT)
        into the camera; a cell outside the image or behind the camera is invisible."""
        if s in self._fovcache:
            return self._fovcache[s]
        x0, x1, y0, y1, r0, r1, c0, c1 = self.front_mask
        if getattr(self, "front_mask_rect", False):
            ok = np.ones((r1 - r0, c1 - c0), bool); self._fovcache[s] = (ok, ok); return self._fovcache[s]
        K, Tc = self.calib[s]
        # K is already scaled by img_scale (self.calib), so the image size must be scaled the same way.
        #   Using the unscaled hw (432x768) at 720p (img_scale 1.6667) marked the bottom 40 % of the image
        #   invisible and ignored the road GT within 17.5 m ahead.
        H, W = [int(round(v * float(self.img_scale))) for v in self.hw[s]]
        K0, T0 = K[0], Tc[0]
        rows = np.arange(r0, r1); cols = np.arange(c0, c1)
        gx, gy = np.meshgrid(80.0 - (rows + 0.5) * 0.2, 50.0 - (cols + 0.5) * 0.2, indexing="ij")

        def _vis(z):
            pts = np.stack([gx, gy, np.full_like(gx, z), np.ones_like(gx)], -1).reshape(-1, 4)
            pc = pts @ T0.T
            Z = pc[:, 2]
            u = K0[0, 0] * pc[:, 0] / np.maximum(Z, 1e-6) + K0[0, 2]
            v = K0[1, 1] * pc[:, 1] / np.maximum(Z, 1e-6) + K0[1, 2]
            return ((Z > 0.3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)).reshape(gx.shape)

        self._fovcache[s] = (_vis(0.0), _vis(1.0))
        return self._fovcache[s]

    def _vis_rig(self, s, gone):
        """METEOR_SUBSET_VIS=1: per-sample visibility of the BEV grid from the cameras that still carry an image.
        Returns None when the sample uses the scene's full rig (no camera of the scene was switched off: nothing is masked, as before),
        else (ground, mid, ground04): bool [800,500] at z = 0 (road surface -> dense rasters / OCC columns) and z = 1 m (object
        mid-height -> box targets), same test as _fov_front (cell centre inside the image of at least one active camera, more than
        0.3 m in front of it; no occlusion, no range limit), and the ground mask on the 0.4 m grid [400,250] (a cell counts as visible
        when any of its four 0.2 m cells is). Uses the scene's real poses (self.calib), not the sky pose of a dropped camera.
        Cached per (scene, frozenset(active cameras)), bounded to 64 entries per worker."""
        sel = self.cam_sel if self.cam_sel is not None else range(min(self.n_cams, len(CAMS)))
        have = set(sel) - set(self.absent.get(s, ()))
        act = frozenset(have - set(gone))
        if len(act) == len(have):
            return None
        vc = self.__dict__.setdefault("_viscache", {})
        key = (s, act)
        if key in vc:
            return vc[key]
        K, Tc = self.calib[s]
        H, W = [int(round(v * float(self.img_scale))) for v in self.hw[s]]   # K is already x img_scale (see _fov_front)
        gx = (80.0 - (np.arange(800, dtype=np.float32) + 0.5) * 0.2)[:, None]
        gy = (50.0 - (np.arange(500, dtype=np.float32) + 0.5) * 0.2)[None, :]
        vis = [np.zeros((800, 500), bool), np.zeros((800, 500), bool)]
        for ci in sorted(act):
            K0, T0 = K[ci], Tc[ci]
            for zi, z in enumerate((0.0, 1.0)):
                X = T0[0, 0] * gx + T0[0, 1] * gy + (T0[0, 2] * z + T0[0, 3])
                Y = T0[1, 0] * gx + T0[1, 1] * gy + (T0[1, 2] * z + T0[1, 3])
                Z = T0[2, 0] * gx + T0[2, 1] * gy + (T0[2, 2] * z + T0[2, 3])
                Zc = np.maximum(Z, 1e-6)
                u = K0[0, 0] * X / Zc + K0[0, 2]
                v = K0[1, 1] * Y / Zc + K0[1, 2]
                vis[zi] |= (Z > 0.3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if len(vc) >= 64:
            vc.pop(next(iter(vc)))
        vc[key] = (vis[0], vis[1], vis[0].reshape(400, 2, 250, 2).any(3).any(1))
        return vc[key]

    @staticmethod
    def _vis_hide(vis, boxes, n):
        """METEOR_SUBSET_VIS: indices k < n of the boxes [K,6] (cls, x, y, l, w, yaw) that are real positives (cls < 8.5, l > 0)
        with the centre in a BEV cell that is NOT visible in `vis` [800,500]. Centres outside the grid are left alone (never a target)."""
        if n <= 0:
            return np.zeros(0, np.int64)
        r = np.floor((80.0 - boxes[:n, 1]) / 0.2).astype(np.int64); c = np.floor((50.0 - boxes[:n, 2]) / 0.2).astype(np.int64)
        inb = (r >= 0) & (r < 800) & (c >= 0) & (c < 500) & (boxes[:n, 0] < 8.5) & (boxes[:n, 3] > 0)
        hid = np.zeros(n, bool)
        hid[inb] = ~vis[r[inb], c[inb]]
        return np.where(hid)[0]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        n = len(self.items)
        # stride the retries: consecutive indices are consecutive FRAMES of one
        # scene, so a scene with a long broken run defeated a +1 walk. 1009 is
        # coprime with any plausible n, so 64 tries sample the whole set.
        for k in range(64):
            r = self._get_one((i + k * 1009) % n)
            if r is not None:
                return r
        raise RuntimeError(
            f"64 consecutive unreadable samples from index {i} "
            f"(scene {self.items[i % n][0]}) -- data is broken, not transient")

    def _get_one(self, i):
        s, f = self.items[i]
        K, Tc = self.calib[s]
        imgs = []
        # single-camera rigs: never black out the only input
        drop = (np.random.randint(6) if (self.augment and self.n_cams > 1
                                         and np.random.rand() < 0.15) else -1)
        # Cameras that carry NO image for this sample: the ones the recording
        # lacks, plus (with prob cam_drop) CAM_BACK_NARROW on 8-camera samples
        # so the 7-camera configuration stays calibrated in the same weights.
        # An absent camera is a ZERO TENSOR, matching model.zero_cams and the
        # 7-camera demo, so train and inference see the identical thing.
        gone = set(self.absent.get(s, ()))
        if os.environ.get("METEOR_ABSENT_CAMS"):                     # zero-image the listed cameras in every sample (indices into CAMS: 6 = CAM_FRONT_NARROW, 3 = CAM_BACK_WIDE)
            gone |= {int(x) for x in os.environ["METEOR_ABSENT_CAMS"].split(",") if x}
        if os.environ.get("METEOR_CAM_OFF") == "1":
            gone |= set(range(len(CAMS)))
        if os.environ.get("METEOR_SKY_CAMS"):
            gone |= {int(x) for x in os.environ["METEOR_SKY_CAMS"].split(",") if x}
        _sd = float(os.environ.get("METEOR_SUBSET_DROP", "0") or 0)       # training-time camera-subset drop: with probability _sd drop a random subset
        if _sd > 0 and self.augment and np.random.rand() < _sd:            #   (METEOR_SUBSET_LIST, ';'-separated groups of CAMS indices) so one set of weights serves any subset
            _subs = [[int(x) for x in g.split(",") if x] for g in os.environ.get("METEOR_SUBSET_LIST", "7;6,7;3,4,5,7;1,2,3,4,5,7;1,2,3,4,5,6,7").split(";")]
            _pick = set(_subs[np.random.randint(len(_subs))]) - gone
            if _pick:
                gone |= _pick
                Tc = Tc.copy()
                # METEOR_SUBSET_SKY=0: keep the pose and only zero the image, which is what a rig that really lacks the camera
                # gets in training and inference (unless METEOR_ABSENT_SKY is set). Default 1: also move the camera to the sky.
                for ci in (_pick if os.environ.get("METEOR_SUBSET_SKY", "1") != "0" else ()):
                    Te = np.eye(4, dtype=np.float32); Te[2, 3] = 1000.0
                    Tc[ci] = np.linalg.inv(Te)
        if self.cam_drop and 7 not in gone and np.random.rand() < self.cam_drop:
            gone.add(7)
        # METEOR_SUBSET_VIS=1 (opt-in; unset = unchanged): when a camera of the scene's rig is switched off for this sample (subset drop,
        # METEOR_ABSENT_CAMS, METEOR_SKY_CAMS, cam_drop), the labels no remaining camera can see are not supervised: BEV raster / risk / OCC
        # columns -> ignore, boxes with an invisible centre -> ignore boxes (cls 9 / 10). None = full rig = nothing masked. See _vis_rig.
        _vis = self._vis_rig(s, gone) if os.environ.get("METEOR_SUBSET_VIS", "0") == "1" else None
        for ci, c in enumerate(CAMS):
            if self.cam_sel is not None:
                if ci not in self.cam_sel:
                    continue
            elif ci >= self.n_cams:
                break          # tail cams are dropped below; their jpgs may not exist
            if ci in gone:
                imgs.append(np.zeros(
                    (3, int(round(self.hw[s][0] * self.img_scale)),
                     int(round(self.hw[s][1] * self.img_scale))), np.float32))
                continue
            img = None
            if self.hr_root:
                hp = os.path.join(self.hr_root, s, f["imgs"][c])
                if os.path.isfile(hp):
                    img = cv2.imread(hp)
            if img is None:
                img = cv2.imread(os.path.join(self.root, s, f["imgs"][c]))
            if img is None:      # unreadable sample: fall back to a neighbor
                return None            # caller advances
            img = img[:, :, ::-1].astype(np.float32) / 255.0
            if self.augment:
                if ci == drop:
                    img[:] = 0.0
                else:
                    img *= np.random.uniform(0.7, 1.3)                # brightness
                    img += np.random.uniform(-0.08, 0.08)             # offset
                    mu = img.mean()
                    img = (img - mu) * np.random.uniform(0.8, 1.25) + mu  # contrast
                    img += np.random.normal(0, 0.012, img.shape).astype(np.float32)
                    img = np.clip(img, 0, 1)
            img = (img - MEAN) / STD
            if self.img_scale != 1 or self.hr_root:
                # Target is base resolution (manifest img_hw) x scale. Full-res roots
                # (R program: stores 1536x864) are already at target size, so 1x;
                # legacy 768 roots are upsampled x2 as before. hr720 images shrink (AREA).
                th = int(round(self.hw[s][0] * self.img_scale))
                tw = int(round(self.hw[s][1] * self.img_scale))
                if img.shape[0] != th or img.shape[1] != tw:
                    img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA
                                     if img.shape[1] > tw else cv2.INTER_CUBIC)
            imgs.append(img.transpose(2, 0, 1))
        gk = self.gt_key if self.gt_key in f else "gt"
        gt = cv2.imread(os.path.join(self.root, s, f[gk]), 0) if gk in f else None
        _ld = int(os.environ.get("METEOR_LANE_DILATE", "0") or 0)
        if _ld > 0 and gt is not None and self.augment:
            _k = np.ones((2 * _ld + 1, 2 * _ld + 1), np.uint8)
            for _c in (int(c) for c in os.environ.get("METEOR_LANE_DILATE_CLS", "3,4").split(",")):
                _m = cv2.dilate((gt == _c).astype(np.uint8), _k) > 0
                gt[_m & np.isin(gt, (0, 1, 2))] = _c
        if gt is None:
            if not self.gt_optional:
                return None            # caller advances
            # released demo scenes (meteor-demo-scenes) carry images only: an all-ignore raster
            # keeps the sample readable for inference-only callers (demo_rgbd_bev --scene-dump)
            gt = np.full((800, 500), 255, np.uint8)
        _yfix = self._yaw_M if (self._yaw_M is not None and not _hdmap_scene(s)) else None   # HD-map GT scenes get no yaw correction
        if _yfix is not None and gt.shape == (800, 500):
            # Border is 255 (ignore in gt_cons; raw gt maps 255->0 = background below).
            gt = cv2.warpAffine(gt, self._yaw_M, (500, 800),
                                flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=255)
            if gk != "gt_cons":
                gt[gt == 255] = 0      # rotation border -> ignore(0)
        if gk == "gt_cons":
            gt = gt.copy()
            # Preserve consensus 255 as true don't-care. Mapping it to class 0
            # is wrong when --train-bg is enabled: unobserved/conflicting rear
            # cells then become hard background negatives for lane/road.
        if self.use_gt_valid and f.get("gt_valid"):
            valid = cv2.imread(os.path.join(self.root, s, f["gt_valid"]), 0)
            if valid is None or valid.shape != gt.shape:
                return None
            if _yfix is not None and valid.shape == (800, 500):
                valid = cv2.warpAffine(
                    valid, self._yaw_M, (500, 800),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            gt = gt.copy()
            gt[valid == 0] = 255
        # US-derived paint labels (marking=7) are treated as road (2026-08-18,
        # user decision). The JP GT policy maps zebra/channelizing areas to road;
        # only the US corpus teaches 7, and that inconsistency made marking (yellow)
        # fire on channelizing areas in the new domain. JP GT has no 7, so this remap
        # only affects US labels. The 2D seg (21-class) taxonomy is untouched.
        if (gt == 7).any():
            gt = gt.copy()
            gt[gt == 7] = 1

        if self.dontcare_sidewalk:
            gt = gt.copy()
            gt[gt == 2] = 0    # sidewalk -> don't care (ignored like bg)
        if self.front_mask is not None and gt.shape == (800, 500):   # Nano: supervise the front sector only
            _, _, _, _, r0, r1, c0, c1 = self.front_mask
            g_vis, _ = self._fov_front(s)
            m_ = np.full_like(gt, 255)
            sub_ = gt[r0:r1, c0:c1].copy(); sub_[~g_vis] = 255      # laterally invisible ground -> ignore
            m_[r0:r1, c0:c1] = sub_; gt = m_
        if _vis is not None and gt is not None and gt.shape == (800, 500):              # METEOR_SUBSET_VIS: ground not seen by any remaining camera -> ignore
            gt = gt.copy(); gt[~_vis[0]] = 255
        # copy K/Tc: they are cached/shared per scene -> from_numpy on shared
        # storage breaks the DataLoader shared-memory collate ("not resizable")
        # n_cams < len(CAMS) DROPS the tail of the camera list rather than
        # zeroing it. CAMS ends with CAM_BACK_NARROW, so n_cams=7 removes
        # exactly that one and the backbone and depth tower run 7/8 as often --
        # zeroing (cam_drop above) keeps the compute and only removes the
        # information, which is what you want for rig robustness and not what
        # you want for latency.
        nc = self.n_cams
        _si = self.cam_sel if self.cam_sel is not None else list(range(nc))
        out = [torch.from_numpy(np.ascontiguousarray(np.stack(imgs[:nc]))),
               torch.from_numpy(np.ascontiguousarray(K[_si])),
               torch.from_numpy(np.ascontiguousarray(Tc[_si])),
               torch.from_numpy(np.ascontiguousarray(gt.astype(np.int64)))]
        if self.with_depth:
            try:
                d = np.load(os.path.join(self.root, s, f.get(self.depth_key) or f["depth4"]))["depth"]
                d = d.astype(np.float32)
            except Exception:
                d = np.zeros((6, 72, 128), np.float32)
            if self.depth_hw and d.shape[1:] != tuple(self.depth_hw):
                H2, W2 = self.depth_hw
                d = np.stack([cv2.resize(c, (W2, H2), interpolation=cv2.INTER_NEAREST)
                              for c in d])
            if len(CAMS) == 8:
                try:
                    _nk = os.environ.get("METEOR_NARROW_DEPTH_KEY", "depth4n")
                    dn = np.load(os.path.join(self.root, s, f.get(_nk) or f["depth4n"]))["depth"]
                    dn = dn.astype(np.float32)
                    if self.depth_hw and dn.shape[1:] != tuple(self.depth_hw):
                        H2, W2 = self.depth_hw
                        dn = np.stack([cv2.resize(c, (W2, H2),
                                       interpolation=cv2.INTER_NEAREST) for c in dn])
                    if dn.shape[1:] != d.shape[1:]:   # stale/mismatched narrow
                        H2, W2 = d.shape[1:]
                        dn = np.stack([cv2.resize(c, (W2, H2), interpolation=cv2.INTER_NEAREST) for c in dn]) if dn.ndim == 3 and dn.shape[0] == 2 else np.zeros((2,) + d.shape[1:], np.float32)
                except Exception:
                    dn = np.zeros((2,) + d.shape[1:], np.float32)
                d = np.concatenate([d, dn], 0)
            if gone:                      # no image there -> no depth target
                d = d.copy()
                for ci in gone:
                    if ci < d.shape[0]:
                        d[ci] = 0.0
            if max(_si) >= d.shape[0]:
                d = np.concatenate([d, np.zeros((max(_si) + 1 - d.shape[0],) + d.shape[1:], d.dtype)], 0)
            out.append(torch.from_numpy(np.ascontiguousarray(d[_si])))
        if self.with_seg2d:
            try:
                sg = np.load(os.path.join(self.root, s, f.get(self.seg2d_key) or f["seg2d21"]))["seg"]   # finer target (seg2d21_hr) if present, else seg2d21
            except Exception:
                sg = np.full((len(CAMS), 108, 192), 255, np.uint8)
            if gone:
                sg = sg.copy()
                for ci in gone:
                    if ci < sg.shape[0]:
                        sg[ci] = 255           # ignore index
            out.append(torch.from_numpy(sg[_si].astype(np.int64)))
        if self.with_box:
            bx = cv2.imread(os.path.join(self.root, s, f.get("bev_box", "_")), 0)
            if bx is None:
                bx = np.zeros((800, 500), np.uint8)
            if self.front_mask is not None:
                _, _, _, _, r0, r1, c0, c1 = self.front_mask
                _, v_vis = self._fov_front(s)
                mb_ = np.zeros_like(bx)
                sb_ = bx[r0:r1, c0:c1].copy(); sb_[~v_vis] = 0
                mb_[r0:r1, c0:c1] = sb_; bx = mb_
            if _vis is not None and bx.shape == (800, 500):          # METEOR_SUBSET_VIS: this raster has no ignore value (box_loss is a plain CE) ->
                bx = bx.copy(); bx[~_vis[1]] = 0                     #   same as front_mask: object cells not visible at mid height become background
            out.append(torch.from_numpy(bx.astype(np.int64)))
        if self.with_boxdet:
            try:
                bp = np.load(os.path.join(self.root, s,
                                          f["bev_box_p"]))["boxes"]
            except Exception:
                bp = np.zeros((0, 6), np.float32)
            KMAX = 64
            pad = np.zeros((KMAX, 6), np.float32)
            nb = min(len(bp), KMAX)
            pad[:nb] = bp[:nb]
            if _vis is not None:                                     # METEOR_SUBSET_VIS: centre not visible at mid height -> ignore box (9 vehicle / 10 VRU):
                _h = self._vis_hide(_vis[1], pad, nb)                #   no positive, and no negative on its footprint (model.ignore_box_mask)
                pad[_h, 0] = np.where(pad[_h, 0] < 1.5, 9.0, 10.0)
            out.append(torch.from_numpy(pad))
            # -1 = "this scene has NO box annotation", so the detector losses
            # can skip it instead of learning "no objects in this domain".
            out.append(torch.tensor(-1 if s in self.nobox else nb,
                                    dtype=torch.int64))
        if self.with_agenttraj:
            # boxes for the 3D det loss + per-instance future offsets
            try:
                z = np.load(os.path.join(self.root, s, f["agent_traj"]))
                ab, an = z["boxes"], int(z["count"])
                at, av = z["traj"], z["tvalid"]
                if self.front_mask is not None and an > 0:
                    x0_, x1_, y0_, y1_, r0_, r1_, c0_, c1_ = self.front_mask
                    _, v_vis_ = self._fov_front(s)
                    rr_ = ((80.0 - ab[:an, 1]) / 0.2).astype(int).clip(0, 799)
                    cc_ = ((50.0 - ab[:an, 2]) / 0.2).astype(int).clip(0, 499)
                    in_rect_ = ((ab[:an, 1] >= x0_) & (ab[:an, 1] <= x1_)
                                & (ab[:an, 2] >= y0_) & (ab[:an, 2] <= y1_))
                    in_fov_ = np.zeros(an, bool)
                    ok_ = in_rect_ & (rr_ >= r0_) & (rr_ < r1_) & (cc_ >= c0_) & (cc_ < c1_)
                    in_fov_[ok_] = v_vis_[rr_[ok_] - r0_, cc_[ok_] - c0_]
                    if os.environ.get("METEOR_FOV_KEEP_OUT") == "1":
                        in_fov_[ok_] = True
                    keep_ = np.where(in_rect_ & in_fov_)[0]
                    ab2 = np.zeros_like(ab); at2 = np.zeros_like(at); av2 = np.zeros_like(av)
                    ab2[:len(keep_)] = ab[keep_]; at2[:len(keep_)] = at[keep_]; av2[:len(keep_)] = av[keep_]
                    ab, at, av, an = ab2, at2, av2, len(keep_)
            except Exception:                 # not extracted yet
                ab = np.zeros((64, 6), np.float32); an = 0
                at = np.zeros((64, 6, 2), np.float32)
                av = np.zeros((64, 6), np.float32)
            if _vis is not None and an > 0:                          # METEOR_SUBSET_VIS: centre not visible at mid height -> ignore box (cls 9 vehicle / 10 VRU:
                _h = self._vis_hide(_vis[1], ab, min(an, len(ab)))   #   build_det_targets / build_traj_targets skip it, boxdet_loss drops the negatives on its
                if len(_h):                                          #   footprint) and no future (tvalid 0 -> traj_loss / stat_loss skip it). The count stays.
                    ab = ab.copy(); av = av.copy()
                    ab[_h, 0] = np.where(ab[_h, 0] < 1.5, 9.0, 10.0); av[_h] = 0
            out.append(torch.from_numpy(ab.astype(np.float32)))
            out.append(torch.tensor(-1 if s in self.nobox else an,
                                    dtype=torch.int64))   # -1 = unannotated
            out.append(torch.from_numpy(at.astype(np.float32)))
            out.append(torch.from_numpy(av.astype(np.float32)))
        if self.with_bbox2d:
            K2 = 96
            try:
                z = np.load(os.path.join(self.root, s, f["bbox2d"]))
                b2, c2 = z["boxes"].astype(np.float32), z["counts"]
            except Exception:                 # not extracted yet -> no boxes
                b2 = np.zeros((len(CAMS), K2, 5), np.float32)
                c2 = np.zeros(len(CAMS), np.uint8)
            if b2.shape[1] != K2:             # normalize old KMAX npz
                p = np.zeros((len(CAMS), K2, 5), np.float32)
                k = min(K2, b2.shape[1])
                p[:, :k] = b2[:, :k]
                b2 = p
                c2 = np.minimum(c2, k)
            if self.img_scale != 1:
                # Layout is (cls, cx, cy, w, h) -- coords are 1:5. [:4] would double
                # the class column and point at channel 18 (real bug, 2026-08-14).
                b2 = b2.copy()
                b2[:, :, 1:5] *= self.img_scale
            if gone:
                c2 = np.array(c2).copy()
                for ci in gone:
                    if ci < len(c2):
                        c2[ci] = 0         # no image -> no 2D boxes to find
            out.append(torch.from_numpy(b2[_si]))
            out.append(torch.from_numpy(np.asarray(c2)[_si].astype(np.int64)))
        if self.with_ego:
            # [18] = wp(12), v0, acc, steer, brake, valid (0 when missing), acc_causal (input; past only)
            _ext = os.environ.get("METEOR_EGO_EXT", "0") == "1"
            _cmd = os.environ.get("METEOR_TURN_CMD", "0") == "1"
            _tp = teacher_paths() if _ext else None                # teacher path: e[44:68] = p12, e[68] = 1 when present
            _nav = os.environ.get("METEOR_NAV_CMD", "0") == "1"   # route instruction: e[69] = side, e[70] = distance (nav_cmd)
            _gp = gprev_table() if _nav else None                  # past frames: e[71] = 1 when stored, e[72:72+D] = g(f-2) - g(f), e[72+D:72+2D] = g(f-5) - g(f)
            _rt = os.environ.get("METEOR_ROUTE_PTS", "0") == "1"   # route points: e[71:83] = 6 points (x, y) / 10, e[83] = 1 when present (route_pts); not together with METEOR_GPREV
            assert not (_rt and _gp is not None), "METEOR_ROUTE_PTS and METEOR_GPREV share e[71:]"
            _tli = os.environ.get("METEOR_TL_IN", "0") == "1"
            assert not (_tli and _gp is not None), "METEOR_TL_IN and METEOR_GPREV: e[71:] is read as the past-frame block"
            e = np.zeros(108 if _tli else 84 if _rt else (72 + 2 * _gp[1].shape[1]) if _gp is not None else 71 if _nav else (69 if _tp is not None else (44 if _cmd else (43 if _ext else 18))), np.float32)
            if s not in self._ego_cache:
                p = os.path.join(self.root, s, "ego_motion.npz")
                try:
                    z = np.load(p)
                    # Keep all keys (2026-09-04). Previously only 6 keys were kept, so
                    # the temporal branch downstream could not find "pose" in the same
                    # cache and, with with_ego, the 3 history slots were always invalid
                    # (all zeros) = temporal fusion got zero input in every E2E round.
                    self._ego_cache[s] = {k: z[k] for k in z.files}
                    # v216 (2026-10-05): METEOR_EGO_WP_FILE=ego_motion_s.npz swaps in the pose-smoothed
                    # trajectory target (bevlane/smooth_ego_gt.py); v0 / acc / valid stay the original ones.
                    _alt = os.environ.get("METEOR_EGO_WP_FILE")
                    if _alt and os.path.exists(os.path.join(self.root, s, _alt)):
                        self._ego_cache[s]["wp"] = np.load(os.path.join(self.root, s, _alt))["wp"]
                    if _cmd and os.path.exists(os.path.join(self.root, s, "turn_cmd.npz")):
                        self._ego_cache[s]["turn_cmd"] = np.load(os.path.join(self.root, s, "turn_cmd.npz"))["cmd"]
                    if _ext and os.path.exists(os.path.join(self.root, s, "ego_motion_6s.npz")):
                        _z6 = np.load(os.path.join(self.root, s, "ego_motion_6s.npz"))
                        self._ego_cache[s]["wp12"], self._ego_cache[s]["valid12"] = _z6["wp12"], _z6["valid12"]
                except Exception:
                    self._ego_cache[s] = None
            z = self._ego_cache[s]
            fi = f["frame"]
            if z is not None and fi < len(z["v0"]):
                wp_ = z["wp"][fi].reshape(6, 2)
                if self.yaw_fix_deg and not _hdmap_scene(s):
                    # Same corrective rotation as the rasters (+deg in the ego plane, same
                    # convention as apply_yaw_fix; straight-wp drift measured -0.16 -> +0.06 m).
                    th_ = np.radians(self.yaw_fix_deg)
                    c_, s_ = np.cos(th_), np.sin(th_)
                    wp_ = np.stack([c_ * wp_[:, 0] - s_ * wp_[:, 1],
                                    s_ * wp_[:, 0] + c_ * wp_[:, 1]], 1)
                e[:12] = wp_.reshape(-1)
                e[12], e[13] = z["v0"][fi], z["acc"][fi]
                e[14], e[15] = z["steer"][fi], z["brake"][fi]
                e[16] = z["valid"][fi]
                e[17] = causal_acc(z, fi)          # causal accel for inputs (e[13] acc looks ahead; target only)
                if self.ego_mask_prefix and s.startswith(self.ego_mask_prefix):
                    e[16] = 0.0        # perception only (excluded from E2E loss)
                if _ext and "wp12" in z and fi < len(z["valid12"]):
                    w12 = z["wp12"][fi].reshape(12, 2)
                    if self.yaw_fix_deg and not _hdmap_scene(s):   # same corrective rotation as the 3 s target above
                        th_ = np.radians(self.yaw_fix_deg); c_, s_ = np.cos(th_), np.sin(th_)
                        w12 = np.stack([c_ * w12[:, 0] - s_ * w12[:, 1], s_ * w12[:, 0] + c_ * w12[:, 1]], 1)
                    e[18:42] = w12.reshape(-1)
                    e[42] = float(z["valid12"][fi]) * e[16]
                if _nav and "pose" in z:
                    e[69], e[70] = nav_cmd(z["pose"], int(fi))
                if _rt and "pose" in z and fi < len(z["pose"]):
                    r12 = route_pts(z["pose"], int(fi)).reshape(6, 2)
                    if self.yaw_fix_deg and not _hdmap_scene(s):   # same corrective rotation as the path targets
                        th_ = np.radians(self.yaw_fix_deg); c_, s_ = np.cos(th_), np.sin(th_)
                        r12 = np.stack([c_ * r12[:, 0] - s_ * r12[:, 1], s_ * r12[:, 0] + c_ * r12[:, 1]], 1)
                    e[71:83] = r12.reshape(-1); e[83] = 1.0
                if _tp is not None and (s, int(fi)) in _tp:
                    t12 = _tp[(s, int(fi))]
                    if self.yaw_fix_deg and not _hdmap_scene(s):
                        th_ = np.radians(self.yaw_fix_deg); c_, s_ = np.cos(th_), np.sin(th_)
                        t12 = np.stack([c_ * t12[:, 0] - s_ * t12[:, 1], s_ * t12[:, 0] + c_ * t12[:, 1]], 1)
                    e[44:68] = t12.reshape(-1); e[68] = e[16]
                if _gp is not None:
                    _i = [_gp[0].get(f"{s}:{int(fi) - _d}") for _d in (0, 2, 5)]
                    if None not in _i:
                        _D = _gp[1].shape[1]; _g0 = np.asarray(_gp[1][_i[0]], np.float32)
                        e[71] = 1.0; e[72:72 + _D] = np.asarray(_gp[1][_i[1]], np.float32) - _g0; e[72 + _D:72 + 2 * _D] = np.asarray(_gp[1][_i[2]], np.float32) - _g0
                if _cmd and "turn_cmd" in z and fi < len(z["turn_cmd"]):
                    e[43] = float(z["turn_cmd"][fi])
            if _tli:                                               # independent of ego_motion.npz (filled also when the ego record is missing)
                _tv = tl_in_vec(self.root, s)
                if _tv is not None and 0 <= int(f["frame"]) < len(_tv):
                    e[84:108] = _tv[int(f["frame"])]
            out.append(torch.from_numpy(e))
        if self.with_occ:
            try:
                oc = np.load(os.path.join(self.root, s, f["occ"]))["occ"]
            except Exception:                 # not extracted yet -> all ignore
                oc = np.full((16,) + tuple(int(v) for v in os.environ.get("METEOR_OCC_SHAPE", "200,200").split(",")), 255, np.uint8)
            if _vis is not None and oc.shape[-2:] == (200, 200):     # METEOR_SUBSET_VIS: OCC cell (r, c) = x 40 - 0.4 r, y 40 - 0.4 c (extract_occ.py) = BEV 0.4 m
                oc = oc.copy(); oc[:, ~_vis[2][100:300, 25:225]] = 255   #   cell (100 + r, 25 + c); a column whose ground is not visible -> unknown at every height
            out.append(torch.from_numpy(oc.astype(np.int64)))
        if self.with_tl:
            # [1] int64 state: 0 none / 1 green / 2 yellow / 3 red; 255 = no GT
            t = 255
            if s not in self._tl_cache:
                try:
                    self._tl_cache[s] = np.load(
                        os.path.join(self.root, s, "tl_state.npz"))["label"]
                except Exception:
                    self._tl_cache[s] = None
            z = self._tl_cache[s]
            fi = f["frame"]
            if z is not None and fi < len(z):
                t = int(z[fi])
            out.append(torch.tensor(t, dtype=torch.int64))
        if self.with_risk:
            # [400,250] float32 risk in [0,1]; all -1 when not extracted yet
            r = np.full((400, 250), -1.0, np.float32)
            try:
                z = np.load(os.path.join(self.root, s, "risk_map.npz"))
                arr = z["risk"]
                fi = f["frame"]
                if fi < len(arr):
                    r = arr[fi].astype(np.float32) / 255.0
            except Exception:
                pass
            if _vis is not None:                                     # METEOR_SUBSET_VIS: -1 = no label (the risk loss uses r >= 0)
                r = r.copy(); r[~_vis[2]] = -1.0
            out.append(torch.from_numpy(r))
        if self.with_lanegraph:
            # pts [24,12,2], cls [24] (255 empty), n, adj [24,24]
            lp = np.zeros((24, 12, 2), np.float32)
            lc = np.full(24, 255, np.int64)
            ln = 0
            la = np.zeros((24, 24), np.float32)
            try:
                z = np.load(os.path.join(self.root, s, "lanegraph.npz"))
                fi = f["frame"]
                if fi < len(z["n"]):
                    lp = z["pts"][fi].astype(np.float32)
                    lc = z["cls"][fi].astype(np.int64)
                    ln = int(z["n"][fi])
                    la = z["adj"][fi].astype(np.float32)
            except Exception:
                pass
            out.append(torch.from_numpy(lp))
            out.append(torch.from_numpy(lc))
            out.append(torch.tensor(ln, dtype=torch.int64))
            out.append(torch.from_numpy(la))
        if self.with_unknown:
            UKM = 64
            uc = np.zeros((UKM, 2), np.float32)
            un = 0
            if s not in self._unk_cache:
                try:
                    z = np.load(os.path.join(self.root, s, "unknown_obj.npz"))
                    self._unk_cache[s] = (z["centers"], z["n"],
                                          z["n_ign"] if "n_ign" in z
                                          else None)
                except Exception:
                    self._unk_cache[s] = None
            z = self._unk_cache[s]
            fi = f["frame"]
            if z is not None and fi < len(z[1]):
                c = z[0][fi].astype(np.float32)     # KMAX 32 (old) or 64
                k = min(len(c), UKM)
                uc[:k] = c[:k]
                nv = min(int(z[1][fi]), k)
                ni = min(int(z[2][fi]), k - nv) if z[2] is not None else 0
                # packed: low byte = positives, high byte = ignore entries
                # that follow them in uc (occluded blobs, v3 GT)
                if _vis is not None and nv > 0:                      # METEOR_SUBSET_VIS: positives with an invisible centre join the ignore entries
                    _ok = np.ones(nv, bool)                          #   that follow the positives (unk_loss: ignore disk, no negative loss)
                    _r = np.floor((80.0 - uc[:nv, 0]) / 0.2).astype(np.int64); _c = np.floor((50.0 - uc[:nv, 1]) / 0.2).astype(np.int64)
                    _in = (_r >= 0) & (_r < 800) & (_c >= 0) & (_c < 500)
                    _ok[_in] = _vis[1][_r[_in], _c[_in]]
                    if not _ok.all():
                        uc[:nv + ni] = np.concatenate([uc[:nv][_ok], uc[:nv][~_ok], uc[nv:nv + ni]])
                        ni = min(ni + int((~_ok).sum()), 255); nv = int(_ok.sum())
                un = nv + (ni << 8)
            out.append(torch.from_numpy(uc))
            out.append(torch.tensor(un, dtype=torch.int64))
        if self.with_unknown_v2:
            # dense small-obstacle occupancy mask [400,250] (LiDAR-accumulated
            # unknown - known-box residual); -1 sentinel = no GT for this
            # frame. unknown_v3 adds per-cell code 2 = camera-occluded ->
            # mapped to -1 (don't-care) here so loss/eval skip those cells.
            um = np.full((400, 250), -1.0, np.float32)
            p_ = f.get(self.unk2_key) or f.get("unknown_v2")
            if p_:
                try:
                    um = np.load(os.path.join(self.root, s, p_)
                                 )["mask"].astype(np.float32)
                    um[um == 2.0] = -1.0
                except Exception:
                    pass
            if _vis is not None and um.shape == (400, 250):          # METEOR_SUBSET_VIS: -1 = don't care (unk_dense_loss uses mask >= 0)
                um = um.copy(); um[~_vis[2]] = -1.0
            out.append(torch.from_numpy(um))
        if self.with_lidarbev:
            lb = np.zeros((4, 400, 250), np.float32)
            p_ = f.get("lidar_bev")
            if p_:
                try:
                    lb = np.load(os.path.join(self.root, s, p_)
                                 )["lb"].astype(np.float32)
                except Exception:
                    pass
            if os.environ.get("METEOR_RADAR_ROOT"):     # radar fusion: 6 radar channels after the LiDAR raster (bevlane/radar_bev.py)
                from bevlane import radar_bev as _RB
                lb = np.concatenate([lb, _RB.load(s, f["frame"])], 0)
            out.append(torch.from_numpy(lb))
        if self.with_sdmap:
            # OSM SD-map prior [4,400,250] (road/centerline/inters/cross);
            # zeros when the scene has no GNSS/OSM raster (= prior off)
            sd = np.zeros((4, 400, 250), np.float32)
            p_ = f.get("sdmap")
            if p_:
                try:
                    sd = np.load(os.path.join(self.root, s, p_)
                                 )["sd"].astype(np.float32)
                except Exception:
                    pass
            out.append(torch.from_numpy(sd))
        if self.with_tlin:
            # per-camera BOX-LEVEL traffic-light raster [8,7,27,48]:
            # [red,yel,grn,is_ped,is_arrow,sin,cos] painted in each bbox.
            # zeros = recognizer off (bit-equal to no-input in v47).
            tlr = np.zeros((self.n_cams, 7, 27, 48), np.float32)
            p_ = f.get("tl")
            if p_:
                try:
                    bx = np.load(os.path.join(self.root, s, p_))["boxes"]
                    for b in bx:
                        ci = int(b[0])
                        if not 0 <= ci < 8:
                            continue
                        if self.cam_sel is not None:
                            if ci not in self.cam_sel:
                                continue
                            ci = self.cam_sel.index(ci)
                        x1 = int(np.clip(b[1] * 48, 0, 47))
                        x2 = int(np.clip(b[3] * 48, 0, 47)) + 1
                        y1 = int(np.clip(b[2] * 27, 0, 26))
                        y2 = int(np.clip(b[4] * 27, 0, 26)) + 1
                        for ch in range(7):
                            v = float(b[5 + ch])
                            if v != 0.0:
                                tlr[ci, ch, y1:y2, x1:x2] = v
                except Exception:
                    pass
            out.append(torch.from_numpy(tlr))
        if self.with_temporal and self.temporal_hist > 0:
            # v29 memory queue: N history frames at fi-2, fi-6, fi-14
            HN = self.temporal_hist
            OFFS = (2, 6, 14)[:HN]
            himgs = np.zeros((HN, self.n_cams, 3, 432, 768), np.float32)
            hrel = np.zeros((HN, 3), np.float32)
            hval = np.zeros(HN, np.float32)
            if s not in self._ego_cache:
                try:
                    z = np.load(os.path.join(self.root, s, "ego_motion.npz"))
                    self._ego_cache[s] = {k: z[k] for k in z.files}
                    # v216 (2026-10-05): METEOR_EGO_WP_FILE=ego_motion_s.npz swaps in the pose-smoothed
                    # trajectory target (bevlane/smooth_ego_gt.py); v0 / acc / valid stay the original ones.
                    _alt = os.environ.get("METEOR_EGO_WP_FILE")
                    if _alt and os.path.exists(os.path.join(self.root, s, _alt)):
                        self._ego_cache[s]["wp"] = np.load(os.path.join(self.root, s, _alt))["wp"]
                except Exception:
                    self._ego_cache[s] = None
            z = self._ego_cache[s]
            if os.environ.get("METEOR_ZERO_HIST", "0") == "1":
                # Pin history to zero for comparable evaluation (2026-09-04). All rounds
                # before the fix trained/validated with zero history, so evaluations compared
                # against old numbers (Okinawa holdout / dummy gating runs) set this.
                z = None
            if z is not None and "pose" not in z:      # legacy cache fallback
                try:
                    _z = np.load(os.path.join(self.root, s, "ego_motion.npz"))
                    z = self._ego_cache[s] = {k: _z[k] for k in _z.files}
                except Exception:
                    pass
            if z is not None and "pose" in z and f["frame"] < len(z["pose"]):
                pc_ = z["pose"][f["frame"]]
                for hi, off in enumerate(OFFS):
                    fp = self._byfi.get(s, {}).get(f["frame"] - off)
                    if fp is None or fp["frame"] >= len(z["pose"]):
                        continue
                    pp_ = z["pose"][fp["frame"]]
                    if abs(pc_).sum() == 0 or abs(pp_).sum() == 0:
                        continue
                    ok = True
                    tmp = []
                    _gone = set(self.absent.get(s, ()))
                    for ci, c in enumerate(CAMS[:self.n_cams]):
                        # Missing camera on 7-camera vehicles -> zero image, as in the main path
                        # (2026-09-04: previously imread("_") failed -> whole history
                        # slot invalid + a flood of OpenCV WARNs).
                        if ci in _gone or c not in fp["imgs"]:
                            tmp.append(np.zeros((3, 432, 768), np.float32))
                            continue
                        im = cv2.imread(os.path.join(self.root, s,
                                                     fp["imgs"][c]))
                        if im is None:
                            ok = False
                            break
                        im = im[:, :, ::-1].astype(np.float32) / 255.0
                        tmp.append(((im - MEAN) / STD).transpose(2, 0, 1))
                    if not ok:
                        continue
                    himgs[hi] = np.stack(tmp)
                    dy = float(pc_[2] - pp_[2])
                    cp, sp = np.cos(pp_[2]), np.sin(pp_[2])
                    dx0, dy0 = pc_[0] - pp_[0], pc_[1] - pp_[1]
                    hrel[hi] = (cp * dx0 + sp * dy0,
                                -sp * dx0 + cp * dy0, dy)
                    hval[hi] = 1.0
            out.append(torch.from_numpy(np.ascontiguousarray(himgs)))
            out.append(torch.from_numpy(hrel))
            out.append(torch.from_numpy(hval))
        elif self.with_temporal:
            # previous frame (0.4 s back): images + relative 2D pose
            pimgs = np.zeros((self.n_cams, 3, 432, 768), np.float32)
            rel = np.zeros(3, np.float32)
            pv = np.zeros(1, np.float32)
            fp = self._byfi.get(s, {}).get(f["frame"] - 2)
            if s not in self._ego_cache:
                try:
                    z = np.load(os.path.join(self.root, s, "ego_motion.npz"))
                    self._ego_cache[s] = {k: z[k] for k in z.files}
                    # v216 (2026-10-05): METEOR_EGO_WP_FILE=ego_motion_s.npz swaps in the pose-smoothed
                    # trajectory target (bevlane/smooth_ego_gt.py); v0 / acc / valid stay the original ones.
                    _alt = os.environ.get("METEOR_EGO_WP_FILE")
                    if _alt and os.path.exists(os.path.join(self.root, s, _alt)):
                        self._ego_cache[s]["wp"] = np.load(os.path.join(self.root, s, _alt))["wp"]
                except Exception:
                    self._ego_cache[s] = None
            z = self._ego_cache[s]
            if fp is not None and z is not None and "pose" in z                     and f["frame"] < len(z["pose"]):
                ok = True
                tmp = []
                for c in CAMS:
                    im = cv2.imread(os.path.join(self.root, s,
                                                 fp["imgs"].get(c, "_")))
                    if im is None:
                        ok = False
                        break
                    im = im[:, :, ::-1].astype(np.float32) / 255.0
                    tmp.append(((im - MEAN) / STD).transpose(2, 0, 1))
                pc_, pp_ = z["pose"][f["frame"]], z["pose"][fp["frame"]]
                if ok and (abs(pc_).sum() > 0) and (abs(pp_).sum() > 0):
                    pimgs = np.stack(tmp)
                    dy = float(pc_[2] - pp_[2])
                    cp, sp = np.cos(pp_[2]), np.sin(pp_[2])
                    dx0, dy0 = pc_[0] - pp_[0], pc_[1] - pp_[1]
                    rel[:] = (cp * dx0 + sp * dy0,
                              -sp * dx0 + cp * dy0, dy)
                    pv[0] = 1.0
            out.append(torch.from_numpy(np.ascontiguousarray(pimgs)))
            out.append(torch.from_numpy(rel))
            out.append(torch.from_numpy(pv))
        if os.environ.get("METEOR_KD_TEACHER"):
            kd_ = _kd_teacher(os.environ["METEOR_KD_TEACHER"], s, int(f["frame"]), self.__dict__.setdefault("_kd_cache", {}))
            vis_ = torch.zeros(1, 200, 128)
            if self.front_mask is not None:
                _, v_ = self._fov_front(s)
                v2 = v_[: v_.shape[0] // 2 * 2, : v_.shape[1] // 2 * 2].reshape(v_.shape[0] // 2, 2, v_.shape[1] // 2, 2).any(3).any(1)
                vis_[0, :min(200, v2.shape[0]), 1:1 + min(127, v2.shape[1])] = torch.from_numpy(v2[:200, :127].astype(np.float32))
            else:
                vis_[:] = 1.0
            out.extend([torch.cat([kd_[0], vis_]), kd_[1]])
        if rmap_env("", "0") == "1":   # route / map conditioning inputs (last 2 items: hist [32|256], ras [10,200,125])
            out.extend(rmap_inputs(self.root, s, f, self.__dict__.setdefault("_rm_cache", {})))
        # clone -> each tensor owns fresh, resizable storage (from_numpy storage
        # is not resizable, which breaks the shared-memory DataLoader collate)
        return tuple(t.clone() for t in out)
