"""Side inputs of METEOR2, as the training loader builds them (bevlane/dataset.py).

Kept free of torch, so the policy environment does not need the training one.
"""
from __future__ import annotations

import numpy as np

ROUTE_D = (5.0, 10.0, 15.0, 20.0, 30.0, 50.0)     # dataset.ROUTE_D
HIST_STEP_S = 0.5
ACC_WINDOW_S = 0.4


def _wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def ego_history(t_s, xyyaw, now_s) -> np.ndarray:
    """``ego_hist`` [32] (dataset.rmap_inputs): 8 rows of 0.5 s, newest first, each
    (speed / 10, accel / 3, yaw rate / 0.5, curvature / 0.1). Rows without history are zeros."""
    hist = np.zeros((8, 4), np.float32)
    t = np.asarray(t_s, np.float64)
    if len(t) < 2:
        return hist.reshape(-1)
    p = np.asarray(xyyaw, np.float64)
    q = now_s - HIST_STEP_S * np.arange(10)
    have = (q >= t[0] - 1e-6) & (q <= t[-1] + 1e-6)
    pose = np.stack([np.interp(q, t, p[:, 0]), np.interp(q, t, p[:, 1]), np.interp(q, t, np.unwrap(p[:, 2]))], 1)
    vel = [None] * 9
    for k in range(9):
        if have[k] and have[k + 1]:
            vel[k] = (np.hypot(*(pose[k, :2] - pose[k + 1, :2])) / HIST_STEP_S,
                      float(_wrap(pose[k, 2] - pose[k + 1, 2])) / HIST_STEP_S)
    for k in range(8):
        if vel[k] is None:
            continue
        sp, yr = vel[k]
        ac = (sp - vel[k + 1][0]) / HIST_STEP_S if vel[k + 1] is not None else 0.0
        hist[k] = (sp / 10.0, np.clip(ac, -8, 8) / 3.0, np.clip(yr, -2, 2) / 0.5,
                   np.clip(yr / max(sp, 0.1), -0.5, 0.5) / 0.1)
    return hist.reshape(-1)


def causal_acc(t_s, speed, now_s) -> float:
    """``acc`` (dataset.causal_acc): backward difference of the speed over the last 0.4 s."""
    t = np.asarray(t_s, np.float64)
    if len(t) < 2 or now_s - ACC_WINDOW_S < t[0] - 1e-6:
        return 0.0
    v1, v0 = np.interp([now_s, now_s - ACC_WINDOW_S], t, np.asarray(speed, np.float64))
    return float(np.clip((v1 - v0) / ACC_WINDOW_S, -8.0, 8.0))


def route_input(route_xy) -> np.ndarray:
    """``route`` [13] (dataset.route_pts + flag): points at ROUTE_D metres of arc length ahead / 10, flag 1.

    ``route_xy`` is the lane-centre route in the rig frame. Arc length counts from the rig's projection
    onto it; past its end the route goes on straight. All zeros when there is no usable route.
    """
    out = np.zeros(13, np.float32)
    r = np.asarray(route_xy, np.float64).reshape(-1, np.shape(route_xy)[-1] if np.size(route_xy) else 2)[:, :2]
    if len(r) > 1:
        r = r[np.r_[True, np.linalg.norm(np.diff(r, axis=0), axis=1) > 0.05]]
    if len(r) < 2:
        return out
    seg = np.diff(r, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    s = np.r_[0.0, np.cumsum(ln)]
    f = np.clip(-(r[:-1] * seg).sum(1) / ln ** 2, 0.0, 1.0)             # the rig is the origin
    j = int(np.argmin(np.linalg.norm(r[:-1] + f[:, None] * seg, axis=1)))
    d = s[j] + f[j] * ln[j] + np.asarray(ROUTE_D)
    u = seg[-1] / ln[-1]
    over = np.maximum(d - s[-1], 0.0)[:, None]
    pts = np.stack([np.interp(d, s, r[:, 0]), np.interp(d, s, r[:, 1])], 1) + over * u
    out[:12] = (pts / 10.0).reshape(-1)
    out[12] = 1.0
    return out


def dense_path(wp, step_s=0.1, wp_step_s=0.5):
    """(t [N], xy [N, 2], yaw [N]) of the plan at ``step_s``, from the waypoints at 0.5 s and the rig origin.

    Shape-preserving cubic: a plan that stops does not overshoot or roll back between waypoints.
    The heading is the path tangent, held where the plan stands still.
    """
    from scipy.interpolate import PchipInterpolator

    wp = np.asarray(wp, np.float64).reshape(-1, 2)
    tw = wp_step_s * np.arange(len(wp) + 1)
    f = PchipInterpolator(tw, np.vstack([np.zeros(2), wp]), axis=0)
    t = np.linspace(step_s, tw[-1], int(round(tw[-1] / step_s)))
    v = f.derivative()(t)
    yaw = np.zeros(len(t))
    last = 0.0
    for i in range(len(t)):
        if np.hypot(*v[i]) > 0.3 and v[i, 0] > 0:                   # slower than this the tangent is noise
            last = float(np.arctan2(v[i, 1], v[i, 0]))
        yaw[i] = last
    return t, f(t), yaw
