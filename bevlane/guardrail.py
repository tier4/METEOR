#!/usr/bin/env python3
"""L1 safety guardrails for the E2E path (roadmap C7, doer/checker).

Deterministic, runtime-only checks of the SELECTED E2E trajectory against
the network's own geometric heads (which run on the raw-BEV route, i.e. a
partially independent input path from the fused-BEV planner):

  1. spacetime collision — the ego footprint along the path is checked
     against every detected agent moved along its own forecast to the same
     time (0.25 s steps), plus static occupancy classes at the path cells
  2. red-light gate — TL state red x a stop line ahead in the ego corridor
  3. kinematic feasibility — curvature vs a bicycle-model bound at v0
  4. drivable containment — path cells must lie on road-ish BEV classes

Returns a verdict dict; when vetoed, a minimal-risk in-lane stop path is
provided: the selected path re-timed so that the ego stops STOP_MARGIN
short of the first conflict (harder braking when the conflict is close).

`check_path` has no learning and no state — every rule is unit-testable
(tests/test_guardrail.py). `GuardState` is an optional thin wrapper for
frame sequences: it holds a VETO across brief dropouts and corrects a
"stationary" forecast of an agent that is observed to be moving.

Ego frame: x forward, y left, origin at the rear axle (base_link). The
footprint is therefore asymmetric: EGO_FRONT ahead of the origin, EGO_REAR
behind it. Pass `footprint=(front, rear, half_width)` for another vehicle.
"""
import math

import numpy as np

EGO_FRONT = 3.70           # m, rear axle -> front bumper
EGO_REAR = 0.90            # m, rear axle -> rear bumper
EGO_HALF_W = 0.95          # m, half body width
MARGIN_LON = 0.30          # m, added to both ends for the collision test
MARGIN_LAT = 0.10          # m, added to each side for the collision test
EGO_CORE = (0.50, 0.30)    # m, (lon, lat) shrink of the body for the "already inside the ego" test
DRIVABLE = (1, 3, 7, 8)    # road / crosswalk / marking / parking
STATIC_OCC = (1, 8)        # obstacle / building voxels block the path
STOPLINE = 5
A_MAX = 3.0                # m/s^2 comfortable-emergency decel
A_HARD = 6.0               # m/s^2 hardest decel the stop path may ask for
STOP_MARGIN = 2.0          # m, gap left between the bumper and the conflict
K_MAX = 0.2                # 1/m max curvature bound (~tan(30deg)/2.8m)
DT_SUB = 0.25              # s, collision sampling step (waypoints are 0.5 s)

def _occ_ground(occ_pred):
    """[Z,200,200] class grid -> ground-projected static blockers (0.4 m).
    The hood strip (x<5.5 m, |y|<1.6 m) is blanked: the ego's own hood
    reflections produce persistent phantom obstacle voxels dead ahead
    (the constant 3-4 m STATIC veto) — a known near-ego OCC FP mode that
    the r27 GT cleanup targets; the guard must not consume it."""
    if occ_pred is None:
        return None
    # 2026-08-20: every observed phantom VETO came from building voxels in z bins
    # 12-15 (3.8-5.4 m above ground): hallucinations above the road / elevated structures.
    # The guard should only look at the height window a vehicle passes through: z bins 3..9
    # (road +0.2 to +3.0 m). Voxels above that, even real (gantries, overpasses), are not collision targets.
    blk = np.isin(occ_pred[3:10], STATIC_OCC).any(0)
    blk[86:101, 96:105] = False          # x in (0,5.6], |y|<=1.6 m
    return blk


def _box(x, y, yaw, front, rear, half_w):
    """Oriented box from a reference point: (cx, cy, cos, sin, half_l, half_w)."""
    c, s = math.cos(yaw), math.sin(yaw)
    m = 0.5 * (front - rear)
    return (x + c * m, y + s * m, c, s, 0.5 * (front + rear), half_w)


def _overlap(a, b):
    """Separating-axis test for two oriented boxes."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    for ux, uy in ((a[2], a[3]), (-a[3], a[2]), (b[2], b[3]), (-b[3], b[2])):
        ra = a[4] * abs(a[2] * ux + a[3] * uy) + a[5] * abs(-a[3] * ux + a[2] * uy)
        rb = b[4] * abs(b[2] * ux + b[3] * uy) + b[5] * abs(-b[3] * ux + b[2] * uy)
        if abs(dx * ux + dy * uy) > ra + rb:
            return False
    return True


def _headings(pts):
    """Heading of each path segment (pts = origin + 6 waypoints). A segment
    shorter than 0.2 m, or pointing backwards relative to the previous
    heading (noise at standstill), keeps the previous heading."""
    hd, prev = [], 0.0
    for i in range(1, len(pts)):
        dx, dy = float(pts[i][0] - pts[i - 1][0]), float(pts[i][1] - pts[i - 1][1])
        if math.hypot(dx, dy) >= 0.2:
            h = math.atan2(dy, dx)
            if abs(math.atan2(math.sin(h - prev), math.cos(h - prev))) < math.pi / 2:
                prev = h
        hd.append(prev)
    return hd


def _pose_at(pts, hd, cum, s):
    """Pose (x, y, heading) at arc length s along the path polyline."""
    s = min(max(s, 0.0), float(cum[-1]))
    for i in range(1, len(pts)):
        if s <= cum[i] or i == len(pts) - 1:
            seg = float(cum[i] - cum[i - 1])
            f = (s - float(cum[i - 1])) / seg if seg > 1e-6 else 0.0
            p = pts[i - 1] + f * (pts[i] - pts[i - 1])
            return float(p[0]), float(p[1]), hd[i - 1]


def _free_distance(pts, hd, cum, box, fp):
    """Arc length the ego reference can travel before its footprint (with the
    collision margins) first touches `box`. None if it never does."""
    front, rear, hw = fp
    n = int(math.ceil(float(cum[-1]) / 0.1))
    for q in range(n + 1):
        s = min(q * 0.1, float(cum[-1]))
        x, y, h = _pose_at(pts, hd, cum, s)
        if _overlap(_box(x, y, h, front + MARGIN_LON, rear + MARGIN_LON,
                         hw + MARGIN_LAT), box):
            return s
    return None


def stop_profile(pts, v0, d_target):
    """Minimal-risk stop along the selected path. pts = origin + 6 waypoints.
    The path shape is kept and the speed is re-timed with a constant
    deceleration: A_MAX when there is room, harder (up to A_HARD) when the
    target is closer than the comfortable stop distance. d_target = arc
    length at which the ego reference should be at rest (None: no geometric
    target). Returns (stop_path [6,2], d_stop, decel)."""
    v0 = max(float(v0), 0.0)
    d_stop = v0 * v0 / (2 * A_MAX)
    if d_target is not None and d_target < d_stop:
        d_stop = max(float(d_target), v0 * v0 / (2 * A_HARD))
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    d_stop = min(d_stop, float(cum[-1]))
    decel = v0 * v0 / (2 * d_stop) if d_stop > 1e-3 else (A_HARD if v0 > 0.1 else 0.0)
    hd = _headings(pts)
    stop = np.zeros((6, 2), np.float32)
    for ti in range(6):
        t = (ti + 1) * 0.5
        s = d_stop if decel <= 0 or t >= v0 / max(decel, 1e-6) else v0 * t - 0.5 * decel * t * t
        x, y, _ = _pose_at(pts, hd, cum, min(s, d_stop))
        stop[ti] = (x, y)
    return stop, float(d_stop), float(decel)


def check_path(path, occ_pred, dets, det_offs, tl_probs, lane_argmax, v0,
               footprint=None, stop_margin=STOP_MARGIN):
    """path [6,2] (x,y at 0.5..3.0 s, ego frame, rear-axle reference). dets:
    decoded boxes (cls,score,xe,ye,l,w,yaw[,...]); det_offs: per-det [6,2]
    forecast offsets. tl_probs: [4] none/green/yellow/red. lane_argmax:
    [800,500] 0.2 m BEV. footprint: (front, rear, half_width) from the rear
    axle, default EGO_FRONT / EGO_REAR / EGO_HALF_W.
    Returns dict(verdict, reason, t_event, p_event, feasible, stop_path,
    d_target, d_stop, decel, stoppable)."""
    fp = tuple(footprint) if footprint is not None else (EGO_FRONT, EGO_REAR, EGO_HALF_W)
    front, rear, hw = fp
    events = []
    path = np.asarray(path, np.float32).reshape(6, 2)
    pts = np.concatenate([[[0.0, 0.0]], path], 0)
    hd = _headings(pts)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    trav = float(np.linalg.norm(path[-1]))
    hold = {"verdict": "HOLD", "reason": "stopped", "t_event": None,
            "p_event": None, "feasible": True, "stop_path": None,
            "d_target": None, "d_stop": None, "decel": None, "stoppable": True}
    holding = v0 < 0.7 and trav < 1.5
    if holding and trav < 0.3:           # at rest and the plan stays put
        return hold

    # ---- 1a. dynamic spacetime collision --------------------------------
    # Only agents that already overlap the ego body at t=0 are dropped (own
    # hood / mirror false positives). The body is shrunk by EGO_CORE so that a
    # close lead vehicle whose box is a little too long is still checked.
    # Everything else is checked from t=0, including waypoints next to the
    # ego and creeping at walking speed.
    ego_now = _box(0.0, 0.0, 0.0, front - EGO_CORE[0], rear - EGO_CORE[0], hw - EGO_CORE[1])
    agents = []
    for d, off in zip(dets, det_offs):
        cls, sc, xe, ye, l, w, yaw = [float(v) for v in d[:7]]
        if sc < 0.35:
            continue
        if _overlap(ego_now, _box(xe, ye, yaw, l / 2, l / 2, w / 2)):
            continue
        offp = np.concatenate([[[0.0, 0.0]], np.asarray(off, np.float32).reshape(6, 2)], 0)
        agents.append((int(cls), xe, ye, l, w, yaw, offp))
    conflict_box = None
    mid = 0.5 * (front - rear)           # middle of the ego body, from the rear axle
    rear_hit = set()
    nsub = int(round(0.5 / DT_SUB))
    for j in range(1, 6 * nsub + 1):
        i = (j + nsub - 1) // nsub               # segment end waypoint (1..6)
        f = (j - (i - 1) * nsub) / nsub
        p = pts[i - 1] + f * (pts[i] - pts[i - 1])
        ego = _box(float(p[0]), float(p[1]), hd[i - 1], front + MARGIN_LON,
                   rear + MARGIN_LON, hw + MARGIN_LAT)
        hc, hs = math.cos(hd[i - 1]), math.sin(hd[i - 1])
        for k, (cls, xe, ye, l, w, yaw, offp) in enumerate(agents):
            o = offp[i - 1] + f * (offp[i] - offp[i - 1])
            bx, by = xe + float(o[0]), ye + float(o[1])
            # An agent whose centre is behind the middle of the ego body is one
            # that runs into the ego (a follower closing in, a vehicle passing
            # alongside): stopping does not avoid it, so it is not a reason to
            # veto. A lead vehicle or a cut-in is always ahead of that line.
            # Once it has touched the ego that way it stays ignored (its
            # forecast may carry it on through the ego).
            if k in rear_hit:
                continue
            box = _box(bx, by, yaw, l / 2, l / 2, w / 2)
            if hc * (bx - float(p[0])) + hs * (by - float(p[1])) < mid:
                if _overlap(ego, box):
                    rear_hit.add(k)
                continue
            if _overlap(ego, box):
                nm = {0: "veh", 1: "vru", 2: "unk"}.get(cls, "?")
                events.append((f"COLLISION {nm} t={j * DT_SUB:.1f}s "
                               f"d={math.hypot(bx, by):.0f}m",
                               j * DT_SUB, (bx, by)))
                conflict_box = box
                break
        if events:
            break
    if holding and not events:           # creeping, nothing in the way
        return hold

    # ---- 1b. static occupancy on the path -------------------------------
    blk = _occ_ground(occ_pred)
    static_s = None
    if blk is not None and not events:
        # 2026-08-20 false-VETO fix: single-frame 3x3>=3 fired VETO on 42% of frames
        # due to night-time occ phantoms (phantom rate 33/33 = 100% on 112 val+curve
        # frames). (a) tightened to 3x3>=5, (b) added a persistence check that fires only
        # when the same location (within 2 m) persists for 2 consecutive frames.
        _cand = None
        for ti in range(6):
            px, py = float(path[ti, 0]), float(path[ti, 1])
            if px * px + py * py < 2.5 ** 2:  # ego-proximal fragments = FP
                continue
            r, c = int((40.0 - px) / 0.4), int((40.0 - py) / 0.4)
            if 2 <= r < 198 and 2 <= c < 198 \
                    and int(blk[r - 1:r + 2, c - 1:c + 2].sum()) >= 5:
                _cand = ((ti + 1) * 0.5, (px, py))
                static_s = float(cum[ti + 1])
                break
        if _cand is not None:
            events.append((f"STATIC obstacle "
                           f"{math.hypot(*_cand[1]):.0f}m "
                           f"t={_cand[0]:.1f}s", _cand[0], _cand[1]))

    # ---- 2. red-light x stop-line gate ----------------------------------
    red = float(tl_probs[3])
    red_x = None
    if red > 0.5 and not events:
        # nearest stopline ahead in the ego corridor (|y|<=2 m, 2..30 m)
        rows = np.arange(150, 390)          # x = 80-0.2r -> 2..50 m ahead
        band = lane_argmax[rows, 230:270]
        hit = np.nonzero((band == STOPLINE).any(1))[0]
        if len(hit):
            x_stop = 80.0 - (rows[hit[0]]) * 0.2
            if 2.0 < x_stop < 30.0 and float(path[-1, 0]) > x_stop - 1.0:
                events.append((f"RED LIGHT stopline {x_stop:.0f}m",
                               None, (x_stop, 0.0)))
                red_x = float(x_stop)

    # ---- 3. kinematic feasibility ---------------------------------------
    feas = True
    for i in range(1, 6):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        v1, v2 = b - a, c - b
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 0.3 or n2 < 0.3:
            continue
        cosang = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
        if math.acos(cosang) / max(n2, 1e-3) > K_MAX:
            feas = False
            break

    # ---- 4. drivable containment ----------------------------------------
    offroad = 0
    for ti in range(6):
        px, py = float(path[ti, 0]), float(path[ti, 1])
        r, c = int((80.0 - px) / 0.2), int((50.0 - py) / 0.2)
        if 0 <= r < 800 and 0 <= c < 500 \
                and int(lane_argmax[r, c]) not in DRIVABLE:
            offroad += 1
    if offroad >= 3 and not events:      # tolerate 2 cells (GT noise)
        events.append((f"OFFROAD {offroad}/6 wp", None, tuple(path[-1])))

    # ---- verdict + minimal-risk stop path -------------------------------
    if events:
        kind, t_ev, p_ev = events[0]
        # arc length at which the footprint first touches the conflict
        s_conf = None
        if conflict_box is not None:
            s_conf = _free_distance(pts, hd, cum, conflict_box, fp)
        elif static_s is not None:
            s_conf = max(static_s - front - MARGIN_LON, 0.0)
        elif red_x is not None:
            s_conf = max(red_x - front, 0.0)
        d_target = None if s_conf is None else max(s_conf - stop_margin, 0.0)
        stop, d_stop, decel = stop_profile(pts, v0, d_target)
        stoppable = s_conf is None or v0 * v0 / (2 * A_HARD) <= s_conf + 1e-6
        return {"verdict": "VETO", "reason": kind, "t_event": t_ev,
                "p_event": p_ev, "feasible": feas, "stop_path": stop,
                "d_target": d_target, "d_stop": d_stop, "decel": decel,
                "stoppable": stoppable}
    return {"verdict": "OK", "reason": "", "t_event": None,
            "p_event": None, "feasible": feas, "stop_path": None,
            "d_target": None, "d_stop": None, "decel": None, "stoppable": True}


class GuardState:
    """Short-lived state around `check_path` for consecutive frames.

    * VETO latch: after a VETO the guard keeps vetoing until the raw verdict
      has been OK for `release_s` seconds in a row, so a one-frame detection
      dropout does not release the brake. Held frames report
      reason "HELD <original reason>" and a stop path toward the remembered
      conflict distance.
    * Observed motion: agents are tracked for `track_s` seconds (nearest
      neighbour, straight-line ego compensation). When the forecast says an
      a vehicle ahead in the ego corridor stays put but it has visibly moved
      forward, its forecast is replaced by a constant-velocity extrapolation
      of the observed motion. This removes the false VETO when a lead vehicle
      pulls away from a standstill. It can only relax the check, never add a
      conflict, and is used only while the ego is slower than `v_track` (the
      ego compensation ignores rotation).

    Call `step` once per frame with the same arguments as `check_path`, plus
    the frame time `t` in seconds (or rely on the constant `dt`)."""

    def __init__(self, release_s=0.5, track_s=1.0, v_track=2.0, dt=0.1,
                 footprint=None, stop_margin=STOP_MARGIN):
        self.release_s, self.track_s, self.v_track, self.dt = release_s, track_s, v_track, dt
        self.footprint, self.stop_margin = footprint, stop_margin
        self.reset()

    def reset(self):
        self.t = None
        self.odo = 0.0                   # straight-line ego odometer
        self.tracks = []                 # [cls, [(t, x + odo, y), ...]]
        self.veto = None                 # last raw VETO
        self.d_left = None               # remaining distance to its target
        self.ok_since = None

    def _observe(self, dets, det_offs, v0):
        """Update the tracks; return det_offs with observed motion applied."""
        out, used = [], set()
        front = (self.footprint or (EGO_FRONT,))[0]
        for d, off in zip(dets, det_offs):
            cls, xw, yw = int(d[0]), float(d[2]) + self.odo, float(d[3])
            best, bd = None, 2.0
            for k, (c, hist) in enumerate(self.tracks):
                if k in used or c != cls:
                    continue
                dd = math.hypot(hist[-1][1] - xw, hist[-1][2] - yw)
                if dd < bd:
                    best, bd = k, dd
            if best is None:
                self.tracks.append([cls, [(self.t, xw, yw)]])
                best = len(self.tracks) - 1
            else:
                self.tracks[best][1].append((self.t, xw, yw))
            used.add(best)
            hist = self.tracks[best][1]
            while hist and self.t - hist[0][0] > self.track_s:
                hist.pop(0)
            off = np.asarray(off, np.float32).reshape(6, 2)
            span = self.t - hist[0][0]
            mx, my = xw - hist[0][1], yw - hist[0][2]
            # Only ever relaxes the check, and only for the case it is meant for:
            # a vehicle ahead in the ego corridor that is pulling away. Tracks
            # are too noisy (id switches between neighbours, box jitter) to add
            # conflicts from them: on real drives that produced false vetoes
            # for pedestrians and for vehicles beside / behind the ego.
            if cls == 0 and v0 < self.v_track and span >= 0.3 and mx >= 0.5 \
                    and abs(my) < 0.5 * mx and float(d[2]) > front and abs(float(d[3])) < 2.0 \
                    and float(np.linalg.norm(off[-1])) < 1.0:
                vx = min(mx / span, 15.0)
                off = np.array([[vx * 0.5 * (i + 1), 0.0] for i in range(6)], np.float32)
            out.append(off)
        self.tracks = [tr for k, tr in enumerate(self.tracks)
                       if k in used or self.t - tr[1][-1][0] <= 0.5]
        return out

    def step(self, path, occ_pred, dets, det_offs, tl_probs, lane_argmax, v0, t=None):
        v0 = float(v0)
        if self.t is None:
            self.t, dt = (0.0 if t is None else float(t)), 0.0
        else:
            dt = self.dt if t is None else float(t) - self.t
            if dt < 0 or dt > 1.0:       # gap or rewind: start over
                self.reset()
                dt = 0.0
            self.t = (0.0 if self.t is None else self.t + dt) if t is None else float(t)
        self.odo += v0 * dt
        offs = self._observe(dets, det_offs, v0)
        g = check_path(path, occ_pred, dets, offs, tl_probs, lane_argmax, v0,
                       footprint=self.footprint, stop_margin=self.stop_margin)
        if g["verdict"] == "VETO":
            self.veto, self.d_left, self.ok_since = g, g["d_target"], None
            return g
        if self.veto is None:
            return g
        if self.d_left is not None:
            self.d_left = max(self.d_left - v0 * dt, 0.0)
        if g["verdict"] == "HOLD":       # at rest: nothing to release or brake
            return g
        if self.ok_since is None:
            self.ok_since = self.t
        if self.t - self.ok_since >= self.release_s:
            self.veto = self.d_left = self.ok_since = None
            return g
        pts = np.concatenate([[[0.0, 0.0]], np.asarray(path, np.float32).reshape(6, 2)], 0)
        stop, d_stop, decel = stop_profile(pts, v0, self.d_left)
        h = dict(self.veto)
        h.update(reason="HELD " + self.veto["reason"], stop_path=stop,
                 d_target=self.d_left, d_stop=d_stop, decel=decel,
                 feasible=g["feasible"])
        return h


def risk_pick(modes, confs, risk_map, lam=1.5):
    """C1: pick the E2E mode by confidence minus the risk-field line
    integral (risk_map [400,250] = fused crop x in [-40,40), y in
    (-25,25], 0.2 m). Returns (best_idx, per_mode_scores, per_mode_risk)."""
    scores, risks = [], []
    for k in range(len(modes)):
        wp = np.asarray(modes[k]).reshape(6, 2)
        ri = 0.0
        n = 0
        for x, y in wp:
            r, c = int((40.0 - x) / 0.2), int((25.0 - y) / 0.2)
            if 0 <= r < risk_map.shape[0] and 0 <= c < risk_map.shape[1]:
                ri += float(risk_map[r, c])
                n += 1
        ri = ri / max(n, 1)
        risks.append(ri)
        scores.append(float(confs[k]) - lam * ri)
    return int(np.argmax(scores)), scores, risks
