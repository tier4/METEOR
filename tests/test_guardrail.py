#!/usr/bin/env python3
"""Unit tests for bevlane/guardrail.py (numpy only).

    python3 tests/test_guardrail.py        # or: pytest tests/test_guardrail.py

Scenes are synthetic: an all-road BEV, no occupancy, no traffic light. The ego
reference is the rear axle; a 4.6 m lead vehicle centred at x has its rear
bumper at x - 2.3 m.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bevlane.guardrail import (A_HARD, A_MAX, EGO_FRONT, MARGIN_LON,  # noqa: E402
                               GuardState, check_path)

ROAD = np.ones((800, 500), np.uint8)
TL = np.array([1.0, 0, 0, 0], np.float32)
Z = np.zeros((6, 2), np.float32)


def straight(dist):
    """Constant-speed straight path that covers `dist` m in 3 s."""
    return np.array([[dist * (i + 1) / 6.0, 0.0] for i in range(6)], np.float32)


def lead(x, y=0.0, score=0.9):
    return (0, score, x, y, 4.6, 1.8, 0.0)


def run(path, dets, v0, offs=None, **kw):
    offs = [Z] * len(dets) if offs is None else offs
    return check_path(path, None, dets, offs, TL, ROAD, v0, **kw)


def test_front_of_ego_is_covered():
    # rear axle ends 3.5 m ahead -> front bumper at 7.2 m, lead rear bumper at 6.7 m
    g = run(straight(3.5), [lead(9.0)], 1.2)
    assert g["verdict"] == "VETO" and g["reason"].startswith("COLLISION veh"), g
    # the same path with the lead 4 m further away is fine
    assert run(straight(3.5), [lead(13.0)], 1.2)["verdict"] == "OK"


def test_adjacent_lane_is_not_a_conflict():
    assert run(straight(20.0), [lead(10.0, y=3.5)], 6.7)["verdict"] == "OK"


def test_stop_path_stops_before_the_conflict():
    v0 = 5.0
    g = run(straight(15.0), [lead(9.0)], v0)
    assert g["verdict"] == "VETO"
    s_conf = 9.0 - 2.3 - EGO_FRONT - MARGIN_LON          # 2.7 m of free travel
    x_end = float(g["stop_path"][-1, 0])
    assert x_end <= s_conf + 1e-3, (x_end, s_conf)       # never into the lead
    assert abs(x_end - v0 * v0 / (2 * A_HARD)) < 0.05    # hard stop: no room for the margin
    assert g["stoppable"] and g["decel"] > A_MAX
    xs = g["stop_path"][:, 0]
    assert np.all(np.diff(xs) >= -1e-6)                  # never backwards


def test_stop_path_is_comfortable_when_there_is_room():
    v0 = 8.0                                             # stops within the 3 s horizon
    g = run(straight(30.0), [lead(35.0)], v0)
    assert g["verdict"] == "VETO"
    assert abs(g["decel"] - A_MAX) < 1e-3
    assert abs(float(g["stop_path"][-1, 0]) - v0 * v0 / (2 * A_MAX)) < 0.05


def test_stop_path_keeps_the_margin_when_possible():
    v0 = 3.0                                             # comfortable stop 1.5 m
    g = run(straight(9.0), [lead(9.0)], v0)              # free travel 2.7 m, target 0.7 m
    assert g["verdict"] == "VETO"
    assert abs(float(g["stop_path"][-1, 0]) - max(0.7, v0 * v0 / (2 * A_HARD))) < 0.05


def test_unstoppable_is_reported():
    g = run(straight(30.0), [lead(8.0)], 10.0)           # 1.7 m of free travel at 10 m/s
    assert g["verdict"] == "VETO" and not g["stoppable"]


def test_creeping_into_a_stopped_lead_is_vetoed():
    # stopped lead 1.3 m ahead of the bumper, ego creeps 1.4 m at walking speed
    g = run(straight(1.4), [lead(7.3)], 0.3)
    assert g["verdict"] == "VETO", g
    assert float(g["stop_path"][-1, 0]) < 1.0            # no forced 1 m advance


def test_hold_when_at_rest():
    assert run(straight(0.1), [lead(7.3)], 0.0)["verdict"] == "HOLD"
    # queue stop 2 m behind the lead with a slightly noisy plan: no veto
    assert run(straight(0.4), [lead(8.0)], 0.0)["verdict"] == "HOLD"
    # creeping with nothing ahead keeps the old HOLD behaviour
    assert run(straight(1.2), [], 0.3)["verdict"] == "HOLD"


def test_detection_inside_the_ego_body_is_ignored():
    assert run(straight(10.0), [lead(1.5)], 3.3)["verdict"] == "OK"
    # a close lead whose box reaches 0.2 m into the ego nose (box noise) is still a conflict
    assert run(straight(2.0), [lead(5.8)], 1.0)["verdict"] == "VETO"


def test_agents_that_run_into_the_ego_are_not_a_reason_to_stop():
    fwd = lambda v: np.array([[v * 0.5 * (i + 1), 0.0] for i in range(6)], np.float32)
    # a follower 7 m behind closes in at 4 m/s while the ego rolls at 1 m/s
    assert run(straight(3.0), [lead(-7.0)], 1.0, offs=[fwd(4.0)])["verdict"] == "OK"
    # a vehicle passing close alongside (box noise makes the sides touch)
    assert run(straight(9.0), [lead(-2.0, y=-1.9)], 3.0, offs=[fwd(5.0)])["verdict"] == "OK"
    # the same vehicle cutting in ahead of the ego is still a conflict
    cut = np.array([[2.0 * 0.5 * (i + 1), 1.9 * min((i + 1) / 3.0, 1.0)] for i in range(6)], np.float32)
    assert run(straight(15.0), [lead(7.0, y=-1.9)], 5.0, offs=[cut])["verdict"] == "VETO"


def test_moving_lead_uses_its_forecast():
    off = np.array([[2.5 * (i + 1), 0.0] for i in range(6)], np.float32)   # 5 m/s
    assert run(straight(15.0), [lead(12.0)], 5.0, offs=[off])["verdict"] == "OK"
    assert run(straight(15.0), [lead(12.0)], 5.0)["verdict"] == "VETO"


def test_extra_detection_fields_are_accepted():
    g = run(straight(3.5), [lead(9.0) + (True,)], 1.2)   # deploy/infer_t4dataset.py passes 8 fields
    assert g["verdict"] == "VETO"


def test_custom_footprint():
    # a short-nosed vehicle (front 2.0 m) does not reach the lead on the same path
    assert run(straight(3.5), [lead(9.0)], 1.2, footprint=(2.0, 0.9, 0.95))["verdict"] == "OK"


def test_veto_is_held_across_a_dropout():
    gs = GuardState(release_s=0.5, dt=0.1)
    path = straight(15.0)
    g = gs.step(path, None, [lead(12.0)], [Z], TL, ROAD, 5.0)
    assert g["verdict"] == "VETO"
    g = gs.step(path, None, [], [], TL, ROAD, 5.0)       # detection drops out for one frame
    assert g["verdict"] == "VETO" and g["reason"].startswith("HELD"), g
    assert g["stop_path"] is not None
    g = gs.step(path, None, [lead(11.5)], [Z], TL, ROAD, 5.0)
    assert g["verdict"] == "VETO" and not g["reason"].startswith("HELD")
    v = [gs.step(path, None, [], [], TL, ROAD, 5.0)["verdict"] for _ in range(7)]
    assert v[:4] == ["VETO"] * 4 and v[-1] == "OK", v    # released after 0.5 s of OK


def test_start_behind_a_lead_that_pulls_away():
    path = straight(4.0)                                 # plan: move off, 4 m in 3 s
    assert run(path, [lead(8.0)], 0.0)["verdict"] == "VETO"          # stateless: blocked
    gs = GuardState(release_s=0.5, dt=0.1)
    verdicts = []
    for k in range(15):                                  # lead accelerates away at 1.5 m/s
        g = gs.step(path, None, [lead(8.0 + 0.15 * k)], [Z], TL, ROAD, 0.0)
        verdicts.append(g["verdict"])
    assert verdicts[0] == "VETO" and verdicts[-1] == "OK", verdicts
    assert "VETO" not in verdicts[verdicts.index("OK"):], verdicts   # no go / stop flicker
    gs = GuardState(release_s=0.5, dt=0.1)               # the lead stays: the start stays blocked
    v = [gs.step(path, None, [lead(8.0)], [Z], TL, ROAD, 0.0)["verdict"] for _ in range(15)]
    assert set(v) == {"VETO"}, v


def test_observed_motion_never_adds_a_conflict():
    path = straight(6.0)
    for det_fn in (lambda k: (1, 0.9, 9.0, 4.0 - 0.3 * k, 0.6, 0.6, 0.0),      # pedestrian stepping toward the lane
                   lambda k: (0, 0.9, -3.0 + 0.3 * k, 1.5, 4.6, 1.8, 0.0),     # vehicle coming up from behind, beside the ego
                   lambda k: (0, 0.9, 14.0 - 0.3 * k, 0.0, 4.6, 1.8, 0.0)):    # vehicle ahead that rolls back
        gs = GuardState(release_s=0.0, dt=0.2)
        for k in range(8):
            d = det_fn(k)
            assert gs.step(path, None, [d], [Z], TL, ROAD, 1.5)["verdict"] == run(path, [d], 1.5)["verdict"], (k, d)


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")
