import numpy as np
import pytest

from meteor_carla.preprocess import causal_acc, dense_path, ego_history, route_input


def circle(t, v=8.0, w=0.2):
    return np.stack([v / w * np.sin(w * t), v / w * (1 - np.cos(w * t)), w * t], 1)


def test_history_of_a_constant_turn():
    t = np.arange(0, 6.01, 0.05)
    h = ego_history(t, circle(t), 6.0).reshape(8, 4)
    np.testing.assert_allclose(h[:, 0], 0.8, atol=1e-3)
    np.testing.assert_allclose(h[:, 1], 0.0, atol=1e-3)
    np.testing.assert_allclose(h[:, 2], 0.4, atol=1e-3)
    np.testing.assert_allclose(h[:, 3], 0.25, atol=2e-3)


def test_history_rows_without_data_are_zero():
    t = np.arange(0, 1.01, 0.05)
    h = ego_history(t, circle(t), 1.0).reshape(8, 4)
    assert (h[:2, 0] > 0).all() and not h[2:].any()
    assert not ego_history([0.0], [[0, 0, 0]], 0.0).any()


def test_history_across_the_yaw_wrap():
    t = np.arange(0, 6.01, 0.05)
    p = circle(t)
    q = p.copy()
    q[:, 2] = np.arctan2(np.sin(p[:, 2] + 2.8), np.cos(p[:, 2] + 2.8))
    np.testing.assert_allclose(ego_history(t, q, 6.0), ego_history(t, p, 6.0), atol=1e-4)


def test_causal_acc():
    t = np.arange(0, 2.01, 0.05)
    assert causal_acc(t, 3 + 1.5 * t, 2.0) == pytest.approx(1.5)
    assert causal_acc([0.0, 0.05], [3, 4], 0.05) == 0.0


def test_route_starts_at_the_rig_and_extends_straight():
    x = np.arange(-6, 21, 2.0)
    r = route_input(np.stack([x, np.full_like(x, 1.0), np.zeros_like(x)], 1))
    np.testing.assert_allclose(r[:12].reshape(6, 2)[:, 0] * 10, [5, 10, 15, 20, 30, 50], atol=1e-4)
    np.testing.assert_allclose(r[:12].reshape(6, 2)[:, 1] * 10, 1.0, atol=1e-5)
    assert r[12] == 1.0
    assert not route_input(np.zeros((0, 3))).any()


def test_dense_path_passes_the_waypoints_and_holds_heading_at_a_stop():
    wp = np.stack([np.minimum(np.arange(1, 13) * 2.0, 8.0), np.zeros(12)], 1)
    t, xy, yaw = dense_path(wp)
    assert len(t) == 60 and t[-1] == pytest.approx(6.0)
    np.testing.assert_allclose(xy[4::5], wp, atol=1e-9)
    assert (np.diff(xy[:, 0]) >= -1e-9).all() and not yaw.any()
