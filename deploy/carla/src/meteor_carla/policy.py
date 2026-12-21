"""METEOR2 (Gather form) behind carla_driver_interface's policy API.

The model's selected 6 s ego path is returned as it is: no rule-based speed, traffic-light or collision
layer sits between the network and the controller, so a scenario result is the network's own.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
from carla_driver_interface.driver import BaseDriver, DriveContext, DriveResult
from carla_driver_interface.geometry import Pose, Trajectory

from .preprocess import causal_acc, dense_path, ego_history, route_input

log = logging.getLogger(__name__)

# camera slots, fixed by training; also the logical ids of conf/driver/meteor.yaml
CAMS = ("CAM_FRONT_WIDE", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_WIDE",
        "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_FRONT_NARROW", "CAM_BACK_NARROW")
W, H = 1152, 648
OUTPUTS = ("ego", "ego_path_6s", "tl")
TL = ("none", "green", "yellow", "red")
REPO, ONNX = "AutowareFoundation/meteor2", "meteor2_gather.onnx"


class MeteorPolicy(BaseDriver):
    name = "meteor2"

    def __init__(self, model_path: str | None = None, use_route: bool = True, device: str = "cuda",
                 gpu_id: int = 0, record_dir: str | None = None):
        """model_path: meteor2_gather.onnx; None downloads it from Hugging Face (cached).
        use_route:  feed the scenario's route; False is the model's "no route" mode.
        device:     "cuda" (refuses to fall back to the CPU) or "cpu".
        record_dir: write one mp4 per session, the front camera with the plan drawn on it."""
        import onnxruntime as ort

        if model_path is None:
            from huggingface_hub import hf_hub_download
            model_path = hf_hub_download(REPO, ONNX)
        if device == "cuda":
            ort.preload_dlls()                                       # the CUDA wheels of this environment
            providers = [("CUDAExecutionProvider", {"device_id": gpu_id})]
        elif device == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            raise ValueError(f"device must be 'cuda' or 'cpu', got {device!r}")
        self.sess = ort.InferenceSession(os.path.expanduser(model_path), providers=providers)
        if device == "cuda" and "CUDAExecutionProvider" not in self.sess.get_providers():
            raise RuntimeError("onnxruntime could not start on CUDA; see its log above")
        self.use_route = use_route
        self.record_dir = Path(os.path.expanduser(record_dir)) if record_dir else None
        self._calib: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._video: dict[str, cv2.VideoWriter] = {}

    # -- session -----------------------------------------------------------------

    def on_session_start(self, session) -> None:
        missing = [c for c in CAMS if c not in session.cameras]
        if missing:
            raise ValueError(f"METEOR2 needs all 8 cameras; the runtime does not declare {missing} (use driver=meteor)")
        K, T = np.zeros((8, 3, 3), np.float32), np.zeros((8, 4, 4), np.float32)
        for i, c in enumerate(CAMS):
            cam = session.cameras[c]
            if cam.intrinsics.WhichOneof("camera_param") not in (None, "opencv_pinhole_param"):
                raise ValueError(f"{c}: METEOR2 needs a pinhole camera")
            p = cam.intrinsics.opencv_pinhole_param
            sx, sy = W / cam.intrinsics.resolution_w, H / cam.intrinsics.resolution_h
            K[i] = [[p.focal_length_x * sx, 0, p.principal_point_x * sx],
                    [0, p.focal_length_y * sy, p.principal_point_y * sy], [0, 0, 1]]
            rig_to_cam = Pose.from_proto(cam.rig_to_camera)          # optical frame in the rig (contract revision 2)
            T_ego_cam = np.eye(4)
            T_ego_cam[:3, :3] = rig_to_cam.rotation_matrix
            T_ego_cam[:3, 3] = rig_to_cam.position
            T[i] = np.linalg.inv(T_ego_cam)
        self._calib[session.uuid] = (K, T)

    def on_session_close(self, session) -> None:
        self._calib.pop(session.uuid, None)
        v = self._video.pop(session.uuid, None)
        if v is not None:
            v.release()

    # -- drive -------------------------------------------------------------------

    def drive(self, ctx: DriveContext) -> DriveResult:
        t0 = time.perf_counter()
        s = ctx.session
        with s.lock:
            frames = [s.latest_frame(c) for c in CAMS]
            ts = np.asarray(s.ego_trajectory.timestamps_us[-200:], np.float64) * 1e-6
            poses = s.ego_trajectory.poses[-200:]
            v = [st.linear_velocity.x for st in s.dynamic_states[-200:]]
            route = np.array(s.route_waypoints_in_rig, copy=True)
        if any(f is None for f in frames) or not poses:
            return DriveResult(trajectory_in_rig=Trajectory.empty(), debug_scalars={"waiting_for_cameras": 1.0})
        now = ctx.time_now_us * 1e-6
        imgs = np.stack([self._image(f) for f in frames])
        K, T = self._calib[s.uuid]
        xyyaw = np.array([[*p.position[:2], p.rotation.as_euler("ZYX")[0]] for p in poses])
        rt = route_input(route) if self.use_route else np.zeros(13, np.float32)
        feed = {"imgs": imgs.transpose(0, 3, 1, 2)[None], "K": K[None], "T_cam_ego": T[None],
                "v0": np.array([max(v[-1], 0.0)], np.float32),
                "acc": np.array([[causal_acc(ts, v, now)]], np.float32),
                "ego_hist": ego_history(ts, xyyaw, now)[None], "route": rt[None]}
        t1 = time.perf_counter()
        ego, path6, tl = self.sess.run(list(OUTPUTS), feed)
        t2 = time.perf_counter()
        k = int(ego[0, 36:39].argmax())
        wp = path6[0, k]
        if not np.isfinite(wp).all():
            raise RuntimeError("METEOR2 returned a non-finite ego path")
        t, xy, yaw = dense_path(wp)
        plan = Trajectory.empty()
        plan.append(ctx.time_now_us, Pose.identity())
        for ti, p, a in zip(t, xy, yaw):
            plan.append(ctx.time_now_us + int(round(ti * 1e6)), Pose.from_xyz_yaw(p[0], p[1], 0.0, a))
        light = int(tl[0].argmax())
        if self.record_dir:
            self._record(s.uuid, imgs[0], K[0], T[0], xy, rt, f"v={v[-1] * 3.6:4.1f} km/h  plan v(1s)="
                         f"{np.linalg.norm(wp[1] - wp[0]) * 7.2:4.1f}  mode {k}  light {TL[light]}")
        age = max(ctx.time_now_us - f.timestamp_us for f in frames) * 1e-3
        return DriveResult(trajectory_in_rig=plan, debug_scalars={
            "mode": float(k), "traffic_light": float(light), "speed_mps": float(v[-1]),
            "plan_x_3s_m": float(wp[5, 0]), "plan_y_3s_m": float(wp[5, 1]),
            "route_used": float(rt[12]), "oldest_frame_ms": float(age),
            "preprocess_ms": (t1 - t0) * 1e3, "infer_ms": (t2 - t1) * 1e3})

    @staticmethod
    def _image(frame) -> np.ndarray:
        bgr = cv2.imdecode(np.frombuffer(frame.image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot decode the image of {frame.logical_id}")
        if bgr.shape[:2] != (H, W):
            down = bgr.shape[0] >= H and bgr.shape[1] >= W           # as the training loader
            bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA if down else cv2.INTER_CUBIC)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # -- video -------------------------------------------------------------------

    def _record(self, uuid, rgb, K, T, xy, route, text) -> None:
        if uuid not in self._video:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            path = self.record_dir / f"meteor_{time.strftime('%Y%m%d_%H%M%S')}_{uuid[:8]}.mp4"
            self._video[uuid] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W, H))
            log.info("recording %s", path)
        im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for pts, color, r in ((route[:12].reshape(6, 2) * 10, (255, 160, 0), 6), (xy, (0, 255, 0), 4)):
            if not np.any(pts):
                continue
            c = np.c_[pts, np.zeros(len(pts)), np.ones(len(pts))] @ T.T
            c = c[c[:, 2] > 0.5, :3] @ K.T
            for u, w in c[:, :2] / c[:, 2:3]:
                if abs(u) < 5000 and abs(w) < 5000:
                    cv2.circle(im, (int(u), int(w)), r, color, -1)
        cv2.putText(im, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(im, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        self._video[uuid].write(im)
