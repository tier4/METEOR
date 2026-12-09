#!/usr/bin/env python3
"""Convert a METEOR demo scene (data/<root>/<scene>/) to a rosbag2 (mcap) for `ros2 bag play`.

Same topics, frames and messages as scene_player.py:
  /sensing/camera/camera{i}/image_rect_color  sensor_msgs/Image rgb8 768x432
  /sensing/camera/camera{i}/camera_info        K from manifest.json, frame meteor_cam{i}
  /vehicle/status/velocity_status              VelocityReport (ego_motion.npz v0; heading_rate = backward yaw difference)
  /localization/kinematic_state                Odometry map -> base_link (ego_motion.npz pose x, y, yaw; twist v0, heading_rate):
                                               the ego-motion history of METEOR2 (ego_hist, acc) is built from it
  /tf_static                                   base_link -> meteor_cam{i} (manifest T_ego_cam), transient_local
  /sensing/lidar/concatenated/pointcloud       PointCloud2 x,y,z in base_link, rebuilt from lidar_bev/NNNN.npz
                                               (not with --no-lidar; METEOR2 ignores it, kept for visualization)
The demo scenes hold no raw LiDAR, only the 4-channel raster; cloud_from_raster() emits points at cell
centres whose re-raster (count, max z, mean z, occupancy) equals the stored raster up to its fp16 rounding.
Frames are spaced 1/--rate s. All messages of one frame share one header stamp; in each frame the
bag writes slot 0 last (+1 ms per slot), so the node's default anchor_camera_id 0 sees a full set.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import rosbag2_py
from autoware_vehicle_msgs.msg import VelocityReport
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, Image
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_player import CAMS, mat_to_quat  # noqa: E402


def stamp(ns):
    return Time(sec=ns // 10**9, nanosec=ns % 10**9)


def cloud_from_raster(lb):
    """[4,400,250] raster (log1p count, max z, mean z, occupancy) -> [N,3] f32 points in the ego frame.

    shortcut: synthetic points (all at cell centres), real geometry only via the raster; use raw
    pointclouds when a scene ships them.
    """
    lb = lb.astype(np.float64)
    r, c = np.nonzero(lb[3] > 0)
    n = np.maximum(np.rint(np.expm1(lb[0, r, c])), 1).astype(np.int64)
    zmax, zmean = lb[1, r, c], lb[2, r, c]
    # one point at max z, the other n-1 at the z that keeps the mean
    zrest = np.where(n > 1, (n * zmean - zmax) / np.maximum(n - 1, 1), zmax)
    zrest = np.clip(zrest, -1.0, zmax)
    x = 80.0 - (r + 0.5) * 0.4
    y = 50.0 - (c + 0.5) * 0.4
    top = np.stack([x, y, zmax], 1)
    rest = np.repeat(np.stack([x, y, zrest], 1), n - 1, axis=0)
    return np.concatenate([top, rest]).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene", help="data/<root>/<scene> directory")
    p.add_argument("out", help="output bag directory (must not exist)")
    p.add_argument("--cams", type=int, default=8)
    p.add_argument("--rate", type=float, default=5.0, help="frame rate of the bag, Hz")
    p.add_argument("--start", type=int, default=0, help="first manifest frame list index")
    p.add_argument("--count", type=int, default=0, help="number of frames, 0 = all")
    p.add_argument("--no-lidar", action="store_true", help="omit the point cloud (camera-only models, e.g. METEOR2)")
    a = p.parse_args()

    man = json.load(open(os.path.join(a.scene, "manifest.json")))
    em = np.load(os.path.join(a.scene, "ego_motion.npz"))
    v0, pose = em["v0"], np.asarray(em["pose"], np.float64)  # pose: world x, y, yaw per frame
    cams = CAMS[: a.cams]
    frames = man["frames"][a.start:]
    if a.count:
        frames = frames[: a.count]

    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=a.out, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))

    topics = [("/tf_static", "tf2_msgs/msg/TFMessage"),
              ("/vehicle/status/velocity_status", "autoware_vehicle_msgs/msg/VelocityReport"),
              ("/localization/kinematic_state", "nav_msgs/msg/Odometry")]
    if not a.no_lidar:
        topics.append(("/sensing/lidar/concatenated/pointcloud", "sensor_msgs/msg/PointCloud2"))
    for i in range(a.cams):
        topics += [(f"/sensing/camera/camera{i}/image_rect_color", "sensor_msgs/msg/Image"),
                   (f"/sensing/camera/camera{i}/camera_info", "sensor_msgs/msg/CameraInfo")]
    static_qos = rosbag2_py._storage.QoS(1).reliable().transient_local()
    for k, (name, typ) in enumerate(topics):
        qos = [static_qos] if name == "/tf_static" else []
        w.create_topic(rosbag2_py.TopicMetadata(k, name, typ, "cdr", qos))

    t0 = time.time_ns()
    tf = TFMessage()
    for i, c in enumerate(cams):
        T = np.array(man["cams"][c]["T_ego_cam"], np.float64)
        t = TransformStamped()
        t.header.stamp = stamp(t0)
        t.header.frame_id = "base_link"
        t.child_frame_id = f"meteor_cam{i}"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = T[:3, 3]
        (t.transform.rotation.x, t.transform.rotation.y,
         t.transform.rotation.z, t.transform.rotation.w) = mat_to_quat(T[:3, :3])
        tf.transforms.append(t)
    w.write("/tf_static", serialize_message(tf), t0)

    dt = int(1e9 / a.rate)
    for n, fr in enumerate(frames):
        ts = t0 + (n + 1) * dt
        st = stamp(ts)
        lb_path = os.path.join(a.scene, fr.get("lidar_bev") or f"lidar_bev/{fr['frame']:04d}.npz")
        if not a.no_lidar and os.path.isfile(lb_path):
            pts = cloud_from_raster(np.load(lb_path)["lb"])
            cloud = create_cloud_xyz32(Header(stamp=st, frame_id="base_link"), pts)
            # received 50 ms before the camera burst: a 5 MB cloud written at ts delays some images
            # past the anchor camera on replay (arterial_day: 141/148 frames out at +0 ms, 148/148 at -50 ms)
            w.write("/sensing/lidar/concatenated/pointcloud", serialize_message(cloud), ts - 50_000_000)
        vr = VelocityReport()
        vr.header.stamp = st
        vr.header.frame_id = "base_link"
        vr.longitudinal_velocity = float(v0[fr["frame"]])
        # causal yaw rate: backward difference to the previous bag frame (0 on the first one)
        fi = fr["frame"]
        prev = frames[n - 1]["frame"] if n else None
        dyaw = 0.0 if prev is None else np.arctan2(np.sin(pose[fi, 2] - pose[prev, 2]), np.cos(pose[fi, 2] - pose[prev, 2]))
        vr.heading_rate = float(dyaw * a.rate)
        w.write("/vehicle/status/velocity_status", serialize_message(vr), ts)
        od = Odometry()
        od.header.stamp = st
        od.header.frame_id = "map"
        od.child_frame_id = "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y = float(pose[fi, 0]), float(pose[fi, 1])
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = float(np.sin(pose[fi, 2] / 2)), float(np.cos(pose[fi, 2] / 2))
        od.twist.twist.linear.x = vr.longitudinal_velocity
        od.twist.twist.angular.z = vr.heading_rate
        w.write("/localization/kinematic_state", serialize_message(od), ts)
        for order, (i, c) in enumerate(reversed(list(enumerate(cams)))):
            rgb = cv2.cvtColor(cv2.imread(os.path.join(a.scene, fr["imgs"][c])), cv2.COLOR_BGR2RGB)
            info = CameraInfo()
            info.header.stamp = st
            info.header.frame_id = f"meteor_cam{i}"
            info.height, info.width = rgb.shape[:2]
            info.k = [float(v) for v in np.array(man["cams"][c]["K"]).ravel()]
            m = Image()
            m.header = info.header
            m.height, m.width = rgb.shape[:2]
            m.encoding = "rgb8"
            m.step = m.width * 3
            m.data = rgb.tobytes()
            recv = ts + (order + 1) * 1_000_000
            w.write(f"/sensing/camera/camera{i}/camera_info", serialize_message(info), recv)
            w.write(f"/sensing/camera/camera{i}/image_rect_color", serialize_message(m), recv)
    del w  # closes the bag
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
