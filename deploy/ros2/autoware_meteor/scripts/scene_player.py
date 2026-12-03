#!/usr/bin/env python3
"""Replay a METEOR demo scene (data/<root>/<scene>/) as ROS 2 topics: test fixture for the node.

Publishes, per camera slot i (training order, first --cams slots):
  /sensing/camera/camera{i}/image_rect_color  sensor_msgs/Image rgb8 768x432
  /sensing/camera/camera{i}/camera_info        K from manifest.json (already 768x432), frame meteor_cam{i}
and static TF base_link -> meteor_cam{i} (= manifest T_ego_cam), plus
  /vehicle/status/velocity_status              VelocityReport (ego_motion.npz v0).
All messages of one frame share one stamp. Matches config/meteor_topics.param.yaml defaults.
"""
import argparse
import json
import os

import cv2
import numpy as np
import rclpy
from autoware_vehicle_msgs.msg import VelocityReport
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

CAMS = ["CAM_FRONT_WIDE", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_WIDE",
        "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_FRONT_NARROW", "CAM_BACK_NARROW"]


def mat_to_quat(R):
    """rotation matrix -> (x, y, z, w), Shepperd's method."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return tuple(q)


class ScenePlayer(Node):
    def __init__(self, a):
        super().__init__("meteor_scene_player")
        self.a = a
        self.man = json.load(open(os.path.join(a.scene, "manifest.json")))
        self.v0 = np.load(os.path.join(a.scene, "ego_motion.npz"))["v0"]
        self.cams = CAMS[: a.cams]
        self.img_pub = [self.create_publisher(Image, f"/sensing/camera/camera{i}/image_rect_color",
                                              qos_profile_sensor_data) for i in range(a.cams)]
        self.info_pub = [self.create_publisher(CameraInfo, f"/sensing/camera/camera{i}/camera_info",
                                               qos_profile_sensor_data) for i in range(a.cams)]
        self.vel_pub = self.create_publisher(VelocityReport, "/vehicle/status/velocity_status", 1)
        self.tf = StaticTransformBroadcaster(self)
        tfs = []
        for i, c in enumerate(self.cams):
            T = np.array(self.man["cams"][c]["T_ego_cam"], np.float64)
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = "base_link"
            t.child_frame_id = f"meteor_cam{i}"
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = T[:3, 3]
            q = mat_to_quat(T[:3, :3])
            (t.transform.rotation.x, t.transform.rotation.y,
             t.transform.rotation.z, t.transform.rotation.w) = q
            tfs.append(t)
        self.tf.sendTransform(tfs)
        self.frames = self.man["frames"]
        self.k = a.start
        self.create_timer(1.0 / a.rate, self.tick)

    def tick(self):
        fr = self.frames[self.k]
        stamp = self.get_clock().now().to_msg()
        vr = VelocityReport()
        vr.header.stamp = stamp
        vr.header.frame_id = "base_link"
        vr.longitudinal_velocity = float(self.v0[fr["frame"]])
        self.vel_pub.publish(vr)
        # slot 0 last: the node's default anchor_camera_id 0 must see the other slots already stored
        for i, c in reversed(list(enumerate(self.cams))):
            bgr = cv2.imread(os.path.join(self.a.scene, fr["imgs"][c]))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            info = CameraInfo()
            info.header.stamp = stamp
            info.header.frame_id = f"meteor_cam{i}"
            info.height, info.width = rgb.shape[:2]
            info.k = [float(v) for v in np.array(self.man["cams"][c]["K"]).ravel()]
            self.info_pub[i].publish(info)
            m = Image()
            m.header = info.header
            m.height, m.width = rgb.shape[:2]
            m.encoding = "rgb8"
            m.step = m.width * 3
            m.data = rgb.tobytes()
            self.img_pub[i].publish(m)
        if not self.a.hold:
            self.k = (self.k + 1) % len(self.frames)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene", help="data/<root>/<scene> directory")
    p.add_argument("--cams", type=int, default=8)
    p.add_argument("--rate", type=float, default=5.0)
    p.add_argument("--start", type=int, default=0, help="manifest frame list index")
    p.add_argument("--hold", action="store_true", help="repeat frame --start forever")
    a = p.parse_args()
    rclpy.init()
    rclpy.spin(ScenePlayer(a))


if __name__ == "__main__":
    main()
