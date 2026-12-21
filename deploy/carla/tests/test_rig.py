"""The configured cameras, as the runtime declares them, are the training rig's."""
import math
from pathlib import Path

import numpy as np
import yaml
from autoware_carla_scenario.driver.observation import sensor_pose_in_rig
from carla_driver_interface.geometry import body_to_optical

from meteor_carla.policy import CAMS, H, W

REAR_AXLE = -1.63            # vehicle.mini.cooper, as the framework derives and logs it
CONF = yaml.safe_load((Path(__file__).parents[1] / "conf/driver/meteor.yaml").read_text())
CAM = {c["logical_id"]: c for c in CONF["driver"]["cameras"]}

# optical axis in the rig and position of the training rig (T_ego_cam of the demo scene)
RIG = {
    "CAM_FRONT_WIDE": ((1.000, 0.005, 0.021), (1.067, 0.249, 1.872)),
    "CAM_FRONT_LEFT": ((0.438, 0.792, -0.426), (0.864, 0.687, 1.918)),
    "CAM_FRONT_RIGHT": ((0.420, -0.812, -0.407), (0.813, -0.215, 1.985)),
    "CAM_BACK_WIDE": ((-1.000, -0.008, -0.024), (0.247, 0.359, 1.919)),
    "CAM_BACK_LEFT": ((-0.422, 0.785, -0.454), (0.625, 0.675, 1.932)),
    "CAM_BACK_RIGHT": ((-0.426, -0.793, -0.435), (0.553, -0.214, 1.978)),
    "CAM_FRONT_NARROW": ((1.000, 0.009, 0.020), (1.206, 0.294, 1.862)),
    "CAM_BACK_NARROW": ((-0.999, 0.008, -0.043), (0.006, 0.294, 1.883)),
}


def test_every_camera_in_order():
    assert tuple(CAM) == CAMS


def test_mounts():
    for name, (axis, position) in RIG.items():
        c = CAM[name]
        pose = body_to_optical(sensor_pose_in_rig(*(c[k] for k in (
            "position_x", "position_y", "position_z", "roll", "pitch", "yaw")), REAR_AXLE))
        np.testing.assert_allclose(pose.position, position, atol=2e-3, err_msg=name)
        np.testing.assert_allclose(pose.rotation_matrix[:, 2], axis, atol=2e-3, err_msg=name)


def test_focal_lengths_after_the_resize():
    for name, c in CAM.items():
        f = c["image_width"] / 2 / math.tan(math.radians(c["fov"] / 2))
        fx, fy = f * W / c["image_width"], f * H / c["image_height"]
        want = (2357.8, 2068.1) if "NARROW" in name else (559.0, 486.9)
        assert abs(fx / (want[0] * 0.9) - 1) < 0.005 and abs(fy / (want[1] * 0.9) - 1) < 0.01, name
