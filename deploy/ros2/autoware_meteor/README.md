# autoware_meteor

ROS 2 node that runs the METEOR camera(+LiDAR) network with TensorRT and publishes every head as ROS
topics: 3D objects with predicted futures, ego plan and command, traffic light state, BEV lane map,
risk field, 3D semantic occupancy, and per-camera 2D detections, segmentation and depth.

- Composable node `autoware::meteor::MeteorNode`, standalone executable `autoware_meteor_node`.
- Reuses the METEOR runtime in `deploy/cpp` (`meteor_rt.{hpp,cpp}`, `decode.{hpp,cpp}`); CMake compiles
  them from `../../cpp` (cache variable `METEOR_CPP_DIR`).
- Design notes and progress: `IMPLEMENTATION_PLAN.md` at the repository root.

## Requirements

| Item | Version used / required | Notes |
|---|---|---|
| OS | Ubuntu 24.04, x86_64 | Orin (aarch64) not built with this package yet |
| ROS 2 | Jazzy | |
| Autoware workspace | `pilot-auto.x2` install (overlay) | provides `autoware_cmake`, `autoware_perception_msgs`, `autoware_planning_msgs`, `autoware_vehicle_msgs`, `autoware_internal_debug_msgs`, `tier4_perception_msgs` |
| CUDA | 12.8 (`/usr/local/cuda`) | any CUDA 12.x matching your TensorRT build should work; only 12.8 tested |
| TensorRT | 10.8.0.43 (C++ libs + headers, `libnvinfer`, `libnvinfer_plugin`, `libnvonnxparser`) | ≥ 8.6 can build the engine; the node was only tested with 10.8. No Python `tensorrt` or `trtexec` needed |
| GPU / driver | RTX 4090, driver 620.70 | fp16 engine |
| OpenCV | 4.6 (`core`, `imgproc`) | system package |
| Compiler / CMake | GCC 13.3, CMake ≥ 3.14 (3.28 used) | C++17 |

Without CUDA or TensorRT, CMake prints a warning and skips the package. A TensorRT engine is tied to
the GPU architecture and the TensorRT version that built it: build it on the target machine.

### Engine

The engine is not distributed. Build it from the ONNX (fp16, ~10 min, one time):

```bash
# from the repository root; needs deploy/cpp built (meteor_infer target)
deploy/cpp/build/meteor_infer --onnx models/meteor_v157c3Z_lidar.onnx --t4d /nonexistent
# -> models/meteor_v157c3Z_lidar_fp16.engine (the tool then exits on the missing scene: expected)
```

| ONNX | Inputs | Use |
|---|---|---|
| `meteor_v157c3Z.onnx` (released) | `imgs`, `K`, `T_cam_ego`, `v0` | camera only |
| `meteor_v157c3Z_lidar.onnx` (local re-export, default) | + `lidar_bev [1,4,400,250]`, `lidar_flag [1]` | camera + LiDAR; with no cloud it gives the same results as the released ONNX |

The LiDAR ONNX is re-exported from `models/meteor_v157.pt` (needs `torch`, `torchvision`, `onnx`):

```bash
python3 deploy/export_onnx.py --ckpt models/meteor_v157.pt --model v52 --n-cams 8 \
  --drop unk,pl,flow --uint8-in --argmax-out --lane-logits \
  --seg-bias "1:0.5,3:1.5,4:1.0,5:0.6,6:0.5" --no-hist --depth-mean --with-lidar --no-intent \
  --out models/meteor_v157c3Z_lidar.onnx
```

## Build

```bash
source /opt/ros/jazzy/setup.bash
source ~/pilot-auto.x2/install/setup.bash
cd deploy/ros2
colcon build --base-paths autoware_meteor --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
./build/autoware_meteor/test_meteor_utils   # CPU unit tests of the decoders / raster
```

## Run

```bash
ros2 launch autoware_meteor meteor.launch.xml model_path:=$PWD/../../models
```

| Launch arg | Default | Meaning |
|---|---|---|
| `model_path` | `~/autoware_data/ml_models/meteor` | directory holding the engine named in `engine_path` |
| `param_path` | `config/meteor.param.yaml` | node parameters |
| `topics_param_path` | `config/meteor_topics.param.yaml` | input topic names |
| `output/objects` | `/perception/object_recognition/detection/meteor/objects` | remap of `~/output/objects` |
| `output/ego_trajectory` | `~/output/ego_trajectory` | remap |
| `output/control_cmd` | `~/output/control_cmd` | remap |
| `output/twist_cmd` | `~/output/twist_cmd` | remap |
| `use_container` / `container_name` | `false` / `meteor_container` | load into an existing component container |
| `log_level` | `info` | |

## Inputs

Topic names come from `config/meteor_topics.param.yaml`, not from remaps. The list index is the engine
camera slot; both lists must have exactly N entries (N = engine `imgs` dim 1, 8 for v157), else the
node refuses to start.

| Parameter | Default topic | Type |
|---|---|---|
| `input.image_topics[i]` | `/sensing/camera/camera{i}/image_rect_color` | `sensor_msgs/Image` (via `image_transport`) |
| `input.camera_info_topics[i]` | `/sensing/camera/camera{i}/camera_info` | `sensor_msgs/CameraInfo` |
| `input.velocity_topic` | `/vehicle/status/velocity_status` | `autoware_vehicle_msgs/VelocityReport` or `nav_msgs/Odometry` (`velocity_topic_type`) |
| `input.pointcloud_topic` | `/sensing/lidar/concatenated/pointcloud` | `sensor_msgs/PointCloud2` (only if `use_lidar` and the engine has `lidar_bev`) |
| TF | `base_link` → each `CameraInfo.header.frame_id`, and → the cloud frame | `/tf`, `/tf_static` |

Camera slot order (fixed by training): 0 `CAM_FRONT_WIDE`, 1 `CAM_FRONT_LEFT`, 2 `CAM_FRONT_RIGHT`,
3 `CAM_BACK_WIDE`, 4 `CAM_BACK_LEFT`, 5 `CAM_BACK_RIGHT`, 6 `CAM_FRONT_NARROW`, 7 `CAM_BACK_NARROW`.

### Supported input formats

- **Images**: any encoding `cv_bridge` converts to `rgb8` (`rgb8`, `bgr8`, `rgba8`, `bgra8`, `mono8`, ...).
  Transport `raw` or `compressed` (`image_transport` parameter). Images must be rectified. Any size:
  resized to 768×432 (`INTER_AREA` when shrinking, else bilinear); `K` is scaled to match (from
  `CameraInfo.p` if set, else `k`).
- **Calibration**: `T_cam_ego` = TF `lookupTransform(camera_frame, base_link)`, looked up once per camera.
- **Ego speed**: `VelocityReport.longitudinal_velocity` or `Odometry.twist.twist.linear.x`, m/s; must be
  newer than `max_velocity_age`, else the frame is skipped.
- **Point cloud**: any `PointCloud2` with float32 `x`, `y`, `z` fields (other fields ignored), in any
  frame with a TF to `base_link`. One sweep. Rasterised on the CPU into 400×250 cells of 0.4 m (±80 m
  ahead/behind, ±50 m lateral), z clipped to [−1, 4] m: log1p(count), max z, mean z, occupancy. The cloud
  is used if its stamp is within `max_lidar_time_diff` of the camera set; otherwise the node runs
  camera-only.
- **Sync**: inference is triggered by camera `anchor_camera_id` (pick the camera that arrives last).
  The set is rejected if the camera stamps span more than `max_camera_time_diff`. One frame is
  pending at most; older ones are dropped (`~/debug/dropped_frames`).

## Outputs

All under the node namespace (`/meteor/...` with the default launch). BEV outputs are in `base_link`
(x forward, y left), per-camera outputs in the camera frame. A topic is computed only while it has a
subscriber.

| Topic | Type | Content |
|---|---|---|
| `~/output/objects` | `autoware_perception_msgs/DetectedObjects` | 3D boxes, CAR (vehicle) / PEDESTRIAN (VRU), height from `box_height`; stationary → `has_twist` with zero twist |
| `~/output/predicted_objects` | `autoware_perception_msgs/PredictedObjects` | same boxes + 3 predicted paths (6 waypoints, 0.5 s step) with mode confidences; random UUIDs (not tracked) |
| `~/output/unknown_objects` | `autoware_perception_msgs/DetectedObjects` | 2D "obstacle" boxes lifted to BEV with predicted depth, label UNKNOWN |
| `~/output/ego_trajectory` | `autoware_planning_msgs/Trajectory` | selected ego plan: 7 points (0…3 s, 0.5 s step) |
| `~/output/ego_command` | `autoware_internal_debug_msgs/Float32MultiArrayStamped` | `[steer_rad, accel_mps2, brake_prob, mode, p_mode0, p_mode1, p_mode2]` (names in `layout.dim[0].label`) |
| `~/output/control_cmd` | `autoware_control_msgs/Control` | same command for Autoware control: `lateral.steering_tire_angle` = steer (rad, left +), `longitudinal.acceleration` = accel (m/s², negative = braking), `longitudinal.velocity` = mean speed of the selected plan over its first 0.5 s; rotation rate / jerk undefined. Brake probability only on `ego_command` |
| `~/output/twist_cmd` | `geometry_msgs/Twist` (unstamped) | `linear.x` = same velocity as `control_cmd`, `angular.z` = velocity × curvature of the arc from the origin (tangent to +x) through the plan's first waypoint, `2y/(x²+y²)` (rad/s, no wheelbase needed) |
| `~/output/traffic_light` | `tier4_perception_msgs/TrafficLightArray` | ego-relevant light: one CAR light, `traffic_light_id` 0 (no map id), one CIRCLE / SOLID_ON element, color GREEN / AMBER / RED, confidence = softmax prob; empty `signals` when the network says "no light" |
| `~/output/lane_map` | `nav_msgs/OccupancyGrid` | BEV class id per 0.2 m cell (800×500, origin (−80, −50)): 0 background, 1 road, 2 sidewalk, 3 crosswalk, 4 laneline, 5 stopline, 6 road_edge, 7 marking, 8 parking |
| `~/output/risk_map` | `nav_msgs/OccupancyGrid` | area risk 0..100 (sigmoid × 100), 0.4 m cells |
| `~/output/occupancy` | `sensor_msgs/PointCloud2` | occupied voxel centres: `x, y, z, confidence` (float32), `label` (uint8, class 1..9); 0.4 m voxels, ±40 m, z −1…5.4 m |
| `~/output/camera{i}/objects` | `tier4_perception_msgs/DetectedObjectsWithFeature` | 2D boxes (ROI in `CameraInfo` pixels); car/truck/bus/bicycle/motorcycle/pedestrian mapped, other classes UNKNOWN, road_paint hidden |
| `~/output/camera{i}/seg_mask` | `sensor_msgs/Image` mono8 108×192 | 21-class image segmentation (argmax) |
| `~/output/camera{i}/depth` | `sensor_msgs/Image` 32FC1 54×96 | expected depth, metres |
| `~/debug/processing_time_ms` | `autoware_internal_debug_msgs/Float64Stamped` | preprocess + inference + publish |
| `~/debug/pipeline_latency_ms` | same | now − camera stamp |
| `~/debug/dropped_frames` | same | camera sets dropped so far |
| `~/debug/stage_time_ms` | `Float32MultiArrayStamped` | `[preprocess, infer, publish, total]` (infer = wall time of `MeteorRT::infer`: H2D + engine + D2H) |

## Parameters

`config/meteor.param.yaml` (all required; no defaults in code):

| Name | Default | Meaning |
|---|---|---|
| `engine_path` | `$(var model_path)/meteor_v157c3Z_lidar_fp16.engine` | serialized TensorRT engine |
| `plugin_paths` | `[]` | shared libraries loaded before deserialising (e.g. the optional lift plugin) |
| `use_cuda_graph` | `false` | needs an engine built with `--max-aux-streams 0` |
| `gpu_id` | `0` | |
| `image_transport` | `raw` | or `compressed` |
| `anchor_camera_id` | `0` | slot that triggers inference |
| `max_camera_time_diff` | `0.05` s | camera set sync tolerance |
| `velocity_topic_type` | `velocity_report` | or `odometry` |
| `max_velocity_age` | `0.5` s | |
| `use_lidar` | `true` | ignored (warning) if the engine has no `lidar_bev` |
| `max_lidar_time_diff` | `0.1` s | |
| `base_frame` | `base_link` | |
| `score_threshold_3d`, `topk_3d` | `0.3`, `64` | 3D box decode |
| `box_nms` | `true` | removes duplicate peaks of one object |
| `box_height` | `[1.6, 1.7]` m | vehicle, VRU (the network predicts no height) |
| `ego_mode_hysteresis` | `0.35` | logit bonus for the previous ego mode |
| `score_threshold_2d`, `topk_2d_per_camera` | `0.3`, `48` | 2D decode and unknown-obstacle lift |
| `hidden_2d_classes` | `[7]` | 2D classes not published (7 = road_paint) |
| `skip_outputs` | `[lane_logit, depth]` | engine outputs not copied off the GPU (their topics stay silent); add `occ` to save ~16 ms when nobody needs occupancy |

## Performance

RTX 4090 + i9-14900K, fp16 engine, no CUDA graph, bag replay at 5 Hz, medians over 6 scenes (ms):

| Setup | preprocess | H2D | inference | D2H | publish | total |
|---|---|---|---|---|---|---|
| camera only, only `objects` + `ego_trajectory` subscribed | 0.8 | 0.55 | 18.9 | 3.3 | 0.5 | 24.0 |
| camera only, all topics | 0.8 | 0.55 | 18.9 | 3.3 | 19.8–23.1 | 43.4–46.6 |
| camera + LiDAR (285k–546k points), all topics | 3.9–9.8 | 0.6 | 19.4 | 3.3 | 20.0–23.0 | 47.6–56.1 |
| camera + LiDAR, only `objects` + `ego_trajectory` (arterial_day) | 10.8 | 0.7 | 19.3 | 3.3 | 0.6 | 34.6 |
| camera + LiDAR, `occ` skipped, rest subscribed (arterial_day) | 10.9 | 0.7 | 19.4 | 1.9 | 6.3 | 39.2 |

The LiDAR raster runs on the CPU (most of the preprocess time); occupancy decode is most of the publish
time.

## Scripts (test fixtures)

Both read a METEOR demo scene `data/<root>/<scene>/` (`manifest.json`, `img/NNNN_<CAM>.jpg` at 768×432,
`ego_motion.npz`, optional `lidar_bev/NNNN.npz`) and publish what the default
`config/meteor_topics.param.yaml` expects: `camera{i}/image_rect_color` (rgb8), `camera{i}/camera_info`
(frame `meteor_cam{i}`), static TF `base_link → meteor_cam{i}` from the manifest, and
`/vehicle/status/velocity_status`. Installed to `lib/autoware_meteor/`. Need `opencv-python` and `numpy`.

### `scene_player.py` (live)

```bash
ros2 run autoware_meteor scene_player.py data/arterial_day/<scene> [--cams 8] [--rate 5] [--start 0] [--hold]
```

Publishes the scene in real time. `--hold` repeats frame `--start` forever (useful for debugging one
frame). Cameras and velocity only: **no point cloud**.

### `scene_to_bag.py` (rosbag2)

```bash
ros2 run autoware_meteor scene_to_bag.py data/arterial_day/<scene> data/bags/arterial_day \
  [--cams 8] [--rate 5] [--start 0] [--count 0]
ros2 bag play data/bags/arterial_day --delay 2
```

Writes an mcap bag (~1.6–2.0 GiB per 148-frame scene) with the same topics plus
`/sensing/lidar/concatenated/pointcloud` (`base_link`). The demo scenes hold no raw LiDAR, only the
4-channel raster, so the cloud is **synthesized** from `lidar_bev/NNNN.npz`: points at cell centres whose
raster equals the stored one. It tests the full node path, but it is not real LiDAR geometry. Bag
timing: all messages of a frame share one header stamp; slot 0 is written last (the default anchor);
the cloud is written 50 ms before the cameras (a 5 MB cloud at the same time made images arrive after
the anchor and frames were dropped).

### Recording outputs with inputs

```bash
ros2 launch autoware_meteor meteor.launch.xml model_path:=$PWD/models &
ros2 bag record -a -s mcap -o data/bags/arterial_day_meteor_all --exclude-regex '^/rosout$|^/parameter_events$' &
ros2 bag play data/bags/arterial_day --delay 2
# then stop the recorder and the node with SIGTERM (SIGINT is ignored when backgrounded from a script)
```

`data/bags/<root>_meteor_all` (6 scenes) were made this way: 19 input + 38 output topics on every frame (re-recorded 2026-12-03 with `control_cmd` / `twist_cmd`).

## Limitations

- Header stamps in the test bags are the conversion time and there is no sim clock, so
  `pipeline_latency_ms` is meaningless on bag replay.
- Objects are not tracked (random UUIDs per frame); `traffic_light` has no map id.
- Whether `base_link` equals the training ego origin is not verified.
- Not tested: an engine with N ≠ 8 cameras, `compressed` transport, real (non-synthesized) LiDAR, INT8 / Orin.
