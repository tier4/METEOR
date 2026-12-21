# METEOR2 closed loop in CARLA

METEOR2 (Gather form, ONNX) drives the ego of
[autoware-carla-scenario](https://pypi.org/project/autoware-carla-scenario/) as a
[carla-driver-interface](https://pypi.org/project/carla-driver-interface/) policy. Both come from PyPI; no ROS 2,
no TensorRT, no torch.

```
CARLA 1.0 --8 cameras, 10 Hz--> autoware-carla-scenario --egodriver messages--> MeteorPolicy (onnxruntime, CUDA)
    ^------ throttle / brake / steer --- trajectory follower <--- 6 s ego path ------------------|
```

The network's selected 6 s path is tracked as it is: no speed, traffic-light or collision rule is added, and the
policy gets no map and no ground truth. A result is the network's own (and the follower's).

## Setup

Linux x86_64, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU, **CARLA 1.0** (0.10 is refused).

```bash
cd deploy/carla
uv sync
uv run scenario-setup --auto     # once: downloads the CARLA that matches typesafe-carla
```

CARLA (14 GB to download, 15 GB unpacked) goes into `~/.autoware_carla_scenario/bin/carla`, where the run finds it,
and replaces the one that is there. To keep that one, install next to it and name the new one:

```bash
uv run scenario-setup --auto --dir ~/.autoware_carla_scenario/bin/carla-1.0
export CARLA_EXECUTABLE=~/.autoware_carla_scenario/bin/carla-1.0/CarlaUnreal.sh
```

The model (82 MB) is downloaded from Hugging Face on the first run.

## Run

Town10 (right-hand traffic); the command starts and stops CARLA itself:

```bash
uv run scenario --config-dir conf driver=meteor map=town10hd_opt \
  scenario=intersection_passing/straight ego.initial_speed_kmh=20 \
  ego.spawn_lanelet_id=2710 ego.spawn_s=110.2 'scenario.expected_route_lanelet_ids=[6513,748]'
```

Kashiwanoha (Japan, left-hand traffic, as in METEOR's training data); the first run downloads the map, a content pack on Hugging Face:

```bash
uv run scenario --config-dir conf driver=meteor map=kashiwanoha \
  scenario=intersection_passing/straight ego.initial_speed_kmh=40 \
  ego.spawn_lanelet_id=125 ego.spawn_s=28.1 'scenario.expected_route_lanelet_ids=[49,116]' \
  scenario.min_speed_kmh=null scenario.timeout_seconds=60
```

`scenario.min_speed_kmh=null` drops the scenario's minimum-speed check, which fails a stop at a red light too.

| Option | Meaning |
| --- | --- |
| `driver.policy_settings=$PWD/settings/record.yaml` | arguments of `MeteorPolicy`; this one writes an mp4 (plan green, route points blue) |
| `use_route: false` (in that file) | the model's "no route" mode |
| `server.quality_level=Low` | GPU memory, CARLA and METEOR together: 13.5 GB, against 25.3 GB with CARLA's own Epic (Town10) |

## Inputs

| METEOR2 input | Source |
| --- | --- |
| `imgs`, `K`, `T_cam_ego` | the 8 cameras of `conf/driver/meteor.yaml`: poses and fields of view of the training rig (calibration of a published demo scene); `K` and `T_cam_ego` are the declared ones |
| `v0`, `acc`, `ego_hist` | the ego's reported motion, as `bevlane/dataset.py` computes them; `driver.warmup_s: 2.0` fills the newest 2 s of history before the start, the rest is zeros. A longer run-up must stay on a straight road, or its turn ends up in the history |
| `route` | the scenario's lane-centre route, 5 to 50 m ahead |

`uv run pytest` checks these without CARLA.

## First results (2026-12-22)

One run each unless noted, RTX PRO 6000, CARLA 1.0 at Epic quality. `driver.warmup_s` is 2.0, or 4.5 where marked *. Junction cases without the minimum-speed check, except Town10.

| Map, case | Entry speed | METEOR2 | `route_follower` (control) |
| --- | --- | --- | --- |
| Town10, straight | 20 km/h | passed, 19.35 s * | - |
| Kashiwanoha, straight | 20 km/h | failed: stopped in the junction on green | passed, 5.75 s |
| Kashiwanoha, straight | 40 km/h | passed 4 of 4 runs, 5.30 to 8.05 s, slowing to 2 to 15 km/h (*: passed 5 of 13) | - |
| Kashiwanoha, left turn | 20 km/h | failed: stopped, timeout | passed, 10.95 s |
| Kashiwanoha, left turn | 40 km/h | failed: stopped, timeout | - |
| Kashiwanoha, right turn | 20 km/h | failed: stopped, timeout * | - |

- METEOR2 slows down a little at every plan, comes to rest, and then keeps planning to stay at rest, also on a light
  it reads as green.
- A pass at 40 km/h is not normal driving: METEOR2 brakes on green all the way, and the entry speed carries it over the
  junction. Results vary between runs of the same case.
- Checked against CARLA's own state and not the cause: the camera calibration (markers drawn in the world land within
  1 px, median, of where `K` and `T_cam_ego` put them, given the car's pitch and roll), the image times, the pose, the
  speed, the road height and the route. The car also stops when it is moved exactly as planned, without the controller.
- On 74 steady-driving frames of the published demo scenes the same code plans 97 to 99 % of the real speed. On CARLA's
  images, with the car held at 40 km/h, it plans about 26 km/h for 5 to 6 s ahead. Whether the look of the images or the
  scene itself does this is not known.
- With the cameras 0.6 m further forward (less bonnet in the image) both 20 km/h cases failed the same way.
- `route` reaches the network's 3.5 to 6 s points only (model card); the follower tracks the first seconds.
- `traffic_light_compliance` was not conclusive: its red lasts 5 s, too short for the approaches tried.
