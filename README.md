<div align="center">

# ☄️ METEOR

### **M**ulti-task **E**stimation of **T**raffic **E**lements, **O**bjects & **R**oads

*Eight cameras (Co-MLOps DRS). One 54M-parameter network. Twelve driving tasks —
running on a Jetson AGX Orin at ~15 FPS (67 ms INT8), with LiDAR as an optional extra input on the same engine.*

**Scalability × portability: one training stack, one model family — from an 8-camera
GPU stack down to a single camera on a low-power edge accelerator.**

**Zero human labels. Zero human-written code. Multiple machines run by AI agents.**

[![Built on CoMET](https://img.shields.io/badge/built_on-CoMET_(Co--MLOps)-orange)](https://co-mlops.tier4.jp/)
[![GTC 2026](https://img.shields.io/badge/NVIDIA_GTC_2026-session_S81897-76B900)](https://www.nvidia.com/ja-jp/gtc/session-catalog/sessions/gtc26-s81897/)
[![Tasks](https://img.shields.io/badge/tasks-12-blueviolet)]()
[![Params](https://img.shields.io/badge/params-54M_(refiner_incl.)-blue)]()
[![Orin](https://img.shields.io/badge/AGX_Orin_INT8-67.4_ms_(2:4_sparse)_%7C_75.4_ms_(dense)-76B900)]()
[![Family](https://img.shields.io/badge/family-METEOR_%7C_METEOR2_%7C_METEOR2_Nano-d0021b)](#one-family--scalability--portability)
[![Targets](https://img.shields.io/badge/targets-GPU_%7C_embedded_accelerators-d0021b)](#one-family--scalability--portability)
[![Runtime](https://img.shields.io/badge/runtime-Python_%7C_C%2B%2B_(TensorRT_10)-informational)]()
[![Labels](https://img.shields.io/badge/human_labels-0-success)]()
[![Code](https://img.shields.io/badge/human_written_code-0-success)]()
[![Author](https://img.shields.io/badge/authored_by-Claude_Fable_5-cc785c)]()
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

<img src="docs/media/meteor2_gather_demo.gif" width="880" alt="METEOR2 demo: 8 cameras, depth, BEV map with 3D boxes, 6-second ego path and 3D occupancy"/>

*METEOR2, Gather form (8 cameras at 648×1152 plus ego-motion history; no HD map, LiDAR or radar) on four of the
published demo scenes, none of which is in its training set: metric depth for every camera, the BEV road /
lane map with 3D boxes, the ego path up to 6 s, and 3D occupancy. Faces and licence plates are blurred.
Rendered with a development checkpoint (2026-11-24); the released weights and the full-length videos are on Hugging Face
([AutowareFoundation/meteor2](https://huggingface.co/AutowareFoundation/meteor2)); the published demo scenes are in the Hugging Face section below.*

</div>

---

## What is METEOR?

METEOR is a **surround-view multi-task network** for autonomous driving. It consumes the
**8 cameras of the [Co-MLOps](https://co-mlops.tier4.jp/) Data Recording System (DRS)** plus
calibration and the current ego speed, and it is trained **entirely on auto-generated
ground truth** — the CoMET autolabel factory turns raw t4dataset recordings (LiDAR, ego
pose, panoptic masks) into every supervision signal. LiDAR is used offline by the label
factory and, optionally, online as an extra input on the very same weights.

From **8 cameras (768×432) + calibration + speed**, a single forward pass predicts:

| # | Task | Output |
|---|------|--------|
| 1 | **BEV lane segmentation** | 9 classes, 160 × 100 m @ 0.2 m (800×500), thin-line branch |
| 2 | **Metric depth** | 64 log-spaced bins × 8 cams (plus a mean-depth map for the runtime) |
| 3 | **3D oriented boxes** | CenterPoint-style, vehicles + VRU, BEV rotated-box NMS in the runtime |
| 4 | **Unknown-object detection** | cones / posts / debris — dense BEV head + 2D "obs" boxes lifted to BEV by ground-plane geometry |
| 5 | **2D semantic segmentation** | 21 classes (also re-injected into BEV: PointPainting) |
| 6 | **2D detection** | 10 classes, 3-scale |
| 7 | **Multimodal E2E driving** | K=3 path hypotheses (3 s, 6 waypoints) + confidences + steering / accel / brake, bound to the driving command |
| 8 | **3D semantic occupancy** | 10 classes, 16 × 200 × 200 voxels @ 0.4 m |
| 9 | **Occupancy flow** | per-cell BEV velocity field |
| 10 | **Agent forecasting + parked/stopped flag** | class-aware 3 s future per detected agent |
| 11 | **Traffic-light state** | ego-relevant state (none / green / yellow / red) |
| 12 | **Area risk field** | continuous near-range hazard map used for path selection and the guardrail |

All heads share one ResNet-34 + FPN image backbone and one **depth-gated IPM** BEV
representation (depth distribution ⊗ context features → frustum → 0.2 m grid); adding a
task costs < 5 % of total compute. A 5.0M-parameter **refiner** (seg / box / E2E residual
heads) is part of the shipped network. The whole graph is `conv / grid_sample / gather /
MLP` only and exports to TensorRT as a single static ONNX; the BEV lift runs as a fused
CUDA plugin (IPluginV3) on the Orin.

## One family — scalability × portability

METEOR is not a single network but a **family that shares one training stack**: the same
auto-labeled data, the same multi-task heads (lanes, 3D objects, depth, ego path) and the same
training recipe. What changes from one silicon target to the next is **only the camera-to-BEV
lift** — the one block whose operators decide whether a compiler accepts the graph.

- **Scalability** — from 8 surround cameras on an automotive GPU to 1 front camera on a
  low-power edge accelerator, with the same heads and the same E2E planner contract
  (images + ego speed in, trajectory hypotheses out).
- **Portability** — each generation rewrites the lift into the operator set its target
  compiler accepts, so a new silicon target means a **new lift form, not a new model**.

| | **METEOR** | **METEOR2** | **METEOR2 Nano** |
|---|---|---|---|
| Role | reference design | 8-camera surround model, accelerator-portable; plus its KITScenes fine-tune | 1-camera, all-on-accelerator |
| Cameras | 8 × 432×768, surround | 8 × 648×1152, surround (4–8 supported; 6 on KITScenes) | 1 front × 720×1280 |
| Backbone | ResNet-34 + FPN | ResNet-18 + FPN-lite | ResNet-18 |
| Camera → BEV lift | depth-gated geometric lift from intrinsics / extrinsics (fused CUDA plugin) | **learned low-rank block mapping**, distilled from the geometric lift — no Gather / ScatterND / GridSample | **Cartesian lift** (GPU) or **polar lift**: strided convolutions collapse each image column into range bins, no resampling at all |
| BEV grid | Cartesian ±80 × ±50 m, 96 ch | Cartesian ±80 × ±50 m, 64 ch | Cartesian, or polar (azimuth × range) with boxes decoded to the ground plane |
| Graph | custom plugin, dynamic shapes | standard ONNX operators only, static shapes | polar: Conv / Pool / Concat only (~220 nodes) |

### Family tree — by target silicon

```
METEOR ─────────────── geometric lift + CUDA plugin ── Jetson AGX Orin            67–75 ms INT8
  └─▶ METEOR2 ─┬────── low-rank learned lift ─┬─────── embedded accelerator       standard ops only
               │                              └─────── Jetson AGX Orin            ~92 ms INT8
               ├ ─ ─ ─ gather lift (planned) ───────── Jetson AGX Orin            to be measured
               └─▶ METEOR2 Nano ─┬ Cartesian lift ──── Jetson Orin Nano           108 ms mixed INT8 / fp16 (84 ms 2:4 + INT8)
                                 └ polar lift ──────── low-power edge accelerator 67.7 ms (14.8 FPS), single compiled graph, nothing on the host
```

All latencies are measured on the device with the real graph. The edge-accelerator number is
for the whole network in one compiled graph — image in, BEV outputs and trajectory out, with no
pre-/post-processing hops to the host CPU.

**Status.** The METEOR2 / METEOR2 Nano code is in this repository (see the layout below);
**pretrained METEOR2 weights (Gather form and NPU form) are released on Hugging Face:
[AutowareFoundation/meteor2](https://huggingface.co/AutowareFoundation/meteor2).** METEOR2 Nano weights are coming soon. The released METEOR weights
(v157) are unchanged and remain fully supported by this code.

### METEOR2 — the 8-camera surround model, and its KITScenes fine-tune

METEOR2 is the surround member of the family: **8 cameras at 648×1152**, ResNet-18 + FPN-lite,
and a **learned low-rank camera-to-BEV lift** distilled from METEOR's geometric lift, so the whole
graph is standard ONNX operators with static shapes. The same weights family exists in two forms:

- **METEOR2** — trained on the in-house Co-MLOps data with the auto-labels described below; the
  planner contract is unchanged (images + ego speed in, K=3 trajectory hypotheses out). An optional
  **F3 trajectory refinement head** (`bevlane/f3_refine.py`) adds a bounded residual to the selected
  hypothesis from the pooled BEV; it runs in PyTorch and can be bundled into the accelerator graph.
- **METEOR2 (KITScenes fine-tune)** — the same checkpoint fine-tuned on the **public KITScenes train
  split only** (6 ring cameras). It keeps the camera-only interface and can optionally take an HD map,
  a lane-level navigation route and the ego-motion history through zero-initialised adapters (the
  fine-tune starts from the camera-only function). Results are [below](#results-on-kitscenes-public-benchmark);
  the full path is in [docs/KITSCENES.md](docs/KITSCENES.md). KITScenes is CC BY-NC, so **KITScenes
  fine-tuned weights are research-only and are not released**; the code is.

### METEOR2 in two forms — Gather (GPU) and low-rank approximation (NPU), 6 s ego path, 3D occupancy

The current METEOR2 line comes as **two forms of one network**. They differ only in the camera-to-BEV lift:

| | Lift | Lift parameters | Target |
|---|---|---|---|
| **Gather form** | exact geometric lift: per-rig lookup tables (`Gather`) built from the camera calibration, ground grid at 0.4 m upsampled ×2 (`--gg-half 1`) | none | GPUs (Jetson Orin, data-centre) |
| **NPU form** | learned block low-rank maps (`--lift-lr 1`; `vt_lr` for the view transform, `gvt_lr` for the ground projection), constant MatMul / Conv only | U / V per block-camera pair | accelerators without `Gather` |

- **Same tensors, transplantable weights.** Every tensor of the Gather form (439 in the current
  configuration) exists in the NPU form with the same shape; the NPU form only adds the lift maps. So a trained
  NPU-form checkpoint becomes a Gather-form checkpoint by dropping the lift tensors
  (`tools/meteor2/transplant_npu_to_gather.py`), followed by a short head-only fine-tune
  (`METEOR_TRAIN_ONLY=<name prefixes>` trains only those parameters; all other BatchNorm layers stay in eval mode).
- **6 s ego path.** A per-candidate kinematic head (`--ego-kin 12 --ego-kin-anchor 1 --ego-kin-npu 2
  --ego-kin-bev 1`) extends each of the three 3 s hypotheses to 6 s (12 points at 0.5 s) with
  Linear / ReLU / constant-MatMul operations only. It can take **route points** (6 points 5–50 m ahead along the
  route, `--ego-kin-route 1`, `METEOR_ROUTE_PTS=1`); zeros mean "no route", and route dropout in training keeps
  the head usable without one. `METEOR_KIN_STOP_GATE=0.3` switches a stopped ego (v0 < 0.3 m/s) to the plain
  extension of the 3 s path. Targets: `tools/meteor2/make_ego_6s.py`.
- **3D occupancy head.** `--occ-w 1.0 --occ-deep 1` adds the OCC head (±40 m, 0.4 m, 16 height bins,
  10 classes) on the BEV feature; `--occ-gscale 0` trains it without changing any other output, and
  `METEOR_OCC_CW="cls:weight,..."` sets class weights.
- **Distillation options.** `--kd-box-ckpt / --kd-box-w` (far boxes) and `--kd-seg-ckpt / --kd-seg-w /
  --kd-seg-tau` (BEV segmentation logits) keep perception while the trunk is fine-tuned.

```bash
# 6 s targets for the scenes of a list
python3 tools/meteor2/make_ego_6s.py --root out/bevlane --list train.lst --list val.lst

# NPU-form checkpoint -> Gather-form checkpoint, then fit only the ego heads under the exact lift
python3 tools/meteor2/transplant_npu_to_gather.py --src npu_form.pt --dst gather_form.pt
METEOR_TRAIN_ONLY=ego_,traj,rm_ METEOR_RMAP=1 METEOR_RMAP_HIST_ONLY=1 METEOR_EGO_EXT=1 METEOR_ROUTE_PTS=1 \
  python3 -m torch.distributed.run --nproc_per_node=<gpus> bevlane/train_meteorite.py --init-ckpt gather_form.pt \
  --gg-half 1 --route-map 1 --ego-kin 12 --ego-kin-anchor 1 --ego-kin-npu 2 --ego-kin-bev 1 --ego-kin-route 1 \
  --occ-w 1.0 --occ-deep 1 --occ-gscale 0 <the remaining arguments of the checkpoint> --out out/ckpt_gather

# 3 s / 6 s open-loop path error (route on; METEOR_ROUTE_EVAL_OFF=1 for no route) and OCC IoU
METEOR_RMAP=1 METEOR_RMAP_HIST_ONLY=1 METEOR_EGO_EXT=1 METEOR_ROUTE_PTS=1 METEOR_KIN_REPLACE=1 METEOR_KIN_STOP_GATE=0.3 \
  python3 tools/meteor2/eval_ego6.py gather=out/ckpt_gather/last.pt
python3 tools/meteor2/probe_occ.py gather=out/ckpt_gather/last.pt
```

| Model | Vehicle AP | Pedestrian AP | BEV mIoU | OCC mIoU | 3 s ADE | 6 s ADE (route) | 6 s ADE (no route) |
|---|---|---|---|---|---|---|---|
| METEOR2, Gather form | 0.495 | 0.213 | 0.186 | 0.197 | 0.554 m | 1.424 m | 1.529 m |
| METEOR2, NPU form | 0.488 | 0.212 | 0.185 | 0.190 | 0.559 m | 1.431 m | 1.532 m |

In-house validation set (cameras + ego-motion history, no HD map, LiDAR or radar). Vehicle / pedestrian AP = BEV box AP,
OCC mIoU = mean over the occupied classes (free space excluded), ADE = mean L2 error of the waypoints at 0.5 s steps,
measured with `METEOR_KIN_STOP_GATE=0.3`. The Gather-form row uses the two-block OCC head (`--occ-deep 2`).

**Pretrained weights.** Both forms are published as [AutowareFoundation/meteor2](https://huggingface.co/AutowareFoundation/meteor2) (Apache-2.0):
`meteor2_gather.{pt,onnx,param.yaml}` and `meteor2_npu.{pt,onnx,param.yaml}`.

```bash
hf download AutowareFoundation/meteor2 --local-dir models/meteor2
(cd models/meteor2 && sha256sum -c SHA256SUMS --ignore-missing)
```

#### Front/back heading head and camera-subset training

- **Front/back head** (`train_meteorite.py --fb-head 1|2 --fb-w 0.5`): with `--yaw2` the box head only predicts the heading *axis* (π-periodic); a 1-channel logit decides which end is the front, labelled from the GT 3 s displacement of moving vehicles (`--fb-static-yaw 1` also uses the annotated heading of static ones). `bevlane.meteorite.full_heading(reg, fb)` turns both into the full heading without `atan2`. On in-house passenger-car validation, boxes whose heading is off by more than 90° drop from 24.1 % (trajectory-based flip post-processing) to 13.8 %, and for stationary vehicles from 28.2 % to 15.1 %.
- **ONNX**: `tools/meteor2/export_onnx_fbhead.py --ckpt X.pt --form gather|npu --out Y.onnx` adds two outputs when the checkpoint has the head: `fb_logit` [1,1,400,250] and `heading` [1,2,400,250] (sin, cos of the full heading). `METEOR_GEO_FP16SAFE=1` switches the Gather-form projection to an fp16-safe variant for TensorRT fp16 engines.
- **Camera-subset training**: `METEOR_SUBSET_DROP=p` drops a random camera subset from `METEOR_SUBSET_LIST` (`;`-separated groups of camera indices) in a fraction p of the training samples, so one set of weights serves several rigs. `METEOR_SUBSET_SKY=0` only zeroes the image (keeps the pose), and `METEOR_SUBSET_VIS=1` stops supervising labels that no remaining camera can see (BEV rasters, risk, OCC columns -> ignore; boxes -> ignore boxes).
- `train_meteorite.py --qat --qat-scope stem,l2,l3,l4` restricts fake-quant to modules under the given name prefixes (e.g. a mixed-precision deployment with only the backbone in INT8).

All of these are off by default; without them training, inference and export behave as before.

### METEOR2 Nano — one front camera, the whole network on the accelerator

METEOR2 Nano keeps the METEOR2 heads and training stack and shrinks the input to **one front camera
(720×1280)** on a **ResNet-18**. The BEV is supervised on the front sector only, and the lift comes in
two forms for two targets:

- **Cartesian lift on Jetson Orin Nano** — the familiar Cartesian BEV grid; 108 ms mixed INT8 / fp16,
  84 ms with 2:4 sparsity + INT8.
- **Polar lift for a low-power edge accelerator** — strided convolutions collapse each image column
  into range bins, so the BEV lives on an azimuth × range grid with **no resampling at all**
  (Conv / Pool / Concat only, ~220 nodes). Image in, BEV outputs and trajectory out run as **a single
  compiled graph with nothing on the host** — 67.7 ms (14.8 FPS) on the device.
- **3D boxes from the polar BEV** — boxes are trained and decoded on the polar grid and placed on the
  ground plane through each sample's own camera geometry, then redrawn on the Cartesian map.
- **Quantisation / sparsity-robust training** — fake-quant (INT8) and 2:4 structured-sparsity mask
  training (`bevlane/robust_train.py`, `--qat` / `--sparse-24`), so the compiled INT8, 2:4 graph
  behaves like the trained one.

<div align="center">
<!-- TODO: refresh media (new slot: METEOR2 Nano)
<img src="docs/media/meteor2_nano.gif" width="880" alt="METEOR2 Nano, single front camera"/>
-->
</div>

### Optional inputs — one set of weights, every sensor configuration

Every optional input follows the same contract: **a zero input is bit-identical to not
having the input at all** (verified per export), so one checkpoint and one engine serve
every configuration; training uses modality dropout so no mode decays.

| Input | What it is | Status |
|---|---|---|
| **LiDAR** | pillar raster (4 ch @ 0.4 m) added as a residual into the BEV; a zero raster is bit-equal to camera-only. On the adverse holdouts (night / rain / snow / reflections / cracked road) feeding the sweep lifts vehicle recall from ≈0.5 to ≈0.92, road IoU by +0.05–0.08 and lane IoU by +0.07–0.10 in every condition | **runs on the Orin** (`--with-lidar` export, `METEOR_LIDAR=1`, host-side presence flag; +0.5 ms) |
| **Radar** | 6-channel BEV raster built from the radar detections (point count, RCS, radial velocity, occupancy, recency @ 0.4 m), added through a zero-initialised stem next to the LiDAR raster; a zero raster is identical to no radar; trained with radar dropout | trained and evaluated on nuScenes and KITScenes ([results](#accuracy-as-sensors-are-added-nuscenes--kitscenes)) |
| **SD map** (free OpenStreetMap) | road / centreline / intersections / crossings rasterised into the ego frame; zero input bit-equal to no map | trained; small road-IoU gain beyond 20 m near intersections; not used at deployment |
| **Traffic-light recognition** (external) | per-camera box-level lamp states painted into a raster | no measurable effect on seg / planning yet |
| **Pseudo-LiDAR** (predicted) | the network predicts the LiDAR raster from cameras and feeds it back through the LiDAR stem | trained; not used at deployment |
| **The 8th camera** | 7-camera rigs feed a zero image in slot 7 with a donor pose | supported |

### Temporal memory — present in the model, not in the deployment (honest note)

The architecture carries a 3-slot temporal BEV memory (t−0.4 / −1.2 / −2.8 s, ego-motion
warped). In 2026-09 we found that a dataset cache bug had fed **zero history to every E2E
training round** since July; feeding real history to those weights made the trajectory 33–38 %
worse, and two continuation rounds that tried to re-learn real history did not recover.
The deployed engines therefore run **single-frame**: the history path is baked out at
export (`--no-hist`, 107 → 83 ms on the Orin) and the only non-image inputs are the ego
speed and, optionally, LiDAR / driving command. A history-aware line trained from scratch is
the open item (see the roadmap).

## Fully automated, end to end — multiple machines, AI agents

This project is an experiment in **full automation of an ML system**:

- **No human labels.** Every supervision signal for all twelve tasks is distilled
  automatically from raw recordings by the CoMET-based autolabel factory.
- **No human-written code.** Every line in this repository — models, GT extractors, trainer,
  TensorRT runtime (Python and C++), CUDA plugin, renderers, docs, slide decks and this
  README — was written by **Claude (Fable 5, Anthropic)** operating autonomously. Humans set
  goals and review results.
- **Multiple machines, one loop.** From a workstation the agents drive an 8-GPU training
  server that runs one lever per round with an automatic judge (validation, closed-loop
  chain evaluation, adverse / cracked-road / night-rain holdouts) and a Jetson AGX Orin that
  rebuilds, calibrates (real-frame INT8), ship-checks and benchmarks every candidate. Every
  round leaves an entry in an internal ledger; adoption is decided by **accuracy-per-millisecond**.

<div align="center">
<img src="docs/media/architecture.png" width="880" alt="METEOR architecture"/>
</div>

### Task-level detail diagrams

| | |
|---|---|
| <img src="docs/media/detail_bev.png" alt="BEV generation"/> | <img src="docs/media/detail_temporal.png" alt="temporal memory"/> |
| <img src="docs/media/detail_e2e.png" alt="E2E planning + guardrails"/> | <img src="docs/media/detail_heads.png" alt="perception heads"/> |

Layer-level head architectures (channels / resolutions match `bevlane/model.py`):

<img src="docs/media/headarch_geometry.png" alt="head architectures: geometry"/>
<img src="docs/media/headarch_motion.png" alt="head architectures: motion and planning"/>

Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## The autolabel factory (powered by CoMET / [Co-MLOps](https://co-mlops.tier4.jp/))

Every supervision signal is distilled offline from raw recordings — LiDAR, ego-pose,
2D panoptic masks and traffic-light autolabels — by a 17-stage, per-scene resumable pipeline:

<div align="center">
<img src="docs/media/groundtruth.gif" width="880" alt="auto-generated ground truth"/>
<img src="docs/media/occ_gt.gif" width="880" alt="occupancy ground truth"/>
<img src="docs/media/risk_gt.gif" width="880" alt="area risk field ground truth"/>
</div>

Highlights (full recipe in [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)):

- **BEV lanes** — LiDAR × panoptic accumulation in the map frame, vectorised into connected
  polylines, re-rendered with hole filling; a consensus GT (`gt_cons`) across passes.
- **Depth** — LiDAR splats + road-merged interpolation + geometric ground fill.
- **3D boxes** — LiDAR annotations kept only when geometrically confirmed by a camera.
- **E2E** — future ego-pose → trajectory; bicycle-model steering; accel / brake from speed.
- **Occupancy** — multi-sweep labeled LiDAR voxelisation, de-smearing, ray-carved free space.
- **Synthetic data (NVIDIA Cosmos Transfer)** — real scenes re-rendered into night / heavy
  rain / snow / backlit / cracked-road / night-rain-with-reflections conditions while the
  original auto-labels stay valid, so every adverse condition trains against real GT; every
  condition keeps held-out scenes as an adverse benchmark. How the Co-MLOps dataset is
  paired with Cosmos is described in TIER IV's tech blog:
  [CoMLOps dataset — a foundation for autonomous driving with NVIDIA Cosmos](https://tier4.co.jp/en/updates/technology/20260807-comlops-dataset-foundation-for-autonomous-driving-with-nvidia-cosmos).

## Data augmentation & sampling

Photometric only, geometric never — the depth-gated IPM depends on exact calibration.
Camera dropout (15 %), brightness / contrast / noise per camera, LiDAR / SD-map / TL /
pseudo-LiDAR modality dropout (50 % each), SE(2) lateral-recovery perturbation (±1.5 m,
25 %) with a return-to-lane target, INT8 quantisation noise on the BEV features, MAE-like
BEV DropBlock (30 %), and BEV rotation augmentation (±10°, applied consistently to rasters
and boxes).

## Results

Accuracy is measured on an internal validation split (a held-out recording day plus
adverse-condition holdouts for night, rain, snow, cracked and reflective roads). The data is
not public, so absolute accuracy figures are not published with this release — they would
not be comparable to public benchmarks. What the release does state:

- the 2:4 sparse deployment model matches the dense baseline on the closed-loop chain
  evaluation (equal to three decimals) and on every perception head within noise;
- every adopted lever passed a like-for-like gate — final-epoch or closed-loop checkpoint,
  never the epoch-0 "best" of a continuation round (that comparison once turned a 2 %
  difference into an apparent 10 % regression);
- latency and FPS on the target device are below.

Public-benchmark numbers are reported on KITScenes and nuScenes, next.

## Results on KITScenes (public benchmark)

METEOR2 fine-tuned on the KITScenes train split and evaluated on the **KITScenes val split, 202
keyframes** (`bevlane/kitscenes_eval.py`; protocol in [docs/KITSCENES.md](docs/KITSCENES.md)).
Trajectory errors in metres; the ground truth is the recorded 10 Hz future of each keyframe.

| Model | Inputs | ADE@1s | ADE@2s | ADE@3s | FDE@3s |
|---|---|---|---|---|---|
| METEOR2 (KITScenes fine-tune) | images + ego speed + ego history + HD map + route | 0.091 | 0.264 | 0.542 | 1.488 |
| METEOR2 + LiDAR | images + ego speed + ego history + HD map + route + LiDAR | **0.089** | **0.259** | **0.535** | **1.466** |
| METEOR2, past-only inputs | images + ego speed + ego history (no HD map, no route) | 0.099 | 0.287 | 0.596 | 1.648 |
| METEOR2, camera-only | images + ego speed | 0.140 | 0.403 | 0.795 | 2.109 |

The first three rows use the 6 ring cameras and the `full` (`EP=12`) / `past` (`EP=8`) recipes of
`tools/kitscenes/finetune.sh`. The route and destination of the first two rows are built from the recorded drive (a
navigation oracle, as in the KITScenes benchmark); the last two rows use **only inputs available at the keyframe**
(current images, current speed, past ego motion). The LiDAR row is the first model fine-tuned 4 more epochs with
`BOXES=1` (training already feeds the LiDAR raster with probability 0.7) and evaluated with
`bevlane/kitscenes_eval.py --lidar`; the same weights without LiDAR score 0.544 ADE@3s. The camera-only row also fills the narrow slot with the front-camera crop (7 camera slots) and
comes from an earlier camera-only schedule: 4 epochs on KITScenes train mixed with in-house scenes, then 4 epochs
on KITScenes train only. The `camonly` recipe of `finetune.sh` has not been re-run yet.

- **Pretraining** on in-house (Co-MLOps) data; **fine-tuning on KITScenes train** (val is never trained on).
- The reported epoch is **fixed in advance (the final epoch)**, not picked on val.
- The **ego history uses only past samples** (64 steps at 10 Hz before the keyframe).
- The route is a lane-level corridor of Lanelet2 lanelets rebuilt from the recorded drive (a navigation
  oracle); the destination is the end of the sequence. Scenes listed in
  `tools/kitscenes/route_unmatched_scenes.txt` get no route (see [docs/KITSCENES.md](docs/KITSCENES.md)).
- Box metrics on KITScenes will be added together with the evaluation tool.

## Accuracy as sensors are added (nuScenes / KITScenes)

How much each additional input buys, measured on two public datasets. **Vehicle AP** = BEV vehicle AP in the front
sector 0–80 m × ±25 m; **path ADE** = mean L2 error of the six waypoints over 3 s (0.5 s steps). Every row is one
dedicated training for that configuration (3 epochs from the METEOR2 base checkpoint, no sensor dropout). Radar
enters as the optional radar raster (`bevlane/radar_bev.py`, `--radar 1`), LiDAR as the LiDAR raster.

**nuScenes** (5 radars, one 32-beam LiDAR) — 150 validation scenes, 3,600 frames; means of 6 runs, the HD-map and
route rows are single runs:

| Configuration | Vehicle AP | Path ADE [m] |
|---|---|---|
| 6 cameras | 0.520 | 0.832 |
| + 1 front radar | 0.686 | 0.829 |
| + 5 radars | 0.688 | 0.819 |
| + LiDAR | 0.805 | 0.822 |
| + LiDAR + 5 radars | 0.815 | 0.816 |
| + LiDAR + radars + HD map | 0.841 | 0.815 |
| + all above + route | 0.842 | 0.752 |

**KITScenes** (3 radars, 7 LiDAR units merged) — 117 validation scenes, 2,808 frames; the camera and radar rows are
means of 5 runs, the rows from LiDAR on are single runs. The last column is the same models on the yardstick of the
table above (202 keyframes, 30 points at 0.1 s, ADE@3s; the camera / radar rows there are one run each):

| Configuration | Vehicle AP | Path ADE [m] (6 points) | ADE@3s [m] (202 keyframes, 30 points) |
|---|---|---|---|
| 7 cameras | 0.589 | 0.771 | 0.645 |
| + 1 radar | 0.709 | 0.766 | 0.650 |
| + 3 radars | 0.707 | 0.768 | 0.640 |
| + LiDAR | 0.863 | 0.746 | 0.633 |
| + LiDAR + 3 radars | 0.864 | 0.753 | 0.632 |
| + LiDAR + radars + HD map | 0.866 | 0.752 | 0.647 |
| + all above + route | 0.863 | 0.694 | 0.574 |

- One radar already lifts vehicle AP substantially, and LiDAR brings it above 0.8. With LiDAR on board, radar adds
  0.01 or less.
- The path error hardly changes with the sensors or with an HD map; it drops with a route input.
- The route is built from the logged drive and therefore contains future information.
- The two datasets are not meant to be compared with each other.
- Both datasets are non-commercial (nuScenes: CC BY-NC-SA 4.0; KITScenes: CC BY-NC).
- Tooling: the KITScenes radar conversion is in `tools/kitscenes/` ([docs/KITSCENES.md](docs/KITSCENES.md) §2a) and
  `bevlane/kitscenes_eval.py --radar` gives the trajectory columns; the nuScenes conversion tooling and the vehicle-AP
  evaluation tool are not yet in the repository.
- KITScenes is CC BY-NC: these fine-tuned weights are research-only and are not released.

## Edge deployment: Jetson AGX Orin

The shipped pipeline is `checkpoint → ONNX (uint8 in, argmax out, history baked out,
mean-depth map, optional LiDAR) → lift-plugin surgery → TensorRT fp16 companion → real-frame
INT8 calibration (96 frames) → ship-check (seg2d alive, ego not frozen) → benchmark`.

| Engine | Orin INT8 (median, CUDA Graph, zero-copy in) | FPS (inference only) |
|---|---|---|
| v151 — dense baseline (current device default) | 75.4 ms | 13.3 |
| **v157 — 2:4 sparse trunk (released weights)** | **67.4 ms** | **14.8** |
| v157 + LiDAR input (same weights, one engine) | 67.9 ms | 14.7 |

The C++ renderer adds ~30 ms of CPU work per frame in parallel, so the end-to-end demo runs at
about 15 FPS with the sparse engine.

How 107 ms became 67 ms (2026-08 → 09): history path baked out (−24), pinned zero-copy
image input (−5), depth head at half width (−1), a history-slot validity check that Myelin
executed on a zero tensor replaced by a constant (−3), and 2:4 structured sparsity on the
convolutional trunk (planner branches kept dense; −8 at equal closed-loop accuracy).
Lessons worth repeating: the `--sparse` build flag does nothing on dense weights; a missing
lift plugin makes a sparse engine look *slower* (+3 ms) instead of faster (−10 ms); and an
in-graph "is the LiDAR input non-zero" reduction cost 14.8 ms in Myelin — pass such flags
from the host. The full story is in [deploy/README.md](deploy/README.md) §5–§7.

Two runtimes render **identically** (BEV temporal seg fusion, road-edge thinning, risk heat
map, yaw-smoothed 3D boxes, ground-plane placed unknown objects):

```bash
# Python (deploy/orin_realtime.py) — the reference renderer; deploy/orin/demo.sh wraps it on the device
deploy/orin/demo.sh valday                          # defaults: TH2D 0.30, depth panel on; METEOR_LIDAR=1 for a LiDAR engine
# C++ (deploy/cpp) — same picture, 4x cheaper rendering (32 ms vs 134 ms per frame)
deploy/orin/demo_cpp.sh valcurve                    # or: meteor_realtime --engine <engine> --root valday --out out/x.mp4
meteor_realtime --engine <engine> --root fast --bench 40   # infer-only latency
```

Build the C++ runtime on the Orin: `cd deploy/cpp && cmake -B build -DTENSORRT_DIR=/usr
-DCUDAToolkit_ROOT=/usr/local/cuda && make -C build meteor_realtime` (OpenCV 4,
TensorRT 10, nlohmann-json). See [deploy/README.md](deploy/README.md).

## Pretrained weights & demo data (Hugging Face)

Nothing binary lives in this repository (`*.pt`, `*.onnx`, `*.engine` are git-ignored). The
released model and the demo scenes are published under the Autoware Foundation on the Hugging Face Hub:

| Repo | Contents | License |
|---|---|---|
| **[AutowareFoundation/meteor](https://huggingface.co/AutowareFoundation/meteor)** (model) | `meteor_v157c3Z.onnx` — plain ONNX, camera-only, no custom ops; `meteor_v157.pt` — PyTorch checkpoint (final epoch) for fine-tuning / re-export; `meteor_v157.param.yaml` — camera order, resolution, BEV grid, output tensors; `lift_plugin_tables_r64/` — tables for the optional CUDA lift plugin; tag `v1.0` | Apache-2.0 |
| **[AutowareFoundation/meteor-demo-scenes](https://huggingface.co/datasets/AutowareFoundation/meteor-demo-scenes)** (dataset) | six anonymised 8-camera scenes, one per road type — `highway_day`, `mountain_day`, `arterial_day`, `valday`, `valcurve`, `fast` — each with `manifest.json`, `img/`, `ego_motion.npz`, `lidar_bev/`; no ground truth; tag `v1.0` | CC-BY-4.0 |
| **[AutowareFoundation/meteor2](https://huggingface.co/AutowareFoundation/meteor2)** (model) | METEOR2 in two forms: `meteor2_gather.pt` / `.onnx` / `.param.yaml` — Gather form (exact geometric lift, calibration as run-time input, GPUs); `meteor2_npu.pt` / `.onnx` / `.param.yaml` — NPU form (learned low-rank lift, standard operators only); `SHA256SUMS` | Apache-2.0 |
| METEOR2 Nano (model) | checkpoint and plain ONNX for the 1-camera generation | **coming soon** |

### Reproduce the released model end to end

Every step below was run on a workstation (one data-center GPU, TensorRT 8.6) with exactly these files; the
full record with timings is in [REPRODUCE.md §8](docs/REPRODUCE.md#8-deployment--the-verified-release-path).

```bash
# 0. code + artefacts
git clone https://github.com/tier4/METEOR && cd METEOR
pip install -U huggingface_hub onnxruntime opencv-python numpy
hf download AutowareFoundation/meteor --local-dir models
hf download AutowareFoundation/meteor-demo-scenes --repo-type dataset --local-dir data
sha256sum -c models/SHA256SUMS --ignore-missing && (cd data && sha256sum -c SHA256SUMS --quiet)

# 1. does the ONNX run?  CPU, ~4 s per frame, prints every output tensor -> "SMOKE PASS"
python3 hf/onnx_smoke_test.py --onnx models/meteor_v157c3Z.onnx --root data/valday --frame 40

# 2. TensorRT engine on any NVIDIA GPU: plugin-free fp16, ~10 min, 194 MB   (pip install tensorrt pycuda)
python3 deploy/build_engine_fp16.py models/meteor_v157c3Z.onnx out/meteor_v157_fp16.engine 8

# 3. the 12-task demo video on the six scenes (same renderer as the Orin demo; ~30 ms inference on a data-center GPU)
mkdir -p out/demo6 && for r in highway_day mountain_day arterial_day valday valcurve fast; do \
  s=$(cat data/$r/scenes.txt); ln -sfn $PWD/data/$r/$s out/demo6/; echo $s >> out/demo6/scenes.txt; done
METEOR_TH2D=0.30 METEOR_SEG2D_OVERLAY=0 METEOR_OCC_PANEL=0 METEOR_2D_HIDE=7 PYTHONPATH=. \
python3 deploy/orin_realtime.py --engine out/meteor_v157_fp16.engine --root out/demo6 --out out/demo6.mp4

# 4. Jetson AGX Orin, INT8 (~70 ms): lift plugin + on-device real-frame calibration, see deploy/README.md §6-7
python3 deploy/cpp/liftbench/plugin/make_plugin_onnx.py --onnx models/meteor_v157c3Z.onnx \
    --tables models/lift_plugin_tables_r64 --out out/meteor_v157c3Z_final.onnx
#   then on the Orin: python3 deploy/orin_build_int8.py --onnx ... --companion <fp16 engine> --roots data/fast --sparse

# 5. re-export or fine-tune from the checkpoint (needs torch + this repo)
python3 deploy/export_onnx.py --ckpt models/meteor_v157.pt --model v52 --n-cams 8 --drop unk,pl,flow \
    --uint8-in --argmax-out --lane-logits --seg-bias "1:0.5,3:1.5,4:1.0,5:0.6,6:0.5" --no-hist --depth-mean \
    --no-intent --out out/meteor_v157c3Z_reexport.onnx   # add --with-lidar for the LiDAR-input variant
#    --no-intent reproduces the published interface; without it the graph takes the driving-command
#    input intent [1,3] (all zeros = no command, which applies the planner's learned no-command bias)
```

`hf/onnx_smoke_test.py` is the reference for the input contract (RGB uint8 `[1,8,3,432,768]`, `K`,
`T_cam_ego`, `v0`); `models/meteor_v157.param.yaml` lists every output tensor. TensorRT plans are not
distributed because they are specific to the GPU and TensorRT version. Maintainers publish a new
release with `python3 hf/publish_to_hf.py --namespace AutowareFoundation` (cards in `hf/MODEL_CARD.md`,
`hf/DATASET_CARD.md`; staging layout in the script's docstring).

## Quickstart

```bash
# 1) Raw Co-MLOps recordings -> training GT (17 stages, resumable, scene-parallel)
python3 bevlane/convert_dtset.py --scenes scene_list.txt --workers 12
python3 bevlane/make_consensus_gt.py --scenes scene_list.txt --workers 16

# 2) Train / fine-tune (8 GPUs). The essential levers of the released recipe; task loss
#    weights and the reasoning behind each flag are in docs/TRAINING.md
METEOR_ZERO_HIST=1 torchrun --nproc_per_node=8 bevlane/train.py --model v52 --batch 2 --sync-bn \
  --epochs 3 --lr 5e-5 --train-list scene_list.txt --gt-key gt_cons --train-bg --aug \
  --paint-seg 2,3,4,5,6,7,8,13 --gt-valid --delta-stat --semantic-ego --freeze-ego \
  --depth-slim 0.5 --depth-slim-force --ema 0.999 --ema-exclude seg_head. \
  --init-ckpt models/meteor_v157.pt --out out/ckpt_ft
#    2:4 sparse trunk (how v157 was made from the dense model): add --sparse-24 --sparse-ramp-steps 3750 \
#      --sparse-exclude ego_stem,sem_ego,delta_stat,agent_delta,traj_stem,tfuse3,tgate,ctx,refiner.e2e,risk_head,tl_stem,tl_head

# 3) Export for the Orin and build
python3 deploy/export_onnx.py --ckpt out/ckpt_ft/last.pt --model v52 --n-cams 8 \
  --drop unk,pl,flow --uint8-in --argmax-out --lane-logits --seg-bias "1:0.5,3:1.5,4:1.0,5:0.6,6:0.5" \
  --no-hist --depth-mean [--with-lidar] --out out/meteor_prod.onnx
python3 deploy/cpp/liftbench/plugin/make_plugin_onnx.py --onnx out/meteor_prod.onnx \
  --tables models/lift_plugin_tables_r64 --out out/meteor_final.onnx
# on the Orin: deploy/orin_build_int8.py --onnx out/meteor_final.onnx --companion <fp16 engine> --sparse --calib 96

# 4) Local multi-task demo video straight from a checkpoint (PyTorch, no export)
python3 bevlane/demo_rgbd_bev.py --model v52 --n-seg2d 21 --ckpt models/meteor_v157.pt \
  --show-seg2d --guard --seg-fuse --unk2d --scenes <SCENE ...> --out out/demo.mp4

# 5) METEOR2 F3 trajectory refinement head: cache -> train -> closed-loop check (add --npu 1 for the accelerator-graph head)
python3 bevlane/dump_f3_cache.py <METEOR2 ckpt> scene_list.txt out/f3_cache
python3 bevlane/train_f3.py --cache out/f3_cache --arm single --out out/f3_single
METEOR_F3_HEAD=out/f3_single/best.pt python3 bevlane/closed_loop_eval.py --ckpt <METEOR2 ckpt> --list val.lst

# 6) METEOR2 on KITScenes (public benchmark): download -> convert -> fine-tune -> evaluate (docs/KITSCENES.md)
python3 tools/kitscenes/download_kitscenes.py --root /data/kitscenes --index <archive index csv> val train
KITS_DL=/data/kitscenes HR=/data/kitscenes_hr bash tools/kitscenes/convert_all.sh
INIT=<METEOR2 ckpt> VARIANT=full HR=/data/kitscenes_hr bash tools/kitscenes/finetune.sh     # full | nomap | camonly
METEOR_RMAP_ROUTE=lanelet METEOR_RMAP_HIST=past64 METEOR_ABSENT_CAMS=6 \
METEOR_RMAP_ROUTE_DENY=tools/kitscenes/route_unmatched_scenes.txt \
python3 bevlane/kitscenes_eval.py full=out/kits_ft/ckpt_kits_full/last.pt --hr-root /data/kitscenes_hr
```

More recipes: [docs/TRAINING.md](docs/TRAINING.md) · [docs/DEMO.md](docs/DEMO.md) ·
[docs/REPRODUCE.md](docs/REPRODUCE.md) · [docs/KITSCENES.md](docs/KITSCENES.md)

## Repository layout

```
bevlane/                 training, GT generation, evaluation
  model.py               model zoo (v52 = DepthSegIPMNetV52: 12 tasks, refiner, optional inputs)
  train.py               DDP trainer: levers --sparse-24/--sparse-ramp-steps/--sparse-exclude,
                         --ema-exclude, --dense-teacher, --depth-slim(-force), --hist-lr-mult, --val-hs
  dataset.py             multi-task dataset (t4dataset + Cosmos, LiDAR raster, radar raster, SD map, history)
  extract_*.py, make_consensus_gt.py, render_vector_gt.py   the autolabel factory stages
  probe_net.py           the ONLY correct way to build a model for probes (strict-checked)
  closed_loop_eval.py    closed-loop chain evaluation (the judge's primary metric)
  eval_adverse.py        adverse / cracked / night-rain-reflection holdouts
  demo_rgbd_bev.py       local 12-task demo renderer
  probe_*.py (45)        one-question diagnostic probes
  meteorite.py           METEOR2 / METEOR2 Nano network (internal name METEORite): low-rank learned lift,
                         accelerator export path (standard ONNX operators only, static shapes)
  train_meteorite.py     METEOR2 trainer (geometric-lift distillation, QAT / 2:4 robustness via robust_train.py)
  polar_lift.py          METEOR2 Nano polar lift (Conv / Pool / Concat only)
  rowband_lift.py        row-band lift variant for Conv-only accelerators
  train_f3.py            F3 trajectory refinement head (bounded residual on the selected hypothesis; --npu 1 for the accelerator graph)
  f3_refine.py           F3 head at inference (METEOR_F3_HEAD: closed_loop_eval, demo); dump_f3_cache.py builds its training cache
  route_corridor.py      lane-level route corridor from a Lanelet2 HD map (optional route / map inputs, KITScenes)
  kitscenes_eval.py      KITScenes trajectory metrics: ADE@1/2/3s, FDE@3s on the 202 val keyframes (--lidar / --radar inputs)
  radar_bev.py           radar detections -> 6-channel BEV raster (optional radar input, METEOR_RADAR_ROOT)
deploy/                  export + TensorRT runtimes
  export_onnx.py         --no-hist / --depth-mean / --with-lidar / --uint8-in / --argmax-out
  runtime.py             Python TensorRT runtime (CUDA Graph, pinned zero-copy inputs, LiDAR)
  orin_realtime.py, orin_render.py, viz_np.py   pipelined demo + renderer (reference look)
  orin_build_int8.py     real-frame INT8 calibration (feeds real LiDAR when present)
  cpp/                   C++ runtime: meteor_rt.* (engine, graph, plugin), realtime_main.cpp,
                         render.cpp (parity with Python), liftbench/ (CUDA lift plugin)
  orin/                  Orin-side scripts (demo.sh, demo_cpp.sh, bench, health checks, job template)
  build_engine_fp16.py   plugin-free fp16 engine for any NVIDIA GPU (the workstation reproduction path)
  export_mite_ckpt.py    METEOR2 checkpoint -> ONNX (--npu npu: strict accelerator graph; parity-checked against PyTorch)
  npu_lint.py            operator / shape lint of an ONNX graph against accelerator-style constraints
tools/kitscenes/         KITScenes: download, conversion to the bevlane layout, auto-label box GT, fine-tune launcher,
                         radar points (kits_radar_extract.py, kits_radar_to_bevlane.py)
hf/                      Hugging Face release: model / dataset cards, publish_to_hf.py, onnx_smoke_test.py
docs/                    architecture / data pipeline / training / demo / quickstart / reproduce / KITScenes
comlops-*.csv            2D taxonomies (21-class semantic, 10-class instance)
out/                     created at run time for checkpoints, engines and videos (git-ignored)
```

## Talk & material

[GTC 2026 S81897](https://www.nvidia.com/ja-jp/gtc/session-catalog/sessions/gtc26-s81897/) —
the talk slides and the executive deck are distributed outside the repository (binaries are not tracked).
A technical write-up will be published separately.

## License

Apache License 2.0 — the same license as [Autoware](https://github.com/autowarefoundation/autoware_universe).
See [LICENSE](LICENSE). The pretrained weights and the demo scenes on Hugging Face carry their own
license fields (Apache-2.0 for the model, CC-BY-4.0 for the demo scenes).

## Citation

If you use METEOR in your work, please cite it (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{umeda2026meteor,
  author  = {Umeda, Dan},
  title   = {{METEOR}: Multi-task Estimation of Traffic Elements, Objects \& Roads},
  year    = {2026},
  url     = {https://github.com/tier4/METEOR},
  note    = {Surround-view multi-task driving network trained on auto-generated labels; NVIDIA GTC 2026 session S81897}
}
```

## Documentation

| Doc | Contents |
|---|---|
| [QUICKSTART.md](docs/QUICKSTART.md) | shortest path from the published artefacts to an inference video |
| [REPRODUCE.md](docs/REPRODUCE.md) | running this on another machine: environment, data layout, how a round is supervised, the verified release path (§8) |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | stage-by-stage tensor shapes, params & FLOPs, depth-gated IPM |
| [DATA_PIPELINE.md](docs/DATA_PIPELINE.md) | the autolabel factory, taxonomies, quality gates |
| [TRAINING.md](docs/TRAINING.md) | losses, curricula, rolling rounds, operational notes |
| [DEMO.md](docs/DEMO.md) | demo tooling and video layouts |
| [KITSCENES.md](docs/KITSCENES.md) | METEOR2 on KITScenes: conversion, radar points, fine-tune variants, evaluation protocol |

### Silent failures we learned to test for

A training round can run to completion, log healthy numbers and still be worthless. The
ones that actually happened here, each with a detection rule now in the loop: NaN-poisoned
heads; a chain glob that restarted the same round for 40 hours; distillation dominated by
road area; code not synced to the remote; an EMA guard measuring the wrong weights; the
"best" checkpoint of a continuation round being epoch 0; requires_grad flipped after DDP;
**zero temporal history in every E2E round**; a lever silently overridden by init matching;
probes built with `strict=False` measuring a different model; comparing epoch-0 bests
against final epochs. The detection rules live in [docs/TRAINING.md](docs/TRAINING.md) and
[docs/REPRODUCE.md](docs/REPRODUCE.md); the deployment-side ones in [deploy/README.md](deploy/README.md) §6.

## Roadmap (open items)

- Promote the 2:4 sparse trunk (the released v157) to the device default; the dense baseline is still the default on our Orin.
- Ship the LiDAR-capable export as the single engine, with LiDAR as a runtime switch (the host-side presence flag is in place).
- A history-aware line trained from scratch (the temporal memory is unused today; a history-aware engine costs about +22 ms on the Orin) — one run is in progress.
- Release the METEOR2 and METEOR2 Nano weights (code is already here).
- Public-benchmark evaluation: METEOR2 is now reported on KITScenes and nuScenes; still open are the METEOR line itself and releasing the nuScenes conversion and vehicle-AP evaluation tools, so accuracy can be reported in comparable terms.
- An Autoware (ROS 2) node around the released ONNX; today METEOR ships with its own Python and C++ runtimes.
- VLA support: a vision-language-action layer on top of METEOR's BEV features for long-tail understanding, instruction following and explanations, with METEOR's driving-command input as the interface.

---

<div align="center">
<sub>METEOR — because it came from CoMET. ☄️<br/>
Built on the CoMET autolabeling foundation of the <a href="https://co-mlops.tier4.jp/"><b>Co-MLOps</b></a> project
· presented at <a href="https://www.nvidia.com/ja-jp/gtc/session-catalog/sessions/gtc26-s81897/">NVIDIA GTC 2026 (S81897)</a>.<br/>
Labels by machines. Code by <b>Claude Fable 5</b>. Direction by humans.</sub>
</div>
