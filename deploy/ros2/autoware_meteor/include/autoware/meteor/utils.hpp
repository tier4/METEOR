// Pure helpers of the METEOR node (no ROS / CUDA): unit-tested on CPU.
#ifndef AUTOWARE__METEOR__UTILS_HPP_
#define AUTOWARE__METEOR__UTILS_HPP_

#include "decode.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace autoware::meteor
{

// BEV det grid (models/meteor_v157.param.yaml, models/meteor2/meteor2_gather.param.yaml). The
// model input resolution comes from the engine (imgs [1, N, 3, H, W]).
constexpr int kDetH = 400;
constexpr int kDetW = 250;
constexpr float kDetRes = 0.4f;

// Intrinsics for the model input: the 3x3 block of `p` (row-major 3x4 projection of the
// rectified image) when it is set, else `k` (row-major 3x3); rows 0 and 1 scaled from
// (src_w, src_h) to the model input (dst_w, dst_h) as deploy/t4input.py does.
std::array<float, 9> scale_intrinsics(
  const std::array<double, 9> & k, const std::array<double, 12> & p, int src_w, int src_h,
  int dst_w, int dst_h);

// bevlane/extract_lidar_bev.py::raster: ego-frame points (x, y, z) -> [4, 400, 250] f32
// (log1p count, max z, mean z, occupancy), z clipped to [-1, 4]. `out` is overwritten.
void raster_lidar_bev(const std::vector<std::array<float, 3>> & pts, float * out);

// Camera set matching. stamps[c] = stamps [s] of the images held for camera c (any order). Tries the
// anchor camera's stamps newer than `after`, newest first; picks for every camera the image closest to
// that anchor stamp and accepts the set when max - min of the picked stamps <= tol. Returns the picked
// index per camera (index into stamps[c]), or an empty vector when no anchor stamp gives such a set.
std::vector<size_t> match_camera_set(
  const std::vector<std::vector<double>> & stamps, size_t anchor, double after, double tol);

// Ego plan mode: argmax of the 3 logits with `hysteresis` added to `prev_mode` (render.cpp).
int select_ego_mode(const float * logits, int n_modes, int prev_mode, float hysteresis);

// nav_msgs/OccupancyGrid layout for an engine BEV grid [H, W] (row 0 = farthest ahead, col 0 =
// farthest left): grid width = H along +x, height = W along +y, identity orientation, origin at
// the rear-right corner. Returns the data index of engine cell (row, col).
inline size_t grid_index(int row, int col, int H, int W)
{
  return static_cast<size_t>(W - 1 - col) * H + static_cast<size_t>(H - 1 - row);
}

// render.cpp groundPoint: ray through pixel (u, v) of a model-input camera (K row-major 3x3,
// T = T_cam_ego row-major 4x4) intersected with the ego plane z = ground_z. False if it misses.
bool ground_point(
  double u, double v, const float * K, const float * T, double ground_z, double & x, double & y);

// render.cpp "2D obs -> BEV": class-0 2D boxes lifted to the ego frame (ground contact first,
// else median depth_mean around the box), kept within |x| <= 60, |y| <= 25 m, greedy 1.5 m NMS.
struct Obstacle
{
  float x, y, sc, width, height;  // width / height: 2D box size at the lifted range [m]
};
// Boxes, K and depth_mean are at the model input resolution img_w x img_h.
std::vector<Obstacle> lift_unknown_2d(
  const std::vector<std::vector<Box2D>> & boxes, const float * K, const float * Tc,
  const float * depth_mean, int dm_h, int dm_w, int img_w, int img_h, float thresh);

// runtime.py _box_nms: boxes in descending score order; drops a box whose centre lies
// inside an already kept same-class box (half extents * shrink + margin, in its yaw frame)
std::vector<Box3D> box_nms(const std::vector<Box3D> & boxes, float shrink = 0.8f, float margin = 0.2f);

// runtime.stationary_head_healthy: INT8 can collapse the stationary logit to a constant.
bool stationary_head_healthy(const float * stat, size_t n);

// 3D occupancy [C=10, Z=16, 200, 200] logits -> occupied voxels (infer_t4dataset.py):
// label = argmax of classes 1..9, kept if 1 - p(free) > 0.92 (vegetation 7, building 8) or 0.55.
// Voxel centre: x = 40 - (row + 0.5) * 0.4, y = 40 - (col + 0.5) * 0.4, z = -1 + (k + 0.5) * 0.4.
struct Voxel
{
  float x, y, z, conf;
  uint8_t label;
};
std::vector<Voxel> decode_occupancy(const float * occ, int C, int Z, int H, int W);

// METEOR2 3D boxes (meteor2_gather.param.yaml host_defaults): peak = sigmoid(hm) equal to its
// 5x5 max, score > thresh, best `topk`; l = exp(reg2), w = exp(reg3), yaw = 0.5 * atan2(reg4, reg5)
// (box axis: front / back not resolved). hm [C, H, W], reg [6, H, W].
std::vector<Box3D> decode_boxes_meteor2(
  const float * hm, const float * reg, int C, int H, int W, float thresh, int topk);

// Ego motion sample: time [s], pose in any fixed frame (x, y [m], yaw [rad]) and speed [m/s].
struct EgoSample
{
  double t, x, y, yaw, v;
};

// pose / speed at time t, linear in t between samples (yaw along the shorter arc); clamped to the
// first / last sample outside [s.front().t, s.back().t]. `s` must be non-empty and ascending in t.
EgoSample ego_pose_at(const std::vector<EgoSample> & s, double t);

// bevlane/dataset.py rmap_inputs "hist" (METEOR2 input ego_hist [32]): poses at t - 0.5 k, k = 0..9,
// linearly interpolated from `s` (ascending t); row k (newest first) = (speed / 10, long. accel / 3,
// yaw rate / 0.5, curvature / 0.1) over [t - 0.5 (k + 1), t - 0.5 k], clipped as in training.
// Rows reaching before s.front().t are zeros. Queries after s.back().t use s.back().
std::array<float, 32> ego_history(const std::vector<EgoSample> & s, double t);

// bevlane/dataset.py causal_acc (METEOR2 input acc): (v(t) - v(t - window)) / window, clipped to
// +-8 m/s^2; 0 when the history does not reach t - window. Training used 2 frames at 5 Hz = 0.4 s.
float causal_acc(const std::vector<EgoSample> & s, double t, double window = 0.4);

// argmax over C channels of [C, plane] logits -> uint8 class ids
void argmax_channels(const float * x, int C, size_t plane, uint8_t * out);

// METEOR2 depth bins: exp(linspace(log(d_min), log(d_max), n)) (bevlane/meteorite.py depth_bin_edges)
std::vector<float> depth_bins(int n, float d_min, float d_max);

// expected depth sum_d softmax(logit)_d * bins[d] of [D, plane] logits -> [plane] metres
void expected_depth(const float * logit, int D, size_t plane, const float * bins, float * out);

}  // namespace autoware::meteor

#endif  // AUTOWARE__METEOR__UTILS_HPP_
