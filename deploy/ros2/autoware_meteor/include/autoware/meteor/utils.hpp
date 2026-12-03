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

// Model input resolution and BEV det grid (models/meteor_v157.param.yaml)
constexpr int kImgW = 768;
constexpr int kImgH = 432;
constexpr int kDetH = 400;
constexpr int kDetW = 250;
constexpr float kDetRes = 0.4f;

// Intrinsics for the model input: the 3x3 block of `p` (row-major 3x4 projection of the
// rectified image) when it is set, else `k` (row-major 3x3); rows 0 and 1 scaled from
// (src_w, src_h) to 768x432 as deploy/t4input.py does.
std::array<float, 9> scale_intrinsics(
  const std::array<double, 9> & k, const std::array<double, 12> & p, int src_w, int src_h);

// bevlane/extract_lidar_bev.py::raster: ego-frame points (x, y, z) -> [4, 400, 250] f32
// (log1p count, max z, mean z, occupancy), z clipped to [-1, 4]. `out` is overwritten.
void raster_lidar_bev(const std::vector<std::array<float, 3>> & pts, float * out);

// Ego plan mode: argmax of the 3 logits with `hysteresis` added to `prev_mode` (render.cpp).
int select_ego_mode(const float * logits, int n_modes, int prev_mode, float hysteresis);

// nav_msgs/OccupancyGrid layout for an engine BEV grid [H, W] (row 0 = farthest ahead, col 0 =
// farthest left): grid width = H along +x, height = W along +y, identity orientation, origin at
// the rear-right corner. Returns the data index of engine cell (row, col).
inline size_t grid_index(int row, int col, int H, int W)
{
  return static_cast<size_t>(W - 1 - col) * H + static_cast<size_t>(H - 1 - row);
}

// render.cpp groundPoint: ray through pixel (u, v) of a 768x432 camera (K row-major 3x3,
// T = T_cam_ego row-major 4x4) intersected with the ego plane z = ground_z. False if it misses.
bool ground_point(
  double u, double v, const float * K, const float * T, double ground_z, double & x, double & y);

// render.cpp "2D obs -> BEV": class-0 2D boxes lifted to the ego frame (ground contact first,
// else median depth_mean around the box), kept within |x| <= 60, |y| <= 25 m, greedy 1.5 m NMS.
struct Obstacle
{
  float x, y, sc, width, height;  // width / height: 2D box size at the lifted range [m]
};
std::vector<Obstacle> lift_unknown_2d(
  const std::vector<std::vector<Box2D>> & boxes, const float * K, const float * Tc,
  const float * depth_mean, int dm_h, int dm_w, float thresh);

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

}  // namespace autoware::meteor

#endif  // AUTOWARE__METEOR__UTILS_HPP_
