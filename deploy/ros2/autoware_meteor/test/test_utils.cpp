#include "autoware/meteor/utils.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

using autoware::meteor::kDetH;
using autoware::meteor::kDetW;

TEST(MeteorUtils, ScaleIntrinsicsPrefersP)
{
  std::array<double, 9> k{1000, 0, 960, 0, 1000, 540, 0, 0, 1};
  std::array<double, 12> p{};
  auto out = autoware::meteor::scale_intrinsics(k, p, 1920, 1080);  // P unset -> K
  EXPECT_FLOAT_EQ(out[0], 400.f);
  EXPECT_FLOAT_EQ(out[2], 384.f);
  EXPECT_FLOAT_EQ(out[4], 400.f);
  EXPECT_FLOAT_EQ(out[5], 216.f);
  EXPECT_FLOAT_EQ(out[8], 1.f);
  p = {800, 0, 900, 0, 0, 800, 500, 0, 0, 0, 1, 0};
  out = autoware::meteor::scale_intrinsics(k, p, 1920, 1080);
  EXPECT_FLOAT_EQ(out[0], 320.f);
  EXPECT_FLOAT_EQ(out[5], 200.f);
}

TEST(MeteorUtils, RasterMatchesPythonReference)
{
  // two points in cell (r=0, c=0), one in (r=10, c=20), one out of range, one with z clipped
  std::vector<std::array<float, 3>> pts = {
    {79.9f, 49.9f, 0.5f}, {79.8f, 49.7f, 1.5f}, {75.9f, 41.9f, 9.f}, {-81.f, 0.f, 0.f}};
  std::vector<float> lb(4 * kDetH * kDetW, -7.f);
  autoware::meteor::raster_lidar_bev(pts, lb.data());
  const size_t plane = kDetH * kDetW;
  EXPECT_FLOAT_EQ(lb[0], std::log1p(2.f));
  EXPECT_FLOAT_EQ(lb[plane], 1.5f);
  EXPECT_FLOAT_EQ(lb[2 * plane], 1.0f);
  EXPECT_FLOAT_EQ(lb[3 * plane], 1.0f);
  const size_t i = 10 * kDetW + 20;
  EXPECT_FLOAT_EQ(lb[plane + i], 4.f);  // clipped
  EXPECT_FLOAT_EQ(lb[3 * plane + i], 1.f);
  EXPECT_FLOAT_EQ(lb[1], 0.f);  // empty cell zeroed
  EXPECT_FLOAT_EQ(lb[plane + 1], 0.f);
}

TEST(MeteorUtils, EgoModeHysteresis)
{
  const float lg[3] = {1.0f, 1.2f, 0.0f};
  EXPECT_EQ(autoware::meteor::select_ego_mode(lg, 3, -1, 0.35f), 1);
  EXPECT_EQ(autoware::meteor::select_ego_mode(lg, 3, 0, 0.35f), 0);  // keeps previous
  EXPECT_EQ(autoware::meteor::select_ego_mode(lg, 3, 2, 0.35f), 1);
}

TEST(MeteorUtils, GridIndexAxes)
{
  using autoware::meteor::grid_index;
  // OccupancyGrid origin (-80, -50), width = H along +x: engine (0, 0) is +80 m ahead, +50 m left
  EXPECT_EQ(grid_index(0, 0, kDetH, kDetW), static_cast<size_t>(kDetW - 1) * kDetH + kDetH - 1);
  EXPECT_EQ(grid_index(kDetH - 1, kDetW - 1, kDetH, kDetW), 0u);  // rear right corner
  EXPECT_EQ(grid_index(kDetH - 1, kDetW - 2, kDetH, kDetW), static_cast<size_t>(kDetH));  // +y one row
}

namespace
{
// camera at ego (0, 0, 1.5) looking along +x; optical x = -y_ego, y = -z_ego, z = x_ego
const float kK[9] = {400, 0, 384, 0, 400, 216, 0, 0, 1};
const float kT[16] = {0, -1, 0, 0, 0, 0, -1, 1.5f, 1, 0, 0, 0, 0, 0, 0, 1};
}  // namespace

TEST(MeteorUtils, GroundPoint)
{
  double x = 0, y = 0;
  ASSERT_TRUE(autoware::meteor::ground_point(424, 276, kK, kT, 0.0, x, y));
  EXPECT_NEAR(x, 10.0, 1e-6);
  EXPECT_NEAR(y, -1.0, 1e-6);
  EXPECT_FALSE(autoware::meteor::ground_point(424, 200, kK, kT, 0.0, x, y));  // above horizon
}

TEST(MeteorUtils, LiftUnknown2d)
{
  // bottom centre (424, 276) -> ground (10, -1); a weaker box 0.4 m away is suppressed,
  // a non-obs class and a box below threshold are ignored
  std::vector<std::vector<Box2D>> boxes = {{
    {0, 0.9f, 424, 256, 40, 40}, {0, 0.8f, 440, 256, 40, 40}, {1, 0.9f, 300, 256, 40, 40},
    {0, 0.1f, 300, 256, 40, 40}}};
  std::vector<float> dm(4 * 4, 10.f);
  const auto obs = autoware::meteor::lift_unknown_2d(boxes, kK, kT, dm.data(), 4, 4, 0.3f);
  ASSERT_EQ(obs.size(), 1u);
  EXPECT_NEAR(obs[0].x, 10.f, 1e-4);
  EXPECT_NEAR(obs[0].y, -1.f, 1e-4);
  EXPECT_NEAR(obs[0].width, 0.1f * std::hypot(10.f, 1.f), 1e-4);
}

TEST(MeteorUtils, BoxNms)
{
  // 4.5 x 2 m vehicle; a same-class centre 1 m ahead is a duplicate, a VRU there or 5 m ahead is not
  const std::vector<Box3D> in{
    {0, 0.9f, 10.f, 0.f, 4.5f, 2.f, 0.f}, {0, 0.8f, 11.f, 0.f, 4.5f, 2.f, 0.f},
    {1, 0.7f, 11.f, 0.f, 0.6f, 0.6f, 0.f}, {0, 0.6f, 15.f, 0.f, 4.5f, 2.f, 0.f}};
  const auto out = autoware::meteor::box_nms(in);
  ASSERT_EQ(out.size(), 3u);
  EXPECT_FLOAT_EQ(out[1].x, 11.f);
  EXPECT_EQ(out[1].cls, 1);
  EXPECT_FLOAT_EQ(out[2].x, 15.f);
}

TEST(MeteorUtils, StationaryHeadHealthy)
{
  std::vector<float> flat(100, 0.3f), live(100, 0.f);
  live[3] = 2.f;
  EXPECT_FALSE(autoware::meteor::stationary_head_healthy(flat.data(), flat.size()));
  EXPECT_TRUE(autoware::meteor::stationary_head_healthy(live.data(), live.size()));
}

TEST(MeteorUtils, DecodeOccupancy)
{
  constexpr int C = 10, Z = 2, H = 3, W = 4, plane = Z * H * W;
  std::vector<float> occ(C * plane, -20.f);
  for (int v = 0; v < plane; ++v) occ[v] = 0.f;  // free logit 0, everything else -20: all free
  occ[7 * plane + 0] = 0.5f;                      // vegetation, conf 0.62 < 0.92: dropped
  occ[1 * plane + 1] = 0.5f;                      // obstacle, conf 0.62 > 0.55: kept
  const int v = (1 * H + 2) * W + 3;              // k=1, row=2, col=3
  occ[2 * plane + v] = 10.f;                      // vehicle
  const auto vox = autoware::meteor::decode_occupancy(occ.data(), C, Z, H, W);
  ASSERT_EQ(vox.size(), 2u);
  EXPECT_EQ(vox[0].label, 1);
  EXPECT_NEAR(vox[0].conf, 1.f - 1.f / (1.f + std::exp(0.5f)), 1e-5);
  EXPECT_EQ(vox[1].label, 2);
  EXPECT_FLOAT_EQ(vox[1].x, 39.f);
  EXPECT_FLOAT_EQ(vox[1].y, 38.6f);
  EXPECT_FLOAT_EQ(vox[1].z, -0.4f);
}
