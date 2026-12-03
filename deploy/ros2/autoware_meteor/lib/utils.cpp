#include "autoware/meteor/utils.hpp"

#include <algorithm>
#include <cmath>

namespace autoware::meteor
{

std::array<float, 9> scale_intrinsics(
  const std::array<double, 9> & k, const std::array<double, 12> & p, int src_w, int src_h)
{
  std::array<float, 9> out{};
  const bool use_p = p[0] != 0.0;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out[r * 3 + c] = static_cast<float>(use_p ? p[r * 4 + c] : k[r * 3 + c]);
    }
  }
  const float sx = static_cast<float>(kImgW) / static_cast<float>(src_w);
  const float sy = static_cast<float>(kImgH) / static_cast<float>(src_h);
  for (int c = 0; c < 3; ++c) {
    out[c] *= sx;
    out[3 + c] *= sy;
  }
  return out;
}

void raster_lidar_bev(const std::vector<std::array<float, 3>> & pts, float * out)
{
  constexpr float z0 = -1.0f, z1 = 4.0f;
  constexpr size_t plane = static_cast<size_t>(kDetH) * kDetW;
  std::vector<float> cnt(plane, 0.f), zsum(plane, 0.f), zmax(plane, z0);
  for (const auto & q : pts) {
    if (!std::isfinite(q[0]) || !std::isfinite(q[1]) || !std::isfinite(q[2])) continue;
    // truncation toward zero, as numpy astype(int32)
    const int r = static_cast<int>((80.0f - q[0]) / kDetRes);
    const int c = static_cast<int>((50.0f - q[1]) / kDetRes);
    if (r < 0 || r >= kDetH || c < 0 || c >= kDetW) continue;
    const float z = std::clamp(q[2], z0, z1);
    const size_t i = static_cast<size_t>(r) * kDetW + c;
    cnt[i] += 1.f;
    zsum[i] += z;
    zmax[i] = std::max(zmax[i], z);
  }
  for (size_t i = 0; i < plane; ++i) {
    const bool occ = cnt[i] > 0.f;
    out[i] = std::log1p(cnt[i]);
    out[plane + i] = occ ? zmax[i] : 0.f;
    out[2 * plane + i] = occ ? zsum[i] / cnt[i] : 0.f;
    out[3 * plane + i] = occ ? 1.f : 0.f;
  }
}

int select_ego_mode(const float * logits, int n_modes, int prev_mode, float hysteresis)
{
  int best = 0;
  float best_v = -INFINITY;
  for (int i = 0; i < n_modes; ++i) {
    const float v = logits[i] + (i == prev_mode ? hysteresis : 0.f);
    if (v > best_v) {
      best_v = v;
      best = i;
    }
  }
  return best;
}

bool ground_point(
  double u, double v, const float * K, const float * T, double ground_z, double & x, double & y)
{
  // camera centre c = -R^T t ; direction d = R^T K^-1 [u v 1]
  const double dc[3] = {(u - K[2]) / K[0], (v - K[5]) / K[4], 1.0};
  double c[3], d[3];
  for (int r = 0; r < 3; ++r) {
    c[r] = -(T[0 * 4 + r] * T[3] + T[1 * 4 + r] * T[7] + T[2 * 4 + r] * T[11]);
    d[r] = T[0 * 4 + r] * dc[0] + T[1 * 4 + r] * dc[1] + T[2 * 4 + r] * dc[2];
  }
  if (d[2] >= -1e-6) return false;
  const double lam = (ground_z - c[2]) / d[2];
  if (lam <= 0) return false;
  x = c[0] + lam * d[0];
  y = c[1] + lam * d[1];
  return true;
}

std::vector<Obstacle> lift_unknown_2d(
  const std::vector<std::vector<Box2D>> & boxes, const float * K, const float * Tc,
  const float * depth_mean, int dm_h, int dm_w, float thresh)
{
  std::vector<Obstacle> cand;
  for (size_t i = 0; i < boxes.size(); ++i) {
    const float * Kc = K + i * 9;
    const float * T = Tc + i * 16;
    const float * dm = depth_mean + i * static_cast<size_t>(dm_h) * dm_w;
    for (const auto & b : boxes[i]) {
      if (b.cls != 0 || b.sc < thresh) continue;
      double pe[3] = {0, 0, 0}, d = 0, gx, gy;
      if (
        ground_point(b.cx, b.cy + 0.5 * b.h, Kc, T, 0.0, gx, gy) && std::hypot(gx, gy) > 1.5 &&
        std::hypot(gx, gy) < 60.0) {
        pe[0] = gx;
        pe[1] = gy;
        d = std::hypot(gx, gy);
      } else {
        const int u = std::clamp(static_cast<int>(b.cx / kImgW * dm_w), 0, dm_w - 1);
        const int v = std::clamp(static_cast<int>((b.cy + 0.35 * b.h) / kImgH * dm_h), 0, dm_h - 1);
        std::vector<double> win;
        for (int vv = std::max(0, v - 2); vv < std::min(dm_h, v + 3); ++vv) {
          for (int uu = std::max(0, u - 2); uu < std::min(dm_w, u + 3); ++uu) {
            win.push_back(dm[static_cast<size_t>(vv) * dm_w + uu]);
          }
        }
        std::sort(win.begin(), win.end());
        d = win[win.size() / 2];
        if (!(1.5 < d && d < 50.0)) continue;
        const double pc[3] = {(b.cx - Kc[2]) / Kc[0] * d, (b.cy - Kc[5]) / Kc[4] * d, d};
        const double q[3] = {pc[0] - T[3], pc[1] - T[7], pc[2] - T[11]};
        for (int r = 0; r < 3; ++r) {
          pe[r] = T[0 * 4 + r] * q[0] + T[1 * 4 + r] * q[1] + T[2 * 4 + r] * q[2];
        }
      }
      if (std::fabs(pe[0]) > 60 || std::fabs(pe[1]) > 25) continue;
      cand.push_back(
        {static_cast<float>(pe[0]), static_cast<float>(pe[1]), b.sc,
         static_cast<float>(b.w / Kc[0] * d), static_cast<float>(b.h / Kc[4] * d)});
    }
  }
  std::stable_sort(
    cand.begin(), cand.end(), [](const Obstacle & a, const Obstacle & b) { return a.sc > b.sc; });
  std::vector<Obstacle> kept;
  for (const auto & c : cand) {
    const bool far = std::none_of(kept.begin(), kept.end(), [&](const Obstacle & k) {
      return (c.x - k.x) * (c.x - k.x) + (c.y - k.y) * (c.y - k.y) <= 2.25f;
    });
    if (far) kept.push_back(c);
  }
  return kept;
}

std::vector<Box3D> box_nms(const std::vector<Box3D> & boxes, float shrink, float margin)
{
  std::vector<Box3D> kept;
  for (const auto & b : boxes) {
    const bool dup = std::any_of(kept.begin(), kept.end(), [&](const Box3D & k) {
      if (k.cls != b.cls) return false;
      const float dx = b.x - k.x, dy = b.y - k.y;
      const float c = std::cos(k.yaw), s = std::sin(k.yaw);
      return std::abs(c * dx + s * dy) < k.l / 2 * shrink + margin &&
             std::abs(-s * dx + c * dy) < k.w / 2 * shrink + margin;
    });
    if (!dup) kept.push_back(b);
  }
  return kept;
}

bool stationary_head_healthy(const float * stat, size_t n)
{
  if (!stat || n == 0) return false;
  double s = 0, s2 = 0, mn = 1e30, mx = -1e30;
  size_t k = 0;
  for (size_t i = 0; i < n; ++i) {
    const float v = stat[i];
    if (!std::isfinite(v)) continue;
    s += v;
    s2 += static_cast<double>(v) * v;
    mn = std::min(mn, static_cast<double>(v));
    mx = std::max(mx, static_cast<double>(v));
    ++k;
  }
  if (!k) return false;
  const double mean = s / k, var = s2 / k - mean * mean;
  return std::sqrt(std::max(var, 0.0)) >= 0.05 && (mx - mn) >= 0.20;
}

std::vector<Voxel> decode_occupancy(const float * occ, int C, int Z, int H, int W)
{
  const size_t plane = static_cast<size_t>(Z) * H * W;
  // 1 - p(free) > 0.55 needs sum_c exp(l_c - l_0) > 1/0.45 - 1, impossible if every
  // l_c - l_0 < log((1/0.45 - 1) / (C - 1)): skip those voxels without any exp
  const float skip_below = std::log((1.f / 0.45f - 1.f) / static_cast<float>(C - 1));
  std::vector<Voxel> out;
  for (size_t v = 0; v < plane; ++v) {
    const float l0 = occ[v];
    float best = -INFINITY;
    int label = 1;
    for (int c = 1; c < C; ++c) {
      const float l = occ[c * plane + v];
      if (l > best) {
        best = l;
        label = c;
      }
    }
    if (best - l0 < skip_below) continue;
    float sum = 0.f;  // sum_c exp(l_c - best), so p(free) = exp(l0 - best) / sum
    for (int c = 0; c < C; ++c) sum += std::exp(occ[c * plane + v] - best);
    const float conf = 1.f - std::exp(l0 - best) / sum;
    if (conf <= (label == 7 || label == 8 ? 0.92f : 0.55f)) continue;
    const int k = static_cast<int>(v / (static_cast<size_t>(H) * W));
    const int row = static_cast<int>(v / W % H);
    const int col = static_cast<int>(v % W);
    out.push_back(
      {40.f - (row + 0.5f) * 0.4f, 40.f - (col + 0.5f) * 0.4f, -1.f + (k + 0.5f) * 0.4f, conf,
       static_cast<uint8_t>(label)});
  }
  return out;
}

}  // namespace autoware::meteor
