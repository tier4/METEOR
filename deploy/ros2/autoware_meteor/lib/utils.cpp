#include "autoware/meteor/utils.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace autoware::meteor
{

std::array<float, 9> scale_intrinsics(
  const std::array<double, 9> & k, const std::array<double, 12> & p, int src_w, int src_h,
  int dst_w, int dst_h)
{
  std::array<float, 9> out{};
  const bool use_p = p[0] != 0.0;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out[r * 3 + c] = static_cast<float>(use_p ? p[r * 4 + c] : k[r * 3 + c]);
    }
  }
  const float sx = static_cast<float>(dst_w) / static_cast<float>(src_w);
  const float sy = static_cast<float>(dst_h) / static_cast<float>(src_h);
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
  const float * depth_mean, int dm_h, int dm_w, int img_w, int img_h, float thresh)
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
        const int u = std::clamp(static_cast<int>(b.cx / img_w * dm_w), 0, dm_w - 1);
        const int v = std::clamp(static_cast<int>((b.cy + 0.35 * b.h) / img_h * dm_h), 0, dm_h - 1);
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

std::vector<Box3D> decode_boxes_meteor2(
  const float * hm, const float * reg, int C, int H, int W, float thresh, int topk)
{
  const size_t plane = static_cast<size_t>(H) * W;
  // sigmoid is monotonic: the 5x5 max test runs on the logits
  std::vector<std::pair<float, size_t>> cand;  // (score, c * plane + cell)
  const float lthresh = std::log(thresh / (1.f - thresh));
  for (int c = 0; c < C; ++c) {
    const float * p = hm + c * plane;
    for (int r = 0; r < H; ++r) {
      for (int q = 0; q < W; ++q) {
        const float v = p[static_cast<size_t>(r) * W + q];
        if (!(v > lthresh)) continue;
        bool peak = true;
        for (int rr = std::max(0, r - 2); rr <= std::min(H - 1, r + 2) && peak; ++rr) {
          for (int qq = std::max(0, q - 2); qq <= std::min(W - 1, q + 2); ++qq) {
            if (p[static_cast<size_t>(rr) * W + qq] > v) {
              peak = false;
              break;
            }
          }
        }
        if (peak) cand.emplace_back(1.f / (1.f + std::exp(-v)), c * plane + r * W + q);
      }
    }
  }
  std::stable_sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) {
    return a.first > b.first;
  });
  if (static_cast<int>(cand.size()) > topk) cand.resize(topk);
  std::vector<Box3D> out;
  for (const auto & [sc, j] : cand) {
    const size_t cell = j % plane;
    const int r = static_cast<int>(cell / W), q = static_cast<int>(cell % W);
    auto R = [&](int ch) { return reg[ch * plane + cell]; };
    out.push_back(
      {static_cast<int>(j / plane), sc, 80.f - (r + R(0)) * kDetRes, 50.f - (q + R(1)) * kDetRes,
       std::exp(R(2)), std::exp(R(3)), 0.5f * std::atan2(R(4), R(5))});
  }
  return out;
}

EgoSample ego_pose_at(const std::vector<EgoSample> & s, double t)
{
  if (t >= s.back().t) return s.back();
  if (t <= s.front().t) return s.front();
  const auto it = std::upper_bound(
    s.begin(), s.end(), t, [](double v, const EgoSample & e) { return v < e.t; });
  const auto & a = *(it - 1);
  const auto & b = *it;
  const double r = (t - a.t) / std::max(b.t - a.t, 1e-9);
  const double dyaw = std::atan2(std::sin(b.yaw - a.yaw), std::cos(b.yaw - a.yaw));
  return {t, a.x + r * (b.x - a.x), a.y + r * (b.y - a.y), a.yaw + r * dyaw, a.v + r * (b.v - a.v)};
}

std::array<float, 32> ego_history(const std::vector<EgoSample> & s, double t)
{
  std::array<float, 32> h{};
  if (s.empty()) return h;
  std::optional<EgoSample> P[10];
  for (int k = 0; k < 10; ++k) {
    const double tk = t - 0.5 * k;
    if (tk >= s.front().t - 1e-6) P[k] = ego_pose_at(s, tk);
  }
  std::optional<std::pair<double, double>> vel[9];  // (speed, yaw rate) over [t-0.5(k+1), t-0.5k]
  for (int k = 0; k < 9; ++k) {
    if (!P[k] || !P[k + 1]) continue;
    const double dyaw = std::atan2(std::sin(P[k]->yaw - P[k + 1]->yaw), std::cos(P[k]->yaw - P[k + 1]->yaw));
    vel[k] = std::make_pair(std::hypot(P[k]->x - P[k + 1]->x, P[k]->y - P[k + 1]->y) / 0.5, dyaw / 0.5);
  }
  for (int k = 0; k < 8; ++k) {
    if (!vel[k]) continue;
    const double sp = vel[k]->first, yr = vel[k]->second;
    const double ac = vel[k + 1] ? (sp - vel[k + 1]->first) / 0.5 : 0.0;
    h[k * 4 + 0] = static_cast<float>(sp / 10.0);
    h[k * 4 + 1] = static_cast<float>(std::clamp(ac, -8.0, 8.0) / 3.0);
    h[k * 4 + 2] = static_cast<float>(std::clamp(yr, -2.0, 2.0) / 0.5);
    h[k * 4 + 3] = static_cast<float>(std::clamp(yr / std::max(sp, 0.1), -0.5, 0.5) / 0.1);
  }
  return h;
}

float causal_acc(const std::vector<EgoSample> & s, double t, double window)
{
  if (s.empty() || t - window < s.front().t - 1e-6) return 0.f;
  const double a = (ego_pose_at(s, t).v - ego_pose_at(s, t - window).v) / window;
  return std::isfinite(a) ? static_cast<float>(std::clamp(a, -8.0, 8.0)) : 0.f;
}

void argmax_channels(const float * x, int C, size_t plane, uint8_t * out)
{
  for (size_t i = 0; i < plane; ++i) {
    float best = x[i];
    uint8_t k = 0;
    for (int c = 1; c < C; ++c) {
      if (x[c * plane + i] > best) {
        best = x[c * plane + i];
        k = static_cast<uint8_t>(c);
      }
    }
    out[i] = k;
  }
}

std::vector<float> depth_bins(int n, float d_min, float d_max)
{
  std::vector<float> b(n);
  const double l0 = std::log(d_min), l1 = std::log(d_max);
  for (int i = 0; i < n; ++i) b[i] = static_cast<float>(std::exp(l0 + (l1 - l0) * i / (n - 1)));
  return b;
}

void expected_depth(const float * logit, int D, size_t plane, const float * bins, float * out)
{
  for (size_t i = 0; i < plane; ++i) {
    float mx = logit[i];
    for (int d = 1; d < D; ++d) mx = std::max(mx, logit[d * plane + i]);
    float sum = 0.f, acc = 0.f;
    for (int d = 0; d < D; ++d) {
      const float e = std::exp(logit[d * plane + i] - mx);
      sum += e;
      acc += e * bins[d];
    }
    out[i] = acc / sum;
  }
}

std::vector<size_t> match_camera_set(
  const std::vector<std::vector<double>> & stamps, size_t anchor, double after, double tol)
{
  const auto & as = stamps[anchor];
  std::vector<size_t> order(as.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return as[a] > as[b]; });
  for (const size_t ai : order) {
    const double ta = as[ai];
    if (ta <= after) break;
    std::vector<size_t> pick(stamps.size());
    double lo = ta, hi = ta;
    bool ok = true;
    for (size_t c = 0; c < stamps.size() && ok; ++c) {
      if (c == anchor) {
        pick[c] = ai;
        continue;
      }
      if (stamps[c].empty()) return {};  // a camera has no image yet: no set at all
      size_t best = 0;
      for (size_t j = 1; j < stamps[c].size(); ++j) {
        if (std::abs(stamps[c][j] - ta) < std::abs(stamps[c][best] - ta)) best = j;
      }
      pick[c] = best;
      lo = std::min(lo, stamps[c][best]);
      hi = std::max(hi, stamps[c][best]);
      ok = hi - lo <= tol;
    }
    if (ok) return pick;
  }
  return {};
}

}  // namespace autoware::meteor
