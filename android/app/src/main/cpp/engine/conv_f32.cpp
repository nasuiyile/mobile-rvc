// fp32 multi-tap conv kernel (NEON on arm64, scalar elsewhere) + helpers.
#include <algorithm>
#include <cstring>

#include "common.hpp"
#include "conv_kernels.hpp"
#include "thread_pool.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rvc {

namespace {

constexpr int kTT32 = 12;  // fp32 register tile: 8 co x 12 t

struct Split {
  int tchunks, cogroups, chunk_t, co_per_group;
};

Split make_split(int Co, int T, int tile, int threads) {
  int cotiles = Co / kConvCoTile;
  int ttiles = (T + tile - 1) / tile;
  int target = std::max(1, threads * 4);
  // prefer splitting time (weights stay hot per co tile), then co
  int tiles_per_chunk = std::max(1, std::min(8, ttiles / std::max(1, target)));
  int tchunks = (ttiles + tiles_per_chunk - 1) / tiles_per_chunk;
  int cogroups = 1;
  while (tchunks * cogroups < target && cogroups < cotiles) cogroups *= 2;
  cogroups = std::min(cogroups, cotiles);
  int co_per_group = (cotiles + cogroups - 1) / cogroups;
  return {tchunks, (cotiles + co_per_group - 1) / co_per_group, tiles_per_chunk * tile, co_per_group};
}

#if defined(__aarch64__)
// The finished sums of one output row of a tile (12 columns), see conv_kernels.hpp.
__attribute__((always_inline)) inline void emit(const ConvArgs& a, int co, int t0, float32x4_t (&v)[3]) {
  if (a.add) {
    const float* p = a.add + static_cast<size_t>(co) * a.ldadd + t0;
#pragma unroll
    for (int k = 0; k < 3; ++k) v[k] = vaddq_f32(vld1q_f32(p + 4 * k), v[k]);
  }
  if (a.y) {
    float* yp = a.y + static_cast<size_t>(co) * a.ldy;
    if (a.ystride == 1) {
  #pragma unroll
    for (int k = 0; k < 3; ++k) vst1q_f32(yp + t0 + 4 * k, v[k]);
    } else {
      float tmp[kTT32];
  #pragma unroll
    for (int k = 0; k < 3; ++k) vst1q_f32(tmp + 4 * k, v[k]);
      const int n = std::min(kTT32, a.T - t0);
      for (int i = 0; i < n; ++i) yp[static_cast<size_t>(t0 + i) * a.ystride] = tmp[i];
    }
  }
  if (a.a) {
    float* ap = static_cast<float*>(a.a) + static_cast<size_t>(co) * a.lda + t0;
    const float32x4_t sc = vdupq_n_f32(a.scale), sl = vdupq_n_f32(a.slope), zero = vdupq_n_f32(0.f);
    float32x4_t u[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      u[k] = a.scale != 1.f ? vmulq_f32(v[k], sc) : v[k];
      u[k] = vbslq_f32(vcltq_f32(u[k], zero), vmulq_f32(u[k], sl), u[k]);
    }
    if (t0 + kTT32 <= a.T) {
  #pragma unroll
    for (int k = 0; k < 3; ++k) vst1q_f32(ap + 4 * k, u[k]);
    } else {
      float tmp[kTT32];
  #pragma unroll
    for (int k = 0; k < 3; ++k) vst1q_f32(tmp + 4 * k, u[k]);
      for (int i = std::max(0, a.T - t0); i < kTT32; ++i) tmp[i] = 0.f;
      memcpy(ap, tmp, sizeof(tmp));
    }
  }
}
#endif

void tile_f32(const ConvArgs& a, int cot, int t0) {
  const float* W = static_cast<const float*>(a.w);
  const float* X = static_cast<const float*>(a.x);
  const int Ci = a.Ci, nt = a.ntaps;
#if defined(__aarch64__)
  float32x4_t acc[8][3];
  for (int c = 0; c < 8; ++c)
    for (int k = 0; k < 3; ++k) acc[c][k] = vdupq_n_f32(0.f);
  const float* wp = W + static_cast<size_t>(cot) * Ci * nt * 8;
  for (int ci = 0; ci < Ci; ++ci) {
    const float* xr = X + static_cast<ptrdiff_t>(ci) * a.ldx + t0;
    for (int tp = 0; tp < nt; ++tp, wp += 8) {
      const float* xp = xr + a.off[tp];
      float32x4_t x0 = vld1q_f32(xp), x1 = vld1q_f32(xp + 4), x2 = vld1q_f32(xp + 8);
      float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4);
#define RVC_FMA(c, w, l)                                 \
  acc[c][0] = vfmaq_laneq_f32(acc[c][0], x0, w, l);      \
  acc[c][1] = vfmaq_laneq_f32(acc[c][1], x1, w, l);      \
  acc[c][2] = vfmaq_laneq_f32(acc[c][2], x2, w, l);
      RVC_FMA(0, w0, 0) RVC_FMA(1, w0, 1) RVC_FMA(2, w0, 2) RVC_FMA(3, w0, 3)
      RVC_FMA(4, w1, 0) RVC_FMA(5, w1, 1) RVC_FMA(6, w1, 2) RVC_FMA(7, w1, 3)
#undef RVC_FMA
    }
  }
  // unrolled: an acc[] indexed by a loop variable would live in memory, and the loop above
  // would store all 24 sums back on every iteration
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    int co = cot * 8 + c;
    float32x4_t b = vdupq_n_f32(a.bias ? a.bias[co] : 0.f);
    const float* pp = a.prev ? a.prev + static_cast<size_t>(co) * a.ldprev + t0 : nullptr;
    float32x4_t v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      v[k] = vaddq_f32(acc[c][k], b);
      if (pp) v[k] = vaddq_f32(v[k], vld1q_f32(pp + 4 * k));
    }
    emit(a, co, t0, v);
  }
#else
  float acc[8][kTT32] = {};
  const float* wp = W + static_cast<size_t>(cot) * Ci * nt * 8;
  for (int ci = 0; ci < Ci; ++ci) {
    const float* xr = X + static_cast<ptrdiff_t>(ci) * a.ldx + t0;
    for (int tp = 0; tp < nt; ++tp, wp += 8) {
      const float* xp = xr + a.off[tp];
      for (int c = 0; c < 8; ++c) {
        float w = wp[c];
        for (int t = 0; t < kTT32; ++t) acc[c][t] += w * xp[t];
      }
    }
  }
  for (int c = 0; c < 8; ++c) {
    int co = cot * 8 + c;
    float b = a.bias ? a.bias[co] : 0.f;
    const float* pp = a.prev ? a.prev + static_cast<size_t>(co) * a.ldprev + t0 : nullptr;
    const float* ad = a.add ? a.add + static_cast<size_t>(co) * a.ldadd + t0 : nullptr;
    float* yp = a.y ? a.y + static_cast<size_t>(co) * a.ldy : nullptr;
    float* ap = a.a ? static_cast<float*>(a.a) + static_cast<size_t>(co) * a.lda + t0 : nullptr;
    for (int t = 0; t < kTT32; ++t) {
      float v = acc[c][t] + b;
      if (pp) v += pp[t];
      if (ad) v = ad[t] + v;
      if (yp && (a.ystride == 1 || t0 + t < a.T)) yp[static_cast<size_t>(t0 + t) * a.ystride] = v;
      if (ap) {
        float u = a.scale != 1.f ? v * a.scale : v;
        ap[t] = t0 + t < a.T ? (u < 0 ? u * a.slope : u) : 0.f;
      }
    }
  }
#endif
}

}  // namespace

void conv_f32(const ConvArgs& a, ThreadPool& pool) {
  Split s = make_split(a.Co, a.T, kTT32, pool.size());
  int cotiles = a.Co / kConvCoTile;
  pool.parallel_for(s.tchunks * s.cogroups, [&](int task) {
    int tc = task % s.tchunks, cg = task / s.tchunks;
    int tbeg = tc * s.chunk_t, tend = std::min(a.T, tbeg + s.chunk_t);
    int cbeg = cg * s.co_per_group, cend = std::min(cotiles, cbeg + s.co_per_group);
    for (int cot = cbeg; cot < cend; ++cot)
      for (int t0 = tbeg; t0 < tend; t0 += kTT32) tile_f32(a, cot, t0);
  });
}

#if !defined(__aarch64__)
bool fp16_supported() { return false; }
void conv_f16(const ConvArgs& a, ThreadPool& pool) { (void)a; (void)pool; }
void f32_to_f16(const float* src, uint16_t* dst, int n) {
  for (int i = 0; i < n; ++i) dst[i] = float_to_half(src[i]);
}
#endif

}  // namespace rvc
