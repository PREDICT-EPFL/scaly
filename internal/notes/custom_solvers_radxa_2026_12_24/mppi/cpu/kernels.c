// Instances of kernel.inc. Compile with -O3 -mcpu=cortex-a55 -ffp-contract=fast.
#include "mppi.h"
#ifdef USE_MCA  // marks one horizon step for llvm-mca, see mca.sh
#define MCA(x) __asm__ volatile("// LLVM-MCA-" x)
#else
#define MCA(x) (void)0
#endif
#define HIDE(v) __asm__("" : "+w"(v))
// r + x * constant j and x * constant j, the constants packed in the lanes of k. j folds to a literal lane.
#define LANE_OPS(S, V, L, CASES) \
  INL V mulc_##S(V x, const V* k, int j) { switch (j % L) { CASES(MULCASE, S, L) } return x; } \
  INL V fmac_##S(V r, V x, const V* k, int j) { switch (j % L) { CASES(FMACASE, S, L) } return r; }
#define MULCASE(S, L, i) case i: return vmulq_laneq_##S(x, k[j / L], i);
#define FMACASE(S, L, i) case i: return vfmaq_laneq_##S(r, x, k[j / L], i);
#define CASES2(F, S, L) F(S, L, 0) F(S, L, 1)
#define CASES4(F, S, L) CASES2(F, S, L) F(S, L, 2) F(S, L, 3)
#define CASES8(F, S, L) CASES4(F, S, L) F(S, L, 4) F(S, L, 5) F(S, L, 6) F(S, L, 7)
LANE_OPS(f64, float64x2_t, 2, CASES2)
LANE_OPS(f32, float32x4_t, 4, CASES4)
LANE_OPS(f16, float16x8_t, 8, CASES8)

// ---- f32 ----
#define T float
#define S float
#define V float32x4_t
#define ACC float32x4_t
#define COST float32x4_t
#define L 4
#define CHUNK 32
#define DUP vdupq_n_f32
#define LOAD vld1q_f32
#define VMIN vminq_f32
#define VMAX vmaxq_f32
#define FMA vfmaq_f32
#define FMAN vfmaq_n_f32
#define FMS vfmsq_f32
#define MULC(x, j) mulc_f32(x, KV, j)
#define FMAC(a, x, j) fmac_f32(a, x, KV, j)
#define SIN_N 3
#define SIN_C 0.9999999747017555, -0.16666381938305602, 0.008285837550306421
#define TAN_N 3
#define TAN_C 0.50000005553162907, 0.041660439106064207, 0.0042698045251522944
#define COST_ZERO(c) for (int i = 0; i < U; ++i) c[i] = DUP(0)
#define COST_ADD(c, q) for (int i = 0; i < U; ++i) c[i] = c[i] + q[i]
#define COST_MIN(c) cost_min_f32(c, U)
INL float cost_min_f32(const float32x4_t* c, int u) {
  float32x4_t m = c[0];
  for (int i = 1; i < u; ++i) m = vminq_f32(m, c[i]);
  return vminvq_f32(m);
}
#define WEIGHTS(c, best, beta, w) weights_f32(c, best, beta, w, U)
INL float weights_f32(const float32x4_t* c, float best, float beta, float32x4_t* w, int u) {
  float32x4_t sum = vdupq_n_f32(0);
  for (int i = 0; i < u; ++i) w[i] = exp_f32(vmulq_n_f32(vsubq_f32(vdupq_n_f32(best), c[i]), beta)), sum = vaddq_f32(sum, w[i]);
  return vaddvq_f32(sum);
}
#define ACC_SCALE vmulq_n_f32
#define ACC_ADD vaddq_f32
#define ACC_SUM vaddvq_f32
#define TRANSPOSE(src, dst) transpose_f32(src, dst, U)
INL void transpose_f32(const float* restrict src, float* restrict dst, int u) {
  for (int i = 0; i < u; ++i)
    for (int k = 0; k < H; k += 4) {
      const float* p = src + i * 4 * H + k;
      float32x4_t a = vld1q_f32(p), b = vld1q_f32(p + H), c = vld1q_f32(p + 2 * H), d = vld1q_f32(p + 3 * H);
      float32x4_t ab0 = vtrn1q_f32(a, b), ab1 = vtrn2q_f32(a, b), cd0 = vtrn1q_f32(c, d), cd1 = vtrn2q_f32(c, d);
#define Q64(f, x, y) vreinterpretq_f32_f64(f(vreinterpretq_f64_f32(x), vreinterpretq_f64_f32(y)))
      vst1q_f32(dst + (k * u + i) * 4, Q64(vtrn1q_f64, ab0, cd0));
      vst1q_f32(dst + ((k + 1) * u + i) * 4, Q64(vtrn1q_f64, ab1, cd1));
      vst1q_f32(dst + ((k + 2) * u + i) * 4, Q64(vtrn2q_f64, ab0, cd0));
      vst1q_f32(dst + ((k + 3) * u + i) * 4, Q64(vtrn2q_f64, ab1, cd1));
    }
}
#define DRAW(rng, sigma, dst) for (int j = 0; j < B * H; j += 8) { float32x4_t p, q; normal8(rng, sigma, &p, &q); vst1q_f32(dst + j, p); vst1q_f32(dst + j + 4, q); }
#define U 2
#define LAYOUT 0
#define NAME mppi_f32_u2
#include "kernel.inc"
#define U 3
#define LAYOUT 0
#define NAME mppi_f32_u3
#include "kernel.inc"
#define U 4
#define LAYOUT 0
#define NAME mppi_f32_u4
#include "kernel.inc"
#define U 4
#define LAYOUT 1
#define NAME mppi_f32_dropin
#include "kernel.inc"
#define U 4
#define LAYOUT 2
#define NAME mppi_f32_draw
#include "kernel.inc"
static void draw_f32(const args_t* a, const void* noise, int first, int last, part_t* out) {  // the noise alone
  rng_t rng;
  rng_seed(&rng, a->seed + (uint64_t)first);
  float* dst = (float*)noise + (size_t)first * 16 * H;
  for (int j = 0; j < (last - first) * 16 * H; j += 8) { float32x4_t p, q; normal8(&rng, (float)a->sigma, &p, &q); vst1q_f32(dst + j, p); vst1q_f32(dst + j + 4, q); }
}
#undef T
#undef S
#undef V
#undef ACC
#undef COST
#undef L
#undef CHUNK
#undef DUP
#undef LOAD
#undef VMIN
#undef VMAX
#undef FMA
#undef FMAN
#undef FMS
#undef MULC
#undef FMAC
#undef SIN_N
#undef TAN_N
#undef SIN_C
#undef TAN_C
#undef COST_ZERO
#undef COST_ADD
#undef COST_MIN
#undef WEIGHTS
#undef ACC_SCALE
#undef ACC_ADD
#undef ACC_SUM
#undef TRANSPOSE
#undef DRAW

// ---- f64 ----
#define T double
#define S double
#define V float64x2_t
#define ACC float64x2_t
#define COST float64x2_t
#define L 2
#define CHUNK 32
#define DUP vdupq_n_f64
#define LOAD vld1q_f64
#define VMIN vminq_f64
#define VMAX vmaxq_f64
#define FMA vfmaq_f64
#define FMAN vfmaq_n_f64
#define FMS vfmsq_f64
#define MULC(x, j) mulc_f64(x, KV, j)
#define FMAC(a, x, j) fmac_f64(a, x, KV, j)
#define SIN_N 6
#define SIN_C 1, -0.16666666666666241, 0.0083333333331410964, -0.00019841269485230742, 2.7557014311160202e-06, -2.493418524787056e-08
#define TAN_N 7
#define TAN_C 0.5, 0.041666666666656381, 0.004166666667689522, 0.00042162694643686137, 4.2714503806535218e-05, 4.3218465644692171e-06, 4.646195393632098e-07
#define COST_ZERO(c) for (int i = 0; i < U; ++i) c[i] = DUP(0)
#define COST_ADD(c, q) for (int i = 0; i < U; ++i) c[i] = c[i] + q[i]
#define COST_MIN(c) cost_min_f64(c, U)
INL double cost_min_f64(const float64x2_t* c, int u) {
  float64x2_t m = c[0];
  for (int i = 1; i < u; ++i) m = vminq_f64(m, c[i]);
  return vminvq_f64(m);
}
#define WEIGHTS(c, best, beta, w) weights_f64(c, best, beta, w, U)
INL double weights_f64(const float64x2_t* c, double best, double beta, float64x2_t* w, int u) {
  float64x2_t sum = vdupq_n_f64(0);
  for (int i = 0; i < u; ++i) w[i] = exp_f64(vmulq_n_f64(vsubq_f64(vdupq_n_f64(best), c[i]), beta)), sum = vaddq_f64(sum, w[i]);
  return vaddvq_f64(sum);
}
#define ACC_SCALE vmulq_n_f64
#define ACC_ADD vaddq_f64
#define ACC_SUM vaddvq_f64
#define TRANSPOSE(src, dst) transpose_f64(src, dst, U)
INL void transpose_f64(const double* restrict src, double* restrict dst, int u) {
  for (int i = 0; i < u; ++i)
    for (int k = 0; k < H; k += 2) {
      const double* p = src + i * 2 * H + k;
      float64x2_t a = vld1q_f64(p), b = vld1q_f64(p + H);
      vst1q_f64(dst + (k * u + i) * 2, vtrn1q_f64(a, b));
      vst1q_f64(dst + ((k + 1) * u + i) * 2, vtrn2q_f64(a, b));
    }
}
#define U 2
#define LAYOUT 0
#define NAME mppi_f64_u2
#include "kernel.inc"
#define U 4
#define LAYOUT 0
#define NAME mppi_f64_u4
#include "kernel.inc"
#define U 4
#define LAYOUT 1
#define NAME mppi_f64_dropin
#include "kernel.inc"
#undef T
#undef S
#undef V
#undef ACC
#undef COST
#undef L
#undef CHUNK
#undef DUP
#undef LOAD
#undef VMIN
#undef VMAX
#undef FMA
#undef FMAN
#undef FMS
#undef MULC
#undef FMAC
#undef SIN_N
#undef TAN_N
#undef SIN_C
#undef TAN_C
#undef COST_ZERO
#undef COST_ADD
#undef COST_MIN
#undef WEIGHTS
#undef ACC_SCALE
#undef ACC_ADD
#undef ACC_SUM
#undef TRANSPOSE
#undef DRAW

// ---- f16 state, f32 cost sums and weights ----
#define T float16_t
#define S float
#define V float16x8_t
#define ACC float32x4_t
#define COST float32x4x2_t
#define L 8
#define CHUNK 4  // steps summed in f16 before widening
#define DUP vdupq_n_f16
#define LOAD vld1q_f16
#define VMIN vminq_f16
#define VMAX vmaxq_f16
#define FMA vfmaq_f16
#define FMAN vfmaq_n_f16
#define FMS vfmsq_f16
#define MULC(x, j) mulc_f16(x, KV, j)
#define FMAC(a, x, j) fmac_f16(a, x, KV, j)
#define SIN_N 2
#define SIN_C 0.9999734600215946, -0.16533808537500705
#define TAN_N 2
#define TAN_C 0.49998639215714863, 0.042343607830088573
#define COST_ZERO(c) for (int i = 0; i < U; ++i) c[i].val[0] = c[i].val[1] = vdupq_n_f32(0)
#define COST_ADD(c, q) for (int i = 0; i < U; ++i) c[i].val[0] = vaddq_f32(c[i].val[0], vcvt_f32_f16(vget_low_f16(q[i]))), c[i].val[1] = vaddq_f32(c[i].val[1], vcvt_high_f32_f16(q[i]))
#define COST_MIN(c) cost_min_f16(c, U)
INL float cost_min_f16(const float32x4x2_t* c, int u) {
  float32x4_t m = vminq_f32(c[0].val[0], c[0].val[1]);
  for (int i = 1; i < u; ++i) m = vminq_f32(m, vminq_f32(c[i].val[0], c[i].val[1]));
  return vminvq_f32(m);
}
#define WEIGHTS(c, best, beta, w) weights_f16(c, best, beta, w, U)
INL float weights_f16(const float32x4x2_t* c, float best, float beta, float16x8_t* w, int u) {
  float32x4_t sum = vdupq_n_f32(0);
  for (int i = 0; i < u; ++i) {
    float32x4_t lo = exp_f32(vmulq_n_f32(vsubq_f32(vdupq_n_f32(best), c[i].val[0]), beta));
    float32x4_t hi = exp_f32(vmulq_n_f32(vsubq_f32(vdupq_n_f32(best), c[i].val[1]), beta));
    w[i] = vcvt_high_f16_f32(vcvt_f16_f32(lo), hi);
    sum = vaddq_f32(sum, vaddq_f32(lo, hi));
  }
  return vaddvq_f32(sum);
}
#define ACC_SCALE vmulq_n_f32
#define ACC_ADD(a, t) vaddq_f32(a, vaddq_f32(vcvt_f32_f16(vget_low_f16(t)), vcvt_high_f32_f16(t)))
#define ACC_SUM vaddvq_f32
#define DRAW(rng, sigma, dst) for (int j = 0; j < B * H; j += 8) { float32x4_t p, q; normal8(rng, sigma, &p, &q); vst1q_f16(dst + j, vcvt_high_f16_f32(vcvt_f16_f32(p), q)); }
#define U 2
#define LAYOUT 0
#define NAME mppi_f16_u2
#include "kernel.inc"
#define U 3
#define LAYOUT 0
#define NAME mppi_f16_u3
#include "kernel.inc"
#define U 4
#define LAYOUT 0
#define NAME mppi_f16_u4
#include "kernel.inc"
#define U 4
#define LAYOUT 2
#define NAME mppi_f16_draw
#include "kernel.inc"

const variant_t variants[] = {
  // name, kernel, element type, samples per block, noise layout
  {"neon_f64_dropin", mppi_f64_dropin, 'd', 8, 1},
  {"neon_f64_u2", mppi_f64_u2, 'd', 4, 0},
  {"neon_f64", mppi_f64_u4, 'd', 8, 0},
  {"neon_f32_dropin", mppi_f32_dropin, 'f', 16, 1},
  {"neon_f32_u2", mppi_f32_u2, 'f', 8, 0},
  {"neon_f32_u3", mppi_f32_u3, 'f', 12, 0},
  {"neon_f32", mppi_f32_u4, 'f', 16, 0},
  {"neon_f16_u2", mppi_f16_u2, 'h', 16, 0},
  {"neon_f16_u3", mppi_f16_u3, 'h', 24, 0},
  {"neon_f16", mppi_f16_u4, 'h', 32, 0},
  {"neon_f32_draw", mppi_f32_draw, 'f', 16, 2},
  {"neon_f16_draw", mppi_f16_draw, 'h', 32, 2},
  {"draw_only_f32", draw_f32, 'f', 16, 3},
};
const int n_variants = sizeof variants / sizeof *variants;
