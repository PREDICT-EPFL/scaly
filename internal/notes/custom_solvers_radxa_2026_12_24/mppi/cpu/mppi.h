// Shared definitions for the hand-written MPPI kernels. Same problem as examples/mppi_pendulum.py.
#pragma once
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#define H 32
#define DT 0.05
#define U_MAX 2.0
#define D_MAX 0.4  // dt * omega_max
#define INL static inline __attribute__((always_inline))
// A sample this many temperatures above the best one weighs exp(-24) = 4e-11, so its block is skipped.
#define SKIP_TEMPERATURES 24.0f

typedef struct {  // what one thread contributes: costs are relative to `min`
  double min, wsum;
  double acc[H];
} part_t;

typedef struct {
  double x[2], nominal[H], temperature, sigma;
  int n;       // samples
  int noskip;  // 1: average every block, the worst case
  uint64_t seed;
} args_t;

typedef void (*range_fn)(const args_t*, const void* noise, int first, int last, part_t*);

INL void part_merge(part_t* a, const part_t* b, double temperature) {
  double m = b->min < a->min ? b->min : a->min;
  double fa = exp((m - a->min) / temperature), fb = exp((m - b->min) / temperature);
  a->wsum = a->wsum * fa + b->wsum * fb;
  for (int k = 0; k < H; ++k) a->acc[k] = a->acc[k] * fa + b->acc[k] * fb;
  a->min = m;
}
INL void part_finish(const part_t* p, double* u, double* next) {
  *u = p->acc[0] / p->wsum;
  for (int k = 0; k + 1 < H; ++k) next[k] = p->acc[k + 1] / p->wsum;
  next[H - 1] = 0;
}

INL float32x4_t exp_f32(float32x4_t x) {  // x <= 0 here; flushes to 0 below -87
  uint32x4_t ok = vcgtq_f32(x, vdupq_n_f32(-87.0f));
  float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
  float32x4_t r = vfmsq_n_f32(x, n, 0.693145751953125f);
  r = vfmsq_n_f32(r, n, 1.42860682030941723e-6f);
  float32x4_t p = vfmaq_n_f32(vdupq_n_f32(4.1666656e-2f), r, 8.3333461e-3f);
  p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(n), 23);
  return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_s32(vaddq_s32(vreinterpretq_s32_f32(p), e)), ok));
}
INL float64x2_t exp_f64(float64x2_t x) {
  uint64x2_t ok = vcgtq_f64(x, vdupq_n_f64(-700.0));
  float64x2_t n = vrndnq_f64(vmulq_n_f64(x, 1.4426950408889634));
  float64x2_t r = vfmsq_n_f64(x, n, 6.93147180369123816490e-01);
  r = vfmsq_n_f64(r, n, 1.90821492927058770002e-10);
  float64x2_t p = vdupq_n_f64(1.0 / 6227020800.0);
  static const double c[] = {1.0 / 479001600, 1.0 / 39916800, 1.0 / 3628800, 1.0 / 362880, 1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0};
  for (int i = 0; i < 13; ++i) p = vfmaq_f64(vdupq_n_f64(c[i]), p, r);
  int64x2_t e = vshlq_n_s64(vcvtq_s64_f64(n), 52);
  return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_s64(vaddq_s64(vreinterpretq_s64_f64(p), e)), ok));
}

// Four independent xoshiro128+ streams and Box-Muller: standard normals, eight at a time.
typedef struct { uint32x4_t s[4]; } rng_t;
INL uint64_t splitmix(uint64_t* s) {
  uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
INL void rng_seed(rng_t* r, uint64_t seed) {
  for (int i = 0; i < 4; ++i) r->s[i] = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(splitmix(&seed)), vcreate_u64(splitmix(&seed))));
}
INL uint32x4_t rng_next(rng_t* r) {
  uint32x4_t out = vaddq_u32(r->s[0], r->s[3]), t = vshlq_n_u32(r->s[1], 9);
  r->s[2] = veorq_u32(r->s[2], r->s[0]);
  r->s[3] = veorq_u32(r->s[3], r->s[1]);
  r->s[1] = veorq_u32(r->s[1], r->s[2]);
  r->s[0] = veorq_u32(r->s[0], r->s[3]);
  r->s[2] = veorq_u32(r->s[2], t);
  r->s[3] = vsriq_n_u32(vshlq_n_u32(r->s[3], 11), r->s[3], 21);
  return out;
}
INL void normal8(rng_t* rng, float sigma, float32x4_t* a, float32x4_t* b) {
  uint32x4_t r0 = rng_next(rng), r1 = rng_next(rng);
  // u in (0, 1]: 2 - [1, 2); -2 log(u) from exponent and a polynomial on [sqrt(1/2), sqrt(2))
  float32x4_t u = vsubq_f32(vdupq_n_f32(2.0f), vreinterpretq_f32_u32(vsriq_n_u32(vdupq_n_u32(0x3f800000), r0, 9)));
  int32x4_t e = vsubq_s32(vreinterpretq_s32_f32(u), vdupq_n_s32(0x3f3504f3));
  float32x4_t ef = vcvtq_f32_s32(vshrq_n_s32(e, 23));
  float32x4_t m = vreinterpretq_f32_s32(vaddq_s32(vandq_s32(e, vdupq_n_s32(0x7fffff)), vdupq_n_s32(0x3f3504f3)));
  float32x4_t f = vsubq_f32(m, vdupq_n_f32(1.0f));
  float32x4_t p = vfmaq_n_f32(vdupq_n_f32(0.14249322787f), f, -0.12420140846f);
  p = vfmaq_f32(vdupq_n_f32(-0.16668057665f), p, f);
  p = vfmaq_f32(vdupq_n_f32(0.20000714765f), p, f);
  p = vfmaq_f32(vdupq_n_f32(-0.24999993993f), p, f);
  p = vfmaq_f32(vdupq_n_f32(0.33333331174f), p, f);
  p = vfmaq_f32(vdupq_n_f32(-0.5f), p, f);
  float32x4_t lg = vfmaq_f32(f, vmulq_f32(f, f), p);
  lg = vfmaq_n_f32(lg, ef, 0.693147180559945f);
  float32x4_t q = vmaxq_f32(vmulq_n_f32(lg, -2.0f * sigma * sigma), vdupq_n_f32(1e-20f));
  float32x4_t y = vrsqrteq_f32(q);  // sqrt(q) = q * rsqrt(q); fsqrt is not pipelined on the A55
  y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(q, y), y));
  y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(q, y), y));
  float32x4_t rad = vmulq_f32(q, y);
  // a quarter turn in [-pi/4, pi/4), then the two low bits choose the quadrant
  float32x4_t g = vmulq_n_f32(vcvtq_f32_s32(vreinterpretq_s32_u32(r1)), 3.65738854e-10f), g2 = vmulq_f32(g, g);
  float32x4_t s = vfmaq_n_f32(vdupq_n_f32(8.3321608736e-3f), g2, -1.9515295891e-4f);
  s = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), s, g2);
  s = vfmaq_f32(g, vmulq_f32(g, g2), s);
  float32x4_t c = vfmaq_n_f32(vdupq_n_f32(-1.388731625493765e-3f), g2, 2.443315711809948e-5f);
  c = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), c, g2);
  c = vfmaq_f32(vdupq_n_f32(-0.5f), c, g2);
  c = vfmaq_f32(vdupq_n_f32(1.0f), c, g2);
  uint32x4_t swap = vtstq_u32(r0, vdupq_n_u32(0x100)), sign = vshlq_n_u32(r0, 31), sign2 = vandq_u32(vshlq_n_u32(r0, 30), vdupq_n_u32(0x80000000));
  float32x4_t cs = vbslq_f32(swap, s, c), sn = vbslq_f32(swap, c, s);
  *a = vmulq_f32(rad, vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(cs), sign)));
  *b = vmulq_f32(rad, vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sn), sign2)));
}

typedef struct { const char* name; range_fn fn; char type; int block; int layout; } variant_t;
extern const variant_t variants[];
extern const int n_variants;
