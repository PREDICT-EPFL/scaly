#include <arm_neon.h>
#include <math.h>
#include <stdint.h>

__attribute__((noinline))
double ns_step_alpha_pair_fixed(
    const double* __restrict__ s0, const double* __restrict__ ds0,
    const double* __restrict__ s1, const double* __restrict__ ds1) {
  double acc = 1.0;
  double neg_acc = -1.0;
  const double* ss[2] = {s0, s1};
  const double* dss[2] = {ds0, ds1};
  for (int p = 0; p < 2; ++p) {
    const double* sp = ss[p];
    const double* dp = dss[p];
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vneg = vdupq_n_f64(neg_acc);
#pragma clang loop unroll(disable)
    for (int r = 0; r < 60; r += 4) {
      float64x2_t dv0 = vld1q_f64(dp + r);
      float64x2_t dv1 = vld1q_f64(dp + r + 2);
      float64x2_t sv0 = vld1q_f64(sp + r);
      float64x2_t sv1 = vld1q_f64(sp + r + 2);
      uint64x2_t need0 = vbicq_u64(vcltq_f64(dv0, vzero), vcgtq_f64(sv0, vmulq_f64(dv0, vneg)));
      uint64x2_t need1 = vbicq_u64(vcltq_f64(dv1, vzero), vcgtq_f64(sv1, vmulq_f64(dv1, vneg)));
      uint64x2_t any = vorrq_u64(need0, need1);
      if (__builtin_expect((vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) != 0, 0)) {
        for (int lane = 0; lane < 4; ++lane) {
          double d = dp[r + lane];
          double s = sp[r + lane];
          if (d < 0.0 && !(s > d * neg_acc)) {
            double cand = -(s / d);
            if (__builtin_expect(cand != cand, 0)) goto exact_scalar;
            if (cand < acc) {
              acc = cand;
              neg_acc = (acc > 0.0) ? (-acc) : 0.0;
              vneg = vdupq_n_f64(neg_acc);
            }
          }
        }
      }
    }
  }
  if (__builtin_expect(acc == 0.0, 0)) goto exact_scalar;
  return acc * 0.98999999999999999;

exact_scalar: {
  double a0 = ((double)INFINITY);
#pragma clang loop unroll(disable)
  for (int r = 0; r < 60; ++r) {
    double d = ds0[r];
    double v = (d < 0.0) ? (-(s0[r] / d)) : ((double)INFINITY);
    a0 = (((a0 != a0) || (a0 < v)) ? a0 : v);
  }
  double a1 = ((double)INFINITY);
#pragma clang loop unroll(disable)
  for (int r = 0; r < 60; ++r) {
    double d = ds1[r];
    double v = (d < 0.0) ? (-(s1[r] / d)) : ((double)INFINITY);
    a1 = (((a1 != a1) || (a1 < v)) ? a1 : v);
  }
  double v323 = ((a1 < 1.0) ? a1 : 1.0);
  return (((a0 < v323) ? a0 : v323) * 0.98999999999999999);
}
}
