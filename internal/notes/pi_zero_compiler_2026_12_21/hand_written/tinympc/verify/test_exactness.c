#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t bits(double x) {
  uint64_t u;
  memcpy(&u, &x, 8);
  return u;
}
static double from_bits(uint64_t u) {
  double x;
  memcpy(&x, &u, 8);
  return x;
}

static double orig_step_alpha_pair(const double* s0, const double* ds0,
                                   const double* s1, const double* ds1) {
  double a0 = (double)INFINITY;
  for (int r = 0; r < 60; ++r) {
    double d = ds0[r];
    double v = (d < 0.0) ? (-(s0[r] / d)) : (double)INFINITY;
    a0 = (((a0 != a0) || (a0 < v)) ? a0 : v);
  }
  double a1 = (double)INFINITY;
  for (int r = 0; r < 60; ++r) {
    double d = ds1[r];
    double v = (d < 0.0) ? (-(s1[r] / d)) : (double)INFINITY;
    a1 = (((a1 != a1) || (a1 < v)) ? a1 : v);
  }
  double v323 = ((a1 < 1.0) ? a1 : 1.0);
  return (((a0 < v323) ? a0 : v323) * 0.98999999999999999);
}

static double old_ns_step_alpha_pair(const double* s0, const double* ds0,
                                     const double* s1, const double* ds1) {
  double acc = 1.0;
  double neg_acc_hi = -1.000000001;
  const double* ss[2] = {s0, s1};
  const double* dss[2] = {ds0, ds1};
  for (int p = 0; p < 2; ++p) {
    const double* sp = ss[p];
    const double* dp = dss[p];
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vneg_hi = vdupq_n_f64(neg_acc_hi);
    for (int r = 0; r < 60; r += 4) {
      float64x2_t dv0 = vld1q_f64(dp + r);
      float64x2_t dv1 = vld1q_f64(dp + r + 2);
      float64x2_t sv0 = vld1q_f64(sp + r);
      float64x2_t sv1 = vld1q_f64(sp + r + 2);
      uint64x2_t need0 = vbicq_u64(vcltq_f64(dv0, vzero), vcgtq_f64(sv0, vmulq_f64(dv0, vneg_hi)));
      uint64x2_t need1 = vbicq_u64(vcltq_f64(dv1, vzero), vcgtq_f64(sv1, vmulq_f64(dv1, vneg_hi)));
      uint64x2_t any = vorrq_u64(need0, need1);
      if ((vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) != 0) {
        for (int lane = 0; lane < 4; ++lane) {
          double d = dp[r + lane];
          if (d < 0.0) {
            double cand = -(sp[r + lane] / d);
            if (cand != cand) goto exact_scalar;
            if (cand < acc) {
              acc = cand;
              neg_acc_hi = (acc > 0.0) ? (acc * (-1.000000001)) : 0.0;
              vneg_hi = vdupq_n_f64(neg_acc_hi);
            }
          }
        }
      }
    }
  }
  return acc * 0.98999999999999999;
exact_scalar:
  return orig_step_alpha_pair(s0, ds0, s1, ds1);
}

static double fixed_ns_step_alpha_pair(const double* s0, const double* ds0,
                                       const double* s1, const double* ds1) {
  double acc = 1.0;
  double neg_acc = -1.0;
  const double* ss[2] = {s0, s1};
  const double* dss[2] = {ds0, ds1};
  for (int p = 0; p < 2; ++p) {
    const double* sp = ss[p];
    const double* dp = dss[p];
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vneg = vdupq_n_f64(neg_acc);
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
exact_scalar:
  return orig_step_alpha_pair(s0, ds0, s1, ds1);
}

static double orig_fabs_max64(const double* a) {
  double acc = (double)(-INFINITY);
  for (int r = 0; r < 64; ++r) {
    double v = fabs(a[r]);
    acc = (((acc != acc) || (v < acc)) ? acc : v);
  }
  return acc;
}

static double vec_fabs_max64_no_replay(const double* a) {
  double acc = (double)(-INFINITY);
#pragma clang loop vectorize(enable) interleave_count(2) unroll(disable)
  for (int r = 0; r < 64; ++r) {
    double v = fabs(a[r]);
    acc = __builtin_elementwise_maximum(acc, v);
  }
  return acc;
}

static double vec_fabs_max64_with_replay(const double* a) {
  double acc = (double)(-INFINITY);
#pragma clang loop vectorize(enable) interleave_count(2) unroll(disable)
  for (int r = 0; r < 64; ++r) {
    double v = fabs(a[r]);
    acc = __builtin_elementwise_maximum(acc, v);
  }
  if (__builtin_expect(acc != acc, 0)) {
    acc = (double)(-INFINITY);
#pragma clang loop unroll(disable)
    for (int r = 0; r < 64; ++r) {
      double v = fabs(a[r]);
      acc = (((acc != acc) || (v < acc)) ? acc : v);
    }
  }
  return acc;
}

int main(void) {
  double s0[60], ds0[60], s1[60], ds1[60];
  int fail = 0;

  /* 1. Signed-zero counterexample from round6-native.txt line 14 */
  for (int i = 0; i < 60; ++i) { s0[i] = 1.0; ds0[i] = 1.0; s1[i] = 1.0; ds1[i] = 1.0; }
  s0[0] = +0.0; ds0[0] = -1.0;
  s0[1] = -0.0; ds0[1] = -1.0;
  uint64_t r_orig = bits(orig_step_alpha_pair(s0, ds0, s1, ds1));
  uint64_t r_old  = bits(old_ns_step_alpha_pair(s0, ds0, s1, ds1));
  uint64_t r_fix  = bits(fixed_ns_step_alpha_pair(s0, ds0, s1, ds1));
  printf("Signed-zero [+0,-0]: orig=%016llx old=%016llx fixed=%016llx\n",
         (unsigned long long)r_orig, (unsigned long long)r_old, (unsigned long long)r_fix);
  if (r_orig != r_fix) fail++;

  /* Additional step-length edge cases */
  struct { const char* name; double a_s0, a_d0, b_s0, b_d0, c_s1, c_d1; } cases[] = {
    {"[-0,+0] same arr", -0.0, -1.0, +0.0, -1.0, 1.0, 1.0},
    {"cross a0=-0 a1=+0", -0.0, -1.0, 1.0, 1.0, +0.0, -1.0},
    {"cross a0=+0 a1=-0", +0.0, -1.0, 1.0, 1.0, -0.0, -1.0},
    {"neg s then NaN", -2.0, -1.0, from_bits(0x7ff8000000000123ULL), -1.0, 1.0, 1.0},
    {"two NaNs", from_bits(0x7ff8000000000111ULL), -1.0, from_bits(0x7ff8000000000222ULL), -1.0, 1.0, 1.0},
    {"sNaN", from_bits(0x7ff0000000000001ULL), -1.0, 1.0, 1.0, 1.0, 1.0},
    {"Inf/-Inf -> NaN", INFINITY, -INFINITY, 0.5, -1.0, 1.0, 1.0},
    {"subnormal ratio", from_bits(3ULL), -from_bits(0x7fe0000000000001ULL), from_bits(1ULL), -1.0, 1.0, 1.0},
    {"neg acc then -Inf/-Inf", -1.0, -1.0, -INFINITY, -INFINITY, 1.0, 1.0},
    {"d=-Inf finite s", 5.0, -INFINITY, 0.5, -1.0, 1.0, 1.0},
  };
  for (size_t c = 0; c < sizeof(cases)/sizeof(cases[0]); ++c) {
    for (int i = 0; i < 60; ++i) { s0[i] = 1.0; ds0[i] = 1.0; s1[i] = 1.0; ds1[i] = 1.0; }
    s0[0] = cases[c].a_s0; ds0[0] = cases[c].a_d0;
    s0[5] = cases[c].b_s0; ds0[5] = cases[c].b_d0;
    s1[3] = cases[c].c_s1; ds1[3] = cases[c].c_d1;
    uint64_t o = bits(orig_step_alpha_pair(s0, ds0, s1, ds1));
    uint64_t f = bits(fixed_ns_step_alpha_pair(s0, ds0, s1, ds1));
    printf("  step %-22s: orig=%016llx fixed=%016llx %s\n",
           cases[c].name, (unsigned long long)o, (unsigned long long)f, o == f ? "OK" : "FAIL");
    if (o != f) fail++;
  }

  /* 2. Returned-norm fabs-max NaN lane test */
  double a[64];
  for (int i = 0; i < 64; ++i) a[i] = (double)i * 0.1;
  a[1] = from_bits(0x7ff8000000000111ULL); /* earlier qNaN in lane 1 */
  a[4] = from_bits(0x7ff8000000000222ULL); /* later qNaN in lane 0 */
  uint64_t fo = bits(orig_fabs_max64(a));
  uint64_t fn = bits(vec_fabs_max64_no_replay(a));
  uint64_t fr = bits(vec_fabs_max64_with_replay(a));
  printf("fabs-max two qNaNs (L1=111, L4=222): orig=%016llx vec_no_replay=%016llx vec_replay=%016llx\n",
         (unsigned long long)fo, (unsigned long long)fn, (unsigned long long)fr);
  if (fo != fr) fail++;

  for (int i = 0; i < 64; ++i) a[i] = 1.0;
  a[7] = from_bits(0x7ff0000000000055ULL); /* signaling NaN */
  uint64_t so = bits(orig_fabs_max64(a));
  uint64_t sn = bits(vec_fabs_max64_no_replay(a));
  uint64_t sr = bits(vec_fabs_max64_with_replay(a));
  printf("fabs-max sNaN (L7=055):              orig=%016llx vec_no_replay=%016llx vec_replay=%016llx\n",
         (unsigned long long)so, (unsigned long long)sn, (unsigned long long)sr);
  if (so != sr) fail++;

  printf("TOTAL FAILURES: %d\n", fail);
  return fail;
}
