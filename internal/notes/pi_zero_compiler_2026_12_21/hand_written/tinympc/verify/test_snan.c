#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint64_t bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static double from_bits(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }

__attribute__((noinline))
static double orig_fabs_max64(const double* a) {
  double acc = (double)(-INFINITY);
  for (int r = 0; r < 64; ++r) {
    double v = fabs(a[r]);
    acc = (((acc != acc) || (v < acc)) ? acc : v);
  }
  return acc;
}

__attribute__((noinline))
static double vec_fabs_max64_no_replay(const double* a) {
  double acc = (double)(-INFINITY);
#pragma clang loop vectorize(enable) interleave_count(2) unroll(disable)
  for (int r = 0; r < 64; ++r) {
    double v = fabs(a[r]);
    acc = __builtin_elementwise_maximum(acc, v);
  }
  return acc;
}

__attribute__((noinline))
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
  double a[64];
  for (int i = 0; i < 64; ++i) a[i] = 1.0;
  a[7] = from_bits(0x7ff0000000000055ULL); /* sNaN */
  printf("noinline sNaN (L7=055): orig=%016llx vec_no_replay=%016llx vec_replay=%016llx\n",
         (unsigned long long)bits(orig_fabs_max64(a)),
         (unsigned long long)bits(vec_fabs_max64_no_replay(a)),
         (unsigned long long)bits(vec_fabs_max64_with_replay(a)));
  return 0;
}
