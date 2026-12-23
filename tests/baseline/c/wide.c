/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -fno-math-errno -c wide.c
 * clang -O3 -fno-math-errno -c wide.c
 * Link with: -lm
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__cplusplus) || defined(_MSC_VER)
#define SCALY_RESTRICT __restrict
#else
#define SCALY_RESTRICT restrict
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "Scaly nonfinite-value semantics cannot be compiled with -ffast-math or -ffinite-math-only"
#endif
static inline double scaly_minimum(double x, double y) {
  return x != x ? x : (x < y ? x : y);
}
static inline double scaly_maximum(double x, double y) {
  return x != x ? x : (x > y ? x : y);
}
typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));
#ifndef SCALY_VECTOR_WIDTH
#if defined(__AVX512F__)
#define SCALY_VECTOR_WIDTH 8
#elif defined(__AVX__) || (defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS >= 256)
#define SCALY_VECTOR_WIDTH 4
#elif defined(__SSE2__) || defined(__aarch64__)
#define SCALY_VECTOR_WIDTH 2
#else
#define SCALY_VECTOR_WIDTH 1
#endif
#endif
#if SCALY_VECTOR_WIDTH != 1 && SCALY_VECTOR_WIDTH != 2 && SCALY_VECTOR_WIDTH != 4 && SCALY_VECTOR_WIDTH != 8
#error "SCALY_VECTOR_WIDTH must be 1, 2, 4 or 8"
#endif
#if defined(__AVX512F__)
#define SCALY_REGISTER_SLOTS 256
#elif defined(__AVX__) || defined(__aarch64__)
#define SCALY_REGISTER_SLOTS 64
#elif defined(__SSE2__)
#define SCALY_REGISTER_SLOTS 32
#else
#define SCALY_REGISTER_SLOTS 16
#endif
#define SCALY_WIDTH_4_4_4_4 (SCALY_VECTOR_WIDTH < (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4) ? SCALY_VECTOR_WIDTH : (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4))
typedef double lanes_4_4_4_4_vec __attribute__((vector_size(8 * SCALY_WIDTH_4_4_4_4)));
typedef lanes_4_4_4_4_vec lanes_4_4_4_4_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_4_4_4_4_vec_st(double* p, lanes_4_4_4_4_vec v, long long n) {
  if (n == SCALY_WIDTH_4_4_4_4) *(lanes_4_4_4_4_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}

#include <stdbool.h>
#ifndef SCALY_ALIGNAS
#ifdef __cplusplus
#define SCALY_ALIGNAS(n) alignas(n)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define SCALY_ALIGNAS(n) _Alignas(n)
#elif defined(__GNUC__)
#define SCALY_ALIGNAS(n) __attribute__((aligned(n)))
#else
#define SCALY_ALIGNAS(n)
#endif
#endif
#ifndef SCALY_TYPES_wide
#define SCALY_TYPES_wide
typedef struct { SCALY_ALIGNAS(16) double data[40]; } wide_x_t;
typedef struct { SCALY_ALIGNAS(16) double data[40]; } wide_y_t;
typedef struct { SCALY_ALIGNAS(16) double data[40]; } wide_z_t;
typedef struct { SCALY_ALIGNAS(16) double data[4]; } wide_tail_t;
typedef struct {
  unsigned char unused;
} wide_workspace_t;
#endif
#ifdef SCALY_DEBUG_BUFFERS
#include <stdlib.h>
static inline void SCALY_ABORT_ON_ERROR(int status) { if (status) abort(); }
typedef struct { uintptr_t start; size_t bytes; } SCALY_BUFFER_RANGE;
static inline bool SCALY_RANGES_OVERLAP(SCALY_BUFFER_RANGE a, SCALY_BUFFER_RANGE b) {
  if (!a.bytes || !b.bytes) return false;
  return a.start <= b.start ? b.start - a.start < a.bytes : a.start - b.start < b.bytes;
}
static inline bool SCALY_BUFFERS_DISJOINT(const SCALY_BUFFER_RANGE* ranges, size_t count, size_t first_output) {
  // The workspace is first. Compare each input with it and each output with all earlier ranges.
  for (size_t i = 1; i < count; ++i) {
    size_t checks = i < first_output ? 1 : i;
    for (size_t j = 0; j < checks; ++j) {
      if (SCALY_RANGES_OVERLAP(ranges[i], ranges[j])) return false;
    }
  }
  return true;
}
#endif

#define SCALY_SUCCESS 0
#define SCALY_ERR_NULL_ABI 1
#define SCALY_ERR_NULL_WORK 2
#define SCALY_ERR_NULL_RESULT 3
#define SCALY_ERR_NULL_INPUT 4
#define SCALY_ERR_ALLOC_WORK 5
#define SCALY_ERR_OVERLAP 6

#ifdef __cplusplus
extern "C" {
#endif

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const uint8_t* SCALY_RESTRICT k_4, double* tail, const double* z) {
  int64_t v15[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v15[k] = ((i + k) < 3 ? (i + k) : 3);
  double ls[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = z[((int64_t)(k_4[v15[k]]))];
  lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
  lanes_4_4_4_4_vec_st(&tail[(v15[0]) + 0], l, n);
}
static inline void SCALY_KERNEL_wide(const double* x, const double* y, double* z, double* tail) {
  double s0[40];
  static const uint8_t k[1600] = {6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0};
  static const double k_2[7] = {0, 0.090909090909090912, 0.18181818181818182, 0.27272727272727271, -0.090909090909090912, -0.18181818181818182, -0.27272727272727271};
  static const uint8_t k_3[1600] = {6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0};
  static const uint8_t k_4[4] = {3, 1, 2, 0};
  for (long long i = 0; i < 40; i += 4) {
    double acc = 0.0;
    double acc_2 = 0.0;
    double acc_3 = 0.0;
    double acc_4 = 0.0;
    int64_t v = (i * 40);
    int64_t v_2 = ((1 + i) * 40);
    int64_t v_3 = ((2 + i) * 40);
    int64_t v_4 = ((3 + i) * 40);
    for (long long r = 0; r < 40; ++r) {
      acc = (acc + (k_2[((int64_t)(k[(v + r)]))] * x[r]));
      acc_2 = (acc_2 + (k_2[((int64_t)(k[(v_2 + r)]))] * x[r]));
      acc_3 = (acc_3 + (k_2[((int64_t)(k[(v_3 + r)]))] * x[r]));
      acc_4 = (acc_4 + (k_2[((int64_t)(k[(v_4 + r)]))] * x[r]));
    }
    double v0 = (scaly_maximum(acc, 0.0) - (scaly_minimum(acc, 0.0) * 0.5));
    double v1 = y[i];
    double v2 = (atan2(v0, v1) + (pow(v0, 2.5) / (1.0 + fabs(v1))));
    s0[i] = ((((exp(v0) + log(sqrt(v2))) * ((((((sin(v0) * cos(v2)) + tan(v0)) + asin((v0 * 0.10000000000000001))) + acos((v2 * 0.10000000000000001))) + atan(v2)) + (((sinh(v0) + cosh(v2)) + tanh(v2)) + erf(v0)))) + (floor(v0) + ceil(v2))) / (1.0 + (v1 * v1)));
    int64_t v3 = (1 + i);
    double v4 = (scaly_maximum(acc_2, 0.0) - (scaly_minimum(acc_2, 0.0) * 0.5));
    double v5 = y[v3];
    double v6 = (atan2(v4, v5) + (pow(v4, 2.5) / (1.0 + fabs(v5))));
    s0[v3] = ((((exp(v4) + log(sqrt(v6))) * ((((((sin(v4) * cos(v6)) + tan(v4)) + asin((v4 * 0.10000000000000001))) + acos((v6 * 0.10000000000000001))) + atan(v6)) + (((sinh(v4) + cosh(v6)) + tanh(v6)) + erf(v4)))) + (floor(v4) + ceil(v6))) / (1.0 + (v5 * v5)));
    int64_t v7 = (2 + i);
    double v8 = (scaly_maximum(acc_3, 0.0) - (scaly_minimum(acc_3, 0.0) * 0.5));
    double v9 = y[v7];
    double v10 = (atan2(v8, v9) + (pow(v8, 2.5) / (1.0 + fabs(v9))));
    s0[v7] = ((((exp(v8) + log(sqrt(v10))) * ((((((sin(v8) * cos(v10)) + tan(v8)) + asin((v8 * 0.10000000000000001))) + acos((v10 * 0.10000000000000001))) + atan(v10)) + (((sinh(v8) + cosh(v10)) + tanh(v10)) + erf(v8)))) + (floor(v8) + ceil(v10))) / (1.0 + (v9 * v9)));
    int64_t v11 = (3 + i);
    double v12 = (scaly_maximum(acc_4, 0.0) - (scaly_minimum(acc_4, 0.0) * 0.5));
    double v13 = y[v11];
    double v14 = (atan2(v12, v13) + (pow(v12, 2.5) / (1.0 + fabs(v13))));
    s0[v11] = ((((exp(v12) + log(sqrt(v14))) * ((((((sin(v12) * cos(v14)) + tan(v12)) + asin((v12 * 0.10000000000000001))) + acos((v14 * 0.10000000000000001))) + atan(v14)) + (((sinh(v12) + cosh(v14)) + tanh(v14)) + erf(v12)))) + (floor(v12) + ceil(v14))) / (1.0 + (v13 * v13)));
  }
  for (long long i_2 = 0; i_2 < 40; i_2 += 4) {
    double acc_5 = 0.0;
    double acc_6 = 0.0;
    double acc_7 = 0.0;
    double acc_8 = 0.0;
    int64_t v_5 = (i_2 * 40);
    int64_t v_6 = ((1 + i_2) * 40);
    int64_t v_7 = ((2 + i_2) * 40);
    int64_t v_8 = ((3 + i_2) * 40);
    for (long long r_2 = 0; r_2 < 40; ++r_2) {
      acc_5 = (acc_5 + (k_2[((int64_t)(k_3[(v_5 + r_2)]))] * s0[r_2]));
      acc_6 = (acc_6 + (k_2[((int64_t)(k_3[(v_6 + r_2)]))] * s0[r_2]));
      acc_7 = (acc_7 + (k_2[((int64_t)(k_3[(v_7 + r_2)]))] * s0[r_2]));
      acc_8 = (acc_8 + (k_2[((int64_t)(k_3[(v_8 + r_2)]))] * s0[r_2]));
    }
    z[i_2] = acc_5;
    z[(1 + i_2)] = acc_6;
    z[(2 + i_2)] = acc_7;
    z[(3 + i_2)] = acc_8;
  }
  for (long long i_3_start = 0; i_3_start <= 4 - SCALY_WIDTH_4_4_4_4; i_3_start += SCALY_WIDTH_4_4_4_4) {
    lanes_1(i_3_start, SCALY_WIDTH_4_4_4_4, k_4, tail, z);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_1(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, k_4, tail, z);
#endif
}

int wide_abi(const void* const* arg, void* const* res, wide_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
#ifdef SCALY_DEBUG_BUFFERS
  const SCALY_BUFFER_RANGE SCALY_RANGES[] = {
    {(uintptr_t)w, 0},
    {(uintptr_t)arg[0], 320},
    {(uintptr_t)arg[1], 320},
    {(uintptr_t)res[0], 320},
    {(uintptr_t)res[1], 32},
  };
  if (!SCALY_BUFFERS_DISJOINT(SCALY_RANGES, 5, 3)) return SCALY_ERR_OVERLAP;
#endif
  SCALY_KERNEL_wide((const double*)arg[0], (const double*)arg[1], (double*)res[0], (double*)res[1]);
  return SCALY_SUCCESS;
}

void wide(const wide_x_t* x, const wide_y_t* y, wide_z_t* z, wide_tail_t* tail, wide_workspace_t* w) {
#ifdef SCALY_DEBUG_BUFFERS
  const void* arg[] = {x ? x->data : NULL, y ? y->data : NULL};
  void* res[] = {z ? z->data : NULL, tail ? tail->data : NULL};
  SCALY_ABORT_ON_ERROR(wide_abi(arg, res, w));
#else
  (void)w;
  SCALY_KERNEL_wide((const double*)x->data, (const double*)y->data, (double*)z->data, (double*)tail->data);
#endif
}

#ifdef __cplusplus
}
#endif
