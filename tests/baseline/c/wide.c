/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -DNDEBUG -fno-math-errno -c wide.c
 * clang -O3 -DNDEBUG -fno-math-errno -c wide.c
 * Link with: -lm
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "Scaly nonfinite-value semantics cannot be compiled with -ffast-math or -ffinite-math-only"
#endif
#ifdef __has_builtin
#define SCALY_HAS_BUILTIN(x) __has_builtin(x)
#else
#define SCALY_HAS_BUILTIN(x) 0
#endif
static inline double scaly_minimum(double x, double y) {
#if defined(__aarch64__) && SCALY_HAS_BUILTIN(__builtin_elementwise_minimum)
  return __builtin_elementwise_minimum(x, y);
#else
  return x != x ? x : (x < y ? x : y);
#endif
}
static inline double scaly_maximum(double x, double y) {
#if defined(__aarch64__) && SCALY_HAS_BUILTIN(__builtin_elementwise_maximum)
  return __builtin_elementwise_maximum(x, y);
#else
  return x != x ? x : (x > y ? x : y);
#endif
}
#ifdef __clang__
#define SCALY_IN_LANES _Pragma("clang loop vectorize(disable)")
#else
#define SCALY_IN_LANES
#endif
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
#define SCALY_WIDTH_4 (SCALY_VECTOR_WIDTH < 4 ? SCALY_VECTOR_WIDTH : 4)
typedef double lanes_4_vec __attribute__((vector_size(8 * SCALY_WIDTH_4)));
typedef lanes_4_vec lanes_4_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_4_vec_st(double* p, lanes_4_vec v, long long n) {
  if (n == SCALY_WIDTH_4) *(lanes_4_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}

#include <stdbool.h>
#if !defined(NDEBUG) && !defined(SCALY_CHECKS)
#define SCALY_CHECKS
#include <assert.h>
struct SCALY_BUFFER { const void* start; size_t bytes; };
static inline int SCALY_APART(const struct SCALY_BUFFER* buffers, int i, int n) {
  uintptr_t x = (uintptr_t)buffers[i].start;
  for (int j = i + 1; j < n; ++j) {
    uintptr_t y = (uintptr_t)buffers[j].start;
    if (x <= y ? y - x < buffers[i].bytes : x - y < buffers[j].bytes) return 0;
  }
  return 1;
}
#endif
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

#define SCALY_SUCCESS 0
#define SCALY_ERR_NULL_ABI 1
#define SCALY_ERR_NULL_WORK 2
#define SCALY_ERR_NULL_RESULT 3
#define SCALY_ERR_NULL_INPUT 4
#define SCALY_ERR_ALLOC_WORK 5

#ifdef __cplusplus
extern "C" {
#endif

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const uint8_t* k_4, double* tail, const double* z) {
  double ls[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) ls[k] = z[((int64_t)(k_4[((i + k) < 3 ? (i + k) : 3)]))];
  lanes_4_vec l = *(const lanes_4_vec_mem*)ls;
  lanes_4_vec_st(&tail[i], l, n);
}
static inline void SCALY_KERNEL_wide(const double* __restrict x, const double* __restrict y, double* __restrict z, double* __restrict tail) {
  double s0[40];
  static const uint8_t k[1600] = {6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0, 1, 2, 3, 6, 5, 4, 0};
  static const double k_2[7] = {0, 0.090909090909090912, 0.18181818181818182, 0.27272727272727271, -0.090909090909090912, -0.18181818181818182, -0.27272727272727271};
  static const uint8_t k_3[1600] = {6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0, 5, 3, 1, 4, 6, 2, 0};
  static const uint8_t k_4[4] = {3, 1, 2, 0};
  SCALY_IN_LANES
  for (long long i = 0; i < 40; i += 4) {
    double acc = 0.0;
    double acc_2 = 0.0;
    double acc_3 = 0.0;
    double acc_4 = 0.0;
    for (long long r = 0; r < 40; ++r) {
      double v = x[r];
      acc = (acc + (k_2[((int64_t)(k[((i * 40) + r)]))] * v));
      acc_2 = (acc_2 + (k_2[((int64_t)(k[(((1 + i) * 40) + r)]))] * v));
      acc_3 = (acc_3 + (k_2[((int64_t)(k[(((2 + i) * 40) + r)]))] * v));
      acc_4 = (acc_4 + (k_2[((int64_t)(k[(((3 + i) * 40) + r)]))] * v));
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
  SCALY_IN_LANES
  for (long long i_2 = 0; i_2 < 40; i_2 += 4) {
    double acc_5 = 0.0;
    double acc_6 = 0.0;
    double acc_7 = 0.0;
    double acc_8 = 0.0;
    for (long long r_2 = 0; r_2 < 40; ++r_2) {
      double v_2 = s0[r_2];
      acc_5 = (acc_5 + (k_2[((int64_t)(k_3[((i_2 * 40) + r_2)]))] * v_2));
      acc_6 = (acc_6 + (k_2[((int64_t)(k_3[(((1 + i_2) * 40) + r_2)]))] * v_2));
      acc_7 = (acc_7 + (k_2[((int64_t)(k_3[(((2 + i_2) * 40) + r_2)]))] * v_2));
      acc_8 = (acc_8 + (k_2[((int64_t)(k_3[(((3 + i_2) * 40) + r_2)]))] * v_2));
    }
    z[i_2] = acc_5;
    z[(1 + i_2)] = acc_6;
    z[(2 + i_2)] = acc_7;
    z[(3 + i_2)] = acc_8;
  }
  for (long long i_3_start = 0; i_3_start <= 4 - SCALY_WIDTH_4; i_3_start += SCALY_WIDTH_4) {
    lanes_1(i_3_start, SCALY_WIDTH_4, k_4, tail, z);
  }
#if (4 % SCALY_WIDTH_4) != 0
  lanes_1(4 - 4 % SCALY_WIDTH_4, 4 % SCALY_WIDTH_4, k_4, tail, z);
#endif
}

int wide_abi(const void* const* arg, void* const* res, wide_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {res[0], 320},
      {res[1], 32},
      {arg[0], 320},
      {arg[1], 320},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 4) && "z overlaps another buffer");
    assert(SCALY_APART(SCALY_buffers, 1, 4) && "tail overlaps another buffer");
  }
#endif
  SCALY_KERNEL_wide((const double*)arg[0], (const double*)arg[1], (double*)res[0], (double*)res[1]);
  return SCALY_SUCCESS;
}

void wide(const wide_x_t* x, const wide_y_t* y, wide_z_t* z, wide_tail_t* tail, wide_workspace_t* w) {
  (void)w;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {z, 320},
      {tail, 32},
      {x, 320},
      {y, 320},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 4) && "z overlaps another buffer");
    assert(SCALY_APART(SCALY_buffers, 1, 4) && "tail overlaps another buffer");
  }
#endif
  SCALY_KERNEL_wide((const double*)x->data, (const double*)y->data, (double*)z->data, (double*)tail->data);
}

#ifdef __cplusplus
}
#endif
