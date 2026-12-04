/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * lanes=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -march=native -mno-avx512f -fno-math-errno -c gram.c
 * clang -O3 -march=native -mno-avx512f -fno-math-errno -c gram.c
 * Link with: -lm
 */
#include "gram.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));
#ifndef SCALY_LANES
#if defined(__AVX512F__)
#define SCALY_LANES 8
#elif defined(__AVX__) || (defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS >= 256)
#define SCALY_LANES 4
#elif defined(__SSE2__) || defined(__aarch64__)
#define SCALY_LANES 2
#else
#define SCALY_LANES 1
#endif
#endif
#if SCALY_LANES != 1 && SCALY_LANES != 2 && SCALY_LANES != 4 && SCALY_LANES != 8
#error "SCALY_LANES must be 1, 2, 4 or 8"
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
#define SCALY_WIDTH_8_8_8_8 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 8) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 8))
typedef double lanes_8_8_8_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_8_8_8_8)));
typedef lanes_8_8_8_8_vec lanes_8_8_8_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_8_8_8_8_vec_st(double* p, lanes_8_8_8_8_vec v, long long n) {
  if (n == SCALY_WIDTH_8_8_8_8) *(lanes_8_8_8_8_vec_mem*)p = v;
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
#ifndef SCALY_TYPES_gram
#define SCALY_TYPES_gram
typedef struct { SCALY_ALIGNAS(16) double data[128]; } gram_a_t;
typedef struct { SCALY_ALIGNAS(16) double data[64]; } gram_y_t;
typedef struct {
  unsigned char unused;
} gram_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i_2, long long n, const double* a, double* s0, int64_t i, int64_t v) {
  int64_t v1[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v1[k] = ((i_2 + k) < 7 ? (i_2 + k) : 7);
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = a[((v1[k] * 16) + i)];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s0[((v1[0] + v)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, double* y, int64_t v_2) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&y[((v_2 + i)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, const double* s0, double* y, int64_t v_3, double v_6, int64_t v_7) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = (v_3 + ((i + k) < 7 ? (i + k) : 7));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&y[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = y[v0[k]];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = v_6;
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s0[(i + v_7)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s0[(((i + k) < 7 ? (i + k) : 7) + v_7)];
  lanes_8_8_8_8_vec_st(&y[(v0[0]) + 0], (l + (b * l_2)), n);
}
static inline void SCALY_KERNEL_gram(const double* a, double* y) {
  double s0[128];
  for (long long i = 0; i < 16; ++i) {
    int64_t v = (i * 8);
    for (long long i_2_start = 0; i_2_start <= 8 - SCALY_WIDTH_8_8_8_8; i_2_start += SCALY_WIDTH_8_8_8_8) {
      lanes_1(i_2_start, SCALY_WIDTH_8_8_8_8, a, s0, i, v);
    }
#if (8 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_1(8 - 8 % SCALY_WIDTH_8_8_8_8, 8 % SCALY_WIDTH_8_8_8_8, a, s0, i, v);
#endif
  }
  for (long long i_3 = 0; i_3 < 8; ++i_3) {
    int64_t v_2 = (i_3 * 8);
    for (long long i_4_start = 0; i_4_start <= 8 - SCALY_WIDTH_8_8_8_8; i_4_start += SCALY_WIDTH_8_8_8_8) {
      lanes_2(i_4_start, SCALY_WIDTH_8_8_8_8, y, v_2);
    }
#if (8 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_2(8 - 8 % SCALY_WIDTH_8_8_8_8, 8 % SCALY_WIDTH_8_8_8_8, y, v_2);
#endif
  }
  for (long long r = 0; r < 16; ++r) {
    int64_t v_7 = (r * 8);
    for (long long i_5 = 0; i_5 < 8; ++i_5) {
      int64_t v_3 = (i_5 * 8);
      int64_t v_4 = (i_5 * 16);
      int64_t v_5 = (v_4 + r);
      double v_6 = a[v_5];
      for (long long i_6_start = 0; i_6_start <= 8 - SCALY_WIDTH_8_8_8_8; i_6_start += SCALY_WIDTH_8_8_8_8) {
        lanes_3(i_6_start, SCALY_WIDTH_8_8_8_8, s0, y, v_3, v_6, v_7);
      }
#if (8 % SCALY_WIDTH_8_8_8_8) != 0
      lanes_3(8 - 8 % SCALY_WIDTH_8_8_8_8, 8 % SCALY_WIDTH_8_8_8_8, s0, y, v_3, v_6, v_7);
#endif
    }
  }
}

int gram_abi(const void* const* arg, void* const* res, gram_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  SCALY_KERNEL_gram((const double*)arg[0], (double*)res[0]);
  return SCALY_SUCCESS;
}

void gram(const gram_a_t* a, gram_y_t* y, gram_workspace_t* w) {
  (void)w;
  SCALY_KERNEL_gram((const double*)a->data, (double*)y->data);
}

#ifdef __cplusplus
}
#endif
