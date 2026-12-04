/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * lanes=4, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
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
#define SCALY_LANES 4
#if defined(__AVX512F__)
#define SCALY_REGISTER_SLOTS 256
#elif defined(__AVX__) || defined(__aarch64__)
#define SCALY_REGISTER_SLOTS 64
#elif defined(__SSE2__)
#define SCALY_REGISTER_SLOTS 32
#else
#define SCALY_REGISTER_SLOTS 16
#endif
#define SCALY_WIDTH_4_4_4_4 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4))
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const double* a, double* s0, int64_t i_t0_0) {
  double ls[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = a[((((i + k) < 7 ? (i + k) : 7) * 16) + i_t0_0)];
  lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
  lanes_4_4_4_4_vec_st(&s0[(((i_t0_0 * 8) + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, double* y) {
  lanes_4_4_4_4_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b[k] = 0.0;
  lanes_4_4_4_4_vec_st(&y[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, const double* a, const double* s0, double* y, int64_t i_y_0, int64_t k_y) {
  int64_t v0[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v0[k] = ((i_y_0 * 8) + ((i + k) < 7 ? (i + k) : 7));
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&y[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = y[v0[k]];
  double l_2s[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2s[k] = a[((i_y_0 * 16) + k_y)];
  lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
  lanes_4_4_4_4_vec l_3;
  if (n == SCALY_WIDTH_4_4_4_4) l_3 = *(const lanes_4_4_4_4_vec_mem*)(&s0[((k_y * 8) + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_3[k] = s0[((k_y * 8) + ((i + k) < 7 ? (i + k) : 7))];
  lanes_4_4_4_4_vec_st(&y[(v0[0]) + 0], (l + (l_2 * l_3)), n);
}
static inline void SCALY_KERNEL_gram(const double* a, double* y) {
  double s0[128];
  for (long long i_t0_0 = 0; i_t0_0 < 16; ++i_t0_0) {
    for (long long i_t0_start = 0; i_t0_start <= 8 - SCALY_WIDTH_4_4_4_4; i_t0_start += SCALY_WIDTH_4_4_4_4) {
      lanes_1(i_t0_start, SCALY_WIDTH_4_4_4_4, a, s0, i_t0_0);
    }
#if (8 % SCALY_WIDTH_4_4_4_4) != 0
    lanes_1(8 - 8 % SCALY_WIDTH_4_4_4_4, 8 % SCALY_WIDTH_4_4_4_4, a, s0, i_t0_0);
#endif
  }
  for (long long i_y_start = 0; i_y_start <= 64 - SCALY_WIDTH_4_4_4_4; i_y_start += SCALY_WIDTH_4_4_4_4) {
    lanes_2(i_y_start, SCALY_WIDTH_4_4_4_4, y);
  }
#if (64 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_2(64 - 64 % SCALY_WIDTH_4_4_4_4, 64 % SCALY_WIDTH_4_4_4_4, y);
#endif
  for (long long k_y = 0; k_y < 16; ++k_y) {
    for (long long i_y_0 = 0; i_y_0 < 8; ++i_y_0) {
      for (long long i_y_start_2 = 0; i_y_start_2 <= 8 - SCALY_WIDTH_4_4_4_4; i_y_start_2 += SCALY_WIDTH_4_4_4_4) {
        lanes_3(i_y_start_2, SCALY_WIDTH_4_4_4_4, a, s0, y, i_y_0, k_y);
      }
#if (8 % SCALY_WIDTH_4_4_4_4) != 0
      lanes_3(8 - 8 % SCALY_WIDTH_4_4_4_4, 8 % SCALY_WIDTH_4_4_4_4, a, s0, y, i_y_0, k_y);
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
