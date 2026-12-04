/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * lanes=8, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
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
#define SCALY_LANES 8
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, double* y) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&y[(i) + 0], b, n);
}
static inline void SCALY_KERNEL_gram(const double* a, double* y) {
  double s0[128];
  for (long long i_t0_0 = 0; i_t0_0 < 16; ++i_t0_0) {
    for (long long i_t0 = 0; i_t0 < 8; ++i_t0) {
      s0[((i_t0_0 * 8) + i_t0)] = a[((i_t0 * 16) + i_t0_0)];
    }
  }
  for (long long i_y_start = 0; i_y_start <= 64 - SCALY_WIDTH_8_8_8_8; i_y_start += SCALY_WIDTH_8_8_8_8) {
    lanes_1(i_y_start, SCALY_WIDTH_8_8_8_8, y);
  }
#if (64 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_1(64 - 64 % SCALY_WIDTH_8_8_8_8, 64 % SCALY_WIDTH_8_8_8_8, y);
#endif
  for (long long k_y = 0; k_y < 16; ++k_y) {
    for (long long i_y_0 = 0; i_y_0 < 8; ++i_y_0) {
      for (long long i_y = 0; i_y < 8; ++i_y) {
        int64_t v0 = ((i_y_0 * 8) + i_y);
        y[v0] = (y[v0] + (a[((i_y_0 * 16) + k_y)] * s0[((k_y * 8) + i_y)]));
      }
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
