/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -fno-math-errno -c workspace.c
 * clang -O3 -fno-math-errno -c workspace.c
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
#define SCALY_WIDTH_8_8_8_8 (SCALY_VECTOR_WIDTH < (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 8) ? SCALY_VECTOR_WIDTH : (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 8))
typedef double lanes_8_8_8_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_8_8_8_8)));
typedef lanes_8_8_8_8_vec lanes_8_8_8_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_8_8_8_8_vec_st(double* p, lanes_8_8_8_8_vec v, long long n) {
  if (n == SCALY_WIDTH_8_8_8_8) *(lanes_8_8_8_8_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
static inline __attribute__((always_inline)) lanes_8_8_8_8_vec lanes_8_8_8_8_vec_sin(lanes_8_8_8_8_vec x) {
  lanes_8_8_8_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_8_8_8_8; ++i) result[i] = sin(x[i]);
  return result;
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
#ifndef SCALY_TYPES_workspace
#define SCALY_TYPES_workspace
typedef struct { SCALY_ALIGNAS(16) double data[16384]; } workspace_x_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } workspace_sum_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } workspace_sumsqr_t;
typedef struct {
  SCALY_ALIGNAS(64) double f64[16384];
} workspace_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, double* SCALY_RESTRICT s0, const double* SCALY_RESTRICT x) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = ((i + k) < 16383 ? (i + k) : 16383);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&x[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = x[v0[k]];
  lanes_8_8_8_8_vec_st(&s0[(v0[0]) + 0], lanes_8_8_8_8_vec_sin(l), n);
}
static inline void SCALY_KERNEL_workspace(const double* x, double* sum, double* sumsqr, double* SCALY_RESTRICT SCALY_W_f64) {
  double* s0 = SCALY_W_f64;
  for (long long i_start = 0; i_start <= 16384 - SCALY_WIDTH_8_8_8_8; i_start += SCALY_WIDTH_8_8_8_8) {
    lanes_1(i_start, SCALY_WIDTH_8_8_8_8, s0, x);
  }
#if (16384 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_1(16384 - 16384 % SCALY_WIDTH_8_8_8_8, 16384 % SCALY_WIDTH_8_8_8_8, s0, x);
#endif
  double acc = 0.0;
  double acc_2 = 0.0;
  double acc_3 = 0.0;
  double acc_4 = 0.0;
  double acc_5 = 0.0;
  for (long long r = 0; r < 16384; r += 4) {
    acc_2 = (acc_2 + s0[r]);
    acc_3 = (acc_3 + s0[(1 + r)]);
    acc_4 = (acc_4 + s0[(2 + r)]);
    acc_5 = (acc_5 + s0[(3 + r)]);
  }
  acc = (acc + acc_2);
  acc = (acc + acc_3);
  acc = (acc + acc_4);
  acc = (acc + acc_5);
  sum[0] = acc;
  double acc_6 = 0.0;
  double acc_7 = 0.0;
  double acc_8 = 0.0;
  double acc_9 = 0.0;
  double acc_10 = 0.0;
  for (long long r_3 = 0; r_3 < 16384; r_3 += 4) {
    double v1 = s0[r_3];
    acc_7 = (acc_7 + (v1 * v1));
    double v2 = s0[(1 + r_3)];
    acc_8 = (acc_8 + (v2 * v2));
    double v3 = s0[(2 + r_3)];
    acc_9 = (acc_9 + (v3 * v3));
    double v4 = s0[(3 + r_3)];
    acc_10 = (acc_10 + (v4 * v4));
  }
  acc_6 = (acc_6 + acc_7);
  acc_6 = (acc_6 + acc_8);
  acc_6 = (acc_6 + acc_9);
  acc_6 = (acc_6 + acc_10);
  sumsqr[0] = acc_6;
}

int workspace_abi(const void* const* arg, void* const* res, workspace_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  if (!w) return SCALY_ERR_NULL_WORK;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
#ifdef SCALY_DEBUG_BUFFERS
  const SCALY_BUFFER_RANGE SCALY_RANGES[] = {
    {(uintptr_t)w, 131072},
    {(uintptr_t)arg[0], 131072},
    {(uintptr_t)res[0], 8},
    {(uintptr_t)res[1], 8},
  };
  if (!SCALY_BUFFERS_DISJOINT(SCALY_RANGES, 4, 2)) return SCALY_ERR_OVERLAP;
#endif
  SCALY_KERNEL_workspace((const double*)arg[0], (double*)res[0], (double*)res[1], (double*)w->f64);
  return SCALY_SUCCESS;
}

void workspace(const workspace_x_t* x, workspace_sum_t* sum, workspace_sumsqr_t* sumsqr, workspace_workspace_t* w) {
#ifdef SCALY_DEBUG_BUFFERS
  const void* arg[] = {x ? x->data : NULL};
  void* res[] = {sum ? sum->data : NULL, sumsqr ? sumsqr->data : NULL};
  SCALY_ABORT_ON_ERROR(workspace_abi(arg, res, w));
#else
  SCALY_KERNEL_workspace((const double*)x->data, (double*)sum->data, (double*)sumsqr->data, (double*)w->f64);
#endif
}

#ifdef __cplusplus
}
#endif
