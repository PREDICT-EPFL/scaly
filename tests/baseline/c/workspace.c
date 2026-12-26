/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -DNDEBUG -fno-math-errno -c workspace.c
 * clang -O3 -DNDEBUG -fno-math-errno -c workspace.c
 * Link with: -lm
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __has_builtin
#define SCALY_HAS_BUILTIN(x) __has_builtin(x)
#else
#define SCALY_HAS_BUILTIN(x) 0
#endif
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
#define SCALY_WIDTH_8 (SCALY_VECTOR_WIDTH < 8 ? SCALY_VECTOR_WIDTH : 8)
typedef double lanes_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_8)));
typedef lanes_8_vec lanes_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_8_vec_st(double* p, lanes_8_vec v, long long n) {
  if (n == SCALY_WIDTH_8) *(lanes_8_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
static inline __attribute__((always_inline)) lanes_8_vec lanes_8_vec_sin(lanes_8_vec x) {
  lanes_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_8; ++i) result[i] = sin(x[i]);
  return result;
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
#ifndef SCALY_TYPES_workspace
#define SCALY_TYPES_workspace
typedef struct { SCALY_ALIGNAS(16) double data[16384]; } workspace_x_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } workspace_sum_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } workspace_sumsqr_t;
typedef struct {
  SCALY_ALIGNAS(64) double f64[16384];
} workspace_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, double* s0, const double* x) {
  lanes_8_vec l;
  if (n == SCALY_WIDTH_8) l = *(const lanes_8_vec_mem*)(&x[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8; ++k) l[k] = x[((i + k) < 16383 ? (i + k) : 16383)];
  lanes_8_vec_st(&s0[i], lanes_8_vec_sin(l), n);
}
static inline void SCALY_KERNEL_workspace(const double* __restrict x, double* __restrict sum, double* __restrict sumsqr, double* SCALY_W_f64) {
  double* s0 = SCALY_W_f64;
  for (long long i_start = 0; i_start <= 16384 - SCALY_WIDTH_8; i_start += SCALY_WIDTH_8) {
    lanes_1(i_start, SCALY_WIDTH_8, s0, x);
  }
#if (16384 % SCALY_WIDTH_8) != 0
  lanes_1(16384 - 16384 % SCALY_WIDTH_8, 16384 % SCALY_WIDTH_8, s0, x);
#endif
  double acc = 0.0;
  double acc_2 = 0.0;
  double acc_3 = 0.0;
  double acc_4 = 0.0;
  double acc_5 = 0.0;
  SCALY_IN_LANES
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
  SCALY_IN_LANES
  for (long long r_3 = 0; r_3 < 16384; r_3 += 4) {
    double v0 = s0[r_3];
    acc_7 = (acc_7 + (v0 * v0));
    double v1 = s0[(1 + r_3)];
    acc_8 = (acc_8 + (v1 * v1));
    double v2 = s0[(2 + r_3)];
    acc_9 = (acc_9 + (v2 * v2));
    double v3 = s0[(3 + r_3)];
    acc_10 = (acc_10 + (v3 * v3));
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
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {w, 131072},
      {res[0], 8},
      {res[1], 8},
      {arg[0], 131072},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 4) && "workspace overlaps another buffer");
    assert(SCALY_APART(SCALY_buffers, 1, 4) && "sum overlaps another buffer");
    assert(SCALY_APART(SCALY_buffers, 2, 4) && "sumsqr overlaps another buffer");
  }
#endif
  SCALY_KERNEL_workspace((const double*)arg[0], (double*)res[0], (double*)res[1], (double*)w->f64);
  return SCALY_SUCCESS;
}

void workspace(const workspace_x_t* x, workspace_sum_t* sum, workspace_sumsqr_t* sumsqr, workspace_workspace_t* w) {
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {w, 131072},
      {sum, 8},
      {sumsqr, 8},
      {x, 131072},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 4) && "workspace overlaps another buffer");
    assert(SCALY_APART(SCALY_buffers, 1, 4) && "sum overlaps another buffer");
    assert(SCALY_APART(SCALY_buffers, 2, 4) && "sumsqr overlaps another buffer");
  }
#endif
  SCALY_KERNEL_workspace((const double*)x->data, (double*)sum->data, (double*)sumsqr->data, (double*)w->f64);
}

#ifdef __cplusplus
}
#endif
