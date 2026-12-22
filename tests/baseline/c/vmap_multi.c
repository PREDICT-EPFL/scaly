/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -fno-math-errno -c multi_output.c
 * clang -O3 -fno-math-errno -c multi_output.c
 * Link with: -lm
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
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
#ifndef SCALY_TYPES_multi_output
#define SCALY_TYPES_multi_output
typedef struct { SCALY_ALIGNAS(16) double data[10]; } multi_output_xs_t;
typedef struct { SCALY_ALIGNAS(16) double data[10]; } multi_output_vectors_t;
typedef struct { SCALY_ALIGNAS(16) double data[5]; } multi_output_totals_t;
typedef struct {
  unsigned char unused;
} multi_output_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i_2, long long n, double* totals, double* vectors, const double* xs) {
  for (long long i = 0; i < 2; i += 1) {
    int64_t v0[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = ((((i_2 + k) < 4 ? (i_2 + k) : 4) * 2) + i);
    double ls[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = xs[v0[k]];
    lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
    lanes_8_8_8_8_vec r_2 = lanes_8_8_8_8_vec_sin(l);
    for (long long k = 0; k < n; ++k) vectors[(v0[k]) + 0] = r_2[k];
  }
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec acc = b;
  for (long long r = 0; r < 2; r += 1) {
    double l_2s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = xs[((((i_2 + k) < 4 ? (i_2 + k) : 4) * 2) + r)];
    lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
    acc = (acc + l_2);
  }
  lanes_8_8_8_8_vec_st(&totals[(i_2) + 0], acc, n);
}
static inline void SCALY_KERNEL_multi_output(const double* xs, double* vectors, double* totals) {
  for (long long it_start = 0; it_start <= 5 - SCALY_WIDTH_8_8_8_8; it_start += SCALY_WIDTH_8_8_8_8) {
    lanes_1(it_start, SCALY_WIDTH_8_8_8_8, totals, vectors, xs);
  }
#if (5 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_1(5 - 5 % SCALY_WIDTH_8_8_8_8, 5 % SCALY_WIDTH_8_8_8_8, totals, vectors, xs);
#endif
}

int multi_output_abi(const void* const* arg, void* const* res, multi_output_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
#ifdef SCALY_DEBUG_BUFFERS
  const SCALY_BUFFER_RANGE SCALY_RANGES[] = {
    {(uintptr_t)w, 0},
    {(uintptr_t)arg[0], 80},
    {(uintptr_t)res[0], 80},
    {(uintptr_t)res[1], 40},
  };
  if (!SCALY_BUFFERS_DISJOINT(SCALY_RANGES, 4, 2)) return SCALY_ERR_OVERLAP;
#endif
  SCALY_KERNEL_multi_output((const double*)arg[0], (double*)res[0], (double*)res[1]);
  return SCALY_SUCCESS;
}

void multi_output(const multi_output_xs_t* xs, multi_output_vectors_t* vectors, multi_output_totals_t* totals, multi_output_workspace_t* w) {
#ifdef SCALY_DEBUG_BUFFERS
  const void* arg[] = {xs ? xs->data : NULL};
  void* res[] = {vectors ? vectors->data : NULL, totals ? totals->data : NULL};
  SCALY_ABORT_ON_ERROR(multi_output_abi(arg, res, w));
#else
  (void)w;
  SCALY_KERNEL_multi_output((const double*)xs->data, (double*)vectors->data, (double*)totals->data);
#endif
}

#ifdef __cplusplus
}
#endif
