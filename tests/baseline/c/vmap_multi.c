/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -DNDEBUG -fno-math-errno -c multi_output.c
 * clang -O3 -DNDEBUG -fno-math-errno -c multi_output.c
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
#ifndef SCALY_TYPES_multi_output
#define SCALY_TYPES_multi_output
typedef struct { SCALY_ALIGNAS(16) double data[10]; } multi_output_xs_t;
typedef struct { SCALY_ALIGNAS(16) double data[10]; } multi_output_vectors_t;
typedef struct { SCALY_ALIGNAS(16) double data[5]; } multi_output_totals_t;
typedef struct {
  unsigned char unused;
} multi_output_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i_2, long long n, double* totals, double* vectors, const double* xs) {
  for (long long i = 0; i < 2; i += 1) {
    int64_t v0[SCALY_WIDTH_8];
    for (long long k = 0; k < SCALY_WIDTH_8; ++k) v0[k] = ((((i_2 + k) < 4 ? (i_2 + k) : 4) * 2) + i);
    double ls[SCALY_WIDTH_8];
    for (long long k = 0; k < SCALY_WIDTH_8; ++k) ls[k] = xs[v0[k]];
    lanes_8_vec l = *(const lanes_8_vec_mem*)ls;
    lanes_8_vec r_2 = lanes_8_vec_sin(l);
    for (long long k = 0; k < n; ++k) vectors[v0[k]] = r_2[k];
  }
  lanes_8_vec acc = ((double)0.0 - (lanes_8_vec){});
  for (long long r = 0; r < 2; r += 1) {
    double l_2s[SCALY_WIDTH_8];
    for (long long k = 0; k < SCALY_WIDTH_8; ++k) l_2s[k] = xs[((((i_2 + k) < 4 ? (i_2 + k) : 4) * 2) + r)];
    lanes_8_vec l_2 = *(const lanes_8_vec_mem*)l_2s;
    acc = (acc + l_2);
  }
  lanes_8_vec_st(&totals[i_2], acc, n);
}
static inline void SCALY_KERNEL_multi_output(const double* __restrict xs, double* __restrict vectors, double* __restrict totals) {
  for (long long it_start = 0; it_start <= 5 - SCALY_WIDTH_8; it_start += SCALY_WIDTH_8) {
    lanes_1(it_start, SCALY_WIDTH_8, totals, vectors, xs);
  }
#if (5 % SCALY_WIDTH_8) != 0
  lanes_1(5 - 5 % SCALY_WIDTH_8, 5 % SCALY_WIDTH_8, totals, vectors, xs);
#endif
}

int multi_output_abi(const void* const* arg, void* const* res, multi_output_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {res[0], 80},
      {res[1], 40},
      {arg[0], 80},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "vectors overlaps another buffer");
    assert(SCALY_APART(SCALY_buffers, 1, 3) && "totals overlaps another buffer");
  }
#endif
  SCALY_KERNEL_multi_output((const double*)arg[0], (double*)res[0], (double*)res[1]);
  return SCALY_SUCCESS;
}

void multi_output(const multi_output_xs_t* xs, multi_output_vectors_t* vectors, multi_output_totals_t* totals, multi_output_workspace_t* w) {
  (void)w;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {vectors, 80},
      {totals, 40},
      {xs, 80},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "vectors overlaps another buffer");
    assert(SCALY_APART(SCALY_buffers, 1, 3) && "totals overlaps another buffer");
  }
#endif
  SCALY_KERNEL_multi_output((const double*)xs->data, (double*)vectors->data, (double*)totals->data);
}

#ifdef __cplusplus
}
#endif
