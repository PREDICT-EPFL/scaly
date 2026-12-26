/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -DNDEBUG -fno-math-errno -c seed_pair_map.c
 * clang -O3 -DNDEBUG -fno-math-errno -c seed_pair_map.c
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
#define SCALY_WIDTH_4 (SCALY_VECTOR_WIDTH < 4 ? SCALY_VECTOR_WIDTH : 4)
typedef double lanes_4_vec __attribute__((vector_size(8 * SCALY_WIDTH_4)));
typedef lanes_4_vec lanes_4_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_4_vec_st(double* p, lanes_4_vec v, long long n) {
  if (n == SCALY_WIDTH_4) *(lanes_4_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
static inline __attribute__((always_inline)) lanes_4_vec lanes_4_vec_cos(lanes_4_vec x) {
  lanes_4_vec result;
  for (int i = 0; i < SCALY_WIDTH_4; ++i) result[i] = cos(x[i]);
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
#ifndef SCALY_TYPES_seed_pair_map
#define SCALY_TYPES_seed_pair_map
typedef struct { SCALY_ALIGNAS(16) double data[12]; } seed_pair_map_x_t;
typedef struct { SCALY_ALIGNAS(16) double data[144]; } seed_pair_map_d_t;
typedef struct { SCALY_ALIGNAS(16) double data[36]; } seed_pair_map_y_t;
typedef struct {
  unsigned char unused;
} seed_pair_map_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const double* s0, double* s1, const double* x, double* y) {
  for (long long i_4 = 0; i_4 < 4; i_4 += 1) {
    double ls[SCALY_WIDTH_4];
    for (long long k = 0; k < SCALY_WIDTH_4; ++k) ls[k] = x[((((i + k) < 2 ? (i + k) : 2) * 4) + ((i_4 * 5) % 4))];
    lanes_4_vec l = *(const lanes_4_vec_mem*)ls;
    *(lanes_4_vec_mem*)(&s1[((i_4 * SCALY_WIDTH_4) + 0)]) = lanes_4_vec_cos(l);
  }
  for (long long i_5 = 0; i_5 < 3; i_5 += 1) {
    int64_t v_4 = (i_5 * 4);
    int64_t v_5 = (i_5 * 16);
    for (long long i_6 = 0; i_6 < 4; i_6 += 1) {
      double l_2s[SCALY_WIDTH_4];
      for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_2s[k] = s0[((((i + k) < 2 ? (i + k) : 2) * 48) + (v_5 + (i_6 * 5)))];
      lanes_4_vec l_2 = *(const lanes_4_vec_mem*)l_2s;
      lanes_4_vec l_3 = *(const lanes_4_vec_mem*)(&s1[((i_6 * SCALY_WIDTH_4) + 0)]);
      lanes_4_vec r = (l_2 * l_3);
      for (long long k = 0; k < n; ++k) y[((((i + k) < 2 ? (i + k) : 2) * 12) + (v_4 + i_6))] = r[k];
    }
  }
}
static inline void SCALY_KERNEL_seed_pair_map(const double* __restrict x, const double* __restrict d, double* __restrict y) {
  double s0[144];
  double s1[16];
  for (long long i = 0; i < 3; ++i) {
    int64_t v = (i * 48);
    for (long long i_2 = 0; i_2 < 3; ++i_2) {
      int64_t v_2 = (i_2 * 16);
      int64_t v_3 = (v + v_2);
      for (long long i_3 = 0; i_3 < 4; ++i_3) {
        int64_t v0 = (v_3 + (i_3 * 5));
        s0[v0] = (d[v0] * 1.0);
      }
    }
  }
  for (long long it_start = 0; it_start <= 3 - SCALY_WIDTH_4; it_start += SCALY_WIDTH_4) {
    lanes_1(it_start, SCALY_WIDTH_4, s0, s1, x, y);
  }
#if (3 % SCALY_WIDTH_4) != 0
  lanes_1(3 - 3 % SCALY_WIDTH_4, 3 % SCALY_WIDTH_4, s0, s1, x, y);
#endif
}

int seed_pair_map_abi(const void* const* arg, void* const* res, seed_pair_map_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {res[0], 288},
      {arg[0], 96},
      {arg[1], 1152},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "y overlaps another buffer");
  }
#endif
  SCALY_KERNEL_seed_pair_map((const double*)arg[0], (const double*)arg[1], (double*)res[0]);
  return SCALY_SUCCESS;
}

void seed_pair_map(const seed_pair_map_x_t* x, const seed_pair_map_d_t* d, seed_pair_map_y_t* y, seed_pair_map_workspace_t* w) {
  (void)w;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {y, 288},
      {x, 96},
      {d, 1152},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "y overlaps another buffer");
  }
#endif
  SCALY_KERNEL_seed_pair_map((const double*)x->data, (const double*)d->data, (double*)y->data);
}

#ifdef __cplusplus
}
#endif
