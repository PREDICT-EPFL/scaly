/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -fno-math-errno -c seed_pair_map.c
 * clang -O3 -fno-math-errno -c seed_pair_map.c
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
#define SCALY_WIDTH_4_4_4_4 (SCALY_VECTOR_WIDTH < (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4) ? SCALY_VECTOR_WIDTH : (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4))
typedef double lanes_4_4_4_4_vec __attribute__((vector_size(8 * SCALY_WIDTH_4_4_4_4)));
typedef lanes_4_4_4_4_vec lanes_4_4_4_4_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_4_4_4_4_vec_st(double* p, lanes_4_4_4_4_vec v, long long n) {
  if (n == SCALY_WIDTH_4_4_4_4) *(lanes_4_4_4_4_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
static inline __attribute__((always_inline)) lanes_4_4_4_4_vec lanes_4_4_4_4_vec_cos(lanes_4_4_4_4_vec x) {
  lanes_4_4_4_4_vec result;
  for (int i = 0; i < SCALY_WIDTH_4_4_4_4; ++i) result[i] = cos(x[i]);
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
#ifndef SCALY_TYPES_seed_pair_map
#define SCALY_TYPES_seed_pair_map
typedef struct { SCALY_ALIGNAS(16) double data[12]; } seed_pair_map_x_t;
typedef struct { SCALY_ALIGNAS(16) double data[144]; } seed_pair_map_d_t;
typedef struct { SCALY_ALIGNAS(16) double data[36]; } seed_pair_map_y_t;
typedef struct {
  unsigned char unused;
} seed_pair_map_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const double* SCALY_RESTRICT d, const double* SCALY_RESTRICT k, double* SCALY_RESTRICT s0, int64_t i_3, int64_t v, int64_t v_2, int64_t v_3, int64_t v_4) {
  int64_t v0[SCALY_WIDTH_4_4_4_4];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_4_4_4_4; ++k_2) v0[k_2] = (((v + ((i + k_2) < 3 ? (i + k_2) : 3)) + v_2) + v_3);
  int64_t v1[SCALY_WIDTH_4_4_4_4];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_4_4_4_4; ++k_2) v1[k_2] = ((i + k_2) < 3 ? (i + k_2) : 3);
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&d[v0[0]]);
  else for (long long k_2 = 0; k_2 < SCALY_WIDTH_4_4_4_4; ++k_2) l[k_2] = d[v0[k_2]];
  double l_2s[SCALY_WIDTH_4_4_4_4];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_4_4_4_4; ++k_2) l_2s[k_2] = k[((int64_t)(((i_3 <= v1[k_2]) && (v1[k_2] < v_4)) ? 1 : 0))];
  lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
  lanes_4_4_4_4_vec_st(&s0[(v0[0]) + 0], (l * l_2), n);
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, const double* SCALY_RESTRICT s0, double* SCALY_RESTRICT s1, const double* x, double* y) {
  for (long long i_5 = 0; i_5 < 4; i_5 += 1) {
    double ls[SCALY_WIDTH_4_4_4_4];
    for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = x[((((i + k) < 2 ? (i + k) : 2) * 4) + ((i_5 * 5) % 4))];
    lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
    *(lanes_4_4_4_4_vec_mem*)(&s1[(((i_5 * SCALY_WIDTH_4_4_4_4) + 0)) + 0]) = lanes_4_4_4_4_vec_cos(l);
  }
  for (long long i_6 = 0; i_6 < 3; i_6 += 1) {
    int64_t v_5 = (i_6 * 4);
    int64_t v_6 = (i_6 * 16);
    for (long long i_7 = 0; i_7 < 4; i_7 += 1) {
      int64_t v2[SCALY_WIDTH_4_4_4_4];
      for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v2[k] = ((i + k) < 2 ? (i + k) : 2);
      double l_2s[SCALY_WIDTH_4_4_4_4];
      for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2s[k] = s0[((v2[k] * 48) + (v_6 + (i_7 * 5)))];
      lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
      lanes_4_4_4_4_vec l_3 = *(const lanes_4_4_4_4_vec_mem*)(&s1[((i_7 * SCALY_WIDTH_4_4_4_4) + 0)]);
      lanes_4_4_4_4_vec r = (l_2 * l_3);
      for (long long k = 0; k < n; ++k) y[(((v2[k] * 12) + (v_5 + i_7))) + 0] = r[k];
    }
  }
}
static inline void SCALY_KERNEL_seed_pair_map(const double* x, const double* d, double* y) {
  double s0[144];
  static const double k[2] = {0, 1};
  double s1[16];
  for (long long i = 0; i < 3; ++i) {
    int64_t v = (i * 48);
    for (long long i_2 = 0; i_2 < 3; ++i_2) {
      int64_t v_2 = (i_2 * 16);
      for (long long i_3 = 0; i_3 < 4; ++i_3) {
        int64_t v_3 = (i_3 * 4);
        int64_t v_4 = (i_3 + 1);
        for (long long i_4_start = 0; i_4_start <= 4 - SCALY_WIDTH_4_4_4_4; i_4_start += SCALY_WIDTH_4_4_4_4) {
          lanes_1(i_4_start, SCALY_WIDTH_4_4_4_4, d, k, s0, i_3, v, v_2, v_3, v_4);
        }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
        lanes_1(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, d, k, s0, i_3, v, v_2, v_3, v_4);
#endif
      }
    }
  }
  for (long long it_start = 0; it_start <= 3 - SCALY_WIDTH_4_4_4_4; it_start += SCALY_WIDTH_4_4_4_4) {
    lanes_2(it_start, SCALY_WIDTH_4_4_4_4, s0, s1, x, y);
  }
#if (3 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_2(3 - 3 % SCALY_WIDTH_4_4_4_4, 3 % SCALY_WIDTH_4_4_4_4, s0, s1, x, y);
#endif
}

int seed_pair_map_abi(const void* const* arg, void* const* res, seed_pair_map_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifdef SCALY_DEBUG_BUFFERS
  const SCALY_BUFFER_RANGE SCALY_RANGES[] = {
    {(uintptr_t)w, 0},
    {(uintptr_t)arg[0], 96},
    {(uintptr_t)arg[1], 1152},
    {(uintptr_t)res[0], 288},
  };
  if (!SCALY_BUFFERS_DISJOINT(SCALY_RANGES, 4, 3)) return SCALY_ERR_OVERLAP;
#endif
  SCALY_KERNEL_seed_pair_map((const double*)arg[0], (const double*)arg[1], (double*)res[0]);
  return SCALY_SUCCESS;
}

void seed_pair_map(const seed_pair_map_x_t* x, const seed_pair_map_d_t* d, seed_pair_map_y_t* y, seed_pair_map_workspace_t* w) {
#ifdef SCALY_DEBUG_BUFFERS
  const void* arg[] = {x ? x->data : NULL, d ? d->data : NULL};
  void* res[] = {y ? y->data : NULL};
  SCALY_ABORT_ON_ERROR(seed_pair_map_abi(arg, res, w));
#else
  (void)w;
  SCALY_KERNEL_seed_pair_map((const double*)x->data, (const double*)d->data, (double*)y->data);
#endif
}

#ifdef __cplusplus
}
#endif
