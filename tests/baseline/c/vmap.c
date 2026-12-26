/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -DNDEBUG -fno-math-errno -c shooting.c
 * clang -O3 -DNDEBUG -fno-math-errno -c shooting.c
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

#include <stdbool.h>
#ifndef NDEBUG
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
#ifndef SCALY_TYPES_shooting
#define SCALY_TYPES_shooting
typedef struct { SCALY_ALIGNAS(16) double data[16]; } shooting_z_t;
typedef struct { SCALY_ALIGNAS(16) double data[6]; } shooting_u_t;
typedef struct { SCALY_ALIGNAS(16) double data[12]; } shooting_eq_t;
typedef struct {
  unsigned char unused;
} shooting_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, double* eq, const double* u, const double* z) {
  int64_t v0[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) v0[k] = (((i + k) < 2 ? (i + k) : 2) * 4);
  int64_t v1[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) v1[k] = (v0[k] + 2);
  double ls[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) ls[k] = z[v1[k]];
  lanes_4_vec l = *(const lanes_4_vec_mem*)ls;
  lanes_4_vec v2 = l;
  int64_t v3[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) v3[k] = (v0[k] + 3);
  double l_2s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_2s[k] = z[v3[k]];
  lanes_4_vec l_2 = *(const lanes_4_vec_mem*)l_2s;
  lanes_4_vec v4 = l_2;
  lanes_4_vec b;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b[k] = 0.10000000000000001;
  lanes_4_vec v5 = (b * ((v2 * v2) + (v4 * v4)));
  int64_t v6[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) v6[k] = (4 + v0[k]);
  double l_3s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_3s[k] = z[v0[k]];
  lanes_4_vec l_3 = *(const lanes_4_vec_mem*)l_3s;
  lanes_4_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_2[k] = 0.050000000000000003;
  double l_4s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_4s[k] = z[v6[k]];
  lanes_4_vec l_4 = *(const lanes_4_vec_mem*)l_4s;
  lanes_4_vec r = ((l_3 + (b_2 * v2)) - l_4);
  for (long long k = 0; k < n; ++k) eq[v0[k]] = r[k];
  int64_t v7[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) v7[k] = (v0[k] + 1);
  double l_5s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_5s[k] = z[v7[k]];
  lanes_4_vec l_5 = *(const lanes_4_vec_mem*)l_5s;
  lanes_4_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_3[k] = 0.050000000000000003;
  double l_6s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_6s[k] = z[(v6[k] + 1)];
  lanes_4_vec l_6 = *(const lanes_4_vec_mem*)l_6s;
  lanes_4_vec r_2 = ((l_5 + (b_3 * v4)) - l_6);
  for (long long k = 0; k < n; ++k) eq[v7[k]] = r_2[k];
  int64_t v8[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) v8[k] = (((i + k) < 2 ? (i + k) : 2) * 2);
  lanes_4_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_4[k] = 0.050000000000000003;
  double l_7s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_7s[k] = u[v8[k]];
  lanes_4_vec l_7 = *(const lanes_4_vec_mem*)l_7s;
  double l_8s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_8s[k] = z[(v6[k] + 2)];
  lanes_4_vec l_8 = *(const lanes_4_vec_mem*)l_8s;
  lanes_4_vec r_3 = ((v2 + (b_4 * (l_7 - (v5 * v2)))) - l_8);
  for (long long k = 0; k < n; ++k) eq[v1[k]] = r_3[k];
  lanes_4_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_5[k] = 0.050000000000000003;
  double l_9s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_9s[k] = u[(v8[k] + 1)];
  lanes_4_vec l_9 = *(const lanes_4_vec_mem*)l_9s;
  double l_10s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_10s[k] = z[(v6[k] + 3)];
  lanes_4_vec l_10 = *(const lanes_4_vec_mem*)l_10s;
  lanes_4_vec r_4 = ((v4 + (b_5 * (l_9 - (v5 * v4)))) - l_10);
  for (long long k = 0; k < n; ++k) eq[v3[k]] = r_4[k];
}
static inline void SCALY_KERNEL_shooting(const double* __restrict z, const double* __restrict u, double* __restrict eq) {
  for (long long it_start = 0; it_start <= 3 - SCALY_WIDTH_4; it_start += SCALY_WIDTH_4) {
    lanes_1(it_start, SCALY_WIDTH_4, eq, u, z);
  }
#if (3 % SCALY_WIDTH_4) != 0
  lanes_1(3 - 3 % SCALY_WIDTH_4, 3 % SCALY_WIDTH_4, eq, u, z);
#endif
}

int shooting_abi(const void* const* arg, void* const* res, shooting_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {res[0], 96},
      {arg[0], 128},
      {arg[1], 48},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "eq overlaps another buffer");
  }
#endif
  SCALY_KERNEL_shooting((const double*)arg[0], (const double*)arg[1], (double*)res[0]);
  return SCALY_SUCCESS;
}

void shooting(const shooting_z_t* z, const shooting_u_t* u, shooting_eq_t* eq, shooting_workspace_t* w) {
  (void)w;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {eq, 96},
      {z, 128},
      {u, 48},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "eq overlaps another buffer");
  }
#endif
  SCALY_KERNEL_shooting((const double*)z->data, (const double*)u->data, (double*)eq->data);
}

#ifdef __cplusplus
}
#endif
