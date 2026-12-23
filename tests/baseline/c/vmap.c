/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -fno-math-errno -c shooting.c
 * clang -O3 -fno-math-errno -c shooting.c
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
#define SCALY_WIDTH_4_4_4_4 (SCALY_VECTOR_WIDTH < (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4) ? SCALY_VECTOR_WIDTH : (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4))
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
#ifndef SCALY_TYPES_shooting
#define SCALY_TYPES_shooting
typedef struct { SCALY_ALIGNAS(16) double data[16]; } shooting_z_t;
typedef struct { SCALY_ALIGNAS(16) double data[6]; } shooting_u_t;
typedef struct { SCALY_ALIGNAS(16) double data[12]; } shooting_eq_t;
typedef struct {
  unsigned char unused;
} shooting_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, double* SCALY_RESTRICT s0, const double* SCALY_RESTRICT u, const double* SCALY_RESTRICT z) {
  int64_t v0[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v0[k] = (((i + k) < 2 ? (i + k) : 2) * 4);
  int64_t v1[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v1[k] = (v0[k] + 2);
  double ls[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = z[v1[k]];
  lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
  lanes_4_4_4_4_vec v2 = l;
  int64_t v3[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v3[k] = (v0[k] + 3);
  double l_2s[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2s[k] = z[v3[k]];
  lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
  lanes_4_4_4_4_vec v4 = l_2;
  lanes_4_4_4_4_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b[k] = 0.10000000000000001;
  lanes_4_4_4_4_vec v5 = (b * ((v2 * v2) + (v4 * v4)));
  int64_t v6[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v6[k] = (((i + k) < 2 ? (i + k) : 2) * 2);
  lanes_4_4_4_4_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_2[k] = 0.050000000000000003;
  double l_3s[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_3s[k] = u[v6[k]];
  lanes_4_4_4_4_vec l_3 = *(const lanes_4_4_4_4_vec_mem*)l_3s;
  lanes_4_4_4_4_vec r = (v2 + (b_2 * (l_3 - (v5 * v2))));
  for (long long k = 0; k < n; ++k) s0[(v1[k]) + 0] = r[k];
  lanes_4_4_4_4_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_3[k] = 0.050000000000000003;
  double l_4s[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_4s[k] = u[(v6[k] + 1)];
  lanes_4_4_4_4_vec l_4 = *(const lanes_4_4_4_4_vec_mem*)l_4s;
  lanes_4_4_4_4_vec r_2 = (v4 + (b_3 * (l_4 - (v5 * v4))));
  for (long long k = 0; k < n; ++k) s0[(v3[k]) + 0] = r_2[k];
  double l_5s[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_5s[k] = z[v0[k]];
  lanes_4_4_4_4_vec l_5 = *(const lanes_4_4_4_4_vec_mem*)l_5s;
  lanes_4_4_4_4_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_4[k] = 0.050000000000000003;
  lanes_4_4_4_4_vec r_3 = (l_5 + (b_4 * v2));
  for (long long k = 0; k < n; ++k) s0[(v0[k]) + 0] = r_3[k];
  int64_t v7[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v7[k] = (v0[k] + 1);
  double l_6s[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_6s[k] = z[v7[k]];
  lanes_4_4_4_4_vec l_6 = *(const lanes_4_4_4_4_vec_mem*)l_6s;
  lanes_4_4_4_4_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_5[k] = 0.050000000000000003;
  lanes_4_4_4_4_vec r_4 = (l_6 + (b_5 * v4));
  for (long long k = 0; k < n; ++k) s0[(v7[k]) + 0] = r_4[k];
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, double* eq, const double* SCALY_RESTRICT s0, const double* z) {
  int64_t v8[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v8[k] = ((i + k) < 11 ? (i + k) : 11);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[v8[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[v8[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&z[(v8[0] + 4)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = z[(v8[k] + 4)];
  lanes_8_8_8_8_vec_st(&eq[(v8[0]) + 0], (l - l_2), n);
}
static inline void SCALY_KERNEL_shooting(const double* z, const double* u, double* eq) {
  double s0[12];
  for (long long it_start = 0; it_start <= 3 - SCALY_WIDTH_4_4_4_4; it_start += SCALY_WIDTH_4_4_4_4) {
    lanes_1(it_start, SCALY_WIDTH_4_4_4_4, s0, u, z);
  }
#if (3 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_1(3 - 3 % SCALY_WIDTH_4_4_4_4, 3 % SCALY_WIDTH_4_4_4_4, s0, u, z);
#endif
  for (long long i_start = 0; i_start <= 12 - SCALY_WIDTH_8_8_8_8; i_start += SCALY_WIDTH_8_8_8_8) {
    lanes_2(i_start, SCALY_WIDTH_8_8_8_8, eq, s0, z);
  }
#if (12 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_2(12 - 12 % SCALY_WIDTH_8_8_8_8, 12 % SCALY_WIDTH_8_8_8_8, eq, s0, z);
#endif
}

int shooting_abi(const void* const* arg, void* const* res, shooting_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifdef SCALY_DEBUG_BUFFERS
  const SCALY_BUFFER_RANGE SCALY_RANGES[] = {
    {(uintptr_t)w, 0},
    {(uintptr_t)arg[0], 128},
    {(uintptr_t)arg[1], 48},
    {(uintptr_t)res[0], 96},
  };
  if (!SCALY_BUFFERS_DISJOINT(SCALY_RANGES, 4, 3)) return SCALY_ERR_OVERLAP;
#endif
  SCALY_KERNEL_shooting((const double*)arg[0], (const double*)arg[1], (double*)res[0]);
  return SCALY_SUCCESS;
}

void shooting(const shooting_z_t* z, const shooting_u_t* u, shooting_eq_t* eq, shooting_workspace_t* w) {
#ifdef SCALY_DEBUG_BUFFERS
  const void* arg[] = {z ? z->data : NULL, u ? u->data : NULL};
  void* res[] = {eq ? eq->data : NULL};
  SCALY_ABORT_ON_ERROR(shooting_abi(arg, res, w));
#else
  (void)w;
  SCALY_KERNEL_shooting((const double*)z->data, (const double*)u->data, (double*)eq->data);
#endif
}

#ifdef __cplusplus
}
#endif
