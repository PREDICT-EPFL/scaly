/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -fno-math-errno -c dynamics_jac_znext_z.c
 * clang -O3 -fno-math-errno -c dynamics_jac_znext_z.c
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
#ifndef SCALY_TYPES_dynamics_jac_znext_z
#define SCALY_TYPES_dynamics_jac_znext_z
typedef struct { SCALY_ALIGNAS(16) double data[4]; } dynamics_jac_znext_z_z_t;
typedef struct { SCALY_ALIGNAS(16) double data[2]; } dynamics_jac_znext_z_u_t;
typedef struct { SCALY_ALIGNAS(16) double data[16]; } dynamics_jac_znext_z_jac_znext_z_t;
typedef struct {
  unsigned char unused;
} dynamics_jac_znext_z_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const uint8_t* SCALY_RESTRICT k, const int32_t* SCALY_RESTRICT k_2, const double* SCALY_RESTRICT k_3, double* SCALY_RESTRICT s0, const double* SCALY_RESTRICT z) {
  lanes_4_4_4_4_vec b;
  for (int k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) b[k_4] = 0.0;
  lanes_4_4_4_4_vec acc = b;
  int64_t v[SCALY_WIDTH_4_4_4_4];
  for (long long k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) v[k_4] = ((int64_t)(k[((i + k_4) < 3 ? (i + k_4) : 3)]));
  int64_t v_2[SCALY_WIDTH_4_4_4_4];
  for (long long k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) v_2[k_4] = ((int64_t)(k_2[((i + k_4) < 3 ? (i + k_4) : 3)]));
  for (long long r = 0; r < 2; r += 1) {
    lanes_4_4_4_4_vec b_2;
    for (int k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) b_2[k_4] = 2.0;
    lanes_4_4_4_4_vec l = (double)z[(r + 2)] - (lanes_4_4_4_4_vec){};
    double l_2s[SCALY_WIDTH_4_4_4_4];
    for (long long k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) l_2s[k_4] = k_3[(v[k_4] + (r * v_2[k_4]))];
    lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
    acc = (acc + ((b_2 * l) * l_2));
  }
  lanes_4_4_4_4_vec b_3;
  for (int k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) b_3[k_4] = 0.10000000000000001;
  lanes_4_4_4_4_vec_st(&s0[(i) + 0], (b_3 * acc), n);
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, double* SCALY_RESTRICT jac_znext_z, const uint8_t* SCALY_RESTRICT k, const int32_t* SCALY_RESTRICT k_2, const double* SCALY_RESTRICT k_3, const double* SCALY_RESTRICT s0, int64_t i_2, int64_t v_3, double v_5, double v_6) {
  int64_t v4[SCALY_WIDTH_4_4_4_4];
  for (long long k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) v4[k_4] = ((i + k_4) < 3 ? (i + k_4) : 3);
  double ls[SCALY_WIDTH_4_4_4_4];
  for (long long k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) ls[k_4] = k_3[(((int64_t)(k[v4[k_4]])) + (i_2 * ((int64_t)(k_2[v4[k_4]]))))];
  lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
  lanes_4_4_4_4_vec v1 = l;
  int64_t v2[SCALY_WIDTH_4_4_4_4];
  for (long long k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) v2[k_4] = ((i + k_4) < 3 ? (i + k_4) : 3);
  lanes_4_4_4_4_vec b;
  for (int k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) b[k_4] = 0.050000000000000003;
  lanes_4_4_4_4_vec l_2;
  if (n == SCALY_WIDTH_4_4_4_4) l_2 = *(const lanes_4_4_4_4_vec_mem*)(&s0[v2[0]]);
  else for (long long k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) l_2[k_4] = s0[v2[k_4]];
  lanes_4_4_4_4_vec b_2;
  for (int k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) b_2[k_4] = v_5;
  lanes_4_4_4_4_vec b_3;
  for (int k_4 = 0; k_4 < SCALY_WIDTH_4_4_4_4; ++k_4) b_3[k_4] = v_6;
  lanes_4_4_4_4_vec_st(&jac_znext_z[(((v2[0] + v_3) + 8)) + 0], (v1 - (b * ((l_2 * b_2) + (b_3 * v1)))), n);
}
static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, double* SCALY_RESTRICT jac_znext_z, const uint8_t* SCALY_RESTRICT k_4, const int32_t* SCALY_RESTRICT k_5, const double* SCALY_RESTRICT k_6, int64_t i_4, int64_t v_7) {
  int64_t v3[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v3[k] = ((i + k) < 3 ? (i + k) : 3);
  double ls[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = k_6[(((int64_t)(k_4[v3[k]])) + (i_4 * ((int64_t)(k_5[v3[k]]))))];
  lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
  lanes_4_4_4_4_vec_st(&jac_znext_z[((v3[0] + v_7)) + 0], l, n);
}
static inline void SCALY_KERNEL_dynamics_jac_znext_z(const double* z, const double* u, double* jac_znext_z) {
  (void)u;
  double s0[4];
  static const uint8_t k[4] = {0, 0, 1, 0};
  static const int32_t k_2[4] = {0, 0, -1, 1};
  static const double k_3[2] = {0, 1};
  double s1[1];
  static const uint8_t k_4[4] = {2, 0, 1, 0};
  static const int32_t k_5[4] = {-2, 2, -1, 1};
  static const double k_6[3] = {0, 0.050000000000000003, 1};
  for (long long i_start = 0; i_start <= 4 - SCALY_WIDTH_4_4_4_4; i_start += SCALY_WIDTH_4_4_4_4) {
    lanes_1(i_start, SCALY_WIDTH_4_4_4_4, k, k_2, k_3, s0, z);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_1(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, k, k_2, k_3, s0, z);
#endif
  double acc_2 = 0.0;
  for (long long r_2 = 0; r_2 < 2; ++r_2) {
    double v0 = z[(r_2 + 2)];
    acc_2 = (acc_2 + (v0 * v0));
  }
  s1[0] = (0.10000000000000001 * acc_2);
  double v_6 = s1[0];
  for (long long i_2 = 0; i_2 < 2; ++i_2) {
    int64_t v_3 = (i_2 * 4);
    int64_t v_4 = (i_2 + 2);
    double v_5 = z[v_4];
    for (long long i_3_start = 0; i_3_start <= 4 - SCALY_WIDTH_4_4_4_4; i_3_start += SCALY_WIDTH_4_4_4_4) {
      lanes_2(i_3_start, SCALY_WIDTH_4_4_4_4, jac_znext_z, k, k_2, k_3, s0, i_2, v_3, v_5, v_6);
    }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
    lanes_2(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, jac_znext_z, k, k_2, k_3, s0, i_2, v_3, v_5, v_6);
#endif
  }
  for (long long i_4 = 0; i_4 < 2; ++i_4) {
    int64_t v_7 = (i_4 * 4);
    for (long long i_5_start = 0; i_5_start <= 4 - SCALY_WIDTH_4_4_4_4; i_5_start += SCALY_WIDTH_4_4_4_4) {
      lanes_3(i_5_start, SCALY_WIDTH_4_4_4_4, jac_znext_z, k_4, k_5, k_6, i_4, v_7);
    }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
    lanes_3(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, jac_znext_z, k_4, k_5, k_6, i_4, v_7);
#endif
  }
}

int dynamics_jac_znext_z_abi(const void* const* arg, void* const* res, dynamics_jac_znext_z_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifdef SCALY_DEBUG_BUFFERS
  const SCALY_BUFFER_RANGE SCALY_RANGES[] = {
    {(uintptr_t)w, 0},
    {(uintptr_t)arg[0], 32},
    {(uintptr_t)arg[1], 16},
    {(uintptr_t)res[0], 128},
  };
  if (!SCALY_BUFFERS_DISJOINT(SCALY_RANGES, 4, 3)) return SCALY_ERR_OVERLAP;
#endif
  SCALY_KERNEL_dynamics_jac_znext_z((const double*)arg[0], (const double*)arg[1], (double*)res[0]);
  return SCALY_SUCCESS;
}

void dynamics_jac_znext_z(const dynamics_jac_znext_z_z_t* z, const dynamics_jac_znext_z_u_t* u, dynamics_jac_znext_z_jac_znext_z_t* jac_znext_z, dynamics_jac_znext_z_workspace_t* w) {
#ifdef SCALY_DEBUG_BUFFERS
  const void* arg[] = {z ? z->data : NULL, u ? u->data : NULL};
  void* res[] = {jac_znext_z ? jac_znext_z->data : NULL};
  SCALY_ABORT_ON_ERROR(dynamics_jac_znext_z_abi(arg, res, w));
#else
  (void)w;
  SCALY_KERNEL_dynamics_jac_znext_z((const double*)z->data, (const double*)u->data, (double*)jac_znext_z->data);
#endif
}

#ifdef __cplusplus
}
#endif
