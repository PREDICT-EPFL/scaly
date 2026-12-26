/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -DNDEBUG -fno-math-errno -c dynamics_jac_znext_z.c
 * clang -O3 -DNDEBUG -fno-math-errno -c dynamics_jac_znext_z.c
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
#ifndef SCALY_TYPES_dynamics_jac_znext_z
#define SCALY_TYPES_dynamics_jac_znext_z
typedef struct { SCALY_ALIGNAS(16) double data[4]; } dynamics_jac_znext_z_z_t;
typedef struct { SCALY_ALIGNAS(16) double data[2]; } dynamics_jac_znext_z_u_t;
typedef struct { SCALY_ALIGNAS(16) double data[16]; } dynamics_jac_znext_z_jac_znext_z_t;
typedef struct {
  unsigned char unused;
} dynamics_jac_znext_z_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, double* jac_znext_z, const uint8_t* k, const int32_t* k_2, const double* k_3, const double* s0, int64_t i_2, int64_t v_4, double v_6, double v_7) {
  double ls[SCALY_WIDTH_4];
  for (long long k_4 = 0; k_4 < SCALY_WIDTH_4; ++k_4) ls[k_4] = k_3[(((int64_t)(k[((i + k_4) < 3 ? (i + k_4) : 3)])) + (i_2 * ((int64_t)(k_2[((i + k_4) < 3 ? (i + k_4) : 3)]))))];
  lanes_4_vec l = *(const lanes_4_vec_mem*)ls;
  lanes_4_vec v4 = l;
  lanes_4_vec b;
  for (int k_4 = 0; k_4 < SCALY_WIDTH_4; ++k_4) b[k_4] = 0.050000000000000003;
  lanes_4_vec l_2;
  if (n == SCALY_WIDTH_4) l_2 = *(const lanes_4_vec_mem*)(&s0[i]);
  else for (long long k_4 = 0; k_4 < SCALY_WIDTH_4; ++k_4) l_2[k_4] = s0[((i + k_4) < 3 ? (i + k_4) : 3)];
  lanes_4_vec b_2;
  for (int k_4 = 0; k_4 < SCALY_WIDTH_4; ++k_4) b_2[k_4] = v_6;
  lanes_4_vec b_3;
  for (int k_4 = 0; k_4 < SCALY_WIDTH_4; ++k_4) b_3[k_4] = v_7;
  lanes_4_vec_st(&jac_znext_z[((i + v_4) + 8)], (v4 - (b * ((l_2 * b_2) + (b_3 * v4)))), n);
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, double* jac_znext_z, const uint8_t* k_4, const int32_t* k_5, const double* k_6, int64_t i_4, int64_t v_8) {
  double ls[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) ls[k] = k_6[(((int64_t)(k_4[((i + k) < 3 ? (i + k) : 3)])) + (i_4 * ((int64_t)(k_5[((i + k) < 3 ? (i + k) : 3)]))))];
  lanes_4_vec l = *(const lanes_4_vec_mem*)ls;
  lanes_4_vec_st(&jac_znext_z[(i + v_8)], l, n);
}
static inline void SCALY_KERNEL_dynamics_jac_znext_z(const double* __restrict z, const double* __restrict u, double* __restrict jac_znext_z) {
  (void)u;
  double s0[4];
  static const uint8_t k[4] = {0, 0, 1, 0};
  static const int32_t k_2[4] = {0, 0, -1, 1};
  static const double k_3[2] = {0, 1};
  double s1[1];
  static const uint8_t k_4[4] = {2, 0, 1, 0};
  static const int32_t k_5[4] = {-2, 2, -1, 1};
  static const double k_6[3] = {0, 0.050000000000000003, 1};
  SCALY_IN_LANES
  for (long long i = 0; i < 4; i += 4) {
    double acc = 0.0;
    double acc_2 = 0.0;
    double acc_3 = 0.0;
    double acc_4 = 0.0;
    for (long long r = 0; r < 2; ++r) {
      int64_t v = (r + 2);
      double v_2 = z[v];
      double v_3 = (2.0 * v_2);
      int64_t v0 = (1 + i);
      int64_t v1 = (2 + i);
      int64_t v2 = (3 + i);
      acc = (acc + (v_3 * k_3[(((int64_t)(k[i])) + (r * ((int64_t)(k_2[i]))))]));
      acc_2 = (acc_2 + (v_3 * k_3[(((int64_t)(k[v0])) + (r * ((int64_t)(k_2[v0]))))]));
      acc_3 = (acc_3 + (v_3 * k_3[(((int64_t)(k[v1])) + (r * ((int64_t)(k_2[v1]))))]));
      acc_4 = (acc_4 + (v_3 * k_3[(((int64_t)(k[v2])) + (r * ((int64_t)(k_2[v2]))))]));
    }
    s0[i] = (0.10000000000000001 * acc);
    s0[(1 + i)] = (0.10000000000000001 * acc_2);
    s0[(2 + i)] = (0.10000000000000001 * acc_3);
    s0[(3 + i)] = (0.10000000000000001 * acc_4);
  }
  double acc_5 = 0.0;
  for (long long r_2 = 0; r_2 < 2; ++r_2) {
    double v3 = z[(r_2 + 2)];
    acc_5 = (acc_5 + (v3 * v3));
  }
  s1[0] = (0.10000000000000001 * acc_5);
  double v_7 = s1[0];
  for (long long i_2 = 0; i_2 < 2; ++i_2) {
    int64_t v_4 = (i_2 * 4);
    int64_t v_5 = (i_2 + 2);
    double v_6 = z[v_5];
    for (long long i_3_start = 0; i_3_start <= 4 - SCALY_WIDTH_4; i_3_start += SCALY_WIDTH_4) {
      lanes_1(i_3_start, SCALY_WIDTH_4, jac_znext_z, k, k_2, k_3, s0, i_2, v_4, v_6, v_7);
    }
#if (4 % SCALY_WIDTH_4) != 0
    lanes_1(4 - 4 % SCALY_WIDTH_4, 4 % SCALY_WIDTH_4, jac_znext_z, k, k_2, k_3, s0, i_2, v_4, v_6, v_7);
#endif
  }
  for (long long i_4 = 0; i_4 < 2; ++i_4) {
    int64_t v_8 = (i_4 * 4);
    for (long long i_5_start = 0; i_5_start <= 4 - SCALY_WIDTH_4; i_5_start += SCALY_WIDTH_4) {
      lanes_2(i_5_start, SCALY_WIDTH_4, jac_znext_z, k_4, k_5, k_6, i_4, v_8);
    }
#if (4 % SCALY_WIDTH_4) != 0
    lanes_2(4 - 4 % SCALY_WIDTH_4, 4 % SCALY_WIDTH_4, jac_znext_z, k_4, k_5, k_6, i_4, v_8);
#endif
  }
}

int dynamics_jac_znext_z_abi(const void* const* arg, void* const* res, dynamics_jac_znext_z_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {res[0], 128},
      {arg[0], 32},
      {arg[1], 16},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "jac_znext_z overlaps another buffer");
  }
#endif
  SCALY_KERNEL_dynamics_jac_znext_z((const double*)arg[0], (const double*)arg[1], (double*)res[0]);
  return SCALY_SUCCESS;
}

void dynamics_jac_znext_z(const dynamics_jac_znext_z_z_t* z, const dynamics_jac_znext_z_u_t* u, dynamics_jac_znext_z_jac_znext_z_t* jac_znext_z, dynamics_jac_znext_z_workspace_t* w) {
  (void)w;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {jac_znext_z, 128},
      {z, 32},
      {u, 16},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "jac_znext_z overlaps another buffer");
  }
#endif
  SCALY_KERNEL_dynamics_jac_znext_z((const double*)z->data, (const double*)u->data, (double*)jac_znext_z->data);
}

#ifdef __cplusplus
}
#endif
