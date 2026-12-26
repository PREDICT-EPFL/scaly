/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -DNDEBUG -fno-math-errno -c shooting_spjac_eq_z.c
 * clang -O3 -DNDEBUG -fno-math-errno -c shooting_spjac_eq_z.c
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
#ifndef SCALY_TYPES_shooting_spjac_eq_z
#define SCALY_TYPES_shooting_spjac_eq_z
typedef struct { SCALY_ALIGNAS(16) double data[16]; } shooting_spjac_eq_z_z_t;
typedef struct { SCALY_ALIGNAS(16) double data[6]; } shooting_spjac_eq_z_u_t;
typedef struct { SCALY_ALIGNAS(16) double data[36]; } shooting_spjac_eq_z_spjac_eq_z_t;
typedef struct {
  unsigned char unused;
} shooting_spjac_eq_z_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, double* s0, const double* z) {
  int64_t v0[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) v0[k] = (((i + k) < 2 ? (i + k) : 2) * 4);
  double ls[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) ls[k] = z[(v0[k] + 2)];
  lanes_4_vec l = *(const lanes_4_vec_mem*)ls;
  lanes_4_vec v1 = l;
  double l_2s[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) l_2s[k] = z[(v0[k] + 3)];
  lanes_4_vec l_2 = *(const lanes_4_vec_mem*)l_2s;
  lanes_4_vec v2 = l_2;
  lanes_4_vec b;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b[k] = 0.10000000000000001;
  lanes_4_vec v3 = (b * ((v1 * v1) + (v2 * v2)));
  int64_t v4[SCALY_WIDTH_4];
  for (long long k = 0; k < SCALY_WIDTH_4; ++k) v4[k] = (((i + k) < 2 ? (i + k) : 2) * 12);
  lanes_4_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_2[k] = 0.0;
  lanes_4_vec r = b_2;
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 2)] = r[k];
  lanes_4_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_3[k] = 0.0;
  lanes_4_vec r_2 = b_3;
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 3)] = r_2[k];
  lanes_4_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_4[k] = 0.10000000000000001;
  lanes_4_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_5[k] = 2.0;
  lanes_4_vec v5 = (b_4 * (b_5 * v1));
  lanes_4_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_6[k] = 1.0;
  lanes_4_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_7[k] = 0.050000000000000003;
  lanes_4_vec r_3 = (b_6 - (b_7 * ((v5 * v1) + v3)));
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 6)] = r_3[k];
  lanes_4_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_8[k] = 0.050000000000000003;
  lanes_4_vec r_4 = (-(b_8 * (v5 * v2)));
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 7)] = r_4[k];
  lanes_4_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_9[k] = 0.10000000000000001;
  lanes_4_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_10[k] = 2.0;
  lanes_4_vec v6 = (b_9 * (b_10 * v2));
  lanes_4_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_11[k] = 0.050000000000000003;
  lanes_4_vec r_5 = (-(b_11 * (v6 * v1)));
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 10)] = r_5[k];
  lanes_4_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_12[k] = 1.0;
  lanes_4_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_13[k] = 0.050000000000000003;
  lanes_4_vec r_6 = (b_12 - (b_13 * ((v6 * v2) + v3)));
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 11)] = r_6[k];
  lanes_4_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_14[k] = 1.0;
  lanes_4_vec r_7 = b_14;
  for (long long k = 0; k < n; ++k) s0[v4[k]] = r_7[k];
  lanes_4_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_15[k] = 1.0;
  lanes_4_vec r_8 = b_15;
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 1)] = r_8[k];
  lanes_4_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_16[k] = 0.050000000000000003;
  lanes_4_vec r_9 = b_16;
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 4)] = r_9[k];
  lanes_4_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_17[k] = 0.0;
  lanes_4_vec r_10 = b_17;
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 5)] = r_10[k];
  lanes_4_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_18[k] = 0.0;
  lanes_4_vec r_11 = b_18;
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 8)] = r_11[k];
  lanes_4_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_4; ++k) b_19[k] = 0.050000000000000003;
  lanes_4_vec r_12 = b_19;
  for (long long k = 0; k < n; ++k) s0[(v4[k] + 9)] = r_12[k];
}
static inline void SCALY_KERNEL_shooting_spjac_eq_z(const double* __restrict z, const double* __restrict u, double* __restrict spjac_eq_z) {
  (void)u;
  double s0[36];
  static const uint8_t k[12] = {8, 10, 12, 16, 20, 22, 24, 28, 32, 33, 34, 35};
  static const uint8_t k_2[24] = {0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 14, 15, 17, 18, 19, 21, 23, 25, 26, 27, 29, 30, 31};
  static const uint8_t k_3[8] = {0, 1, 4, 6, 7, 9, 10, 11};
  for (long long it_start = 0; it_start <= 3 - SCALY_WIDTH_4; it_start += SCALY_WIDTH_4) {
    lanes_1(it_start, SCALY_WIDTH_4, s0, z);
  }
#if (3 % SCALY_WIDTH_4) != 0
  lanes_1(3 - 3 % SCALY_WIDTH_4, 3 % SCALY_WIDTH_4, s0, z);
#endif
  double v = -1.0;
  for (long long i = 0; i < 12; ++i) {
    spjac_eq_z[((int64_t)(k[i]))] = v;
  }
  for (long long i_2 = 0; i_2 < 3; ++i_2) {
    int64_t v_2 = (i_2 * 8);
    int64_t v_3 = (i_2 * 12);
    for (long long i_3 = 0; i_3 < 8; ++i_3) {
      spjac_eq_z[((int64_t)(k_2[(v_2 + i_3)]))] = s0[(v_3 + ((int64_t)(k_3[i_3])))];
    }
  }
}

int shooting_spjac_eq_z_abi(const void* const* arg, void* const* res, shooting_spjac_eq_z_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {res[0], 288},
      {arg[0], 128},
      {arg[1], 48},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "spjac_eq_z overlaps another buffer");
  }
#endif
  SCALY_KERNEL_shooting_spjac_eq_z((const double*)arg[0], (const double*)arg[1], (double*)res[0]);
  return SCALY_SUCCESS;
}

void shooting_spjac_eq_z(const shooting_spjac_eq_z_z_t* z, const shooting_spjac_eq_z_u_t* u, shooting_spjac_eq_z_spjac_eq_z_t* spjac_eq_z, shooting_spjac_eq_z_workspace_t* w) {
  (void)w;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {spjac_eq_z, 288},
      {z, 128},
      {u, 48},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "spjac_eq_z overlaps another buffer");
  }
#endif
  SCALY_KERNEL_shooting_spjac_eq_z((const double*)z->data, (const double*)u->data, (double*)spjac_eq_z->data);
}

#ifdef __cplusplus
}
#endif
