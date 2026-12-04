/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * lanes=auto, dialect=gnu, vector_libm=glibc, reciprocal=False, frame_budget=65536
 * Math library: glibc x86-64; tanh requires glibc >= 2.35
 * gcc -O3 -march=native -mno-avx512f -fno-math-errno -c paper_M6_N25_stages_mapped_hess.c
 * clang -O3 -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec -c paper_M6_N25_stages_mapped_hess.c
 * Link with: -lmvec -lm
 */
#include "paper_M6_N25_stages_mapped_hess.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));
#ifndef SCALY_LANES
#if defined(__AVX512F__)
#define SCALY_LANES 8
#elif defined(__AVX__) || (defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS >= 256)
#define SCALY_LANES 4
#elif defined(__SSE2__) || defined(__aarch64__)
#define SCALY_LANES 2
#else
#define SCALY_LANES 1
#endif
#endif
#if SCALY_LANES != 1 && SCALY_LANES != 2 && SCALY_LANES != 4 && SCALY_LANES != 8
#error "SCALY_LANES must be 1, 2, 4 or 8"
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
#define SCALY_WIDTH_8_8_8_8 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 8) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 8))
typedef double lanes_8_8_8_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_8_8_8_8)));
typedef lanes_8_8_8_8_vec lanes_8_8_8_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_8_8_8_8_vec_st(double* p, lanes_8_8_8_8_vec v, long long n) {
  if (n == SCALY_WIDTH_8_8_8_8) *(lanes_8_8_8_8_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
#define SCALY_WIDTH_4_8_8_8 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 4) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 4))
typedef double lanes_4_8_8_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_4_8_8_8)));
typedef lanes_4_8_8_8_vec lanes_4_8_8_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_4_8_8_8_vec_st(double* p, lanes_4_8_8_8_vec v, long long n) {
  if (n == SCALY_WIDTH_4_8_8_8) *(lanes_4_8_8_8_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
#ifdef __cplusplus
extern "C" {
#endif
static inline __attribute__((always_inline)) lanes_4_8_8_8_vec lanes_4_8_8_8_vec_sqrt(lanes_4_8_8_8_vec x) {
  lanes_4_8_8_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_4_8_8_8; ++i) result[i] = sqrt(x[i]);
  return result;
}
#ifdef __cplusplus
}
#endif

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
#ifndef SCALY_TYPES_paper_M6_N25_stages_mapped_hess
#define SCALY_TYPES_paper_M6_N25_stages_mapped_hess
typedef struct { SCALY_ALIGNAS(16) double data[1089]; } paper_M6_N25_stages_mapped_hess_z_x_N_t;
typedef struct { SCALY_ALIGNAS(16) double data[39]; } paper_M6_N25_stages_mapped_hess_initial_state_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } paper_M6_N25_stages_mapped_hess_lam_f_t;
typedef struct { SCALY_ALIGNAS(16) double data[1089]; } paper_M6_N25_stages_mapped_hess_lam_g_t;
typedef struct { SCALY_ALIGNAS(16) double data[45150]; } paper_M6_N25_stages_mapped_hess_stages_t;
typedef struct { SCALY_ALIGNAS(16) double data[1560]; } paper_M6_N25_stages_mapped_hess_terminal_t;
typedef struct {
  SCALY_ALIGNAS(64) double f64[68576];
} paper_M6_N25_stages_mapped_hess_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_37(long long i, long long n, double* hess, int64_t v) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&hess[((v + i)) + 0], b, n);
}
static inline void paper_M6_N25_stages_terminal_hess_raw(const double* z, const double* lam_f, const double* lam_g, double* hess) {
  (void)z;
  (void)lam_f;
  (void)lam_g;
  for (long long i = 0; i < 40; ++i) {
    int64_t v = (i * 39);
    for (long long i_2_start = 0; i_2_start <= 39 - SCALY_WIDTH_8_8_8_8; i_2_start += SCALY_WIDTH_8_8_8_8) {
      lanes_37(i_2_start, SCALY_WIDTH_8_8_8_8, hess, v);
    }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_37(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, hess, v);
#endif
  }
}

static inline __attribute__((always_inline)) void lanes_38(long long i, long long n, double* hess, int64_t v) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&hess[((i + v)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_39(long long i, long long n, double* hess, const double* lam_g) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = ((i + k) < 38 ? (i + k) : 38);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&lam_g[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = lam_g[v0[k]];
  lanes_8_8_8_8_vec_st(&hess[((v0[0] + 1521)) + 0], l, n);
}
static inline void paper_M6_N25_stages_initial_hess_raw(const double* x, const double* initial_state, const double* lam_g, double* hess) {
  (void)x;
  (void)initial_state;
  for (long long i = 0; i < 39; ++i) {
    int64_t v = (i * 39);
    for (long long i_2_start = 0; i_2_start <= 39 - SCALY_WIDTH_8_8_8_8; i_2_start += SCALY_WIDTH_8_8_8_8) {
      lanes_38(i_2_start, SCALY_WIDTH_8_8_8_8, hess, v);
    }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_38(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, hess, v);
#endif
  }
  for (long long i_3_start = 0; i_3_start <= 39 - SCALY_WIDTH_8_8_8_8; i_3_start += SCALY_WIDTH_8_8_8_8) {
    lanes_39(i_3_start, SCALY_WIDTH_8_8_8_8, hess, lam_g);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_39(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, hess, lam_g);
#endif
}

static inline __attribute__((always_inline)) void lanes_40(long long i, long long n, const double* s1, double* s2, double* s3) {
  int64_t v0[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v0[k] = (((i + k) < 6 ? (i + k) : 6) * 3);
  int64_t v1[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v1[k] = (3 + v0[k]);
  int64_t v2[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v2[k] = (0 + v0[k]);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s1[(v1[k] + 0)];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s1[(v2[k] + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  lanes_4_8_8_8_vec v3 = (l - l_2);
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s1[(v1[k] + 1)];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s1[(v2[k] + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  lanes_4_8_8_8_vec v4 = (l_3 - l_4);
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s1[(v1[k] + 2)];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s1[(v2[k] + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  lanes_4_8_8_8_vec v5 = (l_5 - l_6);
  lanes_4_8_8_8_vec v6 = lanes_4_8_8_8_vec_sqrt((((v3 * v3) + (v4 * v4)) + (v5 * v5)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec v7 = (b / v6);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 0.5;
  lanes_4_8_8_8_vec v8 = (b_2 / v6);
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 2.0;
  lanes_4_8_8_8_vec v9 = (b_3 * ((v7 * (v8 * (b_4 * v3))) / v6));
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec v10 = (b_5 * ((v7 * (v8 * (b_6 * v4))) / v6));
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec v11 = (b_7 * ((v7 * (v8 * (b_8 * v5))) / v6));
  lanes_4_8_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_9[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_10[k] = 1.0;
  lanes_4_8_8_8_vec v12 = (b_9 * (b_10 - v7));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((10 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v9 * v4);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((11 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v9 * v5);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((12 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v10 * v3);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((14 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v10 * v5);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((15 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v11 * v3);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((16 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v11 * v4);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((9 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((v9 * v3) + v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((13 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((v10 * v4) + v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((17 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((v11 * v5) + v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((1 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v9 * v4));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((2 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v9 * v5));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((3 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v10 * v3));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((5 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v10 * v5));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((6 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v11 * v3));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((7 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v11 * v4));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((0 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((-(v9 * v3)) - v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((4 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((-(v10 * v4)) - v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((8 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((-(v11 * v5)) - v12);
  for (long long i_7 = 0; i_7 < 18; i_7 += 1) {
    int64_t v13 = (0 + i_7);
    lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)(&s3[((v13 * SCALY_WIDTH_4_8_8_8) + 0)]);
    lanes_4_8_8_8_vec r = l_7;
    for (long long k = 0; k < n; ++k) s2[(((((i + k) < 6 ? (i + k) : 6) * 18) + v13)) + 0] = r[k];
  }
}
static __attribute__((noinline)) void rhs_fwd_f247c795c0_support_2_raw(const double* x, const double* fwd_x, double* fwd_rhs) {
  double s0[1008];
  static const uint8_t k[882] = {1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
  double s1[882];
  double s2[126];
  double s3[144];
  static const int64_t k_2[126] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  static const double k_3[2] = {0, 1};
  static const uint8_t k_4[378] = {1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1};
  for (long long i = 0; i < 42; ++i) {
    int64_t v = (i * 24);
    int64_t v_2 = (i * 21);
    int64_t v_3 = (i * 39);
    for (long long i_2 = 0; i_2 < 21; ++i_2) {
      s0[((v + i_2) + 3)] = (k[(v_2 + i_2)] ? fwd_x[(v_3 + i_2)] : 0.0);
    }
  }
  for (long long i_3 = 0; i_3 < 42; ++i_3) {
    int64_t v_4 = (i_3 * 24);
    for (long long i_4 = 0; i_4 < 3; ++i_4) {
      s0[(v_4 + i_4)] = 0.0;
    }
  }
  for (long long i_5 = 0; i_5 < 8; ++i_5) {
    int64_t v_5 = (i_5 * 3);
    for (long long i_6 = 0; i_6 < 3; ++i_6) {
      int64_t v14 = (v_5 + i_6);
      s1[v14] = ((i_6 == v14) ? 0.0 : x[((v14 + -3) > 0 ? (v14 + -3) : 0)]);
    }
  }
  for (long long it_start = 0; it_start <= 7 - SCALY_WIDTH_4_8_8_8; it_start += SCALY_WIDTH_4_8_8_8) {
    lanes_40(it_start, SCALY_WIDTH_4_8_8_8, s1, s2, s3);
  }
#if (7 % SCALY_WIDTH_4_8_8_8) != 0
  lanes_40(7 - 7 % SCALY_WIDTH_4_8_8_8, 7 % SCALY_WIDTH_4_8_8_8, s1, s2, s3);
#endif
  for (long long i_8 = 0; i_8 < 42; ++i_8) {
    int64_t v_6 = (i_8 * 21);
    int64_t v_9 = (i_8 * 24);
    for (long long i_9 = 0; i_9 < 7; ++i_9) {
      int64_t v_7 = (i_9 * 3);
      int64_t v_8 = (v_6 + v_7);
      int64_t v_10 = (v_9 + v_7);
      double v_11 = s0[v_10];
      int64_t v_12 = (i_9 * 18);
      int64_t v_13 = (v_10 + 1);
      double v_14 = s0[v_13];
      int64_t v_15 = (v_10 + 2);
      double v_16 = s0[v_15];
      int64_t v_17 = (v_10 + 3);
      double v_18 = s0[v_17];
      int64_t v_19 = (v_10 + 4);
      double v_20 = s0[v_19];
      int64_t v_21 = (v_10 + 5);
      double v_22 = s0[v_21];
      for (long long i_10 = 0; i_10 < 3; ++i_10) {
        int64_t v15 = (v_12 + i_10);
        s1[(v_8 + i_10)] = ((((((v_11 * s2[v15]) + (v_14 * s2[(v15 + 3)])) + (v_16 * s2[(v15 + 6)])) + (v_18 * s2[(v15 + 9)])) + (v_20 * s2[(v15 + 12)])) + (v_22 * s2[(v15 + 15)]));
      }
    }
  }
  for (long long i_11 = 0; i_11 < 42; ++i_11) {
    int64_t v_23 = (i_11 * 39);
    int64_t v_24 = (i_11 * 21);
    for (long long i_12 = 0; i_12 < 18; ++i_12) {
      int64_t v16 = (v_24 + i_12);
      fwd_rhs[((v_23 + i_12) + 21)] = ((s1[(v16 + 3)] - s1[v16]) / 0.029999999999999999);
    }
  }
  for (long long i_13 = 0; i_13 < 42; ++i_13) {
    int64_t v_25 = (i_13 * 39);
    int64_t v_26 = (i_13 * 3);
    for (long long i_14 = 0; i_14 < 3; ++i_14) {
      fwd_rhs[((v_25 + i_14) + 18)] = k_3[k_2[(v_26 + i_14)]];
    }
  }
  for (long long i_15 = 0; i_15 < 42; ++i_15) {
    int64_t v_27 = (i_15 * 39);
    int64_t v_28 = (i_15 * 18);
    for (long long i_16 = 0; i_16 < 18; ++i_16) {
      int64_t v17 = (v_27 + i_16);
      fwd_rhs[v17] = (k_4[((v_28 + i_16) % 378)] ? fwd_x[(v17 + 21)] : 0.0);
    }
  }
}

static inline __attribute__((always_inline)) void lanes_41(long long i, long long n, const double* s1, double* s2, double* s3) {
  int64_t v0[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v0[k] = (((i + k) < 6 ? (i + k) : 6) * 3);
  int64_t v1[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v1[k] = (3 + v0[k]);
  int64_t v2[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v2[k] = (0 + v0[k]);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s1[(v1[k] + 0)];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s1[(v2[k] + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  lanes_4_8_8_8_vec v3 = (l - l_2);
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s1[(v1[k] + 1)];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s1[(v2[k] + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  lanes_4_8_8_8_vec v4 = (l_3 - l_4);
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s1[(v1[k] + 2)];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s1[(v2[k] + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  lanes_4_8_8_8_vec v5 = (l_5 - l_6);
  lanes_4_8_8_8_vec v6 = lanes_4_8_8_8_vec_sqrt((((v3 * v3) + (v4 * v4)) + (v5 * v5)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec v7 = (b / v6);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 0.5;
  lanes_4_8_8_8_vec v8 = (b_2 / v6);
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 2.0;
  lanes_4_8_8_8_vec v9 = (b_3 * ((v7 * (v8 * (b_4 * v3))) / v6));
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec v10 = (b_5 * ((v7 * (v8 * (b_6 * v4))) / v6));
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec v11 = (b_7 * ((v7 * (v8 * (b_8 * v5))) / v6));
  lanes_4_8_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_9[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_10[k] = 1.0;
  lanes_4_8_8_8_vec v12 = (b_9 * (b_10 - v7));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((10 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v9 * v4);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((11 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v9 * v5);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((12 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v10 * v3);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((14 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v10 * v5);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((15 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v11 * v3);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((16 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (v11 * v4);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((9 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((v9 * v3) + v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((13 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((v10 * v4) + v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((17 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((v11 * v5) + v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((1 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v9 * v4));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((2 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v9 * v5));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((3 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v10 * v3));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((5 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v10 * v5));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((6 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v11 * v3));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((7 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-(v11 * v4));
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((0 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((-(v9 * v3)) - v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((4 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((-(v10 * v4)) - v12);
  *(lanes_4_8_8_8_vec_mem*)(&s3[(((8 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = ((-(v11 * v5)) - v12);
  for (long long i_7 = 0; i_7 < 18; i_7 += 1) {
    int64_t v13 = (0 + i_7);
    lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)(&s3[((v13 * SCALY_WIDTH_4_8_8_8) + 0)]);
    lanes_4_8_8_8_vec r = l_7;
    for (long long k = 0; k < n; ++k) s2[(((((i + k) < 6 ? (i + k) : 6) * 18) + v13)) + 0] = r[k];
  }
}
static __attribute__((noinline)) void rhs_fwd_f247c795c0_support_raw(const double* x, const double* fwd_x, double* fwd_rhs) {
  double s0[1008];
  static const uint8_t k[504] = {1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
  double s1[882];
  double s2[126];
  double s3[144];
  static const int64_t k_2[126] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  static const double k_3[2] = {0, 1};
  static const uint8_t k_4[756] = {1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (long long i = 0; i < 42; ++i) {
    int64_t v = (i * 24);
    int64_t v_2 = (i * 39);
    for (long long i_2 = 0; i_2 < 21; ++i_2) {
      int64_t v14 = ((v + i_2) + 3);
      s0[v14] = (k[(v14 % 504)] ? fwd_x[(v_2 + i_2)] : 0.0);
    }
  }
  for (long long i_3 = 0; i_3 < 42; ++i_3) {
    int64_t v_3 = (i_3 * 24);
    for (long long i_4 = 0; i_4 < 3; ++i_4) {
      s0[(v_3 + i_4)] = 0.0;
    }
  }
  for (long long i_5 = 0; i_5 < 8; ++i_5) {
    int64_t v_4 = (i_5 * 3);
    for (long long i_6 = 0; i_6 < 3; ++i_6) {
      int64_t v15 = (v_4 + i_6);
      s1[v15] = ((i_6 == v15) ? 0.0 : x[((v15 + -3) > 0 ? (v15 + -3) : 0)]);
    }
  }
  for (long long it_start = 0; it_start <= 7 - SCALY_WIDTH_4_8_8_8; it_start += SCALY_WIDTH_4_8_8_8) {
    lanes_41(it_start, SCALY_WIDTH_4_8_8_8, s1, s2, s3);
  }
#if (7 % SCALY_WIDTH_4_8_8_8) != 0
  lanes_41(7 - 7 % SCALY_WIDTH_4_8_8_8, 7 % SCALY_WIDTH_4_8_8_8, s1, s2, s3);
#endif
  for (long long i_8 = 0; i_8 < 42; ++i_8) {
    int64_t v_5 = (i_8 * 21);
    int64_t v_8 = (i_8 * 24);
    for (long long i_9 = 0; i_9 < 7; ++i_9) {
      int64_t v_6 = (i_9 * 3);
      int64_t v_7 = (v_5 + v_6);
      int64_t v_9 = (v_8 + v_6);
      double v_10 = s0[v_9];
      int64_t v_11 = (i_9 * 18);
      int64_t v_12 = (v_9 + 1);
      double v_13 = s0[v_12];
      int64_t v_14 = (v_9 + 2);
      double v_15 = s0[v_14];
      int64_t v_16 = (v_9 + 3);
      double v_17 = s0[v_16];
      int64_t v_18 = (v_9 + 4);
      double v_19 = s0[v_18];
      int64_t v_20 = (v_9 + 5);
      double v_21 = s0[v_20];
      for (long long i_10 = 0; i_10 < 3; ++i_10) {
        int64_t v16 = (v_11 + i_10);
        s1[(v_7 + i_10)] = ((((((v_10 * s2[v16]) + (v_13 * s2[(v16 + 3)])) + (v_15 * s2[(v16 + 6)])) + (v_17 * s2[(v16 + 9)])) + (v_19 * s2[(v16 + 12)])) + (v_21 * s2[(v16 + 15)]));
      }
    }
  }
  for (long long i_11 = 0; i_11 < 42; ++i_11) {
    int64_t v_22 = (i_11 * 39);
    int64_t v_23 = (i_11 * 21);
    for (long long i_12 = 0; i_12 < 18; ++i_12) {
      int64_t v17 = (v_23 + i_12);
      fwd_rhs[((v_22 + i_12) + 21)] = ((s1[(v17 + 3)] - s1[v17]) / 0.029999999999999999);
    }
  }
  for (long long i_13 = 0; i_13 < 42; ++i_13) {
    int64_t v_24 = (i_13 * 39);
    int64_t v_25 = (i_13 * 3);
    for (long long i_14 = 0; i_14 < 3; ++i_14) {
      fwd_rhs[((v_24 + i_14) + 18)] = k_3[k_2[(v_25 + i_14)]];
    }
  }
  for (long long i_15 = 0; i_15 < 42; ++i_15) {
    int64_t v_26 = (i_15 * 39);
    int64_t v_27 = (i_15 * 18);
    for (long long i_16 = 0; i_16 < 18; ++i_16) {
      int64_t v18 = (v_26 + i_16);
      fwd_rhs[v18] = (k_4[(v_27 + i_16)] ? fwd_x[(v18 + 21)] : 0.0);
    }
  }
}

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const int64_t* k, const double* k_2, const double* s0, double* s2) {
  int64_t v_6[SCALY_WIDTH_8_8_8_8];
  for (long long k_3 = 0; k_3 < SCALY_WIDTH_8_8_8_8; ++k_3) v_6[k_3] = (((i + k_3) < 41 ? (i + k_3) : 41) * 3);
  for (long long i_5 = 0; i_5 < 3; i_5 += 1) {
    int64_t v0[SCALY_WIDTH_8_8_8_8];
    for (long long k_3 = 0; k_3 < SCALY_WIDTH_8_8_8_8; ++k_3) v0[k_3] = (v_6[k_3] + i_5);
    lanes_8_8_8_8_vec b;
    for (int k_3 = 0; k_3 < SCALY_WIDTH_8_8_8_8; ++k_3) b[k_3] = 2.0;
    double ls[SCALY_WIDTH_8_8_8_8];
    for (long long k_3 = 0; k_3 < SCALY_WIDTH_8_8_8_8; ++k_3) ls[k_3] = s0[i_5];
    lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
    double l_2s[SCALY_WIDTH_8_8_8_8];
    for (long long k_3 = 0; k_3 < SCALY_WIDTH_8_8_8_8; ++k_3) l_2s[k_3] = k_2[k[v0[k_3]]];
    lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
    lanes_8_8_8_8_vec r = (b * (l * l_2));
    for (long long k_3 = 0; k_3 < n; ++k_3) s2[(v0[k_3]) + 0] = r[k_3];
  }
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 21)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 60)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_4(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 99)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_5(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 138)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_6(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 177)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_7(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 216)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_8(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 255)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_9(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 294)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_10(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 333)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_11(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 372)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_12(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 411)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_13(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 450)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_14(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 489)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_15(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 528)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_16(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 567)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_17(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 606)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_18(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 645)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_19(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 684)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_20(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 723)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_21(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 762)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_22(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 801)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_23(long long i, long long n, double* s4, double v_4) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = v_4;
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_24(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 1581)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_25(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[((i + 1620)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_26(long long i, long long n, double* s0, const double* s4) {
  int64_t v2[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v2[k] = ((i + k) < 17 ? (i + k) : 17);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s4[v2[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s4[v2[k]];
  lanes_8_8_8_8_vec_st(&s0[(v2[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_27(long long i, long long n, const double* s1, double* s8, int64_t it) {
  int64_t v140[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v140[k] = ((i + k) < 38 ? (i + k) : 38);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[((0 + (42 * it)) + v140[0])]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[((0 + (42 * it)) + v140[k])];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.013333333333333334;
  lanes_8_8_8_8_vec_st(&s8[(v140[0]) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_28(long long i, long long n, double* s11, const double* s8) {
  int64_t v299[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v299[k] = ((i + k) < 17 ? (i + k) : 17);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s8[(v299[0] + 21)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s8[(v299[k] + 21)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.029999999999999999;
  lanes_8_8_8_8_vec_st(&s11[(v299[0]) + 0], (l / b), n);
}
static inline __attribute__((always_inline)) void lanes_29(long long i, long long n, const double* s11, double* s12) {
  int64_t v300[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v300[k] = ((i + k) < 17 ? (i + k) : 17);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s11[v300[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s11[v300[k]];
  lanes_8_8_8_8_vec_st(&s12[(v300[0]) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_30(long long i, long long n, const double* s10, const double* s14, double* s15, double* s16) {
  int64_t v4[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v4[k] = (((i + k) < 6 ? (i + k) : 6) * 3);
  int64_t v5[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v5[k] = (0 + v4[k]);
  int64_t v6[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v6[k] = (v5[k] + 0);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s14[v6[k]];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  lanes_4_8_8_8_vec v7 = l;
  int64_t v8[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v8[k] = (3 + v4[k]);
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s10[(v8[k] + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s10[v6[k]];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  lanes_4_8_8_8_vec v9 = (l_2 - l_3);
  int64_t v10[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v10[k] = (v5[k] + 1);
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s10[(v8[k] + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s10[v10[k]];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  lanes_4_8_8_8_vec v11 = (l_4 - l_5);
  int64_t v12[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v12[k] = (v5[k] + 2);
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s10[(v8[k] + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  double l_7s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_7s[k] = s10[v12[k]];
  lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)l_7s;
  lanes_4_8_8_8_vec v13 = (l_6 - l_7);
  lanes_4_8_8_8_vec v14 = lanes_4_8_8_8_vec_sqrt((((v9 * v9) + (v11 * v11)) + (v13 * v13)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec v15 = (b / v14);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.0;
  lanes_4_8_8_8_vec v16 = (b_2 * (b_3 - v15));
  double l_8s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_8s[k] = s14[v10[k]];
  lanes_4_8_8_8_vec l_8 = *(const lanes_4_8_8_8_vec_mem*)l_8s;
  lanes_4_8_8_8_vec v17 = l_8;
  double l_9s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_9s[k] = s14[v12[k]];
  lanes_4_8_8_8_vec l_9 = *(const lanes_4_8_8_8_vec_mem*)l_9s;
  lanes_4_8_8_8_vec v18 = l_9;
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 0.5;
  lanes_4_8_8_8_vec v19 = (((((((v7 * v9) + (v17 * v11)) + (v18 * v13)) * b_4) * v15) / v14) * (b_5 / v14));
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec v20 = ((v7 * v16) + (b_6 * (v19 * v9)));
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 2.0;
  lanes_4_8_8_8_vec v21 = ((v17 * v16) + (b_7 * (v19 * v11)));
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec v22 = ((v18 * v16) + (b_8 * (v19 * v13)));
  *(lanes_4_8_8_8_vec_mem*)(&s16[(((3 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v20;
  *(lanes_4_8_8_8_vec_mem*)(&s16[(((4 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v21;
  *(lanes_4_8_8_8_vec_mem*)(&s16[(((5 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v22;
  *(lanes_4_8_8_8_vec_mem*)(&s16[(((0 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v20);
  *(lanes_4_8_8_8_vec_mem*)(&s16[(((1 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v21);
  *(lanes_4_8_8_8_vec_mem*)(&s16[(((2 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v22);
  for (long long i_46 = 0; i_46 < 6; i_46 += 1) {
    int64_t v23 = (0 + i_46);
    lanes_4_8_8_8_vec l_10 = *(const lanes_4_8_8_8_vec_mem*)(&s16[((v23 * SCALY_WIDTH_4_8_8_8) + 0)]);
    lanes_4_8_8_8_vec r = l_10;
    for (long long k = 0; k < n; ++k) s15[(((((i + k) < 6 ? (i + k) : 6) * 6) + v23)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_31(long long i, long long n, double* s17, const double* s8) {
  int64_t v302[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v302[k] = ((i + k) < 17 ? (i + k) : 17);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s8[v302[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s8[v302[k]];
  lanes_8_8_8_8_vec_st(&s17[((v302[0] + 21)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_32(long long i, long long n, const double* s19, const double* s23, double* s24, double* s25) {
  int64_t v25[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v25[k] = (((i + k) < 6 ? (i + k) : 6) * 3);
  int64_t v26[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v26[k] = (0 + v25[k]);
  int64_t v27[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v27[k] = (v26[k] + 0);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s23[v27[k]];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  lanes_4_8_8_8_vec v28 = l;
  int64_t v29[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v29[k] = (3 + v25[k]);
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s19[(v29[k] + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s19[v27[k]];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  lanes_4_8_8_8_vec v30 = (l_2 - l_3);
  int64_t v31[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v31[k] = (v26[k] + 1);
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s19[(v29[k] + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s19[v31[k]];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  lanes_4_8_8_8_vec v32 = (l_4 - l_5);
  int64_t v33[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v33[k] = (v26[k] + 2);
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s19[(v29[k] + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  double l_7s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_7s[k] = s19[v33[k]];
  lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)l_7s;
  lanes_4_8_8_8_vec v34 = (l_6 - l_7);
  lanes_4_8_8_8_vec v35 = lanes_4_8_8_8_vec_sqrt((((v30 * v30) + (v32 * v32)) + (v34 * v34)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec v36 = (b / v35);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.0;
  lanes_4_8_8_8_vec v37 = (b_2 * (b_3 - v36));
  double l_8s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_8s[k] = s23[v31[k]];
  lanes_4_8_8_8_vec l_8 = *(const lanes_4_8_8_8_vec_mem*)l_8s;
  lanes_4_8_8_8_vec v38 = l_8;
  double l_9s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_9s[k] = s23[v33[k]];
  lanes_4_8_8_8_vec l_9 = *(const lanes_4_8_8_8_vec_mem*)l_9s;
  lanes_4_8_8_8_vec v39 = l_9;
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 0.5;
  lanes_4_8_8_8_vec v40 = (((((((v28 * v30) + (v38 * v32)) + (v39 * v34)) * b_4) * v36) / v35) * (b_5 / v35));
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec v41 = ((v28 * v37) + (b_6 * (v40 * v30)));
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 2.0;
  lanes_4_8_8_8_vec v42 = ((v38 * v37) + (b_7 * (v40 * v32)));
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec v43 = ((v39 * v37) + (b_8 * (v40 * v34)));
  *(lanes_4_8_8_8_vec_mem*)(&s25[(((3 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v41;
  *(lanes_4_8_8_8_vec_mem*)(&s25[(((4 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v42;
  *(lanes_4_8_8_8_vec_mem*)(&s25[(((5 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v43;
  *(lanes_4_8_8_8_vec_mem*)(&s25[(((0 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v41);
  *(lanes_4_8_8_8_vec_mem*)(&s25[(((1 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v42);
  *(lanes_4_8_8_8_vec_mem*)(&s25[(((2 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v43);
  for (long long i_57 = 0; i_57 < 6; i_57 += 1) {
    int64_t v44 = (0 + i_57);
    lanes_4_8_8_8_vec l_10 = *(const lanes_4_8_8_8_vec_mem*)(&s25[((v44 * SCALY_WIDTH_4_8_8_8) + 0)]);
    lanes_4_8_8_8_vec r = l_10;
    for (long long k = 0; k < n; ++k) s24[(((((i + k) < 6 ? (i + k) : 6) * 6) + v44)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_33(long long i, long long n, const double* s28, const double* s32, double* s33, double* s34) {
  int64_t v46[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v46[k] = (((i + k) < 6 ? (i + k) : 6) * 3);
  int64_t v47[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v47[k] = (0 + v46[k]);
  int64_t v48[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v48[k] = (v47[k] + 0);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s32[v48[k]];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  lanes_4_8_8_8_vec v49 = l;
  int64_t v50[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v50[k] = (3 + v46[k]);
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s28[(v50[k] + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s28[v48[k]];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  lanes_4_8_8_8_vec v51 = (l_2 - l_3);
  int64_t v52[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v52[k] = (v47[k] + 1);
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s28[(v50[k] + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s28[v52[k]];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  lanes_4_8_8_8_vec v53 = (l_4 - l_5);
  int64_t v54[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v54[k] = (v47[k] + 2);
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s28[(v50[k] + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  double l_7s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_7s[k] = s28[v54[k]];
  lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)l_7s;
  lanes_4_8_8_8_vec v55 = (l_6 - l_7);
  lanes_4_8_8_8_vec v56 = lanes_4_8_8_8_vec_sqrt((((v51 * v51) + (v53 * v53)) + (v55 * v55)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec v57 = (b / v56);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.0;
  lanes_4_8_8_8_vec v58 = (b_2 * (b_3 - v57));
  double l_8s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_8s[k] = s32[v52[k]];
  lanes_4_8_8_8_vec l_8 = *(const lanes_4_8_8_8_vec_mem*)l_8s;
  lanes_4_8_8_8_vec v59 = l_8;
  double l_9s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_9s[k] = s32[v54[k]];
  lanes_4_8_8_8_vec l_9 = *(const lanes_4_8_8_8_vec_mem*)l_9s;
  lanes_4_8_8_8_vec v60 = l_9;
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 0.5;
  lanes_4_8_8_8_vec v61 = (((((((v49 * v51) + (v59 * v53)) + (v60 * v55)) * b_4) * v57) / v56) * (b_5 / v56));
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec v62 = ((v49 * v58) + (b_6 * (v61 * v51)));
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 2.0;
  lanes_4_8_8_8_vec v63 = ((v59 * v58) + (b_7 * (v61 * v53)));
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec v64 = ((v60 * v58) + (b_8 * (v61 * v55)));
  *(lanes_4_8_8_8_vec_mem*)(&s34[(((3 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v62;
  *(lanes_4_8_8_8_vec_mem*)(&s34[(((4 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v63;
  *(lanes_4_8_8_8_vec_mem*)(&s34[(((5 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v64;
  *(lanes_4_8_8_8_vec_mem*)(&s34[(((0 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v62);
  *(lanes_4_8_8_8_vec_mem*)(&s34[(((1 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v63);
  *(lanes_4_8_8_8_vec_mem*)(&s34[(((2 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v64);
  for (long long i_68 = 0; i_68 < 6; i_68 += 1) {
    int64_t v65 = (0 + i_68);
    lanes_4_8_8_8_vec l_10 = *(const lanes_4_8_8_8_vec_mem*)(&s34[((v65 * SCALY_WIDTH_4_8_8_8) + 0)]);
    lanes_4_8_8_8_vec r = l_10;
    for (long long k = 0; k < n; ++k) s33[(((((i + k) < 6 ? (i + k) : 6) * 6) + v65)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_34(long long i, long long n, const double* s36, const double* s40, double* s41, double* s42) {
  int64_t v67[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v67[k] = (((i + k) < 6 ? (i + k) : 6) * 3);
  int64_t v68[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v68[k] = (0 + v67[k]);
  int64_t v69[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v69[k] = (v68[k] + 0);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s40[v69[k]];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  lanes_4_8_8_8_vec v70 = l;
  int64_t v71[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v71[k] = (3 + v67[k]);
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s36[(v71[k] + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s36[v69[k]];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  lanes_4_8_8_8_vec v72 = (l_2 - l_3);
  int64_t v73[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v73[k] = (v68[k] + 1);
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s36[(v71[k] + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s36[v73[k]];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  lanes_4_8_8_8_vec v74 = (l_4 - l_5);
  int64_t v75[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v75[k] = (v68[k] + 2);
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s36[(v71[k] + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  double l_7s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_7s[k] = s36[v75[k]];
  lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)l_7s;
  lanes_4_8_8_8_vec v76 = (l_6 - l_7);
  lanes_4_8_8_8_vec v77 = lanes_4_8_8_8_vec_sqrt((((v72 * v72) + (v74 * v74)) + (v76 * v76)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec v78 = (b / v77);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.0;
  lanes_4_8_8_8_vec v79 = (b_2 * (b_3 - v78));
  double l_8s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_8s[k] = s40[v73[k]];
  lanes_4_8_8_8_vec l_8 = *(const lanes_4_8_8_8_vec_mem*)l_8s;
  lanes_4_8_8_8_vec v80 = l_8;
  double l_9s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_9s[k] = s40[v75[k]];
  lanes_4_8_8_8_vec l_9 = *(const lanes_4_8_8_8_vec_mem*)l_9s;
  lanes_4_8_8_8_vec v81 = l_9;
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 0.5;
  lanes_4_8_8_8_vec v82 = (((((((v70 * v72) + (v80 * v74)) + (v81 * v76)) * b_4) * v78) / v77) * (b_5 / v77));
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec v83 = ((v70 * v79) + (b_6 * (v82 * v72)));
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 2.0;
  lanes_4_8_8_8_vec v84 = ((v80 * v79) + (b_7 * (v82 * v74)));
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec v85 = ((v81 * v79) + (b_8 * (v82 * v76)));
  *(lanes_4_8_8_8_vec_mem*)(&s42[(((3 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v83;
  *(lanes_4_8_8_8_vec_mem*)(&s42[(((4 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v84;
  *(lanes_4_8_8_8_vec_mem*)(&s42[(((5 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = v85;
  *(lanes_4_8_8_8_vec_mem*)(&s42[(((0 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v83);
  *(lanes_4_8_8_8_vec_mem*)(&s42[(((1 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v84);
  *(lanes_4_8_8_8_vec_mem*)(&s42[(((2 * SCALY_WIDTH_4_8_8_8) + 0)) + 0]) = (-v85);
  for (long long i_80 = 0; i_80 < 6; i_80 += 1) {
    int64_t v86 = (0 + i_80);
    lanes_4_8_8_8_vec l_10 = *(const lanes_4_8_8_8_vec_mem*)(&s42[((v86 * SCALY_WIDTH_4_8_8_8) + 0)]);
    lanes_4_8_8_8_vec r = l_10;
    for (long long k = 0; k < n; ++k) s41[(((((i + k) < 6 ? (i + k) : 6) * 6) + v86)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_35(long long i, long long n, const double* s0, double* s44, const double* z_x_N, int64_t it) {
  int64_t v471[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v471[k] = ((i + k) < 16 ? (i + k) : 16);
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 2.0;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[(v471[0] + 1)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[(v471[k] + 1)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&z_x_N[((0 + (42 * it)) + (v471[0] + 22))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = z_x_N[((0 + (42 * it)) + (v471[k] + 22))];
  lanes_8_8_8_8_vec_st(&s44[((v471[0] + 4)) + 0], (b * (l * l_2)), n);
}
static inline __attribute__((always_inline)) void lanes_36(long long i, long long n, double* s76, int64_t v_239) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s76[(((v_239 + i) + 21)) + 0], b, n);
}
static inline void SCALY_KERNEL_paper_M6_N25_stages_mapped_hess(const double* z_x_N, const double* initial_state, const double* lam_f, const double* lam_g, double* stages, double* terminal, double* SCALY_W_f64) {
  double s0[39];
  double* s1 = (SCALY_W_f64 + 65000);
  double* s5 = SCALY_W_f64;
  double* s7 = (SCALY_W_f64 + 45152);
  double s2[126];
  static const int64_t k[126] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  static const double k_2[2] = {0, 1};
  double* s3 = (SCALY_W_f64 + 46960);
  double s4[18];
  static const int64_t k_3[39] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
  static const int64_t k_4[19] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  static const int64_t k_5[126] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  double s6[3];
  double s8[39];
  double s9[39];
  double s10[24];
  double s11[18];
  double s12[18];
  double s13[3];
  double s14[21];
  static const uint8_t k_6[2] = {1, 0};
  double s15[42];
  double s16[48];
  double s17[39];
  double s18[39];
  double s19[24];
  double s20[18];
  double s21[18];
  double s22[3];
  double s23[21];
  double s24[42];
  double s25[48];
  double s26[39];
  double s27[39];
  double s28[24];
  double s29[18];
  double s30[18];
  double s31[3];
  double s32[21];
  double s33[42];
  double s34[48];
  double s35[39];
  double s36[24];
  double s37[18];
  double s38[18];
  double s39[3];
  double s40[21];
  double s41[42];
  double s42[48];
  double s43[39];
  double s44[21];
  static const double k_7[2] = {0, 1};
  double s45[39];
  double s46[39];
  double* s47 = (SCALY_W_f64 + 48600);
  double* s48 = (SCALY_W_f64 + 50240);
  static const int64_t k_8[1638] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  double* s49 = (SCALY_W_f64 + 51880);
  double* s50 = (SCALY_W_f64 + 53520);
  double* s51 = (SCALY_W_f64 + 55160);
  double* s52 = (SCALY_W_f64 + 56800);
  double* s53 = (SCALY_W_f64 + 58440);
  double* s54 = (SCALY_W_f64 + 66560);
  static const int64_t k_9[1008] = {1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  double s55[252];
  double s56[36];
  double s57[3];
  double s58[1];
  double s59[1];
  double s60[1];
  double s61[3];
  double s62[3];
  static const double k_10[2] = {0, 1};
  double s63[3];
  double s64[3];
  double s65[1];
  double s66[1];
  double s67[3];
  double s68[1];
  double s69[3];
  double s70[9];
  double s71[3];
  static const double k_11[2] = {-0.0, -1};
  double s72[3];
  double s73[3];
  double s74[3];
  double s75[9];
  double* s76 = (SCALY_W_f64 + 60080);
  double* s77 = (SCALY_W_f64 + 67568);
  double s78[252];
  double s79[36];
  double s80[3];
  double s81[1];
  double s82[1];
  double s83[1];
  double s84[3];
  double s85[3];
  static const double k_12[2] = {0, 1};
  double s86[3];
  double s87[3];
  double s88[1];
  double s89[1];
  double s90[3];
  double s91[1];
  double s92[3];
  double s93[9];
  double s94[3];
  static const double k_13[2] = {-0.0, -1};
  double s95[3];
  double s96[3];
  double s97[3];
  double s98[9];
  double* s99 = (SCALY_W_f64 + 61720);
  double s100[1008];
  double s101[378];
  double s102[54];
  double s103[3];
  double s104[1];
  double s105[1];
  double s106[1];
  double s107[1];
  double s108[3];
  static const double k_14[2] = {0, 1};
  double s109[9];
  double s110[3];
  double s111[3];
  double s112[3];
  double s113[3];
  double s114[1];
  double s115[1];
  double s116[3];
  double s117[1];
  double s118[3];
  double s119[9];
  double s120[3];
  static const double k_15[2] = {-0.0, -1};
  double s121[3];
  double s122[3];
  double s123[3];
  double s124[9];
  double s125[756];
  double s126[882];
  double* s127 = (SCALY_W_f64 + 63360);
  double s128[378];
  double s129[54];
  double s130[3];
  double s131[1];
  double s132[1];
  double s133[1];
  double s134[1];
  double s135[3];
  static const double k_16[2] = {0, 1};
  double s136[9];
  double s137[3];
  double s138[3];
  double s139[3];
  double s140[3];
  double s141[1];
  double s142[1];
  double s143[3];
  double s144[1];
  double s145[3];
  double s146[9];
  double s147[3];
  static const double k_17[2] = {-0.0, -1};
  double s148[3];
  double s149[3];
  double s150[3];
  double s151[9];
  double s152[756];
  double s153[882];
  static const uint8_t k_18[42] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  static const int64_t k_19[42] = {54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 327, 333, 339, 345, 351, 357, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54};
  static const int64_t k_20[42] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  static const uint8_t k_21[252] = {1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  static const int64_t k_22[252] = {54, 54, 54, 54, 54, 54, 60, 54, 54, 54, 54, 54, 66, 54, 54, 54, 54, 54, 72, 108, 54, 54, 54, 54, 78, 114, 54, 54, 54, 54, 84, 120, 54, 54, 54, 54, 54, 126, 162, 54, 54, 54, 54, 132, 168, 54, 54, 54, 54, 138, 174, 54, 54, 54, 54, 54, 180, 216, 54, 54, 54, 54, 186, 222, 54, 54, 54, 54, 192, 228, 54, 54, 54, 54, 54, 234, 270, 54, 54, 54, 54, 240, 276, 54, 54, 54, 54, 246, 282, 54, 54, 54, 54, 54, 288, 324, 54, 54, 54, 54, 294, 330, 54, 54, 54, 54, 300, 336, 54, 54, 54, 54, 54, 342, 54, 54, 54, 54, 54, 348, 54, 54, 54, 54, 54, 354, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54};
  static const int64_t k_23[252] = {1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  static const uint8_t k_24[252] = {1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  static const int64_t k_25[252] = {21, 57, 54, 54, 54, 54, 27, 63, 54, 54, 54, 54, 33, 69, 54, 54, 54, 54, 54, 75, 111, 54, 54, 54, 54, 81, 117, 54, 54, 54, 54, 87, 123, 54, 54, 54, 54, 54, 129, 165, 54, 54, 54, 54, 135, 171, 54, 54, 54, 54, 141, 177, 54, 54, 54, 54, 54, 183, 219, 54, 54, 54, 54, 189, 225, 54, 54, 54, 54, 195, 231, 54, 54, 54, 54, 54, 237, 273, 54, 54, 54, 54, 243, 279, 54, 54, 54, 54, 249, 285, 54, 54, 54, 54, 54, 291, 54, 54, 54, 54, 54, 297, 54, 54, 54, 54, 54, 303, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54};
  static const int64_t k_26[252] = {1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  s0[0] = lam_f[0];
  for (long long i = 0; i < 25; ++i) {
    int64_t v = (i * 42);
    int64_t v_2 = (i * 39);
    int64_t v_3 = (i * 3);
    for (long long i_2 = 0; i_2 < 42; ++i_2) {
      s1[(v + i_2)] = lam_g[((int64_t)((i_2 < 39) ? ((v_2 + (i_2 < 38 ? i_2 : 38)) + 39) : ((v_3 + ((i_2 + -39) > 0 ? (i_2 + -39) : 0)) + 1014)))];
    }
  }
  double v_4 = s0[(0 + 0)];
  double v_5 = (v_4 * 0.01);
  for (long long i_3 = 0; i_3 < 3; ++i_3) {
    s0[i_3] = v_5;
  }
  for (long long i_4_start = 0; i_4_start <= 42 - SCALY_WIDTH_8_8_8_8; i_4_start += SCALY_WIDTH_8_8_8_8) {
    lanes_1(i_4_start, SCALY_WIDTH_8_8_8_8, k, k_2, s0, s2);
  }
#if (42 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_1(42 - 42 % SCALY_WIDTH_8_8_8_8, 42 % SCALY_WIDTH_8_8_8_8, k, k_2, s0, s2);
#endif
  for (long long i_6 = 0; i_6 < 42; ++i_6) {
    int64_t v_7 = (i_6 * 39);
    for (long long i_7 = 0; i_7 < 18; ++i_7) {
      s3[(v_7 + i_7)] = 0.0;
    }
  }
  for (long long i_8_start = 0; i_8_start <= 18 - SCALY_WIDTH_8_8_8_8; i_8_start += SCALY_WIDTH_8_8_8_8) {
    lanes_2(i_8_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_2(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_9_start = 0; i_9_start <= 18 - SCALY_WIDTH_8_8_8_8; i_9_start += SCALY_WIDTH_8_8_8_8) {
    lanes_3(i_9_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_3(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_10_start = 0; i_10_start <= 18 - SCALY_WIDTH_8_8_8_8; i_10_start += SCALY_WIDTH_8_8_8_8) {
    lanes_4(i_10_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_4(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_11_start = 0; i_11_start <= 18 - SCALY_WIDTH_8_8_8_8; i_11_start += SCALY_WIDTH_8_8_8_8) {
    lanes_5(i_11_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_5(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_12_start = 0; i_12_start <= 18 - SCALY_WIDTH_8_8_8_8; i_12_start += SCALY_WIDTH_8_8_8_8) {
    lanes_6(i_12_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_6(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_13_start = 0; i_13_start <= 18 - SCALY_WIDTH_8_8_8_8; i_13_start += SCALY_WIDTH_8_8_8_8) {
    lanes_7(i_13_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_7(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_14_start = 0; i_14_start <= 18 - SCALY_WIDTH_8_8_8_8; i_14_start += SCALY_WIDTH_8_8_8_8) {
    lanes_8(i_14_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_8(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_15_start = 0; i_15_start <= 18 - SCALY_WIDTH_8_8_8_8; i_15_start += SCALY_WIDTH_8_8_8_8) {
    lanes_9(i_15_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_9(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_16_start = 0; i_16_start <= 18 - SCALY_WIDTH_8_8_8_8; i_16_start += SCALY_WIDTH_8_8_8_8) {
    lanes_10(i_16_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_10(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_17_start = 0; i_17_start <= 18 - SCALY_WIDTH_8_8_8_8; i_17_start += SCALY_WIDTH_8_8_8_8) {
    lanes_11(i_17_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_11(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_18_start = 0; i_18_start <= 18 - SCALY_WIDTH_8_8_8_8; i_18_start += SCALY_WIDTH_8_8_8_8) {
    lanes_12(i_18_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_12(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_19_start = 0; i_19_start <= 18 - SCALY_WIDTH_8_8_8_8; i_19_start += SCALY_WIDTH_8_8_8_8) {
    lanes_13(i_19_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_13(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_20_start = 0; i_20_start <= 18 - SCALY_WIDTH_8_8_8_8; i_20_start += SCALY_WIDTH_8_8_8_8) {
    lanes_14(i_20_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_14(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_21_start = 0; i_21_start <= 18 - SCALY_WIDTH_8_8_8_8; i_21_start += SCALY_WIDTH_8_8_8_8) {
    lanes_15(i_21_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_15(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_22_start = 0; i_22_start <= 18 - SCALY_WIDTH_8_8_8_8; i_22_start += SCALY_WIDTH_8_8_8_8) {
    lanes_16(i_22_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_16(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_23_start = 0; i_23_start <= 18 - SCALY_WIDTH_8_8_8_8; i_23_start += SCALY_WIDTH_8_8_8_8) {
    lanes_17(i_23_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_17(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_24_start = 0; i_24_start <= 18 - SCALY_WIDTH_8_8_8_8; i_24_start += SCALY_WIDTH_8_8_8_8) {
    lanes_18(i_24_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_18(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_25_start = 0; i_25_start <= 18 - SCALY_WIDTH_8_8_8_8; i_25_start += SCALY_WIDTH_8_8_8_8) {
    lanes_19(i_25_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_19(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_26_start = 0; i_26_start <= 18 - SCALY_WIDTH_8_8_8_8; i_26_start += SCALY_WIDTH_8_8_8_8) {
    lanes_20(i_26_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_20(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_27_start = 0; i_27_start <= 18 - SCALY_WIDTH_8_8_8_8; i_27_start += SCALY_WIDTH_8_8_8_8) {
    lanes_21(i_27_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_21(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_28_start = 0; i_28_start <= 18 - SCALY_WIDTH_8_8_8_8; i_28_start += SCALY_WIDTH_8_8_8_8) {
    lanes_22(i_28_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_22(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_29_start = 0; i_29_start <= 18 - SCALY_WIDTH_8_8_8_8; i_29_start += SCALY_WIDTH_8_8_8_8) {
    lanes_23(i_29_start, SCALY_WIDTH_8_8_8_8, s4, v_4);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_23(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s4, v_4);
#endif
  for (long long i_30 = 0; i_30 < 342; ++i_30) {
    int64_t v1 = (i_30 % 18);
    s3[((((i_30 / 18) * 39) + v1) + 840)] = (2.0 * (s4[k_3[(v1 + 21)]] * k_2[k_4[(i_30 % 19)]]));
  }
  for (long long i_31_start = 0; i_31_start <= 18 - SCALY_WIDTH_8_8_8_8; i_31_start += SCALY_WIDTH_8_8_8_8) {
    lanes_24(i_31_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_24(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_32_start = 0; i_32_start <= 18 - SCALY_WIDTH_8_8_8_8; i_32_start += SCALY_WIDTH_8_8_8_8) {
    lanes_25(i_32_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_25(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  double v_8 = (v_4 * 25.0);
  for (long long i_33 = 0; i_33 < 3; ++i_33) {
    s5[i_33] = v_8;
  }
  for (long long i_34 = 0; i_34 < 42; ++i_34) {
    int64_t v_9 = (i_34 * 39);
    int64_t v_10 = (i_34 * 3);
    for (long long i_35 = 0; i_35 < 3; ++i_35) {
      s3[((v_9 + i_35) + 18)] = (2.0 * (s5[i_35] * k_2[k_5[(v_10 + i_35)]]));
    }
  }
  for (long long i_36 = 0; i_36 < 3; ++i_36) {
    s6[i_36] = s0[i_36];
  }
  for (long long i_37_start = 0; i_37_start <= 18 - SCALY_WIDTH_8_8_8_8; i_37_start += SCALY_WIDTH_8_8_8_8) {
    lanes_26(i_37_start, SCALY_WIDTH_8_8_8_8, s0, s4);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_26(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s0, s4);
#endif
  for (long long i_38 = 0; i_38 < 3; ++i_38) {
    s4[i_38] = s5[i_38];
  }
  for (long long it = 0; it < 25; ++it) {
    for (long long i_39_start = 0; i_39_start <= 39 - SCALY_WIDTH_8_8_8_8; i_39_start += SCALY_WIDTH_8_8_8_8) {
      lanes_27(i_39_start, SCALY_WIDTH_8_8_8_8, s1, s8, it);
    }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_27(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s1, s8, it);
#endif
    int64_t v141 = (0 + (42 * it));
    double v142 = z_x_N[(v141 + 21)];
    double v143 = z_x_N[(v141 + 3)];
    double v144 = z_x_N[(v141 + 24)];
    double v145 = (v143 + (0.040000000000000001 * v144));
    double v146 = z_x_N[(v141 + 0)];
    double v147 = (v146 + (0.040000000000000001 * v142));
    double v148 = (v145 - v147);
    double v149 = z_x_N[(v141 + 4)];
    double v150 = z_x_N[(v141 + 25)];
    double v151 = (v149 + (0.040000000000000001 * v150));
    double v152 = z_x_N[(v141 + 1)];
    double v153 = z_x_N[(v141 + 22)];
    double v154 = (v152 + (0.040000000000000001 * v153));
    double v155 = (v151 - v154);
    double v156 = z_x_N[(v141 + 5)];
    double v157 = z_x_N[(v141 + 26)];
    double v158 = (v156 + (0.040000000000000001 * v157));
    double v159 = z_x_N[(v141 + 2)];
    double v160 = z_x_N[(v141 + 23)];
    double v161 = (v159 + (0.040000000000000001 * v160));
    double v162 = (v158 - v161);
    double v163 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v148 * v148) + (v155 * v155)) + (v162 * v162))))));
    double v164 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v147 * v147) + (v154 * v154)) + (v161 * v161))))));
    double v165 = z_x_N[(v141 + 6)];
    double v166 = z_x_N[(v141 + 27)];
    double v167 = (v165 + (0.040000000000000001 * v166));
    double v168 = (v167 - v145);
    double v169 = z_x_N[(v141 + 7)];
    double v170 = z_x_N[(v141 + 28)];
    double v171 = (v169 + (0.040000000000000001 * v170));
    double v172 = (v171 - v151);
    double v173 = z_x_N[(v141 + 8)];
    double v174 = z_x_N[(v141 + 29)];
    double v175 = (v173 + (0.040000000000000001 * v174));
    double v176 = (v175 - v158);
    double v177 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v168 * v168) + (v172 * v172)) + (v176 * v176))))));
    double v178 = z_x_N[(v141 + 9)];
    double v179 = z_x_N[(v141 + 30)];
    double v180 = (v178 + (0.040000000000000001 * v179));
    double v181 = (v180 - v167);
    double v182 = z_x_N[(v141 + 10)];
    double v183 = z_x_N[(v141 + 31)];
    double v184 = (v182 + (0.040000000000000001 * v183));
    double v185 = (v184 - v171);
    double v186 = z_x_N[(v141 + 11)];
    double v187 = z_x_N[(v141 + 32)];
    double v188 = (v186 + (0.040000000000000001 * v187));
    double v189 = (v188 - v175);
    double v190 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v181 * v181) + (v185 * v185)) + (v189 * v189))))));
    double v191 = z_x_N[(v141 + 12)];
    double v192 = z_x_N[(v141 + 33)];
    double v193 = (v191 + (0.040000000000000001 * v192));
    double v194 = (v193 - v180);
    double v195 = z_x_N[(v141 + 13)];
    double v196 = z_x_N[(v141 + 34)];
    double v197 = (v195 + (0.040000000000000001 * v196));
    double v198 = (v197 - v184);
    double v199 = z_x_N[(v141 + 14)];
    double v200 = z_x_N[(v141 + 35)];
    double v201 = (v199 + (0.040000000000000001 * v200));
    double v202 = (v201 - v188);
    double v203 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v194 * v194) + (v198 * v198)) + (v202 * v202))))));
    double v204 = z_x_N[(v141 + 15)];
    double v205 = z_x_N[(v141 + 36)];
    double v206 = (v204 + (0.040000000000000001 * v205));
    double v207 = (v206 - v193);
    double v208 = z_x_N[(v141 + 16)];
    double v209 = z_x_N[(v141 + 37)];
    double v210 = (v208 + (0.040000000000000001 * v209));
    double v211 = (v210 - v197);
    double v212 = z_x_N[(v141 + 17)];
    double v213 = z_x_N[(v141 + 38)];
    double v214 = (v212 + (0.040000000000000001 * v213));
    double v215 = (v214 - v201);
    double v216 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v207 * v207) + (v211 * v211)) + (v215 * v215))))));
    double v217 = z_x_N[(v141 + 18)];
    double v218 = z_x_N[(v141 + 39)];
    double v219 = (v217 + (0.040000000000000001 * v218));
    double v220 = (v219 - v206);
    double v221 = z_x_N[(v141 + 19)];
    double v222 = z_x_N[(v141 + 40)];
    double v223 = (v221 + (0.040000000000000001 * v222));
    double v224 = (v223 - v210);
    double v225 = z_x_N[(v141 + 20)];
    double v226 = z_x_N[(v141 + 41)];
    double v227 = (v225 + (0.040000000000000001 * v226));
    double v228 = (v227 - v214);
    double v229 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v220 * v220) + (v224 * v224)) + (v228 * v228))))));
    double v230 = (v165 - v143);
    double v231 = (v169 - v149);
    double v232 = (v173 - v156);
    double v233 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v230 * v230) + (v231 * v231)) + (v232 * v232))))));
    double v234 = (v143 - v146);
    double v235 = (v149 - v152);
    double v236 = (v156 - v159);
    double v237 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v234 * v234) + (v235 * v235)) + (v236 * v236))))));
    double v238 = (v143 + (0.040000000000000001 * (v144 + (0.040000000000000001 * (((v233 * v230) - (v237 * v234)) / 0.029999999999999999)))));
    double v239 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v146 * v146) + (v152 * v152)) + (v159 * v159))))));
    double v240 = (v146 + (0.040000000000000001 * (v142 + (0.040000000000000001 * (((v237 * v234) - (v239 * v146)) / 0.029999999999999999)))));
    double v241 = (v238 - v240);
    double v242 = (v149 + (0.040000000000000001 * (v150 + (0.040000000000000001 * ((((v233 * v231) - (v237 * v235)) / 0.029999999999999999) + -9.8100000000000005)))));
    double v243 = (v152 + (0.040000000000000001 * (v153 + (0.040000000000000001 * ((((v237 * v235) - (v239 * v152)) / 0.029999999999999999) + -9.8100000000000005)))));
    double v244 = (v242 - v243);
    double v245 = (v156 + (0.040000000000000001 * (v157 + (0.040000000000000001 * (((v233 * v232) - (v237 * v236)) / 0.029999999999999999)))));
    double v246 = (v159 + (0.040000000000000001 * (v160 + (0.040000000000000001 * (((v237 * v236) - (v239 * v159)) / 0.029999999999999999)))));
    double v247 = (v245 - v246);
    double v248 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v241 * v241) + (v244 * v244)) + (v247 * v247))))));
    double v249 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v240 * v240) + (v243 * v243)) + (v246 * v246))))));
    double v250 = (v178 - v165);
    double v251 = (v182 - v169);
    double v252 = (v186 - v173);
    double v253 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v250 * v250) + (v251 * v251)) + (v252 * v252))))));
    double v254 = (v165 + (0.040000000000000001 * (v166 + (0.040000000000000001 * (((v253 * v250) - (v233 * v230)) / 0.029999999999999999)))));
    double v255 = (v254 - v238);
    double v256 = (v169 + (0.040000000000000001 * (v170 + (0.040000000000000001 * ((((v253 * v251) - (v233 * v231)) / 0.029999999999999999) + -9.8100000000000005)))));
    double v257 = (v256 - v242);
    double v258 = (v173 + (0.040000000000000001 * (v174 + (0.040000000000000001 * (((v253 * v252) - (v233 * v232)) / 0.029999999999999999)))));
    double v259 = (v258 - v245);
    double v260 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v255 * v255) + (v257 * v257)) + (v259 * v259))))));
    double v261 = (v191 - v178);
    double v262 = (v195 - v182);
    double v263 = (v199 - v186);
    double v264 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v261 * v261) + (v262 * v262)) + (v263 * v263))))));
    double v265 = (v178 + (0.040000000000000001 * (v179 + (0.040000000000000001 * (((v264 * v261) - (v253 * v250)) / 0.029999999999999999)))));
    double v266 = (v265 - v254);
    double v267 = (v182 + (0.040000000000000001 * (v183 + (0.040000000000000001 * ((((v264 * v262) - (v253 * v251)) / 0.029999999999999999) + -9.8100000000000005)))));
    double v268 = (v267 - v256);
    double v269 = (v186 + (0.040000000000000001 * (v187 + (0.040000000000000001 * (((v264 * v263) - (v253 * v252)) / 0.029999999999999999)))));
    double v270 = (v269 - v258);
    double v271 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v266 * v266) + (v268 * v268)) + (v270 * v270))))));
    double v272 = (v204 - v191);
    double v273 = (v208 - v195);
    double v274 = (v212 - v199);
    double v275 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v272 * v272) + (v273 * v273)) + (v274 * v274))))));
    double v276 = (v191 + (0.040000000000000001 * (v192 + (0.040000000000000001 * (((v275 * v272) - (v264 * v261)) / 0.029999999999999999)))));
    double v277 = (v276 - v265);
    double v278 = (v195 + (0.040000000000000001 * (v196 + (0.040000000000000001 * ((((v275 * v273) - (v264 * v262)) / 0.029999999999999999) + -9.8100000000000005)))));
    double v279 = (v278 - v267);
    double v280 = (v199 + (0.040000000000000001 * (v200 + (0.040000000000000001 * (((v275 * v274) - (v264 * v263)) / 0.029999999999999999)))));
    double v281 = (v280 - v269);
    double v282 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v277 * v277) + (v279 * v279)) + (v281 * v281))))));
    double v283 = (v217 - v204);
    double v284 = (v221 - v208);
    double v285 = (v225 - v212);
    double v286 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v283 * v283) + (v284 * v284)) + (v285 * v285))))));
    double v287 = (v204 + (0.040000000000000001 * (v205 + (0.040000000000000001 * (((v286 * v283) - (v275 * v272)) / 0.029999999999999999)))));
    double v288 = (v287 - v276);
    double v289 = (v208 + (0.040000000000000001 * (v209 + (0.040000000000000001 * ((((v286 * v284) - (v275 * v273)) / 0.029999999999999999) + -9.8100000000000005)))));
    double v290 = (v289 - v278);
    double v291 = (v212 + (0.040000000000000001 * (v213 + (0.040000000000000001 * (((v286 * v285) - (v275 * v274)) / 0.029999999999999999)))));
    double v292 = (v291 - v280);
    double v293 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v288 * v288) + (v290 * v290)) + (v292 * v292))))));
    double v294 = (v219 - v287);
    double v295 = (v223 - v289);
    double v296 = (v227 - v291);
    double v297 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v294 * v294) + (v295 * v295)) + (v296 * v296))))));
    *(double2*)(s9) = (double2){(v142 + (0.040000000000000001 * (((v163 * v148) - (v164 * v147)) / 0.029999999999999999))), (v153 + (0.040000000000000001 * ((((v163 * v155) - (v164 * v154)) / 0.029999999999999999) + -9.8100000000000005)))};
    *(double2*)(s9 + 2) = (double2){(v160 + (0.040000000000000001 * (((v163 * v162) - (v164 * v161)) / 0.029999999999999999))), (v144 + (0.040000000000000001 * (((v177 * v168) - (v163 * v148)) / 0.029999999999999999)))};
    *(double2*)(s9 + 4) = (double2){(v150 + (0.040000000000000001 * ((((v177 * v172) - (v163 * v155)) / 0.029999999999999999) + -9.8100000000000005))), (v157 + (0.040000000000000001 * (((v177 * v176) - (v163 * v162)) / 0.029999999999999999)))};
    *(double2*)(s9 + 6) = (double2){(v166 + (0.040000000000000001 * (((v190 * v181) - (v177 * v168)) / 0.029999999999999999))), (v170 + (0.040000000000000001 * ((((v190 * v185) - (v177 * v172)) / 0.029999999999999999) + -9.8100000000000005)))};
    *(double2*)(s9 + 8) = (double2){(v174 + (0.040000000000000001 * (((v190 * v189) - (v177 * v176)) / 0.029999999999999999))), (v179 + (0.040000000000000001 * (((v203 * v194) - (v190 * v181)) / 0.029999999999999999)))};
    *(double2*)(s9 + 10) = (double2){(v183 + (0.040000000000000001 * ((((v203 * v198) - (v190 * v185)) / 0.029999999999999999) + -9.8100000000000005))), (v187 + (0.040000000000000001 * (((v203 * v202) - (v190 * v189)) / 0.029999999999999999)))};
    *(double2*)(s9 + 12) = (double2){(v192 + (0.040000000000000001 * (((v216 * v207) - (v203 * v194)) / 0.029999999999999999))), (v196 + (0.040000000000000001 * ((((v216 * v211) - (v203 * v198)) / 0.029999999999999999) + -9.8100000000000005)))};
    *(double2*)(s9 + 14) = (double2){(v200 + (0.040000000000000001 * (((v216 * v215) - (v203 * v202)) / 0.029999999999999999))), (v205 + (0.040000000000000001 * (((v229 * v220) - (v216 * v207)) / 0.029999999999999999)))};
    *(double2*)(s9 + 16) = (double2){(v209 + (0.040000000000000001 * ((((v229 * v224) - (v216 * v211)) / 0.029999999999999999) + -9.8100000000000005))), (v213 + (0.040000000000000001 * (((v229 * v228) - (v216 * v215)) / 0.029999999999999999)))};
    *(double2*)(s9 + 18) = (double2){v218, v222};
    *(double2*)(s9 + 20) = (double2){v226, (((v248 * v241) - (v249 * v240)) / 0.029999999999999999)};
    *(double2*)(s9 + 22) = (double2){((((v248 * v244) - (v249 * v243)) / 0.029999999999999999) + -9.8100000000000005), (((v248 * v247) - (v249 * v246)) / 0.029999999999999999)};
    *(double2*)(s9 + 24) = (double2){(((v260 * v255) - (v248 * v241)) / 0.029999999999999999), ((((v260 * v257) - (v248 * v244)) / 0.029999999999999999) + -9.8100000000000005)};
    *(double2*)(s9 + 26) = (double2){(((v260 * v259) - (v248 * v247)) / 0.029999999999999999), (((v271 * v266) - (v260 * v255)) / 0.029999999999999999)};
    *(double2*)(s9 + 28) = (double2){((((v271 * v268) - (v260 * v257)) / 0.029999999999999999) + -9.8100000000000005), (((v271 * v270) - (v260 * v259)) / 0.029999999999999999)};
    *(double2*)(s9 + 30) = (double2){(((v282 * v277) - (v271 * v266)) / 0.029999999999999999), ((((v282 * v279) - (v271 * v268)) / 0.029999999999999999) + -9.8100000000000005)};
    *(double2*)(s9 + 32) = (double2){(((v282 * v281) - (v271 * v270)) / 0.029999999999999999), (((v293 * v288) - (v282 * v277)) / 0.029999999999999999)};
    *(double2*)(s9 + 34) = (double2){((((v293 * v290) - (v282 * v279)) / 0.029999999999999999) + -9.8100000000000005), (((v293 * v292) - (v282 * v281)) / 0.029999999999999999)};
    *(double2*)(s9 + 36) = (double2){(((v297 * v294) - (v293 * v288)) / 0.029999999999999999), ((((v297 * v295) - (v293 * v290)) / 0.029999999999999999) + -9.8100000000000005)};
    s9[38] = (((v297 * v296) - (v293 * v292)) / 0.029999999999999999);
    for (long long i_40 = 0; i_40 < 24; ++i_40) {
      int64_t v298 = ((i_40 + -3) > 0 ? (i_40 + -3) : 0);
      s10[i_40] = ((i_40 < 3) ? 0.0 : (z_x_N[((0 + (42 * it)) + v298)] + (0.080000000000000002 * s9[v298])));
    }
    for (long long i_41_start = 0; i_41_start <= 18 - SCALY_WIDTH_8_8_8_8; i_41_start += SCALY_WIDTH_8_8_8_8) {
      lanes_28(i_41_start, SCALY_WIDTH_8_8_8_8, s11, s8);
    }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_28(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s11, s8);
#endif
    for (long long i_42_start = 0; i_42_start <= 18 - SCALY_WIDTH_8_8_8_8; i_42_start += SCALY_WIDTH_8_8_8_8) {
      lanes_29(i_42_start, SCALY_WIDTH_8_8_8_8, s11, s12);
    }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_29(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s11, s12);
#endif
    for (long long i_43 = 0; i_43 < 3; ++i_43) {
      double acc = 0.0;
      double v_11 = s12[i_43];
      for (long long r = 0; r < 1; ++r) {
        acc = (acc + v_11);
      }
      s13[i_43] = acc;
    }
    double acc_3 = 0.0;
    double v_15 = s11[15];
    for (long long r_3 = 0; r_3 < 1; ++r_3) {
      acc_3 = (acc_3 + v_15);
    }
    double acc_5 = 0.0;
    double v_16 = s11[0];
    for (long long r_5 = 0; r_5 < 2; ++r_5) {
      acc_5 = (acc_5 + (k_6[r_5] ? s12[((r_5 * 14) + 3)] : v_16));
    }
    for (long long i_44 = 0; i_44 < 7; ++i_44) {
      int64_t v_12 = (i_44 * 3);
      for (long long i_45 = 0; i_45 < 3; ++i_45) {
        double acc_2 = 0.0;
        int64_t v_13 = ((((v_12 + i_45) + -19) > 0 ? ((v_12 + i_45) + -19) : 0) + 16);
        double v_14 = s11[v_13];
        for (long long r_2 = 0; r_2 < 1; ++r_2) {
          acc_2 = (acc_2 + v_14);
        }
        double acc_4 = 0.0;
        for (long long r_4 = 0; r_4 < 2; ++r_4) {
          int64_t v3 = ((((v_12 + i_45) + -4) > 0 ? ((v_12 + i_45) + -4) : 0) % 14);
          acc_4 = (acc_4 + (k_6[r_4] ? s12[(((r_4 * 13) + (v3 * ((r_4 * -1) + 1))) + 4)] : s11[(r_4 + (v3 * r_4))]));
        }
        int64_t v301 = (v_12 + i_45);
        s14[v301] = ((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v301)) + ((uint64_t)(-19)))) > 0 ? ((int64_t)(((uint64_t)(v301)) + ((uint64_t)(-19)))) : 0))) + ((uint64_t)(19)))) == v301) ? acc_2 : ((18 == v301) ? acc_3 : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v301)) + ((uint64_t)(-4)))) > 0 ? ((int64_t)(((uint64_t)(v301)) + ((uint64_t)(-4)))) : 0) % 14))) + ((uint64_t)(4)))) == v301) ? acc_4 : ((3 == v301) ? acc_5 : s13[i_45]))));
      }
    }
    for (long long it_2_start = 0; it_2_start <= 7 - SCALY_WIDTH_4_8_8_8; it_2_start += SCALY_WIDTH_4_8_8_8) {
      lanes_30(it_2_start, SCALY_WIDTH_4_8_8_8, s10, s14, s15, s16);
    }
#if (7 % SCALY_WIDTH_4_8_8_8) != 0
    lanes_30(7 - 7 % SCALY_WIDTH_4_8_8_8, 7 % SCALY_WIDTH_4_8_8_8, s10, s14, s15, s16);
#endif
    for (long long i_47 = 0; i_47 < 6; ++i_47) {
      int64_t v_17 = (i_47 * 3);
      int64_t v_18 = (i_47 * 6);
      for (long long i_48 = 0; i_48 < 3; ++i_48) {
        double acc_6 = 0.0;
        for (long long r_6 = 0; r_6 < 2; ++r_6) {
          acc_6 = (acc_6 + s15[((((r_6 * -3) + v_18) + i_48) + 6)]);
        }
        s17[(v_17 + i_48)] = acc_6;
      }
    }
    double acc_7 = 0.0;
    double v_19 = s15[39];
    for (long long r_7 = 0; r_7 < 1; ++r_7) {
      acc_7 = (acc_7 + v_19);
    }
    s17[18] = acc_7;
    for (long long i_49 = 0; i_49 < 2; ++i_49) {
      double acc_8 = 0.0;
      int64_t v_20 = (i_49 + 40);
      double v_21 = s15[v_20];
      for (long long r_8 = 0; r_8 < 1; ++r_8) {
        acc_8 = (acc_8 + v_21);
      }
      s17[(i_49 + 19)] = acc_8;
    }
    for (long long i_50_start = 0; i_50_start <= 18 - SCALY_WIDTH_8_8_8_8; i_50_start += SCALY_WIDTH_8_8_8_8) {
      lanes_31(i_50_start, SCALY_WIDTH_8_8_8_8, s17, s8);
    }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_31(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s17, s8);
#endif
    int64_t v303 = (0 + (42 * it));
    double v304 = z_x_N[(v303 + 21)];
    double v305 = z_x_N[(v303 + 3)];
    double v306 = z_x_N[(v303 + 0)];
    double v307 = (v305 - v306);
    double v308 = z_x_N[(v303 + 4)];
    double v309 = z_x_N[(v303 + 1)];
    double v310 = (v308 - v309);
    double v311 = z_x_N[(v303 + 5)];
    double v312 = z_x_N[(v303 + 2)];
    double v313 = (v311 - v312);
    double v314 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v307 * v307) + (v310 * v310)) + (v313 * v313))))));
    double v315 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v306 * v306) + (v309 * v309)) + (v312 * v312))))));
    double v316 = z_x_N[(v303 + 22)];
    double v317 = z_x_N[(v303 + 23)];
    double v318 = z_x_N[(v303 + 24)];
    double v319 = z_x_N[(v303 + 6)];
    double v320 = (v319 - v305);
    double v321 = z_x_N[(v303 + 7)];
    double v322 = (v321 - v308);
    double v323 = z_x_N[(v303 + 8)];
    double v324 = (v323 - v311);
    double v325 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v320 * v320) + (v322 * v322)) + (v324 * v324))))));
    double v326 = z_x_N[(v303 + 25)];
    double v327 = z_x_N[(v303 + 26)];
    double v328 = z_x_N[(v303 + 27)];
    double v329 = z_x_N[(v303 + 9)];
    double v330 = (v329 - v319);
    double v331 = z_x_N[(v303 + 10)];
    double v332 = (v331 - v321);
    double v333 = z_x_N[(v303 + 11)];
    double v334 = (v333 - v323);
    double v335 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v330 * v330) + (v332 * v332)) + (v334 * v334))))));
    double v336 = z_x_N[(v303 + 28)];
    double v337 = z_x_N[(v303 + 29)];
    double v338 = z_x_N[(v303 + 30)];
    double v339 = z_x_N[(v303 + 12)];
    double v340 = (v339 - v329);
    double v341 = z_x_N[(v303 + 13)];
    double v342 = (v341 - v331);
    double v343 = z_x_N[(v303 + 14)];
    double v344 = (v343 - v333);
    double v345 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v340 * v340) + (v342 * v342)) + (v344 * v344))))));
    double v346 = z_x_N[(v303 + 31)];
    double v347 = z_x_N[(v303 + 32)];
    double v348 = z_x_N[(v303 + 33)];
    double v349 = z_x_N[(v303 + 15)];
    double v350 = (v349 - v339);
    double v351 = z_x_N[(v303 + 16)];
    double v352 = (v351 - v341);
    double v353 = z_x_N[(v303 + 17)];
    double v354 = (v353 - v343);
    double v355 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v350 * v350) + (v352 * v352)) + (v354 * v354))))));
    double v356 = z_x_N[(v303 + 34)];
    double v357 = z_x_N[(v303 + 35)];
    double v358 = z_x_N[(v303 + 36)];
    double v359 = z_x_N[(v303 + 18)];
    double v360 = (v359 - v349);
    double v361 = z_x_N[(v303 + 19)];
    double v362 = (v361 - v351);
    double v363 = z_x_N[(v303 + 20)];
    double v364 = (v363 - v353);
    double v365 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v360 * v360) + (v362 * v362)) + (v364 * v364))))));
    double v366 = z_x_N[(v303 + 37)];
    double v367 = z_x_N[(v303 + 38)];
    double v368 = z_x_N[(v303 + 39)];
    double v369 = z_x_N[(v303 + 40)];
    double v370 = z_x_N[(v303 + 41)];
    double v371 = (v305 + (0.040000000000000001 * v318));
    double v372 = (v306 + (0.040000000000000001 * v304));
    double v373 = (v371 - v372);
    double v374 = (v308 + (0.040000000000000001 * v326));
    double v375 = (v309 + (0.040000000000000001 * v316));
    double v376 = (v374 - v375);
    double v377 = (v311 + (0.040000000000000001 * v327));
    double v378 = (v312 + (0.040000000000000001 * v317));
    double v379 = (v377 - v378);
    double v380 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v373 * v373) + (v376 * v376)) + (v379 * v379))))));
    double v381 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v372 * v372) + (v375 * v375)) + (v378 * v378))))));
    double v382 = (v319 + (0.040000000000000001 * v328));
    double v383 = (v382 - v371);
    double v384 = (v321 + (0.040000000000000001 * v336));
    double v385 = (v384 - v374);
    double v386 = (v323 + (0.040000000000000001 * v337));
    double v387 = (v386 - v377);
    double v388 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v383 * v383) + (v385 * v385)) + (v387 * v387))))));
    double v389 = (v329 + (0.040000000000000001 * v338));
    double v390 = (v389 - v382);
    double v391 = (v331 + (0.040000000000000001 * v346));
    double v392 = (v391 - v384);
    double v393 = (v333 + (0.040000000000000001 * v347));
    double v394 = (v393 - v386);
    double v395 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v390 * v390) + (v392 * v392)) + (v394 * v394))))));
    double v396 = (v339 + (0.040000000000000001 * v348));
    double v397 = (v396 - v389);
    double v398 = (v341 + (0.040000000000000001 * v356));
    double v399 = (v398 - v391);
    double v400 = (v343 + (0.040000000000000001 * v357));
    double v401 = (v400 - v393);
    double v402 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v397 * v397) + (v399 * v399)) + (v401 * v401))))));
    double v403 = (v349 + (0.040000000000000001 * v358));
    double v404 = (v403 - v396);
    double v405 = (v351 + (0.040000000000000001 * v366));
    double v406 = (v405 - v398);
    double v407 = (v353 + (0.040000000000000001 * v367));
    double v408 = (v407 - v400);
    double v409 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v404 * v404) + (v406 * v406)) + (v408 * v408))))));
    double v410 = ((v359 + (0.040000000000000001 * v368)) - v403);
    double v411 = ((v361 + (0.040000000000000001 * v369)) - v405);
    double v412 = ((v363 + (0.040000000000000001 * v370)) - v407);
    double v413 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v410 * v410) + (v411 * v411)) + (v412 * v412))))));
    *(double2*)(s18) = (double2){(v304 + (0.040000000000000001 * (((v314 * v307) - (v315 * v306)) / 0.029999999999999999))), (v316 + (0.040000000000000001 * ((((v314 * v310) - (v315 * v309)) / 0.029999999999999999) + -9.8100000000000005)))};
    *(double2*)(s18 + 2) = (double2){(v317 + (0.040000000000000001 * (((v314 * v313) - (v315 * v312)) / 0.029999999999999999))), (v318 + (0.040000000000000001 * (((v325 * v320) - (v314 * v307)) / 0.029999999999999999)))};
    *(double2*)(s18 + 4) = (double2){(v326 + (0.040000000000000001 * ((((v325 * v322) - (v314 * v310)) / 0.029999999999999999) + -9.8100000000000005))), (v327 + (0.040000000000000001 * (((v325 * v324) - (v314 * v313)) / 0.029999999999999999)))};
    *(double2*)(s18 + 6) = (double2){(v328 + (0.040000000000000001 * (((v335 * v330) - (v325 * v320)) / 0.029999999999999999))), (v336 + (0.040000000000000001 * ((((v335 * v332) - (v325 * v322)) / 0.029999999999999999) + -9.8100000000000005)))};
    *(double2*)(s18 + 8) = (double2){(v337 + (0.040000000000000001 * (((v335 * v334) - (v325 * v324)) / 0.029999999999999999))), (v338 + (0.040000000000000001 * (((v345 * v340) - (v335 * v330)) / 0.029999999999999999)))};
    *(double2*)(s18 + 10) = (double2){(v346 + (0.040000000000000001 * ((((v345 * v342) - (v335 * v332)) / 0.029999999999999999) + -9.8100000000000005))), (v347 + (0.040000000000000001 * (((v345 * v344) - (v335 * v334)) / 0.029999999999999999)))};
    *(double2*)(s18 + 12) = (double2){(v348 + (0.040000000000000001 * (((v355 * v350) - (v345 * v340)) / 0.029999999999999999))), (v356 + (0.040000000000000001 * ((((v355 * v352) - (v345 * v342)) / 0.029999999999999999) + -9.8100000000000005)))};
    *(double2*)(s18 + 14) = (double2){(v357 + (0.040000000000000001 * (((v355 * v354) - (v345 * v344)) / 0.029999999999999999))), (v358 + (0.040000000000000001 * (((v365 * v360) - (v355 * v350)) / 0.029999999999999999)))};
    *(double2*)(s18 + 16) = (double2){(v366 + (0.040000000000000001 * ((((v365 * v362) - (v355 * v352)) / 0.029999999999999999) + -9.8100000000000005))), (v367 + (0.040000000000000001 * (((v365 * v364) - (v355 * v354)) / 0.029999999999999999)))};
    *(double2*)(s18 + 18) = (double2){v368, v369};
    *(double2*)(s18 + 20) = (double2){v370, (((v380 * v373) - (v381 * v372)) / 0.029999999999999999)};
    *(double2*)(s18 + 22) = (double2){((((v380 * v376) - (v381 * v375)) / 0.029999999999999999) + -9.8100000000000005), (((v380 * v379) - (v381 * v378)) / 0.029999999999999999)};
    *(double2*)(s18 + 24) = (double2){(((v388 * v383) - (v380 * v373)) / 0.029999999999999999), ((((v388 * v385) - (v380 * v376)) / 0.029999999999999999) + -9.8100000000000005)};
    *(double2*)(s18 + 26) = (double2){(((v388 * v387) - (v380 * v379)) / 0.029999999999999999), (((v395 * v390) - (v388 * v383)) / 0.029999999999999999)};
    *(double2*)(s18 + 28) = (double2){((((v395 * v392) - (v388 * v385)) / 0.029999999999999999) + -9.8100000000000005), (((v395 * v394) - (v388 * v387)) / 0.029999999999999999)};
    *(double2*)(s18 + 30) = (double2){(((v402 * v397) - (v395 * v390)) / 0.029999999999999999), ((((v402 * v399) - (v395 * v392)) / 0.029999999999999999) + -9.8100000000000005)};
    *(double2*)(s18 + 32) = (double2){(((v402 * v401) - (v395 * v394)) / 0.029999999999999999), (((v409 * v404) - (v402 * v397)) / 0.029999999999999999)};
    *(double2*)(s18 + 34) = (double2){((((v409 * v406) - (v402 * v399)) / 0.029999999999999999) + -9.8100000000000005), (((v409 * v408) - (v402 * v401)) / 0.029999999999999999)};
    *(double2*)(s18 + 36) = (double2){(((v413 * v410) - (v409 * v404)) / 0.029999999999999999), ((((v413 * v411) - (v409 * v406)) / 0.029999999999999999) + -9.8100000000000005)};
    s18[38] = (((v413 * v412) - (v409 * v408)) / 0.029999999999999999);
    for (long long i_51 = 0; i_51 < 24; ++i_51) {
      int64_t v414 = ((i_51 + -3) > 0 ? (i_51 + -3) : 0);
      s19[i_51] = ((i_51 < 3) ? 0.0 : (z_x_N[((0 + (42 * it)) + v414)] + (0.040000000000000001 * s18[v414])));
    }
    for (long long i_52 = 0; i_52 < 18; ++i_52) {
      int64_t v415 = (i_52 + 21);
      s20[i_52] = (((s17[v415] * 0.080000000000000002) + (s8[v415] * 2.0)) / 0.029999999999999999);
    }
    for (long long i_53 = 0; i_53 < 18; ++i_53) {
      s21[i_53] = (-s20[i_53]);
    }
    for (long long i_54 = 0; i_54 < 3; ++i_54) {
      double acc_9 = 0.0;
      double v_22 = s21[i_54];
      for (long long r_9 = 0; r_9 < 1; ++r_9) {
        acc_9 = (acc_9 + v_22);
      }
      s22[i_54] = acc_9;
    }
    double acc_11 = 0.0;
    double v_26 = s20[15];
    for (long long r_11 = 0; r_11 < 1; ++r_11) {
      acc_11 = (acc_11 + v_26);
    }
    double acc_13 = 0.0;
    double v_27 = s20[0];
    for (long long r_13 = 0; r_13 < 2; ++r_13) {
      acc_13 = (acc_13 + (k_6[r_13] ? s21[((r_13 * 14) + 3)] : v_27));
    }
    for (long long i_55 = 0; i_55 < 7; ++i_55) {
      int64_t v_23 = (i_55 * 3);
      for (long long i_56 = 0; i_56 < 3; ++i_56) {
        double acc_10 = 0.0;
        int64_t v_24 = ((((v_23 + i_56) + -19) > 0 ? ((v_23 + i_56) + -19) : 0) + 16);
        double v_25 = s20[v_24];
        for (long long r_10 = 0; r_10 < 1; ++r_10) {
          acc_10 = (acc_10 + v_25);
        }
        double acc_12 = 0.0;
        for (long long r_12 = 0; r_12 < 2; ++r_12) {
          int64_t v24 = ((((v_23 + i_56) + -4) > 0 ? ((v_23 + i_56) + -4) : 0) % 14);
          acc_12 = (acc_12 + (k_6[r_12] ? s21[(((r_12 * 13) + (v24 * ((r_12 * -1) + 1))) + 4)] : s20[(r_12 + (v24 * r_12))]));
        }
        int64_t v416 = (v_23 + i_56);
        s23[v416] = ((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v416)) + ((uint64_t)(-19)))) > 0 ? ((int64_t)(((uint64_t)(v416)) + ((uint64_t)(-19)))) : 0))) + ((uint64_t)(19)))) == v416) ? acc_10 : ((18 == v416) ? acc_11 : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v416)) + ((uint64_t)(-4)))) > 0 ? ((int64_t)(((uint64_t)(v416)) + ((uint64_t)(-4)))) : 0) % 14))) + ((uint64_t)(4)))) == v416) ? acc_12 : ((3 == v416) ? acc_13 : s22[i_56]))));
      }
    }
    for (long long it_3_start = 0; it_3_start <= 7 - SCALY_WIDTH_4_8_8_8; it_3_start += SCALY_WIDTH_4_8_8_8) {
      lanes_32(it_3_start, SCALY_WIDTH_4_8_8_8, s19, s23, s24, s25);
    }
#if (7 % SCALY_WIDTH_4_8_8_8) != 0
    lanes_32(7 - 7 % SCALY_WIDTH_4_8_8_8, 7 % SCALY_WIDTH_4_8_8_8, s19, s23, s24, s25);
#endif
    for (long long i_58 = 0; i_58 < 6; ++i_58) {
      int64_t v_28 = (i_58 * 3);
      int64_t v_29 = (i_58 * 6);
      for (long long i_59 = 0; i_59 < 3; ++i_59) {
        double acc_14 = 0.0;
        for (long long r_14 = 0; r_14 < 2; ++r_14) {
          acc_14 = (acc_14 + s24[((((r_14 * -3) + v_29) + i_59) + 6)]);
        }
        s26[(v_28 + i_59)] = acc_14;
      }
    }
    double acc_15 = 0.0;
    double v_30 = s24[39];
    for (long long r_15 = 0; r_15 < 1; ++r_15) {
      acc_15 = (acc_15 + v_30);
    }
    s26[18] = acc_15;
    for (long long i_60 = 0; i_60 < 2; ++i_60) {
      double acc_16 = 0.0;
      int64_t v_31 = (i_60 + 40);
      double v_32 = s24[v_31];
      for (long long r_16 = 0; r_16 < 1; ++r_16) {
        acc_16 = (acc_16 + v_32);
      }
      s26[(i_60 + 19)] = acc_16;
    }
    for (long long i_61 = 0; i_61 < 18; ++i_61) {
      s26[(i_61 + 21)] = ((s17[i_61] * 0.080000000000000002) + (s8[i_61] * 2.0));
    }
    int64_t v417 = (0 + (42 * it));
    double v418 = z_x_N[(v417 + 3)];
    double v419 = z_x_N[(v417 + 0)];
    double v420 = (v418 - v419);
    double v421 = z_x_N[(v417 + 4)];
    double v422 = z_x_N[(v417 + 1)];
    double v423 = (v421 - v422);
    double v424 = z_x_N[(v417 + 5)];
    double v425 = z_x_N[(v417 + 2)];
    double v426 = (v424 - v425);
    double v427 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v420 * v420) + (v423 * v423)) + (v426 * v426))))));
    double v428 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v419 * v419) + (v422 * v422)) + (v425 * v425))))));
    double v429 = z_x_N[(v417 + 6)];
    double v430 = (v429 - v418);
    double v431 = z_x_N[(v417 + 7)];
    double v432 = (v431 - v421);
    double v433 = z_x_N[(v417 + 8)];
    double v434 = (v433 - v424);
    double v435 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v430 * v430) + (v432 * v432)) + (v434 * v434))))));
    double v436 = z_x_N[(v417 + 9)];
    double v437 = (v436 - v429);
    double v438 = z_x_N[(v417 + 10)];
    double v439 = (v438 - v431);
    double v440 = z_x_N[(v417 + 11)];
    double v441 = (v440 - v433);
    double v442 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v437 * v437) + (v439 * v439)) + (v441 * v441))))));
    double v443 = z_x_N[(v417 + 12)];
    double v444 = (v443 - v436);
    double v445 = z_x_N[(v417 + 13)];
    double v446 = (v445 - v438);
    double v447 = z_x_N[(v417 + 14)];
    double v448 = (v447 - v440);
    double v449 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v444 * v444) + (v446 * v446)) + (v448 * v448))))));
    double v450 = z_x_N[(v417 + 15)];
    double v451 = (v450 - v443);
    double v452 = z_x_N[(v417 + 16)];
    double v453 = (v452 - v445);
    double v454 = z_x_N[(v417 + 17)];
    double v455 = (v454 - v447);
    double v456 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v451 * v451) + (v453 * v453)) + (v455 * v455))))));
    double v457 = (z_x_N[(v417 + 18)] - v450);
    double v458 = (z_x_N[(v417 + 19)] - v452);
    double v459 = (z_x_N[(v417 + 20)] - v454);
    double v460 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v457 * v457) + (v458 * v458)) + (v459 * v459))))));
    *(double2*)(s27) = (double2){z_x_N[(v417 + 21)], z_x_N[(v417 + 22)]};
    *(double2*)(s27 + 2) = (double2){z_x_N[(v417 + 23)], z_x_N[(v417 + 24)]};
    *(double2*)(s27 + 4) = (double2){z_x_N[(v417 + 25)], z_x_N[(v417 + 26)]};
    *(double2*)(s27 + 6) = (double2){z_x_N[(v417 + 27)], z_x_N[(v417 + 28)]};
    *(double2*)(s27 + 8) = (double2){z_x_N[(v417 + 29)], z_x_N[(v417 + 30)]};
    *(double2*)(s27 + 10) = (double2){z_x_N[(v417 + 31)], z_x_N[(v417 + 32)]};
    *(double2*)(s27 + 12) = (double2){z_x_N[(v417 + 33)], z_x_N[(v417 + 34)]};
    *(double2*)(s27 + 14) = (double2){z_x_N[(v417 + 35)], z_x_N[(v417 + 36)]};
    *(double2*)(s27 + 16) = (double2){z_x_N[(v417 + 37)], z_x_N[(v417 + 38)]};
    *(double2*)(s27 + 18) = (double2){z_x_N[(v417 + 39)], z_x_N[(v417 + 40)]};
    *(double2*)(s27 + 20) = (double2){z_x_N[(v417 + 41)], (((v427 * v420) - (v428 * v419)) / 0.029999999999999999)};
    *(double2*)(s27 + 22) = (double2){((((v427 * v423) - (v428 * v422)) / 0.029999999999999999) + -9.8100000000000005), (((v427 * v426) - (v428 * v425)) / 0.029999999999999999)};
    *(double2*)(s27 + 24) = (double2){(((v435 * v430) - (v427 * v420)) / 0.029999999999999999), ((((v435 * v432) - (v427 * v423)) / 0.029999999999999999) + -9.8100000000000005)};
    *(double2*)(s27 + 26) = (double2){(((v435 * v434) - (v427 * v426)) / 0.029999999999999999), (((v442 * v437) - (v435 * v430)) / 0.029999999999999999)};
    *(double2*)(s27 + 28) = (double2){((((v442 * v439) - (v435 * v432)) / 0.029999999999999999) + -9.8100000000000005), (((v442 * v441) - (v435 * v434)) / 0.029999999999999999)};
    *(double2*)(s27 + 30) = (double2){(((v449 * v444) - (v442 * v437)) / 0.029999999999999999), ((((v449 * v446) - (v442 * v439)) / 0.029999999999999999) + -9.8100000000000005)};
    *(double2*)(s27 + 32) = (double2){(((v449 * v448) - (v442 * v441)) / 0.029999999999999999), (((v456 * v451) - (v449 * v444)) / 0.029999999999999999)};
    *(double2*)(s27 + 34) = (double2){((((v456 * v453) - (v449 * v446)) / 0.029999999999999999) + -9.8100000000000005), (((v456 * v455) - (v449 * v448)) / 0.029999999999999999)};
    *(double2*)(s27 + 36) = (double2){(((v460 * v457) - (v456 * v451)) / 0.029999999999999999), ((((v460 * v458) - (v456 * v453)) / 0.029999999999999999) + -9.8100000000000005)};
    s27[38] = (((v460 * v459) - (v456 * v455)) / 0.029999999999999999);
    for (long long i_62 = 0; i_62 < 24; ++i_62) {
      int64_t v461 = ((i_62 + -3) > 0 ? (i_62 + -3) : 0);
      s28[i_62] = ((i_62 < 3) ? 0.0 : (z_x_N[((0 + (42 * it)) + v461)] + (0.040000000000000001 * s27[v461])));
    }
    for (long long i_63 = 0; i_63 < 18; ++i_63) {
      int64_t v462 = (i_63 + 21);
      s29[i_63] = (((s26[v462] * 0.040000000000000001) + (s8[v462] * 2.0)) / 0.029999999999999999);
    }
    for (long long i_64 = 0; i_64 < 18; ++i_64) {
      s30[i_64] = (-s29[i_64]);
    }
    for (long long i_65 = 0; i_65 < 3; ++i_65) {
      double acc_17 = 0.0;
      double v_33 = s30[i_65];
      for (long long r_17 = 0; r_17 < 1; ++r_17) {
        acc_17 = (acc_17 + v_33);
      }
      s31[i_65] = acc_17;
    }
    double acc_19 = 0.0;
    double v_37 = s29[15];
    for (long long r_19 = 0; r_19 < 1; ++r_19) {
      acc_19 = (acc_19 + v_37);
    }
    double acc_21 = 0.0;
    double v_38 = s29[0];
    for (long long r_21 = 0; r_21 < 2; ++r_21) {
      acc_21 = (acc_21 + (k_6[r_21] ? s30[((r_21 * 14) + 3)] : v_38));
    }
    for (long long i_66 = 0; i_66 < 7; ++i_66) {
      int64_t v_34 = (i_66 * 3);
      for (long long i_67 = 0; i_67 < 3; ++i_67) {
        double acc_18 = 0.0;
        int64_t v_35 = ((((v_34 + i_67) + -19) > 0 ? ((v_34 + i_67) + -19) : 0) + 16);
        double v_36 = s29[v_35];
        for (long long r_18 = 0; r_18 < 1; ++r_18) {
          acc_18 = (acc_18 + v_36);
        }
        double acc_20 = 0.0;
        for (long long r_20 = 0; r_20 < 2; ++r_20) {
          int64_t v45 = ((((v_34 + i_67) + -4) > 0 ? ((v_34 + i_67) + -4) : 0) % 14);
          acc_20 = (acc_20 + (k_6[r_20] ? s30[(((r_20 * 13) + (v45 * ((r_20 * -1) + 1))) + 4)] : s29[(r_20 + (v45 * r_20))]));
        }
        int64_t v463 = (v_34 + i_67);
        s32[v463] = ((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v463)) + ((uint64_t)(-19)))) > 0 ? ((int64_t)(((uint64_t)(v463)) + ((uint64_t)(-19)))) : 0))) + ((uint64_t)(19)))) == v463) ? acc_18 : ((18 == v463) ? acc_19 : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v463)) + ((uint64_t)(-4)))) > 0 ? ((int64_t)(((uint64_t)(v463)) + ((uint64_t)(-4)))) : 0) % 14))) + ((uint64_t)(4)))) == v463) ? acc_20 : ((3 == v463) ? acc_21 : s31[i_67]))));
      }
    }
    for (long long it_4_start = 0; it_4_start <= 7 - SCALY_WIDTH_4_8_8_8; it_4_start += SCALY_WIDTH_4_8_8_8) {
      lanes_33(it_4_start, SCALY_WIDTH_4_8_8_8, s28, s32, s33, s34);
    }
#if (7 % SCALY_WIDTH_4_8_8_8) != 0
    lanes_33(7 - 7 % SCALY_WIDTH_4_8_8_8, 7 % SCALY_WIDTH_4_8_8_8, s28, s32, s33, s34);
#endif
    for (long long i_69 = 0; i_69 < 6; ++i_69) {
      int64_t v_39 = (i_69 * 3);
      int64_t v_40 = (i_69 * 6);
      for (long long i_70 = 0; i_70 < 3; ++i_70) {
        double acc_22 = 0.0;
        for (long long r_22 = 0; r_22 < 2; ++r_22) {
          acc_22 = (acc_22 + s33[((((r_22 * -3) + v_40) + i_70) + 6)]);
        }
        s35[(v_39 + i_70)] = acc_22;
      }
    }
    double acc_23 = 0.0;
    double v_41 = s33[39];
    for (long long r_23 = 0; r_23 < 1; ++r_23) {
      acc_23 = (acc_23 + v_41);
    }
    s35[18] = acc_23;
    for (long long i_71 = 0; i_71 < 2; ++i_71) {
      double acc_24 = 0.0;
      int64_t v_42 = (i_71 + 40);
      double v_43 = s33[v_42];
      for (long long r_24 = 0; r_24 < 1; ++r_24) {
        acc_24 = (acc_24 + v_43);
      }
      s35[(i_71 + 19)] = acc_24;
    }
    for (long long i_72 = 0; i_72 < 18; ++i_72) {
      s35[(i_72 + 21)] = ((s26[i_72] * 0.040000000000000001) + (s8[i_72] * 2.0));
    }
    for (long long i_73 = 0; i_73 < 8; ++i_73) {
      int64_t v_44 = (i_73 * 3);
      for (long long i_74 = 0; i_74 < 3; ++i_74) {
        int64_t v464 = (v_44 + i_74);
        s36[v464] = ((i_74 == v464) ? 0.0 : z_x_N[((0 + (42 * it)) + ((v464 + -3) > 0 ? (v464 + -3) : 0))]);
      }
    }
    for (long long i_75 = 0; i_75 < 18; ++i_75) {
      int64_t v465 = (i_75 + 21);
      s37[i_75] = ((s8[v465] + (s35[v465] * 0.040000000000000001)) / 0.029999999999999999);
    }
    for (long long i_76 = 0; i_76 < 18; ++i_76) {
      s38[i_76] = (-s37[i_76]);
    }
    for (long long i_77 = 0; i_77 < 3; ++i_77) {
      double acc_25 = 0.0;
      double v_45 = s38[i_77];
      for (long long r_25 = 0; r_25 < 1; ++r_25) {
        acc_25 = (acc_25 + v_45);
      }
      s39[i_77] = acc_25;
    }
    double acc_27 = 0.0;
    double v_49 = s37[15];
    for (long long r_27 = 0; r_27 < 1; ++r_27) {
      acc_27 = (acc_27 + v_49);
    }
    double acc_29 = 0.0;
    double v_50 = s37[0];
    for (long long r_29 = 0; r_29 < 2; ++r_29) {
      acc_29 = (acc_29 + (k_6[r_29] ? s38[((r_29 * 14) + 3)] : v_50));
    }
    for (long long i_78 = 0; i_78 < 7; ++i_78) {
      int64_t v_46 = (i_78 * 3);
      for (long long i_79 = 0; i_79 < 3; ++i_79) {
        double acc_26 = 0.0;
        int64_t v_47 = ((((v_46 + i_79) + -19) > 0 ? ((v_46 + i_79) + -19) : 0) + 16);
        double v_48 = s37[v_47];
        for (long long r_26 = 0; r_26 < 1; ++r_26) {
          acc_26 = (acc_26 + v_48);
        }
        double acc_28 = 0.0;
        for (long long r_28 = 0; r_28 < 2; ++r_28) {
          int64_t v66 = ((((v_46 + i_79) + -4) > 0 ? ((v_46 + i_79) + -4) : 0) % 14);
          acc_28 = (acc_28 + (k_6[r_28] ? s38[(((r_28 * 13) + (v66 * ((r_28 * -1) + 1))) + 4)] : s37[(r_28 + (v66 * r_28))]));
        }
        int64_t v466 = (v_46 + i_79);
        s40[v466] = ((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v466)) + ((uint64_t)(-19)))) > 0 ? ((int64_t)(((uint64_t)(v466)) + ((uint64_t)(-19)))) : 0))) + ((uint64_t)(19)))) == v466) ? acc_26 : ((18 == v466) ? acc_27 : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v466)) + ((uint64_t)(-4)))) > 0 ? ((int64_t)(((uint64_t)(v466)) + ((uint64_t)(-4)))) : 0) % 14))) + ((uint64_t)(4)))) == v466) ? acc_28 : ((3 == v466) ? acc_29 : s39[i_79]))));
      }
    }
    for (long long it_5_start = 0; it_5_start <= 7 - SCALY_WIDTH_4_8_8_8; it_5_start += SCALY_WIDTH_4_8_8_8) {
      lanes_34(it_5_start, SCALY_WIDTH_4_8_8_8, s36, s40, s41, s42);
    }
#if (7 % SCALY_WIDTH_4_8_8_8) != 0
    lanes_34(7 - 7 % SCALY_WIDTH_4_8_8_8, 7 % SCALY_WIDTH_4_8_8_8, s36, s40, s41, s42);
#endif
    for (long long i_81 = 0; i_81 < 6; ++i_81) {
      int64_t v_51 = (i_81 * 3);
      int64_t v_52 = (i_81 * 6);
      for (long long i_82 = 0; i_82 < 3; ++i_82) {
        double acc_30 = 0.0;
        for (long long r_30 = 0; r_30 < 2; ++r_30) {
          acc_30 = (acc_30 + s41[((((r_30 * -3) + v_52) + i_82) + 6)]);
        }
        int64_t v467 = (v_51 + i_82);
        s43[v467] = ((((s1[((0 + (42 * it)) + v467)] + s17[v467]) + s26[v467]) + s35[v467]) + acc_30);
      }
    }
    double acc_31 = 0.0;
    double v_53 = s41[39];
    for (long long r_31 = 0; r_31 < 1; ++r_31) {
      acc_31 = (acc_31 + v_53);
    }
    s43[18] = ((((s1[((0 + (42 * it)) + 18)] + s17[18]) + s26[18]) + s35[18]) + acc_31);
    for (long long i_83 = 0; i_83 < 2; ++i_83) {
      double acc_32 = 0.0;
      int64_t v_54 = (i_83 + 40);
      double v_55 = s41[v_54];
      for (long long r_32 = 0; r_32 < 1; ++r_32) {
        acc_32 = (acc_32 + v_55);
      }
      int64_t v468 = (i_83 + 19);
      s43[v468] = ((((s1[((0 + (42 * it)) + v468)] + s17[v468]) + s26[v468]) + s35[v468]) + acc_32);
    }
    for (long long i_84 = 0; i_84 < 18; ++i_84) {
      int64_t v469 = (i_84 + 21);
      s43[v469] = ((((s1[((0 + (42 * it)) + v469)] + s17[v469]) + s26[v469]) + s35[v469]) + (s8[i_84] + (s35[i_84] * 0.040000000000000001)));
    }
    for (long long i_85 = 0; i_85 < 2; ++i_85) {
      s44[i_85] = (2.0 * (s4[i_85] * (z_x_N[((0 + (42 * it)) + (i_85 + 18))] - k_7[((i_85 * -1) + 1)])));
    }
    int64_t v470 = (0 + (42 * it));
    *(double2*)(s44 + 2) = (double2){(2.0 * (s4[2] * z_x_N[(v470 + 20)])), (2.0 * (s0[0] * z_x_N[(v470 + 21)]))};
    for (long long i_86_start = 0; i_86_start <= 17 - SCALY_WIDTH_8_8_8_8; i_86_start += SCALY_WIDTH_8_8_8_8) {
      lanes_35(i_86_start, SCALY_WIDTH_8_8_8_8, s0, s44, z_x_N, it);
    }
#if (17 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_35(17 - 17 % SCALY_WIDTH_8_8_8_8, 17 % SCALY_WIDTH_8_8_8_8, s0, s44, z_x_N, it);
#endif
    double v_56 = s1[((0 + (42 * it)) + 39)];
    double v_57 = s8[18];
    double v_58 = (s17[18] * 0.080000000000000002);
    double v_59 = (v_57 * 2.0);
    double v_60 = (v_58 + v_59);
    double v_61 = (v_57 + v_60);
    double v_62 = (s26[18] * 0.040000000000000001);
    double v_63 = (v_62 + v_59);
    double v_64 = (v_61 + v_63);
    double v_65 = (s35[18] * 0.040000000000000001);
    double v_66 = (v_57 + v_65);
    double v_67 = (v_64 + v_66);
    double v_68 = (v_56 + v_67);
    double v_69 = s6[0];
    double v_70 = (v_69 * z_x_N[((0 + (42 * it)) + 39)]);
    double v_71 = (2.0 * v_70);
    double v_72 = (v_68 + v_71);
    double acc_34 = 0.0;
    double v_73 = s44[0];
    for (long long r_34 = 0; r_34 < 2; ++r_34) {
      acc_34 = (acc_34 + (k_6[r_34] ? s43[((r_34 * 20) + 18)] : v_73));
    }
    for (long long i_87 = 0; i_87 < 42; ++i_87) {
      double acc_33 = 0.0;
      for (long long r_33 = 0; r_33 < 2; ++r_33) {
        int64_t v87 = (((i_87 + -19) > 0 ? (i_87 + -19) : 0) % 20);
        acc_33 = (acc_33 + (k_6[r_33] ? s43[(((r_33 * 19) + (v87 * ((r_33 * -1) + 1))) + 19)] : s44[(r_33 + (v87 * r_33))]));
      }
      double acc_35 = 0.0;
      int64_t v_74 = (i_87 % 18);
      double v_75 = s43[v_74];
      for (long long r_35 = 0; r_35 < 1; ++r_35) {
        acc_35 = (acc_35 + v_75);
      }
      int64_t v472 = ((i_87 + -40) > 0 ? (i_87 + -40) : 0);
      int64_t v473 = (v472 + 40);
      int64_t v474 = ((0 + (42 * it)) + v473);
      int64_t v475 = (v472 + 19);
      double v476 = s8[v475];
      s7[(i_87 + 1764)] = ((v473 == i_87) ? ((s1[v474] + (((v476 + ((s17[v475] * 0.080000000000000002) + (v476 * 2.0))) + ((s26[v475] * 0.040000000000000001) + (v476 * 2.0))) + (v476 + (s35[v475] * 0.040000000000000001)))) + (2.0 * (s6[(v472 + 1)] * z_x_N[v474]))) : ((39 == i_87) ? v_72 : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(i_87)) + ((uint64_t)(-19)))) > 0 ? ((int64_t)(((uint64_t)(i_87)) + ((uint64_t)(-19)))) : 0) % 20))) + ((uint64_t)(19)))) == i_87) ? acc_33 : ((18 == i_87) ? acc_34 : acc_35))));
    }
    for (long long i_88 = 0; i_88 < 39; ++i_88) {
      s45[i_88] = (z_x_N[((0 + (42 * it)) + i_88)] + (0.040000000000000001 * s18[i_88]));
    }
    for (long long i_89 = 0; i_89 < 39; ++i_89) {
      s46[i_89] = (z_x_N[((0 + (42 * it)) + i_89)] + (0.040000000000000001 * s27[i_89]));
    }
    int64_t v477 = (0 + (42 * it));
    double v478 = z_x_N[(v477 + 3)];
    double v479 = z_x_N[(v477 + 0)];
    double v480 = (v478 - v479);
    double v481 = z_x_N[(v477 + 4)];
    double v482 = z_x_N[(v477 + 1)];
    double v483 = (v481 - v482);
    double v484 = z_x_N[(v477 + 5)];
    double v485 = z_x_N[(v477 + 2)];
    double v486 = (v484 - v485);
    double v487 = sqrt((((v480 * v480) + (v483 * v483)) + (v486 * v486)));
    double v488 = (0.0054999999999999997 / v487);
    double v489 = (0.5 / v487);
    double v490 = (1.6000000000000001 * ((v488 * (v489 * (2.0 * v480))) / v487));
    double v491 = (1.6000000000000001 * (1.0 - v488));
    double v492 = ((-(v490 * v480)) - v491);
    double v493 = sqrt((((v479 * v479) + (v482 * v482)) + (v485 * v485)));
    double v494 = (0.0054999999999999997 / v493);
    double v495 = (0.5 / v493);
    double v496 = (1.6000000000000001 * ((v494 * (v495 * (2.0 * v479))) / v493));
    double v497 = (1.6000000000000001 * (1.0 - v494));
    double v498 = (v490 * v483);
    double v499 = (v490 * v486);
    double v500 = (v498 / 0.029999999999999999);
    double v501 = (v499 / 0.029999999999999999);
    double v502 = (1.6000000000000001 * ((v488 * (v489 * (2.0 * v483))) / v487));
    double v503 = (v502 * v480);
    double v504 = (1.6000000000000001 * ((v494 * (v495 * (2.0 * v482))) / v493));
    double v505 = ((-(v502 * v483)) - v491);
    double v506 = (v502 * v486);
    double v507 = (v503 / 0.029999999999999999);
    double v508 = (v506 / 0.029999999999999999);
    double v509 = (1.6000000000000001 * ((v488 * (v489 * (2.0 * v486))) / v487));
    double v510 = (v509 * v480);
    double v511 = (1.6000000000000001 * ((v494 * (v495 * (2.0 * v485))) / v493));
    double v512 = (v509 * v483);
    double v513 = ((-(v509 * v486)) - v491);
    double v514 = (v510 / 0.029999999999999999);
    double v515 = (v512 / 0.029999999999999999);
    double v516 = ((v490 * v480) + v491);
    double v517 = z_x_N[(v477 + 6)];
    double v518 = (v517 - v478);
    double v519 = z_x_N[(v477 + 7)];
    double v520 = (v519 - v481);
    double v521 = z_x_N[(v477 + 8)];
    double v522 = (v521 - v484);
    double v523 = sqrt((((v518 * v518) + (v520 * v520)) + (v522 * v522)));
    double v524 = (0.0054999999999999997 / v523);
    double v525 = (0.5 / v523);
    double v526 = (1.6000000000000001 * ((v524 * (v525 * (2.0 * v518))) / v523));
    double v527 = (1.6000000000000001 * (1.0 - v524));
    double v528 = ((-(v526 * v518)) - v527);
    double v529 = (v526 * v520);
    double v530 = (v526 * v522);
    double v531 = (v529 / 0.029999999999999999);
    double v532 = (v530 / 0.029999999999999999);
    double v533 = ((v502 * v483) + v491);
    double v534 = (1.6000000000000001 * ((v524 * (v525 * (2.0 * v520))) / v523));
    double v535 = (v534 * v518);
    double v536 = ((-(v534 * v520)) - v527);
    double v537 = (v534 * v522);
    double v538 = (v535 / 0.029999999999999999);
    double v539 = (v537 / 0.029999999999999999);
    double v540 = ((v509 * v486) + v491);
    double v541 = (1.6000000000000001 * ((v524 * (v525 * (2.0 * v522))) / v523));
    double v542 = (v541 * v518);
    double v543 = (v541 * v520);
    double v544 = ((-(v541 * v522)) - v527);
    double v545 = (v542 / 0.029999999999999999);
    double v546 = (v543 / 0.029999999999999999);
    double v547 = ((v526 * v518) + v527);
    double v548 = z_x_N[(v477 + 9)];
    double v549 = (v548 - v517);
    double v550 = z_x_N[(v477 + 10)];
    double v551 = (v550 - v519);
    double v552 = z_x_N[(v477 + 11)];
    double v553 = (v552 - v521);
    double v554 = sqrt((((v549 * v549) + (v551 * v551)) + (v553 * v553)));
    double v555 = (0.0054999999999999997 / v554);
    double v556 = (0.5 / v554);
    double v557 = (1.6000000000000001 * ((v555 * (v556 * (2.0 * v549))) / v554));
    double v558 = (1.6000000000000001 * (1.0 - v555));
    double v559 = ((-(v557 * v549)) - v558);
    double v560 = (v557 * v551);
    double v561 = (v557 * v553);
    double v562 = (v560 / 0.029999999999999999);
    double v563 = (v561 / 0.029999999999999999);
    double v564 = ((v534 * v520) + v527);
    double v565 = (1.6000000000000001 * ((v555 * (v556 * (2.0 * v551))) / v554));
    double v566 = (v565 * v549);
    double v567 = ((-(v565 * v551)) - v558);
    double v568 = (v565 * v553);
    double v569 = (v566 / 0.029999999999999999);
    double v570 = (v568 / 0.029999999999999999);
    double v571 = ((v541 * v522) + v527);
    double v572 = (1.6000000000000001 * ((v555 * (v556 * (2.0 * v553))) / v554));
    double v573 = (v572 * v549);
    double v574 = (v572 * v551);
    double v575 = ((-(v572 * v553)) - v558);
    double v576 = (v573 / 0.029999999999999999);
    double v577 = (v574 / 0.029999999999999999);
    double v578 = ((v557 * v549) + v558);
    double v579 = z_x_N[(v477 + 12)];
    double v580 = (v579 - v548);
    double v581 = z_x_N[(v477 + 13)];
    double v582 = (v581 - v550);
    double v583 = z_x_N[(v477 + 14)];
    double v584 = (v583 - v552);
    double v585 = sqrt((((v580 * v580) + (v582 * v582)) + (v584 * v584)));
    double v586 = (0.0054999999999999997 / v585);
    double v587 = (0.5 / v585);
    double v588 = (1.6000000000000001 * ((v586 * (v587 * (2.0 * v580))) / v585));
    double v589 = (1.6000000000000001 * (1.0 - v586));
    double v590 = ((-(v588 * v580)) - v589);
    double v591 = (v588 * v582);
    double v592 = (v588 * v584);
    double v593 = (v591 / 0.029999999999999999);
    double v594 = (v592 / 0.029999999999999999);
    double v595 = ((v565 * v551) + v558);
    double v596 = (1.6000000000000001 * ((v586 * (v587 * (2.0 * v582))) / v585));
    double v597 = (v596 * v580);
    double v598 = ((-(v596 * v582)) - v589);
    double v599 = (v596 * v584);
    double v600 = (v597 / 0.029999999999999999);
    double v601 = (v599 / 0.029999999999999999);
    double v602 = ((v572 * v553) + v558);
    double v603 = (1.6000000000000001 * ((v586 * (v587 * (2.0 * v584))) / v585));
    double v604 = (v603 * v580);
    double v605 = (v603 * v582);
    double v606 = ((-(v603 * v584)) - v589);
    double v607 = (v604 / 0.029999999999999999);
    double v608 = (v605 / 0.029999999999999999);
    double v609 = ((v588 * v580) + v589);
    double v610 = z_x_N[(v477 + 15)];
    double v611 = (v610 - v579);
    double v612 = z_x_N[(v477 + 16)];
    double v613 = (v612 - v581);
    double v614 = z_x_N[(v477 + 17)];
    double v615 = (v614 - v583);
    double v616 = sqrt((((v611 * v611) + (v613 * v613)) + (v615 * v615)));
    double v617 = (0.0054999999999999997 / v616);
    double v618 = (0.5 / v616);
    double v619 = (1.6000000000000001 * ((v617 * (v618 * (2.0 * v611))) / v616));
    double v620 = (1.6000000000000001 * (1.0 - v617));
    double v621 = ((-(v619 * v611)) - v620);
    double v622 = (v619 * v613);
    double v623 = (v619 * v615);
    double v624 = (v622 / 0.029999999999999999);
    double v625 = (v623 / 0.029999999999999999);
    double v626 = ((v596 * v582) + v589);
    double v627 = (1.6000000000000001 * ((v617 * (v618 * (2.0 * v613))) / v616));
    double v628 = (v627 * v611);
    double v629 = ((-(v627 * v613)) - v620);
    double v630 = (v627 * v615);
    double v631 = (v628 / 0.029999999999999999);
    double v632 = (v630 / 0.029999999999999999);
    double v633 = ((v603 * v584) + v589);
    double v634 = (1.6000000000000001 * ((v617 * (v618 * (2.0 * v615))) / v616));
    double v635 = (v634 * v611);
    double v636 = (v634 * v613);
    double v637 = ((-(v634 * v615)) - v620);
    double v638 = (v635 / 0.029999999999999999);
    double v639 = (v636 / 0.029999999999999999);
    double v640 = ((v619 * v611) + v620);
    double v641 = (z_x_N[(v477 + 18)] - v610);
    double v642 = (z_x_N[(v477 + 19)] - v612);
    double v643 = (z_x_N[(v477 + 20)] - v614);
    double v644 = sqrt((((v641 * v641) + (v642 * v642)) + (v643 * v643)));
    double v645 = (0.0054999999999999997 / v644);
    double v646 = (0.5 / v644);
    double v647 = (1.6000000000000001 * ((v645 * (v646 * (2.0 * v641))) / v644));
    double v648 = (1.6000000000000001 * (1.0 - v645));
    double v649 = ((v627 * v613) + v620);
    double v650 = (1.6000000000000001 * ((v645 * (v646 * (2.0 * v642))) / v644));
    double v651 = ((v634 * v615) + v620);
    double v652 = (1.6000000000000001 * ((v645 * (v646 * (2.0 * v643))) / v644));
    *(double2*)(s47) = (double2){0.0, 0.0};
    *(double2*)(s47 + 2) = (double2){0.0, 0.0};
    *(double2*)(s47 + 4) = (double2){0.0, 0.0};
    *(double2*)(s47 + 6) = (double2){0.0, 0.0};
    *(double2*)(s47 + 8) = (double2){0.0, 0.0};
    *(double2*)(s47 + 10) = (double2){0.0, 0.0};
    *(double2*)(s47 + 12) = (double2){0.0, 0.0};
    *(double2*)(s47 + 14) = (double2){0.0, 0.0};
    *(double2*)(s47 + 16) = (double2){0.0, 0.0};
    *(double2*)(s47 + 18) = (double2){0.0, 0.0};
    *(double2*)(s47 + 20) = (double2){0.0, ((v492 - ((v496 * v479) + v497)) / 0.029999999999999999)};
    *(double2*)(s47 + 22) = (double2){(((-v498) - (v496 * v482)) / 0.029999999999999999), (((-v499) - (v496 * v485)) / 0.029999999999999999)};
    *(double2*)(s47 + 24) = (double2){(-(v492 / 0.029999999999999999)), v500};
    *(double2*)(s47 + 26) = (double2){v501, 0.0};
    *(double2*)(s47 + 28) = (double2){0.0, 0.0};
    *(double2*)(s47 + 30) = (double2){0.0, 0.0};
    *(double2*)(s47 + 32) = (double2){0.0, 0.0};
    *(double2*)(s47 + 34) = (double2){0.0, 0.0};
    *(double2*)(s47 + 36) = (double2){0.0, 0.0};
    *(double2*)(s47 + 38) = (double2){0.0, 0.0};
    *(double2*)(s47 + 40) = (double2){0.0, 0.0};
    *(double2*)(s47 + 42) = (double2){0.0, 0.0};
    *(double2*)(s47 + 44) = (double2){0.0, 0.0};
    *(double2*)(s47 + 46) = (double2){0.0, 0.0};
    *(double2*)(s47 + 48) = (double2){0.0, 0.0};
    *(double2*)(s47 + 50) = (double2){0.0, 0.0};
    *(double2*)(s47 + 52) = (double2){0.0, 0.0};
    *(double2*)(s47 + 54) = (double2){0.0, 0.0};
    *(double2*)(s47 + 56) = (double2){0.0, 0.0};
    *(double2*)(s47 + 58) = (double2){0.0, 0.0};
    *(double2*)(s47 + 60) = (double2){(((-v503) - (v504 * v479)) / 0.029999999999999999), ((v505 - ((v504 * v482) + v497)) / 0.029999999999999999)};
    *(double2*)(s47 + 62) = (double2){(((-v506) - (v504 * v485)) / 0.029999999999999999), v507};
    *(double2*)(s47 + 64) = (double2){(-(v505 / 0.029999999999999999)), v508};
    *(double2*)(s47 + 66) = (double2){0.0, 0.0};
    *(double2*)(s47 + 68) = (double2){0.0, 0.0};
    *(double2*)(s47 + 70) = (double2){0.0, 0.0};
    *(double2*)(s47 + 72) = (double2){0.0, 0.0};
    *(double2*)(s47 + 74) = (double2){0.0, 0.0};
    *(double2*)(s47 + 76) = (double2){0.0, 0.0};
    *(double2*)(s47 + 78) = (double2){0.0, 0.0};
    *(double2*)(s47 + 80) = (double2){0.0, 0.0};
    *(double2*)(s47 + 82) = (double2){0.0, 0.0};
    *(double2*)(s47 + 84) = (double2){0.0, 0.0};
    *(double2*)(s47 + 86) = (double2){0.0, 0.0};
    *(double2*)(s47 + 88) = (double2){0.0, 0.0};
    *(double2*)(s47 + 90) = (double2){0.0, 0.0};
    *(double2*)(s47 + 92) = (double2){0.0, 0.0};
    *(double2*)(s47 + 94) = (double2){0.0, 0.0};
    *(double2*)(s47 + 96) = (double2){0.0, 0.0};
    *(double2*)(s47 + 98) = (double2){0.0, (((-v510) - (v511 * v479)) / 0.029999999999999999)};
    *(double2*)(s47 + 100) = (double2){(((-v512) - (v511 * v482)) / 0.029999999999999999), ((v513 - ((v511 * v485) + v497)) / 0.029999999999999999)};
    *(double2*)(s47 + 102) = (double2){v514, v515};
    *(double2*)(s47 + 104) = (double2){(-(v513 / 0.029999999999999999)), 0.0};
    *(double2*)(s47 + 106) = (double2){0.0, 0.0};
    *(double2*)(s47 + 108) = (double2){0.0, 0.0};
    *(double2*)(s47 + 110) = (double2){0.0, 0.0};
    *(double2*)(s47 + 112) = (double2){0.0, 0.0};
    *(double2*)(s47 + 114) = (double2){0.0, 0.0};
    *(double2*)(s47 + 116) = (double2){0.0, 0.0};
    *(double2*)(s47 + 118) = (double2){0.0, 0.0};
    *(double2*)(s47 + 120) = (double2){0.0, 0.0};
    *(double2*)(s47 + 122) = (double2){0.0, 0.0};
    *(double2*)(s47 + 124) = (double2){0.0, 0.0};
    *(double2*)(s47 + 126) = (double2){0.0, 0.0};
    *(double2*)(s47 + 128) = (double2){0.0, 0.0};
    *(double2*)(s47 + 130) = (double2){0.0, 0.0};
    *(double2*)(s47 + 132) = (double2){0.0, 0.0};
    *(double2*)(s47 + 134) = (double2){0.0, 0.0};
    *(double2*)(s47 + 136) = (double2){0.0, 0.0};
    *(double2*)(s47 + 138) = (double2){(v516 / 0.029999999999999999), v500};
    *(double2*)(s47 + 140) = (double2){v501, ((v528 - v516) / 0.029999999999999999)};
    *(double2*)(s47 + 142) = (double2){(((-v529) - v498) / 0.029999999999999999), (((-v530) - v499) / 0.029999999999999999)};
    *(double2*)(s47 + 144) = (double2){(-(v528 / 0.029999999999999999)), v531};
    *(double2*)(s47 + 146) = (double2){v532, 0.0};
    *(double2*)(s47 + 148) = (double2){0.0, 0.0};
    *(double2*)(s47 + 150) = (double2){0.0, 0.0};
    *(double2*)(s47 + 152) = (double2){0.0, 0.0};
    *(double2*)(s47 + 154) = (double2){0.0, 0.0};
    *(double2*)(s47 + 156) = (double2){0.0, 0.0};
    *(double2*)(s47 + 158) = (double2){0.0, 0.0};
    *(double2*)(s47 + 160) = (double2){0.0, 0.0};
    *(double2*)(s47 + 162) = (double2){0.0, 0.0};
    *(double2*)(s47 + 164) = (double2){0.0, 0.0};
    *(double2*)(s47 + 166) = (double2){0.0, 0.0};
    *(double2*)(s47 + 168) = (double2){0.0, 0.0};
    *(double2*)(s47 + 170) = (double2){0.0, 0.0};
    *(double2*)(s47 + 172) = (double2){0.0, 0.0};
    *(double2*)(s47 + 174) = (double2){0.0, 0.0};
    *(double2*)(s47 + 176) = (double2){0.0, v507};
    *(double2*)(s47 + 178) = (double2){(v533 / 0.029999999999999999), v508};
    *(double2*)(s47 + 180) = (double2){(((-v535) - v503) / 0.029999999999999999), ((v536 - v533) / 0.029999999999999999)};
    *(double2*)(s47 + 182) = (double2){(((-v537) - v506) / 0.029999999999999999), v538};
    *(double2*)(s47 + 184) = (double2){(-(v536 / 0.029999999999999999)), v539};
    *(double2*)(s47 + 186) = (double2){0.0, 0.0};
    *(double2*)(s47 + 188) = (double2){0.0, 0.0};
    *(double2*)(s47 + 190) = (double2){0.0, 0.0};
    *(double2*)(s47 + 192) = (double2){0.0, 0.0};
    *(double2*)(s47 + 194) = (double2){0.0, 0.0};
    *(double2*)(s47 + 196) = (double2){0.0, 0.0};
    *(double2*)(s47 + 198) = (double2){0.0, 0.0};
    *(double2*)(s47 + 200) = (double2){0.0, 0.0};
    *(double2*)(s47 + 202) = (double2){0.0, 0.0};
    *(double2*)(s47 + 204) = (double2){0.0, 0.0};
    *(double2*)(s47 + 206) = (double2){0.0, 0.0};
    *(double2*)(s47 + 208) = (double2){0.0, 0.0};
    *(double2*)(s47 + 210) = (double2){0.0, 0.0};
    *(double2*)(s47 + 212) = (double2){0.0, 0.0};
    *(double2*)(s47 + 214) = (double2){0.0, 0.0};
    *(double2*)(s47 + 216) = (double2){v514, v515};
    *(double2*)(s47 + 218) = (double2){(v540 / 0.029999999999999999), (((-v542) - v510) / 0.029999999999999999)};
    *(double2*)(s47 + 220) = (double2){(((-v543) - v512) / 0.029999999999999999), ((v544 - v540) / 0.029999999999999999)};
    *(double2*)(s47 + 222) = (double2){v545, v546};
    *(double2*)(s47 + 224) = (double2){(-(v544 / 0.029999999999999999)), 0.0};
    *(double2*)(s47 + 226) = (double2){0.0, 0.0};
    *(double2*)(s47 + 228) = (double2){0.0, 0.0};
    *(double2*)(s47 + 230) = (double2){0.0, 0.0};
    *(double2*)(s47 + 232) = (double2){0.0, 0.0};
    *(double2*)(s47 + 234) = (double2){0.0, 0.0};
    *(double2*)(s47 + 236) = (double2){0.0, 0.0};
    *(double2*)(s47 + 238) = (double2){0.0, 0.0};
    *(double2*)(s47 + 240) = (double2){0.0, 0.0};
    *(double2*)(s47 + 242) = (double2){0.0, 0.0};
    *(double2*)(s47 + 244) = (double2){0.0, 0.0};
    *(double2*)(s47 + 246) = (double2){0.0, 0.0};
    *(double2*)(s47 + 248) = (double2){0.0, 0.0};
    *(double2*)(s47 + 250) = (double2){0.0, 0.0};
    *(double2*)(s47 + 252) = (double2){0.0, 0.0};
    *(double2*)(s47 + 254) = (double2){0.0, 0.0};
    *(double2*)(s47 + 256) = (double2){0.0, 0.0};
    *(double2*)(s47 + 258) = (double2){(v547 / 0.029999999999999999), v531};
    *(double2*)(s47 + 260) = (double2){v532, ((v559 - v547) / 0.029999999999999999)};
    *(double2*)(s47 + 262) = (double2){(((-v560) - v529) / 0.029999999999999999), (((-v561) - v530) / 0.029999999999999999)};
    *(double2*)(s47 + 264) = (double2){(-(v559 / 0.029999999999999999)), v562};
    *(double2*)(s47 + 266) = (double2){v563, 0.0};
    *(double2*)(s47 + 268) = (double2){0.0, 0.0};
    *(double2*)(s47 + 270) = (double2){0.0, 0.0};
    *(double2*)(s47 + 272) = (double2){0.0, 0.0};
    *(double2*)(s47 + 274) = (double2){0.0, 0.0};
    *(double2*)(s47 + 276) = (double2){0.0, 0.0};
    *(double2*)(s47 + 278) = (double2){0.0, 0.0};
    *(double2*)(s47 + 280) = (double2){0.0, 0.0};
    *(double2*)(s47 + 282) = (double2){0.0, 0.0};
    *(double2*)(s47 + 284) = (double2){0.0, 0.0};
    *(double2*)(s47 + 286) = (double2){0.0, 0.0};
    *(double2*)(s47 + 288) = (double2){0.0, 0.0};
    *(double2*)(s47 + 290) = (double2){0.0, 0.0};
    *(double2*)(s47 + 292) = (double2){0.0, 0.0};
    *(double2*)(s47 + 294) = (double2){0.0, 0.0};
    *(double2*)(s47 + 296) = (double2){0.0, v538};
    *(double2*)(s47 + 298) = (double2){(v564 / 0.029999999999999999), v539};
    *(double2*)(s47 + 300) = (double2){(((-v566) - v535) / 0.029999999999999999), ((v567 - v564) / 0.029999999999999999)};
    *(double2*)(s47 + 302) = (double2){(((-v568) - v537) / 0.029999999999999999), v569};
    *(double2*)(s47 + 304) = (double2){(-(v567 / 0.029999999999999999)), v570};
    *(double2*)(s47 + 306) = (double2){0.0, 0.0};
    *(double2*)(s47 + 308) = (double2){0.0, 0.0};
    *(double2*)(s47 + 310) = (double2){0.0, 0.0};
    *(double2*)(s47 + 312) = (double2){0.0, 0.0};
    *(double2*)(s47 + 314) = (double2){0.0, 0.0};
    *(double2*)(s47 + 316) = (double2){0.0, 0.0};
    *(double2*)(s47 + 318) = (double2){0.0, 0.0};
    *(double2*)(s47 + 320) = (double2){0.0, 0.0};
    *(double2*)(s47 + 322) = (double2){0.0, 0.0};
    *(double2*)(s47 + 324) = (double2){0.0, 0.0};
    *(double2*)(s47 + 326) = (double2){0.0, 0.0};
    *(double2*)(s47 + 328) = (double2){0.0, 0.0};
    *(double2*)(s47 + 330) = (double2){0.0, 0.0};
    *(double2*)(s47 + 332) = (double2){0.0, 0.0};
    *(double2*)(s47 + 334) = (double2){0.0, 0.0};
    *(double2*)(s47 + 336) = (double2){v545, v546};
    *(double2*)(s47 + 338) = (double2){(v571 / 0.029999999999999999), (((-v573) - v542) / 0.029999999999999999)};
    *(double2*)(s47 + 340) = (double2){(((-v574) - v543) / 0.029999999999999999), ((v575 - v571) / 0.029999999999999999)};
    *(double2*)(s47 + 342) = (double2){v576, v577};
    *(double2*)(s47 + 344) = (double2){(-(v575 / 0.029999999999999999)), 0.0};
    *(double2*)(s47 + 346) = (double2){0.0, 0.0};
    *(double2*)(s47 + 348) = (double2){0.0, 0.0};
    *(double2*)(s47 + 350) = (double2){0.0, 0.0};
    *(double2*)(s47 + 352) = (double2){0.0, 0.0};
    *(double2*)(s47 + 354) = (double2){0.0, 0.0};
    *(double2*)(s47 + 356) = (double2){0.0, 0.0};
    *(double2*)(s47 + 358) = (double2){0.0, 0.0};
    *(double2*)(s47 + 360) = (double2){0.0, 0.0};
    *(double2*)(s47 + 362) = (double2){0.0, 0.0};
    *(double2*)(s47 + 364) = (double2){0.0, 0.0};
    *(double2*)(s47 + 366) = (double2){0.0, 0.0};
    *(double2*)(s47 + 368) = (double2){0.0, 0.0};
    *(double2*)(s47 + 370) = (double2){0.0, 0.0};
    *(double2*)(s47 + 372) = (double2){0.0, 0.0};
    *(double2*)(s47 + 374) = (double2){0.0, 0.0};
    *(double2*)(s47 + 376) = (double2){0.0, 0.0};
    *(double2*)(s47 + 378) = (double2){(v578 / 0.029999999999999999), v562};
    *(double2*)(s47 + 380) = (double2){v563, ((v590 - v578) / 0.029999999999999999)};
    *(double2*)(s47 + 382) = (double2){(((-v591) - v560) / 0.029999999999999999), (((-v592) - v561) / 0.029999999999999999)};
    *(double2*)(s47 + 384) = (double2){(-(v590 / 0.029999999999999999)), v593};
    *(double2*)(s47 + 386) = (double2){v594, 0.0};
    *(double2*)(s47 + 388) = (double2){0.0, 0.0};
    *(double2*)(s47 + 390) = (double2){0.0, 0.0};
    *(double2*)(s47 + 392) = (double2){0.0, 0.0};
    *(double2*)(s47 + 394) = (double2){0.0, 0.0};
    *(double2*)(s47 + 396) = (double2){0.0, 0.0};
    *(double2*)(s47 + 398) = (double2){0.0, 0.0};
    *(double2*)(s47 + 400) = (double2){0.0, 0.0};
    *(double2*)(s47 + 402) = (double2){0.0, 0.0};
    *(double2*)(s47 + 404) = (double2){0.0, 0.0};
    *(double2*)(s47 + 406) = (double2){0.0, 0.0};
    *(double2*)(s47 + 408) = (double2){0.0, 0.0};
    *(double2*)(s47 + 410) = (double2){0.0, 0.0};
    *(double2*)(s47 + 412) = (double2){0.0, 0.0};
    *(double2*)(s47 + 414) = (double2){0.0, 0.0};
    *(double2*)(s47 + 416) = (double2){0.0, v569};
    *(double2*)(s47 + 418) = (double2){(v595 / 0.029999999999999999), v570};
    *(double2*)(s47 + 420) = (double2){(((-v597) - v566) / 0.029999999999999999), ((v598 - v595) / 0.029999999999999999)};
    *(double2*)(s47 + 422) = (double2){(((-v599) - v568) / 0.029999999999999999), v600};
    *(double2*)(s47 + 424) = (double2){(-(v598 / 0.029999999999999999)), v601};
    *(double2*)(s47 + 426) = (double2){0.0, 0.0};
    *(double2*)(s47 + 428) = (double2){0.0, 0.0};
    *(double2*)(s47 + 430) = (double2){0.0, 0.0};
    *(double2*)(s47 + 432) = (double2){0.0, 0.0};
    *(double2*)(s47 + 434) = (double2){0.0, 0.0};
    *(double2*)(s47 + 436) = (double2){0.0, 0.0};
    *(double2*)(s47 + 438) = (double2){0.0, 0.0};
    *(double2*)(s47 + 440) = (double2){0.0, 0.0};
    *(double2*)(s47 + 442) = (double2){0.0, 0.0};
    *(double2*)(s47 + 444) = (double2){0.0, 0.0};
    *(double2*)(s47 + 446) = (double2){0.0, 0.0};
    *(double2*)(s47 + 448) = (double2){0.0, 0.0};
    *(double2*)(s47 + 450) = (double2){0.0, 0.0};
    *(double2*)(s47 + 452) = (double2){0.0, 0.0};
    *(double2*)(s47 + 454) = (double2){0.0, 0.0};
    *(double2*)(s47 + 456) = (double2){v576, v577};
    *(double2*)(s47 + 458) = (double2){(v602 / 0.029999999999999999), (((-v604) - v573) / 0.029999999999999999)};
    *(double2*)(s47 + 460) = (double2){(((-v605) - v574) / 0.029999999999999999), ((v606 - v602) / 0.029999999999999999)};
    *(double2*)(s47 + 462) = (double2){v607, v608};
    *(double2*)(s47 + 464) = (double2){(-(v606 / 0.029999999999999999)), 0.0};
    *(double2*)(s47 + 466) = (double2){0.0, 0.0};
    *(double2*)(s47 + 468) = (double2){0.0, 0.0};
    *(double2*)(s47 + 470) = (double2){0.0, 0.0};
    *(double2*)(s47 + 472) = (double2){0.0, 0.0};
    *(double2*)(s47 + 474) = (double2){0.0, 0.0};
    *(double2*)(s47 + 476) = (double2){0.0, 0.0};
    *(double2*)(s47 + 478) = (double2){0.0, 0.0};
    *(double2*)(s47 + 480) = (double2){0.0, 0.0};
    *(double2*)(s47 + 482) = (double2){0.0, 0.0};
    *(double2*)(s47 + 484) = (double2){0.0, 0.0};
    *(double2*)(s47 + 486) = (double2){0.0, 0.0};
    *(double2*)(s47 + 488) = (double2){0.0, 0.0};
    *(double2*)(s47 + 490) = (double2){0.0, 0.0};
    *(double2*)(s47 + 492) = (double2){0.0, 0.0};
    *(double2*)(s47 + 494) = (double2){0.0, 0.0};
    *(double2*)(s47 + 496) = (double2){0.0, 0.0};
    *(double2*)(s47 + 498) = (double2){(v609 / 0.029999999999999999), v593};
    *(double2*)(s47 + 500) = (double2){v594, ((v621 - v609) / 0.029999999999999999)};
    *(double2*)(s47 + 502) = (double2){(((-v622) - v591) / 0.029999999999999999), (((-v623) - v592) / 0.029999999999999999)};
    *(double2*)(s47 + 504) = (double2){(-(v621 / 0.029999999999999999)), v624};
    *(double2*)(s47 + 506) = (double2){v625, 0.0};
    *(double2*)(s47 + 508) = (double2){0.0, 0.0};
    *(double2*)(s47 + 510) = (double2){0.0, 0.0};
    *(double2*)(s47 + 512) = (double2){0.0, 0.0};
    *(double2*)(s47 + 514) = (double2){0.0, 0.0};
    *(double2*)(s47 + 516) = (double2){0.0, 0.0};
    *(double2*)(s47 + 518) = (double2){0.0, 0.0};
    *(double2*)(s47 + 520) = (double2){0.0, 0.0};
    *(double2*)(s47 + 522) = (double2){0.0, 0.0};
    *(double2*)(s47 + 524) = (double2){0.0, 0.0};
    *(double2*)(s47 + 526) = (double2){0.0, 0.0};
    *(double2*)(s47 + 528) = (double2){0.0, 0.0};
    *(double2*)(s47 + 530) = (double2){0.0, 0.0};
    *(double2*)(s47 + 532) = (double2){0.0, 0.0};
    *(double2*)(s47 + 534) = (double2){0.0, 0.0};
    *(double2*)(s47 + 536) = (double2){0.0, v600};
    *(double2*)(s47 + 538) = (double2){(v626 / 0.029999999999999999), v601};
    *(double2*)(s47 + 540) = (double2){(((-v628) - v597) / 0.029999999999999999), ((v629 - v626) / 0.029999999999999999)};
    *(double2*)(s47 + 542) = (double2){(((-v630) - v599) / 0.029999999999999999), v631};
    *(double2*)(s47 + 544) = (double2){(-(v629 / 0.029999999999999999)), v632};
    *(double2*)(s47 + 546) = (double2){0.0, 0.0};
    *(double2*)(s47 + 548) = (double2){0.0, 0.0};
    *(double2*)(s47 + 550) = (double2){0.0, 0.0};
    *(double2*)(s47 + 552) = (double2){0.0, 0.0};
    *(double2*)(s47 + 554) = (double2){0.0, 0.0};
    *(double2*)(s47 + 556) = (double2){0.0, 0.0};
    *(double2*)(s47 + 558) = (double2){0.0, 0.0};
    *(double2*)(s47 + 560) = (double2){0.0, 0.0};
    *(double2*)(s47 + 562) = (double2){0.0, 0.0};
    *(double2*)(s47 + 564) = (double2){0.0, 0.0};
    *(double2*)(s47 + 566) = (double2){0.0, 0.0};
    *(double2*)(s47 + 568) = (double2){0.0, 0.0};
    *(double2*)(s47 + 570) = (double2){0.0, 0.0};
    *(double2*)(s47 + 572) = (double2){0.0, 0.0};
    *(double2*)(s47 + 574) = (double2){0.0, 0.0};
    *(double2*)(s47 + 576) = (double2){v607, v608};
    *(double2*)(s47 + 578) = (double2){(v633 / 0.029999999999999999), (((-v635) - v604) / 0.029999999999999999)};
    *(double2*)(s47 + 580) = (double2){(((-v636) - v605) / 0.029999999999999999), ((v637 - v633) / 0.029999999999999999)};
    *(double2*)(s47 + 582) = (double2){v638, v639};
    *(double2*)(s47 + 584) = (double2){(-(v637 / 0.029999999999999999)), 0.0};
    *(double2*)(s47 + 586) = (double2){0.0, 0.0};
    *(double2*)(s47 + 588) = (double2){0.0, 0.0};
    *(double2*)(s47 + 590) = (double2){0.0, 0.0};
    *(double2*)(s47 + 592) = (double2){0.0, 0.0};
    *(double2*)(s47 + 594) = (double2){0.0, 0.0};
    *(double2*)(s47 + 596) = (double2){0.0, 0.0};
    *(double2*)(s47 + 598) = (double2){0.0, 0.0};
    *(double2*)(s47 + 600) = (double2){0.0, 0.0};
    *(double2*)(s47 + 602) = (double2){0.0, 0.0};
    *(double2*)(s47 + 604) = (double2){0.0, 0.0};
    *(double2*)(s47 + 606) = (double2){0.0, 0.0};
    *(double2*)(s47 + 608) = (double2){0.0, 0.0};
    *(double2*)(s47 + 610) = (double2){0.0, 0.0};
    *(double2*)(s47 + 612) = (double2){0.0, 0.0};
    *(double2*)(s47 + 614) = (double2){0.0, 0.0};
    *(double2*)(s47 + 616) = (double2){0.0, 0.0};
    *(double2*)(s47 + 618) = (double2){(v640 / 0.029999999999999999), v624};
    *(double2*)(s47 + 620) = (double2){v625, ((((-(v647 * v641)) - v648) - v640) / 0.029999999999999999)};
    *(double2*)(s47 + 622) = (double2){(((-(v647 * v642)) - v622) / 0.029999999999999999), (((-(v647 * v643)) - v623) / 0.029999999999999999)};
    *(double2*)(s47 + 624) = (double2){0.0, 0.0};
    *(double2*)(s47 + 626) = (double2){0.0, 0.0};
    *(double2*)(s47 + 628) = (double2){0.0, 0.0};
    *(double2*)(s47 + 630) = (double2){0.0, 0.0};
    *(double2*)(s47 + 632) = (double2){0.0, 0.0};
    *(double2*)(s47 + 634) = (double2){0.0, 0.0};
    *(double2*)(s47 + 636) = (double2){0.0, 0.0};
    *(double2*)(s47 + 638) = (double2){0.0, 0.0};
    *(double2*)(s47 + 640) = (double2){0.0, 0.0};
    *(double2*)(s47 + 642) = (double2){0.0, 0.0};
    *(double2*)(s47 + 644) = (double2){0.0, 0.0};
    *(double2*)(s47 + 646) = (double2){0.0, 0.0};
    *(double2*)(s47 + 648) = (double2){0.0, 0.0};
    *(double2*)(s47 + 650) = (double2){0.0, 0.0};
    *(double2*)(s47 + 652) = (double2){0.0, 0.0};
    *(double2*)(s47 + 654) = (double2){0.0, 0.0};
    *(double2*)(s47 + 656) = (double2){0.0, v631};
    *(double2*)(s47 + 658) = (double2){(v649 / 0.029999999999999999), v632};
    *(double2*)(s47 + 660) = (double2){(((-(v650 * v641)) - v628) / 0.029999999999999999), ((((-(v650 * v642)) - v648) - v649) / 0.029999999999999999)};
    *(double2*)(s47 + 662) = (double2){(((-(v650 * v643)) - v630) / 0.029999999999999999), 0.0};
    *(double2*)(s47 + 664) = (double2){0.0, 0.0};
    *(double2*)(s47 + 666) = (double2){0.0, 0.0};
    *(double2*)(s47 + 668) = (double2){0.0, 0.0};
    *(double2*)(s47 + 670) = (double2){0.0, 0.0};
    *(double2*)(s47 + 672) = (double2){0.0, 0.0};
    *(double2*)(s47 + 674) = (double2){0.0, 0.0};
    *(double2*)(s47 + 676) = (double2){0.0, 0.0};
    *(double2*)(s47 + 678) = (double2){0.0, 0.0};
    *(double2*)(s47 + 680) = (double2){0.0, 0.0};
    *(double2*)(s47 + 682) = (double2){0.0, 0.0};
    *(double2*)(s47 + 684) = (double2){0.0, 0.0};
    *(double2*)(s47 + 686) = (double2){0.0, 0.0};
    *(double2*)(s47 + 688) = (double2){0.0, 0.0};
    *(double2*)(s47 + 690) = (double2){0.0, 0.0};
    *(double2*)(s47 + 692) = (double2){0.0, 0.0};
    *(double2*)(s47 + 694) = (double2){0.0, 0.0};
    *(double2*)(s47 + 696) = (double2){v638, v639};
    *(double2*)(s47 + 698) = (double2){(v651 / 0.029999999999999999), (((-(v652 * v641)) - v635) / 0.029999999999999999)};
    *(double2*)(s47 + 700) = (double2){(((-(v652 * v642)) - v636) / 0.029999999999999999), ((((-(v652 * v643)) - v648) - v651) / 0.029999999999999999)};
    *(double2*)(s47 + 702) = (double2){0.0, 0.0};
    *(double2*)(s47 + 704) = (double2){0.0, 0.0};
    *(double2*)(s47 + 706) = (double2){0.0, 0.0};
    *(double2*)(s47 + 708) = (double2){0.0, 0.0};
    *(double2*)(s47 + 710) = (double2){0.0, 0.0};
    *(double2*)(s47 + 712) = (double2){0.0, 0.0};
    *(double2*)(s47 + 714) = (double2){0.0, 0.0};
    *(double2*)(s47 + 716) = (double2){0.0, 0.0};
    *(double2*)(s47 + 718) = (double2){0.0, 0.0};
    *(double2*)(s47 + 720) = (double2){0.0, 0.0};
    *(double2*)(s47 + 722) = (double2){0.0, 0.0};
    *(double2*)(s47 + 724) = (double2){0.0, 0.0};
    *(double2*)(s47 + 726) = (double2){0.0, 0.0};
    *(double2*)(s47 + 728) = (double2){0.0, 0.0};
    *(double2*)(s47 + 730) = (double2){0.0, 0.0};
    *(double2*)(s47 + 732) = (double2){0.0, 0.0};
    *(double2*)(s47 + 734) = (double2){0.0, 0.0};
    *(double2*)(s47 + 736) = (double2){0.0, 0.0};
    *(double2*)(s47 + 738) = (double2){(((v647 * v641) + v648) / 0.029999999999999999), ((v647 * v642) / 0.029999999999999999)};
    *(double2*)(s47 + 740) = (double2){((v647 * v643) / 0.029999999999999999), 0.0};
    *(double2*)(s47 + 742) = (double2){0.0, 0.0};
    *(double2*)(s47 + 744) = (double2){0.0, 0.0};
    *(double2*)(s47 + 746) = (double2){0.0, 0.0};
    *(double2*)(s47 + 748) = (double2){0.0, 0.0};
    *(double2*)(s47 + 750) = (double2){0.0, 0.0};
    *(double2*)(s47 + 752) = (double2){0.0, 0.0};
    *(double2*)(s47 + 754) = (double2){0.0, 0.0};
    *(double2*)(s47 + 756) = (double2){0.0, 0.0};
    *(double2*)(s47 + 758) = (double2){0.0, 0.0};
    *(double2*)(s47 + 760) = (double2){0.0, 0.0};
    *(double2*)(s47 + 762) = (double2){0.0, 0.0};
    *(double2*)(s47 + 764) = (double2){0.0, 0.0};
    *(double2*)(s47 + 766) = (double2){0.0, 0.0};
    *(double2*)(s47 + 768) = (double2){0.0, 0.0};
    *(double2*)(s47 + 770) = (double2){0.0, 0.0};
    *(double2*)(s47 + 772) = (double2){0.0, 0.0};
    *(double2*)(s47 + 774) = (double2){0.0, 0.0};
    *(double2*)(s47 + 776) = (double2){0.0, ((v650 * v641) / 0.029999999999999999)};
    *(double2*)(s47 + 778) = (double2){(((v650 * v642) + v648) / 0.029999999999999999), ((v650 * v643) / 0.029999999999999999)};
    *(double2*)(s47 + 780) = (double2){0.0, 0.0};
    *(double2*)(s47 + 782) = (double2){0.0, 0.0};
    *(double2*)(s47 + 784) = (double2){0.0, 0.0};
    *(double2*)(s47 + 786) = (double2){0.0, 0.0};
    *(double2*)(s47 + 788) = (double2){0.0, 0.0};
    *(double2*)(s47 + 790) = (double2){0.0, 0.0};
    *(double2*)(s47 + 792) = (double2){0.0, 0.0};
    *(double2*)(s47 + 794) = (double2){0.0, 0.0};
    *(double2*)(s47 + 796) = (double2){0.0, 0.0};
    *(double2*)(s47 + 798) = (double2){0.0, 0.0};
    *(double2*)(s47 + 800) = (double2){0.0, 0.0};
    *(double2*)(s47 + 802) = (double2){0.0, 0.0};
    *(double2*)(s47 + 804) = (double2){0.0, 0.0};
    *(double2*)(s47 + 806) = (double2){0.0, 0.0};
    *(double2*)(s47 + 808) = (double2){0.0, 0.0};
    *(double2*)(s47 + 810) = (double2){0.0, 0.0};
    *(double2*)(s47 + 812) = (double2){0.0, 0.0};
    *(double2*)(s47 + 814) = (double2){0.0, 0.0};
    *(double2*)(s47 + 816) = (double2){((v652 * v641) / 0.029999999999999999), ((v652 * v642) / 0.029999999999999999)};
    *(double2*)(s47 + 818) = (double2){(((v652 * v643) + v648) / 0.029999999999999999), 1.0};
    *(double2*)(s47 + 820) = (double2){0.0, 0.0};
    *(double2*)(s47 + 822) = (double2){0.0, 0.0};
    *(double2*)(s47 + 824) = (double2){0.0, 0.0};
    *(double2*)(s47 + 826) = (double2){0.0, 0.0};
    *(double2*)(s47 + 828) = (double2){0.0, 0.0};
    *(double2*)(s47 + 830) = (double2){0.0, 0.0};
    *(double2*)(s47 + 832) = (double2){0.0, 0.0};
    *(double2*)(s47 + 834) = (double2){0.0, 0.0};
    *(double2*)(s47 + 836) = (double2){0.0, 0.0};
    *(double2*)(s47 + 838) = (double2){0.0, 0.0};
    *(double2*)(s47 + 840) = (double2){0.0, 0.0};
    *(double2*)(s47 + 842) = (double2){0.0, 0.0};
    *(double2*)(s47 + 844) = (double2){0.0, 0.0};
    *(double2*)(s47 + 846) = (double2){0.0, 0.0};
    *(double2*)(s47 + 848) = (double2){0.0, 0.0};
    *(double2*)(s47 + 850) = (double2){0.0, 0.0};
    *(double2*)(s47 + 852) = (double2){0.0, 0.0};
    *(double2*)(s47 + 854) = (double2){0.0, 0.0};
    *(double2*)(s47 + 856) = (double2){0.0, 0.0};
    *(double2*)(s47 + 858) = (double2){0.0, 1.0};
    *(double2*)(s47 + 860) = (double2){0.0, 0.0};
    *(double2*)(s47 + 862) = (double2){0.0, 0.0};
    *(double2*)(s47 + 864) = (double2){0.0, 0.0};
    *(double2*)(s47 + 866) = (double2){0.0, 0.0};
    *(double2*)(s47 + 868) = (double2){0.0, 0.0};
    *(double2*)(s47 + 870) = (double2){0.0, 0.0};
    *(double2*)(s47 + 872) = (double2){0.0, 0.0};
    *(double2*)(s47 + 874) = (double2){0.0, 0.0};
    *(double2*)(s47 + 876) = (double2){0.0, 0.0};
    *(double2*)(s47 + 878) = (double2){0.0, 0.0};
    *(double2*)(s47 + 880) = (double2){0.0, 0.0};
    *(double2*)(s47 + 882) = (double2){0.0, 0.0};
    *(double2*)(s47 + 884) = (double2){0.0, 0.0};
    *(double2*)(s47 + 886) = (double2){0.0, 0.0};
    *(double2*)(s47 + 888) = (double2){0.0, 0.0};
    *(double2*)(s47 + 890) = (double2){0.0, 0.0};
    *(double2*)(s47 + 892) = (double2){0.0, 0.0};
    *(double2*)(s47 + 894) = (double2){0.0, 0.0};
    *(double2*)(s47 + 896) = (double2){0.0, 0.0};
    *(double2*)(s47 + 898) = (double2){0.0, 1.0};
    *(double2*)(s47 + 900) = (double2){0.0, 0.0};
    *(double2*)(s47 + 902) = (double2){0.0, 0.0};
    *(double2*)(s47 + 904) = (double2){0.0, 0.0};
    *(double2*)(s47 + 906) = (double2){0.0, 0.0};
    *(double2*)(s47 + 908) = (double2){0.0, 0.0};
    *(double2*)(s47 + 910) = (double2){0.0, 0.0};
    *(double2*)(s47 + 912) = (double2){0.0, 0.0};
    *(double2*)(s47 + 914) = (double2){0.0, 0.0};
    *(double2*)(s47 + 916) = (double2){0.0, 0.0};
    *(double2*)(s47 + 918) = (double2){0.0, 0.0};
    *(double2*)(s47 + 920) = (double2){0.0, 0.0};
    *(double2*)(s47 + 922) = (double2){0.0, 0.0};
    *(double2*)(s47 + 924) = (double2){0.0, 0.0};
    *(double2*)(s47 + 926) = (double2){0.0, 0.0};
    *(double2*)(s47 + 928) = (double2){0.0, 0.0};
    *(double2*)(s47 + 930) = (double2){0.0, 0.0};
    *(double2*)(s47 + 932) = (double2){0.0, 0.0};
    *(double2*)(s47 + 934) = (double2){0.0, 0.0};
    *(double2*)(s47 + 936) = (double2){0.0, 0.0};
    *(double2*)(s47 + 938) = (double2){0.0, 1.0};
    *(double2*)(s47 + 940) = (double2){0.0, 0.0};
    *(double2*)(s47 + 942) = (double2){0.0, 0.0};
    *(double2*)(s47 + 944) = (double2){0.0, 0.0};
    *(double2*)(s47 + 946) = (double2){0.0, 0.0};
    *(double2*)(s47 + 948) = (double2){0.0, 0.0};
    *(double2*)(s47 + 950) = (double2){0.0, 0.0};
    *(double2*)(s47 + 952) = (double2){0.0, 0.0};
    *(double2*)(s47 + 954) = (double2){0.0, 0.0};
    *(double2*)(s47 + 956) = (double2){0.0, 0.0};
    *(double2*)(s47 + 958) = (double2){0.0, 0.0};
    *(double2*)(s47 + 960) = (double2){0.0, 0.0};
    *(double2*)(s47 + 962) = (double2){0.0, 0.0};
    *(double2*)(s47 + 964) = (double2){0.0, 0.0};
    *(double2*)(s47 + 966) = (double2){0.0, 0.0};
    *(double2*)(s47 + 968) = (double2){0.0, 0.0};
    *(double2*)(s47 + 970) = (double2){0.0, 0.0};
    *(double2*)(s47 + 972) = (double2){0.0, 0.0};
    *(double2*)(s47 + 974) = (double2){0.0, 0.0};
    *(double2*)(s47 + 976) = (double2){0.0, 0.0};
    *(double2*)(s47 + 978) = (double2){0.0, 1.0};
    *(double2*)(s47 + 980) = (double2){0.0, 0.0};
    *(double2*)(s47 + 982) = (double2){0.0, 0.0};
    *(double2*)(s47 + 984) = (double2){0.0, 0.0};
    *(double2*)(s47 + 986) = (double2){0.0, 0.0};
    *(double2*)(s47 + 988) = (double2){0.0, 0.0};
    *(double2*)(s47 + 990) = (double2){0.0, 0.0};
    *(double2*)(s47 + 992) = (double2){0.0, 0.0};
    *(double2*)(s47 + 994) = (double2){0.0, 0.0};
    *(double2*)(s47 + 996) = (double2){0.0, 0.0};
    *(double2*)(s47 + 998) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1000) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1002) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1004) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1006) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1008) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1010) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1012) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1014) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1016) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1018) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1020) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1022) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1024) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1026) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1028) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1030) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1032) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1034) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1036) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1038) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1040) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1042) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1044) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1046) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1048) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1050) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1052) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1054) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1056) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1058) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1060) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1062) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1064) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1066) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1068) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1070) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1072) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1074) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1076) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1078) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1080) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1082) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1084) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1086) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1088) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1090) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1092) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1094) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1096) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1098) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1100) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1102) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1104) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1106) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1108) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1110) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1112) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1114) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1116) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1118) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1120) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1122) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1124) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1126) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1128) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1130) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1132) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1134) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1136) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1138) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1140) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1142) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1144) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1146) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1148) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1150) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1152) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1154) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1156) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1158) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1160) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1162) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1164) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1166) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1168) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1170) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1172) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1174) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1176) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1178) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1180) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1182) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1184) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1186) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1188) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1190) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1192) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1194) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1196) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1198) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1200) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1202) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1204) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1206) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1208) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1210) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1212) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1214) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1216) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1218) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1220) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1222) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1224) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1226) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1228) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1230) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1232) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1234) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1236) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1238) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1240) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1242) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1244) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1246) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1248) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1250) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1252) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1254) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1256) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1258) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1260) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1262) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1264) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1266) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1268) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1270) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1272) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1274) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1276) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1278) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1280) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1282) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1284) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1286) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1288) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1290) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1292) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1294) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1296) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1298) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1300) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1302) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1304) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1306) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1308) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1310) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1312) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1314) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1316) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1318) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1320) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1322) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1324) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1326) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1328) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1330) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1332) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1334) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1336) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1338) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1340) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1342) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1344) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1346) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1348) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1350) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1352) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1354) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1356) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1358) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1360) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1362) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1364) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1366) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1368) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1370) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1372) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1374) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1376) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1378) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1380) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1382) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1384) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1386) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1388) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1390) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1392) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1394) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1396) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1398) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1400) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1402) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1404) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1406) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1408) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1410) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1412) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1414) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1416) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1418) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1420) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1422) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1424) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1426) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1428) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1430) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1432) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1434) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1436) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1438) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1440) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1442) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1444) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1446) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1448) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1450) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1452) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1454) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1456) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1458) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1460) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1462) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1464) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1466) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1468) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1470) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1472) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1474) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1476) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1478) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1480) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1482) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1484) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1486) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1488) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1490) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1492) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1494) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1496) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1498) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1500) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1502) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1504) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1506) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1508) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1510) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1512) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1514) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1516) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1518) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1520) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1522) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1524) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1526) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1528) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1530) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1532) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1534) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1536) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1538) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1540) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1542) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1544) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1546) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1548) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1550) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1552) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1554) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1556) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1558) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1560) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1562) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1564) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1566) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1568) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1570) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1572) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1574) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1576) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1578) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1580) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1582) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1584) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1586) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1588) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1590) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1592) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1594) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1596) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1598) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1600) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1602) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1604) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1606) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1608) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1610) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1612) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1614) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1616) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1618) = (double2){0.0, 1.0};
    *(double2*)(s47 + 1620) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1622) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1624) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1626) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1628) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1630) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1632) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1634) = (double2){0.0, 0.0};
    *(double2*)(s47 + 1636) = (double2){0.0, 0.0};
    for (long long i_90 = 0; i_90 < 42; ++i_90) {
      int64_t v_76 = (i_90 * 39);
      for (long long i_91 = 0; i_91 < 39; ++i_91) {
        int64_t v653 = (v_76 + i_91);
        s48[v653] = (k_7[k_8[v653]] + (0.040000000000000001 * s47[v653]));
      }
    }
    for (long long i_92 = 0; i_92 < 42; ++i_92) {
      int64_t v_77 = (i_92 * 39);
      for (long long i_93 = 0; i_93 < 39; ++i_93) {
        int64_t v654 = (v_77 + i_93);
        s49[v654] = s48[v654];
      }
    }
    rhs_fwd_f247c795c0_support_raw(s46, s49, s50);
    for (long long i_94 = 0; i_94 < 42; ++i_94) {
      int64_t v_78 = (i_94 * 39);
      for (long long i_95 = 0; i_95 < 39; ++i_95) {
        int64_t v655 = (v_78 + i_95);
        s51[v655] = (k_7[k_8[v655]] + (0.040000000000000001 * s50[v655]));
      }
    }
    for (long long i_96 = 0; i_96 < 42; ++i_96) {
      int64_t v_79 = (i_96 * 39);
      for (long long i_97 = 0; i_97 < 39; ++i_97) {
        int64_t v656 = (v_79 + i_97);
        s52[v656] = s51[v656];
      }
    }
    rhs_fwd_f247c795c0_support_2_raw(s45, s52, s53);
    for (long long i_98 = 0; i_98 < 42; ++i_98) {
      int64_t v_80 = (i_98 * 24);
      int64_t v_81 = (i_98 * 39);
      for (long long i_99 = 0; i_99 < 24; ++i_99) {
        int64_t v657 = (v_80 + i_99);
        s54[v657] = ((i_99 < 3) ? 0.0 : (k_7[k_9[v657]] + (0.080000000000000002 * s53[(v_81 + ((i_99 + -3) > 0 ? (i_99 + -3) : 0))])));
      }
    }
    for (long long it_6 = 0; it_6 < 7; ++it_6) {
      for (long long i_100 = 0; i_100 < 3; ++i_100) {
        int64_t v93 = (3 * it_6);
        s57[i_100] = (s10[((3 + v93) + i_100)] - s10[((0 + v93) + i_100)]);
      }
      double acc_36 = 0.0;
      for (long long r_36 = 0; r_36 < 3; ++r_36) {
        double v88 = s57[r_36];
        acc_36 = (acc_36 + (v88 * v88));
      }
      s58[0] = sqrt(acc_36);
      double v658 = s58[0];
      s59[0] = (0.0054999999999999997 / v658);
      s60[0] = (0.5 / v658);
      for (long long i_101 = 0; i_101 < 3; ++i_101) {
        s61[i_101] = (2.0 * s57[i_101]);
      }
      double v_82 = s60[0];
      for (long long i_102 = 0; i_102 < 3; ++i_102) {
        double acc_37 = 0.0;
        int64_t v_83 = (i_102 + 1);
        for (long long r_37 = 0; r_37 < 3; ++r_37) {
          uint8_t v89 = ((i_102 <= r_37) && (r_37 < v_83));
          acc_37 = (acc_37 + (v89 ? (s61[r_37] * k_10[((int64_t)(v89 ? 1 : 0))]) : 0.0));
        }
        s62[i_102] = (v_82 * acc_37);
      }
      double v_84 = s59[0];
      for (long long i_103 = 0; i_103 < 3; ++i_103) {
        s63[i_103] = ((v_84 * s62[i_103]) / s58[0]);
      }
      for (long long i_104 = 0; i_104 < 3; ++i_104) {
        s64[i_104] = (1.6000000000000001 * s63[i_104]);
      }
      double acc_38 = 0.0;
      for (long long r_38 = 0; r_38 < 3; ++r_38) {
        acc_38 = (acc_38 + (s14[((0 + (3 * it_6)) + r_38)] * s57[r_38]));
      }
      s65[0] = (acc_38 * 1.6000000000000001);
      s66[0] = ((s65[0] * v_84) / s58[0]);
      double v_86 = s66[0];
      for (long long i_105 = 0; i_105 < 3; ++i_105) {
        double acc_39 = 0.0;
        int64_t v_85 = (i_105 + 1);
        for (long long r_39 = 0; r_39 < 3; ++r_39) {
          uint8_t v90 = ((i_105 <= r_39) && (r_39 < v_85));
          acc_39 = (acc_39 + (v90 ? (s14[((0 + (3 * it_6)) + r_39)] * k_10[((int64_t)(v90 ? 1 : 0))]) : 0.0));
        }
        double v94 = s62[i_105];
        double v95 = s58[0];
        s67[i_105] = (((((((acc_39 * 1.6000000000000001) * v_84) - (s65[0] * s63[i_105])) - (v_86 * v94)) / v95) * v_82) - (v_86 * ((v_82 * v94) / v95)));
      }
      s68[0] = (v_86 * v_82);
      double v_87 = s68[0];
      for (long long i_106 = 0; i_106 < 3; ++i_106) {
        s69[i_106] = v_87;
      }
      for (long long i_107 = 0; i_107 < 3; ++i_107) {
        int64_t v_88 = (i_107 * 3);
        double v_89 = s64[i_107];
        double v_90 = s67[i_107];
        int64_t v_91 = (i_107 + 1);
        for (long long i_108 = 0; i_108 < 3; ++i_108) {
          uint8_t v96 = ((i_107 <= i_108) && (i_108 < v_91));
          s70[(v_88 + i_108)] = ((s14[((0 + (3 * it_6)) + i_108)] * v_89) + (2.0 * ((v_90 * s57[i_108]) + (v96 ? (s69[i_108] * k_10[((int64_t)(v96 ? 1 : 0))]) : 0.0))));
        }
      }
      for (long long i_109 = 0; i_109 < 3; ++i_109) {
        int64_t v_92 = (i_109 * 6);
        int64_t v_93 = (i_109 * 3);
        for (long long i_110 = 0; i_110 < 3; ++i_110) {
          s56[((v_92 + i_110) + 21)] = s70[(v_93 + i_110)];
        }
      }
      for (long long i_111 = 0; i_111 < 3; ++i_111) {
        int64_t v_94 = (i_111 * 6);
        int64_t v_95 = (i_111 * 3);
        for (long long i_112 = 0; i_112 < 3; ++i_112) {
          s56[((v_94 + i_112) + 18)] = (-s70[(v_95 + i_112)]);
        }
      }
      for (long long i_113 = 0; i_113 < 3; ++i_113) {
        double acc_40 = 0.0;
        int64_t v_96 = (i_113 + 1);
        for (long long r_40 = 0; r_40 < 3; ++r_40) {
          uint8_t v91 = ((i_113 <= r_40) && (r_40 < v_96));
          acc_40 = (acc_40 + (v91 ? (s61[r_40] * k_11[((int64_t)(v91 ? 1 : 0))]) : 0.0));
        }
        s71[i_113] = (v_82 * acc_40);
      }
      for (long long i_114 = 0; i_114 < 3; ++i_114) {
        s72[i_114] = ((v_84 * s71[i_114]) / s58[0]);
      }
      for (long long i_115 = 0; i_115 < 3; ++i_115) {
        s73[i_115] = (1.6000000000000001 * s72[i_115]);
      }
      for (long long i_116 = 0; i_116 < 3; ++i_116) {
        double acc_41 = 0.0;
        int64_t v_97 = (i_116 + 1);
        for (long long r_41 = 0; r_41 < 3; ++r_41) {
          uint8_t v92 = ((i_116 <= r_41) && (r_41 < v_97));
          acc_41 = (acc_41 + (v92 ? (s14[((0 + (3 * it_6)) + r_41)] * k_11[((int64_t)(v92 ? 1 : 0))]) : 0.0));
        }
        double v97 = s71[i_116];
        double v98 = s58[0];
        s74[i_116] = (((((((acc_41 * 1.6000000000000001) * v_84) - (s65[0] * s72[i_116])) - (v_86 * v97)) / v98) * v_82) - (v_86 * ((v_82 * v97) / v98)));
      }
      for (long long i_117 = 0; i_117 < 3; ++i_117) {
        int64_t v_98 = (i_117 * 3);
        double v_99 = s73[i_117];
        double v_100 = s74[i_117];
        int64_t v_101 = (i_117 + 1);
        for (long long i_118 = 0; i_118 < 3; ++i_118) {
          uint8_t v99 = ((i_117 <= i_118) && (i_118 < v_101));
          s75[(v_98 + i_118)] = ((s14[((0 + (3 * it_6)) + i_118)] * v_99) + (2.0 * ((v_100 * s57[i_118]) + (v99 ? (s69[i_118] * k_11[((int64_t)(v99 ? 1 : 0))]) : 0.0))));
        }
      }
      for (long long i_119 = 0; i_119 < 3; ++i_119) {
        int64_t v_102 = (i_119 * 6);
        int64_t v_103 = (i_119 * 3);
        for (long long i_120 = 0; i_120 < 3; ++i_120) {
          s56[((v_102 + i_120) + 3)] = s75[(v_103 + i_120)];
        }
      }
      for (long long i_121 = 0; i_121 < 3; ++i_121) {
        int64_t v_104 = (i_121 * 6);
        int64_t v_105 = (i_121 * 3);
        for (long long i_122 = 0; i_122 < 3; ++i_122) {
          s56[(v_104 + i_122)] = (-s75[(v_105 + i_122)]);
        }
      }
      for (long long i_123 = 0; i_123 < 36; ++i_123) {
        s55[((it_6 * 36) + i_123)] = s56[(0 + i_123)];
      }
    }
    for (long long i_124 = 0; i_124 < 42; ++i_124) {
      int64_t v_106 = (i_124 * 39);
      int64_t v_107 = (i_124 * 24);
      int64_t v_108 = (v_107 + 3);
      double v_109 = s54[v_108];
      int64_t v_110 = (v_107 + 4);
      double v_111 = s54[v_110];
      int64_t v_112 = (v_107 + 5);
      double v_113 = s54[v_112];
      int64_t v_114 = (v_107 + 6);
      double v_115 = s54[v_114];
      int64_t v_116 = (v_107 + 7);
      double v_117 = s54[v_116];
      int64_t v_118 = (v_107 + 8);
      double v_119 = s54[v_118];
      double v_120 = s54[v_107];
      int64_t v_121 = (v_107 + 1);
      double v_122 = s54[v_121];
      int64_t v_123 = (v_107 + 2);
      double v_124 = s54[v_123];
      for (long long i_125 = 0; i_125 < 3; ++i_125) {
        s76[(v_106 + i_125)] = (((((((v_109 * s55[(i_125 + 36)]) + (v_111 * s55[(i_125 + 42)])) + (v_113 * s55[(i_125 + 48)])) + (v_115 * s55[(i_125 + 54)])) + (v_117 * s55[(i_125 + 60)])) + (v_119 * s55[(i_125 + 66)])) + ((((((v_120 * s55[(i_125 + 3)]) + (v_122 * s55[(i_125 + 9)])) + (v_124 * s55[(i_125 + 15)])) + (v_109 * s55[(i_125 + 21)])) + (v_111 * s55[(i_125 + 27)])) + (v_113 * s55[(i_125 + 33)])));
      }
    }
    for (long long i_126 = 0; i_126 < 42; ++i_126) {
      int64_t v_125 = (i_126 * 39);
      int64_t v_126 = (i_126 * 24);
      int64_t v_127 = (v_126 + 6);
      double v_128 = s54[v_127];
      int64_t v_129 = (v_126 + 7);
      double v_130 = s54[v_129];
      int64_t v_131 = (v_126 + 8);
      double v_132 = s54[v_131];
      int64_t v_133 = (v_126 + 9);
      double v_134 = s54[v_133];
      int64_t v_135 = (v_126 + 10);
      double v_136 = s54[v_135];
      int64_t v_137 = (v_126 + 11);
      double v_138 = s54[v_137];
      int64_t v_139 = (v_126 + 3);
      double v_140 = s54[v_139];
      int64_t v_141 = (v_126 + 4);
      double v_142 = s54[v_141];
      int64_t v_143 = (v_126 + 5);
      double v_144 = s54[v_143];
      for (long long i_127 = 0; i_127 < 3; ++i_127) {
        s76[((v_125 + i_127) + 3)] = (((((((v_128 * s55[(i_127 + 72)]) + (v_130 * s55[(i_127 + 78)])) + (v_132 * s55[(i_127 + 84)])) + (v_134 * s55[(i_127 + 90)])) + (v_136 * s55[(i_127 + 96)])) + (v_138 * s55[(i_127 + 102)])) + ((((((v_140 * s55[(i_127 + 39)]) + (v_142 * s55[(i_127 + 45)])) + (v_144 * s55[(i_127 + 51)])) + (v_128 * s55[(i_127 + 57)])) + (v_130 * s55[(i_127 + 63)])) + (v_132 * s55[(i_127 + 69)])));
      }
    }
    for (long long i_128 = 0; i_128 < 42; ++i_128) {
      int64_t v_145 = (i_128 * 39);
      int64_t v_146 = (i_128 * 24);
      int64_t v_147 = (v_146 + 9);
      double v_148 = s54[v_147];
      int64_t v_149 = (v_146 + 10);
      double v_150 = s54[v_149];
      int64_t v_151 = (v_146 + 11);
      double v_152 = s54[v_151];
      int64_t v_153 = (v_146 + 12);
      double v_154 = s54[v_153];
      int64_t v_155 = (v_146 + 13);
      double v_156 = s54[v_155];
      int64_t v_157 = (v_146 + 14);
      double v_158 = s54[v_157];
      int64_t v_159 = (v_146 + 6);
      double v_160 = s54[v_159];
      int64_t v_161 = (v_146 + 7);
      double v_162 = s54[v_161];
      int64_t v_163 = (v_146 + 8);
      double v_164 = s54[v_163];
      for (long long i_129 = 0; i_129 < 3; ++i_129) {
        s76[((v_145 + i_129) + 6)] = (((((((v_148 * s55[(i_129 + 108)]) + (v_150 * s55[(i_129 + 114)])) + (v_152 * s55[(i_129 + 120)])) + (v_154 * s55[(i_129 + 126)])) + (v_156 * s55[(i_129 + 132)])) + (v_158 * s55[(i_129 + 138)])) + ((((((v_160 * s55[(i_129 + 75)]) + (v_162 * s55[(i_129 + 81)])) + (v_164 * s55[(i_129 + 87)])) + (v_148 * s55[(i_129 + 93)])) + (v_150 * s55[(i_129 + 99)])) + (v_152 * s55[(i_129 + 105)])));
      }
    }
    for (long long i_130 = 0; i_130 < 42; ++i_130) {
      int64_t v_165 = (i_130 * 39);
      int64_t v_166 = (i_130 * 24);
      int64_t v_167 = (v_166 + 12);
      double v_168 = s54[v_167];
      int64_t v_169 = (v_166 + 13);
      double v_170 = s54[v_169];
      int64_t v_171 = (v_166 + 14);
      double v_172 = s54[v_171];
      int64_t v_173 = (v_166 + 15);
      double v_174 = s54[v_173];
      int64_t v_175 = (v_166 + 16);
      double v_176 = s54[v_175];
      int64_t v_177 = (v_166 + 17);
      double v_178 = s54[v_177];
      int64_t v_179 = (v_166 + 9);
      double v_180 = s54[v_179];
      int64_t v_181 = (v_166 + 10);
      double v_182 = s54[v_181];
      int64_t v_183 = (v_166 + 11);
      double v_184 = s54[v_183];
      for (long long i_131 = 0; i_131 < 3; ++i_131) {
        s76[((v_165 + i_131) + 9)] = (((((((v_168 * s55[(i_131 + 144)]) + (v_170 * s55[(i_131 + 150)])) + (v_172 * s55[(i_131 + 156)])) + (v_174 * s55[(i_131 + 162)])) + (v_176 * s55[(i_131 + 168)])) + (v_178 * s55[(i_131 + 174)])) + ((((((v_180 * s55[(i_131 + 111)]) + (v_182 * s55[(i_131 + 117)])) + (v_184 * s55[(i_131 + 123)])) + (v_168 * s55[(i_131 + 129)])) + (v_170 * s55[(i_131 + 135)])) + (v_172 * s55[(i_131 + 141)])));
      }
    }
    for (long long i_132 = 0; i_132 < 42; ++i_132) {
      int64_t v_185 = (i_132 * 39);
      int64_t v_186 = (i_132 * 24);
      int64_t v_187 = (v_186 + 15);
      double v_188 = s54[v_187];
      int64_t v_189 = (v_186 + 16);
      double v_190 = s54[v_189];
      int64_t v_191 = (v_186 + 17);
      double v_192 = s54[v_191];
      int64_t v_193 = (v_186 + 18);
      double v_194 = s54[v_193];
      int64_t v_195 = (v_186 + 19);
      double v_196 = s54[v_195];
      int64_t v_197 = (v_186 + 20);
      double v_198 = s54[v_197];
      int64_t v_199 = (v_186 + 12);
      double v_200 = s54[v_199];
      int64_t v_201 = (v_186 + 13);
      double v_202 = s54[v_201];
      int64_t v_203 = (v_186 + 14);
      double v_204 = s54[v_203];
      for (long long i_133 = 0; i_133 < 3; ++i_133) {
        s76[((v_185 + i_133) + 12)] = (((((((v_188 * s55[(i_133 + 180)]) + (v_190 * s55[(i_133 + 186)])) + (v_192 * s55[(i_133 + 192)])) + (v_194 * s55[(i_133 + 198)])) + (v_196 * s55[(i_133 + 204)])) + (v_198 * s55[(i_133 + 210)])) + ((((((v_200 * s55[(i_133 + 147)]) + (v_202 * s55[(i_133 + 153)])) + (v_204 * s55[(i_133 + 159)])) + (v_188 * s55[(i_133 + 165)])) + (v_190 * s55[(i_133 + 171)])) + (v_192 * s55[(i_133 + 177)])));
      }
    }
    for (long long i_134 = 0; i_134 < 42; ++i_134) {
      int64_t v_205 = (i_134 * 39);
      int64_t v_206 = (i_134 * 24);
      int64_t v_207 = (v_206 + 18);
      double v_208 = s54[v_207];
      int64_t v_209 = (v_206 + 19);
      double v_210 = s54[v_209];
      int64_t v_211 = (v_206 + 20);
      double v_212 = s54[v_211];
      int64_t v_213 = (v_206 + 21);
      double v_214 = s54[v_213];
      int64_t v_215 = (v_206 + 22);
      double v_216 = s54[v_215];
      int64_t v_217 = (v_206 + 23);
      double v_218 = s54[v_217];
      int64_t v_219 = (v_206 + 15);
      double v_220 = s54[v_219];
      int64_t v_221 = (v_206 + 16);
      double v_222 = s54[v_221];
      int64_t v_223 = (v_206 + 17);
      double v_224 = s54[v_223];
      for (long long i_135 = 0; i_135 < 3; ++i_135) {
        s76[((v_205 + i_135) + 15)] = (((((((v_208 * s55[(i_135 + 216)]) + (v_210 * s55[(i_135 + 222)])) + (v_212 * s55[(i_135 + 228)])) + (v_214 * s55[(i_135 + 234)])) + (v_216 * s55[(i_135 + 240)])) + (v_218 * s55[(i_135 + 246)])) + ((((((v_220 * s55[(i_135 + 183)]) + (v_222 * s55[(i_135 + 189)])) + (v_224 * s55[(i_135 + 195)])) + (v_208 * s55[(i_135 + 201)])) + (v_210 * s55[(i_135 + 207)])) + (v_212 * s55[(i_135 + 213)])));
      }
    }
    for (long long i_136 = 0; i_136 < 42; ++i_136) {
      int64_t v_225 = (i_136 * 39);
      int64_t v_226 = (i_136 * 24);
      int64_t v_227 = (v_226 + 18);
      double v_228 = s54[v_227];
      int64_t v_229 = (v_226 + 19);
      double v_230 = s54[v_229];
      int64_t v_231 = (v_226 + 20);
      double v_232 = s54[v_231];
      int64_t v_233 = (v_226 + 21);
      double v_234 = s54[v_233];
      int64_t v_235 = (v_226 + 22);
      double v_236 = s54[v_235];
      int64_t v_237 = (v_226 + 23);
      double v_238 = s54[v_237];
      for (long long i_137 = 0; i_137 < 3; ++i_137) {
        s76[((v_225 + i_137) + 18)] = ((((((v_228 * s55[(i_137 + 219)]) + (v_230 * s55[(i_137 + 225)])) + (v_232 * s55[(i_137 + 231)])) + (v_234 * s55[(i_137 + 237)])) + (v_236 * s55[(i_137 + 243)])) + (v_238 * s55[(i_137 + 249)]));
      }
    }
    for (long long i_138 = 0; i_138 < 42; ++i_138) {
      int64_t v_239 = (i_138 * 39);
      for (long long i_139_start = 0; i_139_start <= 18 - SCALY_WIDTH_8_8_8_8; i_139_start += SCALY_WIDTH_8_8_8_8) {
        lanes_36(i_139_start, SCALY_WIDTH_8_8_8_8, s76, v_239);
      }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
      lanes_36(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s76, v_239);
#endif
    }
    for (long long i_140 = 0; i_140 < 42; ++i_140) {
      int64_t v_240 = (i_140 * 24);
      int64_t v_241 = (i_140 * 39);
      for (long long i_141 = 0; i_141 < 24; ++i_141) {
        s77[(v_240 + i_141)] = ((i_141 < 3) ? 0.0 : s51[(v_241 + ((i_141 + -3) > 0 ? (i_141 + -3) : 0))]);
      }
    }
    for (long long it_7 = 0; it_7 < 7; ++it_7) {
      for (long long i_142 = 0; i_142 < 3; ++i_142) {
        int64_t v105 = (3 * it_7);
        s80[i_142] = (s19[((3 + v105) + i_142)] - s19[((0 + v105) + i_142)]);
      }
      double acc_42 = 0.0;
      for (long long r_42 = 0; r_42 < 3; ++r_42) {
        double v100 = s80[r_42];
        acc_42 = (acc_42 + (v100 * v100));
      }
      s81[0] = sqrt(acc_42);
      double v659 = s81[0];
      s82[0] = (0.0054999999999999997 / v659);
      s83[0] = (0.5 / v659);
      for (long long i_143 = 0; i_143 < 3; ++i_143) {
        s84[i_143] = (2.0 * s80[i_143]);
      }
      double v_242 = s83[0];
      for (long long i_144 = 0; i_144 < 3; ++i_144) {
        double acc_43 = 0.0;
        int64_t v_243 = (i_144 + 1);
        for (long long r_43 = 0; r_43 < 3; ++r_43) {
          uint8_t v101 = ((i_144 <= r_43) && (r_43 < v_243));
          acc_43 = (acc_43 + (v101 ? (s84[r_43] * k_12[((int64_t)(v101 ? 1 : 0))]) : 0.0));
        }
        s85[i_144] = (v_242 * acc_43);
      }
      double v_244 = s82[0];
      for (long long i_145 = 0; i_145 < 3; ++i_145) {
        s86[i_145] = ((v_244 * s85[i_145]) / s81[0]);
      }
      for (long long i_146 = 0; i_146 < 3; ++i_146) {
        s87[i_146] = (1.6000000000000001 * s86[i_146]);
      }
      double acc_44 = 0.0;
      for (long long r_44 = 0; r_44 < 3; ++r_44) {
        acc_44 = (acc_44 + (s23[((0 + (3 * it_7)) + r_44)] * s80[r_44]));
      }
      s88[0] = (acc_44 * 1.6000000000000001);
      s89[0] = ((s88[0] * v_244) / s81[0]);
      double v_246 = s89[0];
      for (long long i_147 = 0; i_147 < 3; ++i_147) {
        double acc_45 = 0.0;
        int64_t v_245 = (i_147 + 1);
        for (long long r_45 = 0; r_45 < 3; ++r_45) {
          uint8_t v102 = ((i_147 <= r_45) && (r_45 < v_245));
          acc_45 = (acc_45 + (v102 ? (s23[((0 + (3 * it_7)) + r_45)] * k_12[((int64_t)(v102 ? 1 : 0))]) : 0.0));
        }
        double v106 = s85[i_147];
        double v107 = s81[0];
        s90[i_147] = (((((((acc_45 * 1.6000000000000001) * v_244) - (s88[0] * s86[i_147])) - (v_246 * v106)) / v107) * v_242) - (v_246 * ((v_242 * v106) / v107)));
      }
      s91[0] = (v_246 * v_242);
      double v_247 = s91[0];
      for (long long i_148 = 0; i_148 < 3; ++i_148) {
        s92[i_148] = v_247;
      }
      for (long long i_149 = 0; i_149 < 3; ++i_149) {
        int64_t v_248 = (i_149 * 3);
        double v_249 = s87[i_149];
        double v_250 = s90[i_149];
        int64_t v_251 = (i_149 + 1);
        for (long long i_150 = 0; i_150 < 3; ++i_150) {
          uint8_t v108 = ((i_149 <= i_150) && (i_150 < v_251));
          s93[(v_248 + i_150)] = ((s23[((0 + (3 * it_7)) + i_150)] * v_249) + (2.0 * ((v_250 * s80[i_150]) + (v108 ? (s92[i_150] * k_12[((int64_t)(v108 ? 1 : 0))]) : 0.0))));
        }
      }
      for (long long i_151 = 0; i_151 < 3; ++i_151) {
        int64_t v_252 = (i_151 * 6);
        int64_t v_253 = (i_151 * 3);
        for (long long i_152 = 0; i_152 < 3; ++i_152) {
          s79[((v_252 + i_152) + 21)] = s93[(v_253 + i_152)];
        }
      }
      for (long long i_153 = 0; i_153 < 3; ++i_153) {
        int64_t v_254 = (i_153 * 6);
        int64_t v_255 = (i_153 * 3);
        for (long long i_154 = 0; i_154 < 3; ++i_154) {
          s79[((v_254 + i_154) + 18)] = (-s93[(v_255 + i_154)]);
        }
      }
      for (long long i_155 = 0; i_155 < 3; ++i_155) {
        double acc_46 = 0.0;
        int64_t v_256 = (i_155 + 1);
        for (long long r_46 = 0; r_46 < 3; ++r_46) {
          uint8_t v103 = ((i_155 <= r_46) && (r_46 < v_256));
          acc_46 = (acc_46 + (v103 ? (s84[r_46] * k_13[((int64_t)(v103 ? 1 : 0))]) : 0.0));
        }
        s94[i_155] = (v_242 * acc_46);
      }
      for (long long i_156 = 0; i_156 < 3; ++i_156) {
        s95[i_156] = ((v_244 * s94[i_156]) / s81[0]);
      }
      for (long long i_157 = 0; i_157 < 3; ++i_157) {
        s96[i_157] = (1.6000000000000001 * s95[i_157]);
      }
      for (long long i_158 = 0; i_158 < 3; ++i_158) {
        double acc_47 = 0.0;
        int64_t v_257 = (i_158 + 1);
        for (long long r_47 = 0; r_47 < 3; ++r_47) {
          uint8_t v104 = ((i_158 <= r_47) && (r_47 < v_257));
          acc_47 = (acc_47 + (v104 ? (s23[((0 + (3 * it_7)) + r_47)] * k_13[((int64_t)(v104 ? 1 : 0))]) : 0.0));
        }
        double v109 = s94[i_158];
        double v110 = s81[0];
        s97[i_158] = (((((((acc_47 * 1.6000000000000001) * v_244) - (s88[0] * s95[i_158])) - (v_246 * v109)) / v110) * v_242) - (v_246 * ((v_242 * v109) / v110)));
      }
      for (long long i_159 = 0; i_159 < 3; ++i_159) {
        int64_t v_258 = (i_159 * 3);
        double v_259 = s96[i_159];
        double v_260 = s97[i_159];
        int64_t v_261 = (i_159 + 1);
        for (long long i_160 = 0; i_160 < 3; ++i_160) {
          uint8_t v111 = ((i_159 <= i_160) && (i_160 < v_261));
          s98[(v_258 + i_160)] = ((s23[((0 + (3 * it_7)) + i_160)] * v_259) + (2.0 * ((v_260 * s80[i_160]) + (v111 ? (s92[i_160] * k_13[((int64_t)(v111 ? 1 : 0))]) : 0.0))));
        }
      }
      for (long long i_161 = 0; i_161 < 3; ++i_161) {
        int64_t v_262 = (i_161 * 6);
        int64_t v_263 = (i_161 * 3);
        for (long long i_162 = 0; i_162 < 3; ++i_162) {
          s79[((v_262 + i_162) + 3)] = s98[(v_263 + i_162)];
        }
      }
      for (long long i_163 = 0; i_163 < 3; ++i_163) {
        int64_t v_264 = (i_163 * 6);
        int64_t v_265 = (i_163 * 3);
        for (long long i_164 = 0; i_164 < 3; ++i_164) {
          s79[(v_264 + i_164)] = (-s98[(v_265 + i_164)]);
        }
      }
      for (long long i_165 = 0; i_165 < 36; ++i_165) {
        s78[((it_7 * 36) + i_165)] = s79[(0 + i_165)];
      }
    }
    for (long long i_166 = 0; i_166 < 42; ++i_166) {
      int64_t v_266 = (i_166 * 39);
      int64_t v_269 = (i_166 * 24);
      for (long long i_167 = 0; i_167 < 6; ++i_167) {
        int64_t v_267 = (i_167 * 3);
        int64_t v_268 = (v_266 + v_267);
        int64_t v_270 = (v_269 + v_267);
        int64_t v_271 = (v_270 + 3);
        double v_272 = s77[v_271];
        int64_t v_273 = (i_167 * 36);
        int64_t v_274 = (v_270 + 4);
        double v_275 = s77[v_274];
        int64_t v_276 = (v_270 + 5);
        double v_277 = s77[v_276];
        int64_t v_278 = (v_270 + 6);
        double v_279 = s77[v_278];
        int64_t v_280 = (v_270 + 7);
        double v_281 = s77[v_280];
        int64_t v_282 = (v_270 + 8);
        double v_283 = s77[v_282];
        double v_284 = s77[v_270];
        int64_t v_285 = (v_270 + 1);
        double v_286 = s77[v_285];
        int64_t v_287 = (v_270 + 2);
        double v_288 = s77[v_287];
        for (long long i_168 = 0; i_168 < 3; ++i_168) {
          int64_t v660 = (v_273 + i_168);
          s99[(v_268 + i_168)] = (((((((v_272 * s78[(v660 + 36)]) + (v_275 * s78[(v660 + 42)])) + (v_277 * s78[(v660 + 48)])) + (v_279 * s78[(v660 + 54)])) + (v_281 * s78[(v660 + 60)])) + (v_283 * s78[(v660 + 66)])) + ((((((v_284 * s78[(v660 + 3)]) + (v_286 * s78[(v660 + 9)])) + (v_288 * s78[(v660 + 15)])) + (v_272 * s78[(v660 + 21)])) + (v_275 * s78[(v660 + 27)])) + (v_277 * s78[(v660 + 33)])));
        }
      }
    }
    for (long long i_169 = 0; i_169 < 42; ++i_169) {
      int64_t v_289 = (i_169 * 39);
      int64_t v_290 = (i_169 * 24);
      int64_t v_291 = (v_290 + 18);
      double v_292 = s77[v_291];
      int64_t v_293 = (v_290 + 19);
      double v_294 = s77[v_293];
      int64_t v_295 = (v_290 + 20);
      double v_296 = s77[v_295];
      int64_t v_297 = (v_290 + 21);
      double v_298 = s77[v_297];
      int64_t v_299 = (v_290 + 22);
      double v_300 = s77[v_299];
      int64_t v_301 = (v_290 + 23);
      double v_302 = s77[v_301];
      for (long long i_170 = 0; i_170 < 3; ++i_170) {
        s99[((v_289 + i_170) + 18)] = ((((((v_292 * s78[(i_170 + 219)]) + (v_294 * s78[(i_170 + 225)])) + (v_296 * s78[(i_170 + 231)])) + (v_298 * s78[(i_170 + 237)])) + (v_300 * s78[(i_170 + 243)])) + (v_302 * s78[(i_170 + 249)]));
      }
    }
    for (long long i_171 = 0; i_171 < 42; ++i_171) {
      int64_t v661 = (i_171 * 39);
      s99[(v661 + 21)] = (s76[v661] * 0.080000000000000002);
    }
    for (long long i_172 = 0; i_172 < 42; ++i_172) {
      int64_t v_303 = (i_172 * 39);
      for (long long i_173 = 0; i_173 < 17; ++i_173) {
        int64_t v662 = (v_303 + i_173);
        s99[(v662 + 22)] = (s76[(v662 + 1)] * 0.080000000000000002);
      }
    }
    for (long long i_174 = 0; i_174 < 42; ++i_174) {
      int64_t v_304 = (i_174 * 24);
      int64_t v_305 = (i_174 * 39);
      for (long long i_175 = 0; i_175 < 24; ++i_175) {
        s100[(v_304 + i_175)] = ((i_175 < 3) ? 0.0 : s48[(v_305 + ((i_175 + -3) > 0 ? (i_175 + -3) : 0))]);
      }
    }
    for (long long it_8 = 0; it_8 < 7; ++it_8) {
      for (long long i_176 = 0; i_176 < 3; ++i_176) {
        int64_t v118 = (3 * it_8);
        s103[i_176] = (s28[((3 + v118) + i_176)] - s28[((0 + v118) + i_176)]);
      }
      double acc_48 = 0.0;
      for (long long r_48 = 0; r_48 < 3; ++r_48) {
        double v112 = s103[r_48];
        acc_48 = (acc_48 + (v112 * v112));
      }
      s104[0] = sqrt(acc_48);
      s105[0] = (0.0054999999999999997 / s104[0]);
      s106[0] = (1.6000000000000001 * (1.0 - s105[0]));
      s107[0] = (0.5 / s104[0]);
      double v_307 = s107[0];
      for (long long i_177 = 0; i_177 < 3; ++i_177) {
        double acc_49 = 0.0;
        int64_t v_306 = (i_177 + 1);
        for (long long r_49 = 0; r_49 < 3; ++r_49) {
          uint8_t v113 = ((i_177 <= r_49) && (r_49 < v_306));
          acc_49 = (acc_49 + (v113 ? (k_14[((int64_t)(v113 ? 1 : 0))] * s103[r_49]) : 0.0));
        }
        s108[i_177] = ((((acc_49 * 1.6000000000000001) * s105[0]) / s104[0]) * v_307);
      }
      double v_310 = s106[0];
      for (long long i_178 = 0; i_178 < 3; ++i_178) {
        int64_t v_308 = (i_178 * 3);
        int64_t v_309 = (i_178 + 1);
        double v_311 = s108[i_178];
        for (long long i_179 = 0; i_179 < 3; ++i_179) {
          uint8_t v119 = ((i_178 <= i_179) && (i_179 < v_309));
          s109[(v_308 + i_179)] = ((v119 ? (k_14[((int64_t)(v119 ? 1 : 0))] * v_310) : 0.0) + (2.0 * (v_311 * s103[i_179])));
        }
      }
      for (long long i_180 = 0; i_180 < 3; ++i_180) {
        int64_t v_312 = (i_180 * 6);
        int64_t v_313 = (i_180 * 3);
        for (long long i_181 = 0; i_181 < 3; ++i_181) {
          s102[((v_312 + i_181) + 39)] = s109[(v_313 + i_181)];
        }
      }
      for (long long i_182 = 0; i_182 < 3; ++i_182) {
        int64_t v_314 = (i_182 * 6);
        int64_t v_315 = (i_182 * 3);
        for (long long i_183 = 0; i_183 < 3; ++i_183) {
          s102[((v_314 + i_183) + 36)] = (-s109[(v_315 + i_183)]);
        }
      }
      for (long long i_184 = 0; i_184 < 3; ++i_184) {
        s110[i_184] = (2.0 * s103[i_184]);
      }
      for (long long i_185 = 0; i_185 < 3; ++i_185) {
        double acc_50 = 0.0;
        int64_t v_316 = (i_185 + 1);
        for (long long r_50 = 0; r_50 < 3; ++r_50) {
          uint8_t v114 = ((i_185 <= r_50) && (r_50 < v_316));
          acc_50 = (acc_50 + (v114 ? (s110[r_50] * k_14[((int64_t)(v114 ? 1 : 0))]) : 0.0));
        }
        s111[i_185] = (v_307 * acc_50);
      }
      for (long long i_186 = 0; i_186 < 3; ++i_186) {
        s112[i_186] = ((s105[0] * s111[i_186]) / s104[0]);
      }
      for (long long i_187 = 0; i_187 < 3; ++i_187) {
        s113[i_187] = (1.6000000000000001 * s112[i_187]);
      }
      double acc_51 = 0.0;
      for (long long r_51 = 0; r_51 < 3; ++r_51) {
        acc_51 = (acc_51 + (s32[((0 + (3 * it_8)) + r_51)] * s103[r_51]));
      }
      s114[0] = (acc_51 * 1.6000000000000001);
      s115[0] = ((s114[0] * s105[0]) / s104[0]);
      double v_318 = s115[0];
      for (long long i_188 = 0; i_188 < 3; ++i_188) {
        double acc_52 = 0.0;
        int64_t v_317 = (i_188 + 1);
        for (long long r_52 = 0; r_52 < 3; ++r_52) {
          uint8_t v115 = ((i_188 <= r_52) && (r_52 < v_317));
          acc_52 = (acc_52 + (v115 ? (s32[((0 + (3 * it_8)) + r_52)] * k_14[((int64_t)(v115 ? 1 : 0))]) : 0.0));
        }
        double v120 = s111[i_188];
        double v121 = s104[0];
        s116[i_188] = (((((((acc_52 * 1.6000000000000001) * s105[0]) - (s114[0] * s112[i_188])) - (v_318 * v120)) / v121) * v_307) - (v_318 * ((v_307 * v120) / v121)));
      }
      s117[0] = (v_318 * v_307);
      double v_319 = s117[0];
      for (long long i_189 = 0; i_189 < 3; ++i_189) {
        s118[i_189] = v_319;
      }
      for (long long i_190 = 0; i_190 < 3; ++i_190) {
        int64_t v_320 = (i_190 * 3);
        double v_321 = s113[i_190];
        double v_322 = s116[i_190];
        int64_t v_323 = (i_190 + 1);
        for (long long i_191 = 0; i_191 < 3; ++i_191) {
          uint8_t v122 = ((i_190 <= i_191) && (i_191 < v_323));
          s119[(v_320 + i_191)] = ((s32[((0 + (3 * it_8)) + i_191)] * v_321) + (2.0 * ((v_322 * s103[i_191]) + (v122 ? (s118[i_191] * k_14[((int64_t)(v122 ? 1 : 0))]) : 0.0))));
        }
      }
      for (long long i_192 = 0; i_192 < 3; ++i_192) {
        int64_t v_324 = (i_192 * 6);
        int64_t v_325 = (i_192 * 3);
        for (long long i_193 = 0; i_193 < 3; ++i_193) {
          s102[((v_324 + i_193) + 21)] = s119[(v_325 + i_193)];
        }
      }
      for (long long i_194 = 0; i_194 < 3; ++i_194) {
        int64_t v_326 = (i_194 * 6);
        int64_t v_327 = (i_194 * 3);
        for (long long i_195 = 0; i_195 < 3; ++i_195) {
          s102[((v_326 + i_195) + 18)] = (-s119[(v_327 + i_195)]);
        }
      }
      for (long long i_196 = 0; i_196 < 3; ++i_196) {
        double acc_53 = 0.0;
        int64_t v_328 = (i_196 + 1);
        for (long long r_53 = 0; r_53 < 3; ++r_53) {
          uint8_t v116 = ((i_196 <= r_53) && (r_53 < v_328));
          acc_53 = (acc_53 + (v116 ? (s110[r_53] * k_15[((int64_t)(v116 ? 1 : 0))]) : 0.0));
        }
        s120[i_196] = (v_307 * acc_53);
      }
      for (long long i_197 = 0; i_197 < 3; ++i_197) {
        s121[i_197] = ((s105[0] * s120[i_197]) / s104[0]);
      }
      for (long long i_198 = 0; i_198 < 3; ++i_198) {
        s122[i_198] = (1.6000000000000001 * s121[i_198]);
      }
      for (long long i_199 = 0; i_199 < 3; ++i_199) {
        double acc_54 = 0.0;
        int64_t v_329 = (i_199 + 1);
        for (long long r_54 = 0; r_54 < 3; ++r_54) {
          uint8_t v117 = ((i_199 <= r_54) && (r_54 < v_329));
          acc_54 = (acc_54 + (v117 ? (s32[((0 + (3 * it_8)) + r_54)] * k_15[((int64_t)(v117 ? 1 : 0))]) : 0.0));
        }
        double v123 = s120[i_199];
        double v124 = s104[0];
        s123[i_199] = (((((((acc_54 * 1.6000000000000001) * s105[0]) - (s114[0] * s121[i_199])) - (v_318 * v123)) / v124) * v_307) - (v_318 * ((v_307 * v123) / v124)));
      }
      for (long long i_200 = 0; i_200 < 3; ++i_200) {
        int64_t v_330 = (i_200 * 3);
        double v_331 = s122[i_200];
        double v_332 = s123[i_200];
        int64_t v_333 = (i_200 + 1);
        for (long long i_201 = 0; i_201 < 3; ++i_201) {
          uint8_t v125 = ((i_200 <= i_201) && (i_201 < v_333));
          s124[(v_330 + i_201)] = ((s32[((0 + (3 * it_8)) + i_201)] * v_331) + (2.0 * ((v_332 * s103[i_201]) + (v125 ? (s118[i_201] * k_15[((int64_t)(v125 ? 1 : 0))]) : 0.0))));
        }
      }
      for (long long i_202 = 0; i_202 < 3; ++i_202) {
        int64_t v_334 = (i_202 * 6);
        int64_t v_335 = (i_202 * 3);
        for (long long i_203 = 0; i_203 < 3; ++i_203) {
          s102[((v_334 + i_203) + 3)] = s124[(v_335 + i_203)];
        }
      }
      for (long long i_204 = 0; i_204 < 3; ++i_204) {
        int64_t v_336 = (i_204 * 6);
        int64_t v_337 = (i_204 * 3);
        for (long long i_205 = 0; i_205 < 3; ++i_205) {
          s102[(v_336 + i_205)] = (-s124[(v_337 + i_205)]);
        }
      }
      for (long long i_206 = 0; i_206 < 54; ++i_206) {
        s101[((it_8 * 54) + i_206)] = s102[(0 + i_206)];
      }
    }
    for (long long i_207 = 0; i_207 < 42; ++i_207) {
      int64_t v_338 = (i_207 * 18);
      int64_t v_339 = (i_207 * 39);
      for (long long i_208 = 0; i_208 < 18; ++i_208) {
        s125[(v_338 + i_208)] = ((s99[((v_339 + i_208) + 21)] * 0.040000000000000001) / 0.029999999999999999);
      }
    }
    for (long long i_209 = 0; i_209 < 42; ++i_209) {
      int64_t v_340 = (i_209 * 21);
      int64_t v_341 = (i_209 * 18);
      for (long long i_210 = 0; i_210 < 3; ++i_210) {
        s126[(v_340 + i_210)] = (-s125[(v_341 + i_210)]);
      }
    }
    for (long long i_211 = 0; i_211 < 42; ++i_211) {
      int64_t v663 = (i_211 * 18);
      s126[((i_211 * 21) + 3)] = (s125[v663] - s125[(v663 + 3)]);
    }
    for (long long i_212 = 0; i_212 < 42; ++i_212) {
      int64_t v_342 = (i_212 * 21);
      int64_t v_343 = (i_212 * 18);
      for (long long i_213 = 0; i_213 < 14; ++i_213) {
        int64_t v664 = (v_343 + i_213);
        s126[((v_342 + i_213) + 4)] = (s125[(v664 + 1)] - s125[(v664 + 4)]);
      }
    }
    for (long long i_214 = 0; i_214 < 42; ++i_214) {
      int64_t v_344 = (i_214 * 21);
      int64_t v_345 = (i_214 * 18);
      for (long long i_215 = 0; i_215 < 3; ++i_215) {
        s126[((v_344 + i_215) + 18)] = s125[((v_345 + i_215) + 15)];
      }
    }
    for (long long i_216 = 0; i_216 < 42; ++i_216) {
      int64_t v_346 = (i_216 * 39);
      int64_t v_349 = (i_216 * 24);
      int64_t v_364 = (i_216 * 21);
      for (long long i_217 = 0; i_217 < 6; ++i_217) {
        int64_t v_347 = (i_217 * 3);
        int64_t v_348 = (v_346 + v_347);
        int64_t v_350 = (v_349 + v_347);
        int64_t v_351 = (v_350 + 3);
        double v_352 = s100[v_351];
        int64_t v_353 = (i_217 * 54);
        int64_t v_354 = (v_350 + 4);
        double v_355 = s100[v_354];
        int64_t v_356 = (v_350 + 5);
        double v_357 = s100[v_356];
        int64_t v_358 = (v_350 + 6);
        double v_359 = s100[v_358];
        int64_t v_360 = (v_350 + 7);
        double v_361 = s100[v_360];
        int64_t v_362 = (v_350 + 8);
        double v_363 = s100[v_362];
        int64_t v_365 = (v_364 + v_347);
        int64_t v_366 = (v_365 + 3);
        double v_367 = s126[v_366];
        int64_t v_368 = (v_365 + 4);
        double v_369 = s126[v_368];
        int64_t v_370 = (v_365 + 5);
        double v_371 = s126[v_370];
        double v_372 = s100[v_350];
        int64_t v_373 = (v_350 + 1);
        double v_374 = s100[v_373];
        int64_t v_375 = (v_350 + 2);
        double v_376 = s100[v_375];
        double v_377 = s126[v_365];
        int64_t v_378 = (v_365 + 1);
        double v_379 = s126[v_378];
        int64_t v_380 = (v_365 + 2);
        double v_381 = s126[v_380];
        for (long long i_218 = 0; i_218 < 3; ++i_218) {
          int64_t v665 = (v_353 + i_218);
          s127[(v_348 + i_218)] = ((((((((((v_352 * s101[(v665 + 54)]) + (v_355 * s101[(v665 + 60)])) + (v_357 * s101[(v665 + 66)])) + (v_359 * s101[(v665 + 72)])) + (v_361 * s101[(v665 + 78)])) + (v_363 * s101[(v665 + 84)])) + (v_367 * s101[(v665 + 90)])) + (v_369 * s101[(v665 + 96)])) + (v_371 * s101[(v665 + 102)])) + (((((((((v_372 * s101[(v665 + 3)]) + (v_374 * s101[(v665 + 9)])) + (v_376 * s101[(v665 + 15)])) + (v_352 * s101[(v665 + 21)])) + (v_355 * s101[(v665 + 27)])) + (v_357 * s101[(v665 + 33)])) + (v_377 * s101[(v665 + 39)])) + (v_379 * s101[(v665 + 45)])) + (v_381 * s101[(v665 + 51)])));
        }
      }
    }
    for (long long i_219 = 0; i_219 < 42; ++i_219) {
      int64_t v_382 = (i_219 * 39);
      int64_t v_383 = (i_219 * 24);
      int64_t v_384 = (v_383 + 18);
      double v_385 = s100[v_384];
      int64_t v_386 = (v_383 + 19);
      double v_387 = s100[v_386];
      int64_t v_388 = (v_383 + 20);
      double v_389 = s100[v_388];
      int64_t v_390 = (v_383 + 21);
      double v_391 = s100[v_390];
      int64_t v_392 = (v_383 + 22);
      double v_393 = s100[v_392];
      int64_t v_394 = (v_383 + 23);
      double v_395 = s100[v_394];
      int64_t v_396 = (i_219 * 21);
      int64_t v_397 = (v_396 + 18);
      double v_398 = s126[v_397];
      int64_t v_399 = (v_396 + 19);
      double v_400 = s126[v_399];
      int64_t v_401 = (v_396 + 20);
      double v_402 = s126[v_401];
      for (long long i_220 = 0; i_220 < 3; ++i_220) {
        s127[((v_382 + i_220) + 18)] = (((((((((v_385 * s101[(i_220 + 327)]) + (v_387 * s101[(i_220 + 333)])) + (v_389 * s101[(i_220 + 339)])) + (v_391 * s101[(i_220 + 345)])) + (v_393 * s101[(i_220 + 351)])) + (v_395 * s101[(i_220 + 357)])) + (v_398 * s101[(i_220 + 363)])) + (v_400 * s101[(i_220 + 369)])) + (v_402 * s101[(i_220 + 375)]));
      }
    }
    for (long long i_221 = 0; i_221 < 42; ++i_221) {
      int64_t v666 = (i_221 * 39);
      s127[(v666 + 21)] = (s99[v666] * 0.040000000000000001);
    }
    for (long long i_222 = 0; i_222 < 42; ++i_222) {
      int64_t v_403 = (i_222 * 39);
      for (long long i_223 = 0; i_223 < 17; ++i_223) {
        int64_t v667 = (v_403 + i_223);
        s127[(v667 + 22)] = (s99[(v667 + 1)] * 0.040000000000000001);
      }
    }
    for (long long i_224 = 0; i_224 < 3; ++i_224) {
      int64_t v_404 = (i_224 * 42);
      for (long long i_225 = 0; i_225 < 42; ++i_225) {
        int64_t v668 = (((i_225 * 39) + i_224) + 18);
        s7[((i_225 + v_404) + 1638)] = ((((s76[v668] * 0.080000000000000002) + (s99[v668] * 0.040000000000000001)) + (s127[v668] * 0.040000000000000001)) + s2[((i_225 * 3) + i_224)]);
      }
    }
    for (long long it_9 = 0; it_9 < 7; ++it_9) {
      for (long long i_226 = 0; i_226 < 3; ++i_226) {
        int64_t v132 = (3 * it_9);
        s130[i_226] = (s36[((3 + v132) + i_226)] - s36[((0 + v132) + i_226)]);
      }
      double acc_55 = 0.0;
      for (long long r_55 = 0; r_55 < 3; ++r_55) {
        double v126 = s130[r_55];
        acc_55 = (acc_55 + (v126 * v126));
      }
      s131[0] = sqrt(acc_55);
      s132[0] = (0.0054999999999999997 / s131[0]);
      s133[0] = (1.6000000000000001 * (1.0 - s132[0]));
      s134[0] = (0.5 / s131[0]);
      double v_406 = s134[0];
      for (long long i_227 = 0; i_227 < 3; ++i_227) {
        double acc_56 = 0.0;
        int64_t v_405 = (i_227 + 1);
        for (long long r_56 = 0; r_56 < 3; ++r_56) {
          uint8_t v127 = ((i_227 <= r_56) && (r_56 < v_405));
          acc_56 = (acc_56 + (v127 ? (k_16[((int64_t)(v127 ? 1 : 0))] * s130[r_56]) : 0.0));
        }
        s135[i_227] = ((((acc_56 * 1.6000000000000001) * s132[0]) / s131[0]) * v_406);
      }
      double v_409 = s133[0];
      for (long long i_228 = 0; i_228 < 3; ++i_228) {
        int64_t v_407 = (i_228 * 3);
        int64_t v_408 = (i_228 + 1);
        double v_410 = s135[i_228];
        for (long long i_229 = 0; i_229 < 3; ++i_229) {
          uint8_t v133 = ((i_228 <= i_229) && (i_229 < v_408));
          s136[(v_407 + i_229)] = ((v133 ? (k_16[((int64_t)(v133 ? 1 : 0))] * v_409) : 0.0) + (2.0 * (v_410 * s130[i_229])));
        }
      }
      for (long long i_230 = 0; i_230 < 3; ++i_230) {
        int64_t v_411 = (i_230 * 6);
        int64_t v_412 = (i_230 * 3);
        for (long long i_231 = 0; i_231 < 3; ++i_231) {
          s129[((v_411 + i_231) + 39)] = s136[(v_412 + i_231)];
        }
      }
      for (long long i_232 = 0; i_232 < 3; ++i_232) {
        int64_t v_413 = (i_232 * 6);
        int64_t v_414 = (i_232 * 3);
        for (long long i_233 = 0; i_233 < 3; ++i_233) {
          s129[((v_413 + i_233) + 36)] = (-s136[(v_414 + i_233)]);
        }
      }
      for (long long i_234 = 0; i_234 < 3; ++i_234) {
        s137[i_234] = (2.0 * s130[i_234]);
      }
      for (long long i_235 = 0; i_235 < 3; ++i_235) {
        double acc_57 = 0.0;
        int64_t v_415 = (i_235 + 1);
        for (long long r_57 = 0; r_57 < 3; ++r_57) {
          uint8_t v128 = ((i_235 <= r_57) && (r_57 < v_415));
          acc_57 = (acc_57 + (v128 ? (s137[r_57] * k_16[((int64_t)(v128 ? 1 : 0))]) : 0.0));
        }
        s138[i_235] = (v_406 * acc_57);
      }
      for (long long i_236 = 0; i_236 < 3; ++i_236) {
        s139[i_236] = ((s132[0] * s138[i_236]) / s131[0]);
      }
      for (long long i_237 = 0; i_237 < 3; ++i_237) {
        s140[i_237] = (1.6000000000000001 * s139[i_237]);
      }
      double acc_58 = 0.0;
      for (long long r_58 = 0; r_58 < 3; ++r_58) {
        acc_58 = (acc_58 + (s40[((0 + (3 * it_9)) + r_58)] * s130[r_58]));
      }
      s141[0] = (acc_58 * 1.6000000000000001);
      s142[0] = ((s141[0] * s132[0]) / s131[0]);
      double v_417 = s142[0];
      for (long long i_238 = 0; i_238 < 3; ++i_238) {
        double acc_59 = 0.0;
        int64_t v_416 = (i_238 + 1);
        for (long long r_59 = 0; r_59 < 3; ++r_59) {
          uint8_t v129 = ((i_238 <= r_59) && (r_59 < v_416));
          acc_59 = (acc_59 + (v129 ? (s40[((0 + (3 * it_9)) + r_59)] * k_16[((int64_t)(v129 ? 1 : 0))]) : 0.0));
        }
        double v134 = s138[i_238];
        double v135 = s131[0];
        s143[i_238] = (((((((acc_59 * 1.6000000000000001) * s132[0]) - (s141[0] * s139[i_238])) - (v_417 * v134)) / v135) * v_406) - (v_417 * ((v_406 * v134) / v135)));
      }
      s144[0] = (v_417 * v_406);
      double v_418 = s144[0];
      for (long long i_239 = 0; i_239 < 3; ++i_239) {
        s145[i_239] = v_418;
      }
      for (long long i_240 = 0; i_240 < 3; ++i_240) {
        int64_t v_419 = (i_240 * 3);
        double v_420 = s140[i_240];
        double v_421 = s143[i_240];
        int64_t v_422 = (i_240 + 1);
        for (long long i_241 = 0; i_241 < 3; ++i_241) {
          uint8_t v136 = ((i_240 <= i_241) && (i_241 < v_422));
          s146[(v_419 + i_241)] = ((s40[((0 + (3 * it_9)) + i_241)] * v_420) + (2.0 * ((v_421 * s130[i_241]) + (v136 ? (s145[i_241] * k_16[((int64_t)(v136 ? 1 : 0))]) : 0.0))));
        }
      }
      for (long long i_242 = 0; i_242 < 3; ++i_242) {
        int64_t v_423 = (i_242 * 6);
        int64_t v_424 = (i_242 * 3);
        for (long long i_243 = 0; i_243 < 3; ++i_243) {
          s129[((v_423 + i_243) + 21)] = s146[(v_424 + i_243)];
        }
      }
      for (long long i_244 = 0; i_244 < 3; ++i_244) {
        int64_t v_425 = (i_244 * 6);
        int64_t v_426 = (i_244 * 3);
        for (long long i_245 = 0; i_245 < 3; ++i_245) {
          s129[((v_425 + i_245) + 18)] = (-s146[(v_426 + i_245)]);
        }
      }
      for (long long i_246 = 0; i_246 < 3; ++i_246) {
        double acc_60 = 0.0;
        int64_t v_427 = (i_246 + 1);
        for (long long r_60 = 0; r_60 < 3; ++r_60) {
          uint8_t v130 = ((i_246 <= r_60) && (r_60 < v_427));
          acc_60 = (acc_60 + (v130 ? (s137[r_60] * k_17[((int64_t)(v130 ? 1 : 0))]) : 0.0));
        }
        s147[i_246] = (v_406 * acc_60);
      }
      for (long long i_247 = 0; i_247 < 3; ++i_247) {
        s148[i_247] = ((s132[0] * s147[i_247]) / s131[0]);
      }
      for (long long i_248 = 0; i_248 < 3; ++i_248) {
        s149[i_248] = (1.6000000000000001 * s148[i_248]);
      }
      for (long long i_249 = 0; i_249 < 3; ++i_249) {
        double acc_61 = 0.0;
        int64_t v_428 = (i_249 + 1);
        for (long long r_61 = 0; r_61 < 3; ++r_61) {
          uint8_t v131 = ((i_249 <= r_61) && (r_61 < v_428));
          acc_61 = (acc_61 + (v131 ? (s40[((0 + (3 * it_9)) + r_61)] * k_17[((int64_t)(v131 ? 1 : 0))]) : 0.0));
        }
        double v137 = s147[i_249];
        double v138 = s131[0];
        s150[i_249] = (((((((acc_61 * 1.6000000000000001) * s132[0]) - (s141[0] * s148[i_249])) - (v_417 * v137)) / v138) * v_406) - (v_417 * ((v_406 * v137) / v138)));
      }
      for (long long i_250 = 0; i_250 < 3; ++i_250) {
        int64_t v_429 = (i_250 * 3);
        double v_430 = s149[i_250];
        double v_431 = s150[i_250];
        int64_t v_432 = (i_250 + 1);
        for (long long i_251 = 0; i_251 < 3; ++i_251) {
          uint8_t v139 = ((i_250 <= i_251) && (i_251 < v_432));
          s151[(v_429 + i_251)] = ((s40[((0 + (3 * it_9)) + i_251)] * v_430) + (2.0 * ((v_431 * s130[i_251]) + (v139 ? (s145[i_251] * k_17[((int64_t)(v139 ? 1 : 0))]) : 0.0))));
        }
      }
      for (long long i_252 = 0; i_252 < 3; ++i_252) {
        int64_t v_433 = (i_252 * 6);
        int64_t v_434 = (i_252 * 3);
        for (long long i_253 = 0; i_253 < 3; ++i_253) {
          s129[((v_433 + i_253) + 3)] = s151[(v_434 + i_253)];
        }
      }
      for (long long i_254 = 0; i_254 < 3; ++i_254) {
        int64_t v_435 = (i_254 * 6);
        int64_t v_436 = (i_254 * 3);
        for (long long i_255 = 0; i_255 < 3; ++i_255) {
          s129[(v_435 + i_255)] = (-s151[(v_436 + i_255)]);
        }
      }
      for (long long i_256 = 0; i_256 < 54; ++i_256) {
        s128[((it_9 * 54) + i_256)] = s129[(0 + i_256)];
      }
    }
    for (long long i_257 = 0; i_257 < 42; ++i_257) {
      int64_t v_437 = (i_257 * 18);
      int64_t v_438 = (i_257 * 39);
      for (long long i_258 = 0; i_258 < 18; ++i_258) {
        s152[(v_437 + i_258)] = ((s127[((v_438 + i_258) + 21)] * 0.040000000000000001) / 0.029999999999999999);
      }
    }
    for (long long i_259 = 0; i_259 < 42; ++i_259) {
      int64_t v_439 = (i_259 * 21);
      int64_t v_440 = (i_259 * 18);
      for (long long i_260 = 0; i_260 < 3; ++i_260) {
        s153[(v_439 + i_260)] = (-s152[(v_440 + i_260)]);
      }
    }
    for (long long i_261 = 0; i_261 < 42; ++i_261) {
      int64_t v669 = (i_261 * 18);
      s153[((i_261 * 21) + 3)] = (s152[v669] - s152[(v669 + 3)]);
    }
    for (long long i_262 = 0; i_262 < 42; ++i_262) {
      int64_t v_441 = (i_262 * 21);
      int64_t v_442 = (i_262 * 18);
      for (long long i_263 = 0; i_263 < 14; ++i_263) {
        int64_t v670 = (v_442 + i_263);
        s153[((v_441 + i_263) + 4)] = (s152[(v670 + 1)] - s152[(v670 + 4)]);
      }
    }
    for (long long i_264 = 0; i_264 < 42; ++i_264) {
      int64_t v_443 = (i_264 * 21);
      int64_t v_444 = (i_264 * 18);
      for (long long i_265 = 0; i_265 < 3; ++i_265) {
        s153[((v_443 + i_265) + 18)] = s152[((v_444 + i_265) + 15)];
      }
    }
    for (long long i_266 = 0; i_266 < 3; ++i_266) {
      int64_t v_445 = (i_266 * 42);
      int64_t v_446 = (i_266 + 363);
      double v_447 = s128[v_446];
      int64_t v_448 = (i_266 + 369);
      double v_449 = s128[v_448];
      int64_t v_450 = (i_266 + 375);
      double v_451 = s128[v_450];
      for (long long i_267 = 0; i_267 < 42; ++i_267) {
        int64_t v671 = (((i_267 * 39) + i_266) + 18);
        int64_t v672 = (i_267 * 21);
        s7[((i_267 + v_445) + 756)] = ((((s76[v671] + s99[v671]) + s127[v671]) + ((((k_18[i_267] ? s128[(k_19[i_267] + (i_266 * k_20[i_267]))] : 0.0) + (s153[(v672 + 18)] * v_447)) + (s153[(v672 + 19)] * v_449)) + (s153[(v672 + 20)] * v_451))) + s3[v671]);
      }
    }
    for (long long i_268 = 0; i_268 < 6; ++i_268) {
      int64_t v_452 = (i_268 * 126);
      int64_t v_454 = (i_268 * 3);
      int64_t v_455 = (i_268 * 54);
      for (long long i_269 = 0; i_269 < 3; ++i_269) {
        int64_t v_453 = (i_269 * 42);
        int64_t v_456 = (v_455 + i_269);
        int64_t v_457 = (v_456 + 90);
        double v_458 = s128[v_457];
        int64_t v_459 = (v_456 + 96);
        double v_460 = s128[v_459];
        int64_t v_461 = (v_456 + 102);
        double v_462 = s128[v_461];
        int64_t v_463 = (v_456 + 39);
        double v_464 = s128[v_463];
        int64_t v_465 = (v_456 + 45);
        double v_466 = s128[v_465];
        int64_t v_467 = (v_456 + 51);
        double v_468 = s128[v_467];
        for (long long i_270 = 0; i_270 < 42; ++i_270) {
          int64_t v673 = (((i_270 * 39) + v_454) + i_269);
          int64_t v674 = ((i_270 * 6) + i_268);
          int64_t v675 = ((i_270 * 21) + v_454);
          s7[((i_270 + v_452) + v_453)] = ((((s76[v673] + s99[v673]) + s127[v673]) + (((((k_21[v674] ? s128[(k_22[v674] + (i_269 * k_23[v674]))] : 0.0) + (s153[(v675 + 3)] * v_458)) + (s153[(v675 + 4)] * v_460)) + (s153[(v675 + 5)] * v_462)) + ((((k_24[v674] ? s128[(k_25[v674] + (i_269 * k_26[v674]))] : 0.0) + (s153[v675] * v_464)) + (s153[(v675 + 1)] * v_466)) + (s153[(v675 + 2)] * v_468)))) + s3[v673]);
        }
      }
    }
    for (long long i_271 = 0; i_271 < 18; ++i_271) {
      int64_t v_469 = (i_271 * 42);
      for (long long i_272 = 0; i_272 < 42; ++i_272) {
        int64_t v676 = ((i_272 * 39) + i_271);
        int64_t v677 = (v676 + 21);
        s7[((i_272 + v_469) + 882)] = ((((s76[v677] + s99[v677]) + s127[v677]) + (s127[v676] * 0.040000000000000001)) + s3[v677]);
      }
    }
    for (long long i_273 = 0; i_273 < 1806; ++i_273) {
      s5[((it * 1806) + i_273)] = s7[(0 + i_273)];
    }
  }
  for (long long i_274 = 0; i_274 < 24; ++i_274) {
    int64_t v_471 = (i_274 * 1806);
    for (long long i_275 = 0; i_275 < 43; ++i_275) {
      int64_t v_470 = (i_275 * 42);
      for (long long i_276 = 0; i_276 < 42; ++i_276) {
        int64_t v678 = (((v_470 + i_276) + v_471) + 1806);
        stages[v678] = s5[v678];
      }
    }
  }
  for (long long i_277 = 0; i_277 < 39; ++i_277) {
    s0[i_277] = z_x_N[i_277];
  }
  paper_M6_N25_stages_initial_hess_raw(s0, initial_state, lam_g, s1);
  for (long long i_278 = 0; i_278 < 43; ++i_278) {
    int64_t v_472 = (i_278 * 42);
    uint8_t v_473 = (i_278 < 39);
    int64_t v_474 = (i_278 < 38 ? i_278 : 38);
    int64_t v_475 = (v_474 * 39);
    uint8_t v_476 = (i_278 < 42);
    for (long long i_279 = 0; i_279 < 42; ++i_279) {
      int64_t v679 = (v_472 + i_279);
      int64_t v680 = (i_279 < 38 ? i_279 : 38);
      stages[v679] = (s5[v679] + ((i_279 < 39) ? (v_473 ? s1[(v_475 + v680)] : (v_476 ? 0.0 : s1[(v680 + 1521)])) : 0.0));
    }
  }
  for (long long i_280 = 0; i_280 < 39; ++i_280) {
    s0[i_280] = z_x_N[(i_280 + 1050)];
  }
  for (long long i_281 = 0; i_281 < 0; ++i_281) {
    s58[i_281] = lam_g[1089];
  }
  paper_M6_N25_stages_terminal_hess_raw(s0, lam_f, s58, terminal);
}

int paper_M6_N25_stages_mapped_hess_abi(const void* const* arg, void* const* res, paper_M6_N25_stages_mapped_hess_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  if (!w) return SCALY_ERR_NULL_WORK;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!arg[2]) return SCALY_ERR_NULL_INPUT;
  if (!arg[3]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
  SCALY_KERNEL_paper_M6_N25_stages_mapped_hess((const double*)arg[0], (const double*)arg[1], (const double*)arg[2], (const double*)arg[3], (double*)res[0], (double*)res[1], (double*)w->f64);
  return SCALY_SUCCESS;
}

void paper_M6_N25_stages_mapped_hess(const paper_M6_N25_stages_mapped_hess_z_x_N_t* z_x_N, const paper_M6_N25_stages_mapped_hess_initial_state_t* initial_state, const paper_M6_N25_stages_mapped_hess_lam_f_t* lam_f, const paper_M6_N25_stages_mapped_hess_lam_g_t* lam_g, paper_M6_N25_stages_mapped_hess_stages_t* stages, paper_M6_N25_stages_mapped_hess_terminal_t* terminal, paper_M6_N25_stages_mapped_hess_workspace_t* w) {
  SCALY_KERNEL_paper_M6_N25_stages_mapped_hess((const double*)z_x_N->data, (const double*)initial_state->data, (const double*)lam_f->data, (const double*)lam_g->data, (double*)stages->data, (double*)terminal->data, (double*)w->f64);
}

#ifdef __cplusplus
}
#endif
