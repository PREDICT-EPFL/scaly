/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * vector_width=4, dialect=gnu, vector_libm=glibc, reciprocal=False, frame_budget=65536
 * Math library: glibc x86-64; tanh requires glibc >= 2.35
 * gcc -O3 -march=native -mno-avx512f -fno-math-errno -c run.c
 * clang -O3 -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec -c run.c
 * Link with: -lmvec -lm
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "Scaly nonfinite-value semantics cannot be compiled with -ffast-math or -ffinite-math-only"
#endif
typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));
#define SCALY_VECTOR_WIDTH 4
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
#ifndef SCALY_TYPES_run
#define SCALY_TYPES_run
typedef struct { SCALY_ALIGNAS(16) double data[39]; } run_K_t;
typedef struct { SCALY_ALIGNAS(16) double data[28]; } run_b_t;
typedef struct { SCALY_ALIGNAS(16) double data[39]; } run_L_pos_t;
typedef struct { SCALY_ALIGNAS(16) int32_t data[1]; } run_status_pos_t;
typedef struct { SCALY_ALIGNAS(16) double data[39]; } run_L_sym_t;
typedef struct { SCALY_ALIGNAS(16) double data[14]; } run_d_t;
typedef struct { SCALY_ALIGNAS(16) int32_t data[1]; } run_status_sym_t;
typedef struct { SCALY_ALIGNAS(16) double data[28]; } run_x_pos_t;
typedef struct { SCALY_ALIGNAS(16) double data[14]; } run_x_sym_t;
typedef struct {
  unsigned char unused;
} run_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, const double* s0, const double* s11, double* s12) {
  int64_t v39[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v39[k] = ((i + k) < 13 ? (i + k) : 13);
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&s0[v39[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = s0[v39[k]];
  lanes_4_4_4_4_vec l_2;
  if (n == SCALY_WIDTH_4_4_4_4) l_2 = *(const lanes_4_4_4_4_vec_mem*)(&s11[v39[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2[k] = s11[v39[k]];
  lanes_4_4_4_4_vec_st(&s12[(v39[0]) + 0], (l / l_2), n);
}
static inline void solve_sym_sparse_natural_14x14_p6e98dd11_14_t9e26d8_raw(const double* K, const double* B, double* X, int32_t* status) {
  double s0[14];
  double s1[39];
  int64_t s2[15];
  int64_t s3[39];
  int64_t s4[39];
  int64_t s5[14];
  int64_t s6[14];
  int64_t s7[14];
  int64_t s8[15];
  int64_t s9[25];
  int64_t s10[25];
  double s11[14];
  double s12[14];
  int32_t s13[2];
  int64_t s14[1];
  int64_t s15[1];
  int64_t s16[1];
  int64_t s17[1];
  int64_t s18[1];
  int64_t s19[1];
  int64_t s20[1];
  int64_t s21[1];
  int64_t s22[1];
  double s23[1];
  int64_t s24[1];
  int64_t s25[1];
  double s26[1];
  int64_t s27[1];
  int64_t s28[1];
  int64_t s29[1];
  s0[0] = B[0];
  *(double2*)(s1) = (double2){1.0, 0.0};
  *(double2*)(s1 + 2) = (double2){0.0, 1.0};
  *(double2*)(s1 + 4) = (double2){0.0, 0.0};
  *(double2*)(s1 + 6) = (double2){1.0, 0.0};
  *(double2*)(s1 + 8) = (double2){0.0, 1.0};
  *(double2*)(s1 + 10) = (double2){0.0, 0.0};
  *(double2*)(s1 + 12) = (double2){1.0, 0.0};
  *(double2*)(s1 + 14) = (double2){0.0, 1.0};
  *(double2*)(s1 + 16) = (double2){0.0, 0.0};
  *(double2*)(s1 + 18) = (double2){1.0, 0.0};
  *(double2*)(s1 + 20) = (double2){0.0, 1.0};
  *(double2*)(s1 + 22) = (double2){0.0, 0.0};
  *(double2*)(s1 + 24) = (double2){1.0, 0.0};
  *(double2*)(s1 + 26) = (double2){0.0, 1.0};
  *(double2*)(s1 + 28) = (double2){0.0, 0.0};
  *(double2*)(s1 + 30) = (double2){1.0, 0.0};
  *(double2*)(s1 + 32) = (double2){0.0, 1.0};
  *(double2*)(s1 + 34) = (double2){0.0, 0.0};
  *(double2*)(s1 + 36) = (double2){1.0, 0.0};
  s1[38] = 1.0;
  s2[0] = 0;
  s2[1] = 3;
  s2[2] = 6;
  s2[3] = 9;
  s2[4] = 12;
  s2[5] = 15;
  s2[6] = 18;
  s2[7] = 21;
  s2[8] = 24;
  s2[9] = 27;
  s2[10] = 30;
  s2[11] = 33;
  s2[12] = 36;
  s2[13] = 38;
  s2[14] = 39;
  s3[0] = 0;
  s3[1] = 1;
  s3[2] = 2;
  s3[3] = 1;
  s3[4] = 2;
  s3[5] = 3;
  s3[6] = 2;
  s3[7] = 3;
  s3[8] = 4;
  s3[9] = 3;
  s3[10] = 4;
  s3[11] = 5;
  s3[12] = 4;
  s3[13] = 5;
  s3[14] = 6;
  s3[15] = 5;
  s3[16] = 6;
  s3[17] = 7;
  s3[18] = 6;
  s3[19] = 7;
  s3[20] = 8;
  s3[21] = 7;
  s3[22] = 8;
  s3[23] = 9;
  s3[24] = 8;
  s3[25] = 9;
  s3[26] = 10;
  s3[27] = 9;
  s3[28] = 10;
  s3[29] = 11;
  s3[30] = 10;
  s3[31] = 11;
  s3[32] = 12;
  s3[33] = 11;
  s3[34] = 12;
  s3[35] = 13;
  s3[36] = 12;
  s3[37] = 13;
  s3[38] = 13;
  s4[0] = 0;
  s4[1] = 1;
  s4[2] = 3;
  s4[3] = 2;
  s4[4] = 4;
  s4[5] = 6;
  s4[6] = 5;
  s4[7] = 7;
  s4[8] = 9;
  s4[9] = 8;
  s4[10] = 10;
  s4[11] = 12;
  s4[12] = 11;
  s4[13] = 13;
  s4[14] = 15;
  s4[15] = 14;
  s4[16] = 16;
  s4[17] = 18;
  s4[18] = 17;
  s4[19] = 19;
  s4[20] = 21;
  s4[21] = 20;
  s4[22] = 22;
  s4[23] = 24;
  s4[24] = 23;
  s4[25] = 25;
  s4[26] = 27;
  s4[27] = 26;
  s4[28] = 28;
  s4[29] = 30;
  s4[30] = 29;
  s4[31] = 31;
  s4[32] = 33;
  s4[33] = 32;
  s4[34] = 34;
  s4[35] = 36;
  s4[36] = 35;
  s4[37] = 37;
  s4[38] = 38;
  s5[0] = 0;
  s5[1] = 2;
  s5[2] = 5;
  s5[3] = 8;
  s5[4] = 11;
  s5[5] = 14;
  s5[6] = 17;
  s5[7] = 20;
  s5[8] = 23;
  s5[9] = 26;
  s5[10] = 29;
  s5[11] = 32;
  s5[12] = 35;
  s5[13] = 38;
  s6[0] = 1;
  s6[1] = 4;
  s6[2] = 7;
  s6[3] = 10;
  s6[4] = 13;
  s6[5] = 16;
  s6[6] = 19;
  s6[7] = 22;
  s6[8] = 25;
  s6[9] = 28;
  s6[10] = 31;
  s6[11] = 34;
  s6[12] = 37;
  s6[13] = 39;
  s7[0] = 3;
  s7[1] = 6;
  s7[2] = 9;
  s7[3] = 12;
  s7[4] = 15;
  s7[5] = 18;
  s7[6] = 21;
  s7[7] = 24;
  s7[8] = 27;
  s7[9] = 30;
  s7[10] = 33;
  s7[11] = 36;
  s7[12] = 38;
  s7[13] = 39;
  s8[0] = 0;
  s8[1] = 0;
  s8[2] = 1;
  s8[3] = 3;
  s8[4] = 5;
  s8[5] = 7;
  s8[6] = 9;
  s8[7] = 11;
  s8[8] = 13;
  s8[9] = 15;
  s8[10] = 17;
  s8[11] = 19;
  s8[12] = 21;
  s8[13] = 23;
  s8[14] = 25;
  s9[0] = 0;
  s9[1] = 0;
  s9[2] = 1;
  s9[3] = 1;
  s9[4] = 2;
  s9[5] = 2;
  s9[6] = 3;
  s9[7] = 3;
  s9[8] = 4;
  s9[9] = 4;
  s9[10] = 5;
  s9[11] = 5;
  s9[12] = 6;
  s9[13] = 6;
  s9[14] = 7;
  s9[15] = 7;
  s9[16] = 8;
  s9[17] = 8;
  s9[18] = 9;
  s9[19] = 9;
  s9[20] = 10;
  s9[21] = 10;
  s9[22] = 11;
  s9[23] = 11;
  s9[24] = 12;
  s10[0] = 1;
  s10[1] = 2;
  s10[2] = 4;
  s10[3] = 5;
  s10[4] = 7;
  s10[5] = 8;
  s10[6] = 10;
  s10[7] = 11;
  s10[8] = 13;
  s10[9] = 14;
  s10[10] = 16;
  s10[11] = 17;
  s10[12] = 19;
  s10[13] = 20;
  s10[14] = 22;
  s10[15] = 23;
  s10[16] = 25;
  s10[17] = 26;
  s10[18] = 28;
  s10[19] = 29;
  s10[20] = 31;
  s10[21] = 32;
  s10[22] = 34;
  s10[23] = 35;
  s10[24] = 37;
  for (long long i = 0; i < 14; ++i) {
    s11[i] = 0.0;
  }
  for (long long i_2 = 0; i_2 < 14; ++i_2) {
    s12[i_2] = 0.0;
  }
  for (long long i_3 = 0; i_3 < 1; ++i_3) {
    s13[i_3] = 0;
  }
  for (long long i_loop = 0; i_loop < 14; ++i_loop) {
    s14[0] = i_loop;
    int64_t v16 = s14[0];
    int64_t v17 = s2[((int64_t)(v16))];
    s15[0] = v17;
    int64_t v18 = ((int64_t)(((uint64_t)(v16)) + ((uint64_t)(1))));
    s16[0] = v18;
    s17[0] = ((int64_t)(((uint64_t)(s2[((int64_t)(v18))])) - ((uint64_t)(v17))));
    for (long long i_loop_2 = 0; i_loop_2 < ((s17[0] > 0 ? s17[0] : 0) < 14 ? (s17[0] > 0 ? s17[0] : 0) : 14); ++i_loop_2) {
      s18[0] = i_loop_2;
      int64_t v0 = ((int64_t)(((uint64_t)(s18[0])) + ((uint64_t)(s15[0]))));
      int64_t v1 = ((int64_t)(v0));
      int64_t v2 = s3[v1];
      double v3 = K[((int64_t)(s4[v1]))];
      s12[v2] = v3;
    }
    int64_t v19 = s8[((int64_t)(s14[0]))];
    s19[0] = v19;
    s20[0] = ((int64_t)(((uint64_t)(s8[((int64_t)(s16[0]))])) - ((uint64_t)(v19))));
    for (long long i_loop_3 = 0; i_loop_3 < ((s20[0] > 0 ? s20[0] : 0) < 14 ? (s20[0] > 0 ? s20[0] : 0) : 14); ++i_loop_3) {
      s21[0] = i_loop_3;
      int64_t v8 = ((int64_t)(((uint64_t)(s21[0])) + ((uint64_t)(s19[0]))));
      int64_t v9 = ((int64_t)(v8));
      int64_t v10 = s9[v9];
      int64_t v11 = s10[v9];
      s22[0] = v11;
      int64_t v12 = ((int64_t)(v10));
      s23[0] = (s11[v12] * s1[((int64_t)(v11))]);
      s24[0] = ((int64_t)(((uint64_t)(s7[v12])) - ((uint64_t)(v11))));
      for (long long i_loop_4 = 0; i_loop_4 < ((s24[0] > 0 ? s24[0] : 0) < 14 ? (s24[0] > 0 ? s24[0] : 0) : 14); ++i_loop_4) {
        s25[0] = i_loop_4;
        int64_t v4 = ((int64_t)(((uint64_t)(s25[0])) + ((uint64_t)(s22[0]))));
        int64_t v5 = ((int64_t)(v4));
        int64_t v6 = s3[v5];
        double v7 = (s12[((int64_t)(v6))] - (s1[v5] * s23[0]));
        s12[v6] = v7;
      }
    }
    int64_t v20 = ((int64_t)(s14[0]));
    s26[0] = s12[v20];
    int64_t v21 = s6[v20];
    s27[0] = v21;
    s28[0] = ((int64_t)(((uint64_t)(s7[v20])) - ((uint64_t)(v21))));
    for (long long i_loop_5 = 0; i_loop_5 < ((s28[0] > 0 ? s28[0] : 0) < 14 ? (s28[0] > 0 ? s28[0] : 0) : 14); ++i_loop_5) {
      s29[0] = i_loop_5;
      int64_t v13 = ((int64_t)(((uint64_t)(s29[0])) + ((uint64_t)(s27[0]))));
      int64_t v14 = s3[((int64_t)(v13))];
      double v15 = (s12[((int64_t)(v14))] / s26[0]);
      s1[v13] = v15;
      s12[v14] = 0.0;
    }
    int64_t v22 = s14[0];
    double v23 = s26[0];
    s11[v22] = v23;
    int64_t v24 = s5[((int64_t)(v22))];
    int32_t v25 = s13[(i_loop % 2)];
    s13[((i_loop + 1) % 2)] = ((int32_t)(((((2.2204460492503131e-16 * fabs((((0 <= v24) && (v24 < 39)) ? K[((v24 < 38 ? v24 : 38) > 0 ? (v24 < 38 ? v24 : 38) : 0)] : 0.0))) < fabs(v23)) && (isfinite(v23) != 0)) || (v25 != 0)) ? v25 : ((int32_t)(s16[0]))));
  }
  for (long long i_4 = 0; i_4 < 1; ++i_4) {
    status[i_4] = s13[i_4];
  }
  double v26 = B[0];
  double v27 = (B[1] - (s1[1] * v26));
  double v28 = ((B[2] - (s1[2] * v26)) - (s1[4] * v27));
  *(double2*)(s0 + 1) = (double2){v27, v28};
  double v29 = ((B[3] - (s1[5] * v27)) - (s1[7] * v28));
  double v30 = ((B[4] - (s1[8] * v28)) - (s1[10] * v29));
  *(double2*)(s0 + 3) = (double2){v29, v30};
  double v31 = ((B[5] - (s1[11] * v29)) - (s1[13] * v30));
  double v32 = ((B[6] - (s1[14] * v30)) - (s1[16] * v31));
  *(double2*)(s0 + 5) = (double2){v31, v32};
  double v33 = ((B[7] - (s1[17] * v31)) - (s1[19] * v32));
  double v34 = ((B[8] - (s1[20] * v32)) - (s1[22] * v33));
  *(double2*)(s0 + 7) = (double2){v33, v34};
  double v35 = ((B[9] - (s1[23] * v33)) - (s1[25] * v34));
  double v36 = ((B[10] - (s1[26] * v34)) - (s1[28] * v35));
  *(double2*)(s0 + 9) = (double2){v35, v36};
  double v37 = ((B[11] - (s1[29] * v35)) - (s1[31] * v36));
  double v38 = ((B[12] - (s1[32] * v36)) - (s1[34] * v37));
  *(double2*)(s0 + 11) = (double2){v37, v38};
  s0[13] = ((B[13] - (s1[35] * v37)) - (s1[37] * v38));
  for (long long i_5_start = 0; i_5_start <= 14 - SCALY_WIDTH_4_4_4_4; i_5_start += SCALY_WIDTH_4_4_4_4) {
    lanes_2(i_5_start, SCALY_WIDTH_4_4_4_4, s0, s11, s12);
  }
#if (14 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_2(14 - 14 % SCALY_WIDTH_4_4_4_4, 14 % SCALY_WIDTH_4_4_4_4, s0, s11, s12);
#endif
  double v40 = s12[13];
  double v41 = (s12[12] - (s1[37] * v40));
  double v42 = ((s12[11] - (s1[34] * v41)) - (s1[35] * v40));
  double v43 = ((s12[10] - (s1[31] * v42)) - (s1[32] * v41));
  double v44 = ((s12[9] - (s1[28] * v43)) - (s1[29] * v42));
  double v45 = ((s12[8] - (s1[25] * v44)) - (s1[26] * v43));
  double v46 = ((s12[7] - (s1[22] * v45)) - (s1[23] * v44));
  double v47 = ((s12[6] - (s1[19] * v46)) - (s1[20] * v45));
  double v48 = ((s12[5] - (s1[16] * v47)) - (s1[17] * v46));
  double v49 = ((s12[4] - (s1[13] * v48)) - (s1[14] * v47));
  double v50 = ((s12[3] - (s1[10] * v49)) - (s1[11] * v48));
  double v51 = ((s12[2] - (s1[7] * v50)) - (s1[8] * v49));
  double v52 = ((s12[1] - (s1[4] * v51)) - (s1[5] * v50));
  *(double2*)(X) = (double2){((s12[0] - (s1[1] * v52)) - (s1[2] * v51)), v52};
  *(double2*)(X + 2) = (double2){v51, v50};
  *(double2*)(X + 4) = (double2){v49, v48};
  *(double2*)(X + 6) = (double2){v47, v46};
  *(double2*)(X + 8) = (double2){v45, v44};
  *(double2*)(X + 10) = (double2){v43, v42};
  *(double2*)(X + 12) = (double2){v41, v40};
}

static inline void solve_pos_sparse_natural_14x14_p6e98dd11_14x2_t9e26d8_raw(const double* K, const double* B, double* X, int32_t* status) {
  double v0 = K[0];
  double v1 = sqrt(v0);
  double v2 = (B[0] / v1);
  double v3 = (K[1] / v1);
  double v4 = K[2];
  double v5 = (v4 - (v3 * v3));
  double v6 = sqrt(v5);
  double v7 = ((B[2] - (v3 * v2)) / v6);
  double v8 = (K[3] / v1);
  double v9 = ((K[4] - (v8 * v3)) / v6);
  double v10 = K[5];
  double v11 = ((v10 - (v8 * v8)) - (v9 * v9));
  double v12 = sqrt(v11);
  double v13 = (((B[4] - (v8 * v2)) - (v9 * v7)) / v12);
  double v14 = (K[6] / v6);
  double v15 = ((K[7] - (v14 * v9)) / v12);
  double v16 = K[8];
  double v17 = ((v16 - (v14 * v14)) - (v15 * v15));
  double v18 = sqrt(v17);
  double v19 = (((B[6] - (v14 * v7)) - (v15 * v13)) / v18);
  double v20 = (K[9] / v12);
  double v21 = ((K[10] - (v20 * v15)) / v18);
  double v22 = K[11];
  double v23 = ((v22 - (v20 * v20)) - (v21 * v21));
  double v24 = sqrt(v23);
  double v25 = (((B[8] - (v20 * v13)) - (v21 * v19)) / v24);
  double v26 = (K[12] / v18);
  double v27 = ((K[13] - (v26 * v21)) / v24);
  double v28 = K[14];
  double v29 = ((v28 - (v26 * v26)) - (v27 * v27));
  double v30 = sqrt(v29);
  double v31 = (((B[10] - (v26 * v19)) - (v27 * v25)) / v30);
  double v32 = (K[15] / v24);
  double v33 = ((K[16] - (v32 * v27)) / v30);
  double v34 = K[17];
  double v35 = ((v34 - (v32 * v32)) - (v33 * v33));
  double v36 = sqrt(v35);
  double v37 = (((B[12] - (v32 * v25)) - (v33 * v31)) / v36);
  double v38 = (K[18] / v30);
  double v39 = ((K[19] - (v38 * v33)) / v36);
  double v40 = K[20];
  double v41 = ((v40 - (v38 * v38)) - (v39 * v39));
  double v42 = sqrt(v41);
  double v43 = (((B[14] - (v38 * v31)) - (v39 * v37)) / v42);
  double v44 = (K[21] / v36);
  double v45 = ((K[22] - (v44 * v39)) / v42);
  double v46 = K[23];
  double v47 = ((v46 - (v44 * v44)) - (v45 * v45));
  double v48 = sqrt(v47);
  double v49 = (((B[16] - (v44 * v37)) - (v45 * v43)) / v48);
  double v50 = (K[24] / v42);
  double v51 = ((K[25] - (v50 * v45)) / v48);
  double v52 = K[26];
  double v53 = ((v52 - (v50 * v50)) - (v51 * v51));
  double v54 = sqrt(v53);
  double v55 = (((B[18] - (v50 * v43)) - (v51 * v49)) / v54);
  double v56 = (K[27] / v48);
  double v57 = ((K[28] - (v56 * v51)) / v54);
  double v58 = K[29];
  double v59 = ((v58 - (v56 * v56)) - (v57 * v57));
  double v60 = sqrt(v59);
  double v61 = (((B[20] - (v56 * v49)) - (v57 * v55)) / v60);
  double v62 = (K[30] / v54);
  double v63 = ((K[31] - (v62 * v57)) / v60);
  double v64 = K[32];
  double v65 = ((v64 - (v62 * v62)) - (v63 * v63));
  double v66 = sqrt(v65);
  double v67 = (((B[22] - (v62 * v55)) - (v63 * v61)) / v66);
  double v68 = (K[33] / v60);
  double v69 = ((K[34] - (v68 * v63)) / v66);
  double v70 = K[35];
  double v71 = ((v70 - (v68 * v68)) - (v69 * v69));
  double v72 = sqrt(v71);
  double v73 = (((B[24] - (v68 * v61)) - (v69 * v67)) / v72);
  double v74 = (K[36] / v66);
  double v75 = ((K[37] - (v74 * v69)) / v72);
  double v76 = K[38];
  double v77 = ((v76 - (v74 * v74)) - (v75 * v75));
  double v78 = sqrt(v77);
  double v79 = ((((B[26] - (v74 * v67)) - (v75 * v73)) / v78) / v78);
  double v80 = ((v73 - (v75 * v79)) / v72);
  double v81 = (((v67 - (v69 * v80)) - (v74 * v79)) / v66);
  double v82 = (((v61 - (v63 * v81)) - (v68 * v80)) / v60);
  double v83 = (((v55 - (v57 * v82)) - (v62 * v81)) / v54);
  double v84 = (((v49 - (v51 * v83)) - (v56 * v82)) / v48);
  double v85 = (((v43 - (v45 * v84)) - (v50 * v83)) / v42);
  double v86 = (((v37 - (v39 * v85)) - (v44 * v84)) / v36);
  double v87 = (((v31 - (v33 * v86)) - (v38 * v85)) / v30);
  double v88 = (((v25 - (v27 * v87)) - (v32 * v86)) / v24);
  double v89 = (((v19 - (v21 * v88)) - (v26 * v87)) / v18);
  double v90 = (((v13 - (v15 * v89)) - (v20 * v88)) / v12);
  double v91 = (((v7 - (v9 * v90)) - (v14 * v89)) / v6);
  double v92 = (B[1] / v1);
  double v93 = ((B[3] - (v3 * v92)) / v6);
  double v94 = (((B[5] - (v8 * v92)) - (v9 * v93)) / v12);
  double v95 = (((B[7] - (v14 * v93)) - (v15 * v94)) / v18);
  double v96 = (((B[9] - (v20 * v94)) - (v21 * v95)) / v24);
  double v97 = (((B[11] - (v26 * v95)) - (v27 * v96)) / v30);
  double v98 = (((B[13] - (v32 * v96)) - (v33 * v97)) / v36);
  double v99 = (((B[15] - (v38 * v97)) - (v39 * v98)) / v42);
  double v100 = (((B[17] - (v44 * v98)) - (v45 * v99)) / v48);
  double v101 = (((B[19] - (v50 * v99)) - (v51 * v100)) / v54);
  double v102 = (((B[21] - (v56 * v100)) - (v57 * v101)) / v60);
  double v103 = (((B[23] - (v62 * v101)) - (v63 * v102)) / v66);
  double v104 = (((B[25] - (v68 * v102)) - (v69 * v103)) / v72);
  double v105 = ((((B[27] - (v74 * v103)) - (v75 * v104)) / v78) / v78);
  double v106 = ((v104 - (v75 * v105)) / v72);
  double v107 = (((v103 - (v69 * v106)) - (v74 * v105)) / v66);
  double v108 = (((v102 - (v63 * v107)) - (v68 * v106)) / v60);
  double v109 = (((v101 - (v57 * v108)) - (v62 * v107)) / v54);
  double v110 = (((v100 - (v51 * v109)) - (v56 * v108)) / v48);
  double v111 = (((v99 - (v45 * v110)) - (v50 * v109)) / v42);
  double v112 = (((v98 - (v39 * v111)) - (v44 * v110)) / v36);
  double v113 = (((v97 - (v33 * v112)) - (v38 * v111)) / v30);
  double v114 = (((v96 - (v27 * v113)) - (v32 * v112)) / v24);
  double v115 = (((v95 - (v21 * v114)) - (v26 * v113)) / v18);
  double v116 = (((v94 - (v15 * v115)) - (v20 * v114)) / v12);
  double v117 = (((v93 - (v9 * v116)) - (v14 * v115)) / v6);
  *(double2*)(X) = (double2){(((v2 - (v3 * v91)) - (v8 * v90)) / v1), (((v92 - (v3 * v117)) - (v8 * v116)) / v1)};
  *(double2*)(X + 2) = (double2){v91, v117};
  *(double2*)(X + 4) = (double2){v90, v116};
  *(double2*)(X + 6) = (double2){v89, v115};
  *(double2*)(X + 8) = (double2){v88, v114};
  *(double2*)(X + 10) = (double2){v87, v113};
  *(double2*)(X + 12) = (double2){v86, v112};
  *(double2*)(X + 14) = (double2){v85, v111};
  *(double2*)(X + 16) = (double2){v84, v110};
  *(double2*)(X + 18) = (double2){v83, v109};
  *(double2*)(X + 20) = (double2){v82, v108};
  *(double2*)(X + 22) = (double2){v81, v107};
  *(double2*)(X + 24) = (double2){v80, v106};
  *(double2*)(X + 26) = (double2){v79, v105};
  int32_t v118 = ((int32_t)((((2.2204460492503131e-16 * fabs(v0)) < v0) || 0) ? 0 : 1));
  int32_t v119 = ((int32_t)((((2.2204460492503131e-16 * fabs(v4)) < v5) || (v118 != 0)) ? v118 : 2));
  int32_t v120 = ((int32_t)((((2.2204460492503131e-16 * fabs(v10)) < v11) || (v119 != 0)) ? v119 : 3));
  int32_t v121 = ((int32_t)((((2.2204460492503131e-16 * fabs(v16)) < v17) || (v120 != 0)) ? v120 : 4));
  int32_t v122 = ((int32_t)((((2.2204460492503131e-16 * fabs(v22)) < v23) || (v121 != 0)) ? v121 : 5));
  int32_t v123 = ((int32_t)((((2.2204460492503131e-16 * fabs(v28)) < v29) || (v122 != 0)) ? v122 : 6));
  int32_t v124 = ((int32_t)((((2.2204460492503131e-16 * fabs(v34)) < v35) || (v123 != 0)) ? v123 : 7));
  int32_t v125 = ((int32_t)((((2.2204460492503131e-16 * fabs(v40)) < v41) || (v124 != 0)) ? v124 : 8));
  int32_t v126 = ((int32_t)((((2.2204460492503131e-16 * fabs(v46)) < v47) || (v125 != 0)) ? v125 : 9));
  int32_t v127 = ((int32_t)((((2.2204460492503131e-16 * fabs(v52)) < v53) || (v126 != 0)) ? v126 : 10));
  int32_t v128 = ((int32_t)((((2.2204460492503131e-16 * fabs(v58)) < v59) || (v127 != 0)) ? v127 : 11));
  int32_t v129 = ((int32_t)((((2.2204460492503131e-16 * fabs(v64)) < v65) || (v128 != 0)) ? v128 : 12));
  int32_t v130 = ((int32_t)((((2.2204460492503131e-16 * fabs(v70)) < v71) || (v129 != 0)) ? v129 : 13));
  status[0] = ((int32_t)((((2.2204460492503131e-16 * fabs(v76)) < v77) || (v130 != 0)) ? v130 : 14));
}

static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, double* L, const int64_t* k, const double* s0) {
  int64_t v[SCALY_WIDTH_4_4_4_4];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_4_4_4_4; ++k_2) v[k_2] = (((i + k_2) < 11 ? (i + k_2) : 11) * 3);
  for (long long i_6 = 0; i_6 < 3; i_6 += 1) {
    double ls[SCALY_WIDTH_4_4_4_4];
    for (long long k_2 = 0; k_2 < SCALY_WIDTH_4_4_4_4; ++k_2) ls[k_2] = s0[(v[k_2] + k[i_6])];
    lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
    lanes_4_4_4_4_vec r = l;
    for (long long k_2 = 0; k_2 < n; ++k_2) L[(((v[k_2] + i_6) + 1)) + 0] = r[k_2];
  }
}
static inline void sparse_ldl_natural_p6e98dd11_raw(const double* A, double* L, double* d, int32_t* status) {
  double s0[39];
  int64_t s1[15];
  int64_t s2[39];
  int64_t s3[39];
  int64_t s4[14];
  int64_t s5[14];
  int64_t s6[14];
  int64_t s7[15];
  int64_t s8[25];
  int64_t s9[25];
  double s10[14];
  int32_t s11[2];
  int64_t s12[1];
  int64_t s13[1];
  int64_t s14[1];
  int64_t s15[1];
  int64_t s16[1];
  int64_t s17[1];
  int64_t s18[1];
  int64_t s19[1];
  int64_t s20[1];
  double s21[1];
  int64_t s22[1];
  int64_t s23[1];
  double s24[1];
  int64_t s25[1];
  int64_t s26[1];
  int64_t s27[1];
  static const int64_t k[3] = {1, 3, 2};
  *(double2*)(s0) = (double2){1.0, 0.0};
  *(double2*)(s0 + 2) = (double2){0.0, 1.0};
  *(double2*)(s0 + 4) = (double2){0.0, 0.0};
  *(double2*)(s0 + 6) = (double2){1.0, 0.0};
  *(double2*)(s0 + 8) = (double2){0.0, 1.0};
  *(double2*)(s0 + 10) = (double2){0.0, 0.0};
  *(double2*)(s0 + 12) = (double2){1.0, 0.0};
  *(double2*)(s0 + 14) = (double2){0.0, 1.0};
  *(double2*)(s0 + 16) = (double2){0.0, 0.0};
  *(double2*)(s0 + 18) = (double2){1.0, 0.0};
  *(double2*)(s0 + 20) = (double2){0.0, 1.0};
  *(double2*)(s0 + 22) = (double2){0.0, 0.0};
  *(double2*)(s0 + 24) = (double2){1.0, 0.0};
  *(double2*)(s0 + 26) = (double2){0.0, 1.0};
  *(double2*)(s0 + 28) = (double2){0.0, 0.0};
  *(double2*)(s0 + 30) = (double2){1.0, 0.0};
  *(double2*)(s0 + 32) = (double2){0.0, 1.0};
  *(double2*)(s0 + 34) = (double2){0.0, 0.0};
  *(double2*)(s0 + 36) = (double2){1.0, 0.0};
  s0[38] = 1.0;
  s1[0] = 0;
  s1[1] = 3;
  s1[2] = 6;
  s1[3] = 9;
  s1[4] = 12;
  s1[5] = 15;
  s1[6] = 18;
  s1[7] = 21;
  s1[8] = 24;
  s1[9] = 27;
  s1[10] = 30;
  s1[11] = 33;
  s1[12] = 36;
  s1[13] = 38;
  s1[14] = 39;
  s2[0] = 0;
  s2[1] = 1;
  s2[2] = 2;
  s2[3] = 1;
  s2[4] = 2;
  s2[5] = 3;
  s2[6] = 2;
  s2[7] = 3;
  s2[8] = 4;
  s2[9] = 3;
  s2[10] = 4;
  s2[11] = 5;
  s2[12] = 4;
  s2[13] = 5;
  s2[14] = 6;
  s2[15] = 5;
  s2[16] = 6;
  s2[17] = 7;
  s2[18] = 6;
  s2[19] = 7;
  s2[20] = 8;
  s2[21] = 7;
  s2[22] = 8;
  s2[23] = 9;
  s2[24] = 8;
  s2[25] = 9;
  s2[26] = 10;
  s2[27] = 9;
  s2[28] = 10;
  s2[29] = 11;
  s2[30] = 10;
  s2[31] = 11;
  s2[32] = 12;
  s2[33] = 11;
  s2[34] = 12;
  s2[35] = 13;
  s2[36] = 12;
  s2[37] = 13;
  s2[38] = 13;
  s3[0] = 0;
  s3[1] = 1;
  s3[2] = 3;
  s3[3] = 2;
  s3[4] = 4;
  s3[5] = 6;
  s3[6] = 5;
  s3[7] = 7;
  s3[8] = 9;
  s3[9] = 8;
  s3[10] = 10;
  s3[11] = 12;
  s3[12] = 11;
  s3[13] = 13;
  s3[14] = 15;
  s3[15] = 14;
  s3[16] = 16;
  s3[17] = 18;
  s3[18] = 17;
  s3[19] = 19;
  s3[20] = 21;
  s3[21] = 20;
  s3[22] = 22;
  s3[23] = 24;
  s3[24] = 23;
  s3[25] = 25;
  s3[26] = 27;
  s3[27] = 26;
  s3[28] = 28;
  s3[29] = 30;
  s3[30] = 29;
  s3[31] = 31;
  s3[32] = 33;
  s3[33] = 32;
  s3[34] = 34;
  s3[35] = 36;
  s3[36] = 35;
  s3[37] = 37;
  s3[38] = 38;
  s4[0] = 0;
  s4[1] = 2;
  s4[2] = 5;
  s4[3] = 8;
  s4[4] = 11;
  s4[5] = 14;
  s4[6] = 17;
  s4[7] = 20;
  s4[8] = 23;
  s4[9] = 26;
  s4[10] = 29;
  s4[11] = 32;
  s4[12] = 35;
  s4[13] = 38;
  s5[0] = 1;
  s5[1] = 4;
  s5[2] = 7;
  s5[3] = 10;
  s5[4] = 13;
  s5[5] = 16;
  s5[6] = 19;
  s5[7] = 22;
  s5[8] = 25;
  s5[9] = 28;
  s5[10] = 31;
  s5[11] = 34;
  s5[12] = 37;
  s5[13] = 39;
  s6[0] = 3;
  s6[1] = 6;
  s6[2] = 9;
  s6[3] = 12;
  s6[4] = 15;
  s6[5] = 18;
  s6[6] = 21;
  s6[7] = 24;
  s6[8] = 27;
  s6[9] = 30;
  s6[10] = 33;
  s6[11] = 36;
  s6[12] = 38;
  s6[13] = 39;
  s7[0] = 0;
  s7[1] = 0;
  s7[2] = 1;
  s7[3] = 3;
  s7[4] = 5;
  s7[5] = 7;
  s7[6] = 9;
  s7[7] = 11;
  s7[8] = 13;
  s7[9] = 15;
  s7[10] = 17;
  s7[11] = 19;
  s7[12] = 21;
  s7[13] = 23;
  s7[14] = 25;
  s8[0] = 0;
  s8[1] = 0;
  s8[2] = 1;
  s8[3] = 1;
  s8[4] = 2;
  s8[5] = 2;
  s8[6] = 3;
  s8[7] = 3;
  s8[8] = 4;
  s8[9] = 4;
  s8[10] = 5;
  s8[11] = 5;
  s8[12] = 6;
  s8[13] = 6;
  s8[14] = 7;
  s8[15] = 7;
  s8[16] = 8;
  s8[17] = 8;
  s8[18] = 9;
  s8[19] = 9;
  s8[20] = 10;
  s8[21] = 10;
  s8[22] = 11;
  s8[23] = 11;
  s8[24] = 12;
  s9[0] = 1;
  s9[1] = 2;
  s9[2] = 4;
  s9[3] = 5;
  s9[4] = 7;
  s9[5] = 8;
  s9[6] = 10;
  s9[7] = 11;
  s9[8] = 13;
  s9[9] = 14;
  s9[10] = 16;
  s9[11] = 17;
  s9[12] = 19;
  s9[13] = 20;
  s9[14] = 22;
  s9[15] = 23;
  s9[16] = 25;
  s9[17] = 26;
  s9[18] = 28;
  s9[19] = 29;
  s9[20] = 31;
  s9[21] = 32;
  s9[22] = 34;
  s9[23] = 35;
  s9[24] = 37;
  for (long long i = 0; i < 14; ++i) {
    d[i] = 0.0;
  }
  for (long long i_2 = 0; i_2 < 14; ++i_2) {
    s10[i_2] = 0.0;
  }
  for (long long i_3 = 0; i_3 < 1; ++i_3) {
    s11[i_3] = 0;
  }
  for (long long i_loop = 0; i_loop < 14; ++i_loop) {
    s12[0] = i_loop;
    int64_t v16 = s12[0];
    int64_t v17 = s1[((int64_t)(v16))];
    s13[0] = v17;
    int64_t v18 = ((int64_t)(((uint64_t)(v16)) + ((uint64_t)(1))));
    s14[0] = v18;
    s15[0] = ((int64_t)(((uint64_t)(s1[((int64_t)(v18))])) - ((uint64_t)(v17))));
    for (long long i_loop_2 = 0; i_loop_2 < ((s15[0] > 0 ? s15[0] : 0) < 14 ? (s15[0] > 0 ? s15[0] : 0) : 14); ++i_loop_2) {
      s16[0] = i_loop_2;
      int64_t v0 = ((int64_t)(((uint64_t)(s16[0])) + ((uint64_t)(s13[0]))));
      int64_t v1 = ((int64_t)(v0));
      int64_t v2 = s2[v1];
      double v3 = A[((int64_t)(s3[v1]))];
      s10[v2] = v3;
    }
    int64_t v19 = s7[((int64_t)(s12[0]))];
    s17[0] = v19;
    s18[0] = ((int64_t)(((uint64_t)(s7[((int64_t)(s14[0]))])) - ((uint64_t)(v19))));
    for (long long i_loop_3 = 0; i_loop_3 < ((s18[0] > 0 ? s18[0] : 0) < 14 ? (s18[0] > 0 ? s18[0] : 0) : 14); ++i_loop_3) {
      s19[0] = i_loop_3;
      int64_t v8 = ((int64_t)(((uint64_t)(s19[0])) + ((uint64_t)(s17[0]))));
      int64_t v9 = ((int64_t)(v8));
      int64_t v10 = s8[v9];
      int64_t v11 = s9[v9];
      s20[0] = v11;
      int64_t v12 = ((int64_t)(v10));
      s21[0] = (d[v12] * s0[((int64_t)(v11))]);
      s22[0] = ((int64_t)(((uint64_t)(s6[v12])) - ((uint64_t)(v11))));
      for (long long i_loop_4 = 0; i_loop_4 < ((s22[0] > 0 ? s22[0] : 0) < 14 ? (s22[0] > 0 ? s22[0] : 0) : 14); ++i_loop_4) {
        s23[0] = i_loop_4;
        int64_t v4 = ((int64_t)(((uint64_t)(s23[0])) + ((uint64_t)(s20[0]))));
        int64_t v5 = ((int64_t)(v4));
        int64_t v6 = s2[v5];
        double v7 = (s10[((int64_t)(v6))] - (s0[v5] * s21[0]));
        s10[v6] = v7;
      }
    }
    int64_t v20 = ((int64_t)(s12[0]));
    s24[0] = s10[v20];
    int64_t v21 = s5[v20];
    s25[0] = v21;
    s26[0] = ((int64_t)(((uint64_t)(s6[v20])) - ((uint64_t)(v21))));
    for (long long i_loop_5 = 0; i_loop_5 < ((s26[0] > 0 ? s26[0] : 0) < 14 ? (s26[0] > 0 ? s26[0] : 0) : 14); ++i_loop_5) {
      s27[0] = i_loop_5;
      int64_t v13 = ((int64_t)(((uint64_t)(s27[0])) + ((uint64_t)(s25[0]))));
      int64_t v14 = s2[((int64_t)(v13))];
      double v15 = (s10[((int64_t)(v14))] / s24[0]);
      s0[v13] = v15;
      s10[v14] = 0.0;
    }
    int64_t v22 = s12[0];
    double v23 = s24[0];
    d[v22] = v23;
    int64_t v24 = s4[((int64_t)(v22))];
    int32_t v25 = s11[(i_loop % 2)];
    s11[((i_loop + 1) % 2)] = ((int32_t)(((((2.2204460492503131e-16 * fabs((((0 <= v24) && (v24 < 39)) ? A[((v24 < 38 ? v24 : 38) > 0 ? (v24 < 38 ? v24 : 38) : 0)] : 0.0))) < fabs(v23)) && (isfinite(v23) != 0)) || (v25 != 0)) ? v25 : ((int32_t)(s14[0]))));
  }
  for (long long i_4 = 0; i_4 < 1; ++i_4) {
    status[i_4] = s11[i_4];
  }
  L[0] = s0[0];
  for (long long i_5_start = 0; i_5_start <= 12 - SCALY_WIDTH_4_4_4_4; i_5_start += SCALY_WIDTH_4_4_4_4) {
    lanes_3(i_5_start, SCALY_WIDTH_4_4_4_4, L, k, s0);
  }
#if (12 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_3(12 - 12 % SCALY_WIDTH_4_4_4_4, 12 % SCALY_WIDTH_4_4_4_4, L, k, s0);
#endif
  for (long long i_7 = 0; i_7 < 2; ++i_7) {
    int64_t v26 = ((int64_t)(((uint64_t)(i_7)) + ((uint64_t)(37))));
    L[v26] = s0[v26];
  }
}

static inline void sparse_cholesky_natural_p6e98dd11_raw(const double* A, double* L, int32_t* status) {
  double v0 = A[0];
  double v1 = sqrt(v0);
  double v2 = (A[1] / v1);
  L[1] = v2;
  double v3 = (A[3] / v1);
  double v4 = A[2];
  double v5 = (v4 - (v2 * v2));
  double v6 = sqrt(v5);
  double v7 = ((A[4] - (v3 * v2)) / v6);
  *(double2*)(L + 3) = (double2){v3, v7};
  double v8 = (A[6] / v6);
  double v9 = A[5];
  double v10 = ((v9 - (v3 * v3)) - (v7 * v7));
  double v11 = sqrt(v10);
  double v12 = ((A[7] - (v8 * v7)) / v11);
  *(double2*)(L + 6) = (double2){v8, v12};
  double v13 = (A[9] / v11);
  double v14 = A[8];
  double v15 = ((v14 - (v8 * v8)) - (v12 * v12));
  double v16 = sqrt(v15);
  double v17 = ((A[10] - (v13 * v12)) / v16);
  *(double2*)(L + 9) = (double2){v13, v17};
  double v18 = (A[12] / v16);
  double v19 = A[11];
  double v20 = ((v19 - (v13 * v13)) - (v17 * v17));
  double v21 = sqrt(v20);
  double v22 = ((A[13] - (v18 * v17)) / v21);
  *(double2*)(L + 12) = (double2){v18, v22};
  double v23 = (A[15] / v21);
  double v24 = A[14];
  double v25 = ((v24 - (v18 * v18)) - (v22 * v22));
  double v26 = sqrt(v25);
  double v27 = ((A[16] - (v23 * v22)) / v26);
  *(double2*)(L + 15) = (double2){v23, v27};
  double v28 = (A[18] / v26);
  double v29 = A[17];
  double v30 = ((v29 - (v23 * v23)) - (v27 * v27));
  double v31 = sqrt(v30);
  double v32 = ((A[19] - (v28 * v27)) / v31);
  *(double2*)(L + 18) = (double2){v28, v32};
  double v33 = (A[21] / v31);
  double v34 = A[20];
  double v35 = ((v34 - (v28 * v28)) - (v32 * v32));
  double v36 = sqrt(v35);
  double v37 = ((A[22] - (v33 * v32)) / v36);
  *(double2*)(L + 21) = (double2){v33, v37};
  double v38 = (A[24] / v36);
  double v39 = A[23];
  double v40 = ((v39 - (v33 * v33)) - (v37 * v37));
  double v41 = sqrt(v40);
  double v42 = ((A[25] - (v38 * v37)) / v41);
  *(double2*)(L + 24) = (double2){v38, v42};
  double v43 = (A[27] / v41);
  double v44 = A[26];
  double v45 = ((v44 - (v38 * v38)) - (v42 * v42));
  double v46 = sqrt(v45);
  double v47 = ((A[28] - (v43 * v42)) / v46);
  *(double2*)(L + 27) = (double2){v43, v47};
  double v48 = (A[30] / v46);
  double v49 = A[29];
  double v50 = ((v49 - (v43 * v43)) - (v47 * v47));
  double v51 = sqrt(v50);
  double v52 = ((A[31] - (v48 * v47)) / v51);
  *(double2*)(L + 30) = (double2){v48, v52};
  double v53 = (A[33] / v51);
  double v54 = A[32];
  double v55 = ((v54 - (v48 * v48)) - (v52 * v52));
  double v56 = sqrt(v55);
  double v57 = ((A[34] - (v53 * v52)) / v56);
  *(double2*)(L + 33) = (double2){v53, v57};
  double v58 = (A[36] / v56);
  double v59 = A[35];
  double v60 = ((v59 - (v53 * v53)) - (v57 * v57));
  double v61 = sqrt(v60);
  double v62 = ((A[37] - (v58 * v57)) / v61);
  *(double2*)(L + 36) = (double2){v58, v62};
  L[0] = v1;
  L[2] = v6;
  L[5] = v11;
  L[8] = v16;
  L[11] = v21;
  L[14] = v26;
  L[17] = v31;
  L[20] = v36;
  L[23] = v41;
  L[26] = v46;
  L[29] = v51;
  L[32] = v56;
  L[35] = v61;
  double v63 = A[38];
  double v64 = ((v63 - (v58 * v58)) - (v62 * v62));
  L[38] = sqrt(v64);
  int32_t v65 = ((int32_t)((((2.2204460492503131e-16 * fabs(v0)) < v0) || 0) ? 0 : 1));
  int32_t v66 = ((int32_t)((((2.2204460492503131e-16 * fabs(v4)) < v5) || (v65 != 0)) ? v65 : 2));
  int32_t v67 = ((int32_t)((((2.2204460492503131e-16 * fabs(v9)) < v10) || (v66 != 0)) ? v66 : 3));
  int32_t v68 = ((int32_t)((((2.2204460492503131e-16 * fabs(v14)) < v15) || (v67 != 0)) ? v67 : 4));
  int32_t v69 = ((int32_t)((((2.2204460492503131e-16 * fabs(v19)) < v20) || (v68 != 0)) ? v68 : 5));
  int32_t v70 = ((int32_t)((((2.2204460492503131e-16 * fabs(v24)) < v25) || (v69 != 0)) ? v69 : 6));
  int32_t v71 = ((int32_t)((((2.2204460492503131e-16 * fabs(v29)) < v30) || (v70 != 0)) ? v70 : 7));
  int32_t v72 = ((int32_t)((((2.2204460492503131e-16 * fabs(v34)) < v35) || (v71 != 0)) ? v71 : 8));
  int32_t v73 = ((int32_t)((((2.2204460492503131e-16 * fabs(v39)) < v40) || (v72 != 0)) ? v72 : 9));
  int32_t v74 = ((int32_t)((((2.2204460492503131e-16 * fabs(v44)) < v45) || (v73 != 0)) ? v73 : 10));
  int32_t v75 = ((int32_t)((((2.2204460492503131e-16 * fabs(v49)) < v50) || (v74 != 0)) ? v74 : 11));
  int32_t v76 = ((int32_t)((((2.2204460492503131e-16 * fabs(v54)) < v55) || (v75 != 0)) ? v75 : 12));
  int32_t v77 = ((int32_t)((((2.2204460492503131e-16 * fabs(v59)) < v60) || (v76 != 0)) ? v76 : 13));
  status[0] = ((int32_t)((((2.2204460492503131e-16 * fabs(v63)) < v64) || (v77 != 0)) ? v77 : 14));
}

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, double* L_sym, const int64_t* k_2, const double* s1) {
  int64_t v_2[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v_2[k] = (((i + k) < 11 ? (i + k) : 11) * 3);
  for (long long i_6 = 0; i_6 < 3; i_6 += 1) {
    double ls[SCALY_WIDTH_4_4_4_4];
    for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = s1[(v_2[k] + k_2[i_6])];
    lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
    lanes_4_4_4_4_vec r = l;
    for (long long k = 0; k < n; ++k) L_sym[(((v_2[k] + i_6) + 1)) + 0] = r[k];
  }
}
static inline void SCALY_KERNEL_run(const double* K, const double* b, double* L_pos, int32_t* status_pos, double* L_sym, double* d, int32_t* status_sym, double* x_pos, double* x_sym) {
  double s0[39];
  static const int64_t k[39] = {0, 1, 3, 2, 4, 6, 5, 7, 9, 8, 10, 12, 11, 13, 15, 14, 16, 18, 17, 19, 21, 20, 22, 24, 23, 25, 27, 26, 28, 30, 29, 31, 33, 32, 34, 36, 35, 37, 38};
  double s1[39];
  static const int64_t k_2[3] = {1, 3, 2};
  int32_t s2[1];
  for (long long i = 0; i < 39; ++i) {
    s0[i] = K[k[i]];
  }
  sparse_cholesky_natural_p6e98dd11_raw(s0, s1, status_pos);
  L_pos[0] = s1[0];
  for (long long i_2 = 0; i_2 < 12; ++i_2) {
    int64_t v = (i_2 * 3);
    for (long long i_3 = 0; i_3 < 3; ++i_3) {
      L_pos[((v + i_3) + 1)] = s1[(v + k_2[i_3])];
    }
  }
  for (long long i_4 = 0; i_4 < 2; ++i_4) {
    int64_t v0 = (i_4 + 37);
    L_pos[v0] = s1[v0];
  }
  sparse_ldl_natural_p6e98dd11_raw(s0, s1, d, status_sym);
  L_sym[0] = s1[0];
  for (long long i_5_start = 0; i_5_start <= 12 - SCALY_WIDTH_4_4_4_4; i_5_start += SCALY_WIDTH_4_4_4_4) {
    lanes_1(i_5_start, SCALY_WIDTH_4_4_4_4, L_sym, k_2, s1);
  }
#if (12 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_1(12 - 12 % SCALY_WIDTH_4_4_4_4, 12 % SCALY_WIDTH_4_4_4_4, L_sym, k_2, s1);
#endif
  for (long long i_7 = 0; i_7 < 2; ++i_7) {
    int64_t v1 = (i_7 + 37);
    L_sym[v1] = s1[v1];
  }
  solve_pos_sparse_natural_14x14_p6e98dd11_14x2_t9e26d8_raw(s0, b, x_pos, s2);
  for (long long i_8 = 0; i_8 < 14; ++i_8) {
    s1[i_8] = b[(i_8 * 2)];
  }
  solve_sym_sparse_natural_14x14_p6e98dd11_14_t9e26d8_raw(s0, s1, x_sym, s2);
}

int run_abi(const void* const* arg, void* const* res, run_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
  if (!res[2]) return SCALY_ERR_NULL_RESULT;
  if (!res[3]) return SCALY_ERR_NULL_RESULT;
  if (!res[4]) return SCALY_ERR_NULL_RESULT;
  if (!res[5]) return SCALY_ERR_NULL_RESULT;
  if (!res[6]) return SCALY_ERR_NULL_RESULT;
  SCALY_KERNEL_run((const double*)arg[0], (const double*)arg[1], (double*)res[0], (int32_t*)res[1], (double*)res[2], (double*)res[3], (int32_t*)res[4], (double*)res[5], (double*)res[6]);
  return SCALY_SUCCESS;
}

void run(const run_K_t* K, const run_b_t* b, run_L_pos_t* L_pos, run_status_pos_t* status_pos, run_L_sym_t* L_sym, run_d_t* d, run_status_sym_t* status_sym, run_x_pos_t* x_pos, run_x_sym_t* x_sym, run_workspace_t* w) {
  (void)w;
  SCALY_KERNEL_run((const double*)K->data, (const double*)b->data, (double*)L_pos->data, (int32_t*)status_pos->data, (double*)L_sym->data, (double*)d->data, (int32_t*)status_sym->data, (double*)x_pos->data, (double*)x_sym->data);
}

#ifdef __cplusplus
}
#endif
