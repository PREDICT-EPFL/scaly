/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * lanes=auto, dialect=gnu, vector_libm=glibc, reciprocal=False, frame_budget=65536
 * Math library: glibc x86-64; tanh requires glibc >= 2.35
 * gcc -O3 -march=native -mno-avx512f -fno-math-errno -c paper_chain_M6_stages_mapped_hess.c
 * clang -O3 -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec -c paper_chain_M6_stages_mapped_hess.c
 * Link with: -lmvec -lm
 */
#include "paper_chain_M6_stages_mapped_hess.h"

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
typedef int64_t lanes_8_8_8_8_vec_i64 __attribute__((vector_size(8 * SCALY_WIDTH_8_8_8_8)));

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
#ifndef SCALY_TYPES_paper_chain_M6_stages_mapped_hess
#define SCALY_TYPES_paper_chain_M6_stages_mapped_hess
typedef struct { SCALY_ALIGNAS(16) double data[1089]; } paper_chain_M6_stages_mapped_hess_z_x_N_t;
typedef struct { SCALY_ALIGNAS(16) double data[39]; } paper_chain_M6_stages_mapped_hess_initial_state_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } paper_chain_M6_stages_mapped_hess_lam_f_t;
typedef struct { SCALY_ALIGNAS(16) double data[1014]; } paper_chain_M6_stages_mapped_hess_lam_g_t;
typedef struct { SCALY_ALIGNAS(16) double data[45150]; } paper_chain_M6_stages_mapped_hess_stages_t;
typedef struct { SCALY_ALIGNAS(16) double data[1560]; } paper_chain_M6_stages_mapped_hess_terminal_t;
typedef struct {
  SCALY_ALIGNAS(64) double f64[80584];
  SCALY_ALIGNAS(64) bool b[78848];
} paper_chain_M6_stages_mapped_hess_workspace_t;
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

static inline void ode_raw(const double* x, const double* u, double* ode_2) {
  double v0 = x[3];
  double v1 = x[0];
  double v2 = (v0 - v1);
  double v3 = x[4];
  double v4 = x[1];
  double v5 = (v3 - v4);
  double v6 = x[5];
  double v7 = x[2];
  double v8 = (v6 - v7);
  double v9 = (((v2 * v2) + (v5 * v5)) + (v8 * v8));
  double v10 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / ((0.0 < v9) ? sqrt(v9) : 0.0))));
  double v11 = (((v1 * v1) + (v4 * v4)) + (v7 * v7));
  double v12 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / ((0.0 < v11) ? sqrt(v11) : 0.0))));
  double v13 = x[6];
  double v14 = (v13 - v0);
  double v15 = x[7];
  double v16 = (v15 - v3);
  double v17 = x[8];
  double v18 = (v17 - v6);
  double v19 = (((v14 * v14) + (v16 * v16)) + (v18 * v18));
  double v20 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / ((0.0 < v19) ? sqrt(v19) : 0.0))));
  double v21 = x[9];
  double v22 = (v21 - v13);
  double v23 = x[10];
  double v24 = (v23 - v15);
  double v25 = x[11];
  double v26 = (v25 - v17);
  double v27 = (((v22 * v22) + (v24 * v24)) + (v26 * v26));
  double v28 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / ((0.0 < v27) ? sqrt(v27) : 0.0))));
  double v29 = x[12];
  double v30 = (v29 - v21);
  double v31 = x[13];
  double v32 = (v31 - v23);
  double v33 = x[14];
  double v34 = (v33 - v25);
  double v35 = (((v30 * v30) + (v32 * v32)) + (v34 * v34));
  double v36 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / ((0.0 < v35) ? sqrt(v35) : 0.0))));
  double v37 = x[15];
  double v38 = (v37 - v29);
  double v39 = x[16];
  double v40 = (v39 - v31);
  double v41 = x[17];
  double v42 = (v41 - v33);
  double v43 = (((v38 * v38) + (v40 * v40)) + (v42 * v42));
  double v44 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / ((0.0 < v43) ? sqrt(v43) : 0.0))));
  double v45 = (x[18] - v37);
  double v46 = (x[19] - v39);
  double v47 = (x[20] - v41);
  double v48 = (((v45 * v45) + (v46 * v46)) + (v47 * v47));
  double v49 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / ((0.0 < v48) ? sqrt(v48) : 0.0))));
  *(double2*)(ode_2) = (double2){x[21], x[22]};
  *(double2*)(ode_2 + 2) = (double2){x[23], x[24]};
  *(double2*)(ode_2 + 4) = (double2){x[25], x[26]};
  *(double2*)(ode_2 + 6) = (double2){x[27], x[28]};
  *(double2*)(ode_2 + 8) = (double2){x[29], x[30]};
  *(double2*)(ode_2 + 10) = (double2){x[31], x[32]};
  *(double2*)(ode_2 + 12) = (double2){x[33], x[34]};
  *(double2*)(ode_2 + 14) = (double2){x[35], x[36]};
  *(double2*)(ode_2 + 16) = (double2){x[37], x[38]};
  *(double2*)(ode_2 + 18) = (double2){u[0], u[1]};
  ode_2[20] = u[2];
  double v614 = (v10 * v2);
  ode_2[21] = (33.333333333333336 * (v614 - (v12 * v1)));
  double v615 = (v10 * v5);
  ode_2[22] = (33.333333333333336 * ((v615 - (v12 * v4)) + -0.29430000000000001));
  double v616 = (v10 * v8);
  ode_2[23] = (33.333333333333336 * (v616 - (v12 * v7)));
  double v617 = (v20 * v14);
  ode_2[24] = (33.333333333333336 * (v617 - v614));
  double v618 = (v20 * v16);
  ode_2[25] = (33.333333333333336 * ((v618 - v615) + -0.29430000000000001));
  double v619 = (v20 * v18);
  ode_2[26] = (33.333333333333336 * (v619 - v616));
  double v620 = (v28 * v22);
  ode_2[27] = (33.333333333333336 * (v620 - v617));
  double v621 = (v28 * v24);
  ode_2[28] = (33.333333333333336 * ((v621 - v618) + -0.29430000000000001));
  double v622 = (v28 * v26);
  ode_2[29] = (33.333333333333336 * (v622 - v619));
  double v623 = (v36 * v30);
  ode_2[30] = (33.333333333333336 * (v623 - v620));
  double v624 = (v36 * v32);
  ode_2[31] = (33.333333333333336 * ((v624 - v621) + -0.29430000000000001));
  double v625 = (v36 * v34);
  ode_2[32] = (33.333333333333336 * (v625 - v622));
  double v626 = (v44 * v38);
  ode_2[33] = (33.333333333333336 * (v626 - v623));
  double v627 = (v44 * v40);
  ode_2[34] = (33.333333333333336 * ((v627 - v624) + -0.29430000000000001));
  double v628 = (v44 * v42);
  *(double2*)(ode_2 + 35) = (double2){(33.333333333333336 * (v628 - v625)), (33.333333333333336 * ((v49 * v45) - v626))};
  *(double2*)(ode_2 + 37) = (double2){(33.333333333333336 * (((v49 * v46) - v627) + -0.29430000000000001)), (33.333333333333336 * ((v49 * v47) - v628))};
}

static __attribute__((noinline)) void link_adj_3b380608b7_fwd_pack_d2290cc49e_support_raw(const double* left, const double* right, const double* lam_link, double* fwd, uint8_t* fwd_1) {
  double v0 = (right[0] - left[0]);
  double v1 = (right[1] - left[1]);
  double v2 = (right[2] - left[2]);
  double v3 = (((v0 * v0) + (v1 * v1)) + (v2 * v2));
  uint8_t v4 = (0.0 < v3);
  uint8_t v5 = ((v4 ? 1.0 : 0.0) != 0.0);
  uint8_t v6 = ((v5 ? 1.0 : 0.0) != 0.0);
  uint8_t v7 = (v6 ? v5 : 0);
  uint8_t v8 = (v5 || ((v7 && v6) && v5));
  uint8_t v9 = ((v8 ? 1.0 : 0.0) != 0.0);
  double v10 = lam_link[0];
  double v11 = sqrt(v3);
  double v12 = (v4 ? v11 : 0.0);
  double v13 = (0.0054999999999999997 / v12);
  double v14 = (0.5 / v11);
  double v15 = (v14 * (2.0 * v0));
  double v16 = ((v13 * v15) / v12);
  double v629 = (1.6000000000000001 * v16);
  double v17 = (v4 ? (-v629) : 0.0);
  double v18 = lam_link[1];
  double v19 = lam_link[2];
  double v20 = ((((v10 * v0) + (v18 * v1)) + (v19 * v2)) * 1.6000000000000001);
  double v21 = (v13 * (v10 * 1.6000000000000001));
  double v22 = ((v20 * v13) / v12);
  double v23 = (v22 * ((v14 * v15) / v11));
  double v630 = (v22 * v15);
  double v631 = (v20 * v16);
  double v24 = (v4 ? ((((((v4 ? v631 : 0.0) - v21) + (v4 ? v630 : 0.0)) / v12) * v14) + v23) : 0.0);
  double v25 = (v4 ? (v22 * v14) : 0.0);
  double v26 = ((v5 ? (v10 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v0 * v24) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v27 = ((v5 ? (v18 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v24) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v28 = ((v5 ? (v19 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v24) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v29 = (v14 * (2.0 * v1));
  double v30 = ((v13 * v29) / v12);
  double v632 = (1.6000000000000001 * v30);
  double v31 = (v4 ? (-v632) : 0.0);
  double v32 = (v13 * (v18 * 1.6000000000000001));
  double v33 = (v22 * ((v14 * v29) / v11));
  double v633 = (v22 * v29);
  double v634 = (v20 * v30);
  double v34 = (v4 ? ((((((v4 ? v634 : 0.0) - v32) + (v4 ? v633 : 0.0)) / v12) * v14) + v33) : 0.0);
  double v35 = ((v5 ? (v10 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v34) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v36 = ((v5 ? (v18 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v1 * v34) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v37 = ((v5 ? (v19 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v34) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v38 = (v14 * (2.0 * v2));
  double v39 = ((v13 * v38) / v12);
  double v635 = (1.6000000000000001 * v39);
  double v40 = (v4 ? (-v635) : 0.0);
  double v41 = (v13 * (v19 * 1.6000000000000001));
  double v42 = (v22 * ((v14 * v38) / v11));
  double v636 = (v22 * v38);
  double v637 = (v20 * v39);
  double v43 = (v4 ? ((((((v4 ? v637 : 0.0) - v41) + (v4 ? v636 : 0.0)) / v12) * v14) + v42) : 0.0);
  double v44 = ((v5 ? (v10 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v43) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v45 = ((v5 ? (v18 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v43) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v46 = ((v5 ? (v19 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v2 * v43) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v47 = (v4 ? v629 : 0.0);
  double v48 = (v4 ? (((((v21 + (v4 ? (-v631) : 0.0)) + (v4 ? (-v630) : 0.0)) / v12) * v14) - v23) : 0.0);
  double v49 = ((v5 ? (v10 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v0 * v48) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v50 = ((v5 ? (v18 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v48) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v51 = ((v5 ? (v19 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v48) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v52 = (v4 ? v632 : 0.0);
  double v53 = (v4 ? (((((v32 + (v4 ? (-v634) : 0.0)) + (v4 ? (-v633) : 0.0)) / v12) * v14) - v33) : 0.0);
  double v54 = ((v5 ? (v10 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v53) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v55 = ((v5 ? (v18 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v1 * v53) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v56 = ((v5 ? (v19 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v53) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v57 = (v4 ? v635 : 0.0);
  double v58 = (v4 ? (((((v41 + (v4 ? (-v637) : 0.0)) + (v4 ? (-v636) : 0.0)) / v12) * v14) - v42) : 0.0);
  double v59 = ((v5 ? (v10 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v58) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v60 = ((v5 ? (v18 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v58) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v61 = ((v5 ? (v19 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v2 * v58) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  uint8_t v62 = ((v9 ? 1.0 : 0.0) != 0.0);
  *(double2*)(fwd) = (double2){(v9 ? (v8 ? (-v26) : 0.0) : 0.0), (v9 ? (v8 ? (-v27) : 0.0) : 0.0)};
  *(double2*)(fwd + 2) = (double2){(v9 ? (v8 ? (-v28) : 0.0) : 0.0), (v9 ? (v8 ? v26 : 0.0) : 0.0)};
  *(double2*)(fwd + 4) = (double2){(v9 ? (v8 ? v27 : 0.0) : 0.0), (v9 ? (v8 ? v28 : 0.0) : 0.0)};
  *(double2*)(fwd + 6) = (double2){(v9 ? (v8 ? (-v35) : 0.0) : 0.0), (v9 ? (v8 ? (-v36) : 0.0) : 0.0)};
  *(double2*)(fwd + 8) = (double2){(v9 ? (v8 ? (-v37) : 0.0) : 0.0), (v9 ? (v8 ? v35 : 0.0) : 0.0)};
  *(double2*)(fwd + 10) = (double2){(v9 ? (v8 ? v36 : 0.0) : 0.0), (v9 ? (v8 ? v37 : 0.0) : 0.0)};
  *(double2*)(fwd + 12) = (double2){(v9 ? (v8 ? (-v44) : 0.0) : 0.0), (v9 ? (v8 ? (-v45) : 0.0) : 0.0)};
  *(double2*)(fwd + 14) = (double2){(v9 ? (v8 ? (-v46) : 0.0) : 0.0), (v9 ? (v8 ? v44 : 0.0) : 0.0)};
  *(double2*)(fwd + 16) = (double2){(v9 ? (v8 ? v45 : 0.0) : 0.0), (v9 ? (v8 ? v46 : 0.0) : 0.0)};
  *(double2*)(fwd + 18) = (double2){(v9 ? (v8 ? (-v49) : 0.0) : 0.0), (v9 ? (v8 ? (-v50) : 0.0) : 0.0)};
  *(double2*)(fwd + 20) = (double2){(v9 ? (v8 ? (-v51) : 0.0) : 0.0), (v9 ? (v8 ? v49 : 0.0) : 0.0)};
  *(double2*)(fwd + 22) = (double2){(v9 ? (v8 ? v50 : 0.0) : 0.0), (v9 ? (v8 ? v51 : 0.0) : 0.0)};
  *(double2*)(fwd + 24) = (double2){(v9 ? (v8 ? (-v54) : 0.0) : 0.0), (v9 ? (v8 ? (-v55) : 0.0) : 0.0)};
  *(double2*)(fwd + 26) = (double2){(v9 ? (v8 ? (-v56) : 0.0) : 0.0), (v9 ? (v8 ? v54 : 0.0) : 0.0)};
  *(double2*)(fwd + 28) = (double2){(v9 ? (v8 ? v55 : 0.0) : 0.0), (v9 ? (v8 ? v56 : 0.0) : 0.0)};
  *(double2*)(fwd + 30) = (double2){(v9 ? (v8 ? (-v59) : 0.0) : 0.0), (v9 ? (v8 ? (-v60) : 0.0) : 0.0)};
  *(double2*)(fwd + 32) = (double2){(v9 ? (v8 ? (-v61) : 0.0) : 0.0), (v9 ? (v8 ? v59 : 0.0) : 0.0)};
  *(double2*)(fwd + 34) = (double2){(v9 ? (v8 ? v60 : 0.0) : 0.0), (v9 ? (v8 ? v61 : 0.0) : 0.0)};
  fwd_1[0] = v62;
  fwd_1[1] = v62;
  fwd_1[2] = v62;
  fwd_1[3] = v62;
  fwd_1[4] = v62;
  fwd_1[5] = v62;
  fwd_1[6] = v62;
  fwd_1[7] = v62;
  fwd_1[8] = v62;
  fwd_1[9] = v62;
  fwd_1[10] = v62;
  fwd_1[11] = v62;
  fwd_1[12] = v62;
  fwd_1[13] = v62;
  fwd_1[14] = v62;
  fwd_1[15] = v62;
  fwd_1[16] = v62;
  fwd_1[17] = v62;
  fwd_1[18] = v62;
  fwd_1[19] = v62;
  fwd_1[20] = v62;
  fwd_1[21] = v62;
  fwd_1[22] = v62;
  fwd_1[23] = v62;
  fwd_1[24] = v62;
  fwd_1[25] = v62;
  fwd_1[26] = v62;
  fwd_1[27] = v62;
  fwd_1[28] = v62;
  fwd_1[29] = v62;
  fwd_1[30] = v62;
  fwd_1[31] = v62;
  fwd_1[32] = v62;
  fwd_1[33] = v62;
  fwd_1[34] = v62;
  fwd_1[35] = v62;
}

static __attribute__((noinline)) void link_adj_3b380608b7_fwd_pack_d2290cc49e_raw(const double* left, const double* right, const double* lam_link, double* fwd, uint8_t* fwd_1) {
  double v0 = (right[0] - left[0]);
  double v1 = (right[1] - left[1]);
  double v2 = (right[2] - left[2]);
  double v3 = (((v0 * v0) + (v1 * v1)) + (v2 * v2));
  uint8_t v4 = (0.0 < v3);
  uint8_t v5 = ((v4 ? 1.0 : 0.0) != 0.0);
  uint8_t v6 = ((v5 ? 1.0 : 0.0) != 0.0);
  uint8_t v7 = (v6 ? v5 : 0);
  uint8_t v8 = (v5 || ((v7 && v6) && v5));
  uint8_t v9 = ((v8 ? 1.0 : 0.0) != 0.0);
  double v10 = lam_link[0];
  double v11 = sqrt(v3);
  double v12 = (v4 ? v11 : 0.0);
  double v13 = (0.0054999999999999997 / v12);
  double v14 = (0.5 / v11);
  double v15 = (v14 * (2.0 * v0));
  double v16 = ((v13 * v15) / v12);
  double v638 = (1.6000000000000001 * v16);
  double v17 = (v4 ? (-v638) : 0.0);
  double v18 = lam_link[1];
  double v19 = lam_link[2];
  double v20 = ((((v10 * v0) + (v18 * v1)) + (v19 * v2)) * 1.6000000000000001);
  double v21 = (v13 * (v10 * 1.6000000000000001));
  double v22 = ((v20 * v13) / v12);
  double v23 = (v22 * ((v14 * v15) / v11));
  double v639 = (v22 * v15);
  double v640 = (v20 * v16);
  double v24 = (v4 ? ((((((v4 ? v640 : 0.0) - v21) + (v4 ? v639 : 0.0)) / v12) * v14) + v23) : 0.0);
  double v25 = (v4 ? (v22 * v14) : 0.0);
  double v26 = ((v5 ? (v10 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v0 * v24) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v27 = ((v5 ? (v18 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v24) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v28 = ((v5 ? (v19 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v24) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v29 = (v14 * (2.0 * v1));
  double v30 = ((v13 * v29) / v12);
  double v641 = (1.6000000000000001 * v30);
  double v31 = (v4 ? (-v641) : 0.0);
  double v32 = (v13 * (v18 * 1.6000000000000001));
  double v33 = (v22 * ((v14 * v29) / v11));
  double v642 = (v22 * v29);
  double v643 = (v20 * v30);
  double v34 = (v4 ? ((((((v4 ? v643 : 0.0) - v32) + (v4 ? v642 : 0.0)) / v12) * v14) + v33) : 0.0);
  double v35 = ((v5 ? (v10 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v34) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v36 = ((v5 ? (v18 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v1 * v34) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v37 = ((v5 ? (v19 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v34) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v38 = (v14 * (2.0 * v2));
  double v39 = ((v13 * v38) / v12);
  double v644 = (1.6000000000000001 * v39);
  double v40 = (v4 ? (-v644) : 0.0);
  double v41 = (v13 * (v19 * 1.6000000000000001));
  double v42 = (v22 * ((v14 * v38) / v11));
  double v645 = (v22 * v38);
  double v646 = (v20 * v39);
  double v43 = (v4 ? ((((((v4 ? v646 : 0.0) - v41) + (v4 ? v645 : 0.0)) / v12) * v14) + v42) : 0.0);
  double v44 = ((v5 ? (v10 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v43) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v45 = ((v5 ? (v18 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v43) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v46 = ((v5 ? (v19 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v2 * v43) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v47 = (v4 ? v638 : 0.0);
  double v48 = (v4 ? (((((v21 + (v4 ? (-v640) : 0.0)) + (v4 ? (-v639) : 0.0)) / v12) * v14) - v23) : 0.0);
  double v49 = ((v5 ? (v10 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v0 * v48) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v50 = ((v5 ? (v18 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v48) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v51 = ((v5 ? (v19 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v48) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v52 = (v4 ? v641 : 0.0);
  double v53 = (v4 ? (((((v32 + (v4 ? (-v643) : 0.0)) + (v4 ? (-v642) : 0.0)) / v12) * v14) - v33) : 0.0);
  double v54 = ((v5 ? (v10 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v53) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v55 = ((v5 ? (v18 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v1 * v53) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v56 = ((v5 ? (v19 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v53) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v57 = (v4 ? v644 : 0.0);
  double v58 = (v4 ? (((((v41 + (v4 ? (-v646) : 0.0)) + (v4 ? (-v645) : 0.0)) / v12) * v14) - v42) : 0.0);
  double v59 = ((v5 ? (v10 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v58) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v60 = ((v5 ? (v18 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v58) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v61 = ((v5 ? (v19 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v2 * v58) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  uint8_t v62 = ((v9 ? 1.0 : 0.0) != 0.0);
  *(double2*)(fwd) = (double2){(v9 ? (v8 ? (-v26) : 0.0) : 0.0), (v9 ? (v8 ? (-v27) : 0.0) : 0.0)};
  *(double2*)(fwd + 2) = (double2){(v9 ? (v8 ? (-v28) : 0.0) : 0.0), (v9 ? (v8 ? v26 : 0.0) : 0.0)};
  *(double2*)(fwd + 4) = (double2){(v9 ? (v8 ? v27 : 0.0) : 0.0), (v9 ? (v8 ? v28 : 0.0) : 0.0)};
  *(double2*)(fwd + 6) = (double2){(v9 ? (v8 ? (-v35) : 0.0) : 0.0), (v9 ? (v8 ? (-v36) : 0.0) : 0.0)};
  *(double2*)(fwd + 8) = (double2){(v9 ? (v8 ? (-v37) : 0.0) : 0.0), (v9 ? (v8 ? v35 : 0.0) : 0.0)};
  *(double2*)(fwd + 10) = (double2){(v9 ? (v8 ? v36 : 0.0) : 0.0), (v9 ? (v8 ? v37 : 0.0) : 0.0)};
  *(double2*)(fwd + 12) = (double2){(v9 ? (v8 ? (-v44) : 0.0) : 0.0), (v9 ? (v8 ? (-v45) : 0.0) : 0.0)};
  *(double2*)(fwd + 14) = (double2){(v9 ? (v8 ? (-v46) : 0.0) : 0.0), (v9 ? (v8 ? v44 : 0.0) : 0.0)};
  *(double2*)(fwd + 16) = (double2){(v9 ? (v8 ? v45 : 0.0) : 0.0), (v9 ? (v8 ? v46 : 0.0) : 0.0)};
  *(double2*)(fwd + 18) = (double2){(v9 ? (v8 ? (-v49) : 0.0) : 0.0), (v9 ? (v8 ? (-v50) : 0.0) : 0.0)};
  *(double2*)(fwd + 20) = (double2){(v9 ? (v8 ? (-v51) : 0.0) : 0.0), (v9 ? (v8 ? v49 : 0.0) : 0.0)};
  *(double2*)(fwd + 22) = (double2){(v9 ? (v8 ? v50 : 0.0) : 0.0), (v9 ? (v8 ? v51 : 0.0) : 0.0)};
  *(double2*)(fwd + 24) = (double2){(v9 ? (v8 ? (-v54) : 0.0) : 0.0), (v9 ? (v8 ? (-v55) : 0.0) : 0.0)};
  *(double2*)(fwd + 26) = (double2){(v9 ? (v8 ? (-v56) : 0.0) : 0.0), (v9 ? (v8 ? v54 : 0.0) : 0.0)};
  *(double2*)(fwd + 28) = (double2){(v9 ? (v8 ? v55 : 0.0) : 0.0), (v9 ? (v8 ? v56 : 0.0) : 0.0)};
  *(double2*)(fwd + 30) = (double2){(v9 ? (v8 ? (-v59) : 0.0) : 0.0), (v9 ? (v8 ? (-v60) : 0.0) : 0.0)};
  *(double2*)(fwd + 32) = (double2){(v9 ? (v8 ? (-v61) : 0.0) : 0.0), (v9 ? (v8 ? v59 : 0.0) : 0.0)};
  *(double2*)(fwd + 34) = (double2){(v9 ? (v8 ? v60 : 0.0) : 0.0), (v9 ? (v8 ? v61 : 0.0) : 0.0)};
  fwd_1[0] = v62;
  fwd_1[1] = v62;
  fwd_1[2] = v62;
  fwd_1[3] = v62;
  fwd_1[4] = v62;
  fwd_1[5] = v62;
  fwd_1[6] = v62;
  fwd_1[7] = v62;
  fwd_1[8] = v62;
  fwd_1[9] = v62;
  fwd_1[10] = v62;
  fwd_1[11] = v62;
  fwd_1[12] = v62;
  fwd_1[13] = v62;
  fwd_1[14] = v62;
  fwd_1[15] = v62;
  fwd_1[16] = v62;
  fwd_1[17] = v62;
  fwd_1[18] = v62;
  fwd_1[19] = v62;
  fwd_1[20] = v62;
  fwd_1[21] = v62;
  fwd_1[22] = v62;
  fwd_1[23] = v62;
  fwd_1[24] = v62;
  fwd_1[25] = v62;
  fwd_1[26] = v62;
  fwd_1[27] = v62;
  fwd_1[28] = v62;
  fwd_1[29] = v62;
  fwd_1[30] = v62;
  fwd_1[31] = v62;
  fwd_1[32] = v62;
  fwd_1[33] = v62;
  fwd_1[34] = v62;
  fwd_1[35] = v62;
}

static inline void link_adj_3b380608b7_support_raw(const double* left, const double* right, const double* lam_link, double* adj_link) {
  double v0 = lam_link[0];
  double v1 = (right[0] - left[0]);
  double v2 = (right[1] - left[1]);
  double v3 = (right[2] - left[2]);
  double v4 = (((v1 * v1) + (v2 * v2)) + (v3 * v3));
  uint8_t v5 = (0.0 < v4);
  double v6 = sqrt(v4);
  double v7 = (v5 ? v6 : 0.0);
  double v8 = (0.0054999999999999997 / v7);
  double v9 = (1.6000000000000001 * (1.0 - v8));
  uint8_t v10 = ((v5 ? 1.0 : 0.0) != 0.0);
  uint8_t v11 = ((v10 ? 1.0 : 0.0) != 0.0);
  double v12 = lam_link[1];
  double v13 = lam_link[2];
  double v14 = (v5 ? (((((((v0 * v1) + (v12 * v2)) + (v13 * v3)) * 1.6000000000000001) * v8) / v7) * (0.5 / v6)) : 0.0);
  double v15 = ((v0 * v9) + (v11 ? (v10 ? (2.0 * (v14 * v1)) : 0.0) : 0.0));
  double v16 = ((v12 * v9) + (v11 ? (v10 ? (2.0 * (v14 * v2)) : 0.0) : 0.0));
  double v17 = ((v13 * v9) + (v11 ? (v10 ? (2.0 * (v14 * v3)) : 0.0) : 0.0));
  *(double2*)(adj_link) = (double2){(-v15), (-v16)};
  *(double2*)(adj_link + 2) = (double2){(-v17), v15};
  *(double2*)(adj_link + 4) = (double2){v16, v17};
}

static inline void link_adj_3b380608b7_raw(const double* left, const double* right, const double* lam_link, double* adj_link) {
  double v0 = lam_link[0];
  double v1 = (right[0] - left[0]);
  double v2 = (right[1] - left[1]);
  double v3 = (right[2] - left[2]);
  double v4 = (((v1 * v1) + (v2 * v2)) + (v3 * v3));
  uint8_t v5 = (0.0 < v4);
  double v6 = sqrt(v4);
  double v7 = (v5 ? v6 : 0.0);
  double v8 = (0.0054999999999999997 / v7);
  double v9 = (1.6000000000000001 * (1.0 - v8));
  uint8_t v10 = ((v5 ? 1.0 : 0.0) != 0.0);
  uint8_t v11 = ((v10 ? 1.0 : 0.0) != 0.0);
  double v12 = lam_link[1];
  double v13 = lam_link[2];
  double v14 = (v5 ? (((((((v0 * v1) + (v12 * v2)) + (v13 * v3)) * 1.6000000000000001) * v8) / v7) * (0.5 / v6)) : 0.0);
  double v15 = ((v0 * v9) + (v11 ? (v10 ? (2.0 * (v14 * v1)) : 0.0) : 0.0));
  double v16 = ((v12 * v9) + (v11 ? (v10 ? (2.0 * (v14 * v2)) : 0.0) : 0.0));
  double v17 = ((v13 * v9) + (v11 ? (v10 ? (2.0 * (v14 * v3)) : 0.0) : 0.0));
  *(double2*)(adj_link) = (double2){(-v15), (-v16)};
  *(double2*)(adj_link + 2) = (double2){(-v17), v15};
  *(double2*)(adj_link + 4) = (double2){v16, v17};
}

static __attribute__((noinline)) void link_adj_3b380608b7_fwd_pack_6ac38f52b2_support_raw(const double* left, const double* right, const double* lam_link, double* fwd, uint8_t* fwd_1) {
  double v0 = (right[0] - left[0]);
  double v1 = (right[1] - left[1]);
  double v2 = (right[2] - left[2]);
  double v3 = (((v0 * v0) + (v1 * v1)) + (v2 * v2));
  uint8_t v4 = (0.0 < v3);
  uint8_t v5 = ((v4 ? 1.0 : 0.0) != 0.0);
  uint8_t v6 = ((v5 ? 1.0 : 0.0) != 0.0);
  uint8_t v7 = (v6 ? v5 : 0);
  uint8_t v8 = (v5 || ((v7 && v6) && v5));
  uint8_t v9 = ((v8 ? 1.0 : 0.0) != 0.0);
  double v10 = lam_link[0];
  double v11 = sqrt(v3);
  double v12 = (v4 ? v11 : 0.0);
  double v13 = (0.0054999999999999997 / v12);
  double v14 = (0.5 / v11);
  double v15 = (v14 * (2.0 * v0));
  double v16 = ((v13 * v15) / v12);
  double v647 = (1.6000000000000001 * v16);
  double v17 = (v4 ? (-v647) : 0.0);
  double v18 = lam_link[1];
  double v19 = lam_link[2];
  double v20 = ((((v10 * v0) + (v18 * v1)) + (v19 * v2)) * 1.6000000000000001);
  double v21 = (v13 * (v10 * 1.6000000000000001));
  double v22 = ((v20 * v13) / v12);
  double v23 = (v22 * ((v14 * v15) / v11));
  double v648 = (v22 * v15);
  double v649 = (v20 * v16);
  double v24 = (v4 ? ((((((v4 ? v649 : 0.0) - v21) + (v4 ? v648 : 0.0)) / v12) * v14) + v23) : 0.0);
  double v25 = (v4 ? (v22 * v14) : 0.0);
  double v26 = ((v5 ? (v10 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v0 * v24) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v27 = ((v5 ? (v18 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v24) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v28 = ((v5 ? (v19 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v24) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v29 = (v14 * (2.0 * v1));
  double v30 = ((v13 * v29) / v12);
  double v650 = (1.6000000000000001 * v30);
  double v31 = (v4 ? (-v650) : 0.0);
  double v32 = (v13 * (v18 * 1.6000000000000001));
  double v33 = (v22 * ((v14 * v29) / v11));
  double v651 = (v22 * v29);
  double v652 = (v20 * v30);
  double v34 = (v4 ? ((((((v4 ? v652 : 0.0) - v32) + (v4 ? v651 : 0.0)) / v12) * v14) + v33) : 0.0);
  double v35 = ((v5 ? (v10 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v34) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v36 = ((v5 ? (v18 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v1 * v34) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v37 = ((v5 ? (v19 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v34) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v38 = (v14 * (2.0 * v2));
  double v39 = ((v13 * v38) / v12);
  double v653 = (1.6000000000000001 * v39);
  double v40 = (v4 ? (-v653) : 0.0);
  double v41 = (v13 * (v19 * 1.6000000000000001));
  double v42 = (v22 * ((v14 * v38) / v11));
  double v654 = (v22 * v38);
  double v655 = (v20 * v39);
  double v43 = (v4 ? ((((((v4 ? v655 : 0.0) - v41) + (v4 ? v654 : 0.0)) / v12) * v14) + v42) : 0.0);
  double v44 = ((v5 ? (v10 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v43) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v45 = ((v5 ? (v18 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v43) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v46 = ((v5 ? (v19 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v2 * v43) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v47 = (v4 ? v647 : 0.0);
  double v48 = (v4 ? (((((v21 + (v4 ? (-v649) : 0.0)) + (v4 ? (-v648) : 0.0)) / v12) * v14) - v23) : 0.0);
  double v49 = ((v5 ? (v10 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v0 * v48) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v50 = ((v5 ? (v18 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v48) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v51 = ((v5 ? (v19 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v48) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v52 = (v4 ? v650 : 0.0);
  double v53 = (v4 ? (((((v32 + (v4 ? (-v652) : 0.0)) + (v4 ? (-v651) : 0.0)) / v12) * v14) - v33) : 0.0);
  double v54 = ((v5 ? (v10 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v53) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v55 = ((v5 ? (v18 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v1 * v53) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v56 = ((v5 ? (v19 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v53) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v57 = (v4 ? v653 : 0.0);
  double v58 = (v4 ? (((((v41 + (v4 ? (-v655) : 0.0)) + (v4 ? (-v654) : 0.0)) / v12) * v14) - v42) : 0.0);
  double v59 = ((v5 ? (v10 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v58) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v60 = ((v5 ? (v18 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v58) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v61 = ((v5 ? (v19 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v2 * v58) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v62 = (1.6000000000000001 * (1.0 - v13));
  uint8_t v63 = (v5 ? v5 : 0);
  uint8_t v64 = (v6 ? ((v63 && v5) && v5) : 0);
  double v65 = (v4 ? ((((v0 * 1.6000000000000001) * v13) / v12) * v14) : 0.0);
  double v66 = (v62 + (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v0 * v65)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0));
  double v67 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v1 * v65)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v68 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v2 * v65)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v69 = (v4 ? ((((v1 * 1.6000000000000001) * v13) / v12) * v14) : 0.0);
  double v70 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v0 * v69)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v71 = (v62 + (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v1 * v69)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0));
  double v72 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v2 * v69)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v73 = (v4 ? ((((v2 * 1.6000000000000001) * v13) / v12) * v14) : 0.0);
  double v74 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v0 * v73)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v75 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v1 * v73)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v76 = (v62 + (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v2 * v73)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0));
  uint8_t v77 = ((v9 ? 1.0 : 0.0) != 0.0);
  *(double2*)(fwd) = (double2){(v9 ? (v8 ? (-v26) : 0.0) : 0.0), (v9 ? (v8 ? (-v27) : 0.0) : 0.0)};
  *(double2*)(fwd + 2) = (double2){(v9 ? (v8 ? (-v28) : 0.0) : 0.0), (v9 ? (v8 ? v26 : 0.0) : 0.0)};
  *(double2*)(fwd + 4) = (double2){(v9 ? (v8 ? v27 : 0.0) : 0.0), (v9 ? (v8 ? v28 : 0.0) : 0.0)};
  *(double2*)(fwd + 6) = (double2){(v9 ? (v8 ? (-v35) : 0.0) : 0.0), (v9 ? (v8 ? (-v36) : 0.0) : 0.0)};
  *(double2*)(fwd + 8) = (double2){(v9 ? (v8 ? (-v37) : 0.0) : 0.0), (v9 ? (v8 ? v35 : 0.0) : 0.0)};
  *(double2*)(fwd + 10) = (double2){(v9 ? (v8 ? v36 : 0.0) : 0.0), (v9 ? (v8 ? v37 : 0.0) : 0.0)};
  *(double2*)(fwd + 12) = (double2){(v9 ? (v8 ? (-v44) : 0.0) : 0.0), (v9 ? (v8 ? (-v45) : 0.0) : 0.0)};
  *(double2*)(fwd + 14) = (double2){(v9 ? (v8 ? (-v46) : 0.0) : 0.0), (v9 ? (v8 ? v44 : 0.0) : 0.0)};
  *(double2*)(fwd + 16) = (double2){(v9 ? (v8 ? v45 : 0.0) : 0.0), (v9 ? (v8 ? v46 : 0.0) : 0.0)};
  *(double2*)(fwd + 18) = (double2){(v9 ? (v8 ? (-v49) : 0.0) : 0.0), (v9 ? (v8 ? (-v50) : 0.0) : 0.0)};
  *(double2*)(fwd + 20) = (double2){(v9 ? (v8 ? (-v51) : 0.0) : 0.0), (v9 ? (v8 ? v49 : 0.0) : 0.0)};
  *(double2*)(fwd + 22) = (double2){(v9 ? (v8 ? v50 : 0.0) : 0.0), (v9 ? (v8 ? v51 : 0.0) : 0.0)};
  *(double2*)(fwd + 24) = (double2){(v9 ? (v8 ? (-v54) : 0.0) : 0.0), (v9 ? (v8 ? (-v55) : 0.0) : 0.0)};
  *(double2*)(fwd + 26) = (double2){(v9 ? (v8 ? (-v56) : 0.0) : 0.0), (v9 ? (v8 ? v54 : 0.0) : 0.0)};
  *(double2*)(fwd + 28) = (double2){(v9 ? (v8 ? v55 : 0.0) : 0.0), (v9 ? (v8 ? v56 : 0.0) : 0.0)};
  *(double2*)(fwd + 30) = (double2){(v9 ? (v8 ? (-v59) : 0.0) : 0.0), (v9 ? (v8 ? (-v60) : 0.0) : 0.0)};
  *(double2*)(fwd + 32) = (double2){(v9 ? (v8 ? (-v61) : 0.0) : 0.0), (v9 ? (v8 ? v59 : 0.0) : 0.0)};
  *(double2*)(fwd + 34) = (double2){(v9 ? (v8 ? v60 : 0.0) : 0.0), (v9 ? (v8 ? v61 : 0.0) : 0.0)};
  *(double2*)(fwd + 36) = (double2){(-v66), (-v67)};
  *(double2*)(fwd + 38) = (double2){(-v68), v66};
  *(double2*)(fwd + 40) = (double2){v67, v68};
  *(double2*)(fwd + 42) = (double2){(-v70), (-v71)};
  *(double2*)(fwd + 44) = (double2){(-v72), v70};
  *(double2*)(fwd + 46) = (double2){v71, v72};
  *(double2*)(fwd + 48) = (double2){(-v74), (-v75)};
  *(double2*)(fwd + 50) = (double2){(-v76), v74};
  *(double2*)(fwd + 52) = (double2){v75, v76};
  fwd_1[0] = v77;
  fwd_1[1] = v77;
  fwd_1[2] = v77;
  fwd_1[3] = v77;
  fwd_1[4] = v77;
  fwd_1[5] = v77;
  fwd_1[6] = v77;
  fwd_1[7] = v77;
  fwd_1[8] = v77;
  fwd_1[9] = v77;
  fwd_1[10] = v77;
  fwd_1[11] = v77;
  fwd_1[12] = v77;
  fwd_1[13] = v77;
  fwd_1[14] = v77;
  fwd_1[15] = v77;
  fwd_1[16] = v77;
  fwd_1[17] = v77;
  fwd_1[18] = v77;
  fwd_1[19] = v77;
  fwd_1[20] = v77;
  fwd_1[21] = v77;
  fwd_1[22] = v77;
  fwd_1[23] = v77;
  fwd_1[24] = v77;
  fwd_1[25] = v77;
  fwd_1[26] = v77;
  fwd_1[27] = v77;
  fwd_1[28] = v77;
  fwd_1[29] = v77;
  fwd_1[30] = v77;
  fwd_1[31] = v77;
  fwd_1[32] = v77;
  fwd_1[33] = v77;
  fwd_1[34] = v77;
  fwd_1[35] = v77;
}

static __attribute__((noinline)) void link_adj_3b380608b7_fwd_pack_6ac38f52b2_raw(const double* left, const double* right, const double* lam_link, double* fwd, uint8_t* fwd_1) {
  double v0 = (right[0] - left[0]);
  double v1 = (right[1] - left[1]);
  double v2 = (right[2] - left[2]);
  double v3 = (((v0 * v0) + (v1 * v1)) + (v2 * v2));
  uint8_t v4 = (0.0 < v3);
  uint8_t v5 = ((v4 ? 1.0 : 0.0) != 0.0);
  uint8_t v6 = ((v5 ? 1.0 : 0.0) != 0.0);
  uint8_t v7 = (v6 ? v5 : 0);
  uint8_t v8 = (v5 || ((v7 && v6) && v5));
  uint8_t v9 = ((v8 ? 1.0 : 0.0) != 0.0);
  double v10 = lam_link[0];
  double v11 = sqrt(v3);
  double v12 = (v4 ? v11 : 0.0);
  double v13 = (0.0054999999999999997 / v12);
  double v14 = (0.5 / v11);
  double v15 = (v14 * (2.0 * v0));
  double v16 = ((v13 * v15) / v12);
  double v656 = (1.6000000000000001 * v16);
  double v17 = (v4 ? (-v656) : 0.0);
  double v18 = lam_link[1];
  double v19 = lam_link[2];
  double v20 = ((((v10 * v0) + (v18 * v1)) + (v19 * v2)) * 1.6000000000000001);
  double v21 = (v13 * (v10 * 1.6000000000000001));
  double v22 = ((v20 * v13) / v12);
  double v23 = (v22 * ((v14 * v15) / v11));
  double v657 = (v22 * v15);
  double v658 = (v20 * v16);
  double v24 = (v4 ? ((((((v4 ? v658 : 0.0) - v21) + (v4 ? v657 : 0.0)) / v12) * v14) + v23) : 0.0);
  double v25 = (v4 ? (v22 * v14) : 0.0);
  double v26 = ((v5 ? (v10 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v0 * v24) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v27 = ((v5 ? (v18 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v24) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v28 = ((v5 ? (v19 * v17) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v24) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v29 = (v14 * (2.0 * v1));
  double v30 = ((v13 * v29) / v12);
  double v659 = (1.6000000000000001 * v30);
  double v31 = (v4 ? (-v659) : 0.0);
  double v32 = (v13 * (v18 * 1.6000000000000001));
  double v33 = (v22 * ((v14 * v29) / v11));
  double v660 = (v22 * v29);
  double v661 = (v20 * v30);
  double v34 = (v4 ? ((((((v4 ? v661 : 0.0) - v32) + (v4 ? v660 : 0.0)) / v12) * v14) + v33) : 0.0);
  double v35 = ((v5 ? (v10 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v34) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v36 = ((v5 ? (v18 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v1 * v34) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v37 = ((v5 ? (v19 * v31) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v34) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v38 = (v14 * (2.0 * v2));
  double v39 = ((v13 * v38) / v12);
  double v662 = (1.6000000000000001 * v39);
  double v40 = (v4 ? (-v662) : 0.0);
  double v41 = (v13 * (v19 * 1.6000000000000001));
  double v42 = (v22 * ((v14 * v38) / v11));
  double v663 = (v22 * v38);
  double v664 = (v20 * v39);
  double v43 = (v4 ? ((((((v4 ? v664 : 0.0) - v41) + (v4 ? v663 : 0.0)) / v12) * v14) + v42) : 0.0);
  double v44 = ((v5 ? (v10 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v43) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v45 = ((v5 ? (v18 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v43) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v46 = ((v5 ? (v19 * v40) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v2 * v43) : 0.0) - v25)) : 0.0) : 0.0) : 0.0));
  double v47 = (v4 ? v656 : 0.0);
  double v48 = (v4 ? (((((v21 + (v4 ? (-v658) : 0.0)) + (v4 ? (-v657) : 0.0)) / v12) * v14) - v23) : 0.0);
  double v49 = ((v5 ? (v10 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v0 * v48) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v50 = ((v5 ? (v18 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v48) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v51 = ((v5 ? (v19 * v47) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v48) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v52 = (v4 ? v659 : 0.0);
  double v53 = (v4 ? (((((v32 + (v4 ? (-v661) : 0.0)) + (v4 ? (-v660) : 0.0)) / v12) * v14) - v33) : 0.0);
  double v54 = ((v5 ? (v10 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v53) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v55 = ((v5 ? (v18 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v1 * v53) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v56 = ((v5 ? (v19 * v52) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v2 * v53) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v57 = (v4 ? v662 : 0.0);
  double v58 = (v4 ? (((((v41 + (v4 ? (-v664) : 0.0)) + (v4 ? (-v663) : 0.0)) / v12) * v14) - v42) : 0.0);
  double v59 = ((v5 ? (v10 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v0 * v58) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v60 = ((v5 ? (v18 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * (v5 ? (v1 * v58) : 0.0)) : 0.0) : 0.0) : 0.0));
  double v61 = ((v5 ? (v19 * v57) : 0.0) + (v7 ? (v6 ? (v5 ? (2.0 * ((v5 ? (v2 * v58) : 0.0) + v25)) : 0.0) : 0.0) : 0.0));
  double v62 = (1.6000000000000001 * (1.0 - v13));
  uint8_t v63 = (v5 ? v5 : 0);
  uint8_t v64 = (v6 ? ((v63 && v5) && v5) : 0);
  double v65 = (v4 ? ((((v0 * 1.6000000000000001) * v13) / v12) * v14) : 0.0);
  double v66 = (v62 + (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v0 * v65)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0));
  double v67 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v1 * v65)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v68 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v2 * v65)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v69 = (v4 ? ((((v1 * 1.6000000000000001) * v13) / v12) * v14) : 0.0);
  double v70 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v0 * v69)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v71 = (v62 + (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v1 * v69)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0));
  double v72 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v2 * v69)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v73 = (v4 ? ((((v2 * 1.6000000000000001) * v13) / v12) * v14) : 0.0);
  double v74 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v0 * v73)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v75 = (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v1 * v73)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0);
  double v76 = (v62 + (v64 ? (v6 ? (v63 ? (v5 ? (v5 ? (2.0 * (v2 * v73)) : 0.0) : 0.0) : 0.0) : 0.0) : 0.0));
  uint8_t v77 = ((v9 ? 1.0 : 0.0) != 0.0);
  *(double2*)(fwd) = (double2){(v9 ? (v8 ? (-v26) : 0.0) : 0.0), (v9 ? (v8 ? (-v27) : 0.0) : 0.0)};
  *(double2*)(fwd + 2) = (double2){(v9 ? (v8 ? (-v28) : 0.0) : 0.0), (v9 ? (v8 ? v26 : 0.0) : 0.0)};
  *(double2*)(fwd + 4) = (double2){(v9 ? (v8 ? v27 : 0.0) : 0.0), (v9 ? (v8 ? v28 : 0.0) : 0.0)};
  *(double2*)(fwd + 6) = (double2){(v9 ? (v8 ? (-v35) : 0.0) : 0.0), (v9 ? (v8 ? (-v36) : 0.0) : 0.0)};
  *(double2*)(fwd + 8) = (double2){(v9 ? (v8 ? (-v37) : 0.0) : 0.0), (v9 ? (v8 ? v35 : 0.0) : 0.0)};
  *(double2*)(fwd + 10) = (double2){(v9 ? (v8 ? v36 : 0.0) : 0.0), (v9 ? (v8 ? v37 : 0.0) : 0.0)};
  *(double2*)(fwd + 12) = (double2){(v9 ? (v8 ? (-v44) : 0.0) : 0.0), (v9 ? (v8 ? (-v45) : 0.0) : 0.0)};
  *(double2*)(fwd + 14) = (double2){(v9 ? (v8 ? (-v46) : 0.0) : 0.0), (v9 ? (v8 ? v44 : 0.0) : 0.0)};
  *(double2*)(fwd + 16) = (double2){(v9 ? (v8 ? v45 : 0.0) : 0.0), (v9 ? (v8 ? v46 : 0.0) : 0.0)};
  *(double2*)(fwd + 18) = (double2){(v9 ? (v8 ? (-v49) : 0.0) : 0.0), (v9 ? (v8 ? (-v50) : 0.0) : 0.0)};
  *(double2*)(fwd + 20) = (double2){(v9 ? (v8 ? (-v51) : 0.0) : 0.0), (v9 ? (v8 ? v49 : 0.0) : 0.0)};
  *(double2*)(fwd + 22) = (double2){(v9 ? (v8 ? v50 : 0.0) : 0.0), (v9 ? (v8 ? v51 : 0.0) : 0.0)};
  *(double2*)(fwd + 24) = (double2){(v9 ? (v8 ? (-v54) : 0.0) : 0.0), (v9 ? (v8 ? (-v55) : 0.0) : 0.0)};
  *(double2*)(fwd + 26) = (double2){(v9 ? (v8 ? (-v56) : 0.0) : 0.0), (v9 ? (v8 ? v54 : 0.0) : 0.0)};
  *(double2*)(fwd + 28) = (double2){(v9 ? (v8 ? v55 : 0.0) : 0.0), (v9 ? (v8 ? v56 : 0.0) : 0.0)};
  *(double2*)(fwd + 30) = (double2){(v9 ? (v8 ? (-v59) : 0.0) : 0.0), (v9 ? (v8 ? (-v60) : 0.0) : 0.0)};
  *(double2*)(fwd + 32) = (double2){(v9 ? (v8 ? (-v61) : 0.0) : 0.0), (v9 ? (v8 ? v59 : 0.0) : 0.0)};
  *(double2*)(fwd + 34) = (double2){(v9 ? (v8 ? v60 : 0.0) : 0.0), (v9 ? (v8 ? v61 : 0.0) : 0.0)};
  *(double2*)(fwd + 36) = (double2){(-v66), (-v67)};
  *(double2*)(fwd + 38) = (double2){(-v68), v66};
  *(double2*)(fwd + 40) = (double2){v67, v68};
  *(double2*)(fwd + 42) = (double2){(-v70), (-v71)};
  *(double2*)(fwd + 44) = (double2){(-v72), v70};
  *(double2*)(fwd + 46) = (double2){v71, v72};
  *(double2*)(fwd + 48) = (double2){(-v74), (-v75)};
  *(double2*)(fwd + 50) = (double2){(-v76), v74};
  *(double2*)(fwd + 52) = (double2){v75, v76};
  fwd_1[0] = v77;
  fwd_1[1] = v77;
  fwd_1[2] = v77;
  fwd_1[3] = v77;
  fwd_1[4] = v77;
  fwd_1[5] = v77;
  fwd_1[6] = v77;
  fwd_1[7] = v77;
  fwd_1[8] = v77;
  fwd_1[9] = v77;
  fwd_1[10] = v77;
  fwd_1[11] = v77;
  fwd_1[12] = v77;
  fwd_1[13] = v77;
  fwd_1[14] = v77;
  fwd_1[15] = v77;
  fwd_1[16] = v77;
  fwd_1[17] = v77;
  fwd_1[18] = v77;
  fwd_1[19] = v77;
  fwd_1[20] = v77;
  fwd_1[21] = v77;
  fwd_1[22] = v77;
  fwd_1[23] = v77;
  fwd_1[24] = v77;
  fwd_1[25] = v77;
  fwd_1[26] = v77;
  fwd_1[27] = v77;
  fwd_1[28] = v77;
  fwd_1[29] = v77;
  fwd_1[30] = v77;
  fwd_1[31] = v77;
  fwd_1[32] = v77;
  fwd_1[33] = v77;
  fwd_1[34] = v77;
  fwd_1[35] = v77;
}

static __attribute__((noinline)) void ode_fwd_b2b27b3602_raw(const double* x, double* fwd_ode) {
  double v0 = x[3];
  double v1 = x[0];
  double v2 = (v0 - v1);
  double v3 = x[4];
  double v4 = x[1];
  double v5 = (v3 - v4);
  double v6 = x[5];
  double v7 = x[2];
  double v8 = (v6 - v7);
  double v9 = (((v2 * v2) + (v5 * v5)) + (v8 * v8));
  uint8_t v10 = (0.0 < v9);
  uint8_t v11 = ((v10 ? 1.0 : 0.0) != 0.0);
  double v12 = sqrt(v9);
  double v13 = (v10 ? v12 : 0.0);
  double v14 = (0.0054999999999999997 / v13);
  double v15 = (0.5 / v12);
  double v16 = (1.6000000000000001 * ((v14 * (v15 * (2.0 * v2))) / v13));
  double v17 = (v10 ? (-v16) : 0.0);
  double v18 = (1.6000000000000001 * (1.0 - v14));
  double v19 = ((v11 ? (v2 * v17) : 0.0) - v18);
  double v20 = (((v1 * v1) + (v4 * v4)) + (v7 * v7));
  uint8_t v21 = (0.0 < v20);
  uint8_t v22 = ((v21 ? 1.0 : 0.0) != 0.0);
  double v23 = sqrt(v20);
  double v24 = (v21 ? v23 : 0.0);
  double v25 = (0.0054999999999999997 / v24);
  double v26 = (0.5 / v23);
  double v27 = (v21 ? (1.6000000000000001 * ((v25 * (v26 * (2.0 * v1))) / v24)) : 0.0);
  double v28 = (1.6000000000000001 * (1.0 - v25));
  double v29 = (v11 ? (v5 * v17) : 0.0);
  double v30 = (v11 ? (v8 * v17) : 0.0);
  double v31 = (1.6000000000000001 * ((v14 * (v15 * (2.0 * v5))) / v13));
  double v32 = (v10 ? (-v31) : 0.0);
  double v33 = (v11 ? (v2 * v32) : 0.0);
  double v34 = (v21 ? (1.6000000000000001 * ((v25 * (v26 * (2.0 * v4))) / v24)) : 0.0);
  double v35 = ((v11 ? (v5 * v32) : 0.0) - v18);
  double v36 = (v11 ? (v8 * v32) : 0.0);
  double v37 = (1.6000000000000001 * ((v14 * (v15 * (2.0 * v8))) / v13));
  double v38 = (v10 ? (-v37) : 0.0);
  double v39 = (v11 ? (v2 * v38) : 0.0);
  double v40 = (v21 ? (1.6000000000000001 * ((v25 * (v26 * (2.0 * v7))) / v24)) : 0.0);
  double v41 = (v11 ? (v5 * v38) : 0.0);
  double v42 = ((v11 ? (v8 * v38) : 0.0) - v18);
  double v43 = (v10 ? v16 : 0.0);
  double v44 = ((v11 ? (v2 * v43) : 0.0) + v18);
  double v45 = (v11 ? (v5 * v43) : 0.0);
  double v46 = (v11 ? (v8 * v43) : 0.0);
  double v47 = x[6];
  double v48 = (v47 - v0);
  double v49 = x[7];
  double v50 = (v49 - v3);
  double v51 = x[8];
  double v52 = (v51 - v6);
  double v53 = (((v48 * v48) + (v50 * v50)) + (v52 * v52));
  uint8_t v54 = (0.0 < v53);
  uint8_t v55 = ((v54 ? 1.0 : 0.0) != 0.0);
  double v56 = sqrt(v53);
  double v57 = (v54 ? v56 : 0.0);
  double v58 = (0.0054999999999999997 / v57);
  double v59 = (0.5 / v56);
  double v60 = (1.6000000000000001 * ((v58 * (v59 * (2.0 * v48))) / v57));
  double v61 = (v54 ? (-v60) : 0.0);
  double v62 = (1.6000000000000001 * (1.0 - v58));
  double v63 = ((v55 ? (v48 * v61) : 0.0) - v62);
  double v64 = (v55 ? (v50 * v61) : 0.0);
  double v65 = (v55 ? (v52 * v61) : 0.0);
  double v66 = (v10 ? v31 : 0.0);
  double v67 = (v11 ? (v2 * v66) : 0.0);
  double v68 = ((v11 ? (v5 * v66) : 0.0) + v18);
  double v69 = (v11 ? (v8 * v66) : 0.0);
  double v70 = (1.6000000000000001 * ((v58 * (v59 * (2.0 * v50))) / v57));
  double v71 = (v54 ? (-v70) : 0.0);
  double v72 = (v55 ? (v48 * v71) : 0.0);
  double v73 = ((v55 ? (v50 * v71) : 0.0) - v62);
  double v74 = (v55 ? (v52 * v71) : 0.0);
  double v75 = (v10 ? v37 : 0.0);
  double v76 = (v11 ? (v2 * v75) : 0.0);
  double v77 = (v11 ? (v5 * v75) : 0.0);
  double v78 = ((v11 ? (v8 * v75) : 0.0) + v18);
  double v79 = (1.6000000000000001 * ((v58 * (v59 * (2.0 * v52))) / v57));
  double v80 = (v54 ? (-v79) : 0.0);
  double v81 = (v55 ? (v48 * v80) : 0.0);
  double v82 = (v55 ? (v50 * v80) : 0.0);
  double v83 = ((v55 ? (v52 * v80) : 0.0) - v62);
  double v84 = (v54 ? v60 : 0.0);
  double v85 = ((v55 ? (v48 * v84) : 0.0) + v62);
  double v86 = (v55 ? (v50 * v84) : 0.0);
  double v87 = (v55 ? (v52 * v84) : 0.0);
  double v88 = x[9];
  double v89 = (v88 - v47);
  double v90 = x[10];
  double v91 = (v90 - v49);
  double v92 = x[11];
  double v93 = (v92 - v51);
  double v94 = (((v89 * v89) + (v91 * v91)) + (v93 * v93));
  uint8_t v95 = (0.0 < v94);
  uint8_t v96 = ((v95 ? 1.0 : 0.0) != 0.0);
  double v97 = sqrt(v94);
  double v98 = (v95 ? v97 : 0.0);
  double v99 = (0.0054999999999999997 / v98);
  double v100 = (0.5 / v97);
  double v101 = (1.6000000000000001 * ((v99 * (v100 * (2.0 * v89))) / v98));
  double v102 = (v95 ? (-v101) : 0.0);
  double v103 = (1.6000000000000001 * (1.0 - v99));
  double v104 = ((v96 ? (v89 * v102) : 0.0) - v103);
  double v105 = (v96 ? (v91 * v102) : 0.0);
  double v106 = (v96 ? (v93 * v102) : 0.0);
  double v107 = (v54 ? v70 : 0.0);
  double v108 = (v55 ? (v48 * v107) : 0.0);
  double v109 = ((v55 ? (v50 * v107) : 0.0) + v62);
  double v110 = (v55 ? (v52 * v107) : 0.0);
  double v111 = (1.6000000000000001 * ((v99 * (v100 * (2.0 * v91))) / v98));
  double v112 = (v95 ? (-v111) : 0.0);
  double v113 = (v96 ? (v89 * v112) : 0.0);
  double v114 = ((v96 ? (v91 * v112) : 0.0) - v103);
  double v115 = (v96 ? (v93 * v112) : 0.0);
  double v116 = (v54 ? v79 : 0.0);
  double v117 = (v55 ? (v48 * v116) : 0.0);
  double v118 = (v55 ? (v50 * v116) : 0.0);
  double v119 = ((v55 ? (v52 * v116) : 0.0) + v62);
  double v120 = (1.6000000000000001 * ((v99 * (v100 * (2.0 * v93))) / v98));
  double v121 = (v95 ? (-v120) : 0.0);
  double v122 = (v96 ? (v89 * v121) : 0.0);
  double v123 = (v96 ? (v91 * v121) : 0.0);
  double v124 = ((v96 ? (v93 * v121) : 0.0) - v103);
  double v125 = (v95 ? v101 : 0.0);
  double v126 = ((v96 ? (v89 * v125) : 0.0) + v103);
  double v127 = (v96 ? (v91 * v125) : 0.0);
  double v128 = (v96 ? (v93 * v125) : 0.0);
  double v129 = x[12];
  double v130 = (v129 - v88);
  double v131 = x[13];
  double v132 = (v131 - v90);
  double v133 = x[14];
  double v134 = (v133 - v92);
  double v135 = (((v130 * v130) + (v132 * v132)) + (v134 * v134));
  uint8_t v136 = (0.0 < v135);
  uint8_t v137 = ((v136 ? 1.0 : 0.0) != 0.0);
  double v138 = sqrt(v135);
  double v139 = (v136 ? v138 : 0.0);
  double v140 = (0.0054999999999999997 / v139);
  double v141 = (0.5 / v138);
  double v142 = (1.6000000000000001 * ((v140 * (v141 * (2.0 * v130))) / v139));
  double v143 = (v136 ? (-v142) : 0.0);
  double v144 = (1.6000000000000001 * (1.0 - v140));
  double v145 = ((v137 ? (v130 * v143) : 0.0) - v144);
  double v146 = (v137 ? (v132 * v143) : 0.0);
  double v147 = (v137 ? (v134 * v143) : 0.0);
  double v148 = (v95 ? v111 : 0.0);
  double v149 = (v96 ? (v89 * v148) : 0.0);
  double v150 = ((v96 ? (v91 * v148) : 0.0) + v103);
  double v151 = (v96 ? (v93 * v148) : 0.0);
  double v152 = (1.6000000000000001 * ((v140 * (v141 * (2.0 * v132))) / v139));
  double v153 = (v136 ? (-v152) : 0.0);
  double v154 = (v137 ? (v130 * v153) : 0.0);
  double v155 = ((v137 ? (v132 * v153) : 0.0) - v144);
  double v156 = (v137 ? (v134 * v153) : 0.0);
  double v157 = (v95 ? v120 : 0.0);
  double v158 = (v96 ? (v89 * v157) : 0.0);
  double v159 = (v96 ? (v91 * v157) : 0.0);
  double v160 = ((v96 ? (v93 * v157) : 0.0) + v103);
  double v161 = (1.6000000000000001 * ((v140 * (v141 * (2.0 * v134))) / v139));
  double v162 = (v136 ? (-v161) : 0.0);
  double v163 = (v137 ? (v130 * v162) : 0.0);
  double v164 = (v137 ? (v132 * v162) : 0.0);
  double v165 = ((v137 ? (v134 * v162) : 0.0) - v144);
  double v166 = (v136 ? v142 : 0.0);
  double v167 = ((v137 ? (v130 * v166) : 0.0) + v144);
  double v168 = (v137 ? (v132 * v166) : 0.0);
  double v169 = (v137 ? (v134 * v166) : 0.0);
  double v170 = x[15];
  double v171 = (v170 - v129);
  double v172 = x[16];
  double v173 = (v172 - v131);
  double v174 = x[17];
  double v175 = (v174 - v133);
  double v176 = (((v171 * v171) + (v173 * v173)) + (v175 * v175));
  uint8_t v177 = (0.0 < v176);
  uint8_t v178 = ((v177 ? 1.0 : 0.0) != 0.0);
  double v179 = sqrt(v176);
  double v180 = (v177 ? v179 : 0.0);
  double v181 = (0.0054999999999999997 / v180);
  double v182 = (0.5 / v179);
  double v183 = (1.6000000000000001 * ((v181 * (v182 * (2.0 * v171))) / v180));
  double v184 = (v177 ? (-v183) : 0.0);
  double v185 = (1.6000000000000001 * (1.0 - v181));
  double v186 = ((v178 ? (v171 * v184) : 0.0) - v185);
  double v187 = (v178 ? (v173 * v184) : 0.0);
  double v188 = (v178 ? (v175 * v184) : 0.0);
  double v189 = (v136 ? v152 : 0.0);
  double v190 = (v137 ? (v130 * v189) : 0.0);
  double v191 = ((v137 ? (v132 * v189) : 0.0) + v144);
  double v192 = (v137 ? (v134 * v189) : 0.0);
  double v193 = (1.6000000000000001 * ((v181 * (v182 * (2.0 * v173))) / v180));
  double v194 = (v177 ? (-v193) : 0.0);
  double v195 = (v178 ? (v171 * v194) : 0.0);
  double v196 = ((v178 ? (v173 * v194) : 0.0) - v185);
  double v197 = (v178 ? (v175 * v194) : 0.0);
  double v198 = (v136 ? v161 : 0.0);
  double v199 = (v137 ? (v130 * v198) : 0.0);
  double v200 = (v137 ? (v132 * v198) : 0.0);
  double v201 = ((v137 ? (v134 * v198) : 0.0) + v144);
  double v202 = (1.6000000000000001 * ((v181 * (v182 * (2.0 * v175))) / v180));
  double v203 = (v177 ? (-v202) : 0.0);
  double v204 = (v178 ? (v171 * v203) : 0.0);
  double v205 = (v178 ? (v173 * v203) : 0.0);
  double v206 = ((v178 ? (v175 * v203) : 0.0) - v185);
  double v207 = (v177 ? v183 : 0.0);
  double v208 = ((v178 ? (v171 * v207) : 0.0) + v185);
  double v209 = (v178 ? (v173 * v207) : 0.0);
  double v210 = (v178 ? (v175 * v207) : 0.0);
  double v211 = (x[18] - v170);
  double v212 = (x[19] - v172);
  double v213 = (x[20] - v174);
  double v214 = (((v211 * v211) + (v212 * v212)) + (v213 * v213));
  uint8_t v215 = (0.0 < v214);
  uint8_t v216 = ((v215 ? 1.0 : 0.0) != 0.0);
  double v217 = sqrt(v214);
  double v218 = (v215 ? v217 : 0.0);
  double v219 = (0.0054999999999999997 / v218);
  double v220 = (0.5 / v217);
  double v221 = (1.6000000000000001 * ((v219 * (v220 * (2.0 * v211))) / v218));
  double v222 = (v215 ? (-v221) : 0.0);
  double v223 = (1.6000000000000001 * (1.0 - v219));
  double v224 = (v177 ? v193 : 0.0);
  double v225 = (v178 ? (v171 * v224) : 0.0);
  double v226 = ((v178 ? (v173 * v224) : 0.0) + v185);
  double v227 = (v178 ? (v175 * v224) : 0.0);
  double v228 = (1.6000000000000001 * ((v219 * (v220 * (2.0 * v212))) / v218));
  double v229 = (v215 ? (-v228) : 0.0);
  double v230 = (v177 ? v202 : 0.0);
  double v231 = (v178 ? (v171 * v230) : 0.0);
  double v232 = (v178 ? (v173 * v230) : 0.0);
  double v233 = ((v178 ? (v175 * v230) : 0.0) + v185);
  double v234 = (1.6000000000000001 * ((v219 * (v220 * (2.0 * v213))) / v218));
  double v235 = (v215 ? (-v234) : 0.0);
  double v236 = (v215 ? v221 : 0.0);
  double v237 = (v215 ? v228 : 0.0);
  double v238 = (v215 ? v234 : 0.0);
  *(double2*)(fwd_ode) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 2) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 4) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 6) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 8) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 10) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 12) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 14) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 16) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 18) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 20) = (double2){0.0, (33.333333333333336 * (v19 - ((v22 ? (v1 * v27) : 0.0) + v28)))};
  *(double2*)(fwd_ode + 22) = (double2){(33.333333333333336 * (v29 - (v22 ? (v4 * v27) : 0.0))), (33.333333333333336 * (v30 - (v22 ? (v7 * v27) : 0.0)))};
  *(double2*)(fwd_ode + 24) = (double2){(-(33.333333333333336 * v19)), (-(33.333333333333336 * v29))};
  *(double2*)(fwd_ode + 26) = (double2){(-(33.333333333333336 * v30)), 0.0};
  *(double2*)(fwd_ode + 28) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 30) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 32) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 34) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 36) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 38) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 40) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 42) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 44) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 46) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 48) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 50) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 52) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 54) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 56) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 58) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 60) = (double2){(33.333333333333336 * (v33 - (v22 ? (v1 * v34) : 0.0))), (33.333333333333336 * (v35 - ((v22 ? (v4 * v34) : 0.0) + v28)))};
  *(double2*)(fwd_ode + 62) = (double2){(33.333333333333336 * (v36 - (v22 ? (v7 * v34) : 0.0))), (-(33.333333333333336 * v33))};
  *(double2*)(fwd_ode + 64) = (double2){(-(33.333333333333336 * v35)), (-(33.333333333333336 * v36))};
  *(double2*)(fwd_ode + 66) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 68) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 70) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 72) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 74) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 76) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 78) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 80) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 82) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 84) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 86) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 88) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 90) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 92) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 94) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 96) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 98) = (double2){0.0, (33.333333333333336 * (v39 - (v22 ? (v1 * v40) : 0.0)))};
  *(double2*)(fwd_ode + 100) = (double2){(33.333333333333336 * (v41 - (v22 ? (v4 * v40) : 0.0))), (33.333333333333336 * (v42 - ((v22 ? (v7 * v40) : 0.0) + v28)))};
  *(double2*)(fwd_ode + 102) = (double2){(-(33.333333333333336 * v39)), (-(33.333333333333336 * v41))};
  *(double2*)(fwd_ode + 104) = (double2){(-(33.333333333333336 * v42)), 0.0};
  *(double2*)(fwd_ode + 106) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 108) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 110) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 112) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 114) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 116) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 118) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 120) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 122) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 124) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 126) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 128) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 130) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 132) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 134) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 136) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 138) = (double2){(33.333333333333336 * v44), (33.333333333333336 * v45)};
  *(double2*)(fwd_ode + 140) = (double2){(33.333333333333336 * v46), (33.333333333333336 * (v63 - v44))};
  *(double2*)(fwd_ode + 142) = (double2){(33.333333333333336 * (v64 - v45)), (33.333333333333336 * (v65 - v46))};
  *(double2*)(fwd_ode + 144) = (double2){(-(33.333333333333336 * v63)), (-(33.333333333333336 * v64))};
  *(double2*)(fwd_ode + 146) = (double2){(-(33.333333333333336 * v65)), 0.0};
  *(double2*)(fwd_ode + 148) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 150) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 152) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 154) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 156) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 158) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 160) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 162) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 164) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 166) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 168) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 170) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 172) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 174) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 176) = (double2){0.0, (33.333333333333336 * v67)};
  *(double2*)(fwd_ode + 178) = (double2){(33.333333333333336 * v68), (33.333333333333336 * v69)};
  *(double2*)(fwd_ode + 180) = (double2){(33.333333333333336 * (v72 - v67)), (33.333333333333336 * (v73 - v68))};
  *(double2*)(fwd_ode + 182) = (double2){(33.333333333333336 * (v74 - v69)), (-(33.333333333333336 * v72))};
  *(double2*)(fwd_ode + 184) = (double2){(-(33.333333333333336 * v73)), (-(33.333333333333336 * v74))};
  *(double2*)(fwd_ode + 186) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 188) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 190) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 192) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 194) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 196) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 198) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 200) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 202) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 204) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 206) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 208) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 210) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 212) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 214) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 216) = (double2){(33.333333333333336 * v76), (33.333333333333336 * v77)};
  *(double2*)(fwd_ode + 218) = (double2){(33.333333333333336 * v78), (33.333333333333336 * (v81 - v76))};
  *(double2*)(fwd_ode + 220) = (double2){(33.333333333333336 * (v82 - v77)), (33.333333333333336 * (v83 - v78))};
  *(double2*)(fwd_ode + 222) = (double2){(-(33.333333333333336 * v81)), (-(33.333333333333336 * v82))};
  *(double2*)(fwd_ode + 224) = (double2){(-(33.333333333333336 * v83)), 0.0};
  *(double2*)(fwd_ode + 226) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 228) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 230) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 232) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 234) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 236) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 238) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 240) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 242) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 244) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 246) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 248) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 250) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 252) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 254) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 256) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 258) = (double2){(33.333333333333336 * v85), (33.333333333333336 * v86)};
  *(double2*)(fwd_ode + 260) = (double2){(33.333333333333336 * v87), (33.333333333333336 * (v104 - v85))};
  *(double2*)(fwd_ode + 262) = (double2){(33.333333333333336 * (v105 - v86)), (33.333333333333336 * (v106 - v87))};
  *(double2*)(fwd_ode + 264) = (double2){(-(33.333333333333336 * v104)), (-(33.333333333333336 * v105))};
  *(double2*)(fwd_ode + 266) = (double2){(-(33.333333333333336 * v106)), 0.0};
  *(double2*)(fwd_ode + 268) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 270) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 272) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 274) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 276) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 278) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 280) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 282) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 284) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 286) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 288) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 290) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 292) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 294) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 296) = (double2){0.0, (33.333333333333336 * v108)};
  *(double2*)(fwd_ode + 298) = (double2){(33.333333333333336 * v109), (33.333333333333336 * v110)};
  *(double2*)(fwd_ode + 300) = (double2){(33.333333333333336 * (v113 - v108)), (33.333333333333336 * (v114 - v109))};
  *(double2*)(fwd_ode + 302) = (double2){(33.333333333333336 * (v115 - v110)), (-(33.333333333333336 * v113))};
  *(double2*)(fwd_ode + 304) = (double2){(-(33.333333333333336 * v114)), (-(33.333333333333336 * v115))};
  *(double2*)(fwd_ode + 306) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 308) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 310) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 312) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 314) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 316) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 318) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 320) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 322) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 324) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 326) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 328) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 330) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 332) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 334) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 336) = (double2){(33.333333333333336 * v117), (33.333333333333336 * v118)};
  *(double2*)(fwd_ode + 338) = (double2){(33.333333333333336 * v119), (33.333333333333336 * (v122 - v117))};
  *(double2*)(fwd_ode + 340) = (double2){(33.333333333333336 * (v123 - v118)), (33.333333333333336 * (v124 - v119))};
  *(double2*)(fwd_ode + 342) = (double2){(-(33.333333333333336 * v122)), (-(33.333333333333336 * v123))};
  *(double2*)(fwd_ode + 344) = (double2){(-(33.333333333333336 * v124)), 0.0};
  *(double2*)(fwd_ode + 346) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 348) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 350) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 352) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 354) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 356) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 358) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 360) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 362) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 364) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 366) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 368) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 370) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 372) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 374) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 376) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 378) = (double2){(33.333333333333336 * v126), (33.333333333333336 * v127)};
  *(double2*)(fwd_ode + 380) = (double2){(33.333333333333336 * v128), (33.333333333333336 * (v145 - v126))};
  *(double2*)(fwd_ode + 382) = (double2){(33.333333333333336 * (v146 - v127)), (33.333333333333336 * (v147 - v128))};
  *(double2*)(fwd_ode + 384) = (double2){(-(33.333333333333336 * v145)), (-(33.333333333333336 * v146))};
  *(double2*)(fwd_ode + 386) = (double2){(-(33.333333333333336 * v147)), 0.0};
  *(double2*)(fwd_ode + 388) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 390) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 392) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 394) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 396) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 398) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 400) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 402) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 404) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 406) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 408) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 410) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 412) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 414) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 416) = (double2){0.0, (33.333333333333336 * v149)};
  *(double2*)(fwd_ode + 418) = (double2){(33.333333333333336 * v150), (33.333333333333336 * v151)};
  *(double2*)(fwd_ode + 420) = (double2){(33.333333333333336 * (v154 - v149)), (33.333333333333336 * (v155 - v150))};
  *(double2*)(fwd_ode + 422) = (double2){(33.333333333333336 * (v156 - v151)), (-(33.333333333333336 * v154))};
  *(double2*)(fwd_ode + 424) = (double2){(-(33.333333333333336 * v155)), (-(33.333333333333336 * v156))};
  *(double2*)(fwd_ode + 426) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 428) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 430) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 432) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 434) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 436) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 438) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 440) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 442) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 444) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 446) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 448) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 450) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 452) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 454) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 456) = (double2){(33.333333333333336 * v158), (33.333333333333336 * v159)};
  *(double2*)(fwd_ode + 458) = (double2){(33.333333333333336 * v160), (33.333333333333336 * (v163 - v158))};
  *(double2*)(fwd_ode + 460) = (double2){(33.333333333333336 * (v164 - v159)), (33.333333333333336 * (v165 - v160))};
  *(double2*)(fwd_ode + 462) = (double2){(-(33.333333333333336 * v163)), (-(33.333333333333336 * v164))};
  *(double2*)(fwd_ode + 464) = (double2){(-(33.333333333333336 * v165)), 0.0};
  *(double2*)(fwd_ode + 466) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 468) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 470) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 472) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 474) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 476) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 478) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 480) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 482) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 484) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 486) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 488) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 490) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 492) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 494) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 496) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 498) = (double2){(33.333333333333336 * v167), (33.333333333333336 * v168)};
  *(double2*)(fwd_ode + 500) = (double2){(33.333333333333336 * v169), (33.333333333333336 * (v186 - v167))};
  *(double2*)(fwd_ode + 502) = (double2){(33.333333333333336 * (v187 - v168)), (33.333333333333336 * (v188 - v169))};
  *(double2*)(fwd_ode + 504) = (double2){(-(33.333333333333336 * v186)), (-(33.333333333333336 * v187))};
  *(double2*)(fwd_ode + 506) = (double2){(-(33.333333333333336 * v188)), 0.0};
  *(double2*)(fwd_ode + 508) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 510) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 512) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 514) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 516) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 518) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 520) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 522) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 524) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 526) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 528) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 530) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 532) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 534) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 536) = (double2){0.0, (33.333333333333336 * v190)};
  *(double2*)(fwd_ode + 538) = (double2){(33.333333333333336 * v191), (33.333333333333336 * v192)};
  *(double2*)(fwd_ode + 540) = (double2){(33.333333333333336 * (v195 - v190)), (33.333333333333336 * (v196 - v191))};
  *(double2*)(fwd_ode + 542) = (double2){(33.333333333333336 * (v197 - v192)), (-(33.333333333333336 * v195))};
  *(double2*)(fwd_ode + 544) = (double2){(-(33.333333333333336 * v196)), (-(33.333333333333336 * v197))};
  *(double2*)(fwd_ode + 546) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 548) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 550) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 552) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 554) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 556) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 558) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 560) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 562) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 564) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 566) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 568) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 570) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 572) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 574) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 576) = (double2){(33.333333333333336 * v199), (33.333333333333336 * v200)};
  *(double2*)(fwd_ode + 578) = (double2){(33.333333333333336 * v201), (33.333333333333336 * (v204 - v199))};
  *(double2*)(fwd_ode + 580) = (double2){(33.333333333333336 * (v205 - v200)), (33.333333333333336 * (v206 - v201))};
  *(double2*)(fwd_ode + 582) = (double2){(-(33.333333333333336 * v204)), (-(33.333333333333336 * v205))};
  *(double2*)(fwd_ode + 584) = (double2){(-(33.333333333333336 * v206)), 0.0};
  *(double2*)(fwd_ode + 586) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 588) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 590) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 592) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 594) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 596) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 598) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 600) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 602) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 604) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 606) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 608) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 610) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 612) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 614) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 616) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 618) = (double2){(33.333333333333336 * v208), (33.333333333333336 * v209)};
  *(double2*)(fwd_ode + 620) = (double2){(33.333333333333336 * v210), (33.333333333333336 * (((v216 ? (v211 * v222) : 0.0) - v223) - v208))};
  *(double2*)(fwd_ode + 622) = (double2){(33.333333333333336 * ((v216 ? (v212 * v222) : 0.0) - v209)), (33.333333333333336 * ((v216 ? (v213 * v222) : 0.0) - v210))};
  *(double2*)(fwd_ode + 624) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 626) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 628) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 630) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 632) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 634) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 636) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 638) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 640) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 642) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 644) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 646) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 648) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 650) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 652) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 654) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 656) = (double2){0.0, (33.333333333333336 * v225)};
  *(double2*)(fwd_ode + 658) = (double2){(33.333333333333336 * v226), (33.333333333333336 * v227)};
  *(double2*)(fwd_ode + 660) = (double2){(33.333333333333336 * ((v216 ? (v211 * v229) : 0.0) - v225)), (33.333333333333336 * (((v216 ? (v212 * v229) : 0.0) - v223) - v226))};
  *(double2*)(fwd_ode + 662) = (double2){(33.333333333333336 * ((v216 ? (v213 * v229) : 0.0) - v227)), 0.0};
  *(double2*)(fwd_ode + 664) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 666) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 668) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 670) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 672) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 674) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 676) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 678) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 680) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 682) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 684) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 686) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 688) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 690) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 692) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 694) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 696) = (double2){(33.333333333333336 * v231), (33.333333333333336 * v232)};
  *(double2*)(fwd_ode + 698) = (double2){(33.333333333333336 * v233), (33.333333333333336 * ((v216 ? (v211 * v235) : 0.0) - v231))};
  *(double2*)(fwd_ode + 700) = (double2){(33.333333333333336 * ((v216 ? (v212 * v235) : 0.0) - v232)), (33.333333333333336 * (((v216 ? (v213 * v235) : 0.0) - v223) - v233))};
  *(double2*)(fwd_ode + 702) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 704) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 706) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 708) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 710) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 712) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 714) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 716) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 718) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 720) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 722) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 724) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 726) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 728) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 730) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 732) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 734) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 736) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 738) = (double2){(33.333333333333336 * ((v216 ? (v211 * v236) : 0.0) + v223)), (33.333333333333336 * (v216 ? (v212 * v236) : 0.0))};
  *(double2*)(fwd_ode + 740) = (double2){(33.333333333333336 * (v216 ? (v213 * v236) : 0.0)), 0.0};
  *(double2*)(fwd_ode + 742) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 744) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 746) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 748) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 750) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 752) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 754) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 756) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 758) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 760) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 762) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 764) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 766) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 768) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 770) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 772) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 774) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 776) = (double2){0.0, (33.333333333333336 * (v216 ? (v211 * v237) : 0.0))};
  *(double2*)(fwd_ode + 778) = (double2){(33.333333333333336 * ((v216 ? (v212 * v237) : 0.0) + v223)), (33.333333333333336 * (v216 ? (v213 * v237) : 0.0))};
  *(double2*)(fwd_ode + 780) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 782) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 784) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 786) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 788) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 790) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 792) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 794) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 796) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 798) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 800) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 802) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 804) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 806) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 808) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 810) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 812) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 814) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 816) = (double2){(33.333333333333336 * (v216 ? (v211 * v238) : 0.0)), (33.333333333333336 * (v216 ? (v212 * v238) : 0.0))};
  *(double2*)(fwd_ode + 818) = (double2){(33.333333333333336 * ((v216 ? (v213 * v238) : 0.0) + v223)), 1.0};
  *(double2*)(fwd_ode + 820) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 822) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 824) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 826) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 828) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 830) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 832) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 834) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 836) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 838) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 840) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 842) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 844) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 846) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 848) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 850) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 852) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 854) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 856) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 858) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 860) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 862) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 864) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 866) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 868) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 870) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 872) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 874) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 876) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 878) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 880) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 882) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 884) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 886) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 888) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 890) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 892) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 894) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 896) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 898) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 900) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 902) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 904) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 906) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 908) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 910) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 912) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 914) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 916) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 918) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 920) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 922) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 924) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 926) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 928) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 930) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 932) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 934) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 936) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 938) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 940) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 942) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 944) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 946) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 948) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 950) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 952) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 954) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 956) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 958) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 960) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 962) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 964) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 966) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 968) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 970) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 972) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 974) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 976) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 978) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 980) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 982) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 984) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 986) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 988) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 990) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 992) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 994) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 996) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 998) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1000) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1002) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1004) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1006) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1008) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1010) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1012) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1014) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1016) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1018) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1020) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1022) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1024) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1026) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1028) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1030) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1032) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1034) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1036) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1038) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1040) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1042) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1044) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1046) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1048) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1050) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1052) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1054) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1056) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1058) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1060) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1062) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1064) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1066) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1068) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1070) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1072) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1074) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1076) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1078) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1080) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1082) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1084) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1086) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1088) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1090) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1092) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1094) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1096) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1098) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1100) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1102) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1104) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1106) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1108) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1110) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1112) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1114) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1116) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1118) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1120) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1122) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1124) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1126) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1128) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1130) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1132) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1134) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1136) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1138) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1140) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1142) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1144) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1146) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1148) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1150) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1152) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1154) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1156) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1158) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1160) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1162) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1164) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1166) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1168) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1170) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1172) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1174) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1176) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1178) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1180) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1182) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1184) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1186) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1188) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1190) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1192) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1194) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1196) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1198) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1200) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1202) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1204) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1206) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1208) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1210) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1212) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1214) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1216) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1218) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1220) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1222) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1224) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1226) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1228) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1230) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1232) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1234) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1236) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1238) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1240) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1242) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1244) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1246) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1248) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1250) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1252) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1254) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1256) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1258) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1260) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1262) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1264) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1266) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1268) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1270) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1272) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1274) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1276) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1278) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1280) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1282) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1284) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1286) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1288) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1290) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1292) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1294) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1296) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1298) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1300) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1302) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1304) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1306) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1308) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1310) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1312) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1314) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1316) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1318) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1320) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1322) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1324) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1326) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1328) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1330) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1332) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1334) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1336) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1338) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1340) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1342) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1344) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1346) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1348) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1350) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1352) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1354) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1356) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1358) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1360) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1362) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1364) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1366) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1368) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1370) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1372) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1374) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1376) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1378) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1380) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1382) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1384) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1386) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1388) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1390) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1392) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1394) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1396) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1398) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1400) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1402) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1404) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1406) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1408) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1410) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1412) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1414) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1416) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1418) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1420) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1422) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1424) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1426) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1428) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1430) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1432) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1434) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1436) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1438) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1440) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1442) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1444) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1446) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1448) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1450) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1452) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1454) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1456) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1458) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1460) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1462) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1464) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1466) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1468) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1470) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1472) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1474) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1476) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1478) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1480) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1482) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1484) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1486) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1488) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1490) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1492) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1494) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1496) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1498) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1500) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1502) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1504) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1506) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1508) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1510) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1512) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1514) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1516) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1518) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1520) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1522) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1524) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1526) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1528) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1530) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1532) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1534) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1536) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1538) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1540) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1542) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1544) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1546) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1548) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1550) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1552) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1554) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1556) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1558) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1560) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1562) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1564) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1566) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1568) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1570) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1572) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1574) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1576) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1578) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1580) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1582) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1584) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1586) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1588) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1590) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1592) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1594) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1596) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1598) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1600) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1602) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1604) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1606) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1608) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1610) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1612) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1614) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1616) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1618) = (double2){0.0, 1.0};
  *(double2*)(fwd_ode + 1620) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1622) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1624) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1626) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1628) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1630) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1632) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1634) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1636) = (double2){0.0, 0.0};
}

static __attribute__((noinline)) void ode_fwd_f247c795c0_support_raw(const double* x, const double* fwd_x, double* fwd_ode) {
  double v0 = fwd_x[0];
  double v1 = x[3];
  double v2 = x[0];
  double v3 = (v1 - v2);
  double v4 = x[4];
  double v5 = x[1];
  double v6 = (v4 - v5);
  double v7 = x[5];
  double v8 = x[2];
  double v9 = (v7 - v8);
  double v10 = (((v3 * v3) + (v6 * v6)) + (v9 * v9));
  uint8_t v11 = (0.0 < v10);
  uint8_t v12 = ((v11 ? 1.0 : 0.0) != 0.0);
  double v13 = sqrt(v10);
  double v14 = (v11 ? v13 : 0.0);
  double v15 = (0.0054999999999999997 / v14);
  double v16 = (0.5 / v13);
  double v17 = (1.6000000000000001 * ((v15 * (v16 * (2.0 * v3))) / v14));
  double v18 = (v11 ? (-v17) : 0.0);
  double v19 = (1.6000000000000001 * (1.0 - v15));
  double v20 = ((v12 ? (v3 * v18) : 0.0) - v19);
  double v21 = (((v2 * v2) + (v5 * v5)) + (v8 * v8));
  uint8_t v22 = (0.0 < v21);
  uint8_t v23 = ((v22 ? 1.0 : 0.0) != 0.0);
  double v24 = sqrt(v21);
  double v25 = (v22 ? v24 : 0.0);
  double v26 = (0.0054999999999999997 / v25);
  double v27 = (0.5 / v24);
  double v28 = (v22 ? (1.6000000000000001 * ((v26 * (v27 * (2.0 * v2))) / v25)) : 0.0);
  double v29 = (1.6000000000000001 * (1.0 - v26));
  double v30 = ((v23 ? (v2 * v28) : 0.0) + v29);
  double v31 = (v12 ? (v6 * v18) : 0.0);
  double v32 = (v23 ? (v5 * v28) : 0.0);
  double v33 = (v12 ? (v9 * v18) : 0.0);
  double v34 = (v23 ? (v8 * v28) : 0.0);
  double v35 = fwd_x[40];
  double v36 = (1.6000000000000001 * ((v15 * (v16 * (2.0 * v6))) / v14));
  double v37 = (v11 ? (-v36) : 0.0);
  double v38 = (v12 ? (v3 * v37) : 0.0);
  double v39 = (v22 ? (1.6000000000000001 * ((v26 * (v27 * (2.0 * v5))) / v25)) : 0.0);
  double v40 = (v23 ? (v2 * v39) : 0.0);
  double v41 = ((v12 ? (v6 * v37) : 0.0) - v19);
  double v42 = ((v23 ? (v5 * v39) : 0.0) + v29);
  double v43 = (v12 ? (v9 * v37) : 0.0);
  double v44 = (v23 ? (v8 * v39) : 0.0);
  double v45 = fwd_x[80];
  double v46 = (1.6000000000000001 * ((v15 * (v16 * (2.0 * v9))) / v14));
  double v47 = (v11 ? (-v46) : 0.0);
  double v48 = (v12 ? (v3 * v47) : 0.0);
  double v49 = (v22 ? (1.6000000000000001 * ((v26 * (v27 * (2.0 * v8))) / v25)) : 0.0);
  double v50 = (v23 ? (v2 * v49) : 0.0);
  double v51 = (v12 ? (v6 * v47) : 0.0);
  double v52 = (v23 ? (v5 * v49) : 0.0);
  double v53 = ((v12 ? (v9 * v47) : 0.0) - v19);
  double v54 = ((v23 ? (v8 * v49) : 0.0) + v29);
  double v55 = fwd_x[120];
  double v56 = (v11 ? v17 : 0.0);
  double v57 = ((v12 ? (v3 * v56) : 0.0) + v19);
  double v58 = (v12 ? (v6 * v56) : 0.0);
  double v59 = (v12 ? (v9 * v56) : 0.0);
  double v60 = x[6];
  double v61 = (v60 - v1);
  double v62 = x[7];
  double v63 = (v62 - v4);
  double v64 = x[8];
  double v65 = (v64 - v7);
  double v66 = (((v61 * v61) + (v63 * v63)) + (v65 * v65));
  uint8_t v67 = (0.0 < v66);
  uint8_t v68 = ((v67 ? 1.0 : 0.0) != 0.0);
  double v69 = sqrt(v66);
  double v70 = (v67 ? v69 : 0.0);
  double v71 = (0.0054999999999999997 / v70);
  double v72 = (0.5 / v69);
  double v73 = (1.6000000000000001 * ((v71 * (v72 * (2.0 * v61))) / v70));
  double v74 = (v67 ? (-v73) : 0.0);
  double v75 = (1.6000000000000001 * (1.0 - v71));
  double v76 = ((v68 ? (v61 * v74) : 0.0) - v75);
  double v77 = (v68 ? (v63 * v74) : 0.0);
  double v78 = (v68 ? (v65 * v74) : 0.0);
  double v79 = fwd_x[160];
  double v80 = (v11 ? v36 : 0.0);
  double v81 = (v12 ? (v3 * v80) : 0.0);
  double v82 = ((v12 ? (v6 * v80) : 0.0) + v19);
  double v83 = (v12 ? (v9 * v80) : 0.0);
  double v84 = (1.6000000000000001 * ((v71 * (v72 * (2.0 * v63))) / v70));
  double v85 = (v67 ? (-v84) : 0.0);
  double v86 = (v68 ? (v61 * v85) : 0.0);
  double v87 = ((v68 ? (v63 * v85) : 0.0) - v75);
  double v88 = (v68 ? (v65 * v85) : 0.0);
  double v89 = fwd_x[200];
  double v90 = (v11 ? v46 : 0.0);
  double v91 = (v12 ? (v3 * v90) : 0.0);
  double v92 = (v12 ? (v6 * v90) : 0.0);
  double v93 = ((v12 ? (v9 * v90) : 0.0) + v19);
  double v94 = (1.6000000000000001 * ((v71 * (v72 * (2.0 * v65))) / v70));
  double v95 = (v67 ? (-v94) : 0.0);
  double v96 = (v68 ? (v61 * v95) : 0.0);
  double v97 = (v68 ? (v63 * v95) : 0.0);
  double v98 = ((v68 ? (v65 * v95) : 0.0) - v75);
  double v99 = fwd_x[240];
  double v100 = (v67 ? v73 : 0.0);
  double v101 = ((v68 ? (v61 * v100) : 0.0) + v75);
  double v102 = (v68 ? (v63 * v100) : 0.0);
  double v103 = (v68 ? (v65 * v100) : 0.0);
  double v104 = x[9];
  double v105 = (v104 - v60);
  double v106 = x[10];
  double v107 = (v106 - v62);
  double v108 = x[11];
  double v109 = (v108 - v64);
  double v110 = (((v105 * v105) + (v107 * v107)) + (v109 * v109));
  uint8_t v111 = (0.0 < v110);
  uint8_t v112 = ((v111 ? 1.0 : 0.0) != 0.0);
  double v113 = sqrt(v110);
  double v114 = (v111 ? v113 : 0.0);
  double v115 = (0.0054999999999999997 / v114);
  double v116 = (0.5 / v113);
  double v117 = (1.6000000000000001 * ((v115 * (v116 * (2.0 * v105))) / v114));
  double v118 = (v111 ? (-v117) : 0.0);
  double v119 = (1.6000000000000001 * (1.0 - v115));
  double v120 = ((v112 ? (v105 * v118) : 0.0) - v119);
  double v121 = (v112 ? (v107 * v118) : 0.0);
  double v122 = (v112 ? (v109 * v118) : 0.0);
  double v123 = fwd_x[280];
  double v124 = (v67 ? v84 : 0.0);
  double v125 = (v68 ? (v61 * v124) : 0.0);
  double v126 = ((v68 ? (v63 * v124) : 0.0) + v75);
  double v127 = (v68 ? (v65 * v124) : 0.0);
  double v128 = (1.6000000000000001 * ((v115 * (v116 * (2.0 * v107))) / v114));
  double v129 = (v111 ? (-v128) : 0.0);
  double v130 = (v112 ? (v105 * v129) : 0.0);
  double v131 = ((v112 ? (v107 * v129) : 0.0) - v119);
  double v132 = (v112 ? (v109 * v129) : 0.0);
  double v133 = fwd_x[320];
  double v134 = (v67 ? v94 : 0.0);
  double v135 = (v68 ? (v61 * v134) : 0.0);
  double v136 = (v68 ? (v63 * v134) : 0.0);
  double v137 = ((v68 ? (v65 * v134) : 0.0) + v75);
  double v138 = (1.6000000000000001 * ((v115 * (v116 * (2.0 * v109))) / v114));
  double v139 = (v111 ? (-v138) : 0.0);
  double v140 = (v112 ? (v105 * v139) : 0.0);
  double v141 = (v112 ? (v107 * v139) : 0.0);
  double v142 = ((v112 ? (v109 * v139) : 0.0) - v119);
  double v143 = fwd_x[360];
  double v144 = (v111 ? v117 : 0.0);
  double v145 = ((v112 ? (v105 * v144) : 0.0) + v119);
  double v146 = (v112 ? (v107 * v144) : 0.0);
  double v147 = (v112 ? (v109 * v144) : 0.0);
  double v148 = x[12];
  double v149 = (v148 - v104);
  double v150 = x[13];
  double v151 = (v150 - v106);
  double v152 = x[14];
  double v153 = (v152 - v108);
  double v154 = (((v149 * v149) + (v151 * v151)) + (v153 * v153));
  uint8_t v155 = (0.0 < v154);
  uint8_t v156 = ((v155 ? 1.0 : 0.0) != 0.0);
  double v157 = sqrt(v154);
  double v158 = (v155 ? v157 : 0.0);
  double v159 = (0.0054999999999999997 / v158);
  double v160 = (0.5 / v157);
  double v161 = (1.6000000000000001 * ((v159 * (v160 * (2.0 * v149))) / v158));
  double v162 = (v155 ? (-v161) : 0.0);
  double v163 = (1.6000000000000001 * (1.0 - v159));
  double v164 = ((v156 ? (v149 * v162) : 0.0) - v163);
  double v165 = (v156 ? (v151 * v162) : 0.0);
  double v166 = (v156 ? (v153 * v162) : 0.0);
  double v167 = fwd_x[400];
  double v168 = (v111 ? v128 : 0.0);
  double v169 = (v112 ? (v105 * v168) : 0.0);
  double v170 = ((v112 ? (v107 * v168) : 0.0) + v119);
  double v171 = (v112 ? (v109 * v168) : 0.0);
  double v172 = (1.6000000000000001 * ((v159 * (v160 * (2.0 * v151))) / v158));
  double v173 = (v155 ? (-v172) : 0.0);
  double v174 = (v156 ? (v149 * v173) : 0.0);
  double v175 = ((v156 ? (v151 * v173) : 0.0) - v163);
  double v176 = (v156 ? (v153 * v173) : 0.0);
  double v177 = fwd_x[440];
  double v178 = (v111 ? v138 : 0.0);
  double v179 = (v112 ? (v105 * v178) : 0.0);
  double v180 = (v112 ? (v107 * v178) : 0.0);
  double v181 = ((v112 ? (v109 * v178) : 0.0) + v119);
  double v182 = (1.6000000000000001 * ((v159 * (v160 * (2.0 * v153))) / v158));
  double v183 = (v155 ? (-v182) : 0.0);
  double v184 = (v156 ? (v149 * v183) : 0.0);
  double v185 = (v156 ? (v151 * v183) : 0.0);
  double v186 = ((v156 ? (v153 * v183) : 0.0) - v163);
  double v187 = fwd_x[480];
  double v188 = (v155 ? v161 : 0.0);
  double v189 = ((v156 ? (v149 * v188) : 0.0) + v163);
  double v190 = (v156 ? (v151 * v188) : 0.0);
  double v191 = (v156 ? (v153 * v188) : 0.0);
  double v192 = x[15];
  double v193 = (v192 - v148);
  double v194 = x[16];
  double v195 = (v194 - v150);
  double v196 = x[17];
  double v197 = (v196 - v152);
  double v198 = (((v193 * v193) + (v195 * v195)) + (v197 * v197));
  uint8_t v199 = (0.0 < v198);
  uint8_t v200 = ((v199 ? 1.0 : 0.0) != 0.0);
  double v201 = sqrt(v198);
  double v202 = (v199 ? v201 : 0.0);
  double v203 = (0.0054999999999999997 / v202);
  double v204 = (0.5 / v201);
  double v205 = (1.6000000000000001 * ((v203 * (v204 * (2.0 * v193))) / v202));
  double v206 = (v199 ? (-v205) : 0.0);
  double v207 = (1.6000000000000001 * (1.0 - v203));
  double v208 = ((v200 ? (v193 * v206) : 0.0) - v207);
  double v209 = (v200 ? (v195 * v206) : 0.0);
  double v210 = (v200 ? (v197 * v206) : 0.0);
  double v211 = fwd_x[520];
  double v212 = (v155 ? v172 : 0.0);
  double v213 = (v156 ? (v149 * v212) : 0.0);
  double v214 = ((v156 ? (v151 * v212) : 0.0) + v163);
  double v215 = (v156 ? (v153 * v212) : 0.0);
  double v216 = (1.6000000000000001 * ((v203 * (v204 * (2.0 * v195))) / v202));
  double v217 = (v199 ? (-v216) : 0.0);
  double v218 = (v200 ? (v193 * v217) : 0.0);
  double v219 = ((v200 ? (v195 * v217) : 0.0) - v207);
  double v220 = (v200 ? (v197 * v217) : 0.0);
  double v221 = fwd_x[560];
  double v222 = (v155 ? v182 : 0.0);
  double v223 = (v156 ? (v149 * v222) : 0.0);
  double v224 = (v156 ? (v151 * v222) : 0.0);
  double v225 = ((v156 ? (v153 * v222) : 0.0) + v163);
  double v226 = (1.6000000000000001 * ((v203 * (v204 * (2.0 * v197))) / v202));
  double v227 = (v199 ? (-v226) : 0.0);
  double v228 = (v200 ? (v193 * v227) : 0.0);
  double v229 = (v200 ? (v195 * v227) : 0.0);
  double v230 = ((v200 ? (v197 * v227) : 0.0) - v207);
  double v231 = fwd_x[600];
  double v232 = (v199 ? v205 : 0.0);
  double v233 = ((v200 ? (v193 * v232) : 0.0) + v207);
  double v234 = (v200 ? (v195 * v232) : 0.0);
  double v235 = (v200 ? (v197 * v232) : 0.0);
  double v236 = (x[18] - v192);
  double v237 = (x[19] - v194);
  double v238 = (x[20] - v196);
  double v239 = (((v236 * v236) + (v237 * v237)) + (v238 * v238));
  uint8_t v240 = (0.0 < v239);
  uint8_t v241 = ((v240 ? 1.0 : 0.0) != 0.0);
  double v242 = sqrt(v239);
  double v243 = (v240 ? v242 : 0.0);
  double v244 = (0.0054999999999999997 / v243);
  double v245 = (0.5 / v242);
  double v246 = (1.6000000000000001 * ((v244 * (v245 * (2.0 * v236))) / v243));
  double v247 = (v240 ? (-v246) : 0.0);
  double v248 = (1.6000000000000001 * (1.0 - v244));
  double v249 = ((v241 ? (v236 * v247) : 0.0) - v248);
  double v250 = (v241 ? (v237 * v247) : 0.0);
  double v251 = (v241 ? (v238 * v247) : 0.0);
  double v252 = fwd_x[640];
  double v253 = (v199 ? v216 : 0.0);
  double v254 = (v200 ? (v193 * v253) : 0.0);
  double v255 = ((v200 ? (v195 * v253) : 0.0) + v207);
  double v256 = (v200 ? (v197 * v253) : 0.0);
  double v257 = (1.6000000000000001 * ((v244 * (v245 * (2.0 * v237))) / v243));
  double v258 = (v240 ? (-v257) : 0.0);
  double v259 = (v241 ? (v236 * v258) : 0.0);
  double v260 = ((v241 ? (v237 * v258) : 0.0) - v248);
  double v261 = (v241 ? (v238 * v258) : 0.0);
  double v262 = fwd_x[680];
  double v263 = (v199 ? v226 : 0.0);
  double v264 = (v200 ? (v193 * v263) : 0.0);
  double v265 = (v200 ? (v195 * v263) : 0.0);
  double v266 = ((v200 ? (v197 * v263) : 0.0) + v207);
  double v267 = (1.6000000000000001 * ((v244 * (v245 * (2.0 * v238))) / v243));
  double v268 = (v240 ? (-v267) : 0.0);
  double v269 = (v241 ? (v236 * v268) : 0.0);
  double v270 = (v241 ? (v237 * v268) : 0.0);
  double v271 = ((v241 ? (v238 * v268) : 0.0) - v248);
  double v272 = fwd_x[720];
  double v273 = (v240 ? v246 : 0.0);
  double v274 = ((v241 ? (v236 * v273) : 0.0) + v248);
  double v275 = (v241 ? (v237 * v273) : 0.0);
  double v276 = (v241 ? (v238 * v273) : 0.0);
  double v277 = fwd_x[760];
  double v278 = (v240 ? v257 : 0.0);
  double v279 = (v241 ? (v236 * v278) : 0.0);
  double v280 = ((v241 ? (v237 * v278) : 0.0) + v248);
  double v281 = (v241 ? (v238 * v278) : 0.0);
  double v282 = fwd_x[800];
  double v283 = (v240 ? v267 : 0.0);
  double v284 = (v241 ? (v236 * v283) : 0.0);
  double v285 = (v241 ? (v237 * v283) : 0.0);
  double v286 = ((v241 ? (v238 * v283) : 0.0) + v248);
  double v287 = fwd_x[819];
  double v288 = fwd_x[859];
  double v289 = fwd_x[899];
  double v290 = fwd_x[939];
  double v291 = fwd_x[979];
  double v292 = fwd_x[1019];
  double v293 = fwd_x[1059];
  double v294 = fwd_x[1099];
  double v295 = fwd_x[1139];
  double v296 = fwd_x[1179];
  double v297 = fwd_x[1219];
  double v298 = fwd_x[1259];
  double v299 = fwd_x[1299];
  double v300 = fwd_x[1339];
  double v301 = fwd_x[1379];
  double v302 = fwd_x[1419];
  double v303 = fwd_x[1459];
  double v304 = fwd_x[1499];
  double v305 = fwd_x[1539];
  double v306 = fwd_x[1579];
  double v307 = fwd_x[1619];
  *(double2*)(fwd_ode) = (double2){fwd_x[21], fwd_x[22]};
  *(double2*)(fwd_ode + 2) = (double2){fwd_x[23], fwd_x[24]};
  *(double2*)(fwd_ode + 4) = (double2){fwd_x[25], fwd_x[26]};
  *(double2*)(fwd_ode + 6) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 8) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 10) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 12) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 14) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 16) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 18) = (double2){0.0, 0.0};
  fwd_ode[20] = 0.0;
  double v665 = (v0 * v20);
  fwd_ode[21] = (33.333333333333336 * (v665 - (v0 * v30)));
  double v666 = (v0 * v31);
  fwd_ode[22] = (33.333333333333336 * (v666 - (v0 * v32)));
  double v667 = (v0 * v33);
  *(double2*)(fwd_ode + 23) = (double2){(33.333333333333336 * (v667 - (v0 * v34))), (-(33.333333333333336 * v665))};
  *(double2*)(fwd_ode + 25) = (double2){(-(33.333333333333336 * v666)), (-(33.333333333333336 * v667))};
  *(double2*)(fwd_ode + 27) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 29) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 31) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 33) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 35) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 37) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 39) = (double2){fwd_x[60], fwd_x[61]};
  *(double2*)(fwd_ode + 41) = (double2){fwd_x[62], fwd_x[63]};
  *(double2*)(fwd_ode + 43) = (double2){fwd_x[64], fwd_x[65]};
  *(double2*)(fwd_ode + 45) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 47) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 49) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 51) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 53) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 55) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 57) = (double2){0.0, 0.0};
  fwd_ode[59] = 0.0;
  double v668 = (v35 * v38);
  fwd_ode[60] = (33.333333333333336 * (v668 - (v35 * v40)));
  double v669 = (v35 * v41);
  fwd_ode[61] = (33.333333333333336 * (v669 - (v35 * v42)));
  double v670 = (v35 * v43);
  *(double2*)(fwd_ode + 62) = (double2){(33.333333333333336 * (v670 - (v35 * v44))), (-(33.333333333333336 * v668))};
  *(double2*)(fwd_ode + 64) = (double2){(-(33.333333333333336 * v669)), (-(33.333333333333336 * v670))};
  *(double2*)(fwd_ode + 66) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 68) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 70) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 72) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 74) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 76) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 78) = (double2){fwd_x[99], fwd_x[100]};
  *(double2*)(fwd_ode + 80) = (double2){fwd_x[101], fwd_x[102]};
  *(double2*)(fwd_ode + 82) = (double2){fwd_x[103], fwd_x[104]};
  *(double2*)(fwd_ode + 84) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 86) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 88) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 90) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 92) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 94) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 96) = (double2){0.0, 0.0};
  fwd_ode[98] = 0.0;
  double v671 = (v45 * v48);
  fwd_ode[99] = (33.333333333333336 * (v671 - (v45 * v50)));
  double v672 = (v45 * v51);
  fwd_ode[100] = (33.333333333333336 * (v672 - (v45 * v52)));
  double v673 = (v45 * v53);
  *(double2*)(fwd_ode + 101) = (double2){(33.333333333333336 * (v673 - (v45 * v54))), (-(33.333333333333336 * v671))};
  *(double2*)(fwd_ode + 103) = (double2){(-(33.333333333333336 * v672)), (-(33.333333333333336 * v673))};
  *(double2*)(fwd_ode + 105) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 107) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 109) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 111) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 113) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 115) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 117) = (double2){fwd_x[138], fwd_x[139]};
  *(double2*)(fwd_ode + 119) = (double2){fwd_x[140], fwd_x[141]};
  *(double2*)(fwd_ode + 121) = (double2){fwd_x[142], fwd_x[143]};
  *(double2*)(fwd_ode + 123) = (double2){fwd_x[144], fwd_x[145]};
  *(double2*)(fwd_ode + 125) = (double2){fwd_x[146], 0.0};
  *(double2*)(fwd_ode + 127) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 129) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 131) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 133) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 135) = (double2){0.0, 0.0};
  fwd_ode[137] = 0.0;
  double v674 = (v55 * v57);
  fwd_ode[138] = (33.333333333333336 * v674);
  double v675 = (v55 * v58);
  fwd_ode[139] = (33.333333333333336 * v675);
  double v676 = (v55 * v59);
  fwd_ode[140] = (33.333333333333336 * v676);
  double v677 = (v55 * v76);
  fwd_ode[141] = (33.333333333333336 * (v677 - v674));
  double v678 = (v55 * v77);
  fwd_ode[142] = (33.333333333333336 * (v678 - v675));
  double v679 = (v55 * v78);
  *(double2*)(fwd_ode + 143) = (double2){(33.333333333333336 * (v679 - v676)), (-(33.333333333333336 * v677))};
  *(double2*)(fwd_ode + 145) = (double2){(-(33.333333333333336 * v678)), (-(33.333333333333336 * v679))};
  *(double2*)(fwd_ode + 147) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 149) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 151) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 153) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 155) = (double2){0.0, fwd_x[177]};
  *(double2*)(fwd_ode + 157) = (double2){fwd_x[178], fwd_x[179]};
  *(double2*)(fwd_ode + 159) = (double2){fwd_x[180], fwd_x[181]};
  *(double2*)(fwd_ode + 161) = (double2){fwd_x[182], fwd_x[183]};
  *(double2*)(fwd_ode + 163) = (double2){fwd_x[184], fwd_x[185]};
  *(double2*)(fwd_ode + 165) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 167) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 169) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 171) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 173) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 175) = (double2){0.0, 0.0};
  double v680 = (v79 * v81);
  fwd_ode[177] = (33.333333333333336 * v680);
  double v681 = (v79 * v82);
  fwd_ode[178] = (33.333333333333336 * v681);
  double v682 = (v79 * v83);
  fwd_ode[179] = (33.333333333333336 * v682);
  double v683 = (v79 * v86);
  fwd_ode[180] = (33.333333333333336 * (v683 - v680));
  double v684 = (v79 * v87);
  fwd_ode[181] = (33.333333333333336 * (v684 - v681));
  double v685 = (v79 * v88);
  *(double2*)(fwd_ode + 182) = (double2){(33.333333333333336 * (v685 - v682)), (-(33.333333333333336 * v683))};
  *(double2*)(fwd_ode + 184) = (double2){(-(33.333333333333336 * v684)), (-(33.333333333333336 * v685))};
  *(double2*)(fwd_ode + 186) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 188) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 190) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 192) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 194) = (double2){0.0, fwd_x[216]};
  *(double2*)(fwd_ode + 196) = (double2){fwd_x[217], fwd_x[218]};
  *(double2*)(fwd_ode + 198) = (double2){fwd_x[219], fwd_x[220]};
  *(double2*)(fwd_ode + 200) = (double2){fwd_x[221], fwd_x[222]};
  *(double2*)(fwd_ode + 202) = (double2){fwd_x[223], fwd_x[224]};
  *(double2*)(fwd_ode + 204) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 206) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 208) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 210) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 212) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 214) = (double2){0.0, 0.0};
  double v686 = (v89 * v91);
  fwd_ode[216] = (33.333333333333336 * v686);
  double v687 = (v89 * v92);
  fwd_ode[217] = (33.333333333333336 * v687);
  double v688 = (v89 * v93);
  fwd_ode[218] = (33.333333333333336 * v688);
  double v689 = (v89 * v96);
  fwd_ode[219] = (33.333333333333336 * (v689 - v686));
  double v690 = (v89 * v97);
  fwd_ode[220] = (33.333333333333336 * (v690 - v687));
  double v691 = (v89 * v98);
  *(double2*)(fwd_ode + 221) = (double2){(33.333333333333336 * (v691 - v688)), (-(33.333333333333336 * v689))};
  *(double2*)(fwd_ode + 223) = (double2){(-(33.333333333333336 * v690)), (-(33.333333333333336 * v691))};
  *(double2*)(fwd_ode + 225) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 227) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 229) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 231) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 233) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 235) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 237) = (double2){fwd_x[258], fwd_x[259]};
  *(double2*)(fwd_ode + 239) = (double2){fwd_x[260], fwd_x[261]};
  *(double2*)(fwd_ode + 241) = (double2){fwd_x[262], fwd_x[263]};
  *(double2*)(fwd_ode + 243) = (double2){fwd_x[264], fwd_x[265]};
  *(double2*)(fwd_ode + 245) = (double2){fwd_x[266], 0.0};
  *(double2*)(fwd_ode + 247) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 249) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 251) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 253) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 255) = (double2){0.0, 0.0};
  fwd_ode[257] = 0.0;
  double v692 = (v99 * v101);
  fwd_ode[258] = (33.333333333333336 * v692);
  double v693 = (v99 * v102);
  fwd_ode[259] = (33.333333333333336 * v693);
  double v694 = (v99 * v103);
  fwd_ode[260] = (33.333333333333336 * v694);
  double v695 = (v99 * v120);
  fwd_ode[261] = (33.333333333333336 * (v695 - v692));
  double v696 = (v99 * v121);
  fwd_ode[262] = (33.333333333333336 * (v696 - v693));
  double v697 = (v99 * v122);
  *(double2*)(fwd_ode + 263) = (double2){(33.333333333333336 * (v697 - v694)), (-(33.333333333333336 * v695))};
  *(double2*)(fwd_ode + 265) = (double2){(-(33.333333333333336 * v696)), (-(33.333333333333336 * v697))};
  *(double2*)(fwd_ode + 267) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 269) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 271) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 273) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 275) = (double2){0.0, fwd_x[297]};
  *(double2*)(fwd_ode + 277) = (double2){fwd_x[298], fwd_x[299]};
  *(double2*)(fwd_ode + 279) = (double2){fwd_x[300], fwd_x[301]};
  *(double2*)(fwd_ode + 281) = (double2){fwd_x[302], fwd_x[303]};
  *(double2*)(fwd_ode + 283) = (double2){fwd_x[304], fwd_x[305]};
  *(double2*)(fwd_ode + 285) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 287) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 289) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 291) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 293) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 295) = (double2){0.0, 0.0};
  double v698 = (v123 * v125);
  fwd_ode[297] = (33.333333333333336 * v698);
  double v699 = (v123 * v126);
  fwd_ode[298] = (33.333333333333336 * v699);
  double v700 = (v123 * v127);
  fwd_ode[299] = (33.333333333333336 * v700);
  double v701 = (v123 * v130);
  fwd_ode[300] = (33.333333333333336 * (v701 - v698));
  double v702 = (v123 * v131);
  fwd_ode[301] = (33.333333333333336 * (v702 - v699));
  double v703 = (v123 * v132);
  *(double2*)(fwd_ode + 302) = (double2){(33.333333333333336 * (v703 - v700)), (-(33.333333333333336 * v701))};
  *(double2*)(fwd_ode + 304) = (double2){(-(33.333333333333336 * v702)), (-(33.333333333333336 * v703))};
  *(double2*)(fwd_ode + 306) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 308) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 310) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 312) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 314) = (double2){0.0, fwd_x[336]};
  *(double2*)(fwd_ode + 316) = (double2){fwd_x[337], fwd_x[338]};
  *(double2*)(fwd_ode + 318) = (double2){fwd_x[339], fwd_x[340]};
  *(double2*)(fwd_ode + 320) = (double2){fwd_x[341], fwd_x[342]};
  *(double2*)(fwd_ode + 322) = (double2){fwd_x[343], fwd_x[344]};
  *(double2*)(fwd_ode + 324) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 326) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 328) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 330) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 332) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 334) = (double2){0.0, 0.0};
  double v704 = (v133 * v135);
  fwd_ode[336] = (33.333333333333336 * v704);
  double v705 = (v133 * v136);
  fwd_ode[337] = (33.333333333333336 * v705);
  double v706 = (v133 * v137);
  fwd_ode[338] = (33.333333333333336 * v706);
  double v707 = (v133 * v140);
  fwd_ode[339] = (33.333333333333336 * (v707 - v704));
  double v708 = (v133 * v141);
  fwd_ode[340] = (33.333333333333336 * (v708 - v705));
  double v709 = (v133 * v142);
  *(double2*)(fwd_ode + 341) = (double2){(33.333333333333336 * (v709 - v706)), (-(33.333333333333336 * v707))};
  *(double2*)(fwd_ode + 343) = (double2){(-(33.333333333333336 * v708)), (-(33.333333333333336 * v709))};
  *(double2*)(fwd_ode + 345) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 347) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 349) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 351) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 353) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 355) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 357) = (double2){fwd_x[378], fwd_x[379]};
  *(double2*)(fwd_ode + 359) = (double2){fwd_x[380], fwd_x[381]};
  *(double2*)(fwd_ode + 361) = (double2){fwd_x[382], fwd_x[383]};
  *(double2*)(fwd_ode + 363) = (double2){fwd_x[384], fwd_x[385]};
  *(double2*)(fwd_ode + 365) = (double2){fwd_x[386], 0.0};
  *(double2*)(fwd_ode + 367) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 369) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 371) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 373) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 375) = (double2){0.0, 0.0};
  fwd_ode[377] = 0.0;
  double v710 = (v143 * v145);
  fwd_ode[378] = (33.333333333333336 * v710);
  double v711 = (v143 * v146);
  fwd_ode[379] = (33.333333333333336 * v711);
  double v712 = (v143 * v147);
  fwd_ode[380] = (33.333333333333336 * v712);
  double v713 = (v143 * v164);
  fwd_ode[381] = (33.333333333333336 * (v713 - v710));
  double v714 = (v143 * v165);
  fwd_ode[382] = (33.333333333333336 * (v714 - v711));
  double v715 = (v143 * v166);
  *(double2*)(fwd_ode + 383) = (double2){(33.333333333333336 * (v715 - v712)), (-(33.333333333333336 * v713))};
  *(double2*)(fwd_ode + 385) = (double2){(-(33.333333333333336 * v714)), (-(33.333333333333336 * v715))};
  *(double2*)(fwd_ode + 387) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 389) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 391) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 393) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 395) = (double2){0.0, fwd_x[417]};
  *(double2*)(fwd_ode + 397) = (double2){fwd_x[418], fwd_x[419]};
  *(double2*)(fwd_ode + 399) = (double2){fwd_x[420], fwd_x[421]};
  *(double2*)(fwd_ode + 401) = (double2){fwd_x[422], fwd_x[423]};
  *(double2*)(fwd_ode + 403) = (double2){fwd_x[424], fwd_x[425]};
  *(double2*)(fwd_ode + 405) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 407) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 409) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 411) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 413) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 415) = (double2){0.0, 0.0};
  double v716 = (v167 * v169);
  fwd_ode[417] = (33.333333333333336 * v716);
  double v717 = (v167 * v170);
  fwd_ode[418] = (33.333333333333336 * v717);
  double v718 = (v167 * v171);
  fwd_ode[419] = (33.333333333333336 * v718);
  double v719 = (v167 * v174);
  fwd_ode[420] = (33.333333333333336 * (v719 - v716));
  double v720 = (v167 * v175);
  fwd_ode[421] = (33.333333333333336 * (v720 - v717));
  double v721 = (v167 * v176);
  *(double2*)(fwd_ode + 422) = (double2){(33.333333333333336 * (v721 - v718)), (-(33.333333333333336 * v719))};
  *(double2*)(fwd_ode + 424) = (double2){(-(33.333333333333336 * v720)), (-(33.333333333333336 * v721))};
  *(double2*)(fwd_ode + 426) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 428) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 430) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 432) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 434) = (double2){0.0, fwd_x[456]};
  *(double2*)(fwd_ode + 436) = (double2){fwd_x[457], fwd_x[458]};
  *(double2*)(fwd_ode + 438) = (double2){fwd_x[459], fwd_x[460]};
  *(double2*)(fwd_ode + 440) = (double2){fwd_x[461], fwd_x[462]};
  *(double2*)(fwd_ode + 442) = (double2){fwd_x[463], fwd_x[464]};
  *(double2*)(fwd_ode + 444) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 446) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 448) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 450) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 452) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 454) = (double2){0.0, 0.0};
  double v722 = (v177 * v179);
  fwd_ode[456] = (33.333333333333336 * v722);
  double v723 = (v177 * v180);
  fwd_ode[457] = (33.333333333333336 * v723);
  double v724 = (v177 * v181);
  fwd_ode[458] = (33.333333333333336 * v724);
  double v725 = (v177 * v184);
  fwd_ode[459] = (33.333333333333336 * (v725 - v722));
  double v726 = (v177 * v185);
  fwd_ode[460] = (33.333333333333336 * (v726 - v723));
  double v727 = (v177 * v186);
  *(double2*)(fwd_ode + 461) = (double2){(33.333333333333336 * (v727 - v724)), (-(33.333333333333336 * v725))};
  *(double2*)(fwd_ode + 463) = (double2){(-(33.333333333333336 * v726)), (-(33.333333333333336 * v727))};
  *(double2*)(fwd_ode + 465) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 467) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 469) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 471) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 473) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 475) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 477) = (double2){fwd_x[498], fwd_x[499]};
  *(double2*)(fwd_ode + 479) = (double2){fwd_x[500], fwd_x[501]};
  *(double2*)(fwd_ode + 481) = (double2){fwd_x[502], fwd_x[503]};
  *(double2*)(fwd_ode + 483) = (double2){fwd_x[504], fwd_x[505]};
  *(double2*)(fwd_ode + 485) = (double2){fwd_x[506], 0.0};
  *(double2*)(fwd_ode + 487) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 489) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 491) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 493) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 495) = (double2){0.0, 0.0};
  fwd_ode[497] = 0.0;
  double v728 = (v187 * v189);
  fwd_ode[498] = (33.333333333333336 * v728);
  double v729 = (v187 * v190);
  fwd_ode[499] = (33.333333333333336 * v729);
  double v730 = (v187 * v191);
  fwd_ode[500] = (33.333333333333336 * v730);
  double v731 = (v187 * v208);
  fwd_ode[501] = (33.333333333333336 * (v731 - v728));
  double v732 = (v187 * v209);
  fwd_ode[502] = (33.333333333333336 * (v732 - v729));
  double v733 = (v187 * v210);
  *(double2*)(fwd_ode + 503) = (double2){(33.333333333333336 * (v733 - v730)), (-(33.333333333333336 * v731))};
  *(double2*)(fwd_ode + 505) = (double2){(-(33.333333333333336 * v732)), (-(33.333333333333336 * v733))};
  *(double2*)(fwd_ode + 507) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 509) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 511) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 513) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 515) = (double2){0.0, fwd_x[537]};
  *(double2*)(fwd_ode + 517) = (double2){fwd_x[538], fwd_x[539]};
  *(double2*)(fwd_ode + 519) = (double2){fwd_x[540], fwd_x[541]};
  *(double2*)(fwd_ode + 521) = (double2){fwd_x[542], fwd_x[543]};
  *(double2*)(fwd_ode + 523) = (double2){fwd_x[544], fwd_x[545]};
  *(double2*)(fwd_ode + 525) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 527) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 529) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 531) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 533) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 535) = (double2){0.0, 0.0};
  double v734 = (v211 * v213);
  fwd_ode[537] = (33.333333333333336 * v734);
  double v735 = (v211 * v214);
  fwd_ode[538] = (33.333333333333336 * v735);
  double v736 = (v211 * v215);
  fwd_ode[539] = (33.333333333333336 * v736);
  double v737 = (v211 * v218);
  fwd_ode[540] = (33.333333333333336 * (v737 - v734));
  double v738 = (v211 * v219);
  fwd_ode[541] = (33.333333333333336 * (v738 - v735));
  double v739 = (v211 * v220);
  *(double2*)(fwd_ode + 542) = (double2){(33.333333333333336 * (v739 - v736)), (-(33.333333333333336 * v737))};
  *(double2*)(fwd_ode + 544) = (double2){(-(33.333333333333336 * v738)), (-(33.333333333333336 * v739))};
  *(double2*)(fwd_ode + 546) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 548) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 550) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 552) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 554) = (double2){0.0, fwd_x[576]};
  *(double2*)(fwd_ode + 556) = (double2){fwd_x[577], fwd_x[578]};
  *(double2*)(fwd_ode + 558) = (double2){fwd_x[579], fwd_x[580]};
  *(double2*)(fwd_ode + 560) = (double2){fwd_x[581], fwd_x[582]};
  *(double2*)(fwd_ode + 562) = (double2){fwd_x[583], fwd_x[584]};
  *(double2*)(fwd_ode + 564) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 566) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 568) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 570) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 572) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 574) = (double2){0.0, 0.0};
  double v740 = (v221 * v223);
  fwd_ode[576] = (33.333333333333336 * v740);
  double v741 = (v221 * v224);
  fwd_ode[577] = (33.333333333333336 * v741);
  double v742 = (v221 * v225);
  fwd_ode[578] = (33.333333333333336 * v742);
  double v743 = (v221 * v228);
  fwd_ode[579] = (33.333333333333336 * (v743 - v740));
  double v744 = (v221 * v229);
  fwd_ode[580] = (33.333333333333336 * (v744 - v741));
  double v745 = (v221 * v230);
  *(double2*)(fwd_ode + 581) = (double2){(33.333333333333336 * (v745 - v742)), (-(33.333333333333336 * v743))};
  *(double2*)(fwd_ode + 583) = (double2){(-(33.333333333333336 * v744)), (-(33.333333333333336 * v745))};
  *(double2*)(fwd_ode + 585) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 587) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 589) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 591) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 593) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 595) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 597) = (double2){fwd_x[618], fwd_x[619]};
  *(double2*)(fwd_ode + 599) = (double2){fwd_x[620], fwd_x[621]};
  *(double2*)(fwd_ode + 601) = (double2){fwd_x[622], fwd_x[623]};
  *(double2*)(fwd_ode + 603) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 605) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 607) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 609) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 611) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 613) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 615) = (double2){0.0, 0.0};
  fwd_ode[617] = 0.0;
  double v746 = (v231 * v233);
  fwd_ode[618] = (33.333333333333336 * v746);
  double v747 = (v231 * v234);
  fwd_ode[619] = (33.333333333333336 * v747);
  double v748 = (v231 * v235);
  *(double2*)(fwd_ode + 620) = (double2){(33.333333333333336 * v748), (33.333333333333336 * ((v231 * v249) - v746))};
  *(double2*)(fwd_ode + 622) = (double2){(33.333333333333336 * ((v231 * v250) - v747)), (33.333333333333336 * ((v231 * v251) - v748))};
  *(double2*)(fwd_ode + 624) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 626) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 628) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 630) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 632) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 634) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 636) = (double2){fwd_x[657], fwd_x[658]};
  *(double2*)(fwd_ode + 638) = (double2){fwd_x[659], fwd_x[660]};
  *(double2*)(fwd_ode + 640) = (double2){fwd_x[661], fwd_x[662]};
  *(double2*)(fwd_ode + 642) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 644) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 646) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 648) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 650) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 652) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 654) = (double2){0.0, 0.0};
  fwd_ode[656] = 0.0;
  double v749 = (v252 * v254);
  fwd_ode[657] = (33.333333333333336 * v749);
  double v750 = (v252 * v255);
  fwd_ode[658] = (33.333333333333336 * v750);
  double v751 = (v252 * v256);
  *(double2*)(fwd_ode + 659) = (double2){(33.333333333333336 * v751), (33.333333333333336 * ((v252 * v259) - v749))};
  *(double2*)(fwd_ode + 661) = (double2){(33.333333333333336 * ((v252 * v260) - v750)), (33.333333333333336 * ((v252 * v261) - v751))};
  *(double2*)(fwd_ode + 663) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 665) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 667) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 669) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 671) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 673) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 675) = (double2){fwd_x[696], fwd_x[697]};
  *(double2*)(fwd_ode + 677) = (double2){fwd_x[698], fwd_x[699]};
  *(double2*)(fwd_ode + 679) = (double2){fwd_x[700], fwd_x[701]};
  *(double2*)(fwd_ode + 681) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 683) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 685) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 687) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 689) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 691) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 693) = (double2){0.0, 0.0};
  fwd_ode[695] = 0.0;
  double v752 = (v262 * v264);
  fwd_ode[696] = (33.333333333333336 * v752);
  double v753 = (v262 * v265);
  fwd_ode[697] = (33.333333333333336 * v753);
  double v754 = (v262 * v266);
  *(double2*)(fwd_ode + 698) = (double2){(33.333333333333336 * v754), (33.333333333333336 * ((v262 * v269) - v752))};
  *(double2*)(fwd_ode + 700) = (double2){(33.333333333333336 * ((v262 * v270) - v753)), (33.333333333333336 * ((v262 * v271) - v754))};
  *(double2*)(fwd_ode + 702) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 704) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 706) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 708) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 710) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 712) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 714) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 716) = (double2){0.0, fwd_x[738]};
  *(double2*)(fwd_ode + 718) = (double2){fwd_x[739], fwd_x[740]};
  *(double2*)(fwd_ode + 720) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 722) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 724) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 726) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 728) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 730) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 732) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 734) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 736) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 738) = (double2){(33.333333333333336 * (v272 * v274)), (33.333333333333336 * (v272 * v275))};
  *(double2*)(fwd_ode + 740) = (double2){(33.333333333333336 * (v272 * v276)), 0.0};
  *(double2*)(fwd_ode + 742) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 744) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 746) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 748) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 750) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 752) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 754) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 756) = (double2){fwd_x[777], fwd_x[778]};
  *(double2*)(fwd_ode + 758) = (double2){fwd_x[779], 0.0};
  *(double2*)(fwd_ode + 760) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 762) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 764) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 766) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 768) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 770) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 772) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 774) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 776) = (double2){0.0, (33.333333333333336 * (v277 * v279))};
  *(double2*)(fwd_ode + 778) = (double2){(33.333333333333336 * (v277 * v280)), (33.333333333333336 * (v277 * v281))};
  *(double2*)(fwd_ode + 780) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 782) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 784) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 786) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 788) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 790) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 792) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 794) = (double2){0.0, fwd_x[816]};
  *(double2*)(fwd_ode + 796) = (double2){fwd_x[817], fwd_x[818]};
  *(double2*)(fwd_ode + 798) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 800) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 802) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 804) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 806) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 808) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 810) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 812) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 814) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 816) = (double2){(33.333333333333336 * (v282 * v284)), (33.333333333333336 * (v282 * v285))};
  *(double2*)(fwd_ode + 818) = (double2){(33.333333333333336 * (v282 * v286)), fwd_x[840]};
  *(double2*)(fwd_ode + 820) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 822) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 824) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 826) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 828) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 830) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 832) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 834) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 836) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 838) = (double2){0.0, 0.0};
  double v755 = (v287 * v20);
  fwd_ode[840] = (33.333333333333336 * (v755 - (v287 * v30)));
  double v756 = (v287 * v31);
  fwd_ode[841] = (33.333333333333336 * (v756 - (v287 * v32)));
  double v757 = (v287 * v33);
  *(double2*)(fwd_ode + 842) = (double2){(33.333333333333336 * (v757 - (v287 * v34))), (-(33.333333333333336 * v755))};
  *(double2*)(fwd_ode + 844) = (double2){(-(33.333333333333336 * v756)), (-(33.333333333333336 * v757))};
  *(double2*)(fwd_ode + 846) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 848) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 850) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 852) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 854) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 856) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 858) = (double2){0.0, fwd_x[880]};
  *(double2*)(fwd_ode + 860) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 862) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 864) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 866) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 868) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 870) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 872) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 874) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 876) = (double2){0.0, 0.0};
  fwd_ode[878] = 0.0;
  double v758 = (v288 * v38);
  fwd_ode[879] = (33.333333333333336 * (v758 - (v288 * v40)));
  double v759 = (v288 * v41);
  fwd_ode[880] = (33.333333333333336 * (v759 - (v288 * v42)));
  double v760 = (v288 * v43);
  *(double2*)(fwd_ode + 881) = (double2){(33.333333333333336 * (v760 - (v288 * v44))), (-(33.333333333333336 * v758))};
  *(double2*)(fwd_ode + 883) = (double2){(-(33.333333333333336 * v759)), (-(33.333333333333336 * v760))};
  *(double2*)(fwd_ode + 885) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 887) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 889) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 891) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 893) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 895) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 897) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 899) = (double2){fwd_x[920], 0.0};
  *(double2*)(fwd_ode + 901) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 903) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 905) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 907) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 909) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 911) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 913) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 915) = (double2){0.0, 0.0};
  fwd_ode[917] = 0.0;
  double v761 = (v289 * v48);
  fwd_ode[918] = (33.333333333333336 * (v761 - (v289 * v50)));
  double v762 = (v289 * v51);
  fwd_ode[919] = (33.333333333333336 * (v762 - (v289 * v52)));
  double v763 = (v289 * v53);
  *(double2*)(fwd_ode + 920) = (double2){(33.333333333333336 * (v763 - (v289 * v54))), (-(33.333333333333336 * v761))};
  *(double2*)(fwd_ode + 922) = (double2){(-(33.333333333333336 * v762)), (-(33.333333333333336 * v763))};
  *(double2*)(fwd_ode + 924) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 926) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 928) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 930) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 932) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 934) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 936) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 938) = (double2){0.0, fwd_x[960]};
  *(double2*)(fwd_ode + 940) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 942) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 944) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 946) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 948) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 950) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 952) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 954) = (double2){0.0, 0.0};
  fwd_ode[956] = 0.0;
  double v764 = (v290 * v57);
  fwd_ode[957] = (33.333333333333336 * v764);
  double v765 = (v290 * v58);
  fwd_ode[958] = (33.333333333333336 * v765);
  double v766 = (v290 * v59);
  fwd_ode[959] = (33.333333333333336 * v766);
  double v767 = (v290 * v76);
  fwd_ode[960] = (33.333333333333336 * (v767 - v764));
  double v768 = (v290 * v77);
  fwd_ode[961] = (33.333333333333336 * (v768 - v765));
  double v769 = (v290 * v78);
  *(double2*)(fwd_ode + 962) = (double2){(33.333333333333336 * (v769 - v766)), (-(33.333333333333336 * v767))};
  *(double2*)(fwd_ode + 964) = (double2){(-(33.333333333333336 * v768)), (-(33.333333333333336 * v769))};
  *(double2*)(fwd_ode + 966) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 968) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 970) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 972) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 974) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 976) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 978) = (double2){0.0, fwd_x[1000]};
  *(double2*)(fwd_ode + 980) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 982) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 984) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 986) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 988) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 990) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 992) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 994) = (double2){0.0, 0.0};
  double v770 = (v291 * v81);
  fwd_ode[996] = (33.333333333333336 * v770);
  double v771 = (v291 * v82);
  fwd_ode[997] = (33.333333333333336 * v771);
  double v772 = (v291 * v83);
  fwd_ode[998] = (33.333333333333336 * v772);
  double v773 = (v291 * v86);
  fwd_ode[999] = (33.333333333333336 * (v773 - v770));
  double v774 = (v291 * v87);
  fwd_ode[1000] = (33.333333333333336 * (v774 - v771));
  double v775 = (v291 * v88);
  *(double2*)(fwd_ode + 1001) = (double2){(33.333333333333336 * (v775 - v772)), (-(33.333333333333336 * v773))};
  *(double2*)(fwd_ode + 1003) = (double2){(-(33.333333333333336 * v774)), (-(33.333333333333336 * v775))};
  *(double2*)(fwd_ode + 1005) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1007) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1009) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1011) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1013) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1015) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1017) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1019) = (double2){fwd_x[1040], 0.0};
  *(double2*)(fwd_ode + 1021) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1023) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1025) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1027) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1029) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1031) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1033) = (double2){0.0, 0.0};
  double v776 = (v292 * v91);
  fwd_ode[1035] = (33.333333333333336 * v776);
  double v777 = (v292 * v92);
  fwd_ode[1036] = (33.333333333333336 * v777);
  double v778 = (v292 * v93);
  fwd_ode[1037] = (33.333333333333336 * v778);
  double v779 = (v292 * v96);
  fwd_ode[1038] = (33.333333333333336 * (v779 - v776));
  double v780 = (v292 * v97);
  fwd_ode[1039] = (33.333333333333336 * (v780 - v777));
  double v781 = (v292 * v98);
  *(double2*)(fwd_ode + 1040) = (double2){(33.333333333333336 * (v781 - v778)), (-(33.333333333333336 * v779))};
  *(double2*)(fwd_ode + 1042) = (double2){(-(33.333333333333336 * v780)), (-(33.333333333333336 * v781))};
  *(double2*)(fwd_ode + 1044) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1046) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1048) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1050) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1052) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1054) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1056) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1058) = (double2){0.0, fwd_x[1080]};
  *(double2*)(fwd_ode + 1060) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1062) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1064) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1066) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1068) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1070) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1072) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1074) = (double2){0.0, 0.0};
  fwd_ode[1076] = 0.0;
  double v782 = (v293 * v101);
  fwd_ode[1077] = (33.333333333333336 * v782);
  double v783 = (v293 * v102);
  fwd_ode[1078] = (33.333333333333336 * v783);
  double v784 = (v293 * v103);
  fwd_ode[1079] = (33.333333333333336 * v784);
  double v785 = (v293 * v120);
  fwd_ode[1080] = (33.333333333333336 * (v785 - v782));
  double v786 = (v293 * v121);
  fwd_ode[1081] = (33.333333333333336 * (v786 - v783));
  double v787 = (v293 * v122);
  *(double2*)(fwd_ode + 1082) = (double2){(33.333333333333336 * (v787 - v784)), (-(33.333333333333336 * v785))};
  *(double2*)(fwd_ode + 1084) = (double2){(-(33.333333333333336 * v786)), (-(33.333333333333336 * v787))};
  *(double2*)(fwd_ode + 1086) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1088) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1090) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1092) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1094) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1096) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1098) = (double2){0.0, fwd_x[1120]};
  *(double2*)(fwd_ode + 1100) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1102) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1104) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1106) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1108) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1110) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1112) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1114) = (double2){0.0, 0.0};
  double v788 = (v294 * v125);
  fwd_ode[1116] = (33.333333333333336 * v788);
  double v789 = (v294 * v126);
  fwd_ode[1117] = (33.333333333333336 * v789);
  double v790 = (v294 * v127);
  fwd_ode[1118] = (33.333333333333336 * v790);
  double v791 = (v294 * v130);
  fwd_ode[1119] = (33.333333333333336 * (v791 - v788));
  double v792 = (v294 * v131);
  fwd_ode[1120] = (33.333333333333336 * (v792 - v789));
  double v793 = (v294 * v132);
  *(double2*)(fwd_ode + 1121) = (double2){(33.333333333333336 * (v793 - v790)), (-(33.333333333333336 * v791))};
  *(double2*)(fwd_ode + 1123) = (double2){(-(33.333333333333336 * v792)), (-(33.333333333333336 * v793))};
  *(double2*)(fwd_ode + 1125) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1127) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1129) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1131) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1133) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1135) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1137) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1139) = (double2){fwd_x[1160], 0.0};
  *(double2*)(fwd_ode + 1141) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1143) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1145) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1147) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1149) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1151) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1153) = (double2){0.0, 0.0};
  double v794 = (v295 * v135);
  fwd_ode[1155] = (33.333333333333336 * v794);
  double v795 = (v295 * v136);
  fwd_ode[1156] = (33.333333333333336 * v795);
  double v796 = (v295 * v137);
  fwd_ode[1157] = (33.333333333333336 * v796);
  double v797 = (v295 * v140);
  fwd_ode[1158] = (33.333333333333336 * (v797 - v794));
  double v798 = (v295 * v141);
  fwd_ode[1159] = (33.333333333333336 * (v798 - v795));
  double v799 = (v295 * v142);
  *(double2*)(fwd_ode + 1160) = (double2){(33.333333333333336 * (v799 - v796)), (-(33.333333333333336 * v797))};
  *(double2*)(fwd_ode + 1162) = (double2){(-(33.333333333333336 * v798)), (-(33.333333333333336 * v799))};
  *(double2*)(fwd_ode + 1164) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1166) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1168) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1170) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1172) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1174) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1176) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1178) = (double2){0.0, fwd_x[1200]};
  *(double2*)(fwd_ode + 1180) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1182) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1184) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1186) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1188) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1190) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1192) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1194) = (double2){0.0, 0.0};
  fwd_ode[1196] = 0.0;
  double v800 = (v296 * v145);
  fwd_ode[1197] = (33.333333333333336 * v800);
  double v801 = (v296 * v146);
  fwd_ode[1198] = (33.333333333333336 * v801);
  double v802 = (v296 * v147);
  fwd_ode[1199] = (33.333333333333336 * v802);
  double v803 = (v296 * v164);
  fwd_ode[1200] = (33.333333333333336 * (v803 - v800));
  double v804 = (v296 * v165);
  fwd_ode[1201] = (33.333333333333336 * (v804 - v801));
  double v805 = (v296 * v166);
  *(double2*)(fwd_ode + 1202) = (double2){(33.333333333333336 * (v805 - v802)), (-(33.333333333333336 * v803))};
  *(double2*)(fwd_ode + 1204) = (double2){(-(33.333333333333336 * v804)), (-(33.333333333333336 * v805))};
  *(double2*)(fwd_ode + 1206) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1208) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1210) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1212) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1214) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1216) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1218) = (double2){0.0, fwd_x[1240]};
  *(double2*)(fwd_ode + 1220) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1222) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1224) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1226) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1228) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1230) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1232) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1234) = (double2){0.0, 0.0};
  double v806 = (v297 * v169);
  fwd_ode[1236] = (33.333333333333336 * v806);
  double v807 = (v297 * v170);
  fwd_ode[1237] = (33.333333333333336 * v807);
  double v808 = (v297 * v171);
  fwd_ode[1238] = (33.333333333333336 * v808);
  double v809 = (v297 * v174);
  fwd_ode[1239] = (33.333333333333336 * (v809 - v806));
  double v810 = (v297 * v175);
  fwd_ode[1240] = (33.333333333333336 * (v810 - v807));
  double v811 = (v297 * v176);
  *(double2*)(fwd_ode + 1241) = (double2){(33.333333333333336 * (v811 - v808)), (-(33.333333333333336 * v809))};
  *(double2*)(fwd_ode + 1243) = (double2){(-(33.333333333333336 * v810)), (-(33.333333333333336 * v811))};
  *(double2*)(fwd_ode + 1245) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1247) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1249) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1251) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1253) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1255) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1257) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1259) = (double2){fwd_x[1280], 0.0};
  *(double2*)(fwd_ode + 1261) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1263) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1265) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1267) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1269) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1271) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1273) = (double2){0.0, 0.0};
  double v812 = (v298 * v179);
  fwd_ode[1275] = (33.333333333333336 * v812);
  double v813 = (v298 * v180);
  fwd_ode[1276] = (33.333333333333336 * v813);
  double v814 = (v298 * v181);
  fwd_ode[1277] = (33.333333333333336 * v814);
  double v815 = (v298 * v184);
  fwd_ode[1278] = (33.333333333333336 * (v815 - v812));
  double v816 = (v298 * v185);
  fwd_ode[1279] = (33.333333333333336 * (v816 - v813));
  double v817 = (v298 * v186);
  *(double2*)(fwd_ode + 1280) = (double2){(33.333333333333336 * (v817 - v814)), (-(33.333333333333336 * v815))};
  *(double2*)(fwd_ode + 1282) = (double2){(-(33.333333333333336 * v816)), (-(33.333333333333336 * v817))};
  *(double2*)(fwd_ode + 1284) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1286) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1288) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1290) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1292) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1294) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1296) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1298) = (double2){0.0, fwd_x[1320]};
  *(double2*)(fwd_ode + 1300) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1302) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1304) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1306) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1308) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1310) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1312) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1314) = (double2){0.0, 0.0};
  fwd_ode[1316] = 0.0;
  double v818 = (v299 * v189);
  fwd_ode[1317] = (33.333333333333336 * v818);
  double v819 = (v299 * v190);
  fwd_ode[1318] = (33.333333333333336 * v819);
  double v820 = (v299 * v191);
  fwd_ode[1319] = (33.333333333333336 * v820);
  double v821 = (v299 * v208);
  fwd_ode[1320] = (33.333333333333336 * (v821 - v818));
  double v822 = (v299 * v209);
  fwd_ode[1321] = (33.333333333333336 * (v822 - v819));
  double v823 = (v299 * v210);
  *(double2*)(fwd_ode + 1322) = (double2){(33.333333333333336 * (v823 - v820)), (-(33.333333333333336 * v821))};
  *(double2*)(fwd_ode + 1324) = (double2){(-(33.333333333333336 * v822)), (-(33.333333333333336 * v823))};
  *(double2*)(fwd_ode + 1326) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1328) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1330) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1332) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1334) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1336) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1338) = (double2){0.0, fwd_x[1360]};
  *(double2*)(fwd_ode + 1340) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1342) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1344) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1346) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1348) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1350) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1352) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1354) = (double2){0.0, 0.0};
  double v824 = (v300 * v213);
  fwd_ode[1356] = (33.333333333333336 * v824);
  double v825 = (v300 * v214);
  fwd_ode[1357] = (33.333333333333336 * v825);
  double v826 = (v300 * v215);
  fwd_ode[1358] = (33.333333333333336 * v826);
  double v827 = (v300 * v218);
  fwd_ode[1359] = (33.333333333333336 * (v827 - v824));
  double v828 = (v300 * v219);
  fwd_ode[1360] = (33.333333333333336 * (v828 - v825));
  double v829 = (v300 * v220);
  *(double2*)(fwd_ode + 1361) = (double2){(33.333333333333336 * (v829 - v826)), (-(33.333333333333336 * v827))};
  *(double2*)(fwd_ode + 1363) = (double2){(-(33.333333333333336 * v828)), (-(33.333333333333336 * v829))};
  *(double2*)(fwd_ode + 1365) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1367) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1369) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1371) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1373) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1375) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1377) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1379) = (double2){fwd_x[1400], 0.0};
  *(double2*)(fwd_ode + 1381) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1383) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1385) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1387) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1389) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1391) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1393) = (double2){0.0, 0.0};
  double v830 = (v301 * v223);
  fwd_ode[1395] = (33.333333333333336 * v830);
  double v831 = (v301 * v224);
  fwd_ode[1396] = (33.333333333333336 * v831);
  double v832 = (v301 * v225);
  fwd_ode[1397] = (33.333333333333336 * v832);
  double v833 = (v301 * v228);
  fwd_ode[1398] = (33.333333333333336 * (v833 - v830));
  double v834 = (v301 * v229);
  fwd_ode[1399] = (33.333333333333336 * (v834 - v831));
  double v835 = (v301 * v230);
  *(double2*)(fwd_ode + 1400) = (double2){(33.333333333333336 * (v835 - v832)), (-(33.333333333333336 * v833))};
  *(double2*)(fwd_ode + 1402) = (double2){(-(33.333333333333336 * v834)), (-(33.333333333333336 * v835))};
  *(double2*)(fwd_ode + 1404) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1406) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1408) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1410) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1412) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1414) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1416) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1418) = (double2){0.0, fwd_x[1440]};
  *(double2*)(fwd_ode + 1420) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1422) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1424) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1426) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1428) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1430) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1432) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1434) = (double2){0.0, 0.0};
  fwd_ode[1436] = 0.0;
  double v836 = (v302 * v233);
  fwd_ode[1437] = (33.333333333333336 * v836);
  double v837 = (v302 * v234);
  fwd_ode[1438] = (33.333333333333336 * v837);
  double v838 = (v302 * v235);
  *(double2*)(fwd_ode + 1439) = (double2){(33.333333333333336 * v838), (33.333333333333336 * ((v302 * v249) - v836))};
  *(double2*)(fwd_ode + 1441) = (double2){(33.333333333333336 * ((v302 * v250) - v837)), (33.333333333333336 * ((v302 * v251) - v838))};
  *(double2*)(fwd_ode + 1443) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1445) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1447) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1449) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1451) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1453) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1455) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1457) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1459) = (double2){fwd_x[1480], 0.0};
  *(double2*)(fwd_ode + 1461) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1463) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1465) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1467) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1469) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1471) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1473) = (double2){0.0, 0.0};
  fwd_ode[1475] = 0.0;
  double v839 = (v303 * v254);
  fwd_ode[1476] = (33.333333333333336 * v839);
  double v840 = (v303 * v255);
  fwd_ode[1477] = (33.333333333333336 * v840);
  double v841 = (v303 * v256);
  *(double2*)(fwd_ode + 1478) = (double2){(33.333333333333336 * v841), (33.333333333333336 * ((v303 * v259) - v839))};
  *(double2*)(fwd_ode + 1480) = (double2){(33.333333333333336 * ((v303 * v260) - v840)), (33.333333333333336 * ((v303 * v261) - v841))};
  *(double2*)(fwd_ode + 1482) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1484) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1486) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1488) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1490) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1492) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1494) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1496) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1498) = (double2){0.0, fwd_x[1520]};
  *(double2*)(fwd_ode + 1500) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1502) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1504) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1506) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1508) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1510) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1512) = (double2){0.0, 0.0};
  fwd_ode[1514] = 0.0;
  double v842 = (v304 * v264);
  fwd_ode[1515] = (33.333333333333336 * v842);
  double v843 = (v304 * v265);
  fwd_ode[1516] = (33.333333333333336 * v843);
  double v844 = (v304 * v266);
  *(double2*)(fwd_ode + 1517) = (double2){(33.333333333333336 * v844), (33.333333333333336 * ((v304 * v269) - v842))};
  *(double2*)(fwd_ode + 1519) = (double2){(33.333333333333336 * ((v304 * v270) - v843)), (33.333333333333336 * ((v304 * v271) - v844))};
  *(double2*)(fwd_ode + 1521) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1523) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1525) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1527) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1529) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1531) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1533) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1535) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1537) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1539) = (double2){1.0, 0.0};
  *(double2*)(fwd_ode + 1541) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1543) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1545) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1547) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1549) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1551) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1553) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1555) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1557) = (double2){(33.333333333333336 * (v305 * v274)), (33.333333333333336 * (v305 * v275))};
  *(double2*)(fwd_ode + 1559) = (double2){(33.333333333333336 * (v305 * v276)), 0.0};
  *(double2*)(fwd_ode + 1561) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1563) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1565) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1567) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1569) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1571) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1573) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1575) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1577) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1579) = (double2){1.0, 0.0};
  *(double2*)(fwd_ode + 1581) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1583) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1585) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1587) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1589) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1591) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1593) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1595) = (double2){0.0, (33.333333333333336 * (v306 * v279))};
  *(double2*)(fwd_ode + 1597) = (double2){(33.333333333333336 * (v306 * v280)), (33.333333333333336 * (v306 * v281))};
  *(double2*)(fwd_ode + 1599) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1601) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1603) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1605) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1607) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1609) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1611) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1613) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1615) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1617) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1619) = (double2){1.0, 0.0};
  *(double2*)(fwd_ode + 1621) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1623) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1625) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1627) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1629) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1631) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1633) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1635) = (double2){(33.333333333333336 * (v307 * v284)), (33.333333333333336 * (v307 * v285))};
  fwd_ode[1637] = (33.333333333333336 * (v307 * v286));
}

static __attribute__((noinline)) void ode_fwd_f247c795c0_support_2_raw(const double* x, const double* fwd_x, double* fwd_ode) {
  double v0 = fwd_x[0];
  double v1 = x[3];
  double v2 = x[0];
  double v3 = (v1 - v2);
  double v4 = x[4];
  double v5 = x[1];
  double v6 = (v4 - v5);
  double v7 = x[5];
  double v8 = x[2];
  double v9 = (v7 - v8);
  double v10 = (((v3 * v3) + (v6 * v6)) + (v9 * v9));
  uint8_t v11 = (0.0 < v10);
  uint8_t v12 = ((v11 ? 1.0 : 0.0) != 0.0);
  double v13 = sqrt(v10);
  double v14 = (v11 ? v13 : 0.0);
  double v15 = (0.0054999999999999997 / v14);
  double v16 = (0.5 / v13);
  double v17 = (1.6000000000000001 * ((v15 * (v16 * (2.0 * v3))) / v14));
  double v18 = (v11 ? (-v17) : 0.0);
  double v19 = (1.6000000000000001 * (1.0 - v15));
  double v20 = ((v12 ? (v3 * v18) : 0.0) - v19);
  double v21 = fwd_x[1];
  double v22 = (1.6000000000000001 * ((v15 * (v16 * (2.0 * v6))) / v14));
  double v23 = (v11 ? (-v22) : 0.0);
  double v24 = (v12 ? (v3 * v23) : 0.0);
  double v25 = fwd_x[2];
  double v26 = (1.6000000000000001 * ((v15 * (v16 * (2.0 * v9))) / v14));
  double v27 = (v11 ? (-v26) : 0.0);
  double v28 = (v12 ? (v3 * v27) : 0.0);
  double v29 = fwd_x[3];
  double v30 = (v11 ? v17 : 0.0);
  double v31 = ((v12 ? (v3 * v30) : 0.0) + v19);
  double v32 = fwd_x[4];
  double v33 = (v11 ? v22 : 0.0);
  double v34 = (v12 ? (v3 * v33) : 0.0);
  double v35 = fwd_x[5];
  double v36 = (v11 ? v26 : 0.0);
  double v37 = (v12 ? (v3 * v36) : 0.0);
  double v38 = ((((((v0 * v20) + (v21 * v24)) + (v25 * v28)) + (v29 * v31)) + (v32 * v34)) + (v35 * v37));
  double v39 = (((v2 * v2) + (v5 * v5)) + (v8 * v8));
  uint8_t v40 = (0.0 < v39);
  uint8_t v41 = ((v40 ? 1.0 : 0.0) != 0.0);
  double v42 = sqrt(v39);
  double v43 = (v40 ? v42 : 0.0);
  double v44 = (0.0054999999999999997 / v43);
  double v45 = (0.5 / v42);
  double v46 = (v40 ? (1.6000000000000001 * ((v44 * (v45 * (2.0 * v2))) / v43)) : 0.0);
  double v47 = (1.6000000000000001 * (1.0 - v44));
  double v48 = ((v41 ? (v2 * v46) : 0.0) + v47);
  double v49 = (v40 ? (1.6000000000000001 * ((v44 * (v45 * (2.0 * v5))) / v43)) : 0.0);
  double v50 = (v41 ? (v2 * v49) : 0.0);
  double v51 = (v40 ? (1.6000000000000001 * ((v44 * (v45 * (2.0 * v8))) / v43)) : 0.0);
  double v52 = (v41 ? (v2 * v51) : 0.0);
  double v53 = (v12 ? (v6 * v18) : 0.0);
  double v54 = ((v12 ? (v6 * v23) : 0.0) - v19);
  double v55 = (v12 ? (v6 * v27) : 0.0);
  double v56 = (v12 ? (v6 * v30) : 0.0);
  double v57 = ((v12 ? (v6 * v33) : 0.0) + v19);
  double v58 = (v12 ? (v6 * v36) : 0.0);
  double v59 = ((((((v0 * v53) + (v21 * v54)) + (v25 * v55)) + (v29 * v56)) + (v32 * v57)) + (v35 * v58));
  double v60 = (v41 ? (v5 * v46) : 0.0);
  double v61 = ((v41 ? (v5 * v49) : 0.0) + v47);
  double v62 = (v41 ? (v5 * v51) : 0.0);
  double v63 = (v12 ? (v9 * v18) : 0.0);
  double v64 = (v12 ? (v9 * v23) : 0.0);
  double v65 = ((v12 ? (v9 * v27) : 0.0) - v19);
  double v66 = (v12 ? (v9 * v30) : 0.0);
  double v67 = (v12 ? (v9 * v33) : 0.0);
  double v68 = ((v12 ? (v9 * v36) : 0.0) + v19);
  double v69 = ((((((v0 * v63) + (v21 * v64)) + (v25 * v65)) + (v29 * v66)) + (v32 * v67)) + (v35 * v68));
  double v70 = (v41 ? (v8 * v46) : 0.0);
  double v71 = (v41 ? (v8 * v49) : 0.0);
  double v72 = ((v41 ? (v8 * v51) : 0.0) + v47);
  double v73 = x[6];
  double v74 = (v73 - v1);
  double v75 = x[7];
  double v76 = (v75 - v4);
  double v77 = x[8];
  double v78 = (v77 - v7);
  double v79 = (((v74 * v74) + (v76 * v76)) + (v78 * v78));
  uint8_t v80 = (0.0 < v79);
  uint8_t v81 = ((v80 ? 1.0 : 0.0) != 0.0);
  double v82 = sqrt(v79);
  double v83 = (v80 ? v82 : 0.0);
  double v84 = (0.0054999999999999997 / v83);
  double v85 = (0.5 / v82);
  double v86 = (1.6000000000000001 * ((v84 * (v85 * (2.0 * v74))) / v83));
  double v87 = (v80 ? (-v86) : 0.0);
  double v88 = (1.6000000000000001 * (1.0 - v84));
  double v89 = ((v81 ? (v74 * v87) : 0.0) - v88);
  double v90 = (1.6000000000000001 * ((v84 * (v85 * (2.0 * v76))) / v83));
  double v91 = (v80 ? (-v90) : 0.0);
  double v92 = (v81 ? (v74 * v91) : 0.0);
  double v93 = (1.6000000000000001 * ((v84 * (v85 * (2.0 * v78))) / v83));
  double v94 = (v80 ? (-v93) : 0.0);
  double v95 = (v81 ? (v74 * v94) : 0.0);
  double v96 = (((v29 * v89) + (v32 * v92)) + (v35 * v95));
  double v97 = (v81 ? (v76 * v87) : 0.0);
  double v98 = ((v81 ? (v76 * v91) : 0.0) - v88);
  double v99 = (v81 ? (v76 * v94) : 0.0);
  double v100 = (((v29 * v97) + (v32 * v98)) + (v35 * v99));
  double v101 = (v81 ? (v78 * v87) : 0.0);
  double v102 = (v81 ? (v78 * v91) : 0.0);
  double v103 = ((v81 ? (v78 * v94) : 0.0) - v88);
  double v104 = (((v29 * v101) + (v32 * v102)) + (v35 * v103));
  double v105 = fwd_x[39];
  double v106 = fwd_x[40];
  double v107 = fwd_x[41];
  double v108 = fwd_x[42];
  double v109 = fwd_x[43];
  double v110 = fwd_x[44];
  double v111 = ((((((v105 * v20) + (v106 * v24)) + (v107 * v28)) + (v108 * v31)) + (v109 * v34)) + (v110 * v37));
  double v112 = ((((((v105 * v53) + (v106 * v54)) + (v107 * v55)) + (v108 * v56)) + (v109 * v57)) + (v110 * v58));
  double v113 = ((((((v105 * v63) + (v106 * v64)) + (v107 * v65)) + (v108 * v66)) + (v109 * v67)) + (v110 * v68));
  double v114 = (((v108 * v89) + (v109 * v92)) + (v110 * v95));
  double v115 = (((v108 * v97) + (v109 * v98)) + (v110 * v99));
  double v116 = (((v108 * v101) + (v109 * v102)) + (v110 * v103));
  double v117 = fwd_x[78];
  double v118 = fwd_x[79];
  double v119 = fwd_x[80];
  double v120 = fwd_x[81];
  double v121 = fwd_x[82];
  double v122 = fwd_x[83];
  double v123 = ((((((v117 * v20) + (v118 * v24)) + (v119 * v28)) + (v120 * v31)) + (v121 * v34)) + (v122 * v37));
  double v124 = ((((((v117 * v53) + (v118 * v54)) + (v119 * v55)) + (v120 * v56)) + (v121 * v57)) + (v122 * v58));
  double v125 = ((((((v117 * v63) + (v118 * v64)) + (v119 * v65)) + (v120 * v66)) + (v121 * v67)) + (v122 * v68));
  double v126 = (((v120 * v89) + (v121 * v92)) + (v122 * v95));
  double v127 = (((v120 * v97) + (v121 * v98)) + (v122 * v99));
  double v128 = (((v120 * v101) + (v121 * v102)) + (v122 * v103));
  double v129 = fwd_x[117];
  double v130 = fwd_x[118];
  double v131 = fwd_x[119];
  double v132 = fwd_x[120];
  double v133 = fwd_x[121];
  double v134 = fwd_x[122];
  double v135 = ((((((v129 * v20) + (v130 * v24)) + (v131 * v28)) + (v132 * v31)) + (v133 * v34)) + (v134 * v37));
  double v136 = ((((((v129 * v53) + (v130 * v54)) + (v131 * v55)) + (v132 * v56)) + (v133 * v57)) + (v134 * v58));
  double v137 = ((((((v129 * v63) + (v130 * v64)) + (v131 * v65)) + (v132 * v66)) + (v133 * v67)) + (v134 * v68));
  double v138 = fwd_x[123];
  double v139 = (v80 ? v86 : 0.0);
  double v140 = ((v81 ? (v74 * v139) : 0.0) + v88);
  double v141 = fwd_x[124];
  double v142 = (v80 ? v90 : 0.0);
  double v143 = (v81 ? (v74 * v142) : 0.0);
  double v144 = fwd_x[125];
  double v145 = (v80 ? v93 : 0.0);
  double v146 = (v81 ? (v74 * v145) : 0.0);
  double v147 = ((((((v132 * v89) + (v133 * v92)) + (v134 * v95)) + (v138 * v140)) + (v141 * v143)) + (v144 * v146));
  double v148 = (v81 ? (v76 * v139) : 0.0);
  double v149 = ((v81 ? (v76 * v142) : 0.0) + v88);
  double v150 = (v81 ? (v76 * v145) : 0.0);
  double v151 = ((((((v132 * v97) + (v133 * v98)) + (v134 * v99)) + (v138 * v148)) + (v141 * v149)) + (v144 * v150));
  double v152 = (v81 ? (v78 * v139) : 0.0);
  double v153 = (v81 ? (v78 * v142) : 0.0);
  double v154 = ((v81 ? (v78 * v145) : 0.0) + v88);
  double v155 = ((((((v132 * v101) + (v133 * v102)) + (v134 * v103)) + (v138 * v152)) + (v141 * v153)) + (v144 * v154));
  double v156 = x[9];
  double v157 = (v156 - v73);
  double v158 = x[10];
  double v159 = (v158 - v75);
  double v160 = x[11];
  double v161 = (v160 - v77);
  double v162 = (((v157 * v157) + (v159 * v159)) + (v161 * v161));
  uint8_t v163 = (0.0 < v162);
  uint8_t v164 = ((v163 ? 1.0 : 0.0) != 0.0);
  double v165 = sqrt(v162);
  double v166 = (v163 ? v165 : 0.0);
  double v167 = (0.0054999999999999997 / v166);
  double v168 = (0.5 / v165);
  double v169 = (1.6000000000000001 * ((v167 * (v168 * (2.0 * v157))) / v166));
  double v170 = (v163 ? (-v169) : 0.0);
  double v171 = (1.6000000000000001 * (1.0 - v167));
  double v172 = ((v164 ? (v157 * v170) : 0.0) - v171);
  double v173 = (1.6000000000000001 * ((v167 * (v168 * (2.0 * v159))) / v166));
  double v174 = (v163 ? (-v173) : 0.0);
  double v175 = (v164 ? (v157 * v174) : 0.0);
  double v176 = (1.6000000000000001 * ((v167 * (v168 * (2.0 * v161))) / v166));
  double v177 = (v163 ? (-v176) : 0.0);
  double v178 = (v164 ? (v157 * v177) : 0.0);
  double v179 = (((v138 * v172) + (v141 * v175)) + (v144 * v178));
  double v180 = (v164 ? (v159 * v170) : 0.0);
  double v181 = ((v164 ? (v159 * v174) : 0.0) - v171);
  double v182 = (v164 ? (v159 * v177) : 0.0);
  double v183 = (((v138 * v180) + (v141 * v181)) + (v144 * v182));
  double v184 = (v164 ? (v161 * v170) : 0.0);
  double v185 = (v164 ? (v161 * v174) : 0.0);
  double v186 = ((v164 ? (v161 * v177) : 0.0) - v171);
  double v187 = (((v138 * v184) + (v141 * v185)) + (v144 * v186));
  double v188 = fwd_x[156];
  double v189 = fwd_x[157];
  double v190 = fwd_x[158];
  double v191 = fwd_x[159];
  double v192 = fwd_x[160];
  double v193 = fwd_x[161];
  double v194 = ((((((v188 * v20) + (v189 * v24)) + (v190 * v28)) + (v191 * v31)) + (v192 * v34)) + (v193 * v37));
  double v195 = ((((((v188 * v53) + (v189 * v54)) + (v190 * v55)) + (v191 * v56)) + (v192 * v57)) + (v193 * v58));
  double v196 = ((((((v188 * v63) + (v189 * v64)) + (v190 * v65)) + (v191 * v66)) + (v192 * v67)) + (v193 * v68));
  double v197 = fwd_x[162];
  double v198 = fwd_x[163];
  double v199 = fwd_x[164];
  double v200 = ((((((v191 * v89) + (v192 * v92)) + (v193 * v95)) + (v197 * v140)) + (v198 * v143)) + (v199 * v146));
  double v201 = ((((((v191 * v97) + (v192 * v98)) + (v193 * v99)) + (v197 * v148)) + (v198 * v149)) + (v199 * v150));
  double v202 = ((((((v191 * v101) + (v192 * v102)) + (v193 * v103)) + (v197 * v152)) + (v198 * v153)) + (v199 * v154));
  double v203 = (((v197 * v172) + (v198 * v175)) + (v199 * v178));
  double v204 = (((v197 * v180) + (v198 * v181)) + (v199 * v182));
  double v205 = (((v197 * v184) + (v198 * v185)) + (v199 * v186));
  double v206 = fwd_x[195];
  double v207 = fwd_x[196];
  double v208 = fwd_x[197];
  double v209 = fwd_x[198];
  double v210 = fwd_x[199];
  double v211 = fwd_x[200];
  double v212 = ((((((v206 * v20) + (v207 * v24)) + (v208 * v28)) + (v209 * v31)) + (v210 * v34)) + (v211 * v37));
  double v213 = ((((((v206 * v53) + (v207 * v54)) + (v208 * v55)) + (v209 * v56)) + (v210 * v57)) + (v211 * v58));
  double v214 = ((((((v206 * v63) + (v207 * v64)) + (v208 * v65)) + (v209 * v66)) + (v210 * v67)) + (v211 * v68));
  double v215 = fwd_x[201];
  double v216 = fwd_x[202];
  double v217 = fwd_x[203];
  double v218 = ((((((v209 * v89) + (v210 * v92)) + (v211 * v95)) + (v215 * v140)) + (v216 * v143)) + (v217 * v146));
  double v219 = ((((((v209 * v97) + (v210 * v98)) + (v211 * v99)) + (v215 * v148)) + (v216 * v149)) + (v217 * v150));
  double v220 = ((((((v209 * v101) + (v210 * v102)) + (v211 * v103)) + (v215 * v152)) + (v216 * v153)) + (v217 * v154));
  double v221 = (((v215 * v172) + (v216 * v175)) + (v217 * v178));
  double v222 = (((v215 * v180) + (v216 * v181)) + (v217 * v182));
  double v223 = (((v215 * v184) + (v216 * v185)) + (v217 * v186));
  double v224 = fwd_x[237];
  double v225 = fwd_x[238];
  double v226 = fwd_x[239];
  double v227 = (((v224 * v31) + (v225 * v34)) + (v226 * v37));
  double v228 = (((v224 * v56) + (v225 * v57)) + (v226 * v58));
  double v229 = (((v224 * v66) + (v225 * v67)) + (v226 * v68));
  double v230 = fwd_x[240];
  double v231 = fwd_x[241];
  double v232 = fwd_x[242];
  double v233 = ((((((v224 * v89) + (v225 * v92)) + (v226 * v95)) + (v230 * v140)) + (v231 * v143)) + (v232 * v146));
  double v234 = ((((((v224 * v97) + (v225 * v98)) + (v226 * v99)) + (v230 * v148)) + (v231 * v149)) + (v232 * v150));
  double v235 = ((((((v224 * v101) + (v225 * v102)) + (v226 * v103)) + (v230 * v152)) + (v231 * v153)) + (v232 * v154));
  double v236 = fwd_x[243];
  double v237 = (v163 ? v169 : 0.0);
  double v238 = ((v164 ? (v157 * v237) : 0.0) + v171);
  double v239 = fwd_x[244];
  double v240 = (v163 ? v173 : 0.0);
  double v241 = (v164 ? (v157 * v240) : 0.0);
  double v242 = fwd_x[245];
  double v243 = (v163 ? v176 : 0.0);
  double v244 = (v164 ? (v157 * v243) : 0.0);
  double v245 = ((((((v230 * v172) + (v231 * v175)) + (v232 * v178)) + (v236 * v238)) + (v239 * v241)) + (v242 * v244));
  double v246 = (v164 ? (v159 * v237) : 0.0);
  double v247 = ((v164 ? (v159 * v240) : 0.0) + v171);
  double v248 = (v164 ? (v159 * v243) : 0.0);
  double v249 = ((((((v230 * v180) + (v231 * v181)) + (v232 * v182)) + (v236 * v246)) + (v239 * v247)) + (v242 * v248));
  double v250 = (v164 ? (v161 * v237) : 0.0);
  double v251 = (v164 ? (v161 * v240) : 0.0);
  double v252 = ((v164 ? (v161 * v243) : 0.0) + v171);
  double v253 = ((((((v230 * v184) + (v231 * v185)) + (v232 * v186)) + (v236 * v250)) + (v239 * v251)) + (v242 * v252));
  double v254 = x[12];
  double v255 = (v254 - v156);
  double v256 = x[13];
  double v257 = (v256 - v158);
  double v258 = x[14];
  double v259 = (v258 - v160);
  double v260 = (((v255 * v255) + (v257 * v257)) + (v259 * v259));
  uint8_t v261 = (0.0 < v260);
  uint8_t v262 = ((v261 ? 1.0 : 0.0) != 0.0);
  double v263 = sqrt(v260);
  double v264 = (v261 ? v263 : 0.0);
  double v265 = (0.0054999999999999997 / v264);
  double v266 = (0.5 / v263);
  double v267 = (1.6000000000000001 * ((v265 * (v266 * (2.0 * v255))) / v264));
  double v268 = (v261 ? (-v267) : 0.0);
  double v269 = (1.6000000000000001 * (1.0 - v265));
  double v270 = ((v262 ? (v255 * v268) : 0.0) - v269);
  double v271 = (1.6000000000000001 * ((v265 * (v266 * (2.0 * v257))) / v264));
  double v272 = (v261 ? (-v271) : 0.0);
  double v273 = (v262 ? (v255 * v272) : 0.0);
  double v274 = (1.6000000000000001 * ((v265 * (v266 * (2.0 * v259))) / v264));
  double v275 = (v261 ? (-v274) : 0.0);
  double v276 = (v262 ? (v255 * v275) : 0.0);
  double v277 = (((v236 * v270) + (v239 * v273)) + (v242 * v276));
  double v278 = (v262 ? (v257 * v268) : 0.0);
  double v279 = ((v262 ? (v257 * v272) : 0.0) - v269);
  double v280 = (v262 ? (v257 * v275) : 0.0);
  double v281 = (((v236 * v278) + (v239 * v279)) + (v242 * v280));
  double v282 = (v262 ? (v259 * v268) : 0.0);
  double v283 = (v262 ? (v259 * v272) : 0.0);
  double v284 = ((v262 ? (v259 * v275) : 0.0) - v269);
  double v285 = (((v236 * v282) + (v239 * v283)) + (v242 * v284));
  double v286 = fwd_x[276];
  double v287 = fwd_x[277];
  double v288 = fwd_x[278];
  double v289 = (((v286 * v31) + (v287 * v34)) + (v288 * v37));
  double v290 = (((v286 * v56) + (v287 * v57)) + (v288 * v58));
  double v291 = (((v286 * v66) + (v287 * v67)) + (v288 * v68));
  double v292 = fwd_x[279];
  double v293 = fwd_x[280];
  double v294 = fwd_x[281];
  double v295 = ((((((v286 * v89) + (v287 * v92)) + (v288 * v95)) + (v292 * v140)) + (v293 * v143)) + (v294 * v146));
  double v296 = ((((((v286 * v97) + (v287 * v98)) + (v288 * v99)) + (v292 * v148)) + (v293 * v149)) + (v294 * v150));
  double v297 = ((((((v286 * v101) + (v287 * v102)) + (v288 * v103)) + (v292 * v152)) + (v293 * v153)) + (v294 * v154));
  double v298 = fwd_x[282];
  double v299 = fwd_x[283];
  double v300 = fwd_x[284];
  double v301 = ((((((v292 * v172) + (v293 * v175)) + (v294 * v178)) + (v298 * v238)) + (v299 * v241)) + (v300 * v244));
  double v302 = ((((((v292 * v180) + (v293 * v181)) + (v294 * v182)) + (v298 * v246)) + (v299 * v247)) + (v300 * v248));
  double v303 = ((((((v292 * v184) + (v293 * v185)) + (v294 * v186)) + (v298 * v250)) + (v299 * v251)) + (v300 * v252));
  double v304 = (((v298 * v270) + (v299 * v273)) + (v300 * v276));
  double v305 = (((v298 * v278) + (v299 * v279)) + (v300 * v280));
  double v306 = (((v298 * v282) + (v299 * v283)) + (v300 * v284));
  double v307 = fwd_x[315];
  double v308 = fwd_x[316];
  double v309 = fwd_x[317];
  double v310 = (((v307 * v31) + (v308 * v34)) + (v309 * v37));
  double v311 = (((v307 * v56) + (v308 * v57)) + (v309 * v58));
  double v312 = (((v307 * v66) + (v308 * v67)) + (v309 * v68));
  double v313 = fwd_x[318];
  double v314 = fwd_x[319];
  double v315 = fwd_x[320];
  double v316 = ((((((v307 * v89) + (v308 * v92)) + (v309 * v95)) + (v313 * v140)) + (v314 * v143)) + (v315 * v146));
  double v317 = ((((((v307 * v97) + (v308 * v98)) + (v309 * v99)) + (v313 * v148)) + (v314 * v149)) + (v315 * v150));
  double v318 = ((((((v307 * v101) + (v308 * v102)) + (v309 * v103)) + (v313 * v152)) + (v314 * v153)) + (v315 * v154));
  double v319 = fwd_x[321];
  double v320 = fwd_x[322];
  double v321 = fwd_x[323];
  double v322 = ((((((v313 * v172) + (v314 * v175)) + (v315 * v178)) + (v319 * v238)) + (v320 * v241)) + (v321 * v244));
  double v323 = ((((((v313 * v180) + (v314 * v181)) + (v315 * v182)) + (v319 * v246)) + (v320 * v247)) + (v321 * v248));
  double v324 = ((((((v313 * v184) + (v314 * v185)) + (v315 * v186)) + (v319 * v250)) + (v320 * v251)) + (v321 * v252));
  double v325 = (((v319 * v270) + (v320 * v273)) + (v321 * v276));
  double v326 = (((v319 * v278) + (v320 * v279)) + (v321 * v280));
  double v327 = (((v319 * v282) + (v320 * v283)) + (v321 * v284));
  double v328 = fwd_x[357];
  double v329 = fwd_x[358];
  double v330 = fwd_x[359];
  double v331 = (((v328 * v140) + (v329 * v143)) + (v330 * v146));
  double v332 = (((v328 * v148) + (v329 * v149)) + (v330 * v150));
  double v333 = (((v328 * v152) + (v329 * v153)) + (v330 * v154));
  double v334 = fwd_x[360];
  double v335 = fwd_x[361];
  double v336 = fwd_x[362];
  double v337 = ((((((v328 * v172) + (v329 * v175)) + (v330 * v178)) + (v334 * v238)) + (v335 * v241)) + (v336 * v244));
  double v338 = ((((((v328 * v180) + (v329 * v181)) + (v330 * v182)) + (v334 * v246)) + (v335 * v247)) + (v336 * v248));
  double v339 = ((((((v328 * v184) + (v329 * v185)) + (v330 * v186)) + (v334 * v250)) + (v335 * v251)) + (v336 * v252));
  double v340 = fwd_x[363];
  double v341 = (v261 ? v267 : 0.0);
  double v342 = ((v262 ? (v255 * v341) : 0.0) + v269);
  double v343 = fwd_x[364];
  double v344 = (v261 ? v271 : 0.0);
  double v345 = (v262 ? (v255 * v344) : 0.0);
  double v346 = fwd_x[365];
  double v347 = (v261 ? v274 : 0.0);
  double v348 = (v262 ? (v255 * v347) : 0.0);
  double v349 = ((((((v334 * v270) + (v335 * v273)) + (v336 * v276)) + (v340 * v342)) + (v343 * v345)) + (v346 * v348));
  double v350 = (v262 ? (v257 * v341) : 0.0);
  double v351 = ((v262 ? (v257 * v344) : 0.0) + v269);
  double v352 = (v262 ? (v257 * v347) : 0.0);
  double v353 = ((((((v334 * v278) + (v335 * v279)) + (v336 * v280)) + (v340 * v350)) + (v343 * v351)) + (v346 * v352));
  double v354 = (v262 ? (v259 * v341) : 0.0);
  double v355 = (v262 ? (v259 * v344) : 0.0);
  double v356 = ((v262 ? (v259 * v347) : 0.0) + v269);
  double v357 = ((((((v334 * v282) + (v335 * v283)) + (v336 * v284)) + (v340 * v354)) + (v343 * v355)) + (v346 * v356));
  double v358 = x[15];
  double v359 = (v358 - v254);
  double v360 = x[16];
  double v361 = (v360 - v256);
  double v362 = x[17];
  double v363 = (v362 - v258);
  double v364 = (((v359 * v359) + (v361 * v361)) + (v363 * v363));
  uint8_t v365 = (0.0 < v364);
  uint8_t v366 = ((v365 ? 1.0 : 0.0) != 0.0);
  double v367 = sqrt(v364);
  double v368 = (v365 ? v367 : 0.0);
  double v369 = (0.0054999999999999997 / v368);
  double v370 = (0.5 / v367);
  double v371 = (1.6000000000000001 * ((v369 * (v370 * (2.0 * v359))) / v368));
  double v372 = (v365 ? (-v371) : 0.0);
  double v373 = (1.6000000000000001 * (1.0 - v369));
  double v374 = ((v366 ? (v359 * v372) : 0.0) - v373);
  double v375 = (1.6000000000000001 * ((v369 * (v370 * (2.0 * v361))) / v368));
  double v376 = (v365 ? (-v375) : 0.0);
  double v377 = (v366 ? (v359 * v376) : 0.0);
  double v378 = (1.6000000000000001 * ((v369 * (v370 * (2.0 * v363))) / v368));
  double v379 = (v365 ? (-v378) : 0.0);
  double v380 = (v366 ? (v359 * v379) : 0.0);
  double v381 = (((v340 * v374) + (v343 * v377)) + (v346 * v380));
  double v382 = (v366 ? (v361 * v372) : 0.0);
  double v383 = ((v366 ? (v361 * v376) : 0.0) - v373);
  double v384 = (v366 ? (v361 * v379) : 0.0);
  double v385 = (((v340 * v382) + (v343 * v383)) + (v346 * v384));
  double v386 = (v366 ? (v363 * v372) : 0.0);
  double v387 = (v366 ? (v363 * v376) : 0.0);
  double v388 = ((v366 ? (v363 * v379) : 0.0) - v373);
  double v389 = (((v340 * v386) + (v343 * v387)) + (v346 * v388));
  double v390 = fwd_x[396];
  double v391 = fwd_x[397];
  double v392 = fwd_x[398];
  double v393 = (((v390 * v140) + (v391 * v143)) + (v392 * v146));
  double v394 = (((v390 * v148) + (v391 * v149)) + (v392 * v150));
  double v395 = (((v390 * v152) + (v391 * v153)) + (v392 * v154));
  double v396 = fwd_x[399];
  double v397 = fwd_x[400];
  double v398 = fwd_x[401];
  double v399 = ((((((v390 * v172) + (v391 * v175)) + (v392 * v178)) + (v396 * v238)) + (v397 * v241)) + (v398 * v244));
  double v400 = ((((((v390 * v180) + (v391 * v181)) + (v392 * v182)) + (v396 * v246)) + (v397 * v247)) + (v398 * v248));
  double v401 = ((((((v390 * v184) + (v391 * v185)) + (v392 * v186)) + (v396 * v250)) + (v397 * v251)) + (v398 * v252));
  double v402 = fwd_x[402];
  double v403 = fwd_x[403];
  double v404 = fwd_x[404];
  double v405 = ((((((v396 * v270) + (v397 * v273)) + (v398 * v276)) + (v402 * v342)) + (v403 * v345)) + (v404 * v348));
  double v406 = ((((((v396 * v278) + (v397 * v279)) + (v398 * v280)) + (v402 * v350)) + (v403 * v351)) + (v404 * v352));
  double v407 = ((((((v396 * v282) + (v397 * v283)) + (v398 * v284)) + (v402 * v354)) + (v403 * v355)) + (v404 * v356));
  double v408 = (((v402 * v374) + (v403 * v377)) + (v404 * v380));
  double v409 = (((v402 * v382) + (v403 * v383)) + (v404 * v384));
  double v410 = (((v402 * v386) + (v403 * v387)) + (v404 * v388));
  double v411 = fwd_x[435];
  double v412 = fwd_x[436];
  double v413 = fwd_x[437];
  double v414 = (((v411 * v140) + (v412 * v143)) + (v413 * v146));
  double v415 = (((v411 * v148) + (v412 * v149)) + (v413 * v150));
  double v416 = (((v411 * v152) + (v412 * v153)) + (v413 * v154));
  double v417 = fwd_x[438];
  double v418 = fwd_x[439];
  double v419 = fwd_x[440];
  double v420 = ((((((v411 * v172) + (v412 * v175)) + (v413 * v178)) + (v417 * v238)) + (v418 * v241)) + (v419 * v244));
  double v421 = ((((((v411 * v180) + (v412 * v181)) + (v413 * v182)) + (v417 * v246)) + (v418 * v247)) + (v419 * v248));
  double v422 = ((((((v411 * v184) + (v412 * v185)) + (v413 * v186)) + (v417 * v250)) + (v418 * v251)) + (v419 * v252));
  double v423 = fwd_x[441];
  double v424 = fwd_x[442];
  double v425 = fwd_x[443];
  double v426 = ((((((v417 * v270) + (v418 * v273)) + (v419 * v276)) + (v423 * v342)) + (v424 * v345)) + (v425 * v348));
  double v427 = ((((((v417 * v278) + (v418 * v279)) + (v419 * v280)) + (v423 * v350)) + (v424 * v351)) + (v425 * v352));
  double v428 = ((((((v417 * v282) + (v418 * v283)) + (v419 * v284)) + (v423 * v354)) + (v424 * v355)) + (v425 * v356));
  double v429 = (((v423 * v374) + (v424 * v377)) + (v425 * v380));
  double v430 = (((v423 * v382) + (v424 * v383)) + (v425 * v384));
  double v431 = (((v423 * v386) + (v424 * v387)) + (v425 * v388));
  double v432 = fwd_x[477];
  double v433 = fwd_x[478];
  double v434 = fwd_x[479];
  double v435 = (((v432 * v238) + (v433 * v241)) + (v434 * v244));
  double v436 = (((v432 * v246) + (v433 * v247)) + (v434 * v248));
  double v437 = (((v432 * v250) + (v433 * v251)) + (v434 * v252));
  double v438 = fwd_x[480];
  double v439 = fwd_x[481];
  double v440 = fwd_x[482];
  double v441 = ((((((v432 * v270) + (v433 * v273)) + (v434 * v276)) + (v438 * v342)) + (v439 * v345)) + (v440 * v348));
  double v442 = ((((((v432 * v278) + (v433 * v279)) + (v434 * v280)) + (v438 * v350)) + (v439 * v351)) + (v440 * v352));
  double v443 = ((((((v432 * v282) + (v433 * v283)) + (v434 * v284)) + (v438 * v354)) + (v439 * v355)) + (v440 * v356));
  double v444 = fwd_x[483];
  double v445 = (v365 ? v371 : 0.0);
  double v446 = ((v366 ? (v359 * v445) : 0.0) + v373);
  double v447 = fwd_x[484];
  double v448 = (v365 ? v375 : 0.0);
  double v449 = (v366 ? (v359 * v448) : 0.0);
  double v450 = fwd_x[485];
  double v451 = (v365 ? v378 : 0.0);
  double v452 = (v366 ? (v359 * v451) : 0.0);
  double v453 = ((((((v438 * v374) + (v439 * v377)) + (v440 * v380)) + (v444 * v446)) + (v447 * v449)) + (v450 * v452));
  double v454 = (v366 ? (v361 * v445) : 0.0);
  double v455 = ((v366 ? (v361 * v448) : 0.0) + v373);
  double v456 = (v366 ? (v361 * v451) : 0.0);
  double v457 = ((((((v438 * v382) + (v439 * v383)) + (v440 * v384)) + (v444 * v454)) + (v447 * v455)) + (v450 * v456));
  double v458 = (v366 ? (v363 * v445) : 0.0);
  double v459 = (v366 ? (v363 * v448) : 0.0);
  double v460 = ((v366 ? (v363 * v451) : 0.0) + v373);
  double v461 = ((((((v438 * v386) + (v439 * v387)) + (v440 * v388)) + (v444 * v458)) + (v447 * v459)) + (v450 * v460));
  double v462 = (x[18] - v358);
  double v463 = (x[19] - v360);
  double v464 = (x[20] - v362);
  double v465 = (((v462 * v462) + (v463 * v463)) + (v464 * v464));
  uint8_t v466 = (0.0 < v465);
  uint8_t v467 = ((v466 ? 1.0 : 0.0) != 0.0);
  double v468 = sqrt(v465);
  double v469 = (v466 ? v468 : 0.0);
  double v470 = (0.0054999999999999997 / v469);
  double v471 = (0.5 / v468);
  double v472 = (1.6000000000000001 * ((v470 * (v471 * (2.0 * v462))) / v469));
  double v473 = (v466 ? (-v472) : 0.0);
  double v474 = (1.6000000000000001 * (1.0 - v470));
  double v475 = ((v467 ? (v462 * v473) : 0.0) - v474);
  double v476 = (1.6000000000000001 * ((v470 * (v471 * (2.0 * v463))) / v469));
  double v477 = (v466 ? (-v476) : 0.0);
  double v478 = (v467 ? (v462 * v477) : 0.0);
  double v479 = (1.6000000000000001 * ((v470 * (v471 * (2.0 * v464))) / v469));
  double v480 = (v466 ? (-v479) : 0.0);
  double v481 = (v467 ? (v462 * v480) : 0.0);
  double v482 = (v467 ? (v463 * v473) : 0.0);
  double v483 = ((v467 ? (v463 * v477) : 0.0) - v474);
  double v484 = (v467 ? (v463 * v480) : 0.0);
  double v485 = (v467 ? (v464 * v473) : 0.0);
  double v486 = (v467 ? (v464 * v477) : 0.0);
  double v487 = ((v467 ? (v464 * v480) : 0.0) - v474);
  double v488 = fwd_x[516];
  double v489 = fwd_x[517];
  double v490 = fwd_x[518];
  double v491 = (((v488 * v238) + (v489 * v241)) + (v490 * v244));
  double v492 = (((v488 * v246) + (v489 * v247)) + (v490 * v248));
  double v493 = (((v488 * v250) + (v489 * v251)) + (v490 * v252));
  double v494 = fwd_x[519];
  double v495 = fwd_x[520];
  double v496 = fwd_x[521];
  double v497 = ((((((v488 * v270) + (v489 * v273)) + (v490 * v276)) + (v494 * v342)) + (v495 * v345)) + (v496 * v348));
  double v498 = ((((((v488 * v278) + (v489 * v279)) + (v490 * v280)) + (v494 * v350)) + (v495 * v351)) + (v496 * v352));
  double v499 = ((((((v488 * v282) + (v489 * v283)) + (v490 * v284)) + (v494 * v354)) + (v495 * v355)) + (v496 * v356));
  double v500 = fwd_x[522];
  double v501 = fwd_x[523];
  double v502 = fwd_x[524];
  double v503 = ((((((v494 * v374) + (v495 * v377)) + (v496 * v380)) + (v500 * v446)) + (v501 * v449)) + (v502 * v452));
  double v504 = ((((((v494 * v382) + (v495 * v383)) + (v496 * v384)) + (v500 * v454)) + (v501 * v455)) + (v502 * v456));
  double v505 = ((((((v494 * v386) + (v495 * v387)) + (v496 * v388)) + (v500 * v458)) + (v501 * v459)) + (v502 * v460));
  double v506 = fwd_x[555];
  double v507 = fwd_x[556];
  double v508 = fwd_x[557];
  double v509 = (((v506 * v238) + (v507 * v241)) + (v508 * v244));
  double v510 = (((v506 * v246) + (v507 * v247)) + (v508 * v248));
  double v511 = (((v506 * v250) + (v507 * v251)) + (v508 * v252));
  double v512 = fwd_x[558];
  double v513 = fwd_x[559];
  double v514 = fwd_x[560];
  double v515 = ((((((v506 * v270) + (v507 * v273)) + (v508 * v276)) + (v512 * v342)) + (v513 * v345)) + (v514 * v348));
  double v516 = ((((((v506 * v278) + (v507 * v279)) + (v508 * v280)) + (v512 * v350)) + (v513 * v351)) + (v514 * v352));
  double v517 = ((((((v506 * v282) + (v507 * v283)) + (v508 * v284)) + (v512 * v354)) + (v513 * v355)) + (v514 * v356));
  double v518 = fwd_x[561];
  double v519 = fwd_x[562];
  double v520 = fwd_x[563];
  double v521 = ((((((v512 * v374) + (v513 * v377)) + (v514 * v380)) + (v518 * v446)) + (v519 * v449)) + (v520 * v452));
  double v522 = ((((((v512 * v382) + (v513 * v383)) + (v514 * v384)) + (v518 * v454)) + (v519 * v455)) + (v520 * v456));
  double v523 = ((((((v512 * v386) + (v513 * v387)) + (v514 * v388)) + (v518 * v458)) + (v519 * v459)) + (v520 * v460));
  double v524 = fwd_x[597];
  double v525 = fwd_x[598];
  double v526 = fwd_x[599];
  double v527 = (((v524 * v342) + (v525 * v345)) + (v526 * v348));
  double v528 = (((v524 * v350) + (v525 * v351)) + (v526 * v352));
  double v529 = (((v524 * v354) + (v525 * v355)) + (v526 * v356));
  double v530 = fwd_x[600];
  double v531 = fwd_x[601];
  double v532 = fwd_x[602];
  double v533 = ((((((v524 * v374) + (v525 * v377)) + (v526 * v380)) + (v530 * v446)) + (v531 * v449)) + (v532 * v452));
  double v534 = ((((((v524 * v382) + (v525 * v383)) + (v526 * v384)) + (v530 * v454)) + (v531 * v455)) + (v532 * v456));
  double v535 = ((((((v524 * v386) + (v525 * v387)) + (v526 * v388)) + (v530 * v458)) + (v531 * v459)) + (v532 * v460));
  double v536 = fwd_x[636];
  double v537 = fwd_x[637];
  double v538 = fwd_x[638];
  double v539 = (((v536 * v342) + (v537 * v345)) + (v538 * v348));
  double v540 = (((v536 * v350) + (v537 * v351)) + (v538 * v352));
  double v541 = (((v536 * v354) + (v537 * v355)) + (v538 * v356));
  double v542 = fwd_x[639];
  double v543 = fwd_x[640];
  double v544 = fwd_x[641];
  double v545 = ((((((v536 * v374) + (v537 * v377)) + (v538 * v380)) + (v542 * v446)) + (v543 * v449)) + (v544 * v452));
  double v546 = ((((((v536 * v382) + (v537 * v383)) + (v538 * v384)) + (v542 * v454)) + (v543 * v455)) + (v544 * v456));
  double v547 = ((((((v536 * v386) + (v537 * v387)) + (v538 * v388)) + (v542 * v458)) + (v543 * v459)) + (v544 * v460));
  double v548 = fwd_x[675];
  double v549 = fwd_x[676];
  double v550 = fwd_x[677];
  double v551 = (((v548 * v342) + (v549 * v345)) + (v550 * v348));
  double v552 = (((v548 * v350) + (v549 * v351)) + (v550 * v352));
  double v553 = (((v548 * v354) + (v549 * v355)) + (v550 * v356));
  double v554 = fwd_x[678];
  double v555 = fwd_x[679];
  double v556 = fwd_x[680];
  double v557 = ((((((v548 * v374) + (v549 * v377)) + (v550 * v380)) + (v554 * v446)) + (v555 * v449)) + (v556 * v452));
  double v558 = ((((((v548 * v382) + (v549 * v383)) + (v550 * v384)) + (v554 * v454)) + (v555 * v455)) + (v556 * v456));
  double v559 = ((((((v548 * v386) + (v549 * v387)) + (v550 * v388)) + (v554 * v458)) + (v555 * v459)) + (v556 * v460));
  double v560 = fwd_x[717];
  double v561 = fwd_x[718];
  double v562 = fwd_x[719];
  double v563 = (((v560 * v446) + (v561 * v449)) + (v562 * v452));
  double v564 = (((v560 * v454) + (v561 * v455)) + (v562 * v456));
  double v565 = (((v560 * v458) + (v561 * v459)) + (v562 * v460));
  double v566 = fwd_x[720];
  double v567 = (v466 ? v472 : 0.0);
  double v568 = ((v467 ? (v462 * v567) : 0.0) + v474);
  double v569 = (v467 ? (v463 * v567) : 0.0);
  double v570 = (v467 ? (v464 * v567) : 0.0);
  double v571 = fwd_x[756];
  double v572 = fwd_x[757];
  double v573 = fwd_x[758];
  double v574 = (((v571 * v446) + (v572 * v449)) + (v573 * v452));
  double v575 = (((v571 * v454) + (v572 * v455)) + (v573 * v456));
  double v576 = (((v571 * v458) + (v572 * v459)) + (v573 * v460));
  double v577 = fwd_x[760];
  double v578 = (v466 ? v476 : 0.0);
  double v579 = (v467 ? (v462 * v578) : 0.0);
  double v580 = ((v467 ? (v463 * v578) : 0.0) + v474);
  double v581 = (v467 ? (v464 * v578) : 0.0);
  double v582 = fwd_x[795];
  double v583 = fwd_x[796];
  double v584 = fwd_x[797];
  double v585 = (((v582 * v446) + (v583 * v449)) + (v584 * v452));
  double v586 = (((v582 * v454) + (v583 * v455)) + (v584 * v456));
  double v587 = (((v582 * v458) + (v583 * v459)) + (v584 * v460));
  double v588 = fwd_x[800];
  double v589 = (v466 ? v479 : 0.0);
  double v590 = (v467 ? (v462 * v589) : 0.0);
  double v591 = (v467 ? (v463 * v589) : 0.0);
  double v592 = ((v467 ? (v464 * v589) : 0.0) + v474);
  double v593 = fwd_x[819];
  double v594 = fwd_x[859];
  double v595 = fwd_x[899];
  double v596 = fwd_x[939];
  double v597 = fwd_x[979];
  double v598 = fwd_x[1019];
  double v599 = fwd_x[1059];
  double v600 = fwd_x[1099];
  double v601 = fwd_x[1139];
  double v602 = fwd_x[1179];
  double v603 = fwd_x[1219];
  double v604 = fwd_x[1259];
  double v605 = fwd_x[1299];
  double v606 = fwd_x[1339];
  double v607 = fwd_x[1379];
  double v608 = fwd_x[1419];
  double v609 = fwd_x[1459];
  double v610 = fwd_x[1499];
  double v611 = fwd_x[1539];
  double v612 = fwd_x[1579];
  double v613 = fwd_x[1619];
  *(double2*)(fwd_ode) = (double2){fwd_x[21], fwd_x[22]};
  *(double2*)(fwd_ode + 2) = (double2){fwd_x[23], fwd_x[24]};
  *(double2*)(fwd_ode + 4) = (double2){fwd_x[25], fwd_x[26]};
  *(double2*)(fwd_ode + 6) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 8) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 10) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 12) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 14) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 16) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 18) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 20) = (double2){0.0, (33.333333333333336 * (v38 - (((v0 * v48) + (v21 * v50)) + (v25 * v52))))};
  *(double2*)(fwd_ode + 22) = (double2){(33.333333333333336 * (v59 - (((v0 * v60) + (v21 * v61)) + (v25 * v62)))), (33.333333333333336 * (v69 - (((v0 * v70) + (v21 * v71)) + (v25 * v72))))};
  *(double2*)(fwd_ode + 24) = (double2){(33.333333333333336 * (v96 - v38)), (33.333333333333336 * (v100 - v59))};
  *(double2*)(fwd_ode + 26) = (double2){(33.333333333333336 * (v104 - v69)), (-(33.333333333333336 * v96))};
  *(double2*)(fwd_ode + 28) = (double2){(-(33.333333333333336 * v100)), (-(33.333333333333336 * v104))};
  *(double2*)(fwd_ode + 30) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 32) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 34) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 36) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 38) = (double2){0.0, fwd_x[60]};
  *(double2*)(fwd_ode + 40) = (double2){fwd_x[61], fwd_x[62]};
  *(double2*)(fwd_ode + 42) = (double2){fwd_x[63], fwd_x[64]};
  *(double2*)(fwd_ode + 44) = (double2){fwd_x[65], 0.0};
  *(double2*)(fwd_ode + 46) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 48) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 50) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 52) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 54) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 56) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 58) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 60) = (double2){(33.333333333333336 * (v111 - (((v105 * v48) + (v106 * v50)) + (v107 * v52)))), (33.333333333333336 * (v112 - (((v105 * v60) + (v106 * v61)) + (v107 * v62))))};
  *(double2*)(fwd_ode + 62) = (double2){(33.333333333333336 * (v113 - (((v105 * v70) + (v106 * v71)) + (v107 * v72)))), (33.333333333333336 * (v114 - v111))};
  *(double2*)(fwd_ode + 64) = (double2){(33.333333333333336 * (v115 - v112)), (33.333333333333336 * (v116 - v113))};
  *(double2*)(fwd_ode + 66) = (double2){(-(33.333333333333336 * v114)), (-(33.333333333333336 * v115))};
  *(double2*)(fwd_ode + 68) = (double2){(-(33.333333333333336 * v116)), 0.0};
  *(double2*)(fwd_ode + 70) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 72) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 74) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 76) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 78) = (double2){fwd_x[99], fwd_x[100]};
  *(double2*)(fwd_ode + 80) = (double2){fwd_x[101], fwd_x[102]};
  *(double2*)(fwd_ode + 82) = (double2){fwd_x[103], fwd_x[104]};
  *(double2*)(fwd_ode + 84) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 86) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 88) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 90) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 92) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 94) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 96) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 98) = (double2){0.0, (33.333333333333336 * (v123 - (((v117 * v48) + (v118 * v50)) + (v119 * v52))))};
  *(double2*)(fwd_ode + 100) = (double2){(33.333333333333336 * (v124 - (((v117 * v60) + (v118 * v61)) + (v119 * v62)))), (33.333333333333336 * (v125 - (((v117 * v70) + (v118 * v71)) + (v119 * v72))))};
  *(double2*)(fwd_ode + 102) = (double2){(33.333333333333336 * (v126 - v123)), (33.333333333333336 * (v127 - v124))};
  *(double2*)(fwd_ode + 104) = (double2){(33.333333333333336 * (v128 - v125)), (-(33.333333333333336 * v126))};
  *(double2*)(fwd_ode + 106) = (double2){(-(33.333333333333336 * v127)), (-(33.333333333333336 * v128))};
  *(double2*)(fwd_ode + 108) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 110) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 112) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 114) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 116) = (double2){0.0, fwd_x[138]};
  *(double2*)(fwd_ode + 118) = (double2){fwd_x[139], fwd_x[140]};
  *(double2*)(fwd_ode + 120) = (double2){fwd_x[141], fwd_x[142]};
  *(double2*)(fwd_ode + 122) = (double2){fwd_x[143], fwd_x[144]};
  *(double2*)(fwd_ode + 124) = (double2){fwd_x[145], fwd_x[146]};
  *(double2*)(fwd_ode + 126) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 128) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 130) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 132) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 134) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 136) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 138) = (double2){(33.333333333333336 * (v135 - (((v129 * v48) + (v130 * v50)) + (v131 * v52)))), (33.333333333333336 * (v136 - (((v129 * v60) + (v130 * v61)) + (v131 * v62))))};
  *(double2*)(fwd_ode + 140) = (double2){(33.333333333333336 * (v137 - (((v129 * v70) + (v130 * v71)) + (v131 * v72)))), (33.333333333333336 * (v147 - v135))};
  *(double2*)(fwd_ode + 142) = (double2){(33.333333333333336 * (v151 - v136)), (33.333333333333336 * (v155 - v137))};
  *(double2*)(fwd_ode + 144) = (double2){(33.333333333333336 * (v179 - v147)), (33.333333333333336 * (v183 - v151))};
  *(double2*)(fwd_ode + 146) = (double2){(33.333333333333336 * (v187 - v155)), (-(33.333333333333336 * v179))};
  *(double2*)(fwd_ode + 148) = (double2){(-(33.333333333333336 * v183)), (-(33.333333333333336 * v187))};
  *(double2*)(fwd_ode + 150) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 152) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 154) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 156) = (double2){fwd_x[177], fwd_x[178]};
  *(double2*)(fwd_ode + 158) = (double2){fwd_x[179], fwd_x[180]};
  *(double2*)(fwd_ode + 160) = (double2){fwd_x[181], fwd_x[182]};
  *(double2*)(fwd_ode + 162) = (double2){fwd_x[183], fwd_x[184]};
  *(double2*)(fwd_ode + 164) = (double2){fwd_x[185], 0.0};
  *(double2*)(fwd_ode + 166) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 168) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 170) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 172) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 174) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 176) = (double2){0.0, (33.333333333333336 * (v194 - (((v188 * v48) + (v189 * v50)) + (v190 * v52))))};
  *(double2*)(fwd_ode + 178) = (double2){(33.333333333333336 * (v195 - (((v188 * v60) + (v189 * v61)) + (v190 * v62)))), (33.333333333333336 * (v196 - (((v188 * v70) + (v189 * v71)) + (v190 * v72))))};
  *(double2*)(fwd_ode + 180) = (double2){(33.333333333333336 * (v200 - v194)), (33.333333333333336 * (v201 - v195))};
  *(double2*)(fwd_ode + 182) = (double2){(33.333333333333336 * (v202 - v196)), (33.333333333333336 * (v203 - v200))};
  *(double2*)(fwd_ode + 184) = (double2){(33.333333333333336 * (v204 - v201)), (33.333333333333336 * (v205 - v202))};
  *(double2*)(fwd_ode + 186) = (double2){(-(33.333333333333336 * v203)), (-(33.333333333333336 * v204))};
  *(double2*)(fwd_ode + 188) = (double2){(-(33.333333333333336 * v205)), 0.0};
  *(double2*)(fwd_ode + 190) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 192) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 194) = (double2){0.0, fwd_x[216]};
  *(double2*)(fwd_ode + 196) = (double2){fwd_x[217], fwd_x[218]};
  *(double2*)(fwd_ode + 198) = (double2){fwd_x[219], fwd_x[220]};
  *(double2*)(fwd_ode + 200) = (double2){fwd_x[221], fwd_x[222]};
  *(double2*)(fwd_ode + 202) = (double2){fwd_x[223], fwd_x[224]};
  *(double2*)(fwd_ode + 204) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 206) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 208) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 210) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 212) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 214) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 216) = (double2){(33.333333333333336 * (v212 - (((v206 * v48) + (v207 * v50)) + (v208 * v52)))), (33.333333333333336 * (v213 - (((v206 * v60) + (v207 * v61)) + (v208 * v62))))};
  *(double2*)(fwd_ode + 218) = (double2){(33.333333333333336 * (v214 - (((v206 * v70) + (v207 * v71)) + (v208 * v72)))), (33.333333333333336 * (v218 - v212))};
  *(double2*)(fwd_ode + 220) = (double2){(33.333333333333336 * (v219 - v213)), (33.333333333333336 * (v220 - v214))};
  *(double2*)(fwd_ode + 222) = (double2){(33.333333333333336 * (v221 - v218)), (33.333333333333336 * (v222 - v219))};
  *(double2*)(fwd_ode + 224) = (double2){(33.333333333333336 * (v223 - v220)), (-(33.333333333333336 * v221))};
  *(double2*)(fwd_ode + 226) = (double2){(-(33.333333333333336 * v222)), (-(33.333333333333336 * v223))};
  *(double2*)(fwd_ode + 228) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 230) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 232) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 234) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 236) = (double2){0.0, fwd_x[258]};
  *(double2*)(fwd_ode + 238) = (double2){fwd_x[259], fwd_x[260]};
  *(double2*)(fwd_ode + 240) = (double2){fwd_x[261], fwd_x[262]};
  *(double2*)(fwd_ode + 242) = (double2){fwd_x[263], fwd_x[264]};
  *(double2*)(fwd_ode + 244) = (double2){fwd_x[265], fwd_x[266]};
  *(double2*)(fwd_ode + 246) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 248) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 250) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 252) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 254) = (double2){0.0, (33.333333333333336 * v227)};
  *(double2*)(fwd_ode + 256) = (double2){(33.333333333333336 * v228), (33.333333333333336 * v229)};
  *(double2*)(fwd_ode + 258) = (double2){(33.333333333333336 * (v233 - v227)), (33.333333333333336 * (v234 - v228))};
  *(double2*)(fwd_ode + 260) = (double2){(33.333333333333336 * (v235 - v229)), (33.333333333333336 * (v245 - v233))};
  *(double2*)(fwd_ode + 262) = (double2){(33.333333333333336 * (v249 - v234)), (33.333333333333336 * (v253 - v235))};
  *(double2*)(fwd_ode + 264) = (double2){(33.333333333333336 * (v277 - v245)), (33.333333333333336 * (v281 - v249))};
  *(double2*)(fwd_ode + 266) = (double2){(33.333333333333336 * (v285 - v253)), (-(33.333333333333336 * v277))};
  *(double2*)(fwd_ode + 268) = (double2){(-(33.333333333333336 * v281)), (-(33.333333333333336 * v285))};
  *(double2*)(fwd_ode + 270) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 272) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 274) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 276) = (double2){fwd_x[297], fwd_x[298]};
  *(double2*)(fwd_ode + 278) = (double2){fwd_x[299], fwd_x[300]};
  *(double2*)(fwd_ode + 280) = (double2){fwd_x[301], fwd_x[302]};
  *(double2*)(fwd_ode + 282) = (double2){fwd_x[303], fwd_x[304]};
  *(double2*)(fwd_ode + 284) = (double2){fwd_x[305], 0.0};
  *(double2*)(fwd_ode + 286) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 288) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 290) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 292) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 294) = (double2){(33.333333333333336 * v289), (33.333333333333336 * v290)};
  *(double2*)(fwd_ode + 296) = (double2){(33.333333333333336 * v291), (33.333333333333336 * (v295 - v289))};
  *(double2*)(fwd_ode + 298) = (double2){(33.333333333333336 * (v296 - v290)), (33.333333333333336 * (v297 - v291))};
  *(double2*)(fwd_ode + 300) = (double2){(33.333333333333336 * (v301 - v295)), (33.333333333333336 * (v302 - v296))};
  *(double2*)(fwd_ode + 302) = (double2){(33.333333333333336 * (v303 - v297)), (33.333333333333336 * (v304 - v301))};
  *(double2*)(fwd_ode + 304) = (double2){(33.333333333333336 * (v305 - v302)), (33.333333333333336 * (v306 - v303))};
  *(double2*)(fwd_ode + 306) = (double2){(-(33.333333333333336 * v304)), (-(33.333333333333336 * v305))};
  *(double2*)(fwd_ode + 308) = (double2){(-(33.333333333333336 * v306)), 0.0};
  *(double2*)(fwd_ode + 310) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 312) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 314) = (double2){0.0, fwd_x[336]};
  *(double2*)(fwd_ode + 316) = (double2){fwd_x[337], fwd_x[338]};
  *(double2*)(fwd_ode + 318) = (double2){fwd_x[339], fwd_x[340]};
  *(double2*)(fwd_ode + 320) = (double2){fwd_x[341], fwd_x[342]};
  *(double2*)(fwd_ode + 322) = (double2){fwd_x[343], fwd_x[344]};
  *(double2*)(fwd_ode + 324) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 326) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 328) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 330) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 332) = (double2){0.0, (33.333333333333336 * v310)};
  *(double2*)(fwd_ode + 334) = (double2){(33.333333333333336 * v311), (33.333333333333336 * v312)};
  *(double2*)(fwd_ode + 336) = (double2){(33.333333333333336 * (v316 - v310)), (33.333333333333336 * (v317 - v311))};
  *(double2*)(fwd_ode + 338) = (double2){(33.333333333333336 * (v318 - v312)), (33.333333333333336 * (v322 - v316))};
  *(double2*)(fwd_ode + 340) = (double2){(33.333333333333336 * (v323 - v317)), (33.333333333333336 * (v324 - v318))};
  *(double2*)(fwd_ode + 342) = (double2){(33.333333333333336 * (v325 - v322)), (33.333333333333336 * (v326 - v323))};
  *(double2*)(fwd_ode + 344) = (double2){(33.333333333333336 * (v327 - v324)), (-(33.333333333333336 * v325))};
  *(double2*)(fwd_ode + 346) = (double2){(-(33.333333333333336 * v326)), (-(33.333333333333336 * v327))};
  *(double2*)(fwd_ode + 348) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 350) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 352) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 354) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 356) = (double2){0.0, fwd_x[378]};
  *(double2*)(fwd_ode + 358) = (double2){fwd_x[379], fwd_x[380]};
  *(double2*)(fwd_ode + 360) = (double2){fwd_x[381], fwd_x[382]};
  *(double2*)(fwd_ode + 362) = (double2){fwd_x[383], fwd_x[384]};
  *(double2*)(fwd_ode + 364) = (double2){fwd_x[385], fwd_x[386]};
  *(double2*)(fwd_ode + 366) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 368) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 370) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 372) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 374) = (double2){0.0, (33.333333333333336 * v331)};
  *(double2*)(fwd_ode + 376) = (double2){(33.333333333333336 * v332), (33.333333333333336 * v333)};
  *(double2*)(fwd_ode + 378) = (double2){(33.333333333333336 * (v337 - v331)), (33.333333333333336 * (v338 - v332))};
  *(double2*)(fwd_ode + 380) = (double2){(33.333333333333336 * (v339 - v333)), (33.333333333333336 * (v349 - v337))};
  *(double2*)(fwd_ode + 382) = (double2){(33.333333333333336 * (v353 - v338)), (33.333333333333336 * (v357 - v339))};
  *(double2*)(fwd_ode + 384) = (double2){(33.333333333333336 * (v381 - v349)), (33.333333333333336 * (v385 - v353))};
  *(double2*)(fwd_ode + 386) = (double2){(33.333333333333336 * (v389 - v357)), (-(33.333333333333336 * v381))};
  *(double2*)(fwd_ode + 388) = (double2){(-(33.333333333333336 * v385)), (-(33.333333333333336 * v389))};
  *(double2*)(fwd_ode + 390) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 392) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 394) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 396) = (double2){fwd_x[417], fwd_x[418]};
  *(double2*)(fwd_ode + 398) = (double2){fwd_x[419], fwd_x[420]};
  *(double2*)(fwd_ode + 400) = (double2){fwd_x[421], fwd_x[422]};
  *(double2*)(fwd_ode + 402) = (double2){fwd_x[423], fwd_x[424]};
  *(double2*)(fwd_ode + 404) = (double2){fwd_x[425], 0.0};
  *(double2*)(fwd_ode + 406) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 408) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 410) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 412) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 414) = (double2){(33.333333333333336 * v393), (33.333333333333336 * v394)};
  *(double2*)(fwd_ode + 416) = (double2){(33.333333333333336 * v395), (33.333333333333336 * (v399 - v393))};
  *(double2*)(fwd_ode + 418) = (double2){(33.333333333333336 * (v400 - v394)), (33.333333333333336 * (v401 - v395))};
  *(double2*)(fwd_ode + 420) = (double2){(33.333333333333336 * (v405 - v399)), (33.333333333333336 * (v406 - v400))};
  *(double2*)(fwd_ode + 422) = (double2){(33.333333333333336 * (v407 - v401)), (33.333333333333336 * (v408 - v405))};
  *(double2*)(fwd_ode + 424) = (double2){(33.333333333333336 * (v409 - v406)), (33.333333333333336 * (v410 - v407))};
  *(double2*)(fwd_ode + 426) = (double2){(-(33.333333333333336 * v408)), (-(33.333333333333336 * v409))};
  *(double2*)(fwd_ode + 428) = (double2){(-(33.333333333333336 * v410)), 0.0};
  *(double2*)(fwd_ode + 430) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 432) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 434) = (double2){0.0, fwd_x[456]};
  *(double2*)(fwd_ode + 436) = (double2){fwd_x[457], fwd_x[458]};
  *(double2*)(fwd_ode + 438) = (double2){fwd_x[459], fwd_x[460]};
  *(double2*)(fwd_ode + 440) = (double2){fwd_x[461], fwd_x[462]};
  *(double2*)(fwd_ode + 442) = (double2){fwd_x[463], fwd_x[464]};
  *(double2*)(fwd_ode + 444) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 446) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 448) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 450) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 452) = (double2){0.0, (33.333333333333336 * v414)};
  *(double2*)(fwd_ode + 454) = (double2){(33.333333333333336 * v415), (33.333333333333336 * v416)};
  *(double2*)(fwd_ode + 456) = (double2){(33.333333333333336 * (v420 - v414)), (33.333333333333336 * (v421 - v415))};
  *(double2*)(fwd_ode + 458) = (double2){(33.333333333333336 * (v422 - v416)), (33.333333333333336 * (v426 - v420))};
  *(double2*)(fwd_ode + 460) = (double2){(33.333333333333336 * (v427 - v421)), (33.333333333333336 * (v428 - v422))};
  *(double2*)(fwd_ode + 462) = (double2){(33.333333333333336 * (v429 - v426)), (33.333333333333336 * (v430 - v427))};
  *(double2*)(fwd_ode + 464) = (double2){(33.333333333333336 * (v431 - v428)), (-(33.333333333333336 * v429))};
  *(double2*)(fwd_ode + 466) = (double2){(-(33.333333333333336 * v430)), (-(33.333333333333336 * v431))};
  *(double2*)(fwd_ode + 468) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 470) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 472) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 474) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 476) = (double2){0.0, fwd_x[498]};
  *(double2*)(fwd_ode + 478) = (double2){fwd_x[499], fwd_x[500]};
  *(double2*)(fwd_ode + 480) = (double2){fwd_x[501], fwd_x[502]};
  *(double2*)(fwd_ode + 482) = (double2){fwd_x[503], fwd_x[504]};
  *(double2*)(fwd_ode + 484) = (double2){fwd_x[505], fwd_x[506]};
  *(double2*)(fwd_ode + 486) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 488) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 490) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 492) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 494) = (double2){0.0, (33.333333333333336 * v435)};
  *(double2*)(fwd_ode + 496) = (double2){(33.333333333333336 * v436), (33.333333333333336 * v437)};
  *(double2*)(fwd_ode + 498) = (double2){(33.333333333333336 * (v441 - v435)), (33.333333333333336 * (v442 - v436))};
  *(double2*)(fwd_ode + 500) = (double2){(33.333333333333336 * (v443 - v437)), (33.333333333333336 * (v453 - v441))};
  *(double2*)(fwd_ode + 502) = (double2){(33.333333333333336 * (v457 - v442)), (33.333333333333336 * (v461 - v443))};
  *(double2*)(fwd_ode + 504) = (double2){(33.333333333333336 * ((((v444 * v475) + (v447 * v478)) + (v450 * v481)) - v453)), (33.333333333333336 * ((((v444 * v482) + (v447 * v483)) + (v450 * v484)) - v457))};
  *(double2*)(fwd_ode + 506) = (double2){(33.333333333333336 * ((((v444 * v485) + (v447 * v486)) + (v450 * v487)) - v461)), 0.0};
  *(double2*)(fwd_ode + 508) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 510) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 512) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 514) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 516) = (double2){fwd_x[537], fwd_x[538]};
  *(double2*)(fwd_ode + 518) = (double2){fwd_x[539], fwd_x[540]};
  *(double2*)(fwd_ode + 520) = (double2){fwd_x[541], fwd_x[542]};
  *(double2*)(fwd_ode + 522) = (double2){fwd_x[543], fwd_x[544]};
  *(double2*)(fwd_ode + 524) = (double2){fwd_x[545], 0.0};
  *(double2*)(fwd_ode + 526) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 528) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 530) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 532) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 534) = (double2){(33.333333333333336 * v491), (33.333333333333336 * v492)};
  *(double2*)(fwd_ode + 536) = (double2){(33.333333333333336 * v493), (33.333333333333336 * (v497 - v491))};
  *(double2*)(fwd_ode + 538) = (double2){(33.333333333333336 * (v498 - v492)), (33.333333333333336 * (v499 - v493))};
  *(double2*)(fwd_ode + 540) = (double2){(33.333333333333336 * (v503 - v497)), (33.333333333333336 * (v504 - v498))};
  *(double2*)(fwd_ode + 542) = (double2){(33.333333333333336 * (v505 - v499)), (33.333333333333336 * ((((v500 * v475) + (v501 * v478)) + (v502 * v481)) - v503))};
  *(double2*)(fwd_ode + 544) = (double2){(33.333333333333336 * ((((v500 * v482) + (v501 * v483)) + (v502 * v484)) - v504)), (33.333333333333336 * ((((v500 * v485) + (v501 * v486)) + (v502 * v487)) - v505))};
  *(double2*)(fwd_ode + 546) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 548) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 550) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 552) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 554) = (double2){0.0, fwd_x[576]};
  *(double2*)(fwd_ode + 556) = (double2){fwd_x[577], fwd_x[578]};
  *(double2*)(fwd_ode + 558) = (double2){fwd_x[579], fwd_x[580]};
  *(double2*)(fwd_ode + 560) = (double2){fwd_x[581], fwd_x[582]};
  *(double2*)(fwd_ode + 562) = (double2){fwd_x[583], fwd_x[584]};
  *(double2*)(fwd_ode + 564) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 566) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 568) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 570) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 572) = (double2){0.0, (33.333333333333336 * v509)};
  *(double2*)(fwd_ode + 574) = (double2){(33.333333333333336 * v510), (33.333333333333336 * v511)};
  *(double2*)(fwd_ode + 576) = (double2){(33.333333333333336 * (v515 - v509)), (33.333333333333336 * (v516 - v510))};
  *(double2*)(fwd_ode + 578) = (double2){(33.333333333333336 * (v517 - v511)), (33.333333333333336 * (v521 - v515))};
  *(double2*)(fwd_ode + 580) = (double2){(33.333333333333336 * (v522 - v516)), (33.333333333333336 * (v523 - v517))};
  *(double2*)(fwd_ode + 582) = (double2){(33.333333333333336 * ((((v518 * v475) + (v519 * v478)) + (v520 * v481)) - v521)), (33.333333333333336 * ((((v518 * v482) + (v519 * v483)) + (v520 * v484)) - v522))};
  *(double2*)(fwd_ode + 584) = (double2){(33.333333333333336 * ((((v518 * v485) + (v519 * v486)) + (v520 * v487)) - v523)), 0.0};
  *(double2*)(fwd_ode + 586) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 588) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 590) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 592) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 594) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 596) = (double2){0.0, fwd_x[618]};
  *(double2*)(fwd_ode + 598) = (double2){fwd_x[619], fwd_x[620]};
  *(double2*)(fwd_ode + 600) = (double2){fwd_x[621], fwd_x[622]};
  *(double2*)(fwd_ode + 602) = (double2){fwd_x[623], 0.0};
  *(double2*)(fwd_ode + 604) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 606) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 608) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 610) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 612) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 614) = (double2){0.0, (33.333333333333336 * v527)};
  *(double2*)(fwd_ode + 616) = (double2){(33.333333333333336 * v528), (33.333333333333336 * v529)};
  *(double2*)(fwd_ode + 618) = (double2){(33.333333333333336 * (v533 - v527)), (33.333333333333336 * (v534 - v528))};
  *(double2*)(fwd_ode + 620) = (double2){(33.333333333333336 * (v535 - v529)), (33.333333333333336 * ((((v530 * v475) + (v531 * v478)) + (v532 * v481)) - v533))};
  *(double2*)(fwd_ode + 622) = (double2){(33.333333333333336 * ((((v530 * v482) + (v531 * v483)) + (v532 * v484)) - v534)), (33.333333333333336 * ((((v530 * v485) + (v531 * v486)) + (v532 * v487)) - v535))};
  *(double2*)(fwd_ode + 624) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 626) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 628) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 630) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 632) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 634) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 636) = (double2){fwd_x[657], fwd_x[658]};
  *(double2*)(fwd_ode + 638) = (double2){fwd_x[659], fwd_x[660]};
  *(double2*)(fwd_ode + 640) = (double2){fwd_x[661], fwd_x[662]};
  *(double2*)(fwd_ode + 642) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 644) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 646) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 648) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 650) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 652) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 654) = (double2){(33.333333333333336 * v539), (33.333333333333336 * v540)};
  *(double2*)(fwd_ode + 656) = (double2){(33.333333333333336 * v541), (33.333333333333336 * (v545 - v539))};
  *(double2*)(fwd_ode + 658) = (double2){(33.333333333333336 * (v546 - v540)), (33.333333333333336 * (v547 - v541))};
  *(double2*)(fwd_ode + 660) = (double2){(33.333333333333336 * ((((v542 * v475) + (v543 * v478)) + (v544 * v481)) - v545)), (33.333333333333336 * ((((v542 * v482) + (v543 * v483)) + (v544 * v484)) - v546))};
  *(double2*)(fwd_ode + 662) = (double2){(33.333333333333336 * ((((v542 * v485) + (v543 * v486)) + (v544 * v487)) - v547)), 0.0};
  *(double2*)(fwd_ode + 664) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 666) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 668) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 670) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 672) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 674) = (double2){0.0, fwd_x[696]};
  *(double2*)(fwd_ode + 676) = (double2){fwd_x[697], fwd_x[698]};
  *(double2*)(fwd_ode + 678) = (double2){fwd_x[699], fwd_x[700]};
  *(double2*)(fwd_ode + 680) = (double2){fwd_x[701], 0.0};
  *(double2*)(fwd_ode + 682) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 684) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 686) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 688) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 690) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 692) = (double2){0.0, (33.333333333333336 * v551)};
  *(double2*)(fwd_ode + 694) = (double2){(33.333333333333336 * v552), (33.333333333333336 * v553)};
  *(double2*)(fwd_ode + 696) = (double2){(33.333333333333336 * (v557 - v551)), (33.333333333333336 * (v558 - v552))};
  *(double2*)(fwd_ode + 698) = (double2){(33.333333333333336 * (v559 - v553)), (33.333333333333336 * ((((v554 * v475) + (v555 * v478)) + (v556 * v481)) - v557))};
  *(double2*)(fwd_ode + 700) = (double2){(33.333333333333336 * ((((v554 * v482) + (v555 * v483)) + (v556 * v484)) - v558)), (33.333333333333336 * ((((v554 * v485) + (v555 * v486)) + (v556 * v487)) - v559))};
  *(double2*)(fwd_ode + 702) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 704) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 706) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 708) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 710) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 712) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 714) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 716) = (double2){0.0, fwd_x[738]};
  *(double2*)(fwd_ode + 718) = (double2){fwd_x[739], fwd_x[740]};
  *(double2*)(fwd_ode + 720) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 722) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 724) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 726) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 728) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 730) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 732) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 734) = (double2){0.0, (33.333333333333336 * v563)};
  *(double2*)(fwd_ode + 736) = (double2){(33.333333333333336 * v564), (33.333333333333336 * v565)};
  *(double2*)(fwd_ode + 738) = (double2){(33.333333333333336 * (((((v560 * v475) + (v561 * v478)) + (v562 * v481)) + (v566 * v568)) - v563)), (33.333333333333336 * (((((v560 * v482) + (v561 * v483)) + (v562 * v484)) + (v566 * v569)) - v564))};
  *(double2*)(fwd_ode + 740) = (double2){(33.333333333333336 * (((((v560 * v485) + (v561 * v486)) + (v562 * v487)) + (v566 * v570)) - v565)), 0.0};
  *(double2*)(fwd_ode + 742) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 744) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 746) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 748) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 750) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 752) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 754) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 756) = (double2){fwd_x[777], fwd_x[778]};
  *(double2*)(fwd_ode + 758) = (double2){fwd_x[779], 0.0};
  *(double2*)(fwd_ode + 760) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 762) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 764) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 766) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 768) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 770) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 772) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 774) = (double2){(33.333333333333336 * v574), (33.333333333333336 * v575)};
  *(double2*)(fwd_ode + 776) = (double2){(33.333333333333336 * v576), (33.333333333333336 * (((((v571 * v475) + (v572 * v478)) + (v573 * v481)) + (v577 * v579)) - v574))};
  *(double2*)(fwd_ode + 778) = (double2){(33.333333333333336 * (((((v571 * v482) + (v572 * v483)) + (v573 * v484)) + (v577 * v580)) - v575)), (33.333333333333336 * (((((v571 * v485) + (v572 * v486)) + (v573 * v487)) + (v577 * v581)) - v576))};
  *(double2*)(fwd_ode + 780) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 782) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 784) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 786) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 788) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 790) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 792) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 794) = (double2){0.0, fwd_x[816]};
  *(double2*)(fwd_ode + 796) = (double2){fwd_x[817], fwd_x[818]};
  *(double2*)(fwd_ode + 798) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 800) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 802) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 804) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 806) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 808) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 810) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 812) = (double2){0.0, (33.333333333333336 * v585)};
  *(double2*)(fwd_ode + 814) = (double2){(33.333333333333336 * v586), (33.333333333333336 * v587)};
  *(double2*)(fwd_ode + 816) = (double2){(33.333333333333336 * (((((v582 * v475) + (v583 * v478)) + (v584 * v481)) + (v588 * v590)) - v585)), (33.333333333333336 * (((((v582 * v482) + (v583 * v483)) + (v584 * v484)) + (v588 * v591)) - v586))};
  *(double2*)(fwd_ode + 818) = (double2){(33.333333333333336 * (((((v582 * v485) + (v583 * v486)) + (v584 * v487)) + (v588 * v592)) - v587)), fwd_x[840]};
  *(double2*)(fwd_ode + 820) = (double2){fwd_x[841], fwd_x[842]};
  *(double2*)(fwd_ode + 822) = (double2){fwd_x[843], fwd_x[844]};
  *(double2*)(fwd_ode + 824) = (double2){fwd_x[845], 0.0};
  *(double2*)(fwd_ode + 826) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 828) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 830) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 832) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 834) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 836) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 838) = (double2){0.0, 0.0};
  double v845 = (v593 * v20);
  fwd_ode[840] = (33.333333333333336 * (v845 - (v593 * v48)));
  double v846 = (v593 * v53);
  fwd_ode[841] = (33.333333333333336 * (v846 - (v593 * v60)));
  double v847 = (v593 * v63);
  *(double2*)(fwd_ode + 842) = (double2){(33.333333333333336 * (v847 - (v593 * v70))), (-(33.333333333333336 * v845))};
  *(double2*)(fwd_ode + 844) = (double2){(-(33.333333333333336 * v846)), (-(33.333333333333336 * v847))};
  *(double2*)(fwd_ode + 846) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 848) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 850) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 852) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 854) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 856) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 858) = (double2){fwd_x[879], fwd_x[880]};
  *(double2*)(fwd_ode + 860) = (double2){fwd_x[881], fwd_x[882]};
  *(double2*)(fwd_ode + 862) = (double2){fwd_x[883], fwd_x[884]};
  *(double2*)(fwd_ode + 864) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 866) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 868) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 870) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 872) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 874) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 876) = (double2){0.0, 0.0};
  fwd_ode[878] = 0.0;
  double v848 = (v594 * v24);
  fwd_ode[879] = (33.333333333333336 * (v848 - (v594 * v50)));
  double v849 = (v594 * v54);
  fwd_ode[880] = (33.333333333333336 * (v849 - (v594 * v61)));
  double v850 = (v594 * v64);
  *(double2*)(fwd_ode + 881) = (double2){(33.333333333333336 * (v850 - (v594 * v71))), (-(33.333333333333336 * v848))};
  *(double2*)(fwd_ode + 883) = (double2){(-(33.333333333333336 * v849)), (-(33.333333333333336 * v850))};
  *(double2*)(fwd_ode + 885) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 887) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 889) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 891) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 893) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 895) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 897) = (double2){fwd_x[918], fwd_x[919]};
  *(double2*)(fwd_ode + 899) = (double2){fwd_x[920], fwd_x[921]};
  *(double2*)(fwd_ode + 901) = (double2){fwd_x[922], fwd_x[923]};
  *(double2*)(fwd_ode + 903) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 905) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 907) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 909) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 911) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 913) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 915) = (double2){0.0, 0.0};
  fwd_ode[917] = 0.0;
  double v851 = (v595 * v28);
  fwd_ode[918] = (33.333333333333336 * (v851 - (v595 * v52)));
  double v852 = (v595 * v55);
  fwd_ode[919] = (33.333333333333336 * (v852 - (v595 * v62)));
  double v853 = (v595 * v65);
  *(double2*)(fwd_ode + 920) = (double2){(33.333333333333336 * (v853 - (v595 * v72))), (-(33.333333333333336 * v851))};
  *(double2*)(fwd_ode + 922) = (double2){(-(33.333333333333336 * v852)), (-(33.333333333333336 * v853))};
  *(double2*)(fwd_ode + 924) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 926) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 928) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 930) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 932) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 934) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 936) = (double2){fwd_x[957], fwd_x[958]};
  *(double2*)(fwd_ode + 938) = (double2){fwd_x[959], fwd_x[960]};
  *(double2*)(fwd_ode + 940) = (double2){fwd_x[961], fwd_x[962]};
  *(double2*)(fwd_ode + 942) = (double2){fwd_x[963], fwd_x[964]};
  *(double2*)(fwd_ode + 944) = (double2){fwd_x[965], 0.0};
  *(double2*)(fwd_ode + 946) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 948) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 950) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 952) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 954) = (double2){0.0, 0.0};
  fwd_ode[956] = 0.0;
  double v854 = (v596 * v31);
  fwd_ode[957] = (33.333333333333336 * v854);
  double v855 = (v596 * v56);
  fwd_ode[958] = (33.333333333333336 * v855);
  double v856 = (v596 * v66);
  fwd_ode[959] = (33.333333333333336 * v856);
  double v857 = (v596 * v89);
  fwd_ode[960] = (33.333333333333336 * (v857 - v854));
  double v858 = (v596 * v97);
  fwd_ode[961] = (33.333333333333336 * (v858 - v855));
  double v859 = (v596 * v101);
  *(double2*)(fwd_ode + 962) = (double2){(33.333333333333336 * (v859 - v856)), (-(33.333333333333336 * v857))};
  *(double2*)(fwd_ode + 964) = (double2){(-(33.333333333333336 * v858)), (-(33.333333333333336 * v859))};
  *(double2*)(fwd_ode + 966) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 968) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 970) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 972) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 974) = (double2){0.0, fwd_x[996]};
  *(double2*)(fwd_ode + 976) = (double2){fwd_x[997], fwd_x[998]};
  *(double2*)(fwd_ode + 978) = (double2){fwd_x[999], fwd_x[1000]};
  *(double2*)(fwd_ode + 980) = (double2){fwd_x[1001], fwd_x[1002]};
  *(double2*)(fwd_ode + 982) = (double2){fwd_x[1003], fwd_x[1004]};
  *(double2*)(fwd_ode + 984) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 986) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 988) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 990) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 992) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 994) = (double2){0.0, 0.0};
  double v860 = (v597 * v34);
  fwd_ode[996] = (33.333333333333336 * v860);
  double v861 = (v597 * v57);
  fwd_ode[997] = (33.333333333333336 * v861);
  double v862 = (v597 * v67);
  fwd_ode[998] = (33.333333333333336 * v862);
  double v863 = (v597 * v92);
  fwd_ode[999] = (33.333333333333336 * (v863 - v860));
  double v864 = (v597 * v98);
  fwd_ode[1000] = (33.333333333333336 * (v864 - v861));
  double v865 = (v597 * v102);
  *(double2*)(fwd_ode + 1001) = (double2){(33.333333333333336 * (v865 - v862)), (-(33.333333333333336 * v863))};
  *(double2*)(fwd_ode + 1003) = (double2){(-(33.333333333333336 * v864)), (-(33.333333333333336 * v865))};
  *(double2*)(fwd_ode + 1005) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1007) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1009) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1011) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1013) = (double2){0.0, fwd_x[1035]};
  *(double2*)(fwd_ode + 1015) = (double2){fwd_x[1036], fwd_x[1037]};
  *(double2*)(fwd_ode + 1017) = (double2){fwd_x[1038], fwd_x[1039]};
  *(double2*)(fwd_ode + 1019) = (double2){fwd_x[1040], fwd_x[1041]};
  *(double2*)(fwd_ode + 1021) = (double2){fwd_x[1042], fwd_x[1043]};
  *(double2*)(fwd_ode + 1023) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1025) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1027) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1029) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1031) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1033) = (double2){0.0, 0.0};
  double v866 = (v598 * v37);
  fwd_ode[1035] = (33.333333333333336 * v866);
  double v867 = (v598 * v58);
  fwd_ode[1036] = (33.333333333333336 * v867);
  double v868 = (v598 * v68);
  fwd_ode[1037] = (33.333333333333336 * v868);
  double v869 = (v598 * v95);
  fwd_ode[1038] = (33.333333333333336 * (v869 - v866));
  double v870 = (v598 * v99);
  fwd_ode[1039] = (33.333333333333336 * (v870 - v867));
  double v871 = (v598 * v103);
  *(double2*)(fwd_ode + 1040) = (double2){(33.333333333333336 * (v871 - v868)), (-(33.333333333333336 * v869))};
  *(double2*)(fwd_ode + 1042) = (double2){(-(33.333333333333336 * v870)), (-(33.333333333333336 * v871))};
  *(double2*)(fwd_ode + 1044) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1046) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1048) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1050) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1052) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1054) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1056) = (double2){fwd_x[1077], fwd_x[1078]};
  *(double2*)(fwd_ode + 1058) = (double2){fwd_x[1079], fwd_x[1080]};
  *(double2*)(fwd_ode + 1060) = (double2){fwd_x[1081], fwd_x[1082]};
  *(double2*)(fwd_ode + 1062) = (double2){fwd_x[1083], fwd_x[1084]};
  *(double2*)(fwd_ode + 1064) = (double2){fwd_x[1085], 0.0};
  *(double2*)(fwd_ode + 1066) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1068) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1070) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1072) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1074) = (double2){0.0, 0.0};
  fwd_ode[1076] = 0.0;
  double v872 = (v599 * v140);
  fwd_ode[1077] = (33.333333333333336 * v872);
  double v873 = (v599 * v148);
  fwd_ode[1078] = (33.333333333333336 * v873);
  double v874 = (v599 * v152);
  fwd_ode[1079] = (33.333333333333336 * v874);
  double v875 = (v599 * v172);
  fwd_ode[1080] = (33.333333333333336 * (v875 - v872));
  double v876 = (v599 * v180);
  fwd_ode[1081] = (33.333333333333336 * (v876 - v873));
  double v877 = (v599 * v184);
  *(double2*)(fwd_ode + 1082) = (double2){(33.333333333333336 * (v877 - v874)), (-(33.333333333333336 * v875))};
  *(double2*)(fwd_ode + 1084) = (double2){(-(33.333333333333336 * v876)), (-(33.333333333333336 * v877))};
  *(double2*)(fwd_ode + 1086) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1088) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1090) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1092) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1094) = (double2){0.0, fwd_x[1116]};
  *(double2*)(fwd_ode + 1096) = (double2){fwd_x[1117], fwd_x[1118]};
  *(double2*)(fwd_ode + 1098) = (double2){fwd_x[1119], fwd_x[1120]};
  *(double2*)(fwd_ode + 1100) = (double2){fwd_x[1121], fwd_x[1122]};
  *(double2*)(fwd_ode + 1102) = (double2){fwd_x[1123], fwd_x[1124]};
  *(double2*)(fwd_ode + 1104) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1106) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1108) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1110) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1112) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1114) = (double2){0.0, 0.0};
  double v878 = (v600 * v143);
  fwd_ode[1116] = (33.333333333333336 * v878);
  double v879 = (v600 * v149);
  fwd_ode[1117] = (33.333333333333336 * v879);
  double v880 = (v600 * v153);
  fwd_ode[1118] = (33.333333333333336 * v880);
  double v881 = (v600 * v175);
  fwd_ode[1119] = (33.333333333333336 * (v881 - v878));
  double v882 = (v600 * v181);
  fwd_ode[1120] = (33.333333333333336 * (v882 - v879));
  double v883 = (v600 * v185);
  *(double2*)(fwd_ode + 1121) = (double2){(33.333333333333336 * (v883 - v880)), (-(33.333333333333336 * v881))};
  *(double2*)(fwd_ode + 1123) = (double2){(-(33.333333333333336 * v882)), (-(33.333333333333336 * v883))};
  *(double2*)(fwd_ode + 1125) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1127) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1129) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1131) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1133) = (double2){0.0, fwd_x[1155]};
  *(double2*)(fwd_ode + 1135) = (double2){fwd_x[1156], fwd_x[1157]};
  *(double2*)(fwd_ode + 1137) = (double2){fwd_x[1158], fwd_x[1159]};
  *(double2*)(fwd_ode + 1139) = (double2){fwd_x[1160], fwd_x[1161]};
  *(double2*)(fwd_ode + 1141) = (double2){fwd_x[1162], fwd_x[1163]};
  *(double2*)(fwd_ode + 1143) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1145) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1147) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1149) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1151) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1153) = (double2){0.0, 0.0};
  double v884 = (v601 * v146);
  fwd_ode[1155] = (33.333333333333336 * v884);
  double v885 = (v601 * v150);
  fwd_ode[1156] = (33.333333333333336 * v885);
  double v886 = (v601 * v154);
  fwd_ode[1157] = (33.333333333333336 * v886);
  double v887 = (v601 * v178);
  fwd_ode[1158] = (33.333333333333336 * (v887 - v884));
  double v888 = (v601 * v182);
  fwd_ode[1159] = (33.333333333333336 * (v888 - v885));
  double v889 = (v601 * v186);
  *(double2*)(fwd_ode + 1160) = (double2){(33.333333333333336 * (v889 - v886)), (-(33.333333333333336 * v887))};
  *(double2*)(fwd_ode + 1162) = (double2){(-(33.333333333333336 * v888)), (-(33.333333333333336 * v889))};
  *(double2*)(fwd_ode + 1164) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1166) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1168) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1170) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1172) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1174) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1176) = (double2){fwd_x[1197], fwd_x[1198]};
  *(double2*)(fwd_ode + 1178) = (double2){fwd_x[1199], fwd_x[1200]};
  *(double2*)(fwd_ode + 1180) = (double2){fwd_x[1201], fwd_x[1202]};
  *(double2*)(fwd_ode + 1182) = (double2){fwd_x[1203], fwd_x[1204]};
  *(double2*)(fwd_ode + 1184) = (double2){fwd_x[1205], 0.0};
  *(double2*)(fwd_ode + 1186) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1188) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1190) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1192) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1194) = (double2){0.0, 0.0};
  fwd_ode[1196] = 0.0;
  double v890 = (v602 * v238);
  fwd_ode[1197] = (33.333333333333336 * v890);
  double v891 = (v602 * v246);
  fwd_ode[1198] = (33.333333333333336 * v891);
  double v892 = (v602 * v250);
  fwd_ode[1199] = (33.333333333333336 * v892);
  double v893 = (v602 * v270);
  fwd_ode[1200] = (33.333333333333336 * (v893 - v890));
  double v894 = (v602 * v278);
  fwd_ode[1201] = (33.333333333333336 * (v894 - v891));
  double v895 = (v602 * v282);
  *(double2*)(fwd_ode + 1202) = (double2){(33.333333333333336 * (v895 - v892)), (-(33.333333333333336 * v893))};
  *(double2*)(fwd_ode + 1204) = (double2){(-(33.333333333333336 * v894)), (-(33.333333333333336 * v895))};
  *(double2*)(fwd_ode + 1206) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1208) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1210) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1212) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1214) = (double2){0.0, fwd_x[1236]};
  *(double2*)(fwd_ode + 1216) = (double2){fwd_x[1237], fwd_x[1238]};
  *(double2*)(fwd_ode + 1218) = (double2){fwd_x[1239], fwd_x[1240]};
  *(double2*)(fwd_ode + 1220) = (double2){fwd_x[1241], fwd_x[1242]};
  *(double2*)(fwd_ode + 1222) = (double2){fwd_x[1243], fwd_x[1244]};
  *(double2*)(fwd_ode + 1224) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1226) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1228) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1230) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1232) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1234) = (double2){0.0, 0.0};
  double v896 = (v603 * v241);
  fwd_ode[1236] = (33.333333333333336 * v896);
  double v897 = (v603 * v247);
  fwd_ode[1237] = (33.333333333333336 * v897);
  double v898 = (v603 * v251);
  fwd_ode[1238] = (33.333333333333336 * v898);
  double v899 = (v603 * v273);
  fwd_ode[1239] = (33.333333333333336 * (v899 - v896));
  double v900 = (v603 * v279);
  fwd_ode[1240] = (33.333333333333336 * (v900 - v897));
  double v901 = (v603 * v283);
  *(double2*)(fwd_ode + 1241) = (double2){(33.333333333333336 * (v901 - v898)), (-(33.333333333333336 * v899))};
  *(double2*)(fwd_ode + 1243) = (double2){(-(33.333333333333336 * v900)), (-(33.333333333333336 * v901))};
  *(double2*)(fwd_ode + 1245) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1247) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1249) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1251) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1253) = (double2){0.0, fwd_x[1275]};
  *(double2*)(fwd_ode + 1255) = (double2){fwd_x[1276], fwd_x[1277]};
  *(double2*)(fwd_ode + 1257) = (double2){fwd_x[1278], fwd_x[1279]};
  *(double2*)(fwd_ode + 1259) = (double2){fwd_x[1280], fwd_x[1281]};
  *(double2*)(fwd_ode + 1261) = (double2){fwd_x[1282], fwd_x[1283]};
  *(double2*)(fwd_ode + 1263) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1265) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1267) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1269) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1271) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1273) = (double2){0.0, 0.0};
  double v902 = (v604 * v244);
  fwd_ode[1275] = (33.333333333333336 * v902);
  double v903 = (v604 * v248);
  fwd_ode[1276] = (33.333333333333336 * v903);
  double v904 = (v604 * v252);
  fwd_ode[1277] = (33.333333333333336 * v904);
  double v905 = (v604 * v276);
  fwd_ode[1278] = (33.333333333333336 * (v905 - v902));
  double v906 = (v604 * v280);
  fwd_ode[1279] = (33.333333333333336 * (v906 - v903));
  double v907 = (v604 * v284);
  *(double2*)(fwd_ode + 1280) = (double2){(33.333333333333336 * (v907 - v904)), (-(33.333333333333336 * v905))};
  *(double2*)(fwd_ode + 1282) = (double2){(-(33.333333333333336 * v906)), (-(33.333333333333336 * v907))};
  *(double2*)(fwd_ode + 1284) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1286) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1288) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1290) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1292) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1294) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1296) = (double2){fwd_x[1317], fwd_x[1318]};
  *(double2*)(fwd_ode + 1298) = (double2){fwd_x[1319], fwd_x[1320]};
  *(double2*)(fwd_ode + 1300) = (double2){fwd_x[1321], fwd_x[1322]};
  *(double2*)(fwd_ode + 1302) = (double2){fwd_x[1323], fwd_x[1324]};
  *(double2*)(fwd_ode + 1304) = (double2){fwd_x[1325], 0.0};
  *(double2*)(fwd_ode + 1306) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1308) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1310) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1312) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1314) = (double2){0.0, 0.0};
  fwd_ode[1316] = 0.0;
  double v908 = (v605 * v342);
  fwd_ode[1317] = (33.333333333333336 * v908);
  double v909 = (v605 * v350);
  fwd_ode[1318] = (33.333333333333336 * v909);
  double v910 = (v605 * v354);
  fwd_ode[1319] = (33.333333333333336 * v910);
  double v911 = (v605 * v374);
  fwd_ode[1320] = (33.333333333333336 * (v911 - v908));
  double v912 = (v605 * v382);
  fwd_ode[1321] = (33.333333333333336 * (v912 - v909));
  double v913 = (v605 * v386);
  *(double2*)(fwd_ode + 1322) = (double2){(33.333333333333336 * (v913 - v910)), (-(33.333333333333336 * v911))};
  *(double2*)(fwd_ode + 1324) = (double2){(-(33.333333333333336 * v912)), (-(33.333333333333336 * v913))};
  *(double2*)(fwd_ode + 1326) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1328) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1330) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1332) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1334) = (double2){0.0, fwd_x[1356]};
  *(double2*)(fwd_ode + 1336) = (double2){fwd_x[1357], fwd_x[1358]};
  *(double2*)(fwd_ode + 1338) = (double2){fwd_x[1359], fwd_x[1360]};
  *(double2*)(fwd_ode + 1340) = (double2){fwd_x[1361], fwd_x[1362]};
  *(double2*)(fwd_ode + 1342) = (double2){fwd_x[1363], fwd_x[1364]};
  *(double2*)(fwd_ode + 1344) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1346) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1348) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1350) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1352) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1354) = (double2){0.0, 0.0};
  double v914 = (v606 * v345);
  fwd_ode[1356] = (33.333333333333336 * v914);
  double v915 = (v606 * v351);
  fwd_ode[1357] = (33.333333333333336 * v915);
  double v916 = (v606 * v355);
  fwd_ode[1358] = (33.333333333333336 * v916);
  double v917 = (v606 * v377);
  fwd_ode[1359] = (33.333333333333336 * (v917 - v914));
  double v918 = (v606 * v383);
  fwd_ode[1360] = (33.333333333333336 * (v918 - v915));
  double v919 = (v606 * v387);
  *(double2*)(fwd_ode + 1361) = (double2){(33.333333333333336 * (v919 - v916)), (-(33.333333333333336 * v917))};
  *(double2*)(fwd_ode + 1363) = (double2){(-(33.333333333333336 * v918)), (-(33.333333333333336 * v919))};
  *(double2*)(fwd_ode + 1365) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1367) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1369) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1371) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1373) = (double2){0.0, fwd_x[1395]};
  *(double2*)(fwd_ode + 1375) = (double2){fwd_x[1396], fwd_x[1397]};
  *(double2*)(fwd_ode + 1377) = (double2){fwd_x[1398], fwd_x[1399]};
  *(double2*)(fwd_ode + 1379) = (double2){fwd_x[1400], fwd_x[1401]};
  *(double2*)(fwd_ode + 1381) = (double2){fwd_x[1402], fwd_x[1403]};
  *(double2*)(fwd_ode + 1383) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1385) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1387) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1389) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1391) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1393) = (double2){0.0, 0.0};
  double v920 = (v607 * v348);
  fwd_ode[1395] = (33.333333333333336 * v920);
  double v921 = (v607 * v352);
  fwd_ode[1396] = (33.333333333333336 * v921);
  double v922 = (v607 * v356);
  fwd_ode[1397] = (33.333333333333336 * v922);
  double v923 = (v607 * v380);
  fwd_ode[1398] = (33.333333333333336 * (v923 - v920));
  double v924 = (v607 * v384);
  fwd_ode[1399] = (33.333333333333336 * (v924 - v921));
  double v925 = (v607 * v388);
  *(double2*)(fwd_ode + 1400) = (double2){(33.333333333333336 * (v925 - v922)), (-(33.333333333333336 * v923))};
  *(double2*)(fwd_ode + 1402) = (double2){(-(33.333333333333336 * v924)), (-(33.333333333333336 * v925))};
  *(double2*)(fwd_ode + 1404) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1406) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1408) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1410) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1412) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1414) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1416) = (double2){fwd_x[1437], fwd_x[1438]};
  *(double2*)(fwd_ode + 1418) = (double2){fwd_x[1439], fwd_x[1440]};
  *(double2*)(fwd_ode + 1420) = (double2){fwd_x[1441], fwd_x[1442]};
  *(double2*)(fwd_ode + 1422) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1424) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1426) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1428) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1430) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1432) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1434) = (double2){0.0, 0.0};
  fwd_ode[1436] = 0.0;
  double v926 = (v608 * v446);
  fwd_ode[1437] = (33.333333333333336 * v926);
  double v927 = (v608 * v454);
  fwd_ode[1438] = (33.333333333333336 * v927);
  double v928 = (v608 * v458);
  *(double2*)(fwd_ode + 1439) = (double2){(33.333333333333336 * v928), (33.333333333333336 * ((v608 * v475) - v926))};
  *(double2*)(fwd_ode + 1441) = (double2){(33.333333333333336 * ((v608 * v482) - v927)), (33.333333333333336 * ((v608 * v485) - v928))};
  *(double2*)(fwd_ode + 1443) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1445) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1447) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1449) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1451) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1453) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1455) = (double2){fwd_x[1476], fwd_x[1477]};
  *(double2*)(fwd_ode + 1457) = (double2){fwd_x[1478], fwd_x[1479]};
  *(double2*)(fwd_ode + 1459) = (double2){fwd_x[1480], fwd_x[1481]};
  *(double2*)(fwd_ode + 1461) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1463) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1465) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1467) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1469) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1471) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1473) = (double2){0.0, 0.0};
  fwd_ode[1475] = 0.0;
  double v929 = (v609 * v449);
  fwd_ode[1476] = (33.333333333333336 * v929);
  double v930 = (v609 * v455);
  fwd_ode[1477] = (33.333333333333336 * v930);
  double v931 = (v609 * v459);
  *(double2*)(fwd_ode + 1478) = (double2){(33.333333333333336 * v931), (33.333333333333336 * ((v609 * v478) - v929))};
  *(double2*)(fwd_ode + 1480) = (double2){(33.333333333333336 * ((v609 * v483) - v930)), (33.333333333333336 * ((v609 * v486) - v931))};
  *(double2*)(fwd_ode + 1482) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1484) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1486) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1488) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1490) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1492) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1494) = (double2){fwd_x[1515], fwd_x[1516]};
  *(double2*)(fwd_ode + 1496) = (double2){fwd_x[1517], fwd_x[1518]};
  *(double2*)(fwd_ode + 1498) = (double2){fwd_x[1519], fwd_x[1520]};
  *(double2*)(fwd_ode + 1500) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1502) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1504) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1506) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1508) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1510) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1512) = (double2){0.0, 0.0};
  fwd_ode[1514] = 0.0;
  double v932 = (v610 * v452);
  fwd_ode[1515] = (33.333333333333336 * v932);
  double v933 = (v610 * v456);
  fwd_ode[1516] = (33.333333333333336 * v933);
  double v934 = (v610 * v460);
  *(double2*)(fwd_ode + 1517) = (double2){(33.333333333333336 * v934), (33.333333333333336 * ((v610 * v481) - v932))};
  *(double2*)(fwd_ode + 1519) = (double2){(33.333333333333336 * ((v610 * v484) - v933)), (33.333333333333336 * ((v610 * v487) - v934))};
  *(double2*)(fwd_ode + 1521) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1523) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1525) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1527) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1529) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1531) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1533) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1535) = (double2){0.0, fwd_x[1557]};
  *(double2*)(fwd_ode + 1537) = (double2){fwd_x[1558], fwd_x[1559]};
  *(double2*)(fwd_ode + 1539) = (double2){1.0, 0.0};
  *(double2*)(fwd_ode + 1541) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1543) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1545) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1547) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1549) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1551) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1553) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1555) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1557) = (double2){(33.333333333333336 * (v611 * v568)), (33.333333333333336 * (v611 * v569))};
  *(double2*)(fwd_ode + 1559) = (double2){(33.333333333333336 * (v611 * v570)), 0.0};
  *(double2*)(fwd_ode + 1561) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1563) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1565) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1567) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1569) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1571) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1573) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1575) = (double2){fwd_x[1596], fwd_x[1597]};
  *(double2*)(fwd_ode + 1577) = (double2){fwd_x[1598], 0.0};
  *(double2*)(fwd_ode + 1579) = (double2){1.0, 0.0};
  *(double2*)(fwd_ode + 1581) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1583) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1585) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1587) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1589) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1591) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1593) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1595) = (double2){0.0, (33.333333333333336 * (v612 * v579))};
  *(double2*)(fwd_ode + 1597) = (double2){(33.333333333333336 * (v612 * v580)), (33.333333333333336 * (v612 * v581))};
  *(double2*)(fwd_ode + 1599) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1601) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1603) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1605) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1607) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1609) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1611) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1613) = (double2){0.0, fwd_x[1635]};
  *(double2*)(fwd_ode + 1615) = (double2){fwd_x[1636], fwd_x[1637]};
  *(double2*)(fwd_ode + 1617) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1619) = (double2){1.0, 0.0};
  *(double2*)(fwd_ode + 1621) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1623) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1625) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1627) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1629) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1631) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1633) = (double2){0.0, 0.0};
  *(double2*)(fwd_ode + 1635) = (double2){(33.333333333333336 * (v613 * v590)), (33.333333333333336 * (v613 * v591))};
  fwd_ode[1637] = (33.333333333333336 * (v613 * v592));
}

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const double* s0, double* t372) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 2.0;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec_st(&t372[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, const double* lam_f, double* t489) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = lam_f[0];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&t489[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, const uint8_t* k491, double* s0, const double* t489, int64_t i_t490_blk, int64_t i_t490_dir) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = ((i_t490_blk * 8) + ((i + k) < 7 ? (i + k) : 7));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&t489[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = t489[v0[k]];
  lanes_8_8_8_8_vec_i64 kb;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) kb[k] = ((i + k) < 7 ? (i + k) : 7);
  lanes_8_8_8_8_vec_i64 kw = (lanes_8_8_8_8_vec_i64){} + (int64_t)(k491[((i_t490_dir * 3) + i_t490_blk)]);
  lanes_8_8_8_8_vec_i64 kh = ((kw >> kb) & 1) == 1;
  lanes_8_8_8_8_vec_st(&s0[(((i_t490_dir * 18) + v0[0])) + 0], ((lanes_8_8_8_8_vec)(((lanes_8_8_8_8_vec_i64)l) & kh)), n);
}
static inline __attribute__((always_inline)) void lanes_4(long long i, long long n, const double* s0, double* s1) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 2.0;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 755 ? (i + k) : 755)];
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_5(long long i, long long n, const double* s0, double* s2) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 2.0;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_6(long long i, long long n, double* t499) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&t499[(i) + 0], b, n);
}
static inline void paper_chain_M6_stages_stage_hess_hoist_1_raw(const double* lam_f, double* t369, double* t372, double* t489, double* t494, double* t499, double* SCALY_W_f64) {
  double* s0 = SCALY_W_f64;
  static const uint8_t k371[42] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4};
  static const uint8_t k491[126] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 4, 0, 0, 8, 0, 0, 16, 0, 0, 32, 0, 0, 64, 0, 0, 128, 0, 0, 0, 1, 0, 0, 2, 0, 0, 4, 0, 0, 8, 0, 0, 16, 0, 0, 32, 0, 0, 64, 0, 0, 128, 0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  double* s1 = (SCALY_W_f64 + 1640);
  double s2[126];
  static const uint8_t k496[42] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  s0[0] = (lam_f[0] * 0.01);
  for (long long i_t369 = 0; i_t369 < 3; ++i_t369) {
    t369[i_t369] = s0[0];
  }
  for (long long i_t370_dir = 0; i_t370_dir < 42; ++i_t370_dir) {
    for (long long i_t370_tail = 0; i_t370_tail < 3; ++i_t370_tail) {
      s0[((i_t370_dir * 3) + i_t370_tail)] = (((((int64_t)(k371[i_t370_dir])) >> (i_t370_tail)) & 1) ? t369[i_t370_tail] : 0.0);
    }
  }
  for (long long i_t372_start = 0; i_t372_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t372_start += SCALY_WIDTH_8_8_8_8) {
    lanes_1(i_t372_start, SCALY_WIDTH_8_8_8_8, s0, t372);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_1(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s0, t372);
#endif
  for (long long i_t489_start = 0; i_t489_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t489_start += SCALY_WIDTH_8_8_8_8) {
    lanes_2(i_t489_start, SCALY_WIDTH_8_8_8_8, lam_f, t489);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_2(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, lam_f, t489);
#endif
  for (long long i_t490_dir = 0; i_t490_dir < 42; ++i_t490_dir) {
    for (long long i_t490_blk = 0; i_t490_blk < 2; ++i_t490_blk) {
      for (long long i_t490_bit_start = 0; i_t490_bit_start <= 8 - SCALY_WIDTH_8_8_8_8; i_t490_bit_start += SCALY_WIDTH_8_8_8_8) {
        lanes_3(i_t490_bit_start, SCALY_WIDTH_8_8_8_8, k491, s0, t489, i_t490_blk, i_t490_dir);
      }
#if (8 % SCALY_WIDTH_8_8_8_8) != 0
      lanes_3(8 - 8 % SCALY_WIDTH_8_8_8_8, 8 % SCALY_WIDTH_8_8_8_8, k491, s0, t489, i_t490_blk, i_t490_dir);
#endif
    }
    for (long long i_t490_tail = 0; i_t490_tail < 2; ++i_t490_tail) {
      int64_t v1 = (16 + i_t490_tail);
      s0[((i_t490_dir * 18) + v1)] = (((((int64_t)(k491[((i_t490_dir * 3) + 2)])) >> (i_t490_tail)) & 1) ? t489[v1] : 0.0);
    }
  }
  for (long long i_t492_start = 0; i_t492_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t492_start += SCALY_WIDTH_8_8_8_8) {
    lanes_4(i_t492_start, SCALY_WIDTH_8_8_8_8, s0, s1);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_4(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s0, s1);
#endif
  s2[0] = (lam_f[0] * 25.0);
  for (long long i_t494 = 0; i_t494 < 3; ++i_t494) {
    t494[i_t494] = s2[0];
  }
  for (long long i_t495_dir = 0; i_t495_dir < 42; ++i_t495_dir) {
    for (long long i_t495_tail = 0; i_t495_tail < 3; ++i_t495_tail) {
      s0[((i_t495_dir * 3) + i_t495_tail)] = (((((int64_t)(k496[i_t495_dir])) >> (i_t495_tail)) & 1) ? t494[i_t495_tail] : 0.0);
    }
  }
  for (long long i_t497_start = 0; i_t497_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t497_start += SCALY_WIDTH_8_8_8_8) {
    lanes_5(i_t497_start, SCALY_WIDTH_8_8_8_8, s0, s2);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_5(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s0, s2);
#endif
  for (long long z_t498 = 0; z_t498 < 126; ++z_t498) {
    s0[((18 + ((z_t498 / 3) * 36)) + z_t498)] = 0.0;
  }
  for (long long i_t498 = 0; i_t498 < 756; ++i_t498) {
    s0[((21 + ((i_t498 / 18) * 21)) + i_t498)] = s1[i_t498];
  }
  for (long long i_t498_2 = 0; i_t498_2 < 126; ++i_t498_2) {
    int64_t v2 = ((18 + ((i_t498_2 / 3) * 36)) + i_t498_2);
    s0[v2] = (s0[v2] + s2[i_t498_2]);
  }
  for (long long z_t499_start = 0; z_t499_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t499_start += SCALY_WIDTH_8_8_8_8) {
    lanes_6(z_t499_start, SCALY_WIDTH_8_8_8_8, t499);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_6(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, t499);
#endif
  for (long long i_t499 = 0; i_t499 < 882; ++i_t499) {
    int64_t v3 = ((18 + ((i_t499 / 21) * 18)) + i_t499);
    t499[v3] = s0[v3];
  }
}

static inline __attribute__((always_inline)) void lanes_7(long long i, long long n, const double* lam_g, double* s6) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&lam_g[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = lam_g[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.013333333333333334;
  lanes_8_8_8_8_vec_st(&s6[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_8(long long i, long long n, const double* s6, double* s7) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s6[(21 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s6[(21 + ((i + k) < 17 ? (i + k) : 17))];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 33.333333333333336;
  lanes_8_8_8_8_vec_st(&s7[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_9(long long i, long long n, double* s8) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s8[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_10(long long i, long long n, const double* s7, double* s8) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s7[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s7[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s8[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_11(long long i, long long n, const double* s7, double* s8) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s8[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s8[v0[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s7[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s7[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s8[(v0[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_12(long long i, long long n, double* s12) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s12[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_13(long long i, long long n, const double* s3, double* s32) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s3[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s3[((i + k) < 20 ? (i + k) : 20)];
  lanes_8_8_8_8_vec_st(&s32[((3 + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_14(long long i, long long n, const double* s40, double* s41) {
  int64_t v34[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v34[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s40[(((v34[k] / 3) * 3) + v34[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s41[(v34[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_15(long long i, long long n, const double* s40, double* s41) {
  int64_t v35[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v35[k] = (3 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s41[v35[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s41[v35[k]];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s40[((3 + ((((i + k) < 20 ? (i + k) : 20) / 3) * 3)) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s41[(v35[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_16(long long i, long long n, double* s42) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s42[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_17(long long i, long long n, const double* s41, double* s42) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s41[(3 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s41[(3 + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s42[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_18(long long i, long long n, double* s42, const double* s6) {
  int64_t v36[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v36[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s42[v36[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s42[v36[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s6[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s6[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s42[(v36[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_19(long long i, long long n, double* s43, const double* s6) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s6[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s6[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 2.0;
  lanes_8_8_8_8_vec_st(&s43[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_20(long long i, long long n, const double* s42, const double* s43, double* s44) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s42[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s42[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.080000000000000002;
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s43[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s43[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec_st(&s44[(i) + 0], ((l * b) + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_21(long long i, long long n, const double* s44, double* s45) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s44[(21 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s44[(21 + ((i + k) < 17 ? (i + k) : 17))];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 33.333333333333336;
  lanes_8_8_8_8_vec_st(&s45[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_22(long long i, long long n, double* s46) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s46[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_23(long long i, long long n, const double* s45, double* s46) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s45[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s45[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s46[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_24(long long i, long long n, const double* s45, double* s46) {
  int64_t v37[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v37[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s46[v37[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s46[v37[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s45[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s45[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s46[(v37[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_25(long long i, long long n, double* s50) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s50[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_26(long long i, long long n, double* s12) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s12[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_27(long long i, long long n, const double* s1, double* s50) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[((i + k) < 20 ? (i + k) : 20)];
  lanes_8_8_8_8_vec_st(&s50[((3 + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_28(long long i, long long n, const double* s70, double* s82) {
  int64_t v70[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v70[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s70[(((v70[k] / 3) * 3) + v70[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s82[(v70[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_29(long long i, long long n, const double* s70, double* s82) {
  int64_t v71[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v71[k] = (3 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s82[v71[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s82[v71[k]];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s70[((3 + ((((i + k) < 20 ? (i + k) : 20) / 3) * 3)) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s82[(v71[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_30(long long i, long long n, double* s83) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s83[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_31(long long i, long long n, const double* s82, double* s83) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s82[(3 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s82[(3 + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s83[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_32(long long i, long long n, const double* s44, double* s83) {
  int64_t v72[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v72[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s83[v72[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s83[v72[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s44[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s44[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s83[(v72[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_33(long long i, long long n, const double* s43, const double* s83, double* s84) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s83[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s83[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s43[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s43[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec_st(&s84[(i) + 0], ((l * b) + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_34(long long i, long long n, const double* s84, double* s85) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s84[(21 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s84[(21 + ((i + k) < 17 ? (i + k) : 17))];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 33.333333333333336;
  lanes_8_8_8_8_vec_st(&s85[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_35(long long i, long long n, double* s86) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s86[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_36(long long i, long long n, const double* s85, double* s86) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s85[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s85[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s86[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_37(long long i, long long n, const double* s85, double* s86) {
  int64_t v73[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v73[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s86[v73[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s86[v73[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s85[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s85[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s86[(v73[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_38(long long i, long long n, double* s110) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_39(long long i, long long n, double* s110) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_40(long long i, long long n, double* s90) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_41(long long i, long long n, double* s12) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s12[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_42(long long i, long long n, double* s110, const double* s90) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s90[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s90[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_43(long long i, long long n, const double* k167, const double* s110, double* s136) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&k167[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = k167[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s110[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s110[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s136[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_44(long long i, long long n, const double* s137, double* s138) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s137[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s137[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s138[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_45(long long i, long long n, const double* k167, const double* s138, double* s139) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&k167[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = k167[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s138[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s138[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s139[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_46(long long i, long long n, const double* s110, double* s90, int64_t j_t174_1_0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s110[((j_t174_1_0 * 39) + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s110[((j_t174_1_0 * 39) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s90[(((j_t174_1_0 * 24) + (3 + i))) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_47(long long i, long long n, const double* s110, double* s137) {
  int64_t v116[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v116[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s110[(((v116[k] / 6) * 18) + (v116[k] % 6))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s137[(v116[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_48(long long i, long long n, const double* s110, double* s137) {
  int64_t v128[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v128[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s110[(6 + (((v128[k] / 6) * 18) + (v128[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s137[(v128[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_49(long long i, long long n, const double* s110, double* s137) {
  int64_t v143[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v143[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s110[(12 + (((v143[k] / 6) * 18) + (v143[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s137[(v143[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_50(long long i, long long n, const double* s137, double* s9) {
  int64_t v159[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v159[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s137[(((v159[k] / 6) * 18) + (v159[k] % 6))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s9[(v159[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_51(long long i, long long n, const double* s137, double* s9) {
  int64_t v174[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v174[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s137[(6 + (((v174[k] / 6) * 18) + (v174[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s9[(v174[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_52(long long i, long long n, const double* s137, double* s9) {
  int64_t v189[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v189[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s137[(12 + (((v189[k] / 6) * 18) + (v189[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s9[(v189[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_53(long long i, long long n, double* s9) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s9[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_54(long long i, long long n, double* s137, const double* s139, int64_t j_t224_1_0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s139[((j_t224_1_0 * 39) + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s139[((j_t224_1_0 * 39) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s137[(((j_t224_1_0 * 24) + (3 + i))) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_55(long long i, long long n, const double* s138, double* s139) {
  int64_t v218[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v218[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s138[(((v218[k] / 6) * 18) + (v218[k] % 6))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s139[(v218[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_56(long long i, long long n, const double* s138, double* s139) {
  int64_t v230[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v230[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s138[(6 + (((v230[k] / 6) * 18) + (v230[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s139[(v230[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_57(long long i, long long n, const double* s138, double* s139) {
  int64_t v245[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v245[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s138[(12 + (((v245[k] / 6) * 18) + (v245[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s139[(v245[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_58(long long i, long long n, const double* s139, double* s47) {
  int64_t v261[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v261[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s139[(((v261[k] / 6) * 18) + (v261[k] % 6))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s47[(v261[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_59(long long i, long long n, const double* s139, double* s47) {
  int64_t v276[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v276[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s139[(6 + (((v276[k] / 6) * 18) + (v276[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s47[(v276[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_60(long long i, long long n, const double* s139, double* s47) {
  int64_t v291[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v291[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s139[(12 + (((v291[k] / 6) * 18) + (v291[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s47[(v291[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_61(long long i, long long n, double* s47) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s47[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_62(long long i, long long n, double* s110) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_63(long long i, long long n, double* s110, const double* s137, const double* s47) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s137[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s137[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s47[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s47[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_64(long long i, long long n, const double* s110, double* s47) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s110[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s110[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s47[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_65(long long i, long long n, double* s138, const double* s47, const double* s90) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s90[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s90[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s47[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s47[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec_st(&s138[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_66(long long i, long long n, const double* s136, double* s90, int64_t j_t281_1_0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s136[((j_t281_1_0 * 39) + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s136[((j_t281_1_0 * 39) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s90[(((j_t281_1_0 * 24) + (3 + i))) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_67(long long i, long long n, const double* s136, double* s138) {
  int64_t v317[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v317[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s136[(((v317[k] / 6) * 18) + (v317[k] % 6))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s138[(v317[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_68(long long i, long long n, const double* s136, double* s138) {
  int64_t v329[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v329[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s136[(6 + (((v329[k] / 6) * 18) + (v329[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s138[(v329[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_69(long long i, long long n, const double* s136, double* s138) {
  int64_t v344[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v344[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s136[(12 + (((v344[k] / 6) * 18) + (v344[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s138[(v344[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_70(long long i, long long n, const double* s138, double* s139) {
  int64_t v360[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v360[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s138[(((v360[k] / 6) * 18) + (v360[k] % 6))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s139[(v360[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_71(long long i, long long n, const double* s138, double* s139) {
  int64_t v375[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v375[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s138[(6 + (((v375[k] / 6) * 18) + (v375[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s139[(v375[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_72(long long i, long long n, const double* s138, double* s139) {
  int64_t v390[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v390[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s138[(12 + (((v390[k] / 6) * 18) + (v390[k] % 6)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s139[(v390[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_73(long long i, long long n, const double* s137, double* s90) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 33.333333333333336;
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s137[(((((i + k) < 755 ? (i + k) : 755) / 18) * 39) + (21 + (((i + k) < 755 ? (i + k) : 755) % 18)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_74(long long i, long long n, double* s138, const double* s90) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s90[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s90[((i + k) < 755 ? (i + k) : 755)];
  lanes_8_8_8_8_vec_st(&s138[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_75(long long i, long long n, double* s138) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s138[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_76(long long i, long long n, double* s90) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_77(long long i, long long n, const double* s138, const double* s139, double* s90) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s139[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s139[((i + k) < 881 ? (i + k) : 881)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s138[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s138[((i + k) < 881 ? (i + k) : 881)];
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_78(long long i, long long n, const double* s87, double* s90) {
  int64_t v405[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v405[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v406[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v406[k] = (((v405[k] / 6) * 18) + (v405[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s87[((36 + ((v406[k] / 18) * 36)) + v406[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s90[(v405[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_79(long long i, long long n, const double* s87, double* s90) {
  int64_t v419[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v419[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v420[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v420[k] = (6 + (((v419[k] / 6) * 18) + (v419[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s87[((36 + ((v420[k] / 18) * 36)) + v420[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s90[(v419[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_80(long long i, long long n, const double* s87, double* s90) {
  int64_t v433[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v433[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v434[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v434[k] = (12 + (((v433[k] / 6) * 18) + (v433[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s87[((36 + ((v434[k] / 18) * 36)) + v434[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s90[(v433[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_81(long long i, long long n, double* s90) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_82(long long i, long long n, double* s136) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s136[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_83(long long i, long long n, double* s136, const double* s87, const double* s90) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s87[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s87[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s90[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s90[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s136[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_84(long long i, long long n, const double* s136, double* s87) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s136[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s136[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s87[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_85(long long i, long long n, double* s137, const double* s47, const double* s87) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s47[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s47[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s87[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s87[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec_st(&s137[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_86(long long i, long long n, const double* s47, double* s87, const double* t372) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s47[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s47[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&t372[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = t372[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec_st(&s87[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_87(long long i, long long n, double* s47, const double* z) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&z[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = z[((i + k) < 20 ? (i + k) : 20)];
  lanes_8_8_8_8_vec_st(&s47[((3 + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_88(long long i, long long n, const double* s137, double* s138) {
  int64_t v460[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v460[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s137[(((v460[k] / 3) * 3) + v460[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s138[(v460[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_89(long long i, long long n, const double* s137, double* s138) {
  int64_t v461[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v461[k] = (3 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s138[v461[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s138[v461[k]];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s137[((3 + ((((i + k) < 20 ? (i + k) : 20) / 3) * 3)) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s138[(v461[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_90(long long i, long long n, double* s139) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s139[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_91(long long i, long long n, const double* s138, double* s139) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s138[(3 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s138[(3 + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s139[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_92(long long i, long long n, double* s139, const double* s84) {
  int64_t v462[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v462[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s139[v462[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s139[v462[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s84[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s84[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s139[(v462[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_93(long long i, long long n, const double* s139, double* s140, const double* s6) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s6[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s6[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s139[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s139[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec_st(&s140[(i) + 0], (l + (l_2 * b)), n);
}
static inline __attribute__((always_inline)) void lanes_94(long long i, long long n, const double* s140, double* s141) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s140[(21 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s140[(21 + ((i + k) < 17 ? (i + k) : 17))];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 33.333333333333336;
  lanes_8_8_8_8_vec_st(&s141[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_95(long long i, long long n, double* s142) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s142[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_96(long long i, long long n, const double* s141, double* s142) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s141[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s141[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s142[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_97(long long i, long long n, const double* s141, double* s142) {
  int64_t v463[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v463[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s142[v463[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s142[v463[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s141[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s141[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s142[(v463[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_98(long long i, long long n, double* s144) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s144[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_99(long long i, long long n, double* s144) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s144[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_100(long long i, long long n, double* s145) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s145[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_101(long long i, long long n, double* s145) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s145[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_102(long long i, long long n, double* s144) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s144[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_103(long long i, long long n, double* s12) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s12[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_104(long long i, long long n, double* s12) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s12[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_105(long long i, long long n, double* s110, const double* s144, const double* s9) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s144[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s144[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s9[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s9[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_106(long long i, long long n, const double* s110, double* s136, const double* s9) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s9[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s9[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s110[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s110[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s136[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_107(long long i, long long n, double* s110) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_108(long long i, long long n, double* s110) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_109(long long i, long long n, double* s110, const double* s90) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 33.333333333333336;
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s90[(((((i + k) < 755 ? (i + k) : 755) / 18) * 39) + (21 + (((i + k) < 755 ? (i + k) : 755) % 18)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_110(long long i, long long n, const double* s110, double* s144) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s110[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s110[((i + k) < 755 ? (i + k) : 755)];
  lanes_8_8_8_8_vec_st(&s144[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_111(long long i, long long n, double* s144) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s144[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_112(long long i, long long n, double* s110) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_113(long long i, long long n, double* s110, const double* s144, const double* s145) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s145[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s145[((i + k) < 881 ? (i + k) : 881)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s144[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s144[((i + k) < 881 ? (i + k) : 881)];
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_114(long long i, long long n, double* s110, const double* s143) {
  int64_t v501[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v501[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v502[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v502[k] = (((v501[k] / 6) * 18) + (v501[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s143[((36 + ((v502[k] / 18) * 36)) + v502[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s110[(v501[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_115(long long i, long long n, double* s110, const double* s143) {
  int64_t v515[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v515[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v516[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v516[k] = (6 + (((v515[k] / 6) * 18) + (v515[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s143[((36 + ((v516[k] / 18) * 36)) + v516[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s110[(v515[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_116(long long i, long long n, double* s110, const double* s143) {
  int64_t v529[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v529[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v530[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v530[k] = (12 + (((v529[k] / 6) * 18) + (v529[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s143[((36 + ((v530[k] / 18) * 36)) + v530[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s110[(v529[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_117(long long i, long long n, double* s110) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s110[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_118(long long i, long long n, double* s90) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_119(long long i, long long n, const double* s110, const double* s136, double* s90) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s136[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s136[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s110[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s110[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_120(long long i, long long n, const double* s110, const double* s9, double* s90) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s9[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s9[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s110[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s110[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_121(long long i, long long n, double* s90) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_122(long long i, long long n, const double* s9, double* s90) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s9[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s9[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s90[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_123(long long i, long long n, double* s12, const double* s9, const double* t499) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s9[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s9[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&t499[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = t499[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s12[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_124(long long i, long long n, double* s9) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s9[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_125(long long i, long long n, double* s0, const double* s12) {
  int64_t v557[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v557[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[(((v557[k] / 3) * 3) + v557[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s0[(v557[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_126(long long i, long long n, double* s0, const double* s12) {
  int64_t v558[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v558[k] = (3 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[v558[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[v558[k]];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s12[((3 + ((((i + k) < 20 ? (i + k) : 20) / 3) * 3)) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s0[(v558[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_127(long long i, long long n, double* s1) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_128(long long i, long long n, const double* s0, double* s1) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[(3 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[(3 + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_129(long long i, long long n, double* s1, const double* s140) {
  int64_t v559[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v559[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[v559[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[v559[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s140[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s140[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s1[(v559[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_130(long long i, long long n, double* s0, const double* t489, const double* z) {
  int64_t v560[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v560[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 2.0;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&t489[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = t489[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&z[v560[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = z[v560[k]];
  lanes_8_8_8_8_vec_st(&s0[(v560[0]) + 0], (b * (l * l_2)), n);
}
static inline __attribute__((always_inline)) void lanes_131(long long i, long long n, double* s2) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_132(long long i, long long n, const double* lam_g, const double* s1, const double* s139, double* s2, const double* s42, const double* s83) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&lam_g[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = lam_g[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s42[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s42[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_3;
  if (n == SCALY_WIDTH_8_8_8_8) l_3 = *(const lanes_8_8_8_8_vec_mem*)(&s83[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_3[k] = s83[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_4;
  if (n == SCALY_WIDTH_8_8_8_8) l_4 = *(const lanes_8_8_8_8_vec_mem*)(&s139[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_4[k] = s139[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_5;
  if (n == SCALY_WIDTH_8_8_8_8) l_5 = *(const lanes_8_8_8_8_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_5[k] = s1[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], ((((l + l_2) + l_3) + l_4) + l_5), n);
}
static inline __attribute__((always_inline)) void lanes_133(long long i, long long n, const double* s0, double* s2) {
  int64_t v562[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v562[k] = (18 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s2[v562[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s2[v562[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s0[v562[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s0[v562[k]];
  lanes_8_8_8_8_vec_st(&s2[(v562[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_134(long long i, long long n, double* s0) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s0[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_135(long long i, long long n, double* s0, const double* s2) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s2[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s2[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec_st(&s0[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_136(long long i, long long n, double* hess, const double* s9, int64_t j_hess_0_0) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s9[((((i + k) < 41 ? (i + k) : 41) * 42) + j_hess_0_0)];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&hess[(((j_hess_0_0 * 42) + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_137(long long i, long long n, double* hess, const double* s0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 41 ? (i + k) : 41)];
  lanes_8_8_8_8_vec_st(&hess[((1764 + i)) + 0], l, n);
}
static inline void paper_chain_M6_stages_stage_hess_hoisted_1_raw(const double* z, const double* lam_f, const double* lam_g, const double* t369, const double* t372, const double* t489, const double* t494, const double* t499, double* hess, double* SCALY_W_f64, uint8_t* SCALY_W_b) {
  (void)lam_f;
  const double* t0 = z;
  const double* t1 = (z + 39);
  double s0[42];
  double s1[39];
  double s2[39];
  double s3[39];
  double s4[39];
  double s5[24];
  double s6[39];
  double s7[18];
  double s8[21];
  double* s9 = SCALY_W_f64;
  uint8_t s10[1638];
  uint8_t s11[1638];
  double* s12 = (SCALY_W_f64 + 1768);
  uint8_t s13[252];
  static const int64_t k16[39] = {0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6};
  static const int64_t k17[39] = {3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
  uint8_t* s14 = SCALY_W_b;
  uint8_t* s15 = (SCALY_W_b + 1792);
  uint8_t* s16 = (SCALY_W_b + 3584);
  uint8_t* s17 = (SCALY_W_b + 5376);
  uint8_t s18[882];
  uint8_t* s19 = (SCALY_W_b + 7168);
  uint8_t* s20 = (SCALY_W_b + 8960);
  uint8_t s21[882];
  uint8_t s22[882];
  uint8_t* s23 = (SCALY_W_b + 10752);
  uint8_t* s24 = (SCALY_W_b + 12544);
  uint8_t* s25 = (SCALY_W_b + 14336);
  uint8_t* s26 = (SCALY_W_b + 16128);
  uint8_t* s27 = (SCALY_W_b + 17920);
  uint8_t* s28 = (SCALY_W_b + 19712);
  uint8_t* s29 = (SCALY_W_b + 21504);
  uint8_t* s30 = (SCALY_W_b + 23296);
  uint8_t* s31 = (SCALY_W_b + 25088);
  double* s32 = (SCALY_W_f64 + 28288);
  uint8_t s33[1008];
  uint8_t s34[1008];
  uint8_t s35[1008];
  uint8_t s36[1008];
  uint8_t s37[1008];
  uint8_t s38[1638];
  uint8_t s39[882];
  double s40[42];
  double s41[24];
  double s42[39];
  double s43[39];
  double s44[39];
  double s45[18];
  double s46[21];
  double* s47 = (SCALY_W_f64 + 3536);
  uint8_t s48[1638];
  uint8_t s49[756];
  double* s50 = (SCALY_W_f64 + 5304);
  uint8_t s51[1638];
  uint8_t* s52 = (SCALY_W_b + 26880);
  uint8_t s53[1638];
  uint8_t* s54 = (SCALY_W_b + 28672);
  uint8_t* s55 = (SCALY_W_b + 30464);
  uint8_t s56[42];
  uint8_t* s57 = (SCALY_W_b + 32256);
  uint8_t* s58 = (SCALY_W_b + 34048);
  uint8_t s59[126];
  uint8_t s60[42];
  uint8_t* s61 = (SCALY_W_b + 35840);
  uint8_t* s62 = (SCALY_W_b + 37632);
  uint8_t s63[42];
  uint8_t* s64 = (SCALY_W_b + 39424);
  uint8_t* s65 = (SCALY_W_b + 41216);
  uint8_t s66[42];
  uint8_t* s67 = (SCALY_W_b + 43008);
  uint8_t* s68 = (SCALY_W_b + 44800);
  uint8_t s69[882];
  double* s70 = (SCALY_W_f64 + 29296);
  uint8_t s71[1008];
  uint8_t s72[882];
  uint8_t s73[1008];
  uint8_t s74[1008];
  uint8_t s75[882];
  uint8_t s76[1638];
  uint8_t s77[756];
  uint8_t s78[1638];
  uint8_t s79[1638];
  uint8_t s80[126];
  uint8_t s81[126];
  double s82[24];
  double s83[39];
  double s84[39];
  double s85[18];
  double s86[21];
  double* s87 = (SCALY_W_f64 + 7072);
  uint8_t s88[252];
  uint8_t s89[126];
  double* s90 = (SCALY_W_f64 + 8840);
  uint8_t s91[42];
  uint8_t* s92 = (SCALY_W_b + 46592);
  uint8_t s93[42];
  uint8_t* s94 = (SCALY_W_b + 48384);
  uint8_t* s95 = (SCALY_W_b + 50176);
  uint8_t s96[42];
  uint8_t* s97 = (SCALY_W_b + 51968);
  uint8_t* s98 = (SCALY_W_b + 53760);
  uint8_t s99[126];
  uint8_t s100[42];
  uint8_t* s101 = (SCALY_W_b + 55552);
  uint8_t* s102 = (SCALY_W_b + 57344);
  uint8_t s103[42];
  uint8_t* s104 = (SCALY_W_b + 59136);
  uint8_t* s105 = (SCALY_W_b + 60928);
  uint8_t s106[42];
  uint8_t* s107 = (SCALY_W_b + 62720);
  uint8_t* s108 = (SCALY_W_b + 64512);
  uint8_t s109[756];
  double* s110 = (SCALY_W_f64 + 10608);
  uint8_t s111[882];
  uint8_t s112[882];
  uint8_t s113[882];
  uint8_t s114[882];
  uint8_t s115[882];
  uint8_t* s116 = (SCALY_W_b + 66304);
  uint8_t* s117 = (SCALY_W_b + 68096);
  uint8_t* s118 = (SCALY_W_b + 69888);
  uint8_t* s119 = (SCALY_W_b + 71680);
  uint8_t* s120 = (SCALY_W_b + 73472);
  uint8_t* s121 = (SCALY_W_b + 75264);
  uint8_t* s122 = (SCALY_W_b + 77056);
  uint8_t s123[1764];
  uint8_t s124[1764];
  uint8_t s125[882];
  uint8_t s126[1008];
  uint8_t s127[882];
  uint8_t s128[1008];
  uint8_t s129[1008];
  uint8_t s130[882];
  uint8_t s131[1638];
  uint8_t s132[756];
  uint8_t s133[1638];
  uint8_t s134[1638];
  uint8_t s135[126];
  double* s136 = (SCALY_W_f64 + 12376);
  static const double k167[1638] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  double* s137 = (SCALY_W_f64 + 14144);
  double* s138 = (SCALY_W_f64 + 15912);
  double* s139 = (SCALY_W_f64 + 17680);
  double* s140 = (SCALY_W_f64 + 19448);
  double* s141 = (SCALY_W_f64 + 21216);
  double s142[21];
  double* s143 = (SCALY_W_f64 + 22984);
  double* s144 = (SCALY_W_f64 + 24752);
  double* s145 = (SCALY_W_f64 + 26520);
  static const double k506[3] = {1, 0, 0};
  ode_raw(t0, t1, s0);
  for (long long i_t3 = 0; i_t3 < 39; ++i_t3) {
    s1[i_t3] = (t0[i_t3] + (0.040000000000000001 * s0[i_t3]));
  }
  ode_raw(s1, t1, s2);
  for (long long i_t5 = 0; i_t5 < 39; ++i_t5) {
    s3[i_t5] = (t0[i_t5] + (0.040000000000000001 * s2[i_t5]));
  }
  ode_raw(s3, t1, s4);
  for (long long j_t7_0 = 0; j_t7_0 < 3; ++j_t7_0) {
    s5[j_t7_0] = 0.0;
  }
  for (long long j_t7_1 = 0; j_t7_1 < 21; ++j_t7_1) {
    s5[(3 + j_t7_1)] = (t0[j_t7_1] + (0.080000000000000002 * s4[j_t7_1]));
  }
  for (long long i_t8_start = 0; i_t8_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t8_start += SCALY_WIDTH_8_8_8_8) {
    lanes_7(i_t8_start, SCALY_WIDTH_8_8_8_8, lam_g, s6);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_7(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, lam_g, s6);
#endif
  for (long long i_t9_start = 0; i_t9_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t9_start += SCALY_WIDTH_8_8_8_8) {
    lanes_8(i_t9_start, SCALY_WIDTH_8_8_8_8, s6, s7);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_8(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s6, s7);
#endif
  for (long long z_t10_start = 0; z_t10_start <= 21 - SCALY_WIDTH_8_8_8_8; z_t10_start += SCALY_WIDTH_8_8_8_8) {
    lanes_9(z_t10_start, SCALY_WIDTH_8_8_8_8, s8);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_9(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s8);
#endif
  for (long long i_t10_start = 0; i_t10_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t10_start += SCALY_WIDTH_8_8_8_8) {
    lanes_10(i_t10_start, SCALY_WIDTH_8_8_8_8, s7, s8);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_10(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s7, s8);
#endif
  for (long long i_t10_2_start = 0; i_t10_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t10_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_11(i_t10_2_start, SCALY_WIDTH_8_8_8_8, s7, s8);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_11(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s7, s8);
#endif
  for (long long it_t12 = 0; it_t12 < 1; ++it_t12) {
    int64_t v1 = (3 * it_t12);
    int64_t v2 = (it_t12 * 36);
    link_adj_3b380608b7_fwd_pack_d2290cc49e_support_raw((s5 + v1), (s5 + (3 + v1)), (s8 + v1), (s9 + v2), (s10 + v2));
  }
  for (long long it_t12_2 = 0; it_t12_2 < 6; ++it_t12_2) {
    int64_t v3 = (1 + it_t12_2);
    int64_t v4 = (3 * v3);
    int64_t v5 = (v3 * 36);
    link_adj_3b380608b7_fwd_pack_d2290cc49e_raw((s5 + v4), (s5 + (3 + v4)), (s8 + v4), (s9 + v5), (s10 + v5));
  }
  for (long long i_t13 = 0; i_t13 < 126; ++i_t13) {
    s11[i_t13] = ((s10[(((i_t13 / 18) * 18) + i_t13)] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t14 = 0; i_t14 < 126; ++i_t14) {
    s12[i_t14] = (s11[i_t14] ? 1.0 : 0.0);
  }
  for (long long i_t15 = 0; i_t15 < 39; ++i_t15) {
    s13[(3 + i_t15)] = (s12[((k16[i_t15] * 18) + k17[i_t15])] != 0.0);
  }
  for (long long i_t18 = 0; i_t18 < 1638; ++i_t18) {
    int64_t v6 = (i_t18 / 39);
    int64_t v7 = ((v6 * 42) + ((3 + (v6 * -39)) + i_t18));
    s14[((3 + (v6 * 3)) + i_t18)] = ((s13[((((v7 / 6) % 7) * 6) + (v7 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t19 = 0; i_t19 < 39; ++i_t19) {
    s15[(3 + i_t19)] = (s12[(6 + ((k16[i_t19] * 18) + k17[i_t19]))] != 0.0);
  }
  for (long long i_t20 = 0; i_t20 < 1638; ++i_t20) {
    int64_t v8 = (i_t20 / 39);
    int64_t v9 = ((v8 * 42) + ((3 + (v8 * -39)) + i_t20));
    s16[((3 + (v8 * 3)) + i_t20)] = ((s15[((((v9 / 6) % 7) * 6) + (v9 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t21 = 0; i_t21 < 1638; ++i_t21) {
    int64_t v10 = ((3 + ((i_t21 / 39) * 3)) + i_t21);
    s17[v10] = (s14[v10] || s16[v10]);
  }
  for (long long i_t22 = 0; i_t22 < 39; ++i_t22) {
    s18[(3 + i_t22)] = (s12[(12 + ((k16[i_t22] * 18) + k17[i_t22]))] != 0.0);
  }
  for (long long i_t23 = 0; i_t23 < 1638; ++i_t23) {
    int64_t v11 = (i_t23 / 39);
    int64_t v12 = ((v11 * 42) + ((3 + (v11 * -39)) + i_t23));
    s19[((3 + (v11 * 3)) + i_t23)] = ((s18[((((v12 / 6) % 7) * 6) + (v12 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t24 = 0; i_t24 < 1638; ++i_t24) {
    int64_t v13 = ((3 + ((i_t24 / 39) * 3)) + i_t24);
    s20[v13] = (s17[v13] || s19[v13]);
  }
  for (long long i_t25 = 0; i_t25 < 126; ++i_t25) {
    s21[i_t25] = ((s10[((18 + ((i_t25 / 18) * 18)) + i_t25)] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t26 = 0; i_t26 < 126; ++i_t26) {
    s12[i_t26] = (s21[i_t26] ? 1.0 : 0.0);
  }
  for (long long i_t27 = 0; i_t27 < 39; ++i_t27) {
    s22[(3 + i_t27)] = (s12[((k16[i_t27] * 18) + k17[i_t27])] != 0.0);
  }
  for (long long i_t28 = 0; i_t28 < 1638; ++i_t28) {
    int64_t v14 = (i_t28 / 39);
    int64_t v15 = ((v14 * 42) + ((3 + (v14 * -39)) + i_t28));
    s23[((3 + (v14 * 3)) + i_t28)] = ((s22[((((v15 / 6) % 7) * 6) + (v15 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t29 = 0; i_t29 < 1638; ++i_t29) {
    int64_t v16 = ((3 + ((i_t29 / 39) * 3)) + i_t29);
    s24[v16] = (s20[v16] || s23[v16]);
  }
  for (long long i_t30 = 0; i_t30 < 39; ++i_t30) {
    s25[(3 + i_t30)] = (s12[(6 + ((k16[i_t30] * 18) + k17[i_t30]))] != 0.0);
  }
  for (long long i_t31 = 0; i_t31 < 1638; ++i_t31) {
    int64_t v17 = (i_t31 / 39);
    int64_t v18 = ((v17 * 42) + ((3 + (v17 * -39)) + i_t31));
    s26[((3 + (v17 * 3)) + i_t31)] = ((s25[((((v18 / 6) % 7) * 6) + (v18 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t32 = 0; i_t32 < 1638; ++i_t32) {
    int64_t v19 = ((3 + ((i_t32 / 39) * 3)) + i_t32);
    s27[v19] = (s24[v19] || s26[v19]);
  }
  for (long long i_t33 = 0; i_t33 < 39; ++i_t33) {
    s28[(3 + i_t33)] = (s12[(12 + ((k16[i_t33] * 18) + k17[i_t33]))] != 0.0);
  }
  for (long long i_t34 = 0; i_t34 < 1638; ++i_t34) {
    int64_t v20 = (i_t34 / 39);
    int64_t v21 = ((v20 * 42) + ((3 + (v20 * -39)) + i_t34));
    s29[((3 + (v20 * 3)) + i_t34)] = ((s28[((((v21 / 6) % 7) * 6) + (v21 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t35 = 0; i_t35 < 1638; ++i_t35) {
    int64_t v22 = ((3 + ((i_t35 / 39) * 3)) + i_t35);
    s30[v22] = (s27[v22] || s29[v22]);
  }
  for (long long i_t36 = 0; i_t36 < 1638; ++i_t36) {
    int64_t v23 = (i_t36 / 39);
    s12[((3 + (v23 * 3)) + i_t36)] = (s30[((v23 * 42) + ((3 + (v23 * -39)) + i_t36))] ? 1.0 : 0.0);
  }
  for (long long i_t37 = 0; i_t37 < 756; ++i_t37) {
    int64_t v24 = (i_t37 / 18);
    int64_t v25 = ((v24 * 21) + ((3 + (v24 * -18)) + i_t37));
    s31[((3 + (v24 * 3)) + i_t37)] = (s12[(((v25 / 3) * 3) + v25)] != 0.0);
  }
  for (long long z_t38 = 0; z_t38 < 126; ++z_t38) {
    s32[((21 + ((z_t38 / 3) * 21)) + z_t38)] = 0.0;
  }
  for (long long i_t38 = 0; i_t38 < 756; ++i_t38) {
    int64_t v26 = (i_t38 / 18);
    s32[((3 + (v26 * 6)) + i_t38)] = (s31[((3 + (v26 * 3)) + i_t38)] ? 1.0 : 0.0);
  }
  for (long long i_t39 = 0; i_t39 < 882; ++i_t39) {
    int64_t v27 = (i_t39 / 21);
    s33[((3 + (v27 * 3)) + i_t39)] = (s32[((v27 * 24) + ((3 + (v27 * -21)) + i_t39))] != 0.0);
  }
  for (long long i_t40 = 0; i_t40 < 882; ++i_t40) {
    s34[i_t40] = (s12[((3 + ((i_t40 / 3) * 3)) + i_t40)] != 0.0);
  }
  for (long long i_t41 = 0; i_t41 < 882; ++i_t41) {
    s12[((3 + ((i_t41 / 21) * 3)) + i_t41)] = (s34[i_t41] ? 1.0 : 0.0);
  }
  for (long long i_t42 = 0; i_t42 < 882; ++i_t42) {
    int64_t v28 = (i_t42 / 21);
    s35[((3 + (v28 * 3)) + i_t42)] = (s12[((v28 * 24) + ((3 + (v28 * -21)) + i_t42))] != 0.0);
  }
  for (long long i_t43 = 0; i_t43 < 882; ++i_t43) {
    int64_t v29 = ((3 + ((i_t43 / 21) * 3)) + i_t43);
    s36[v29] = (s33[v29] || s35[v29]);
  }
  for (long long i_t44 = 0; i_t44 < 882; ++i_t44) {
    s37[i_t44] = ((s36[(((i_t44 / 21) * 24) + (3 + (i_t44 % 21)))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long z_t45_start = 0; z_t45_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t45_start += SCALY_WIDTH_8_8_8_8) {
    lanes_12(z_t45_start, SCALY_WIDTH_8_8_8_8, s12);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_12(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s12);
#endif
  for (long long i_t45 = 0; i_t45 < 882; ++i_t45) {
    s12[(((i_t45 / 21) * 18) + i_t45)] = (s37[i_t45] ? 1.0 : 0.0);
  }
  for (long long i_t46 = 0; i_t46 < 1638; ++i_t46) {
    s38[i_t46] = (s12[i_t46] != 0.0);
  }
  for (long long i_t47 = 0; i_t47 < 882; ++i_t47) {
    int64_t v30 = (i_t47 / 21);
    s12[((v30 * 18) + i_t47)] = (s38[((v30 * 39) + ((v30 * -21) + i_t47))] ? 1.0 : 0.0);
  }
  for (long long i_t48 = 0; i_t48 < 126; ++i_t48) {
    s39[i_t48] = (s12[(((i_t48 / 3) * 39) + (18 + (i_t48 % 3)))] != 0.0);
  }
  for (long long j_t49_0 = 0; j_t49_0 < 3; ++j_t49_0) {
    s32[j_t49_0] = 0.0;
  }
  for (long long j_t49_1_start = 0; j_t49_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t49_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_13(j_t49_1_start, SCALY_WIDTH_8_8_8_8, s3, s32);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_13(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s3, s32);
#endif
  for (long long it_t50 = 0; it_t50 < 1; ++it_t50) {
    int64_t v31 = (3 * it_t50);
    link_adj_3b380608b7_support_raw((s5 + v31), (s5 + (3 + v31)), (s8 + v31), (s40 + (it_t50 * 6)));
  }
  for (long long it_t50_2 = 0; it_t50_2 < 6; ++it_t50_2) {
    int64_t v32 = (1 + it_t50_2);
    int64_t v33 = (3 * v32);
    link_adj_3b380608b7_raw((s5 + v33), (s5 + (3 + v33)), (s8 + v33), (s40 + (v32 * 6)));
  }
  for (long long z_t51 = 0; z_t51 < 3; ++z_t51) {
    s41[(21 + z_t51)] = 0.0;
  }
  for (long long i_t51_start = 0; i_t51_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t51_start += SCALY_WIDTH_8_8_8_8) {
    lanes_14(i_t51_start, SCALY_WIDTH_8_8_8_8, s40, s41);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_14(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s40, s41);
#endif
  for (long long i_t51_2_start = 0; i_t51_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t51_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_15(i_t51_2_start, SCALY_WIDTH_8_8_8_8, s40, s41);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_15(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s40, s41);
#endif
  for (long long z_t52_start = 0; z_t52_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t52_start += SCALY_WIDTH_8_8_8_8) {
    lanes_16(z_t52_start, SCALY_WIDTH_8_8_8_8, s42);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_16(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s42);
#endif
  for (long long i_t52_start = 0; i_t52_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t52_start += SCALY_WIDTH_8_8_8_8) {
    lanes_17(i_t52_start, SCALY_WIDTH_8_8_8_8, s41, s42);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_17(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s41, s42);
#endif
  for (long long i_t52_2_start = 0; i_t52_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t52_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_18(i_t52_2_start, SCALY_WIDTH_8_8_8_8, s42, s6);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_18(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s42, s6);
#endif
  for (long long i_t53_start = 0; i_t53_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t53_start += SCALY_WIDTH_8_8_8_8) {
    lanes_19(i_t53_start, SCALY_WIDTH_8_8_8_8, s43, s6);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_19(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s43, s6);
#endif
  for (long long i_t54_start = 0; i_t54_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t54_start += SCALY_WIDTH_8_8_8_8) {
    lanes_20(i_t54_start, SCALY_WIDTH_8_8_8_8, s42, s43, s44);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_20(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s42, s43, s44);
#endif
  for (long long i_t55_start = 0; i_t55_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t55_start += SCALY_WIDTH_8_8_8_8) {
    lanes_21(i_t55_start, SCALY_WIDTH_8_8_8_8, s44, s45);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_21(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s44, s45);
#endif
  for (long long z_t56_start = 0; z_t56_start <= 21 - SCALY_WIDTH_8_8_8_8; z_t56_start += SCALY_WIDTH_8_8_8_8) {
    lanes_22(z_t56_start, SCALY_WIDTH_8_8_8_8, s46);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_22(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s46);
#endif
  for (long long i_t56_start = 0; i_t56_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t56_start += SCALY_WIDTH_8_8_8_8) {
    lanes_23(i_t56_start, SCALY_WIDTH_8_8_8_8, s45, s46);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_23(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s45, s46);
#endif
  for (long long i_t56_2_start = 0; i_t56_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t56_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_24(i_t56_2_start, SCALY_WIDTH_8_8_8_8, s45, s46);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_24(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s45, s46);
#endif
  for (long long it_t58 = 0; it_t58 < 1; ++it_t58) {
    int64_t v38 = (3 * it_t58);
    int64_t v39 = (it_t58 * 36);
    link_adj_3b380608b7_fwd_pack_d2290cc49e_support_raw((s32 + v38), (s32 + (3 + v38)), (s46 + v38), (s47 + v39), (s48 + v39));
  }
  for (long long it_t58_2 = 0; it_t58_2 < 6; ++it_t58_2) {
    int64_t v40 = (1 + it_t58_2);
    int64_t v41 = (3 * v40);
    int64_t v42 = (v40 * 36);
    link_adj_3b380608b7_fwd_pack_d2290cc49e_raw((s32 + v41), (s32 + (3 + v41)), (s46 + v41), (s47 + v42), (s48 + v42));
  }
  for (long long i_t59 = 0; i_t59 < 126; ++i_t59) {
    s49[i_t59] = ((s48[(((i_t59 / 18) * 18) + i_t59)] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t60 = 0; i_t60 < 126; ++i_t60) {
    s50[i_t60] = (s49[i_t60] ? 1.0 : 0.0);
  }
  for (long long i_t61 = 0; i_t61 < 39; ++i_t61) {
    s51[(3 + i_t61)] = (s50[((k16[i_t61] * 18) + k17[i_t61])] != 0.0);
  }
  for (long long i_t62 = 0; i_t62 < 1638; ++i_t62) {
    int64_t v43 = (i_t62 / 39);
    int64_t v44 = ((v43 * 42) + ((3 + (v43 * -39)) + i_t62));
    s52[((3 + (v43 * 3)) + i_t62)] = ((s51[((((v44 / 6) % 7) * 6) + (v44 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t63 = 0; i_t63 < 39; ++i_t63) {
    s53[(3 + i_t63)] = (s50[(6 + ((k16[i_t63] * 18) + k17[i_t63]))] != 0.0);
  }
  for (long long i_t64 = 0; i_t64 < 1638; ++i_t64) {
    int64_t v45 = (i_t64 / 39);
    int64_t v46 = ((v45 * 42) + ((3 + (v45 * -39)) + i_t64));
    s54[((3 + (v45 * 3)) + i_t64)] = ((s53[((((v46 / 6) % 7) * 6) + (v46 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t65 = 0; i_t65 < 1638; ++i_t65) {
    int64_t v47 = ((3 + ((i_t65 / 39) * 3)) + i_t65);
    s55[v47] = (s52[v47] || s54[v47]);
  }
  for (long long i_t66 = 0; i_t66 < 39; ++i_t66) {
    s56[(3 + i_t66)] = (s50[(12 + ((k16[i_t66] * 18) + k17[i_t66]))] != 0.0);
  }
  for (long long i_t67 = 0; i_t67 < 1638; ++i_t67) {
    int64_t v48 = (i_t67 / 39);
    int64_t v49 = ((v48 * 42) + ((3 + (v48 * -39)) + i_t67));
    s57[((3 + (v48 * 3)) + i_t67)] = ((s56[((((v49 / 6) % 7) * 6) + (v49 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t68 = 0; i_t68 < 1638; ++i_t68) {
    int64_t v50 = ((3 + ((i_t68 / 39) * 3)) + i_t68);
    s58[v50] = (s55[v50] || s57[v50]);
  }
  for (long long i_t69 = 0; i_t69 < 126; ++i_t69) {
    s59[i_t69] = ((s48[((18 + ((i_t69 / 18) * 18)) + i_t69)] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t70 = 0; i_t70 < 126; ++i_t70) {
    s50[i_t70] = (s59[i_t70] ? 1.0 : 0.0);
  }
  for (long long i_t71 = 0; i_t71 < 39; ++i_t71) {
    s60[(3 + i_t71)] = (s50[((k16[i_t71] * 18) + k17[i_t71])] != 0.0);
  }
  for (long long i_t72 = 0; i_t72 < 1638; ++i_t72) {
    int64_t v51 = (i_t72 / 39);
    int64_t v52 = ((v51 * 42) + ((3 + (v51 * -39)) + i_t72));
    s61[((3 + (v51 * 3)) + i_t72)] = ((s60[((((v52 / 6) % 7) * 6) + (v52 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t73 = 0; i_t73 < 1638; ++i_t73) {
    int64_t v53 = ((3 + ((i_t73 / 39) * 3)) + i_t73);
    s62[v53] = (s58[v53] || s61[v53]);
  }
  for (long long i_t74 = 0; i_t74 < 39; ++i_t74) {
    s63[(3 + i_t74)] = (s50[(6 + ((k16[i_t74] * 18) + k17[i_t74]))] != 0.0);
  }
  for (long long i_t75 = 0; i_t75 < 1638; ++i_t75) {
    int64_t v54 = (i_t75 / 39);
    int64_t v55 = ((v54 * 42) + ((3 + (v54 * -39)) + i_t75));
    s64[((3 + (v54 * 3)) + i_t75)] = ((s63[((((v55 / 6) % 7) * 6) + (v55 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t76 = 0; i_t76 < 1638; ++i_t76) {
    int64_t v56 = ((3 + ((i_t76 / 39) * 3)) + i_t76);
    s65[v56] = (s62[v56] || s64[v56]);
  }
  for (long long i_t77 = 0; i_t77 < 39; ++i_t77) {
    s66[(3 + i_t77)] = (s50[(12 + ((k16[i_t77] * 18) + k17[i_t77]))] != 0.0);
  }
  for (long long i_t78 = 0; i_t78 < 1638; ++i_t78) {
    int64_t v57 = (i_t78 / 39);
    int64_t v58 = ((v57 * 42) + ((3 + (v57 * -39)) + i_t78));
    s67[((3 + (v57 * 3)) + i_t78)] = ((s66[((((v58 / 6) % 7) * 6) + (v58 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t79 = 0; i_t79 < 1638; ++i_t79) {
    int64_t v59 = ((3 + ((i_t79 / 39) * 3)) + i_t79);
    s68[v59] = (s65[v59] || s67[v59]);
  }
  for (long long i_t80 = 0; i_t80 < 1638; ++i_t80) {
    int64_t v60 = (i_t80 / 39);
    s50[((3 + (v60 * 3)) + i_t80)] = (s68[((v60 * 42) + ((3 + (v60 * -39)) + i_t80))] ? 1.0 : 0.0);
  }
  for (long long i_t81 = 0; i_t81 < 756; ++i_t81) {
    int64_t v61 = (i_t81 / 18);
    int64_t v62 = ((v61 * 21) + ((3 + (v61 * -18)) + i_t81));
    s69[((3 + (v61 * 3)) + i_t81)] = (s50[(((v62 / 3) * 3) + v62)] != 0.0);
  }
  for (long long z_t82 = 0; z_t82 < 126; ++z_t82) {
    s70[((21 + ((z_t82 / 3) * 21)) + z_t82)] = 0.0;
  }
  for (long long i_t82 = 0; i_t82 < 756; ++i_t82) {
    int64_t v63 = (i_t82 / 18);
    s70[((3 + (v63 * 6)) + i_t82)] = (s69[((3 + (v63 * 3)) + i_t82)] ? 1.0 : 0.0);
  }
  for (long long i_t83 = 0; i_t83 < 882; ++i_t83) {
    int64_t v64 = (i_t83 / 21);
    s71[((3 + (v64 * 3)) + i_t83)] = (s70[((v64 * 24) + ((3 + (v64 * -21)) + i_t83))] != 0.0);
  }
  for (long long i_t84 = 0; i_t84 < 882; ++i_t84) {
    s72[i_t84] = (s50[((3 + ((i_t84 / 3) * 3)) + i_t84)] != 0.0);
  }
  for (long long i_t85 = 0; i_t85 < 882; ++i_t85) {
    s50[((3 + ((i_t85 / 21) * 3)) + i_t85)] = (s72[i_t85] ? 1.0 : 0.0);
  }
  for (long long i_t86 = 0; i_t86 < 882; ++i_t86) {
    int64_t v65 = (i_t86 / 21);
    s73[((3 + (v65 * 3)) + i_t86)] = (s50[((v65 * 24) + ((3 + (v65 * -21)) + i_t86))] != 0.0);
  }
  for (long long i_t87 = 0; i_t87 < 882; ++i_t87) {
    int64_t v66 = ((3 + ((i_t87 / 21) * 3)) + i_t87);
    s74[v66] = (s71[v66] || s73[v66]);
  }
  for (long long i_t88 = 0; i_t88 < 882; ++i_t88) {
    s75[i_t88] = ((s74[(((i_t88 / 21) * 24) + (3 + (i_t88 % 21)))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long z_t89_start = 0; z_t89_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t89_start += SCALY_WIDTH_8_8_8_8) {
    lanes_25(z_t89_start, SCALY_WIDTH_8_8_8_8, s50);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_25(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s50);
#endif
  for (long long i_t89 = 0; i_t89 < 882; ++i_t89) {
    s50[(((i_t89 / 21) * 18) + i_t89)] = (s75[i_t89] ? 1.0 : 0.0);
  }
  for (long long i_t90 = 0; i_t90 < 1638; ++i_t90) {
    s76[i_t90] = (s50[i_t90] != 0.0);
  }
  for (long long i_t91 = 0; i_t91 < 756; ++i_t91) {
    s77[i_t91] = (s12[(((i_t91 / 18) * 39) + (i_t91 % 18))] != 0.0);
  }
  for (long long z_t92_start = 0; z_t92_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t92_start += SCALY_WIDTH_8_8_8_8) {
    lanes_26(z_t92_start, SCALY_WIDTH_8_8_8_8, s12);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_26(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s12);
#endif
  for (long long i_t92 = 0; i_t92 < 756; ++i_t92) {
    s12[((21 + ((i_t92 / 18) * 21)) + i_t92)] = (s77[i_t92] ? 1.0 : 0.0);
  }
  for (long long i_t93 = 0; i_t93 < 1638; ++i_t93) {
    s78[i_t93] = (s12[i_t93] != 0.0);
  }
  for (long long i_t94 = 0; i_t94 < 1638; ++i_t94) {
    s79[i_t94] = (s76[i_t94] || s78[i_t94]);
  }
  for (long long i_t95 = 0; i_t95 < 1638; ++i_t95) {
    s12[i_t95] = (s79[i_t95] ? 1.0 : 0.0);
  }
  for (long long i_t96 = 0; i_t96 < 126; ++i_t96) {
    s80[i_t96] = (s12[(((i_t96 / 3) * 39) + (18 + (i_t96 % 3)))] != 0.0);
  }
  for (long long i_t97 = 0; i_t97 < 126; ++i_t97) {
    s81[i_t97] = (s39[i_t97] || s80[i_t97]);
  }
  for (long long j_t98_0 = 0; j_t98_0 < 3; ++j_t98_0) {
    s50[j_t98_0] = 0.0;
  }
  for (long long j_t98_1_start = 0; j_t98_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t98_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_27(j_t98_1_start, SCALY_WIDTH_8_8_8_8, s1, s50);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_27(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s1, s50);
#endif
  for (long long it_t99 = 0; it_t99 < 1; ++it_t99) {
    int64_t v67 = (3 * it_t99);
    link_adj_3b380608b7_support_raw((s32 + v67), (s32 + (3 + v67)), (s46 + v67), (s70 + (it_t99 * 6)));
  }
  for (long long it_t99_2 = 0; it_t99_2 < 6; ++it_t99_2) {
    int64_t v68 = (1 + it_t99_2);
    int64_t v69 = (3 * v68);
    link_adj_3b380608b7_raw((s32 + v69), (s32 + (3 + v69)), (s46 + v69), (s70 + (v68 * 6)));
  }
  for (long long z_t100 = 0; z_t100 < 3; ++z_t100) {
    s82[(21 + z_t100)] = 0.0;
  }
  for (long long i_t100_start = 0; i_t100_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t100_start += SCALY_WIDTH_8_8_8_8) {
    lanes_28(i_t100_start, SCALY_WIDTH_8_8_8_8, s70, s82);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_28(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s70, s82);
#endif
  for (long long i_t100_2_start = 0; i_t100_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t100_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_29(i_t100_2_start, SCALY_WIDTH_8_8_8_8, s70, s82);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_29(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s70, s82);
#endif
  for (long long z_t101_start = 0; z_t101_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t101_start += SCALY_WIDTH_8_8_8_8) {
    lanes_30(z_t101_start, SCALY_WIDTH_8_8_8_8, s83);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_30(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s83);
#endif
  for (long long i_t101_start = 0; i_t101_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t101_start += SCALY_WIDTH_8_8_8_8) {
    lanes_31(i_t101_start, SCALY_WIDTH_8_8_8_8, s82, s83);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_31(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s82, s83);
#endif
  for (long long i_t101_2_start = 0; i_t101_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t101_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_32(i_t101_2_start, SCALY_WIDTH_8_8_8_8, s44, s83);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_32(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s44, s83);
#endif
  for (long long i_t102_start = 0; i_t102_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t102_start += SCALY_WIDTH_8_8_8_8) {
    lanes_33(i_t102_start, SCALY_WIDTH_8_8_8_8, s43, s83, s84);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_33(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s43, s83, s84);
#endif
  for (long long i_t103_start = 0; i_t103_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t103_start += SCALY_WIDTH_8_8_8_8) {
    lanes_34(i_t103_start, SCALY_WIDTH_8_8_8_8, s84, s85);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_34(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s84, s85);
#endif
  for (long long z_t104_start = 0; z_t104_start <= 21 - SCALY_WIDTH_8_8_8_8; z_t104_start += SCALY_WIDTH_8_8_8_8) {
    lanes_35(z_t104_start, SCALY_WIDTH_8_8_8_8, s86);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_35(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s86);
#endif
  for (long long i_t104_start = 0; i_t104_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t104_start += SCALY_WIDTH_8_8_8_8) {
    lanes_36(i_t104_start, SCALY_WIDTH_8_8_8_8, s85, s86);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_36(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s85, s86);
#endif
  for (long long i_t104_2_start = 0; i_t104_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t104_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_37(i_t104_2_start, SCALY_WIDTH_8_8_8_8, s85, s86);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_37(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s85, s86);
#endif
  for (long long it_t106 = 0; it_t106 < 1; ++it_t106) {
    int64_t v74 = (3 * it_t106);
    link_adj_3b380608b7_fwd_pack_6ac38f52b2_support_raw((s50 + v74), (s50 + (3 + v74)), (s86 + v74), (s87 + (it_t106 * 54)), (s88 + (it_t106 * 36)));
  }
  for (long long it_t106_2 = 0; it_t106_2 < 6; ++it_t106_2) {
    int64_t v75 = (1 + it_t106_2);
    int64_t v76 = (3 * v75);
    link_adj_3b380608b7_fwd_pack_6ac38f52b2_raw((s50 + v76), (s50 + (3 + v76)), (s86 + v76), (s87 + (v75 * 54)), (s88 + (v75 * 36)));
  }
  for (long long i_t107 = 0; i_t107 < 126; ++i_t107) {
    s89[i_t107] = ((s88[(((i_t107 / 18) * 18) + i_t107)] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t108 = 0; i_t108 < 126; ++i_t108) {
    s90[i_t108] = (s89[i_t108] ? 1.0 : 0.0);
  }
  for (long long i_t109 = 0; i_t109 < 39; ++i_t109) {
    s91[(3 + i_t109)] = (s90[((k16[i_t109] * 18) + k17[i_t109])] != 0.0);
  }
  for (long long i_t110 = 0; i_t110 < 1638; ++i_t110) {
    int64_t v77 = (i_t110 / 39);
    int64_t v78 = ((v77 * 42) + ((3 + (v77 * -39)) + i_t110));
    s92[((3 + (v77 * 3)) + i_t110)] = ((s91[((((v78 / 6) % 7) * 6) + (v78 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t111 = 0; i_t111 < 39; ++i_t111) {
    s93[(3 + i_t111)] = (s90[(6 + ((k16[i_t111] * 18) + k17[i_t111]))] != 0.0);
  }
  for (long long i_t112 = 0; i_t112 < 1638; ++i_t112) {
    int64_t v79 = (i_t112 / 39);
    int64_t v80 = ((v79 * 42) + ((3 + (v79 * -39)) + i_t112));
    s94[((3 + (v79 * 3)) + i_t112)] = ((s93[((((v80 / 6) % 7) * 6) + (v80 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t113 = 0; i_t113 < 1638; ++i_t113) {
    int64_t v81 = ((3 + ((i_t113 / 39) * 3)) + i_t113);
    s95[v81] = (s92[v81] || s94[v81]);
  }
  for (long long i_t114 = 0; i_t114 < 39; ++i_t114) {
    s96[(3 + i_t114)] = (s90[(12 + ((k16[i_t114] * 18) + k17[i_t114]))] != 0.0);
  }
  for (long long i_t115 = 0; i_t115 < 1638; ++i_t115) {
    int64_t v82 = (i_t115 / 39);
    int64_t v83 = ((v82 * 42) + ((3 + (v82 * -39)) + i_t115));
    s97[((3 + (v82 * 3)) + i_t115)] = ((s96[((((v83 / 6) % 7) * 6) + (v83 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t116 = 0; i_t116 < 1638; ++i_t116) {
    int64_t v84 = ((3 + ((i_t116 / 39) * 3)) + i_t116);
    s98[v84] = (s95[v84] || s97[v84]);
  }
  for (long long i_t117 = 0; i_t117 < 126; ++i_t117) {
    s99[i_t117] = ((s88[((18 + ((i_t117 / 18) * 18)) + i_t117)] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t118 = 0; i_t118 < 126; ++i_t118) {
    s90[i_t118] = (s99[i_t118] ? 1.0 : 0.0);
  }
  for (long long i_t119 = 0; i_t119 < 39; ++i_t119) {
    s100[(3 + i_t119)] = (s90[((k16[i_t119] * 18) + k17[i_t119])] != 0.0);
  }
  for (long long i_t120 = 0; i_t120 < 1638; ++i_t120) {
    int64_t v85 = (i_t120 / 39);
    int64_t v86 = ((v85 * 42) + ((3 + (v85 * -39)) + i_t120));
    s101[((3 + (v85 * 3)) + i_t120)] = ((s100[((((v86 / 6) % 7) * 6) + (v86 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t121 = 0; i_t121 < 1638; ++i_t121) {
    int64_t v87 = ((3 + ((i_t121 / 39) * 3)) + i_t121);
    s102[v87] = (s98[v87] || s101[v87]);
  }
  for (long long i_t122 = 0; i_t122 < 39; ++i_t122) {
    s103[(3 + i_t122)] = (s90[(6 + ((k16[i_t122] * 18) + k17[i_t122]))] != 0.0);
  }
  for (long long i_t123 = 0; i_t123 < 1638; ++i_t123) {
    int64_t v88 = (i_t123 / 39);
    int64_t v89 = ((v88 * 42) + ((3 + (v88 * -39)) + i_t123));
    s104[((3 + (v88 * 3)) + i_t123)] = ((s103[((((v89 / 6) % 7) * 6) + (v89 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t124 = 0; i_t124 < 1638; ++i_t124) {
    int64_t v90 = ((3 + ((i_t124 / 39) * 3)) + i_t124);
    s105[v90] = (s102[v90] || s104[v90]);
  }
  for (long long i_t125 = 0; i_t125 < 39; ++i_t125) {
    s106[(3 + i_t125)] = (s90[(12 + ((k16[i_t125] * 18) + k17[i_t125]))] != 0.0);
  }
  for (long long i_t126 = 0; i_t126 < 1638; ++i_t126) {
    int64_t v91 = (i_t126 / 39);
    int64_t v92 = ((v91 * 42) + ((3 + (v91 * -39)) + i_t126));
    s107[((3 + (v91 * 3)) + i_t126)] = ((s106[((((v92 / 6) % 7) * 6) + (v92 % 6))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t127 = 0; i_t127 < 1638; ++i_t127) {
    int64_t v93 = ((3 + ((i_t127 / 39) * 3)) + i_t127);
    s108[v93] = (s105[v93] || s107[v93]);
  }
  for (long long i_t128 = 0; i_t128 < 756; ++i_t128) {
    s109[i_t128] = (s12[(((i_t128 / 18) * 39) + (21 + (i_t128 % 18)))] != 0.0);
  }
  for (long long i_t129 = 0; i_t129 < 756; ++i_t129) {
    s90[i_t129] = (s109[i_t129] ? 1.0 : 0.0);
  }
  for (long long z_t130_start = 0; z_t130_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t130_start += SCALY_WIDTH_8_8_8_8) {
    lanes_38(z_t130_start, SCALY_WIDTH_8_8_8_8, s110);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_38(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s110);
#endif
  for (long long i_t130 = 0; i_t130 < 756; ++i_t130) {
    s110[(((i_t130 / 18) * 3) + i_t130)] = s90[i_t130];
  }
  for (long long i_t131 = 0; i_t131 < 882; ++i_t131) {
    s111[i_t131] = (s110[i_t131] != 0.0);
  }
  for (long long z_t132_start = 0; z_t132_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t132_start += SCALY_WIDTH_8_8_8_8) {
    lanes_39(z_t132_start, SCALY_WIDTH_8_8_8_8, s110);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_39(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s110);
#endif
  for (long long i_t132 = 0; i_t132 < 756; ++i_t132) {
    s110[((3 + ((i_t132 / 18) * 3)) + i_t132)] = s90[i_t132];
  }
  for (long long i_t133 = 0; i_t133 < 882; ++i_t133) {
    s112[i_t133] = (s110[i_t133] != 0.0);
  }
  for (long long i_t134 = 0; i_t134 < 882; ++i_t134) {
    s113[i_t134] = (s111[i_t134] || s112[i_t134]);
  }
  for (long long i_t135 = 0; i_t135 < 882; ++i_t135) {
    s114[i_t135] = ((s113[i_t135] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t136 = 0; i_t136 < 882; ++i_t136) {
    s115[i_t136] = ((s114[i_t136] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t137 = 0; i_t137 < 882; ++i_t137) {
    s90[i_t137] = (s115[i_t137] ? 1.0 : 0.0);
  }
  for (long long i_t138 = 0; i_t138 < 1638; ++i_t138) {
    int64_t v94 = (i_t138 / 39);
    int64_t v95 = (i_t138 % 39);
    s116[((3 + (v94 * 3)) + i_t138)] = (s90[(((((v94 * 42) + (k16[v95] * 6)) + k17[v95]) / 6) * 3)] != 0.0);
  }
  for (long long i_t139 = 0; i_t139 < 1638; ++i_t139) {
    int64_t v96 = (i_t139 / 39);
    s117[((3 + (v96 * 3)) + i_t139)] = ((s116[((v96 * 42) + ((3 + (v96 * -39)) + i_t139))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t140 = 0; i_t140 < 1638; ++i_t140) {
    int64_t v97 = ((3 + ((i_t140 / 39) * 3)) + i_t140);
    s118[v97] = (s108[v97] || s117[v97]);
  }
  for (long long i_t141 = 0; i_t141 < 1638; ++i_t141) {
    int64_t v98 = (i_t141 / 39);
    int64_t v99 = (i_t141 % 39);
    s119[((3 + (v98 * 3)) + i_t141)] = (s90[(1 + (((((v98 * 42) + (k16[v99] * 6)) + k17[v99]) / 6) * 3))] != 0.0);
  }
  for (long long i_t142 = 0; i_t142 < 1638; ++i_t142) {
    int64_t v100 = (i_t142 / 39);
    s120[((3 + (v100 * 3)) + i_t142)] = ((s119[((v100 * 42) + ((3 + (v100 * -39)) + i_t142))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t143 = 0; i_t143 < 1638; ++i_t143) {
    int64_t v101 = ((3 + ((i_t143 / 39) * 3)) + i_t143);
    s121[v101] = (s118[v101] || s120[v101]);
  }
  for (long long i_t144 = 0; i_t144 < 1638; ++i_t144) {
    int64_t v102 = (i_t144 / 39);
    int64_t v103 = (i_t144 % 39);
    s122[((3 + (v102 * 3)) + i_t144)] = (s90[(2 + (((((v102 * 42) + (k16[v103] * 6)) + k17[v103]) / 6) * 3))] != 0.0);
  }
  for (long long i_t145 = 0; i_t145 < 1638; ++i_t145) {
    int64_t v104 = (i_t145 / 39);
    s123[((3 + (v104 * 3)) + i_t145)] = ((s122[((v104 * 42) + ((3 + (v104 * -39)) + i_t145))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t146 = 0; i_t146 < 1638; ++i_t146) {
    int64_t v105 = ((3 + ((i_t146 / 39) * 3)) + i_t146);
    s124[v105] = (s121[v105] || s123[v105]);
  }
  for (long long i_t147 = 0; i_t147 < 1638; ++i_t147) {
    int64_t v106 = (i_t147 / 39);
    s90[((3 + (v106 * 3)) + i_t147)] = (s124[((v106 * 42) + ((3 + (v106 * -39)) + i_t147))] ? 1.0 : 0.0);
  }
  for (long long i_t148 = 0; i_t148 < 756; ++i_t148) {
    int64_t v107 = (i_t148 / 18);
    int64_t v108 = ((v107 * 21) + ((3 + (v107 * -18)) + i_t148));
    s125[((3 + (v107 * 3)) + i_t148)] = (s90[(((v108 / 3) * 3) + v108)] != 0.0);
  }
  for (long long z_t149 = 0; z_t149 < 126; ++z_t149) {
    s110[((21 + ((z_t149 / 3) * 21)) + z_t149)] = 0.0;
  }
  for (long long i_t149 = 0; i_t149 < 756; ++i_t149) {
    int64_t v109 = (i_t149 / 18);
    s110[((3 + (v109 * 6)) + i_t149)] = (s125[((3 + (v109 * 3)) + i_t149)] ? 1.0 : 0.0);
  }
  for (long long i_t150 = 0; i_t150 < 882; ++i_t150) {
    int64_t v110 = (i_t150 / 21);
    s126[((3 + (v110 * 3)) + i_t150)] = (s110[((v110 * 24) + ((3 + (v110 * -21)) + i_t150))] != 0.0);
  }
  for (long long i_t151 = 0; i_t151 < 882; ++i_t151) {
    s127[i_t151] = (s90[((3 + ((i_t151 / 3) * 3)) + i_t151)] != 0.0);
  }
  for (long long i_t152 = 0; i_t152 < 882; ++i_t152) {
    s90[((3 + ((i_t152 / 21) * 3)) + i_t152)] = (s127[i_t152] ? 1.0 : 0.0);
  }
  for (long long i_t153 = 0; i_t153 < 882; ++i_t153) {
    int64_t v111 = (i_t153 / 21);
    s128[((3 + (v111 * 3)) + i_t153)] = (s90[((v111 * 24) + ((3 + (v111 * -21)) + i_t153))] != 0.0);
  }
  for (long long i_t154 = 0; i_t154 < 882; ++i_t154) {
    int64_t v112 = ((3 + ((i_t154 / 21) * 3)) + i_t154);
    s129[v112] = (s126[v112] || s128[v112]);
  }
  for (long long i_t155 = 0; i_t155 < 882; ++i_t155) {
    s130[i_t155] = ((s129[(((i_t155 / 21) * 24) + (3 + (i_t155 % 21)))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long z_t156_start = 0; z_t156_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t156_start += SCALY_WIDTH_8_8_8_8) {
    lanes_40(z_t156_start, SCALY_WIDTH_8_8_8_8, s90);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_40(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s90);
#endif
  for (long long i_t156 = 0; i_t156 < 882; ++i_t156) {
    s90[(((i_t156 / 21) * 18) + i_t156)] = (s130[i_t156] ? 1.0 : 0.0);
  }
  for (long long i_t157 = 0; i_t157 < 1638; ++i_t157) {
    s131[i_t157] = (s90[i_t157] != 0.0);
  }
  for (long long i_t158 = 0; i_t158 < 756; ++i_t158) {
    s132[i_t158] = (s12[(((i_t158 / 18) * 39) + (i_t158 % 18))] != 0.0);
  }
  for (long long z_t159_start = 0; z_t159_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t159_start += SCALY_WIDTH_8_8_8_8) {
    lanes_41(z_t159_start, SCALY_WIDTH_8_8_8_8, s12);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_41(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s12);
#endif
  for (long long i_t159 = 0; i_t159 < 756; ++i_t159) {
    s12[((21 + ((i_t159 / 18) * 21)) + i_t159)] = (s132[i_t159] ? 1.0 : 0.0);
  }
  for (long long i_t160 = 0; i_t160 < 1638; ++i_t160) {
    s133[i_t160] = (s12[i_t160] != 0.0);
  }
  for (long long i_t161 = 0; i_t161 < 1638; ++i_t161) {
    s134[i_t161] = (s131[i_t161] || s133[i_t161]);
  }
  for (long long i_t162 = 0; i_t162 < 1638; ++i_t162) {
    s12[i_t162] = (s134[i_t162] ? 1.0 : 0.0);
  }
  for (long long i_t163 = 0; i_t163 < 126; ++i_t163) {
    s135[i_t163] = (s12[(((i_t163 / 3) * 39) + (18 + (i_t163 % 3)))] != 0.0);
  }
  ode_fwd_b2b27b3602_raw(t0, s90);
  for (long long i_t165_start = 0; i_t165_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t165_start += SCALY_WIDTH_8_8_8_8) {
    lanes_42(i_t165_start, SCALY_WIDTH_8_8_8_8, s110, s90);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_42(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s110, s90);
#endif
  for (long long i_t166_start = 0; i_t166_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t166_start += SCALY_WIDTH_8_8_8_8) {
    lanes_43(i_t166_start, SCALY_WIDTH_8_8_8_8, k167, s110, s136);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_43(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, k167, s110, s136);
#endif
  ode_fwd_f247c795c0_support_raw(s1, s136, s137);
  for (long long i_t169_start = 0; i_t169_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t169_start += SCALY_WIDTH_8_8_8_8) {
    lanes_44(i_t169_start, SCALY_WIDTH_8_8_8_8, s137, s138);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_44(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s137, s138);
#endif
  for (long long i_t170_start = 0; i_t170_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t170_start += SCALY_WIDTH_8_8_8_8) {
    lanes_45(i_t170_start, SCALY_WIDTH_8_8_8_8, k167, s138, s139);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_45(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, k167, s138, s139);
#endif
  ode_fwd_f247c795c0_support_2_raw(s3, s139, s140);
  for (long long i_t172 = 0; i_t172 < 882; ++i_t172) {
    int64_t v113 = (i_t172 / 21);
    s90[((v113 * 18) + i_t172)] = (0.080000000000000002 * s140[((v113 * 39) + ((v113 * -21) + i_t172))]);
  }
  for (long long i_t173 = 0; i_t173 < 882; ++i_t173) {
    int64_t v114 = (((i_t173 / 21) * 18) + i_t173);
    s110[v114] = (k167[v114] + s90[v114]);
  }
  for (long long j_t174_0_0 = 0; j_t174_0_0 < 42; ++j_t174_0_0) {
    for (long long j_t174_0 = 0; j_t174_0 < 3; ++j_t174_0) {
      s90[((j_t174_0_0 * 24) + j_t174_0)] = 0.0;
    }
  }
  for (long long j_t174_1_0 = 0; j_t174_1_0 < 42; ++j_t174_1_0) {
    for (long long j_t174_1_start = 0; j_t174_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t174_1_start += SCALY_WIDTH_8_8_8_8) {
      lanes_46(j_t174_1_start, SCALY_WIDTH_8_8_8_8, s110, s90, j_t174_1_0);
    }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_46(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s110, s90, j_t174_1_0);
#endif
  }
  for (long long i_t175 = 0; i_t175 < 126; ++i_t175) {
    int64_t v115 = (((i_t175 / 18) * 18) + i_t175);
    s110[i_t175] = (s11[i_t175] ? (s10[v115] ? s9[v115] : 0.0) : 0.0);
  }
  for (long long i_t176_start = 0; i_t176_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t176_start += SCALY_WIDTH_8_8_8_8) {
    lanes_47(i_t176_start, SCALY_WIDTH_8_8_8_8, s110, s137);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_47(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s110, s137);
#endif
  for (long long i_t177 = 0; i_t177 < 1638; ++i_t177) {
    int64_t v117 = (i_t177 / 39);
    int64_t v118 = (i_t177 % 39);
    int64_t v119 = (k16[v118] * 6);
    int64_t v120 = k17[v118];
    int64_t v121 = (((v117 * 42) + v119) + v120);
    s138[((3 + (v117 * 3)) + i_t177)] = (s90[(((v121 / 42) * 3) + ((v121 / 6) * 3))] * s137[(v119 + v120)]);
  }
  for (long long i_t178 = 0; i_t178 < 1638; ++i_t178) {
    int64_t v122 = (i_t178 / 39);
    int64_t v123 = (i_t178 % 39);
    int64_t v124 = (k16[v123] * 6);
    int64_t v125 = k17[v123];
    s137[((3 + (v122 * 3)) + i_t178)] = (s13[(v124 + v125)] ? s138[(((v122 * 42) + v124) + v125)] : 0.0);
  }
  for (long long i_t179 = 0; i_t179 < 1638; ++i_t179) {
    int64_t v126 = (i_t179 / 39);
    int64_t v127 = ((v126 * 42) + ((3 + (v126 * -39)) + i_t179));
    s138[((3 + (v126 * 3)) + i_t179)] = (s14[v127] ? s137[v127] : 0.0);
  }
  for (long long i_t180_start = 0; i_t180_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t180_start += SCALY_WIDTH_8_8_8_8) {
    lanes_48(i_t180_start, SCALY_WIDTH_8_8_8_8, s110, s137);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_48(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s110, s137);
#endif
  for (long long i_t181 = 0; i_t181 < 1638; ++i_t181) {
    int64_t v129 = (i_t181 / 39);
    int64_t v130 = (i_t181 % 39);
    int64_t v131 = (k16[v130] * 6);
    int64_t v132 = k17[v130];
    int64_t v133 = (((v129 * 42) + v131) + v132);
    s140[((3 + (v129 * 3)) + i_t181)] = (s90[((1 + ((v133 / 42) * 3)) + ((v133 / 6) * 3))] * s137[(v131 + v132)]);
  }
  for (long long i_t182 = 0; i_t182 < 1638; ++i_t182) {
    int64_t v134 = (i_t182 / 39);
    int64_t v135 = (i_t182 % 39);
    int64_t v136 = (k16[v135] * 6);
    int64_t v137 = k17[v135];
    s137[((3 + (v134 * 3)) + i_t182)] = (s15[(v136 + v137)] ? s140[(((v134 * 42) + v136) + v137)] : 0.0);
  }
  for (long long i_t183 = 0; i_t183 < 1638; ++i_t183) {
    int64_t v138 = (i_t183 / 39);
    int64_t v139 = ((v138 * 42) + ((3 + (v138 * -39)) + i_t183));
    s140[((3 + (v138 * 3)) + i_t183)] = (s16[v139] ? s137[v139] : 0.0);
  }
  for (long long i_t184 = 0; i_t184 < 1638; ++i_t184) {
    int64_t v140 = ((3 + ((i_t184 / 39) * 3)) + i_t184);
    s137[v140] = (s138[v140] + s140[v140]);
  }
  for (long long i_t185 = 0; i_t185 < 1638; ++i_t185) {
    int64_t v141 = (i_t185 / 39);
    int64_t v142 = ((v141 * 42) + ((3 + (v141 * -39)) + i_t185));
    s138[((3 + (v141 * 3)) + i_t185)] = (s17[v142] ? s137[v142] : 0.0);
  }
  for (long long i_t186_start = 0; i_t186_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t186_start += SCALY_WIDTH_8_8_8_8) {
    lanes_49(i_t186_start, SCALY_WIDTH_8_8_8_8, s110, s137);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_49(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s110, s137);
#endif
  for (long long i_t187 = 0; i_t187 < 1638; ++i_t187) {
    int64_t v144 = (i_t187 / 39);
    int64_t v145 = (i_t187 % 39);
    int64_t v146 = (k16[v145] * 6);
    int64_t v147 = k17[v145];
    int64_t v148 = (((v144 * 42) + v146) + v147);
    s110[((3 + (v144 * 3)) + i_t187)] = (s90[((2 + ((v148 / 42) * 3)) + ((v148 / 6) * 3))] * s137[(v146 + v147)]);
  }
  for (long long i_t188 = 0; i_t188 < 1638; ++i_t188) {
    int64_t v149 = (i_t188 / 39);
    int64_t v150 = (i_t188 % 39);
    int64_t v151 = (k16[v150] * 6);
    int64_t v152 = k17[v150];
    s137[((3 + (v149 * 3)) + i_t188)] = (s18[(v151 + v152)] ? s110[(((v149 * 42) + v151) + v152)] : 0.0);
  }
  for (long long i_t189 = 0; i_t189 < 1638; ++i_t189) {
    int64_t v153 = (i_t189 / 39);
    int64_t v154 = ((v153 * 42) + ((3 + (v153 * -39)) + i_t189));
    s110[((3 + (v153 * 3)) + i_t189)] = (s19[v154] ? s137[v154] : 0.0);
  }
  for (long long i_t190 = 0; i_t190 < 1638; ++i_t190) {
    int64_t v155 = ((3 + ((i_t190 / 39) * 3)) + i_t190);
    s137[v155] = (s138[v155] + s110[v155]);
  }
  for (long long i_t191 = 0; i_t191 < 1638; ++i_t191) {
    int64_t v156 = (i_t191 / 39);
    int64_t v157 = ((v156 * 42) + ((3 + (v156 * -39)) + i_t191));
    s110[((3 + (v156 * 3)) + i_t191)] = (s20[v157] ? s137[v157] : 0.0);
  }
  for (long long i_t192 = 0; i_t192 < 126; ++i_t192) {
    int64_t v158 = ((18 + ((i_t192 / 18) * 18)) + i_t192);
    s137[i_t192] = (s21[i_t192] ? (s10[v158] ? s9[v158] : 0.0) : 0.0);
  }
  for (long long i_t193_start = 0; i_t193_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t193_start += SCALY_WIDTH_8_8_8_8) {
    lanes_50(i_t193_start, SCALY_WIDTH_8_8_8_8, s137, s9);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_50(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s137, s9);
#endif
  for (long long i_t194 = 0; i_t194 < 1638; ++i_t194) {
    int64_t v160 = (i_t194 / 39);
    int64_t v161 = (i_t194 % 39);
    int64_t v162 = (k16[v161] * 6);
    int64_t v163 = k17[v161];
    int64_t v164 = (((v160 * 42) + v162) + v163);
    s138[((3 + (v160 * 3)) + i_t194)] = (s90[((3 + ((v164 / 42) * 3)) + ((v164 / 6) * 3))] * s9[(v162 + v163)]);
  }
  for (long long i_t195 = 0; i_t195 < 1638; ++i_t195) {
    int64_t v165 = (i_t195 / 39);
    int64_t v166 = (i_t195 % 39);
    int64_t v167 = (k16[v166] * 6);
    int64_t v168 = k17[v166];
    s9[((3 + (v165 * 3)) + i_t195)] = (s22[(v167 + v168)] ? s138[(((v165 * 42) + v167) + v168)] : 0.0);
  }
  for (long long i_t196 = 0; i_t196 < 1638; ++i_t196) {
    int64_t v169 = (i_t196 / 39);
    int64_t v170 = ((v169 * 42) + ((3 + (v169 * -39)) + i_t196));
    s138[((3 + (v169 * 3)) + i_t196)] = (s23[v170] ? s9[v170] : 0.0);
  }
  for (long long i_t197 = 0; i_t197 < 1638; ++i_t197) {
    int64_t v171 = ((3 + ((i_t197 / 39) * 3)) + i_t197);
    s9[v171] = (s110[v171] + s138[v171]);
  }
  for (long long i_t198 = 0; i_t198 < 1638; ++i_t198) {
    int64_t v172 = (i_t198 / 39);
    int64_t v173 = ((v172 * 42) + ((3 + (v172 * -39)) + i_t198));
    s110[((3 + (v172 * 3)) + i_t198)] = (s24[v173] ? s9[v173] : 0.0);
  }
  for (long long i_t199_start = 0; i_t199_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t199_start += SCALY_WIDTH_8_8_8_8) {
    lanes_51(i_t199_start, SCALY_WIDTH_8_8_8_8, s137, s9);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_51(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s137, s9);
#endif
  for (long long i_t200 = 0; i_t200 < 1638; ++i_t200) {
    int64_t v175 = (i_t200 / 39);
    int64_t v176 = (i_t200 % 39);
    int64_t v177 = (k16[v176] * 6);
    int64_t v178 = k17[v176];
    int64_t v179 = (((v175 * 42) + v177) + v178);
    s138[((3 + (v175 * 3)) + i_t200)] = (s90[((4 + ((v179 / 42) * 3)) + ((v179 / 6) * 3))] * s9[(v177 + v178)]);
  }
  for (long long i_t201 = 0; i_t201 < 1638; ++i_t201) {
    int64_t v180 = (i_t201 / 39);
    int64_t v181 = (i_t201 % 39);
    int64_t v182 = (k16[v181] * 6);
    int64_t v183 = k17[v181];
    s9[((3 + (v180 * 3)) + i_t201)] = (s25[(v182 + v183)] ? s138[(((v180 * 42) + v182) + v183)] : 0.0);
  }
  for (long long i_t202 = 0; i_t202 < 1638; ++i_t202) {
    int64_t v184 = (i_t202 / 39);
    int64_t v185 = ((v184 * 42) + ((3 + (v184 * -39)) + i_t202));
    s138[((3 + (v184 * 3)) + i_t202)] = (s26[v185] ? s9[v185] : 0.0);
  }
  for (long long i_t203 = 0; i_t203 < 1638; ++i_t203) {
    int64_t v186 = ((3 + ((i_t203 / 39) * 3)) + i_t203);
    s9[v186] = (s110[v186] + s138[v186]);
  }
  for (long long i_t204 = 0; i_t204 < 1638; ++i_t204) {
    int64_t v187 = (i_t204 / 39);
    int64_t v188 = ((v187 * 42) + ((3 + (v187 * -39)) + i_t204));
    s110[((3 + (v187 * 3)) + i_t204)] = (s27[v188] ? s9[v188] : 0.0);
  }
  for (long long i_t205_start = 0; i_t205_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t205_start += SCALY_WIDTH_8_8_8_8) {
    lanes_52(i_t205_start, SCALY_WIDTH_8_8_8_8, s137, s9);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_52(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s137, s9);
#endif
  for (long long i_t206 = 0; i_t206 < 1638; ++i_t206) {
    int64_t v190 = (i_t206 / 39);
    int64_t v191 = (i_t206 % 39);
    int64_t v192 = (k16[v191] * 6);
    int64_t v193 = k17[v191];
    int64_t v194 = (((v190 * 42) + v192) + v193);
    s137[((3 + (v190 * 3)) + i_t206)] = (s90[((5 + ((v194 / 42) * 3)) + ((v194 / 6) * 3))] * s9[(v192 + v193)]);
  }
  for (long long i_t207 = 0; i_t207 < 1638; ++i_t207) {
    int64_t v195 = (i_t207 / 39);
    int64_t v196 = (i_t207 % 39);
    int64_t v197 = (k16[v196] * 6);
    int64_t v198 = k17[v196];
    s9[((3 + (v195 * 3)) + i_t207)] = (s28[(v197 + v198)] ? s137[(((v195 * 42) + v197) + v198)] : 0.0);
  }
  for (long long i_t208 = 0; i_t208 < 1638; ++i_t208) {
    int64_t v199 = (i_t208 / 39);
    int64_t v200 = ((v199 * 42) + ((3 + (v199 * -39)) + i_t208));
    s90[((3 + (v199 * 3)) + i_t208)] = (s29[v200] ? s9[v200] : 0.0);
  }
  for (long long i_t209 = 0; i_t209 < 1638; ++i_t209) {
    int64_t v201 = ((3 + ((i_t209 / 39) * 3)) + i_t209);
    s9[v201] = (s110[v201] + s90[v201]);
  }
  for (long long i_t210 = 0; i_t210 < 1638; ++i_t210) {
    int64_t v202 = (i_t210 / 39);
    int64_t v203 = ((v202 * 42) + ((3 + (v202 * -39)) + i_t210));
    s90[((3 + (v202 * 3)) + i_t210)] = (s30[v203] ? s9[v203] : 0.0);
  }
  for (long long i_t211 = 0; i_t211 < 756; ++i_t211) {
    int64_t v204 = (i_t211 / 18);
    int64_t v205 = ((v204 * 21) + ((3 + (v204 * -18)) + i_t211));
    s9[((3 + (v204 * 3)) + i_t211)] = (s31[v205] ? s90[(((v205 / 3) * 3) + v205)] : 0.0);
  }
  for (long long z_t212 = 0; z_t212 < 126; ++z_t212) {
    s110[((21 + ((z_t212 / 3) * 21)) + z_t212)] = 0.0;
  }
  for (long long i_t212 = 0; i_t212 < 756; ++i_t212) {
    int64_t v206 = (i_t212 / 18);
    s110[((3 + (v206 * 6)) + i_t212)] = s9[((3 + (v206 * 3)) + i_t212)];
  }
  for (long long i_t213 = 0; i_t213 < 882; ++i_t213) {
    int64_t v207 = (i_t213 / 21);
    int64_t v208 = ((v207 * 24) + ((3 + (v207 * -21)) + i_t213));
    s9[((3 + (v207 * 3)) + i_t213)] = (s33[v208] ? s110[v208] : 0.0);
  }
  for (long long i_t214 = 0; i_t214 < 882; ++i_t214) {
    s110[i_t214] = (s34[i_t214] ? s90[((3 + ((i_t214 / 3) * 3)) + i_t214)] : 0.0);
  }
  for (long long i_t215 = 0; i_t215 < 882; ++i_t215) {
    s90[((3 + ((i_t215 / 21) * 3)) + i_t215)] = s110[i_t215];
  }
  for (long long i_t216 = 0; i_t216 < 882; ++i_t216) {
    int64_t v209 = (i_t216 / 21);
    int64_t v210 = ((v209 * 24) + ((3 + (v209 * -21)) + i_t216));
    s110[((3 + (v209 * 3)) + i_t216)] = (s35[v210] ? s90[v210] : 0.0);
  }
  for (long long i_t217 = 0; i_t217 < 882; ++i_t217) {
    int64_t v211 = ((3 + ((i_t217 / 21) * 3)) + i_t217);
    s90[v211] = (s9[v211] + s110[v211]);
  }
  for (long long i_t218 = 0; i_t218 < 882; ++i_t218) {
    int64_t v212 = (i_t218 / 21);
    int64_t v213 = ((v212 * 24) + ((3 + (v212 * -21)) + i_t218));
    s9[((3 + (v212 * 3)) + i_t218)] = (s36[v213] ? s90[v213] : 0.0);
  }
  for (long long i_t219 = 0; i_t219 < 882; ++i_t219) {
    s90[i_t219] = (s37[i_t219] ? s9[(((i_t219 / 21) * 24) + (3 + (i_t219 % 21)))] : 0.0);
  }
  for (long long z_t220_start = 0; z_t220_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t220_start += SCALY_WIDTH_8_8_8_8) {
    lanes_53(z_t220_start, SCALY_WIDTH_8_8_8_8, s9);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_53(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s9);
#endif
  for (long long i_t220 = 0; i_t220 < 882; ++i_t220) {
    s9[(((i_t220 / 21) * 18) + i_t220)] = s90[i_t220];
  }
  for (long long i_t221 = 0; i_t221 < 882; ++i_t221) {
    int64_t v214 = (i_t221 / 21);
    s90[((v214 * 18) + i_t221)] = (0.080000000000000002 * s9[((v214 * 39) + ((v214 * -21) + i_t221))]);
  }
  for (long long i_t222 = 0; i_t222 < 882; ++i_t222) {
    int64_t v215 = (i_t222 / 21);
    int64_t v216 = ((v215 * 39) + ((v215 * -21) + i_t222));
    s110[((v215 * 18) + i_t222)] = (s38[v216] ? s90[v216] : 0.0);
  }
  for (long long i_t223 = 0; i_t223 < 126; ++i_t223) {
    s90[i_t223] = (s39[i_t223] ? s110[(((i_t223 / 3) * 39) + (18 + (i_t223 % 3)))] : 0.0);
  }
  for (long long j_t224_0_0 = 0; j_t224_0_0 < 42; ++j_t224_0_0) {
    for (long long j_t224_0 = 0; j_t224_0 < 3; ++j_t224_0) {
      s137[((j_t224_0_0 * 24) + j_t224_0)] = 0.0;
    }
  }
  for (long long j_t224_1_0 = 0; j_t224_1_0 < 42; ++j_t224_1_0) {
    for (long long j_t224_1_start = 0; j_t224_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t224_1_start += SCALY_WIDTH_8_8_8_8) {
      lanes_54(j_t224_1_start, SCALY_WIDTH_8_8_8_8, s137, s139, j_t224_1_0);
    }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_54(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s137, s139, j_t224_1_0);
#endif
  }
  for (long long i_t225 = 0; i_t225 < 126; ++i_t225) {
    int64_t v217 = (((i_t225 / 18) * 18) + i_t225);
    s138[i_t225] = (s49[i_t225] ? (s48[v217] ? s47[v217] : 0.0) : 0.0);
  }
  for (long long i_t226_start = 0; i_t226_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t226_start += SCALY_WIDTH_8_8_8_8) {
    lanes_55(i_t226_start, SCALY_WIDTH_8_8_8_8, s138, s139);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_55(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s138, s139);
#endif
  for (long long i_t227 = 0; i_t227 < 1638; ++i_t227) {
    int64_t v219 = (i_t227 / 39);
    int64_t v220 = (i_t227 % 39);
    int64_t v221 = (k16[v220] * 6);
    int64_t v222 = k17[v220];
    int64_t v223 = (((v219 * 42) + v221) + v222);
    s140[((3 + (v219 * 3)) + i_t227)] = (s137[(((v223 / 42) * 3) + ((v223 / 6) * 3))] * s139[(v221 + v222)]);
  }
  for (long long i_t228 = 0; i_t228 < 1638; ++i_t228) {
    int64_t v224 = (i_t228 / 39);
    int64_t v225 = (i_t228 % 39);
    int64_t v226 = (k16[v225] * 6);
    int64_t v227 = k17[v225];
    s139[((3 + (v224 * 3)) + i_t228)] = (s51[(v226 + v227)] ? s140[(((v224 * 42) + v226) + v227)] : 0.0);
  }
  for (long long i_t229 = 0; i_t229 < 1638; ++i_t229) {
    int64_t v228 = (i_t229 / 39);
    int64_t v229 = ((v228 * 42) + ((3 + (v228 * -39)) + i_t229));
    s140[((3 + (v228 * 3)) + i_t229)] = (s52[v229] ? s139[v229] : 0.0);
  }
  for (long long i_t230_start = 0; i_t230_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t230_start += SCALY_WIDTH_8_8_8_8) {
    lanes_56(i_t230_start, SCALY_WIDTH_8_8_8_8, s138, s139);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_56(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s138, s139);
#endif
  for (long long i_t231 = 0; i_t231 < 1638; ++i_t231) {
    int64_t v231 = (i_t231 / 39);
    int64_t v232 = (i_t231 % 39);
    int64_t v233 = (k16[v232] * 6);
    int64_t v234 = k17[v232];
    int64_t v235 = (((v231 * 42) + v233) + v234);
    s141[((3 + (v231 * 3)) + i_t231)] = (s137[((1 + ((v235 / 42) * 3)) + ((v235 / 6) * 3))] * s139[(v233 + v234)]);
  }
  for (long long i_t232 = 0; i_t232 < 1638; ++i_t232) {
    int64_t v236 = (i_t232 / 39);
    int64_t v237 = (i_t232 % 39);
    int64_t v238 = (k16[v237] * 6);
    int64_t v239 = k17[v237];
    s139[((3 + (v236 * 3)) + i_t232)] = (s53[(v238 + v239)] ? s141[(((v236 * 42) + v238) + v239)] : 0.0);
  }
  for (long long i_t233 = 0; i_t233 < 1638; ++i_t233) {
    int64_t v240 = (i_t233 / 39);
    int64_t v241 = ((v240 * 42) + ((3 + (v240 * -39)) + i_t233));
    s141[((3 + (v240 * 3)) + i_t233)] = (s54[v241] ? s139[v241] : 0.0);
  }
  for (long long i_t234 = 0; i_t234 < 1638; ++i_t234) {
    int64_t v242 = ((3 + ((i_t234 / 39) * 3)) + i_t234);
    s139[v242] = (s140[v242] + s141[v242]);
  }
  for (long long i_t235 = 0; i_t235 < 1638; ++i_t235) {
    int64_t v243 = (i_t235 / 39);
    int64_t v244 = ((v243 * 42) + ((3 + (v243 * -39)) + i_t235));
    s140[((3 + (v243 * 3)) + i_t235)] = (s55[v244] ? s139[v244] : 0.0);
  }
  for (long long i_t236_start = 0; i_t236_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t236_start += SCALY_WIDTH_8_8_8_8) {
    lanes_57(i_t236_start, SCALY_WIDTH_8_8_8_8, s138, s139);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_57(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s138, s139);
#endif
  for (long long i_t237 = 0; i_t237 < 1638; ++i_t237) {
    int64_t v246 = (i_t237 / 39);
    int64_t v247 = (i_t237 % 39);
    int64_t v248 = (k16[v247] * 6);
    int64_t v249 = k17[v247];
    int64_t v250 = (((v246 * 42) + v248) + v249);
    s138[((3 + (v246 * 3)) + i_t237)] = (s137[((2 + ((v250 / 42) * 3)) + ((v250 / 6) * 3))] * s139[(v248 + v249)]);
  }
  for (long long i_t238 = 0; i_t238 < 1638; ++i_t238) {
    int64_t v251 = (i_t238 / 39);
    int64_t v252 = (i_t238 % 39);
    int64_t v253 = (k16[v252] * 6);
    int64_t v254 = k17[v252];
    s139[((3 + (v251 * 3)) + i_t238)] = (s56[(v253 + v254)] ? s138[(((v251 * 42) + v253) + v254)] : 0.0);
  }
  for (long long i_t239 = 0; i_t239 < 1638; ++i_t239) {
    int64_t v255 = (i_t239 / 39);
    int64_t v256 = ((v255 * 42) + ((3 + (v255 * -39)) + i_t239));
    s138[((3 + (v255 * 3)) + i_t239)] = (s57[v256] ? s139[v256] : 0.0);
  }
  for (long long i_t240 = 0; i_t240 < 1638; ++i_t240) {
    int64_t v257 = ((3 + ((i_t240 / 39) * 3)) + i_t240);
    s139[v257] = (s140[v257] + s138[v257]);
  }
  for (long long i_t241 = 0; i_t241 < 1638; ++i_t241) {
    int64_t v258 = (i_t241 / 39);
    int64_t v259 = ((v258 * 42) + ((3 + (v258 * -39)) + i_t241));
    s138[((3 + (v258 * 3)) + i_t241)] = (s58[v259] ? s139[v259] : 0.0);
  }
  for (long long i_t242 = 0; i_t242 < 126; ++i_t242) {
    int64_t v260 = ((18 + ((i_t242 / 18) * 18)) + i_t242);
    s139[i_t242] = (s59[i_t242] ? (s48[v260] ? s47[v260] : 0.0) : 0.0);
  }
  for (long long i_t243_start = 0; i_t243_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t243_start += SCALY_WIDTH_8_8_8_8) {
    lanes_58(i_t243_start, SCALY_WIDTH_8_8_8_8, s139, s47);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_58(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s139, s47);
#endif
  for (long long i_t244 = 0; i_t244 < 1638; ++i_t244) {
    int64_t v262 = (i_t244 / 39);
    int64_t v263 = (i_t244 % 39);
    int64_t v264 = (k16[v263] * 6);
    int64_t v265 = k17[v263];
    int64_t v266 = (((v262 * 42) + v264) + v265);
    s140[((3 + (v262 * 3)) + i_t244)] = (s137[((3 + ((v266 / 42) * 3)) + ((v266 / 6) * 3))] * s47[(v264 + v265)]);
  }
  for (long long i_t245 = 0; i_t245 < 1638; ++i_t245) {
    int64_t v267 = (i_t245 / 39);
    int64_t v268 = (i_t245 % 39);
    int64_t v269 = (k16[v268] * 6);
    int64_t v270 = k17[v268];
    s47[((3 + (v267 * 3)) + i_t245)] = (s60[(v269 + v270)] ? s140[(((v267 * 42) + v269) + v270)] : 0.0);
  }
  for (long long i_t246 = 0; i_t246 < 1638; ++i_t246) {
    int64_t v271 = (i_t246 / 39);
    int64_t v272 = ((v271 * 42) + ((3 + (v271 * -39)) + i_t246));
    s140[((3 + (v271 * 3)) + i_t246)] = (s61[v272] ? s47[v272] : 0.0);
  }
  for (long long i_t247 = 0; i_t247 < 1638; ++i_t247) {
    int64_t v273 = ((3 + ((i_t247 / 39) * 3)) + i_t247);
    s47[v273] = (s138[v273] + s140[v273]);
  }
  for (long long i_t248 = 0; i_t248 < 1638; ++i_t248) {
    int64_t v274 = (i_t248 / 39);
    int64_t v275 = ((v274 * 42) + ((3 + (v274 * -39)) + i_t248));
    s138[((3 + (v274 * 3)) + i_t248)] = (s62[v275] ? s47[v275] : 0.0);
  }
  for (long long i_t249_start = 0; i_t249_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t249_start += SCALY_WIDTH_8_8_8_8) {
    lanes_59(i_t249_start, SCALY_WIDTH_8_8_8_8, s139, s47);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_59(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s139, s47);
#endif
  for (long long i_t250 = 0; i_t250 < 1638; ++i_t250) {
    int64_t v277 = (i_t250 / 39);
    int64_t v278 = (i_t250 % 39);
    int64_t v279 = (k16[v278] * 6);
    int64_t v280 = k17[v278];
    int64_t v281 = (((v277 * 42) + v279) + v280);
    s140[((3 + (v277 * 3)) + i_t250)] = (s137[((4 + ((v281 / 42) * 3)) + ((v281 / 6) * 3))] * s47[(v279 + v280)]);
  }
  for (long long i_t251 = 0; i_t251 < 1638; ++i_t251) {
    int64_t v282 = (i_t251 / 39);
    int64_t v283 = (i_t251 % 39);
    int64_t v284 = (k16[v283] * 6);
    int64_t v285 = k17[v283];
    s47[((3 + (v282 * 3)) + i_t251)] = (s63[(v284 + v285)] ? s140[(((v282 * 42) + v284) + v285)] : 0.0);
  }
  for (long long i_t252 = 0; i_t252 < 1638; ++i_t252) {
    int64_t v286 = (i_t252 / 39);
    int64_t v287 = ((v286 * 42) + ((3 + (v286 * -39)) + i_t252));
    s140[((3 + (v286 * 3)) + i_t252)] = (s64[v287] ? s47[v287] : 0.0);
  }
  for (long long i_t253 = 0; i_t253 < 1638; ++i_t253) {
    int64_t v288 = ((3 + ((i_t253 / 39) * 3)) + i_t253);
    s47[v288] = (s138[v288] + s140[v288]);
  }
  for (long long i_t254 = 0; i_t254 < 1638; ++i_t254) {
    int64_t v289 = (i_t254 / 39);
    int64_t v290 = ((v289 * 42) + ((3 + (v289 * -39)) + i_t254));
    s138[((3 + (v289 * 3)) + i_t254)] = (s65[v290] ? s47[v290] : 0.0);
  }
  for (long long i_t255_start = 0; i_t255_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t255_start += SCALY_WIDTH_8_8_8_8) {
    lanes_60(i_t255_start, SCALY_WIDTH_8_8_8_8, s139, s47);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_60(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s139, s47);
#endif
  for (long long i_t256 = 0; i_t256 < 1638; ++i_t256) {
    int64_t v292 = (i_t256 / 39);
    int64_t v293 = (i_t256 % 39);
    int64_t v294 = (k16[v293] * 6);
    int64_t v295 = k17[v293];
    int64_t v296 = (((v292 * 42) + v294) + v295);
    s139[((3 + (v292 * 3)) + i_t256)] = (s137[((5 + ((v296 / 42) * 3)) + ((v296 / 6) * 3))] * s47[(v294 + v295)]);
  }
  for (long long i_t257 = 0; i_t257 < 1638; ++i_t257) {
    int64_t v297 = (i_t257 / 39);
    int64_t v298 = (i_t257 % 39);
    int64_t v299 = (k16[v298] * 6);
    int64_t v300 = k17[v298];
    s47[((3 + (v297 * 3)) + i_t257)] = (s66[(v299 + v300)] ? s139[(((v297 * 42) + v299) + v300)] : 0.0);
  }
  for (long long i_t258 = 0; i_t258 < 1638; ++i_t258) {
    int64_t v301 = (i_t258 / 39);
    int64_t v302 = ((v301 * 42) + ((3 + (v301 * -39)) + i_t258));
    s137[((3 + (v301 * 3)) + i_t258)] = (s67[v302] ? s47[v302] : 0.0);
  }
  for (long long i_t259 = 0; i_t259 < 1638; ++i_t259) {
    int64_t v303 = ((3 + ((i_t259 / 39) * 3)) + i_t259);
    s47[v303] = (s138[v303] + s137[v303]);
  }
  for (long long i_t260 = 0; i_t260 < 1638; ++i_t260) {
    int64_t v304 = (i_t260 / 39);
    int64_t v305 = ((v304 * 42) + ((3 + (v304 * -39)) + i_t260));
    s137[((3 + (v304 * 3)) + i_t260)] = (s68[v305] ? s47[v305] : 0.0);
  }
  for (long long i_t261 = 0; i_t261 < 756; ++i_t261) {
    int64_t v306 = (i_t261 / 18);
    int64_t v307 = ((v306 * 21) + ((3 + (v306 * -18)) + i_t261));
    s47[((3 + (v306 * 3)) + i_t261)] = (s69[v307] ? s137[(((v307 / 3) * 3) + v307)] : 0.0);
  }
  for (long long z_t262 = 0; z_t262 < 126; ++z_t262) {
    s138[((21 + ((z_t262 / 3) * 21)) + z_t262)] = 0.0;
  }
  for (long long i_t262 = 0; i_t262 < 756; ++i_t262) {
    int64_t v308 = (i_t262 / 18);
    s138[((3 + (v308 * 6)) + i_t262)] = s47[((3 + (v308 * 3)) + i_t262)];
  }
  for (long long i_t263 = 0; i_t263 < 882; ++i_t263) {
    int64_t v309 = (i_t263 / 21);
    int64_t v310 = ((v309 * 24) + ((3 + (v309 * -21)) + i_t263));
    s47[((3 + (v309 * 3)) + i_t263)] = (s71[v310] ? s138[v310] : 0.0);
  }
  for (long long i_t264 = 0; i_t264 < 882; ++i_t264) {
    s138[i_t264] = (s72[i_t264] ? s137[((3 + ((i_t264 / 3) * 3)) + i_t264)] : 0.0);
  }
  for (long long i_t265 = 0; i_t265 < 882; ++i_t265) {
    s137[((3 + ((i_t265 / 21) * 3)) + i_t265)] = s138[i_t265];
  }
  for (long long i_t266 = 0; i_t266 < 882; ++i_t266) {
    int64_t v311 = (i_t266 / 21);
    int64_t v312 = ((v311 * 24) + ((3 + (v311 * -21)) + i_t266));
    s138[((3 + (v311 * 3)) + i_t266)] = (s73[v312] ? s137[v312] : 0.0);
  }
  for (long long i_t267 = 0; i_t267 < 882; ++i_t267) {
    int64_t v313 = ((3 + ((i_t267 / 21) * 3)) + i_t267);
    s137[v313] = (s47[v313] + s138[v313]);
  }
  for (long long i_t268 = 0; i_t268 < 882; ++i_t268) {
    int64_t v314 = (i_t268 / 21);
    int64_t v315 = ((v314 * 24) + ((3 + (v314 * -21)) + i_t268));
    s47[((3 + (v314 * 3)) + i_t268)] = (s74[v315] ? s137[v315] : 0.0);
  }
  for (long long i_t269 = 0; i_t269 < 882; ++i_t269) {
    s137[i_t269] = (s75[i_t269] ? s47[(((i_t269 / 21) * 24) + (3 + (i_t269 % 21)))] : 0.0);
  }
  for (long long z_t270_start = 0; z_t270_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t270_start += SCALY_WIDTH_8_8_8_8) {
    lanes_61(z_t270_start, SCALY_WIDTH_8_8_8_8, s47);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_61(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s47);
#endif
  for (long long i_t270 = 0; i_t270 < 882; ++i_t270) {
    s47[(((i_t270 / 21) * 18) + i_t270)] = s137[i_t270];
  }
  for (long long i_t271 = 0; i_t271 < 1638; ++i_t271) {
    s137[i_t271] = (s76[i_t271] ? s47[i_t271] : 0.0);
  }
  for (long long i_t272 = 0; i_t272 < 756; ++i_t272) {
    s47[i_t272] = (s77[i_t272] ? s110[(((i_t272 / 18) * 39) + (i_t272 % 18))] : 0.0);
  }
  for (long long z_t273_start = 0; z_t273_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t273_start += SCALY_WIDTH_8_8_8_8) {
    lanes_62(z_t273_start, SCALY_WIDTH_8_8_8_8, s110);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_62(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s110);
#endif
  for (long long i_t273 = 0; i_t273 < 756; ++i_t273) {
    s110[((21 + ((i_t273 / 18) * 21)) + i_t273)] = s47[i_t273];
  }
  for (long long i_t274 = 0; i_t274 < 1638; ++i_t274) {
    s47[i_t274] = (s78[i_t274] ? s110[i_t274] : 0.0);
  }
  for (long long i_t275_start = 0; i_t275_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t275_start += SCALY_WIDTH_8_8_8_8) {
    lanes_63(i_t275_start, SCALY_WIDTH_8_8_8_8, s110, s137, s47);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_63(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s110, s137, s47);
#endif
  for (long long i_t276_start = 0; i_t276_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t276_start += SCALY_WIDTH_8_8_8_8) {
    lanes_64(i_t276_start, SCALY_WIDTH_8_8_8_8, s110, s47);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_64(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s110, s47);
#endif
  for (long long i_t277 = 0; i_t277 < 1638; ++i_t277) {
    s137[i_t277] = (s79[i_t277] ? s47[i_t277] : 0.0);
  }
  for (long long i_t278 = 0; i_t278 < 126; ++i_t278) {
    s47[i_t278] = (s80[i_t278] ? s137[(((i_t278 / 3) * 39) + (18 + (i_t278 % 3)))] : 0.0);
  }
  for (long long i_t279_start = 0; i_t279_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t279_start += SCALY_WIDTH_8_8_8_8) {
    lanes_65(i_t279_start, SCALY_WIDTH_8_8_8_8, s138, s47, s90);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_65(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s138, s47, s90);
#endif
  for (long long i_t280 = 0; i_t280 < 126; ++i_t280) {
    s47[i_t280] = (s81[i_t280] ? s138[i_t280] : 0.0);
  }
  for (long long j_t281_0_0 = 0; j_t281_0_0 < 42; ++j_t281_0_0) {
    for (long long j_t281_0 = 0; j_t281_0 < 3; ++j_t281_0) {
      s90[((j_t281_0_0 * 24) + j_t281_0)] = 0.0;
    }
  }
  for (long long j_t281_1_0 = 0; j_t281_1_0 < 42; ++j_t281_1_0) {
    for (long long j_t281_1_start = 0; j_t281_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t281_1_start += SCALY_WIDTH_8_8_8_8) {
      lanes_66(j_t281_1_start, SCALY_WIDTH_8_8_8_8, s136, s90, j_t281_1_0);
    }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_66(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s136, s90, j_t281_1_0);
#endif
  }
  for (long long i_t282 = 0; i_t282 < 126; ++i_t282) {
    int64_t v316 = (i_t282 / 18);
    s136[i_t282] = (s89[i_t282] ? (s88[((v316 * 18) + i_t282)] ? s87[((v316 * 36) + i_t282)] : 0.0) : 0.0);
  }
  for (long long i_t283_start = 0; i_t283_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t283_start += SCALY_WIDTH_8_8_8_8) {
    lanes_67(i_t283_start, SCALY_WIDTH_8_8_8_8, s136, s138);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_67(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s136, s138);
#endif
  for (long long i_t284 = 0; i_t284 < 1638; ++i_t284) {
    int64_t v318 = (i_t284 / 39);
    int64_t v319 = (i_t284 % 39);
    int64_t v320 = (k16[v319] * 6);
    int64_t v321 = k17[v319];
    int64_t v322 = (((v318 * 42) + v320) + v321);
    s139[((3 + (v318 * 3)) + i_t284)] = (s90[(((v322 / 42) * 3) + ((v322 / 6) * 3))] * s138[(v320 + v321)]);
  }
  for (long long i_t285 = 0; i_t285 < 1638; ++i_t285) {
    int64_t v323 = (i_t285 / 39);
    int64_t v324 = (i_t285 % 39);
    int64_t v325 = (k16[v324] * 6);
    int64_t v326 = k17[v324];
    s138[((3 + (v323 * 3)) + i_t285)] = (s91[(v325 + v326)] ? s139[(((v323 * 42) + v325) + v326)] : 0.0);
  }
  for (long long i_t286 = 0; i_t286 < 1638; ++i_t286) {
    int64_t v327 = (i_t286 / 39);
    int64_t v328 = ((v327 * 42) + ((3 + (v327 * -39)) + i_t286));
    s139[((3 + (v327 * 3)) + i_t286)] = (s92[v328] ? s138[v328] : 0.0);
  }
  for (long long i_t287_start = 0; i_t287_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t287_start += SCALY_WIDTH_8_8_8_8) {
    lanes_68(i_t287_start, SCALY_WIDTH_8_8_8_8, s136, s138);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_68(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s136, s138);
#endif
  for (long long i_t288 = 0; i_t288 < 1638; ++i_t288) {
    int64_t v330 = (i_t288 / 39);
    int64_t v331 = (i_t288 % 39);
    int64_t v332 = (k16[v331] * 6);
    int64_t v333 = k17[v331];
    int64_t v334 = (((v330 * 42) + v332) + v333);
    s140[((3 + (v330 * 3)) + i_t288)] = (s90[((1 + ((v334 / 42) * 3)) + ((v334 / 6) * 3))] * s138[(v332 + v333)]);
  }
  for (long long i_t289 = 0; i_t289 < 1638; ++i_t289) {
    int64_t v335 = (i_t289 / 39);
    int64_t v336 = (i_t289 % 39);
    int64_t v337 = (k16[v336] * 6);
    int64_t v338 = k17[v336];
    s138[((3 + (v335 * 3)) + i_t289)] = (s93[(v337 + v338)] ? s140[(((v335 * 42) + v337) + v338)] : 0.0);
  }
  for (long long i_t290 = 0; i_t290 < 1638; ++i_t290) {
    int64_t v339 = (i_t290 / 39);
    int64_t v340 = ((v339 * 42) + ((3 + (v339 * -39)) + i_t290));
    s140[((3 + (v339 * 3)) + i_t290)] = (s94[v340] ? s138[v340] : 0.0);
  }
  for (long long i_t291 = 0; i_t291 < 1638; ++i_t291) {
    int64_t v341 = ((3 + ((i_t291 / 39) * 3)) + i_t291);
    s138[v341] = (s139[v341] + s140[v341]);
  }
  for (long long i_t292 = 0; i_t292 < 1638; ++i_t292) {
    int64_t v342 = (i_t292 / 39);
    int64_t v343 = ((v342 * 42) + ((3 + (v342 * -39)) + i_t292));
    s139[((3 + (v342 * 3)) + i_t292)] = (s95[v343] ? s138[v343] : 0.0);
  }
  for (long long i_t293_start = 0; i_t293_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t293_start += SCALY_WIDTH_8_8_8_8) {
    lanes_69(i_t293_start, SCALY_WIDTH_8_8_8_8, s136, s138);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_69(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s136, s138);
#endif
  for (long long i_t294 = 0; i_t294 < 1638; ++i_t294) {
    int64_t v345 = (i_t294 / 39);
    int64_t v346 = (i_t294 % 39);
    int64_t v347 = (k16[v346] * 6);
    int64_t v348 = k17[v346];
    int64_t v349 = (((v345 * 42) + v347) + v348);
    s136[((3 + (v345 * 3)) + i_t294)] = (s90[((2 + ((v349 / 42) * 3)) + ((v349 / 6) * 3))] * s138[(v347 + v348)]);
  }
  for (long long i_t295 = 0; i_t295 < 1638; ++i_t295) {
    int64_t v350 = (i_t295 / 39);
    int64_t v351 = (i_t295 % 39);
    int64_t v352 = (k16[v351] * 6);
    int64_t v353 = k17[v351];
    s138[((3 + (v350 * 3)) + i_t295)] = (s96[(v352 + v353)] ? s136[(((v350 * 42) + v352) + v353)] : 0.0);
  }
  for (long long i_t296 = 0; i_t296 < 1638; ++i_t296) {
    int64_t v354 = (i_t296 / 39);
    int64_t v355 = ((v354 * 42) + ((3 + (v354 * -39)) + i_t296));
    s136[((3 + (v354 * 3)) + i_t296)] = (s97[v355] ? s138[v355] : 0.0);
  }
  for (long long i_t297 = 0; i_t297 < 1638; ++i_t297) {
    int64_t v356 = ((3 + ((i_t297 / 39) * 3)) + i_t297);
    s138[v356] = (s139[v356] + s136[v356]);
  }
  for (long long i_t298 = 0; i_t298 < 1638; ++i_t298) {
    int64_t v357 = (i_t298 / 39);
    int64_t v358 = ((v357 * 42) + ((3 + (v357 * -39)) + i_t298));
    s136[((3 + (v357 * 3)) + i_t298)] = (s98[v358] ? s138[v358] : 0.0);
  }
  for (long long i_t299 = 0; i_t299 < 126; ++i_t299) {
    int64_t v359 = (i_t299 / 18);
    s138[i_t299] = (s99[i_t299] ? (s88[((18 + (v359 * 18)) + i_t299)] ? s87[((18 + (v359 * 36)) + i_t299)] : 0.0) : 0.0);
  }
  for (long long i_t300_start = 0; i_t300_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t300_start += SCALY_WIDTH_8_8_8_8) {
    lanes_70(i_t300_start, SCALY_WIDTH_8_8_8_8, s138, s139);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_70(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s138, s139);
#endif
  for (long long i_t301 = 0; i_t301 < 1638; ++i_t301) {
    int64_t v361 = (i_t301 / 39);
    int64_t v362 = (i_t301 % 39);
    int64_t v363 = (k16[v362] * 6);
    int64_t v364 = k17[v362];
    int64_t v365 = (((v361 * 42) + v363) + v364);
    s140[((3 + (v361 * 3)) + i_t301)] = (s90[((3 + ((v365 / 42) * 3)) + ((v365 / 6) * 3))] * s139[(v363 + v364)]);
  }
  for (long long i_t302 = 0; i_t302 < 1638; ++i_t302) {
    int64_t v366 = (i_t302 / 39);
    int64_t v367 = (i_t302 % 39);
    int64_t v368 = (k16[v367] * 6);
    int64_t v369 = k17[v367];
    s139[((3 + (v366 * 3)) + i_t302)] = (s100[(v368 + v369)] ? s140[(((v366 * 42) + v368) + v369)] : 0.0);
  }
  for (long long i_t303 = 0; i_t303 < 1638; ++i_t303) {
    int64_t v370 = (i_t303 / 39);
    int64_t v371 = ((v370 * 42) + ((3 + (v370 * -39)) + i_t303));
    s140[((3 + (v370 * 3)) + i_t303)] = (s101[v371] ? s139[v371] : 0.0);
  }
  for (long long i_t304 = 0; i_t304 < 1638; ++i_t304) {
    int64_t v372 = ((3 + ((i_t304 / 39) * 3)) + i_t304);
    s139[v372] = (s136[v372] + s140[v372]);
  }
  for (long long i_t305 = 0; i_t305 < 1638; ++i_t305) {
    int64_t v373 = (i_t305 / 39);
    int64_t v374 = ((v373 * 42) + ((3 + (v373 * -39)) + i_t305));
    s136[((3 + (v373 * 3)) + i_t305)] = (s102[v374] ? s139[v374] : 0.0);
  }
  for (long long i_t306_start = 0; i_t306_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t306_start += SCALY_WIDTH_8_8_8_8) {
    lanes_71(i_t306_start, SCALY_WIDTH_8_8_8_8, s138, s139);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_71(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s138, s139);
#endif
  for (long long i_t307 = 0; i_t307 < 1638; ++i_t307) {
    int64_t v376 = (i_t307 / 39);
    int64_t v377 = (i_t307 % 39);
    int64_t v378 = (k16[v377] * 6);
    int64_t v379 = k17[v377];
    int64_t v380 = (((v376 * 42) + v378) + v379);
    s140[((3 + (v376 * 3)) + i_t307)] = (s90[((4 + ((v380 / 42) * 3)) + ((v380 / 6) * 3))] * s139[(v378 + v379)]);
  }
  for (long long i_t308 = 0; i_t308 < 1638; ++i_t308) {
    int64_t v381 = (i_t308 / 39);
    int64_t v382 = (i_t308 % 39);
    int64_t v383 = (k16[v382] * 6);
    int64_t v384 = k17[v382];
    s139[((3 + (v381 * 3)) + i_t308)] = (s103[(v383 + v384)] ? s140[(((v381 * 42) + v383) + v384)] : 0.0);
  }
  for (long long i_t309 = 0; i_t309 < 1638; ++i_t309) {
    int64_t v385 = (i_t309 / 39);
    int64_t v386 = ((v385 * 42) + ((3 + (v385 * -39)) + i_t309));
    s140[((3 + (v385 * 3)) + i_t309)] = (s104[v386] ? s139[v386] : 0.0);
  }
  for (long long i_t310 = 0; i_t310 < 1638; ++i_t310) {
    int64_t v387 = ((3 + ((i_t310 / 39) * 3)) + i_t310);
    s139[v387] = (s136[v387] + s140[v387]);
  }
  for (long long i_t311 = 0; i_t311 < 1638; ++i_t311) {
    int64_t v388 = (i_t311 / 39);
    int64_t v389 = ((v388 * 42) + ((3 + (v388 * -39)) + i_t311));
    s136[((3 + (v388 * 3)) + i_t311)] = (s105[v389] ? s139[v389] : 0.0);
  }
  for (long long i_t312_start = 0; i_t312_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t312_start += SCALY_WIDTH_8_8_8_8) {
    lanes_72(i_t312_start, SCALY_WIDTH_8_8_8_8, s138, s139);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_72(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s138, s139);
#endif
  for (long long i_t313 = 0; i_t313 < 1638; ++i_t313) {
    int64_t v391 = (i_t313 / 39);
    int64_t v392 = (i_t313 % 39);
    int64_t v393 = (k16[v392] * 6);
    int64_t v394 = k17[v392];
    int64_t v395 = (((v391 * 42) + v393) + v394);
    s138[((3 + (v391 * 3)) + i_t313)] = (s90[((5 + ((v395 / 42) * 3)) + ((v395 / 6) * 3))] * s139[(v393 + v394)]);
  }
  for (long long i_t314 = 0; i_t314 < 1638; ++i_t314) {
    int64_t v396 = (i_t314 / 39);
    int64_t v397 = (i_t314 % 39);
    int64_t v398 = (k16[v397] * 6);
    int64_t v399 = k17[v397];
    s90[((3 + (v396 * 3)) + i_t314)] = (s106[(v398 + v399)] ? s138[(((v396 * 42) + v398) + v399)] : 0.0);
  }
  for (long long i_t315 = 0; i_t315 < 1638; ++i_t315) {
    int64_t v400 = (i_t315 / 39);
    int64_t v401 = ((v400 * 42) + ((3 + (v400 * -39)) + i_t315));
    s138[((3 + (v400 * 3)) + i_t315)] = (s107[v401] ? s90[v401] : 0.0);
  }
  for (long long i_t316 = 0; i_t316 < 1638; ++i_t316) {
    int64_t v402 = ((3 + ((i_t316 / 39) * 3)) + i_t316);
    s90[v402] = (s136[v402] + s138[v402]);
  }
  for (long long i_t317 = 0; i_t317 < 1638; ++i_t317) {
    int64_t v403 = (i_t317 / 39);
    int64_t v404 = ((v403 * 42) + ((3 + (v403 * -39)) + i_t317));
    s136[((3 + (v403 * 3)) + i_t317)] = (s108[v404] ? s90[v404] : 0.0);
  }
  for (long long i_t318_start = 0; i_t318_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t318_start += SCALY_WIDTH_8_8_8_8) {
    lanes_73(i_t318_start, SCALY_WIDTH_8_8_8_8, s137, s90);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_73(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s137, s90);
#endif
  for (long long i_t319_start = 0; i_t319_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t319_start += SCALY_WIDTH_8_8_8_8) {
    lanes_74(i_t319_start, SCALY_WIDTH_8_8_8_8, s138, s90);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_74(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s138, s90);
#endif
  for (long long i_t320 = 0; i_t320 < 756; ++i_t320) {
    s139[i_t320] = (s109[i_t320] ? s138[i_t320] : 0.0);
  }
  for (long long z_t321_start = 0; z_t321_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t321_start += SCALY_WIDTH_8_8_8_8) {
    lanes_75(z_t321_start, SCALY_WIDTH_8_8_8_8, s138);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_75(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s138);
#endif
  for (long long i_t321 = 0; i_t321 < 756; ++i_t321) {
    s138[(((i_t321 / 18) * 3) + i_t321)] = s139[i_t321];
  }
  for (long long i_t322 = 0; i_t322 < 882; ++i_t322) {
    s139[i_t322] = (s111[i_t322] ? s138[i_t322] : 0.0);
  }
  for (long long i_t323 = 0; i_t323 < 756; ++i_t323) {
    s138[i_t323] = (s109[i_t323] ? s90[i_t323] : 0.0);
  }
  for (long long z_t324_start = 0; z_t324_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t324_start += SCALY_WIDTH_8_8_8_8) {
    lanes_76(z_t324_start, SCALY_WIDTH_8_8_8_8, s90);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_76(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s90);
#endif
  for (long long i_t324 = 0; i_t324 < 756; ++i_t324) {
    s90[((3 + ((i_t324 / 18) * 3)) + i_t324)] = s138[i_t324];
  }
  for (long long i_t325 = 0; i_t325 < 882; ++i_t325) {
    s138[i_t325] = (s112[i_t325] ? s90[i_t325] : 0.0);
  }
  for (long long i_t326_start = 0; i_t326_start <= 882 - SCALY_WIDTH_8_8_8_8; i_t326_start += SCALY_WIDTH_8_8_8_8) {
    lanes_77(i_t326_start, SCALY_WIDTH_8_8_8_8, s138, s139, s90);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_77(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s138, s139, s90);
#endif
  for (long long i_t327 = 0; i_t327 < 882; ++i_t327) {
    s138[i_t327] = (s113[i_t327] ? s90[i_t327] : 0.0);
  }
  for (long long i_t328 = 0; i_t328 < 882; ++i_t328) {
    s90[i_t328] = (s114[i_t328] ? s138[i_t328] : 0.0);
  }
  for (long long i_t329 = 0; i_t329 < 882; ++i_t329) {
    s138[i_t329] = (s115[i_t329] ? s90[i_t329] : 0.0);
  }
  for (long long i_t330_start = 0; i_t330_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t330_start += SCALY_WIDTH_8_8_8_8) {
    lanes_78(i_t330_start, SCALY_WIDTH_8_8_8_8, s87, s90);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_78(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s87, s90);
#endif
  for (long long i_t331 = 0; i_t331 < 1638; ++i_t331) {
    int64_t v407 = (i_t331 / 39);
    int64_t v408 = (i_t331 % 39);
    int64_t v409 = (k16[v408] * 6);
    int64_t v410 = k17[v408];
    s139[((3 + (v407 * 3)) + i_t331)] = (s138[(((((v407 * 42) + v409) + v410) / 6) * 3)] * s90[(v409 + v410)]);
  }
  for (long long i_t332 = 0; i_t332 < 1638; ++i_t332) {
    int64_t v411 = (i_t332 / 39);
    int64_t v412 = (i_t332 % 39);
    int64_t v413 = (((v411 * 42) + (k16[v412] * 6)) + k17[v412]);
    s90[((3 + (v411 * 3)) + i_t332)] = (s116[v413] ? s139[v413] : 0.0);
  }
  for (long long i_t333 = 0; i_t333 < 1638; ++i_t333) {
    int64_t v414 = (i_t333 / 39);
    int64_t v415 = ((v414 * 42) + ((3 + (v414 * -39)) + i_t333));
    s139[((3 + (v414 * 3)) + i_t333)] = (s117[v415] ? s90[v415] : 0.0);
  }
  for (long long i_t334 = 0; i_t334 < 1638; ++i_t334) {
    int64_t v416 = ((3 + ((i_t334 / 39) * 3)) + i_t334);
    s90[v416] = (s136[v416] + s139[v416]);
  }
  for (long long i_t335 = 0; i_t335 < 1638; ++i_t335) {
    int64_t v417 = (i_t335 / 39);
    int64_t v418 = ((v417 * 42) + ((3 + (v417 * -39)) + i_t335));
    s136[((3 + (v417 * 3)) + i_t335)] = (s118[v418] ? s90[v418] : 0.0);
  }
  for (long long i_t336_start = 0; i_t336_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t336_start += SCALY_WIDTH_8_8_8_8) {
    lanes_79(i_t336_start, SCALY_WIDTH_8_8_8_8, s87, s90);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_79(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s87, s90);
#endif
  for (long long i_t337 = 0; i_t337 < 1638; ++i_t337) {
    int64_t v421 = (i_t337 / 39);
    int64_t v422 = (i_t337 % 39);
    int64_t v423 = (k16[v422] * 6);
    int64_t v424 = k17[v422];
    s139[((3 + (v421 * 3)) + i_t337)] = (s138[(1 + (((((v421 * 42) + v423) + v424) / 6) * 3))] * s90[(v423 + v424)]);
  }
  for (long long i_t338 = 0; i_t338 < 1638; ++i_t338) {
    int64_t v425 = (i_t338 / 39);
    int64_t v426 = (i_t338 % 39);
    int64_t v427 = (((v425 * 42) + (k16[v426] * 6)) + k17[v426]);
    s90[((3 + (v425 * 3)) + i_t338)] = (s119[v427] ? s139[v427] : 0.0);
  }
  for (long long i_t339 = 0; i_t339 < 1638; ++i_t339) {
    int64_t v428 = (i_t339 / 39);
    int64_t v429 = ((v428 * 42) + ((3 + (v428 * -39)) + i_t339));
    s139[((3 + (v428 * 3)) + i_t339)] = (s120[v429] ? s90[v429] : 0.0);
  }
  for (long long i_t340 = 0; i_t340 < 1638; ++i_t340) {
    int64_t v430 = ((3 + ((i_t340 / 39) * 3)) + i_t340);
    s90[v430] = (s136[v430] + s139[v430]);
  }
  for (long long i_t341 = 0; i_t341 < 1638; ++i_t341) {
    int64_t v431 = (i_t341 / 39);
    int64_t v432 = ((v431 * 42) + ((3 + (v431 * -39)) + i_t341));
    s136[((3 + (v431 * 3)) + i_t341)] = (s121[v432] ? s90[v432] : 0.0);
  }
  for (long long i_t342_start = 0; i_t342_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t342_start += SCALY_WIDTH_8_8_8_8) {
    lanes_80(i_t342_start, SCALY_WIDTH_8_8_8_8, s87, s90);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_80(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s87, s90);
#endif
  for (long long i_t343 = 0; i_t343 < 1638; ++i_t343) {
    int64_t v435 = (i_t343 / 39);
    int64_t v436 = (i_t343 % 39);
    int64_t v437 = (k16[v436] * 6);
    int64_t v438 = k17[v436];
    s87[((3 + (v435 * 3)) + i_t343)] = (s138[(2 + (((((v435 * 42) + v437) + v438) / 6) * 3))] * s90[(v437 + v438)]);
  }
  for (long long i_t344 = 0; i_t344 < 1638; ++i_t344) {
    int64_t v439 = (i_t344 / 39);
    int64_t v440 = (i_t344 % 39);
    int64_t v441 = (((v439 * 42) + (k16[v440] * 6)) + k17[v440]);
    s90[((3 + (v439 * 3)) + i_t344)] = (s122[v441] ? s87[v441] : 0.0);
  }
  for (long long i_t345 = 0; i_t345 < 1638; ++i_t345) {
    int64_t v442 = (i_t345 / 39);
    int64_t v443 = ((v442 * 42) + ((3 + (v442 * -39)) + i_t345));
    s87[((3 + (v442 * 3)) + i_t345)] = (s123[v443] ? s90[v443] : 0.0);
  }
  for (long long i_t346 = 0; i_t346 < 1638; ++i_t346) {
    int64_t v444 = ((3 + ((i_t346 / 39) * 3)) + i_t346);
    s90[v444] = (s136[v444] + s87[v444]);
  }
  for (long long i_t347 = 0; i_t347 < 1638; ++i_t347) {
    int64_t v445 = (i_t347 / 39);
    int64_t v446 = ((v445 * 42) + ((3 + (v445 * -39)) + i_t347));
    s87[((3 + (v445 * 3)) + i_t347)] = (s124[v446] ? s90[v446] : 0.0);
  }
  for (long long i_t348 = 0; i_t348 < 756; ++i_t348) {
    int64_t v447 = (i_t348 / 18);
    int64_t v448 = ((v447 * 21) + ((3 + (v447 * -18)) + i_t348));
    s90[((3 + (v447 * 3)) + i_t348)] = (s125[v448] ? s87[(((v448 / 3) * 3) + v448)] : 0.0);
  }
  for (long long z_t349 = 0; z_t349 < 126; ++z_t349) {
    s136[((21 + ((z_t349 / 3) * 21)) + z_t349)] = 0.0;
  }
  for (long long i_t349 = 0; i_t349 < 756; ++i_t349) {
    int64_t v449 = (i_t349 / 18);
    s136[((3 + (v449 * 6)) + i_t349)] = s90[((3 + (v449 * 3)) + i_t349)];
  }
  for (long long i_t350 = 0; i_t350 < 882; ++i_t350) {
    int64_t v450 = (i_t350 / 21);
    int64_t v451 = ((v450 * 24) + ((3 + (v450 * -21)) + i_t350));
    s90[((3 + (v450 * 3)) + i_t350)] = (s126[v451] ? s136[v451] : 0.0);
  }
  for (long long i_t351 = 0; i_t351 < 882; ++i_t351) {
    s136[i_t351] = (s127[i_t351] ? s87[((3 + ((i_t351 / 3) * 3)) + i_t351)] : 0.0);
  }
  for (long long i_t352 = 0; i_t352 < 882; ++i_t352) {
    s87[((3 + ((i_t352 / 21) * 3)) + i_t352)] = s136[i_t352];
  }
  for (long long i_t353 = 0; i_t353 < 882; ++i_t353) {
    int64_t v452 = (i_t353 / 21);
    int64_t v453 = ((v452 * 24) + ((3 + (v452 * -21)) + i_t353));
    s136[((3 + (v452 * 3)) + i_t353)] = (s128[v453] ? s87[v453] : 0.0);
  }
  for (long long i_t354 = 0; i_t354 < 882; ++i_t354) {
    int64_t v454 = ((3 + ((i_t354 / 21) * 3)) + i_t354);
    s87[v454] = (s90[v454] + s136[v454]);
  }
  for (long long i_t355 = 0; i_t355 < 882; ++i_t355) {
    int64_t v455 = (i_t355 / 21);
    int64_t v456 = ((v455 * 24) + ((3 + (v455 * -21)) + i_t355));
    s90[((3 + (v455 * 3)) + i_t355)] = (s129[v456] ? s87[v456] : 0.0);
  }
  for (long long i_t356 = 0; i_t356 < 882; ++i_t356) {
    s87[i_t356] = (s130[i_t356] ? s90[(((i_t356 / 21) * 24) + (3 + (i_t356 % 21)))] : 0.0);
  }
  for (long long z_t357_start = 0; z_t357_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t357_start += SCALY_WIDTH_8_8_8_8) {
    lanes_81(z_t357_start, SCALY_WIDTH_8_8_8_8, s90);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_81(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s90);
#endif
  for (long long i_t357 = 0; i_t357 < 882; ++i_t357) {
    s90[(((i_t357 / 21) * 18) + i_t357)] = s87[i_t357];
  }
  for (long long i_t358 = 0; i_t358 < 1638; ++i_t358) {
    s87[i_t358] = (s131[i_t358] ? s90[i_t358] : 0.0);
  }
  for (long long i_t359 = 0; i_t359 < 756; ++i_t359) {
    s90[i_t359] = (s132[i_t359] ? s137[(((i_t359 / 18) * 39) + (i_t359 % 18))] : 0.0);
  }
  for (long long z_t360_start = 0; z_t360_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t360_start += SCALY_WIDTH_8_8_8_8) {
    lanes_82(z_t360_start, SCALY_WIDTH_8_8_8_8, s136);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_82(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s136);
#endif
  for (long long i_t360 = 0; i_t360 < 756; ++i_t360) {
    s136[((21 + ((i_t360 / 18) * 21)) + i_t360)] = s90[i_t360];
  }
  for (long long i_t361 = 0; i_t361 < 1638; ++i_t361) {
    s90[i_t361] = (s133[i_t361] ? s136[i_t361] : 0.0);
  }
  for (long long i_t362_start = 0; i_t362_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t362_start += SCALY_WIDTH_8_8_8_8) {
    lanes_83(i_t362_start, SCALY_WIDTH_8_8_8_8, s136, s87, s90);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_83(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s136, s87, s90);
#endif
  for (long long i_t363_start = 0; i_t363_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t363_start += SCALY_WIDTH_8_8_8_8) {
    lanes_84(i_t363_start, SCALY_WIDTH_8_8_8_8, s136, s87);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_84(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s136, s87);
#endif
  for (long long i_t364 = 0; i_t364 < 1638; ++i_t364) {
    s90[i_t364] = (s134[i_t364] ? s87[i_t364] : 0.0);
  }
  for (long long i_t365 = 0; i_t365 < 126; ++i_t365) {
    s87[i_t365] = (s135[i_t365] ? s90[(((i_t365 / 3) * 39) + (18 + (i_t365 % 3)))] : 0.0);
  }
  for (long long i_t366_start = 0; i_t366_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t366_start += SCALY_WIDTH_8_8_8_8) {
    lanes_85(i_t366_start, SCALY_WIDTH_8_8_8_8, s137, s47, s87);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_85(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s137, s47, s87);
#endif
  for (long long i_t367 = 0; i_t367 < 126; ++i_t367) {
    s47[i_t367] = ((s81[i_t367] || s135[i_t367]) ? s137[i_t367] : 0.0);
  }
  for (long long i_t373_start = 0; i_t373_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t373_start += SCALY_WIDTH_8_8_8_8) {
    lanes_86(i_t373_start, SCALY_WIDTH_8_8_8_8, s47, s87, t372);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_86(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s47, s87, t372);
#endif
  for (long long i_t374 = 0; i_t374 < 1638; ++i_t374) {
    s10[i_t374] = (s38[i_t374] || s79[i_t374]);
  }
  for (long long i_t375 = 0; i_t375 < 1638; ++i_t375) {
    s11[i_t375] = (s10[i_t375] || s134[i_t375]);
  }
  for (long long j_t376_0 = 0; j_t376_0 < 3; ++j_t376_0) {
    s47[j_t376_0] = 0.0;
  }
  for (long long j_t376_1_start = 0; j_t376_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t376_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_87(j_t376_1_start, SCALY_WIDTH_8_8_8_8, s47, z);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_87(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s47, z);
#endif
  for (long long it_t377 = 0; it_t377 < 1; ++it_t377) {
    int64_t v457 = (3 * it_t377);
    link_adj_3b380608b7_support_raw((s50 + v457), (s50 + (3 + v457)), (s86 + v457), (s137 + (it_t377 * 6)));
  }
  for (long long it_t377_2 = 0; it_t377_2 < 6; ++it_t377_2) {
    int64_t v458 = (1 + it_t377_2);
    int64_t v459 = (3 * v458);
    link_adj_3b380608b7_raw((s50 + v459), (s50 + (3 + v459)), (s86 + v459), (s137 + (v458 * 6)));
  }
  for (long long z_t378 = 0; z_t378 < 3; ++z_t378) {
    s138[(21 + z_t378)] = 0.0;
  }
  for (long long i_t378_start = 0; i_t378_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t378_start += SCALY_WIDTH_8_8_8_8) {
    lanes_88(i_t378_start, SCALY_WIDTH_8_8_8_8, s137, s138);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_88(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s137, s138);
#endif
  for (long long i_t378_2_start = 0; i_t378_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t378_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_89(i_t378_2_start, SCALY_WIDTH_8_8_8_8, s137, s138);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_89(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s137, s138);
#endif
  for (long long z_t379_start = 0; z_t379_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t379_start += SCALY_WIDTH_8_8_8_8) {
    lanes_90(z_t379_start, SCALY_WIDTH_8_8_8_8, s139);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_90(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s139);
#endif
  for (long long i_t379_start = 0; i_t379_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t379_start += SCALY_WIDTH_8_8_8_8) {
    lanes_91(i_t379_start, SCALY_WIDTH_8_8_8_8, s138, s139);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_91(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s138, s139);
#endif
  for (long long i_t379_2_start = 0; i_t379_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t379_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_92(i_t379_2_start, SCALY_WIDTH_8_8_8_8, s139, s84);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_92(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s139, s84);
#endif
  for (long long i_t380_start = 0; i_t380_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t380_start += SCALY_WIDTH_8_8_8_8) {
    lanes_93(i_t380_start, SCALY_WIDTH_8_8_8_8, s139, s140, s6);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_93(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s139, s140, s6);
#endif
  for (long long i_t381_start = 0; i_t381_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t381_start += SCALY_WIDTH_8_8_8_8) {
    lanes_94(i_t381_start, SCALY_WIDTH_8_8_8_8, s140, s141);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_94(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s140, s141);
#endif
  for (long long z_t382_start = 0; z_t382_start <= 21 - SCALY_WIDTH_8_8_8_8; z_t382_start += SCALY_WIDTH_8_8_8_8) {
    lanes_95(z_t382_start, SCALY_WIDTH_8_8_8_8, s142);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_95(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s142);
#endif
  for (long long i_t382_start = 0; i_t382_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t382_start += SCALY_WIDTH_8_8_8_8) {
    lanes_96(i_t382_start, SCALY_WIDTH_8_8_8_8, s141, s142);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_96(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s141, s142);
#endif
  for (long long i_t382_2_start = 0; i_t382_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t382_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_97(i_t382_2_start, SCALY_WIDTH_8_8_8_8, s141, s142);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_97(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s141, s142);
#endif
  for (long long it_t384 = 0; it_t384 < 1; ++it_t384) {
    int64_t v464 = (3 * it_t384);
    link_adj_3b380608b7_fwd_pack_6ac38f52b2_support_raw((s47 + v464), (s47 + (3 + v464)), (s142 + v464), (s143 + (it_t384 * 54)), (s13 + (it_t384 * 36)));
  }
  for (long long it_t384_2 = 0; it_t384_2 < 6; ++it_t384_2) {
    int64_t v465 = (1 + it_t384_2);
    int64_t v466 = (3 * v465);
    link_adj_3b380608b7_fwd_pack_6ac38f52b2_raw((s47 + v466), (s47 + (3 + v466)), (s142 + v466), (s143 + (v465 * 54)), (s13 + (v465 * 36)));
  }
  for (long long z_t385_start = 0; z_t385_start <= 1764 - SCALY_WIDTH_8_8_8_8; z_t385_start += SCALY_WIDTH_8_8_8_8) {
    lanes_98(z_t385_start, SCALY_WIDTH_8_8_8_8, s144);
  }
#if (1764 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_98(1764 - 1764 % SCALY_WIDTH_8_8_8_8, 1764 % SCALY_WIDTH_8_8_8_8, s144);
#endif
  for (long long i_t385 = 0; i_t385 < 108; ++i_t385) {
    int64_t v467 = (18 + i_t385);
    s144[(((6 + ((i_t385 / 18) * 6)) + ((i_t385 / 6) * 36)) + i_t385)] = (s13[(((v467 / 18) * 18) + v467)] ? 1.0 : 0.0);
  }
  for (long long i_t386 = 0; i_t386 < 1638; ++i_t386) {
    int64_t v468 = (i_t386 / 39);
    s14[((3 + (v468 * 3)) + i_t386)] = (s144[((v468 * 42) + ((3 + (v468 * -39)) + i_t386))] != 0.0);
  }
  for (long long z_t387_start = 0; z_t387_start <= 1764 - SCALY_WIDTH_8_8_8_8; z_t387_start += SCALY_WIDTH_8_8_8_8) {
    lanes_99(z_t387_start, SCALY_WIDTH_8_8_8_8, s144);
  }
#if (1764 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_99(1764 - 1764 % SCALY_WIDTH_8_8_8_8, 1764 % SCALY_WIDTH_8_8_8_8, s144);
#endif
  for (long long i_t387 = 0; i_t387 < 126; ++i_t387) {
    int64_t v469 = (i_t387 / 18);
    s144[(((v469 * 6) + ((i_t387 / 6) * 36)) + i_t387)] = (s13[((18 + (v469 * 18)) + i_t387)] ? 1.0 : 0.0);
  }
  for (long long i_t388 = 0; i_t388 < 1638; ++i_t388) {
    int64_t v470 = (i_t388 / 39);
    s15[((3 + (v470 * 3)) + i_t388)] = (s144[((v470 * 42) + ((3 + (v470 * -39)) + i_t388))] != 0.0);
  }
  for (long long i_t389 = 0; i_t389 < 1638; ++i_t389) {
    int64_t v471 = ((3 + ((i_t389 / 39) * 3)) + i_t389);
    s16[v471] = (s14[v471] || s15[v471]);
  }
  for (long long i_t390 = 0; i_t390 < 756; ++i_t390) {
    s17[i_t390] = (s12[(((i_t390 / 18) * 39) + (21 + (i_t390 % 18)))] != 0.0);
  }
  for (long long i_t391 = 0; i_t391 < 756; ++i_t391) {
    s144[i_t391] = (s17[i_t391] ? 1.0 : 0.0);
  }
  for (long long z_t392_start = 0; z_t392_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t392_start += SCALY_WIDTH_8_8_8_8) {
    lanes_100(z_t392_start, SCALY_WIDTH_8_8_8_8, s145);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_100(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s145);
#endif
  for (long long i_t392 = 0; i_t392 < 756; ++i_t392) {
    s145[(((i_t392 / 18) * 3) + i_t392)] = s144[i_t392];
  }
  for (long long i_t393 = 0; i_t393 < 882; ++i_t393) {
    s18[i_t393] = (s145[i_t393] != 0.0);
  }
  for (long long z_t394_start = 0; z_t394_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t394_start += SCALY_WIDTH_8_8_8_8) {
    lanes_101(z_t394_start, SCALY_WIDTH_8_8_8_8, s145);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_101(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s145);
#endif
  for (long long i_t394 = 0; i_t394 < 756; ++i_t394) {
    s145[((3 + ((i_t394 / 18) * 3)) + i_t394)] = s144[i_t394];
  }
  for (long long i_t395 = 0; i_t395 < 882; ++i_t395) {
    s19[i_t395] = (s145[i_t395] != 0.0);
  }
  for (long long i_t396 = 0; i_t396 < 882; ++i_t396) {
    s20[i_t396] = (s18[i_t396] || s19[i_t396]);
  }
  for (long long i_t397 = 0; i_t397 < 882; ++i_t397) {
    s21[i_t397] = ((s20[i_t397] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t398 = 0; i_t398 < 882; ++i_t398) {
    s22[i_t398] = ((s21[i_t398] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t399 = 0; i_t399 < 882; ++i_t399) {
    s144[i_t399] = (s22[i_t399] ? 1.0 : 0.0);
  }
  for (long long i_t400 = 0; i_t400 < 1638; ++i_t400) {
    int64_t v472 = (i_t400 / 39);
    int64_t v473 = (i_t400 % 39);
    s23[((3 + (v472 * 3)) + i_t400)] = (s144[(((((v472 * 42) + (k16[v473] * 6)) + k17[v473]) / 6) * 3)] != 0.0);
  }
  for (long long i_t401 = 0; i_t401 < 1638; ++i_t401) {
    int64_t v474 = (i_t401 / 39);
    s24[((3 + (v474 * 3)) + i_t401)] = ((s23[((v474 * 42) + ((3 + (v474 * -39)) + i_t401))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t402 = 0; i_t402 < 1638; ++i_t402) {
    int64_t v475 = ((3 + ((i_t402 / 39) * 3)) + i_t402);
    s25[v475] = (s16[v475] || s24[v475]);
  }
  for (long long i_t403 = 0; i_t403 < 1638; ++i_t403) {
    int64_t v476 = (i_t403 / 39);
    int64_t v477 = (i_t403 % 39);
    s26[((3 + (v476 * 3)) + i_t403)] = (s144[(1 + (((((v476 * 42) + (k16[v477] * 6)) + k17[v477]) / 6) * 3))] != 0.0);
  }
  for (long long i_t404 = 0; i_t404 < 1638; ++i_t404) {
    int64_t v478 = (i_t404 / 39);
    s27[((3 + (v478 * 3)) + i_t404)] = ((s26[((v478 * 42) + ((3 + (v478 * -39)) + i_t404))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t405 = 0; i_t405 < 1638; ++i_t405) {
    int64_t v479 = ((3 + ((i_t405 / 39) * 3)) + i_t405);
    s28[v479] = (s25[v479] || s27[v479]);
  }
  for (long long i_t406 = 0; i_t406 < 1638; ++i_t406) {
    int64_t v480 = (i_t406 / 39);
    int64_t v481 = (i_t406 % 39);
    s29[((3 + (v480 * 3)) + i_t406)] = (s144[(2 + (((((v480 * 42) + (k16[v481] * 6)) + k17[v481]) / 6) * 3))] != 0.0);
  }
  for (long long i_t407 = 0; i_t407 < 1638; ++i_t407) {
    int64_t v482 = (i_t407 / 39);
    s30[((3 + (v482 * 3)) + i_t407)] = ((s29[((v482 * 42) + ((3 + (v482 * -39)) + i_t407))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long i_t408 = 0; i_t408 < 1638; ++i_t408) {
    int64_t v483 = ((3 + ((i_t408 / 39) * 3)) + i_t408);
    s31[v483] = (s28[v483] || s30[v483]);
  }
  for (long long i_t409 = 0; i_t409 < 1638; ++i_t409) {
    int64_t v484 = (i_t409 / 39);
    s144[((3 + (v484 * 3)) + i_t409)] = (s31[((v484 * 42) + ((3 + (v484 * -39)) + i_t409))] ? 1.0 : 0.0);
  }
  for (long long i_t410 = 0; i_t410 < 756; ++i_t410) {
    int64_t v485 = (i_t410 / 18);
    int64_t v486 = ((v485 * 21) + ((3 + (v485 * -18)) + i_t410));
    s33[((3 + (v485 * 3)) + i_t410)] = (s144[(((v486 / 3) * 3) + v486)] != 0.0);
  }
  for (long long z_t411 = 0; z_t411 < 126; ++z_t411) {
    s145[((21 + ((z_t411 / 3) * 21)) + z_t411)] = 0.0;
  }
  for (long long i_t411 = 0; i_t411 < 756; ++i_t411) {
    int64_t v487 = (i_t411 / 18);
    s145[((3 + (v487 * 6)) + i_t411)] = (s33[((3 + (v487 * 3)) + i_t411)] ? 1.0 : 0.0);
  }
  for (long long i_t412 = 0; i_t412 < 882; ++i_t412) {
    int64_t v488 = (i_t412 / 21);
    s34[((3 + (v488 * 3)) + i_t412)] = (s145[((v488 * 24) + ((3 + (v488 * -21)) + i_t412))] != 0.0);
  }
  for (long long i_t413 = 0; i_t413 < 882; ++i_t413) {
    s35[i_t413] = (s144[((3 + ((i_t413 / 3) * 3)) + i_t413)] != 0.0);
  }
  for (long long i_t414 = 0; i_t414 < 882; ++i_t414) {
    s144[((3 + ((i_t414 / 21) * 3)) + i_t414)] = (s35[i_t414] ? 1.0 : 0.0);
  }
  for (long long i_t415 = 0; i_t415 < 882; ++i_t415) {
    int64_t v489 = (i_t415 / 21);
    s36[((3 + (v489 * 3)) + i_t415)] = (s144[((v489 * 24) + ((3 + (v489 * -21)) + i_t415))] != 0.0);
  }
  for (long long i_t416 = 0; i_t416 < 882; ++i_t416) {
    int64_t v490 = ((3 + ((i_t416 / 21) * 3)) + i_t416);
    s37[v490] = (s34[v490] || s36[v490]);
  }
  for (long long i_t417 = 0; i_t417 < 882; ++i_t417) {
    s39[i_t417] = ((s37[(((i_t417 / 21) * 24) + (3 + (i_t417 % 21)))] ? 1.0 : 0.0) != 0.0);
  }
  for (long long z_t418_start = 0; z_t418_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t418_start += SCALY_WIDTH_8_8_8_8) {
    lanes_102(z_t418_start, SCALY_WIDTH_8_8_8_8, s144);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_102(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s144);
#endif
  for (long long i_t418 = 0; i_t418 < 882; ++i_t418) {
    s144[(((i_t418 / 21) * 18) + i_t418)] = (s39[i_t418] ? 1.0 : 0.0);
  }
  for (long long i_t419 = 0; i_t419 < 1638; ++i_t419) {
    s48[i_t419] = (s144[i_t419] != 0.0);
  }
  for (long long i_t420 = 0; i_t420 < 756; ++i_t420) {
    s49[i_t420] = (s12[(((i_t420 / 18) * 39) + (i_t420 % 18))] != 0.0);
  }
  for (long long z_t421_start = 0; z_t421_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t421_start += SCALY_WIDTH_8_8_8_8) {
    lanes_103(z_t421_start, SCALY_WIDTH_8_8_8_8, s12);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_103(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s12);
#endif
  for (long long i_t421 = 0; i_t421 < 756; ++i_t421) {
    s12[((21 + ((i_t421 / 18) * 21)) + i_t421)] = (s49[i_t421] ? 1.0 : 0.0);
  }
  for (long long i_t422 = 0; i_t422 < 1638; ++i_t422) {
    s51[i_t422] = (s12[i_t422] != 0.0);
  }
  for (long long i_t423 = 0; i_t423 < 1638; ++i_t423) {
    s52[i_t423] = (s48[i_t423] || s51[i_t423]);
  }
  for (long long i_t424 = 0; i_t424 < 1638; ++i_t424) {
    s53[i_t424] = (s11[i_t424] || s52[i_t424]);
  }
  for (long long z_t425_start = 0; z_t425_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t425_start += SCALY_WIDTH_8_8_8_8) {
    lanes_104(z_t425_start, SCALY_WIDTH_8_8_8_8, s12);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_104(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s12);
#endif
  for (long long i_t425 = 0; i_t425 < 1638; ++i_t425) {
    s12[i_t425] = (s53[i_t425] ? 1.0 : 0.0);
  }
  for (long long i_t426 = 0; i_t426 < 1638; ++i_t426) {
    s144[i_t426] = (s38[i_t426] ? s9[i_t426] : 0.0);
  }
  for (long long i_t427 = 0; i_t427 < 1638; ++i_t427) {
    s9[i_t427] = (s79[i_t427] ? s110[i_t427] : 0.0);
  }
  for (long long i_t428_start = 0; i_t428_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t428_start += SCALY_WIDTH_8_8_8_8) {
    lanes_105(i_t428_start, SCALY_WIDTH_8_8_8_8, s110, s144, s9);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_105(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s110, s144, s9);
#endif
  for (long long i_t429 = 0; i_t429 < 1638; ++i_t429) {
    s9[i_t429] = (s10[i_t429] ? s110[i_t429] : 0.0);
  }
  for (long long i_t430 = 0; i_t430 < 1638; ++i_t430) {
    s110[i_t430] = (s134[i_t430] ? s136[i_t430] : 0.0);
  }
  for (long long i_t431_start = 0; i_t431_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t431_start += SCALY_WIDTH_8_8_8_8) {
    lanes_106(i_t431_start, SCALY_WIDTH_8_8_8_8, s110, s136, s9);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_106(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s110, s136, s9);
#endif
  for (long long i_t432 = 0; i_t432 < 1638; ++i_t432) {
    s9[i_t432] = (s11[i_t432] ? s136[i_t432] : 0.0);
  }
  for (long long z_t433_start = 0; z_t433_start <= 1764 - SCALY_WIDTH_8_8_8_8; z_t433_start += SCALY_WIDTH_8_8_8_8) {
    lanes_107(z_t433_start, SCALY_WIDTH_8_8_8_8, s110);
  }
#if (1764 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_107(1764 - 1764 % SCALY_WIDTH_8_8_8_8, 1764 % SCALY_WIDTH_8_8_8_8, s110);
#endif
  for (long long i_t433 = 0; i_t433 < 108; ++i_t433) {
    int64_t v491 = (18 + i_t433);
    int64_t v492 = (v491 / 18);
    s110[(((6 + ((i_t433 / 18) * 6)) + ((i_t433 / 6) * 36)) + i_t433)] = (s13[((v492 * 18) + v491)] ? s143[((v492 * 36) + v491)] : 0.0);
  }
  for (long long i_t434 = 0; i_t434 < 1638; ++i_t434) {
    int64_t v493 = (i_t434 / 39);
    int64_t v494 = ((v493 * 42) + ((3 + (v493 * -39)) + i_t434));
    s136[((3 + (v493 * 3)) + i_t434)] = (s14[v494] ? s110[v494] : 0.0);
  }
  for (long long z_t435_start = 0; z_t435_start <= 1764 - SCALY_WIDTH_8_8_8_8; z_t435_start += SCALY_WIDTH_8_8_8_8) {
    lanes_108(z_t435_start, SCALY_WIDTH_8_8_8_8, s110);
  }
#if (1764 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_108(1764 - 1764 % SCALY_WIDTH_8_8_8_8, 1764 % SCALY_WIDTH_8_8_8_8, s110);
#endif
  for (long long i_t435 = 0; i_t435 < 126; ++i_t435) {
    int64_t v495 = (i_t435 / 18);
    s110[(((v495 * 6) + ((i_t435 / 6) * 36)) + i_t435)] = (s13[((18 + (v495 * 18)) + i_t435)] ? s143[((18 + (v495 * 36)) + i_t435)] : 0.0);
  }
  for (long long i_t436 = 0; i_t436 < 1638; ++i_t436) {
    int64_t v496 = (i_t436 / 39);
    int64_t v497 = ((v496 * 42) + ((3 + (v496 * -39)) + i_t436));
    s144[((3 + (v496 * 3)) + i_t436)] = (s15[v497] ? s110[v497] : 0.0);
  }
  for (long long i_t437 = 0; i_t437 < 1638; ++i_t437) {
    int64_t v498 = ((3 + ((i_t437 / 39) * 3)) + i_t437);
    s110[v498] = (s136[v498] + s144[v498]);
  }
  for (long long i_t438 = 0; i_t438 < 1638; ++i_t438) {
    int64_t v499 = (i_t438 / 39);
    int64_t v500 = ((v499 * 42) + ((3 + (v499 * -39)) + i_t438));
    s136[((3 + (v499 * 3)) + i_t438)] = (s16[v500] ? s110[v500] : 0.0);
  }
  for (long long i_t439_start = 0; i_t439_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t439_start += SCALY_WIDTH_8_8_8_8) {
    lanes_109(i_t439_start, SCALY_WIDTH_8_8_8_8, s110, s90);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_109(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s110, s90);
#endif
  for (long long i_t440_start = 0; i_t440_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t440_start += SCALY_WIDTH_8_8_8_8) {
    lanes_110(i_t440_start, SCALY_WIDTH_8_8_8_8, s110, s144);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_110(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s110, s144);
#endif
  for (long long i_t441 = 0; i_t441 < 756; ++i_t441) {
    s145[i_t441] = (s17[i_t441] ? s144[i_t441] : 0.0);
  }
  for (long long z_t442_start = 0; z_t442_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t442_start += SCALY_WIDTH_8_8_8_8) {
    lanes_111(z_t442_start, SCALY_WIDTH_8_8_8_8, s144);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_111(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s144);
#endif
  for (long long i_t442 = 0; i_t442 < 756; ++i_t442) {
    s144[(((i_t442 / 18) * 3) + i_t442)] = s145[i_t442];
  }
  for (long long i_t443 = 0; i_t443 < 882; ++i_t443) {
    s145[i_t443] = (s18[i_t443] ? s144[i_t443] : 0.0);
  }
  for (long long i_t444 = 0; i_t444 < 756; ++i_t444) {
    s144[i_t444] = (s17[i_t444] ? s110[i_t444] : 0.0);
  }
  for (long long z_t445_start = 0; z_t445_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t445_start += SCALY_WIDTH_8_8_8_8) {
    lanes_112(z_t445_start, SCALY_WIDTH_8_8_8_8, s110);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_112(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s110);
#endif
  for (long long i_t445 = 0; i_t445 < 756; ++i_t445) {
    s110[((3 + ((i_t445 / 18) * 3)) + i_t445)] = s144[i_t445];
  }
  for (long long i_t446 = 0; i_t446 < 882; ++i_t446) {
    s144[i_t446] = (s19[i_t446] ? s110[i_t446] : 0.0);
  }
  for (long long i_t447_start = 0; i_t447_start <= 882 - SCALY_WIDTH_8_8_8_8; i_t447_start += SCALY_WIDTH_8_8_8_8) {
    lanes_113(i_t447_start, SCALY_WIDTH_8_8_8_8, s110, s144, s145);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_113(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s110, s144, s145);
#endif
  for (long long i_t448 = 0; i_t448 < 882; ++i_t448) {
    s144[i_t448] = (s20[i_t448] ? s110[i_t448] : 0.0);
  }
  for (long long i_t449 = 0; i_t449 < 882; ++i_t449) {
    s110[i_t449] = (s21[i_t449] ? s144[i_t449] : 0.0);
  }
  for (long long i_t450 = 0; i_t450 < 882; ++i_t450) {
    s144[i_t450] = (s22[i_t450] ? s110[i_t450] : 0.0);
  }
  for (long long i_t451_start = 0; i_t451_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t451_start += SCALY_WIDTH_8_8_8_8) {
    lanes_114(i_t451_start, SCALY_WIDTH_8_8_8_8, s110, s143);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_114(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s110, s143);
#endif
  for (long long i_t452 = 0; i_t452 < 1638; ++i_t452) {
    int64_t v503 = (i_t452 / 39);
    int64_t v504 = (i_t452 % 39);
    int64_t v505 = (k16[v504] * 6);
    int64_t v506 = k17[v504];
    s145[((3 + (v503 * 3)) + i_t452)] = (s144[(((((v503 * 42) + v505) + v506) / 6) * 3)] * s110[(v505 + v506)]);
  }
  for (long long i_t453 = 0; i_t453 < 1638; ++i_t453) {
    int64_t v507 = (i_t453 / 39);
    int64_t v508 = (i_t453 % 39);
    int64_t v509 = (((v507 * 42) + (k16[v508] * 6)) + k17[v508]);
    s110[((3 + (v507 * 3)) + i_t453)] = (s23[v509] ? s145[v509] : 0.0);
  }
  for (long long i_t454 = 0; i_t454 < 1638; ++i_t454) {
    int64_t v510 = (i_t454 / 39);
    int64_t v511 = ((v510 * 42) + ((3 + (v510 * -39)) + i_t454));
    s145[((3 + (v510 * 3)) + i_t454)] = (s24[v511] ? s110[v511] : 0.0);
  }
  for (long long i_t455 = 0; i_t455 < 1638; ++i_t455) {
    int64_t v512 = ((3 + ((i_t455 / 39) * 3)) + i_t455);
    s110[v512] = (s136[v512] + s145[v512]);
  }
  for (long long i_t456 = 0; i_t456 < 1638; ++i_t456) {
    int64_t v513 = (i_t456 / 39);
    int64_t v514 = ((v513 * 42) + ((3 + (v513 * -39)) + i_t456));
    s136[((3 + (v513 * 3)) + i_t456)] = (s25[v514] ? s110[v514] : 0.0);
  }
  for (long long i_t457_start = 0; i_t457_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t457_start += SCALY_WIDTH_8_8_8_8) {
    lanes_115(i_t457_start, SCALY_WIDTH_8_8_8_8, s110, s143);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_115(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s110, s143);
#endif
  for (long long i_t458 = 0; i_t458 < 1638; ++i_t458) {
    int64_t v517 = (i_t458 / 39);
    int64_t v518 = (i_t458 % 39);
    int64_t v519 = (k16[v518] * 6);
    int64_t v520 = k17[v518];
    s145[((3 + (v517 * 3)) + i_t458)] = (s144[(1 + (((((v517 * 42) + v519) + v520) / 6) * 3))] * s110[(v519 + v520)]);
  }
  for (long long i_t459 = 0; i_t459 < 1638; ++i_t459) {
    int64_t v521 = (i_t459 / 39);
    int64_t v522 = (i_t459 % 39);
    int64_t v523 = (((v521 * 42) + (k16[v522] * 6)) + k17[v522]);
    s110[((3 + (v521 * 3)) + i_t459)] = (s26[v523] ? s145[v523] : 0.0);
  }
  for (long long i_t460 = 0; i_t460 < 1638; ++i_t460) {
    int64_t v524 = (i_t460 / 39);
    int64_t v525 = ((v524 * 42) + ((3 + (v524 * -39)) + i_t460));
    s145[((3 + (v524 * 3)) + i_t460)] = (s27[v525] ? s110[v525] : 0.0);
  }
  for (long long i_t461 = 0; i_t461 < 1638; ++i_t461) {
    int64_t v526 = ((3 + ((i_t461 / 39) * 3)) + i_t461);
    s110[v526] = (s136[v526] + s145[v526]);
  }
  for (long long i_t462 = 0; i_t462 < 1638; ++i_t462) {
    int64_t v527 = (i_t462 / 39);
    int64_t v528 = ((v527 * 42) + ((3 + (v527 * -39)) + i_t462));
    s136[((3 + (v527 * 3)) + i_t462)] = (s28[v528] ? s110[v528] : 0.0);
  }
  for (long long i_t463_start = 0; i_t463_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t463_start += SCALY_WIDTH_8_8_8_8) {
    lanes_116(i_t463_start, SCALY_WIDTH_8_8_8_8, s110, s143);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_116(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s110, s143);
#endif
  for (long long i_t464 = 0; i_t464 < 1638; ++i_t464) {
    int64_t v531 = (i_t464 / 39);
    int64_t v532 = (i_t464 % 39);
    int64_t v533 = (k16[v532] * 6);
    int64_t v534 = k17[v532];
    s143[((3 + (v531 * 3)) + i_t464)] = (s144[(2 + (((((v531 * 42) + v533) + v534) / 6) * 3))] * s110[(v533 + v534)]);
  }
  for (long long i_t465 = 0; i_t465 < 1638; ++i_t465) {
    int64_t v535 = (i_t465 / 39);
    int64_t v536 = (i_t465 % 39);
    int64_t v537 = (((v535 * 42) + (k16[v536] * 6)) + k17[v536]);
    s110[((3 + (v535 * 3)) + i_t465)] = (s29[v537] ? s143[v537] : 0.0);
  }
  for (long long i_t466 = 0; i_t466 < 1638; ++i_t466) {
    int64_t v538 = (i_t466 / 39);
    int64_t v539 = ((v538 * 42) + ((3 + (v538 * -39)) + i_t466));
    s143[((3 + (v538 * 3)) + i_t466)] = (s30[v539] ? s110[v539] : 0.0);
  }
  for (long long i_t467 = 0; i_t467 < 1638; ++i_t467) {
    int64_t v540 = ((3 + ((i_t467 / 39) * 3)) + i_t467);
    s110[v540] = (s136[v540] + s143[v540]);
  }
  for (long long i_t468 = 0; i_t468 < 1638; ++i_t468) {
    int64_t v541 = (i_t468 / 39);
    int64_t v542 = ((v541 * 42) + ((3 + (v541 * -39)) + i_t468));
    s136[((3 + (v541 * 3)) + i_t468)] = (s31[v542] ? s110[v542] : 0.0);
  }
  for (long long i_t469 = 0; i_t469 < 756; ++i_t469) {
    int64_t v543 = (i_t469 / 18);
    int64_t v544 = ((v543 * 21) + ((3 + (v543 * -18)) + i_t469));
    s110[((3 + (v543 * 3)) + i_t469)] = (s33[v544] ? s136[(((v544 / 3) * 3) + v544)] : 0.0);
  }
  for (long long z_t470 = 0; z_t470 < 126; ++z_t470) {
    s143[((21 + ((z_t470 / 3) * 21)) + z_t470)] = 0.0;
  }
  for (long long i_t470 = 0; i_t470 < 756; ++i_t470) {
    int64_t v545 = (i_t470 / 18);
    s143[((3 + (v545 * 6)) + i_t470)] = s110[((3 + (v545 * 3)) + i_t470)];
  }
  for (long long i_t471 = 0; i_t471 < 882; ++i_t471) {
    int64_t v546 = (i_t471 / 21);
    int64_t v547 = ((v546 * 24) + ((3 + (v546 * -21)) + i_t471));
    s110[((3 + (v546 * 3)) + i_t471)] = (s34[v547] ? s143[v547] : 0.0);
  }
  for (long long i_t472 = 0; i_t472 < 882; ++i_t472) {
    s143[i_t472] = (s35[i_t472] ? s136[((3 + ((i_t472 / 3) * 3)) + i_t472)] : 0.0);
  }
  for (long long i_t473 = 0; i_t473 < 882; ++i_t473) {
    s136[((3 + ((i_t473 / 21) * 3)) + i_t473)] = s143[i_t473];
  }
  for (long long i_t474 = 0; i_t474 < 882; ++i_t474) {
    int64_t v548 = (i_t474 / 21);
    int64_t v549 = ((v548 * 24) + ((3 + (v548 * -21)) + i_t474));
    s143[((3 + (v548 * 3)) + i_t474)] = (s36[v549] ? s136[v549] : 0.0);
  }
  for (long long i_t475 = 0; i_t475 < 882; ++i_t475) {
    int64_t v550 = ((3 + ((i_t475 / 21) * 3)) + i_t475);
    s136[v550] = (s110[v550] + s143[v550]);
  }
  for (long long i_t476 = 0; i_t476 < 882; ++i_t476) {
    int64_t v551 = (i_t476 / 21);
    int64_t v552 = ((v551 * 24) + ((3 + (v551 * -21)) + i_t476));
    s110[((3 + (v551 * 3)) + i_t476)] = (s37[v552] ? s136[v552] : 0.0);
  }
  for (long long i_t477 = 0; i_t477 < 882; ++i_t477) {
    s136[i_t477] = (s39[i_t477] ? s110[(((i_t477 / 21) * 24) + (3 + (i_t477 % 21)))] : 0.0);
  }
  for (long long z_t478_start = 0; z_t478_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t478_start += SCALY_WIDTH_8_8_8_8) {
    lanes_117(z_t478_start, SCALY_WIDTH_8_8_8_8, s110);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_117(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s110);
#endif
  for (long long i_t478 = 0; i_t478 < 882; ++i_t478) {
    s110[(((i_t478 / 21) * 18) + i_t478)] = s136[i_t478];
  }
  for (long long i_t479 = 0; i_t479 < 1638; ++i_t479) {
    s136[i_t479] = (s48[i_t479] ? s110[i_t479] : 0.0);
  }
  for (long long i_t480 = 0; i_t480 < 756; ++i_t480) {
    s110[i_t480] = (s49[i_t480] ? s90[(((i_t480 / 18) * 39) + (i_t480 % 18))] : 0.0);
  }
  for (long long z_t481_start = 0; z_t481_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t481_start += SCALY_WIDTH_8_8_8_8) {
    lanes_118(z_t481_start, SCALY_WIDTH_8_8_8_8, s90);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_118(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s90);
#endif
  for (long long i_t481 = 0; i_t481 < 756; ++i_t481) {
    s90[((21 + ((i_t481 / 18) * 21)) + i_t481)] = s110[i_t481];
  }
  for (long long i_t482 = 0; i_t482 < 1638; ++i_t482) {
    s110[i_t482] = (s51[i_t482] ? s90[i_t482] : 0.0);
  }
  for (long long i_t483_start = 0; i_t483_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t483_start += SCALY_WIDTH_8_8_8_8) {
    lanes_119(i_t483_start, SCALY_WIDTH_8_8_8_8, s110, s136, s90);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_119(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s110, s136, s90);
#endif
  for (long long i_t484 = 0; i_t484 < 1638; ++i_t484) {
    s110[i_t484] = (s52[i_t484] ? s90[i_t484] : 0.0);
  }
  for (long long i_t485_start = 0; i_t485_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t485_start += SCALY_WIDTH_8_8_8_8) {
    lanes_120(i_t485_start, SCALY_WIDTH_8_8_8_8, s110, s9, s90);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_120(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s110, s9, s90);
#endif
  for (long long i_t486 = 0; i_t486 < 1638; ++i_t486) {
    s9[i_t486] = (s53[i_t486] ? s90[i_t486] : 0.0);
  }
  for (long long z_t487_start = 0; z_t487_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t487_start += SCALY_WIDTH_8_8_8_8) {
    lanes_121(z_t487_start, SCALY_WIDTH_8_8_8_8, s90);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_121(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s90);
#endif
  for (long long i_t487_start = 0; i_t487_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t487_start += SCALY_WIDTH_8_8_8_8) {
    lanes_122(i_t487_start, SCALY_WIDTH_8_8_8_8, s9, s90);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_122(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s9, s90);
#endif
  for (long long i_t488 = 0; i_t488 < 1638; ++i_t488) {
    s9[i_t488] = ((s12[i_t488] != 0.0) ? s90[i_t488] : 0.0);
  }
  for (long long i_t500_start = 0; i_t500_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t500_start += SCALY_WIDTH_8_8_8_8) {
    lanes_123(i_t500_start, SCALY_WIDTH_8_8_8_8, s12, s9, t499);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_123(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s12, s9, t499);
#endif
  for (long long z_t501_start = 0; z_t501_start <= 1764 - SCALY_WIDTH_8_8_8_8; z_t501_start += SCALY_WIDTH_8_8_8_8) {
    lanes_124(z_t501_start, SCALY_WIDTH_8_8_8_8, s9);
  }
#if (1764 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_124(1764 - 1764 % SCALY_WIDTH_8_8_8_8, 1764 % SCALY_WIDTH_8_8_8_8, s9);
#endif
  for (long long i_t501 = 0; i_t501 < 126; ++i_t501) {
    s9[((39 + ((i_t501 / 3) * 39)) + i_t501)] = s87[i_t501];
  }
  for (long long i_t501_2 = 0; i_t501_2 < 1638; ++i_t501_2) {
    int64_t v553 = (((i_t501_2 / 39) * 3) + i_t501_2);
    s9[v553] = (s9[v553] + s12[i_t501_2]);
  }
  for (long long it_t502 = 0; it_t502 < 1; ++it_t502) {
    int64_t v554 = (3 * it_t502);
    link_adj_3b380608b7_support_raw((s47 + v554), (s47 + (3 + v554)), (s142 + v554), (s12 + (it_t502 * 6)));
  }
  for (long long it_t502_2 = 0; it_t502_2 < 6; ++it_t502_2) {
    int64_t v555 = (1 + it_t502_2);
    int64_t v556 = (3 * v555);
    link_adj_3b380608b7_raw((s47 + v556), (s47 + (3 + v556)), (s142 + v556), (s12 + (v555 * 6)));
  }
  for (long long z_t503 = 0; z_t503 < 3; ++z_t503) {
    s0[(21 + z_t503)] = 0.0;
  }
  for (long long i_t503_start = 0; i_t503_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t503_start += SCALY_WIDTH_8_8_8_8) {
    lanes_125(i_t503_start, SCALY_WIDTH_8_8_8_8, s0, s12);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_125(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s0, s12);
#endif
  for (long long i_t503_2_start = 0; i_t503_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t503_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_126(i_t503_2_start, SCALY_WIDTH_8_8_8_8, s0, s12);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_126(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s0, s12);
#endif
  for (long long z_t504_start = 0; z_t504_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t504_start += SCALY_WIDTH_8_8_8_8) {
    lanes_127(z_t504_start, SCALY_WIDTH_8_8_8_8, s1);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_127(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s1);
#endif
  for (long long i_t504_start = 0; i_t504_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t504_start += SCALY_WIDTH_8_8_8_8) {
    lanes_128(i_t504_start, SCALY_WIDTH_8_8_8_8, s0, s1);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_128(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s0, s1);
#endif
  for (long long i_t504_2_start = 0; i_t504_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t504_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_129(i_t504_2_start, SCALY_WIDTH_8_8_8_8, s1, s140);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_129(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s1, s140);
#endif
  for (long long z_t505 = 0; z_t505 < 3; ++z_t505) {
    s0[(18 + z_t505)] = 0.0;
  }
  for (long long i_t505_start = 0; i_t505_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t505_start += SCALY_WIDTH_8_8_8_8) {
    lanes_130(i_t505_start, SCALY_WIDTH_8_8_8_8, s0, t489, z);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_130(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s0, t489, z);
#endif
  for (long long i_t505_2 = 0; i_t505_2 < 3; ++i_t505_2) {
    int64_t v561 = (18 + i_t505_2);
    s0[v561] = (s0[v561] + (2.0 * (t494[i_t505_2] * (z[v561] - k506[i_t505_2]))));
  }
  for (long long z_t507_start = 0; z_t507_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t507_start += SCALY_WIDTH_8_8_8_8) {
    lanes_131(z_t507_start, SCALY_WIDTH_8_8_8_8, s2);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_131(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s2);
#endif
  for (long long i_t507_start = 0; i_t507_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t507_start += SCALY_WIDTH_8_8_8_8) {
    lanes_132(i_t507_start, SCALY_WIDTH_8_8_8_8, lam_g, s1, s139, s2, s42, s83);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_132(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, lam_g, s1, s139, s2, s42, s83);
#endif
  for (long long i_t507_2_start = 0; i_t507_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t507_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_133(i_t507_2_start, SCALY_WIDTH_8_8_8_8, s0, s2);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_133(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s0, s2);
#endif
  for (long long z_t508_start = 0; z_t508_start <= 42 - SCALY_WIDTH_8_8_8_8; z_t508_start += SCALY_WIDTH_8_8_8_8) {
    lanes_134(z_t508_start, SCALY_WIDTH_8_8_8_8, s0);
  }
#if (42 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_134(42 - 42 % SCALY_WIDTH_8_8_8_8, 42 % SCALY_WIDTH_8_8_8_8, s0);
#endif
  for (long long i_t508 = 0; i_t508 < 3; ++i_t508) {
    int64_t v563 = (18 + i_t508);
    s0[(39 + i_t508)] = ((((s6[v563] + s44[v563]) + s84[v563]) + s140[v563]) + (2.0 * (t369[i_t508] * t1[i_t508])));
  }
  for (long long i_t508_2_start = 0; i_t508_2_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t508_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_135(i_t508_2_start, SCALY_WIDTH_8_8_8_8, s0, s2);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_135(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s0, s2);
#endif
  for (long long j_hess_0_0 = 0; j_hess_0_0 < 42; ++j_hess_0_0) {
    for (long long j_hess_0_start = 0; j_hess_0_start <= 42 - SCALY_WIDTH_8_8_8_8; j_hess_0_start += SCALY_WIDTH_8_8_8_8) {
      lanes_136(j_hess_0_start, SCALY_WIDTH_8_8_8_8, hess, s9, j_hess_0_0);
    }
#if (42 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_136(42 - 42 % SCALY_WIDTH_8_8_8_8, 42 % SCALY_WIDTH_8_8_8_8, hess, s9, j_hess_0_0);
#endif
  }
  for (long long j_hess_1_start = 0; j_hess_1_start <= 42 - SCALY_WIDTH_8_8_8_8; j_hess_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_137(j_hess_1_start, SCALY_WIDTH_8_8_8_8, hess, s0);
  }
#if (42 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_137(42 - 42 % SCALY_WIDTH_8_8_8_8, 42 % SCALY_WIDTH_8_8_8_8, hess, s0);
#endif
}

static inline void paper_chain_M6_stages_initial_hess_raw(const double* x, const double* initial_state, const double* lam_g, double* hess) {
  (void)x;
  (void)initial_state;
  *(double2*)(hess) = (double2){0.0, 0.0};
  *(double2*)(hess + 2) = (double2){0.0, 0.0};
  *(double2*)(hess + 4) = (double2){0.0, 0.0};
  *(double2*)(hess + 6) = (double2){0.0, 0.0};
  *(double2*)(hess + 8) = (double2){0.0, 0.0};
  *(double2*)(hess + 10) = (double2){0.0, 0.0};
  *(double2*)(hess + 12) = (double2){0.0, 0.0};
  *(double2*)(hess + 14) = (double2){0.0, 0.0};
  *(double2*)(hess + 16) = (double2){0.0, 0.0};
  *(double2*)(hess + 18) = (double2){0.0, 0.0};
  *(double2*)(hess + 20) = (double2){0.0, 0.0};
  *(double2*)(hess + 22) = (double2){0.0, 0.0};
  *(double2*)(hess + 24) = (double2){0.0, 0.0};
  *(double2*)(hess + 26) = (double2){0.0, 0.0};
  *(double2*)(hess + 28) = (double2){0.0, 0.0};
  *(double2*)(hess + 30) = (double2){0.0, 0.0};
  *(double2*)(hess + 32) = (double2){0.0, 0.0};
  *(double2*)(hess + 34) = (double2){0.0, 0.0};
  *(double2*)(hess + 36) = (double2){0.0, 0.0};
  *(double2*)(hess + 38) = (double2){0.0, 0.0};
  *(double2*)(hess + 40) = (double2){0.0, 0.0};
  *(double2*)(hess + 42) = (double2){0.0, 0.0};
  *(double2*)(hess + 44) = (double2){0.0, 0.0};
  *(double2*)(hess + 46) = (double2){0.0, 0.0};
  *(double2*)(hess + 48) = (double2){0.0, 0.0};
  *(double2*)(hess + 50) = (double2){0.0, 0.0};
  *(double2*)(hess + 52) = (double2){0.0, 0.0};
  *(double2*)(hess + 54) = (double2){0.0, 0.0};
  *(double2*)(hess + 56) = (double2){0.0, 0.0};
  *(double2*)(hess + 58) = (double2){0.0, 0.0};
  *(double2*)(hess + 60) = (double2){0.0, 0.0};
  *(double2*)(hess + 62) = (double2){0.0, 0.0};
  *(double2*)(hess + 64) = (double2){0.0, 0.0};
  *(double2*)(hess + 66) = (double2){0.0, 0.0};
  *(double2*)(hess + 68) = (double2){0.0, 0.0};
  *(double2*)(hess + 70) = (double2){0.0, 0.0};
  *(double2*)(hess + 72) = (double2){0.0, 0.0};
  *(double2*)(hess + 74) = (double2){0.0, 0.0};
  *(double2*)(hess + 76) = (double2){0.0, 0.0};
  *(double2*)(hess + 78) = (double2){0.0, 0.0};
  *(double2*)(hess + 80) = (double2){0.0, 0.0};
  *(double2*)(hess + 82) = (double2){0.0, 0.0};
  *(double2*)(hess + 84) = (double2){0.0, 0.0};
  *(double2*)(hess + 86) = (double2){0.0, 0.0};
  *(double2*)(hess + 88) = (double2){0.0, 0.0};
  *(double2*)(hess + 90) = (double2){0.0, 0.0};
  *(double2*)(hess + 92) = (double2){0.0, 0.0};
  *(double2*)(hess + 94) = (double2){0.0, 0.0};
  *(double2*)(hess + 96) = (double2){0.0, 0.0};
  *(double2*)(hess + 98) = (double2){0.0, 0.0};
  *(double2*)(hess + 100) = (double2){0.0, 0.0};
  *(double2*)(hess + 102) = (double2){0.0, 0.0};
  *(double2*)(hess + 104) = (double2){0.0, 0.0};
  *(double2*)(hess + 106) = (double2){0.0, 0.0};
  *(double2*)(hess + 108) = (double2){0.0, 0.0};
  *(double2*)(hess + 110) = (double2){0.0, 0.0};
  *(double2*)(hess + 112) = (double2){0.0, 0.0};
  *(double2*)(hess + 114) = (double2){0.0, 0.0};
  *(double2*)(hess + 116) = (double2){0.0, 0.0};
  *(double2*)(hess + 118) = (double2){0.0, 0.0};
  *(double2*)(hess + 120) = (double2){0.0, 0.0};
  *(double2*)(hess + 122) = (double2){0.0, 0.0};
  *(double2*)(hess + 124) = (double2){0.0, 0.0};
  *(double2*)(hess + 126) = (double2){0.0, 0.0};
  *(double2*)(hess + 128) = (double2){0.0, 0.0};
  *(double2*)(hess + 130) = (double2){0.0, 0.0};
  *(double2*)(hess + 132) = (double2){0.0, 0.0};
  *(double2*)(hess + 134) = (double2){0.0, 0.0};
  *(double2*)(hess + 136) = (double2){0.0, 0.0};
  *(double2*)(hess + 138) = (double2){0.0, 0.0};
  *(double2*)(hess + 140) = (double2){0.0, 0.0};
  *(double2*)(hess + 142) = (double2){0.0, 0.0};
  *(double2*)(hess + 144) = (double2){0.0, 0.0};
  *(double2*)(hess + 146) = (double2){0.0, 0.0};
  *(double2*)(hess + 148) = (double2){0.0, 0.0};
  *(double2*)(hess + 150) = (double2){0.0, 0.0};
  *(double2*)(hess + 152) = (double2){0.0, 0.0};
  *(double2*)(hess + 154) = (double2){0.0, 0.0};
  *(double2*)(hess + 156) = (double2){0.0, 0.0};
  *(double2*)(hess + 158) = (double2){0.0, 0.0};
  *(double2*)(hess + 160) = (double2){0.0, 0.0};
  *(double2*)(hess + 162) = (double2){0.0, 0.0};
  *(double2*)(hess + 164) = (double2){0.0, 0.0};
  *(double2*)(hess + 166) = (double2){0.0, 0.0};
  *(double2*)(hess + 168) = (double2){0.0, 0.0};
  *(double2*)(hess + 170) = (double2){0.0, 0.0};
  *(double2*)(hess + 172) = (double2){0.0, 0.0};
  *(double2*)(hess + 174) = (double2){0.0, 0.0};
  *(double2*)(hess + 176) = (double2){0.0, 0.0};
  *(double2*)(hess + 178) = (double2){0.0, 0.0};
  *(double2*)(hess + 180) = (double2){0.0, 0.0};
  *(double2*)(hess + 182) = (double2){0.0, 0.0};
  *(double2*)(hess + 184) = (double2){0.0, 0.0};
  *(double2*)(hess + 186) = (double2){0.0, 0.0};
  *(double2*)(hess + 188) = (double2){0.0, 0.0};
  *(double2*)(hess + 190) = (double2){0.0, 0.0};
  *(double2*)(hess + 192) = (double2){0.0, 0.0};
  *(double2*)(hess + 194) = (double2){0.0, 0.0};
  *(double2*)(hess + 196) = (double2){0.0, 0.0};
  *(double2*)(hess + 198) = (double2){0.0, 0.0};
  *(double2*)(hess + 200) = (double2){0.0, 0.0};
  *(double2*)(hess + 202) = (double2){0.0, 0.0};
  *(double2*)(hess + 204) = (double2){0.0, 0.0};
  *(double2*)(hess + 206) = (double2){0.0, 0.0};
  *(double2*)(hess + 208) = (double2){0.0, 0.0};
  *(double2*)(hess + 210) = (double2){0.0, 0.0};
  *(double2*)(hess + 212) = (double2){0.0, 0.0};
  *(double2*)(hess + 214) = (double2){0.0, 0.0};
  *(double2*)(hess + 216) = (double2){0.0, 0.0};
  *(double2*)(hess + 218) = (double2){0.0, 0.0};
  *(double2*)(hess + 220) = (double2){0.0, 0.0};
  *(double2*)(hess + 222) = (double2){0.0, 0.0};
  *(double2*)(hess + 224) = (double2){0.0, 0.0};
  *(double2*)(hess + 226) = (double2){0.0, 0.0};
  *(double2*)(hess + 228) = (double2){0.0, 0.0};
  *(double2*)(hess + 230) = (double2){0.0, 0.0};
  *(double2*)(hess + 232) = (double2){0.0, 0.0};
  *(double2*)(hess + 234) = (double2){0.0, 0.0};
  *(double2*)(hess + 236) = (double2){0.0, 0.0};
  *(double2*)(hess + 238) = (double2){0.0, 0.0};
  *(double2*)(hess + 240) = (double2){0.0, 0.0};
  *(double2*)(hess + 242) = (double2){0.0, 0.0};
  *(double2*)(hess + 244) = (double2){0.0, 0.0};
  *(double2*)(hess + 246) = (double2){0.0, 0.0};
  *(double2*)(hess + 248) = (double2){0.0, 0.0};
  *(double2*)(hess + 250) = (double2){0.0, 0.0};
  *(double2*)(hess + 252) = (double2){0.0, 0.0};
  *(double2*)(hess + 254) = (double2){0.0, 0.0};
  *(double2*)(hess + 256) = (double2){0.0, 0.0};
  *(double2*)(hess + 258) = (double2){0.0, 0.0};
  *(double2*)(hess + 260) = (double2){0.0, 0.0};
  *(double2*)(hess + 262) = (double2){0.0, 0.0};
  *(double2*)(hess + 264) = (double2){0.0, 0.0};
  *(double2*)(hess + 266) = (double2){0.0, 0.0};
  *(double2*)(hess + 268) = (double2){0.0, 0.0};
  *(double2*)(hess + 270) = (double2){0.0, 0.0};
  *(double2*)(hess + 272) = (double2){0.0, 0.0};
  *(double2*)(hess + 274) = (double2){0.0, 0.0};
  *(double2*)(hess + 276) = (double2){0.0, 0.0};
  *(double2*)(hess + 278) = (double2){0.0, 0.0};
  *(double2*)(hess + 280) = (double2){0.0, 0.0};
  *(double2*)(hess + 282) = (double2){0.0, 0.0};
  *(double2*)(hess + 284) = (double2){0.0, 0.0};
  *(double2*)(hess + 286) = (double2){0.0, 0.0};
  *(double2*)(hess + 288) = (double2){0.0, 0.0};
  *(double2*)(hess + 290) = (double2){0.0, 0.0};
  *(double2*)(hess + 292) = (double2){0.0, 0.0};
  *(double2*)(hess + 294) = (double2){0.0, 0.0};
  *(double2*)(hess + 296) = (double2){0.0, 0.0};
  *(double2*)(hess + 298) = (double2){0.0, 0.0};
  *(double2*)(hess + 300) = (double2){0.0, 0.0};
  *(double2*)(hess + 302) = (double2){0.0, 0.0};
  *(double2*)(hess + 304) = (double2){0.0, 0.0};
  *(double2*)(hess + 306) = (double2){0.0, 0.0};
  *(double2*)(hess + 308) = (double2){0.0, 0.0};
  *(double2*)(hess + 310) = (double2){0.0, 0.0};
  *(double2*)(hess + 312) = (double2){0.0, 0.0};
  *(double2*)(hess + 314) = (double2){0.0, 0.0};
  *(double2*)(hess + 316) = (double2){0.0, 0.0};
  *(double2*)(hess + 318) = (double2){0.0, 0.0};
  *(double2*)(hess + 320) = (double2){0.0, 0.0};
  *(double2*)(hess + 322) = (double2){0.0, 0.0};
  *(double2*)(hess + 324) = (double2){0.0, 0.0};
  *(double2*)(hess + 326) = (double2){0.0, 0.0};
  *(double2*)(hess + 328) = (double2){0.0, 0.0};
  *(double2*)(hess + 330) = (double2){0.0, 0.0};
  *(double2*)(hess + 332) = (double2){0.0, 0.0};
  *(double2*)(hess + 334) = (double2){0.0, 0.0};
  *(double2*)(hess + 336) = (double2){0.0, 0.0};
  *(double2*)(hess + 338) = (double2){0.0, 0.0};
  *(double2*)(hess + 340) = (double2){0.0, 0.0};
  *(double2*)(hess + 342) = (double2){0.0, 0.0};
  *(double2*)(hess + 344) = (double2){0.0, 0.0};
  *(double2*)(hess + 346) = (double2){0.0, 0.0};
  *(double2*)(hess + 348) = (double2){0.0, 0.0};
  *(double2*)(hess + 350) = (double2){0.0, 0.0};
  *(double2*)(hess + 352) = (double2){0.0, 0.0};
  *(double2*)(hess + 354) = (double2){0.0, 0.0};
  *(double2*)(hess + 356) = (double2){0.0, 0.0};
  *(double2*)(hess + 358) = (double2){0.0, 0.0};
  *(double2*)(hess + 360) = (double2){0.0, 0.0};
  *(double2*)(hess + 362) = (double2){0.0, 0.0};
  *(double2*)(hess + 364) = (double2){0.0, 0.0};
  *(double2*)(hess + 366) = (double2){0.0, 0.0};
  *(double2*)(hess + 368) = (double2){0.0, 0.0};
  *(double2*)(hess + 370) = (double2){0.0, 0.0};
  *(double2*)(hess + 372) = (double2){0.0, 0.0};
  *(double2*)(hess + 374) = (double2){0.0, 0.0};
  *(double2*)(hess + 376) = (double2){0.0, 0.0};
  *(double2*)(hess + 378) = (double2){0.0, 0.0};
  *(double2*)(hess + 380) = (double2){0.0, 0.0};
  *(double2*)(hess + 382) = (double2){0.0, 0.0};
  *(double2*)(hess + 384) = (double2){0.0, 0.0};
  *(double2*)(hess + 386) = (double2){0.0, 0.0};
  *(double2*)(hess + 388) = (double2){0.0, 0.0};
  *(double2*)(hess + 390) = (double2){0.0, 0.0};
  *(double2*)(hess + 392) = (double2){0.0, 0.0};
  *(double2*)(hess + 394) = (double2){0.0, 0.0};
  *(double2*)(hess + 396) = (double2){0.0, 0.0};
  *(double2*)(hess + 398) = (double2){0.0, 0.0};
  *(double2*)(hess + 400) = (double2){0.0, 0.0};
  *(double2*)(hess + 402) = (double2){0.0, 0.0};
  *(double2*)(hess + 404) = (double2){0.0, 0.0};
  *(double2*)(hess + 406) = (double2){0.0, 0.0};
  *(double2*)(hess + 408) = (double2){0.0, 0.0};
  *(double2*)(hess + 410) = (double2){0.0, 0.0};
  *(double2*)(hess + 412) = (double2){0.0, 0.0};
  *(double2*)(hess + 414) = (double2){0.0, 0.0};
  *(double2*)(hess + 416) = (double2){0.0, 0.0};
  *(double2*)(hess + 418) = (double2){0.0, 0.0};
  *(double2*)(hess + 420) = (double2){0.0, 0.0};
  *(double2*)(hess + 422) = (double2){0.0, 0.0};
  *(double2*)(hess + 424) = (double2){0.0, 0.0};
  *(double2*)(hess + 426) = (double2){0.0, 0.0};
  *(double2*)(hess + 428) = (double2){0.0, 0.0};
  *(double2*)(hess + 430) = (double2){0.0, 0.0};
  *(double2*)(hess + 432) = (double2){0.0, 0.0};
  *(double2*)(hess + 434) = (double2){0.0, 0.0};
  *(double2*)(hess + 436) = (double2){0.0, 0.0};
  *(double2*)(hess + 438) = (double2){0.0, 0.0};
  *(double2*)(hess + 440) = (double2){0.0, 0.0};
  *(double2*)(hess + 442) = (double2){0.0, 0.0};
  *(double2*)(hess + 444) = (double2){0.0, 0.0};
  *(double2*)(hess + 446) = (double2){0.0, 0.0};
  *(double2*)(hess + 448) = (double2){0.0, 0.0};
  *(double2*)(hess + 450) = (double2){0.0, 0.0};
  *(double2*)(hess + 452) = (double2){0.0, 0.0};
  *(double2*)(hess + 454) = (double2){0.0, 0.0};
  *(double2*)(hess + 456) = (double2){0.0, 0.0};
  *(double2*)(hess + 458) = (double2){0.0, 0.0};
  *(double2*)(hess + 460) = (double2){0.0, 0.0};
  *(double2*)(hess + 462) = (double2){0.0, 0.0};
  *(double2*)(hess + 464) = (double2){0.0, 0.0};
  *(double2*)(hess + 466) = (double2){0.0, 0.0};
  *(double2*)(hess + 468) = (double2){0.0, 0.0};
  *(double2*)(hess + 470) = (double2){0.0, 0.0};
  *(double2*)(hess + 472) = (double2){0.0, 0.0};
  *(double2*)(hess + 474) = (double2){0.0, 0.0};
  *(double2*)(hess + 476) = (double2){0.0, 0.0};
  *(double2*)(hess + 478) = (double2){0.0, 0.0};
  *(double2*)(hess + 480) = (double2){0.0, 0.0};
  *(double2*)(hess + 482) = (double2){0.0, 0.0};
  *(double2*)(hess + 484) = (double2){0.0, 0.0};
  *(double2*)(hess + 486) = (double2){0.0, 0.0};
  *(double2*)(hess + 488) = (double2){0.0, 0.0};
  *(double2*)(hess + 490) = (double2){0.0, 0.0};
  *(double2*)(hess + 492) = (double2){0.0, 0.0};
  *(double2*)(hess + 494) = (double2){0.0, 0.0};
  *(double2*)(hess + 496) = (double2){0.0, 0.0};
  *(double2*)(hess + 498) = (double2){0.0, 0.0};
  *(double2*)(hess + 500) = (double2){0.0, 0.0};
  *(double2*)(hess + 502) = (double2){0.0, 0.0};
  *(double2*)(hess + 504) = (double2){0.0, 0.0};
  *(double2*)(hess + 506) = (double2){0.0, 0.0};
  *(double2*)(hess + 508) = (double2){0.0, 0.0};
  *(double2*)(hess + 510) = (double2){0.0, 0.0};
  *(double2*)(hess + 512) = (double2){0.0, 0.0};
  *(double2*)(hess + 514) = (double2){0.0, 0.0};
  *(double2*)(hess + 516) = (double2){0.0, 0.0};
  *(double2*)(hess + 518) = (double2){0.0, 0.0};
  *(double2*)(hess + 520) = (double2){0.0, 0.0};
  *(double2*)(hess + 522) = (double2){0.0, 0.0};
  *(double2*)(hess + 524) = (double2){0.0, 0.0};
  *(double2*)(hess + 526) = (double2){0.0, 0.0};
  *(double2*)(hess + 528) = (double2){0.0, 0.0};
  *(double2*)(hess + 530) = (double2){0.0, 0.0};
  *(double2*)(hess + 532) = (double2){0.0, 0.0};
  *(double2*)(hess + 534) = (double2){0.0, 0.0};
  *(double2*)(hess + 536) = (double2){0.0, 0.0};
  *(double2*)(hess + 538) = (double2){0.0, 0.0};
  *(double2*)(hess + 540) = (double2){0.0, 0.0};
  *(double2*)(hess + 542) = (double2){0.0, 0.0};
  *(double2*)(hess + 544) = (double2){0.0, 0.0};
  *(double2*)(hess + 546) = (double2){0.0, 0.0};
  *(double2*)(hess + 548) = (double2){0.0, 0.0};
  *(double2*)(hess + 550) = (double2){0.0, 0.0};
  *(double2*)(hess + 552) = (double2){0.0, 0.0};
  *(double2*)(hess + 554) = (double2){0.0, 0.0};
  *(double2*)(hess + 556) = (double2){0.0, 0.0};
  *(double2*)(hess + 558) = (double2){0.0, 0.0};
  *(double2*)(hess + 560) = (double2){0.0, 0.0};
  *(double2*)(hess + 562) = (double2){0.0, 0.0};
  *(double2*)(hess + 564) = (double2){0.0, 0.0};
  *(double2*)(hess + 566) = (double2){0.0, 0.0};
  *(double2*)(hess + 568) = (double2){0.0, 0.0};
  *(double2*)(hess + 570) = (double2){0.0, 0.0};
  *(double2*)(hess + 572) = (double2){0.0, 0.0};
  *(double2*)(hess + 574) = (double2){0.0, 0.0};
  *(double2*)(hess + 576) = (double2){0.0, 0.0};
  *(double2*)(hess + 578) = (double2){0.0, 0.0};
  *(double2*)(hess + 580) = (double2){0.0, 0.0};
  *(double2*)(hess + 582) = (double2){0.0, 0.0};
  *(double2*)(hess + 584) = (double2){0.0, 0.0};
  *(double2*)(hess + 586) = (double2){0.0, 0.0};
  *(double2*)(hess + 588) = (double2){0.0, 0.0};
  *(double2*)(hess + 590) = (double2){0.0, 0.0};
  *(double2*)(hess + 592) = (double2){0.0, 0.0};
  *(double2*)(hess + 594) = (double2){0.0, 0.0};
  *(double2*)(hess + 596) = (double2){0.0, 0.0};
  *(double2*)(hess + 598) = (double2){0.0, 0.0};
  *(double2*)(hess + 600) = (double2){0.0, 0.0};
  *(double2*)(hess + 602) = (double2){0.0, 0.0};
  *(double2*)(hess + 604) = (double2){0.0, 0.0};
  *(double2*)(hess + 606) = (double2){0.0, 0.0};
  *(double2*)(hess + 608) = (double2){0.0, 0.0};
  *(double2*)(hess + 610) = (double2){0.0, 0.0};
  *(double2*)(hess + 612) = (double2){0.0, 0.0};
  *(double2*)(hess + 614) = (double2){0.0, 0.0};
  *(double2*)(hess + 616) = (double2){0.0, 0.0};
  *(double2*)(hess + 618) = (double2){0.0, 0.0};
  *(double2*)(hess + 620) = (double2){0.0, 0.0};
  *(double2*)(hess + 622) = (double2){0.0, 0.0};
  *(double2*)(hess + 624) = (double2){0.0, 0.0};
  *(double2*)(hess + 626) = (double2){0.0, 0.0};
  *(double2*)(hess + 628) = (double2){0.0, 0.0};
  *(double2*)(hess + 630) = (double2){0.0, 0.0};
  *(double2*)(hess + 632) = (double2){0.0, 0.0};
  *(double2*)(hess + 634) = (double2){0.0, 0.0};
  *(double2*)(hess + 636) = (double2){0.0, 0.0};
  *(double2*)(hess + 638) = (double2){0.0, 0.0};
  *(double2*)(hess + 640) = (double2){0.0, 0.0};
  *(double2*)(hess + 642) = (double2){0.0, 0.0};
  *(double2*)(hess + 644) = (double2){0.0, 0.0};
  *(double2*)(hess + 646) = (double2){0.0, 0.0};
  *(double2*)(hess + 648) = (double2){0.0, 0.0};
  *(double2*)(hess + 650) = (double2){0.0, 0.0};
  *(double2*)(hess + 652) = (double2){0.0, 0.0};
  *(double2*)(hess + 654) = (double2){0.0, 0.0};
  *(double2*)(hess + 656) = (double2){0.0, 0.0};
  *(double2*)(hess + 658) = (double2){0.0, 0.0};
  *(double2*)(hess + 660) = (double2){0.0, 0.0};
  *(double2*)(hess + 662) = (double2){0.0, 0.0};
  *(double2*)(hess + 664) = (double2){0.0, 0.0};
  *(double2*)(hess + 666) = (double2){0.0, 0.0};
  *(double2*)(hess + 668) = (double2){0.0, 0.0};
  *(double2*)(hess + 670) = (double2){0.0, 0.0};
  *(double2*)(hess + 672) = (double2){0.0, 0.0};
  *(double2*)(hess + 674) = (double2){0.0, 0.0};
  *(double2*)(hess + 676) = (double2){0.0, 0.0};
  *(double2*)(hess + 678) = (double2){0.0, 0.0};
  *(double2*)(hess + 680) = (double2){0.0, 0.0};
  *(double2*)(hess + 682) = (double2){0.0, 0.0};
  *(double2*)(hess + 684) = (double2){0.0, 0.0};
  *(double2*)(hess + 686) = (double2){0.0, 0.0};
  *(double2*)(hess + 688) = (double2){0.0, 0.0};
  *(double2*)(hess + 690) = (double2){0.0, 0.0};
  *(double2*)(hess + 692) = (double2){0.0, 0.0};
  *(double2*)(hess + 694) = (double2){0.0, 0.0};
  *(double2*)(hess + 696) = (double2){0.0, 0.0};
  *(double2*)(hess + 698) = (double2){0.0, 0.0};
  *(double2*)(hess + 700) = (double2){0.0, 0.0};
  *(double2*)(hess + 702) = (double2){0.0, 0.0};
  *(double2*)(hess + 704) = (double2){0.0, 0.0};
  *(double2*)(hess + 706) = (double2){0.0, 0.0};
  *(double2*)(hess + 708) = (double2){0.0, 0.0};
  *(double2*)(hess + 710) = (double2){0.0, 0.0};
  *(double2*)(hess + 712) = (double2){0.0, 0.0};
  *(double2*)(hess + 714) = (double2){0.0, 0.0};
  *(double2*)(hess + 716) = (double2){0.0, 0.0};
  *(double2*)(hess + 718) = (double2){0.0, 0.0};
  *(double2*)(hess + 720) = (double2){0.0, 0.0};
  *(double2*)(hess + 722) = (double2){0.0, 0.0};
  *(double2*)(hess + 724) = (double2){0.0, 0.0};
  *(double2*)(hess + 726) = (double2){0.0, 0.0};
  *(double2*)(hess + 728) = (double2){0.0, 0.0};
  *(double2*)(hess + 730) = (double2){0.0, 0.0};
  *(double2*)(hess + 732) = (double2){0.0, 0.0};
  *(double2*)(hess + 734) = (double2){0.0, 0.0};
  *(double2*)(hess + 736) = (double2){0.0, 0.0};
  *(double2*)(hess + 738) = (double2){0.0, 0.0};
  *(double2*)(hess + 740) = (double2){0.0, 0.0};
  *(double2*)(hess + 742) = (double2){0.0, 0.0};
  *(double2*)(hess + 744) = (double2){0.0, 0.0};
  *(double2*)(hess + 746) = (double2){0.0, 0.0};
  *(double2*)(hess + 748) = (double2){0.0, 0.0};
  *(double2*)(hess + 750) = (double2){0.0, 0.0};
  *(double2*)(hess + 752) = (double2){0.0, 0.0};
  *(double2*)(hess + 754) = (double2){0.0, 0.0};
  *(double2*)(hess + 756) = (double2){0.0, 0.0};
  *(double2*)(hess + 758) = (double2){0.0, 0.0};
  *(double2*)(hess + 760) = (double2){0.0, 0.0};
  *(double2*)(hess + 762) = (double2){0.0, 0.0};
  *(double2*)(hess + 764) = (double2){0.0, 0.0};
  *(double2*)(hess + 766) = (double2){0.0, 0.0};
  *(double2*)(hess + 768) = (double2){0.0, 0.0};
  *(double2*)(hess + 770) = (double2){0.0, 0.0};
  *(double2*)(hess + 772) = (double2){0.0, 0.0};
  *(double2*)(hess + 774) = (double2){0.0, 0.0};
  *(double2*)(hess + 776) = (double2){0.0, 0.0};
  *(double2*)(hess + 778) = (double2){0.0, 0.0};
  *(double2*)(hess + 780) = (double2){0.0, 0.0};
  *(double2*)(hess + 782) = (double2){0.0, 0.0};
  *(double2*)(hess + 784) = (double2){0.0, 0.0};
  *(double2*)(hess + 786) = (double2){0.0, 0.0};
  *(double2*)(hess + 788) = (double2){0.0, 0.0};
  *(double2*)(hess + 790) = (double2){0.0, 0.0};
  *(double2*)(hess + 792) = (double2){0.0, 0.0};
  *(double2*)(hess + 794) = (double2){0.0, 0.0};
  *(double2*)(hess + 796) = (double2){0.0, 0.0};
  *(double2*)(hess + 798) = (double2){0.0, 0.0};
  *(double2*)(hess + 800) = (double2){0.0, 0.0};
  *(double2*)(hess + 802) = (double2){0.0, 0.0};
  *(double2*)(hess + 804) = (double2){0.0, 0.0};
  *(double2*)(hess + 806) = (double2){0.0, 0.0};
  *(double2*)(hess + 808) = (double2){0.0, 0.0};
  *(double2*)(hess + 810) = (double2){0.0, 0.0};
  *(double2*)(hess + 812) = (double2){0.0, 0.0};
  *(double2*)(hess + 814) = (double2){0.0, 0.0};
  *(double2*)(hess + 816) = (double2){0.0, 0.0};
  *(double2*)(hess + 818) = (double2){0.0, 0.0};
  *(double2*)(hess + 820) = (double2){0.0, 0.0};
  *(double2*)(hess + 822) = (double2){0.0, 0.0};
  *(double2*)(hess + 824) = (double2){0.0, 0.0};
  *(double2*)(hess + 826) = (double2){0.0, 0.0};
  *(double2*)(hess + 828) = (double2){0.0, 0.0};
  *(double2*)(hess + 830) = (double2){0.0, 0.0};
  *(double2*)(hess + 832) = (double2){0.0, 0.0};
  *(double2*)(hess + 834) = (double2){0.0, 0.0};
  *(double2*)(hess + 836) = (double2){0.0, 0.0};
  *(double2*)(hess + 838) = (double2){0.0, 0.0};
  *(double2*)(hess + 840) = (double2){0.0, 0.0};
  *(double2*)(hess + 842) = (double2){0.0, 0.0};
  *(double2*)(hess + 844) = (double2){0.0, 0.0};
  *(double2*)(hess + 846) = (double2){0.0, 0.0};
  *(double2*)(hess + 848) = (double2){0.0, 0.0};
  *(double2*)(hess + 850) = (double2){0.0, 0.0};
  *(double2*)(hess + 852) = (double2){0.0, 0.0};
  *(double2*)(hess + 854) = (double2){0.0, 0.0};
  *(double2*)(hess + 856) = (double2){0.0, 0.0};
  *(double2*)(hess + 858) = (double2){0.0, 0.0};
  *(double2*)(hess + 860) = (double2){0.0, 0.0};
  *(double2*)(hess + 862) = (double2){0.0, 0.0};
  *(double2*)(hess + 864) = (double2){0.0, 0.0};
  *(double2*)(hess + 866) = (double2){0.0, 0.0};
  *(double2*)(hess + 868) = (double2){0.0, 0.0};
  *(double2*)(hess + 870) = (double2){0.0, 0.0};
  *(double2*)(hess + 872) = (double2){0.0, 0.0};
  *(double2*)(hess + 874) = (double2){0.0, 0.0};
  *(double2*)(hess + 876) = (double2){0.0, 0.0};
  *(double2*)(hess + 878) = (double2){0.0, 0.0};
  *(double2*)(hess + 880) = (double2){0.0, 0.0};
  *(double2*)(hess + 882) = (double2){0.0, 0.0};
  *(double2*)(hess + 884) = (double2){0.0, 0.0};
  *(double2*)(hess + 886) = (double2){0.0, 0.0};
  *(double2*)(hess + 888) = (double2){0.0, 0.0};
  *(double2*)(hess + 890) = (double2){0.0, 0.0};
  *(double2*)(hess + 892) = (double2){0.0, 0.0};
  *(double2*)(hess + 894) = (double2){0.0, 0.0};
  *(double2*)(hess + 896) = (double2){0.0, 0.0};
  *(double2*)(hess + 898) = (double2){0.0, 0.0};
  *(double2*)(hess + 900) = (double2){0.0, 0.0};
  *(double2*)(hess + 902) = (double2){0.0, 0.0};
  *(double2*)(hess + 904) = (double2){0.0, 0.0};
  *(double2*)(hess + 906) = (double2){0.0, 0.0};
  *(double2*)(hess + 908) = (double2){0.0, 0.0};
  *(double2*)(hess + 910) = (double2){0.0, 0.0};
  *(double2*)(hess + 912) = (double2){0.0, 0.0};
  *(double2*)(hess + 914) = (double2){0.0, 0.0};
  *(double2*)(hess + 916) = (double2){0.0, 0.0};
  *(double2*)(hess + 918) = (double2){0.0, 0.0};
  *(double2*)(hess + 920) = (double2){0.0, 0.0};
  *(double2*)(hess + 922) = (double2){0.0, 0.0};
  *(double2*)(hess + 924) = (double2){0.0, 0.0};
  *(double2*)(hess + 926) = (double2){0.0, 0.0};
  *(double2*)(hess + 928) = (double2){0.0, 0.0};
  *(double2*)(hess + 930) = (double2){0.0, 0.0};
  *(double2*)(hess + 932) = (double2){0.0, 0.0};
  *(double2*)(hess + 934) = (double2){0.0, 0.0};
  *(double2*)(hess + 936) = (double2){0.0, 0.0};
  *(double2*)(hess + 938) = (double2){0.0, 0.0};
  *(double2*)(hess + 940) = (double2){0.0, 0.0};
  *(double2*)(hess + 942) = (double2){0.0, 0.0};
  *(double2*)(hess + 944) = (double2){0.0, 0.0};
  *(double2*)(hess + 946) = (double2){0.0, 0.0};
  *(double2*)(hess + 948) = (double2){0.0, 0.0};
  *(double2*)(hess + 950) = (double2){0.0, 0.0};
  *(double2*)(hess + 952) = (double2){0.0, 0.0};
  *(double2*)(hess + 954) = (double2){0.0, 0.0};
  *(double2*)(hess + 956) = (double2){0.0, 0.0};
  *(double2*)(hess + 958) = (double2){0.0, 0.0};
  *(double2*)(hess + 960) = (double2){0.0, 0.0};
  *(double2*)(hess + 962) = (double2){0.0, 0.0};
  *(double2*)(hess + 964) = (double2){0.0, 0.0};
  *(double2*)(hess + 966) = (double2){0.0, 0.0};
  *(double2*)(hess + 968) = (double2){0.0, 0.0};
  *(double2*)(hess + 970) = (double2){0.0, 0.0};
  *(double2*)(hess + 972) = (double2){0.0, 0.0};
  *(double2*)(hess + 974) = (double2){0.0, 0.0};
  *(double2*)(hess + 976) = (double2){0.0, 0.0};
  *(double2*)(hess + 978) = (double2){0.0, 0.0};
  *(double2*)(hess + 980) = (double2){0.0, 0.0};
  *(double2*)(hess + 982) = (double2){0.0, 0.0};
  *(double2*)(hess + 984) = (double2){0.0, 0.0};
  *(double2*)(hess + 986) = (double2){0.0, 0.0};
  *(double2*)(hess + 988) = (double2){0.0, 0.0};
  *(double2*)(hess + 990) = (double2){0.0, 0.0};
  *(double2*)(hess + 992) = (double2){0.0, 0.0};
  *(double2*)(hess + 994) = (double2){0.0, 0.0};
  *(double2*)(hess + 996) = (double2){0.0, 0.0};
  *(double2*)(hess + 998) = (double2){0.0, 0.0};
  *(double2*)(hess + 1000) = (double2){0.0, 0.0};
  *(double2*)(hess + 1002) = (double2){0.0, 0.0};
  *(double2*)(hess + 1004) = (double2){0.0, 0.0};
  *(double2*)(hess + 1006) = (double2){0.0, 0.0};
  *(double2*)(hess + 1008) = (double2){0.0, 0.0};
  *(double2*)(hess + 1010) = (double2){0.0, 0.0};
  *(double2*)(hess + 1012) = (double2){0.0, 0.0};
  *(double2*)(hess + 1014) = (double2){0.0, 0.0};
  *(double2*)(hess + 1016) = (double2){0.0, 0.0};
  *(double2*)(hess + 1018) = (double2){0.0, 0.0};
  *(double2*)(hess + 1020) = (double2){0.0, 0.0};
  *(double2*)(hess + 1022) = (double2){0.0, 0.0};
  *(double2*)(hess + 1024) = (double2){0.0, 0.0};
  *(double2*)(hess + 1026) = (double2){0.0, 0.0};
  *(double2*)(hess + 1028) = (double2){0.0, 0.0};
  *(double2*)(hess + 1030) = (double2){0.0, 0.0};
  *(double2*)(hess + 1032) = (double2){0.0, 0.0};
  *(double2*)(hess + 1034) = (double2){0.0, 0.0};
  *(double2*)(hess + 1036) = (double2){0.0, 0.0};
  *(double2*)(hess + 1038) = (double2){0.0, 0.0};
  *(double2*)(hess + 1040) = (double2){0.0, 0.0};
  *(double2*)(hess + 1042) = (double2){0.0, 0.0};
  *(double2*)(hess + 1044) = (double2){0.0, 0.0};
  *(double2*)(hess + 1046) = (double2){0.0, 0.0};
  *(double2*)(hess + 1048) = (double2){0.0, 0.0};
  *(double2*)(hess + 1050) = (double2){0.0, 0.0};
  *(double2*)(hess + 1052) = (double2){0.0, 0.0};
  *(double2*)(hess + 1054) = (double2){0.0, 0.0};
  *(double2*)(hess + 1056) = (double2){0.0, 0.0};
  *(double2*)(hess + 1058) = (double2){0.0, 0.0};
  *(double2*)(hess + 1060) = (double2){0.0, 0.0};
  *(double2*)(hess + 1062) = (double2){0.0, 0.0};
  *(double2*)(hess + 1064) = (double2){0.0, 0.0};
  *(double2*)(hess + 1066) = (double2){0.0, 0.0};
  *(double2*)(hess + 1068) = (double2){0.0, 0.0};
  *(double2*)(hess + 1070) = (double2){0.0, 0.0};
  *(double2*)(hess + 1072) = (double2){0.0, 0.0};
  *(double2*)(hess + 1074) = (double2){0.0, 0.0};
  *(double2*)(hess + 1076) = (double2){0.0, 0.0};
  *(double2*)(hess + 1078) = (double2){0.0, 0.0};
  *(double2*)(hess + 1080) = (double2){0.0, 0.0};
  *(double2*)(hess + 1082) = (double2){0.0, 0.0};
  *(double2*)(hess + 1084) = (double2){0.0, 0.0};
  *(double2*)(hess + 1086) = (double2){0.0, 0.0};
  *(double2*)(hess + 1088) = (double2){0.0, 0.0};
  *(double2*)(hess + 1090) = (double2){0.0, 0.0};
  *(double2*)(hess + 1092) = (double2){0.0, 0.0};
  *(double2*)(hess + 1094) = (double2){0.0, 0.0};
  *(double2*)(hess + 1096) = (double2){0.0, 0.0};
  *(double2*)(hess + 1098) = (double2){0.0, 0.0};
  *(double2*)(hess + 1100) = (double2){0.0, 0.0};
  *(double2*)(hess + 1102) = (double2){0.0, 0.0};
  *(double2*)(hess + 1104) = (double2){0.0, 0.0};
  *(double2*)(hess + 1106) = (double2){0.0, 0.0};
  *(double2*)(hess + 1108) = (double2){0.0, 0.0};
  *(double2*)(hess + 1110) = (double2){0.0, 0.0};
  *(double2*)(hess + 1112) = (double2){0.0, 0.0};
  *(double2*)(hess + 1114) = (double2){0.0, 0.0};
  *(double2*)(hess + 1116) = (double2){0.0, 0.0};
  *(double2*)(hess + 1118) = (double2){0.0, 0.0};
  *(double2*)(hess + 1120) = (double2){0.0, 0.0};
  *(double2*)(hess + 1122) = (double2){0.0, 0.0};
  *(double2*)(hess + 1124) = (double2){0.0, 0.0};
  *(double2*)(hess + 1126) = (double2){0.0, 0.0};
  *(double2*)(hess + 1128) = (double2){0.0, 0.0};
  *(double2*)(hess + 1130) = (double2){0.0, 0.0};
  *(double2*)(hess + 1132) = (double2){0.0, 0.0};
  *(double2*)(hess + 1134) = (double2){0.0, 0.0};
  *(double2*)(hess + 1136) = (double2){0.0, 0.0};
  *(double2*)(hess + 1138) = (double2){0.0, 0.0};
  *(double2*)(hess + 1140) = (double2){0.0, 0.0};
  *(double2*)(hess + 1142) = (double2){0.0, 0.0};
  *(double2*)(hess + 1144) = (double2){0.0, 0.0};
  *(double2*)(hess + 1146) = (double2){0.0, 0.0};
  *(double2*)(hess + 1148) = (double2){0.0, 0.0};
  *(double2*)(hess + 1150) = (double2){0.0, 0.0};
  *(double2*)(hess + 1152) = (double2){0.0, 0.0};
  *(double2*)(hess + 1154) = (double2){0.0, 0.0};
  *(double2*)(hess + 1156) = (double2){0.0, 0.0};
  *(double2*)(hess + 1158) = (double2){0.0, 0.0};
  *(double2*)(hess + 1160) = (double2){0.0, 0.0};
  *(double2*)(hess + 1162) = (double2){0.0, 0.0};
  *(double2*)(hess + 1164) = (double2){0.0, 0.0};
  *(double2*)(hess + 1166) = (double2){0.0, 0.0};
  *(double2*)(hess + 1168) = (double2){0.0, 0.0};
  *(double2*)(hess + 1170) = (double2){0.0, 0.0};
  *(double2*)(hess + 1172) = (double2){0.0, 0.0};
  *(double2*)(hess + 1174) = (double2){0.0, 0.0};
  *(double2*)(hess + 1176) = (double2){0.0, 0.0};
  *(double2*)(hess + 1178) = (double2){0.0, 0.0};
  *(double2*)(hess + 1180) = (double2){0.0, 0.0};
  *(double2*)(hess + 1182) = (double2){0.0, 0.0};
  *(double2*)(hess + 1184) = (double2){0.0, 0.0};
  *(double2*)(hess + 1186) = (double2){0.0, 0.0};
  *(double2*)(hess + 1188) = (double2){0.0, 0.0};
  *(double2*)(hess + 1190) = (double2){0.0, 0.0};
  *(double2*)(hess + 1192) = (double2){0.0, 0.0};
  *(double2*)(hess + 1194) = (double2){0.0, 0.0};
  *(double2*)(hess + 1196) = (double2){0.0, 0.0};
  *(double2*)(hess + 1198) = (double2){0.0, 0.0};
  *(double2*)(hess + 1200) = (double2){0.0, 0.0};
  *(double2*)(hess + 1202) = (double2){0.0, 0.0};
  *(double2*)(hess + 1204) = (double2){0.0, 0.0};
  *(double2*)(hess + 1206) = (double2){0.0, 0.0};
  *(double2*)(hess + 1208) = (double2){0.0, 0.0};
  *(double2*)(hess + 1210) = (double2){0.0, 0.0};
  *(double2*)(hess + 1212) = (double2){0.0, 0.0};
  *(double2*)(hess + 1214) = (double2){0.0, 0.0};
  *(double2*)(hess + 1216) = (double2){0.0, 0.0};
  *(double2*)(hess + 1218) = (double2){0.0, 0.0};
  *(double2*)(hess + 1220) = (double2){0.0, 0.0};
  *(double2*)(hess + 1222) = (double2){0.0, 0.0};
  *(double2*)(hess + 1224) = (double2){0.0, 0.0};
  *(double2*)(hess + 1226) = (double2){0.0, 0.0};
  *(double2*)(hess + 1228) = (double2){0.0, 0.0};
  *(double2*)(hess + 1230) = (double2){0.0, 0.0};
  *(double2*)(hess + 1232) = (double2){0.0, 0.0};
  *(double2*)(hess + 1234) = (double2){0.0, 0.0};
  *(double2*)(hess + 1236) = (double2){0.0, 0.0};
  *(double2*)(hess + 1238) = (double2){0.0, 0.0};
  *(double2*)(hess + 1240) = (double2){0.0, 0.0};
  *(double2*)(hess + 1242) = (double2){0.0, 0.0};
  *(double2*)(hess + 1244) = (double2){0.0, 0.0};
  *(double2*)(hess + 1246) = (double2){0.0, 0.0};
  *(double2*)(hess + 1248) = (double2){0.0, 0.0};
  *(double2*)(hess + 1250) = (double2){0.0, 0.0};
  *(double2*)(hess + 1252) = (double2){0.0, 0.0};
  *(double2*)(hess + 1254) = (double2){0.0, 0.0};
  *(double2*)(hess + 1256) = (double2){0.0, 0.0};
  *(double2*)(hess + 1258) = (double2){0.0, 0.0};
  *(double2*)(hess + 1260) = (double2){0.0, 0.0};
  *(double2*)(hess + 1262) = (double2){0.0, 0.0};
  *(double2*)(hess + 1264) = (double2){0.0, 0.0};
  *(double2*)(hess + 1266) = (double2){0.0, 0.0};
  *(double2*)(hess + 1268) = (double2){0.0, 0.0};
  *(double2*)(hess + 1270) = (double2){0.0, 0.0};
  *(double2*)(hess + 1272) = (double2){0.0, 0.0};
  *(double2*)(hess + 1274) = (double2){0.0, 0.0};
  *(double2*)(hess + 1276) = (double2){0.0, 0.0};
  *(double2*)(hess + 1278) = (double2){0.0, 0.0};
  *(double2*)(hess + 1280) = (double2){0.0, 0.0};
  *(double2*)(hess + 1282) = (double2){0.0, 0.0};
  *(double2*)(hess + 1284) = (double2){0.0, 0.0};
  *(double2*)(hess + 1286) = (double2){0.0, 0.0};
  *(double2*)(hess + 1288) = (double2){0.0, 0.0};
  *(double2*)(hess + 1290) = (double2){0.0, 0.0};
  *(double2*)(hess + 1292) = (double2){0.0, 0.0};
  *(double2*)(hess + 1294) = (double2){0.0, 0.0};
  *(double2*)(hess + 1296) = (double2){0.0, 0.0};
  *(double2*)(hess + 1298) = (double2){0.0, 0.0};
  *(double2*)(hess + 1300) = (double2){0.0, 0.0};
  *(double2*)(hess + 1302) = (double2){0.0, 0.0};
  *(double2*)(hess + 1304) = (double2){0.0, 0.0};
  *(double2*)(hess + 1306) = (double2){0.0, 0.0};
  *(double2*)(hess + 1308) = (double2){0.0, 0.0};
  *(double2*)(hess + 1310) = (double2){0.0, 0.0};
  *(double2*)(hess + 1312) = (double2){0.0, 0.0};
  *(double2*)(hess + 1314) = (double2){0.0, 0.0};
  *(double2*)(hess + 1316) = (double2){0.0, 0.0};
  *(double2*)(hess + 1318) = (double2){0.0, 0.0};
  *(double2*)(hess + 1320) = (double2){0.0, 0.0};
  *(double2*)(hess + 1322) = (double2){0.0, 0.0};
  *(double2*)(hess + 1324) = (double2){0.0, 0.0};
  *(double2*)(hess + 1326) = (double2){0.0, 0.0};
  *(double2*)(hess + 1328) = (double2){0.0, 0.0};
  *(double2*)(hess + 1330) = (double2){0.0, 0.0};
  *(double2*)(hess + 1332) = (double2){0.0, 0.0};
  *(double2*)(hess + 1334) = (double2){0.0, 0.0};
  *(double2*)(hess + 1336) = (double2){0.0, 0.0};
  *(double2*)(hess + 1338) = (double2){0.0, 0.0};
  *(double2*)(hess + 1340) = (double2){0.0, 0.0};
  *(double2*)(hess + 1342) = (double2){0.0, 0.0};
  *(double2*)(hess + 1344) = (double2){0.0, 0.0};
  *(double2*)(hess + 1346) = (double2){0.0, 0.0};
  *(double2*)(hess + 1348) = (double2){0.0, 0.0};
  *(double2*)(hess + 1350) = (double2){0.0, 0.0};
  *(double2*)(hess + 1352) = (double2){0.0, 0.0};
  *(double2*)(hess + 1354) = (double2){0.0, 0.0};
  *(double2*)(hess + 1356) = (double2){0.0, 0.0};
  *(double2*)(hess + 1358) = (double2){0.0, 0.0};
  *(double2*)(hess + 1360) = (double2){0.0, 0.0};
  *(double2*)(hess + 1362) = (double2){0.0, 0.0};
  *(double2*)(hess + 1364) = (double2){0.0, 0.0};
  *(double2*)(hess + 1366) = (double2){0.0, 0.0};
  *(double2*)(hess + 1368) = (double2){0.0, 0.0};
  *(double2*)(hess + 1370) = (double2){0.0, 0.0};
  *(double2*)(hess + 1372) = (double2){0.0, 0.0};
  *(double2*)(hess + 1374) = (double2){0.0, 0.0};
  *(double2*)(hess + 1376) = (double2){0.0, 0.0};
  *(double2*)(hess + 1378) = (double2){0.0, 0.0};
  *(double2*)(hess + 1380) = (double2){0.0, 0.0};
  *(double2*)(hess + 1382) = (double2){0.0, 0.0};
  *(double2*)(hess + 1384) = (double2){0.0, 0.0};
  *(double2*)(hess + 1386) = (double2){0.0, 0.0};
  *(double2*)(hess + 1388) = (double2){0.0, 0.0};
  *(double2*)(hess + 1390) = (double2){0.0, 0.0};
  *(double2*)(hess + 1392) = (double2){0.0, 0.0};
  *(double2*)(hess + 1394) = (double2){0.0, 0.0};
  *(double2*)(hess + 1396) = (double2){0.0, 0.0};
  *(double2*)(hess + 1398) = (double2){0.0, 0.0};
  *(double2*)(hess + 1400) = (double2){0.0, 0.0};
  *(double2*)(hess + 1402) = (double2){0.0, 0.0};
  *(double2*)(hess + 1404) = (double2){0.0, 0.0};
  *(double2*)(hess + 1406) = (double2){0.0, 0.0};
  *(double2*)(hess + 1408) = (double2){0.0, 0.0};
  *(double2*)(hess + 1410) = (double2){0.0, 0.0};
  *(double2*)(hess + 1412) = (double2){0.0, 0.0};
  *(double2*)(hess + 1414) = (double2){0.0, 0.0};
  *(double2*)(hess + 1416) = (double2){0.0, 0.0};
  *(double2*)(hess + 1418) = (double2){0.0, 0.0};
  *(double2*)(hess + 1420) = (double2){0.0, 0.0};
  *(double2*)(hess + 1422) = (double2){0.0, 0.0};
  *(double2*)(hess + 1424) = (double2){0.0, 0.0};
  *(double2*)(hess + 1426) = (double2){0.0, 0.0};
  *(double2*)(hess + 1428) = (double2){0.0, 0.0};
  *(double2*)(hess + 1430) = (double2){0.0, 0.0};
  *(double2*)(hess + 1432) = (double2){0.0, 0.0};
  *(double2*)(hess + 1434) = (double2){0.0, 0.0};
  *(double2*)(hess + 1436) = (double2){0.0, 0.0};
  *(double2*)(hess + 1438) = (double2){0.0, 0.0};
  *(double2*)(hess + 1440) = (double2){0.0, 0.0};
  *(double2*)(hess + 1442) = (double2){0.0, 0.0};
  *(double2*)(hess + 1444) = (double2){0.0, 0.0};
  *(double2*)(hess + 1446) = (double2){0.0, 0.0};
  *(double2*)(hess + 1448) = (double2){0.0, 0.0};
  *(double2*)(hess + 1450) = (double2){0.0, 0.0};
  *(double2*)(hess + 1452) = (double2){0.0, 0.0};
  *(double2*)(hess + 1454) = (double2){0.0, 0.0};
  *(double2*)(hess + 1456) = (double2){0.0, 0.0};
  *(double2*)(hess + 1458) = (double2){0.0, 0.0};
  *(double2*)(hess + 1460) = (double2){0.0, 0.0};
  *(double2*)(hess + 1462) = (double2){0.0, 0.0};
  *(double2*)(hess + 1464) = (double2){0.0, 0.0};
  *(double2*)(hess + 1466) = (double2){0.0, 0.0};
  *(double2*)(hess + 1468) = (double2){0.0, 0.0};
  *(double2*)(hess + 1470) = (double2){0.0, 0.0};
  *(double2*)(hess + 1472) = (double2){0.0, 0.0};
  *(double2*)(hess + 1474) = (double2){0.0, 0.0};
  *(double2*)(hess + 1476) = (double2){0.0, 0.0};
  *(double2*)(hess + 1478) = (double2){0.0, 0.0};
  *(double2*)(hess + 1480) = (double2){0.0, 0.0};
  *(double2*)(hess + 1482) = (double2){0.0, 0.0};
  *(double2*)(hess + 1484) = (double2){0.0, 0.0};
  *(double2*)(hess + 1486) = (double2){0.0, 0.0};
  *(double2*)(hess + 1488) = (double2){0.0, 0.0};
  *(double2*)(hess + 1490) = (double2){0.0, 0.0};
  *(double2*)(hess + 1492) = (double2){0.0, 0.0};
  *(double2*)(hess + 1494) = (double2){0.0, 0.0};
  *(double2*)(hess + 1496) = (double2){0.0, 0.0};
  *(double2*)(hess + 1498) = (double2){0.0, 0.0};
  *(double2*)(hess + 1500) = (double2){0.0, 0.0};
  *(double2*)(hess + 1502) = (double2){0.0, 0.0};
  *(double2*)(hess + 1504) = (double2){0.0, 0.0};
  *(double2*)(hess + 1506) = (double2){0.0, 0.0};
  *(double2*)(hess + 1508) = (double2){0.0, 0.0};
  *(double2*)(hess + 1510) = (double2){0.0, 0.0};
  *(double2*)(hess + 1512) = (double2){0.0, 0.0};
  *(double2*)(hess + 1514) = (double2){0.0, 0.0};
  *(double2*)(hess + 1516) = (double2){0.0, 0.0};
  *(double2*)(hess + 1518) = (double2){0.0, 0.0};
  *(double2*)(hess + 1520) = (double2){0.0, lam_g[0]};
  *(double2*)(hess + 1522) = (double2){lam_g[1], lam_g[2]};
  *(double2*)(hess + 1524) = (double2){lam_g[3], lam_g[4]};
  *(double2*)(hess + 1526) = (double2){lam_g[5], lam_g[6]};
  *(double2*)(hess + 1528) = (double2){lam_g[7], lam_g[8]};
  *(double2*)(hess + 1530) = (double2){lam_g[9], lam_g[10]};
  *(double2*)(hess + 1532) = (double2){lam_g[11], lam_g[12]};
  *(double2*)(hess + 1534) = (double2){lam_g[13], lam_g[14]};
  *(double2*)(hess + 1536) = (double2){lam_g[15], lam_g[16]};
  *(double2*)(hess + 1538) = (double2){lam_g[17], lam_g[18]};
  *(double2*)(hess + 1540) = (double2){lam_g[19], lam_g[20]};
  *(double2*)(hess + 1542) = (double2){lam_g[21], lam_g[22]};
  *(double2*)(hess + 1544) = (double2){lam_g[23], lam_g[24]};
  *(double2*)(hess + 1546) = (double2){lam_g[25], lam_g[26]};
  *(double2*)(hess + 1548) = (double2){lam_g[27], lam_g[28]};
  *(double2*)(hess + 1550) = (double2){lam_g[29], lam_g[30]};
  *(double2*)(hess + 1552) = (double2){lam_g[31], lam_g[32]};
  *(double2*)(hess + 1554) = (double2){lam_g[33], lam_g[34]};
  *(double2*)(hess + 1556) = (double2){lam_g[35], lam_g[36]};
  *(double2*)(hess + 1558) = (double2){lam_g[37], lam_g[38]};
}

static inline __attribute__((always_inline)) void lanes_138(long long i, long long n, double* s0) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s0[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_139(long long i, long long n, double* hess, const double* s0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 1559 ? (i + k) : 1559)];
  lanes_8_8_8_8_vec_st(&hess[(i) + 0], l, n);
}
static inline void paper_chain_M6_stages_terminal_hess_raw(const double* z, const double* lam_f, const double* lam_g, double* hess, double* SCALY_W_f64) {
  (void)z;
  (void)lam_f;
  (void)lam_g;
  double* s0 = SCALY_W_f64;
  for (long long i_t1_start = 0; i_t1_start <= 1560 - SCALY_WIDTH_8_8_8_8; i_t1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_138(i_t1_start, SCALY_WIDTH_8_8_8_8, s0);
  }
#if (1560 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_138(1560 - 1560 % SCALY_WIDTH_8_8_8_8, 1560 % SCALY_WIDTH_8_8_8_8, s0);
#endif
  for (long long c_hess_start = 0; c_hess_start <= 1560 - SCALY_WIDTH_8_8_8_8; c_hess_start += SCALY_WIDTH_8_8_8_8) {
    lanes_139(c_hess_start, SCALY_WIDTH_8_8_8_8, hess, s0);
  }
#if (1560 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_139(1560 - 1560 % SCALY_WIDTH_8_8_8_8, 1560 % SCALY_WIDTH_8_8_8_8, hess, s0);
#endif
}

static inline __attribute__((always_inline)) void lanes_140(long long i, long long n, const double* lam_g, double* s0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&lam_g[(39 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = lam_g[(39 + ((i + k) < 974 ? (i + k) : 974))];
  lanes_8_8_8_8_vec_st(&s0[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_141(long long i, long long n, const double* s0, double* s1) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 1520 ? (i + k) : 1520)];
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_142(long long i, long long n, double* s1) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s1[((1521 + i)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_143(long long i, long long n, const double* s0, double* s1) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[(1521 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[(1521 + ((i + k) < 38 ? (i + k) : 38))];
  lanes_8_8_8_8_vec_st(&s1[((1638 + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_144(long long i, long long n, double* s0, const double* s1, int64_t j_t5_0_0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[((j_t5_0_0 * 39) + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[((j_t5_0_0 * 39) + ((i + k) < 38 ? (i + k) : 38))];
  lanes_8_8_8_8_vec_st(&s0[(((j_t5_0_0 * 42) + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_145(long long i, long long n, const double* s0, const double* s6, double* stages) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s6[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s6[((i + k) < 1805 ? (i + k) : 1805)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s0[((i + k) < 1805 ? (i + k) : 1805)];
  lanes_8_8_8_8_vec_st(&stages[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_146(long long i, long long n, const double* s6, double* stages) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = (1806 + ((i + k) < 43343 ? (i + k) : 43343));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s6[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s6[v0[k]];
  lanes_8_8_8_8_vec_st(&stages[(v0[0]) + 0], l, n);
}
static inline void SCALY_KERNEL_paper_chain_M6_stages_mapped_hess(const double* z_x_N, const double* initial_state, const double* lam_f, const double* lam_g, double* stages, double* terminal, double* SCALY_W_f64, uint8_t* SCALY_W_b) {
  double* s0 = (SCALY_W_f64 + 45152);
  double* s6 = SCALY_W_f64;
  double* s1 = (SCALY_W_f64 + 46960);
  double s2[126];
  double s3[18];
  double s4[3];
  double* s5 = (SCALY_W_f64 + 48640);
  const double* t2 = z_x_N;
  const double* t6 = (z_x_N + 1050);
  const double* t7 = (lam_g + 1014);
  for (long long j_t0_0_start = 0; j_t0_0_start <= 975 - SCALY_WIDTH_8_8_8_8; j_t0_0_start += SCALY_WIDTH_8_8_8_8) {
    lanes_140(j_t0_0_start, SCALY_WIDTH_8_8_8_8, lam_g, s0);
  }
#if (975 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_140(975 - 975 % SCALY_WIDTH_8_8_8_8, 975 % SCALY_WIDTH_8_8_8_8, lam_g, s0);
#endif
  paper_chain_M6_stages_stage_hess_hoist_1_raw(lam_f, s1, s2, s3, s4, s5, (SCALY_W_f64 + 50280));
  for (long long it_t1 = 0; it_t1 < 25; ++it_t1) {
    paper_chain_M6_stages_stage_hess_hoisted_1_raw((z_x_N + (42 * it_t1)), lam_f, (s0 + (39 * it_t1)), s1, s2, s3, s4, s5, (s6 + (it_t1 * 1806)), (SCALY_W_f64 + 50280), SCALY_W_b);
  }
  paper_chain_M6_stages_initial_hess_raw(t2, initial_state, lam_g, s0);
  for (long long j_t4_0_start = 0; j_t4_0_start <= 1521 - SCALY_WIDTH_8_8_8_8; j_t4_0_start += SCALY_WIDTH_8_8_8_8) {
    lanes_141(j_t4_0_start, SCALY_WIDTH_8_8_8_8, s0, s1);
  }
#if (1521 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_141(1521 - 1521 % SCALY_WIDTH_8_8_8_8, 1521 % SCALY_WIDTH_8_8_8_8, s0, s1);
#endif
  for (long long j_t4_1_start = 0; j_t4_1_start <= 117 - SCALY_WIDTH_8_8_8_8; j_t4_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_142(j_t4_1_start, SCALY_WIDTH_8_8_8_8, s1);
  }
#if (117 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_142(117 - 117 % SCALY_WIDTH_8_8_8_8, 117 % SCALY_WIDTH_8_8_8_8, s1);
#endif
  for (long long j_t4_2_start = 0; j_t4_2_start <= 39 - SCALY_WIDTH_8_8_8_8; j_t4_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_143(j_t4_2_start, SCALY_WIDTH_8_8_8_8, s0, s1);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_143(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s0, s1);
#endif
  for (long long j_t5_0_0 = 0; j_t5_0_0 < 43; ++j_t5_0_0) {
    for (long long j_t5_0_start = 0; j_t5_0_start <= 39 - SCALY_WIDTH_8_8_8_8; j_t5_0_start += SCALY_WIDTH_8_8_8_8) {
      lanes_144(j_t5_0_start, SCALY_WIDTH_8_8_8_8, s0, s1, j_t5_0_0);
    }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_144(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s0, s1, j_t5_0_0);
#endif
  }
  for (long long j_t5_1_0 = 0; j_t5_1_0 < 43; ++j_t5_1_0) {
    for (long long j_t5_1 = 0; j_t5_1 < 3; ++j_t5_1) {
      s0[((j_t5_1_0 * 42) + (39 + j_t5_1))] = 0.0;
    }
  }
  for (long long j_stages_0_start = 0; j_stages_0_start <= 1806 - SCALY_WIDTH_8_8_8_8; j_stages_0_start += SCALY_WIDTH_8_8_8_8) {
    lanes_145(j_stages_0_start, SCALY_WIDTH_8_8_8_8, s0, s6, stages);
  }
#if (1806 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_145(1806 - 1806 % SCALY_WIDTH_8_8_8_8, 1806 % SCALY_WIDTH_8_8_8_8, s0, s6, stages);
#endif
  for (long long j_stages_1_start = 0; j_stages_1_start <= 43344 - SCALY_WIDTH_8_8_8_8; j_stages_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_146(j_stages_1_start, SCALY_WIDTH_8_8_8_8, s6, stages);
  }
#if (43344 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_146(43344 - 43344 % SCALY_WIDTH_8_8_8_8, 43344 % SCALY_WIDTH_8_8_8_8, s6, stages);
#endif
  paper_chain_M6_stages_terminal_hess_raw(t6, lam_f, t7, terminal, (SCALY_W_f64 + 50280));
}

int paper_chain_M6_stages_mapped_hess_abi(const void* const* arg, void* const* res, paper_chain_M6_stages_mapped_hess_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  if (!w) return SCALY_ERR_NULL_WORK;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!arg[2]) return SCALY_ERR_NULL_INPUT;
  if (!arg[3]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
  SCALY_KERNEL_paper_chain_M6_stages_mapped_hess((const double*)arg[0], (const double*)arg[1], (const double*)arg[2], (const double*)arg[3], (double*)res[0], (double*)res[1], (double*)w->f64, (uint8_t*)w->b);
  return SCALY_SUCCESS;
}

void paper_chain_M6_stages_mapped_hess(const paper_chain_M6_stages_mapped_hess_z_x_N_t* z_x_N, const paper_chain_M6_stages_mapped_hess_initial_state_t* initial_state, const paper_chain_M6_stages_mapped_hess_lam_f_t* lam_f, const paper_chain_M6_stages_mapped_hess_lam_g_t* lam_g, paper_chain_M6_stages_mapped_hess_stages_t* stages, paper_chain_M6_stages_mapped_hess_terminal_t* terminal, paper_chain_M6_stages_mapped_hess_workspace_t* w) {
  SCALY_KERNEL_paper_chain_M6_stages_mapped_hess((const double*)z_x_N->data, (const double*)initial_state->data, (const double*)lam_f->data, (const double*)lam_g->data, (double*)stages->data, (double*)terminal->data, (double*)w->f64, (uint8_t*)w->b);
}

#ifdef __cplusplus
}
#endif
