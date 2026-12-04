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
typedef int64_t lanes_8_8_8_8_vec_i64 __attribute__((vector_size(8 * SCALY_WIDTH_8_8_8_8)));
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
#define SCALY_WIDTH_2_4_8_8 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 4 : 2) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 4 : 2))
typedef double lanes_2_4_8_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_2_4_8_8)));
typedef lanes_2_4_8_8_vec lanes_2_4_8_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_2_4_8_8_vec_st(double* p, lanes_2_4_8_8_vec v, long long n) {
  if (n == SCALY_WIDTH_2_4_8_8) *(lanes_2_4_8_8_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
#ifdef __cplusplus
extern "C" {
#endif
static inline __attribute__((always_inline)) lanes_2_4_8_8_vec lanes_2_4_8_8_vec_sqrt(lanes_2_4_8_8_vec x) {
  lanes_2_4_8_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_2_4_8_8; ++i) result[i] = sqrt(x[i]);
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
  SCALY_ALIGNAS(64) double f64[78056];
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

static inline void rhs_raw(const double* x, const double* u, double* rhs_2) {
  double v0 = x[3];
  double v1 = x[0];
  double v2 = (v0 - v1);
  double v3 = x[4];
  double v4 = x[1];
  double v5 = (v3 - v4);
  double v6 = x[5];
  double v7 = x[2];
  double v8 = (v6 - v7);
  double v9 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v2 * v2) + (v5 * v5)) + (v8 * v8))))));
  double v10 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v1 * v1) + (v4 * v4)) + (v7 * v7))))));
  double v11 = x[6];
  double v12 = (v11 - v0);
  double v13 = x[7];
  double v14 = (v13 - v3);
  double v15 = x[8];
  double v16 = (v15 - v6);
  double v17 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v12 * v12) + (v14 * v14)) + (v16 * v16))))));
  double v18 = x[9];
  double v19 = (v18 - v11);
  double v20 = x[10];
  double v21 = (v20 - v13);
  double v22 = x[11];
  double v23 = (v22 - v15);
  double v24 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v19 * v19) + (v21 * v21)) + (v23 * v23))))));
  double v25 = x[12];
  double v26 = (v25 - v18);
  double v27 = x[13];
  double v28 = (v27 - v20);
  double v29 = x[14];
  double v30 = (v29 - v22);
  double v31 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v26 * v26) + (v28 * v28)) + (v30 * v30))))));
  double v32 = x[15];
  double v33 = (v32 - v25);
  double v34 = x[16];
  double v35 = (v34 - v27);
  double v36 = x[17];
  double v37 = (v36 - v29);
  double v38 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v33 * v33) + (v35 * v35)) + (v37 * v37))))));
  double v39 = (x[18] - v32);
  double v40 = (x[19] - v34);
  double v41 = (x[20] - v36);
  double v42 = (1.6000000000000001 * (1.0 - (0.0054999999999999997 / sqrt((((v39 * v39) + (v40 * v40)) + (v41 * v41))))));
  *(double2*)(rhs_2) = (double2){x[21], x[22]};
  *(double2*)(rhs_2 + 2) = (double2){x[23], x[24]};
  *(double2*)(rhs_2 + 4) = (double2){x[25], x[26]};
  *(double2*)(rhs_2 + 6) = (double2){x[27], x[28]};
  *(double2*)(rhs_2 + 8) = (double2){x[29], x[30]};
  *(double2*)(rhs_2 + 10) = (double2){x[31], x[32]};
  *(double2*)(rhs_2 + 12) = (double2){x[33], x[34]};
  *(double2*)(rhs_2 + 14) = (double2){x[35], x[36]};
  *(double2*)(rhs_2 + 16) = (double2){x[37], x[38]};
  *(double2*)(rhs_2 + 18) = (double2){u[0], u[1]};
  rhs_2[20] = u[2];
  double v514 = (v9 * v2);
  rhs_2[21] = ((v514 - (v10 * v1)) / 0.029999999999999999);
  double v515 = (v9 * v5);
  rhs_2[22] = (((v515 - (v10 * v4)) / 0.029999999999999999) + -9.8100000000000005);
  double v516 = (v9 * v8);
  rhs_2[23] = ((v516 - (v10 * v7)) / 0.029999999999999999);
  double v517 = (v17 * v12);
  rhs_2[24] = ((v517 - v514) / 0.029999999999999999);
  double v518 = (v17 * v14);
  rhs_2[25] = (((v518 - v515) / 0.029999999999999999) + -9.8100000000000005);
  double v519 = (v17 * v16);
  rhs_2[26] = ((v519 - v516) / 0.029999999999999999);
  double v520 = (v24 * v19);
  rhs_2[27] = ((v520 - v517) / 0.029999999999999999);
  double v521 = (v24 * v21);
  rhs_2[28] = (((v521 - v518) / 0.029999999999999999) + -9.8100000000000005);
  double v522 = (v24 * v23);
  rhs_2[29] = ((v522 - v519) / 0.029999999999999999);
  double v523 = (v31 * v26);
  rhs_2[30] = ((v523 - v520) / 0.029999999999999999);
  double v524 = (v31 * v28);
  rhs_2[31] = (((v524 - v521) / 0.029999999999999999) + -9.8100000000000005);
  double v525 = (v31 * v30);
  rhs_2[32] = ((v525 - v522) / 0.029999999999999999);
  double v526 = (v38 * v33);
  rhs_2[33] = ((v526 - v523) / 0.029999999999999999);
  double v527 = (v38 * v35);
  rhs_2[34] = (((v527 - v524) / 0.029999999999999999) + -9.8100000000000005);
  double v528 = (v38 * v37);
  *(double2*)(rhs_2 + 35) = (double2){((v528 - v525) / 0.029999999999999999), (((v42 * v39) - v526) / 0.029999999999999999)};
  *(double2*)(rhs_2 + 37) = (double2){((((v42 * v40) - v527) / 0.029999999999999999) + -9.8100000000000005), (((v42 * v41) - v528) / 0.029999999999999999)};
}

static __attribute__((noinline)) void rhs_fwd_b2b27b3602_raw(const double* x, double* fwd_rhs) {
  double v0 = x[3];
  double v1 = x[0];
  double v2 = (v0 - v1);
  double v3 = x[4];
  double v4 = x[1];
  double v5 = (v3 - v4);
  double v6 = x[5];
  double v7 = x[2];
  double v8 = (v6 - v7);
  double v9 = sqrt((((v2 * v2) + (v5 * v5)) + (v8 * v8)));
  double v10 = (0.0054999999999999997 / v9);
  double v11 = (0.5 / v9);
  double v12 = (1.6000000000000001 * ((v10 * (v11 * (2.0 * v2))) / v9));
  double v13 = (1.6000000000000001 * (1.0 - v10));
  double v529 = (v12 * v2);
  double v14 = ((-v529) - v13);
  double v15 = sqrt((((v1 * v1) + (v4 * v4)) + (v7 * v7)));
  double v16 = (0.0054999999999999997 / v15);
  double v17 = (0.5 / v15);
  double v18 = (1.6000000000000001 * ((v16 * (v17 * (2.0 * v1))) / v15));
  double v19 = (1.6000000000000001 * (1.0 - v16));
  double v20 = (v12 * v5);
  double v21 = (v12 * v8);
  double v22 = (v20 / 0.029999999999999999);
  double v23 = (v21 / 0.029999999999999999);
  double v24 = (1.6000000000000001 * ((v10 * (v11 * (2.0 * v5))) / v9));
  double v25 = (v24 * v2);
  double v26 = (1.6000000000000001 * ((v16 * (v17 * (2.0 * v4))) / v15));
  double v530 = (v24 * v5);
  double v27 = ((-v530) - v13);
  double v28 = (v24 * v8);
  double v29 = (v25 / 0.029999999999999999);
  double v30 = (v28 / 0.029999999999999999);
  double v31 = (1.6000000000000001 * ((v10 * (v11 * (2.0 * v8))) / v9));
  double v32 = (v31 * v2);
  double v33 = (1.6000000000000001 * ((v16 * (v17 * (2.0 * v7))) / v15));
  double v34 = (v31 * v5);
  double v531 = (v31 * v8);
  double v35 = ((-v531) - v13);
  double v36 = (v32 / 0.029999999999999999);
  double v37 = (v34 / 0.029999999999999999);
  double v38 = (v529 + v13);
  double v39 = x[6];
  double v40 = (v39 - v0);
  double v41 = x[7];
  double v42 = (v41 - v3);
  double v43 = x[8];
  double v44 = (v43 - v6);
  double v45 = sqrt((((v40 * v40) + (v42 * v42)) + (v44 * v44)));
  double v46 = (0.0054999999999999997 / v45);
  double v47 = (0.5 / v45);
  double v48 = (1.6000000000000001 * ((v46 * (v47 * (2.0 * v40))) / v45));
  double v49 = (1.6000000000000001 * (1.0 - v46));
  double v532 = (v48 * v40);
  double v50 = ((-v532) - v49);
  double v51 = (v48 * v42);
  double v52 = (v48 * v44);
  double v53 = (v51 / 0.029999999999999999);
  double v54 = (v52 / 0.029999999999999999);
  double v55 = (v530 + v13);
  double v56 = (1.6000000000000001 * ((v46 * (v47 * (2.0 * v42))) / v45));
  double v57 = (v56 * v40);
  double v533 = (v56 * v42);
  double v58 = ((-v533) - v49);
  double v59 = (v56 * v44);
  double v60 = (v57 / 0.029999999999999999);
  double v61 = (v59 / 0.029999999999999999);
  double v62 = (v531 + v13);
  double v63 = (1.6000000000000001 * ((v46 * (v47 * (2.0 * v44))) / v45));
  double v64 = (v63 * v40);
  double v65 = (v63 * v42);
  double v534 = (v63 * v44);
  double v66 = ((-v534) - v49);
  double v67 = (v64 / 0.029999999999999999);
  double v68 = (v65 / 0.029999999999999999);
  double v69 = (v532 + v49);
  double v70 = x[9];
  double v71 = (v70 - v39);
  double v72 = x[10];
  double v73 = (v72 - v41);
  double v74 = x[11];
  double v75 = (v74 - v43);
  double v76 = sqrt((((v71 * v71) + (v73 * v73)) + (v75 * v75)));
  double v77 = (0.0054999999999999997 / v76);
  double v78 = (0.5 / v76);
  double v79 = (1.6000000000000001 * ((v77 * (v78 * (2.0 * v71))) / v76));
  double v80 = (1.6000000000000001 * (1.0 - v77));
  double v535 = (v79 * v71);
  double v81 = ((-v535) - v80);
  double v82 = (v79 * v73);
  double v83 = (v79 * v75);
  double v84 = (v82 / 0.029999999999999999);
  double v85 = (v83 / 0.029999999999999999);
  double v86 = (v533 + v49);
  double v87 = (1.6000000000000001 * ((v77 * (v78 * (2.0 * v73))) / v76));
  double v88 = (v87 * v71);
  double v536 = (v87 * v73);
  double v89 = ((-v536) - v80);
  double v90 = (v87 * v75);
  double v91 = (v88 / 0.029999999999999999);
  double v92 = (v90 / 0.029999999999999999);
  double v93 = (v534 + v49);
  double v94 = (1.6000000000000001 * ((v77 * (v78 * (2.0 * v75))) / v76));
  double v95 = (v94 * v71);
  double v96 = (v94 * v73);
  double v537 = (v94 * v75);
  double v97 = ((-v537) - v80);
  double v98 = (v95 / 0.029999999999999999);
  double v99 = (v96 / 0.029999999999999999);
  double v100 = (v535 + v80);
  double v101 = x[12];
  double v102 = (v101 - v70);
  double v103 = x[13];
  double v104 = (v103 - v72);
  double v105 = x[14];
  double v106 = (v105 - v74);
  double v107 = sqrt((((v102 * v102) + (v104 * v104)) + (v106 * v106)));
  double v108 = (0.0054999999999999997 / v107);
  double v109 = (0.5 / v107);
  double v110 = (1.6000000000000001 * ((v108 * (v109 * (2.0 * v102))) / v107));
  double v111 = (1.6000000000000001 * (1.0 - v108));
  double v538 = (v110 * v102);
  double v112 = ((-v538) - v111);
  double v113 = (v110 * v104);
  double v114 = (v110 * v106);
  double v115 = (v113 / 0.029999999999999999);
  double v116 = (v114 / 0.029999999999999999);
  double v117 = (v536 + v80);
  double v118 = (1.6000000000000001 * ((v108 * (v109 * (2.0 * v104))) / v107));
  double v119 = (v118 * v102);
  double v539 = (v118 * v104);
  double v120 = ((-v539) - v111);
  double v121 = (v118 * v106);
  double v122 = (v119 / 0.029999999999999999);
  double v123 = (v121 / 0.029999999999999999);
  double v124 = (v537 + v80);
  double v125 = (1.6000000000000001 * ((v108 * (v109 * (2.0 * v106))) / v107));
  double v126 = (v125 * v102);
  double v127 = (v125 * v104);
  double v540 = (v125 * v106);
  double v128 = ((-v540) - v111);
  double v129 = (v126 / 0.029999999999999999);
  double v130 = (v127 / 0.029999999999999999);
  double v131 = (v538 + v111);
  double v132 = x[15];
  double v133 = (v132 - v101);
  double v134 = x[16];
  double v135 = (v134 - v103);
  double v136 = x[17];
  double v137 = (v136 - v105);
  double v138 = sqrt((((v133 * v133) + (v135 * v135)) + (v137 * v137)));
  double v139 = (0.0054999999999999997 / v138);
  double v140 = (0.5 / v138);
  double v141 = (1.6000000000000001 * ((v139 * (v140 * (2.0 * v133))) / v138));
  double v142 = (1.6000000000000001 * (1.0 - v139));
  double v541 = (v141 * v133);
  double v143 = ((-v541) - v142);
  double v144 = (v141 * v135);
  double v145 = (v141 * v137);
  double v146 = (v144 / 0.029999999999999999);
  double v147 = (v145 / 0.029999999999999999);
  double v148 = (v539 + v111);
  double v149 = (1.6000000000000001 * ((v139 * (v140 * (2.0 * v135))) / v138));
  double v150 = (v149 * v133);
  double v542 = (v149 * v135);
  double v151 = ((-v542) - v142);
  double v152 = (v149 * v137);
  double v153 = (v150 / 0.029999999999999999);
  double v154 = (v152 / 0.029999999999999999);
  double v155 = (v540 + v111);
  double v156 = (1.6000000000000001 * ((v139 * (v140 * (2.0 * v137))) / v138));
  double v157 = (v156 * v133);
  double v158 = (v156 * v135);
  double v543 = (v156 * v137);
  double v159 = ((-v543) - v142);
  double v160 = (v157 / 0.029999999999999999);
  double v161 = (v158 / 0.029999999999999999);
  double v162 = (v541 + v142);
  double v163 = (x[18] - v132);
  double v164 = (x[19] - v134);
  double v165 = (x[20] - v136);
  double v166 = sqrt((((v163 * v163) + (v164 * v164)) + (v165 * v165)));
  double v167 = (0.0054999999999999997 / v166);
  double v168 = (0.5 / v166);
  double v169 = (1.6000000000000001 * ((v167 * (v168 * (2.0 * v163))) / v166));
  double v170 = (1.6000000000000001 * (1.0 - v167));
  double v171 = (v542 + v142);
  double v172 = (1.6000000000000001 * ((v167 * (v168 * (2.0 * v164))) / v166));
  double v173 = (v543 + v142);
  double v174 = (1.6000000000000001 * ((v167 * (v168 * (2.0 * v165))) / v166));
  *(double2*)(fwd_rhs) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 2) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 4) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 6) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 8) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 10) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 12) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 14) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 16) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 18) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 20) = (double2){0.0, ((v14 - ((v18 * v1) + v19)) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 22) = (double2){(((-v20) - (v18 * v4)) / 0.029999999999999999), (((-v21) - (v18 * v7)) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 24) = (double2){(-(v14 / 0.029999999999999999)), v22};
  *(double2*)(fwd_rhs + 26) = (double2){v23, 0.0};
  *(double2*)(fwd_rhs + 28) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 30) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 32) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 34) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 36) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 38) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 40) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 42) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 44) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 46) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 48) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 50) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 52) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 54) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 56) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 58) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 60) = (double2){(((-v25) - (v26 * v1)) / 0.029999999999999999), ((v27 - ((v26 * v4) + v19)) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 62) = (double2){(((-v28) - (v26 * v7)) / 0.029999999999999999), v29};
  *(double2*)(fwd_rhs + 64) = (double2){(-(v27 / 0.029999999999999999)), v30};
  *(double2*)(fwd_rhs + 66) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 68) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 70) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 72) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 74) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 76) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 78) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 80) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 82) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 84) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 86) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 88) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 90) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 92) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 94) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 96) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 98) = (double2){0.0, (((-v32) - (v33 * v1)) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 100) = (double2){(((-v34) - (v33 * v4)) / 0.029999999999999999), ((v35 - ((v33 * v7) + v19)) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 102) = (double2){v36, v37};
  *(double2*)(fwd_rhs + 104) = (double2){(-(v35 / 0.029999999999999999)), 0.0};
  *(double2*)(fwd_rhs + 106) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 108) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 110) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 112) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 114) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 116) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 118) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 120) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 122) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 124) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 126) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 128) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 130) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 132) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 134) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 136) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 138) = (double2){(v38 / 0.029999999999999999), v22};
  *(double2*)(fwd_rhs + 140) = (double2){v23, ((v50 - v38) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 142) = (double2){(((-v51) - v20) / 0.029999999999999999), (((-v52) - v21) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 144) = (double2){(-(v50 / 0.029999999999999999)), v53};
  *(double2*)(fwd_rhs + 146) = (double2){v54, 0.0};
  *(double2*)(fwd_rhs + 148) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 150) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 152) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 154) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 156) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 158) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 160) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 162) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 164) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 166) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 168) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 170) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 172) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 174) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 176) = (double2){0.0, v29};
  *(double2*)(fwd_rhs + 178) = (double2){(v55 / 0.029999999999999999), v30};
  *(double2*)(fwd_rhs + 180) = (double2){(((-v57) - v25) / 0.029999999999999999), ((v58 - v55) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 182) = (double2){(((-v59) - v28) / 0.029999999999999999), v60};
  *(double2*)(fwd_rhs + 184) = (double2){(-(v58 / 0.029999999999999999)), v61};
  *(double2*)(fwd_rhs + 186) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 188) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 190) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 192) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 194) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 196) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 198) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 200) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 202) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 204) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 206) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 208) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 210) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 212) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 214) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 216) = (double2){v36, v37};
  *(double2*)(fwd_rhs + 218) = (double2){(v62 / 0.029999999999999999), (((-v64) - v32) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 220) = (double2){(((-v65) - v34) / 0.029999999999999999), ((v66 - v62) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 222) = (double2){v67, v68};
  *(double2*)(fwd_rhs + 224) = (double2){(-(v66 / 0.029999999999999999)), 0.0};
  *(double2*)(fwd_rhs + 226) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 228) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 230) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 232) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 234) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 236) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 238) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 240) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 242) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 244) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 246) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 248) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 250) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 252) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 254) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 256) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 258) = (double2){(v69 / 0.029999999999999999), v53};
  *(double2*)(fwd_rhs + 260) = (double2){v54, ((v81 - v69) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 262) = (double2){(((-v82) - v51) / 0.029999999999999999), (((-v83) - v52) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 264) = (double2){(-(v81 / 0.029999999999999999)), v84};
  *(double2*)(fwd_rhs + 266) = (double2){v85, 0.0};
  *(double2*)(fwd_rhs + 268) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 270) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 272) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 274) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 276) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 278) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 280) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 282) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 284) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 286) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 288) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 290) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 292) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 294) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 296) = (double2){0.0, v60};
  *(double2*)(fwd_rhs + 298) = (double2){(v86 / 0.029999999999999999), v61};
  *(double2*)(fwd_rhs + 300) = (double2){(((-v88) - v57) / 0.029999999999999999), ((v89 - v86) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 302) = (double2){(((-v90) - v59) / 0.029999999999999999), v91};
  *(double2*)(fwd_rhs + 304) = (double2){(-(v89 / 0.029999999999999999)), v92};
  *(double2*)(fwd_rhs + 306) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 308) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 310) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 312) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 314) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 316) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 318) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 320) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 322) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 324) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 326) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 328) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 330) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 332) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 334) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 336) = (double2){v67, v68};
  *(double2*)(fwd_rhs + 338) = (double2){(v93 / 0.029999999999999999), (((-v95) - v64) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 340) = (double2){(((-v96) - v65) / 0.029999999999999999), ((v97 - v93) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 342) = (double2){v98, v99};
  *(double2*)(fwd_rhs + 344) = (double2){(-(v97 / 0.029999999999999999)), 0.0};
  *(double2*)(fwd_rhs + 346) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 348) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 350) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 352) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 354) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 356) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 358) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 360) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 362) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 364) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 366) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 368) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 370) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 372) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 374) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 376) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 378) = (double2){(v100 / 0.029999999999999999), v84};
  *(double2*)(fwd_rhs + 380) = (double2){v85, ((v112 - v100) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 382) = (double2){(((-v113) - v82) / 0.029999999999999999), (((-v114) - v83) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 384) = (double2){(-(v112 / 0.029999999999999999)), v115};
  *(double2*)(fwd_rhs + 386) = (double2){v116, 0.0};
  *(double2*)(fwd_rhs + 388) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 390) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 392) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 394) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 396) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 398) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 400) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 402) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 404) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 406) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 408) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 410) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 412) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 414) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 416) = (double2){0.0, v91};
  *(double2*)(fwd_rhs + 418) = (double2){(v117 / 0.029999999999999999), v92};
  *(double2*)(fwd_rhs + 420) = (double2){(((-v119) - v88) / 0.029999999999999999), ((v120 - v117) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 422) = (double2){(((-v121) - v90) / 0.029999999999999999), v122};
  *(double2*)(fwd_rhs + 424) = (double2){(-(v120 / 0.029999999999999999)), v123};
  *(double2*)(fwd_rhs + 426) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 428) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 430) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 432) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 434) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 436) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 438) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 440) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 442) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 444) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 446) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 448) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 450) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 452) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 454) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 456) = (double2){v98, v99};
  *(double2*)(fwd_rhs + 458) = (double2){(v124 / 0.029999999999999999), (((-v126) - v95) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 460) = (double2){(((-v127) - v96) / 0.029999999999999999), ((v128 - v124) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 462) = (double2){v129, v130};
  *(double2*)(fwd_rhs + 464) = (double2){(-(v128 / 0.029999999999999999)), 0.0};
  *(double2*)(fwd_rhs + 466) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 468) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 470) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 472) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 474) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 476) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 478) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 480) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 482) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 484) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 486) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 488) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 490) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 492) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 494) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 496) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 498) = (double2){(v131 / 0.029999999999999999), v115};
  *(double2*)(fwd_rhs + 500) = (double2){v116, ((v143 - v131) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 502) = (double2){(((-v144) - v113) / 0.029999999999999999), (((-v145) - v114) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 504) = (double2){(-(v143 / 0.029999999999999999)), v146};
  *(double2*)(fwd_rhs + 506) = (double2){v147, 0.0};
  *(double2*)(fwd_rhs + 508) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 510) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 512) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 514) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 516) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 518) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 520) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 522) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 524) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 526) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 528) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 530) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 532) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 534) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 536) = (double2){0.0, v122};
  *(double2*)(fwd_rhs + 538) = (double2){(v148 / 0.029999999999999999), v123};
  *(double2*)(fwd_rhs + 540) = (double2){(((-v150) - v119) / 0.029999999999999999), ((v151 - v148) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 542) = (double2){(((-v152) - v121) / 0.029999999999999999), v153};
  *(double2*)(fwd_rhs + 544) = (double2){(-(v151 / 0.029999999999999999)), v154};
  *(double2*)(fwd_rhs + 546) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 548) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 550) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 552) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 554) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 556) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 558) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 560) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 562) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 564) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 566) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 568) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 570) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 572) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 574) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 576) = (double2){v129, v130};
  *(double2*)(fwd_rhs + 578) = (double2){(v155 / 0.029999999999999999), (((-v157) - v126) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 580) = (double2){(((-v158) - v127) / 0.029999999999999999), ((v159 - v155) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 582) = (double2){v160, v161};
  *(double2*)(fwd_rhs + 584) = (double2){(-(v159 / 0.029999999999999999)), 0.0};
  *(double2*)(fwd_rhs + 586) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 588) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 590) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 592) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 594) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 596) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 598) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 600) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 602) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 604) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 606) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 608) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 610) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 612) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 614) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 616) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 618) = (double2){(v162 / 0.029999999999999999), v146};
  fwd_rhs[620] = v147;
  double v544 = (v169 * v163);
  fwd_rhs[621] = ((((-v544) - v170) - v162) / 0.029999999999999999);
  double v545 = (v169 * v164);
  fwd_rhs[622] = (((-v545) - v144) / 0.029999999999999999);
  double v546 = (v169 * v165);
  *(double2*)(fwd_rhs + 623) = (double2){(((-v546) - v145) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 625) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 627) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 629) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 631) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 633) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 635) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 637) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 639) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 641) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 643) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 645) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 647) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 649) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 651) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 653) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 655) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 657) = (double2){v153, (v171 / 0.029999999999999999)};
  fwd_rhs[659] = v154;
  double v547 = (v172 * v163);
  fwd_rhs[660] = (((-v547) - v150) / 0.029999999999999999);
  double v548 = (v172 * v164);
  fwd_rhs[661] = ((((-v548) - v170) - v171) / 0.029999999999999999);
  double v549 = (v172 * v165);
  *(double2*)(fwd_rhs + 662) = (double2){(((-v549) - v152) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 664) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 666) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 668) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 670) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 672) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 674) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 676) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 678) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 680) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 682) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 684) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 686) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 688) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 690) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 692) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 694) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 696) = (double2){v160, v161};
  fwd_rhs[698] = (v173 / 0.029999999999999999);
  double v550 = (v174 * v163);
  fwd_rhs[699] = (((-v550) - v157) / 0.029999999999999999);
  double v551 = (v174 * v164);
  fwd_rhs[700] = (((-v551) - v158) / 0.029999999999999999);
  double v552 = (v174 * v165);
  *(double2*)(fwd_rhs + 701) = (double2){((((-v552) - v170) - v173) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 703) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 705) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 707) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 709) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 711) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 713) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 715) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 717) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 719) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 721) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 723) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 725) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 727) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 729) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 731) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 733) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 735) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 737) = (double2){0.0, ((v544 + v170) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 739) = (double2){(v545 / 0.029999999999999999), (v546 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 741) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 743) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 745) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 747) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 749) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 751) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 753) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 755) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 757) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 759) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 761) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 763) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 765) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 767) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 769) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 771) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 773) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 775) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 777) = (double2){(v547 / 0.029999999999999999), ((v548 + v170) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 779) = (double2){(v549 / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 781) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 783) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 785) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 787) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 789) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 791) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 793) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 795) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 797) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 799) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 801) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 803) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 805) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 807) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 809) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 811) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 813) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 815) = (double2){0.0, (v550 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 817) = (double2){(v551 / 0.029999999999999999), ((v552 + v170) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 819) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 821) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 823) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 825) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 827) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 829) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 831) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 833) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 835) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 837) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 839) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 841) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 843) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 845) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 847) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 849) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 851) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 853) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 855) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 857) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 859) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 861) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 863) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 865) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 867) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 869) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 871) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 873) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 875) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 877) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 879) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 881) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 883) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 885) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 887) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 889) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 891) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 893) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 895) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 897) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 899) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 901) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 903) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 905) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 907) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 909) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 911) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 913) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 915) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 917) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 919) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 921) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 923) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 925) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 927) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 929) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 931) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 933) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 935) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 937) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 939) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 941) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 943) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 945) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 947) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 949) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 951) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 953) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 955) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 957) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 959) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 961) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 963) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 965) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 967) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 969) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 971) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 973) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 975) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 977) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 979) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 981) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 983) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 985) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 987) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 989) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 991) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 993) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 995) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 997) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 999) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1001) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1003) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1005) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1007) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1009) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1011) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1013) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1015) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1017) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1019) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1021) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1023) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1025) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1027) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1029) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1031) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1033) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1035) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1037) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1039) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1041) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1043) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1045) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1047) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1049) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1051) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1053) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1055) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1057) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1059) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1061) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1063) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1065) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1067) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1069) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1071) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1073) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1075) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1077) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1079) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1081) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1083) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1085) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1087) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1089) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1091) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1093) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1095) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1097) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1099) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1101) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1103) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1105) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1107) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1109) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1111) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1113) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1115) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1117) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1119) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1121) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1123) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1125) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1127) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1129) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1131) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1133) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1135) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1137) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1139) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1141) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1143) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1145) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1147) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1149) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1151) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1153) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1155) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1157) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1159) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1161) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1163) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1165) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1167) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1169) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1171) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1173) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1175) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1177) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1179) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1181) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1183) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1185) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1187) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1189) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1191) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1193) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1195) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1197) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1199) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1201) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1203) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1205) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1207) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1209) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1211) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1213) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1215) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1217) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1219) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1221) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1223) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1225) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1227) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1229) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1231) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1233) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1235) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1237) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1239) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1241) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1243) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1245) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1247) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1249) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1251) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1253) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1255) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1257) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1259) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1261) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1263) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1265) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1267) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1269) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1271) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1273) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1275) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1277) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1279) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1281) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1283) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1285) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1287) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1289) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1291) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1293) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1295) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1297) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1299) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1301) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1303) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1305) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1307) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1309) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1311) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1313) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1315) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1317) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1319) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1321) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1323) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1325) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1327) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1329) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1331) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1333) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1335) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1337) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1339) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1341) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1343) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1345) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1347) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1349) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1351) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1353) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1355) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1357) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1359) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1361) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1363) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1365) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1367) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1369) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1371) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1373) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1375) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1377) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1379) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1381) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1383) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1385) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1387) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1389) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1391) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1393) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1395) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1397) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1399) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1401) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1403) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1405) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1407) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1409) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1411) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1413) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1415) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1417) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1419) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1421) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1423) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1425) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1427) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1429) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1431) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1433) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1435) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1437) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1439) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1441) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1443) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1445) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1447) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1449) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1451) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1453) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1455) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1457) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1459) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1461) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1463) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1465) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1467) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1469) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1471) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1473) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1475) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1477) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1479) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1481) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1483) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1485) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1487) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1489) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1491) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1493) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1495) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1497) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1499) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1501) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1503) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1505) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1507) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1509) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1511) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1513) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1515) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1517) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1519) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1521) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1523) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1525) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1527) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1529) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1531) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1533) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1535) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1537) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1539) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1541) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1543) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1545) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1547) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1549) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1551) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1553) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1555) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1557) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1559) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1561) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1563) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1565) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1567) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1569) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1571) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1573) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1575) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1577) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1579) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1581) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1583) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1585) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1587) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1589) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1591) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1593) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1595) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1597) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1599) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1601) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1603) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1605) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1607) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1609) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1611) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1613) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1615) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1617) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1619) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1621) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1623) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1625) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1627) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1629) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1631) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1633) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1635) = (double2){0.0, 0.0};
  fwd_rhs[1637] = 0.0;
}

static __attribute__((noinline)) void rhs_fwd_f247c795c0_support_raw(const double* x, const double* fwd_x, double* fwd_rhs) {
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
  double v10 = sqrt((((v3 * v3) + (v6 * v6)) + (v9 * v9)));
  double v11 = (0.0054999999999999997 / v10);
  double v12 = (0.5 / v10);
  double v13 = (1.6000000000000001 * ((v11 * (v12 * (2.0 * v3))) / v10));
  double v14 = (1.6000000000000001 * (1.0 - v11));
  double v553 = (v13 * v3);
  double v15 = ((-v553) - v14);
  double v16 = sqrt((((v2 * v2) + (v5 * v5)) + (v8 * v8)));
  double v17 = (0.0054999999999999997 / v16);
  double v18 = (0.5 / v16);
  double v19 = (1.6000000000000001 * ((v17 * (v18 * (2.0 * v2))) / v16));
  double v20 = (1.6000000000000001 * (1.0 - v17));
  double v21 = ((v19 * v2) + v20);
  double v22 = (v13 * v6);
  double v23 = (v13 * v9);
  double v24 = fwd_x[40];
  double v25 = (1.6000000000000001 * ((v11 * (v12 * (2.0 * v6))) / v10));
  double v26 = (v25 * v3);
  double v27 = (1.6000000000000001 * ((v17 * (v18 * (2.0 * v5))) / v16));
  double v554 = (v25 * v6);
  double v28 = ((-v554) - v14);
  double v29 = ((v27 * v5) + v20);
  double v30 = (v25 * v9);
  double v31 = fwd_x[80];
  double v32 = (1.6000000000000001 * ((v11 * (v12 * (2.0 * v9))) / v10));
  double v33 = (v32 * v3);
  double v34 = (1.6000000000000001 * ((v17 * (v18 * (2.0 * v8))) / v16));
  double v35 = (v32 * v6);
  double v555 = (v32 * v9);
  double v36 = ((-v555) - v14);
  double v37 = ((v34 * v8) + v20);
  double v38 = fwd_x[120];
  double v39 = (v553 + v14);
  double v40 = x[6];
  double v41 = (v40 - v1);
  double v42 = x[7];
  double v43 = (v42 - v4);
  double v44 = x[8];
  double v45 = (v44 - v7);
  double v46 = sqrt((((v41 * v41) + (v43 * v43)) + (v45 * v45)));
  double v47 = (0.0054999999999999997 / v46);
  double v48 = (0.5 / v46);
  double v49 = (1.6000000000000001 * ((v47 * (v48 * (2.0 * v41))) / v46));
  double v50 = (1.6000000000000001 * (1.0 - v47));
  double v556 = (v49 * v41);
  double v51 = ((-v556) - v50);
  double v52 = (v49 * v43);
  double v53 = (v49 * v45);
  double v54 = fwd_x[160];
  double v55 = (v554 + v14);
  double v56 = (1.6000000000000001 * ((v47 * (v48 * (2.0 * v43))) / v46));
  double v57 = (v56 * v41);
  double v557 = (v56 * v43);
  double v58 = ((-v557) - v50);
  double v59 = (v56 * v45);
  double v60 = fwd_x[200];
  double v61 = (v555 + v14);
  double v62 = (1.6000000000000001 * ((v47 * (v48 * (2.0 * v45))) / v46));
  double v63 = (v62 * v41);
  double v64 = (v62 * v43);
  double v558 = (v62 * v45);
  double v65 = ((-v558) - v50);
  double v66 = fwd_x[240];
  double v67 = (v556 + v50);
  double v68 = x[9];
  double v69 = (v68 - v40);
  double v70 = x[10];
  double v71 = (v70 - v42);
  double v72 = x[11];
  double v73 = (v72 - v44);
  double v74 = sqrt((((v69 * v69) + (v71 * v71)) + (v73 * v73)));
  double v75 = (0.0054999999999999997 / v74);
  double v76 = (0.5 / v74);
  double v77 = (1.6000000000000001 * ((v75 * (v76 * (2.0 * v69))) / v74));
  double v78 = (1.6000000000000001 * (1.0 - v75));
  double v559 = (v77 * v69);
  double v79 = ((-v559) - v78);
  double v80 = (v77 * v71);
  double v81 = (v77 * v73);
  double v82 = fwd_x[280];
  double v83 = (v557 + v50);
  double v84 = (1.6000000000000001 * ((v75 * (v76 * (2.0 * v71))) / v74));
  double v85 = (v84 * v69);
  double v560 = (v84 * v71);
  double v86 = ((-v560) - v78);
  double v87 = (v84 * v73);
  double v88 = fwd_x[320];
  double v89 = (v558 + v50);
  double v90 = (1.6000000000000001 * ((v75 * (v76 * (2.0 * v73))) / v74));
  double v91 = (v90 * v69);
  double v92 = (v90 * v71);
  double v561 = (v90 * v73);
  double v93 = ((-v561) - v78);
  double v94 = fwd_x[360];
  double v95 = (v559 + v78);
  double v96 = x[12];
  double v97 = (v96 - v68);
  double v98 = x[13];
  double v99 = (v98 - v70);
  double v100 = x[14];
  double v101 = (v100 - v72);
  double v102 = sqrt((((v97 * v97) + (v99 * v99)) + (v101 * v101)));
  double v103 = (0.0054999999999999997 / v102);
  double v104 = (0.5 / v102);
  double v105 = (1.6000000000000001 * ((v103 * (v104 * (2.0 * v97))) / v102));
  double v106 = (1.6000000000000001 * (1.0 - v103));
  double v562 = (v105 * v97);
  double v107 = ((-v562) - v106);
  double v108 = (v105 * v99);
  double v109 = (v105 * v101);
  double v110 = fwd_x[400];
  double v111 = (v560 + v78);
  double v112 = (1.6000000000000001 * ((v103 * (v104 * (2.0 * v99))) / v102));
  double v113 = (v112 * v97);
  double v563 = (v112 * v99);
  double v114 = ((-v563) - v106);
  double v115 = (v112 * v101);
  double v116 = fwd_x[440];
  double v117 = (v561 + v78);
  double v118 = (1.6000000000000001 * ((v103 * (v104 * (2.0 * v101))) / v102));
  double v119 = (v118 * v97);
  double v120 = (v118 * v99);
  double v564 = (v118 * v101);
  double v121 = ((-v564) - v106);
  double v122 = fwd_x[480];
  double v123 = (v562 + v106);
  double v124 = x[15];
  double v125 = (v124 - v96);
  double v126 = x[16];
  double v127 = (v126 - v98);
  double v128 = x[17];
  double v129 = (v128 - v100);
  double v130 = sqrt((((v125 * v125) + (v127 * v127)) + (v129 * v129)));
  double v131 = (0.0054999999999999997 / v130);
  double v132 = (0.5 / v130);
  double v133 = (1.6000000000000001 * ((v131 * (v132 * (2.0 * v125))) / v130));
  double v134 = (1.6000000000000001 * (1.0 - v131));
  double v565 = (v133 * v125);
  double v135 = ((-v565) - v134);
  double v136 = (v133 * v127);
  double v137 = (v133 * v129);
  double v138 = fwd_x[520];
  double v139 = (v563 + v106);
  double v140 = (1.6000000000000001 * ((v131 * (v132 * (2.0 * v127))) / v130));
  double v141 = (v140 * v125);
  double v566 = (v140 * v127);
  double v142 = ((-v566) - v134);
  double v143 = (v140 * v129);
  double v144 = fwd_x[560];
  double v145 = (v564 + v106);
  double v146 = (1.6000000000000001 * ((v131 * (v132 * (2.0 * v129))) / v130));
  double v147 = (v146 * v125);
  double v148 = (v146 * v127);
  double v567 = (v146 * v129);
  double v149 = ((-v567) - v134);
  double v150 = fwd_x[600];
  double v151 = (v565 + v134);
  double v152 = (x[18] - v124);
  double v153 = (x[19] - v126);
  double v154 = (x[20] - v128);
  double v155 = sqrt((((v152 * v152) + (v153 * v153)) + (v154 * v154)));
  double v156 = (0.0054999999999999997 / v155);
  double v157 = (0.5 / v155);
  double v158 = (1.6000000000000001 * ((v156 * (v157 * (2.0 * v152))) / v155));
  double v159 = (1.6000000000000001 * (1.0 - v156));
  double v568 = (v158 * v152);
  double v160 = ((-v568) - v159);
  double v161 = (v158 * v153);
  double v162 = (v158 * v154);
  double v163 = fwd_x[640];
  double v164 = (v566 + v134);
  double v165 = (1.6000000000000001 * ((v156 * (v157 * (2.0 * v153))) / v155));
  double v166 = (v165 * v152);
  double v569 = (v165 * v153);
  double v167 = ((-v569) - v159);
  double v168 = (v165 * v154);
  double v169 = fwd_x[680];
  double v170 = (v567 + v134);
  double v171 = (1.6000000000000001 * ((v156 * (v157 * (2.0 * v154))) / v155));
  double v172 = (v171 * v152);
  double v173 = (v171 * v153);
  double v570 = (v171 * v154);
  double v174 = ((-v570) - v159);
  double v175 = fwd_x[720];
  double v176 = (v568 + v159);
  double v177 = fwd_x[760];
  double v178 = (v569 + v159);
  double v179 = fwd_x[800];
  double v180 = (v570 + v159);
  double v181 = fwd_x[819];
  double v182 = fwd_x[859];
  double v183 = fwd_x[899];
  double v184 = fwd_x[939];
  double v185 = fwd_x[979];
  double v186 = fwd_x[1019];
  double v187 = fwd_x[1059];
  double v188 = fwd_x[1099];
  double v189 = fwd_x[1139];
  double v190 = fwd_x[1179];
  double v191 = fwd_x[1219];
  double v192 = fwd_x[1259];
  double v193 = fwd_x[1299];
  double v194 = fwd_x[1339];
  double v195 = fwd_x[1379];
  double v196 = fwd_x[1419];
  double v197 = fwd_x[1459];
  double v198 = fwd_x[1499];
  double v199 = fwd_x[1539];
  double v200 = fwd_x[1579];
  double v201 = fwd_x[1619];
  *(double2*)(fwd_rhs) = (double2){fwd_x[21], fwd_x[22]};
  *(double2*)(fwd_rhs + 2) = (double2){fwd_x[23], fwd_x[24]};
  *(double2*)(fwd_rhs + 4) = (double2){fwd_x[25], fwd_x[26]};
  *(double2*)(fwd_rhs + 6) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 8) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 10) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 12) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 14) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 16) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 18) = (double2){0.0, 0.0};
  fwd_rhs[20] = 0.0;
  double v571 = (v0 * v15);
  fwd_rhs[21] = ((v571 - (v0 * v21)) / 0.029999999999999999);
  double v572 = (v19 * v5);
  double v573 = (v0 * v22);
  fwd_rhs[22] = (((-v573) - (v0 * v572)) / 0.029999999999999999);
  double v574 = (v19 * v8);
  double v575 = (v0 * v23);
  *(double2*)(fwd_rhs + 23) = (double2){(((-v575) - (v0 * v574)) / 0.029999999999999999), (-(v571 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 25) = (double2){(v573 / 0.029999999999999999), (v575 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 27) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 29) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 31) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 33) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 35) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 37) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 39) = (double2){fwd_x[60], fwd_x[61]};
  *(double2*)(fwd_rhs + 41) = (double2){fwd_x[62], fwd_x[63]};
  *(double2*)(fwd_rhs + 43) = (double2){fwd_x[64], fwd_x[65]};
  *(double2*)(fwd_rhs + 45) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 47) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 49) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 51) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 53) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 55) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 57) = (double2){0.0, 0.0};
  fwd_rhs[59] = 0.0;
  double v576 = (v27 * v2);
  double v577 = (v24 * v26);
  fwd_rhs[60] = (((-v577) - (v24 * v576)) / 0.029999999999999999);
  double v578 = (v24 * v28);
  fwd_rhs[61] = ((v578 - (v24 * v29)) / 0.029999999999999999);
  double v579 = (v27 * v8);
  double v580 = (v24 * v30);
  *(double2*)(fwd_rhs + 62) = (double2){(((-v580) - (v24 * v579)) / 0.029999999999999999), (v577 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 64) = (double2){(-(v578 / 0.029999999999999999)), (v580 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 66) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 68) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 70) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 72) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 74) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 76) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 78) = (double2){fwd_x[99], fwd_x[100]};
  *(double2*)(fwd_rhs + 80) = (double2){fwd_x[101], fwd_x[102]};
  *(double2*)(fwd_rhs + 82) = (double2){fwd_x[103], fwd_x[104]};
  *(double2*)(fwd_rhs + 84) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 86) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 88) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 90) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 92) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 94) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 96) = (double2){0.0, 0.0};
  fwd_rhs[98] = 0.0;
  double v581 = (v34 * v2);
  double v582 = (v31 * v33);
  fwd_rhs[99] = (((-v582) - (v31 * v581)) / 0.029999999999999999);
  double v583 = (v34 * v5);
  double v584 = (v31 * v35);
  fwd_rhs[100] = (((-v584) - (v31 * v583)) / 0.029999999999999999);
  double v585 = (v31 * v36);
  *(double2*)(fwd_rhs + 101) = (double2){((v585 - (v31 * v37)) / 0.029999999999999999), (v582 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 103) = (double2){(v584 / 0.029999999999999999), (-(v585 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 105) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 107) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 109) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 111) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 113) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 115) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 117) = (double2){fwd_x[138], fwd_x[139]};
  *(double2*)(fwd_rhs + 119) = (double2){fwd_x[140], fwd_x[141]};
  *(double2*)(fwd_rhs + 121) = (double2){fwd_x[142], fwd_x[143]};
  *(double2*)(fwd_rhs + 123) = (double2){fwd_x[144], fwd_x[145]};
  *(double2*)(fwd_rhs + 125) = (double2){fwd_x[146], 0.0};
  *(double2*)(fwd_rhs + 127) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 129) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 131) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 133) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 135) = (double2){0.0, 0.0};
  fwd_rhs[137] = 0.0;
  double v586 = (v38 * v39);
  fwd_rhs[138] = (v586 / 0.029999999999999999);
  double v587 = (v38 * v22);
  fwd_rhs[139] = (v587 / 0.029999999999999999);
  double v588 = (v38 * v23);
  fwd_rhs[140] = (v588 / 0.029999999999999999);
  double v589 = (v38 * v51);
  fwd_rhs[141] = ((v589 - v586) / 0.029999999999999999);
  double v590 = (v38 * v52);
  fwd_rhs[142] = (((-v590) - v587) / 0.029999999999999999);
  double v591 = (v38 * v53);
  *(double2*)(fwd_rhs + 143) = (double2){(((-v591) - v588) / 0.029999999999999999), (-(v589 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 145) = (double2){(v590 / 0.029999999999999999), (v591 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 147) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 149) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 151) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 153) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 155) = (double2){0.0, fwd_x[177]};
  *(double2*)(fwd_rhs + 157) = (double2){fwd_x[178], fwd_x[179]};
  *(double2*)(fwd_rhs + 159) = (double2){fwd_x[180], fwd_x[181]};
  *(double2*)(fwd_rhs + 161) = (double2){fwd_x[182], fwd_x[183]};
  *(double2*)(fwd_rhs + 163) = (double2){fwd_x[184], fwd_x[185]};
  *(double2*)(fwd_rhs + 165) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 167) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 169) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 171) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 173) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 175) = (double2){0.0, 0.0};
  double v592 = (v54 * v26);
  fwd_rhs[177] = (v592 / 0.029999999999999999);
  double v593 = (v54 * v55);
  fwd_rhs[178] = (v593 / 0.029999999999999999);
  double v594 = (v54 * v30);
  fwd_rhs[179] = (v594 / 0.029999999999999999);
  double v595 = (v54 * v57);
  fwd_rhs[180] = (((-v595) - v592) / 0.029999999999999999);
  double v596 = (v54 * v58);
  fwd_rhs[181] = ((v596 - v593) / 0.029999999999999999);
  double v597 = (v54 * v59);
  *(double2*)(fwd_rhs + 182) = (double2){(((-v597) - v594) / 0.029999999999999999), (v595 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 184) = (double2){(-(v596 / 0.029999999999999999)), (v597 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 186) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 188) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 190) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 192) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 194) = (double2){0.0, fwd_x[216]};
  *(double2*)(fwd_rhs + 196) = (double2){fwd_x[217], fwd_x[218]};
  *(double2*)(fwd_rhs + 198) = (double2){fwd_x[219], fwd_x[220]};
  *(double2*)(fwd_rhs + 200) = (double2){fwd_x[221], fwd_x[222]};
  *(double2*)(fwd_rhs + 202) = (double2){fwd_x[223], fwd_x[224]};
  *(double2*)(fwd_rhs + 204) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 206) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 208) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 210) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 212) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 214) = (double2){0.0, 0.0};
  double v598 = (v60 * v33);
  fwd_rhs[216] = (v598 / 0.029999999999999999);
  double v599 = (v60 * v35);
  fwd_rhs[217] = (v599 / 0.029999999999999999);
  double v600 = (v60 * v61);
  fwd_rhs[218] = (v600 / 0.029999999999999999);
  double v601 = (v60 * v63);
  fwd_rhs[219] = (((-v601) - v598) / 0.029999999999999999);
  double v602 = (v60 * v64);
  fwd_rhs[220] = (((-v602) - v599) / 0.029999999999999999);
  double v603 = (v60 * v65);
  *(double2*)(fwd_rhs + 221) = (double2){((v603 - v600) / 0.029999999999999999), (v601 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 223) = (double2){(v602 / 0.029999999999999999), (-(v603 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 225) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 227) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 229) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 231) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 233) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 235) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 237) = (double2){fwd_x[258], fwd_x[259]};
  *(double2*)(fwd_rhs + 239) = (double2){fwd_x[260], fwd_x[261]};
  *(double2*)(fwd_rhs + 241) = (double2){fwd_x[262], fwd_x[263]};
  *(double2*)(fwd_rhs + 243) = (double2){fwd_x[264], fwd_x[265]};
  *(double2*)(fwd_rhs + 245) = (double2){fwd_x[266], 0.0};
  *(double2*)(fwd_rhs + 247) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 249) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 251) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 253) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 255) = (double2){0.0, 0.0};
  fwd_rhs[257] = 0.0;
  double v604 = (v66 * v67);
  fwd_rhs[258] = (v604 / 0.029999999999999999);
  double v605 = (v66 * v52);
  fwd_rhs[259] = (v605 / 0.029999999999999999);
  double v606 = (v66 * v53);
  fwd_rhs[260] = (v606 / 0.029999999999999999);
  double v607 = (v66 * v79);
  fwd_rhs[261] = ((v607 - v604) / 0.029999999999999999);
  double v608 = (v66 * v80);
  fwd_rhs[262] = (((-v608) - v605) / 0.029999999999999999);
  double v609 = (v66 * v81);
  *(double2*)(fwd_rhs + 263) = (double2){(((-v609) - v606) / 0.029999999999999999), (-(v607 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 265) = (double2){(v608 / 0.029999999999999999), (v609 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 267) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 269) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 271) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 273) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 275) = (double2){0.0, fwd_x[297]};
  *(double2*)(fwd_rhs + 277) = (double2){fwd_x[298], fwd_x[299]};
  *(double2*)(fwd_rhs + 279) = (double2){fwd_x[300], fwd_x[301]};
  *(double2*)(fwd_rhs + 281) = (double2){fwd_x[302], fwd_x[303]};
  *(double2*)(fwd_rhs + 283) = (double2){fwd_x[304], fwd_x[305]};
  *(double2*)(fwd_rhs + 285) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 287) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 289) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 291) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 293) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 295) = (double2){0.0, 0.0};
  double v610 = (v82 * v57);
  fwd_rhs[297] = (v610 / 0.029999999999999999);
  double v611 = (v82 * v83);
  fwd_rhs[298] = (v611 / 0.029999999999999999);
  double v612 = (v82 * v59);
  fwd_rhs[299] = (v612 / 0.029999999999999999);
  double v613 = (v82 * v85);
  fwd_rhs[300] = (((-v613) - v610) / 0.029999999999999999);
  double v614 = (v82 * v86);
  fwd_rhs[301] = ((v614 - v611) / 0.029999999999999999);
  double v615 = (v82 * v87);
  *(double2*)(fwd_rhs + 302) = (double2){(((-v615) - v612) / 0.029999999999999999), (v613 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 304) = (double2){(-(v614 / 0.029999999999999999)), (v615 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 306) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 308) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 310) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 312) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 314) = (double2){0.0, fwd_x[336]};
  *(double2*)(fwd_rhs + 316) = (double2){fwd_x[337], fwd_x[338]};
  *(double2*)(fwd_rhs + 318) = (double2){fwd_x[339], fwd_x[340]};
  *(double2*)(fwd_rhs + 320) = (double2){fwd_x[341], fwd_x[342]};
  *(double2*)(fwd_rhs + 322) = (double2){fwd_x[343], fwd_x[344]};
  *(double2*)(fwd_rhs + 324) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 326) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 328) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 330) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 332) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 334) = (double2){0.0, 0.0};
  double v616 = (v88 * v63);
  fwd_rhs[336] = (v616 / 0.029999999999999999);
  double v617 = (v88 * v64);
  fwd_rhs[337] = (v617 / 0.029999999999999999);
  double v618 = (v88 * v89);
  fwd_rhs[338] = (v618 / 0.029999999999999999);
  double v619 = (v88 * v91);
  fwd_rhs[339] = (((-v619) - v616) / 0.029999999999999999);
  double v620 = (v88 * v92);
  fwd_rhs[340] = (((-v620) - v617) / 0.029999999999999999);
  double v621 = (v88 * v93);
  *(double2*)(fwd_rhs + 341) = (double2){((v621 - v618) / 0.029999999999999999), (v619 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 343) = (double2){(v620 / 0.029999999999999999), (-(v621 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 345) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 347) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 349) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 351) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 353) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 355) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 357) = (double2){fwd_x[378], fwd_x[379]};
  *(double2*)(fwd_rhs + 359) = (double2){fwd_x[380], fwd_x[381]};
  *(double2*)(fwd_rhs + 361) = (double2){fwd_x[382], fwd_x[383]};
  *(double2*)(fwd_rhs + 363) = (double2){fwd_x[384], fwd_x[385]};
  *(double2*)(fwd_rhs + 365) = (double2){fwd_x[386], 0.0};
  *(double2*)(fwd_rhs + 367) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 369) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 371) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 373) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 375) = (double2){0.0, 0.0};
  fwd_rhs[377] = 0.0;
  double v622 = (v94 * v95);
  fwd_rhs[378] = (v622 / 0.029999999999999999);
  double v623 = (v94 * v80);
  fwd_rhs[379] = (v623 / 0.029999999999999999);
  double v624 = (v94 * v81);
  fwd_rhs[380] = (v624 / 0.029999999999999999);
  double v625 = (v94 * v107);
  fwd_rhs[381] = ((v625 - v622) / 0.029999999999999999);
  double v626 = (v94 * v108);
  fwd_rhs[382] = (((-v626) - v623) / 0.029999999999999999);
  double v627 = (v94 * v109);
  *(double2*)(fwd_rhs + 383) = (double2){(((-v627) - v624) / 0.029999999999999999), (-(v625 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 385) = (double2){(v626 / 0.029999999999999999), (v627 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 387) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 389) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 391) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 393) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 395) = (double2){0.0, fwd_x[417]};
  *(double2*)(fwd_rhs + 397) = (double2){fwd_x[418], fwd_x[419]};
  *(double2*)(fwd_rhs + 399) = (double2){fwd_x[420], fwd_x[421]};
  *(double2*)(fwd_rhs + 401) = (double2){fwd_x[422], fwd_x[423]};
  *(double2*)(fwd_rhs + 403) = (double2){fwd_x[424], fwd_x[425]};
  *(double2*)(fwd_rhs + 405) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 407) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 409) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 411) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 413) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 415) = (double2){0.0, 0.0};
  double v628 = (v110 * v85);
  fwd_rhs[417] = (v628 / 0.029999999999999999);
  double v629 = (v110 * v111);
  fwd_rhs[418] = (v629 / 0.029999999999999999);
  double v630 = (v110 * v87);
  fwd_rhs[419] = (v630 / 0.029999999999999999);
  double v631 = (v110 * v113);
  fwd_rhs[420] = (((-v631) - v628) / 0.029999999999999999);
  double v632 = (v110 * v114);
  fwd_rhs[421] = ((v632 - v629) / 0.029999999999999999);
  double v633 = (v110 * v115);
  *(double2*)(fwd_rhs + 422) = (double2){(((-v633) - v630) / 0.029999999999999999), (v631 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 424) = (double2){(-(v632 / 0.029999999999999999)), (v633 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 426) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 428) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 430) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 432) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 434) = (double2){0.0, fwd_x[456]};
  *(double2*)(fwd_rhs + 436) = (double2){fwd_x[457], fwd_x[458]};
  *(double2*)(fwd_rhs + 438) = (double2){fwd_x[459], fwd_x[460]};
  *(double2*)(fwd_rhs + 440) = (double2){fwd_x[461], fwd_x[462]};
  *(double2*)(fwd_rhs + 442) = (double2){fwd_x[463], fwd_x[464]};
  *(double2*)(fwd_rhs + 444) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 446) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 448) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 450) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 452) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 454) = (double2){0.0, 0.0};
  double v634 = (v116 * v91);
  fwd_rhs[456] = (v634 / 0.029999999999999999);
  double v635 = (v116 * v92);
  fwd_rhs[457] = (v635 / 0.029999999999999999);
  double v636 = (v116 * v117);
  fwd_rhs[458] = (v636 / 0.029999999999999999);
  double v637 = (v116 * v119);
  fwd_rhs[459] = (((-v637) - v634) / 0.029999999999999999);
  double v638 = (v116 * v120);
  fwd_rhs[460] = (((-v638) - v635) / 0.029999999999999999);
  double v639 = (v116 * v121);
  *(double2*)(fwd_rhs + 461) = (double2){((v639 - v636) / 0.029999999999999999), (v637 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 463) = (double2){(v638 / 0.029999999999999999), (-(v639 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 465) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 467) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 469) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 471) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 473) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 475) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 477) = (double2){fwd_x[498], fwd_x[499]};
  *(double2*)(fwd_rhs + 479) = (double2){fwd_x[500], fwd_x[501]};
  *(double2*)(fwd_rhs + 481) = (double2){fwd_x[502], fwd_x[503]};
  *(double2*)(fwd_rhs + 483) = (double2){fwd_x[504], fwd_x[505]};
  *(double2*)(fwd_rhs + 485) = (double2){fwd_x[506], 0.0};
  *(double2*)(fwd_rhs + 487) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 489) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 491) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 493) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 495) = (double2){0.0, 0.0};
  fwd_rhs[497] = 0.0;
  double v640 = (v122 * v123);
  fwd_rhs[498] = (v640 / 0.029999999999999999);
  double v641 = (v122 * v108);
  fwd_rhs[499] = (v641 / 0.029999999999999999);
  double v642 = (v122 * v109);
  fwd_rhs[500] = (v642 / 0.029999999999999999);
  double v643 = (v122 * v135);
  fwd_rhs[501] = ((v643 - v640) / 0.029999999999999999);
  double v644 = (v122 * v136);
  fwd_rhs[502] = (((-v644) - v641) / 0.029999999999999999);
  double v645 = (v122 * v137);
  *(double2*)(fwd_rhs + 503) = (double2){(((-v645) - v642) / 0.029999999999999999), (-(v643 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 505) = (double2){(v644 / 0.029999999999999999), (v645 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 507) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 509) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 511) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 513) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 515) = (double2){0.0, fwd_x[537]};
  *(double2*)(fwd_rhs + 517) = (double2){fwd_x[538], fwd_x[539]};
  *(double2*)(fwd_rhs + 519) = (double2){fwd_x[540], fwd_x[541]};
  *(double2*)(fwd_rhs + 521) = (double2){fwd_x[542], fwd_x[543]};
  *(double2*)(fwd_rhs + 523) = (double2){fwd_x[544], fwd_x[545]};
  *(double2*)(fwd_rhs + 525) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 527) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 529) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 531) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 533) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 535) = (double2){0.0, 0.0};
  double v646 = (v138 * v113);
  fwd_rhs[537] = (v646 / 0.029999999999999999);
  double v647 = (v138 * v139);
  fwd_rhs[538] = (v647 / 0.029999999999999999);
  double v648 = (v138 * v115);
  fwd_rhs[539] = (v648 / 0.029999999999999999);
  double v649 = (v138 * v141);
  fwd_rhs[540] = (((-v649) - v646) / 0.029999999999999999);
  double v650 = (v138 * v142);
  fwd_rhs[541] = ((v650 - v647) / 0.029999999999999999);
  double v651 = (v138 * v143);
  *(double2*)(fwd_rhs + 542) = (double2){(((-v651) - v648) / 0.029999999999999999), (v649 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 544) = (double2){(-(v650 / 0.029999999999999999)), (v651 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 546) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 548) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 550) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 552) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 554) = (double2){0.0, fwd_x[576]};
  *(double2*)(fwd_rhs + 556) = (double2){fwd_x[577], fwd_x[578]};
  *(double2*)(fwd_rhs + 558) = (double2){fwd_x[579], fwd_x[580]};
  *(double2*)(fwd_rhs + 560) = (double2){fwd_x[581], fwd_x[582]};
  *(double2*)(fwd_rhs + 562) = (double2){fwd_x[583], fwd_x[584]};
  *(double2*)(fwd_rhs + 564) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 566) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 568) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 570) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 572) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 574) = (double2){0.0, 0.0};
  double v652 = (v144 * v119);
  fwd_rhs[576] = (v652 / 0.029999999999999999);
  double v653 = (v144 * v120);
  fwd_rhs[577] = (v653 / 0.029999999999999999);
  double v654 = (v144 * v145);
  fwd_rhs[578] = (v654 / 0.029999999999999999);
  double v655 = (v144 * v147);
  fwd_rhs[579] = (((-v655) - v652) / 0.029999999999999999);
  double v656 = (v144 * v148);
  fwd_rhs[580] = (((-v656) - v653) / 0.029999999999999999);
  double v657 = (v144 * v149);
  *(double2*)(fwd_rhs + 581) = (double2){((v657 - v654) / 0.029999999999999999), (v655 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 583) = (double2){(v656 / 0.029999999999999999), (-(v657 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 585) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 587) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 589) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 591) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 593) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 595) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 597) = (double2){fwd_x[618], fwd_x[619]};
  *(double2*)(fwd_rhs + 599) = (double2){fwd_x[620], fwd_x[621]};
  *(double2*)(fwd_rhs + 601) = (double2){fwd_x[622], fwd_x[623]};
  *(double2*)(fwd_rhs + 603) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 605) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 607) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 609) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 611) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 613) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 615) = (double2){0.0, 0.0};
  fwd_rhs[617] = 0.0;
  double v658 = (v150 * v151);
  fwd_rhs[618] = (v658 / 0.029999999999999999);
  double v659 = (v150 * v136);
  fwd_rhs[619] = (v659 / 0.029999999999999999);
  double v660 = (v150 * v137);
  *(double2*)(fwd_rhs + 620) = (double2){(v660 / 0.029999999999999999), (((v150 * v160) - v658) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 622) = (double2){(((-(v150 * v161)) - v659) / 0.029999999999999999), (((-(v150 * v162)) - v660) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 624) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 626) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 628) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 630) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 632) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 634) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 636) = (double2){fwd_x[657], fwd_x[658]};
  *(double2*)(fwd_rhs + 638) = (double2){fwd_x[659], fwd_x[660]};
  *(double2*)(fwd_rhs + 640) = (double2){fwd_x[661], fwd_x[662]};
  *(double2*)(fwd_rhs + 642) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 644) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 646) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 648) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 650) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 652) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 654) = (double2){0.0, 0.0};
  fwd_rhs[656] = 0.0;
  double v661 = (v163 * v141);
  fwd_rhs[657] = (v661 / 0.029999999999999999);
  double v662 = (v163 * v164);
  fwd_rhs[658] = (v662 / 0.029999999999999999);
  double v663 = (v163 * v143);
  *(double2*)(fwd_rhs + 659) = (double2){(v663 / 0.029999999999999999), (((-(v163 * v166)) - v661) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 661) = (double2){(((v163 * v167) - v662) / 0.029999999999999999), (((-(v163 * v168)) - v663) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 663) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 665) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 667) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 669) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 671) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 673) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 675) = (double2){fwd_x[696], fwd_x[697]};
  *(double2*)(fwd_rhs + 677) = (double2){fwd_x[698], fwd_x[699]};
  *(double2*)(fwd_rhs + 679) = (double2){fwd_x[700], fwd_x[701]};
  *(double2*)(fwd_rhs + 681) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 683) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 685) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 687) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 689) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 691) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 693) = (double2){0.0, 0.0};
  fwd_rhs[695] = 0.0;
  double v664 = (v169 * v147);
  fwd_rhs[696] = (v664 / 0.029999999999999999);
  double v665 = (v169 * v148);
  fwd_rhs[697] = (v665 / 0.029999999999999999);
  double v666 = (v169 * v170);
  *(double2*)(fwd_rhs + 698) = (double2){(v666 / 0.029999999999999999), (((-(v169 * v172)) - v664) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 700) = (double2){(((-(v169 * v173)) - v665) / 0.029999999999999999), (((v169 * v174) - v666) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 702) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 704) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 706) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 708) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 710) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 712) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 714) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 716) = (double2){0.0, fwd_x[738]};
  *(double2*)(fwd_rhs + 718) = (double2){fwd_x[739], fwd_x[740]};
  *(double2*)(fwd_rhs + 720) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 722) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 724) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 726) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 728) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 730) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 732) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 734) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 736) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 738) = (double2){((v175 * v176) / 0.029999999999999999), ((v175 * v161) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 740) = (double2){((v175 * v162) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 742) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 744) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 746) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 748) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 750) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 752) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 754) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 756) = (double2){fwd_x[777], fwd_x[778]};
  *(double2*)(fwd_rhs + 758) = (double2){fwd_x[779], 0.0};
  *(double2*)(fwd_rhs + 760) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 762) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 764) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 766) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 768) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 770) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 772) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 774) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 776) = (double2){0.0, ((v177 * v166) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 778) = (double2){((v177 * v178) / 0.029999999999999999), ((v177 * v168) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 780) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 782) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 784) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 786) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 788) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 790) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 792) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 794) = (double2){0.0, fwd_x[816]};
  *(double2*)(fwd_rhs + 796) = (double2){fwd_x[817], fwd_x[818]};
  *(double2*)(fwd_rhs + 798) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 800) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 802) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 804) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 806) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 808) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 810) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 812) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 814) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 816) = (double2){((v179 * v172) / 0.029999999999999999), ((v179 * v173) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 818) = (double2){((v179 * v180) / 0.029999999999999999), fwd_x[840]};
  *(double2*)(fwd_rhs + 820) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 822) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 824) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 826) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 828) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 830) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 832) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 834) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 836) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 838) = (double2){0.0, 0.0};
  double v667 = (v181 * v15);
  fwd_rhs[840] = ((v667 - (v181 * v21)) / 0.029999999999999999);
  double v668 = (v181 * v22);
  fwd_rhs[841] = (((-v668) - (v181 * v572)) / 0.029999999999999999);
  double v669 = (v181 * v23);
  *(double2*)(fwd_rhs + 842) = (double2){(((-v669) - (v181 * v574)) / 0.029999999999999999), (-(v667 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 844) = (double2){(v668 / 0.029999999999999999), (v669 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 846) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 848) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 850) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 852) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 854) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 856) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 858) = (double2){0.0, fwd_x[880]};
  *(double2*)(fwd_rhs + 860) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 862) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 864) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 866) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 868) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 870) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 872) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 874) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 876) = (double2){0.0, 0.0};
  fwd_rhs[878] = 0.0;
  double v670 = (v182 * v26);
  fwd_rhs[879] = (((-v670) - (v182 * v576)) / 0.029999999999999999);
  double v671 = (v182 * v28);
  fwd_rhs[880] = ((v671 - (v182 * v29)) / 0.029999999999999999);
  double v672 = (v182 * v30);
  *(double2*)(fwd_rhs + 881) = (double2){(((-v672) - (v182 * v579)) / 0.029999999999999999), (v670 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 883) = (double2){(-(v671 / 0.029999999999999999)), (v672 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 885) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 887) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 889) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 891) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 893) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 895) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 897) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 899) = (double2){fwd_x[920], 0.0};
  *(double2*)(fwd_rhs + 901) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 903) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 905) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 907) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 909) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 911) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 913) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 915) = (double2){0.0, 0.0};
  fwd_rhs[917] = 0.0;
  double v673 = (v183 * v33);
  fwd_rhs[918] = (((-v673) - (v183 * v581)) / 0.029999999999999999);
  double v674 = (v183 * v35);
  fwd_rhs[919] = (((-v674) - (v183 * v583)) / 0.029999999999999999);
  double v675 = (v183 * v36);
  *(double2*)(fwd_rhs + 920) = (double2){((v675 - (v183 * v37)) / 0.029999999999999999), (v673 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 922) = (double2){(v674 / 0.029999999999999999), (-(v675 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 924) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 926) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 928) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 930) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 932) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 934) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 936) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 938) = (double2){0.0, fwd_x[960]};
  *(double2*)(fwd_rhs + 940) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 942) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 944) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 946) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 948) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 950) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 952) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 954) = (double2){0.0, 0.0};
  fwd_rhs[956] = 0.0;
  double v676 = (v184 * v39);
  fwd_rhs[957] = (v676 / 0.029999999999999999);
  double v677 = (v184 * v22);
  fwd_rhs[958] = (v677 / 0.029999999999999999);
  double v678 = (v184 * v23);
  fwd_rhs[959] = (v678 / 0.029999999999999999);
  double v679 = (v184 * v51);
  fwd_rhs[960] = ((v679 - v676) / 0.029999999999999999);
  double v680 = (v184 * v52);
  fwd_rhs[961] = (((-v680) - v677) / 0.029999999999999999);
  double v681 = (v184 * v53);
  *(double2*)(fwd_rhs + 962) = (double2){(((-v681) - v678) / 0.029999999999999999), (-(v679 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 964) = (double2){(v680 / 0.029999999999999999), (v681 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 966) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 968) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 970) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 972) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 974) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 976) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 978) = (double2){0.0, fwd_x[1000]};
  *(double2*)(fwd_rhs + 980) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 982) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 984) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 986) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 988) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 990) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 992) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 994) = (double2){0.0, 0.0};
  double v682 = (v185 * v26);
  fwd_rhs[996] = (v682 / 0.029999999999999999);
  double v683 = (v185 * v55);
  fwd_rhs[997] = (v683 / 0.029999999999999999);
  double v684 = (v185 * v30);
  fwd_rhs[998] = (v684 / 0.029999999999999999);
  double v685 = (v185 * v57);
  fwd_rhs[999] = (((-v685) - v682) / 0.029999999999999999);
  double v686 = (v185 * v58);
  fwd_rhs[1000] = ((v686 - v683) / 0.029999999999999999);
  double v687 = (v185 * v59);
  *(double2*)(fwd_rhs + 1001) = (double2){(((-v687) - v684) / 0.029999999999999999), (v685 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1003) = (double2){(-(v686 / 0.029999999999999999)), (v687 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1005) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1007) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1009) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1011) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1013) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1015) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1017) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1019) = (double2){fwd_x[1040], 0.0};
  *(double2*)(fwd_rhs + 1021) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1023) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1025) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1027) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1029) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1031) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1033) = (double2){0.0, 0.0};
  double v688 = (v186 * v33);
  fwd_rhs[1035] = (v688 / 0.029999999999999999);
  double v689 = (v186 * v35);
  fwd_rhs[1036] = (v689 / 0.029999999999999999);
  double v690 = (v186 * v61);
  fwd_rhs[1037] = (v690 / 0.029999999999999999);
  double v691 = (v186 * v63);
  fwd_rhs[1038] = (((-v691) - v688) / 0.029999999999999999);
  double v692 = (v186 * v64);
  fwd_rhs[1039] = (((-v692) - v689) / 0.029999999999999999);
  double v693 = (v186 * v65);
  *(double2*)(fwd_rhs + 1040) = (double2){((v693 - v690) / 0.029999999999999999), (v691 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1042) = (double2){(v692 / 0.029999999999999999), (-(v693 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1044) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1046) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1048) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1050) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1052) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1054) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1056) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1058) = (double2){0.0, fwd_x[1080]};
  *(double2*)(fwd_rhs + 1060) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1062) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1064) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1066) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1068) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1070) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1072) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1074) = (double2){0.0, 0.0};
  fwd_rhs[1076] = 0.0;
  double v694 = (v187 * v67);
  fwd_rhs[1077] = (v694 / 0.029999999999999999);
  double v695 = (v187 * v52);
  fwd_rhs[1078] = (v695 / 0.029999999999999999);
  double v696 = (v187 * v53);
  fwd_rhs[1079] = (v696 / 0.029999999999999999);
  double v697 = (v187 * v79);
  fwd_rhs[1080] = ((v697 - v694) / 0.029999999999999999);
  double v698 = (v187 * v80);
  fwd_rhs[1081] = (((-v698) - v695) / 0.029999999999999999);
  double v699 = (v187 * v81);
  *(double2*)(fwd_rhs + 1082) = (double2){(((-v699) - v696) / 0.029999999999999999), (-(v697 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1084) = (double2){(v698 / 0.029999999999999999), (v699 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1086) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1088) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1090) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1092) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1094) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1096) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1098) = (double2){0.0, fwd_x[1120]};
  *(double2*)(fwd_rhs + 1100) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1102) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1104) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1106) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1108) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1110) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1112) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1114) = (double2){0.0, 0.0};
  double v700 = (v188 * v57);
  fwd_rhs[1116] = (v700 / 0.029999999999999999);
  double v701 = (v188 * v83);
  fwd_rhs[1117] = (v701 / 0.029999999999999999);
  double v702 = (v188 * v59);
  fwd_rhs[1118] = (v702 / 0.029999999999999999);
  double v703 = (v188 * v85);
  fwd_rhs[1119] = (((-v703) - v700) / 0.029999999999999999);
  double v704 = (v188 * v86);
  fwd_rhs[1120] = ((v704 - v701) / 0.029999999999999999);
  double v705 = (v188 * v87);
  *(double2*)(fwd_rhs + 1121) = (double2){(((-v705) - v702) / 0.029999999999999999), (v703 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1123) = (double2){(-(v704 / 0.029999999999999999)), (v705 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1125) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1127) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1129) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1131) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1133) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1135) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1137) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1139) = (double2){fwd_x[1160], 0.0};
  *(double2*)(fwd_rhs + 1141) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1143) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1145) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1147) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1149) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1151) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1153) = (double2){0.0, 0.0};
  double v706 = (v189 * v63);
  fwd_rhs[1155] = (v706 / 0.029999999999999999);
  double v707 = (v189 * v64);
  fwd_rhs[1156] = (v707 / 0.029999999999999999);
  double v708 = (v189 * v89);
  fwd_rhs[1157] = (v708 / 0.029999999999999999);
  double v709 = (v189 * v91);
  fwd_rhs[1158] = (((-v709) - v706) / 0.029999999999999999);
  double v710 = (v189 * v92);
  fwd_rhs[1159] = (((-v710) - v707) / 0.029999999999999999);
  double v711 = (v189 * v93);
  *(double2*)(fwd_rhs + 1160) = (double2){((v711 - v708) / 0.029999999999999999), (v709 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1162) = (double2){(v710 / 0.029999999999999999), (-(v711 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1164) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1166) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1168) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1170) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1172) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1174) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1176) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1178) = (double2){0.0, fwd_x[1200]};
  *(double2*)(fwd_rhs + 1180) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1182) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1184) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1186) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1188) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1190) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1192) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1194) = (double2){0.0, 0.0};
  fwd_rhs[1196] = 0.0;
  double v712 = (v190 * v95);
  fwd_rhs[1197] = (v712 / 0.029999999999999999);
  double v713 = (v190 * v80);
  fwd_rhs[1198] = (v713 / 0.029999999999999999);
  double v714 = (v190 * v81);
  fwd_rhs[1199] = (v714 / 0.029999999999999999);
  double v715 = (v190 * v107);
  fwd_rhs[1200] = ((v715 - v712) / 0.029999999999999999);
  double v716 = (v190 * v108);
  fwd_rhs[1201] = (((-v716) - v713) / 0.029999999999999999);
  double v717 = (v190 * v109);
  *(double2*)(fwd_rhs + 1202) = (double2){(((-v717) - v714) / 0.029999999999999999), (-(v715 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1204) = (double2){(v716 / 0.029999999999999999), (v717 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1206) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1208) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1210) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1212) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1214) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1216) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1218) = (double2){0.0, fwd_x[1240]};
  *(double2*)(fwd_rhs + 1220) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1222) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1224) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1226) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1228) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1230) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1232) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1234) = (double2){0.0, 0.0};
  double v718 = (v191 * v85);
  fwd_rhs[1236] = (v718 / 0.029999999999999999);
  double v719 = (v191 * v111);
  fwd_rhs[1237] = (v719 / 0.029999999999999999);
  double v720 = (v191 * v87);
  fwd_rhs[1238] = (v720 / 0.029999999999999999);
  double v721 = (v191 * v113);
  fwd_rhs[1239] = (((-v721) - v718) / 0.029999999999999999);
  double v722 = (v191 * v114);
  fwd_rhs[1240] = ((v722 - v719) / 0.029999999999999999);
  double v723 = (v191 * v115);
  *(double2*)(fwd_rhs + 1241) = (double2){(((-v723) - v720) / 0.029999999999999999), (v721 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1243) = (double2){(-(v722 / 0.029999999999999999)), (v723 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1245) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1247) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1249) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1251) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1253) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1255) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1257) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1259) = (double2){fwd_x[1280], 0.0};
  *(double2*)(fwd_rhs + 1261) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1263) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1265) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1267) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1269) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1271) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1273) = (double2){0.0, 0.0};
  double v724 = (v192 * v91);
  fwd_rhs[1275] = (v724 / 0.029999999999999999);
  double v725 = (v192 * v92);
  fwd_rhs[1276] = (v725 / 0.029999999999999999);
  double v726 = (v192 * v117);
  fwd_rhs[1277] = (v726 / 0.029999999999999999);
  double v727 = (v192 * v119);
  fwd_rhs[1278] = (((-v727) - v724) / 0.029999999999999999);
  double v728 = (v192 * v120);
  fwd_rhs[1279] = (((-v728) - v725) / 0.029999999999999999);
  double v729 = (v192 * v121);
  *(double2*)(fwd_rhs + 1280) = (double2){((v729 - v726) / 0.029999999999999999), (v727 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1282) = (double2){(v728 / 0.029999999999999999), (-(v729 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1284) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1286) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1288) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1290) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1292) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1294) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1296) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1298) = (double2){0.0, fwd_x[1320]};
  *(double2*)(fwd_rhs + 1300) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1302) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1304) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1306) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1308) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1310) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1312) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1314) = (double2){0.0, 0.0};
  fwd_rhs[1316] = 0.0;
  double v730 = (v193 * v123);
  fwd_rhs[1317] = (v730 / 0.029999999999999999);
  double v731 = (v193 * v108);
  fwd_rhs[1318] = (v731 / 0.029999999999999999);
  double v732 = (v193 * v109);
  fwd_rhs[1319] = (v732 / 0.029999999999999999);
  double v733 = (v193 * v135);
  fwd_rhs[1320] = ((v733 - v730) / 0.029999999999999999);
  double v734 = (v193 * v136);
  fwd_rhs[1321] = (((-v734) - v731) / 0.029999999999999999);
  double v735 = (v193 * v137);
  *(double2*)(fwd_rhs + 1322) = (double2){(((-v735) - v732) / 0.029999999999999999), (-(v733 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1324) = (double2){(v734 / 0.029999999999999999), (v735 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1326) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1328) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1330) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1332) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1334) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1336) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1338) = (double2){0.0, fwd_x[1360]};
  *(double2*)(fwd_rhs + 1340) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1342) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1344) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1346) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1348) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1350) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1352) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1354) = (double2){0.0, 0.0};
  double v736 = (v194 * v113);
  fwd_rhs[1356] = (v736 / 0.029999999999999999);
  double v737 = (v194 * v139);
  fwd_rhs[1357] = (v737 / 0.029999999999999999);
  double v738 = (v194 * v115);
  fwd_rhs[1358] = (v738 / 0.029999999999999999);
  double v739 = (v194 * v141);
  fwd_rhs[1359] = (((-v739) - v736) / 0.029999999999999999);
  double v740 = (v194 * v142);
  fwd_rhs[1360] = ((v740 - v737) / 0.029999999999999999);
  double v741 = (v194 * v143);
  *(double2*)(fwd_rhs + 1361) = (double2){(((-v741) - v738) / 0.029999999999999999), (v739 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1363) = (double2){(-(v740 / 0.029999999999999999)), (v741 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1365) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1367) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1369) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1371) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1373) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1375) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1377) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1379) = (double2){fwd_x[1400], 0.0};
  *(double2*)(fwd_rhs + 1381) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1383) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1385) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1387) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1389) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1391) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1393) = (double2){0.0, 0.0};
  double v742 = (v195 * v119);
  fwd_rhs[1395] = (v742 / 0.029999999999999999);
  double v743 = (v195 * v120);
  fwd_rhs[1396] = (v743 / 0.029999999999999999);
  double v744 = (v195 * v145);
  fwd_rhs[1397] = (v744 / 0.029999999999999999);
  double v745 = (v195 * v147);
  fwd_rhs[1398] = (((-v745) - v742) / 0.029999999999999999);
  double v746 = (v195 * v148);
  fwd_rhs[1399] = (((-v746) - v743) / 0.029999999999999999);
  double v747 = (v195 * v149);
  *(double2*)(fwd_rhs + 1400) = (double2){((v747 - v744) / 0.029999999999999999), (v745 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1402) = (double2){(v746 / 0.029999999999999999), (-(v747 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1404) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1406) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1408) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1410) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1412) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1414) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1416) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1418) = (double2){0.0, fwd_x[1440]};
  *(double2*)(fwd_rhs + 1420) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1422) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1424) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1426) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1428) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1430) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1432) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1434) = (double2){0.0, 0.0};
  fwd_rhs[1436] = 0.0;
  double v748 = (v196 * v151);
  fwd_rhs[1437] = (v748 / 0.029999999999999999);
  double v749 = (v196 * v136);
  fwd_rhs[1438] = (v749 / 0.029999999999999999);
  double v750 = (v196 * v137);
  *(double2*)(fwd_rhs + 1439) = (double2){(v750 / 0.029999999999999999), (((v196 * v160) - v748) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1441) = (double2){(((-(v196 * v161)) - v749) / 0.029999999999999999), (((-(v196 * v162)) - v750) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1443) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1445) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1447) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1449) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1451) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1453) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1455) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1457) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1459) = (double2){fwd_x[1480], 0.0};
  *(double2*)(fwd_rhs + 1461) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1463) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1465) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1467) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1469) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1471) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1473) = (double2){0.0, 0.0};
  fwd_rhs[1475] = 0.0;
  double v751 = (v197 * v141);
  fwd_rhs[1476] = (v751 / 0.029999999999999999);
  double v752 = (v197 * v164);
  fwd_rhs[1477] = (v752 / 0.029999999999999999);
  double v753 = (v197 * v143);
  *(double2*)(fwd_rhs + 1478) = (double2){(v753 / 0.029999999999999999), (((-(v197 * v166)) - v751) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1480) = (double2){(((v197 * v167) - v752) / 0.029999999999999999), (((-(v197 * v168)) - v753) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1482) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1484) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1486) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1488) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1490) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1492) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1494) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1496) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1498) = (double2){0.0, fwd_x[1520]};
  *(double2*)(fwd_rhs + 1500) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1502) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1504) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1506) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1508) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1510) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1512) = (double2){0.0, 0.0};
  fwd_rhs[1514] = 0.0;
  double v754 = (v198 * v147);
  fwd_rhs[1515] = (v754 / 0.029999999999999999);
  double v755 = (v198 * v148);
  fwd_rhs[1516] = (v755 / 0.029999999999999999);
  double v756 = (v198 * v170);
  *(double2*)(fwd_rhs + 1517) = (double2){(v756 / 0.029999999999999999), (((-(v198 * v172)) - v754) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1519) = (double2){(((-(v198 * v173)) - v755) / 0.029999999999999999), (((v198 * v174) - v756) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1521) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1523) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1525) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1527) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1529) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1531) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1533) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1535) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1537) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1539) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1541) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1543) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1545) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1547) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1549) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1551) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1553) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1555) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1557) = (double2){((v199 * v176) / 0.029999999999999999), ((v199 * v161) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1559) = (double2){((v199 * v162) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 1561) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1563) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1565) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1567) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1569) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1571) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1573) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1575) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1577) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1579) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1581) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1583) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1585) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1587) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1589) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1591) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1593) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1595) = (double2){0.0, ((v200 * v166) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1597) = (double2){((v200 * v178) / 0.029999999999999999), ((v200 * v168) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1599) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1601) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1603) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1605) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1607) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1609) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1611) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1613) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1615) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1617) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1619) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1621) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1623) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1625) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1627) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1629) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1631) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1633) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1635) = (double2){((v201 * v172) / 0.029999999999999999), ((v201 * v173) / 0.029999999999999999)};
  fwd_rhs[1637] = ((v201 * v180) / 0.029999999999999999);
}

static __attribute__((noinline)) void rhs_fwd_f247c795c0_support_2_raw(const double* x, const double* fwd_x, double* fwd_rhs) {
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
  double v10 = sqrt((((v3 * v3) + (v6 * v6)) + (v9 * v9)));
  double v11 = (0.0054999999999999997 / v10);
  double v12 = (0.5 / v10);
  double v13 = (1.6000000000000001 * ((v11 * (v12 * (2.0 * v3))) / v10));
  double v14 = (1.6000000000000001 * (1.0 - v11));
  double v757 = (v13 * v3);
  double v15 = ((-v757) - v14);
  double v16 = fwd_x[1];
  double v17 = (1.6000000000000001 * ((v11 * (v12 * (2.0 * v6))) / v10));
  double v18 = (v17 * v3);
  double v19 = fwd_x[2];
  double v20 = (1.6000000000000001 * ((v11 * (v12 * (2.0 * v9))) / v10));
  double v21 = (v20 * v3);
  double v22 = fwd_x[3];
  double v23 = (v757 + v14);
  double v24 = fwd_x[4];
  double v25 = fwd_x[5];
  double v26 = ((((((v0 * v15) - (v16 * v18)) - (v19 * v21)) + (v22 * v23)) + (v24 * v18)) + (v25 * v21));
  double v27 = sqrt((((v2 * v2) + (v5 * v5)) + (v8 * v8)));
  double v28 = (0.0054999999999999997 / v27);
  double v29 = (0.5 / v27);
  double v30 = (1.6000000000000001 * ((v28 * (v29 * (2.0 * v2))) / v27));
  double v31 = (1.6000000000000001 * (1.0 - v28));
  double v32 = ((v30 * v2) + v31);
  double v33 = (1.6000000000000001 * ((v28 * (v29 * (2.0 * v5))) / v27));
  double v34 = (v33 * v2);
  double v35 = (1.6000000000000001 * ((v28 * (v29 * (2.0 * v8))) / v27));
  double v36 = (v35 * v2);
  double v758 = (v17 * v6);
  double v37 = ((-v758) - v14);
  double v38 = (v13 * v6);
  double v39 = (v20 * v6);
  double v40 = (v758 + v14);
  double v41 = ((((((v16 * v37) - (v0 * v38)) - (v19 * v39)) + (v22 * v38)) + (v24 * v40)) + (v25 * v39));
  double v42 = (v30 * v5);
  double v43 = ((v33 * v5) + v31);
  double v44 = (v35 * v5);
  double v45 = (v13 * v9);
  double v46 = (v17 * v9);
  double v759 = (v20 * v9);
  double v47 = ((-v759) - v14);
  double v48 = (v759 + v14);
  double v49 = ((((((-(v0 * v45)) - (v16 * v46)) + (v19 * v47)) + (v22 * v45)) + (v24 * v46)) + (v25 * v48));
  double v50 = (v30 * v8);
  double v51 = (v33 * v8);
  double v52 = ((v35 * v8) + v31);
  double v53 = x[6];
  double v54 = (v53 - v1);
  double v55 = x[7];
  double v56 = (v55 - v4);
  double v57 = x[8];
  double v58 = (v57 - v7);
  double v59 = sqrt((((v54 * v54) + (v56 * v56)) + (v58 * v58)));
  double v60 = (0.0054999999999999997 / v59);
  double v61 = (0.5 / v59);
  double v62 = (1.6000000000000001 * ((v60 * (v61 * (2.0 * v54))) / v59));
  double v63 = (1.6000000000000001 * (1.0 - v60));
  double v760 = (v62 * v54);
  double v64 = ((-v760) - v63);
  double v65 = (1.6000000000000001 * ((v60 * (v61 * (2.0 * v56))) / v59));
  double v66 = (v65 * v54);
  double v67 = (1.6000000000000001 * ((v60 * (v61 * (2.0 * v58))) / v59));
  double v68 = (v67 * v54);
  double v69 = (((v22 * v64) - (v24 * v66)) - (v25 * v68));
  double v761 = (v65 * v56);
  double v70 = ((-v761) - v63);
  double v71 = (v62 * v56);
  double v72 = (v67 * v56);
  double v73 = (((v24 * v70) - (v22 * v71)) - (v25 * v72));
  double v74 = (v62 * v58);
  double v75 = (v65 * v58);
  double v762 = (v67 * v58);
  double v76 = ((-v762) - v63);
  double v77 = (((-(v22 * v74)) - (v24 * v75)) + (v25 * v76));
  double v78 = fwd_x[39];
  double v79 = fwd_x[40];
  double v80 = fwd_x[41];
  double v81 = fwd_x[42];
  double v82 = fwd_x[43];
  double v83 = fwd_x[44];
  double v84 = ((((((v78 * v15) - (v79 * v18)) - (v80 * v21)) + (v81 * v23)) + (v82 * v18)) + (v83 * v21));
  double v85 = ((((((v79 * v37) - (v78 * v38)) - (v80 * v39)) + (v81 * v38)) + (v82 * v40)) + (v83 * v39));
  double v86 = ((((((-(v78 * v45)) - (v79 * v46)) + (v80 * v47)) + (v81 * v45)) + (v82 * v46)) + (v83 * v48));
  double v87 = (((v81 * v64) - (v82 * v66)) - (v83 * v68));
  double v88 = (((v82 * v70) - (v81 * v71)) - (v83 * v72));
  double v89 = (((-(v81 * v74)) - (v82 * v75)) + (v83 * v76));
  double v90 = fwd_x[78];
  double v91 = fwd_x[79];
  double v92 = fwd_x[80];
  double v93 = fwd_x[81];
  double v94 = fwd_x[82];
  double v95 = fwd_x[83];
  double v96 = ((((((v90 * v15) - (v91 * v18)) - (v92 * v21)) + (v93 * v23)) + (v94 * v18)) + (v95 * v21));
  double v97 = ((((((v91 * v37) - (v90 * v38)) - (v92 * v39)) + (v93 * v38)) + (v94 * v40)) + (v95 * v39));
  double v98 = ((((((-(v90 * v45)) - (v91 * v46)) + (v92 * v47)) + (v93 * v45)) + (v94 * v46)) + (v95 * v48));
  double v99 = (((v93 * v64) - (v94 * v66)) - (v95 * v68));
  double v100 = (((v94 * v70) - (v93 * v71)) - (v95 * v72));
  double v101 = (((-(v93 * v74)) - (v94 * v75)) + (v95 * v76));
  double v102 = fwd_x[117];
  double v103 = fwd_x[118];
  double v104 = fwd_x[119];
  double v105 = fwd_x[120];
  double v106 = fwd_x[121];
  double v107 = fwd_x[122];
  double v108 = ((((((v102 * v15) - (v103 * v18)) - (v104 * v21)) + (v105 * v23)) + (v106 * v18)) + (v107 * v21));
  double v109 = ((((((v103 * v37) - (v102 * v38)) - (v104 * v39)) + (v105 * v38)) + (v106 * v40)) + (v107 * v39));
  double v110 = ((((((-(v102 * v45)) - (v103 * v46)) + (v104 * v47)) + (v105 * v45)) + (v106 * v46)) + (v107 * v48));
  double v111 = fwd_x[123];
  double v112 = (v760 + v63);
  double v113 = fwd_x[124];
  double v114 = fwd_x[125];
  double v115 = ((((((v105 * v64) - (v106 * v66)) - (v107 * v68)) + (v111 * v112)) + (v113 * v66)) + (v114 * v68));
  double v116 = (v761 + v63);
  double v117 = ((((((v106 * v70) - (v105 * v71)) - (v107 * v72)) + (v111 * v71)) + (v113 * v116)) + (v114 * v72));
  double v118 = (v762 + v63);
  double v119 = ((((((-(v105 * v74)) - (v106 * v75)) + (v107 * v76)) + (v111 * v74)) + (v113 * v75)) + (v114 * v118));
  double v120 = x[9];
  double v121 = (v120 - v53);
  double v122 = x[10];
  double v123 = (v122 - v55);
  double v124 = x[11];
  double v125 = (v124 - v57);
  double v126 = sqrt((((v121 * v121) + (v123 * v123)) + (v125 * v125)));
  double v127 = (0.0054999999999999997 / v126);
  double v128 = (0.5 / v126);
  double v129 = (1.6000000000000001 * ((v127 * (v128 * (2.0 * v121))) / v126));
  double v130 = (1.6000000000000001 * (1.0 - v127));
  double v763 = (v129 * v121);
  double v131 = ((-v763) - v130);
  double v132 = (1.6000000000000001 * ((v127 * (v128 * (2.0 * v123))) / v126));
  double v133 = (v132 * v121);
  double v134 = (1.6000000000000001 * ((v127 * (v128 * (2.0 * v125))) / v126));
  double v135 = (v134 * v121);
  double v136 = (((v111 * v131) - (v113 * v133)) - (v114 * v135));
  double v764 = (v132 * v123);
  double v137 = ((-v764) - v130);
  double v138 = (v129 * v123);
  double v139 = (v134 * v123);
  double v140 = (((v113 * v137) - (v111 * v138)) - (v114 * v139));
  double v141 = (v129 * v125);
  double v142 = (v132 * v125);
  double v765 = (v134 * v125);
  double v143 = ((-v765) - v130);
  double v144 = (((-(v111 * v141)) - (v113 * v142)) + (v114 * v143));
  double v145 = fwd_x[156];
  double v146 = fwd_x[157];
  double v147 = fwd_x[158];
  double v148 = fwd_x[159];
  double v149 = fwd_x[160];
  double v150 = fwd_x[161];
  double v151 = ((((((v145 * v15) - (v146 * v18)) - (v147 * v21)) + (v148 * v23)) + (v149 * v18)) + (v150 * v21));
  double v152 = ((((((v146 * v37) - (v145 * v38)) - (v147 * v39)) + (v148 * v38)) + (v149 * v40)) + (v150 * v39));
  double v153 = ((((((-(v145 * v45)) - (v146 * v46)) + (v147 * v47)) + (v148 * v45)) + (v149 * v46)) + (v150 * v48));
  double v154 = fwd_x[162];
  double v155 = fwd_x[163];
  double v156 = fwd_x[164];
  double v157 = ((((((v148 * v64) - (v149 * v66)) - (v150 * v68)) + (v154 * v112)) + (v155 * v66)) + (v156 * v68));
  double v158 = ((((((v149 * v70) - (v148 * v71)) - (v150 * v72)) + (v154 * v71)) + (v155 * v116)) + (v156 * v72));
  double v159 = ((((((-(v148 * v74)) - (v149 * v75)) + (v150 * v76)) + (v154 * v74)) + (v155 * v75)) + (v156 * v118));
  double v160 = (((v154 * v131) - (v155 * v133)) - (v156 * v135));
  double v161 = (((v155 * v137) - (v154 * v138)) - (v156 * v139));
  double v162 = (((-(v154 * v141)) - (v155 * v142)) + (v156 * v143));
  double v163 = fwd_x[195];
  double v164 = fwd_x[196];
  double v165 = fwd_x[197];
  double v166 = fwd_x[198];
  double v167 = fwd_x[199];
  double v168 = fwd_x[200];
  double v169 = ((((((v163 * v15) - (v164 * v18)) - (v165 * v21)) + (v166 * v23)) + (v167 * v18)) + (v168 * v21));
  double v170 = ((((((v164 * v37) - (v163 * v38)) - (v165 * v39)) + (v166 * v38)) + (v167 * v40)) + (v168 * v39));
  double v171 = ((((((-(v163 * v45)) - (v164 * v46)) + (v165 * v47)) + (v166 * v45)) + (v167 * v46)) + (v168 * v48));
  double v172 = fwd_x[201];
  double v173 = fwd_x[202];
  double v174 = fwd_x[203];
  double v175 = ((((((v166 * v64) - (v167 * v66)) - (v168 * v68)) + (v172 * v112)) + (v173 * v66)) + (v174 * v68));
  double v176 = ((((((v167 * v70) - (v166 * v71)) - (v168 * v72)) + (v172 * v71)) + (v173 * v116)) + (v174 * v72));
  double v177 = ((((((-(v166 * v74)) - (v167 * v75)) + (v168 * v76)) + (v172 * v74)) + (v173 * v75)) + (v174 * v118));
  double v178 = (((v172 * v131) - (v173 * v133)) - (v174 * v135));
  double v179 = (((v173 * v137) - (v172 * v138)) - (v174 * v139));
  double v180 = (((-(v172 * v141)) - (v173 * v142)) + (v174 * v143));
  double v181 = fwd_x[237];
  double v182 = fwd_x[238];
  double v183 = fwd_x[239];
  double v184 = (((v181 * v23) + (v182 * v18)) + (v183 * v21));
  double v185 = (((v181 * v38) + (v182 * v40)) + (v183 * v39));
  double v186 = (((v181 * v45) + (v182 * v46)) + (v183 * v48));
  double v187 = fwd_x[240];
  double v188 = fwd_x[241];
  double v189 = fwd_x[242];
  double v190 = ((((((v181 * v64) - (v182 * v66)) - (v183 * v68)) + (v187 * v112)) + (v188 * v66)) + (v189 * v68));
  double v191 = ((((((v182 * v70) - (v181 * v71)) - (v183 * v72)) + (v187 * v71)) + (v188 * v116)) + (v189 * v72));
  double v192 = ((((((-(v181 * v74)) - (v182 * v75)) + (v183 * v76)) + (v187 * v74)) + (v188 * v75)) + (v189 * v118));
  double v193 = fwd_x[243];
  double v194 = (v763 + v130);
  double v195 = fwd_x[244];
  double v196 = fwd_x[245];
  double v197 = ((((((v187 * v131) - (v188 * v133)) - (v189 * v135)) + (v193 * v194)) + (v195 * v133)) + (v196 * v135));
  double v198 = (v764 + v130);
  double v199 = ((((((v188 * v137) - (v187 * v138)) - (v189 * v139)) + (v193 * v138)) + (v195 * v198)) + (v196 * v139));
  double v200 = (v765 + v130);
  double v201 = ((((((-(v187 * v141)) - (v188 * v142)) + (v189 * v143)) + (v193 * v141)) + (v195 * v142)) + (v196 * v200));
  double v202 = x[12];
  double v203 = (v202 - v120);
  double v204 = x[13];
  double v205 = (v204 - v122);
  double v206 = x[14];
  double v207 = (v206 - v124);
  double v208 = sqrt((((v203 * v203) + (v205 * v205)) + (v207 * v207)));
  double v209 = (0.0054999999999999997 / v208);
  double v210 = (0.5 / v208);
  double v211 = (1.6000000000000001 * ((v209 * (v210 * (2.0 * v203))) / v208));
  double v212 = (1.6000000000000001 * (1.0 - v209));
  double v766 = (v211 * v203);
  double v213 = ((-v766) - v212);
  double v214 = (1.6000000000000001 * ((v209 * (v210 * (2.0 * v205))) / v208));
  double v215 = (v214 * v203);
  double v216 = (1.6000000000000001 * ((v209 * (v210 * (2.0 * v207))) / v208));
  double v217 = (v216 * v203);
  double v218 = (((v193 * v213) - (v195 * v215)) - (v196 * v217));
  double v767 = (v214 * v205);
  double v219 = ((-v767) - v212);
  double v220 = (v211 * v205);
  double v221 = (v216 * v205);
  double v222 = (((v195 * v219) - (v193 * v220)) - (v196 * v221));
  double v223 = (v211 * v207);
  double v224 = (v214 * v207);
  double v768 = (v216 * v207);
  double v225 = ((-v768) - v212);
  double v226 = (((-(v193 * v223)) - (v195 * v224)) + (v196 * v225));
  double v227 = fwd_x[276];
  double v228 = fwd_x[277];
  double v229 = fwd_x[278];
  double v230 = (((v227 * v23) + (v228 * v18)) + (v229 * v21));
  double v231 = (((v227 * v38) + (v228 * v40)) + (v229 * v39));
  double v232 = (((v227 * v45) + (v228 * v46)) + (v229 * v48));
  double v233 = fwd_x[279];
  double v234 = fwd_x[280];
  double v235 = fwd_x[281];
  double v236 = ((((((v227 * v64) - (v228 * v66)) - (v229 * v68)) + (v233 * v112)) + (v234 * v66)) + (v235 * v68));
  double v237 = ((((((v228 * v70) - (v227 * v71)) - (v229 * v72)) + (v233 * v71)) + (v234 * v116)) + (v235 * v72));
  double v238 = ((((((-(v227 * v74)) - (v228 * v75)) + (v229 * v76)) + (v233 * v74)) + (v234 * v75)) + (v235 * v118));
  double v239 = fwd_x[282];
  double v240 = fwd_x[283];
  double v241 = fwd_x[284];
  double v242 = ((((((v233 * v131) - (v234 * v133)) - (v235 * v135)) + (v239 * v194)) + (v240 * v133)) + (v241 * v135));
  double v243 = ((((((v234 * v137) - (v233 * v138)) - (v235 * v139)) + (v239 * v138)) + (v240 * v198)) + (v241 * v139));
  double v244 = ((((((-(v233 * v141)) - (v234 * v142)) + (v235 * v143)) + (v239 * v141)) + (v240 * v142)) + (v241 * v200));
  double v245 = (((v239 * v213) - (v240 * v215)) - (v241 * v217));
  double v246 = (((v240 * v219) - (v239 * v220)) - (v241 * v221));
  double v247 = (((-(v239 * v223)) - (v240 * v224)) + (v241 * v225));
  double v248 = fwd_x[315];
  double v249 = fwd_x[316];
  double v250 = fwd_x[317];
  double v251 = (((v248 * v23) + (v249 * v18)) + (v250 * v21));
  double v252 = (((v248 * v38) + (v249 * v40)) + (v250 * v39));
  double v253 = (((v248 * v45) + (v249 * v46)) + (v250 * v48));
  double v254 = fwd_x[318];
  double v255 = fwd_x[319];
  double v256 = fwd_x[320];
  double v257 = ((((((v248 * v64) - (v249 * v66)) - (v250 * v68)) + (v254 * v112)) + (v255 * v66)) + (v256 * v68));
  double v258 = ((((((v249 * v70) - (v248 * v71)) - (v250 * v72)) + (v254 * v71)) + (v255 * v116)) + (v256 * v72));
  double v259 = ((((((-(v248 * v74)) - (v249 * v75)) + (v250 * v76)) + (v254 * v74)) + (v255 * v75)) + (v256 * v118));
  double v260 = fwd_x[321];
  double v261 = fwd_x[322];
  double v262 = fwd_x[323];
  double v263 = ((((((v254 * v131) - (v255 * v133)) - (v256 * v135)) + (v260 * v194)) + (v261 * v133)) + (v262 * v135));
  double v264 = ((((((v255 * v137) - (v254 * v138)) - (v256 * v139)) + (v260 * v138)) + (v261 * v198)) + (v262 * v139));
  double v265 = ((((((-(v254 * v141)) - (v255 * v142)) + (v256 * v143)) + (v260 * v141)) + (v261 * v142)) + (v262 * v200));
  double v266 = (((v260 * v213) - (v261 * v215)) - (v262 * v217));
  double v267 = (((v261 * v219) - (v260 * v220)) - (v262 * v221));
  double v268 = (((-(v260 * v223)) - (v261 * v224)) + (v262 * v225));
  double v269 = fwd_x[357];
  double v270 = fwd_x[358];
  double v271 = fwd_x[359];
  double v272 = (((v269 * v112) + (v270 * v66)) + (v271 * v68));
  double v273 = (((v269 * v71) + (v270 * v116)) + (v271 * v72));
  double v274 = (((v269 * v74) + (v270 * v75)) + (v271 * v118));
  double v275 = fwd_x[360];
  double v276 = fwd_x[361];
  double v277 = fwd_x[362];
  double v278 = ((((((v269 * v131) - (v270 * v133)) - (v271 * v135)) + (v275 * v194)) + (v276 * v133)) + (v277 * v135));
  double v279 = ((((((v270 * v137) - (v269 * v138)) - (v271 * v139)) + (v275 * v138)) + (v276 * v198)) + (v277 * v139));
  double v280 = ((((((-(v269 * v141)) - (v270 * v142)) + (v271 * v143)) + (v275 * v141)) + (v276 * v142)) + (v277 * v200));
  double v281 = fwd_x[363];
  double v282 = (v766 + v212);
  double v283 = fwd_x[364];
  double v284 = fwd_x[365];
  double v285 = ((((((v275 * v213) - (v276 * v215)) - (v277 * v217)) + (v281 * v282)) + (v283 * v215)) + (v284 * v217));
  double v286 = (v767 + v212);
  double v287 = ((((((v276 * v219) - (v275 * v220)) - (v277 * v221)) + (v281 * v220)) + (v283 * v286)) + (v284 * v221));
  double v288 = (v768 + v212);
  double v289 = ((((((-(v275 * v223)) - (v276 * v224)) + (v277 * v225)) + (v281 * v223)) + (v283 * v224)) + (v284 * v288));
  double v290 = x[15];
  double v291 = (v290 - v202);
  double v292 = x[16];
  double v293 = (v292 - v204);
  double v294 = x[17];
  double v295 = (v294 - v206);
  double v296 = sqrt((((v291 * v291) + (v293 * v293)) + (v295 * v295)));
  double v297 = (0.0054999999999999997 / v296);
  double v298 = (0.5 / v296);
  double v299 = (1.6000000000000001 * ((v297 * (v298 * (2.0 * v291))) / v296));
  double v300 = (1.6000000000000001 * (1.0 - v297));
  double v769 = (v299 * v291);
  double v301 = ((-v769) - v300);
  double v302 = (1.6000000000000001 * ((v297 * (v298 * (2.0 * v293))) / v296));
  double v303 = (v302 * v291);
  double v304 = (1.6000000000000001 * ((v297 * (v298 * (2.0 * v295))) / v296));
  double v305 = (v304 * v291);
  double v306 = (((v281 * v301) - (v283 * v303)) - (v284 * v305));
  double v770 = (v302 * v293);
  double v307 = ((-v770) - v300);
  double v308 = (v299 * v293);
  double v309 = (v304 * v293);
  double v310 = (((v283 * v307) - (v281 * v308)) - (v284 * v309));
  double v311 = (v299 * v295);
  double v312 = (v302 * v295);
  double v771 = (v304 * v295);
  double v313 = ((-v771) - v300);
  double v314 = (((-(v281 * v311)) - (v283 * v312)) + (v284 * v313));
  double v315 = fwd_x[396];
  double v316 = fwd_x[397];
  double v317 = fwd_x[398];
  double v318 = (((v315 * v112) + (v316 * v66)) + (v317 * v68));
  double v319 = (((v315 * v71) + (v316 * v116)) + (v317 * v72));
  double v320 = (((v315 * v74) + (v316 * v75)) + (v317 * v118));
  double v321 = fwd_x[399];
  double v322 = fwd_x[400];
  double v323 = fwd_x[401];
  double v324 = ((((((v315 * v131) - (v316 * v133)) - (v317 * v135)) + (v321 * v194)) + (v322 * v133)) + (v323 * v135));
  double v325 = ((((((v316 * v137) - (v315 * v138)) - (v317 * v139)) + (v321 * v138)) + (v322 * v198)) + (v323 * v139));
  double v326 = ((((((-(v315 * v141)) - (v316 * v142)) + (v317 * v143)) + (v321 * v141)) + (v322 * v142)) + (v323 * v200));
  double v327 = fwd_x[402];
  double v328 = fwd_x[403];
  double v329 = fwd_x[404];
  double v330 = ((((((v321 * v213) - (v322 * v215)) - (v323 * v217)) + (v327 * v282)) + (v328 * v215)) + (v329 * v217));
  double v331 = ((((((v322 * v219) - (v321 * v220)) - (v323 * v221)) + (v327 * v220)) + (v328 * v286)) + (v329 * v221));
  double v332 = ((((((-(v321 * v223)) - (v322 * v224)) + (v323 * v225)) + (v327 * v223)) + (v328 * v224)) + (v329 * v288));
  double v333 = (((v327 * v301) - (v328 * v303)) - (v329 * v305));
  double v334 = (((v328 * v307) - (v327 * v308)) - (v329 * v309));
  double v335 = (((-(v327 * v311)) - (v328 * v312)) + (v329 * v313));
  double v336 = fwd_x[435];
  double v337 = fwd_x[436];
  double v338 = fwd_x[437];
  double v339 = (((v336 * v112) + (v337 * v66)) + (v338 * v68));
  double v340 = (((v336 * v71) + (v337 * v116)) + (v338 * v72));
  double v341 = (((v336 * v74) + (v337 * v75)) + (v338 * v118));
  double v342 = fwd_x[438];
  double v343 = fwd_x[439];
  double v344 = fwd_x[440];
  double v345 = ((((((v336 * v131) - (v337 * v133)) - (v338 * v135)) + (v342 * v194)) + (v343 * v133)) + (v344 * v135));
  double v346 = ((((((v337 * v137) - (v336 * v138)) - (v338 * v139)) + (v342 * v138)) + (v343 * v198)) + (v344 * v139));
  double v347 = ((((((-(v336 * v141)) - (v337 * v142)) + (v338 * v143)) + (v342 * v141)) + (v343 * v142)) + (v344 * v200));
  double v348 = fwd_x[441];
  double v349 = fwd_x[442];
  double v350 = fwd_x[443];
  double v351 = ((((((v342 * v213) - (v343 * v215)) - (v344 * v217)) + (v348 * v282)) + (v349 * v215)) + (v350 * v217));
  double v352 = ((((((v343 * v219) - (v342 * v220)) - (v344 * v221)) + (v348 * v220)) + (v349 * v286)) + (v350 * v221));
  double v353 = ((((((-(v342 * v223)) - (v343 * v224)) + (v344 * v225)) + (v348 * v223)) + (v349 * v224)) + (v350 * v288));
  double v354 = (((v348 * v301) - (v349 * v303)) - (v350 * v305));
  double v355 = (((v349 * v307) - (v348 * v308)) - (v350 * v309));
  double v356 = (((-(v348 * v311)) - (v349 * v312)) + (v350 * v313));
  double v357 = fwd_x[477];
  double v358 = fwd_x[478];
  double v359 = fwd_x[479];
  double v360 = (((v357 * v194) + (v358 * v133)) + (v359 * v135));
  double v361 = (((v357 * v138) + (v358 * v198)) + (v359 * v139));
  double v362 = (((v357 * v141) + (v358 * v142)) + (v359 * v200));
  double v363 = fwd_x[480];
  double v364 = fwd_x[481];
  double v365 = fwd_x[482];
  double v366 = ((((((v357 * v213) - (v358 * v215)) - (v359 * v217)) + (v363 * v282)) + (v364 * v215)) + (v365 * v217));
  double v367 = ((((((v358 * v219) - (v357 * v220)) - (v359 * v221)) + (v363 * v220)) + (v364 * v286)) + (v365 * v221));
  double v368 = ((((((-(v357 * v223)) - (v358 * v224)) + (v359 * v225)) + (v363 * v223)) + (v364 * v224)) + (v365 * v288));
  double v369 = fwd_x[483];
  double v370 = (v769 + v300);
  double v371 = fwd_x[484];
  double v372 = fwd_x[485];
  double v373 = ((((((v363 * v301) - (v364 * v303)) - (v365 * v305)) + (v369 * v370)) + (v371 * v303)) + (v372 * v305));
  double v374 = (v770 + v300);
  double v375 = ((((((v364 * v307) - (v363 * v308)) - (v365 * v309)) + (v369 * v308)) + (v371 * v374)) + (v372 * v309));
  double v376 = (v771 + v300);
  double v377 = ((((((-(v363 * v311)) - (v364 * v312)) + (v365 * v313)) + (v369 * v311)) + (v371 * v312)) + (v372 * v376));
  double v378 = (x[18] - v290);
  double v379 = (x[19] - v292);
  double v380 = (x[20] - v294);
  double v381 = sqrt((((v378 * v378) + (v379 * v379)) + (v380 * v380)));
  double v382 = (0.0054999999999999997 / v381);
  double v383 = (0.5 / v381);
  double v384 = (1.6000000000000001 * ((v382 * (v383 * (2.0 * v378))) / v381));
  double v385 = (1.6000000000000001 * (1.0 - v382));
  double v772 = (v384 * v378);
  double v386 = ((-v772) - v385);
  double v387 = (1.6000000000000001 * ((v382 * (v383 * (2.0 * v379))) / v381));
  double v388 = (v387 * v378);
  double v389 = (1.6000000000000001 * ((v382 * (v383 * (2.0 * v380))) / v381));
  double v390 = (v389 * v378);
  double v773 = (v387 * v379);
  double v391 = ((-v773) - v385);
  double v392 = (v384 * v379);
  double v393 = (v389 * v379);
  double v394 = (v384 * v380);
  double v395 = (v387 * v380);
  double v774 = (v389 * v380);
  double v396 = ((-v774) - v385);
  double v397 = fwd_x[516];
  double v398 = fwd_x[517];
  double v399 = fwd_x[518];
  double v400 = (((v397 * v194) + (v398 * v133)) + (v399 * v135));
  double v401 = (((v397 * v138) + (v398 * v198)) + (v399 * v139));
  double v402 = (((v397 * v141) + (v398 * v142)) + (v399 * v200));
  double v403 = fwd_x[519];
  double v404 = fwd_x[520];
  double v405 = fwd_x[521];
  double v406 = ((((((v397 * v213) - (v398 * v215)) - (v399 * v217)) + (v403 * v282)) + (v404 * v215)) + (v405 * v217));
  double v407 = ((((((v398 * v219) - (v397 * v220)) - (v399 * v221)) + (v403 * v220)) + (v404 * v286)) + (v405 * v221));
  double v408 = ((((((-(v397 * v223)) - (v398 * v224)) + (v399 * v225)) + (v403 * v223)) + (v404 * v224)) + (v405 * v288));
  double v409 = fwd_x[522];
  double v410 = fwd_x[523];
  double v411 = fwd_x[524];
  double v412 = ((((((v403 * v301) - (v404 * v303)) - (v405 * v305)) + (v409 * v370)) + (v410 * v303)) + (v411 * v305));
  double v413 = ((((((v404 * v307) - (v403 * v308)) - (v405 * v309)) + (v409 * v308)) + (v410 * v374)) + (v411 * v309));
  double v414 = ((((((-(v403 * v311)) - (v404 * v312)) + (v405 * v313)) + (v409 * v311)) + (v410 * v312)) + (v411 * v376));
  double v415 = fwd_x[555];
  double v416 = fwd_x[556];
  double v417 = fwd_x[557];
  double v418 = (((v415 * v194) + (v416 * v133)) + (v417 * v135));
  double v419 = (((v415 * v138) + (v416 * v198)) + (v417 * v139));
  double v420 = (((v415 * v141) + (v416 * v142)) + (v417 * v200));
  double v421 = fwd_x[558];
  double v422 = fwd_x[559];
  double v423 = fwd_x[560];
  double v424 = ((((((v415 * v213) - (v416 * v215)) - (v417 * v217)) + (v421 * v282)) + (v422 * v215)) + (v423 * v217));
  double v425 = ((((((v416 * v219) - (v415 * v220)) - (v417 * v221)) + (v421 * v220)) + (v422 * v286)) + (v423 * v221));
  double v426 = ((((((-(v415 * v223)) - (v416 * v224)) + (v417 * v225)) + (v421 * v223)) + (v422 * v224)) + (v423 * v288));
  double v427 = fwd_x[561];
  double v428 = fwd_x[562];
  double v429 = fwd_x[563];
  double v430 = ((((((v421 * v301) - (v422 * v303)) - (v423 * v305)) + (v427 * v370)) + (v428 * v303)) + (v429 * v305));
  double v431 = ((((((v422 * v307) - (v421 * v308)) - (v423 * v309)) + (v427 * v308)) + (v428 * v374)) + (v429 * v309));
  double v432 = ((((((-(v421 * v311)) - (v422 * v312)) + (v423 * v313)) + (v427 * v311)) + (v428 * v312)) + (v429 * v376));
  double v433 = fwd_x[597];
  double v434 = fwd_x[598];
  double v435 = fwd_x[599];
  double v436 = (((v433 * v282) + (v434 * v215)) + (v435 * v217));
  double v437 = (((v433 * v220) + (v434 * v286)) + (v435 * v221));
  double v438 = (((v433 * v223) + (v434 * v224)) + (v435 * v288));
  double v439 = fwd_x[600];
  double v440 = fwd_x[601];
  double v441 = fwd_x[602];
  double v442 = ((((((v433 * v301) - (v434 * v303)) - (v435 * v305)) + (v439 * v370)) + (v440 * v303)) + (v441 * v305));
  double v443 = ((((((v434 * v307) - (v433 * v308)) - (v435 * v309)) + (v439 * v308)) + (v440 * v374)) + (v441 * v309));
  double v444 = ((((((-(v433 * v311)) - (v434 * v312)) + (v435 * v313)) + (v439 * v311)) + (v440 * v312)) + (v441 * v376));
  double v445 = fwd_x[636];
  double v446 = fwd_x[637];
  double v447 = fwd_x[638];
  double v448 = (((v445 * v282) + (v446 * v215)) + (v447 * v217));
  double v449 = (((v445 * v220) + (v446 * v286)) + (v447 * v221));
  double v450 = (((v445 * v223) + (v446 * v224)) + (v447 * v288));
  double v451 = fwd_x[639];
  double v452 = fwd_x[640];
  double v453 = fwd_x[641];
  double v454 = ((((((v445 * v301) - (v446 * v303)) - (v447 * v305)) + (v451 * v370)) + (v452 * v303)) + (v453 * v305));
  double v455 = ((((((v446 * v307) - (v445 * v308)) - (v447 * v309)) + (v451 * v308)) + (v452 * v374)) + (v453 * v309));
  double v456 = ((((((-(v445 * v311)) - (v446 * v312)) + (v447 * v313)) + (v451 * v311)) + (v452 * v312)) + (v453 * v376));
  double v457 = fwd_x[675];
  double v458 = fwd_x[676];
  double v459 = fwd_x[677];
  double v460 = (((v457 * v282) + (v458 * v215)) + (v459 * v217));
  double v461 = (((v457 * v220) + (v458 * v286)) + (v459 * v221));
  double v462 = (((v457 * v223) + (v458 * v224)) + (v459 * v288));
  double v463 = fwd_x[678];
  double v464 = fwd_x[679];
  double v465 = fwd_x[680];
  double v466 = ((((((v457 * v301) - (v458 * v303)) - (v459 * v305)) + (v463 * v370)) + (v464 * v303)) + (v465 * v305));
  double v467 = ((((((v458 * v307) - (v457 * v308)) - (v459 * v309)) + (v463 * v308)) + (v464 * v374)) + (v465 * v309));
  double v468 = ((((((-(v457 * v311)) - (v458 * v312)) + (v459 * v313)) + (v463 * v311)) + (v464 * v312)) + (v465 * v376));
  double v469 = fwd_x[717];
  double v470 = fwd_x[718];
  double v471 = fwd_x[719];
  double v472 = (((v469 * v370) + (v470 * v303)) + (v471 * v305));
  double v473 = (((v469 * v308) + (v470 * v374)) + (v471 * v309));
  double v474 = (((v469 * v311) + (v470 * v312)) + (v471 * v376));
  double v475 = fwd_x[720];
  double v476 = (v772 + v385);
  double v477 = fwd_x[756];
  double v478 = fwd_x[757];
  double v479 = fwd_x[758];
  double v480 = (((v477 * v370) + (v478 * v303)) + (v479 * v305));
  double v481 = (((v477 * v308) + (v478 * v374)) + (v479 * v309));
  double v482 = (((v477 * v311) + (v478 * v312)) + (v479 * v376));
  double v483 = fwd_x[760];
  double v484 = (v773 + v385);
  double v485 = fwd_x[795];
  double v486 = fwd_x[796];
  double v487 = fwd_x[797];
  double v488 = (((v485 * v370) + (v486 * v303)) + (v487 * v305));
  double v489 = (((v485 * v308) + (v486 * v374)) + (v487 * v309));
  double v490 = (((v485 * v311) + (v486 * v312)) + (v487 * v376));
  double v491 = fwd_x[800];
  double v492 = (v774 + v385);
  double v493 = fwd_x[819];
  double v494 = fwd_x[859];
  double v495 = fwd_x[899];
  double v496 = fwd_x[939];
  double v497 = fwd_x[979];
  double v498 = fwd_x[1019];
  double v499 = fwd_x[1059];
  double v500 = fwd_x[1099];
  double v501 = fwd_x[1139];
  double v502 = fwd_x[1179];
  double v503 = fwd_x[1219];
  double v504 = fwd_x[1259];
  double v505 = fwd_x[1299];
  double v506 = fwd_x[1339];
  double v507 = fwd_x[1379];
  double v508 = fwd_x[1419];
  double v509 = fwd_x[1459];
  double v510 = fwd_x[1499];
  double v511 = fwd_x[1539];
  double v512 = fwd_x[1579];
  double v513 = fwd_x[1619];
  *(double2*)(fwd_rhs) = (double2){fwd_x[21], fwd_x[22]};
  *(double2*)(fwd_rhs + 2) = (double2){fwd_x[23], fwd_x[24]};
  *(double2*)(fwd_rhs + 4) = (double2){fwd_x[25], fwd_x[26]};
  *(double2*)(fwd_rhs + 6) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 8) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 10) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 12) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 14) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 16) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 18) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 20) = (double2){0.0, ((v26 - (((v0 * v32) + (v16 * v34)) + (v19 * v36))) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 22) = (double2){((v41 - (((v0 * v42) + (v16 * v43)) + (v19 * v44))) / 0.029999999999999999), ((v49 - (((v0 * v50) + (v16 * v51)) + (v19 * v52))) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 24) = (double2){((v69 - v26) / 0.029999999999999999), ((v73 - v41) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 26) = (double2){((v77 - v49) / 0.029999999999999999), (-(v69 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 28) = (double2){(-(v73 / 0.029999999999999999)), (-(v77 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 30) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 32) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 34) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 36) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 38) = (double2){0.0, fwd_x[60]};
  *(double2*)(fwd_rhs + 40) = (double2){fwd_x[61], fwd_x[62]};
  *(double2*)(fwd_rhs + 42) = (double2){fwd_x[63], fwd_x[64]};
  *(double2*)(fwd_rhs + 44) = (double2){fwd_x[65], 0.0};
  *(double2*)(fwd_rhs + 46) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 48) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 50) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 52) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 54) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 56) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 58) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 60) = (double2){((v84 - (((v78 * v32) + (v79 * v34)) + (v80 * v36))) / 0.029999999999999999), ((v85 - (((v78 * v42) + (v79 * v43)) + (v80 * v44))) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 62) = (double2){((v86 - (((v78 * v50) + (v79 * v51)) + (v80 * v52))) / 0.029999999999999999), ((v87 - v84) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 64) = (double2){((v88 - v85) / 0.029999999999999999), ((v89 - v86) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 66) = (double2){(-(v87 / 0.029999999999999999)), (-(v88 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 68) = (double2){(-(v89 / 0.029999999999999999)), 0.0};
  *(double2*)(fwd_rhs + 70) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 72) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 74) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 76) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 78) = (double2){fwd_x[99], fwd_x[100]};
  *(double2*)(fwd_rhs + 80) = (double2){fwd_x[101], fwd_x[102]};
  *(double2*)(fwd_rhs + 82) = (double2){fwd_x[103], fwd_x[104]};
  *(double2*)(fwd_rhs + 84) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 86) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 88) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 90) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 92) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 94) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 96) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 98) = (double2){0.0, ((v96 - (((v90 * v32) + (v91 * v34)) + (v92 * v36))) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 100) = (double2){((v97 - (((v90 * v42) + (v91 * v43)) + (v92 * v44))) / 0.029999999999999999), ((v98 - (((v90 * v50) + (v91 * v51)) + (v92 * v52))) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 102) = (double2){((v99 - v96) / 0.029999999999999999), ((v100 - v97) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 104) = (double2){((v101 - v98) / 0.029999999999999999), (-(v99 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 106) = (double2){(-(v100 / 0.029999999999999999)), (-(v101 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 108) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 110) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 112) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 114) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 116) = (double2){0.0, fwd_x[138]};
  *(double2*)(fwd_rhs + 118) = (double2){fwd_x[139], fwd_x[140]};
  *(double2*)(fwd_rhs + 120) = (double2){fwd_x[141], fwd_x[142]};
  *(double2*)(fwd_rhs + 122) = (double2){fwd_x[143], fwd_x[144]};
  *(double2*)(fwd_rhs + 124) = (double2){fwd_x[145], fwd_x[146]};
  *(double2*)(fwd_rhs + 126) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 128) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 130) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 132) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 134) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 136) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 138) = (double2){((v108 - (((v102 * v32) + (v103 * v34)) + (v104 * v36))) / 0.029999999999999999), ((v109 - (((v102 * v42) + (v103 * v43)) + (v104 * v44))) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 140) = (double2){((v110 - (((v102 * v50) + (v103 * v51)) + (v104 * v52))) / 0.029999999999999999), ((v115 - v108) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 142) = (double2){((v117 - v109) / 0.029999999999999999), ((v119 - v110) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 144) = (double2){((v136 - v115) / 0.029999999999999999), ((v140 - v117) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 146) = (double2){((v144 - v119) / 0.029999999999999999), (-(v136 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 148) = (double2){(-(v140 / 0.029999999999999999)), (-(v144 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 150) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 152) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 154) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 156) = (double2){fwd_x[177], fwd_x[178]};
  *(double2*)(fwd_rhs + 158) = (double2){fwd_x[179], fwd_x[180]};
  *(double2*)(fwd_rhs + 160) = (double2){fwd_x[181], fwd_x[182]};
  *(double2*)(fwd_rhs + 162) = (double2){fwd_x[183], fwd_x[184]};
  *(double2*)(fwd_rhs + 164) = (double2){fwd_x[185], 0.0};
  *(double2*)(fwd_rhs + 166) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 168) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 170) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 172) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 174) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 176) = (double2){0.0, ((v151 - (((v145 * v32) + (v146 * v34)) + (v147 * v36))) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 178) = (double2){((v152 - (((v145 * v42) + (v146 * v43)) + (v147 * v44))) / 0.029999999999999999), ((v153 - (((v145 * v50) + (v146 * v51)) + (v147 * v52))) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 180) = (double2){((v157 - v151) / 0.029999999999999999), ((v158 - v152) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 182) = (double2){((v159 - v153) / 0.029999999999999999), ((v160 - v157) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 184) = (double2){((v161 - v158) / 0.029999999999999999), ((v162 - v159) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 186) = (double2){(-(v160 / 0.029999999999999999)), (-(v161 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 188) = (double2){(-(v162 / 0.029999999999999999)), 0.0};
  *(double2*)(fwd_rhs + 190) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 192) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 194) = (double2){0.0, fwd_x[216]};
  *(double2*)(fwd_rhs + 196) = (double2){fwd_x[217], fwd_x[218]};
  *(double2*)(fwd_rhs + 198) = (double2){fwd_x[219], fwd_x[220]};
  *(double2*)(fwd_rhs + 200) = (double2){fwd_x[221], fwd_x[222]};
  *(double2*)(fwd_rhs + 202) = (double2){fwd_x[223], fwd_x[224]};
  *(double2*)(fwd_rhs + 204) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 206) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 208) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 210) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 212) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 214) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 216) = (double2){((v169 - (((v163 * v32) + (v164 * v34)) + (v165 * v36))) / 0.029999999999999999), ((v170 - (((v163 * v42) + (v164 * v43)) + (v165 * v44))) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 218) = (double2){((v171 - (((v163 * v50) + (v164 * v51)) + (v165 * v52))) / 0.029999999999999999), ((v175 - v169) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 220) = (double2){((v176 - v170) / 0.029999999999999999), ((v177 - v171) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 222) = (double2){((v178 - v175) / 0.029999999999999999), ((v179 - v176) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 224) = (double2){((v180 - v177) / 0.029999999999999999), (-(v178 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 226) = (double2){(-(v179 / 0.029999999999999999)), (-(v180 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 228) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 230) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 232) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 234) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 236) = (double2){0.0, fwd_x[258]};
  *(double2*)(fwd_rhs + 238) = (double2){fwd_x[259], fwd_x[260]};
  *(double2*)(fwd_rhs + 240) = (double2){fwd_x[261], fwd_x[262]};
  *(double2*)(fwd_rhs + 242) = (double2){fwd_x[263], fwd_x[264]};
  *(double2*)(fwd_rhs + 244) = (double2){fwd_x[265], fwd_x[266]};
  *(double2*)(fwd_rhs + 246) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 248) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 250) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 252) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 254) = (double2){0.0, (v184 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 256) = (double2){(v185 / 0.029999999999999999), (v186 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 258) = (double2){((v190 - v184) / 0.029999999999999999), ((v191 - v185) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 260) = (double2){((v192 - v186) / 0.029999999999999999), ((v197 - v190) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 262) = (double2){((v199 - v191) / 0.029999999999999999), ((v201 - v192) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 264) = (double2){((v218 - v197) / 0.029999999999999999), ((v222 - v199) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 266) = (double2){((v226 - v201) / 0.029999999999999999), (-(v218 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 268) = (double2){(-(v222 / 0.029999999999999999)), (-(v226 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 270) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 272) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 274) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 276) = (double2){fwd_x[297], fwd_x[298]};
  *(double2*)(fwd_rhs + 278) = (double2){fwd_x[299], fwd_x[300]};
  *(double2*)(fwd_rhs + 280) = (double2){fwd_x[301], fwd_x[302]};
  *(double2*)(fwd_rhs + 282) = (double2){fwd_x[303], fwd_x[304]};
  *(double2*)(fwd_rhs + 284) = (double2){fwd_x[305], 0.0};
  *(double2*)(fwd_rhs + 286) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 288) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 290) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 292) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 294) = (double2){(v230 / 0.029999999999999999), (v231 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 296) = (double2){(v232 / 0.029999999999999999), ((v236 - v230) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 298) = (double2){((v237 - v231) / 0.029999999999999999), ((v238 - v232) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 300) = (double2){((v242 - v236) / 0.029999999999999999), ((v243 - v237) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 302) = (double2){((v244 - v238) / 0.029999999999999999), ((v245 - v242) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 304) = (double2){((v246 - v243) / 0.029999999999999999), ((v247 - v244) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 306) = (double2){(-(v245 / 0.029999999999999999)), (-(v246 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 308) = (double2){(-(v247 / 0.029999999999999999)), 0.0};
  *(double2*)(fwd_rhs + 310) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 312) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 314) = (double2){0.0, fwd_x[336]};
  *(double2*)(fwd_rhs + 316) = (double2){fwd_x[337], fwd_x[338]};
  *(double2*)(fwd_rhs + 318) = (double2){fwd_x[339], fwd_x[340]};
  *(double2*)(fwd_rhs + 320) = (double2){fwd_x[341], fwd_x[342]};
  *(double2*)(fwd_rhs + 322) = (double2){fwd_x[343], fwd_x[344]};
  *(double2*)(fwd_rhs + 324) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 326) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 328) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 330) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 332) = (double2){0.0, (v251 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 334) = (double2){(v252 / 0.029999999999999999), (v253 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 336) = (double2){((v257 - v251) / 0.029999999999999999), ((v258 - v252) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 338) = (double2){((v259 - v253) / 0.029999999999999999), ((v263 - v257) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 340) = (double2){((v264 - v258) / 0.029999999999999999), ((v265 - v259) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 342) = (double2){((v266 - v263) / 0.029999999999999999), ((v267 - v264) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 344) = (double2){((v268 - v265) / 0.029999999999999999), (-(v266 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 346) = (double2){(-(v267 / 0.029999999999999999)), (-(v268 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 348) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 350) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 352) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 354) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 356) = (double2){0.0, fwd_x[378]};
  *(double2*)(fwd_rhs + 358) = (double2){fwd_x[379], fwd_x[380]};
  *(double2*)(fwd_rhs + 360) = (double2){fwd_x[381], fwd_x[382]};
  *(double2*)(fwd_rhs + 362) = (double2){fwd_x[383], fwd_x[384]};
  *(double2*)(fwd_rhs + 364) = (double2){fwd_x[385], fwd_x[386]};
  *(double2*)(fwd_rhs + 366) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 368) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 370) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 372) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 374) = (double2){0.0, (v272 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 376) = (double2){(v273 / 0.029999999999999999), (v274 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 378) = (double2){((v278 - v272) / 0.029999999999999999), ((v279 - v273) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 380) = (double2){((v280 - v274) / 0.029999999999999999), ((v285 - v278) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 382) = (double2){((v287 - v279) / 0.029999999999999999), ((v289 - v280) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 384) = (double2){((v306 - v285) / 0.029999999999999999), ((v310 - v287) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 386) = (double2){((v314 - v289) / 0.029999999999999999), (-(v306 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 388) = (double2){(-(v310 / 0.029999999999999999)), (-(v314 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 390) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 392) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 394) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 396) = (double2){fwd_x[417], fwd_x[418]};
  *(double2*)(fwd_rhs + 398) = (double2){fwd_x[419], fwd_x[420]};
  *(double2*)(fwd_rhs + 400) = (double2){fwd_x[421], fwd_x[422]};
  *(double2*)(fwd_rhs + 402) = (double2){fwd_x[423], fwd_x[424]};
  *(double2*)(fwd_rhs + 404) = (double2){fwd_x[425], 0.0};
  *(double2*)(fwd_rhs + 406) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 408) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 410) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 412) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 414) = (double2){(v318 / 0.029999999999999999), (v319 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 416) = (double2){(v320 / 0.029999999999999999), ((v324 - v318) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 418) = (double2){((v325 - v319) / 0.029999999999999999), ((v326 - v320) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 420) = (double2){((v330 - v324) / 0.029999999999999999), ((v331 - v325) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 422) = (double2){((v332 - v326) / 0.029999999999999999), ((v333 - v330) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 424) = (double2){((v334 - v331) / 0.029999999999999999), ((v335 - v332) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 426) = (double2){(-(v333 / 0.029999999999999999)), (-(v334 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 428) = (double2){(-(v335 / 0.029999999999999999)), 0.0};
  *(double2*)(fwd_rhs + 430) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 432) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 434) = (double2){0.0, fwd_x[456]};
  *(double2*)(fwd_rhs + 436) = (double2){fwd_x[457], fwd_x[458]};
  *(double2*)(fwd_rhs + 438) = (double2){fwd_x[459], fwd_x[460]};
  *(double2*)(fwd_rhs + 440) = (double2){fwd_x[461], fwd_x[462]};
  *(double2*)(fwd_rhs + 442) = (double2){fwd_x[463], fwd_x[464]};
  *(double2*)(fwd_rhs + 444) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 446) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 448) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 450) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 452) = (double2){0.0, (v339 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 454) = (double2){(v340 / 0.029999999999999999), (v341 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 456) = (double2){((v345 - v339) / 0.029999999999999999), ((v346 - v340) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 458) = (double2){((v347 - v341) / 0.029999999999999999), ((v351 - v345) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 460) = (double2){((v352 - v346) / 0.029999999999999999), ((v353 - v347) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 462) = (double2){((v354 - v351) / 0.029999999999999999), ((v355 - v352) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 464) = (double2){((v356 - v353) / 0.029999999999999999), (-(v354 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 466) = (double2){(-(v355 / 0.029999999999999999)), (-(v356 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 468) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 470) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 472) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 474) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 476) = (double2){0.0, fwd_x[498]};
  *(double2*)(fwd_rhs + 478) = (double2){fwd_x[499], fwd_x[500]};
  *(double2*)(fwd_rhs + 480) = (double2){fwd_x[501], fwd_x[502]};
  *(double2*)(fwd_rhs + 482) = (double2){fwd_x[503], fwd_x[504]};
  *(double2*)(fwd_rhs + 484) = (double2){fwd_x[505], fwd_x[506]};
  *(double2*)(fwd_rhs + 486) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 488) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 490) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 492) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 494) = (double2){0.0, (v360 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 496) = (double2){(v361 / 0.029999999999999999), (v362 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 498) = (double2){((v366 - v360) / 0.029999999999999999), ((v367 - v361) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 500) = (double2){((v368 - v362) / 0.029999999999999999), ((v373 - v366) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 502) = (double2){((v375 - v367) / 0.029999999999999999), ((v377 - v368) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 504) = (double2){(((((v369 * v386) - (v371 * v388)) - (v372 * v390)) - v373) / 0.029999999999999999), (((((v371 * v391) - (v369 * v392)) - (v372 * v393)) - v375) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 506) = (double2){(((((-(v369 * v394)) - (v371 * v395)) + (v372 * v396)) - v377) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 508) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 510) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 512) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 514) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 516) = (double2){fwd_x[537], fwd_x[538]};
  *(double2*)(fwd_rhs + 518) = (double2){fwd_x[539], fwd_x[540]};
  *(double2*)(fwd_rhs + 520) = (double2){fwd_x[541], fwd_x[542]};
  *(double2*)(fwd_rhs + 522) = (double2){fwd_x[543], fwd_x[544]};
  *(double2*)(fwd_rhs + 524) = (double2){fwd_x[545], 0.0};
  *(double2*)(fwd_rhs + 526) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 528) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 530) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 532) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 534) = (double2){(v400 / 0.029999999999999999), (v401 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 536) = (double2){(v402 / 0.029999999999999999), ((v406 - v400) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 538) = (double2){((v407 - v401) / 0.029999999999999999), ((v408 - v402) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 540) = (double2){((v412 - v406) / 0.029999999999999999), ((v413 - v407) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 542) = (double2){((v414 - v408) / 0.029999999999999999), (((((v409 * v386) - (v410 * v388)) - (v411 * v390)) - v412) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 544) = (double2){(((((v410 * v391) - (v409 * v392)) - (v411 * v393)) - v413) / 0.029999999999999999), (((((-(v409 * v394)) - (v410 * v395)) + (v411 * v396)) - v414) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 546) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 548) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 550) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 552) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 554) = (double2){0.0, fwd_x[576]};
  *(double2*)(fwd_rhs + 556) = (double2){fwd_x[577], fwd_x[578]};
  *(double2*)(fwd_rhs + 558) = (double2){fwd_x[579], fwd_x[580]};
  *(double2*)(fwd_rhs + 560) = (double2){fwd_x[581], fwd_x[582]};
  *(double2*)(fwd_rhs + 562) = (double2){fwd_x[583], fwd_x[584]};
  *(double2*)(fwd_rhs + 564) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 566) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 568) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 570) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 572) = (double2){0.0, (v418 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 574) = (double2){(v419 / 0.029999999999999999), (v420 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 576) = (double2){((v424 - v418) / 0.029999999999999999), ((v425 - v419) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 578) = (double2){((v426 - v420) / 0.029999999999999999), ((v430 - v424) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 580) = (double2){((v431 - v425) / 0.029999999999999999), ((v432 - v426) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 582) = (double2){(((((v427 * v386) - (v428 * v388)) - (v429 * v390)) - v430) / 0.029999999999999999), (((((v428 * v391) - (v427 * v392)) - (v429 * v393)) - v431) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 584) = (double2){(((((-(v427 * v394)) - (v428 * v395)) + (v429 * v396)) - v432) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 586) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 588) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 590) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 592) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 594) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 596) = (double2){0.0, fwd_x[618]};
  *(double2*)(fwd_rhs + 598) = (double2){fwd_x[619], fwd_x[620]};
  *(double2*)(fwd_rhs + 600) = (double2){fwd_x[621], fwd_x[622]};
  *(double2*)(fwd_rhs + 602) = (double2){fwd_x[623], 0.0};
  *(double2*)(fwd_rhs + 604) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 606) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 608) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 610) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 612) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 614) = (double2){0.0, (v436 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 616) = (double2){(v437 / 0.029999999999999999), (v438 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 618) = (double2){((v442 - v436) / 0.029999999999999999), ((v443 - v437) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 620) = (double2){((v444 - v438) / 0.029999999999999999), (((((v439 * v386) - (v440 * v388)) - (v441 * v390)) - v442) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 622) = (double2){(((((v440 * v391) - (v439 * v392)) - (v441 * v393)) - v443) / 0.029999999999999999), (((((-(v439 * v394)) - (v440 * v395)) + (v441 * v396)) - v444) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 624) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 626) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 628) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 630) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 632) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 634) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 636) = (double2){fwd_x[657], fwd_x[658]};
  *(double2*)(fwd_rhs + 638) = (double2){fwd_x[659], fwd_x[660]};
  *(double2*)(fwd_rhs + 640) = (double2){fwd_x[661], fwd_x[662]};
  *(double2*)(fwd_rhs + 642) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 644) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 646) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 648) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 650) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 652) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 654) = (double2){(v448 / 0.029999999999999999), (v449 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 656) = (double2){(v450 / 0.029999999999999999), ((v454 - v448) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 658) = (double2){((v455 - v449) / 0.029999999999999999), ((v456 - v450) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 660) = (double2){(((((v451 * v386) - (v452 * v388)) - (v453 * v390)) - v454) / 0.029999999999999999), (((((v452 * v391) - (v451 * v392)) - (v453 * v393)) - v455) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 662) = (double2){(((((-(v451 * v394)) - (v452 * v395)) + (v453 * v396)) - v456) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 664) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 666) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 668) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 670) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 672) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 674) = (double2){0.0, fwd_x[696]};
  *(double2*)(fwd_rhs + 676) = (double2){fwd_x[697], fwd_x[698]};
  *(double2*)(fwd_rhs + 678) = (double2){fwd_x[699], fwd_x[700]};
  *(double2*)(fwd_rhs + 680) = (double2){fwd_x[701], 0.0};
  *(double2*)(fwd_rhs + 682) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 684) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 686) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 688) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 690) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 692) = (double2){0.0, (v460 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 694) = (double2){(v461 / 0.029999999999999999), (v462 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 696) = (double2){((v466 - v460) / 0.029999999999999999), ((v467 - v461) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 698) = (double2){((v468 - v462) / 0.029999999999999999), (((((v463 * v386) - (v464 * v388)) - (v465 * v390)) - v466) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 700) = (double2){(((((v464 * v391) - (v463 * v392)) - (v465 * v393)) - v467) / 0.029999999999999999), (((((-(v463 * v394)) - (v464 * v395)) + (v465 * v396)) - v468) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 702) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 704) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 706) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 708) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 710) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 712) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 714) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 716) = (double2){0.0, fwd_x[738]};
  *(double2*)(fwd_rhs + 718) = (double2){fwd_x[739], fwd_x[740]};
  *(double2*)(fwd_rhs + 720) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 722) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 724) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 726) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 728) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 730) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 732) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 734) = (double2){0.0, (v472 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 736) = (double2){(v473 / 0.029999999999999999), (v474 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 738) = (double2){((((((v469 * v386) - (v470 * v388)) - (v471 * v390)) + (v475 * v476)) - v472) / 0.029999999999999999), ((((((v470 * v391) - (v469 * v392)) - (v471 * v393)) + (v475 * v392)) - v473) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 740) = (double2){((((((-(v469 * v394)) - (v470 * v395)) + (v471 * v396)) + (v475 * v394)) - v474) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 742) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 744) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 746) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 748) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 750) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 752) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 754) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 756) = (double2){fwd_x[777], fwd_x[778]};
  *(double2*)(fwd_rhs + 758) = (double2){fwd_x[779], 0.0};
  *(double2*)(fwd_rhs + 760) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 762) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 764) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 766) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 768) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 770) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 772) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 774) = (double2){(v480 / 0.029999999999999999), (v481 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 776) = (double2){(v482 / 0.029999999999999999), ((((((v477 * v386) - (v478 * v388)) - (v479 * v390)) + (v483 * v388)) - v480) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 778) = (double2){((((((v478 * v391) - (v477 * v392)) - (v479 * v393)) + (v483 * v484)) - v481) / 0.029999999999999999), ((((((-(v477 * v394)) - (v478 * v395)) + (v479 * v396)) + (v483 * v395)) - v482) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 780) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 782) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 784) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 786) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 788) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 790) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 792) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 794) = (double2){0.0, fwd_x[816]};
  *(double2*)(fwd_rhs + 796) = (double2){fwd_x[817], fwd_x[818]};
  *(double2*)(fwd_rhs + 798) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 800) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 802) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 804) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 806) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 808) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 810) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 812) = (double2){0.0, (v488 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 814) = (double2){(v489 / 0.029999999999999999), (v490 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 816) = (double2){((((((v485 * v386) - (v486 * v388)) - (v487 * v390)) + (v491 * v390)) - v488) / 0.029999999999999999), ((((((v486 * v391) - (v485 * v392)) - (v487 * v393)) + (v491 * v393)) - v489) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 818) = (double2){((((((-(v485 * v394)) - (v486 * v395)) + (v487 * v396)) + (v491 * v492)) - v490) / 0.029999999999999999), fwd_x[840]};
  *(double2*)(fwd_rhs + 820) = (double2){fwd_x[841], fwd_x[842]};
  *(double2*)(fwd_rhs + 822) = (double2){fwd_x[843], fwd_x[844]};
  *(double2*)(fwd_rhs + 824) = (double2){fwd_x[845], 0.0};
  *(double2*)(fwd_rhs + 826) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 828) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 830) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 832) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 834) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 836) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 838) = (double2){0.0, 0.0};
  double v775 = (v493 * v15);
  fwd_rhs[840] = ((v775 - (v493 * v32)) / 0.029999999999999999);
  double v776 = (v493 * v38);
  fwd_rhs[841] = (((-v776) - (v493 * v42)) / 0.029999999999999999);
  double v777 = (v493 * v45);
  *(double2*)(fwd_rhs + 842) = (double2){(((-v777) - (v493 * v50)) / 0.029999999999999999), (-(v775 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 844) = (double2){(v776 / 0.029999999999999999), (v777 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 846) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 848) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 850) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 852) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 854) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 856) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 858) = (double2){fwd_x[879], fwd_x[880]};
  *(double2*)(fwd_rhs + 860) = (double2){fwd_x[881], fwd_x[882]};
  *(double2*)(fwd_rhs + 862) = (double2){fwd_x[883], fwd_x[884]};
  *(double2*)(fwd_rhs + 864) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 866) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 868) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 870) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 872) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 874) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 876) = (double2){0.0, 0.0};
  fwd_rhs[878] = 0.0;
  double v778 = (v494 * v18);
  fwd_rhs[879] = (((-v778) - (v494 * v34)) / 0.029999999999999999);
  double v779 = (v494 * v37);
  fwd_rhs[880] = ((v779 - (v494 * v43)) / 0.029999999999999999);
  double v780 = (v494 * v46);
  *(double2*)(fwd_rhs + 881) = (double2){(((-v780) - (v494 * v51)) / 0.029999999999999999), (v778 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 883) = (double2){(-(v779 / 0.029999999999999999)), (v780 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 885) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 887) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 889) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 891) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 893) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 895) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 897) = (double2){fwd_x[918], fwd_x[919]};
  *(double2*)(fwd_rhs + 899) = (double2){fwd_x[920], fwd_x[921]};
  *(double2*)(fwd_rhs + 901) = (double2){fwd_x[922], fwd_x[923]};
  *(double2*)(fwd_rhs + 903) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 905) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 907) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 909) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 911) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 913) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 915) = (double2){0.0, 0.0};
  fwd_rhs[917] = 0.0;
  double v781 = (v495 * v21);
  fwd_rhs[918] = (((-v781) - (v495 * v36)) / 0.029999999999999999);
  double v782 = (v495 * v39);
  fwd_rhs[919] = (((-v782) - (v495 * v44)) / 0.029999999999999999);
  double v783 = (v495 * v47);
  *(double2*)(fwd_rhs + 920) = (double2){((v783 - (v495 * v52)) / 0.029999999999999999), (v781 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 922) = (double2){(v782 / 0.029999999999999999), (-(v783 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 924) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 926) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 928) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 930) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 932) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 934) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 936) = (double2){fwd_x[957], fwd_x[958]};
  *(double2*)(fwd_rhs + 938) = (double2){fwd_x[959], fwd_x[960]};
  *(double2*)(fwd_rhs + 940) = (double2){fwd_x[961], fwd_x[962]};
  *(double2*)(fwd_rhs + 942) = (double2){fwd_x[963], fwd_x[964]};
  *(double2*)(fwd_rhs + 944) = (double2){fwd_x[965], 0.0};
  *(double2*)(fwd_rhs + 946) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 948) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 950) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 952) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 954) = (double2){0.0, 0.0};
  fwd_rhs[956] = 0.0;
  double v784 = (v496 * v23);
  fwd_rhs[957] = (v784 / 0.029999999999999999);
  double v785 = (v496 * v38);
  fwd_rhs[958] = (v785 / 0.029999999999999999);
  double v786 = (v496 * v45);
  fwd_rhs[959] = (v786 / 0.029999999999999999);
  double v787 = (v496 * v64);
  fwd_rhs[960] = ((v787 - v784) / 0.029999999999999999);
  double v788 = (v496 * v71);
  fwd_rhs[961] = (((-v788) - v785) / 0.029999999999999999);
  double v789 = (v496 * v74);
  *(double2*)(fwd_rhs + 962) = (double2){(((-v789) - v786) / 0.029999999999999999), (-(v787 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 964) = (double2){(v788 / 0.029999999999999999), (v789 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 966) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 968) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 970) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 972) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 974) = (double2){0.0, fwd_x[996]};
  *(double2*)(fwd_rhs + 976) = (double2){fwd_x[997], fwd_x[998]};
  *(double2*)(fwd_rhs + 978) = (double2){fwd_x[999], fwd_x[1000]};
  *(double2*)(fwd_rhs + 980) = (double2){fwd_x[1001], fwd_x[1002]};
  *(double2*)(fwd_rhs + 982) = (double2){fwd_x[1003], fwd_x[1004]};
  *(double2*)(fwd_rhs + 984) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 986) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 988) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 990) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 992) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 994) = (double2){0.0, 0.0};
  double v790 = (v497 * v18);
  fwd_rhs[996] = (v790 / 0.029999999999999999);
  double v791 = (v497 * v40);
  fwd_rhs[997] = (v791 / 0.029999999999999999);
  double v792 = (v497 * v46);
  fwd_rhs[998] = (v792 / 0.029999999999999999);
  double v793 = (v497 * v66);
  fwd_rhs[999] = (((-v793) - v790) / 0.029999999999999999);
  double v794 = (v497 * v70);
  fwd_rhs[1000] = ((v794 - v791) / 0.029999999999999999);
  double v795 = (v497 * v75);
  *(double2*)(fwd_rhs + 1001) = (double2){(((-v795) - v792) / 0.029999999999999999), (v793 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1003) = (double2){(-(v794 / 0.029999999999999999)), (v795 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1005) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1007) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1009) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1011) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1013) = (double2){0.0, fwd_x[1035]};
  *(double2*)(fwd_rhs + 1015) = (double2){fwd_x[1036], fwd_x[1037]};
  *(double2*)(fwd_rhs + 1017) = (double2){fwd_x[1038], fwd_x[1039]};
  *(double2*)(fwd_rhs + 1019) = (double2){fwd_x[1040], fwd_x[1041]};
  *(double2*)(fwd_rhs + 1021) = (double2){fwd_x[1042], fwd_x[1043]};
  *(double2*)(fwd_rhs + 1023) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1025) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1027) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1029) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1031) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1033) = (double2){0.0, 0.0};
  double v796 = (v498 * v21);
  fwd_rhs[1035] = (v796 / 0.029999999999999999);
  double v797 = (v498 * v39);
  fwd_rhs[1036] = (v797 / 0.029999999999999999);
  double v798 = (v498 * v48);
  fwd_rhs[1037] = (v798 / 0.029999999999999999);
  double v799 = (v498 * v68);
  fwd_rhs[1038] = (((-v799) - v796) / 0.029999999999999999);
  double v800 = (v498 * v72);
  fwd_rhs[1039] = (((-v800) - v797) / 0.029999999999999999);
  double v801 = (v498 * v76);
  *(double2*)(fwd_rhs + 1040) = (double2){((v801 - v798) / 0.029999999999999999), (v799 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1042) = (double2){(v800 / 0.029999999999999999), (-(v801 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1044) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1046) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1048) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1050) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1052) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1054) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1056) = (double2){fwd_x[1077], fwd_x[1078]};
  *(double2*)(fwd_rhs + 1058) = (double2){fwd_x[1079], fwd_x[1080]};
  *(double2*)(fwd_rhs + 1060) = (double2){fwd_x[1081], fwd_x[1082]};
  *(double2*)(fwd_rhs + 1062) = (double2){fwd_x[1083], fwd_x[1084]};
  *(double2*)(fwd_rhs + 1064) = (double2){fwd_x[1085], 0.0};
  *(double2*)(fwd_rhs + 1066) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1068) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1070) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1072) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1074) = (double2){0.0, 0.0};
  fwd_rhs[1076] = 0.0;
  double v802 = (v499 * v112);
  fwd_rhs[1077] = (v802 / 0.029999999999999999);
  double v803 = (v499 * v71);
  fwd_rhs[1078] = (v803 / 0.029999999999999999);
  double v804 = (v499 * v74);
  fwd_rhs[1079] = (v804 / 0.029999999999999999);
  double v805 = (v499 * v131);
  fwd_rhs[1080] = ((v805 - v802) / 0.029999999999999999);
  double v806 = (v499 * v138);
  fwd_rhs[1081] = (((-v806) - v803) / 0.029999999999999999);
  double v807 = (v499 * v141);
  *(double2*)(fwd_rhs + 1082) = (double2){(((-v807) - v804) / 0.029999999999999999), (-(v805 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1084) = (double2){(v806 / 0.029999999999999999), (v807 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1086) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1088) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1090) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1092) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1094) = (double2){0.0, fwd_x[1116]};
  *(double2*)(fwd_rhs + 1096) = (double2){fwd_x[1117], fwd_x[1118]};
  *(double2*)(fwd_rhs + 1098) = (double2){fwd_x[1119], fwd_x[1120]};
  *(double2*)(fwd_rhs + 1100) = (double2){fwd_x[1121], fwd_x[1122]};
  *(double2*)(fwd_rhs + 1102) = (double2){fwd_x[1123], fwd_x[1124]};
  *(double2*)(fwd_rhs + 1104) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1106) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1108) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1110) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1112) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1114) = (double2){0.0, 0.0};
  double v808 = (v500 * v66);
  fwd_rhs[1116] = (v808 / 0.029999999999999999);
  double v809 = (v500 * v116);
  fwd_rhs[1117] = (v809 / 0.029999999999999999);
  double v810 = (v500 * v75);
  fwd_rhs[1118] = (v810 / 0.029999999999999999);
  double v811 = (v500 * v133);
  fwd_rhs[1119] = (((-v811) - v808) / 0.029999999999999999);
  double v812 = (v500 * v137);
  fwd_rhs[1120] = ((v812 - v809) / 0.029999999999999999);
  double v813 = (v500 * v142);
  *(double2*)(fwd_rhs + 1121) = (double2){(((-v813) - v810) / 0.029999999999999999), (v811 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1123) = (double2){(-(v812 / 0.029999999999999999)), (v813 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1125) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1127) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1129) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1131) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1133) = (double2){0.0, fwd_x[1155]};
  *(double2*)(fwd_rhs + 1135) = (double2){fwd_x[1156], fwd_x[1157]};
  *(double2*)(fwd_rhs + 1137) = (double2){fwd_x[1158], fwd_x[1159]};
  *(double2*)(fwd_rhs + 1139) = (double2){fwd_x[1160], fwd_x[1161]};
  *(double2*)(fwd_rhs + 1141) = (double2){fwd_x[1162], fwd_x[1163]};
  *(double2*)(fwd_rhs + 1143) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1145) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1147) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1149) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1151) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1153) = (double2){0.0, 0.0};
  double v814 = (v501 * v68);
  fwd_rhs[1155] = (v814 / 0.029999999999999999);
  double v815 = (v501 * v72);
  fwd_rhs[1156] = (v815 / 0.029999999999999999);
  double v816 = (v501 * v118);
  fwd_rhs[1157] = (v816 / 0.029999999999999999);
  double v817 = (v501 * v135);
  fwd_rhs[1158] = (((-v817) - v814) / 0.029999999999999999);
  double v818 = (v501 * v139);
  fwd_rhs[1159] = (((-v818) - v815) / 0.029999999999999999);
  double v819 = (v501 * v143);
  *(double2*)(fwd_rhs + 1160) = (double2){((v819 - v816) / 0.029999999999999999), (v817 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1162) = (double2){(v818 / 0.029999999999999999), (-(v819 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1164) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1166) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1168) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1170) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1172) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1174) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1176) = (double2){fwd_x[1197], fwd_x[1198]};
  *(double2*)(fwd_rhs + 1178) = (double2){fwd_x[1199], fwd_x[1200]};
  *(double2*)(fwd_rhs + 1180) = (double2){fwd_x[1201], fwd_x[1202]};
  *(double2*)(fwd_rhs + 1182) = (double2){fwd_x[1203], fwd_x[1204]};
  *(double2*)(fwd_rhs + 1184) = (double2){fwd_x[1205], 0.0};
  *(double2*)(fwd_rhs + 1186) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1188) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1190) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1192) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1194) = (double2){0.0, 0.0};
  fwd_rhs[1196] = 0.0;
  double v820 = (v502 * v194);
  fwd_rhs[1197] = (v820 / 0.029999999999999999);
  double v821 = (v502 * v138);
  fwd_rhs[1198] = (v821 / 0.029999999999999999);
  double v822 = (v502 * v141);
  fwd_rhs[1199] = (v822 / 0.029999999999999999);
  double v823 = (v502 * v213);
  fwd_rhs[1200] = ((v823 - v820) / 0.029999999999999999);
  double v824 = (v502 * v220);
  fwd_rhs[1201] = (((-v824) - v821) / 0.029999999999999999);
  double v825 = (v502 * v223);
  *(double2*)(fwd_rhs + 1202) = (double2){(((-v825) - v822) / 0.029999999999999999), (-(v823 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1204) = (double2){(v824 / 0.029999999999999999), (v825 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1206) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1208) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1210) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1212) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1214) = (double2){0.0, fwd_x[1236]};
  *(double2*)(fwd_rhs + 1216) = (double2){fwd_x[1237], fwd_x[1238]};
  *(double2*)(fwd_rhs + 1218) = (double2){fwd_x[1239], fwd_x[1240]};
  *(double2*)(fwd_rhs + 1220) = (double2){fwd_x[1241], fwd_x[1242]};
  *(double2*)(fwd_rhs + 1222) = (double2){fwd_x[1243], fwd_x[1244]};
  *(double2*)(fwd_rhs + 1224) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1226) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1228) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1230) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1232) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1234) = (double2){0.0, 0.0};
  double v826 = (v503 * v133);
  fwd_rhs[1236] = (v826 / 0.029999999999999999);
  double v827 = (v503 * v198);
  fwd_rhs[1237] = (v827 / 0.029999999999999999);
  double v828 = (v503 * v142);
  fwd_rhs[1238] = (v828 / 0.029999999999999999);
  double v829 = (v503 * v215);
  fwd_rhs[1239] = (((-v829) - v826) / 0.029999999999999999);
  double v830 = (v503 * v219);
  fwd_rhs[1240] = ((v830 - v827) / 0.029999999999999999);
  double v831 = (v503 * v224);
  *(double2*)(fwd_rhs + 1241) = (double2){(((-v831) - v828) / 0.029999999999999999), (v829 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1243) = (double2){(-(v830 / 0.029999999999999999)), (v831 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1245) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1247) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1249) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1251) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1253) = (double2){0.0, fwd_x[1275]};
  *(double2*)(fwd_rhs + 1255) = (double2){fwd_x[1276], fwd_x[1277]};
  *(double2*)(fwd_rhs + 1257) = (double2){fwd_x[1278], fwd_x[1279]};
  *(double2*)(fwd_rhs + 1259) = (double2){fwd_x[1280], fwd_x[1281]};
  *(double2*)(fwd_rhs + 1261) = (double2){fwd_x[1282], fwd_x[1283]};
  *(double2*)(fwd_rhs + 1263) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1265) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1267) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1269) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1271) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1273) = (double2){0.0, 0.0};
  double v832 = (v504 * v135);
  fwd_rhs[1275] = (v832 / 0.029999999999999999);
  double v833 = (v504 * v139);
  fwd_rhs[1276] = (v833 / 0.029999999999999999);
  double v834 = (v504 * v200);
  fwd_rhs[1277] = (v834 / 0.029999999999999999);
  double v835 = (v504 * v217);
  fwd_rhs[1278] = (((-v835) - v832) / 0.029999999999999999);
  double v836 = (v504 * v221);
  fwd_rhs[1279] = (((-v836) - v833) / 0.029999999999999999);
  double v837 = (v504 * v225);
  *(double2*)(fwd_rhs + 1280) = (double2){((v837 - v834) / 0.029999999999999999), (v835 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1282) = (double2){(v836 / 0.029999999999999999), (-(v837 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1284) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1286) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1288) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1290) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1292) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1294) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1296) = (double2){fwd_x[1317], fwd_x[1318]};
  *(double2*)(fwd_rhs + 1298) = (double2){fwd_x[1319], fwd_x[1320]};
  *(double2*)(fwd_rhs + 1300) = (double2){fwd_x[1321], fwd_x[1322]};
  *(double2*)(fwd_rhs + 1302) = (double2){fwd_x[1323], fwd_x[1324]};
  *(double2*)(fwd_rhs + 1304) = (double2){fwd_x[1325], 0.0};
  *(double2*)(fwd_rhs + 1306) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1308) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1310) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1312) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1314) = (double2){0.0, 0.0};
  fwd_rhs[1316] = 0.0;
  double v838 = (v505 * v282);
  fwd_rhs[1317] = (v838 / 0.029999999999999999);
  double v839 = (v505 * v220);
  fwd_rhs[1318] = (v839 / 0.029999999999999999);
  double v840 = (v505 * v223);
  fwd_rhs[1319] = (v840 / 0.029999999999999999);
  double v841 = (v505 * v301);
  fwd_rhs[1320] = ((v841 - v838) / 0.029999999999999999);
  double v842 = (v505 * v308);
  fwd_rhs[1321] = (((-v842) - v839) / 0.029999999999999999);
  double v843 = (v505 * v311);
  *(double2*)(fwd_rhs + 1322) = (double2){(((-v843) - v840) / 0.029999999999999999), (-(v841 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1324) = (double2){(v842 / 0.029999999999999999), (v843 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1326) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1328) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1330) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1332) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1334) = (double2){0.0, fwd_x[1356]};
  *(double2*)(fwd_rhs + 1336) = (double2){fwd_x[1357], fwd_x[1358]};
  *(double2*)(fwd_rhs + 1338) = (double2){fwd_x[1359], fwd_x[1360]};
  *(double2*)(fwd_rhs + 1340) = (double2){fwd_x[1361], fwd_x[1362]};
  *(double2*)(fwd_rhs + 1342) = (double2){fwd_x[1363], fwd_x[1364]};
  *(double2*)(fwd_rhs + 1344) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1346) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1348) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1350) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1352) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1354) = (double2){0.0, 0.0};
  double v844 = (v506 * v215);
  fwd_rhs[1356] = (v844 / 0.029999999999999999);
  double v845 = (v506 * v286);
  fwd_rhs[1357] = (v845 / 0.029999999999999999);
  double v846 = (v506 * v224);
  fwd_rhs[1358] = (v846 / 0.029999999999999999);
  double v847 = (v506 * v303);
  fwd_rhs[1359] = (((-v847) - v844) / 0.029999999999999999);
  double v848 = (v506 * v307);
  fwd_rhs[1360] = ((v848 - v845) / 0.029999999999999999);
  double v849 = (v506 * v312);
  *(double2*)(fwd_rhs + 1361) = (double2){(((-v849) - v846) / 0.029999999999999999), (v847 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1363) = (double2){(-(v848 / 0.029999999999999999)), (v849 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1365) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1367) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1369) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1371) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1373) = (double2){0.0, fwd_x[1395]};
  *(double2*)(fwd_rhs + 1375) = (double2){fwd_x[1396], fwd_x[1397]};
  *(double2*)(fwd_rhs + 1377) = (double2){fwd_x[1398], fwd_x[1399]};
  *(double2*)(fwd_rhs + 1379) = (double2){fwd_x[1400], fwd_x[1401]};
  *(double2*)(fwd_rhs + 1381) = (double2){fwd_x[1402], fwd_x[1403]};
  *(double2*)(fwd_rhs + 1383) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1385) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1387) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1389) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1391) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1393) = (double2){0.0, 0.0};
  double v850 = (v507 * v217);
  fwd_rhs[1395] = (v850 / 0.029999999999999999);
  double v851 = (v507 * v221);
  fwd_rhs[1396] = (v851 / 0.029999999999999999);
  double v852 = (v507 * v288);
  fwd_rhs[1397] = (v852 / 0.029999999999999999);
  double v853 = (v507 * v305);
  fwd_rhs[1398] = (((-v853) - v850) / 0.029999999999999999);
  double v854 = (v507 * v309);
  fwd_rhs[1399] = (((-v854) - v851) / 0.029999999999999999);
  double v855 = (v507 * v313);
  *(double2*)(fwd_rhs + 1400) = (double2){((v855 - v852) / 0.029999999999999999), (v853 / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1402) = (double2){(v854 / 0.029999999999999999), (-(v855 / 0.029999999999999999))};
  *(double2*)(fwd_rhs + 1404) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1406) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1408) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1410) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1412) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1414) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1416) = (double2){fwd_x[1437], fwd_x[1438]};
  *(double2*)(fwd_rhs + 1418) = (double2){fwd_x[1439], fwd_x[1440]};
  *(double2*)(fwd_rhs + 1420) = (double2){fwd_x[1441], fwd_x[1442]};
  *(double2*)(fwd_rhs + 1422) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1424) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1426) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1428) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1430) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1432) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1434) = (double2){0.0, 0.0};
  fwd_rhs[1436] = 0.0;
  double v856 = (v508 * v370);
  fwd_rhs[1437] = (v856 / 0.029999999999999999);
  double v857 = (v508 * v308);
  fwd_rhs[1438] = (v857 / 0.029999999999999999);
  double v858 = (v508 * v311);
  *(double2*)(fwd_rhs + 1439) = (double2){(v858 / 0.029999999999999999), (((v508 * v386) - v856) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1441) = (double2){(((-(v508 * v392)) - v857) / 0.029999999999999999), (((-(v508 * v394)) - v858) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1443) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1445) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1447) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1449) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1451) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1453) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1455) = (double2){fwd_x[1476], fwd_x[1477]};
  *(double2*)(fwd_rhs + 1457) = (double2){fwd_x[1478], fwd_x[1479]};
  *(double2*)(fwd_rhs + 1459) = (double2){fwd_x[1480], fwd_x[1481]};
  *(double2*)(fwd_rhs + 1461) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1463) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1465) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1467) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1469) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1471) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1473) = (double2){0.0, 0.0};
  fwd_rhs[1475] = 0.0;
  double v859 = (v509 * v303);
  fwd_rhs[1476] = (v859 / 0.029999999999999999);
  double v860 = (v509 * v374);
  fwd_rhs[1477] = (v860 / 0.029999999999999999);
  double v861 = (v509 * v312);
  *(double2*)(fwd_rhs + 1478) = (double2){(v861 / 0.029999999999999999), (((-(v509 * v388)) - v859) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1480) = (double2){(((v509 * v391) - v860) / 0.029999999999999999), (((-(v509 * v395)) - v861) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1482) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1484) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1486) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1488) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1490) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1492) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1494) = (double2){fwd_x[1515], fwd_x[1516]};
  *(double2*)(fwd_rhs + 1496) = (double2){fwd_x[1517], fwd_x[1518]};
  *(double2*)(fwd_rhs + 1498) = (double2){fwd_x[1519], fwd_x[1520]};
  *(double2*)(fwd_rhs + 1500) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1502) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1504) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1506) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1508) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1510) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1512) = (double2){0.0, 0.0};
  fwd_rhs[1514] = 0.0;
  double v862 = (v510 * v305);
  fwd_rhs[1515] = (v862 / 0.029999999999999999);
  double v863 = (v510 * v309);
  fwd_rhs[1516] = (v863 / 0.029999999999999999);
  double v864 = (v510 * v376);
  *(double2*)(fwd_rhs + 1517) = (double2){(v864 / 0.029999999999999999), (((-(v510 * v390)) - v862) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1519) = (double2){(((-(v510 * v393)) - v863) / 0.029999999999999999), (((v510 * v396) - v864) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1521) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1523) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1525) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1527) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1529) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1531) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1533) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1535) = (double2){0.0, fwd_x[1557]};
  *(double2*)(fwd_rhs + 1537) = (double2){fwd_x[1558], fwd_x[1559]};
  *(double2*)(fwd_rhs + 1539) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1541) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1543) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1545) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1547) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1549) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1551) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1553) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1555) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1557) = (double2){((v511 * v476) / 0.029999999999999999), ((v511 * v392) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1559) = (double2){((v511 * v394) / 0.029999999999999999), 0.0};
  *(double2*)(fwd_rhs + 1561) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1563) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1565) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1567) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1569) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1571) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1573) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1575) = (double2){fwd_x[1596], fwd_x[1597]};
  *(double2*)(fwd_rhs + 1577) = (double2){fwd_x[1598], 0.0};
  *(double2*)(fwd_rhs + 1579) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1581) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1583) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1585) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1587) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1589) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1591) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1593) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1595) = (double2){0.0, ((v512 * v388) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1597) = (double2){((v512 * v484) / 0.029999999999999999), ((v512 * v395) / 0.029999999999999999)};
  *(double2*)(fwd_rhs + 1599) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1601) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1603) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1605) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1607) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1609) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1611) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1613) = (double2){0.0, fwd_x[1635]};
  *(double2*)(fwd_rhs + 1615) = (double2){fwd_x[1636], fwd_x[1637]};
  *(double2*)(fwd_rhs + 1617) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1619) = (double2){1.0, 0.0};
  *(double2*)(fwd_rhs + 1621) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1623) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1625) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1627) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1629) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1631) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1633) = (double2){0.0, 0.0};
  *(double2*)(fwd_rhs + 1635) = (double2){((v513 * v390) / 0.029999999999999999), ((v513 * v393) / 0.029999999999999999)};
  fwd_rhs[1637] = ((v513 * v492) / 0.029999999999999999);
}

static __attribute__((noinline)) void force_adj_3b380608b7_fwd_pack_f435769919_support_raw(const double* left, const double* right, const double* lam_force, double* fwd) {
  double v0 = lam_force[0];
  double v1 = (right[0] - left[0]);
  double v2 = lam_force[1];
  double v3 = (right[1] - left[1]);
  double v4 = lam_force[2];
  double v5 = (right[2] - left[2]);
  double v6 = ((((v0 * v1) + (v2 * v3)) + (v4 * v5)) * 1.6000000000000001);
  double v7 = sqrt((((v1 * v1) + (v3 * v3)) + (v5 * v5)));
  double v8 = (0.0054999999999999997 / v7);
  double v9 = (0.5 / v7);
  double v10 = (v9 * (2.0 * v1));
  double v11 = ((v8 * v10) / v7);
  double v12 = ((v0 * 1.6000000000000001) * v8);
  double v13 = ((v6 * v8) / v7);
  double v14 = (v13 * ((v9 * v10) / v7));
  double v865 = (v13 * v10);
  double v866 = (v6 * v11);
  double v15 = (((((v866 - v12) + v865) / v7) * v9) + v14);
  double v16 = (v13 * v9);
  double v17 = (1.6000000000000001 * v11);
  double v867 = (v0 * v17);
  double v18 = ((2.0 * ((v15 * v1) - v16)) - v867);
  double v868 = (v2 * v17);
  double v19 = ((2.0 * (v15 * v3)) - v868);
  double v869 = (v4 * v17);
  double v20 = ((2.0 * (v15 * v5)) - v869);
  double v21 = (v9 * (2.0 * v3));
  double v22 = ((v8 * v21) / v7);
  double v23 = ((v2 * 1.6000000000000001) * v8);
  double v24 = (v13 * ((v9 * v21) / v7));
  double v870 = (v13 * v21);
  double v871 = (v6 * v22);
  double v25 = (((((v871 - v23) + v870) / v7) * v9) + v24);
  double v26 = (1.6000000000000001 * v22);
  double v872 = (v0 * v26);
  double v27 = ((2.0 * (v25 * v1)) - v872);
  double v873 = (v2 * v26);
  double v28 = ((2.0 * ((v25 * v3) - v16)) - v873);
  double v874 = (v4 * v26);
  double v29 = ((2.0 * (v25 * v5)) - v874);
  double v30 = (v9 * (2.0 * v5));
  double v31 = ((v8 * v30) / v7);
  double v32 = ((v4 * 1.6000000000000001) * v8);
  double v33 = (v13 * ((v9 * v30) / v7));
  double v875 = (v13 * v30);
  double v876 = (v6 * v31);
  double v34 = (((((v876 - v32) + v875) / v7) * v9) + v33);
  double v35 = (1.6000000000000001 * v31);
  double v877 = (v0 * v35);
  double v36 = ((2.0 * (v34 * v1)) - v877);
  double v878 = (v2 * v35);
  double v37 = ((2.0 * (v34 * v3)) - v878);
  double v879 = (v4 * v35);
  double v38 = ((2.0 * ((v34 * v5) - v16)) - v879);
  double v39 = (((((v12 - v866) - v865) / v7) * v9) - v14);
  double v40 = (v867 + (2.0 * ((v39 * v1) + v16)));
  double v41 = (v868 + (2.0 * (v39 * v3)));
  double v42 = (v869 + (2.0 * (v39 * v5)));
  double v43 = (((((v23 - v871) - v870) / v7) * v9) - v24);
  double v44 = (v872 + (2.0 * (v43 * v1)));
  double v45 = (v873 + (2.0 * ((v43 * v3) + v16)));
  double v46 = (v874 + (2.0 * (v43 * v5)));
  double v47 = (((((v32 - v876) - v875) / v7) * v9) - v33);
  double v48 = (v877 + (2.0 * (v47 * v1)));
  double v49 = (v878 + (2.0 * (v47 * v3)));
  double v50 = (v879 + (2.0 * ((v47 * v5) + v16)));
  *(double2*)(fwd) = (double2){(-v18), (-v19)};
  *(double2*)(fwd + 2) = (double2){(-v20), v18};
  *(double2*)(fwd + 4) = (double2){v19, v20};
  *(double2*)(fwd + 6) = (double2){(-v27), (-v28)};
  *(double2*)(fwd + 8) = (double2){(-v29), v27};
  *(double2*)(fwd + 10) = (double2){v28, v29};
  *(double2*)(fwd + 12) = (double2){(-v36), (-v37)};
  *(double2*)(fwd + 14) = (double2){(-v38), v36};
  *(double2*)(fwd + 16) = (double2){v37, v38};
  *(double2*)(fwd + 18) = (double2){(-v40), (-v41)};
  *(double2*)(fwd + 20) = (double2){(-v42), v40};
  *(double2*)(fwd + 22) = (double2){v41, v42};
  *(double2*)(fwd + 24) = (double2){(-v44), (-v45)};
  *(double2*)(fwd + 26) = (double2){(-v46), v44};
  *(double2*)(fwd + 28) = (double2){v45, v46};
  *(double2*)(fwd + 30) = (double2){(-v48), (-v49)};
  *(double2*)(fwd + 32) = (double2){(-v50), v48};
  *(double2*)(fwd + 34) = (double2){v49, v50};
}

static inline void force_adj_3b380608b7_support_raw(const double* left, const double* right, const double* lam_force, double* adj_force) {
  double v0 = lam_force[0];
  double v1 = (right[0] - left[0]);
  double v2 = (right[1] - left[1]);
  double v3 = (right[2] - left[2]);
  double v4 = sqrt((((v1 * v1) + (v2 * v2)) + (v3 * v3)));
  double v5 = (0.0054999999999999997 / v4);
  double v6 = (1.6000000000000001 * (1.0 - v5));
  double v7 = lam_force[1];
  double v8 = lam_force[2];
  double v9 = (((((((v0 * v1) + (v7 * v2)) + (v8 * v3)) * 1.6000000000000001) * v5) / v4) * (0.5 / v4));
  double v10 = ((v0 * v6) + (2.0 * (v9 * v1)));
  double v11 = ((v7 * v6) + (2.0 * (v9 * v2)));
  double v12 = ((v8 * v6) + (2.0 * (v9 * v3)));
  *(double2*)(adj_force) = (double2){(-v10), (-v11)};
  *(double2*)(adj_force + 2) = (double2){(-v12), v10};
  *(double2*)(adj_force + 4) = (double2){v11, v12};
}

static __attribute__((noinline)) void force_adj_3b380608b7_fwd_pack_cf6acb5575_support_raw(const double* left, const double* right, const double* lam_force, double* fwd) {
  double v0 = lam_force[0];
  double v1 = (right[0] - left[0]);
  double v2 = lam_force[1];
  double v3 = (right[1] - left[1]);
  double v4 = lam_force[2];
  double v5 = (right[2] - left[2]);
  double v6 = ((((v0 * v1) + (v2 * v3)) + (v4 * v5)) * 1.6000000000000001);
  double v7 = sqrt((((v1 * v1) + (v3 * v3)) + (v5 * v5)));
  double v8 = (0.0054999999999999997 / v7);
  double v9 = (0.5 / v7);
  double v10 = (v9 * (2.0 * v1));
  double v11 = ((v8 * v10) / v7);
  double v12 = ((v0 * 1.6000000000000001) * v8);
  double v13 = ((v6 * v8) / v7);
  double v14 = (v13 * ((v9 * v10) / v7));
  double v880 = (v13 * v10);
  double v881 = (v6 * v11);
  double v15 = (((((v881 - v12) + v880) / v7) * v9) + v14);
  double v16 = (v13 * v9);
  double v17 = (1.6000000000000001 * v11);
  double v882 = (v0 * v17);
  double v18 = ((2.0 * ((v15 * v1) - v16)) - v882);
  double v883 = (v2 * v17);
  double v19 = ((2.0 * (v15 * v3)) - v883);
  double v884 = (v4 * v17);
  double v20 = ((2.0 * (v15 * v5)) - v884);
  double v21 = (v9 * (2.0 * v3));
  double v22 = ((v8 * v21) / v7);
  double v23 = ((v2 * 1.6000000000000001) * v8);
  double v24 = (v13 * ((v9 * v21) / v7));
  double v885 = (v13 * v21);
  double v886 = (v6 * v22);
  double v25 = (((((v886 - v23) + v885) / v7) * v9) + v24);
  double v26 = (1.6000000000000001 * v22);
  double v887 = (v0 * v26);
  double v27 = ((2.0 * (v25 * v1)) - v887);
  double v888 = (v2 * v26);
  double v28 = ((2.0 * ((v25 * v3) - v16)) - v888);
  double v889 = (v4 * v26);
  double v29 = ((2.0 * (v25 * v5)) - v889);
  double v30 = (v9 * (2.0 * v5));
  double v31 = ((v8 * v30) / v7);
  double v32 = ((v4 * 1.6000000000000001) * v8);
  double v33 = (v13 * ((v9 * v30) / v7));
  double v890 = (v13 * v30);
  double v891 = (v6 * v31);
  double v34 = (((((v891 - v32) + v890) / v7) * v9) + v33);
  double v35 = (1.6000000000000001 * v31);
  double v892 = (v0 * v35);
  double v36 = ((2.0 * (v34 * v1)) - v892);
  double v893 = (v2 * v35);
  double v37 = ((2.0 * (v34 * v3)) - v893);
  double v894 = (v4 * v35);
  double v38 = ((2.0 * ((v34 * v5) - v16)) - v894);
  double v39 = (((((v12 - v881) - v880) / v7) * v9) - v14);
  double v40 = (v882 + (2.0 * ((v39 * v1) + v16)));
  double v41 = (v883 + (2.0 * (v39 * v3)));
  double v42 = (v884 + (2.0 * (v39 * v5)));
  double v43 = (((((v23 - v886) - v885) / v7) * v9) - v24);
  double v44 = (v887 + (2.0 * (v43 * v1)));
  double v45 = (v888 + (2.0 * ((v43 * v3) + v16)));
  double v46 = (v889 + (2.0 * (v43 * v5)));
  double v47 = (((((v32 - v891) - v890) / v7) * v9) - v33);
  double v48 = (v892 + (2.0 * (v47 * v1)));
  double v49 = (v893 + (2.0 * (v47 * v3)));
  double v50 = (v894 + (2.0 * ((v47 * v5) + v16)));
  double v51 = (1.6000000000000001 * (1.0 - v8));
  double v52 = ((((v1 * 1.6000000000000001) * v8) / v7) * v9);
  double v53 = (v51 + (2.0 * (v52 * v1)));
  double v54 = (2.0 * (v52 * v3));
  double v55 = (2.0 * (v52 * v5));
  double v56 = ((((v3 * 1.6000000000000001) * v8) / v7) * v9);
  double v57 = (2.0 * (v56 * v1));
  double v58 = (v51 + (2.0 * (v56 * v3)));
  double v59 = (2.0 * (v56 * v5));
  double v60 = ((((v5 * 1.6000000000000001) * v8) / v7) * v9);
  double v61 = (2.0 * (v60 * v1));
  double v62 = (2.0 * (v60 * v3));
  double v63 = (v51 + (2.0 * (v60 * v5)));
  *(double2*)(fwd) = (double2){(-v18), (-v19)};
  *(double2*)(fwd + 2) = (double2){(-v20), v18};
  *(double2*)(fwd + 4) = (double2){v19, v20};
  *(double2*)(fwd + 6) = (double2){(-v27), (-v28)};
  *(double2*)(fwd + 8) = (double2){(-v29), v27};
  *(double2*)(fwd + 10) = (double2){v28, v29};
  *(double2*)(fwd + 12) = (double2){(-v36), (-v37)};
  *(double2*)(fwd + 14) = (double2){(-v38), v36};
  *(double2*)(fwd + 16) = (double2){v37, v38};
  *(double2*)(fwd + 18) = (double2){(-v40), (-v41)};
  *(double2*)(fwd + 20) = (double2){(-v42), v40};
  *(double2*)(fwd + 22) = (double2){v41, v42};
  *(double2*)(fwd + 24) = (double2){(-v44), (-v45)};
  *(double2*)(fwd + 26) = (double2){(-v46), v44};
  *(double2*)(fwd + 28) = (double2){v45, v46};
  *(double2*)(fwd + 30) = (double2){(-v48), (-v49)};
  *(double2*)(fwd + 32) = (double2){(-v50), v48};
  *(double2*)(fwd + 34) = (double2){v49, v50};
  *(double2*)(fwd + 36) = (double2){(-v53), (-v54)};
  *(double2*)(fwd + 38) = (double2){(-v55), v53};
  *(double2*)(fwd + 40) = (double2){v54, v55};
  *(double2*)(fwd + 42) = (double2){(-v57), (-v58)};
  *(double2*)(fwd + 44) = (double2){(-v59), v57};
  *(double2*)(fwd + 46) = (double2){v58, v59};
  *(double2*)(fwd + 48) = (double2){(-v61), (-v62)};
  *(double2*)(fwd + 50) = (double2){(-v63), v61};
  *(double2*)(fwd + 52) = (double2){v62, v63};
}

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const double* s0, double* t122) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 2.0;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec_st(&t122[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, const double* lam_f, double* t150) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = lam_f[0];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&t150[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, const uint8_t* k152, double* s0, const double* t150, int64_t i_t151_blk, int64_t i_t151_dir) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = ((i_t151_blk * 8) + ((i + k) < 7 ? (i + k) : 7));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&t150[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = t150[v0[k]];
  lanes_8_8_8_8_vec_i64 kb;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) kb[k] = ((i + k) < 7 ? (i + k) : 7);
  lanes_8_8_8_8_vec_i64 kw = (lanes_8_8_8_8_vec_i64){} + (int64_t)(k152[((i_t151_dir * 3) + i_t151_blk)]);
  lanes_8_8_8_8_vec_i64 kh = ((kw >> kb) & 1) == 1;
  lanes_8_8_8_8_vec_st(&s0[(((i_t151_dir * 18) + v0[0])) + 0], ((lanes_8_8_8_8_vec)(((lanes_8_8_8_8_vec_i64)l) & kh)), n);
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
static inline void paper_M6_N25_stages_stage_hess_hoist_1_raw(const double* lam_f, double* t119, double* t122, double* t150, double* t155, double* t159) {
  double s0[756];
  static const uint8_t k121[42] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4};
  static const uint8_t k152[126] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 4, 0, 0, 8, 0, 0, 16, 0, 0, 32, 0, 0, 64, 0, 0, 128, 0, 0, 0, 1, 0, 0, 2, 0, 0, 4, 0, 0, 8, 0, 0, 16, 0, 0, 32, 0, 0, 64, 0, 0, 128, 0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  double s1[756];
  double s2[126];
  static const uint8_t k157[42] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  s0[0] = (lam_f[0] * 0.01);
  for (long long i_t119 = 0; i_t119 < 3; ++i_t119) {
    t119[i_t119] = s0[0];
  }
  for (long long i_t120_dir = 0; i_t120_dir < 42; ++i_t120_dir) {
    for (long long i_t120_tail = 0; i_t120_tail < 3; ++i_t120_tail) {
      s0[((i_t120_dir * 3) + i_t120_tail)] = (((((int64_t)(k121[i_t120_dir])) >> (i_t120_tail)) & 1) ? t119[i_t120_tail] : 0.0);
    }
  }
  for (long long i_t122_start = 0; i_t122_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t122_start += SCALY_WIDTH_8_8_8_8) {
    lanes_1(i_t122_start, SCALY_WIDTH_8_8_8_8, s0, t122);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_1(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s0, t122);
#endif
  for (long long i_t150_start = 0; i_t150_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t150_start += SCALY_WIDTH_8_8_8_8) {
    lanes_2(i_t150_start, SCALY_WIDTH_8_8_8_8, lam_f, t150);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_2(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, lam_f, t150);
#endif
  for (long long i_t151_dir = 0; i_t151_dir < 42; ++i_t151_dir) {
    for (long long i_t151_blk = 0; i_t151_blk < 2; ++i_t151_blk) {
      for (long long i_t151_bit_start = 0; i_t151_bit_start <= 8 - SCALY_WIDTH_8_8_8_8; i_t151_bit_start += SCALY_WIDTH_8_8_8_8) {
        lanes_3(i_t151_bit_start, SCALY_WIDTH_8_8_8_8, k152, s0, t150, i_t151_blk, i_t151_dir);
      }
#if (8 % SCALY_WIDTH_8_8_8_8) != 0
      lanes_3(8 - 8 % SCALY_WIDTH_8_8_8_8, 8 % SCALY_WIDTH_8_8_8_8, k152, s0, t150, i_t151_blk, i_t151_dir);
#endif
    }
    for (long long i_t151_tail = 0; i_t151_tail < 2; ++i_t151_tail) {
      int64_t v1 = (16 + i_t151_tail);
      s0[((i_t151_dir * 18) + v1)] = (((((int64_t)(k152[((i_t151_dir * 3) + 2)])) >> (i_t151_tail)) & 1) ? t150[v1] : 0.0);
    }
  }
  for (long long i_t153_start = 0; i_t153_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t153_start += SCALY_WIDTH_8_8_8_8) {
    lanes_4(i_t153_start, SCALY_WIDTH_8_8_8_8, s0, s1);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_4(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s0, s1);
#endif
  s2[0] = (lam_f[0] * 25.0);
  for (long long i_t155 = 0; i_t155 < 3; ++i_t155) {
    t155[i_t155] = s2[0];
  }
  for (long long i_t156_dir = 0; i_t156_dir < 42; ++i_t156_dir) {
    for (long long i_t156_tail = 0; i_t156_tail < 3; ++i_t156_tail) {
      s0[((i_t156_dir * 3) + i_t156_tail)] = (((((int64_t)(k157[i_t156_dir])) >> (i_t156_tail)) & 1) ? t155[i_t156_tail] : 0.0);
    }
  }
  for (long long i_t158_start = 0; i_t158_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t158_start += SCALY_WIDTH_8_8_8_8) {
    lanes_5(i_t158_start, SCALY_WIDTH_8_8_8_8, s0, s2);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_5(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s0, s2);
#endif
  for (long long z_t159 = 0; z_t159 < 126; ++z_t159) {
    t159[((18 + ((z_t159 / 3) * 36)) + z_t159)] = 0.0;
  }
  for (long long i_t159 = 0; i_t159 < 756; ++i_t159) {
    t159[((21 + ((i_t159 / 18) * 21)) + i_t159)] = s1[i_t159];
  }
  for (long long i_t159_2 = 0; i_t159_2 < 126; ++i_t159_2) {
    int64_t v2 = ((18 + ((i_t159_2 / 3) * 36)) + i_t159_2);
    t159[v2] = (t159[v2] + s2[i_t159_2]);
  }
}

static inline __attribute__((always_inline)) void lanes_6(long long i, long long n, const double* s4, double* s5) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s4[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s4[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s5[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_7(long long i, long long n, const double* k9, const double* s5, double* s6) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&k9[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = k9[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s5[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s5[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s6[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_8(long long i, long long n, const double* s7, double* s8) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s7[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s7[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s8[(i) + 0], (b * l), n);
}
static inline __attribute__((always_inline)) void lanes_9(long long i, long long n, const double* k9, const double* s8, double* s9) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&k9[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = k9[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s8[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s8[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s9[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_10(long long i, long long n, double* s4, const double* s5, int64_t j_t16_1_0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s5[((j_t16_1_0 * 39) + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s5[((j_t16_1_0 * 39) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s4[(((j_t16_1_0 * 24) + (3 + i))) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_11(long long i, long long n, const double* lam_g, double* s8) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&lam_g[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = lam_g[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.013333333333333334;
  lanes_8_8_8_8_vec_st(&s8[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_12(long long i, long long n, double* s10, const double* s8) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s8[(21 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s8[(21 + ((i + k) < 17 ? (i + k) : 17))];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.029999999999999999;
  lanes_8_8_8_8_vec_st(&s10[(i) + 0], (l / b), n);
}
static inline __attribute__((always_inline)) void lanes_13(long long i, long long n, double* s11) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s11[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_14(long long i, long long n, const double* s10, double* s11) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s10[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s10[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s11[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_15(long long i, long long n, const double* s10, double* s11) {
  int64_t v2[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v2[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s11[v2[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s11[v2[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s10[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s10[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s11[(v2[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_16(long long i, long long n, const double* s11, double* s12, const double* s7) {
  int64_t v4[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v4[k] = (1 + ((i + k) < 5 ? (i + k) : 5));
  int64_t v5[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v5[k] = (3 * v4[k]);
  double ls[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) ls[k] = s11[(v5[k] + 0)];
  lanes_2_4_8_8_vec l = *(const lanes_2_4_8_8_vec_mem*)ls;
  lanes_2_4_8_8_vec lane_v0 = l;
  double l_2s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_2s[k] = s7[((3 + v5[k]) + 0)];
  lanes_2_4_8_8_vec l_2 = *(const lanes_2_4_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_3s[k] = s7[(v5[k] + 0)];
  lanes_2_4_8_8_vec l_3 = *(const lanes_2_4_8_8_vec_mem*)l_3s;
  lanes_2_4_8_8_vec lane_v1 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_4s[k] = s11[(v5[k] + 1)];
  lanes_2_4_8_8_vec l_4 = *(const lanes_2_4_8_8_vec_mem*)l_4s;
  lanes_2_4_8_8_vec lane_v2 = l_4;
  double l_5s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_5s[k] = s7[((3 + v5[k]) + 1)];
  lanes_2_4_8_8_vec l_5 = *(const lanes_2_4_8_8_vec_mem*)l_5s;
  double l_6s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_6s[k] = s7[(v5[k] + 1)];
  lanes_2_4_8_8_vec l_6 = *(const lanes_2_4_8_8_vec_mem*)l_6s;
  lanes_2_4_8_8_vec lane_v3 = (l_5 - l_6);
  double l_7s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_7s[k] = s11[(v5[k] + 2)];
  lanes_2_4_8_8_vec l_7 = *(const lanes_2_4_8_8_vec_mem*)l_7s;
  lanes_2_4_8_8_vec lane_v4 = l_7;
  double l_8s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_8s[k] = s7[((3 + v5[k]) + 2)];
  lanes_2_4_8_8_vec l_8 = *(const lanes_2_4_8_8_vec_mem*)l_8s;
  double l_9s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_9s[k] = s7[(v5[k] + 2)];
  lanes_2_4_8_8_vec l_9 = *(const lanes_2_4_8_8_vec_mem*)l_9s;
  lanes_2_4_8_8_vec lane_v5 = (l_8 - l_9);
  lanes_2_4_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v6 = ((((lane_v0 * lane_v1) + (lane_v2 * lane_v3)) + (lane_v4 * lane_v5)) * b);
  lanes_2_4_8_8_vec lane_v7 = lanes_2_4_8_8_vec_sqrt((((lane_v1 * lane_v1) + (lane_v3 * lane_v3)) + (lane_v5 * lane_v5)));
  lanes_2_4_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_2[k] = 0.5;
  lanes_2_4_8_8_vec lane_v9 = (b_2 / lane_v7);
  lanes_2_4_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_3[k] = 2.0;
  lanes_2_4_8_8_vec lane_v10 = (lane_v9 * (b_3 * lane_v1));
  lanes_2_4_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_4[k] = 0.0054999999999999997;
  lanes_2_4_8_8_vec lane_v8 = (b_4 / lane_v7);
  lanes_2_4_8_8_vec lane_v11 = ((lane_v8 * lane_v10) / lane_v7);
  lanes_2_4_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_5[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v12 = ((lane_v0 * b_5) * lane_v8);
  lanes_2_4_8_8_vec lane_v13 = ((lane_v6 * lane_v8) / lane_v7);
  lanes_2_4_8_8_vec lane_v14 = (lane_v13 * ((lane_v9 * lane_v10) / lane_v7));
  lanes_2_4_8_8_vec lane_v15 = ((((((lane_v6 * lane_v11) - lane_v12) + (lane_v13 * lane_v10)) / lane_v7) * lane_v9) + lane_v14);
  lanes_2_4_8_8_vec lane_v16 = (lane_v13 * lane_v9);
  lanes_2_4_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_6[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v17 = (b_6 * lane_v11);
  lanes_2_4_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_7[k] = 2.0;
  lanes_2_4_8_8_vec lane_v18 = ((b_7 * ((lane_v15 * lane_v1) - lane_v16)) - (lane_v0 * lane_v17));
  lanes_2_4_8_8_vec r = (-lane_v18);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 0)) + 0] = r[k];
  lanes_2_4_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_8[k] = 2.0;
  lanes_2_4_8_8_vec lane_v19 = ((b_8 * (lane_v15 * lane_v3)) - (lane_v2 * lane_v17));
  lanes_2_4_8_8_vec r_2 = (-lane_v19);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 1)) + 0] = r_2[k];
  lanes_2_4_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_9[k] = 2.0;
  lanes_2_4_8_8_vec lane_v20 = ((b_9 * (lane_v15 * lane_v5)) - (lane_v4 * lane_v17));
  lanes_2_4_8_8_vec r_3 = (-lane_v20);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 2)) + 0] = r_3[k];
  lanes_2_4_8_8_vec r_4 = lane_v18;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 3)) + 0] = r_4[k];
  lanes_2_4_8_8_vec r_5 = lane_v19;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 4)) + 0] = r_5[k];
  lanes_2_4_8_8_vec r_6 = lane_v20;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 5)) + 0] = r_6[k];
  lanes_2_4_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_10[k] = 2.0;
  lanes_2_4_8_8_vec lane_v21 = (lane_v9 * (b_10 * lane_v3));
  lanes_2_4_8_8_vec lane_v22 = ((lane_v8 * lane_v21) / lane_v7);
  lanes_2_4_8_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_11[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v23 = ((lane_v2 * b_11) * lane_v8);
  lanes_2_4_8_8_vec lane_v24 = (lane_v13 * ((lane_v9 * lane_v21) / lane_v7));
  lanes_2_4_8_8_vec lane_v25 = ((((((lane_v6 * lane_v22) - lane_v23) + (lane_v13 * lane_v21)) / lane_v7) * lane_v9) + lane_v24);
  lanes_2_4_8_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_12[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v26 = (b_12 * lane_v22);
  lanes_2_4_8_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_13[k] = 2.0;
  lanes_2_4_8_8_vec lane_v27 = ((b_13 * (lane_v25 * lane_v1)) - (lane_v0 * lane_v26));
  lanes_2_4_8_8_vec r_7 = (-lane_v27);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 6)) + 0] = r_7[k];
  lanes_2_4_8_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_14[k] = 2.0;
  lanes_2_4_8_8_vec lane_v28 = ((b_14 * ((lane_v25 * lane_v3) - lane_v16)) - (lane_v2 * lane_v26));
  lanes_2_4_8_8_vec r_8 = (-lane_v28);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 7)) + 0] = r_8[k];
  lanes_2_4_8_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_15[k] = 2.0;
  lanes_2_4_8_8_vec lane_v29 = ((b_15 * (lane_v25 * lane_v5)) - (lane_v4 * lane_v26));
  lanes_2_4_8_8_vec r_9 = (-lane_v29);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 8)) + 0] = r_9[k];
  lanes_2_4_8_8_vec r_10 = lane_v27;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 9)) + 0] = r_10[k];
  lanes_2_4_8_8_vec r_11 = lane_v28;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 10)) + 0] = r_11[k];
  lanes_2_4_8_8_vec r_12 = lane_v29;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 11)) + 0] = r_12[k];
  lanes_2_4_8_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_16[k] = 2.0;
  lanes_2_4_8_8_vec lane_v30 = (lane_v9 * (b_16 * lane_v5));
  lanes_2_4_8_8_vec lane_v31 = ((lane_v8 * lane_v30) / lane_v7);
  lanes_2_4_8_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_17[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v32 = ((lane_v4 * b_17) * lane_v8);
  lanes_2_4_8_8_vec lane_v33 = (lane_v13 * ((lane_v9 * lane_v30) / lane_v7));
  lanes_2_4_8_8_vec lane_v34 = ((((((lane_v6 * lane_v31) - lane_v32) + (lane_v13 * lane_v30)) / lane_v7) * lane_v9) + lane_v33);
  lanes_2_4_8_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_18[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v35 = (b_18 * lane_v31);
  lanes_2_4_8_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_19[k] = 2.0;
  lanes_2_4_8_8_vec lane_v36 = ((b_19 * (lane_v34 * lane_v1)) - (lane_v0 * lane_v35));
  lanes_2_4_8_8_vec r_13 = (-lane_v36);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 12)) + 0] = r_13[k];
  lanes_2_4_8_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_20[k] = 2.0;
  lanes_2_4_8_8_vec lane_v37 = ((b_20 * (lane_v34 * lane_v3)) - (lane_v2 * lane_v35));
  lanes_2_4_8_8_vec r_14 = (-lane_v37);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 13)) + 0] = r_14[k];
  lanes_2_4_8_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_21[k] = 2.0;
  lanes_2_4_8_8_vec lane_v38 = ((b_21 * ((lane_v34 * lane_v5) - lane_v16)) - (lane_v4 * lane_v35));
  lanes_2_4_8_8_vec r_15 = (-lane_v38);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 14)) + 0] = r_15[k];
  lanes_2_4_8_8_vec r_16 = lane_v36;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 15)) + 0] = r_16[k];
  lanes_2_4_8_8_vec r_17 = lane_v37;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 16)) + 0] = r_17[k];
  lanes_2_4_8_8_vec r_18 = lane_v38;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 17)) + 0] = r_18[k];
  lanes_2_4_8_8_vec lane_v39 = (((((lane_v12 - (lane_v6 * lane_v11)) - (lane_v13 * lane_v10)) / lane_v7) * lane_v9) - lane_v14);
  lanes_2_4_8_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_22[k] = 2.0;
  lanes_2_4_8_8_vec lane_v40 = ((lane_v0 * lane_v17) + (b_22 * ((lane_v39 * lane_v1) + lane_v16)));
  lanes_2_4_8_8_vec r_19 = (-lane_v40);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 18)) + 0] = r_19[k];
  lanes_2_4_8_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_23[k] = 2.0;
  lanes_2_4_8_8_vec lane_v41 = ((lane_v2 * lane_v17) + (b_23 * (lane_v39 * lane_v3)));
  lanes_2_4_8_8_vec r_20 = (-lane_v41);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 19)) + 0] = r_20[k];
  lanes_2_4_8_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_24[k] = 2.0;
  lanes_2_4_8_8_vec lane_v42 = ((lane_v4 * lane_v17) + (b_24 * (lane_v39 * lane_v5)));
  lanes_2_4_8_8_vec r_21 = (-lane_v42);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 20)) + 0] = r_21[k];
  lanes_2_4_8_8_vec r_22 = lane_v40;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 21)) + 0] = r_22[k];
  lanes_2_4_8_8_vec r_23 = lane_v41;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 22)) + 0] = r_23[k];
  lanes_2_4_8_8_vec r_24 = lane_v42;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 23)) + 0] = r_24[k];
  lanes_2_4_8_8_vec lane_v43 = (((((lane_v23 - (lane_v6 * lane_v22)) - (lane_v13 * lane_v21)) / lane_v7) * lane_v9) - lane_v24);
  lanes_2_4_8_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_25[k] = 2.0;
  lanes_2_4_8_8_vec lane_v44 = ((lane_v0 * lane_v26) + (b_25 * (lane_v43 * lane_v1)));
  lanes_2_4_8_8_vec r_25 = (-lane_v44);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 24)) + 0] = r_25[k];
  lanes_2_4_8_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_26[k] = 2.0;
  lanes_2_4_8_8_vec lane_v45 = ((lane_v2 * lane_v26) + (b_26 * ((lane_v43 * lane_v3) + lane_v16)));
  lanes_2_4_8_8_vec r_26 = (-lane_v45);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 25)) + 0] = r_26[k];
  lanes_2_4_8_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_27[k] = 2.0;
  lanes_2_4_8_8_vec lane_v46 = ((lane_v4 * lane_v26) + (b_27 * (lane_v43 * lane_v5)));
  lanes_2_4_8_8_vec r_27 = (-lane_v46);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 26)) + 0] = r_27[k];
  lanes_2_4_8_8_vec r_28 = lane_v44;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 27)) + 0] = r_28[k];
  lanes_2_4_8_8_vec r_29 = lane_v45;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 28)) + 0] = r_29[k];
  lanes_2_4_8_8_vec r_30 = lane_v46;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 29)) + 0] = r_30[k];
  lanes_2_4_8_8_vec lane_v47 = (((((lane_v32 - (lane_v6 * lane_v31)) - (lane_v13 * lane_v30)) / lane_v7) * lane_v9) - lane_v33);
  lanes_2_4_8_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_28[k] = 2.0;
  lanes_2_4_8_8_vec lane_v48 = ((lane_v0 * lane_v35) + (b_28 * (lane_v47 * lane_v1)));
  lanes_2_4_8_8_vec r_31 = (-lane_v48);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 30)) + 0] = r_31[k];
  lanes_2_4_8_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_29[k] = 2.0;
  lanes_2_4_8_8_vec lane_v49 = ((lane_v2 * lane_v35) + (b_29 * (lane_v47 * lane_v3)));
  lanes_2_4_8_8_vec r_32 = (-lane_v49);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 31)) + 0] = r_32[k];
  lanes_2_4_8_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_30[k] = 2.0;
  lanes_2_4_8_8_vec lane_v50 = ((lane_v4 * lane_v35) + (b_30 * ((lane_v47 * lane_v5) + lane_v16)));
  lanes_2_4_8_8_vec r_33 = (-lane_v50);
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 32)) + 0] = r_33[k];
  lanes_2_4_8_8_vec r_34 = lane_v48;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 33)) + 0] = r_34[k];
  lanes_2_4_8_8_vec r_35 = lane_v49;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 34)) + 0] = r_35[k];
  lanes_2_4_8_8_vec r_36 = lane_v50;
  for (long long k = 0; k < n; ++k) s12[(((v4[k] * 36) + 35)) + 0] = r_36[k];
}
static inline __attribute__((always_inline)) void lanes_17(long long i, long long n, const double* s12, double* s13) {
  int64_t v6[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v6[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v7[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v7[k] = (((v6[k] / 6) * 18) + (v6[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[(((v7[k] / 18) * 18) + v7[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s13[(v6[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_18(long long i, long long n, const double* s12, double* s13) {
  int64_t v13[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v13[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v14[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v14[k] = (6 + (((v13[k] / 6) * 18) + (v13[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[(((v14[k] / 18) * 18) + v14[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s13[(v13[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_19(long long i, long long n, const double* s12, double* s14) {
  int64_t v21[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v21[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v22[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v22[k] = (12 + (((v21[k] / 6) * 18) + (v21[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[(((v22[k] / 18) * 18) + v22[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s14[(v21[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_20(long long i, long long n, const double* s12, double* s13) {
  int64_t v29[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v29[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v30[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v30[k] = (((v29[k] / 6) * 18) + (v29[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[((18 + ((v30[k] / 18) * 18)) + v30[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s13[(v29[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_21(long long i, long long n, const double* s12, double* s14) {
  int64_t v37[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v37[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v38[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v38[k] = (6 + (((v37[k] / 6) * 18) + (v37[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[((18 + ((v38[k] / 18) * 18)) + v38[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s14[(v37[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_22(long long i, long long n, const double* s12, double* s13) {
  int64_t v45[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v45[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v46[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v46[k] = (12 + (((v45[k] / 6) * 18) + (v45[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[((18 + ((v46[k] / 18) * 18)) + v46[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s13[(v45[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_23(long long i, long long n, double* s4) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_24(long long i, long long n, double* s13, const double* s9, int64_t j_t45_1_0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s9[((j_t45_1_0 * 39) + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s9[((j_t45_1_0 * 39) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s13[(((j_t45_1_0 * 24) + (3 + i))) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_25(long long i, long long n, const double* s3, double* s9) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s3[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s3[((i + k) < 20 ? (i + k) : 20)];
  lanes_8_8_8_8_vec_st(&s9[((3 + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_26(long long i, long long n, const double* s11, double* s14, const double* s7) {
  int64_t v59[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v59[k] = (1 + ((i + k) < 5 ? (i + k) : 5));
  int64_t v60[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v60[k] = (3 * v59[k]);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s11[(v60[k] + 0)];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  lanes_4_8_8_8_vec lane_v0_2 = l;
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s7[((3 + v60[k]) + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s7[(v60[k] + 0)];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  lanes_4_8_8_8_vec lane_v1_2 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s7[((3 + v60[k]) + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s7[(v60[k] + 1)];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  lanes_4_8_8_8_vec lane_v2_2 = (l_4 - l_5);
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s7[((3 + v60[k]) + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  double l_7s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_7s[k] = s7[(v60[k] + 2)];
  lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)l_7s;
  lanes_4_8_8_8_vec lane_v3_2 = (l_6 - l_7);
  double l_8s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_8s[k] = s11[(v60[k] + 1)];
  lanes_4_8_8_8_vec l_8 = *(const lanes_4_8_8_8_vec_mem*)l_8s;
  lanes_4_8_8_8_vec lane_v7_2 = l_8;
  double l_9s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_9s[k] = s11[(v60[k] + 2)];
  lanes_4_8_8_8_vec l_9 = *(const lanes_4_8_8_8_vec_mem*)l_9s;
  lanes_4_8_8_8_vec lane_v8_2 = l_9;
  lanes_4_8_8_8_vec lane_v4_2 = lanes_4_8_8_8_vec_sqrt((((lane_v1_2 * lane_v1_2) + (lane_v2_2 * lane_v2_2)) + (lane_v3_2 * lane_v3_2)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec lane_v5_2 = (b / lane_v4_2);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.0;
  lanes_4_8_8_8_vec lane_v6_2 = (b_2 * (b_3 - lane_v5_2));
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 0.5;
  lanes_4_8_8_8_vec lane_v9_2 = (((((((lane_v0_2 * lane_v1_2) + (lane_v7_2 * lane_v2_2)) + (lane_v8_2 * lane_v3_2)) * b_4) * lane_v5_2) / lane_v4_2) * (b_5 / lane_v4_2));
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec lane_v10_2 = ((lane_v0_2 * lane_v6_2) + (b_6 * (lane_v9_2 * lane_v1_2)));
  lanes_4_8_8_8_vec r = (-lane_v10_2);
  for (long long k = 0; k < n; ++k) s14[(((v59[k] * 6) + 0)) + 0] = r[k];
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 2.0;
  lanes_4_8_8_8_vec lane_v11_2 = ((lane_v7_2 * lane_v6_2) + (b_7 * (lane_v9_2 * lane_v2_2)));
  lanes_4_8_8_8_vec r_2 = (-lane_v11_2);
  for (long long k = 0; k < n; ++k) s14[(((v59[k] * 6) + 1)) + 0] = r_2[k];
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec lane_v12_2 = ((lane_v8_2 * lane_v6_2) + (b_8 * (lane_v9_2 * lane_v3_2)));
  lanes_4_8_8_8_vec r_3 = (-lane_v12_2);
  for (long long k = 0; k < n; ++k) s14[(((v59[k] * 6) + 2)) + 0] = r_3[k];
  lanes_4_8_8_8_vec r_4 = lane_v10_2;
  for (long long k = 0; k < n; ++k) s14[(((v59[k] * 6) + 3)) + 0] = r_4[k];
  lanes_4_8_8_8_vec r_5 = lane_v11_2;
  for (long long k = 0; k < n; ++k) s14[(((v59[k] * 6) + 4)) + 0] = r_5[k];
  lanes_4_8_8_8_vec r_6 = lane_v12_2;
  for (long long k = 0; k < n; ++k) s14[(((v59[k] * 6) + 5)) + 0] = r_6[k];
}
static inline __attribute__((always_inline)) void lanes_27(long long i, long long n, const double* s14, double* s5) {
  int64_t v61[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v61[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s14[(((v61[k] / 3) * 3) + v61[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s5[(v61[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_28(long long i, long long n, const double* s14, double* s5) {
  int64_t v62[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v62[k] = (3 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s5[v62[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s5[v62[k]];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s14[((3 + ((((i + k) < 20 ? (i + k) : 20) / 3) * 3)) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s5[(v62[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_29(long long i, long long n, double* s7) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s7[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_30(long long i, long long n, const double* s5, double* s7) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s5[(3 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s5[(3 + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s7[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_31(long long i, long long n, double* s7, const double* s8) {
  int64_t v63[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v63[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s7[v63[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s7[v63[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s8[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s8[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s7[(v63[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_32(long long i, long long n, double* s10, const double* s8) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s8[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s8[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 2.0;
  lanes_8_8_8_8_vec_st(&s10[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_33(long long i, long long n, const double* s10, double* s11, const double* s7) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s7[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s7[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.080000000000000002;
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s10[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s10[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec_st(&s11[(i) + 0], ((l * b) + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_34(long long i, long long n, const double* s11, double* s15) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s11[(21 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s11[(21 + ((i + k) < 17 ? (i + k) : 17))];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.029999999999999999;
  lanes_8_8_8_8_vec_st(&s15[(i) + 0], (l / b), n);
}
static inline __attribute__((always_inline)) void lanes_35(long long i, long long n, double* s16) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s16[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_36(long long i, long long n, const double* s15, double* s16) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s15[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s15[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s16[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_37(long long i, long long n, const double* s15, double* s16) {
  int64_t v64[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v64[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s16[v64[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s16[v64[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s15[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s15[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s16[(v64[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_38(long long i, long long n, const double* s16, double* s17, const double* s9) {
  int64_t v66[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v66[k] = (1 + ((i + k) < 5 ? (i + k) : 5));
  int64_t v67[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v67[k] = (3 * v66[k]);
  double ls[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) ls[k] = s16[(v67[k] + 0)];
  lanes_2_4_8_8_vec l = *(const lanes_2_4_8_8_vec_mem*)ls;
  lanes_2_4_8_8_vec lane_v0_3 = l;
  double l_2s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_2s[k] = s9[((3 + v67[k]) + 0)];
  lanes_2_4_8_8_vec l_2 = *(const lanes_2_4_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_3s[k] = s9[(v67[k] + 0)];
  lanes_2_4_8_8_vec l_3 = *(const lanes_2_4_8_8_vec_mem*)l_3s;
  lanes_2_4_8_8_vec lane_v1_3 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_4s[k] = s16[(v67[k] + 1)];
  lanes_2_4_8_8_vec l_4 = *(const lanes_2_4_8_8_vec_mem*)l_4s;
  lanes_2_4_8_8_vec lane_v2_3 = l_4;
  double l_5s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_5s[k] = s9[((3 + v67[k]) + 1)];
  lanes_2_4_8_8_vec l_5 = *(const lanes_2_4_8_8_vec_mem*)l_5s;
  double l_6s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_6s[k] = s9[(v67[k] + 1)];
  lanes_2_4_8_8_vec l_6 = *(const lanes_2_4_8_8_vec_mem*)l_6s;
  lanes_2_4_8_8_vec lane_v3_3 = (l_5 - l_6);
  double l_7s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_7s[k] = s16[(v67[k] + 2)];
  lanes_2_4_8_8_vec l_7 = *(const lanes_2_4_8_8_vec_mem*)l_7s;
  lanes_2_4_8_8_vec lane_v4_3 = l_7;
  double l_8s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_8s[k] = s9[((3 + v67[k]) + 2)];
  lanes_2_4_8_8_vec l_8 = *(const lanes_2_4_8_8_vec_mem*)l_8s;
  double l_9s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_9s[k] = s9[(v67[k] + 2)];
  lanes_2_4_8_8_vec l_9 = *(const lanes_2_4_8_8_vec_mem*)l_9s;
  lanes_2_4_8_8_vec lane_v5_3 = (l_8 - l_9);
  lanes_2_4_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v6_3 = ((((lane_v0_3 * lane_v1_3) + (lane_v2_3 * lane_v3_3)) + (lane_v4_3 * lane_v5_3)) * b);
  lanes_2_4_8_8_vec lane_v7_3 = lanes_2_4_8_8_vec_sqrt((((lane_v1_3 * lane_v1_3) + (lane_v3_3 * lane_v3_3)) + (lane_v5_3 * lane_v5_3)));
  lanes_2_4_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_2[k] = 0.5;
  lanes_2_4_8_8_vec lane_v9_3 = (b_2 / lane_v7_3);
  lanes_2_4_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_3[k] = 2.0;
  lanes_2_4_8_8_vec lane_v10_3 = (lane_v9_3 * (b_3 * lane_v1_3));
  lanes_2_4_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_4[k] = 0.0054999999999999997;
  lanes_2_4_8_8_vec lane_v8_3 = (b_4 / lane_v7_3);
  lanes_2_4_8_8_vec lane_v11_3 = ((lane_v8_3 * lane_v10_3) / lane_v7_3);
  lanes_2_4_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_5[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v12_3 = ((lane_v0_3 * b_5) * lane_v8_3);
  lanes_2_4_8_8_vec lane_v13_2 = ((lane_v6_3 * lane_v8_3) / lane_v7_3);
  lanes_2_4_8_8_vec lane_v14_2 = (lane_v13_2 * ((lane_v9_3 * lane_v10_3) / lane_v7_3));
  lanes_2_4_8_8_vec lane_v15_2 = ((((((lane_v6_3 * lane_v11_3) - lane_v12_3) + (lane_v13_2 * lane_v10_3)) / lane_v7_3) * lane_v9_3) + lane_v14_2);
  lanes_2_4_8_8_vec lane_v16_2 = (lane_v13_2 * lane_v9_3);
  lanes_2_4_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_6[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v17_2 = (b_6 * lane_v11_3);
  lanes_2_4_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_7[k] = 2.0;
  lanes_2_4_8_8_vec lane_v18_2 = ((b_7 * ((lane_v15_2 * lane_v1_3) - lane_v16_2)) - (lane_v0_3 * lane_v17_2));
  lanes_2_4_8_8_vec r = (-lane_v18_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 0)) + 0] = r[k];
  lanes_2_4_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_8[k] = 2.0;
  lanes_2_4_8_8_vec lane_v19_2 = ((b_8 * (lane_v15_2 * lane_v3_3)) - (lane_v2_3 * lane_v17_2));
  lanes_2_4_8_8_vec r_2 = (-lane_v19_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 1)) + 0] = r_2[k];
  lanes_2_4_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_9[k] = 2.0;
  lanes_2_4_8_8_vec lane_v20_2 = ((b_9 * (lane_v15_2 * lane_v5_3)) - (lane_v4_3 * lane_v17_2));
  lanes_2_4_8_8_vec r_3 = (-lane_v20_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 2)) + 0] = r_3[k];
  lanes_2_4_8_8_vec r_4 = lane_v18_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 3)) + 0] = r_4[k];
  lanes_2_4_8_8_vec r_5 = lane_v19_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 4)) + 0] = r_5[k];
  lanes_2_4_8_8_vec r_6 = lane_v20_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 5)) + 0] = r_6[k];
  lanes_2_4_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_10[k] = 2.0;
  lanes_2_4_8_8_vec lane_v21_2 = (lane_v9_3 * (b_10 * lane_v3_3));
  lanes_2_4_8_8_vec lane_v22_2 = ((lane_v8_3 * lane_v21_2) / lane_v7_3);
  lanes_2_4_8_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_11[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v23_2 = ((lane_v2_3 * b_11) * lane_v8_3);
  lanes_2_4_8_8_vec lane_v24_2 = (lane_v13_2 * ((lane_v9_3 * lane_v21_2) / lane_v7_3));
  lanes_2_4_8_8_vec lane_v25_2 = ((((((lane_v6_3 * lane_v22_2) - lane_v23_2) + (lane_v13_2 * lane_v21_2)) / lane_v7_3) * lane_v9_3) + lane_v24_2);
  lanes_2_4_8_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_12[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v26_2 = (b_12 * lane_v22_2);
  lanes_2_4_8_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_13[k] = 2.0;
  lanes_2_4_8_8_vec lane_v27_2 = ((b_13 * (lane_v25_2 * lane_v1_3)) - (lane_v0_3 * lane_v26_2));
  lanes_2_4_8_8_vec r_7 = (-lane_v27_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 6)) + 0] = r_7[k];
  lanes_2_4_8_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_14[k] = 2.0;
  lanes_2_4_8_8_vec lane_v28_2 = ((b_14 * ((lane_v25_2 * lane_v3_3) - lane_v16_2)) - (lane_v2_3 * lane_v26_2));
  lanes_2_4_8_8_vec r_8 = (-lane_v28_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 7)) + 0] = r_8[k];
  lanes_2_4_8_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_15[k] = 2.0;
  lanes_2_4_8_8_vec lane_v29_2 = ((b_15 * (lane_v25_2 * lane_v5_3)) - (lane_v4_3 * lane_v26_2));
  lanes_2_4_8_8_vec r_9 = (-lane_v29_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 8)) + 0] = r_9[k];
  lanes_2_4_8_8_vec r_10 = lane_v27_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 9)) + 0] = r_10[k];
  lanes_2_4_8_8_vec r_11 = lane_v28_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 10)) + 0] = r_11[k];
  lanes_2_4_8_8_vec r_12 = lane_v29_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 11)) + 0] = r_12[k];
  lanes_2_4_8_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_16[k] = 2.0;
  lanes_2_4_8_8_vec lane_v30_2 = (lane_v9_3 * (b_16 * lane_v5_3));
  lanes_2_4_8_8_vec lane_v31_2 = ((lane_v8_3 * lane_v30_2) / lane_v7_3);
  lanes_2_4_8_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_17[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v32_2 = ((lane_v4_3 * b_17) * lane_v8_3);
  lanes_2_4_8_8_vec lane_v33_2 = (lane_v13_2 * ((lane_v9_3 * lane_v30_2) / lane_v7_3));
  lanes_2_4_8_8_vec lane_v34_2 = ((((((lane_v6_3 * lane_v31_2) - lane_v32_2) + (lane_v13_2 * lane_v30_2)) / lane_v7_3) * lane_v9_3) + lane_v33_2);
  lanes_2_4_8_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_18[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v35_2 = (b_18 * lane_v31_2);
  lanes_2_4_8_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_19[k] = 2.0;
  lanes_2_4_8_8_vec lane_v36_2 = ((b_19 * (lane_v34_2 * lane_v1_3)) - (lane_v0_3 * lane_v35_2));
  lanes_2_4_8_8_vec r_13 = (-lane_v36_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 12)) + 0] = r_13[k];
  lanes_2_4_8_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_20[k] = 2.0;
  lanes_2_4_8_8_vec lane_v37_2 = ((b_20 * (lane_v34_2 * lane_v3_3)) - (lane_v2_3 * lane_v35_2));
  lanes_2_4_8_8_vec r_14 = (-lane_v37_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 13)) + 0] = r_14[k];
  lanes_2_4_8_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_21[k] = 2.0;
  lanes_2_4_8_8_vec lane_v38_2 = ((b_21 * ((lane_v34_2 * lane_v5_3) - lane_v16_2)) - (lane_v4_3 * lane_v35_2));
  lanes_2_4_8_8_vec r_15 = (-lane_v38_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 14)) + 0] = r_15[k];
  lanes_2_4_8_8_vec r_16 = lane_v36_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 15)) + 0] = r_16[k];
  lanes_2_4_8_8_vec r_17 = lane_v37_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 16)) + 0] = r_17[k];
  lanes_2_4_8_8_vec r_18 = lane_v38_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 17)) + 0] = r_18[k];
  lanes_2_4_8_8_vec lane_v39_2 = (((((lane_v12_3 - (lane_v6_3 * lane_v11_3)) - (lane_v13_2 * lane_v10_3)) / lane_v7_3) * lane_v9_3) - lane_v14_2);
  lanes_2_4_8_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_22[k] = 2.0;
  lanes_2_4_8_8_vec lane_v40_2 = ((lane_v0_3 * lane_v17_2) + (b_22 * ((lane_v39_2 * lane_v1_3) + lane_v16_2)));
  lanes_2_4_8_8_vec r_19 = (-lane_v40_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 18)) + 0] = r_19[k];
  lanes_2_4_8_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_23[k] = 2.0;
  lanes_2_4_8_8_vec lane_v41_2 = ((lane_v2_3 * lane_v17_2) + (b_23 * (lane_v39_2 * lane_v3_3)));
  lanes_2_4_8_8_vec r_20 = (-lane_v41_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 19)) + 0] = r_20[k];
  lanes_2_4_8_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_24[k] = 2.0;
  lanes_2_4_8_8_vec lane_v42_2 = ((lane_v4_3 * lane_v17_2) + (b_24 * (lane_v39_2 * lane_v5_3)));
  lanes_2_4_8_8_vec r_21 = (-lane_v42_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 20)) + 0] = r_21[k];
  lanes_2_4_8_8_vec r_22 = lane_v40_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 21)) + 0] = r_22[k];
  lanes_2_4_8_8_vec r_23 = lane_v41_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 22)) + 0] = r_23[k];
  lanes_2_4_8_8_vec r_24 = lane_v42_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 23)) + 0] = r_24[k];
  lanes_2_4_8_8_vec lane_v43_2 = (((((lane_v23_2 - (lane_v6_3 * lane_v22_2)) - (lane_v13_2 * lane_v21_2)) / lane_v7_3) * lane_v9_3) - lane_v24_2);
  lanes_2_4_8_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_25[k] = 2.0;
  lanes_2_4_8_8_vec lane_v44_2 = ((lane_v0_3 * lane_v26_2) + (b_25 * (lane_v43_2 * lane_v1_3)));
  lanes_2_4_8_8_vec r_25 = (-lane_v44_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 24)) + 0] = r_25[k];
  lanes_2_4_8_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_26[k] = 2.0;
  lanes_2_4_8_8_vec lane_v45_2 = ((lane_v2_3 * lane_v26_2) + (b_26 * ((lane_v43_2 * lane_v3_3) + lane_v16_2)));
  lanes_2_4_8_8_vec r_26 = (-lane_v45_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 25)) + 0] = r_26[k];
  lanes_2_4_8_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_27[k] = 2.0;
  lanes_2_4_8_8_vec lane_v46_2 = ((lane_v4_3 * lane_v26_2) + (b_27 * (lane_v43_2 * lane_v5_3)));
  lanes_2_4_8_8_vec r_27 = (-lane_v46_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 26)) + 0] = r_27[k];
  lanes_2_4_8_8_vec r_28 = lane_v44_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 27)) + 0] = r_28[k];
  lanes_2_4_8_8_vec r_29 = lane_v45_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 28)) + 0] = r_29[k];
  lanes_2_4_8_8_vec r_30 = lane_v46_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 29)) + 0] = r_30[k];
  lanes_2_4_8_8_vec lane_v47_2 = (((((lane_v32_2 - (lane_v6_3 * lane_v31_2)) - (lane_v13_2 * lane_v30_2)) / lane_v7_3) * lane_v9_3) - lane_v33_2);
  lanes_2_4_8_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_28[k] = 2.0;
  lanes_2_4_8_8_vec lane_v48_2 = ((lane_v0_3 * lane_v35_2) + (b_28 * (lane_v47_2 * lane_v1_3)));
  lanes_2_4_8_8_vec r_31 = (-lane_v48_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 30)) + 0] = r_31[k];
  lanes_2_4_8_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_29[k] = 2.0;
  lanes_2_4_8_8_vec lane_v49_2 = ((lane_v2_3 * lane_v35_2) + (b_29 * (lane_v47_2 * lane_v3_3)));
  lanes_2_4_8_8_vec r_32 = (-lane_v49_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 31)) + 0] = r_32[k];
  lanes_2_4_8_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_30[k] = 2.0;
  lanes_2_4_8_8_vec lane_v50_2 = ((lane_v4_3 * lane_v35_2) + (b_30 * ((lane_v47_2 * lane_v5_3) + lane_v16_2)));
  lanes_2_4_8_8_vec r_33 = (-lane_v50_2);
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 32)) + 0] = r_33[k];
  lanes_2_4_8_8_vec r_34 = lane_v48_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 33)) + 0] = r_34[k];
  lanes_2_4_8_8_vec r_35 = lane_v49_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 34)) + 0] = r_35[k];
  lanes_2_4_8_8_vec r_36 = lane_v50_2;
  for (long long k = 0; k < n; ++k) s17[(((v66[k] * 36) + 35)) + 0] = r_36[k];
}
static inline __attribute__((always_inline)) void lanes_39(long long i, long long n, const double* s17, double* s18) {
  int64_t v68[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v68[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v69[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v69[k] = (((v68[k] / 6) * 18) + (v68[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s17[(((v69[k] / 18) * 18) + v69[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s18[(v68[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_40(long long i, long long n, const double* s17, double* s18) {
  int64_t v75[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v75[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v76[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v76[k] = (6 + (((v75[k] / 6) * 18) + (v75[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s17[(((v76[k] / 18) * 18) + v76[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s18[(v75[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_41(long long i, long long n, const double* s17, double* s19) {
  int64_t v83[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v83[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v84[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v84[k] = (12 + (((v83[k] / 6) * 18) + (v83[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s17[(((v84[k] / 18) * 18) + v84[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s19[(v83[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_42(long long i, long long n, const double* s17, double* s18) {
  int64_t v91[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v91[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v92[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v92[k] = (((v91[k] / 6) * 18) + (v91[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s17[((18 + ((v92[k] / 18) * 18)) + v92[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s18[(v91[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_43(long long i, long long n, const double* s17, double* s19) {
  int64_t v99[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v99[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v100[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v100[k] = (6 + (((v99[k] / 6) * 18) + (v99[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s17[((18 + ((v100[k] / 18) * 18)) + v100[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s19[(v99[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_44(long long i, long long n, const double* s17, double* s18) {
  int64_t v107[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v107[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v108[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v108[k] = (12 + (((v107[k] / 6) * 18) + (v107[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s17[((18 + ((v108[k] / 18) * 18)) + v108[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s18[(v107[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_45(long long i, long long n, double* s13) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s13[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_46(long long i, long long n, const double* s13, double* s17) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s13[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s13[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec_st(&s17[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_47(long long i, long long n, const double* s12, const double* s17, double* s18) {
  int64_t v121[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v121[k] = (((((i + k) < 125 ? (i + k) : 125) / 3) * 39) + (18 + (((i + k) < 125 ? (i + k) : 125) % 3)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[v121[k]];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s17[v121[k]];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s18[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_48(long long i, long long n, double* s12, const double* s6, int64_t j_t76_1_0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s6[((j_t76_1_0 * 39) + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s6[((j_t76_1_0 * 39) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s12[(((j_t76_1_0 * 24) + (3 + i))) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_49(long long i, long long n, const double* s1, double* s6) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[((i + k) < 20 ? (i + k) : 20)];
  lanes_8_8_8_8_vec_st(&s6[((3 + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_50(long long i, long long n, const double* s16, double* s19, const double* s9) {
  int64_t v123[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v123[k] = (1 + ((i + k) < 5 ? (i + k) : 5));
  int64_t v124[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v124[k] = (3 * v123[k]);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s16[(v124[k] + 0)];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  lanes_4_8_8_8_vec lane_v0_4 = l;
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s9[((3 + v124[k]) + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s9[(v124[k] + 0)];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  lanes_4_8_8_8_vec lane_v1_4 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s9[((3 + v124[k]) + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s9[(v124[k] + 1)];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  lanes_4_8_8_8_vec lane_v2_4 = (l_4 - l_5);
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s9[((3 + v124[k]) + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  double l_7s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_7s[k] = s9[(v124[k] + 2)];
  lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)l_7s;
  lanes_4_8_8_8_vec lane_v3_4 = (l_6 - l_7);
  double l_8s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_8s[k] = s16[(v124[k] + 1)];
  lanes_4_8_8_8_vec l_8 = *(const lanes_4_8_8_8_vec_mem*)l_8s;
  lanes_4_8_8_8_vec lane_v7_4 = l_8;
  double l_9s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_9s[k] = s16[(v124[k] + 2)];
  lanes_4_8_8_8_vec l_9 = *(const lanes_4_8_8_8_vec_mem*)l_9s;
  lanes_4_8_8_8_vec lane_v8_4 = l_9;
  lanes_4_8_8_8_vec lane_v4_4 = lanes_4_8_8_8_vec_sqrt((((lane_v1_4 * lane_v1_4) + (lane_v2_4 * lane_v2_4)) + (lane_v3_4 * lane_v3_4)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec lane_v5_4 = (b / lane_v4_4);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.0;
  lanes_4_8_8_8_vec lane_v6_4 = (b_2 * (b_3 - lane_v5_4));
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 0.5;
  lanes_4_8_8_8_vec lane_v9_4 = (((((((lane_v0_4 * lane_v1_4) + (lane_v7_4 * lane_v2_4)) + (lane_v8_4 * lane_v3_4)) * b_4) * lane_v5_4) / lane_v4_4) * (b_5 / lane_v4_4));
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec lane_v10_4 = ((lane_v0_4 * lane_v6_4) + (b_6 * (lane_v9_4 * lane_v1_4)));
  lanes_4_8_8_8_vec r = (-lane_v10_4);
  for (long long k = 0; k < n; ++k) s19[(((v123[k] * 6) + 0)) + 0] = r[k];
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 2.0;
  lanes_4_8_8_8_vec lane_v11_4 = ((lane_v7_4 * lane_v6_4) + (b_7 * (lane_v9_4 * lane_v2_4)));
  lanes_4_8_8_8_vec r_2 = (-lane_v11_4);
  for (long long k = 0; k < n; ++k) s19[(((v123[k] * 6) + 1)) + 0] = r_2[k];
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec lane_v12_4 = ((lane_v8_4 * lane_v6_4) + (b_8 * (lane_v9_4 * lane_v3_4)));
  lanes_4_8_8_8_vec r_3 = (-lane_v12_4);
  for (long long k = 0; k < n; ++k) s19[(((v123[k] * 6) + 2)) + 0] = r_3[k];
  lanes_4_8_8_8_vec r_4 = lane_v10_4;
  for (long long k = 0; k < n; ++k) s19[(((v123[k] * 6) + 3)) + 0] = r_4[k];
  lanes_4_8_8_8_vec r_5 = lane_v11_4;
  for (long long k = 0; k < n; ++k) s19[(((v123[k] * 6) + 4)) + 0] = r_5[k];
  lanes_4_8_8_8_vec r_6 = lane_v12_4;
  for (long long k = 0; k < n; ++k) s19[(((v123[k] * 6) + 5)) + 0] = r_6[k];
}
static inline __attribute__((always_inline)) void lanes_51(long long i, long long n, const double* s19, double* s2) {
  int64_t v125[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v125[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s19[(((v125[k] / 3) * 3) + v125[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s2[(v125[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_52(long long i, long long n, const double* s19, double* s2) {
  int64_t v126[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v126[k] = (3 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s2[v126[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s2[v126[k]];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s19[((3 + ((((i + k) < 20 ? (i + k) : 20) / 3) * 3)) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s2[(v126[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_53(long long i, long long n, double* s3) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s3[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_54(long long i, long long n, const double* s2, double* s3) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s2[(3 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s2[(3 + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s3[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_55(long long i, long long n, const double* s11, double* s3) {
  int64_t v127[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v127[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s3[v127[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s3[v127[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s11[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s11[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s3[(v127[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_56(long long i, long long n, const double* s10, const double* s3, double* s9) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s3[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s3[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s10[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s10[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec_st(&s9[(i) + 0], ((l * b) + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_57(long long i, long long n, double* s15, const double* s9) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s9[(21 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s9[(21 + ((i + k) < 17 ? (i + k) : 17))];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.029999999999999999;
  lanes_8_8_8_8_vec_st(&s15[(i) + 0], (l / b), n);
}
static inline __attribute__((always_inline)) void lanes_58(long long i, long long n, double* s16) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s16[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_59(long long i, long long n, const double* s15, double* s16) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s15[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s15[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s16[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_60(long long i, long long n, const double* s15, double* s16) {
  int64_t v128[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v128[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s16[v128[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s16[v128[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s15[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s15[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s16[(v128[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_61(long long i, long long n, const double* s16, double* s20, const double* s6) {
  int64_t v130[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v130[k] = (1 + ((i + k) < 5 ? (i + k) : 5));
  int64_t v131[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v131[k] = (3 * v130[k]);
  double ls[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) ls[k] = s16[(v131[k] + 0)];
  lanes_2_4_8_8_vec l = *(const lanes_2_4_8_8_vec_mem*)ls;
  lanes_2_4_8_8_vec lane_v0_5 = l;
  double l_2s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_2s[k] = s6[((3 + v131[k]) + 0)];
  lanes_2_4_8_8_vec l_2 = *(const lanes_2_4_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_3s[k] = s6[(v131[k] + 0)];
  lanes_2_4_8_8_vec l_3 = *(const lanes_2_4_8_8_vec_mem*)l_3s;
  lanes_2_4_8_8_vec lane_v1_5 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_4s[k] = s16[(v131[k] + 1)];
  lanes_2_4_8_8_vec l_4 = *(const lanes_2_4_8_8_vec_mem*)l_4s;
  lanes_2_4_8_8_vec lane_v2_5 = l_4;
  double l_5s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_5s[k] = s6[((3 + v131[k]) + 1)];
  lanes_2_4_8_8_vec l_5 = *(const lanes_2_4_8_8_vec_mem*)l_5s;
  double l_6s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_6s[k] = s6[(v131[k] + 1)];
  lanes_2_4_8_8_vec l_6 = *(const lanes_2_4_8_8_vec_mem*)l_6s;
  lanes_2_4_8_8_vec lane_v3_5 = (l_5 - l_6);
  double l_7s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_7s[k] = s16[(v131[k] + 2)];
  lanes_2_4_8_8_vec l_7 = *(const lanes_2_4_8_8_vec_mem*)l_7s;
  lanes_2_4_8_8_vec lane_v4_5 = l_7;
  double l_8s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_8s[k] = s6[((3 + v131[k]) + 2)];
  lanes_2_4_8_8_vec l_8 = *(const lanes_2_4_8_8_vec_mem*)l_8s;
  double l_9s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_9s[k] = s6[(v131[k] + 2)];
  lanes_2_4_8_8_vec l_9 = *(const lanes_2_4_8_8_vec_mem*)l_9s;
  lanes_2_4_8_8_vec lane_v5_5 = (l_8 - l_9);
  lanes_2_4_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v6_5 = ((((lane_v0_5 * lane_v1_5) + (lane_v2_5 * lane_v3_5)) + (lane_v4_5 * lane_v5_5)) * b);
  lanes_2_4_8_8_vec lane_v7_5 = lanes_2_4_8_8_vec_sqrt((((lane_v1_5 * lane_v1_5) + (lane_v3_5 * lane_v3_5)) + (lane_v5_5 * lane_v5_5)));
  lanes_2_4_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_2[k] = 0.5;
  lanes_2_4_8_8_vec lane_v9_5 = (b_2 / lane_v7_5);
  lanes_2_4_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_3[k] = 2.0;
  lanes_2_4_8_8_vec lane_v10_5 = (lane_v9_5 * (b_3 * lane_v1_5));
  lanes_2_4_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_4[k] = 0.0054999999999999997;
  lanes_2_4_8_8_vec lane_v8_5 = (b_4 / lane_v7_5);
  lanes_2_4_8_8_vec lane_v11_5 = ((lane_v8_5 * lane_v10_5) / lane_v7_5);
  lanes_2_4_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_5[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v12_5 = ((lane_v0_5 * b_5) * lane_v8_5);
  lanes_2_4_8_8_vec lane_v13_3 = ((lane_v6_5 * lane_v8_5) / lane_v7_5);
  lanes_2_4_8_8_vec lane_v14_3 = (lane_v13_3 * ((lane_v9_5 * lane_v10_5) / lane_v7_5));
  lanes_2_4_8_8_vec lane_v15_3 = ((((((lane_v6_5 * lane_v11_5) - lane_v12_5) + (lane_v13_3 * lane_v10_5)) / lane_v7_5) * lane_v9_5) + lane_v14_3);
  lanes_2_4_8_8_vec lane_v16_3 = (lane_v13_3 * lane_v9_5);
  lanes_2_4_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_6[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v17_3 = (b_6 * lane_v11_5);
  lanes_2_4_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_7[k] = 2.0;
  lanes_2_4_8_8_vec lane_v18_3 = ((b_7 * ((lane_v15_3 * lane_v1_5) - lane_v16_3)) - (lane_v0_5 * lane_v17_3));
  lanes_2_4_8_8_vec r = (-lane_v18_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 0)) + 0] = r[k];
  lanes_2_4_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_8[k] = 2.0;
  lanes_2_4_8_8_vec lane_v19_3 = ((b_8 * (lane_v15_3 * lane_v3_5)) - (lane_v2_5 * lane_v17_3));
  lanes_2_4_8_8_vec r_2 = (-lane_v19_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 1)) + 0] = r_2[k];
  lanes_2_4_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_9[k] = 2.0;
  lanes_2_4_8_8_vec lane_v20_3 = ((b_9 * (lane_v15_3 * lane_v5_5)) - (lane_v4_5 * lane_v17_3));
  lanes_2_4_8_8_vec r_3 = (-lane_v20_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 2)) + 0] = r_3[k];
  lanes_2_4_8_8_vec r_4 = lane_v18_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 3)) + 0] = r_4[k];
  lanes_2_4_8_8_vec r_5 = lane_v19_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 4)) + 0] = r_5[k];
  lanes_2_4_8_8_vec r_6 = lane_v20_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 5)) + 0] = r_6[k];
  lanes_2_4_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_10[k] = 2.0;
  lanes_2_4_8_8_vec lane_v21_3 = (lane_v9_5 * (b_10 * lane_v3_5));
  lanes_2_4_8_8_vec lane_v22_3 = ((lane_v8_5 * lane_v21_3) / lane_v7_5);
  lanes_2_4_8_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_11[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v23_3 = ((lane_v2_5 * b_11) * lane_v8_5);
  lanes_2_4_8_8_vec lane_v24_3 = (lane_v13_3 * ((lane_v9_5 * lane_v21_3) / lane_v7_5));
  lanes_2_4_8_8_vec lane_v25_3 = ((((((lane_v6_5 * lane_v22_3) - lane_v23_3) + (lane_v13_3 * lane_v21_3)) / lane_v7_5) * lane_v9_5) + lane_v24_3);
  lanes_2_4_8_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_12[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v26_3 = (b_12 * lane_v22_3);
  lanes_2_4_8_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_13[k] = 2.0;
  lanes_2_4_8_8_vec lane_v27_3 = ((b_13 * (lane_v25_3 * lane_v1_5)) - (lane_v0_5 * lane_v26_3));
  lanes_2_4_8_8_vec r_7 = (-lane_v27_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 6)) + 0] = r_7[k];
  lanes_2_4_8_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_14[k] = 2.0;
  lanes_2_4_8_8_vec lane_v28_3 = ((b_14 * ((lane_v25_3 * lane_v3_5) - lane_v16_3)) - (lane_v2_5 * lane_v26_3));
  lanes_2_4_8_8_vec r_8 = (-lane_v28_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 7)) + 0] = r_8[k];
  lanes_2_4_8_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_15[k] = 2.0;
  lanes_2_4_8_8_vec lane_v29_3 = ((b_15 * (lane_v25_3 * lane_v5_5)) - (lane_v4_5 * lane_v26_3));
  lanes_2_4_8_8_vec r_9 = (-lane_v29_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 8)) + 0] = r_9[k];
  lanes_2_4_8_8_vec r_10 = lane_v27_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 9)) + 0] = r_10[k];
  lanes_2_4_8_8_vec r_11 = lane_v28_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 10)) + 0] = r_11[k];
  lanes_2_4_8_8_vec r_12 = lane_v29_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 11)) + 0] = r_12[k];
  lanes_2_4_8_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_16[k] = 2.0;
  lanes_2_4_8_8_vec lane_v30_3 = (lane_v9_5 * (b_16 * lane_v5_5));
  lanes_2_4_8_8_vec lane_v31_3 = ((lane_v8_5 * lane_v30_3) / lane_v7_5);
  lanes_2_4_8_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_17[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v32_3 = ((lane_v4_5 * b_17) * lane_v8_5);
  lanes_2_4_8_8_vec lane_v33_3 = (lane_v13_3 * ((lane_v9_5 * lane_v30_3) / lane_v7_5));
  lanes_2_4_8_8_vec lane_v34_3 = ((((((lane_v6_5 * lane_v31_3) - lane_v32_3) + (lane_v13_3 * lane_v30_3)) / lane_v7_5) * lane_v9_5) + lane_v33_3);
  lanes_2_4_8_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_18[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v35_3 = (b_18 * lane_v31_3);
  lanes_2_4_8_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_19[k] = 2.0;
  lanes_2_4_8_8_vec lane_v36_3 = ((b_19 * (lane_v34_3 * lane_v1_5)) - (lane_v0_5 * lane_v35_3));
  lanes_2_4_8_8_vec r_13 = (-lane_v36_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 12)) + 0] = r_13[k];
  lanes_2_4_8_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_20[k] = 2.0;
  lanes_2_4_8_8_vec lane_v37_3 = ((b_20 * (lane_v34_3 * lane_v3_5)) - (lane_v2_5 * lane_v35_3));
  lanes_2_4_8_8_vec r_14 = (-lane_v37_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 13)) + 0] = r_14[k];
  lanes_2_4_8_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_21[k] = 2.0;
  lanes_2_4_8_8_vec lane_v38_3 = ((b_21 * ((lane_v34_3 * lane_v5_5) - lane_v16_3)) - (lane_v4_5 * lane_v35_3));
  lanes_2_4_8_8_vec r_15 = (-lane_v38_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 14)) + 0] = r_15[k];
  lanes_2_4_8_8_vec r_16 = lane_v36_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 15)) + 0] = r_16[k];
  lanes_2_4_8_8_vec r_17 = lane_v37_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 16)) + 0] = r_17[k];
  lanes_2_4_8_8_vec r_18 = lane_v38_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 17)) + 0] = r_18[k];
  lanes_2_4_8_8_vec lane_v39_3 = (((((lane_v12_5 - (lane_v6_5 * lane_v11_5)) - (lane_v13_3 * lane_v10_5)) / lane_v7_5) * lane_v9_5) - lane_v14_3);
  lanes_2_4_8_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_22[k] = 2.0;
  lanes_2_4_8_8_vec lane_v40_3 = ((lane_v0_5 * lane_v17_3) + (b_22 * ((lane_v39_3 * lane_v1_5) + lane_v16_3)));
  lanes_2_4_8_8_vec r_19 = (-lane_v40_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 18)) + 0] = r_19[k];
  lanes_2_4_8_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_23[k] = 2.0;
  lanes_2_4_8_8_vec lane_v41_3 = ((lane_v2_5 * lane_v17_3) + (b_23 * (lane_v39_3 * lane_v3_5)));
  lanes_2_4_8_8_vec r_20 = (-lane_v41_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 19)) + 0] = r_20[k];
  lanes_2_4_8_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_24[k] = 2.0;
  lanes_2_4_8_8_vec lane_v42_3 = ((lane_v4_5 * lane_v17_3) + (b_24 * (lane_v39_3 * lane_v5_5)));
  lanes_2_4_8_8_vec r_21 = (-lane_v42_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 20)) + 0] = r_21[k];
  lanes_2_4_8_8_vec r_22 = lane_v40_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 21)) + 0] = r_22[k];
  lanes_2_4_8_8_vec r_23 = lane_v41_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 22)) + 0] = r_23[k];
  lanes_2_4_8_8_vec r_24 = lane_v42_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 23)) + 0] = r_24[k];
  lanes_2_4_8_8_vec lane_v43_3 = (((((lane_v23_3 - (lane_v6_5 * lane_v22_3)) - (lane_v13_3 * lane_v21_3)) / lane_v7_5) * lane_v9_5) - lane_v24_3);
  lanes_2_4_8_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_25[k] = 2.0;
  lanes_2_4_8_8_vec lane_v44_3 = ((lane_v0_5 * lane_v26_3) + (b_25 * (lane_v43_3 * lane_v1_5)));
  lanes_2_4_8_8_vec r_25 = (-lane_v44_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 24)) + 0] = r_25[k];
  lanes_2_4_8_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_26[k] = 2.0;
  lanes_2_4_8_8_vec lane_v45_3 = ((lane_v2_5 * lane_v26_3) + (b_26 * ((lane_v43_3 * lane_v3_5) + lane_v16_3)));
  lanes_2_4_8_8_vec r_26 = (-lane_v45_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 25)) + 0] = r_26[k];
  lanes_2_4_8_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_27[k] = 2.0;
  lanes_2_4_8_8_vec lane_v46_3 = ((lane_v4_5 * lane_v26_3) + (b_27 * (lane_v43_3 * lane_v5_5)));
  lanes_2_4_8_8_vec r_27 = (-lane_v46_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 26)) + 0] = r_27[k];
  lanes_2_4_8_8_vec r_28 = lane_v44_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 27)) + 0] = r_28[k];
  lanes_2_4_8_8_vec r_29 = lane_v45_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 28)) + 0] = r_29[k];
  lanes_2_4_8_8_vec r_30 = lane_v46_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 29)) + 0] = r_30[k];
  lanes_2_4_8_8_vec lane_v47_3 = (((((lane_v32_3 - (lane_v6_5 * lane_v31_3)) - (lane_v13_3 * lane_v30_3)) / lane_v7_5) * lane_v9_5) - lane_v33_3);
  lanes_2_4_8_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_28[k] = 2.0;
  lanes_2_4_8_8_vec lane_v48_3 = ((lane_v0_5 * lane_v35_3) + (b_28 * (lane_v47_3 * lane_v1_5)));
  lanes_2_4_8_8_vec r_31 = (-lane_v48_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 30)) + 0] = r_31[k];
  lanes_2_4_8_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_29[k] = 2.0;
  lanes_2_4_8_8_vec lane_v49_3 = ((lane_v2_5 * lane_v35_3) + (b_29 * (lane_v47_3 * lane_v3_5)));
  lanes_2_4_8_8_vec r_32 = (-lane_v49_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 31)) + 0] = r_32[k];
  lanes_2_4_8_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_30[k] = 2.0;
  lanes_2_4_8_8_vec lane_v50_3 = ((lane_v4_5 * lane_v35_3) + (b_30 * ((lane_v47_3 * lane_v5_5) + lane_v16_3)));
  lanes_2_4_8_8_vec r_33 = (-lane_v50_3);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 32)) + 0] = r_33[k];
  lanes_2_4_8_8_vec r_34 = lane_v48_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 33)) + 0] = r_34[k];
  lanes_2_4_8_8_vec r_35 = lane_v49_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 34)) + 0] = r_35[k];
  lanes_2_4_8_8_vec r_36 = lane_v50_3;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 35)) + 0] = r_36[k];
  lanes_2_4_8_8_vec b_31;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_31[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec b_32;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_32[k] = 1.0;
  lanes_2_4_8_8_vec lane_v51 = (b_31 * (b_32 - lane_v8_5));
  lanes_2_4_8_8_vec b_33;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_33[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v52 = ((((lane_v1_5 * b_33) * lane_v8_5) / lane_v7_5) * lane_v9_5);
  lanes_2_4_8_8_vec b_34;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_34[k] = 2.0;
  lanes_2_4_8_8_vec lane_v53 = (lane_v51 + (b_34 * (lane_v52 * lane_v1_5)));
  lanes_2_4_8_8_vec r_37 = (-lane_v53);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 36)) + 0] = r_37[k];
  lanes_2_4_8_8_vec b_35;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_35[k] = 2.0;
  lanes_2_4_8_8_vec lane_v54 = (b_35 * (lane_v52 * lane_v3_5));
  lanes_2_4_8_8_vec r_38 = (-lane_v54);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 37)) + 0] = r_38[k];
  lanes_2_4_8_8_vec b_36;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_36[k] = 2.0;
  lanes_2_4_8_8_vec lane_v55 = (b_36 * (lane_v52 * lane_v5_5));
  lanes_2_4_8_8_vec r_39 = (-lane_v55);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 38)) + 0] = r_39[k];
  lanes_2_4_8_8_vec r_40 = lane_v53;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 39)) + 0] = r_40[k];
  lanes_2_4_8_8_vec r_41 = lane_v54;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 40)) + 0] = r_41[k];
  lanes_2_4_8_8_vec r_42 = lane_v55;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 41)) + 0] = r_42[k];
  lanes_2_4_8_8_vec b_37;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_37[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v56 = ((((lane_v3_5 * b_37) * lane_v8_5) / lane_v7_5) * lane_v9_5);
  lanes_2_4_8_8_vec b_38;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_38[k] = 2.0;
  lanes_2_4_8_8_vec lane_v57 = (b_38 * (lane_v56 * lane_v1_5));
  lanes_2_4_8_8_vec r_43 = (-lane_v57);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 42)) + 0] = r_43[k];
  lanes_2_4_8_8_vec b_39;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_39[k] = 2.0;
  lanes_2_4_8_8_vec lane_v58 = (lane_v51 + (b_39 * (lane_v56 * lane_v3_5)));
  lanes_2_4_8_8_vec r_44 = (-lane_v58);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 43)) + 0] = r_44[k];
  lanes_2_4_8_8_vec b_40;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_40[k] = 2.0;
  lanes_2_4_8_8_vec lane_v59 = (b_40 * (lane_v56 * lane_v5_5));
  lanes_2_4_8_8_vec r_45 = (-lane_v59);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 44)) + 0] = r_45[k];
  lanes_2_4_8_8_vec r_46 = lane_v57;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 45)) + 0] = r_46[k];
  lanes_2_4_8_8_vec r_47 = lane_v58;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 46)) + 0] = r_47[k];
  lanes_2_4_8_8_vec r_48 = lane_v59;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 47)) + 0] = r_48[k];
  lanes_2_4_8_8_vec b_41;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_41[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v60 = ((((lane_v5_5 * b_41) * lane_v8_5) / lane_v7_5) * lane_v9_5);
  lanes_2_4_8_8_vec b_42;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_42[k] = 2.0;
  lanes_2_4_8_8_vec lane_v61 = (b_42 * (lane_v60 * lane_v1_5));
  lanes_2_4_8_8_vec r_49 = (-lane_v61);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 48)) + 0] = r_49[k];
  lanes_2_4_8_8_vec b_43;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_43[k] = 2.0;
  lanes_2_4_8_8_vec lane_v62 = (b_43 * (lane_v60 * lane_v3_5));
  lanes_2_4_8_8_vec r_50 = (-lane_v62);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 49)) + 0] = r_50[k];
  lanes_2_4_8_8_vec b_44;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_44[k] = 2.0;
  lanes_2_4_8_8_vec lane_v63 = (lane_v51 + (b_44 * (lane_v60 * lane_v5_5)));
  lanes_2_4_8_8_vec r_51 = (-lane_v63);
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 50)) + 0] = r_51[k];
  lanes_2_4_8_8_vec r_52 = lane_v61;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 51)) + 0] = r_52[k];
  lanes_2_4_8_8_vec r_53 = lane_v62;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 52)) + 0] = r_53[k];
  lanes_2_4_8_8_vec r_54 = lane_v63;
  for (long long k = 0; k < n; ++k) s20[(((v130[k] * 54) + 53)) + 0] = r_54[k];
}
static inline __attribute__((always_inline)) void lanes_62(long long i, long long n, const double* s20, double* s21) {
  int64_t v132[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v132[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v133[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v133[k] = (((v132[k] / 6) * 18) + (v132[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[(((v133[k] / 18) * 36) + v133[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s21[(v132[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_63(long long i, long long n, const double* s20, double* s21) {
  int64_t v139[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v139[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v140[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v140[k] = (6 + (((v139[k] / 6) * 18) + (v139[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[(((v140[k] / 18) * 36) + v140[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s21[(v139[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_64(long long i, long long n, const double* s20, double* s22) {
  int64_t v147[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v147[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v148[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v148[k] = (12 + (((v147[k] / 6) * 18) + (v147[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[(((v148[k] / 18) * 36) + v148[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s22[(v147[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_65(long long i, long long n, const double* s20, double* s21) {
  int64_t v155[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v155[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v156[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v156[k] = (((v155[k] / 6) * 18) + (v155[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[((18 + ((v156[k] / 18) * 36)) + v156[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s21[(v155[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_66(long long i, long long n, const double* s20, double* s22) {
  int64_t v163[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v163[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v164[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v164[k] = (6 + (((v163[k] / 6) * 18) + (v163[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[((18 + ((v164[k] / 18) * 36)) + v164[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s22[(v163[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_67(long long i, long long n, const double* s20, double* s21) {
  int64_t v171[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v171[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v172[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v172[k] = (12 + (((v171[k] / 6) * 18) + (v171[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[((18 + ((v172[k] / 18) * 36)) + v172[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s21[(v171[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_68(long long i, long long n, const double* s17, double* s21) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s17[(((((i + k) < 755 ? (i + k) : 755) / 18) * 39) + (21 + (((i + k) < 755 ? (i + k) : 755) % 18)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.029999999999999999;
  lanes_8_8_8_8_vec_st(&s21[(i) + 0], (l / b), n);
}
static inline __attribute__((always_inline)) void lanes_69(long long i, long long n, const double* s21, double* s22) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s21[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s21[((i + k) < 755 ? (i + k) : 755)];
  lanes_8_8_8_8_vec_st(&s22[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_70(long long i, long long n, double* s23) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s23[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_71(long long i, long long n, const double* s20, double* s21) {
  int64_t v180[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v180[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v181[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v181[k] = (((v180[k] / 6) * 18) + (v180[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[((36 + ((v181[k] / 18) * 36)) + v181[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s21[(v180[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_72(long long i, long long n, double* s12, const double* s20) {
  int64_t v187[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v187[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v188[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v188[k] = (6 + (((v187[k] / 6) * 18) + (v187[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[((36 + ((v188[k] / 18) * 36)) + v188[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s12[(v187[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_73(long long i, long long n, const double* s20, double* s21) {
  int64_t v194[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v194[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v195[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v195[k] = (12 + (((v194[k] / 6) * 18) + (v194[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[((36 + ((v195[k] / 18) * 36)) + v195[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s21[(v194[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_74(long long i, long long n, double* s20) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s20[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_75(long long i, long long n, double* s12, const double* s20) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s20[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s20[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec_st(&s12[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_76(long long i, long long n, const double* s12, double* s17, const double* s18) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s18[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s18[((i + k) < 125 ? (i + k) : 125)];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s12[(((((i + k) < 125 ? (i + k) : 125) / 3) * 39) + (18 + (((i + k) < 125 ? (i + k) : 125) % 3)))];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s17[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_77(long long i, long long n, const double* s17, double* s18, const double* t122) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s17[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s17[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&t122[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = t122[((i + k) < 125 ? (i + k) : 125)];
  lanes_8_8_8_8_vec_st(&s18[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_78(long long i, long long n, const double* s13, double* s17, const double* s4) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s4[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s4[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s13[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s13[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s17[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_79(long long i, long long n, const double* s17, const double* s20, double* s4) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s17[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s17[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s20[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s20[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_80(long long i, long long n, double* s13, const double* z) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&z[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = z[((i + k) < 20 ? (i + k) : 20)];
  lanes_8_8_8_8_vec_st(&s13[((3 + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_81(long long i, long long n, const double* s16, double* s17, const double* s6) {
  int64_t v208[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v208[k] = (1 + ((i + k) < 5 ? (i + k) : 5));
  int64_t v209[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v209[k] = (3 * v208[k]);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s16[(v209[k] + 0)];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  lanes_4_8_8_8_vec lane_v0_6 = l;
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s6[((3 + v209[k]) + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s6[(v209[k] + 0)];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  lanes_4_8_8_8_vec lane_v1_6 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s6[((3 + v209[k]) + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s6[(v209[k] + 1)];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  lanes_4_8_8_8_vec lane_v2_6 = (l_4 - l_5);
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s6[((3 + v209[k]) + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  double l_7s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_7s[k] = s6[(v209[k] + 2)];
  lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)l_7s;
  lanes_4_8_8_8_vec lane_v3_6 = (l_6 - l_7);
  double l_8s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_8s[k] = s16[(v209[k] + 1)];
  lanes_4_8_8_8_vec l_8 = *(const lanes_4_8_8_8_vec_mem*)l_8s;
  lanes_4_8_8_8_vec lane_v7_6 = l_8;
  double l_9s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_9s[k] = s16[(v209[k] + 2)];
  lanes_4_8_8_8_vec l_9 = *(const lanes_4_8_8_8_vec_mem*)l_9s;
  lanes_4_8_8_8_vec lane_v8_6 = l_9;
  lanes_4_8_8_8_vec lane_v4_6 = lanes_4_8_8_8_vec_sqrt((((lane_v1_6 * lane_v1_6) + (lane_v2_6 * lane_v2_6)) + (lane_v3_6 * lane_v3_6)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec lane_v5_6 = (b / lane_v4_6);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.0;
  lanes_4_8_8_8_vec lane_v6_6 = (b_2 * (b_3 - lane_v5_6));
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 0.5;
  lanes_4_8_8_8_vec lane_v9_6 = (((((((lane_v0_6 * lane_v1_6) + (lane_v7_6 * lane_v2_6)) + (lane_v8_6 * lane_v3_6)) * b_4) * lane_v5_6) / lane_v4_6) * (b_5 / lane_v4_6));
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec lane_v10_6 = ((lane_v0_6 * lane_v6_6) + (b_6 * (lane_v9_6 * lane_v1_6)));
  lanes_4_8_8_8_vec r = (-lane_v10_6);
  for (long long k = 0; k < n; ++k) s17[(((v208[k] * 6) + 0)) + 0] = r[k];
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 2.0;
  lanes_4_8_8_8_vec lane_v11_6 = ((lane_v7_6 * lane_v6_6) + (b_7 * (lane_v9_6 * lane_v2_6)));
  lanes_4_8_8_8_vec r_2 = (-lane_v11_6);
  for (long long k = 0; k < n; ++k) s17[(((v208[k] * 6) + 1)) + 0] = r_2[k];
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec lane_v12_6 = ((lane_v8_6 * lane_v6_6) + (b_8 * (lane_v9_6 * lane_v3_6)));
  lanes_4_8_8_8_vec r_3 = (-lane_v12_6);
  for (long long k = 0; k < n; ++k) s17[(((v208[k] * 6) + 2)) + 0] = r_3[k];
  lanes_4_8_8_8_vec r_4 = lane_v10_6;
  for (long long k = 0; k < n; ++k) s17[(((v208[k] * 6) + 3)) + 0] = r_4[k];
  lanes_4_8_8_8_vec r_5 = lane_v11_6;
  for (long long k = 0; k < n; ++k) s17[(((v208[k] * 6) + 4)) + 0] = r_5[k];
  lanes_4_8_8_8_vec r_6 = lane_v12_6;
  for (long long k = 0; k < n; ++k) s17[(((v208[k] * 6) + 5)) + 0] = r_6[k];
}
static inline __attribute__((always_inline)) void lanes_82(long long i, long long n, double* s0, const double* s17) {
  int64_t v210[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v210[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s17[(((v210[k] / 3) * 3) + v210[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s0[(v210[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_83(long long i, long long n, double* s0, const double* s17) {
  int64_t v211[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v211[k] = (3 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[v211[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[v211[k]];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s17[((3 + ((((i + k) < 20 ? (i + k) : 20) / 3) * 3)) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s0[(v211[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_84(long long i, long long n, double* s1) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_85(long long i, long long n, const double* s0, double* s1) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[(3 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[(3 + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_86(long long i, long long n, double* s1, const double* s9) {
  int64_t v212[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v212[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[v212[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[v212[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s9[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s9[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s1[(v212[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_87(long long i, long long n, const double* s1, double* s6, const double* s8) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s8[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s8[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s1[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.040000000000000001;
  lanes_8_8_8_8_vec_st(&s6[(i) + 0], (l + (l_2 * b)), n);
}
static inline __attribute__((always_inline)) void lanes_88(long long i, long long n, double* s15, const double* s6) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s6[(21 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s6[(21 + ((i + k) < 17 ? (i + k) : 17))];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.029999999999999999;
  lanes_8_8_8_8_vec_st(&s15[(i) + 0], (l / b), n);
}
static inline __attribute__((always_inline)) void lanes_89(long long i, long long n, double* s16) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s16[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_90(long long i, long long n, const double* s15, double* s16) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s15[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s15[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s16[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_91(long long i, long long n, const double* s15, double* s16) {
  int64_t v213[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v213[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s16[v213[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s16[v213[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s15[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s15[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s16[(v213[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_92(long long i, long long n, const double* s13, const double* s16, double* s20) {
  int64_t v215[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v215[k] = (1 + ((i + k) < 5 ? (i + k) : 5));
  int64_t v216[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v216[k] = (3 * v215[k]);
  double ls[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) ls[k] = s16[(v216[k] + 0)];
  lanes_2_4_8_8_vec l = *(const lanes_2_4_8_8_vec_mem*)ls;
  lanes_2_4_8_8_vec lane_v0_7 = l;
  double l_2s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_2s[k] = s13[((3 + v216[k]) + 0)];
  lanes_2_4_8_8_vec l_2 = *(const lanes_2_4_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_3s[k] = s13[(v216[k] + 0)];
  lanes_2_4_8_8_vec l_3 = *(const lanes_2_4_8_8_vec_mem*)l_3s;
  lanes_2_4_8_8_vec lane_v1_7 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_4s[k] = s16[(v216[k] + 1)];
  lanes_2_4_8_8_vec l_4 = *(const lanes_2_4_8_8_vec_mem*)l_4s;
  lanes_2_4_8_8_vec lane_v2_7 = l_4;
  double l_5s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_5s[k] = s13[((3 + v216[k]) + 1)];
  lanes_2_4_8_8_vec l_5 = *(const lanes_2_4_8_8_vec_mem*)l_5s;
  double l_6s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_6s[k] = s13[(v216[k] + 1)];
  lanes_2_4_8_8_vec l_6 = *(const lanes_2_4_8_8_vec_mem*)l_6s;
  lanes_2_4_8_8_vec lane_v3_7 = (l_5 - l_6);
  double l_7s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_7s[k] = s16[(v216[k] + 2)];
  lanes_2_4_8_8_vec l_7 = *(const lanes_2_4_8_8_vec_mem*)l_7s;
  lanes_2_4_8_8_vec lane_v4_7 = l_7;
  double l_8s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_8s[k] = s13[((3 + v216[k]) + 2)];
  lanes_2_4_8_8_vec l_8 = *(const lanes_2_4_8_8_vec_mem*)l_8s;
  double l_9s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_9s[k] = s13[(v216[k] + 2)];
  lanes_2_4_8_8_vec l_9 = *(const lanes_2_4_8_8_vec_mem*)l_9s;
  lanes_2_4_8_8_vec lane_v5_7 = (l_8 - l_9);
  lanes_2_4_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v6_7 = ((((lane_v0_7 * lane_v1_7) + (lane_v2_7 * lane_v3_7)) + (lane_v4_7 * lane_v5_7)) * b);
  lanes_2_4_8_8_vec lane_v7_7 = lanes_2_4_8_8_vec_sqrt((((lane_v1_7 * lane_v1_7) + (lane_v3_7 * lane_v3_7)) + (lane_v5_7 * lane_v5_7)));
  lanes_2_4_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_2[k] = 0.5;
  lanes_2_4_8_8_vec lane_v9_7 = (b_2 / lane_v7_7);
  lanes_2_4_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_3[k] = 2.0;
  lanes_2_4_8_8_vec lane_v10_7 = (lane_v9_7 * (b_3 * lane_v1_7));
  lanes_2_4_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_4[k] = 0.0054999999999999997;
  lanes_2_4_8_8_vec lane_v8_7 = (b_4 / lane_v7_7);
  lanes_2_4_8_8_vec lane_v11_7 = ((lane_v8_7 * lane_v10_7) / lane_v7_7);
  lanes_2_4_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_5[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v12_7 = ((lane_v0_7 * b_5) * lane_v8_7);
  lanes_2_4_8_8_vec lane_v13_4 = ((lane_v6_7 * lane_v8_7) / lane_v7_7);
  lanes_2_4_8_8_vec lane_v14_4 = (lane_v13_4 * ((lane_v9_7 * lane_v10_7) / lane_v7_7));
  lanes_2_4_8_8_vec lane_v15_4 = ((((((lane_v6_7 * lane_v11_7) - lane_v12_7) + (lane_v13_4 * lane_v10_7)) / lane_v7_7) * lane_v9_7) + lane_v14_4);
  lanes_2_4_8_8_vec lane_v16_4 = (lane_v13_4 * lane_v9_7);
  lanes_2_4_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_6[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v17_4 = (b_6 * lane_v11_7);
  lanes_2_4_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_7[k] = 2.0;
  lanes_2_4_8_8_vec lane_v18_4 = ((b_7 * ((lane_v15_4 * lane_v1_7) - lane_v16_4)) - (lane_v0_7 * lane_v17_4));
  lanes_2_4_8_8_vec r = (-lane_v18_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 0)) + 0] = r[k];
  lanes_2_4_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_8[k] = 2.0;
  lanes_2_4_8_8_vec lane_v19_4 = ((b_8 * (lane_v15_4 * lane_v3_7)) - (lane_v2_7 * lane_v17_4));
  lanes_2_4_8_8_vec r_2 = (-lane_v19_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 1)) + 0] = r_2[k];
  lanes_2_4_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_9[k] = 2.0;
  lanes_2_4_8_8_vec lane_v20_4 = ((b_9 * (lane_v15_4 * lane_v5_7)) - (lane_v4_7 * lane_v17_4));
  lanes_2_4_8_8_vec r_3 = (-lane_v20_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 2)) + 0] = r_3[k];
  lanes_2_4_8_8_vec r_4 = lane_v18_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 3)) + 0] = r_4[k];
  lanes_2_4_8_8_vec r_5 = lane_v19_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 4)) + 0] = r_5[k];
  lanes_2_4_8_8_vec r_6 = lane_v20_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 5)) + 0] = r_6[k];
  lanes_2_4_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_10[k] = 2.0;
  lanes_2_4_8_8_vec lane_v21_4 = (lane_v9_7 * (b_10 * lane_v3_7));
  lanes_2_4_8_8_vec lane_v22_4 = ((lane_v8_7 * lane_v21_4) / lane_v7_7);
  lanes_2_4_8_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_11[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v23_4 = ((lane_v2_7 * b_11) * lane_v8_7);
  lanes_2_4_8_8_vec lane_v24_4 = (lane_v13_4 * ((lane_v9_7 * lane_v21_4) / lane_v7_7));
  lanes_2_4_8_8_vec lane_v25_4 = ((((((lane_v6_7 * lane_v22_4) - lane_v23_4) + (lane_v13_4 * lane_v21_4)) / lane_v7_7) * lane_v9_7) + lane_v24_4);
  lanes_2_4_8_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_12[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v26_4 = (b_12 * lane_v22_4);
  lanes_2_4_8_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_13[k] = 2.0;
  lanes_2_4_8_8_vec lane_v27_4 = ((b_13 * (lane_v25_4 * lane_v1_7)) - (lane_v0_7 * lane_v26_4));
  lanes_2_4_8_8_vec r_7 = (-lane_v27_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 6)) + 0] = r_7[k];
  lanes_2_4_8_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_14[k] = 2.0;
  lanes_2_4_8_8_vec lane_v28_4 = ((b_14 * ((lane_v25_4 * lane_v3_7) - lane_v16_4)) - (lane_v2_7 * lane_v26_4));
  lanes_2_4_8_8_vec r_8 = (-lane_v28_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 7)) + 0] = r_8[k];
  lanes_2_4_8_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_15[k] = 2.0;
  lanes_2_4_8_8_vec lane_v29_4 = ((b_15 * (lane_v25_4 * lane_v5_7)) - (lane_v4_7 * lane_v26_4));
  lanes_2_4_8_8_vec r_9 = (-lane_v29_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 8)) + 0] = r_9[k];
  lanes_2_4_8_8_vec r_10 = lane_v27_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 9)) + 0] = r_10[k];
  lanes_2_4_8_8_vec r_11 = lane_v28_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 10)) + 0] = r_11[k];
  lanes_2_4_8_8_vec r_12 = lane_v29_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 11)) + 0] = r_12[k];
  lanes_2_4_8_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_16[k] = 2.0;
  lanes_2_4_8_8_vec lane_v30_4 = (lane_v9_7 * (b_16 * lane_v5_7));
  lanes_2_4_8_8_vec lane_v31_4 = ((lane_v8_7 * lane_v30_4) / lane_v7_7);
  lanes_2_4_8_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_17[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v32_4 = ((lane_v4_7 * b_17) * lane_v8_7);
  lanes_2_4_8_8_vec lane_v33_4 = (lane_v13_4 * ((lane_v9_7 * lane_v30_4) / lane_v7_7));
  lanes_2_4_8_8_vec lane_v34_4 = ((((((lane_v6_7 * lane_v31_4) - lane_v32_4) + (lane_v13_4 * lane_v30_4)) / lane_v7_7) * lane_v9_7) + lane_v33_4);
  lanes_2_4_8_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_18[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v35_4 = (b_18 * lane_v31_4);
  lanes_2_4_8_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_19[k] = 2.0;
  lanes_2_4_8_8_vec lane_v36_4 = ((b_19 * (lane_v34_4 * lane_v1_7)) - (lane_v0_7 * lane_v35_4));
  lanes_2_4_8_8_vec r_13 = (-lane_v36_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 12)) + 0] = r_13[k];
  lanes_2_4_8_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_20[k] = 2.0;
  lanes_2_4_8_8_vec lane_v37_4 = ((b_20 * (lane_v34_4 * lane_v3_7)) - (lane_v2_7 * lane_v35_4));
  lanes_2_4_8_8_vec r_14 = (-lane_v37_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 13)) + 0] = r_14[k];
  lanes_2_4_8_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_21[k] = 2.0;
  lanes_2_4_8_8_vec lane_v38_4 = ((b_21 * ((lane_v34_4 * lane_v5_7) - lane_v16_4)) - (lane_v4_7 * lane_v35_4));
  lanes_2_4_8_8_vec r_15 = (-lane_v38_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 14)) + 0] = r_15[k];
  lanes_2_4_8_8_vec r_16 = lane_v36_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 15)) + 0] = r_16[k];
  lanes_2_4_8_8_vec r_17 = lane_v37_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 16)) + 0] = r_17[k];
  lanes_2_4_8_8_vec r_18 = lane_v38_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 17)) + 0] = r_18[k];
  lanes_2_4_8_8_vec lane_v39_4 = (((((lane_v12_7 - (lane_v6_7 * lane_v11_7)) - (lane_v13_4 * lane_v10_7)) / lane_v7_7) * lane_v9_7) - lane_v14_4);
  lanes_2_4_8_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_22[k] = 2.0;
  lanes_2_4_8_8_vec lane_v40_4 = ((lane_v0_7 * lane_v17_4) + (b_22 * ((lane_v39_4 * lane_v1_7) + lane_v16_4)));
  lanes_2_4_8_8_vec r_19 = (-lane_v40_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 18)) + 0] = r_19[k];
  lanes_2_4_8_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_23[k] = 2.0;
  lanes_2_4_8_8_vec lane_v41_4 = ((lane_v2_7 * lane_v17_4) + (b_23 * (lane_v39_4 * lane_v3_7)));
  lanes_2_4_8_8_vec r_20 = (-lane_v41_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 19)) + 0] = r_20[k];
  lanes_2_4_8_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_24[k] = 2.0;
  lanes_2_4_8_8_vec lane_v42_4 = ((lane_v4_7 * lane_v17_4) + (b_24 * (lane_v39_4 * lane_v5_7)));
  lanes_2_4_8_8_vec r_21 = (-lane_v42_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 20)) + 0] = r_21[k];
  lanes_2_4_8_8_vec r_22 = lane_v40_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 21)) + 0] = r_22[k];
  lanes_2_4_8_8_vec r_23 = lane_v41_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 22)) + 0] = r_23[k];
  lanes_2_4_8_8_vec r_24 = lane_v42_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 23)) + 0] = r_24[k];
  lanes_2_4_8_8_vec lane_v43_4 = (((((lane_v23_4 - (lane_v6_7 * lane_v22_4)) - (lane_v13_4 * lane_v21_4)) / lane_v7_7) * lane_v9_7) - lane_v24_4);
  lanes_2_4_8_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_25[k] = 2.0;
  lanes_2_4_8_8_vec lane_v44_4 = ((lane_v0_7 * lane_v26_4) + (b_25 * (lane_v43_4 * lane_v1_7)));
  lanes_2_4_8_8_vec r_25 = (-lane_v44_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 24)) + 0] = r_25[k];
  lanes_2_4_8_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_26[k] = 2.0;
  lanes_2_4_8_8_vec lane_v45_4 = ((lane_v2_7 * lane_v26_4) + (b_26 * ((lane_v43_4 * lane_v3_7) + lane_v16_4)));
  lanes_2_4_8_8_vec r_26 = (-lane_v45_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 25)) + 0] = r_26[k];
  lanes_2_4_8_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_27[k] = 2.0;
  lanes_2_4_8_8_vec lane_v46_4 = ((lane_v4_7 * lane_v26_4) + (b_27 * (lane_v43_4 * lane_v5_7)));
  lanes_2_4_8_8_vec r_27 = (-lane_v46_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 26)) + 0] = r_27[k];
  lanes_2_4_8_8_vec r_28 = lane_v44_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 27)) + 0] = r_28[k];
  lanes_2_4_8_8_vec r_29 = lane_v45_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 28)) + 0] = r_29[k];
  lanes_2_4_8_8_vec r_30 = lane_v46_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 29)) + 0] = r_30[k];
  lanes_2_4_8_8_vec lane_v47_4 = (((((lane_v32_4 - (lane_v6_7 * lane_v31_4)) - (lane_v13_4 * lane_v30_4)) / lane_v7_7) * lane_v9_7) - lane_v33_4);
  lanes_2_4_8_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_28[k] = 2.0;
  lanes_2_4_8_8_vec lane_v48_4 = ((lane_v0_7 * lane_v35_4) + (b_28 * (lane_v47_4 * lane_v1_7)));
  lanes_2_4_8_8_vec r_31 = (-lane_v48_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 30)) + 0] = r_31[k];
  lanes_2_4_8_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_29[k] = 2.0;
  lanes_2_4_8_8_vec lane_v49_4 = ((lane_v2_7 * lane_v35_4) + (b_29 * (lane_v47_4 * lane_v3_7)));
  lanes_2_4_8_8_vec r_32 = (-lane_v49_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 31)) + 0] = r_32[k];
  lanes_2_4_8_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_30[k] = 2.0;
  lanes_2_4_8_8_vec lane_v50_4 = ((lane_v4_7 * lane_v35_4) + (b_30 * ((lane_v47_4 * lane_v5_7) + lane_v16_4)));
  lanes_2_4_8_8_vec r_33 = (-lane_v50_4);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 32)) + 0] = r_33[k];
  lanes_2_4_8_8_vec r_34 = lane_v48_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 33)) + 0] = r_34[k];
  lanes_2_4_8_8_vec r_35 = lane_v49_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 34)) + 0] = r_35[k];
  lanes_2_4_8_8_vec r_36 = lane_v50_4;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 35)) + 0] = r_36[k];
  lanes_2_4_8_8_vec b_31;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_31[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec b_32;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_32[k] = 1.0;
  lanes_2_4_8_8_vec lane_v51_2 = (b_31 * (b_32 - lane_v8_7));
  lanes_2_4_8_8_vec b_33;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_33[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v52_2 = ((((lane_v1_7 * b_33) * lane_v8_7) / lane_v7_7) * lane_v9_7);
  lanes_2_4_8_8_vec b_34;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_34[k] = 2.0;
  lanes_2_4_8_8_vec lane_v53_2 = (lane_v51_2 + (b_34 * (lane_v52_2 * lane_v1_7)));
  lanes_2_4_8_8_vec r_37 = (-lane_v53_2);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 36)) + 0] = r_37[k];
  lanes_2_4_8_8_vec b_35;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_35[k] = 2.0;
  lanes_2_4_8_8_vec lane_v54_2 = (b_35 * (lane_v52_2 * lane_v3_7));
  lanes_2_4_8_8_vec r_38 = (-lane_v54_2);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 37)) + 0] = r_38[k];
  lanes_2_4_8_8_vec b_36;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_36[k] = 2.0;
  lanes_2_4_8_8_vec lane_v55_2 = (b_36 * (lane_v52_2 * lane_v5_7));
  lanes_2_4_8_8_vec r_39 = (-lane_v55_2);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 38)) + 0] = r_39[k];
  lanes_2_4_8_8_vec r_40 = lane_v53_2;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 39)) + 0] = r_40[k];
  lanes_2_4_8_8_vec r_41 = lane_v54_2;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 40)) + 0] = r_41[k];
  lanes_2_4_8_8_vec r_42 = lane_v55_2;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 41)) + 0] = r_42[k];
  lanes_2_4_8_8_vec b_37;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_37[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v56_2 = ((((lane_v3_7 * b_37) * lane_v8_7) / lane_v7_7) * lane_v9_7);
  lanes_2_4_8_8_vec b_38;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_38[k] = 2.0;
  lanes_2_4_8_8_vec lane_v57_2 = (b_38 * (lane_v56_2 * lane_v1_7));
  lanes_2_4_8_8_vec r_43 = (-lane_v57_2);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 42)) + 0] = r_43[k];
  lanes_2_4_8_8_vec b_39;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_39[k] = 2.0;
  lanes_2_4_8_8_vec lane_v58_2 = (lane_v51_2 + (b_39 * (lane_v56_2 * lane_v3_7)));
  lanes_2_4_8_8_vec r_44 = (-lane_v58_2);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 43)) + 0] = r_44[k];
  lanes_2_4_8_8_vec b_40;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_40[k] = 2.0;
  lanes_2_4_8_8_vec lane_v59_2 = (b_40 * (lane_v56_2 * lane_v5_7));
  lanes_2_4_8_8_vec r_45 = (-lane_v59_2);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 44)) + 0] = r_45[k];
  lanes_2_4_8_8_vec r_46 = lane_v57_2;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 45)) + 0] = r_46[k];
  lanes_2_4_8_8_vec r_47 = lane_v58_2;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 46)) + 0] = r_47[k];
  lanes_2_4_8_8_vec r_48 = lane_v59_2;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 47)) + 0] = r_48[k];
  lanes_2_4_8_8_vec b_41;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_41[k] = 1.6000000000000001;
  lanes_2_4_8_8_vec lane_v60_2 = ((((lane_v5_7 * b_41) * lane_v8_7) / lane_v7_7) * lane_v9_7);
  lanes_2_4_8_8_vec b_42;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_42[k] = 2.0;
  lanes_2_4_8_8_vec lane_v61_2 = (b_42 * (lane_v60_2 * lane_v1_7));
  lanes_2_4_8_8_vec r_49 = (-lane_v61_2);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 48)) + 0] = r_49[k];
  lanes_2_4_8_8_vec b_43;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_43[k] = 2.0;
  lanes_2_4_8_8_vec lane_v62_2 = (b_43 * (lane_v60_2 * lane_v3_7));
  lanes_2_4_8_8_vec r_50 = (-lane_v62_2);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 49)) + 0] = r_50[k];
  lanes_2_4_8_8_vec b_44;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_44[k] = 2.0;
  lanes_2_4_8_8_vec lane_v63_2 = (lane_v51_2 + (b_44 * (lane_v60_2 * lane_v5_7)));
  lanes_2_4_8_8_vec r_51 = (-lane_v63_2);
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 50)) + 0] = r_51[k];
  lanes_2_4_8_8_vec r_52 = lane_v61_2;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 51)) + 0] = r_52[k];
  lanes_2_4_8_8_vec r_53 = lane_v62_2;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 52)) + 0] = r_53[k];
  lanes_2_4_8_8_vec r_54 = lane_v63_2;
  for (long long k = 0; k < n; ++k) s20[(((v215[k] * 54) + 53)) + 0] = r_54[k];
}
static inline __attribute__((always_inline)) void lanes_93(long long i, long long n, double* s21) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s21[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_94(long long i, long long n, const double* s12, double* s22) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[(((((i + k) < 755 ? (i + k) : 755) / 18) * 39) + (21 + (((i + k) < 755 ? (i + k) : 755) % 18)))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.029999999999999999;
  lanes_8_8_8_8_vec_st(&s22[(i) + 0], (l / b), n);
}
static inline __attribute__((always_inline)) void lanes_95(long long i, long long n, const double* s22, double* s23) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s22[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s22[((i + k) < 755 ? (i + k) : 755)];
  lanes_8_8_8_8_vec_st(&s23[(i) + 0], (-l), n);
}
static inline __attribute__((always_inline)) void lanes_96(long long i, long long n, double* s24) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s24[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_97(long long i, long long n, const double* s20, double* s22) {
  int64_t v221[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v221[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v222[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v222[k] = (((v221[k] / 6) * 18) + (v221[k] % 6));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[((36 + ((v222[k] / 18) * 36)) + v222[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s22[(v221[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_98(long long i, long long n, const double* s20, double* s21) {
  int64_t v228[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v228[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v229[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v229[k] = (6 + (((v228[k] / 6) * 18) + (v228[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[((36 + ((v229[k] / 18) * 36)) + v229[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s21[(v228[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_99(long long i, long long n, const double* s20, double* s22) {
  int64_t v235[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v235[k] = (3 + ((i + k) < 38 ? (i + k) : 38));
  int64_t v236[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v236[k] = (12 + (((v235[k] / 6) * 18) + (v235[k] % 6)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s20[((36 + ((v236[k] / 18) * 36)) + v236[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s22[(v235[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_100(long long i, long long n, double* s21) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s21[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_101(long long i, long long n, double* s12, const double* s21, const double* s4) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s4[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s4[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s21[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s21[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s12[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_102(long long i, long long n, double* s4) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_103(long long i, long long n, const double* s12, double* s4) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s12[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s12[((i + k) < 1637 ? (i + k) : 1637)];
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_104(long long i, long long n, double* s12) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s12[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_105(long long i, long long n, const double* s13, const double* s16, double* s4) {
  int64_t v251[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v251[k] = (1 + ((i + k) < 5 ? (i + k) : 5));
  int64_t v252[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) v252[k] = (3 * v251[k]);
  double ls[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) ls[k] = s16[(v252[k] + 0)];
  lanes_4_8_8_8_vec l = *(const lanes_4_8_8_8_vec_mem*)ls;
  lanes_4_8_8_8_vec lane_v0_8 = l;
  double l_2s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_2s[k] = s13[((3 + v252[k]) + 0)];
  lanes_4_8_8_8_vec l_2 = *(const lanes_4_8_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_3s[k] = s13[(v252[k] + 0)];
  lanes_4_8_8_8_vec l_3 = *(const lanes_4_8_8_8_vec_mem*)l_3s;
  lanes_4_8_8_8_vec lane_v1_8 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_4s[k] = s13[((3 + v252[k]) + 1)];
  lanes_4_8_8_8_vec l_4 = *(const lanes_4_8_8_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_5s[k] = s13[(v252[k] + 1)];
  lanes_4_8_8_8_vec l_5 = *(const lanes_4_8_8_8_vec_mem*)l_5s;
  lanes_4_8_8_8_vec lane_v2_8 = (l_4 - l_5);
  double l_6s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_6s[k] = s13[((3 + v252[k]) + 2)];
  lanes_4_8_8_8_vec l_6 = *(const lanes_4_8_8_8_vec_mem*)l_6s;
  double l_7s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_7s[k] = s13[(v252[k] + 2)];
  lanes_4_8_8_8_vec l_7 = *(const lanes_4_8_8_8_vec_mem*)l_7s;
  lanes_4_8_8_8_vec lane_v3_8 = (l_6 - l_7);
  double l_8s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_8s[k] = s16[(v252[k] + 1)];
  lanes_4_8_8_8_vec l_8 = *(const lanes_4_8_8_8_vec_mem*)l_8s;
  lanes_4_8_8_8_vec lane_v7_8 = l_8;
  double l_9s[SCALY_WIDTH_4_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) l_9s[k] = s16[(v252[k] + 2)];
  lanes_4_8_8_8_vec l_9 = *(const lanes_4_8_8_8_vec_mem*)l_9s;
  lanes_4_8_8_8_vec lane_v8_8 = l_9;
  lanes_4_8_8_8_vec lane_v4_8 = lanes_4_8_8_8_vec_sqrt((((lane_v1_8 * lane_v1_8) + (lane_v2_8 * lane_v2_8)) + (lane_v3_8 * lane_v3_8)));
  lanes_4_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b[k] = 0.0054999999999999997;
  lanes_4_8_8_8_vec lane_v5_8 = (b / lane_v4_8);
  lanes_4_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_2[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_3[k] = 1.0;
  lanes_4_8_8_8_vec lane_v6_8 = (b_2 * (b_3 - lane_v5_8));
  lanes_4_8_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_4[k] = 1.6000000000000001;
  lanes_4_8_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_5[k] = 0.5;
  lanes_4_8_8_8_vec lane_v9_8 = (((((((lane_v0_8 * lane_v1_8) + (lane_v7_8 * lane_v2_8)) + (lane_v8_8 * lane_v3_8)) * b_4) * lane_v5_8) / lane_v4_8) * (b_5 / lane_v4_8));
  lanes_4_8_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_6[k] = 2.0;
  lanes_4_8_8_8_vec lane_v10_8 = ((lane_v0_8 * lane_v6_8) + (b_6 * (lane_v9_8 * lane_v1_8)));
  lanes_4_8_8_8_vec r = (-lane_v10_8);
  for (long long k = 0; k < n; ++k) s4[(((v251[k] * 6) + 0)) + 0] = r[k];
  lanes_4_8_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_7[k] = 2.0;
  lanes_4_8_8_8_vec lane_v11_8 = ((lane_v7_8 * lane_v6_8) + (b_7 * (lane_v9_8 * lane_v2_8)));
  lanes_4_8_8_8_vec r_2 = (-lane_v11_8);
  for (long long k = 0; k < n; ++k) s4[(((v251[k] * 6) + 1)) + 0] = r_2[k];
  lanes_4_8_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_4_8_8_8; ++k) b_8[k] = 2.0;
  lanes_4_8_8_8_vec lane_v12_8 = ((lane_v8_8 * lane_v6_8) + (b_8 * (lane_v9_8 * lane_v3_8)));
  lanes_4_8_8_8_vec r_3 = (-lane_v12_8);
  for (long long k = 0; k < n; ++k) s4[(((v251[k] * 6) + 2)) + 0] = r_3[k];
  lanes_4_8_8_8_vec r_4 = lane_v10_8;
  for (long long k = 0; k < n; ++k) s4[(((v251[k] * 6) + 3)) + 0] = r_4[k];
  lanes_4_8_8_8_vec r_5 = lane_v11_8;
  for (long long k = 0; k < n; ++k) s4[(((v251[k] * 6) + 4)) + 0] = r_5[k];
  lanes_4_8_8_8_vec r_6 = lane_v12_8;
  for (long long k = 0; k < n; ++k) s4[(((v251[k] * 6) + 5)) + 0] = r_6[k];
}
static inline __attribute__((always_inline)) void lanes_106(long long i, long long n, double* s0, const double* s4) {
  int64_t v253[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v253[k] = (3 + ((i + k) < 17 ? (i + k) : 17));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s4[(((v253[k] / 3) * 3) + v253[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s0[(v253[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_107(long long i, long long n, double* s0, const double* s4) {
  int64_t v254[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v254[k] = (3 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[v254[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[v254[k]];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = s4[((3 + ((((i + k) < 20 ? (i + k) : 20) / 3) * 3)) + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec_st(&s0[(v254[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_108(long long i, long long n, double* s2) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_109(long long i, long long n, const double* s0, double* s2) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[(3 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[(3 + ((i + k) < 20 ? (i + k) : 20))];
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_110(long long i, long long n, double* s2, const double* s6) {
  int64_t v255[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v255[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s2[v255[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s2[v255[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s6[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s6[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec_st(&s2[(v255[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_111(long long i, long long n, double* s0, const double* t150, const double* z) {
  int64_t v256[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v256[k] = (21 + ((i + k) < 17 ? (i + k) : 17));
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 2.0;
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&t150[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = t150[((i + k) < 17 ? (i + k) : 17)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&z[v256[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = z[v256[k]];
  lanes_8_8_8_8_vec_st(&s0[(v256[0]) + 0], (b * (l * l_2)), n);
}
static inline __attribute__((always_inline)) void lanes_112(long long i, long long n, double* s4) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_113(long long i, long long n, const double* lam_g, const double* s1, const double* s2, const double* s3, double* s4, const double* s7) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&lam_g[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = lam_g[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s7[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s7[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_3;
  if (n == SCALY_WIDTH_8_8_8_8) l_3 = *(const lanes_8_8_8_8_vec_mem*)(&s3[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_3[k] = s3[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_4;
  if (n == SCALY_WIDTH_8_8_8_8) l_4 = *(const lanes_8_8_8_8_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_4[k] = s1[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_5;
  if (n == SCALY_WIDTH_8_8_8_8) l_5 = *(const lanes_8_8_8_8_vec_mem*)(&s2[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_5[k] = s2[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], ((((l + l_2) + l_3) + l_4) + l_5), n);
}
static inline __attribute__((always_inline)) void lanes_114(long long i, long long n, const double* s0, double* s4) {
  int64_t v258[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v258[k] = (18 + ((i + k) < 20 ? (i + k) : 20));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s4[v258[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s4[v258[k]];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s0[v258[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s0[v258[k]];
  lanes_8_8_8_8_vec_st(&s4[(v258[0]) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_115(long long i, long long n, double* s0) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s0[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_116(long long i, long long n, double* s0, const double* s4) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s4[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s4[((i + k) < 38 ? (i + k) : 38)];
  lanes_8_8_8_8_vec_st(&s0[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_117(long long i, long long n, double* hess, const double* s12, int64_t j_hess_0_0) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s12[((((i + k) < 41 ? (i + k) : 41) * 42) + j_hess_0_0)];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&hess[(((j_hess_0_0 * 42) + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_118(long long i, long long n, double* hess, const double* s0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 41 ? (i + k) : 41)];
  lanes_8_8_8_8_vec_st(&hess[((1764 + i)) + 0], l, n);
}
static inline void paper_M6_N25_stages_stage_hess_hoisted_1_raw(const double* z, const double* lam_f, const double* lam_g, const double* t119, const double* t122, const double* t150, const double* t155, const double* t159, double* hess, double* SCALY_W_f64) {
  (void)lam_f;
  const double* t0 = z;
  const double* t1 = (z + 39);
  double s0[42];
  double s1[39];
  double s2[39];
  double s3[39];
  double* s4 = SCALY_W_f64;
  double* s5 = (SCALY_W_f64 + 21216);
  double* s6 = (SCALY_W_f64 + 22856);
  static const double k9[1638] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  double* s7 = (SCALY_W_f64 + 24496);
  double* s8 = (SCALY_W_f64 + 26136);
  double s9[1638];
  double s10[1638];
  double s11[39];
  double* s12 = (SCALY_W_f64 + 1768);
  double* s13 = (SCALY_W_f64 + 3536);
  double* s14 = (SCALY_W_f64 + 5304);
  static const int64_t k25[39] = {0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6};
  static const int64_t k26[39] = {3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
  double* s15 = (SCALY_W_f64 + 7072);
  double s16[21];
  double* s17 = (SCALY_W_f64 + 8840);
  double* s18 = (SCALY_W_f64 + 10608);
  double* s19 = (SCALY_W_f64 + 12376);
  double* s20 = (SCALY_W_f64 + 14144);
  double* s21 = (SCALY_W_f64 + 15912);
  double* s22 = (SCALY_W_f64 + 17680);
  double* s23 = (SCALY_W_f64 + 19448);
  double s24[882];
  static const double k166[3] = {1, 0, 0};
  rhs_raw(t0, t1, s0);
  for (long long i_t3 = 0; i_t3 < 39; ++i_t3) {
    s1[i_t3] = (t0[i_t3] + (0.040000000000000001 * s0[i_t3]));
  }
  rhs_raw(s1, t1, s2);
  for (long long i_t5 = 0; i_t5 < 39; ++i_t5) {
    s3[i_t5] = (t0[i_t5] + (0.040000000000000001 * s2[i_t5]));
  }
  rhs_fwd_b2b27b3602_raw(t0, s4);
  for (long long i_t7_start = 0; i_t7_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t7_start += SCALY_WIDTH_8_8_8_8) {
    lanes_6(i_t7_start, SCALY_WIDTH_8_8_8_8, s4, s5);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_6(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s4, s5);
#endif
  for (long long i_t8_start = 0; i_t8_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t8_start += SCALY_WIDTH_8_8_8_8) {
    lanes_7(i_t8_start, SCALY_WIDTH_8_8_8_8, k9, s5, s6);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_7(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, k9, s5, s6);
#endif
  rhs_fwd_f247c795c0_support_raw(s1, s6, s7);
  for (long long i_t11_start = 0; i_t11_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t11_start += SCALY_WIDTH_8_8_8_8) {
    lanes_8(i_t11_start, SCALY_WIDTH_8_8_8_8, s7, s8);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_8(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s7, s8);
#endif
  for (long long i_t12_start = 0; i_t12_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t12_start += SCALY_WIDTH_8_8_8_8) {
    lanes_9(i_t12_start, SCALY_WIDTH_8_8_8_8, k9, s8, s9);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_9(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, k9, s8, s9);
#endif
  rhs_fwd_f247c795c0_support_2_raw(s3, s9, s10);
  for (long long i_t14 = 0; i_t14 < 882; ++i_t14) {
    int64_t v0 = (i_t14 / 21);
    s4[((v0 * 18) + i_t14)] = (0.080000000000000002 * s10[((v0 * 39) + ((v0 * -21) + i_t14))]);
  }
  for (long long i_t15 = 0; i_t15 < 882; ++i_t15) {
    int64_t v1 = (((i_t15 / 21) * 18) + i_t15);
    s5[v1] = (k9[v1] + s4[v1]);
  }
  for (long long j_t16_0_0 = 0; j_t16_0_0 < 42; ++j_t16_0_0) {
    for (long long j_t16_0 = 0; j_t16_0 < 3; ++j_t16_0) {
      s4[((j_t16_0_0 * 24) + j_t16_0)] = 0.0;
    }
  }
  for (long long j_t16_1_0 = 0; j_t16_1_0 < 42; ++j_t16_1_0) {
    for (long long j_t16_1_start = 0; j_t16_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t16_1_start += SCALY_WIDTH_8_8_8_8) {
      lanes_10(j_t16_1_start, SCALY_WIDTH_8_8_8_8, s4, s5, j_t16_1_0);
    }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_10(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s4, s5, j_t16_1_0);
#endif
  }
  rhs_raw(s3, t1, s5);
  for (long long j_t18_0 = 0; j_t18_0 < 3; ++j_t18_0) {
    s7[j_t18_0] = 0.0;
  }
  for (long long j_t18_1 = 0; j_t18_1 < 21; ++j_t18_1) {
    s7[(3 + j_t18_1)] = (t0[j_t18_1] + (0.080000000000000002 * s5[j_t18_1]));
  }
  for (long long i_t19_start = 0; i_t19_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t19_start += SCALY_WIDTH_8_8_8_8) {
    lanes_11(i_t19_start, SCALY_WIDTH_8_8_8_8, lam_g, s8);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_11(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, lam_g, s8);
#endif
  for (long long i_t20_start = 0; i_t20_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t20_start += SCALY_WIDTH_8_8_8_8) {
    lanes_12(i_t20_start, SCALY_WIDTH_8_8_8_8, s10, s8);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_12(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s10, s8);
#endif
  for (long long z_t21_start = 0; z_t21_start <= 21 - SCALY_WIDTH_8_8_8_8; z_t21_start += SCALY_WIDTH_8_8_8_8) {
    lanes_13(z_t21_start, SCALY_WIDTH_8_8_8_8, s11);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_13(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s11);
#endif
  for (long long i_t21_start = 0; i_t21_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t21_start += SCALY_WIDTH_8_8_8_8) {
    lanes_14(i_t21_start, SCALY_WIDTH_8_8_8_8, s10, s11);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_14(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s10, s11);
#endif
  for (long long i_t21_2_start = 0; i_t21_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t21_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_15(i_t21_2_start, SCALY_WIDTH_8_8_8_8, s10, s11);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_15(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s10, s11);
#endif
  for (long long it_t22 = 0; it_t22 < 1; ++it_t22) {
    int64_t v3 = (3 * it_t22);
    force_adj_3b380608b7_fwd_pack_f435769919_support_raw((s7 + v3), (s7 + (3 + v3)), (s11 + v3), (s12 + (it_t22 * 36)));
  }
  for (long long it_t22_2_start = 0; it_t22_2_start <= 6 - SCALY_WIDTH_2_4_8_8; it_t22_2_start += SCALY_WIDTH_2_4_8_8) {
    lanes_16(it_t22_2_start, SCALY_WIDTH_2_4_8_8, s11, s12, s7);
  }
#if (6 % SCALY_WIDTH_2_4_8_8) != 0
  lanes_16(6 - 6 % SCALY_WIDTH_2_4_8_8, 6 % SCALY_WIDTH_2_4_8_8, s11, s12, s7);
#endif
  for (long long i_t23_start = 0; i_t23_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t23_start += SCALY_WIDTH_8_8_8_8) {
    lanes_17(i_t23_start, SCALY_WIDTH_8_8_8_8, s12, s13);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_17(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s12, s13);
#endif
  for (long long i_t24 = 0; i_t24 < 1638; ++i_t24) {
    int64_t v8 = (i_t24 / 39);
    int64_t v9 = (i_t24 % 39);
    int64_t v10 = (k25[v9] * 6);
    int64_t v11 = k26[v9];
    int64_t v12 = (((v8 * 42) + v10) + v11);
    s14[((3 + (v8 * 3)) + i_t24)] = (s4[(((v12 / 42) * 3) + ((v12 / 6) * 3))] * s13[(v10 + v11)]);
  }
  for (long long i_t27_start = 0; i_t27_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t27_start += SCALY_WIDTH_8_8_8_8) {
    lanes_18(i_t27_start, SCALY_WIDTH_8_8_8_8, s12, s13);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_18(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s12, s13);
#endif
  for (long long i_t28 = 0; i_t28 < 1638; ++i_t28) {
    int64_t v15 = (i_t28 / 39);
    int64_t v16 = (i_t28 % 39);
    int64_t v17 = (k25[v16] * 6);
    int64_t v18 = k26[v16];
    int64_t v19 = (((v15 * 42) + v17) + v18);
    s15[((3 + (v15 * 3)) + i_t28)] = (s4[((1 + ((v19 / 42) * 3)) + ((v19 / 6) * 3))] * s13[(v17 + v18)]);
  }
  for (long long i_t29 = 0; i_t29 < 1638; ++i_t29) {
    int64_t v20 = ((3 + ((i_t29 / 39) * 3)) + i_t29);
    s13[v20] = (s14[v20] + s15[v20]);
  }
  for (long long i_t30_start = 0; i_t30_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t30_start += SCALY_WIDTH_8_8_8_8) {
    lanes_19(i_t30_start, SCALY_WIDTH_8_8_8_8, s12, s14);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_19(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s12, s14);
#endif
  for (long long i_t31 = 0; i_t31 < 1638; ++i_t31) {
    int64_t v23 = (i_t31 / 39);
    int64_t v24 = (i_t31 % 39);
    int64_t v25 = (k25[v24] * 6);
    int64_t v26 = k26[v24];
    int64_t v27 = (((v23 * 42) + v25) + v26);
    s15[((3 + (v23 * 3)) + i_t31)] = (s4[((2 + ((v27 / 42) * 3)) + ((v27 / 6) * 3))] * s14[(v25 + v26)]);
  }
  for (long long i_t32 = 0; i_t32 < 1638; ++i_t32) {
    int64_t v28 = ((3 + ((i_t32 / 39) * 3)) + i_t32);
    s14[v28] = (s13[v28] + s15[v28]);
  }
  for (long long i_t33_start = 0; i_t33_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t33_start += SCALY_WIDTH_8_8_8_8) {
    lanes_20(i_t33_start, SCALY_WIDTH_8_8_8_8, s12, s13);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_20(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s12, s13);
#endif
  for (long long i_t34 = 0; i_t34 < 1638; ++i_t34) {
    int64_t v31 = (i_t34 / 39);
    int64_t v32 = (i_t34 % 39);
    int64_t v33 = (k25[v32] * 6);
    int64_t v34 = k26[v32];
    int64_t v35 = (((v31 * 42) + v33) + v34);
    s15[((3 + (v31 * 3)) + i_t34)] = (s4[((3 + ((v35 / 42) * 3)) + ((v35 / 6) * 3))] * s13[(v33 + v34)]);
  }
  for (long long i_t35 = 0; i_t35 < 1638; ++i_t35) {
    int64_t v36 = ((3 + ((i_t35 / 39) * 3)) + i_t35);
    s13[v36] = (s14[v36] + s15[v36]);
  }
  for (long long i_t36_start = 0; i_t36_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t36_start += SCALY_WIDTH_8_8_8_8) {
    lanes_21(i_t36_start, SCALY_WIDTH_8_8_8_8, s12, s14);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_21(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s12, s14);
#endif
  for (long long i_t37 = 0; i_t37 < 1638; ++i_t37) {
    int64_t v39 = (i_t37 / 39);
    int64_t v40 = (i_t37 % 39);
    int64_t v41 = (k25[v40] * 6);
    int64_t v42 = k26[v40];
    int64_t v43 = (((v39 * 42) + v41) + v42);
    s15[((3 + (v39 * 3)) + i_t37)] = (s4[((4 + ((v43 / 42) * 3)) + ((v43 / 6) * 3))] * s14[(v41 + v42)]);
  }
  for (long long i_t38 = 0; i_t38 < 1638; ++i_t38) {
    int64_t v44 = ((3 + ((i_t38 / 39) * 3)) + i_t38);
    s14[v44] = (s13[v44] + s15[v44]);
  }
  for (long long i_t39_start = 0; i_t39_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t39_start += SCALY_WIDTH_8_8_8_8) {
    lanes_22(i_t39_start, SCALY_WIDTH_8_8_8_8, s12, s13);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_22(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s12, s13);
#endif
  for (long long i_t40 = 0; i_t40 < 1638; ++i_t40) {
    int64_t v47 = (i_t40 / 39);
    int64_t v48 = (i_t40 % 39);
    int64_t v49 = (k25[v48] * 6);
    int64_t v50 = k26[v48];
    int64_t v51 = (((v47 * 42) + v49) + v50);
    s12[((3 + (v47 * 3)) + i_t40)] = (s4[((5 + ((v51 / 42) * 3)) + ((v51 / 6) * 3))] * s13[(v49 + v50)]);
  }
  for (long long i_t41 = 0; i_t41 < 1638; ++i_t41) {
    int64_t v52 = ((3 + ((i_t41 / 39) * 3)) + i_t41);
    s4[v52] = (s14[v52] + s12[v52]);
  }
  for (long long z_t42 = 0; z_t42 < 126; ++z_t42) {
    s12[((21 + ((z_t42 / 3) * 21)) + z_t42)] = 0.0;
  }
  for (long long i_t42 = 0; i_t42 < 756; ++i_t42) {
    int64_t v53 = (i_t42 / 18);
    int64_t v54 = ((3 + (v53 * 3)) + i_t42);
    s12[((3 + (v53 * 6)) + i_t42)] = s4[(((v54 / 3) * 3) + v54)];
  }
  for (long long i_t42_2 = 0; i_t42_2 < 882; ++i_t42_2) {
    int64_t v55 = ((3 + ((i_t42_2 / 21) * 3)) + i_t42_2);
    s12[v55] = (s12[v55] + s4[((3 + ((i_t42_2 / 3) * 3)) + i_t42_2)]);
  }
  for (long long z_t43_start = 0; z_t43_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t43_start += SCALY_WIDTH_8_8_8_8) {
    lanes_23(z_t43_start, SCALY_WIDTH_8_8_8_8, s4);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_23(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s4);
#endif
  for (long long i_t43 = 0; i_t43 < 882; ++i_t43) {
    int64_t v56 = (i_t43 / 21);
    s4[((v56 * 18) + i_t43)] = s12[((v56 * 24) + (3 + (i_t43 % 21)))];
  }
  for (long long i_t44 = 0; i_t44 < 882; ++i_t44) {
    int64_t v57 = (i_t44 / 21);
    s12[((v57 * 18) + i_t44)] = (s4[((v57 * 39) + ((v57 * -21) + i_t44))] * 0.080000000000000002);
  }
  for (long long j_t45_0_0 = 0; j_t45_0_0 < 42; ++j_t45_0_0) {
    for (long long j_t45_0 = 0; j_t45_0 < 3; ++j_t45_0) {
      s13[((j_t45_0_0 * 24) + j_t45_0)] = 0.0;
    }
  }
  for (long long j_t45_1_0 = 0; j_t45_1_0 < 42; ++j_t45_1_0) {
    for (long long j_t45_1_start = 0; j_t45_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t45_1_start += SCALY_WIDTH_8_8_8_8) {
      lanes_24(j_t45_1_start, SCALY_WIDTH_8_8_8_8, s13, s9, j_t45_1_0);
    }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_24(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s13, s9, j_t45_1_0);
#endif
  }
  for (long long j_t46_0 = 0; j_t46_0 < 3; ++j_t46_0) {
    s9[j_t46_0] = 0.0;
  }
  for (long long j_t46_1_start = 0; j_t46_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t46_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_25(j_t46_1_start, SCALY_WIDTH_8_8_8_8, s3, s9);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_25(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s3, s9);
#endif
  for (long long it_t47 = 0; it_t47 < 1; ++it_t47) {
    int64_t v58 = (3 * it_t47);
    force_adj_3b380608b7_support_raw((s7 + v58), (s7 + (3 + v58)), (s11 + v58), (s14 + (it_t47 * 6)));
  }
  for (long long it_t47_2_start = 0; it_t47_2_start <= 6 - SCALY_WIDTH_4_8_8_8; it_t47_2_start += SCALY_WIDTH_4_8_8_8) {
    lanes_26(it_t47_2_start, SCALY_WIDTH_4_8_8_8, s11, s14, s7);
  }
#if (6 % SCALY_WIDTH_4_8_8_8) != 0
  lanes_26(6 - 6 % SCALY_WIDTH_4_8_8_8, 6 % SCALY_WIDTH_4_8_8_8, s11, s14, s7);
#endif
  for (long long z_t48 = 0; z_t48 < 3; ++z_t48) {
    s5[(21 + z_t48)] = 0.0;
  }
  for (long long i_t48_start = 0; i_t48_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t48_start += SCALY_WIDTH_8_8_8_8) {
    lanes_27(i_t48_start, SCALY_WIDTH_8_8_8_8, s14, s5);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_27(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s14, s5);
#endif
  for (long long i_t48_2_start = 0; i_t48_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t48_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_28(i_t48_2_start, SCALY_WIDTH_8_8_8_8, s14, s5);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_28(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s14, s5);
#endif
  for (long long z_t49_start = 0; z_t49_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t49_start += SCALY_WIDTH_8_8_8_8) {
    lanes_29(z_t49_start, SCALY_WIDTH_8_8_8_8, s7);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_29(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s7);
#endif
  for (long long i_t49_start = 0; i_t49_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t49_start += SCALY_WIDTH_8_8_8_8) {
    lanes_30(i_t49_start, SCALY_WIDTH_8_8_8_8, s5, s7);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_30(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s5, s7);
#endif
  for (long long i_t49_2_start = 0; i_t49_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t49_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_31(i_t49_2_start, SCALY_WIDTH_8_8_8_8, s7, s8);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_31(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s7, s8);
#endif
  for (long long i_t50_start = 0; i_t50_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t50_start += SCALY_WIDTH_8_8_8_8) {
    lanes_32(i_t50_start, SCALY_WIDTH_8_8_8_8, s10, s8);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_32(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s10, s8);
#endif
  for (long long i_t51_start = 0; i_t51_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t51_start += SCALY_WIDTH_8_8_8_8) {
    lanes_33(i_t51_start, SCALY_WIDTH_8_8_8_8, s10, s11, s7);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_33(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s10, s11, s7);
#endif
  for (long long i_t52_start = 0; i_t52_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t52_start += SCALY_WIDTH_8_8_8_8) {
    lanes_34(i_t52_start, SCALY_WIDTH_8_8_8_8, s11, s15);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_34(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s11, s15);
#endif
  for (long long z_t53_start = 0; z_t53_start <= 21 - SCALY_WIDTH_8_8_8_8; z_t53_start += SCALY_WIDTH_8_8_8_8) {
    lanes_35(z_t53_start, SCALY_WIDTH_8_8_8_8, s16);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_35(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s16);
#endif
  for (long long i_t53_start = 0; i_t53_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t53_start += SCALY_WIDTH_8_8_8_8) {
    lanes_36(i_t53_start, SCALY_WIDTH_8_8_8_8, s15, s16);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_36(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s15, s16);
#endif
  for (long long i_t53_2_start = 0; i_t53_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t53_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_37(i_t53_2_start, SCALY_WIDTH_8_8_8_8, s15, s16);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_37(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s15, s16);
#endif
  for (long long it_t54 = 0; it_t54 < 1; ++it_t54) {
    int64_t v65 = (3 * it_t54);
    force_adj_3b380608b7_fwd_pack_f435769919_support_raw((s9 + v65), (s9 + (3 + v65)), (s16 + v65), (s17 + (it_t54 * 36)));
  }
  for (long long it_t54_2_start = 0; it_t54_2_start <= 6 - SCALY_WIDTH_2_4_8_8; it_t54_2_start += SCALY_WIDTH_2_4_8_8) {
    lanes_38(it_t54_2_start, SCALY_WIDTH_2_4_8_8, s16, s17, s9);
  }
#if (6 % SCALY_WIDTH_2_4_8_8) != 0
  lanes_38(6 - 6 % SCALY_WIDTH_2_4_8_8, 6 % SCALY_WIDTH_2_4_8_8, s16, s17, s9);
#endif
  for (long long i_t55_start = 0; i_t55_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t55_start += SCALY_WIDTH_8_8_8_8) {
    lanes_39(i_t55_start, SCALY_WIDTH_8_8_8_8, s17, s18);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_39(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s17, s18);
#endif
  for (long long i_t56 = 0; i_t56 < 1638; ++i_t56) {
    int64_t v70 = (i_t56 / 39);
    int64_t v71 = (i_t56 % 39);
    int64_t v72 = (k25[v71] * 6);
    int64_t v73 = k26[v71];
    int64_t v74 = (((v70 * 42) + v72) + v73);
    s19[((3 + (v70 * 3)) + i_t56)] = (s13[(((v74 / 42) * 3) + ((v74 / 6) * 3))] * s18[(v72 + v73)]);
  }
  for (long long i_t57_start = 0; i_t57_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t57_start += SCALY_WIDTH_8_8_8_8) {
    lanes_40(i_t57_start, SCALY_WIDTH_8_8_8_8, s17, s18);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_40(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s17, s18);
#endif
  for (long long i_t58 = 0; i_t58 < 1638; ++i_t58) {
    int64_t v77 = (i_t58 / 39);
    int64_t v78 = (i_t58 % 39);
    int64_t v79 = (k25[v78] * 6);
    int64_t v80 = k26[v78];
    int64_t v81 = (((v77 * 42) + v79) + v80);
    s20[((3 + (v77 * 3)) + i_t58)] = (s13[((1 + ((v81 / 42) * 3)) + ((v81 / 6) * 3))] * s18[(v79 + v80)]);
  }
  for (long long i_t59 = 0; i_t59 < 1638; ++i_t59) {
    int64_t v82 = ((3 + ((i_t59 / 39) * 3)) + i_t59);
    s18[v82] = (s19[v82] + s20[v82]);
  }
  for (long long i_t60_start = 0; i_t60_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t60_start += SCALY_WIDTH_8_8_8_8) {
    lanes_41(i_t60_start, SCALY_WIDTH_8_8_8_8, s17, s19);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_41(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s17, s19);
#endif
  for (long long i_t61 = 0; i_t61 < 1638; ++i_t61) {
    int64_t v85 = (i_t61 / 39);
    int64_t v86 = (i_t61 % 39);
    int64_t v87 = (k25[v86] * 6);
    int64_t v88 = k26[v86];
    int64_t v89 = (((v85 * 42) + v87) + v88);
    s20[((3 + (v85 * 3)) + i_t61)] = (s13[((2 + ((v89 / 42) * 3)) + ((v89 / 6) * 3))] * s19[(v87 + v88)]);
  }
  for (long long i_t62 = 0; i_t62 < 1638; ++i_t62) {
    int64_t v90 = ((3 + ((i_t62 / 39) * 3)) + i_t62);
    s19[v90] = (s18[v90] + s20[v90]);
  }
  for (long long i_t63_start = 0; i_t63_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t63_start += SCALY_WIDTH_8_8_8_8) {
    lanes_42(i_t63_start, SCALY_WIDTH_8_8_8_8, s17, s18);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_42(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s17, s18);
#endif
  for (long long i_t64 = 0; i_t64 < 1638; ++i_t64) {
    int64_t v93 = (i_t64 / 39);
    int64_t v94 = (i_t64 % 39);
    int64_t v95 = (k25[v94] * 6);
    int64_t v96 = k26[v94];
    int64_t v97 = (((v93 * 42) + v95) + v96);
    s20[((3 + (v93 * 3)) + i_t64)] = (s13[((3 + ((v97 / 42) * 3)) + ((v97 / 6) * 3))] * s18[(v95 + v96)]);
  }
  for (long long i_t65 = 0; i_t65 < 1638; ++i_t65) {
    int64_t v98 = ((3 + ((i_t65 / 39) * 3)) + i_t65);
    s18[v98] = (s19[v98] + s20[v98]);
  }
  for (long long i_t66_start = 0; i_t66_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t66_start += SCALY_WIDTH_8_8_8_8) {
    lanes_43(i_t66_start, SCALY_WIDTH_8_8_8_8, s17, s19);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_43(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s17, s19);
#endif
  for (long long i_t67 = 0; i_t67 < 1638; ++i_t67) {
    int64_t v101 = (i_t67 / 39);
    int64_t v102 = (i_t67 % 39);
    int64_t v103 = (k25[v102] * 6);
    int64_t v104 = k26[v102];
    int64_t v105 = (((v101 * 42) + v103) + v104);
    s20[((3 + (v101 * 3)) + i_t67)] = (s13[((4 + ((v105 / 42) * 3)) + ((v105 / 6) * 3))] * s19[(v103 + v104)]);
  }
  for (long long i_t68 = 0; i_t68 < 1638; ++i_t68) {
    int64_t v106 = ((3 + ((i_t68 / 39) * 3)) + i_t68);
    s19[v106] = (s18[v106] + s20[v106]);
  }
  for (long long i_t69_start = 0; i_t69_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t69_start += SCALY_WIDTH_8_8_8_8) {
    lanes_44(i_t69_start, SCALY_WIDTH_8_8_8_8, s17, s18);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_44(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s17, s18);
#endif
  for (long long i_t70 = 0; i_t70 < 1638; ++i_t70) {
    int64_t v109 = (i_t70 / 39);
    int64_t v110 = (i_t70 % 39);
    int64_t v111 = (k25[v110] * 6);
    int64_t v112 = k26[v110];
    int64_t v113 = (((v109 * 42) + v111) + v112);
    s17[((3 + (v109 * 3)) + i_t70)] = (s13[((5 + ((v113 / 42) * 3)) + ((v113 / 6) * 3))] * s18[(v111 + v112)]);
  }
  for (long long i_t71 = 0; i_t71 < 1638; ++i_t71) {
    int64_t v114 = ((3 + ((i_t71 / 39) * 3)) + i_t71);
    s13[v114] = (s19[v114] + s17[v114]);
  }
  for (long long z_t72 = 0; z_t72 < 126; ++z_t72) {
    s17[((21 + ((z_t72 / 3) * 21)) + z_t72)] = 0.0;
  }
  for (long long i_t72 = 0; i_t72 < 756; ++i_t72) {
    int64_t v115 = (i_t72 / 18);
    int64_t v116 = ((3 + (v115 * 3)) + i_t72);
    s17[((3 + (v115 * 6)) + i_t72)] = s13[(((v116 / 3) * 3) + v116)];
  }
  for (long long i_t72_2 = 0; i_t72_2 < 882; ++i_t72_2) {
    int64_t v117 = ((3 + ((i_t72_2 / 21) * 3)) + i_t72_2);
    s17[v117] = (s17[v117] + s13[((3 + ((i_t72_2 / 3) * 3)) + i_t72_2)]);
  }
  for (long long z_t73_start = 0; z_t73_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t73_start += SCALY_WIDTH_8_8_8_8) {
    lanes_45(z_t73_start, SCALY_WIDTH_8_8_8_8, s13);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_45(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s13);
#endif
  for (long long i_t73 = 0; i_t73 < 882; ++i_t73) {
    int64_t v118 = (i_t73 / 21);
    s13[((v118 * 18) + i_t73)] = s17[((v118 * 24) + (3 + (i_t73 % 21)))];
  }
  for (long long i_t73_2 = 0; i_t73_2 < 756; ++i_t73_2) {
    int64_t v119 = (i_t73_2 / 18);
    int64_t v120 = ((21 + (v119 * 21)) + i_t73_2);
    s13[v120] = (s13[v120] + s12[((v119 * 39) + (i_t73_2 % 18))]);
  }
  for (long long i_t74_start = 0; i_t74_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t74_start += SCALY_WIDTH_8_8_8_8) {
    lanes_46(i_t74_start, SCALY_WIDTH_8_8_8_8, s13, s17);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_46(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s13, s17);
#endif
  for (long long i_t75_start = 0; i_t75_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t75_start += SCALY_WIDTH_8_8_8_8) {
    lanes_47(i_t75_start, SCALY_WIDTH_8_8_8_8, s12, s17, s18);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_47(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s12, s17, s18);
#endif
  for (long long j_t76_0_0 = 0; j_t76_0_0 < 42; ++j_t76_0_0) {
    for (long long j_t76_0 = 0; j_t76_0 < 3; ++j_t76_0) {
      s12[((j_t76_0_0 * 24) + j_t76_0)] = 0.0;
    }
  }
  for (long long j_t76_1_0 = 0; j_t76_1_0 < 42; ++j_t76_1_0) {
    for (long long j_t76_1_start = 0; j_t76_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t76_1_start += SCALY_WIDTH_8_8_8_8) {
      lanes_48(j_t76_1_start, SCALY_WIDTH_8_8_8_8, s12, s6, j_t76_1_0);
    }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_48(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s12, s6, j_t76_1_0);
#endif
  }
  for (long long j_t77_0 = 0; j_t77_0 < 3; ++j_t77_0) {
    s6[j_t77_0] = 0.0;
  }
  for (long long j_t77_1_start = 0; j_t77_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t77_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_49(j_t77_1_start, SCALY_WIDTH_8_8_8_8, s1, s6);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_49(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s1, s6);
#endif
  for (long long it_t78 = 0; it_t78 < 1; ++it_t78) {
    int64_t v122 = (3 * it_t78);
    force_adj_3b380608b7_support_raw((s9 + v122), (s9 + (3 + v122)), (s16 + v122), (s19 + (it_t78 * 6)));
  }
  for (long long it_t78_2_start = 0; it_t78_2_start <= 6 - SCALY_WIDTH_4_8_8_8; it_t78_2_start += SCALY_WIDTH_4_8_8_8) {
    lanes_50(it_t78_2_start, SCALY_WIDTH_4_8_8_8, s16, s19, s9);
  }
#if (6 % SCALY_WIDTH_4_8_8_8) != 0
  lanes_50(6 - 6 % SCALY_WIDTH_4_8_8_8, 6 % SCALY_WIDTH_4_8_8_8, s16, s19, s9);
#endif
  for (long long z_t79 = 0; z_t79 < 3; ++z_t79) {
    s2[(21 + z_t79)] = 0.0;
  }
  for (long long i_t79_start = 0; i_t79_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t79_start += SCALY_WIDTH_8_8_8_8) {
    lanes_51(i_t79_start, SCALY_WIDTH_8_8_8_8, s19, s2);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_51(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s19, s2);
#endif
  for (long long i_t79_2_start = 0; i_t79_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t79_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_52(i_t79_2_start, SCALY_WIDTH_8_8_8_8, s19, s2);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_52(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s19, s2);
#endif
  for (long long z_t80_start = 0; z_t80_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t80_start += SCALY_WIDTH_8_8_8_8) {
    lanes_53(z_t80_start, SCALY_WIDTH_8_8_8_8, s3);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_53(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s3);
#endif
  for (long long i_t80_start = 0; i_t80_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t80_start += SCALY_WIDTH_8_8_8_8) {
    lanes_54(i_t80_start, SCALY_WIDTH_8_8_8_8, s2, s3);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_54(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s2, s3);
#endif
  for (long long i_t80_2_start = 0; i_t80_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t80_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_55(i_t80_2_start, SCALY_WIDTH_8_8_8_8, s11, s3);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_55(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s11, s3);
#endif
  for (long long i_t81_start = 0; i_t81_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t81_start += SCALY_WIDTH_8_8_8_8) {
    lanes_56(i_t81_start, SCALY_WIDTH_8_8_8_8, s10, s3, s9);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_56(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s10, s3, s9);
#endif
  for (long long i_t82_start = 0; i_t82_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t82_start += SCALY_WIDTH_8_8_8_8) {
    lanes_57(i_t82_start, SCALY_WIDTH_8_8_8_8, s15, s9);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_57(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s15, s9);
#endif
  for (long long z_t83_start = 0; z_t83_start <= 21 - SCALY_WIDTH_8_8_8_8; z_t83_start += SCALY_WIDTH_8_8_8_8) {
    lanes_58(z_t83_start, SCALY_WIDTH_8_8_8_8, s16);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_58(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s16);
#endif
  for (long long i_t83_start = 0; i_t83_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t83_start += SCALY_WIDTH_8_8_8_8) {
    lanes_59(i_t83_start, SCALY_WIDTH_8_8_8_8, s15, s16);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_59(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s15, s16);
#endif
  for (long long i_t83_2_start = 0; i_t83_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t83_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_60(i_t83_2_start, SCALY_WIDTH_8_8_8_8, s15, s16);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_60(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s15, s16);
#endif
  for (long long it_t84 = 0; it_t84 < 1; ++it_t84) {
    int64_t v129 = (3 * it_t84);
    force_adj_3b380608b7_fwd_pack_cf6acb5575_support_raw((s6 + v129), (s6 + (3 + v129)), (s16 + v129), (s20 + (it_t84 * 54)));
  }
  for (long long it_t84_2_start = 0; it_t84_2_start <= 6 - SCALY_WIDTH_2_4_8_8; it_t84_2_start += SCALY_WIDTH_2_4_8_8) {
    lanes_61(it_t84_2_start, SCALY_WIDTH_2_4_8_8, s16, s20, s6);
  }
#if (6 % SCALY_WIDTH_2_4_8_8) != 0
  lanes_61(6 - 6 % SCALY_WIDTH_2_4_8_8, 6 % SCALY_WIDTH_2_4_8_8, s16, s20, s6);
#endif
  for (long long i_t85_start = 0; i_t85_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t85_start += SCALY_WIDTH_8_8_8_8) {
    lanes_62(i_t85_start, SCALY_WIDTH_8_8_8_8, s20, s21);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_62(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s21);
#endif
  for (long long i_t86 = 0; i_t86 < 1638; ++i_t86) {
    int64_t v134 = (i_t86 / 39);
    int64_t v135 = (i_t86 % 39);
    int64_t v136 = (k25[v135] * 6);
    int64_t v137 = k26[v135];
    int64_t v138 = (((v134 * 42) + v136) + v137);
    s22[((3 + (v134 * 3)) + i_t86)] = (s12[(((v138 / 42) * 3) + ((v138 / 6) * 3))] * s21[(v136 + v137)]);
  }
  for (long long i_t87_start = 0; i_t87_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t87_start += SCALY_WIDTH_8_8_8_8) {
    lanes_63(i_t87_start, SCALY_WIDTH_8_8_8_8, s20, s21);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_63(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s21);
#endif
  for (long long i_t88 = 0; i_t88 < 1638; ++i_t88) {
    int64_t v141 = (i_t88 / 39);
    int64_t v142 = (i_t88 % 39);
    int64_t v143 = (k25[v142] * 6);
    int64_t v144 = k26[v142];
    int64_t v145 = (((v141 * 42) + v143) + v144);
    s23[((3 + (v141 * 3)) + i_t88)] = (s12[((1 + ((v145 / 42) * 3)) + ((v145 / 6) * 3))] * s21[(v143 + v144)]);
  }
  for (long long i_t89 = 0; i_t89 < 1638; ++i_t89) {
    int64_t v146 = ((3 + ((i_t89 / 39) * 3)) + i_t89);
    s21[v146] = (s22[v146] + s23[v146]);
  }
  for (long long i_t90_start = 0; i_t90_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t90_start += SCALY_WIDTH_8_8_8_8) {
    lanes_64(i_t90_start, SCALY_WIDTH_8_8_8_8, s20, s22);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_64(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s22);
#endif
  for (long long i_t91 = 0; i_t91 < 1638; ++i_t91) {
    int64_t v149 = (i_t91 / 39);
    int64_t v150 = (i_t91 % 39);
    int64_t v151 = (k25[v150] * 6);
    int64_t v152 = k26[v150];
    int64_t v153 = (((v149 * 42) + v151) + v152);
    s23[((3 + (v149 * 3)) + i_t91)] = (s12[((2 + ((v153 / 42) * 3)) + ((v153 / 6) * 3))] * s22[(v151 + v152)]);
  }
  for (long long i_t92 = 0; i_t92 < 1638; ++i_t92) {
    int64_t v154 = ((3 + ((i_t92 / 39) * 3)) + i_t92);
    s22[v154] = (s21[v154] + s23[v154]);
  }
  for (long long i_t93_start = 0; i_t93_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t93_start += SCALY_WIDTH_8_8_8_8) {
    lanes_65(i_t93_start, SCALY_WIDTH_8_8_8_8, s20, s21);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_65(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s21);
#endif
  for (long long i_t94 = 0; i_t94 < 1638; ++i_t94) {
    int64_t v157 = (i_t94 / 39);
    int64_t v158 = (i_t94 % 39);
    int64_t v159 = (k25[v158] * 6);
    int64_t v160 = k26[v158];
    int64_t v161 = (((v157 * 42) + v159) + v160);
    s23[((3 + (v157 * 3)) + i_t94)] = (s12[((3 + ((v161 / 42) * 3)) + ((v161 / 6) * 3))] * s21[(v159 + v160)]);
  }
  for (long long i_t95 = 0; i_t95 < 1638; ++i_t95) {
    int64_t v162 = ((3 + ((i_t95 / 39) * 3)) + i_t95);
    s21[v162] = (s22[v162] + s23[v162]);
  }
  for (long long i_t96_start = 0; i_t96_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t96_start += SCALY_WIDTH_8_8_8_8) {
    lanes_66(i_t96_start, SCALY_WIDTH_8_8_8_8, s20, s22);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_66(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s22);
#endif
  for (long long i_t97 = 0; i_t97 < 1638; ++i_t97) {
    int64_t v165 = (i_t97 / 39);
    int64_t v166 = (i_t97 % 39);
    int64_t v167 = (k25[v166] * 6);
    int64_t v168 = k26[v166];
    int64_t v169 = (((v165 * 42) + v167) + v168);
    s23[((3 + (v165 * 3)) + i_t97)] = (s12[((4 + ((v169 / 42) * 3)) + ((v169 / 6) * 3))] * s22[(v167 + v168)]);
  }
  for (long long i_t98 = 0; i_t98 < 1638; ++i_t98) {
    int64_t v170 = ((3 + ((i_t98 / 39) * 3)) + i_t98);
    s22[v170] = (s21[v170] + s23[v170]);
  }
  for (long long i_t99_start = 0; i_t99_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t99_start += SCALY_WIDTH_8_8_8_8) {
    lanes_67(i_t99_start, SCALY_WIDTH_8_8_8_8, s20, s21);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_67(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s21);
#endif
  for (long long i_t100 = 0; i_t100 < 1638; ++i_t100) {
    int64_t v173 = (i_t100 / 39);
    int64_t v174 = (i_t100 % 39);
    int64_t v175 = (k25[v174] * 6);
    int64_t v176 = k26[v174];
    int64_t v177 = (((v173 * 42) + v175) + v176);
    s23[((3 + (v173 * 3)) + i_t100)] = (s12[((5 + ((v177 / 42) * 3)) + ((v177 / 6) * 3))] * s21[(v175 + v176)]);
  }
  for (long long i_t101 = 0; i_t101 < 1638; ++i_t101) {
    int64_t v178 = ((3 + ((i_t101 / 39) * 3)) + i_t101);
    s12[v178] = (s22[v178] + s23[v178]);
  }
  for (long long i_t102_start = 0; i_t102_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t102_start += SCALY_WIDTH_8_8_8_8) {
    lanes_68(i_t102_start, SCALY_WIDTH_8_8_8_8, s17, s21);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_68(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s17, s21);
#endif
  for (long long i_t103_start = 0; i_t103_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t103_start += SCALY_WIDTH_8_8_8_8) {
    lanes_69(i_t103_start, SCALY_WIDTH_8_8_8_8, s21, s22);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_69(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s21, s22);
#endif
  for (long long z_t104_start = 0; z_t104_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t104_start += SCALY_WIDTH_8_8_8_8) {
    lanes_70(z_t104_start, SCALY_WIDTH_8_8_8_8, s23);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_70(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s23);
#endif
  for (long long i_t104 = 0; i_t104 < 756; ++i_t104) {
    s23[(((i_t104 / 18) * 3) + i_t104)] = s22[i_t104];
  }
  for (long long i_t104_2 = 0; i_t104_2 < 756; ++i_t104_2) {
    int64_t v179 = ((3 + ((i_t104_2 / 18) * 3)) + i_t104_2);
    s23[v179] = (s23[v179] + s21[i_t104_2]);
  }
  for (long long i_t105_start = 0; i_t105_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t105_start += SCALY_WIDTH_8_8_8_8) {
    lanes_71(i_t105_start, SCALY_WIDTH_8_8_8_8, s20, s21);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_71(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s21);
#endif
  for (long long i_t106 = 0; i_t106 < 1638; ++i_t106) {
    int64_t v182 = (i_t106 / 39);
    int64_t v183 = (i_t106 % 39);
    int64_t v184 = (k25[v183] * 6);
    int64_t v185 = k26[v183];
    s22[((3 + (v182 * 3)) + i_t106)] = (s23[(((((v182 * 42) + v184) + v185) / 6) * 3)] * s21[(v184 + v185)]);
  }
  for (long long i_t107 = 0; i_t107 < 1638; ++i_t107) {
    int64_t v186 = ((3 + ((i_t107 / 39) * 3)) + i_t107);
    s21[v186] = (s12[v186] + s22[v186]);
  }
  for (long long i_t108_start = 0; i_t108_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t108_start += SCALY_WIDTH_8_8_8_8) {
    lanes_72(i_t108_start, SCALY_WIDTH_8_8_8_8, s12, s20);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_72(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s12, s20);
#endif
  for (long long i_t109 = 0; i_t109 < 1638; ++i_t109) {
    int64_t v189 = (i_t109 / 39);
    int64_t v190 = (i_t109 % 39);
    int64_t v191 = (k25[v190] * 6);
    int64_t v192 = k26[v190];
    s22[((3 + (v189 * 3)) + i_t109)] = (s23[(1 + (((((v189 * 42) + v191) + v192) / 6) * 3))] * s12[(v191 + v192)]);
  }
  for (long long i_t110 = 0; i_t110 < 1638; ++i_t110) {
    int64_t v193 = ((3 + ((i_t110 / 39) * 3)) + i_t110);
    s12[v193] = (s21[v193] + s22[v193]);
  }
  for (long long i_t111_start = 0; i_t111_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t111_start += SCALY_WIDTH_8_8_8_8) {
    lanes_73(i_t111_start, SCALY_WIDTH_8_8_8_8, s20, s21);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_73(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s21);
#endif
  for (long long i_t112 = 0; i_t112 < 1638; ++i_t112) {
    int64_t v196 = (i_t112 / 39);
    int64_t v197 = (i_t112 % 39);
    int64_t v198 = (k25[v197] * 6);
    int64_t v199 = k26[v197];
    s20[((3 + (v196 * 3)) + i_t112)] = (s23[(2 + (((((v196 * 42) + v198) + v199) / 6) * 3))] * s21[(v198 + v199)]);
  }
  for (long long i_t113 = 0; i_t113 < 1638; ++i_t113) {
    int64_t v200 = ((3 + ((i_t113 / 39) * 3)) + i_t113);
    s21[v200] = (s12[v200] + s20[v200]);
  }
  for (long long z_t114 = 0; z_t114 < 126; ++z_t114) {
    s12[((21 + ((z_t114 / 3) * 21)) + z_t114)] = 0.0;
  }
  for (long long i_t114 = 0; i_t114 < 756; ++i_t114) {
    int64_t v201 = (i_t114 / 18);
    int64_t v202 = ((3 + (v201 * 3)) + i_t114);
    s12[((3 + (v201 * 6)) + i_t114)] = s21[(((v202 / 3) * 3) + v202)];
  }
  for (long long i_t114_2 = 0; i_t114_2 < 882; ++i_t114_2) {
    int64_t v203 = ((3 + ((i_t114_2 / 21) * 3)) + i_t114_2);
    s12[v203] = (s12[v203] + s21[((3 + ((i_t114_2 / 3) * 3)) + i_t114_2)]);
  }
  for (long long z_t115_start = 0; z_t115_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t115_start += SCALY_WIDTH_8_8_8_8) {
    lanes_74(z_t115_start, SCALY_WIDTH_8_8_8_8, s20);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_74(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s20);
#endif
  for (long long i_t115 = 0; i_t115 < 882; ++i_t115) {
    int64_t v204 = (i_t115 / 21);
    s20[((v204 * 18) + i_t115)] = s12[((v204 * 24) + (3 + (i_t115 % 21)))];
  }
  for (long long i_t115_2 = 0; i_t115_2 < 756; ++i_t115_2) {
    int64_t v205 = (i_t115_2 / 18);
    int64_t v206 = ((21 + (v205 * 21)) + i_t115_2);
    s20[v206] = (s20[v206] + s17[((v205 * 39) + (i_t115_2 % 18))]);
  }
  for (long long i_t116_start = 0; i_t116_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t116_start += SCALY_WIDTH_8_8_8_8) {
    lanes_75(i_t116_start, SCALY_WIDTH_8_8_8_8, s12, s20);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_75(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s12, s20);
#endif
  for (long long i_t117_start = 0; i_t117_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t117_start += SCALY_WIDTH_8_8_8_8) {
    lanes_76(i_t117_start, SCALY_WIDTH_8_8_8_8, s12, s17, s18);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_76(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s12, s17, s18);
#endif
  for (long long i_t123_start = 0; i_t123_start <= 126 - SCALY_WIDTH_8_8_8_8; i_t123_start += SCALY_WIDTH_8_8_8_8) {
    lanes_77(i_t123_start, SCALY_WIDTH_8_8_8_8, s17, s18, t122);
  }
#if (126 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_77(126 - 126 % SCALY_WIDTH_8_8_8_8, 126 % SCALY_WIDTH_8_8_8_8, s17, s18, t122);
#endif
  for (long long i_t124_start = 0; i_t124_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t124_start += SCALY_WIDTH_8_8_8_8) {
    lanes_78(i_t124_start, SCALY_WIDTH_8_8_8_8, s13, s17, s4);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_78(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s13, s17, s4);
#endif
  for (long long i_t125_start = 0; i_t125_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t125_start += SCALY_WIDTH_8_8_8_8) {
    lanes_79(i_t125_start, SCALY_WIDTH_8_8_8_8, s17, s20, s4);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_79(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s17, s20, s4);
#endif
  for (long long j_t126_0 = 0; j_t126_0 < 3; ++j_t126_0) {
    s13[j_t126_0] = 0.0;
  }
  for (long long j_t126_1_start = 0; j_t126_1_start <= 21 - SCALY_WIDTH_8_8_8_8; j_t126_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_80(j_t126_1_start, SCALY_WIDTH_8_8_8_8, s13, z);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_80(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s13, z);
#endif
  for (long long it_t127 = 0; it_t127 < 1; ++it_t127) {
    int64_t v207 = (3 * it_t127);
    force_adj_3b380608b7_support_raw((s6 + v207), (s6 + (3 + v207)), (s16 + v207), (s17 + (it_t127 * 6)));
  }
  for (long long it_t127_2_start = 0; it_t127_2_start <= 6 - SCALY_WIDTH_4_8_8_8; it_t127_2_start += SCALY_WIDTH_4_8_8_8) {
    lanes_81(it_t127_2_start, SCALY_WIDTH_4_8_8_8, s16, s17, s6);
  }
#if (6 % SCALY_WIDTH_4_8_8_8) != 0
  lanes_81(6 - 6 % SCALY_WIDTH_4_8_8_8, 6 % SCALY_WIDTH_4_8_8_8, s16, s17, s6);
#endif
  for (long long z_t128 = 0; z_t128 < 3; ++z_t128) {
    s0[(21 + z_t128)] = 0.0;
  }
  for (long long i_t128_start = 0; i_t128_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t128_start += SCALY_WIDTH_8_8_8_8) {
    lanes_82(i_t128_start, SCALY_WIDTH_8_8_8_8, s0, s17);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_82(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s0, s17);
#endif
  for (long long i_t128_2_start = 0; i_t128_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t128_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_83(i_t128_2_start, SCALY_WIDTH_8_8_8_8, s0, s17);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_83(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s0, s17);
#endif
  for (long long z_t129_start = 0; z_t129_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t129_start += SCALY_WIDTH_8_8_8_8) {
    lanes_84(z_t129_start, SCALY_WIDTH_8_8_8_8, s1);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_84(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s1);
#endif
  for (long long i_t129_start = 0; i_t129_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t129_start += SCALY_WIDTH_8_8_8_8) {
    lanes_85(i_t129_start, SCALY_WIDTH_8_8_8_8, s0, s1);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_85(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s0, s1);
#endif
  for (long long i_t129_2_start = 0; i_t129_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t129_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_86(i_t129_2_start, SCALY_WIDTH_8_8_8_8, s1, s9);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_86(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s1, s9);
#endif
  for (long long i_t130_start = 0; i_t130_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t130_start += SCALY_WIDTH_8_8_8_8) {
    lanes_87(i_t130_start, SCALY_WIDTH_8_8_8_8, s1, s6, s8);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_87(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s1, s6, s8);
#endif
  for (long long i_t131_start = 0; i_t131_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t131_start += SCALY_WIDTH_8_8_8_8) {
    lanes_88(i_t131_start, SCALY_WIDTH_8_8_8_8, s15, s6);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_88(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s15, s6);
#endif
  for (long long z_t132_start = 0; z_t132_start <= 21 - SCALY_WIDTH_8_8_8_8; z_t132_start += SCALY_WIDTH_8_8_8_8) {
    lanes_89(z_t132_start, SCALY_WIDTH_8_8_8_8, s16);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_89(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s16);
#endif
  for (long long i_t132_start = 0; i_t132_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t132_start += SCALY_WIDTH_8_8_8_8) {
    lanes_90(i_t132_start, SCALY_WIDTH_8_8_8_8, s15, s16);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_90(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s15, s16);
#endif
  for (long long i_t132_2_start = 0; i_t132_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t132_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_91(i_t132_2_start, SCALY_WIDTH_8_8_8_8, s15, s16);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_91(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s15, s16);
#endif
  for (long long it_t133 = 0; it_t133 < 1; ++it_t133) {
    int64_t v214 = (3 * it_t133);
    force_adj_3b380608b7_fwd_pack_cf6acb5575_support_raw((s13 + v214), (s13 + (3 + v214)), (s16 + v214), (s20 + (it_t133 * 54)));
  }
  for (long long it_t133_2_start = 0; it_t133_2_start <= 6 - SCALY_WIDTH_2_4_8_8; it_t133_2_start += SCALY_WIDTH_2_4_8_8) {
    lanes_92(it_t133_2_start, SCALY_WIDTH_2_4_8_8, s13, s16, s20);
  }
#if (6 % SCALY_WIDTH_2_4_8_8) != 0
  lanes_92(6 - 6 % SCALY_WIDTH_2_4_8_8, 6 % SCALY_WIDTH_2_4_8_8, s13, s16, s20);
#endif
  for (long long z_t134_start = 0; z_t134_start <= 1764 - SCALY_WIDTH_8_8_8_8; z_t134_start += SCALY_WIDTH_8_8_8_8) {
    lanes_93(z_t134_start, SCALY_WIDTH_8_8_8_8, s21);
  }
#if (1764 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_93(1764 - 1764 % SCALY_WIDTH_8_8_8_8, 1764 % SCALY_WIDTH_8_8_8_8, s21);
#endif
  for (long long i_t134 = 0; i_t134 < 108; ++i_t134) {
    int64_t v217 = (18 + i_t134);
    s21[(((6 + ((i_t134 / 18) * 6)) + ((i_t134 / 6) * 36)) + i_t134)] = s20[(((v217 / 18) * 36) + v217)];
  }
  for (long long i_t134_2 = 0; i_t134_2 < 126; ++i_t134_2) {
    int64_t v218 = (i_t134_2 / 18);
    int64_t v219 = (((v218 * 6) + ((i_t134_2 / 6) * 36)) + i_t134_2);
    s21[v219] = (s21[v219] + s20[((18 + (v218 * 36)) + i_t134_2)]);
  }
  for (long long i_t135_start = 0; i_t135_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t135_start += SCALY_WIDTH_8_8_8_8) {
    lanes_94(i_t135_start, SCALY_WIDTH_8_8_8_8, s12, s22);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_94(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s12, s22);
#endif
  for (long long i_t136_start = 0; i_t136_start <= 756 - SCALY_WIDTH_8_8_8_8; i_t136_start += SCALY_WIDTH_8_8_8_8) {
    lanes_95(i_t136_start, SCALY_WIDTH_8_8_8_8, s22, s23);
  }
#if (756 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_95(756 - 756 % SCALY_WIDTH_8_8_8_8, 756 % SCALY_WIDTH_8_8_8_8, s22, s23);
#endif
  for (long long z_t137_start = 0; z_t137_start <= 882 - SCALY_WIDTH_8_8_8_8; z_t137_start += SCALY_WIDTH_8_8_8_8) {
    lanes_96(z_t137_start, SCALY_WIDTH_8_8_8_8, s24);
  }
#if (882 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_96(882 - 882 % SCALY_WIDTH_8_8_8_8, 882 % SCALY_WIDTH_8_8_8_8, s24);
#endif
  for (long long i_t137 = 0; i_t137 < 756; ++i_t137) {
    s24[(((i_t137 / 18) * 3) + i_t137)] = s23[i_t137];
  }
  for (long long i_t137_2 = 0; i_t137_2 < 756; ++i_t137_2) {
    int64_t v220 = ((3 + ((i_t137_2 / 18) * 3)) + i_t137_2);
    s24[v220] = (s24[v220] + s22[i_t137_2]);
  }
  for (long long i_t138_start = 0; i_t138_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t138_start += SCALY_WIDTH_8_8_8_8) {
    lanes_97(i_t138_start, SCALY_WIDTH_8_8_8_8, s20, s22);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_97(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s22);
#endif
  for (long long i_t139 = 0; i_t139 < 1638; ++i_t139) {
    int64_t v223 = (i_t139 / 39);
    int64_t v224 = (i_t139 % 39);
    int64_t v225 = (k25[v224] * 6);
    int64_t v226 = k26[v224];
    s23[((3 + (v223 * 3)) + i_t139)] = (s24[(((((v223 * 42) + v225) + v226) / 6) * 3)] * s22[(v225 + v226)]);
  }
  for (long long i_t140 = 0; i_t140 < 1638; ++i_t140) {
    int64_t v227 = ((3 + ((i_t140 / 39) * 3)) + i_t140);
    s22[v227] = (s21[v227] + s23[v227]);
  }
  for (long long i_t141_start = 0; i_t141_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t141_start += SCALY_WIDTH_8_8_8_8) {
    lanes_98(i_t141_start, SCALY_WIDTH_8_8_8_8, s20, s21);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_98(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s21);
#endif
  for (long long i_t142 = 0; i_t142 < 1638; ++i_t142) {
    int64_t v230 = (i_t142 / 39);
    int64_t v231 = (i_t142 % 39);
    int64_t v232 = (k25[v231] * 6);
    int64_t v233 = k26[v231];
    s23[((3 + (v230 * 3)) + i_t142)] = (s24[(1 + (((((v230 * 42) + v232) + v233) / 6) * 3))] * s21[(v232 + v233)]);
  }
  for (long long i_t143 = 0; i_t143 < 1638; ++i_t143) {
    int64_t v234 = ((3 + ((i_t143 / 39) * 3)) + i_t143);
    s21[v234] = (s22[v234] + s23[v234]);
  }
  for (long long i_t144_start = 0; i_t144_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t144_start += SCALY_WIDTH_8_8_8_8) {
    lanes_99(i_t144_start, SCALY_WIDTH_8_8_8_8, s20, s22);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_99(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s20, s22);
#endif
  for (long long i_t145 = 0; i_t145 < 1638; ++i_t145) {
    int64_t v237 = (i_t145 / 39);
    int64_t v238 = (i_t145 % 39);
    int64_t v239 = (k25[v238] * 6);
    int64_t v240 = k26[v238];
    s20[((3 + (v237 * 3)) + i_t145)] = (s24[(2 + (((((v237 * 42) + v239) + v240) / 6) * 3))] * s22[(v239 + v240)]);
  }
  for (long long i_t146 = 0; i_t146 < 1638; ++i_t146) {
    int64_t v241 = ((3 + ((i_t146 / 39) * 3)) + i_t146);
    s22[v241] = (s21[v241] + s20[v241]);
  }
  for (long long z_t147 = 0; z_t147 < 126; ++z_t147) {
    s20[((21 + ((z_t147 / 3) * 21)) + z_t147)] = 0.0;
  }
  for (long long i_t147 = 0; i_t147 < 756; ++i_t147) {
    int64_t v242 = (i_t147 / 18);
    int64_t v243 = ((3 + (v242 * 3)) + i_t147);
    s20[((3 + (v242 * 6)) + i_t147)] = s22[(((v243 / 3) * 3) + v243)];
  }
  for (long long i_t147_2 = 0; i_t147_2 < 882; ++i_t147_2) {
    int64_t v244 = ((3 + ((i_t147_2 / 21) * 3)) + i_t147_2);
    s20[v244] = (s20[v244] + s22[((3 + ((i_t147_2 / 3) * 3)) + i_t147_2)]);
  }
  for (long long z_t148_start = 0; z_t148_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t148_start += SCALY_WIDTH_8_8_8_8) {
    lanes_100(z_t148_start, SCALY_WIDTH_8_8_8_8, s21);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_100(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s21);
#endif
  for (long long i_t148 = 0; i_t148 < 882; ++i_t148) {
    int64_t v245 = (i_t148 / 21);
    s21[((v245 * 18) + i_t148)] = s20[((v245 * 24) + (3 + (i_t148 % 21)))];
  }
  for (long long i_t148_2 = 0; i_t148_2 < 756; ++i_t148_2) {
    int64_t v246 = (i_t148_2 / 18);
    int64_t v247 = ((21 + (v246 * 21)) + i_t148_2);
    s21[v247] = (s21[v247] + s12[((v246 * 39) + (i_t148_2 % 18))]);
  }
  for (long long i_t149_start = 0; i_t149_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t149_start += SCALY_WIDTH_8_8_8_8) {
    lanes_101(i_t149_start, SCALY_WIDTH_8_8_8_8, s12, s21, s4);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_101(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s12, s21, s4);
#endif
  for (long long z_t160_start = 0; z_t160_start <= 1638 - SCALY_WIDTH_8_8_8_8; z_t160_start += SCALY_WIDTH_8_8_8_8) {
    lanes_102(z_t160_start, SCALY_WIDTH_8_8_8_8, s4);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_102(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s4);
#endif
  for (long long i_t160_start = 0; i_t160_start <= 1638 - SCALY_WIDTH_8_8_8_8; i_t160_start += SCALY_WIDTH_8_8_8_8) {
    lanes_103(i_t160_start, SCALY_WIDTH_8_8_8_8, s12, s4);
  }
#if (1638 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_103(1638 - 1638 % SCALY_WIDTH_8_8_8_8, 1638 % SCALY_WIDTH_8_8_8_8, s12, s4);
#endif
  for (long long i_t160_2 = 0; i_t160_2 < 882; ++i_t160_2) {
    int64_t v248 = ((18 + ((i_t160_2 / 21) * 18)) + i_t160_2);
    s4[v248] = (s4[v248] + t159[v248]);
  }
  for (long long z_t161_start = 0; z_t161_start <= 1764 - SCALY_WIDTH_8_8_8_8; z_t161_start += SCALY_WIDTH_8_8_8_8) {
    lanes_104(z_t161_start, SCALY_WIDTH_8_8_8_8, s12);
  }
#if (1764 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_104(1764 - 1764 % SCALY_WIDTH_8_8_8_8, 1764 % SCALY_WIDTH_8_8_8_8, s12);
#endif
  for (long long i_t161 = 0; i_t161 < 126; ++i_t161) {
    s12[((39 + ((i_t161 / 3) * 39)) + i_t161)] = s18[i_t161];
  }
  for (long long i_t161_2 = 0; i_t161_2 < 1638; ++i_t161_2) {
    int64_t v249 = (((i_t161_2 / 39) * 3) + i_t161_2);
    s12[v249] = (s12[v249] + s4[i_t161_2]);
  }
  for (long long it_t162 = 0; it_t162 < 1; ++it_t162) {
    int64_t v250 = (3 * it_t162);
    force_adj_3b380608b7_support_raw((s13 + v250), (s13 + (3 + v250)), (s16 + v250), (s4 + (it_t162 * 6)));
  }
  for (long long it_t162_2_start = 0; it_t162_2_start <= 6 - SCALY_WIDTH_4_8_8_8; it_t162_2_start += SCALY_WIDTH_4_8_8_8) {
    lanes_105(it_t162_2_start, SCALY_WIDTH_4_8_8_8, s13, s16, s4);
  }
#if (6 % SCALY_WIDTH_4_8_8_8) != 0
  lanes_105(6 - 6 % SCALY_WIDTH_4_8_8_8, 6 % SCALY_WIDTH_4_8_8_8, s13, s16, s4);
#endif
  for (long long z_t163 = 0; z_t163 < 3; ++z_t163) {
    s0[(21 + z_t163)] = 0.0;
  }
  for (long long i_t163_start = 0; i_t163_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t163_start += SCALY_WIDTH_8_8_8_8) {
    lanes_106(i_t163_start, SCALY_WIDTH_8_8_8_8, s0, s4);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_106(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s0, s4);
#endif
  for (long long i_t163_2_start = 0; i_t163_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t163_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_107(i_t163_2_start, SCALY_WIDTH_8_8_8_8, s0, s4);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_107(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s0, s4);
#endif
  for (long long z_t164_start = 0; z_t164_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t164_start += SCALY_WIDTH_8_8_8_8) {
    lanes_108(z_t164_start, SCALY_WIDTH_8_8_8_8, s2);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_108(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s2);
#endif
  for (long long i_t164_start = 0; i_t164_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t164_start += SCALY_WIDTH_8_8_8_8) {
    lanes_109(i_t164_start, SCALY_WIDTH_8_8_8_8, s0, s2);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_109(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s0, s2);
#endif
  for (long long i_t164_2_start = 0; i_t164_2_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t164_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_110(i_t164_2_start, SCALY_WIDTH_8_8_8_8, s2, s6);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_110(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s2, s6);
#endif
  for (long long z_t165 = 0; z_t165 < 3; ++z_t165) {
    s0[(18 + z_t165)] = 0.0;
  }
  for (long long i_t165_start = 0; i_t165_start <= 18 - SCALY_WIDTH_8_8_8_8; i_t165_start += SCALY_WIDTH_8_8_8_8) {
    lanes_111(i_t165_start, SCALY_WIDTH_8_8_8_8, s0, t150, z);
  }
#if (18 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_111(18 - 18 % SCALY_WIDTH_8_8_8_8, 18 % SCALY_WIDTH_8_8_8_8, s0, t150, z);
#endif
  for (long long i_t165_2 = 0; i_t165_2 < 3; ++i_t165_2) {
    int64_t v257 = (18 + i_t165_2);
    s0[v257] = (s0[v257] + (2.0 * (t155[i_t165_2] * (z[v257] - k166[i_t165_2]))));
  }
  for (long long z_t167_start = 0; z_t167_start <= 39 - SCALY_WIDTH_8_8_8_8; z_t167_start += SCALY_WIDTH_8_8_8_8) {
    lanes_112(z_t167_start, SCALY_WIDTH_8_8_8_8, s4);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_112(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s4);
#endif
  for (long long i_t167_start = 0; i_t167_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t167_start += SCALY_WIDTH_8_8_8_8) {
    lanes_113(i_t167_start, SCALY_WIDTH_8_8_8_8, lam_g, s1, s2, s3, s4, s7);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_113(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, lam_g, s1, s2, s3, s4, s7);
#endif
  for (long long i_t167_2_start = 0; i_t167_2_start <= 21 - SCALY_WIDTH_8_8_8_8; i_t167_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_114(i_t167_2_start, SCALY_WIDTH_8_8_8_8, s0, s4);
  }
#if (21 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_114(21 - 21 % SCALY_WIDTH_8_8_8_8, 21 % SCALY_WIDTH_8_8_8_8, s0, s4);
#endif
  for (long long z_t168_start = 0; z_t168_start <= 42 - SCALY_WIDTH_8_8_8_8; z_t168_start += SCALY_WIDTH_8_8_8_8) {
    lanes_115(z_t168_start, SCALY_WIDTH_8_8_8_8, s0);
  }
#if (42 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_115(42 - 42 % SCALY_WIDTH_8_8_8_8, 42 % SCALY_WIDTH_8_8_8_8, s0);
#endif
  for (long long i_t168 = 0; i_t168 < 3; ++i_t168) {
    int64_t v259 = (39 + i_t168);
    int64_t v260 = (18 + i_t168);
    s0[v259] = ((lam_g[v259] + (((s8[v260] + s11[v260]) + s9[v260]) + s6[v260])) + (2.0 * (t119[i_t168] * t1[i_t168])));
  }
  for (long long i_t168_2_start = 0; i_t168_2_start <= 39 - SCALY_WIDTH_8_8_8_8; i_t168_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_116(i_t168_2_start, SCALY_WIDTH_8_8_8_8, s0, s4);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_116(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s0, s4);
#endif
  for (long long j_hess_0_0 = 0; j_hess_0_0 < 42; ++j_hess_0_0) {
    for (long long j_hess_0_start = 0; j_hess_0_start <= 42 - SCALY_WIDTH_8_8_8_8; j_hess_0_start += SCALY_WIDTH_8_8_8_8) {
      lanes_117(j_hess_0_start, SCALY_WIDTH_8_8_8_8, hess, s12, j_hess_0_0);
    }
#if (42 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_117(42 - 42 % SCALY_WIDTH_8_8_8_8, 42 % SCALY_WIDTH_8_8_8_8, hess, s12, j_hess_0_0);
#endif
  }
  for (long long j_hess_1_start = 0; j_hess_1_start <= 42 - SCALY_WIDTH_8_8_8_8; j_hess_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_118(j_hess_1_start, SCALY_WIDTH_8_8_8_8, hess, s0);
  }
#if (42 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_118(42 - 42 % SCALY_WIDTH_8_8_8_8, 42 % SCALY_WIDTH_8_8_8_8, hess, s0);
#endif
}

static inline void paper_M6_N25_stages_initial_hess_raw(const double* x, const double* initial_state, const double* lam_g, double* hess) {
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

static inline void paper_M6_N25_stages_terminal_hess_raw(const double* z, const double* lam_f, const double* lam_g, double* hess) {
  (void)z;
  (void)lam_f;
  (void)lam_g;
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
  *(double2*)(hess + 1520) = (double2){0.0, 0.0};
  *(double2*)(hess + 1522) = (double2){0.0, 0.0};
  *(double2*)(hess + 1524) = (double2){0.0, 0.0};
  *(double2*)(hess + 1526) = (double2){0.0, 0.0};
  *(double2*)(hess + 1528) = (double2){0.0, 0.0};
  *(double2*)(hess + 1530) = (double2){0.0, 0.0};
  *(double2*)(hess + 1532) = (double2){0.0, 0.0};
  *(double2*)(hess + 1534) = (double2){0.0, 0.0};
  *(double2*)(hess + 1536) = (double2){0.0, 0.0};
  *(double2*)(hess + 1538) = (double2){0.0, 0.0};
  *(double2*)(hess + 1540) = (double2){0.0, 0.0};
  *(double2*)(hess + 1542) = (double2){0.0, 0.0};
  *(double2*)(hess + 1544) = (double2){0.0, 0.0};
  *(double2*)(hess + 1546) = (double2){0.0, 0.0};
  *(double2*)(hess + 1548) = (double2){0.0, 0.0};
  *(double2*)(hess + 1550) = (double2){0.0, 0.0};
  *(double2*)(hess + 1552) = (double2){0.0, 0.0};
  *(double2*)(hess + 1554) = (double2){0.0, 0.0};
  *(double2*)(hess + 1556) = (double2){0.0, 0.0};
  *(double2*)(hess + 1558) = (double2){0.0, 0.0};
}

static inline __attribute__((always_inline)) void lanes_119(long long i, long long n, const double* lam_g, double* s0, int64_t j_t0_0_0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&lam_g[(39 + ((j_t0_0_0 * 39) + i))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = lam_g[(39 + ((j_t0_0_0 * 39) + ((i + k) < 38 ? (i + k) : 38)))];
  lanes_8_8_8_8_vec_st(&s0[(((j_t0_0_0 * 42) + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_120(long long i, long long n, const double* s0, double* s1) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 1520 ? (i + k) : 1520)];
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_121(long long i, long long n, double* s1) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s1[((1521 + i)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_122(long long i, long long n, const double* s0, double* s1) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[(1521 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[(1521 + ((i + k) < 38 ? (i + k) : 38))];
  lanes_8_8_8_8_vec_st(&s1[((1638 + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_123(long long i, long long n, double* s0, const double* s1, int64_t j_t5_0_0) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[((j_t5_0_0 * 39) + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[((j_t5_0_0 * 39) + ((i + k) < 38 ? (i + k) : 38))];
  lanes_8_8_8_8_vec_st(&s0[(((j_t5_0_0 * 42) + i)) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_124(long long i, long long n, const double* s0, const double* s6, double* stages) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s6[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s6[((i + k) < 1805 ? (i + k) : 1805)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s0[((i + k) < 1805 ? (i + k) : 1805)];
  lanes_8_8_8_8_vec_st(&stages[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_125(long long i, long long n, const double* s6, double* stages) {
  int64_t v1[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v1[k] = (1806 + ((i + k) < 43343 ? (i + k) : 43343));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s6[v1[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s6[v1[k]];
  lanes_8_8_8_8_vec_st(&stages[(v1[0]) + 0], l, n);
}
static inline void SCALY_KERNEL_paper_M6_N25_stages_mapped_hess(const double* z_x_N, const double* initial_state, const double* lam_f, const double* lam_g, double* stages, double* terminal, double* SCALY_W_f64) {
  double* s0 = (SCALY_W_f64 + 45152);
  double* s6 = SCALY_W_f64;
  double* s1 = (SCALY_W_f64 + 46960);
  double s2[126];
  double s3[18];
  double s4[3];
  double* s5 = (SCALY_W_f64 + 48640);
  const double* t2 = z_x_N;
  const double* t6 = (z_x_N + 1050);
  const double* t7 = (lam_g + 1089);
  for (long long j_t0_0_0 = 0; j_t0_0_0 < 25; ++j_t0_0_0) {
    for (long long j_t0_0_start = 0; j_t0_0_start <= 39 - SCALY_WIDTH_8_8_8_8; j_t0_0_start += SCALY_WIDTH_8_8_8_8) {
      lanes_119(j_t0_0_start, SCALY_WIDTH_8_8_8_8, lam_g, s0, j_t0_0_0);
    }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_119(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, lam_g, s0, j_t0_0_0);
#endif
  }
  for (long long j_t0_1_0 = 0; j_t0_1_0 < 25; ++j_t0_1_0) {
    for (long long j_t0_1 = 0; j_t0_1 < 3; ++j_t0_1) {
      s0[((j_t0_1_0 * 42) + (39 + j_t0_1))] = lam_g[(1014 + ((j_t0_1_0 * 3) + j_t0_1))];
    }
  }
  paper_M6_N25_stages_stage_hess_hoist_1_raw(lam_f, s1, s2, s3, s4, s5);
  for (long long it_t1 = 0; it_t1 < 25; ++it_t1) {
    int64_t v0 = (42 * it_t1);
    paper_M6_N25_stages_stage_hess_hoisted_1_raw((z_x_N + v0), lam_f, (s0 + v0), s1, s2, s3, s4, s5, (s6 + (it_t1 * 1806)), (SCALY_W_f64 + 50280));
  }
  paper_M6_N25_stages_initial_hess_raw(t2, initial_state, lam_g, s0);
  for (long long j_t4_0_start = 0; j_t4_0_start <= 1521 - SCALY_WIDTH_8_8_8_8; j_t4_0_start += SCALY_WIDTH_8_8_8_8) {
    lanes_120(j_t4_0_start, SCALY_WIDTH_8_8_8_8, s0, s1);
  }
#if (1521 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_120(1521 - 1521 % SCALY_WIDTH_8_8_8_8, 1521 % SCALY_WIDTH_8_8_8_8, s0, s1);
#endif
  for (long long j_t4_1_start = 0; j_t4_1_start <= 117 - SCALY_WIDTH_8_8_8_8; j_t4_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_121(j_t4_1_start, SCALY_WIDTH_8_8_8_8, s1);
  }
#if (117 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_121(117 - 117 % SCALY_WIDTH_8_8_8_8, 117 % SCALY_WIDTH_8_8_8_8, s1);
#endif
  for (long long j_t4_2_start = 0; j_t4_2_start <= 39 - SCALY_WIDTH_8_8_8_8; j_t4_2_start += SCALY_WIDTH_8_8_8_8) {
    lanes_122(j_t4_2_start, SCALY_WIDTH_8_8_8_8, s0, s1);
  }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_122(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s0, s1);
#endif
  for (long long j_t5_0_0 = 0; j_t5_0_0 < 43; ++j_t5_0_0) {
    for (long long j_t5_0_start = 0; j_t5_0_start <= 39 - SCALY_WIDTH_8_8_8_8; j_t5_0_start += SCALY_WIDTH_8_8_8_8) {
      lanes_123(j_t5_0_start, SCALY_WIDTH_8_8_8_8, s0, s1, j_t5_0_0);
    }
#if (39 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_123(39 - 39 % SCALY_WIDTH_8_8_8_8, 39 % SCALY_WIDTH_8_8_8_8, s0, s1, j_t5_0_0);
#endif
  }
  for (long long j_t5_1_0 = 0; j_t5_1_0 < 43; ++j_t5_1_0) {
    for (long long j_t5_1 = 0; j_t5_1 < 3; ++j_t5_1) {
      s0[((j_t5_1_0 * 42) + (39 + j_t5_1))] = 0.0;
    }
  }
  for (long long j_stages_0_start = 0; j_stages_0_start <= 1806 - SCALY_WIDTH_8_8_8_8; j_stages_0_start += SCALY_WIDTH_8_8_8_8) {
    lanes_124(j_stages_0_start, SCALY_WIDTH_8_8_8_8, s0, s6, stages);
  }
#if (1806 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_124(1806 - 1806 % SCALY_WIDTH_8_8_8_8, 1806 % SCALY_WIDTH_8_8_8_8, s0, s6, stages);
#endif
  for (long long j_stages_1_start = 0; j_stages_1_start <= 43344 - SCALY_WIDTH_8_8_8_8; j_stages_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_125(j_stages_1_start, SCALY_WIDTH_8_8_8_8, s6, stages);
  }
#if (43344 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_125(43344 - 43344 % SCALY_WIDTH_8_8_8_8, 43344 % SCALY_WIDTH_8_8_8_8, s6, stages);
#endif
  paper_M6_N25_stages_terminal_hess_raw(t6, lam_f, t7, terminal);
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
