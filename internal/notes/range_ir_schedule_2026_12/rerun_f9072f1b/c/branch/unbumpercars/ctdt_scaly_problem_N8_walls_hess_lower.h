/* Scaly build recipe
 * CPU baseline: generic
 * lanes=auto, dialect=gnu, vector_libm=glibc, reciprocal=False, frame_budget=65536
 * Math library: glibc x86-64; tanh requires glibc >= 2.35
 * gcc -O3 -fno-math-errno -c ctdt_scaly_problem_N8_walls_hess_lower.c
 * clang -O3 -fno-math-errno -fveclib=libmvec -c ctdt_scaly_problem_N8_walls_hess_lower.c
 * Link with: -lmvec -lm
 */
#pragma once

#include <stddef.h>

#ifndef SCALY_SUCCESS
#define SCALY_SUCCESS 0
#endif
#ifndef SCALY_ERR_NULL_ABI
#define SCALY_ERR_NULL_ABI 1
#endif
#ifndef SCALY_ERR_NULL_WORK
#define SCALY_ERR_NULL_WORK 2
#endif
#ifndef SCALY_ERR_NULL_RESULT
#define SCALY_ERR_NULL_RESULT 3
#endif
#ifndef SCALY_ERR_NULL_INPUT
#define SCALY_ERR_NULL_INPUT 4
#endif
#ifndef SCALY_ERR_ALLOC_WORK
#define SCALY_ERR_ALLOC_WORK 5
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

#ifndef SCALY_TYPES_ctdt_scaly_problem_N8_walls_hess_lower
#define SCALY_TYPES_ctdt_scaly_problem_N8_walls_hess_lower
typedef struct { SCALY_ALIGNAS(16) double data[76]; } ctdt_scaly_problem_N8_walls_hess_lower_u_s_t;
typedef struct { SCALY_ALIGNAS(16) double data[56]; } ctdt_scaly_problem_N8_walls_hess_lower_bar_x_t;
typedef struct { SCALY_ALIGNAS(16) double data[16]; } ctdt_scaly_problem_N8_walls_hess_lower_u_des_t;
typedef struct { SCALY_ALIGNAS(16) double data[35079]; } ctdt_scaly_problem_N8_walls_hess_lower_pw_t;
typedef struct { SCALY_ALIGNAS(16) double data[8]; } ctdt_scaly_problem_N8_walls_hess_lower_physics_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } ctdt_scaly_problem_N8_walls_hess_lower_dt_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } ctdt_scaly_problem_N8_walls_hess_lower_lam_f_t;
typedef struct { SCALY_ALIGNAS(16) double data[60]; } ctdt_scaly_problem_N8_walls_hess_lower_lam_g_t;
typedef struct { SCALY_ALIGNAS(16) double data[136]; } ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_t;
typedef struct {
  SCALY_ALIGNAS(64) double f64[111840];
} ctdt_scaly_problem_N8_walls_hess_lower_workspace_t;
#endif

#define ctdt_scaly_problem_N8_walls_hess_lower_SZ_ARG 8
#define ctdt_scaly_problem_N8_walls_hess_lower_SZ_RES 1
#define ctdt_scaly_problem_N8_walls_hess_lower_WORKSPACE_BYTES 894720
#define ctdt_scaly_problem_N8_walls_hess_lower_FRAME_BYTES 62112

#ifdef __cplusplus
extern "C" {
#endif
void ctdt_scaly_problem_N8_walls_hess_lower(const ctdt_scaly_problem_N8_walls_hess_lower_u_s_t* u_s, const ctdt_scaly_problem_N8_walls_hess_lower_bar_x_t* bar_x, const ctdt_scaly_problem_N8_walls_hess_lower_u_des_t* u_des, const ctdt_scaly_problem_N8_walls_hess_lower_pw_t* pw, const ctdt_scaly_problem_N8_walls_hess_lower_physics_t* physics, const ctdt_scaly_problem_N8_walls_hess_lower_dt_t* dt, const ctdt_scaly_problem_N8_walls_hess_lower_lam_f_t* lam_f, const ctdt_scaly_problem_N8_walls_hess_lower_lam_g_t* lam_g, ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_t* sphess_gamma_u_s_u_s, ctdt_scaly_problem_N8_walls_hess_lower_workspace_t* w);
int ctdt_scaly_problem_N8_walls_hess_lower_abi(const void* const* arg, void* const* res, ctdt_scaly_problem_N8_walls_hess_lower_workspace_t* w);
#ifdef __cplusplus
}
#endif

static inline int ctdt_scaly_problem_N8_walls_hess_lower_call(const ctdt_scaly_problem_N8_walls_hess_lower_u_s_t* u_s, const ctdt_scaly_problem_N8_walls_hess_lower_bar_x_t* bar_x, const ctdt_scaly_problem_N8_walls_hess_lower_u_des_t* u_des, const ctdt_scaly_problem_N8_walls_hess_lower_pw_t* pw, const ctdt_scaly_problem_N8_walls_hess_lower_physics_t* physics, const ctdt_scaly_problem_N8_walls_hess_lower_dt_t* dt, const ctdt_scaly_problem_N8_walls_hess_lower_lam_f_t* lam_f, const ctdt_scaly_problem_N8_walls_hess_lower_lam_g_t* lam_g, ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_t* sphess_gamma_u_s_u_s, ctdt_scaly_problem_N8_walls_hess_lower_workspace_t* workspace) {
  const void* arg[ctdt_scaly_problem_N8_walls_hess_lower_SZ_ARG > 0 ? ctdt_scaly_problem_N8_walls_hess_lower_SZ_ARG : 1] = {u_s->data, bar_x->data, u_des->data, pw->data, physics->data, dt->data, lam_f->data, lam_g->data};
  void* res[ctdt_scaly_problem_N8_walls_hess_lower_SZ_RES > 0 ? ctdt_scaly_problem_N8_walls_hess_lower_SZ_RES : 1] = {sphess_gamma_u_s_u_s->data};
  return ctdt_scaly_problem_N8_walls_hess_lower_abi(arg, res, workspace);
}

// Sparse leaf metadata: one local pattern shared by all batch entries.
#define ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_NROW 76
#define ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_NCOL 76
#define ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_NNZ 136
#define ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_NDIM 2
#define ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_STORAGE_SIZE 136
static const int ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_shape[2] = {76, 76};
static const int ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_rows[136] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15};
static const int ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_cols[136] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
