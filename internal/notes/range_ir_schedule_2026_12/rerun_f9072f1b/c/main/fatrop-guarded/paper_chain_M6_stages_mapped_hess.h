/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * lanes=auto, dialect=gnu, vector_libm=glibc, reciprocal=False, frame_budget=65536
 * Math library: glibc x86-64; tanh requires glibc >= 2.35
 * gcc -O3 -march=native -mno-avx512f -fno-math-errno -c paper_chain_M6_stages_mapped_hess.c
 * clang -O3 -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec -c paper_chain_M6_stages_mapped_hess.c
 * Link with: -lmvec -lm
 */
#pragma once

#include <stdbool.h>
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

#define paper_chain_M6_stages_mapped_hess_SZ_ARG 4
#define paper_chain_M6_stages_mapped_hess_SZ_RES 2
#define paper_chain_M6_stages_mapped_hess_WORKSPACE_BYTES 723520
#define paper_chain_M6_stages_mapped_hess_FRAME_BYTES 63958

#ifdef __cplusplus
extern "C" {
#endif
void paper_chain_M6_stages_mapped_hess(const paper_chain_M6_stages_mapped_hess_z_x_N_t* z_x_N, const paper_chain_M6_stages_mapped_hess_initial_state_t* initial_state, const paper_chain_M6_stages_mapped_hess_lam_f_t* lam_f, const paper_chain_M6_stages_mapped_hess_lam_g_t* lam_g, paper_chain_M6_stages_mapped_hess_stages_t* stages, paper_chain_M6_stages_mapped_hess_terminal_t* terminal, paper_chain_M6_stages_mapped_hess_workspace_t* w);
int paper_chain_M6_stages_mapped_hess_abi(const void* const* arg, void* const* res, paper_chain_M6_stages_mapped_hess_workspace_t* w);
#ifdef __cplusplus
}
#endif

static inline int paper_chain_M6_stages_mapped_hess_call(const paper_chain_M6_stages_mapped_hess_z_x_N_t* z_x_N, const paper_chain_M6_stages_mapped_hess_initial_state_t* initial_state, const paper_chain_M6_stages_mapped_hess_lam_f_t* lam_f, const paper_chain_M6_stages_mapped_hess_lam_g_t* lam_g, paper_chain_M6_stages_mapped_hess_stages_t* stages, paper_chain_M6_stages_mapped_hess_terminal_t* terminal, paper_chain_M6_stages_mapped_hess_workspace_t* workspace) {
  const void* arg[paper_chain_M6_stages_mapped_hess_SZ_ARG > 0 ? paper_chain_M6_stages_mapped_hess_SZ_ARG : 1] = {z_x_N->data, initial_state->data, lam_f->data, lam_g->data};
  void* res[paper_chain_M6_stages_mapped_hess_SZ_RES > 0 ? paper_chain_M6_stages_mapped_hess_SZ_RES : 1] = {stages->data, terminal->data};
  return paper_chain_M6_stages_mapped_hess_abi(arg, res, workspace);
}
