"""Generate north-star C variants for TinyMPC (exact and relaxed) and PIQP (exact hot regions)."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2] / "generated"
TINY = Path("tinympc_safety_filter/solve/scaly/20")
PIQP = Path("oscillating_masses/solve/scaly_multistage/10")
TINY_C = "safety_filter_nx4_N20_solve.c"
PIQP_C = "piqp_sparse_multistage_solve.c"
SOURCE_HASHES = {
  TINY_C: "ab63bff84f45ea1bb60cde15593f95cff919f68835672a19a9b82face7a7b159",
  PIQP_C: "c6cdee65d0f85b867083dbc1e13d0c14450f2c963e3a6b6202f9be75b680f704",
}

TINY_ABI_TAIL = """
int safety_filter_nx4_N20_solve_abi(const void* const* arg, void* const* res, safety_filter_nx4_N20_solve_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!arg[2]) return SCALY_ERR_NULL_INPUT;
  if (!arg[3]) return SCALY_ERR_NULL_INPUT;
  if (!arg[4]) return SCALY_ERR_NULL_INPUT;
  if (!arg[5]) return SCALY_ERR_NULL_INPUT;
  if (!arg[6]) return SCALY_ERR_NULL_INPUT;
  if (!arg[7]) return SCALY_ERR_NULL_INPUT;
  if (!arg[8]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  if (!res[1]) return SCALY_ERR_NULL_RESULT;
  if (!res[2]) return SCALY_ERR_NULL_RESULT;
  if (!res[3]) return SCALY_ERR_NULL_RESULT;
  if (!res[4]) return SCALY_ERR_NULL_RESULT;
  if (!res[5]) return SCALY_ERR_NULL_RESULT;
  if (!res[6]) return SCALY_ERR_NULL_RESULT;
  if (!res[7]) return SCALY_ERR_NULL_RESULT;
  if (!res[8]) return SCALY_ERR_NULL_RESULT;
  if (!res[9]) return SCALY_ERR_NULL_RESULT;
  SCALY_KERNEL_safety_filter_nx4_N20_solve((const double*)arg[0], (const double*)arg[1], (const double*)arg[2], (const double*)arg[3], (const double*)arg[4], (const double*)arg[5], (const double*)arg[6], (const double*)arg[7], (const double*)arg[8], (int32_t*)res[0], (double*)res[1], (double*)res[2], (double*)res[3], (double*)res[4], (double*)res[5], (double*)res[6], (double*)res[7], (double*)res[8], (int32_t*)res[9]);
  return SCALY_SUCCESS;
}

void safety_filter_nx4_N20_solve(const safety_filter_nx4_N20_solve_v_t* v, const safety_filter_nx4_N20_solve_z_t* z, const safety_filter_nx4_N20_solve_vnew_t* vnew, const safety_filter_nx4_N20_solve_znew_t* znew, const safety_filter_nx4_N20_solve_g_t* g, const safety_filter_nx4_N20_solve_y_t* y, const safety_filter_nx4_N20_solve_x0_t* x0, const safety_filter_nx4_N20_solve_xref_t* xref, const safety_filter_nx4_N20_solve_uref_t* uref, safety_filter_nx4_N20_solve_status_t* status, safety_filter_nx4_N20_solve_next_v_t* next_v, safety_filter_nx4_N20_solve_next_z_t* next_z, safety_filter_nx4_N20_solve_next_vnew_t* next_vnew, safety_filter_nx4_N20_solve_next_znew_t* next_znew, safety_filter_nx4_N20_solve_next_g_t* next_g, safety_filter_nx4_N20_solve_next_y_t* next_y, safety_filter_nx4_N20_solve_result_x_t* result_x, safety_filter_nx4_N20_solve_result_u_t* result_u, safety_filter_nx4_N20_solve_info_iter_t* info_iter, safety_filter_nx4_N20_solve_workspace_t* w) {
  (void)w;
  SCALY_KERNEL_safety_filter_nx4_N20_solve((const double*)v->data, (const double*)z->data, (const double*)vnew->data, (const double*)znew->data, (const double*)g->data, (const double*)y->data, (const double*)x0->data, (const double*)xref->data, (const double*)uref->data, (int32_t*)status->data, (double*)next_v->data, (double*)next_z->data, (double*)next_vnew->data, (double*)next_znew->data, (double*)next_g->data, (double*)next_y->data, (double*)result_x->data, (double*)result_u->data, (int32_t*)info_iter->data);
}

#ifdef __cplusplus
}
#endif
"""

TINY_NS_EXACT = (
  """/* North-star exact (byte-identical) TinyMPC safety filter kernel for Cortex-A53. */
#include "safety_filter_nx4_N20_solve.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "Scaly nonfinite-value semantics cannot be compiled with -ffast-math or -ffinite-math-only"
#endif

typedef double double2 __attribute__((vector_size(16), aligned(16)));
typedef double double2_u __attribute__((vector_size(16), aligned(8), may_alias));

static inline __attribute__((always_inline)) double2 ld2(const double* p) {
  return *(const double2_u*)p;
}
static inline __attribute__((always_inline)) void st2(double* p, double2 v) {
  *(double2_u*)p = v;
}
static inline __attribute__((always_inline)) double2 dup2(double x) {
  return (double2){x, x};
}
static inline __attribute__((always_inline)) double2 vabs2(double2 x) {
  return __builtin_elementwise_abs(x);
}
static inline __attribute__((always_inline)) double2 vmax2(double2 x, double2 y) {
  return __builtin_elementwise_maximum(x, y);
}
static inline __attribute__((always_inline)) double2 vmin2(double2 x, double2 y) {
  return __builtin_elementwise_minimum(x, y);
}
static inline __attribute__((always_inline)) double2 clamp_x(double2 t) {
  /* Bounds -1.5 and 1.5 are finite non-zero constants, so IEEE fmax/fmin
   * matches scaly_maximum/scaly_minimum bit-for-bit (including +-0.0, +-Inf, NaN). */
  return vmin2(dup2(1.5), vmax2(dup2(-1.5), t));
}
static inline __attribute__((always_inline)) double2 clamp_u(double2 t) {
  return vmin2(dup2(2.0), vmax2(dup2(-2.0), t));
}

typedef struct {
  double2 g01;
  double2 g23;
  double2 y01;
  double2 s1_01;
} StageDual; /* 64 bytes = 1 cache line */

typedef struct {
  double2 v01;
  double2 v23;
  double2 z01;
} StageSlack; /* 48 bytes */

typedef struct {
  double2 q01;
  double2 q23;
} StageQRef; /* 32 bytes */

#ifdef __cplusplus
extern "C" {
#endif

/* Cold slow path: runs once on convergence (or cap/false-positive probe). Kept noinline so
 * its live state never causes register spills in the hot fast-path loop. */
static __attribute__((noinline)) int exact_slow_finish(
    int iter, double2 x0_01, double2 x0_23, double2 x01, double2 x23, double2 u0,
    double2 vn01_0, double2 vn23_0, double2 zn0, double2 vo01_0, double2 zo0_0,
    const double* v, const double* z, const double2* __restrict__ d_buf,
    StageDual* __restrict__ dual, const StageSlack* __restrict__ slk_in,
    StageSlack* __restrict__ slk_out, double* next_v, double* next_z,
    double* next_vnew, double* next_znew, double* next_g, double* next_y,
    double* result_x, double* result_u, int32_t* status, int32_t* info_iter) {
  const double2 c_k0 = dup2(0.68298742349119279);
  const double2 c_k1 = dup2(1.3536527590265905);
  const double2 c_b0 = dup2(0.0012500000000000002);
  const double2 c_b1 = dup2(0.050000000000000003);

  st2(result_x + 0, x0_01);
  st2(result_x + 2, x0_23);
  st2(result_u + 0, u0);

  double2 vo23_0 = (iter == 0) ? ld2(v + 2) : slk_in[0].v23;
  double2 max_px = vmax2(vabs2(x0_01 - vn01_0), vabs2(x0_23 - vn23_0));
  double2 max_pu = vabs2(u0 - zn0);
  double2 max_dx = vmax2(vabs2(vo01_0 - vn01_0), vabs2(vo23_0 - vn23_0));
  double2 max_du = vabs2(zo0_0 - zn0);

#pragma clang loop unroll(disable)
  for (int k = 1; k < 19; ++k) {
    st2(result_x + 4 * k, x01);
    st2(result_x + 4 * k + 2, x23);
    double2 uk = ((-((c_k0 * x01) + (c_k1 * x23))) - d_buf[k]);
    st2(result_u + 2 * k, uk);
    double2 x01_n = ((x01 + (c_b1 * x23)) + (c_b0 * uk));
    double2 x23_n = (x23 + (c_b1 * uk));

    double2 tx01 = x01 + dual[k].g01;
    double2 tx23 = x23 + dual[k].g23;
    double2 vn01 = clamp_x(tx01);
    double2 vn23 = clamp_x(tx23);
    double2 tu = uk + dual[k].y01;
    double2 zn = clamp_u(tu);
    slk_out[k].v01 = vn01;
    slk_out[k].v23 = vn23;
    slk_out[k].z01 = zn;
    dual[k].g01 = tx01 - vn01;
    dual[k].g23 = tx23 - vn23;
    dual[k].y01 = tu - zn;

    double2 vo01 = (iter == 0) ? ld2(v + 4 * k) : slk_in[k].v01;
    double2 vo23 = (iter == 0) ? ld2(v + 4 * k + 2) : slk_in[k].v23;
    double2 zo = (iter == 0) ? ld2(z + 2 * k) : slk_in[k].z01;
    max_px = vmax2(max_px, vmax2(vabs2(x01 - vn01), vabs2(x23 - vn23)));
    max_pu = vmax2(max_pu, vabs2(uk - zn));
    max_dx = vmax2(max_dx, vmax2(vabs2(vo01 - vn01), vabs2(vo23 - vn23)));
    max_du = vmax2(max_du, vabs2(zo - zn));

    x01 = x01_n;
    x23 = x23_n;
  }

  st2(result_x + 76, x01);
  st2(result_x + 78, x23);
  double2 tx01_19 = x01 + dual[19].g01;
  double2 tx23_19 = x23 + dual[19].g23;
  double2 vn01_19 = clamp_x(tx01_19);
  double2 vn23_19 = clamp_x(tx23_19);
  slk_out[19].v01 = vn01_19;
  slk_out[19].v23 = vn23_19;
  dual[19].g01 = tx01_19 - vn01_19;
  dual[19].g23 = tx23_19 - vn23_19;

  double2 vo01_19 = (iter == 0) ? ld2(v + 76) : slk_in[19].v01;
  double2 vo23_19 = (iter == 0) ? ld2(v + 78) : slk_in[19].v23;
  max_px = vmax2(max_px, vmax2(vabs2(x01 - vn01_19), vabs2(x23 - vn23_19)));
  max_dx = vmax2(max_dx, vmax2(vabs2(vo01_19 - vn01_19), vabs2(vo23_19 - vn23_19)));

  double acc_px = __builtin_elementwise_maximum(max_px[0], max_px[1]);
  double acc_pu = __builtin_elementwise_maximum(max_pu[0], max_pu[1]);
  double acc_dx = __builtin_elementwise_maximum(max_dx[0], max_dx[1]);
  double acc_du = __builtin_elementwise_maximum(max_du[0], max_du[1]);

  bool done = (acc_px < 0.01) && (acc_pu < 0.01) && ((100.0 * acc_dx) < 0.01) && ((100.0 * acc_du) < 0.01);
  if (!done && iter < 499) return 0;

  if (done) {
    if (iter == 0) {
      for (int k = 0; k < 20; ++k) {
        st2(next_v + 4 * k, ld2(v + 4 * k));
        st2(next_v + 4 * k + 2, ld2(v + 4 * k + 2));
      }
      for (int k = 0; k < 19; ++k) st2(next_z + 2 * k, ld2(z + 2 * k));
    } else {
      for (int k = 0; k < 20; ++k) {
        st2(next_v + 4 * k, slk_in[k].v01);
        st2(next_v + 4 * k + 2, slk_in[k].v23);
      }
      for (int k = 0; k < 19; ++k) st2(next_z + 2 * k, slk_in[k].z01);
    }
    status[0] = 0;
    info_iter[0] = iter + 1;
  } else {
    for (int k = 0; k < 20; ++k) {
      st2(next_v + 4 * k, slk_out[k].v01);
      st2(next_v + 4 * k + 2, slk_out[k].v23);
    }
    for (int k = 0; k < 19; ++k) st2(next_z + 2 * k, slk_out[k].z01);
    status[0] = 2;
    info_iter[0] = 500;
  }
  for (int k = 0; k < 20; ++k) {
    st2(next_vnew + 4 * k, slk_out[k].v01);
    st2(next_vnew + 4 * k + 2, slk_out[k].v23);
    st2(next_g + 4 * k, dual[k].g01);
    st2(next_g + 4 * k + 2, dual[k].g23);
  }
  for (int k = 0; k < 19; ++k) {
    st2(next_znew + 2 * k, slk_out[k].z01);
    st2(next_y + 2 * k, dual[k].y01);
  }
  return 1;
}

static inline void SCALY_KERNEL_safety_filter_nx4_N20_solve(
    const double* v, const double* z, const double* vnew, const double* znew,
    const double* g, const double* y, const double* x0, const double* xref,
    const double* uref, int32_t* status, double* next_v, double* next_z,
    double* next_vnew, double* next_znew, double* next_g, double* next_y,
    double* result_x, double* result_u, int32_t* info_iter) {
  SCALY_ALIGNAS(64) StageDual dual[20];
  SCALY_ALIGNAS(64) StageSlack slk[2][20];
  SCALY_ALIGNAS(64) StageQRef qref[19];
  SCALY_ALIGNAS(64) double2 d_buf[19];

  const double2 c_100 = dup2(100.0);
  const double2 c_200 = dup2(200.0);
  const double2 c_a00 = dup2(0.99914626572063603);
  const double2 c_a01 = dup2(-0.034149371174559642);
  const double2 c_k0  = dup2(0.68298742349119279);
  const double2 c_a10 = dup2(0.048307934051216764);
  const double2 c_a11 = dup2(0.93231736204867044);
  const double2 c_k1  = dup2(1.3536527590265905);
  const double2 c_quu = dup2(0.0046658532520438938);
  const double2 c_b0  = dup2(0.0012500000000000002);
  const double2 c_b1  = dup2(0.050000000000000003);

#pragma clang loop unroll(disable)
  for (int k = 0; k < 19; ++k) {
    qref[k].q01 = -(ld2(xref + 4 * k) * c_100);
    qref[k].q23 = -(ld2(xref + 4 * k + 2) * c_100);
    dual[k].g01 = ld2(g + 4 * k);
    dual[k].g23 = ld2(g + 4 * k + 2);
    dual[k].y01 = ld2(y + 2 * k);
    dual[k].s1_01 = -(ld2(uref + 2 * k) * c_200);
    slk[0][k].v01 = ld2(vnew + 4 * k);
    slk[0][k].v23 = ld2(vnew + 4 * k + 2);
    slk[0][k].z01 = ld2(znew + 2 * k);
  }
  dual[19].g01 = ld2(g + 76);
  dual[19].g23 = ld2(g + 78);
  slk[0][19].v01 = ld2(vnew + 76);
  slk[0][19].v23 = ld2(vnew + 78);

  double2 s2_01, s2_23;
  {
    double x76 = xref[76], x77 = xref[77], x78 = xref[78], x79 = xref[79];
    double2 acc01 = (double2){0.0, 0.0};
    acc01 = acc01 + ((double2){3963.5297212620503, 0.0} * dup2(x76));
    acc01 = acc01 + ((double2){0.0, 3963.5297212620503} * dup2(x77));
    acc01 = acc01 + ((double2){2828.5379369963221, 0.0} * dup2(x78));
    acc01 = acc01 + ((double2){0.0, 2828.5379369963221} * dup2(x79));
    s2_01 = -acc01;
    double2 acc23 = (double2){0.0, 0.0};
    acc23 = acc23 + ((double2){2828.5379369963225, 0.0} * dup2(x76));
    acc23 = acc23 + ((double2){0.0, 2828.5379369963225} * dup2(x77));
    acc23 = acc23 + ((double2){5585.3244845312693, 0.0} * dup2(x78));
    acc23 = acc23 + ((double2){0.0, 5585.3244845312693} * dup2(x79));
    s2_23 = -acc23;
  }

  const double2 x0_01 = ld2(x0);
  const double2 x0_23 = ld2(x0 + 2);

  double2 p01 = s2_01 - (c_100 * (slk[0][19].v01 - dual[19].g01));
  double2 p23 = s2_23 - (c_100 * (slk[0][19].v23 - dual[19].g23));

  int cur = 0;

  for (int iter = 0; iter < 500; ++iter) {
    const StageSlack* __restrict__ slk_in = slk[cur];
    StageSlack* __restrict__ slk_out = slk[cur ^ 1];

    /* Fused backward pass k = 18..1 (2x unroll -> zero spills, hides carry/load latency). */
#pragma clang loop unroll_count(2)
    for (int k = 18; k >= 1; --k) {
      double2 q01 = qref[k].q01 - (c_100 * (slk_in[k].v01 - dual[k].g01));
      double2 q23 = qref[k].q23 - (c_100 * (slk_in[k].v23 - dual[k].g23));
      double2 r01 = dual[k].s1_01 - (c_100 * (slk_in[k].z01 - dual[k].y01));
      double2 p01_n = ((q01 + ((c_a00 * p01) + (c_a01 * p23))) - (c_k0 * r01));
      double2 p23_n = ((q23 + ((c_a10 * p01) + (c_a11 * p23))) - (c_k1 * r01));
      d_buf[k] = (c_quu * (((c_b0 * p01) + (c_b1 * p23)) + r01));
      p01 = p01_n;
      p23 = p23_n;
    }
    /* Peeled k = 0: only d0 is needed (p[-1] is dead), kept in register into forward k = 0. */
    double2 r0_01 = dual[0].s1_01 - (c_100 * (slk_in[0].z01 - dual[0].y01));
    double2 d0_reg = (c_quu * (((c_b0 * p01) + (c_b1 * p23)) + r0_01));

    /* Forward pass k = 0 + clip + dual + immediate 2-entry probe. */
    double2 u0 = ((-((c_k0 * x0_01) + (c_k1 * x0_23))) - d0_reg);
    double2 x01 = ((x0_01 + (c_b1 * x0_23)) + (c_b0 * u0));
    double2 x23 = (x0_23 + (c_b1 * u0));

    double2 tx01_0 = x0_01 + dual[0].g01;
    double2 vn01_0 = clamp_x(tx01_0);
    slk_out[0].v01 = vn01_0;
    dual[0].g01 = tx01_0 - vn01_0;

    double2 tx23_0 = x0_23 + dual[0].g23;
    double2 vn23_0 = clamp_x(tx23_0);
    slk_out[0].v23 = vn23_0;
    dual[0].g23 = tx23_0 - vn23_0;

    double2 tu0 = u0 + dual[0].y01;
    double2 zn0 = clamp_u(tu0);
    slk_out[0].z01 = zn0;
    dual[0].y01 = tu0 - zn0;

    double2 vo01_0 = (iter == 0) ? ld2(v) : slk_in[0].v01;
    double2 zo0_0 = (iter == 0) ? ld2(z) : slk_in[0].z01;

    double2 px0 = vabs2(x0_01 - vn01_0);
    double2 pu0 = vabs2(u0 - zn0);
    double2 dx0 = c_100 * vabs2(vo01_0 - vn01_0);
    double2 du0 = c_100 * vabs2(zo0_0 - zn0);
    bool probe_ok =
        (px0[0] < 0.01) && (pu0[0] < 0.01) && (dx0[0] < 0.01) && (du0[0] < 0.01) &&
        (px0[1] < 0.01) && (pu0[1] < 0.01) && (dx0[1] < 0.01) && (du0[1] < 0.01);

    if (__builtin_expect(!probe_ok && iter < 499, 1)) {
      /* Fast path: 2x unroll keeps zero spills while overlapping u[k] clip/dual with step k+1. */
#pragma clang loop unroll_count(2)
      for (int k = 1; k < 19; ++k) {
        double2 uk = ((-((c_k0 * x01) + (c_k1 * x23))) - d_buf[k]);
        double2 tx01 = x01 + dual[k].g01;
        double2 tx23 = x23 + dual[k].g23;
        double2 x01_n = ((x01 + (c_b1 * x23)) + (c_b0 * uk));
        double2 x23_n = (x23 + (c_b1 * uk));
        double2 vn01 = clamp_x(tx01);
        double2 vn23 = clamp_x(tx23);
        double2 tu = uk + dual[k].y01;
        double2 zn = clamp_u(tu);
        slk_out[k].v01 = vn01;
        slk_out[k].v23 = vn23;
        slk_out[k].z01 = zn;
        dual[k].g01 = tx01 - vn01;
        dual[k].g23 = tx23 - vn23;
        dual[k].y01 = tu - zn;
        x01 = x01_n;
        x23 = x23_n;
      }
      double2 tx01_19 = x01 + dual[19].g01;
      double2 tx23_19 = x23 + dual[19].g23;
      double2 vn01_19 = clamp_x(tx01_19);
      double2 vn23_19 = clamp_x(tx23_19);
      double2 g01_19 = tx01_19 - vn01_19;
      double2 g23_19 = tx23_19 - vn23_19;
      slk_out[19].v01 = vn01_19;
      slk_out[19].v23 = vn23_19;
      dual[19].g01 = g01_19;
      dual[19].g23 = g23_19;
      p01 = s2_01 - (c_100 * (vn01_19 - g01_19));
      p23 = s2_23 - (c_100 * (vn23_19 - g23_19));
      cur ^= 1;
      continue;
    }

    if (exact_slow_finish(iter, x0_01, x0_23, x01, x23, u0, vn01_0, vn23_0, zn0, vo01_0, zo0_0,
                          v, z, d_buf, dual, slk_in, slk_out, next_v, next_z, next_vnew,
                          next_znew, next_g, next_y, result_x, result_u, status, info_iter)) {
      return;
    }
    p01 = s2_01 - (c_100 * (slk_out[19].v01 - dual[19].g01));
    p23 = s2_23 - (c_100 * (slk_out[19].v23 - dual[19].g23));
    cur ^= 1;
  }
}
"""
  + TINY_ABI_TAIL
)

TINY_NS_RELAXED = (
  """/* North-star relaxed (within 1e-9, same status & iteration count) TinyMPC safety filter kernel for Cortex-A53. */
#include "safety_filter_nx4_N20_solve.h"

#include <arm_neon.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "Scaly nonfinite-value semantics cannot be compiled with -ffast-math or -ffinite-math-only"
#endif

static inline __attribute__((always_inline)) float64x2_t ld2(const double* p) {
  return vld1q_f64(p);
}
static inline __attribute__((always_inline)) void st2(double* p, float64x2_t v) {
  vst1q_f64(p, v);
}
static inline __attribute__((always_inline)) float64x2_t clamp_x(float64x2_t t, float64x2_t lo, float64x2_t hi) {
  return vminq_f64(hi, vmaxq_f64(lo, t));
}
static inline __attribute__((always_inline)) float64x2_t clamp_u(float64x2_t t, float64x2_t lo, float64x2_t hi) {
  return vminq_f64(hi, vmaxq_f64(lo, t));
}

typedef struct {
  float64x2_t g01;
  float64x2_t g23;
  float64x2_t y01;
  float64x2_t s1_01; /* -2.0 * uref (scaled by 1/rho = 1/100) */
} StageDual; /* 64 bytes = 1 cache line */

typedef struct {
  float64x2_t v01;
  float64x2_t v23;
  float64x2_t z01;
} StageSlack; /* 48 bytes */

typedef struct {
  float64x2_t q01;
  float64x2_t q23;
} StageQRef; /* 32 bytes */

#ifdef __cplusplus
extern "C" {
#endif

static __attribute__((noinline)) int relaxed_slow_finish(
    int iter, float64x2_t x0_01, float64x2_t x0_23, float64x2_t x01, float64x2_t x23,
    float64x2_t u0, float64x2_t vn01_0, float64x2_t vn23_0, float64x2_t zn0,
    float64x2_t pri_m, float64x2_t dua_m, const double* v, const double* z,
    const float64x2_t* __restrict__ neg_d_buf, StageDual* __restrict__ dual,
    const StageSlack* __restrict__ slk_in, StageSlack* __restrict__ slk_out,
    double* next_v, double* next_z, double* next_vnew, double* next_znew,
    double* next_g, double* next_y, double* result_x, double* result_u,
    int32_t* status, int32_t* info_iter) {
  const float64x2_t c_k0  = vdupq_n_f64(0.68298742349119279);
  const float64x2_t c_k1  = vdupq_n_f64(1.3536527590265905);
  const float64x2_t c_b0  = vdupq_n_f64(0.0012500000000000002);
  const float64x2_t c_b1  = vdupq_n_f64(0.050000000000000003);
  const float64x2_t c_xlo = vdupq_n_f64(-1.5);
  const float64x2_t c_xhi = vdupq_n_f64(1.5);
  const float64x2_t c_ulo = vdupq_n_f64(-2.0);
  const float64x2_t c_uhi = vdupq_n_f64(2.0);

  st2(result_x + 0, x0_01);
  st2(result_x + 2, x0_23);
  st2(result_u + 0, u0);

  float64x2_t vo23_0 = (iter == 0) ? ld2(v + 2) : slk_in[0].v23;
  float64x2_t max_pri = vmaxq_f64(pri_m, vabdq_f64(x0_23, vn23_0));
  float64x2_t max_dua = vmaxq_f64(dua_m, vabdq_f64(vo23_0, vn23_0));

#pragma clang loop unroll(disable)
  for (int k = 1; k < 19; ++k) {
    st2(result_x + 4 * k, x01);
    st2(result_x + 4 * k + 2, x23);
    float64x2_t uk = vfmsq_f64(vfmsq_f64(neg_d_buf[k], c_k0, x01), c_k1, x23);
    st2(result_u + 2 * k, uk);
    float64x2_t x01_n = vfmaq_f64(vfmaq_f64(x01, c_b1, x23), c_b0, uk);
    float64x2_t x23_n = vfmaq_f64(x23, c_b1, uk);

    float64x2_t tx01 = vaddq_f64(x01, dual[k].g01);
    float64x2_t tx23 = vaddq_f64(x23, dual[k].g23);
    float64x2_t vn01 = clamp_x(tx01, c_xlo, c_xhi);
    float64x2_t vn23 = clamp_x(tx23, c_xlo, c_xhi);
    float64x2_t tu = vaddq_f64(uk, dual[k].y01);
    float64x2_t zn = clamp_u(tu, c_ulo, c_uhi);
    slk_out[k].v01 = vn01;
    slk_out[k].v23 = vn23;
    slk_out[k].z01 = zn;
    dual[k].g01 = vsubq_f64(tx01, vn01);
    dual[k].g23 = vsubq_f64(tx23, vn23);
    dual[k].y01 = vsubq_f64(tu, zn);

    float64x2_t vo01 = (iter == 0) ? ld2(v + 4 * k) : slk_in[k].v01;
    float64x2_t vo23 = (iter == 0) ? ld2(v + 4 * k + 2) : slk_in[k].v23;
    float64x2_t zo = (iter == 0) ? ld2(z + 2 * k) : slk_in[k].z01;
    max_pri = vmaxq_f64(max_pri, vmaxq_f64(vmaxq_f64(vabdq_f64(x01, vn01), vabdq_f64(x23, vn23)), vabdq_f64(uk, zn)));
    max_dua = vmaxq_f64(max_dua, vmaxq_f64(vmaxq_f64(vabdq_f64(vo01, vn01), vabdq_f64(vo23, vn23)), vabdq_f64(zo, zn)));

    x01 = x01_n;
    x23 = x23_n;
  }

  st2(result_x + 76, x01);
  st2(result_x + 78, x23);
  float64x2_t tx01_19 = vaddq_f64(x01, dual[19].g01);
  float64x2_t tx23_19 = vaddq_f64(x23, dual[19].g23);
  float64x2_t vn01_19 = clamp_x(tx01_19, c_xlo, c_xhi);
  float64x2_t vn23_19 = clamp_x(tx23_19, c_xlo, c_xhi);
  slk_out[19].v01 = vn01_19;
  slk_out[19].v23 = vn23_19;
  dual[19].g01 = vsubq_f64(tx01_19, vn01_19);
  dual[19].g23 = vsubq_f64(tx23_19, vn23_19);

  float64x2_t vo01_19 = (iter == 0) ? ld2(v + 76) : slk_in[19].v01;
  float64x2_t vo23_19 = (iter == 0) ? ld2(v + 78) : slk_in[19].v23;
  max_pri = vmaxq_f64(max_pri, vmaxq_f64(vabdq_f64(x01, vn01_19), vabdq_f64(x23, vn23_19)));
  max_dua = vmaxq_f64(max_dua, vmaxq_f64(vabdq_f64(vo01_19, vn01_19), vabdq_f64(vo23_19, vn23_19)));

  bool done = (vmaxvq_f64(max_pri) < 0.01) && (vmaxvq_f64(max_dua) < 1e-4);
  if (!done && iter < 499) return 0;

  if (done) {
    if (iter == 0) {
      for (int k = 0; k < 20; ++k) {
        st2(next_v + 4 * k, ld2(v + 4 * k));
        st2(next_v + 4 * k + 2, ld2(v + 4 * k + 2));
      }
      for (int k = 0; k < 19; ++k) st2(next_z + 2 * k, ld2(z + 2 * k));
    } else {
      for (int k = 0; k < 20; ++k) {
        st2(next_v + 4 * k, slk_in[k].v01);
        st2(next_v + 4 * k + 2, slk_in[k].v23);
      }
      for (int k = 0; k < 19; ++k) st2(next_z + 2 * k, slk_in[k].z01);
    }
    status[0] = 0;
    info_iter[0] = iter + 1;
  } else {
    for (int k = 0; k < 20; ++k) {
      st2(next_v + 4 * k, slk_out[k].v01);
      st2(next_v + 4 * k + 2, slk_out[k].v23);
    }
    for (int k = 0; k < 19; ++k) st2(next_z + 2 * k, slk_out[k].z01);
    status[0] = 2;
    info_iter[0] = 500;
  }
  for (int k = 0; k < 20; ++k) {
    st2(next_vnew + 4 * k, slk_out[k].v01);
    st2(next_vnew + 4 * k + 2, slk_out[k].v23);
    st2(next_g + 4 * k, dual[k].g01);
    st2(next_g + 4 * k + 2, dual[k].g23);
  }
  for (int k = 0; k < 19; ++k) {
    st2(next_znew + 2 * k, slk_out[k].z01);
    st2(next_y + 2 * k, dual[k].y01);
  }
  return 1;
}

static inline void SCALY_KERNEL_safety_filter_nx4_N20_solve(
    const double* v, const double* z, const double* vnew, const double* znew,
    const double* g, const double* y, const double* x0, const double* xref,
    const double* uref, int32_t* status, double* next_v, double* next_z,
    double* next_vnew, double* next_znew, double* next_g, double* next_y,
    double* result_x, double* result_u, int32_t* info_iter) {
  SCALY_ALIGNAS(64) StageDual dual[20];
  SCALY_ALIGNAS(64) StageSlack slk[2][20];
  SCALY_ALIGNAS(64) StageQRef qref[19];
  SCALY_ALIGNAS(64) float64x2_t neg_d_buf[19];

  const float64x2_t c_a00  = vdupq_n_f64(0.99914626572063603);
  const float64x2_t c_a01  = vdupq_n_f64(-0.034149371174559642);
  const float64x2_t c_k0   = vdupq_n_f64(0.68298742349119279);
  const float64x2_t c_a10  = vdupq_n_f64(0.048307934051216764);
  const float64x2_t c_a11  = vdupq_n_f64(0.93231736204867044);
  const float64x2_t c_k1   = vdupq_n_f64(1.3536527590265905);
  const float64x2_t c_ndr  = vdupq_n_f64(-0.46658532520438938);
  const float64x2_t c_nd0  = vdupq_n_f64(-0.00058323165650548673);
  const float64x2_t c_nd1  = vdupq_n_f64(-0.023329266260219469);
  const float64x2_t c_b0   = vdupq_n_f64(0.0012500000000000002);
  const float64x2_t c_b1   = vdupq_n_f64(0.050000000000000003);
  const float64x2_t c_xlo  = vdupq_n_f64(-1.5);
  const float64x2_t c_xhi  = vdupq_n_f64(1.5);
  const float64x2_t c_ulo  = vdupq_n_f64(-2.0);
  const float64x2_t c_uhi  = vdupq_n_f64(2.0);
  const float64x2_t c_neg2 = vdupq_n_f64(-2.0);

  uint64x2_t xacc = vdupq_n_u64(0);
#pragma clang loop unroll(disable)
  for (int k = 0; k < 20; ++k) {
    xacc = vorrq_u64(xacc, vreinterpretq_u64_f64(vabsq_f64(ld2(xref + 4 * k))));
    xacc = vorrq_u64(xacc, vreinterpretq_u64_f64(vabsq_f64(ld2(xref + 4 * k + 2))));
  }
  const bool xref_zero = ((vgetq_lane_u64(xacc, 0) | vgetq_lane_u64(xacc, 1)) == 0);

#pragma clang loop unroll(disable)
  for (int k = 0; k < 19; ++k) {
    if (!xref_zero) {
      qref[k].q01 = vnegq_f64(ld2(xref + 4 * k));
      qref[k].q23 = vnegq_f64(ld2(xref + 4 * k + 2));
    }
    dual[k].g01 = ld2(g + 4 * k);
    dual[k].g23 = ld2(g + 4 * k + 2);
    dual[k].y01 = ld2(y + 2 * k);
    dual[k].s1_01 = vmulq_f64(ld2(uref + 2 * k), c_neg2);
    slk[0][k].v01 = ld2(vnew + 4 * k);
    slk[0][k].v23 = ld2(vnew + 4 * k + 2);
    slk[0][k].z01 = ld2(znew + 2 * k);
  }
  dual[19].g01 = ld2(g + 76);
  dual[19].g23 = ld2(g + 78);
  slk[0][19].v01 = ld2(vnew + 76);
  slk[0][19].v23 = ld2(vnew + 78);

  float64x2_t s2_01 = vdupq_n_f64(0.0);
  float64x2_t s2_23 = vdupq_n_f64(0.0);
  if (!xref_zero) {
    float64x2_t x7677 = ld2(xref + 76);
    float64x2_t x7879 = ld2(xref + 78);
    s2_01 = vnegq_f64(vfmaq_f64(vmulq_n_f64(x7677, 39.635297212620503), x7879, vdupq_n_f64(28.285379369963221)));
    s2_23 = vnegq_f64(vfmaq_f64(vmulq_n_f64(x7677, 28.285379369963225), x7879, vdupq_n_f64(55.853244845312693)));
  }

  const float64x2_t x0_01 = ld2(x0);
  const float64x2_t x0_23 = ld2(x0 + 2);

  float64x2_t p01 = xref_zero ? vsubq_f64(dual[19].g01, slk[0][19].v01) : vsubq_f64(vaddq_f64(s2_01, dual[19].g01), slk[0][19].v01);
  float64x2_t p23 = xref_zero ? vsubq_f64(dual[19].g23, slk[0][19].v23) : vsubq_f64(vaddq_f64(s2_23, dual[19].g23), slk[0][19].v23);

  int cur = 0;

  for (int iter = 0; iter < 500; ++iter) {
    const StageSlack* __restrict__ slk_in = slk[cur];
    StageSlack* __restrict__ slk_out = slk[cur ^ 1];

    if (__builtin_expect(xref_zero, 1)) {
#pragma clang loop unroll_count(2)
      for (int k = 18; k >= 1; --k) {
        float64x2_t q01 = vsubq_f64(dual[k].g01, slk_in[k].v01);
        float64x2_t q23 = vsubq_f64(dual[k].g23, slk_in[k].v23);
        float64x2_t r01 = vsubq_f64(vaddq_f64(dual[k].s1_01, dual[k].y01), slk_in[k].z01);
        float64x2_t e01 = vfmsq_f64(q01, c_k0, r01);
        float64x2_t e23 = vfmsq_f64(q23, c_k1, r01);
        float64x2_t p01_n = vfmaq_f64(vfmaq_f64(e01, c_a00, p01), c_a01, p23);
        float64x2_t p23_n = vfmaq_f64(vfmaq_f64(e23, c_a10, p01), c_a11, p23);
        neg_d_buf[k] = vfmaq_f64(vfmaq_f64(vmulq_f64(c_ndr, r01), c_nd0, p01), c_nd1, p23);
        p01 = p01_n;
        p23 = p23_n;
      }
    } else {
#pragma clang loop unroll(disable)
      for (int k = 18; k >= 1; --k) {
        float64x2_t q01 = vsubq_f64(vaddq_f64(qref[k].q01, dual[k].g01), slk_in[k].v01);
        float64x2_t q23 = vsubq_f64(vaddq_f64(qref[k].q23, dual[k].g23), slk_in[k].v23);
        float64x2_t r01 = vsubq_f64(vaddq_f64(dual[k].s1_01, dual[k].y01), slk_in[k].z01);
        float64x2_t e01 = vfmsq_f64(q01, c_k0, r01);
        float64x2_t e23 = vfmsq_f64(q23, c_k1, r01);
        float64x2_t p01_n = vfmaq_f64(vfmaq_f64(e01, c_a00, p01), c_a01, p23);
        float64x2_t p23_n = vfmaq_f64(vfmaq_f64(e23, c_a10, p01), c_a11, p23);
        neg_d_buf[k] = vfmaq_f64(vfmaq_f64(vmulq_f64(c_ndr, r01), c_nd0, p01), c_nd1, p23);
        p01 = p01_n;
        p23 = p23_n;
      }
    }
    /* Peeled k = 0 backward step: only neg_d0 is needed (p[-1] is dead). */
    float64x2_t r0_01 = vsubq_f64(vaddq_f64(dual[0].s1_01, dual[0].y01), slk_in[0].z01);
    float64x2_t neg_d0_reg = vfmaq_f64(vfmaq_f64(vmulq_f64(c_ndr, r0_01), c_nd0, p01), c_nd1, p23);

    /* Forward pass k = 0 + clip + dual + immediate 2-entry probe. */
    float64x2_t u0 = vfmsq_f64(vfmsq_f64(neg_d0_reg, c_k0, x0_01), c_k1, x0_23);
    float64x2_t x01 = vfmaq_f64(vfmaq_f64(x0_01, c_b1, x0_23), c_b0, u0);
    float64x2_t x23 = vfmaq_f64(x0_23, c_b1, u0);

    float64x2_t tx01_0 = vaddq_f64(x0_01, dual[0].g01);
    float64x2_t tx23_0 = vaddq_f64(x0_23, dual[0].g23);
    float64x2_t vn01_0 = clamp_x(tx01_0, c_xlo, c_xhi);
    float64x2_t vn23_0 = clamp_x(tx23_0, c_xlo, c_xhi);
    float64x2_t tu0 = vaddq_f64(u0, dual[0].y01);
    float64x2_t zn0 = clamp_u(tu0, c_ulo, c_uhi);
    slk_out[0].v01 = vn01_0;
    slk_out[0].v23 = vn23_0;
    slk_out[0].z01 = zn0;
    dual[0].g01 = vsubq_f64(tx01_0, vn01_0);
    dual[0].g23 = vsubq_f64(tx23_0, vn23_0);
    dual[0].y01 = vsubq_f64(tu0, zn0);

    float64x2_t vo01_0 = (iter == 0) ? ld2(v) : slk_in[0].v01;
    float64x2_t zo0_0 = (iter == 0) ? ld2(z) : slk_in[0].z01;

    float64x2_t pri_m = vmaxq_f64(vabdq_f64(x0_01, vn01_0), vabdq_f64(u0, zn0));
    float64x2_t dua_m = vmaxq_f64(vabdq_f64(vo01_0, vn01_0), vabdq_f64(zo0_0, zn0));
    uint64x2_t ok_v = vandq_u64(vcltq_f64(pri_m, vdupq_n_f64(0.01)), vcltq_f64(dua_m, vdupq_n_f64(1e-4)));
    bool probe_ok = (vgetq_lane_u64(ok_v, 0) & vgetq_lane_u64(ok_v, 1)) != 0;

    if (__builtin_expect(!probe_ok && iter < 499, 1)) {
#pragma clang loop unroll_count(2)
      for (int k = 1; k < 19; ++k) {
        float64x2_t uk = vfmsq_f64(vfmsq_f64(neg_d_buf[k], c_k0, x01), c_k1, x23);
        float64x2_t tx01 = vaddq_f64(x01, dual[k].g01);
        float64x2_t tx23 = vaddq_f64(x23, dual[k].g23);
        float64x2_t x01_mid = vfmaq_f64(x01, c_b1, x23);
        float64x2_t vn01 = clamp_x(tx01, c_xlo, c_xhi);
        float64x2_t vn23 = clamp_x(tx23, c_xlo, c_xhi);
        float64x2_t x23_n = vfmaq_f64(x23, c_b1, uk);
        float64x2_t x01_n = vfmaq_f64(x01_mid, c_b0, uk);
        float64x2_t tu = vaddq_f64(uk, dual[k].y01);
        float64x2_t zn = clamp_u(tu, c_ulo, c_uhi);
        slk_out[k].v01 = vn01;
        slk_out[k].v23 = vn23;
        slk_out[k].z01 = zn;
        dual[k].g01 = vsubq_f64(tx01, vn01);
        dual[k].g23 = vsubq_f64(tx23, vn23);
        dual[k].y01 = vsubq_f64(tu, zn);
        x01 = x01_n;
        x23 = x23_n;
      }
      float64x2_t tx01_19 = vaddq_f64(x01, dual[19].g01);
      float64x2_t tx23_19 = vaddq_f64(x23, dual[19].g23);
      float64x2_t vn01_19 = clamp_x(tx01_19, c_xlo, c_xhi);
      float64x2_t vn23_19 = clamp_x(tx23_19, c_xlo, c_xhi);
      float64x2_t g01_19 = vsubq_f64(tx01_19, vn01_19);
      float64x2_t g23_19 = vsubq_f64(tx23_19, vn23_19);
      slk_out[19].v01 = vn01_19;
      slk_out[19].v23 = vn23_19;
      dual[19].g01 = g01_19;
      dual[19].g23 = g23_19;
      p01 = xref_zero ? vsubq_f64(g01_19, vn01_19) : vsubq_f64(vaddq_f64(s2_01, g01_19), vn01_19);
      p23 = xref_zero ? vsubq_f64(g23_19, vn23_19) : vsubq_f64(vaddq_f64(s2_23, g23_19), vn23_19);
      cur ^= 1;
      continue;
    }

    if (relaxed_slow_finish(iter, x0_01, x0_23, x01, x23, u0, vn01_0, vn23_0, zn0, pri_m, dua_m,
                            v, z, neg_d_buf, dual, slk_in, slk_out, next_v, next_z, next_vnew,
                            next_znew, next_g, next_y, result_x, result_u, status, info_iter)) {
      return;
    }
    p01 = xref_zero ? vsubq_f64(dual[19].g01, slk_out[19].v01) : vsubq_f64(vaddq_f64(s2_01, dual[19].g01), slk_out[19].v01);
    p23 = xref_zero ? vsubq_f64(dual[19].g23, slk_out[19].v23) : vsubq_f64(vaddq_f64(s2_23, dual[19].g23), slk_out[19].v23);
    cur ^= 1;
  }
}
"""
  + TINY_ABI_TAIL
)


PIQP_HELPERS = """
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline __attribute__((always_inline)) double2 ns_ld2(const double* p) {
  return *(const double2*)p;
}
static inline __attribute__((always_inline)) void ns_st2(double* p, double2 v) {
  *(double2*)p = v;
}
static inline __attribute__((always_inline)) double2 ns_dup2(double x) {
  return (double2){x, x};
}

/* Exact step-length minimum over two length-60 arrays, clamped to 1.0 and scaled by 0.99.
 * Uses a guarded NEON bound check to skip ~90% of 20-cycle fdivs while remaining bit-identical
 * (including exact NaN fallback). */
static __attribute__((noinline)) double ns_step_alpha_pair(
    const double* __restrict__ s0, const double* __restrict__ ds0,
    const double* __restrict__ s1, const double* __restrict__ ds1) {
  double acc = 1.0;
  double neg_acc_hi = -1.000000001;
  const double* ss[2] = {s0, s1};
  const double* dss[2] = {ds0, ds1};
  for (int p = 0; p < 2; ++p) {
    const double* sp = ss[p];
    const double* dp = dss[p];
#if defined(__aarch64__)
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vneg_hi = vdupq_n_f64(neg_acc_hi);
#pragma clang loop unroll(disable)
    for (int r = 0; r < 60; r += 4) {
      float64x2_t dv0 = vld1q_f64(dp + r);
      float64x2_t dv1 = vld1q_f64(dp + r + 2);
      float64x2_t sv0 = vld1q_f64(sp + r);
      float64x2_t sv1 = vld1q_f64(sp + r + 2);
      uint64x2_t need0 = vbicq_u64(vcltq_f64(dv0, vzero), vcgtq_f64(sv0, vmulq_f64(dv0, vneg_hi)));
      uint64x2_t need1 = vbicq_u64(vcltq_f64(dv1, vzero), vcgtq_f64(sv1, vmulq_f64(dv1, vneg_hi)));
      uint64x2_t any = vorrq_u64(need0, need1);
      if (__builtin_expect((vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) != 0, 0)) {
        for (int lane = 0; lane < 4; ++lane) {
          double d = dp[r + lane];
          if (d < 0.0) {
            double cand = -(sp[r + lane] / d);
            if (__builtin_expect(cand != cand, 0)) goto exact_scalar;
            if (cand < acc) {
              acc = cand;
              neg_acc_hi = (acc > 0.0) ? (acc * (-1.000000001)) : 0.0;
              vneg_hi = vdupq_n_f64(neg_acc_hi);
            }
          }
        }
      }
    }
#else
    goto exact_scalar;
#endif
  }
  return acc * 0.98999999999999999;

exact_scalar: {
  double a0 = ((double)INFINITY);
#pragma clang loop unroll(disable)
  for (int r = 0; r < 60; ++r) {
    double d = ds0[r];
    double v = (d < 0.0) ? (-(s0[r] / d)) : ((double)INFINITY);
    a0 = (((a0 != a0) || (a0 < v)) ? a0 : v);
  }
  double a1 = ((double)INFINITY);
#pragma clang loop unroll(disable)
  for (int r = 0; r < 60; ++r) {
    double d = ds1[r];
    double v = (d < 0.0) ? (-(s1[r] / d)) : ((double)INFINITY);
    a1 = (((a1 != a1) || (a1 < v)) ? a1 : v);
  }
  double v323 = ((a1 < 1.0) ? a1 : 1.0);
  return (((a0 < v323) ? a0 : v323) * 0.98999999999999999);
}
}
"""

PIQP_EVAL_A_PATCH_OLD = """  for (long long i_3 = 0; i_3 < 8; ++i_3) {
    int64_t v_4 = (i_3 * 4);
    int64_t v_5 = (i_3 * 24);
    int64_t v_6 = (i_3 * 6);
    int64_t v_7 = (i_3 * 16);
    uint8_t v_8 = (i_3 < 7);
    int64_t v_9 = (i_3 < 6 ? i_3 : 6);
    int64_t v_10 = (v_9 * 6);
    for (long long i_4 = 0; i_4 < 4; ++i_4) {
      double acc = 0.0;
      for (long long r_2 = 0; r_2 < 6; ++r_2) {
        acc = (acc + (in_AT_D1[(((r_2 * 4) + v_5) + i_4)] * in_xn[((r_2 + v_6) + 6)]));
      }
      double acc_2 = 0.0;
      for (long long r_3 = 0; r_3 < 4; ++r_3) {
        acc_2 = (acc_2 + (in_AT_B1[(((r_3 * 4) + v_7) + i_4)] * ((v_8 ? in_xn[((r_3 + v_10) + 12)] : 0.0) + (v_8 ? 0.0 : in_xn[(r_3 + 54)]))));
      }
      out0[((v_4 + i_4) + 8)] = (acc + acc_2);
    }
  }"""

PIQP_EVAL_A_PATCH_NEW = """  for (long long i_3 = 0; i_3 < 8; ++i_3) {
    const double* __restrict__ ad = in_AT_D1 + i_3 * 24;
    const double* __restrict__ ab = in_AT_B1 + i_3 * 16;
    const double* __restrict__ x1 = in_xn + i_3 * 6 + 6;
    const double* __restrict__ x2 = (i_3 < 7) ? (in_xn + i_3 * 6 + 12) : (in_xn + 54);
    double2 a01 = {0.0, 0.0}, a23 = {0.0, 0.0};
    for (long long r_2 = 0; r_2 < 6; ++r_2) {
      double2 xv = ns_dup2(x1[r_2]);
      a01 = a01 + ns_ld2(ad + r_2 * 4) * xv;
      a23 = a23 + ns_ld2(ad + r_2 * 4 + 2) * xv;
    }
    double2 b01 = {0.0, 0.0}, b23 = {0.0, 0.0};
    for (long long r_3 = 0; r_3 < 4; ++r_3) {
      double2 xv = ns_dup2(x2[r_3]);
      b01 = b01 + ns_ld2(ab + r_3 * 4) * xv;
      b23 = b23 + ns_ld2(ab + r_3 * 4 + 2) * xv;
    }
    ns_st2(out0 + i_3 * 4 + 8, a01 + b01);
    ns_st2(out0 + i_3 * 4 + 10, a23 + b23);
  }"""

PIQP_KKT_SOLVE_NEW = """static inline void kkt_solve_23_raw(const double* in_m_delta, const double* in_m_z_reg_inv, const double* in_kkt_fac_D0, const double* in_kkt_fac_D1, const double* in_kkt_fac_B0, const double* in_P_D0, const double* in_P_D1, const double* in_P_D2, const double* in_AT_D0, const double* in_AT_D1, const double* in_AT_D2, const double* in_AT_B0, const double* in_AT_B1, const double* in_GT_D0, const double* in_GT_D1, const double* in_GT_D2, const double* in_rhs_x, const double* in_rhs_y, const double* in_rhs_z, double* out0, double* out1, double* out2, double* out3, double* SCALY_W_f64) {
  (void)in_P_D0;
  (void)in_P_D1;
  (void)in_P_D2;
  double* s0 = SCALY_W_f64;
  double s1[32];
  double s2[54];

  /* 1. out3 = in_m_z_reg_inv * in_rhs_z */
  for (long long i = 0; i < 60; i += 2) {
    ns_st2(out3 + i, ns_ld2(in_m_z_reg_inv + i) * ns_ld2(in_rhs_z + i));
  }
  const double v_6 = 1.0 / in_m_delta[0];
  const double2 v6_2 = ns_dup2(v_6);

  /* 2. s1[0..31] = AT_B1 * rhs_y (8 blocks of 4x4) */
  for (long long b = 0; b < 8; ++b) {
    const double* ab = in_AT_B1 + b * 16;
    const double* ry = in_rhs_y + b * 4 + 8;
    for (long long row = 0; row < 4; ++row) {
      const double* abr = ab + row * 4;
      double acc = 0.0;
      acc = acc + abr[0] * ry[0];
      acc = acc + abr[1] * ry[1];
      acc = acc + abr[2] * ry[2];
      acc = acc + abr[3] * ry[3];
      s1[b * 4 + row] = acc;
    }
  }

  /* 3. Split RHS assembly s0[0..63] into its 3 natural regions (eliminates ~70% dead dots, /6, %6). */
  for (long long i = 0; i < 6; ++i) {
    const double* gt = in_GT_D0 + i * 6;
    double acc_2 = 0.0;
    for (long long r = 0; r < 6; ++r) acc_2 = acc_2 + gt[r] * out3[r];
    const double* at = in_AT_D0 + i * 8;
    double acc_3 = 0.0;
    for (long long r = 0; r < 8; ++r) acc_3 = acc_3 + at[r] * in_rhs_y[r];
    s0[i] = (in_rhs_x[i] + acc_2) + (v_6 * acc_3);
  }
  for (long long blk = 0; blk < 8; ++blk) {
    const double* gt_blk = in_GT_D1 + blk * 36;
    const double* at_blk = in_AT_D1 + blk * 24;
    const double* o3 = out3 + blk * 6 + 6;
    const double* ry = in_rhs_y + blk * 4 + 8;
    const long long base = blk * 6 + 6;
    for (long long row = 0; row < 6; ++row) {
      const double* gt = gt_blk + row * 6;
      double acc_4 = 0.0;
      for (long long r = 0; r < 6; ++r) acc_4 = acc_4 + gt[r] * o3[r];
      const double* at = at_blk + row * 4;
      double acc_5 = 0.0;
      for (long long r = 0; r < 4; ++r) acc_5 = acc_5 + at[r] * ry[r];
      double extra = 0.0;
      if (row < 4) {
        if (blk == 0) {
          const double* ab0 = in_AT_B0 + row * 8;
          for (long long r = 0; r < 8; ++r) extra = extra + ab0[r] * in_rhs_y[r];
        } else {
          extra = s1[(blk - 1) * 4 + row];
        }
      }
      s0[base + row] = (in_rhs_x[base + row] + acc_4) + (v_6 * (acc_5 + extra));
    }
  }
  for (long long row = 0; row < 10; ++row) {
    const double* gt = in_GT_D2 + row * 6;
    double acc_7 = 0.0;
    for (long long r = 0; r < 6; ++r) acc_7 = acc_7 + gt[r] * out3[54 + r];
    const double* at = in_AT_D2 + row * 4;
    double acc_8 = 0.0;
    for (long long r = 0; r < 4; ++r) acc_8 = acc_8 + at[r] * in_rhs_y[40 + r];
    double extra = (row < 4) ? s1[28 + row] : 0.0;
    s0[54 + row] = (in_rhs_x[54 + row] + acc_7) + (v_6 * (acc_8 + extra));
  }

  /* 4. Forward block triangular solve with 4-scalar local carries (no ring buffer). */
  double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
#pragma clang loop unroll(disable)
  for (long long i_loop = 0; i_loop < 9; ++i_loop) {
    const double* B0 = in_kkt_fac_B0 + i_loop * 24;
    const double* D0 = in_kkt_fac_D0 + i_loop * 36;
    const double* rhs = s0 + i_loop * 6;
    double* dst = s2 + i_loop * 6;
    double v5  = ((rhs[0] - c0) / D0[0]);
    double v7  = (((rhs[1] - c1) - (D0[6] * v5)) / D0[7]);
    double v9  = ((((rhs[2] - c2) - (D0[12] * v5)) - (D0[13] * v7)) / D0[14]);
    double v11 = (((((rhs[3] - c3) - (D0[18] * v5)) - (D0[19] * v7)) - (D0[20] * v9)) / D0[21]);
    double v13 = ((((((rhs[4] - 0.0) - (D0[24] * v5)) - (D0[25] * v7)) - (D0[26] * v9)) - (D0[27] * v11)) / D0[28]);
    double v15 = (((((((rhs[5] - 0.0) - (D0[30] * v5)) - (D0[31] * v7)) - (D0[32] * v9)) - (D0[33] * v11)) - (D0[34] * v13)) / D0[35]);
    c0 = ((((((B0[0]  * v5) + (B0[1]  * v7)) + (B0[2]  * v9)) + (B0[3]  * v11)) + (B0[4]  * v13)) + (B0[5]  * v15));
    c1 = ((((((B0[6]  * v5) + (B0[7]  * v7)) + (B0[8]  * v9)) + (B0[9]  * v11)) + (B0[10] * v13)) + (B0[11] * v15));
    c2 = ((((((B0[12] * v5) + (B0[13] * v7)) + (B0[14] * v9)) + (B0[15] * v11)) + (B0[16] * v13)) + (B0[17] * v15));
    c3 = ((((((B0[18] * v5) + (B0[19] * v7)) + (B0[20] * v9)) + (B0[21] * v11)) + (B0[22] * v13)) + (B0[23] * v15));
    dst[0] = v5; dst[1] = v7; dst[2] = v9; dst[3] = v11; dst[4] = v13; dst[5] = v15;
  }

  /* 5. Terminal 10x10 Cholesky solve (computed ONCE, stored directly into out0[54..63]). */
  double v51 = in_kkt_fac_D1[0];
  double v52 = ((s0[54] - c0) / v51);
  double v53 = in_kkt_fac_D1[10], v54 = in_kkt_fac_D1[11];
  double v55 = (((s0[55] - c1) - (v53 * v52)) / v54);
  double v57 = in_kkt_fac_D1[20], v56 = in_kkt_fac_D1[21], v58 = in_kkt_fac_D1[22];
  double v59 = ((((s0[56] - c2) - (v57 * v52)) - (v56 * v55)) / v58);
  double v61 = in_kkt_fac_D1[30], v62 = in_kkt_fac_D1[31], v60 = in_kkt_fac_D1[32], v63 = in_kkt_fac_D1[33];
  double v64 = (((((s0[57] - c3) - (v61 * v52)) - (v62 * v55)) - (v60 * v59)) / v63);
  double v66 = in_kkt_fac_D1[40], v67 = in_kkt_fac_D1[41], v68 = in_kkt_fac_D1[42], v65 = in_kkt_fac_D1[43], v69 = in_kkt_fac_D1[44];
  double v70 = ((((((s0[58] - 0.0) - (v66 * v52)) - (v67 * v55)) - (v68 * v59)) - (v65 * v64)) / v69);
  double v72 = in_kkt_fac_D1[50], v73 = in_kkt_fac_D1[51], v74 = in_kkt_fac_D1[52], v75 = in_kkt_fac_D1[53], v71 = in_kkt_fac_D1[54], v76 = in_kkt_fac_D1[55];
  double v77 = (((((((s0[59] - 0.0) - (v72 * v52)) - (v73 * v55)) - (v74 * v59)) - (v75 * v64)) - (v71 * v70)) / v76);
  double v79 = in_kkt_fac_D1[60], v80 = in_kkt_fac_D1[61], v81 = in_kkt_fac_D1[62], v82 = in_kkt_fac_D1[63], v83 = in_kkt_fac_D1[64], v78 = in_kkt_fac_D1[65], v84 = in_kkt_fac_D1[66];
  double v85 = ((((((((s0[60] - 0.0) - (v79 * v52)) - (v80 * v55)) - (v81 * v59)) - (v82 * v64)) - (v83 * v70)) - (v78 * v77)) / v84);
  double v87 = in_kkt_fac_D1[70], v88 = in_kkt_fac_D1[71], v89 = in_kkt_fac_D1[72], v90 = in_kkt_fac_D1[73], v91 = in_kkt_fac_D1[74], v92 = in_kkt_fac_D1[75], v86 = in_kkt_fac_D1[76], v93 = in_kkt_fac_D1[77];
  double v94 = (((((((((s0[61] - 0.0) - (v87 * v52)) - (v88 * v55)) - (v89 * v59)) - (v90 * v64)) - (v91 * v70)) - (v92 * v77)) - (v86 * v85)) / v93);
  double v96 = in_kkt_fac_D1[80], v97 = in_kkt_fac_D1[81], v98 = in_kkt_fac_D1[82], v99 = in_kkt_fac_D1[83], v100 = in_kkt_fac_D1[84], v101 = in_kkt_fac_D1[85], v102 = in_kkt_fac_D1[86], v95 = in_kkt_fac_D1[87], v103 = in_kkt_fac_D1[88];
  double v104 = ((((((((((s0[62] - 0.0) - (v96 * v52)) - (v97 * v55)) - (v98 * v59)) - (v99 * v64)) - (v100 * v70)) - (v101 * v77)) - (v102 * v85)) - (v95 * v94)) / v103);
  double v106 = in_kkt_fac_D1[90], v107 = in_kkt_fac_D1[91], v108 = in_kkt_fac_D1[92], v109 = in_kkt_fac_D1[93], v110 = in_kkt_fac_D1[94], v111 = in_kkt_fac_D1[95], v112 = in_kkt_fac_D1[96], v113 = in_kkt_fac_D1[97], v105 = in_kkt_fac_D1[98], v114 = in_kkt_fac_D1[99];
  double v115 = ((((((((((((s0[63] - 0.0) - (v106 * v52)) - (v107 * v55)) - (v108 * v59)) - (v109 * v64)) - (v110 * v70)) - (v111 * v77)) - (v112 * v85)) - (v113 * v94)) - (v105 * v104)) / v114) / v114);
  double v116 = ((v104 - (v105 * v115)) / v103);
  double v117 = (((v94 - (v95 * v116)) - (v113 * v115)) / v93);
  double v118 = ((((v85 - (v86 * v117)) - (v102 * v116)) - (v112 * v115)) / v84);
  double v119 = (((((v77 - (v78 * v118)) - (v92 * v117)) - (v101 * v116)) - (v111 * v115)) / v76);
  double v120 = ((((((v70 - (v71 * v119)) - (v83 * v118)) - (v91 * v117)) - (v100 * v116)) - (v110 * v115)) / v69);
  double v121 = (((((((v64 - (v65 * v120)) - (v75 * v119)) - (v82 * v118)) - (v90 * v117)) - (v99 * v116)) - (v109 * v115)) / v63);
  double v122 = ((((((((v59 - (v60 * v121)) - (v68 * v120)) - (v74 * v119)) - (v81 * v118)) - (v89 * v117)) - (v98 * v116)) - (v108 * v115)) / v58);
  double v123 = (((((((((v55 - (v56 * v122)) - (v62 * v121)) - (v67 * v120)) - (v73 * v119)) - (v80 * v118)) - (v88 * v117)) - (v97 * v116)) - (v107 * v115)) / v54);
  double x54  = ((((((((((v52 - (v53 * v123)) - (v57 * v122)) - (v61 * v121)) - (v66 * v120)) - (v72 * v119)) - (v79 * v118)) - (v87 * v117)) - (v96 * v116)) - (v106 * v115)) / v51);
  out0[54] = x54; out0[55] = v123; out0[56] = v122; out0[57] = v121; out0[58] = v120;
  out0[59] = v119; out0[60] = v118; out0[61] = v117; out0[62] = v116; out0[63] = v115;

  /* 6. Backward block triangular solve with 4-scalar local carries, writing directly to out0[0..53]. */
  double v20 = x54, v22 = v123, v23 = v122, v24 = v121;
#pragma clang loop unroll(disable)
  for (long long v17 = 8; v17 >= 0; --v17) {
    const double* B0 = in_kkt_fac_B0 + v17 * 24;
    const double* D0 = in_kkt_fac_D0 + v17 * 36;
    const double* yv = s2 + v17 * 6;
    double* dst = out0 + v17 * 6;
    double v31 = ((yv[5] - ((((v20 * B0[5]) + (v22 * B0[11])) + (v23 * B0[17])) + (v24 * B0[23]))) / D0[35]);
    double v32 = (((yv[4] - ((((v20 * B0[4]) + (v22 * B0[10])) + (v23 * B0[16])) + (v24 * B0[22]))) - (D0[34] * v31)) / D0[28]);
    double v33 = ((((yv[3] - ((((v20 * B0[3]) + (v22 * B0[9]))  + (v23 * B0[15])) + (v24 * B0[21]))) - (D0[27] * v32)) - (D0[33] * v31)) / D0[21]);
    double v34 = (((((yv[2] - ((((v20 * B0[2]) + (v22 * B0[8]))  + (v23 * B0[14])) + (v24 * B0[20]))) - (D0[20] * v33)) - (D0[26] * v32)) - (D0[32] * v31)) / D0[14]);
    double v35 = ((((((yv[1] - ((((v20 * B0[1]) + (v22 * B0[7]))  + (v23 * B0[13])) + (v24 * B0[19]))) - (D0[13] * v34)) - (D0[19] * v33)) - (D0[25] * v32)) - (D0[31] * v31)) / D0[7]);
    double v36 = (((((((yv[0] - ((((v20 * B0[0]) + (v22 * B0[6]))  + (v23 * B0[12])) + (v24 * B0[18]))) - (D0[6]  * v35)) - (D0[12] * v34)) - (D0[18] * v33)) - (D0[24] * v32)) - (D0[30] * v31)) / D0[0]);
    dst[0] = v36; dst[1] = v35; dst[2] = v34; dst[3] = v33; dst[4] = v32; dst[5] = v31;
    v20 = v36; v22 = v35; v23 = v34; v24 = v33;
  }

  /* 7. Direction recovery for out1[0..43] and out2[0..59] with register-resident NEON accumulators. */
  {
    double2 a01 = {0.0, 0.0}, a23 = {0.0, 0.0};
    for (long long r = 0; r < 10; ++r) {
      double2 xv = ns_dup2(out0[54 + r]);
      a01 = a01 + ns_ld2(in_AT_D2 + r * 4) * xv;
      a23 = a23 + ns_ld2(in_AT_D2 + r * 4 + 2) * xv;
    }
    ns_st2(out1 + 40, (v6_2 * a01) - (v6_2 * ns_ld2(in_rhs_y + 40)));
    ns_st2(out1 + 42, (v6_2 * a23) - (v6_2 * ns_ld2(in_rhs_y + 42)));
  }
  for (long long b = 0; b < 8; ++b) {
    const double* ad = in_AT_D1 + b * 24;
    const double* ab = in_AT_B1 + b * 16;
    const double* x1 = out0 + b * 6 + 6;
    const double* x2 = (b < 7) ? (out0 + b * 6 + 12) : (out0 + 54);
    double2 a01 = {0.0, 0.0}, a23 = {0.0, 0.0};
    for (long long r = 0; r < 6; ++r) {
      double2 xv = ns_dup2(x1[r]);
      a01 = a01 + ns_ld2(ad + r * 4) * xv;
      a23 = a23 + ns_ld2(ad + r * 4 + 2) * xv;
    }
    double2 b01 = {0.0, 0.0}, b23 = {0.0, 0.0};
    for (long long r = 0; r < 4; ++r) {
      double2 xv = ns_dup2(x2[r]);
      b01 = b01 + ns_ld2(ab + r * 4) * xv;
      b23 = b23 + ns_ld2(ab + r * 4 + 2) * xv;
    }
    ns_st2(out1 + b * 4 + 8,  (v6_2 * (a01 + b01)) - (v6_2 * ns_ld2(in_rhs_y + b * 4 + 8)));
    ns_st2(out1 + b * 4 + 10, (v6_2 * (a23 + b23)) - (v6_2 * ns_ld2(in_rhs_y + b * 4 + 10)));
  }
  {
    double2 a0 = {0.0, 0.0}, a1 = {0.0, 0.0}, a2 = {0.0, 0.0}, a3 = {0.0, 0.0};
    for (long long r = 0; r < 6; ++r) {
      double2 xv = ns_dup2(out0[r]);
      a0 = a0 + ns_ld2(in_AT_D0 + r * 8 + 0) * xv;
      a1 = a1 + ns_ld2(in_AT_D0 + r * 8 + 2) * xv;
      a2 = a2 + ns_ld2(in_AT_D0 + r * 8 + 4) * xv;
      a3 = a3 + ns_ld2(in_AT_D0 + r * 8 + 6) * xv;
    }
    double2 b0 = {0.0, 0.0}, b1 = {0.0, 0.0}, b2 = {0.0, 0.0}, b3 = {0.0, 0.0};
    for (long long r = 0; r < 4; ++r) {
      double2 xv = ns_dup2(out0[6 + r]);
      b0 = b0 + ns_ld2(in_AT_B0 + r * 8 + 0) * xv;
      b1 = b1 + ns_ld2(in_AT_B0 + r * 8 + 2) * xv;
      b2 = b2 + ns_ld2(in_AT_B0 + r * 8 + 4) * xv;
      b3 = b3 + ns_ld2(in_AT_B0 + r * 8 + 6) * xv;
    }
    ns_st2(out1 + 0, (v6_2 * (a0 + b0)) - (v6_2 * ns_ld2(in_rhs_y + 0)));
    ns_st2(out1 + 2, (v6_2 * (a1 + b1)) - (v6_2 * ns_ld2(in_rhs_y + 2)));
    ns_st2(out1 + 4, (v6_2 * (a2 + b2)) - (v6_2 * ns_ld2(in_rhs_y + 4)));
    ns_st2(out1 + 6, (v6_2 * (a3 + b3)) - (v6_2 * ns_ld2(in_rhs_y + 6)));
  }
  {
    double2 a0 = {0.0, 0.0}, a1 = {0.0, 0.0}, a2 = {0.0, 0.0};
    for (long long r = 0; r < 10; ++r) {
      double2 xv = ns_dup2(out0[54 + r]);
      a0 = a0 + ns_ld2(in_GT_D2 + r * 6 + 0) * xv;
      a1 = a1 + ns_ld2(in_GT_D2 + r * 6 + 2) * xv;
      a2 = a2 + ns_ld2(in_GT_D2 + r * 6 + 4) * xv;
    }
    ns_st2(out2 + 54, (a0 - ns_ld2(in_rhs_z + 54)) * ns_ld2(in_m_z_reg_inv + 54));
    ns_st2(out2 + 56, (a1 - ns_ld2(in_rhs_z + 56)) * ns_ld2(in_m_z_reg_inv + 56));
    ns_st2(out2 + 58, (a2 - ns_ld2(in_rhs_z + 58)) * ns_ld2(in_m_z_reg_inv + 58));
  }
  for (long long b = 0; b < 8; ++b) {
    const double* gd = in_GT_D1 + b * 36;
    const double* xv0 = out0 + b * 6 + 6;
    double2 a0 = {0.0, 0.0}, a1 = {0.0, 0.0}, a2 = {0.0, 0.0};
    for (long long r = 0; r < 6; ++r) {
      double2 xv = ns_dup2(xv0[r]);
      a0 = a0 + ns_ld2(gd + r * 6 + 0) * xv;
      a1 = a1 + ns_ld2(gd + r * 6 + 2) * xv;
      a2 = a2 + ns_ld2(gd + r * 6 + 4) * xv;
    }
    long long off = b * 6 + 6;
    ns_st2(out2 + off + 0, (a0 - ns_ld2(in_rhs_z + off + 0)) * ns_ld2(in_m_z_reg_inv + off + 0));
    ns_st2(out2 + off + 2, (a1 - ns_ld2(in_rhs_z + off + 2)) * ns_ld2(in_m_z_reg_inv + off + 2));
    ns_st2(out2 + off + 4, (a2 - ns_ld2(in_rhs_z + off + 4)) * ns_ld2(in_m_z_reg_inv + off + 4));
  }
  {
    double2 a0 = {0.0, 0.0}, a1 = {0.0, 0.0}, a2 = {0.0, 0.0};
    for (long long r = 0; r < 6; ++r) {
      double2 xv = ns_dup2(out0[r]);
      a0 = a0 + ns_ld2(in_GT_D0 + r * 6 + 0) * xv;
      a1 = a1 + ns_ld2(in_GT_D0 + r * 6 + 2) * xv;
      a2 = a2 + ns_ld2(in_GT_D0 + r * 6 + 4) * xv;
    }
    ns_st2(out2 + 0, (a0 - ns_ld2(in_rhs_z + 0)) * ns_ld2(in_m_z_reg_inv + 0));
    ns_st2(out2 + 2, (a1 - ns_ld2(in_rhs_z + 2)) * ns_ld2(in_m_z_reg_inv + 2));
    ns_st2(out2 + 4, (a2 - ns_ld2(in_rhs_z + 4)) * ns_ld2(in_m_z_reg_inv + 4));
  }
}"""

PIQP_FACTOR_KKT_HEAD_NEW = """static inline void factor_kkt_21_raw(const double* in_P_D0, const double* in_P_D1, const double* in_P_D2, const double* in_AT_D0, const double* in_AT_D1, const double* in_AT_D2, const double* in_AT_B0, const double* in_AT_B1, const double* in_GT_D0, const double* in_GT_D1, const double* in_GT_D2, const double* in_AtA_D0, const double* in_AtA_D1, const double* in_AtA_D2, const double* in_AtA_B0, const double* in_AtA_B1, const double* in_delta, const double* in_x_reg, const double* in_z_reg, uint8_t* out0, double* out1, double* out2, double* out3, double* out4, double* out5, double* SCALY_W_f64) {
  (void)in_AT_D0;
  (void)in_AT_D1;
  (void)in_AT_D2;
  (void)in_AT_B0;
  (void)in_AT_B1;
  double* s1 = (SCALY_W_f64 + 616);
  double* s2 = (SCALY_W_f64 + 328);
  double* s3 = SCALY_W_f64;

  const double v_3 = 1.0 / in_delta[0];
  const double2 one2 = ns_dup2(1.0);
  /* 1. Fused reciprocal + sqrt for z_reg[0..59]. */
  for (long long i = 0; i < 60; i += 2) {
    double2 inv = one2 / ns_ld2(in_z_reg + i);
    ns_st2(out2 + i, inv);
    ns_st2(s1 + i, (double2){sqrt(inv[0]), sqrt(inv[1])});
  }

  /* 2. Lower-triangle block assembly for block 0 (D0) directly into s3[0..35], folding +in_x_reg. */
  {
    double2 sc0 = ns_ld2(s1 + 0), sc1 = ns_ld2(s1 + 2), sc2 = ns_ld2(s1 + 4);
    for (long long i = 0; i < 6; ++i) {
      ns_st2(s2 + i * 6 + 0, ns_ld2(in_GT_D0 + i * 6 + 0) * sc0);
      ns_st2(s2 + i * 6 + 2, ns_ld2(in_GT_D0 + i * 6 + 2) * sc1);
      ns_st2(s2 + i * 6 + 4, ns_ld2(in_GT_D0 + i * 6 + 4) * sc2);
    }
    for (long long i = 0; i < 6; ++i) {
      const double* ri = s2 + i * 6;
      for (long long j = 0; j <= i; ++j) {
        const double* rj = s2 + j * 6;
        double acc = 0.0;
        for (long long r = 0; r < 6; ++r) acc = acc + ri[r] * rj[r];
        long long idx = i * 6 + j;
        double val = (in_P_D0[idx] + (v_3 * in_AtA_D0[idx])) + acc;
        if (i == j) val = val + in_x_reg[i];
        s3[idx] = val;
      }
    }
  }

  /* 3. Lower-triangle block assembly for blocks 1..8 (D1) directly into s3[36..323], folding +in_x_reg. */
  for (long long blk = 0; blk < 8; ++blk) {
    const double* gtb = in_GT_D1 + blk * 36;
    const double* pb  = in_P_D1  + blk * 36;
    const double* ab  = in_AtA_D1 + blk * 36;
    double* dst = s3 + (blk + 1) * 36;
    double2 sc0 = ns_ld2(s1 + blk * 6 + 6);
    double2 sc1 = ns_ld2(s1 + blk * 6 + 8);
    double2 sc2 = ns_ld2(s1 + blk * 6 + 10);
    for (long long i = 0; i < 6; ++i) {
      ns_st2(s2 + i * 6 + 0, ns_ld2(gtb + i * 6 + 0) * sc0);
      ns_st2(s2 + i * 6 + 2, ns_ld2(gtb + i * 6 + 2) * sc1);
      ns_st2(s2 + i * 6 + 4, ns_ld2(gtb + i * 6 + 4) * sc2);
    }
    for (long long i = 0; i < 6; ++i) {
      const double* ri = s2 + i * 6;
      for (long long j = 0; j <= i; ++j) {
        const double* rj = s2 + j * 6;
        double acc = 0.0;
        for (long long r = 0; r < 6; ++r) acc = acc + ri[r] * rj[r];
        long long idx = i * 6 + j;
        double val = (pb[idx] + (v_3 * ab[idx])) + acc;
        if (i == j) val = val + in_x_reg[(blk + 1) * 6 + i];
        dst[idx] = val;
      }
    }
  }

  /* 4. Block Cholesky (single pass: eliminates duplicate 6x6 Cholesky, symmetric 10-entry Schur carry,
   * 2-wide NEON L_B solve). */
  uint8_t ok = 1;
  double sch00 = 0.0, sch10 = 0.0, sch11 = 0.0;
  double sch20 = 0.0, sch21 = 0.0, sch22 = 0.0;
  double sch30 = 0.0, sch31 = 0.0, sch32 = 0.0, sch33 = 0.0;
  const double2 v3_2 = ns_dup2(v_3);
#pragma clang loop unroll(disable)
  for (long long i_loop = 0; i_loop < 9; ++i_loop) {
    const double* src = s3 + i_loop * 36;
    double a00 = src[0]  - sch00;
    double a10 = src[6]  - sch10, a11 = src[7]  - sch11;
    double a20 = src[12] - sch20, a21 = src[13] - sch21, a22 = src[14] - sch22;
    double a30 = src[18] - sch30, a31 = src[19] - sch31, a32 = src[20] - sch32, a33 = src[21] - sch33;
    double a40 = src[24] - 0.0, a41 = src[25] - 0.0, a42 = src[26] - 0.0, a43 = src[27] - 0.0, a44 = src[28] - 0.0;
    double a50 = src[30] - 0.0, a51 = src[31] - 0.0, a52 = src[32] - 0.0, a53 = src[33] - 0.0, a54 = src[34] - 0.0, a55 = src[35] - 0.0;

    /* Single 6x6 Cholesky factorization (exact accumulation order matching lines 5378-5456). */
    double l00 = sqrt(a00);
    double l10 = a10 / l00;
    double d11 = a11 - (0.0 + (l10 * l10));
    double l11 = sqrt(d11);
    double l20 = a20 / l00;
    double l21 = (a21 - (0.0 + (l20 * l10))) / l11;
    double d22 = a22 - ((0.0 + (l20 * l20)) + (l21 * l21));
    double l22 = sqrt(d22);
    double l30 = a30 / l00;
    double l31 = (a31 - (0.0 + (l30 * l10))) / l11;
    double l32 = (a32 - ((0.0 + (l30 * l20)) + (l31 * l21))) / l22;
    double d33 = a33 - (((0.0 + (l30 * l30)) + (l31 * l31)) + (l32 * l32));
    double l33 = sqrt(d33);
    double l40 = a40 / l00;
    double l41 = (a41 - (0.0 + (l40 * l10))) / l11;
    double l42 = (a42 - ((0.0 + (l40 * l20)) + (l41 * l21))) / l22;
    double l43 = (a43 - (((0.0 + (l40 * l30)) + (l41 * l31)) + (l42 * l32))) / l33;
    double d44 = a44 - ((((0.0 + (l40 * l40)) + (l41 * l41)) + (l42 * l42)) + (l43 * l43));
    double l44 = sqrt(d44);
    double l50 = a50 / l00;
    double l51 = (a51 - (0.0 + (l50 * l10))) / l11;
    double l52 = (a52 - ((0.0 + (l50 * l20)) + (l51 * l21))) / l22;
    double l53 = (a53 - (((0.0 + (l50 * l30)) + (l51 * l31)) + (l52 * l32))) / l33;
    double l54 = (a54 - ((((0.0 + (l50 * l40)) + (l51 * l41)) + (l52 * l42)) + (l53 * l43))) / l44;
    double d55 = a55 - (((((0.0 + (l50 * l50)) + (l51 * l51)) + (l52 * l52)) + (l53 * l53)) + (l54 * l54));
    double l55 = sqrt(d55);

    int32_t pd = ((2.2204460492503131e-16 * fabs(a00)) < a00)
              && ((2.2204460492503131e-16 * fabs(a11)) < d11)
              && ((2.2204460492503131e-16 * fabs(a22)) < d22)
              && ((2.2204460492503131e-16 * fabs(a33)) < d33)
              && ((2.2204460492503131e-16 * fabs(a44)) < d44)
              && ((2.2204460492503131e-16 * fabs(a55)) < d55);
    ok = (ok && pd);

    /* 2-wide NEON L_B solve for columns (0, 1) and (2, 3) directly from in_AtA_B0/B1. */
    const double* bb = (i_loop == 0) ? in_AtA_B0 : (in_AtA_B1 + (i_loop - 1) * 24);
    double2 b0 = v3_2 * (double2){bb[0],  bb[6]};
    double2 b1 = v3_2 * (double2){bb[1],  bb[7]};
    double2 b2 = v3_2 * (double2){bb[2],  bb[8]};
    double2 b3 = v3_2 * (double2){bb[3],  bb[9]};
    double2 b4 = v3_2 * (double2){bb[4],  bb[10]};
    double2 b5 = v3_2 * (double2){bb[5],  bb[11]};
    double2 c0_01 = b0 / ns_dup2(l00);
    double2 c1_01 = (b1 - (ns_dup2(l10) * c0_01)) / ns_dup2(l11);
    double2 c2_01 = ((b2 - (ns_dup2(l20) * c0_01)) - (ns_dup2(l21) * c1_01)) / ns_dup2(l22);
    double2 c3_01 = (((b3 - (ns_dup2(l30) * c0_01)) - (ns_dup2(l31) * c1_01)) - (ns_dup2(l32) * c2_01)) / ns_dup2(l33);
    double2 c4_01 = ((((b4 - (ns_dup2(l40) * c0_01)) - (ns_dup2(l41) * c1_01)) - (ns_dup2(l42) * c2_01)) - (ns_dup2(l43) * c3_01)) / ns_dup2(l44);
    double2 c5_01 = (((((b5 - (ns_dup2(l50) * c0_01)) - (ns_dup2(l51) * c1_01)) - (ns_dup2(l52) * c2_01)) - (ns_dup2(l53) * c3_01)) - (ns_dup2(l54) * c4_01)) / ns_dup2(l55);

    double2 d0 = v3_2 * (double2){bb[12], bb[18]};
    double2 d1 = v3_2 * (double2){bb[13], bb[19]};
    double2 d2 = v3_2 * (double2){bb[14], bb[20]};
    double2 d3 = v3_2 * (double2){bb[15], bb[21]};
    double2 d4 = v3_2 * (double2){bb[16], bb[22]};
    double2 d5 = v3_2 * (double2){bb[17], bb[23]};
    double2 c0_23 = d0 / ns_dup2(l00);
    double2 c1_23 = (d1 - (ns_dup2(l10) * c0_23)) / ns_dup2(l11);
    double2 c2_23 = ((d2 - (ns_dup2(l20) * c0_23)) - (ns_dup2(l21) * c1_23)) / ns_dup2(l22);
    double2 c3_23 = (((d3 - (ns_dup2(l30) * c0_23)) - (ns_dup2(l31) * c1_23)) - (ns_dup2(l32) * c2_23)) / ns_dup2(l33);
    double2 c4_23 = ((((d4 - (ns_dup2(l40) * c0_23)) - (ns_dup2(l41) * c1_23)) - (ns_dup2(l42) * c2_23)) - (ns_dup2(l43) * c3_23)) / ns_dup2(l44);
    double2 c5_23 = (((((d5 - (ns_dup2(l50) * c0_23)) - (ns_dup2(l51) * c1_23)) - (ns_dup2(l52) * c2_23)) - (ns_dup2(l53) * c3_23)) - (ns_dup2(l54) * c4_23)) / ns_dup2(l55);

    double v41 = c0_01[0], v45 = c1_01[0], v50 = c2_01[0], v56 = c3_01[0], v63 = c4_01[0], v71 = c5_01[0];
    double v73 = c0_01[1], v75 = c1_01[1], v77 = c2_01[1], v79 = c3_01[1], v81 = c4_01[1], v83 = c5_01[1];
    double v85 = c0_23[0], v87 = c1_23[0], v89 = c2_23[0], v91 = c3_23[0], v93 = c4_23[0], v95 = c5_23[0];
    double v97 = c0_23[1], v99 = c1_23[1], v101 = c2_23[1], v103 = c3_23[1], v105 = c4_23[1], v107 = c5_23[1];

    /* Symmetric 4x4 Schur complement: compute only 10 lower-triangle entries (exact dot order). */
    sch00 = (((((v41 * v41) + (v45 * v45)) + (v50 * v50)) + (v56 * v56)) + (v63 * v63)) + (v71 * v71);
    sch10 = (((((v73 * v41) + (v75 * v45)) + (v77 * v50)) + (v79 * v56)) + (v81 * v63)) + (v83 * v71);
    sch11 = (((((v73 * v73) + (v75 * v75)) + (v77 * v77)) + (v79 * v79)) + (v81 * v81)) + (v83 * v83);
    sch20 = (((((v85 * v41) + (v87 * v45)) + (v89 * v50)) + (v91 * v56)) + (v93 * v63)) + (v95 * v71);
    sch21 = (((((v85 * v73) + (v87 * v75)) + (v89 * v77)) + (v91 * v79)) + (v93 * v81)) + (v95 * v83);
    sch22 = (((((v85 * v85) + (v87 * v87)) + (v89 * v89)) + (v91 * v91)) + (v93 * v93)) + (v95 * v95);
    sch30 = (((((v97 * v41) + (v99 * v45)) + (v101 * v50)) + (v103 * v56)) + (v105 * v63)) + (v107 * v71);
    sch31 = (((((v97 * v73) + (v99 * v75)) + (v101 * v77)) + (v103 * v79)) + (v105 * v81)) + (v107 * v83);
    sch32 = (((((v97 * v85) + (v99 * v87)) + (v101 * v89)) + (v103 * v91)) + (v105 * v93)) + (v107 * v95);
    sch33 = (((((v97 * v97) + (v99 * v99)) + (v101 * v101)) + (v103 * v103)) + (v105 * v105)) + (v107 * v107);

    double* o3 = out3 + i_loop * 36;
    o3[0]  = l00; o3[1]  = 0.0; o3[2]  = 0.0; o3[3]  = 0.0; o3[4]  = 0.0; o3[5]  = 0.0;
    o3[6]  = l10; o3[7]  = l11; o3[8]  = 0.0; o3[9]  = 0.0; o3[10] = 0.0; o3[11] = 0.0;
    o3[12] = l20; o3[13] = l21; o3[14] = l22; o3[15] = 0.0; o3[16] = 0.0; o3[17] = 0.0;
    o3[18] = l30; o3[19] = l31; o3[20] = l32; o3[21] = l33; o3[22] = 0.0; o3[23] = 0.0;
    o3[24] = l40; o3[25] = l41; o3[26] = l42; o3[27] = l43; o3[28] = l44; o3[29] = 0.0;
    o3[30] = l50; o3[31] = l51; o3[32] = l52; o3[33] = l53; o3[34] = l54; o3[35] = l55;

    double* o5 = out5 + i_loop * 24;
    o5[0]  = v41; o5[1]  = v45; o5[2]  = v50; o5[3]  = v56; o5[4]  = v63; o5[5]  = v71;
    o5[6]  = v73; o5[7]  = v75; o5[8]  = v77; o5[9]  = v79; o5[10] = v81; o5[11] = v83;
    o5[12] = v85; o5[13] = v87; o5[14] = v89; o5[15] = v91; o5[16] = v93; o5[17] = v95;
    o5[18] = v97; o5[19] = v99; o5[20] = v101; o5[21] = v103; o5[22] = v105; o5[23] = v107;
  }
  out0[0] = ok;

  /* 5. Terminal 10x10 lower-triangle block assembly, folding +in_x_reg and subtracting Schur. */
  {
    double2 sc0 = ns_ld2(s1 + 54), sc1 = ns_ld2(s1 + 56), sc2 = ns_ld2(s1 + 58);
    for (long long i = 0; i < 10; ++i) {
      ns_st2(s2 + i * 6 + 0, ns_ld2(in_GT_D2 + i * 6 + 0) * sc0);
      ns_st2(s2 + i * 6 + 2, ns_ld2(in_GT_D2 + i * 6 + 2) * sc1);
      ns_st2(s2 + i * 6 + 4, ns_ld2(in_GT_D2 + i * 6 + 4) * sc2);
    }
    const double sch_mat[4][4] = {
      {sch00, 0.0,   0.0,   0.0},
      {sch10, sch11, 0.0,   0.0},
      {sch20, sch21, sch22, 0.0},
      {sch30, sch31, sch32, sch33},
    };
    for (long long i = 0; i < 10; ++i) {
      const double* ri = s2 + i * 6;
      for (long long j = 0; j <= i; ++j) {
        const double* rj = s2 + j * 6;
        double acc = 0.0;
        for (long long r = 0; r < 6; ++r) acc = acc + ri[r] * rj[r];
        long long idx = i * 10 + j;
        double val = (in_P_D2[idx] + (v_3 * in_AtA_D2[idx])) + acc;
        if (i == j) val = val + in_x_reg[54 + i];
        double sub = (i < 4) ? sch_mat[i][j] : 0.0;
        s1[idx] = val - sub;
      }
    }
  }
"""


def locate(text: str, anchor: str) -> int:
  if text.count(anchor) != 1:
    raise ValueError(f"expected a unique anchor: {anchor!r}")
  return text.index(anchor)


def replace_exact(text: str, old: str, new: str) -> str:
  pos = locate(text, old)
  return text[:pos] + new + text[pos + len(old) :]


def replace_span(text: str, start: str, end: str, replacement: str) -> str:
  first, last = locate(text, start), locate(text, end)
  assert first < last
  return text[:first] + replacement + text[last:]


def transform_piqp(text: str) -> str:
  # 0. Inject helper functions right after double2 typedef.
  text = replace_exact(
    text,
    "typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));\n",
    "typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));\n" + PIQP_HELPERS,
  )

  # 1. Region 2a: eval_A_xn_and_AT_xt_25_raw lines 528-547 (split i_3<7 + NEON 4-row vectorization).
  text = replace_exact(text, PIQP_EVAL_A_PATCH_OLD, PIQP_EVAL_A_PATCH_NEW)

  # 2. Region 2b: kkt_solve_23_raw (split RHS assembly, scalar carries, single 10x10 solve, register recovery).
  text = replace_span(
    text,
    "static inline void kkt_solve_23_raw(",
    "\n\nstatic inline __attribute__((always_inline)) void lanes_20(",
    PIQP_KKT_SOLVE_NEW,
  )

  # 3. Region 1: factor_kkt_21_raw (lower-triangle assembly, folded diagonal, single 6x6 Cholesky, symmetric Schur, NEON L_B).
  text = replace_span(
    text,
    "static inline void factor_kkt_21_raw(",
    "  for (long long i_loop_2 = 0; i_loop_2 < 1; ++i_loop_2) {\n",
    PIQP_FACTOR_KKT_HEAD_NEW,
  )

  # 4. Region 3a: Step-length minima (4 pairs -> guarded NEON helper).
  step_pairs = [
    (
      """  double acc_128 = ((double)INFINITY);
  for (long long r_114 = 0; r_114 < 60; ++r_114) {
    double v229 = s7[r_114];
    double v230 = ((v229 < 0.0) ? (-(t_1961_2[r_114] / v229)) : ((double)INFINITY));
    acc_128 = (((acc_128 != acc_128) || (acc_128 < v230)) ? acc_128 : v230);
  }
  double acc_129 = ((double)INFINITY);
  for (long long r_115 = 0; r_115 < 60; ++r_115) {
    double v231 = s8[r_115];
    double v232 = ((v231 < 0.0) ? (-(t_1960_2[r_115] / v231)) : ((double)INFINITY));
    acc_129 = (((acc_129 != acc_129) || (acc_129 < v232)) ? acc_129 : v232);
  }
  double v323 = ((acc_129 < 1.0) ? acc_129 : 1.0);
  s17[0] = (((acc_128 < v323) ? acc_128 : v323) * 0.98999999999999999);""",
      "  s17[0] = ns_step_alpha_pair(t_1961_2, s7, t_1960_2, s8);",
    ),
    (
      """  double acc_130 = ((double)INFINITY);
  for (long long r_116 = 0; r_116 < 60; ++r_116) {
    double v233 = s12[r_116];
    double v234 = ((v233 < 0.0) ? (-(t_1957_2[r_116] / v233)) : ((double)INFINITY));
    acc_130 = (((acc_130 != acc_130) || (acc_130 < v234)) ? acc_130 : v234);
  }
  double acc_131 = ((double)INFINITY);
  for (long long r_117 = 0; r_117 < 60; ++r_117) {
    double v235 = s4[r_117];
    double v236 = ((v235 < 0.0) ? (-(t_1956_2[r_117] / v235)) : ((double)INFINITY));
    acc_131 = (((acc_131 != acc_131) || (acc_131 < v236)) ? acc_131 : v236);
  }
  double v326 = ((acc_131 < 1.0) ? acc_131 : 1.0);
  s18[0] = (((acc_130 < v326) ? acc_130 : v326) * 0.98999999999999999);""",
      "  s18[0] = ns_step_alpha_pair(t_1957_2, s12, t_1956_2, s4);",
    ),
    (
      """  double acc_156 = ((double)INFINITY);
  for (long long r_140 = 0; r_140 < 60; ++r_140) {
    double v273 = t_2015_2[r_140];
    double v274 = ((v273 < 0.0) ? (-(t_1961_2[r_140] / v273)) : ((double)INFINITY));
    acc_156 = (((acc_156 != acc_156) || (acc_156 < v274)) ? acc_156 : v274);
  }
  double acc_157 = ((double)INFINITY);
  for (long long r_141 = 0; r_141 < 60; ++r_141) {
    double v275 = t_2014_2[r_141];
    double v276 = ((v275 < 0.0) ? (-(t_1960_2[r_141] / v275)) : ((double)INFINITY));
    acc_157 = (((acc_157 != acc_157) || (acc_157 < v276)) ? acc_157 : v276);
  }
  double v342 = ((acc_157 < 1.0) ? acc_157 : 1.0);
  t_1970_2[0] = (((acc_156 < v342) ? acc_156 : v342) * 0.98999999999999999);""",
      "  t_1970_2[0] = ns_step_alpha_pair(t_1961_2, t_2015_2, t_1960_2, t_2014_2);",
    ),
    (
      """  double acc_158 = ((double)INFINITY);
  for (long long r_142 = 0; r_142 < 60; ++r_142) {
    double v277 = t_2011_2[r_142];
    double v278 = ((v277 < 0.0) ? (-(t_1957_2[r_142] / v277)) : ((double)INFINITY));
    acc_158 = (((acc_158 != acc_158) || (acc_158 < v278)) ? acc_158 : v278);
  }
  double acc_159 = ((double)INFINITY);
  for (long long r_143 = 0; r_143 < 60; ++r_143) {
    double v279 = t_2010_2[r_143];
    double v280 = ((v279 < 0.0) ? (-(t_1956_2[r_143] / v279)) : ((double)INFINITY));
    acc_159 = (((acc_159 != acc_159) || (acc_159 < v280)) ? acc_159 : v280);
  }
  double v346 = ((acc_159 < 1.0) ? acc_159 : 1.0);
  t_1971_2[0] = (((acc_158 < v346) ? acc_158 : v346) * 0.98999999999999999);""",
      "  t_1971_2[0] = ns_step_alpha_pair(t_1957_2, t_2011_2, t_1956_2, t_2010_2);",
    ),
  ]
  for old, new in step_pairs:
    text = replace_exact(text, old, new)

  # 5. Region 3b: Non-negative fabs-max reductions -> vectorized IEEE fmax (sign bit is always 0, so
  #    +0/-0 ties are impossible; NaN propagates identically). Compact loop also shrinks L1I footprint.
  fabs_pat = re.compile(
    r"(?P<ind>[ ]+)double (?P<acc>acc_\d+) = \(\(double\)\(-INFINITY\)\);\n"
    r"(?P<extra>(?:(?P=ind)double v_\d+ = [^\n]+;\n)?)"
    r"(?P=ind)for \(long long (?P<r>r_\d+) = 0; (?P=r) < (?P<n>\d+); \+\+(?P=r)\) \{\n"
    r"(?P=ind)  double (?P<v>v\d+) = fabs\((?P<expr>[^\n]+)\);\n"
    r"(?P=ind)  (?P=acc) = \(\(\((?P=acc) != (?P=acc)\) \|\| \((?P=v) < (?P=acc)\)\) \? (?P=acc) : (?P=v)\);\n"
    r"(?P=ind)\}"
  )

  def _sub_fabs(m: re.Match[str]) -> str:
    ind, acc, extra, r, n, v, expr = (
      m.group("ind"),
      m.group("acc"),
      m.group("extra"),
      m.group("r"),
      m.group("n"),
      m.group("v"),
      m.group("expr"),
    )
    return (
      f"{ind}double {acc} = ((double)(-INFINITY));\n"
      f"{extra}"
      f"#pragma clang loop vectorize(enable) interleave_count(2) unroll(disable)\n"
      f"{ind}for (long long {r} = 0; {r} < {n}; ++{r}) {{\n"
      f"{ind}  double {v} = fabs({expr});\n"
      f"{ind}  {acc} = __builtin_elementwise_maximum({acc}, {v});\n"
      f"{ind}}}"
    )

  text, n_fabs = fabs_pat.subn(_sub_fabs, text)
  assert n_fabs >= 58, f"expected >= 58 fabs-max loops, got {n_fabs}"

  # 6. Region 3c: Clamped-above-1.0 max loops in residuals (lines 4740-4786; best_10 is dead and
  #    result feeds max(1.0, v375), so +-0.0 cannot affect output).
  text = replace_exact(
    text,
    """  double acc_176 = ((double)(-INFINITY));
  double acc_177 = ((double)(-INFINITY));
  double acc_178 = ((double)(-INFINITY));
  int64_t best_10 = -1;
  int64_t best_11 = -1;
  int64_t best_12 = -1;
  for (long long r_158 = 0; r_158 < 60; r_158 += 2) {
    double term_7 = s3[r_158];
    best_11 = ((int64_t)(((acc_177 != acc_177) || (term_7 < acc_177)) ? best_11 : r_158));
    acc_177 = (((acc_177 != acc_177) || (term_7 < acc_177)) ? acc_177 : term_7);
    double term_8 = s3[(1 + r_158)];
    best_12 = ((int64_t)(((acc_178 != acc_178) || (term_8 < acc_178)) ? best_12 : ((int64_t)(((uint64_t)(1)) + ((uint64_t)(r_158))))));
    acc_178 = (((acc_178 != acc_178) || (term_8 < acc_178)) ? acc_178 : term_8);
  }
  if (((best_11 < best_10) ? ((acc_177 != acc_177) || (acc_176 < acc_177)) : (!((acc_176 != acc_176) || (acc_177 < acc_176))))) {
    acc_176 = acc_177;
    best_10 = best_11;
  }
  if (((best_12 < best_10) ? ((acc_178 != acc_178) || (acc_176 < acc_178)) : (!((acc_176 != acc_176) || (acc_178 < acc_176))))) {
    acc_176 = acc_178;
    best_10 = best_12;
  }""",
    """  double acc_176 = ((double)(-INFINITY));
#pragma clang loop vectorize(enable) interleave_count(2) unroll(disable)
  for (long long r_158 = 0; r_158 < 60; ++r_158) {
    acc_176 = __builtin_elementwise_maximum(acc_176, s3[r_158]);
  }""",
  )
  for acc, r, v, expr in (
    ("acc_179", "r_160", "v291", "(t_2060_2[r_160] * t_2067_2[(r_160 + 108)])"),
    ("acc_180", "r_161", "v292", "(t_1960_2[r_161] * t_2067_2[(r_161 + 108)])"),
    ("acc_181", "r_162", "v293", "(-s3[r_162])"),
    ("acc_182", "r_163", "v294", "(t_2061_2[r_163] * t_2067_2[(r_163 + 108)])"),
    ("acc_183", "r_164", "v295", "(t_1961_2[r_164] * t_2067_2[(r_164 + 108)])"),
  ):
    old = (
      f"  double {acc} = ((double)(-INFINITY));\n"
      f"  for (long long {r} = 0; {r} < 60; ++{r}) {{\n"
      f"    double {v} = {expr};\n"
      f"    {acc} = ((({acc} != {acc}) || ({v} < {acc})) ? {acc} : {v});\n"
      f"  }}"
    )
    new = (
      f"  double {acc} = ((double)(-INFINITY));\n"
      f"#pragma clang loop vectorize(enable) interleave_count(2) unroll(disable)\n"
      f"  for (long long {r} = 0; {r} < 60; ++{r}) {{\n"
      f"    {acc} = __builtin_elementwise_maximum({acc}, {expr});\n"
      f"  }}"
    )
    text = replace_exact(text, old, new)

  # 7. Region 3d: Boolean-cast min/max reductions -> exact boolean reductions (values are 0.0 or 1.0 only).
  bool_min_pat = re.compile(
    r"(?P<ind>[ ]+)double (?P<acc>acc_\d+) = \(\(double\)INFINITY\);\n"
    r"(?P=ind)for \(long long (?P<r>r_\d+) = 0; (?P=r) < (?P<n>\d+); \+\+(?P=r)\) \{\n"
    r"(?P=ind)  double (?P<v>v\d+) = \(\(double\)\((?P<cond>[^\n]+)\)\);\n"
    r"(?P=ind)  (?P=acc) = \(\(\((?P=acc) != (?P=acc)\) \|\| \((?P=acc) < (?P=v)\)\) \? (?P=acc) : (?P=v)\);\n"
    r"(?P=ind)\}"
  )

  def _sub_bool_min(m: re.Match[str]) -> str:
    ind, acc, r, n, cond = m.group("ind"), m.group("acc"), m.group("r"), m.group("n"), m.group("cond")
    return (
      f"{ind}uint8_t {acc}_ok = 1;\n"
      f"#pragma clang loop vectorize(enable) unroll(disable)\n"
      f"{ind}for (long long {r} = 0; {r} < {n}; ++{r}) {{ {acc}_ok &= (uint8_t)({cond}); }}\n"
      f"{ind}double {acc} = (double){acc}_ok;"
    )

  text, n_bmin = bool_min_pat.subn(_sub_bool_min, text)
  assert n_bmin >= 10, f"expected >= 10 boolean-min loops, got {n_bmin}"

  bool_max_pat = re.compile(
    r"(?P<ind>[ ]+)double (?P<acc>acc_\d+) = \(\(double\)\(-INFINITY\)\);\n"
    r"(?P=ind)for \(long long (?P<r>r_\d+) = 0; (?P=r) < (?P<n>\d+); \+\+(?P=r)\) \{\n"
    r"(?P=ind)  double (?P<v>v\d+) = \(\(double\)\((?P<cond>[^\n]+)\)\);\n"
    r"(?P=ind)  (?P=acc) = \(\(\((?P=acc) != (?P=acc)\) \|\| \((?P=v) < (?P=acc)\)\) \? (?P=acc) : (?P=v)\);\n"
    r"(?P=ind)\}"
  )

  def _sub_bool_max(m: re.Match[str]) -> str:
    ind, acc, r, n, cond = m.group("ind"), m.group("acc"), m.group("r"), m.group("n"), m.group("cond")
    return (
      f"{ind}uint8_t {acc}_any = 0;\n"
      f"#pragma clang loop vectorize(enable) unroll(disable)\n"
      f"{ind}for (long long {r} = 0; {r} < {n}; ++{r}) {{ {acc}_any |= (uint8_t)({cond}); }}\n"
      f"{ind}double {acc} = (double){acc}_any;"
    )

  text, n_bmax = bool_max_pat.subn(_sub_bool_max, text)
  assert n_bmax >= 2, f"expected >= 2 boolean-max loops, got {n_bmax}"
  return text


def generate(name: str, parent: str, cell: Path, source: str, content: str | None = None, transform=None) -> None:
  original = ROOT / parent / cell
  target = ROOT / name / cell
  data = (original / source).read_bytes()
  if sha256(data).hexdigest() != SOURCE_HASHES[source]:
    raise ValueError(f"{original / source}: expected the frozen study source")
  text = transform(data.decode()) if transform is not None else content
  assert text is not None
  shutil.copytree(original, target, dirs_exist_ok=True)
  (target / source).write_text(text)
  print(name, sha256(text.encode()).hexdigest())


def main() -> None:
  variants = {
    "ns-exact": ("rule-b", TINY, TINY_C, TINY_NS_EXACT, None),
    "ns-relaxed": ("rule-b", TINY, TINY_C, TINY_NS_RELAXED, None),
    "ns-piqp": ("pilot", PIQP, PIQP_C, None, transform_piqp),
  }
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("names", nargs="*", choices=tuple(variants))
  args = parser.parse_args()
  for name in args.names or variants:
    parent, cell, source, content, transform = variants[name]
    generate(name, parent, cell, source, content, transform)


if __name__ == "__main__":
  main()
