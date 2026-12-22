"""Generate leave-one-out ablations of ns-exact and ns-piqp, plus ns-piqp2."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from make_variants import (
  PIQP,
  PIQP_C,
  PIQP_EVAL_A_PATCH_NEW,
  PIQP_EVAL_A_PATCH_OLD,
  PIQP_FACTOR_KKT_HEAD_NEW,
  PIQP_HELPERS,
  PIQP_KKT_SOLVE_NEW,
  ROOT,
  SOURCE_HASHES,
  TINY,
  TINY_ABI_TAIL,
  TINY_C,
  TINY_NS_EXACT,
  locate,
  replace_exact,
  replace_span,
)


def make_nsx_no_unroll_cap() -> str:
  lines = [l for l in TINY_NS_EXACT.splitlines(keepends=True) if not l.lstrip().startswith("#pragma clang loop")]
  return "".join(lines)


def make_nsx_no_minmax() -> str:
  old = """static inline __attribute__((always_inline)) double2 clamp_x(double2 t) {
  /* Bounds -1.5 and 1.5 are finite non-zero constants, so IEEE fmax/fmin
   * matches scaly_maximum/scaly_minimum bit-for-bit (including +-0.0, +-Inf, NaN). */
  return vmin2(dup2(1.5), vmax2(dup2(-1.5), t));
}
static inline __attribute__((always_inline)) double2 clamp_u(double2 t) {
  return vmin2(dup2(2.0), vmax2(dup2(-2.0), t));
}"""
  new = """static inline __attribute__((always_inline)) double scaly_minimum(double x, double y) {
  return x != x ? x : (x < y ? x : y);
}
static inline __attribute__((always_inline)) double scaly_maximum(double x, double y) {
  return x != x ? x : (x > y ? x : y);
}
static inline __attribute__((always_inline)) double2 clamp_x(double2 t) {
  double2 r;
  r[0] = scaly_minimum(1.5, scaly_maximum(-1.5, t[0]));
  r[1] = scaly_minimum(1.5, scaly_maximum(-1.5, t[1]));
  return r;
}
static inline __attribute__((always_inline)) double2 clamp_u(double2 t) {
  double2 r;
  r[0] = scaly_minimum(2.0, scaly_maximum(-2.0, t[0]));
  r[1] = scaly_minimum(2.0, scaly_maximum(-2.0, t[1]));
  return r;
}"""
  return replace_exact(TINY_NS_EXACT, old, new)


def make_nsx_no_fuse_back() -> str:
  # Separate cost-prep loops (q_buf, r_buf, p_init) before the backward scan each iteration.
  text = TINY_NS_EXACT
  text = replace_exact(
    text,
    "  SCALY_ALIGNAS(64) double2 d_buf[19];\n",
    "  SCALY_ALIGNAS(64) double2 d_buf[19];\n"
    "  SCALY_ALIGNAS(64) double2 q_buf[19][2];\n"
    "  SCALY_ALIGNAS(64) double2 r_buf[19];\n",
  )
  text = replace_exact(
    text,
    """  double2 p01 = s2_01 - (c_100 * (slk[0][19].v01 - dual[19].g01));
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
    double2 d0_reg = (c_quu * (((c_b0 * p01) + (c_b1 * p23)) + r0_01));""",
    """  int cur = 0;

  for (int iter = 0; iter < 500; ++iter) {
    const StageSlack* __restrict__ slk_in = slk[cur];
    StageSlack* __restrict__ slk_out = slk[cur ^ 1];

    /* Unfused cost preparation: separate arrays q_buf (s7), r_buf (s6), and terminal p (s5). */
    double2 p01 = s2_01 - (c_100 * (slk_in[19].v01 - dual[19].g01));
    double2 p23 = s2_23 - (c_100 * (slk_in[19].v23 - dual[19].g23));
#pragma clang loop unroll(disable)
    for (int k = 0; k < 19; ++k) {
      r_buf[k] = dual[k].s1_01 - (c_100 * (slk_in[k].z01 - dual[k].y01));
    }
#pragma clang loop unroll(disable)
    for (int k = 0; k < 19; ++k) {
      q_buf[k][0] = qref[k].q01 - (c_100 * (slk_in[k].v01 - dual[k].g01));
      q_buf[k][1] = qref[k].q23 - (c_100 * (slk_in[k].v23 - dual[k].g23));
    }

    /* Backward pass reading precomputed q_buf and r_buf. */
#pragma clang loop unroll_count(2)
    for (int k = 18; k >= 1; --k) {
      double2 q01 = q_buf[k][0];
      double2 q23 = q_buf[k][1];
      double2 r01 = r_buf[k];
      double2 p01_n = ((q01 + ((c_a00 * p01) + (c_a01 * p23))) - (c_k0 * r01));
      double2 p23_n = ((q23 + ((c_a10 * p01) + (c_a11 * p23))) - (c_k1 * r01));
      d_buf[k] = (c_quu * (((c_b0 * p01) + (c_b1 * p23)) + r01));
      p01 = p01_n;
      p23 = p23_n;
    }
    double2 d0_reg = (c_quu * (((c_b0 * p01) + (c_b1 * p23)) + r_buf[0]));""",
  )
  # Remove the p01/p23 register carry at end of fast path and slow path since cost prep recomputes it.
  text = replace_exact(
    text,
    """      p01 = s2_01 - (c_100 * (vn01_19 - g01_19));
      p23 = s2_23 - (c_100 * (vn23_19 - g23_19));
      cur ^= 1;""",
    "      cur ^= 1;",
  )
  text = replace_exact(
    text,
    """    p01 = s2_01 - (c_100 * (slk_out[19].v01 - dual[19].g01));
    p23 = s2_23 - (c_100 * (slk_out[19].v23 - dual[19].g23));
    cur ^= 1;""",
    "    cur ^= 1;",
  )
  return text


TINY_NSX_NO_FUSE_FWD = (
  """/* Leave-one-out ablation nsx-no-fuse-fwd: clip+dual as separate fused pointwise loops (as in t-fuse). */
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

static inline __attribute__((always_inline)) double2 ld2(const double* p) { return *(const double2_u*)p; }
static inline __attribute__((always_inline)) void st2(double* p, double2 v) { *(double2_u*)p = v; }
static inline __attribute__((always_inline)) double2 dup2(double x) { return (double2){x, x}; }
static inline __attribute__((always_inline)) double2 vabs2(double2 x) { return __builtin_elementwise_abs(x); }
static inline __attribute__((always_inline)) double2 vmax2(double2 x, double2 y) { return __builtin_elementwise_maximum(x, y); }
static inline __attribute__((always_inline)) double2 vmin2(double2 x, double2 y) { return __builtin_elementwise_minimum(x, y); }
static inline __attribute__((always_inline)) double2 clamp_x(double2 t) { return vmin2(dup2(1.5), vmax2(dup2(-1.5), t)); }
static inline __attribute__((always_inline)) double2 clamp_u(double2 t) { return vmin2(dup2(2.0), vmax2(dup2(-2.0), t)); }

typedef struct { double2 g01, g23, y01, s1_01; } StageDual;
typedef struct { double2 v01, v23, z01; } StageSlack;
typedef struct { double2 q01, q23; } StageQRef;

#ifdef __cplusplus
extern "C" {
#endif

static __attribute__((noinline)) int exact_slow_check(
    int iter, double2 x0_01, double2 x0_23,
    const double* v, const double* z,
    const StageDual* __restrict__ dual, const StageSlack* __restrict__ slk_in,
    const StageSlack* __restrict__ slk_out,
    const double* result_x, const double* result_u,
    double* next_v, double* next_z, double* next_vnew, double* next_znew,
    double* next_g, double* next_y, int32_t* status, int32_t* info_iter) {
  double2 vo01_0 = (iter == 0) ? ld2(v + 0) : slk_in[0].v01;
  double2 vo23_0 = (iter == 0) ? ld2(v + 2) : slk_in[0].v23;
  double2 zo0_0  = (iter == 0) ? ld2(z + 0) : slk_in[0].z01;
  double2 max_px = vmax2(vabs2(x0_01 - slk_out[0].v01), vabs2(x0_23 - slk_out[0].v23));
  double2 max_pu = vabs2(ld2(result_u + 0) - slk_out[0].z01);
  double2 max_dx = vmax2(vabs2(vo01_0 - slk_out[0].v01), vabs2(vo23_0 - slk_out[0].v23));
  double2 max_du = vabs2(zo0_0 - slk_out[0].z01);

#pragma clang loop unroll(disable)
  for (int k = 1; k < 19; ++k) {
    double2 x01 = ld2(result_x + 4 * k);
    double2 x23 = ld2(result_x + 4 * k + 2);
    double2 uk  = ld2(result_u + 2 * k);
    double2 vo01 = (iter == 0) ? ld2(v + 4 * k) : slk_in[k].v01;
    double2 vo23 = (iter == 0) ? ld2(v + 4 * k + 2) : slk_in[k].v23;
    double2 zo   = (iter == 0) ? ld2(z + 2 * k) : slk_in[k].z01;
    max_px = vmax2(max_px, vmax2(vabs2(x01 - slk_out[k].v01), vabs2(x23 - slk_out[k].v23)));
    max_pu = vmax2(max_pu, vabs2(uk - slk_out[k].z01));
    max_dx = vmax2(max_dx, vmax2(vabs2(vo01 - slk_out[k].v01), vabs2(vo23 - slk_out[k].v23)));
    max_du = vmax2(max_du, vabs2(zo - slk_out[k].z01));
  }
  double2 x01_19 = ld2(result_x + 76);
  double2 x23_19 = ld2(result_x + 78);
  double2 vo01_19 = (iter == 0) ? ld2(v + 76) : slk_in[19].v01;
  double2 vo23_19 = (iter == 0) ? ld2(v + 78) : slk_in[19].v23;
  max_px = vmax2(max_px, vmax2(vabs2(x01_19 - slk_out[19].v01), vabs2(x23_19 - slk_out[19].v23)));
  max_dx = vmax2(max_dx, vmax2(vabs2(vo01_19 - slk_out[19].v01), vabs2(vo23_19 - slk_out[19].v23)));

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
  st2(result_x + 0, x0_01);
  st2(result_x + 2, x0_23);

  double2 p01 = s2_01 - (c_100 * (slk[0][19].v01 - dual[19].g01));
  double2 p23 = s2_23 - (c_100 * (slk[0][19].v23 - dual[19].g23));
  int cur = 0;

  for (int iter = 0; iter < 500; ++iter) {
    const StageSlack* __restrict__ slk_in = slk[cur];
    StageSlack* __restrict__ slk_out = slk[cur ^ 1];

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
    double2 r0_01 = dual[0].s1_01 - (c_100 * (slk_in[0].z01 - dual[0].y01));
    double2 d0_reg = (c_quu * (((c_b0 * p01) + (c_b1 * p23)) + r0_01));

    /* Unfused forward scan: writes trajectory to result_x / result_u. */
    double2 u0 = ((-((c_k0 * x0_01) + (c_k1 * x0_23))) - d0_reg);
    st2(result_u + 0, u0);
    double2 x01 = ((x0_01 + (c_b1 * x0_23)) + (c_b0 * u0));
    double2 x23 = (x0_23 + (c_b1 * u0));
#pragma clang loop unroll_count(2)
    for (int k = 1; k < 19; ++k) {
      st2(result_x + 4 * k, x01);
      st2(result_x + 4 * k + 2, x23);
      double2 uk = ((-((c_k0 * x01) + (c_k1 * x23))) - d_buf[k]);
      st2(result_u + 2 * k, uk);
      double2 x01_n = ((x01 + (c_b1 * x23)) + (c_b0 * uk));
      double2 x23_n = (x23 + (c_b1 * uk));
      x01 = x01_n;
      x23 = x23_n;
    }
    st2(result_x + 76, x01);
    st2(result_x + 78, x23);

    /* Separate fused clip+dual loops (as in t-fuse, keeping fmax/fmin and AoS structs). */
#pragma clang loop unroll_count(2)
    for (int k = 0; k < 20; ++k) {
      double2 tx01 = ld2(result_x + 4 * k) + dual[k].g01;
      double2 tx23 = ld2(result_x + 4 * k + 2) + dual[k].g23;
      double2 vn01 = clamp_x(tx01);
      double2 vn23 = clamp_x(tx23);
      slk_out[k].v01 = vn01;
      slk_out[k].v23 = vn23;
      dual[k].g01 = tx01 - vn01;
      dual[k].g23 = tx23 - vn23;
    }
#pragma clang loop unroll_count(2)
    for (int k = 0; k < 19; ++k) {
      double2 tu = ld2(result_u + 2 * k) + dual[k].y01;
      double2 zn = clamp_u(tu);
      slk_out[k].z01 = zn;
      dual[k].y01 = tu - zn;
    }

    double2 vo01_0 = (iter == 0) ? ld2(v) : slk_in[0].v01;
    double2 zo0_0  = (iter == 0) ? ld2(z) : slk_in[0].z01;
    double2 px0 = vabs2(x0_01 - slk_out[0].v01);
    double2 pu0 = vabs2(u0 - slk_out[0].z01);
    double2 dx0 = c_100 * vabs2(vo01_0 - slk_out[0].v01);
    double2 du0 = c_100 * vabs2(zo0_0 - slk_out[0].z01);
    bool probe_ok =
        (px0[0] < 0.01) && (pu0[0] < 0.01) && (dx0[0] < 0.01) && (du0[0] < 0.01) &&
        (px0[1] < 0.01) && (pu0[1] < 0.01) && (dx0[1] < 0.01) && (du0[1] < 0.01);

    if (__builtin_expect(probe_ok || iter == 499, 0)) {
      if (exact_slow_check(iter, x0_01, x0_23, v, z, dual, slk_in, slk_out,
                           result_x, result_u, next_v, next_z, next_vnew,
                           next_znew, next_g, next_y, status, info_iter)) {
        return;
      }
    }
    p01 = s2_01 - (c_100 * (slk_out[19].v01 - dual[19].g01));
    p23 = s2_23 - (c_100 * (slk_out[19].v23 - dual[19].g23));
    cur ^= 1;
  }
}
"""
  + TINY_ABI_TAIL
)


TINY_NSX_NO_SKIP = (
  """/* Leave-one-out ablation nsx-no-skip: store result_x/result_u every iter and probe after forward scan. */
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

static inline __attribute__((always_inline)) double2 ld2(const double* p) { return *(const double2_u*)p; }
static inline __attribute__((always_inline)) void st2(double* p, double2 v) { *(double2_u*)p = v; }
static inline __attribute__((always_inline)) double2 dup2(double x) { return (double2){x, x}; }
static inline __attribute__((always_inline)) double2 vabs2(double2 x) { return __builtin_elementwise_abs(x); }
static inline __attribute__((always_inline)) double2 vmax2(double2 x, double2 y) { return __builtin_elementwise_maximum(x, y); }
static inline __attribute__((always_inline)) double2 vmin2(double2 x, double2 y) { return __builtin_elementwise_minimum(x, y); }
static inline __attribute__((always_inline)) double2 clamp_x(double2 t) { return vmin2(dup2(1.5), vmax2(dup2(-1.5), t)); }
static inline __attribute__((always_inline)) double2 clamp_u(double2 t) { return vmin2(dup2(2.0), vmax2(dup2(-2.0), t)); }

typedef struct { double2 g01, g23, y01, s1_01; } StageDual;
typedef struct { double2 v01, v23, z01; } StageSlack;
typedef struct { double2 q01, q23; } StageQRef;

#ifdef __cplusplus
extern "C" {
#endif

static __attribute__((noinline)) int exact_slow_check(
    int iter, double2 x0_01, double2 x0_23,
    const double* v, const double* z,
    const StageDual* __restrict__ dual, const StageSlack* __restrict__ slk_in,
    const StageSlack* __restrict__ slk_out,
    const double* result_x, const double* result_u,
    double* next_v, double* next_z, double* next_vnew, double* next_znew,
    double* next_g, double* next_y, int32_t* status, int32_t* info_iter) {
  double2 vo01_0 = (iter == 0) ? ld2(v + 0) : slk_in[0].v01;
  double2 vo23_0 = (iter == 0) ? ld2(v + 2) : slk_in[0].v23;
  double2 zo0_0  = (iter == 0) ? ld2(z + 0) : slk_in[0].z01;
  double2 max_px = vmax2(vabs2(x0_01 - slk_out[0].v01), vabs2(x0_23 - slk_out[0].v23));
  double2 max_pu = vabs2(ld2(result_u + 0) - slk_out[0].z01);
  double2 max_dx = vmax2(vabs2(vo01_0 - slk_out[0].v01), vabs2(vo23_0 - slk_out[0].v23));
  double2 max_du = vabs2(zo0_0 - slk_out[0].z01);

#pragma clang loop unroll(disable)
  for (int k = 1; k < 19; ++k) {
    double2 x01 = ld2(result_x + 4 * k);
    double2 x23 = ld2(result_x + 4 * k + 2);
    double2 uk  = ld2(result_u + 2 * k);
    double2 vo01 = (iter == 0) ? ld2(v + 4 * k) : slk_in[k].v01;
    double2 vo23 = (iter == 0) ? ld2(v + 4 * k + 2) : slk_in[k].v23;
    double2 zo   = (iter == 0) ? ld2(z + 2 * k) : slk_in[k].z01;
    max_px = vmax2(max_px, vmax2(vabs2(x01 - slk_out[k].v01), vabs2(x23 - slk_out[k].v23)));
    max_pu = vmax2(max_pu, vabs2(uk - slk_out[k].z01));
    max_dx = vmax2(max_dx, vmax2(vabs2(vo01 - slk_out[k].v01), vabs2(vo23 - slk_out[k].v23)));
    max_du = vmax2(max_du, vabs2(zo - slk_out[k].z01));
  }
  double2 x01_19 = ld2(result_x + 76);
  double2 x23_19 = ld2(result_x + 78);
  double2 vo01_19 = (iter == 0) ? ld2(v + 76) : slk_in[19].v01;
  double2 vo23_19 = (iter == 0) ? ld2(v + 78) : slk_in[19].v23;
  max_px = vmax2(max_px, vmax2(vabs2(x01_19 - slk_out[19].v01), vabs2(x23_19 - slk_out[19].v23)));
  max_dx = vmax2(max_dx, vmax2(vabs2(vo01_19 - slk_out[19].v01), vabs2(vo23_19 - slk_out[19].v23)));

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
    double2 r0_01 = dual[0].s1_01 - (c_100 * (slk_in[0].z01 - dual[0].y01));
    double2 d0_reg = (c_quu * (((c_b0 * p01) + (c_b1 * p23)) + r0_01));

    /* Fused forward + clip + dual, ALWAYS storing result_x and result_u; probe runs after k = 19. */
    st2(result_x + 0, x0_01);
    st2(result_x + 2, x0_23);
    double2 u0 = ((-((c_k0 * x0_01) + (c_k1 * x0_23))) - d0_reg);
    st2(result_u + 0, u0);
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

#pragma clang loop unroll_count(2)
    for (int k = 1; k < 19; ++k) {
      st2(result_x + 4 * k, x01);
      st2(result_x + 4 * k + 2, x23);
      double2 uk = ((-((c_k0 * x01) + (c_k1 * x23))) - d_buf[k]);
      st2(result_u + 2 * k, uk);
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
    st2(result_x + 76, x01);
    st2(result_x + 78, x23);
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

    /* Probe evaluated where the parent evaluates it (after full forward + clip + dual). */
    double2 vo01_0 = (iter == 0) ? ld2(v) : slk_in[0].v01;
    double2 zo0_0  = (iter == 0) ? ld2(z) : slk_in[0].z01;
    double2 px0 = vabs2(x0_01 - slk_out[0].v01);
    double2 pu0 = vabs2(u0 - slk_out[0].z01);
    double2 dx0 = c_100 * vabs2(vo01_0 - slk_out[0].v01);
    double2 du0 = c_100 * vabs2(zo0_0 - slk_out[0].z01);
    bool probe_ok =
        (px0[0] < 0.01) && (pu0[0] < 0.01) && (dx0[0] < 0.01) && (du0[0] < 0.01) &&
        (px0[1] < 0.01) && (pu0[1] < 0.01) && (dx0[1] < 0.01) && (du0[1] < 0.01);

    if (__builtin_expect(probe_ok || iter == 499, 0)) {
      if (exact_slow_check(iter, x0_01, x0_23, v, z, dual, slk_in, slk_out,
                           result_x, result_u, next_v, next_z, next_vnew,
                           next_znew, next_g, next_y, status, info_iter)) {
        return;
      }
    }
    p01 = s2_01 - (c_100 * (vn01_19 - g01_19));
    p23 = s2_23 - (c_100 * (vn23_19 - g23_19));
    cur ^= 1;
  }
}
"""
  + TINY_ABI_TAIL
)


def make_nsx_no_swap() -> str:
  # Keep everything in ns-exact except replace pointer-swapped slk[2][20] with fixed
  # slk_v[20] (old v,z) and slk_vn[20] (vnew,znew), copying slk_v = slk_vn under if (!done).
  text = TINY_NS_EXACT
  text = replace_exact(
    text,
    "  SCALY_ALIGNAS(64) StageSlack slk[2][20];\n",
    "  SCALY_ALIGNAS(64) StageSlack slk_v[20];\n"
    "  SCALY_ALIGNAS(64) StageSlack slk_vn[20];\n",
  )
  text = replace_exact(
    text,
    """    slk[0][k].v01 = ld2(vnew + 4 * k);
    slk[0][k].v23 = ld2(vnew + 4 * k + 2);
    slk[0][k].z01 = ld2(znew + 2 * k);
  }
  dual[19].g01 = ld2(g + 76);
  dual[19].g23 = ld2(g + 78);
  slk[0][19].v01 = ld2(vnew + 76);
  slk[0][19].v23 = ld2(vnew + 78);""",
    """    slk_v[k].v01  = ld2(v + 4 * k);
    slk_v[k].v23  = ld2(v + 4 * k + 2);
    slk_v[k].z01  = ld2(z + 2 * k);
    slk_vn[k].v01 = ld2(vnew + 4 * k);
    slk_vn[k].v23 = ld2(vnew + 4 * k + 2);
    slk_vn[k].z01 = ld2(znew + 2 * k);
  }
  dual[19].g01 = ld2(g + 76);
  dual[19].g23 = ld2(g + 78);
  slk_v[19].v01  = ld2(v + 76);
  slk_v[19].v23  = ld2(v + 78);
  slk_vn[19].v01 = ld2(vnew + 76);
  slk_vn[19].v23 = ld2(vnew + 78);""",
  )
  text = replace_exact(
    text,
    """  double2 p01 = s2_01 - (c_100 * (slk[0][19].v01 - dual[19].g01));
  double2 p23 = s2_23 - (c_100 * (slk[0][19].v23 - dual[19].g23));

  int cur = 0;

  for (int iter = 0; iter < 500; ++iter) {
    const StageSlack* __restrict__ slk_in = slk[cur];
    StageSlack* __restrict__ slk_out = slk[cur ^ 1];""",
    """  double2 p01 = s2_01 - (c_100 * (slk_vn[19].v01 - dual[19].g01));
  double2 p23 = s2_23 - (c_100 * (slk_vn[19].v23 - dual[19].g23));

  for (int iter = 0; iter < 500; ++iter) {
    const StageSlack* __restrict__ slk_in = slk_vn;
    StageSlack* __restrict__ slk_out = slk_vn;""",
  )
  text = replace_exact(
    text,
    """    double2 vo01_0 = (iter == 0) ? ld2(v) : slk_in[0].v01;
    double2 zo0_0 = (iter == 0) ? ld2(z) : slk_in[0].z01;""",
    """    double2 vo01_0 = slk_v[0].v01;
    double2 zo0_0 = slk_v[0].z01;""",
  )
  text = replace_exact(
    text,
    """      p01 = s2_01 - (c_100 * (vn01_19 - g01_19));
      p23 = s2_23 - (c_100 * (vn23_19 - g23_19));
      cur ^= 1;
      continue;""",
    """      /* No pointer swap: copy slk_vn -> slk_v under !done (as in t-skipcopy). */
#pragma clang loop unroll(disable)
      for (int k = 0; k < 19; ++k) {
        slk_v[k].v01 = slk_vn[k].v01;
        slk_v[k].v23 = slk_vn[k].v23;
        slk_v[k].z01 = slk_vn[k].z01;
      }
      slk_v[19].v01 = vn01_19;
      slk_v[19].v23 = vn23_19;
      p01 = s2_01 - (c_100 * (vn01_19 - g01_19));
      p23 = s2_23 - (c_100 * (vn23_19 - g23_19));
      continue;""",
  )
  text = replace_exact(
    text,
    """    if (exact_slow_finish(iter, x0_01, x0_23, x01, x23, u0, vn01_0, vn23_0, zn0, vo01_0, zo0_0,
                          v, z, d_buf, dual, slk_in, slk_out, next_v, next_z, next_vnew,
                          next_znew, next_g, next_y, result_x, result_u, status, info_iter)) {
      return;
    }
    p01 = s2_01 - (c_100 * (slk_out[19].v01 - dual[19].g01));
    p23 = s2_23 - (c_100 * (slk_out[19].v23 - dual[19].g23));
    cur ^= 1;""",
    """    if (exact_slow_finish(iter, x0_01, x0_23, x01, x23, u0, vn01_0, vn23_0, zn0, vo01_0, zo0_0,
                          v, z, d_buf, dual, slk_v, slk_vn, next_v, next_z, next_vnew,
                          next_znew, next_g, next_y, result_x, result_u, status, info_iter)) {
      return;
    }
#pragma clang loop unroll(disable)
    for (int k = 0; k < 19; ++k) {
      slk_v[k].v01 = slk_vn[k].v01;
      slk_v[k].v23 = slk_vn[k].v23;
      slk_v[k].z01 = slk_vn[k].z01;
    }
    slk_v[19].v01 = slk_vn[19].v01;
    slk_v[19].v23 = slk_vn[19].v23;
    p01 = s2_01 - (c_100 * (slk_vn[19].v01 - dual[19].g01));
    p23 = s2_23 - (c_100 * (slk_vn[19].v23 - dual[19].g23));""",
  )
  return text


TINY_NSX_NO_PACK = (
  """/* Leave-one-out ablation nsx-no-pack: separate flat SoA arrays instead of StageDual/StageSlack/StageQRef. */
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

static inline __attribute__((always_inline)) double2 ld2(const double* p) { return *(const double2_u*)p; }
static inline __attribute__((always_inline)) void st2(double* p, double2 v) { *(double2_u*)p = v; }
static inline __attribute__((always_inline)) double2 dup2(double x) { return (double2){x, x}; }
static inline __attribute__((always_inline)) double2 vabs2(double2 x) { return __builtin_elementwise_abs(x); }
static inline __attribute__((always_inline)) double2 vmax2(double2 x, double2 y) { return __builtin_elementwise_maximum(x, y); }
static inline __attribute__((always_inline)) double2 vmin2(double2 x, double2 y) { return __builtin_elementwise_minimum(x, y); }
static inline __attribute__((always_inline)) double2 clamp_x(double2 t) { return vmin2(dup2(1.5), vmax2(dup2(-1.5), t)); }
static inline __attribute__((always_inline)) double2 clamp_u(double2 t) { return vmin2(dup2(2.0), vmax2(dup2(-2.0), t)); }

#ifdef __cplusplus
extern "C" {
#endif

static __attribute__((noinline)) int exact_slow_finish_soa(
    int iter, double2 x0_01, double2 x0_23, double2 x01, double2 x23, double2 u0,
    double2 vn01_0, double2 vn23_0, double2 zn0, double2 vo01_0, double2 zo0_0,
    const double* v, const double* z, const double* __restrict__ d_buf,
    double* __restrict__ g_buf, double* __restrict__ y_buf,
    const double* __restrict__ v_in, const double* __restrict__ z_in,
    double* __restrict__ v_out, double* __restrict__ z_out,
    double* next_v, double* next_z, double* next_vnew, double* next_znew,
    double* next_g, double* next_y, double* result_x, double* result_u,
    int32_t* status, int32_t* info_iter) {
  const double2 c_k0 = dup2(0.68298742349119279);
  const double2 c_k1 = dup2(1.3536527590265905);
  const double2 c_b0 = dup2(0.0012500000000000002);
  const double2 c_b1 = dup2(0.050000000000000003);

  st2(result_x + 0, x0_01);
  st2(result_x + 2, x0_23);
  st2(result_u + 0, u0);

  double2 vo23_0 = (iter == 0) ? ld2(v + 2) : ld2(v_in + 2);
  double2 max_px = vmax2(vabs2(x0_01 - vn01_0), vabs2(x0_23 - vn23_0));
  double2 max_pu = vabs2(u0 - zn0);
  double2 max_dx = vmax2(vabs2(vo01_0 - vn01_0), vabs2(vo23_0 - vn23_0));
  double2 max_du = vabs2(zo0_0 - zn0);

#pragma clang loop unroll(disable)
  for (int k = 1; k < 19; ++k) {
    st2(result_x + 4 * k, x01);
    st2(result_x + 4 * k + 2, x23);
    double2 uk = ((-((c_k0 * x01) + (c_k1 * x23))) - ld2(d_buf + 2 * k));
    st2(result_u + 2 * k, uk);
    double2 x01_n = ((x01 + (c_b1 * x23)) + (c_b0 * uk));
    double2 x23_n = (x23 + (c_b1 * uk));

    double2 tx01 = x01 + ld2(g_buf + 4 * k);
    double2 tx23 = x23 + ld2(g_buf + 4 * k + 2);
    double2 vn01 = clamp_x(tx01);
    double2 vn23 = clamp_x(tx23);
    double2 tu = uk + ld2(y_buf + 2 * k);
    double2 zn = clamp_u(tu);
    st2(v_out + 4 * k, vn01);
    st2(v_out + 4 * k + 2, vn23);
    st2(z_out + 2 * k, zn);
    st2(g_buf + 4 * k, tx01 - vn01);
    st2(g_buf + 4 * k + 2, tx23 - vn23);
    st2(y_buf + 2 * k, tu - zn);

    double2 vo01 = (iter == 0) ? ld2(v + 4 * k) : ld2(v_in + 4 * k);
    double2 vo23 = (iter == 0) ? ld2(v + 4 * k + 2) : ld2(v_in + 4 * k + 2);
    double2 zo = (iter == 0) ? ld2(z + 2 * k) : ld2(z_in + 2 * k);
    max_px = vmax2(max_px, vmax2(vabs2(x01 - vn01), vabs2(x23 - vn23)));
    max_pu = vmax2(max_pu, vabs2(uk - zn));
    max_dx = vmax2(max_dx, vmax2(vabs2(vo01 - vn01), vabs2(vo23 - vn23)));
    max_du = vmax2(max_du, vabs2(zo - zn));

    x01 = x01_n;
    x23 = x23_n;
  }

  st2(result_x + 76, x01);
  st2(result_x + 78, x23);
  double2 tx01_19 = x01 + ld2(g_buf + 76);
  double2 tx23_19 = x23 + ld2(g_buf + 78);
  double2 vn01_19 = clamp_x(tx01_19);
  double2 vn23_19 = clamp_x(tx23_19);
  st2(v_out + 76, vn01_19);
  st2(v_out + 78, vn23_19);
  st2(g_buf + 76, tx01_19 - vn01_19);
  st2(g_buf + 78, tx23_19 - vn23_19);

  double2 vo01_19 = (iter == 0) ? ld2(v + 76) : ld2(v_in + 76);
  double2 vo23_19 = (iter == 0) ? ld2(v + 78) : ld2(v_in + 78);
  max_px = vmax2(max_px, vmax2(vabs2(x01 - vn01_19), vabs2(x23 - vn23_19)));
  max_dx = vmax2(max_dx, vmax2(vabs2(vo01_19 - vn01_19), vabs2(vo23_19 - vn23_19)));

  double acc_px = __builtin_elementwise_maximum(max_px[0], max_px[1]);
  double acc_pu = __builtin_elementwise_maximum(max_pu[0], max_pu[1]);
  double acc_dx = __builtin_elementwise_maximum(max_dx[0], max_dx[1]);
  double acc_du = __builtin_elementwise_maximum(max_du[0], max_du[1]);

  bool done = (acc_px < 0.01) && (acc_pu < 0.01) && ((100.0 * acc_dx) < 0.01) && ((100.0 * acc_du) < 0.01);
  if (!done && iter < 499) return 0;

  if (done) {
    const double* vs = (iter == 0) ? v : v_in;
    const double* zs = (iter == 0) ? z : z_in;
    for (int i = 0; i < 80; i += 2) st2(next_v + i, ld2(vs + i));
    for (int i = 0; i < 38; i += 2) st2(next_z + i, ld2(zs + i));
    status[0] = 0;
    info_iter[0] = iter + 1;
  } else {
    for (int i = 0; i < 80; i += 2) st2(next_v + i, ld2(v_out + i));
    for (int i = 0; i < 38; i += 2) st2(next_z + i, ld2(z_out + i));
    status[0] = 2;
    info_iter[0] = 500;
  }
  for (int i = 0; i < 80; i += 2) {
    st2(next_vnew + i, ld2(v_out + i));
    st2(next_g + i, ld2(g_buf + i));
  }
  for (int i = 0; i < 38; i += 2) {
    st2(next_znew + i, ld2(z_out + i));
    st2(next_y + i, ld2(y_buf + i));
  }
  return 1;
}

static inline void SCALY_KERNEL_safety_filter_nx4_N20_solve(
    const double* v, const double* z, const double* vnew, const double* znew,
    const double* g, const double* y, const double* x0, const double* xref,
    const double* uref, int32_t* status, double* next_v, double* next_z,
    double* next_vnew, double* next_znew, double* next_g, double* next_y,
    double* result_x, double* result_u, int32_t* info_iter) {
  SCALY_ALIGNAS(64) double g_buf[80];
  SCALY_ALIGNAS(64) double y_buf[38];
  SCALY_ALIGNAS(64) double s1_buf[38];
  SCALY_ALIGNAS(64) double qref_buf[76];
  SCALY_ALIGNAS(64) double v_buf[2][80];
  SCALY_ALIGNAS(64) double z_buf[2][38];
  SCALY_ALIGNAS(64) double d_buf[38];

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
    st2(qref_buf + 4 * k, -(ld2(xref + 4 * k) * c_100));
    st2(qref_buf + 4 * k + 2, -(ld2(xref + 4 * k + 2) * c_100));
    st2(g_buf + 4 * k, ld2(g + 4 * k));
    st2(g_buf + 4 * k + 2, ld2(g + 4 * k + 2));
    st2(y_buf + 2 * k, ld2(y + 2 * k));
    st2(s1_buf + 2 * k, -(ld2(uref + 2 * k) * c_200));
    st2(v_buf[0] + 4 * k, ld2(vnew + 4 * k));
    st2(v_buf[0] + 4 * k + 2, ld2(vnew + 4 * k + 2));
    st2(z_buf[0] + 2 * k, ld2(znew + 2 * k));
  }
  st2(g_buf + 76, ld2(g + 76));
  st2(g_buf + 78, ld2(g + 78));
  st2(v_buf[0] + 76, ld2(vnew + 76));
  st2(v_buf[0] + 78, ld2(vnew + 78));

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

  double2 p01 = s2_01 - (c_100 * (ld2(v_buf[0] + 76) - ld2(g_buf + 76)));
  double2 p23 = s2_23 - (c_100 * (ld2(v_buf[0] + 78) - ld2(g_buf + 78)));
  int cur = 0;

  for (int iter = 0; iter < 500; ++iter) {
    const double* __restrict__ v_in = v_buf[cur];
    const double* __restrict__ z_in = z_buf[cur];
    double* __restrict__ v_out = v_buf[cur ^ 1];
    double* __restrict__ z_out = z_buf[cur ^ 1];

#pragma clang loop unroll_count(2)
    for (int k = 18; k >= 1; --k) {
      double2 q01 = ld2(qref_buf + 4 * k) - (c_100 * (ld2(v_in + 4 * k) - ld2(g_buf + 4 * k)));
      double2 q23 = ld2(qref_buf + 4 * k + 2) - (c_100 * (ld2(v_in + 4 * k + 2) - ld2(g_buf + 4 * k + 2)));
      double2 r01 = ld2(s1_buf + 2 * k) - (c_100 * (ld2(z_in + 2 * k) - ld2(y_buf + 2 * k)));
      double2 p01_n = ((q01 + ((c_a00 * p01) + (c_a01 * p23))) - (c_k0 * r01));
      double2 p23_n = ((q23 + ((c_a10 * p01) + (c_a11 * p23))) - (c_k1 * r01));
      st2(d_buf + 2 * k, (c_quu * (((c_b0 * p01) + (c_b1 * p23)) + r01)));
      p01 = p01_n;
      p23 = p23_n;
    }
    double2 r0_01 = ld2(s1_buf) - (c_100 * (ld2(z_in) - ld2(y_buf)));
    double2 d0_reg = (c_quu * (((c_b0 * p01) + (c_b1 * p23)) + r0_01));

    double2 u0 = ((-((c_k0 * x0_01) + (c_k1 * x0_23))) - d0_reg);
    double2 x01 = ((x0_01 + (c_b1 * x0_23)) + (c_b0 * u0));
    double2 x23 = (x0_23 + (c_b1 * u0));

    double2 tx01_0 = x0_01 + ld2(g_buf);
    double2 vn01_0 = clamp_x(tx01_0);
    st2(v_out, vn01_0);
    st2(g_buf, tx01_0 - vn01_0);
    double2 tx23_0 = x0_23 + ld2(g_buf + 2);
    double2 vn23_0 = clamp_x(tx23_0);
    st2(v_out + 2, vn23_0);
    st2(g_buf + 2, tx23_0 - vn23_0);
    double2 tu0 = u0 + ld2(y_buf);
    double2 zn0 = clamp_u(tu0);
    st2(z_out, zn0);
    st2(y_buf, tu0 - zn0);

    double2 vo01_0 = (iter == 0) ? ld2(v) : ld2(v_in);
    double2 zo0_0 = (iter == 0) ? ld2(z) : ld2(z_in);
    double2 px0 = vabs2(x0_01 - vn01_0);
    double2 pu0 = vabs2(u0 - zn0);
    double2 dx0 = c_100 * vabs2(vo01_0 - vn01_0);
    double2 du0 = c_100 * vabs2(zo0_0 - zn0);
    bool probe_ok =
        (px0[0] < 0.01) && (pu0[0] < 0.01) && (dx0[0] < 0.01) && (du0[0] < 0.01) &&
        (px0[1] < 0.01) && (pu0[1] < 0.01) && (dx0[1] < 0.01) && (du0[1] < 0.01);

    if (__builtin_expect(!probe_ok && iter < 499, 1)) {
#pragma clang loop unroll_count(2)
      for (int k = 1; k < 19; ++k) {
        double2 uk = ((-((c_k0 * x01) + (c_k1 * x23))) - ld2(d_buf + 2 * k));
        double2 tx01 = x01 + ld2(g_buf + 4 * k);
        double2 tx23 = x23 + ld2(g_buf + 4 * k + 2);
        double2 x01_n = ((x01 + (c_b1 * x23)) + (c_b0 * uk));
        double2 x23_n = (x23 + (c_b1 * uk));
        double2 vn01 = clamp_x(tx01);
        double2 vn23 = clamp_x(tx23);
        double2 tu = uk + ld2(y_buf + 2 * k);
        double2 zn = clamp_u(tu);
        st2(v_out + 4 * k, vn01);
        st2(v_out + 4 * k + 2, vn23);
        st2(z_out + 2 * k, zn);
        st2(g_buf + 4 * k, tx01 - vn01);
        st2(g_buf + 4 * k + 2, tx23 - vn23);
        st2(y_buf + 2 * k, tu - zn);
        x01 = x01_n;
        x23 = x23_n;
      }
      double2 tx01_19 = x01 + ld2(g_buf + 76);
      double2 tx23_19 = x23 + ld2(g_buf + 78);
      double2 vn01_19 = clamp_x(tx01_19);
      double2 vn23_19 = clamp_x(tx23_19);
      double2 g01_19 = tx01_19 - vn01_19;
      double2 g23_19 = tx23_19 - vn23_19;
      st2(v_out + 76, vn01_19);
      st2(v_out + 78, vn23_19);
      st2(g_buf + 76, g01_19);
      st2(g_buf + 78, g23_19);
      p01 = s2_01 - (c_100 * (vn01_19 - g01_19));
      p23 = s2_23 - (c_100 * (vn23_19 - g23_19));
      cur ^= 1;
      continue;
    }

    if (exact_slow_finish_soa(iter, x0_01, x0_23, x01, x23, u0, vn01_0, vn23_0, zn0, vo01_0, zo0_0,
                              v, z, d_buf, g_buf, y_buf, v_in, z_in, v_out, z_out, next_v, next_z,
                              next_vnew, next_znew, next_g, next_y, result_x, result_u, status, info_iter)) {
      return;
    }
    p01 = s2_01 - (c_100 * (ld2(v_out + 76) - ld2(g_buf + 76)));
    p23 = s2_23 - (c_100 * (ld2(v_out + 78) - ld2(g_buf + 78)));
    cur ^= 1;
  }
}
"""
  + TINY_ABI_TAIL
)


def build_piqp_ablation(
    orig_text: str,
    *,
    extrema: bool = True,
    triangle: bool = True,
    chol_share: bool = True,
    split: bool = True,
    steplen: bool = True,
    recovery: bool = True,
) -> str:
  text = orig_text

  # 0. Inject helper functions right after double2 typedef.
  text = replace_exact(
    text,
    "typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));\n",
    "typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));\n" + PIQP_HELPERS,
  )

  # 1. Region 2a: eval_A_xn_and_AT_xt_25_raw lines 528-547 (split i_3<7 + NEON 4-row vectorization).
  if split:
    text = replace_exact(text, PIQP_EVAL_A_PATCH_OLD, PIQP_EVAL_A_PATCH_NEW)

  # 2. Region 2b: kkt_solve_23_raw
  kkt_new = PIQP_KKT_SOLVE_NEW
  if not split:
    # Restore original unsplit RHS assembly (lines 1023-1072 of p-parent) + unsplit b<7 mask in recovery.
    orig_kkt_start = locate(orig_text, "static inline void kkt_solve_23_raw(")
    orig_rhs_start = orig_text.index("  for (long long i_4 = 0; i_4 < 64; ++i_4) {\n", orig_kkt_start)
    orig_rhs_end = orig_text.index("  for (long long i_5 = 0; i_5 < 6; ++i_5) {\n    s1[i_5] = 0.0;\n", orig_rhs_start)
    orig_rhs = orig_text[orig_rhs_start:orig_rhs_end]
    kkt_new = replace_exact(
      kkt_new,
      "  double s2[54];\n",
      "  double s2[54];\n"
      "  static const uint8_t k[64] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};\n"
      "  static const uint8_t k_2[6] = {1, 1, 1, 1, 0, 0};\n",
    )
    kkt_new = replace_span(
      kkt_new,
      "  /* 3. Split RHS assembly s0[0..63] into its 3 natural regions (eliminates ~70% dead dots, /6, %6). */\n",
      "  /* 4. Forward block triangular solve with 4-scalar local carries (no ring buffer). */\n",
      orig_rhs + "\n",
    )
    kkt_new = replace_exact(
      kkt_new,
      """    const double* x2 = (b < 7) ? (out0 + b * 6 + 12) : (out0 + 54);
    double2 a01 = {0.0, 0.0}, a23 = {0.0, 0.0};
    for (long long r = 0; r < 6; ++r) {
      double2 xv = ns_dup2(x1[r]);
      a01 = a01 + ns_ld2(ad + r * 4) * xv;
      a23 = a23 + ns_ld2(ad + r * 4 + 2) * xv;
    }
    double2 b01 = {0.0, 0.0}, b23 = {0.0, 0.0};
    for (long long r = 0; r < 4; ++r) {
      double2 xv = ns_dup2(x2[r]);""",
      """    uint8_t v_24 = (b < 7);
    long long v_26 = (b < 6 ? b : 6) * 6;
    double2 a01 = {0.0, 0.0}, a23 = {0.0, 0.0};
    for (long long r = 0; r < 6; ++r) {
      double2 xv = ns_dup2(x1[r]);
      a01 = a01 + ns_ld2(ad + r * 4) * xv;
      a23 = a23 + ns_ld2(ad + r * 4 + 2) * xv;
    }
    double2 b01 = {0.0, 0.0}, b23 = {0.0, 0.0};
    for (long long r = 0; r < 4; ++r) {
      double2 xv = ns_dup2((v_24 ? out0[r + v_26 + 12] : 0.0) + (v_24 ? 0.0 : out0[r + 54]));""",
    )
  if not recovery:
    # Restore original s0/s1 memory-accumulating direction recovery (lines 1308-1467 of p-parent).
    orig_rec_start = locate(orig_text, "  for (long long i_10_start = 0; i_10_start <= 4 - SCALY_WIDTH_2_2_2_2;")
    orig_rec_end = locate(orig_text, "\n\nstatic inline __attribute__((always_inline)) void lanes_20(")
    orig_rec = orig_text[orig_rec_start:orig_rec_end]
    kkt_new = replace_span(
      kkt_new,
      "  /* 7. Direction recovery for out1[0..43] and out2[0..59] with register-resident NEON accumulators. */\n",
      "\n}",
      orig_rec.rstrip("}") + "\n",
    )
    # Remove unused v6_2 variable if recovery was reverted
    kkt_new = replace_exact(kkt_new, "  const double2 v6_2 = ns_dup2(v_6);\n", "")

  text = replace_span(
    text,
    "static inline void kkt_solve_23_raw(",
    "\n\nstatic inline __attribute__((always_inline)) void lanes_20(",
    kkt_new,
  )

  # 3. Region 1: factor_kkt_21_raw
  fac_new = PIQP_FACTOR_KKT_HEAD_NEW
  if not triangle:
    # Restore full 6x6 (D0, D1) + separate diagonal pass + full 10x10 (D2) + separate diagonal pass
    # from p-parent lines 5264-5341 and 5564-5600, while keeping single 6x6 Cholesky, symmetric Schur, NEON L_B.
    orig_d01_start = locate(orig_text, "  for (long long i_3 = 0; i_3 < 6; ++i_3) {\n")
    orig_d01_end = locate(orig_text, "  for (long long i_15 = 0; i_15 < 4; ++i_15) {\n")
    orig_d01 = orig_text[orig_d01_start:orig_d01_end].replace("  double v_3 = s0[0];\n", "")
    fac_new = replace_exact(
      fac_new,
      "  double* s1 = (SCALY_W_f64 + 616);\n",
      "  double s0[36];\n"
      "  static const uint8_t k[36] = {1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1};\n"
      "  static const uint8_t k_2[100] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};\n"
      "  double* s1 = (SCALY_W_f64 + 616);\n",
    )
    fac_new = replace_span(
      fac_new,
      "  /* 2. Lower-triangle block assembly for block 0 (D0) directly into s3[0..35], folding +in_x_reg. */\n",
      "  /* 4. Block Cholesky (single pass: eliminates duplicate 6x6 Cholesky, symmetric 10-entry Schur carry,\n",
      orig_d01 + "\n",
    )
    orig_d2_start = locate(orig_text, "  for (long long i_27 = 0; i_27 < 10; ++i_27) {\n")
    orig_d2_end = locate(orig_text, "  for (long long i_loop_2 = 0; i_loop_2 < 1; ++i_loop_2) {\n")
    orig_d2 = orig_text[orig_d2_start:orig_d2_end]
    sch_fill = """  for (int si = 0; si < 36; ++si) s0[si] = 0.0;
  s0[0] = sch00;
  s0[6] = sch10; s0[7] = sch11;
  s0[12] = sch20; s0[13] = sch21; s0[14] = sch22;
  s0[18] = sch30; s0[19] = sch31; s0[20] = sch32; s0[21] = sch33;
"""
    fac_new = replace_span(
      fac_new,
      "  /* 5. Terminal 10x10 lower-triangle block assembly, folding +in_x_reg and subtracting Schur. */\n",
      "",
      sch_fill + orig_d2,
    ) if False else (
      fac_new[:locate(fac_new, "  /* 5. Terminal 10x10 lower-triangle block assembly, folding +in_x_reg and subtracting Schur. */\n")]
      + sch_fill
      + orig_d2
    )

  if not chol_share:
    # Put back the duplicated 6x6 Cholesky factorization (5 pivots + 15 divs + 30 MACs) between
    # PD check and factor/L_B solve, using a compiler memory barrier on s4[36] so Clang cannot CSE it
    # (matching p-parent's two-fill-split unshared Cholesky).
    old_chol = """    /* Single 6x6 Cholesky factorization (exact accumulation order matching lines 5378-5456). */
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
    ok = (ok && pd);"""
    dup_chol = """    /* Unshared duplicate 6x6 Cholesky (pass 1: PD check; barrier; pass 2: factor + L_B solve). */
    double s4[36];
    s4[0] = a00;
    s4[6] = a10; s4[7] = a11;
    s4[12] = a20; s4[13] = a21; s4[14] = a22;
    s4[18] = a30; s4[19] = a31; s4[20] = a32; s4[21] = a33;
    s4[24] = a40; s4[25] = a41; s4[26] = a42; s4[27] = a43; s4[28] = a44;
    s4[30] = a50; s4[31] = a51; s4[32] = a52; s4[33] = a53; s4[34] = a54; s4[35] = a55;
    {
      double p00 = sqrt(s4[0]);
      double p10 = s4[6] / p00;
      double pd11 = s4[7] - (0.0 + (p10 * p10));
      double p11 = sqrt(pd11);
      double p20 = s4[12] / p00;
      double p21 = (s4[13] - (0.0 + (p20 * p10))) / p11;
      double pd22 = s4[14] - ((0.0 + (p20 * p20)) + (p21 * p21));
      double p22 = sqrt(pd22);
      double p30 = s4[18] / p00;
      double p31 = (s4[19] - (0.0 + (p30 * p10))) / p11;
      double p32 = (s4[20] - ((0.0 + (p30 * p20)) + (p31 * p21))) / p22;
      double pd33 = s4[21] - (((0.0 + (p30 * p30)) + (p31 * p31)) + (p32 * p32));
      double p33 = sqrt(pd33);
      double p40 = s4[24] / p00;
      double p41 = (s4[25] - (0.0 + (p40 * p10))) / p11;
      double p42 = (s4[26] - ((0.0 + (p40 * p20)) + (p41 * p21))) / p22;
      double p43 = (s4[27] - (((0.0 + (p40 * p30)) + (p41 * p31)) + (p42 * p32))) / p33;
      double pd44 = s4[28] - ((((0.0 + (p40 * p40)) + (p41 * p41)) + (p42 * p42)) + (p43 * p43));
      double p44 = sqrt(pd44);
      double p50 = s4[30] / p00;
      double p51 = (s4[31] - (0.0 + (p50 * p10))) / p11;
      double p52 = (s4[32] - ((0.0 + (p50 * p20)) + (p51 * p21))) / p22;
      double p53 = (s4[33] - (((0.0 + (p50 * p30)) + (p51 * p31)) + (p52 * p32))) / p33;
      double p54 = (s4[34] - ((((0.0 + (p50 * p40)) + (p51 * p41)) + (p52 * p42)) + (p53 * p43))) / p44;
      double pd55 = s4[35] - (((((0.0 + (p50 * p50)) + (p51 * p51)) + (p52 * p52)) + (p53 * p53)) + (p54 * p54));
      int32_t pd = ((2.2204460492503131e-16 * fabs(s4[0])) < s4[0])
                && ((2.2204460492503131e-16 * fabs(s4[7])) < pd11)
                && ((2.2204460492503131e-16 * fabs(s4[14])) < pd22)
                && ((2.2204460492503131e-16 * fabs(s4[21])) < pd33)
                && ((2.2204460492503131e-16 * fabs(s4[28])) < pd44)
                && ((2.2204460492503131e-16 * fabs(s4[35])) < pd55);
      ok = (ok && pd);
    }
    __asm__ volatile("" : "+m"(s4) : : "memory");
    double l00 = sqrt(s4[0]);
    double l10 = s4[6] / l00;
    double l11 = sqrt(s4[7] - (0.0 + (l10 * l10)));
    double l20 = s4[12] / l00;
    double l21 = (s4[13] - (0.0 + (l20 * l10))) / l11;
    double l22 = sqrt(s4[14] - ((0.0 + (l20 * l20)) + (l21 * l21)));
    double l30 = s4[18] / l00;
    double l31 = (s4[19] - (0.0 + (l30 * l10))) / l11;
    double l32 = (s4[20] - ((0.0 + (l30 * l20)) + (l31 * l21))) / l22;
    double l33 = sqrt(s4[21] - (((0.0 + (l30 * l30)) + (l31 * l31)) + (l32 * l32)));
    double l40 = s4[24] / l00;
    double l41 = (s4[25] - (0.0 + (l40 * l10))) / l11;
    double l42 = (s4[26] - ((0.0 + (l40 * l20)) + (l41 * l21))) / l22;
    double l43 = (s4[27] - (((0.0 + (l40 * l30)) + (l41 * l31)) + (l42 * l32))) / l33;
    double l44 = sqrt(s4[28] - ((((0.0 + (l40 * l40)) + (l41 * l41)) + (l42 * l42)) + (l43 * l43)));
    double l50 = s4[30] / l00;
    double l51 = (s4[31] - (0.0 + (l50 * l10))) / l11;
    double l52 = (s4[32] - ((0.0 + (l50 * l20)) + (l51 * l21))) / l22;
    double l53 = (s4[33] - (((0.0 + (l50 * l30)) + (l51 * l31)) + (l52 * l32))) / l33;
    double l54 = (s4[34] - ((((0.0 + (l50 * l40)) + (l51 * l41)) + (l52 * l42)) + (l53 * l43))) / l44;
    double l55 = sqrt(s4[35] - (((((0.0 + (l50 * l50)) + (l51 * l51)) + (l52 * l52)) + (l53 * l53)) + (l54 * l54)));"""
    fac_new = replace_exact(fac_new, old_chol, dup_chol)

  text = replace_span(
    text,
    "static inline void factor_kkt_21_raw(",
    "  for (long long i_loop_2 = 0; i_loop_2 < 1; ++i_loop_2) {\n",
    fac_new,
  )

  # 4. Region 3a: Step-length minima (4 pairs -> guarded NEON helper).
  if steplen:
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

  # 5-7. Regions 3b, 3c, 3d: extrema loops
  if extrema:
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
        m.group("ind"), m.group("acc"), m.group("extra"), m.group("r"), m.group("n"), m.group("v"), m.group("expr"),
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
    assert n_bmin >= 10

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
    assert n_bmax >= 2

  return text


PIQP2_STEP_HELPER = """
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

/* Bit-exact step-length minimum over two length-60 arrays, clamped to 1.0 and scaled by 0.99.
 * Fixes the round-6 signed-zero tie counterexample (acc == 0.0 -> exact_scalar), uses exact
 * neg_acc = -acc, and guards each lane inside a flagged 4-element group (70 fdivs vs 340/2724). */
static __attribute__((noinline)) double ns_step_alpha_pair(
    const double* __restrict__ s0, const double* __restrict__ ds0,
    const double* __restrict__ s1, const double* __restrict__ ds1) {
  double acc = 1.0;
  double neg_acc = -1.0;
  const double* ss[2] = {s0, s1};
  const double* dss[2] = {ds0, ds1};
  for (int p = 0; p < 2; ++p) {
    const double* sp = ss[p];
    const double* dp = dss[p];
#if defined(__aarch64__)
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vneg = vdupq_n_f64(neg_acc);
#pragma clang loop unroll(disable)
    for (int r = 0; r < 60; r += 4) {
      float64x2_t dv0 = vld1q_f64(dp + r);
      float64x2_t dv1 = vld1q_f64(dp + r + 2);
      float64x2_t sv0 = vld1q_f64(sp + r);
      float64x2_t sv1 = vld1q_f64(sp + r + 2);
      uint64x2_t need0 = vbicq_u64(vcltq_f64(dv0, vzero), vcgtq_f64(sv0, vmulq_f64(dv0, vneg)));
      uint64x2_t need1 = vbicq_u64(vcltq_f64(dv1, vzero), vcgtq_f64(sv1, vmulq_f64(dv1, vneg)));
      uint64x2_t any = vorrq_u64(need0, need1);
      if (__builtin_expect((vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) != 0, 0)) {
        for (int lane = 0; lane < 4; ++lane) {
          double d = dp[r + lane];
          double s = sp[r + lane];
          if (d < 0.0 && !(s > d * neg_acc)) {
            double cand = -(s / d);
            if (__builtin_expect(cand != cand, 0)) goto exact_scalar;
            if (cand < acc) {
              acc = cand;
              neg_acc = (acc > 0.0) ? (-acc) : 0.0;
              vneg = vdupq_n_f64(neg_acc);
            }
          }
        }
      }
    }
#else
    goto exact_scalar;
#endif
  }
  if (__builtin_expect(acc == 0.0, 0)) goto exact_scalar;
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


def build_ns_piqp2(orig_text: str) -> str:
  # Start from full ns-piqp bundle, then apply exactness fixes, p-guard, L1I shrinkage,
  # fused length-60 sweeps, hoisted cert carry, and register-resident eval_G.
  text = build_piqp_ablation(orig_text)

  # 1. Replace ns_step_alpha_pair with bit-exact fixed version (signed-zero fallback + inner lane guard).
  text = replace_exact(text, PIQP_HELPERS, PIQP2_STEP_HELPER)

  # 2. Add cold NaN-replay to every vectorized fabs-max loop so returned norms preserve exact
  #    first-NaN payload and sNaN bits.
  fabs_vec_pat = re.compile(
    r"(?P<ind>[ ]+)double (?P<acc>acc_\d+) = \(\(double\)\(-INFINITY\)\);\n"
    r"(?P<extra>(?:(?P=ind)double v_\d+ = [^\n]+;\n)?)"
    r"#pragma clang loop vectorize\(enable\) interleave_count\(2\) unroll\(disable\)\n"
    r"(?P=ind)for \(long long (?P<r>r_\d+) = 0; (?P=r) < (?P<n>\d+); \+\+(?P=r)\) \{\n"
    r"(?P=ind)  double (?P<v>v\d+) = fabs\((?P<expr>[^\n]+)\);\n"
    r"(?P=ind)  (?P=acc) = __builtin_elementwise_maximum\((?P=acc), (?P=v)\);\n"
    r"(?P=ind)\}"
  )

  def _add_nan_replay(m: re.Match[str]) -> str:
    ind, acc, extra, r, n, v, expr = (
      m.group("ind"), m.group("acc"), m.group("extra"), m.group("r"), m.group("n"), m.group("v"), m.group("expr"),
    )
    return (
      f"{m.group(0)}\n"
      f"{ind}if (__builtin_expect({acc} != {acc}, 0)) {{\n"
      f"{ind}  {acc} = ((double)(-INFINITY));\n"
      f"#pragma clang loop unroll(disable)\n"
      f"{ind}  for (long long {r} = 0; {r} < {n}; ++{r}) {{\n"
      f"{ind}    double {v} = fabs({expr});\n"
      f"{ind}    {acc} = ((({acc} != {acc}) || ({v} < {acc})) ? {acc} : {v});\n"
      f"{ind}  }}\n"
      f"{ind}}}"
    )

  text, n_rep = fabs_vec_pat.subn(_add_nan_replay, text)
  assert n_rep >= 58, f"expected >= 58 fabs-max loops for NaN replay, got {n_rep}"

  # 3. Outline cold functions with __attribute__((noinline)) so SCALY_KERNEL hot loop shrinks toward 32 KB L1I.
  for fn in (
    "first_factorization_no_22_2_raw",
    "first_factorization_yes_27_2_raw",
    "numerics_yes_30_2_raw",
    "solve_refine_4_raw",
  ):
    text = replace_exact(text, f"static inline void {fn}(", f"static __attribute__((noinline)) void {fn}(")

  # 4. Register-resident NEON accumulators for eval_G_xn_and_GT_xt_26_raw out0 (lines 284-339).
  eval_g_old_start = locate(text, "static inline void eval_G_xn_and_GT_xt_26_raw(")
  eval_g_old_end = text.index("  for (long long i_8_start = 0; i_8_start <= 10 - SCALY_WIDTH_2_2_2_2;", eval_g_old_start)
  eval_g_new = """static inline void eval_G_xn_and_GT_xt_26_raw(const double* in_GT_D0, const double* in_GT_D1, const double* in_GT_D2, const double* in_xn, const double* in_xt, double* out0, double* out1) {
  {
    double2 a0 = {0.0, 0.0}, a1 = {0.0, 0.0}, a2 = {0.0, 0.0};
    for (long long r = 0; r < 10; ++r) {
      double2 xv = ns_dup2(in_xn[54 + r]);
      a0 = a0 + ns_ld2(in_GT_D2 + r * 6 + 0) * xv;
      a1 = a1 + ns_ld2(in_GT_D2 + r * 6 + 2) * xv;
      a2 = a2 + ns_ld2(in_GT_D2 + r * 6 + 4) * xv;
    }
    ns_st2(out0 + 54, a0);
    ns_st2(out0 + 56, a1);
    ns_st2(out0 + 58, a2);
  }
  for (long long b = 0; b < 8; ++b) {
    const double* gd = in_GT_D1 + b * 36;
    const double* xv0 = in_xn + b * 6 + 6;
    double2 a0 = {0.0, 0.0}, a1 = {0.0, 0.0}, a2 = {0.0, 0.0};
    for (long long r = 0; r < 6; ++r) {
      double2 xv = ns_dup2(xv0[r]);
      a0 = a0 + ns_ld2(gd + r * 6 + 0) * xv;
      a1 = a1 + ns_ld2(gd + r * 6 + 2) * xv;
      a2 = a2 + ns_ld2(gd + r * 6 + 4) * xv;
    }
    long long off = b * 6 + 6;
    ns_st2(out0 + off + 0, a0);
    ns_st2(out0 + off + 2, a1);
    ns_st2(out0 + off + 4, a2);
  }
  {
    double2 a0 = {0.0, 0.0}, a1 = {0.0, 0.0}, a2 = {0.0, 0.0};
    for (long long r = 0; r < 6; ++r) {
      double2 xv = ns_dup2(in_xn[r]);
      a0 = a0 + ns_ld2(in_GT_D0 + r * 6 + 0) * xv;
      a1 = a1 + ns_ld2(in_GT_D0 + r * 6 + 2) * xv;
      a2 = a2 + ns_ld2(in_GT_D0 + r * 6 + 4) * xv;
    }
    ns_st2(out0 + 0, a0);
    ns_st2(out0 + 2, a1);
    ns_st2(out0 + 4, a2);
  }
"""
  text = text[:eval_g_old_start] + eval_g_new + text[eval_g_old_end:]

  # 5. Fuse consecutive length-60 sweeps in numerics_no_29_2_raw (5 sweeps: pre/post KKT solve 1 & 2 + state update).
  # Sweep 1 (pre-KKT-solve #1): L4284..L4372
  s1_start = "  double v_32 = t_2037_2[0];\n  for (long long i_256_start = 0;"
  s1_end = "  kkt_solve_23_raw(t_2050_2, t_2051_2, t_2052_2, t_2053_2, t_2054_2, t_2071_2, t_2072_2, t_2073_2, t_2074_2, t_2075_2, t_2076_2, t_2077_2, t_2078_2, t_2079_2, t_2080_2, t_2081_2, t_1998_2, t_1999_2, s11,"
  s1_new = """  double v_32 = t_2037_2[0];
  double v_33 = t_1967_2[0];
  int32_t v_34 = t_1988_2[0];
  uint8_t v_35 = (0 < v_34);
  double v_36 = t_1966_2[0];
  {
    const double2 one2 = ns_dup2(1.0);
    const double2 v32_2 = ns_dup2(v_32);
    const double2 v33_2 = ns_dup2(v_33);
    const double2 v36_2 = ns_dup2(v_36);
#pragma clang loop unroll(disable)
    for (long long i = 0; i < 60; i += 2) {
      double2 x_s0 = one2 / ((ns_ld2(t_2042_2 + i) * ns_ld2(t_2038_2 + i)) + v32_2);
      double2 x_s1 = one2 / ((ns_ld2(t_2043_2 + i) * ns_ld2(t_2039_2 + i)) + v32_2);
      ns_st2(s0 + i, x_s0);
      ns_st2(s1 + i, x_s1);
      double2 t2000;
      if (v_35) {
        t2000 = ns_ld2(t_1994_2 + i) - (v33_2 * (ns_ld2(t_2020_2 + i) - ns_ld2(t_1956_2 + i)));
        ns_st2(t_2000_2 + i, t2000);
      } else {
        t2000 = ns_ld2(t_2000_2 + i);
      }
      double2 x_s3 = ns_ld2(t_1960_2 + i) * ns_ld2(t_1956_2 + i);
      ns_st2(s3 + i, x_s3);
      double2 x_s4 = t2000 + (ns_ld2(t_2042_2 + i) * x_s3);
      double2 t2001;
      if (v_35) {
        t2001 = ns_ld2(t_1995_2 + i) - (v33_2 * (ns_ld2(t_2021_2 + i) - ns_ld2(t_1957_2 + i)));
        ns_st2(t_2001_2 + i, t2001);
      } else {
        t2001 = ns_ld2(t_2001_2 + i);
      }
      double2 x_s6 = ns_ld2(t_1961_2 + i) * ns_ld2(t_1957_2 + i);
      ns_st2(s6 + i, x_s6);
      double2 x_s7 = t2001 + (ns_ld2(t_2043_2 + i) * x_s6);
      ns_st2(s8 + i, (x_s0 * x_s1) * (x_s4 + x_s7));
      ns_st2(s11 + i, (((x_s1 * x_s7) - (x_s0 * x_s4)) * ns_ld2(t_2047_2 + i)));
    }
    if (v_35) {
#pragma clang loop unroll(disable)
      for (long long i = 0; i < 64; i += 2) {
        ns_st2(t_1998_2 + i, ns_ld2(t_1992_2 + i) - (v36_2 * (ns_ld2(t_1954_2 + i) - ns_ld2(t_2018_2 + i))));
      }
#pragma clang loop unroll(disable)
      for (long long i = 0; i < 44; i += 2) {
        ns_st2(t_1999_2 + i, ns_ld2(t_1993_2 + i) - (v33_2 * (ns_ld2(t_2019_2 + i) - ns_ld2(t_1955_2 + i))));
      }
    }
  }
"""
  text = replace_span(text, s1_start, s1_end, s1_new)

  # Sweep 2 (post-KKT-solve #1): L4379..L4442 -> 1 fused length-60 loop + 2 step_alpha_pair calls
  s2_start = "  for (long long i_286_start = 0; i_286_start <= 60 - SCALY_WIDTH_2_2_2_2;"
  s2_end = "  double acc_132 = 0.0;\n"
  s2_new = """  {
#pragma clang loop unroll(disable)
    for (long long i = 0; i < 60; i += 2) {
      double2 t2047 = ns_ld2(t_2047_2 + i);
      double2 x_s8  = ns_ld2(s8 + i);
      double2 x_s14 = ns_ld2(s14 + i);
      double2 x_s4  = t2047 * (x_s8 - (ns_ld2(s1 + i) * x_s14));
      double2 x_s7  = ns_ld2(t_2043_2 + i) * ((ns_ld2(t_2039_2 + i) * x_s4) - ns_ld2(s6 + i));
      double2 x_s11 = t2047 * (x_s8 + (ns_ld2(s0 + i) * x_s14));
      double2 x_s8n = ns_ld2(t_2042_2 + i) * ((ns_ld2(t_2038_2 + i) * x_s11) - ns_ld2(s3 + i));
      ns_st2(s7 + i, x_s7);
      ns_st2(s8 + i, x_s8n);
      ns_st2(s12 + i, -x_s4);
      ns_st2(s4 + i, -x_s11);
    }
  }
  s17[0] = ns_step_alpha_pair(t_1961_2, s7, t_1960_2, s8);
  s18[0] = ns_step_alpha_pair(t_1957_2, s12, t_1956_2, s4);
"""
  text = replace_span(text, s2_start, s2_end, s2_new)

  # Sweep 3 (pre-KKT-solve #2): L4472..L4508
  s3_start = "  double v_46 = s17[0];\n  for (long long i_292_start = 0;"
  s3_end = "  kkt_solve_23_raw(t_2050_2, t_2051_2, t_2052_2, t_2053_2, t_2054_2, t_2071_2, t_2072_2, t_2073_2, t_2074_2, t_2075_2, t_2076_2, t_2077_2, t_2078_2, t_2079_2, t_2080_2, t_2081_2, t_1998_2, t_1999_2, s7,"
  s3_new = """  double v_46 = s17[0];
  {
    const double2 v46_2 = ns_dup2(v_46);
#pragma clang loop unroll(disable)
    for (long long i = 0; i < 60; i += 2) {
      double2 t2005 = (v46_2 - (ns_ld2(s7 + i) * ns_ld2(s12 + i))) - ns_ld2(s6 + i);
      double2 t2004 = (v46_2 - (ns_ld2(s8 + i) * ns_ld2(s4 + i))) - ns_ld2(s3 + i);
      ns_st2(t_2005_2 + i, t2005);
      ns_st2(t_2004_2 + i, t2004);
      double2 x_s3 = ns_ld2(t_2000_2 + i) - (ns_ld2(t_2042_2 + i) * t2004);
      double2 x_s4 = ns_ld2(t_2001_2 + i) - (ns_ld2(t_2043_2 + i) * t2005);
      double2 x_s0 = ns_ld2(s0 + i);
      double2 x_s1 = ns_ld2(s1 + i);
      ns_st2(s6 + i, (x_s0 * x_s1) * (x_s3 + x_s4));
      ns_st2(s7 + i, (((x_s1 * x_s4) - (x_s0 * x_s3)) * ns_ld2(t_2047_2 + i)));
    }
  }
"""
  text = replace_span(text, s3_start, s3_end, s3_new)

  # Sweep 4 + Sweep 5 (post-KKT-solve #2 + state update): L4515..L4617
  s4_start = "  for (long long i_312_start = 0; i_312_start <= 60 - SCALY_WIDTH_2_2_2_2;"
  s4_end = "  eval_P_x_24_raw(t_2071_2, t_2072_2, t_2073_2, t_2087_2, s0);\n"
  s4_new = """  {
#pragma clang loop unroll(disable)
    for (long long i = 0; i < 60; i += 2) {
      double2 t2047 = ns_ld2(t_2047_2 + i);
      double2 x_s6  = ns_ld2(s6 + i);
      double2 t2048 = ns_ld2(t_2048_2 + i);
      double2 x_s3  = t2047 * (x_s6 - (ns_ld2(s1 + i) * t2048));
      double2 x_s1  = t2047 * (x_s6 + (ns_ld2(s0 + i) * t2048));
      ns_st2(t_2015_2 + i, ns_ld2(t_2043_2 + i) * (ns_ld2(t_2005_2 + i) + (ns_ld2(t_2039_2 + i) * x_s3)));
      ns_st2(t_2014_2 + i, ns_ld2(t_2042_2 + i) * (ns_ld2(t_2004_2 + i) + (ns_ld2(t_2038_2 + i) * x_s1)));
      ns_st2(t_2011_2 + i, -x_s3);
      ns_st2(t_2010_2 + i, -x_s1);
    }
  }
  t_1970_2[0] = ns_step_alpha_pair(t_1961_2, t_2015_2, t_1960_2, t_2014_2);
  t_1971_2[0] = ns_step_alpha_pair(t_1957_2, t_2011_2, t_1956_2, t_2010_2);
  {
    const double2 v54_2 = ns_dup2(t_1970_2[0]);
    const double2 v55_2 = ns_dup2(t_1971_2[0]);
#pragma clang loop unroll(disable)
    for (long long i = 0; i < 64; i += 2) {
      ns_st2(t_2087_2 + i, ns_ld2(t_1954_2 + i) + (v54_2 * ns_ld2(t_2008_2 + i)));
    }
#pragma clang loop unroll(disable)
    for (long long i = 0; i < 44; i += 2) {
      ns_st2(t_2088_2 + i, ns_ld2(t_1955_2 + i) + (v55_2 * ns_ld2(t_2009_2 + i)));
    }
#pragma clang loop unroll(disable)
    for (long long i = 0; i < 60; i += 2) {
      ns_st2(t_2089_2 + i, ns_ld2(t_1956_2 + i) + (v55_2 * ns_ld2(t_2010_2 + i)));
      ns_st2(t_2090_2 + i, ns_ld2(t_1957_2 + i) + (v55_2 * ns_ld2(t_2011_2 + i)));
      ns_st2(t_1960_2 + i, ns_ld2(t_1960_2 + i) + (v54_2 * ns_ld2(t_2014_2 + i)));
      ns_st2(t_1961_2 + i, ns_ld2(t_1961_2 + i) + (v54_2 * ns_ld2(t_2015_2 + i)));
    }
  }
"""
  text = replace_span(text, s4_start, s4_end, s4_new)

  # 6. Certificate guard (p-guard) + hoisted cert carry copies (lines 7463-7478) + hoisted v456 in lanes_146..149.
  from textwrap import indent as _indent
  cert_start = "    for (long long i_205_start = 0;"
  piqp_stop = "    uint8_t v456 = "
  cert_end = "    s118[0] = v455;\n"
  c_pos = locate(text, cert_start)
  s_pos = locate(text, piqp_stop)
  head, body, tail = text[:c_pos], text[c_pos:s_pos], text[s_pos:]
  dual_res = "    double v452 = info_dual_res[0];\n"
  solved, rest = tail.split("\n", 1)
  body = replace_exact(body, dual_res, "")
  assert body.endswith(cert_end)
  primal_stall = "((0.94999999999999996 * info_prev_primal_res[0]) <= info_primal_res[0])"
  dual_stall = "((0.94999999999999996 * info_prev_dual_res[0]) <= v452)"
  text = (
    head
    + dual_res
    + solved
    + "\n"
    + f"    uint8_t primal_stalled = {primal_stall};\n"
    + f"    uint8_t dual_stalled = {dual_stall};\n"
    + "    if (__builtin_expect(!v456 && 0 < info_iter[0] && (primal_stalled || dual_stalled), 0)) {\n"
    + _indent(body, "  ")
    + "    } else {\n      s22[0] = 0;\n      s118[0] = 0;\n    }\n"
    + "    uint8_t v453 = s22[0];\n    uint8_t v455 = s118[0];\n"
    + rest
  )

  # Hoist cert carry copy conditions at lines 7463-7478 (eliminates 4 scalar branchy loops / iter).
  carry_old = """    for (long long i_209 = 0; i_209 < 64; ++i_209) {
      double v460 = s34[(((i_loop_3 % 2) * 64) + i_209)];
      s34[((((i_loop_3 + 1) % 2) * 64) + i_209)] = (((!((((info_primal_res[0] < 1e-08) || (info_primal_res_rel[0] < 1.0000000000000001e-09)) && ((info_dual_res[0] < 1e-08) || (info_dual_res_rel[0] < 1.0000000000000001e-09))) && ((info_duality_gap[0] < 1e-08) || (info_duality_gap_rel[0] < 1.0000000000000001e-09)))) && (0 < info_iter[0])) ? (s118[0] ? (s89[i_209] / s29[0]) : v460) : v460);
    }
    for (long long i_210 = 0; i_210 < 44; ++i_210) {
      double v461 = s35[(((i_loop_3 % 2) * 44) + i_210)];
      s35[((((i_loop_3 + 1) % 2) * 44) + i_210)] = (((!((((info_primal_res[0] < 1e-08) || (info_primal_res_rel[0] < 1.0000000000000001e-09)) && ((info_dual_res[0] < 1e-08) || (info_dual_res_rel[0] < 1.0000000000000001e-09))) && ((info_duality_gap[0] < 1e-08) || (info_duality_gap_rel[0] < 1.0000000000000001e-09)))) && (0 < info_iter[0])) ? (s22[0] ? (s90[i_210] / s14[0]) : v461) : v461);
    }
    for (long long i_211 = 0; i_211 < 60; ++i_211) {
      double v462 = s1[(((i_loop_3 % 2) * 60) + i_211)];
      s1[((((i_loop_3 + 1) % 2) * 60) + i_211)] = (((!((((info_primal_res[0] < 1e-08) || (info_primal_res_rel[0] < 1.0000000000000001e-09)) && ((info_dual_res[0] < 1e-08) || (info_dual_res_rel[0] < 1.0000000000000001e-09))) && ((info_duality_gap[0] < 1e-08) || (info_duality_gap_rel[0] < 1.0000000000000001e-09)))) && (0 < info_iter[0])) ? (s22[0] ? (s91[i_211] / s14[0]) : v462) : v462);
    }
    for (long long i_212 = 0; i_212 < 60; ++i_212) {
      double v463 = s2[(((i_loop_3 % 2) * 60) + i_212)];
      s2[((((i_loop_3 + 1) % 2) * 60) + i_212)] = (((!((((info_primal_res[0] < 1e-08) || (info_primal_res_rel[0] < 1.0000000000000001e-09)) && ((info_dual_res[0] < 1e-08) || (info_dual_res_rel[0] < 1.0000000000000001e-09))) && ((info_duality_gap[0] < 1e-08) || (info_duality_gap_rel[0] < 1.0000000000000001e-09)))) && (0 < info_iter[0])) ? (s22[0] ? (s92[i_212] / s14[0]) : v463) : v463);
    }"""
  carry_new = """    {
      long long cur_s = i_loop_3 % 2;
      long long nxt_s = (i_loop_3 + 1) % 2;
      if (__builtin_expect((!v456) && (0 < info_iter[0]) && v455, 0)) {
        double inv_d = s29[0];
        for (long long i = 0; i < 64; ++i) s34[nxt_s * 64 + i] = s89[i] / inv_d;
      } else {
#pragma clang loop unroll(disable)
        for (long long i = 0; i < 64; i += 2) ns_st2(s34 + nxt_s * 64 + i, ns_ld2(s34 + cur_s * 64 + i));
      }
      if (__builtin_expect((!v456) && (0 < info_iter[0]) && v453, 0)) {
        double inv_p = s14[0];
        for (long long i = 0; i < 44; ++i) s35[nxt_s * 44 + i] = s90[i] / inv_p;
        for (long long i = 0; i < 60; ++i) s1[nxt_s * 60 + i] = s91[i] / inv_p;
        for (long long i = 0; i < 60; ++i) s2[nxt_s * 60 + i] = s92[i] / inv_p;
      } else {
#pragma clang loop unroll(disable)
        for (long long i = 0; i < 44; i += 2) ns_st2(s35 + nxt_s * 44 + i, ns_ld2(s35 + cur_s * 44 + i));
#pragma clang loop unroll(disable)
        for (long long i = 0; i < 60; i += 2) {
          ns_st2(s1 + nxt_s * 60 + i, ns_ld2(s1 + cur_s * 60 + i));
          ns_st2(s2 + nxt_s * 60 + i, ns_ld2(s2 + cur_s * 60 + i));
        }
      }
    }"""
  text = replace_exact(text, carry_old, carry_new)

  # Hoist !v456 out of lanes_146..149 (L7560..L7583): 4 masked vector loops -> 1 if (!v456) compact copy!
  l146_start = "    for (long long i_219_start = 0; i_219_start <= 64 - SCALY_WIDTH_2_2_2_2;"
  l146_end = "    if ((!s119[0])) {\n"
  l146_new = """    if (!v456) {
#pragma clang loop unroll(disable)
      for (long long i = 0; i < 64; i += 2) ns_st2(s50 + i, ns_ld2(s16 + i));
#pragma clang loop unroll(disable)
      for (long long i = 0; i < 44; i += 2) ns_st2(s51 + i, ns_ld2(s12 + i));
#pragma clang loop unroll(disable)
      for (long long i = 0; i < 60; i += 2) {
        ns_st2(s54 + i, ns_ld2(s13 + i));
        ns_st2(s55 + i, ns_ld2(s15 + i));
      }
    }
"""
  text = replace_span(text, l146_start, l146_end, l146_new)

  # 7. Disable Clang's 4x-8x unrolling on remaining lanes_* loops to shrink SCALY_KERNEL toward 32 KB L1I.
  lanes_loop_pat = re.compile(
    r"(?P<ind>[ ]+)for \(long long (?P<iv>i_\w*_start) = 0; (?P=iv) <= (?P<n>\d+) - SCALY_WIDTH_2_2_2_2; (?P=iv) \+= SCALY_WIDTH_2_2_2_2\) \{"
  )
  text, n_unroll = lanes_loop_pat.subn(
    lambda m: f"#pragma clang loop unroll(disable)\n{m.group(0)}",
    text,
  )
  assert n_unroll >= 150, f"expected >= 150 lanes loops capped, got {n_unroll}"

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
  print(f"{name:22s} {sha256(text.encode()).hexdigest()}")


def main() -> None:
  tiny_variants = {
    "nsx-no-fuse-back": make_nsx_no_fuse_back,
    "nsx-no-fuse-fwd": lambda: TINY_NSX_NO_FUSE_FWD,
    "nsx-no-minmax": make_nsx_no_minmax,
    "nsx-no-skip": lambda: TINY_NSX_NO_SKIP,
    "nsx-no-swap": make_nsx_no_swap,
    "nsx-no-pack": lambda: TINY_NSX_NO_PACK,
    "nsx-no-unroll-cap": make_nsx_no_unroll_cap,
  }
  piqp_variants = {
    "nsp-no-extrema": lambda t: build_piqp_ablation(t, extrema=False),
    "nsp-no-triangle": lambda t: build_piqp_ablation(t, triangle=False),
    "nsp-no-chol-share": lambda t: build_piqp_ablation(t, chol_share=False),
    "nsp-no-split": lambda t: build_piqp_ablation(t, split=False),
    "nsp-no-steplen": lambda t: build_piqp_ablation(t, steplen=False),
    "nsp-no-recovery": lambda t: build_piqp_ablation(t, recovery=False),
    "ns-piqp2": build_ns_piqp2,
  }
  all_names = (*tiny_variants, *piqp_variants)
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("names", nargs="*", choices=all_names)
  args = parser.parse_args()
  for name in args.names or all_names:
    if name in tiny_variants:
      generate(name, "rule-b", TINY, TINY_C, content=tiny_variants[name]())
    else:
      generate(name, "pilot", PIQP, PIQP_C, transform=piqp_variants[name])


if __name__ == "__main__":
  main()
