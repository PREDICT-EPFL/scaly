// The KKT regions of PIQP's multistage backend on the oscillating masses, for any number of masses:
// hand-written C on dense blocks (ref, the algebra Scaly generates), hand-written C that uses the
// diagonal P, G^T and A^T coupling blocks (st), and BLASFEO as PIQP calls it (bf). One call of each
// region is timed in a loop, its data in cache.
//
//   cc -O3 -DMASSES=2 -DDATA='"data_M2.h"' -I<blasfeo>/include kernels.c <blasfeo>/lib/libblasfeo.a -lm
//
// Stage i < NS holds z_i = (x_i, u_i), NZ = 3M entries; the last holds (x_{T-1}, u_{T-1}, x_T), NL = 5M.
// Each stage block D_i is NZ x NZ, and B_i (NX x NZ) couples stage i to the first NX entries of i+1.
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <blasfeo.h>
#include DATA

enum { M = MASSES, T = 10, NX = 2 * M, NZ = 3 * M, NL = 5 * M, NS = T - 1, W = NZ + NX };
enum { N = NZ * NS + NL, P = NX * (T + 1), MC = NZ * (NS + 1) };
#define A64 __attribute__((aligned(64)))
#define NI __attribute__((noinline, noclone))
// -DNO_UNROLL leaves the loops of the factor and the substitutions to the compiler
#ifdef NO_UNROLL
#define UNROLL
#else
#define UNROLL _Pragma("GCC unroll 64")
#endif

static double delta[1], xreg[N], zreg[MC], zri[MC], rx[N], ry[P], rz[MC];

// block pointers and sizes of stage i
static inline int dim(int i) { return i < NS ? NZ : NL; }
static inline int pdim(int i) { return i ? NX : 2 * NX; }
static inline int yoff(int i) { return i ? NX * (i + 1) : 0; }
static inline const double* Pb(int i) { return i == NS ? P_D2 : i ? P_D1 + (i - 1) * NZ * NZ : P_D0; }
static inline const double* Qb(int i) { return i == NS ? AtA_D2 : i ? AtA_D1 + (i - 1) * NZ * NZ : AtA_D0; }
static inline const double* Eb(int i) { return i ? AtA_B1 + (i - 1) * NX * NZ : AtA_B0; }
static inline const double* Gb(int i) { return i == NS ? GT_D2 : i ? GT_D1 + (i - 1) * NZ * NZ : GT_D0; }
static inline const double* Ab(int i) { return i == NS ? AT_D2 : i ? AT_D1 + (i - 1) * NZ * NX : AT_D0; }
static inline const double* Bb(int i) { return i ? AT_B1 + (i - 1) * NX * NX : AT_B0; }

// assembled blocks: D_i full row-major (lower triangle meaningful), the last one apart; B_i = AtA_B_i / delta
static double A64 DA[NS * NZ * NZ], A64 DL[NL * NL], A64 BA[NS * NX * NZ];
static inline double* Dout(int i) { return i == NS ? DL : DA + i * NZ * NZ; }

// ---------- hand-written: U = L^T beside C^T, one NZ x W row-major panel [U | C^T] per stage, reciprocal pivots ----------
static double A64 U[NS * NZ * W], A64 R[NS * NZ], A64 UL[NL * NL], A64 RL[NL], A64 S[NX * NX];

NI void ref_assemble(int structured) {
  double di = 1.0 / delta[0];
  for (int k = 0; k < MC; k++) zri[k] = 1.0 / zreg[k];
  for (int i = 0; i <= NS; i++) {
    int d = dim(i);
    const double *G = Gb(i), *Pi = Pb(i), *Q = Qb(i), *z = zri + NZ * i;
    double* D = Dout(i);
    for (int r = 0; r < d; r++)
      for (int c = 0; c <= r; c++) D[r * d + c] = di * Q[r * d + c];
    if (structured) {
      for (int r = 0; r < NZ; r++) D[r * d + r] += Pi[r * d + r] + G[r * NZ + r] * G[r * NZ + r] * z[r];
      for (int r = NZ; r < d; r++) D[r * d + r] += Pi[r * d + r];
    } else {
      for (int r = 0; r < d; r++) {
        double g[NZ];
        for (int k = 0; k < NZ; k++) g[k] = G[r * NZ + k] * z[k];
        for (int c = 0; c <= r; c++) {
          double a = 0;
          for (int k = 0; k < NZ; k++) a += g[k] * G[c * NZ + k];
          D[r * d + c] += Pi[r * d + c] + a;
        }
      }
    }
    for (int r = 0; r < d; r++) D[r * d + r] += xreg[NZ * i + r];
    if (i < NS)
      for (int k = 0; k < NX * NZ; k++) BA[i * NX * NZ + k] = di * Eb(i)[k];
  }
}

static int good;
// Each entry of row j of [U | C^T] is its initial value less a dot product with the rows above,
// accumulated in a register and stored once; the loops are unrolled so their bounds are constants.
NI void ref_stage_factor(void) {
  good = 1;
  for (int i = 0; i < NS; i++) {
    const double *D = DA + i * NZ * NZ, *B = BA + i * NX * NZ;
    double *Ui = U + i * NZ * W, *r = R + i * NZ;
    UNROLL
    for (int j = 0; j < NZ; j++) {
      double* row = Ui + j * W;
      UNROLL
      for (int c = j; c < W; c++) {
        double s = c < NZ ? D[c * NZ + j] - (i && j < NX && c < NX ? S[j * NX + c] : 0.0) : B[(c - NZ) * NZ + j];
        UNROLL
        for (int k = 0; k < j; k++) s -= Ui[k * W + j] * Ui[k * W + c];
        row[c] = s;
      }
      double piv = row[j];
      good &= 2.220446049250313e-16 * fabs(D[j * NZ + j]) < piv;
      double q = 1.0 / sqrt(piv);
      r[j] = q;
      UNROLL
      for (int c = j; c < W; c++) row[c] *= q;
    }
    // S = C C^T, the upper triangle the next stage reads
    UNROLL
    for (int a = 0; a < NX; a++)
      UNROLL
      for (int b = a; b < NX; b++) {
        double s = 0;
        UNROLL
        for (int j = 0; j < NZ; j++) s += Ui[j * W + NZ + a] * Ui[j * W + NZ + b];
        S[a * NX + b] = s;
      }
  }
}
NI void ref_factor_last(void) {
  UNROLL
  for (int j = 0; j < NL; j++) {
    double* row = UL + j * NL;
    UNROLL
    for (int c = j; c < NL; c++) {
      double s = DL[c * NL + j] - (j < NX && c < NX ? S[j * NX + c] : 0.0);
      UNROLL
      for (int k = 0; k < j; k++) s -= UL[k * NL + j] * UL[k * NL + c];
      row[c] = s;
    }
    double piv = row[j];
    good &= 2.220446049250313e-16 * fabs(DL[j * NL + j]) < piv;
    double q = 1.0 / sqrt(piv);
    RL[j] = q;
    UNROLL
    for (int c = j; c < NL; c++) row[c] *= q;
  }
}
static double A64 Y[NS * NZ], A64 CARRY[NX], A64 X[N];
NI void ref_forward(const double* restrict b) {
  double c[NX] = {0};
  UNROLL
  for (int i = 0; i < NS; i++) {
    const double *Ui = U + i * NZ * W, *r = R + i * NZ;
    double t[NZ], cn[NX] = {0};
    UNROLL
    for (int j = 0; j < NZ; j++) t[j] = b[NZ * i + j] - (j < NX ? c[j] : 0.0);
    UNROLL
    for (int j = 0; j < NZ; j++) {
      double tj = t[j] * r[j];
      Y[NZ * i + j] = tj;
      UNROLL
      for (int k = j + 1; k < NZ; k++) t[k] -= tj * Ui[j * W + k];
      UNROLL
      for (int a = 0; a < NX; a++) cn[a] += tj * Ui[j * W + NZ + a];
    }
    memcpy(c, cn, sizeof c);
  }
  memcpy(CARRY, c, sizeof c);
}
NI void ref_last(const double* restrict b) {
  double t[NL];
  UNROLL
  for (int j = 0; j < NL; j++) t[j] = b[NZ * NS + j] - (j < NX ? CARRY[j] : 0.0);
  UNROLL
  for (int j = 0; j < NL; j++) {
    double q = t[j] * RL[j];
    t[j] = q;
    UNROLL
    for (int k = j + 1; k < NL; k++) t[k] -= q * UL[j * NL + k];
  }
  UNROLL
  for (int j = NL - 1; j >= 0; j--) {
    double q = t[j];
    UNROLL
    for (int k = j + 1; k < NL; k++) q -= UL[j * NL + k] * t[k];
    t[j] = q * RL[j];
  }
  memcpy(X + NZ * NS, t, sizeof t);
}
NI void ref_backward(void) {
  UNROLL
  for (int i = NS - 1; i >= 0; i--) {
    const double *Ui = U + i * NZ * W, *r = R + i * NZ, *w = X + NZ * (i + 1);
    double q[NZ];
    UNROLL
    for (int j = 0; j < NZ; j++) {
      double s = Y[NZ * i + j];
      UNROLL
      for (int a = 0; a < NX; a++) s -= Ui[j * W + NZ + a] * w[a];
      q[j] = s;
    }
    UNROLL
    for (int j = NZ - 1; j >= 0; j--) {
      double s = q[j];
      UNROLL
      for (int k = j + 1; k < NZ; k++) s -= Ui[j * W + k] * q[k];
      q[j] = s * r[j];
    }
    memcpy(X + NZ * i, q, sizeof q);
  }
}
// r = rx + G^T (W rz) + A^T ry / delta, by stage
NI void ref_rhs(double* restrict s, int structured) {
  double di = 1.0 / delta[0], w[MC], nn[NX] = {0}, nx[NX];
  for (int k = 0; k < MC; k++) w[k] = zri[k] * rz[k];
  for (int i = 0; i <= NS; i++) {
    int last = i == NS, d = dim(i), p = pdim(i), yo = yoff(i);
    const double *G = Gb(i), *A = Ab(i), *y = ry + yo;
    if (!last) {
      const double* B = Bb(i);
      if (structured)
        for (int c = 0; c < NX; c++) nx[c] = B[c * p + p - NX + c] * y[p - NX + c];
      else
        for (int c = 0; c < NX; c++) {
          double a = 0;
          for (int k = 0; k < p; k++) a += B[c * p + k] * y[k];
          nx[c] = a;
        }
    }
    for (int c = 0; c < d; c++) {
      double g = 0, a = c < NX ? nn[c] : 0.0;
      if (structured)
        g = c < NZ ? G[c * NZ + c] * w[NZ * i + c] : 0.0;
      else
        for (int k = 0; k < NZ; k++) g += G[c * NZ + k] * w[NZ * i + k];
      for (int k = 0; k < p; k++) a += A[c * p + k] * y[k];
      s[NZ * i + c] = rx[NZ * i + c] + g + di * a;
    }
    memcpy(nn, nx, sizeof nn);
  }
}
// dy = (A dx - ry) / delta, dz = W (G dx - rz)
NI void ref_recover(const double* restrict x, double* restrict yo_, double* restrict zo, int structured) {
  double di = 1.0 / delta[0];
  for (int i = 0; i <= NS; i++) {
    int last = i == NS, d = dim(i), p = pdim(i), yo = yoff(i);
    const double *G = Gb(i), *A = Ab(i);
    double t[2 * NX] = {0}, g[NZ] = {0};
    for (int c = 0; c < d; c++) {
      double v = x[NZ * i + c];
      for (int k = 0; k < p; k++) t[k] += A[c * p + k] * v;
      if (!structured)
        for (int k = 0; k < NZ; k++) g[k] += G[c * NZ + k] * v;
      else if (c < NZ)
        g[c] = G[c * NZ + c] * v;
    }
    if (!last) {
      const double* B = Bb(i);
      for (int c = 0; c < NX; c++) {
        double v = x[NZ * (i + 1) + c];
        if (structured)
          t[p - NX + c] += B[c * p + p - NX + c] * v;
        else
          for (int k = 0; k < p; k++) t[k] += B[c * p + k] * v;
      }
    }
    for (int k = 0; k < p; k++) yo_[yo + k] = di * (t[k] - ry[yo + k]);
    for (int k = 0; k < NZ; k++) zo[NZ * i + k] = (g[k] - rz[NZ * i + k]) * zri[NZ * i + k];
  }
}

// ---------- BLASFEO, as PIQP's factor_kkt and solve_llt_in_place ----------
static struct blasfeo_dmat Dm[NS + 1], Dw[NS + 1], Lm[NS + 1], Bm[NS], Cm[NS];
static struct blasfeo_dvec bv[NS + 1], xv[NS + 1];
static struct blasfeo_dmat Pm[NS + 1], GTm[NS + 1], GTs[NS + 1], GtG[NS + 1], Qm[NS + 1], QB[NS], ATm[NS + 1], ABm[NS], Km[NS + 1], KB[NS];
static struct blasfeo_dvec gs[NS + 1], xr[NS + 1], yv[NS + 1], zv[NS + 1], rv[NS + 1];
static void pk(struct blasfeo_dmat* m, int r, int c, const double* a) {
  blasfeo_allocate_dmat(r, c, m);
  static double t[NL * NL];
  for (int i = 0; i < r; i++)
    for (int j = 0; j < c; j++) t[j * r + i] = a[i * c + j];
  blasfeo_pack_dmat(r, c, t, r, m, 0, 0);
}
static void sym(int d, const double* lower, double* full) {
  for (int r = 0; r < d; r++)
    for (int c = 0; c < d; c++) full[r * d + c] = r >= c ? lower[r * d + c] : lower[c * d + r];
}
static void bf_setup(void) {
  static double full[NL * NL];
  for (int i = 0; i <= NS; i++) {
    int d = dim(i), p = pdim(i);
    sym(d, Dout(i), full);
    pk(&Dm[i], d, d, full);
    pk(&Dw[i], d, d, full);
    blasfeo_allocate_dmat(d, d, &Lm[i]);
    blasfeo_allocate_dvec(d, &bv[i]);
    blasfeo_allocate_dvec(d, &xv[i]);
    pk(&Pm[i], d, d, Pb(i));
    pk(&Qm[i], d, d, Qb(i));
    pk(&GTm[i], d, NZ, Gb(i));
    pk(&ATm[i], d, p, Ab(i));
    blasfeo_allocate_dmat(d, NZ, &GTs[i]);
    blasfeo_allocate_dmat(d, d, &GtG[i]);
    blasfeo_allocate_dmat(d, d, &Km[i]);
    blasfeo_dgese(d, d, 0.0, &GtG[i], 0, 0);
    blasfeo_allocate_dvec(NZ, &gs[i]);
    blasfeo_allocate_dvec(d, &xr[i]);
    blasfeo_allocate_dvec(p, &yv[i]);
    blasfeo_allocate_dvec(NZ, &zv[i]);
    blasfeo_allocate_dvec(d, &rv[i]);
    blasfeo_pack_dvec(d, xreg + NZ * i, 1, &xr[i], 0);
    if (i < NS) {
      pk(&Bm[i], NX, NZ, BA + i * NX * NZ);
      blasfeo_allocate_dmat(NX, NZ, &Cm[i]);
      pk(&QB[i], NX, NZ, Eb(i));
      pk(&ABm[i], NX, p, Bb(i));
      blasfeo_allocate_dmat(NX, NZ, &KB[i]);
    }
  }
}
NI void bf_assemble(void) {
  double di = 1.0 / delta[0], sq[MC];
  for (int k = 0; k < MC; k++) zri[k] = 1.0 / zreg[k];
  for (int k = 0; k < MC; k++) sq[k] = sqrt(zri[k]);
  for (int i = 0; i <= NS; i++) {
    int d = dim(i);
    blasfeo_pack_dvec(NZ, sq + NZ * i, 1, &gs[i], 0);
    blasfeo_dgemm_nd(d, NZ, 1.0, &GTm[i], 0, 0, &gs[i], 0, 0.0, &GTs[i], 0, 0, &GTs[i], 0, 0);
    blasfeo_dsyrk_ln(d, NZ, 1.0, &GTs[i], 0, 0, &GTs[i], 0, 0, 0.0, &GtG[i], 0, 0, &GtG[i], 0, 0);
    blasfeo_dtrcp_l(d, &Pm[i], 0, 0, &Km[i], 0, 0);
    blasfeo_dgead(d, d, di, &Qm[i], 0, 0, &Km[i], 0, 0);
    blasfeo_dgead(d, d, 1.0, &GtG[i], 0, 0, &Km[i], 0, 0);
    blasfeo_ddiaad(d, 1.0, &xr[i], 0, &Km[i], 0, 0);
    if (i < NS) blasfeo_dgecpsc(NX, NZ, di, &QB[i], 0, 0, &KB[i], 0, 0);
  }
}
NI void bf_stage_factor(void) {
  for (int i = 0; i < NS; i++) {
    if (i) blasfeo_dsyrk_ln(NX, NZ, -1.0, &Cm[i - 1], 0, 0, &Cm[i - 1], 0, 0, 1.0, &Dm[i], 0, 0, &Dw[i], 0, 0);
    blasfeo_dpotrf_l(NZ, i ? &Dw[i] : &Dm[i], 0, 0, &Lm[i], 0, 0);
    blasfeo_dtrsm_rltn(NX, NZ, 1.0, &Lm[i], 0, 0, &Bm[i], 0, 0, &Cm[i], 0, 0);
  }
}
NI void bf_factor_last(void) {
  blasfeo_dsyrk_ln(NX, NZ, -1.0, &Cm[NS - 1], 0, 0, &Cm[NS - 1], 0, 0, 1.0, &Dm[NS], 0, 0, &Dw[NS], 0, 0);
  blasfeo_dpotrf_l(NL, &Dw[NS], 0, 0, &Lm[NS], 0, 0);
}
NI void bf_forward(void) {
  for (int i = 0; i < NS; i++) {
    if (i) {
      blasfeo_dgemv_n(NX, NZ, -1.0, &Cm[i - 1], 0, 0, &xv[i - 1], 0, 1.0, &bv[i], 0, &xv[i], 0);
      blasfeo_dveccp(NZ - NX, &bv[i], NX, &xv[i], NX);
      blasfeo_dtrsv_lnn(NZ, &Lm[i], 0, 0, &xv[i], 0, &xv[i], 0);
    } else
      blasfeo_dtrsv_lnn(NZ, &Lm[i], 0, 0, &bv[i], 0, &xv[i], 0);
  }
}
NI void bf_last(void) {
  blasfeo_dgemv_n(NX, NZ, -1.0, &Cm[NS - 1], 0, 0, &xv[NS - 1], 0, 1.0, &bv[NS], 0, &xv[NS], 0);
  blasfeo_dveccp(NL - NX, &bv[NS], NX, &xv[NS], NX);
  blasfeo_dtrsv_lnn(NL, &Lm[NS], 0, 0, &xv[NS], 0, &xv[NS], 0);
  blasfeo_dtrsv_ltn(NL, &Lm[NS], 0, 0, &xv[NS], 0, &xv[NS], 0);
}
NI void bf_backward(void) {
  for (int i = NS - 1; i >= 0; i--) {
    blasfeo_dgemv_t(NX, NZ, -1.0, &Cm[i], 0, 0, &xv[i + 1], 0, 1.0, &xv[i], 0, &xv[i], 0);
    blasfeo_dtrsv_ltn(NZ, &Lm[i], 0, 0, &xv[i], 0, &xv[i], 0);
  }
}
NI void bf_rhs(double* out) {
  double di = 1.0 / delta[0], w[MC];
  for (int k = 0; k < MC; k++) w[k] = zri[k] * rz[k];
  for (int i = 0; i <= NS; i++) {
    blasfeo_pack_dvec(dim(i), rx + NZ * i, 1, &rv[i], 0);
    blasfeo_pack_dvec(pdim(i), ry + yoff(i), 1, &yv[i], 0);
    blasfeo_pack_dvec(NZ, w + NZ * i, 1, &zv[i], 0);
  }
  for (int i = 0; i <= NS; i++) {
    int d = dim(i), p = pdim(i);
    blasfeo_dgemv_n(d, NZ, 1.0, &GTm[i], 0, 0, &zv[i], 0, 1.0, &rv[i], 0, &rv[i], 0);
    blasfeo_dgemv_n(d, p, di, &ATm[i], 0, 0, &yv[i], 0, 1.0, &rv[i], 0, &rv[i], 0);
    if (i) blasfeo_dgemv_n(NX, pdim(i - 1), di, &ABm[i - 1], 0, 0, &yv[i - 1], 0, 1.0, &rv[i], 0, &rv[i], 0);
  }
  if (out)
    for (int i = 0; i <= NS; i++) blasfeo_unpack_dvec(dim(i), &rv[i], 0, out + NZ * i, 1);
}
NI void bf_recover(double* xo, double* yo_, double* zo) {
  double di = 1.0 / delta[0];
  for (int i = 0; i <= NS; i++) {
    int d = dim(i), p = pdim(i);
    blasfeo_dgemv_t(d, p, di, &ATm[i], 0, 0, &xv[i], 0, 0.0, &yv[i], 0, &yv[i], 0);
    if (i < NS) blasfeo_dgemv_t(NX, p, di, &ABm[i], 0, 0, &xv[i + 1], 0, 1.0, &yv[i], 0, &yv[i], 0);
    blasfeo_dgemv_t(d, NZ, 1.0, &GTm[i], 0, 0, &xv[i], 0, 0.0, &zv[i], 0, &zv[i], 0);
  }
  for (int i = 0; i <= NS; i++) {
    blasfeo_unpack_dvec(dim(i), &xv[i], 0, xo + NZ * i, 1);
    blasfeo_unpack_dvec(pdim(i), &yv[i], 0, yo_ + yoff(i), 1);
    blasfeo_unpack_dvec(NZ, &zv[i], 0, zo + NZ * i, 1);
  }
  for (int k = 0; k < P; k++) yo_[k] -= di * ry[k];
  for (int k = 0; k < MC; k++) zo[k] = (zo[k] - rz[k]) * zri[k];
}

// ---------- checks and timing ----------
// Phi x, with Phi the block tridiagonal reduced KKT matrix of the assembled blocks
static void phi_mult(const double* x, double* out) {
  memset(out, 0, N * sizeof(double));
  for (int i = 0; i <= NS; i++) {
    int d = dim(i);
    const double* D = Dout(i);
    for (int r = 0; r < d; r++)
      for (int c = 0; c < d; c++) out[NZ * i + r] += (r >= c ? D[r * d + c] : D[c * d + r]) * x[NZ * i + c];
    if (i < NS) {
      const double* B = BA + i * NX * NZ;
      for (int a = 0; a < NX; a++)
        for (int c = 0; c < NZ; c++) {
          out[NZ * (i + 1) + a] += B[a * NZ + c] * x[NZ * i + c];
          out[NZ * i + c] += B[a * NZ + c] * x[NZ * (i + 1) + a];
        }
    }
  }
}
static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e9 + t.tv_nsec;
}
static int cmp(const void* a, const void* b) {
  double u = *(const double*)a, v = *(const double*)b;
  return (u > v) - (u < v);
}
#define BATCH 50
#define TIME(l, ...)                                                    \
  do {                                                                  \
    double ts[101];                                                     \
    for (int w_ = 0; w_ < 50; w_++) { __VA_ARGS__; }                    \
    for (int b_ = 0; b_ < 101; b_++) {                                  \
      double t_ = now();                                                \
      for (int r_ = 0; r_ < BATCH; r_++) {                              \
        __VA_ARGS__;                                                    \
        __asm__ volatile("" ::: "memory");                              \
      }                                                                 \
      ts[b_] = (now() - t_) / BATCH;                                    \
    }                                                                   \
    qsort(ts, 101, 8, cmp);                                             \
    printf("time=%s ns=%.1f p10=%.1f p90=%.1f\n", l, ts[50], ts[10], ts[90]); \
    fflush(stdout);                                                     \
  } while (0)
static double rnd(void) {
  static unsigned long long s = 12345;
  s = s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (s >> 11) * (1.0 / 9007199254740992.0);
}
static double rel(const double* a, const double* b, int n) {
  double e = 0, m = 0;
  for (int i = 0; i < n; i++) {
    e = fmax(e, fabs(a[i] - b[i]));
    m = fmax(m, fabs(b[i]));
  }
  return e / m;
}
static double lower_rel(void) {
  double e = 0, m = 0;
  for (int i = 0; i <= NS; i++)
    for (int r = 0; r < dim(i); r++)
      for (int c = 0; c <= r; c++) {
        double a = BLASFEO_DMATEL(&Km[i], r, c), b = Dout(i)[r * dim(i) + c];
        e = fmax(e, fabs(a - b));
        m = fmax(m, fabs(b));
      }
  return e / m;
}

int main(void) {
  delta[0] = 1e-4;
  for (int k = 0; k < N; k++) xreg[k] = 1e-6, rx[k] = rnd() - .5;
  for (int k = 0; k < MC; k++) zreg[k] = exp(6 * rnd() - 3), rz[k] = rnd() - .5;
  for (int k = 0; k < P; k++) ry[k] = rnd() - .5;
  printf("masses=%d T=%d stage=%d coupling=%dx%d last=%d n=%d p=%d m=%d\n", M, T, NZ, NX, NZ, NL, N, P, MC);

  // the structured assembly and right-hand side against the dense ones, then the solve against Phi
  static double D1[NS * NZ * NZ], L1[NL * NL], rhs[N], rhs1[N], y0[P], z0[MC], y1[P], z1[MC];
  ref_assemble(1);
  memcpy(D1, DA, sizeof DA), memcpy(L1, DL, sizeof DL);
  ref_assemble(0);
  double ea = fmax(rel(D1, DA, NS * NZ * NZ), rel(L1, DL, NL * NL));
  ref_rhs(rhs1, 1);
  ref_rhs(rhs, 0);
  ref_stage_factor();
  ref_factor_last();
  ref_forward(rhs);
  ref_last(rhs);
  ref_backward();
  static double check[N];
  phi_mult(X, check);
  ref_recover(X, y0, z0, 0);
  ref_recover(X, y1, z1, 1);
  printf("check ref: pivots ok %d; structured vs dense: assembly %.1e rhs %.1e y %.1e z %.1e; |Phi x - r|/|r| %.1e\n", good, ea,
         rel(rhs1, rhs, N), rel(y1, y0, P), rel(z1, z0, MC), rel(check, rhs, N));

  bf_setup();
  bf_assemble();
  double ek = lower_rel();
  static double rb[N], xb[N], yb[P], zb[MC];
  bf_rhs(rb);
  for (int i = 0; i <= NS; i++) blasfeo_pack_dvec(dim(i), rhs + NZ * i, 1, &bv[i], 0);
  bf_stage_factor();
  bf_factor_last();
  bf_forward();
  bf_last();
  bf_backward();
  bf_recover(xb, yb, zb);
  printf("check bf vs ref: assembly %.1e rhs %.1e x %.1e y %.1e z %.1e\n", ek, rel(rb, rhs, N), rel(xb, X, N), rel(yb, y0, P), rel(zb, z0, MC));

  static double scratch[N], ys[P], zs[MC];
  TIME("ref assemble", ref_assemble(0));
  TIME("st assemble", ref_assemble(1));
  TIME("bf assemble", bf_assemble());
  ref_assemble(0);
  TIME("ref stage factor", ref_stage_factor());
  TIME("ref factor last", ref_factor_last());
  TIME("bf stage factor", bf_stage_factor());
  TIME("bf factor last", bf_factor_last());
  TIME("ref rhs", ref_rhs(scratch, 0));
  TIME("st rhs", ref_rhs(scratch, 1));
  TIME("bf rhs", bf_rhs(0));
  TIME("ref forward", ref_forward(rhs));
  TIME("ref last", ref_last(rhs));
  TIME("ref backward", ref_backward());
  TIME("bf forward", bf_forward());
  TIME("bf last", bf_last());
  TIME("bf backward", bf_backward());
  TIME("ref recover", ref_recover(X, ys, zs, 0));
  TIME("st recover", ref_recover(X, ys, zs, 1));
  TIME("bf recover", bf_recover(scratch, ys, zs));
  return 0;
}
