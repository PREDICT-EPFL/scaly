// Fatrop's interior-point algorithm (v1.2.0: filter line search, watchdog, second-order correction, soft
// restoration, monotone barrier) for the hovercraft's shot problem only. The iteration is Fatrop's; the
// linear algebra and the storage are fixed to this problem: 20 intervals, 7 states, 5 controls per stage.
// Left out: the restoration phase (returns IPM_RESTO) and the dual regularization of a rank-deficient Jacobian.
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>
#include "oracles.h"
enum { IPM_OK, IPM_MAX_ITER = 1, IPM_RESTO = 9, IPM_STEP = 10 };
enum { N = 20, NX = 247, NE = 147, NG = 171, NB = 103, NS = NG + NB, ND = 12 };
#define R_CONTACT (0.07 + 0.035)
#define FOR(i, n) for (int i = 0; i < (n); ++i)
#define V restrict
typedef double vx[NX] __attribute__((aligned(16))); typedef double ve[NE] __attribute__((aligned(16))); typedef double vs[NS] __attribute__((aligned(16)));

typedef struct { vx x; vs s, zl, zu, yi, sl, su, rl, ru; ve y;                                  // point
  _Alignas(16) double f; double bar; ve ge; vs gs; double g[NG]; _Alignas(16) double jac[NNZJ]; double theta, cinf;            // values: ge, gs are the rows' residuals
  vx dfx; vs dfs; vx grad; bool deriv; } iterate;                       // first derivatives and dual residuals
typedef struct { vx dx; ve dy; vs dyi, ds, dzl, dzu; } step;

// ---- constant structure ----
static int bvar[NB], blo[NS], bhi[NS], nbounds, tab_ready;                      // bound rows' variables; which sides each slack row has
static short jrow_first[NE + NG + 1], jorder_c[NNZJ], jorder_i[NNZJ];            // Jacobian by rows
static short Ia[N][2], Ict[N][2], Ib[N][2], Ie[N][2], Idt[N][2], Ia2[N][2];       // positions of the dynamics' coefficients
static short hdst[NNZH]; static short hstage[NNZH];
static short hord[NNZH], hfirst[N + 2], bord[NB], bfirst[N + 2];                  // Hessian entries and bounds by stage
typedef struct { short dst, a, b, row; } pair_t; static pair_t pairs[1400]; static int pair_first[N + 2];  // J' D J of the inner path rows
static signed char loc[NX]; static short stage_of[NX];                          // a variable's place in the stage's elimination order
static inline int off(int k) { return k ? 7 + 12*(k-1) : 0; }
static short order_in[N + 1][ND];                                               // elimination order -> variable, -1 where a stage has none
static short jend[5][12];  // the impact rows' positions in the Jacobian
static int find_nz(int r, int c) { FOR(i, NNZJ) if (JR[i] == r && JC[i] == c) return i; return -1; }
static void tables(void) {
  if (tab_ready) return;
  // inner stages: slacks, inputs, then states. First: inputs, states. Last: slacks, states, then phi vp zeta.
  static const signed char inner[12] = {5,6,7,8,9,10,11,3,4,0,1,2}, first_[7] = {5,6,7,8,9,3,4}, last_[12] = {5,6,7,8,9,12,13,14,15,0,1,2};
  FOR(k, N+1) { FOR(i, ND) order_in[k][i] = -1; int n = k ? 12 : 7; const signed char* o = k == 0 ? first_ : k < N ? inner : last_;
    FOR(i, n) { loc[off(k)+i] = o[i]; stage_of[off(k)+i] = k; if (o[i] < ND) order_in[k][o[i]] = off(k)+i; } }
  int c = 0; FOR(r, NE+NG) { jrow_first[r] = c; FOR(i, NNZJ) if (JR[i] == r) { jorder_c[c] = JC[i]; jorder_i[c++] = i; } } jrow_first[NE+NG] = c;
  FOR(k, N) FOR(i, 2) { int o = off(k), r = 4 + 7*k, u = o + (k ? 7 : 5); Ia[k][i] = find_nz(r+i, o+2+i); Ict[k][i] = find_nz(r+i, o+4); Ib[k][i] = find_nz(r+i, u+i);
    Ie[k][i] = find_nz(r+2+i, o+2+i); Idt[k][i] = find_nz(r+2+i, o+4); Ia2[k][i] = find_nz(r+2+i, u+i); }
  FOR(i, NNZH) { int a = loc[HR[i]], b = loc[HC[i]]; hstage[i] = stage_of[HR[i]]; int w = 16; hdst[i] = (a > b ? a : b)*w + (a > b ? b : a); }
  { int c1 = 0, c2 = 0; FOR(k, N+1) { hfirst[k] = c1; FOR(i, NNZH) if (hstage[i] == k) hord[c1++] = i; } hfirst[N+1] = c1; (void)c2; }
  int np = 0;
  FOR(k, N+1) { pair_first[k] = np; if (!k) continue; int r0 = NE + 8*(k-1), r1 = k < N ? r0+8 : NE+NG;
    for (int r = r0; r < r1; ++r) for (int a = jrow_first[r]; a < jrow_first[r+1]; ++a) for (int b = jrow_first[r]; b < jrow_first[r+1]; ++b) {
      int la = loc[jorder_c[a]], lb = loc[jorder_c[b]]; if (lb <= la) pairs[np++] = (pair_t){la*16+lb, jorder_i[a], jorder_i[b], r-NE}; } }
  pair_first[N+1] = np;
  FOR(r, 5) FOR(i, 12) jend[r][i] = find_nz(NE-5+r, off(N)+i);
  vx lb, ub; vs lg, ug; double p0[26] __attribute__((aligned(16))) = {0}; p0[24] = 1; oracle_bounds(p0, lb, ub, lg, ug); int nb = 0;
  FOR(i, NX) if (isfinite(lb[i]) || isfinite(ub[i])) { bvar[nb] = i; blo[NG+nb] = isfinite(lb[i]); bhi[NG+nb] = isfinite(ub[i]); nbounds += blo[NG+nb] + bhi[NG+nb]; ++nb; }
  FOR(i, NG) blo[i] = 0, bhi[i] = 1;
  { int c1 = 0; FOR(k, N+1) { bfirst[k] = c1; FOR(i, NB) if (stage_of[bvar[i]] == k) bord[c1++] = i; } bfirst[N+1] = c1; }
  nbounds += NG;
  tab_ready = 1;
}

// ---- solver state ----
typedef struct {
  const double* par; vs lo, hi, ml, mh;  // bounds, and 1 where a side exists
 
  double mu, tol; int max_iter, iter;
  iterate it[3], *cur, *tri, *sto; step d, dsto;
  _Alignas(16) double hess[NNZH];
  // factorization
  double L[N][5][ND], piv[N][5], P[N+1][8][8];                                  // unit columns of the eliminated inputs, cost to go
  double LN[3][8], pivN[3], TN[4][8], cN[8], MN[16][16], Dinv[NS], Sg[NS], P0inv, border_dot, rho;
  const double* J; vx bx; ve by; vs byi;
  double delta_w_last, delta_w; int nfact, nsolve, neval;
} ipm;

static inline double norm1(const double* V v, int n) { double a = 0, b = 0; int i = 0; for (; i + 1 < n; i += 2) a += fabs(v[i]), b += fabs(v[i+1]); if (i < n) a += fabs(v[i]); return a + b; }
static inline double norminf(const double* V v, int n) { double a = 0; FOR(i, n) a = v[i] > a ? v[i] : -v[i] > a ? -v[i] : a; return a; }
static inline double dot_(const double* V a, const double* V b, int n) { double s = 0, t = 0; int i = 0; for (; i + 1 < n; i += 2) s += a[i]*b[i], t += a[i+1]*b[i+1]; if (i < n) s += a[i]*b[i]; return s + t; }

// ---- evaluation ----
static void barrier(ipm* q, iterate* a) {  // logs of products: fewer calls, same sum
  double s = 0, p = 1, lin = 0, low = 1;
  FOR(i, NS) { double l = a->s[i] - q->lo[i], u = q->hi[i] - a->s[i]; a->sl[i] = q->ml[i] != 0 ? l : 0; a->su[i] = q->mh[i] != 0 ? u : 0; }
  FOR(i, NS) lin += a->sl[i]*(1-q->mh[i]) + a->su[i]*(1-q->ml[i]);
  for (int i = 0; i < NS; i += 2) {
    double d0 = a->sl[i] + 1 - q->ml[i], d1 = a->su[i] + 1 - q->mh[i], d2 = a->sl[i+1] + 1 - q->ml[i+1], d3 = a->su[i+1] + 1 - q->mh[i+1];
    low = fmin(low, fmin(fmin(d0, d1), fmin(d2, d3))); p *= (d0*d1)*(d2*d3);
    if (p < 1e-150 || p > 1e150) { s += log(p); p = 1; }
  }
  a->bar = low > 0 ? q->mu*(-(s + log(p)) + 1e-5*q->mu*lin) : NAN;
}
static void reciprocals(ipm* q, iterate* a) { FOR(i, NS) { a->rl[i] = q->ml[i]/(a->sl[i] + (1-q->ml[i])); a->ru[i] = q->mh[i]/(a->su[i] + (1-q->mh[i])); } }
static void residuals(ipm* q, iterate* a) {  // objective and constraint rows
  double g[NE+NG] __attribute__((aligned(16)));
  oracle_base(a->x, q->par, &a->f, g); ++q->neval;
  memcpy(a->ge, g, sizeof a->ge); memcpy(a->g, g+NE, sizeof a->g);
  FOR(i, NG) a->gs[i] = g[NE+i] - a->s[i];
  FOR(i, NB) a->gs[NG+i] = a->x[bvar[i]] - a->s[NG+i];
  a->theta = norm1(a->ge, NE) + norm1(a->gs, NS); a->cinf = fmax(norminf(a->ge, NE), norminf(a->gs, NS)); a->deriv = false;
}
static void jt_add(const double* V J, const double* V y, const double* V yi, double* V out) {  // out += J' [y, yi]
  FOR(i, NNZJ) { int r = JR[i]; out[JC[i]] += J[i]*(r < NE ? y[r] : yi[r-NE]); }
  FOR(i, NB) out[bvar[i]] += yi[NG+i];
}
static void dual_s(iterate* a) { FOR(i, NS) a->dfs[i] = a->zu[i] - a->zl[i] - a->yi[i]; }
static void dual(iterate* a) { memcpy(a->dfx, a->grad, sizeof a->dfx); jt_add(a->jac, a->y, a->yi, a->dfx); dual_s(a); }
static void derivatives(ipm* q, iterate* a) { if (a->deriv) return; oracle_grad(a->x, q->par, a->grad); oracle_jac(a->x, q->par, a->jac); a->deriv = true; }

// ---- linear algebra: [H+D J'; J -Dii] by stages ----
// next = (p, v, t, last input); in elimination order the stage's inputs and states are columns 3..9: u v0.. as (u0 u1 p0 p1 v0 v1 t)
typedef struct { double a[2], ct[2], b[2], e[2], dt[2], a2[2]; } dyn_t;
static inline dyn_t dyn_of(const double* J, int k) { dyn_t d; FOR(i, 2) d.a[i] = -J[Ia[k][i]], d.ct[i] = -J[Ict[k][i]], d.b[i] = -J[Ib[k][i]], d.e[i] = -J[Ie[k][i]], d.dt[i] = -J[Idt[k][i]], d.a2[i] = -J[Ia2[k][i]]; return d; }
static inline void at_vec(const dyn_t* d, const double* V v, double* V out) {  // out[0..6] = A' v
  FOR(i, 2) { out[i] = d->b[i]*v[i] + d->a2[i]*v[2+i] + v[5+i]; out[2+i] = v[i]; out[4+i] = d->a[i]*v[i] + d->e[i]*v[2+i]; }
  out[6] = d->ct[0]*v[0] + d->ct[1]*v[1] + d->dt[0]*v[2] + d->dt[1]*v[3] + v[4];
}
static inline void a_vec(const dyn_t* d, const double* V z, double* V out) {  // out[0..6] = A z, z in the order above
  FOR(i, 2) { out[i] = z[2+i] + d->a[i]*z[4+i] + d->b[i]*z[i] + d->ct[i]*z[6]; out[2+i] = d->e[i]*z[4+i] + d->a2[i]*z[i] + d->dt[i]*z[6]; out[5+i] = z[i]; }
  out[4] = z[6];
}
static inline void congruence(const dyn_t* d, const double P[8][8], double M[ND][ND]) {  // M[3..9][3..9] += A' P A
  double W[7][8] __attribute__((aligned(16)));                                    // rows of A' P
  FOR(j, 8) { FOR(i, 2) { W[i][j] = d->b[i]*P[i][j] + d->a2[i]*P[2+i][j] + P[5+i][j]; W[2+i][j] = P[i][j]; W[4+i][j] = d->a[i]*P[i][j] + d->e[i]*P[2+i][j]; }
    W[6][j] = d->ct[0]*P[0][j] + d->ct[1]*P[1][j] + d->dt[0]*P[2][j] + d->dt[1]*P[3][j] + P[4][j]; }
  FOR(r, 7) { double o[7]; at_vec(d, W[r], o); FOR(c, r+1) M[3+r][3+c] += o[c]; }
}
#define JE(r, c) (jend[r][c] < 0 ? 0.0 : J[jend[r][c]])
static void border(ipm* q);
static bool factor(ipm* q, const double* V J, const double* V h, double dw, const double* V Dinv) {
  ++q->nfact; q->J = J;
  // last stage: dense in (3 slacks, 5 states) and the four variables the impact rows fix
  double (*V MN)[16] = q->MN; memset(MN, 0, sizeof q->MN);
  if (h) for (int i = hfirst[N]; i < hfirst[N+1]; ++i) MN[hdst[hord[i]] >> 4][hdst[hord[i]] & 15] += h[hord[i]];
  for (int i = pair_first[N]; i < pair_first[N+1]; ++i) { pair_t p = pairs[i]; MN[p.dst >> 4][p.dst & 15] += J[p.a]*J[p.b]*Dinv[p.row]; }
  for (int i = bfirst[N]; i < bfirst[N+1]; ++i) { int l = loc[bvar[bord[i]]]; MN[l][l] += Dinv[NG+bord[i]]; }
  FOR(i, 16) MN[i][i] += dw;
  FOR(i, 16) FOR(j, i) MN[j][i] = MN[i][j];
  // impact rows: phi from the tangential contact row, vp from the impact, zeta from its definition: (phi, vp0, vp1, zeta) = T x + t0.
  // The normal contact row stays as a border c' x = -d, with rho c c' added so the rest is definite where the full system is.
  double c = JE(1,5)/R_CONTACT, s = -JE(0,5)/R_CONTACT;
  double (*V T)[8] = q->TN, *V cn = q->cN; memset(T, 0, sizeof q->TN); memset(cn, 0, sizeof q->cN);
  T[0][0] = s/R_CONTACT; T[0][1] = -c/R_CONTACT; T[0][4] = (s*JE(0,4) - c*JE(1,4))/R_CONTACT;
  FOR(i, 2) FOR(j, 5) T[1+i][j] = -JE(2+i,j) - JE(2+i,5)*T[0][j];
  FOR(j, 5) T[3][j] = -JE(4,6)/JE(4,8)*T[1][j];
  T[3][4] -= JE(4,4)/JE(4,8);
  cn[0] = c; cn[1] = s; cn[4] = c*JE(0,4) + s*JE(1,4);
  double A[8][8], S[8][5];                                                         // slacks, states; S = MN[:,w] T
  FOR(i, 8) FOR(j, 5) { double v = 0; FOR(l, 4) v += MN[i < 3 ? i : 2+i][12+l]*T[l][j]; S[i][j] = v; }
  FOR(i, 3) FOR(j, i+1) A[i][j] = MN[i][j];
  FOR(i, 5) FOR(j, 3) A[3+i][j] = MN[j][5+i] + S[j][i];
  FOR(i, 5) FOR(j, i+1) { double v = MN[5+i][5+j] + S[3+i][j] + S[3+j][i]; FOR(l, 4) FOR(r, 4) v += T[l][i]*MN[12+l][12+r]*T[r][j]; A[3+i][3+j] = v + q->rho*cn[i]*cn[j]; }
  FOR(j, 3) { double d = A[j][j]; if (!(d > 0)) return false; q->pivN[j] = d; double inv = 1/d; for (int i = j+1; i < 8; ++i) q->LN[j][i] = A[i][j]*inv;
    for (int i = j+1; i < 8; ++i) for (int l = j+1; l <= i; ++l) A[i][l] -= q->LN[j][i]*A[l][j]; }
  memset(q->P[N], 0, sizeof q->P[N]); FOR(i, 5) FOR(j, i+1) q->P[N][i][j] = q->P[N][j][i] = A[3+i][3+j];
  for (int k = N-1; k >= 0; --k) {
    double m[ND][ND] __attribute__((aligned(16))); memset(m, 0, sizeof m);
    if (h) for (int i = hfirst[k]; i < hfirst[k+1]; ++i) m[hdst[hord[i]] >> 4][hdst[hord[i]] & 15] += h[hord[i]];
    for (int i = pair_first[k]; i < pair_first[k+1]; ++i) { pair_t p = pairs[i]; m[p.dst >> 4][p.dst & 15] += J[p.a]*J[p.b]*Dinv[p.row]; }
    for (int i = bfirst[k]; i < bfirst[k+1]; ++i) { int l = loc[bvar[bord[i]]]; m[l][l] += Dinv[NG+bord[i]]; }
    FOR(i, ND) m[i][i] += dw;
    dyn_t d = dyn_of(J, k); congruence(&d, q->P[k+1], m); double diag[5]; FOR(j, 5) diag[j] = m[j][j];
    for (int j = k ? 0 : 3; j < 5; ++j) {
      double p = m[j][j]; if (!(p > 1e-8*diag[j]) || !(p > 0)) return false; double inv = q->piv[k][j] = 1/p, *V l = q->L[k][j];
      FOR(i, ND) l[i] = i > j ? m[i][j]*inv : 0;
      for (int i = j+1; i < ND; ++i) { double mij = m[i][j]; if (mij != 0) FOR(c2, ND) m[i][c2] -= mij*l[c2]; }
    }
    FOR(i, 7) FOR(j, i+1) q->P[k][i][j] = q->P[k][j][i] = m[5+i][5+j];
    FOR(i, 8) q->P[k][7][i] = q->P[k][i][7] = 0;
  }
  if (!(q->P[0][4][4] > 0)) return false;
  memcpy(q->Dinv, Dinv, sizeof q->Dinv);
  border(q);
  return true;
}
// Solves for the step with stationarity residual f, equality residual ge, reduced slack-row residual gi
static void solve_core(ipm* q, const double* V f, const double* V ge, const double* V gi, bool rhs_zero, const double* V fN, double* V dx, double* V dy, double* V dyi) {
  const double* V J = q->J; const double* V D = q->Dinv; ++q->nsolve;
  double m[N+1][16], p[8], pk[N+1][8]; memset(m, 0, sizeof m);
  int o = off(N), e = NE-5; double t0[4] = {0}, dn = 0;
  double (*V MN)[16] = q->MN; double (*V T)[8] = q->TN; const double* V cn = q->cN;
  if (!rhs_zero) {
    double fh[NX]; memcpy(fh, f, sizeof fh); double w[NG]; FOR(i, NG) w[i] = gi[i]*D[i];
    for (int r = 0; r < NG; ++r) for (int i = jrow_first[NE+r]; i < jrow_first[NE+r+1]; ++i) fh[jorder_c[i]] += J[jorder_i[i]]*w[r];
    FOR(i, NB) fh[bvar[i]] += gi[NG+i]*D[NG+i];
    FOR(i, NX) m[stage_of[i]][loc[i]] = fh[i];
    double c = cn[0], s = cn[1], pz = JE(4,8), pv = JE(4,6);
    t0[0] = -(-s*ge[e] + c*ge[e+1])/R_CONTACT; dn = c*ge[e] + s*ge[e+1];
    FOR(i, 2) t0[1+i] = -ge[e+2+i] - JE(2+i,5)*t0[0];
    t0[3] = -(ge[e+4] + pv*t0[1])/pz;
  } else FOR(i, 5) m[N][5+i] = fN[i];
  double a[8]; { double r[16]; FOR(i, 16) { r[i] = m[N][i]; FOR(l, 4) r[i] += MN[i][12+l]*t0[l]; } FOR(i, 3) a[i] = r[i];
    FOR(j, 5) { a[3+j] = r[5+j] + q->rho*cn[j]*dn; FOR(l, 4) a[3+j] += T[l][j]*r[12+l]; } }
  FOR(j, 3) for (int i = j+1; i < 8; ++i) a[i] -= q->LN[j][i]*a[j];
  memset(pk, 0, sizeof pk); FOR(i, 5) pk[N][i] = a[3+i];
  for (int k = N-1; k >= 0; --k) {
    dyn_t d = dyn_of(J, k); const double* g = ge + 4 + 7*k; double gg[8] = {0}; if (!rhs_zero) FOR(i, k < N-1 ? 7 : 5) gg[i] = g[i];
    FOR(i, 8) { double v = pk[k+1][i]; FOR(j, 7) v -= q->P[k+1][i][j]*gg[j]; p[i] = v; }
    double c[7]; at_vec(&d, p, c); FOR(i, 7) m[k][3+i] += c[i];
    for (int j = k ? 0 : 3; j < 5; ++j) { double mj = m[k][j]; for (int i = j+1; i < 12; ++i) m[k][i] -= q->L[k][j][i]*mj; }
    FOR(i, 7) pk[k][i] = m[k][5+i];
  }
  double x[8] = {0}; if (!rhs_zero) FOR(i, 4) x[i] = -ge[i];
  { double v = pk[0][4]; FOR(j, 4) v += q->P[0][4][j]*x[j]; x[4] = -v/q->P[0][4][4]; FOR(i, 4) { double w = pk[0][i]; FOR(j, 5) w += q->P[0][i][j]*x[j]; dy[i] = -w; } }
  FOR(k, N) {
    double z[12]; FOR(i, 7) z[5+i] = x[i]; if (!k) z[0] = z[1] = z[2] = 0;
    for (int j = 4; j >= (k ? 0 : 3); --j) { double v = -m[k][j]*q->piv[k][j]; for (int i = j+1; i < 12; ++i) v -= q->L[k][j][i]*z[i]; z[j] = v; }
    FOR(i, 12) if (order_in[k][i] >= 0) dx[order_in[k][i]] = z[i];
    dyn_t d = dyn_of(J, k); double nx[8] = {0}; a_vec(&d, z+3, nx); int n = k < N-1 ? 7 : 5; if (!rhs_zero) FOR(i, n) nx[i] -= ge[4+7*k+i]; if (n == 5) nx[5] = nx[6] = 0;
    FOR(i, n) { double v = pk[k+1][i]; FOR(j, 7) v += q->P[k+1][i][j]*nx[j]; dy[4+7*k+i] = -v; }
    memcpy(x, nx, sizeof x);
  }
  double z[16]; FOR(i, 5) z[5+i] = x[i]; z[3] = z[4] = z[10] = z[11] = 0;
  for (int j = 2; j >= 0; --j) { double v = -a[j]/q->pivN[j]; for (int i = j+1; i < 8; ++i) v -= q->LN[j][i]*(i < 3 ? z[i] : x[i-3]); z[j] = v; }
  FOR(l, 4) { z[12+l] = t0[l]; FOR(j, 5) z[12+l] += T[l][j]*x[j]; }
  FOR(i, 12) dx[o+i] = z[loc[o+i]];
  // multipliers of the impact rows, the normal contact row's excepted (the border adds it)
  double r[4]; FOR(l, 4) { r[l] = m[N][12+l]; FOR(i, 16) r[l] += MN[12+l][i]*z[i]; }
  double y4 = -r[3]/JE(4,8), y2 = -r[1] - JE(4,6)*y4, y3 = -r[2];
  double yt = -(r[0] + JE(2,5)*y2 + JE(3,5)*y3)/R_CONTACT, dnn = dn; FOR(j, 5) dnn += cn[j]*x[j];
  double yn = q->rho*dnn;
  dy[e] = -cn[1]*yt + cn[0]*yn; dy[e+1] = cn[0]*yt + cn[1]*yn; dy[e+2] = y2; dy[e+3] = y3; dy[e+4] = y4;
  FOR(i, NG) { double v = rhs_zero ? 0 : gi[i]; for (int l = jrow_first[NE+i]; l < jrow_first[NE+i+1]; ++l) v += J[jorder_i[l]]*dx[jorder_c[l]]; dyi[i] = v*D[i]; }
  FOR(i, NB) dyi[NG+i] = ((rhs_zero ? 0 : gi[NG+i]) + dx[bvar[i]])*D[NG+i];
}
static void border(ipm* q) {  // response to a unit multiplier on the normal contact row
  solve_core(q, 0, 0, 0, true, q->cN, q->bx, q->by, q->byi);
  double v = 0; FOR(j, 5) v += q->cN[j]*q->bx[off(N)+j]; q->border_dot = v;
}
static void kkt_solve(ipm* q, const double* V f, const double* V ge, const double* V gi, double* V dx, double* V dy, double* V dyi) {
  int e = NE-5; solve_core(q, f, ge, gi, false, 0, dx, dy, dyi);
  double d = q->cN[0]*ge[e] + q->cN[1]*ge[e+1]; FOR(j, 5) d += q->cN[j]*dx[off(N)+j];
  double lam = -d/q->border_dot;
  FOR(i, NX) dx[i] += lam*q->bx[i];
  FOR(i, NE) dy[i] += lam*q->by[i];
  FOR(i, NS) dyi[i] += lam*q->byi[i];
  dy[e] += lam*q->cN[0]; dy[e+1] += lam*q->cN[1];
}

// ---- the algorithm ----
typedef struct { double obj, theta; } fpoint;
typedef struct { double theta_ref, bar_ref, gbd_ref, wd_theta, wd_bar, wd_gbd, wd_alpha, theta_min, theta_max, last_mu; fpoint filter[256]; int nf;
  bool wd, tiny_last, tiny_flag, rej_filter, soft; int short_count, wd_count, reject_count, soft_count; } search;
static inline double tau_of(double mu) { return fmax(0.99, 1 - mu); }
static double emu(ipm* q, iterate* a, double mu) {
  double zl1 = norm1(a->zl, NS) + norm1(a->zu, NS), lam = (zl1 + norm1(a->y, NE) + norm1(a->yi, NS))/(nbounds + NE + NS), zm = zl1/nbounds;
  double du = fmax(norminf(a->dfx, NX), norminf(a->dfs, NS)), co = 0;
  FOR(i, NS) { double l = fabs(a->zl[i]*a->sl[i] - mu*q->ml[i]), u = fabs(a->zu[i]*a->su[i] - mu*q->mh[i]); l = l > u ? l : u; co = co > l ? co : l; }
  if (lam > 100) du /= lam/100;
  if (zm > 100) co /= zm/100;
  return fmax(a->cinf, fmax(du, co));
}
static void slack_system(ipm* q, const iterate* a, double dw, double* V Dinv) { FOR(i, NS) Dinv[i] = dw + a->zl[i]*a->rl[i] + a->zu[i]*a->ru[i]; }
static void newton(ipm* q, const iterate* a, const double* V ge, const double* V gs, step* d) {  // full step for the rows' residuals ge, gs
  vs ss, gi, iv; const double* V Dv = q->Dinv; const double mu = q->mu;
  FOR(i, NS) iv[i] = 1/Dv[i];
  FOR(i, NS) { double v = a->dfs[i] + a->zl[i] - mu*a->rl[i] - a->zu[i] + mu*a->ru[i]; ss[i] = v; gi[i] = gs[i] + v*iv[i]; }
  kkt_solve(q, a->dfx, ge, gi, d->dx, d->dy, d->dyi);
  FOR(i, NS) { double ds = d->ds[i] = (d->dyi[i] - ss[i])*iv[i]; d->dzl[i] = (mu - a->zl[i]*ds)*a->rl[i] - a->zl[i]; d->dzu[i] = (mu + a->zu[i]*ds)*a->ru[i] - a->zu[i]; }
}
static double max_primal(ipm* q, const iterate* a, const double* V ds) { double w = tau_of(q->mu);  // largest step: tau over the worst relative decrease
  FOR(i, NS) { double l = -ds[i]*a->rl[i], u = ds[i]*a->ru[i]; l = l > u ? l : u; w = w > l ? w : l; } return tau_of(q->mu)/w; }
static double max_dual(ipm* q, const iterate* a, const step* d) { double t = tau_of(q->mu), al = 1;
  FOR(i, NS) { if (d->dzl[i]*al < -t*a->zl[i]) al = -t*a->zl[i]/d->dzl[i]; if (d->dzu[i]*al < -t*a->zu[i]) al = -t*a->zu[i]/d->dzu[i]; } return al; }
static double decrease(ipm* q, iterate* a, const step* d) {
  double v = dot_(a->grad, d->dx, NX), w = 0; const double mu = q->mu;
  FOR(i, NS) w += (a->ru[i] - a->rl[i] + 1e-5*(q->ml[i] - q->mh[i]))*d->ds[i];
  return v + mu*w;
}
static void trial(ipm* q, const step* d, double al) { iterate *a = q->cur, *b = q->tri; FOR(i, NX) b->x[i] = a->x[i] + al*d->dx[i]; FOR(i, NS) b->s[i] = a->s[i] + al*d->ds[i]; residuals(q, b); barrier(q, b); }
static void dual_step(ipm* q, double al, double ad) { iterate *a = q->cur, *b = q->tri; const step* d = &q->d; double mu = q->mu; reciprocals(q, b);
  FOR(i, NE) b->y[i] = a->y[i] + al*d->dy[i];
  FOR(i, NS) { b->yi[i] = a->yi[i] + al*d->dyi[i];
    double zl = a->zl[i] + ad*d->dzl[i], zu = a->zu[i] + ad*d->dzu[i], l = mu*b->rl[i], u = mu*b->ru[i];
    double c = zl < 1e10*l ? zl : 1e10*l, e = zu < 1e10*u ? zu : 1e10*u; b->zl[i] = c > 1e-10*l ? c : 1e-10*l; b->zu[i] = e > 1e-10*u ? e : 1e-10*u; } }
static bool le(double a, double b, double base) { return a - b <= 10*DBL_EPSILON*fabs(base); }
static bool ftype(search* l, double al) { if (l->theta_ref == 0 && l->gbd_ref > 0 && l->gbd_ref < 100*DBL_EPSILON) l->gbd_ref = -DBL_EPSILON;
  return l->gbd_ref < 0 && al*pow(-l->gbd_ref, 2.3) > pow(l->theta_ref, 1.1); }
static bool armijo(search* l, double bar, double al) { return le(bar - l->bar_ref, 1e-8*al*l->gbd_ref, l->bar_ref); }
static void augment(search* l) { if (l->nf < 256) l->filter[l->nf++] = (fpoint){l->bar_ref - 1e-8*l->theta_ref, (1-1e-5)*l->theta_ref}; }
static bool acceptable(ipm* q, search* l, double al) {
  double th = q->tri->theta, bar = q->tri->bar + q->tri->f; bool ok;
  if (l->theta_max < 0) l->theta_max = 1e4*fmax(1, l->theta_ref);
  if (l->theta_min < 0) l->theta_min = 1e-4*fmax(1, l->theta_ref);
  if (th > l->theta_max || !isfinite(bar)) return false;
  if (al > 0 && ftype(l, al) && l->theta_ref < l->theta_min) ok = armijo(l, bar, al);
  else {
    if (bar > l->bar_ref) { double b = fabs(l->bar_ref) > 10 ? log10(fabs(l->bar_ref)) : 1; if (log10(bar - l->bar_ref) > 5 + b) return false; }
    ok = le(th, (1-1e-5)*l->theta_ref, l->theta_ref) || le(bar - l->bar_ref, -1e-8*l->theta_ref, l->bar_ref);
  }
  if (!ok) return false;
  FOR(i, l->nf) if (bar > l->filter[i].obj && th > l->filter[i].theta) { l->rej_filter = true; return false; }
  if (l->rej_filter) { if (++l->reject_count >= 5) l->nf = 0; } else l->reject_count = 0;
  l->rej_filter = false;
  return true;
}
static double alpha_min(ipm* q, search* l) { double g = decrease(q, q->cur, &q->d), th = q->cur->theta, a = 1e-5;
  if (g < 0 && th > 0) { a = fmin(1e-5, 1e-8*th/-g); if (th <= l->theta_min) a = fmin(a, pow(th, 1.1)/pow(-g, 2.3)); } return 0.05*a; }
static bool correct(ipm* q, search* l, double test, double* al) {  // second-order correction
  iterate *a = q->cur, *b = q->tri; double as = *al, old = 0, th = b->theta; ve ge; vs gs; static __thread step t; memcpy(ge, a->ge, sizeof ge); memcpy(gs, a->gs, sizeof gs);
  for (int c = 0; c < 4 && (c == 0 || th < 0.99*old); ++c) {
    old = th; FOR(i, NE) ge[i] += as*b->ge[i]; FOR(i, NS) gs[i] += as*b->gs[i];
    newton(q, a, ge, gs, &t); as = max_primal(q, a, t.ds); trial(q, &t, as);
    if (acceptable(q, l, test)) { q->d = t; *al = as; return true; }
    th = b->theta;
  }
  return false;
}
static bool backtrack(ipm* q, search* l, bool skip, double* al, int* steps, bool* bad) {
  double amax = max_primal(q, q->cur, q->d.ds), amin = l->wd ? amax : alpha_min(q, l), test = l->wd ? l->wd_alpha : amax; bool ok = false; *bad = false;
  *al = skip ? amax/2 : amax;
  while (*al > amin || *steps == 0) {
    trial(q, &q->d, *al); bool ev = isfinite(q->tri->theta) && isfinite(q->tri->f) && isfinite(q->tri->bar);
    ok = ev && acceptable(q, l, test); if (!ev) *bad = true;
    if (ok || l->wd) break;
    if (!*bad && *al == amax && q->cur->theta <= q->tri->theta && correct(q, l, test, al)) { ok = true; break; }
    *al /= 2; ++*steps;
  }
  if (ok && (!ftype(l, amax) || !armijo(l, q->tri->bar + q->tri->f, amax))) augment(l);
  return ok;
}
static double pd_error(ipm* q, iterate* a) { double v = norm1(a->dfx, NX)/NX + norm1(a->dfs, NS)/NS + a->theta/(NE+NS), c = 0;
  FOR(i, NS) c += fabs(a->zl[i]*a->sl[i] - q->mu*q->ml[i]) + fabs(a->zu[i]*a->su[i] - q->mu*q->mh[i]);
  return v + c/NS; }
static bool soft_step(ipm* q, search* l, bool* orig) {
  double al = fmin(max_primal(q, q->cur, q->d.ds), max_dual(q, q->cur, &q->d)); *orig = false; trial(q, &q->d, al); dual_step(q, al, al);
  if (acceptable(q, l, 0)) return *orig = true;
  derivatives(q, q->tri); dual(q->tri);
  return pd_error(q, q->tri) <= (1-1e-4)*pd_error(q, q->cur);
}
static void unwatch(ipm* q, search* l) { l->wd = false; l->theta_ref = l->wd_theta; l->bar_ref = l->wd_bar; l->gbd_ref = l->wd_gbd; iterate* t = q->cur; q->cur = q->sto; q->sto = t; q->d = q->dsto; }
static bool find_trial(ipm* q, search* l) {
  if (q->mu != l->last_mu) l->wd = false, l->short_count = 0;
  l->last_mu = q->mu;
  if (l->wd) l->theta_ref = l->wd_theta, l->bar_ref = l->wd_bar, l->gbd_ref = l->wd_gbd;
  else l->theta_ref = q->cur->theta, l->bar_ref = q->cur->bar + q->cur->f, l->gbd_ref = decrease(q, q->cur, &q->d);
  double al = 0, m = 0; int steps = 0; bool ok = false, orig;
  FOR(i, NX) m = fmax(m, fabs(q->d.dx[i])/(fabs(q->cur->x[i])+1)); FOR(i, NS) m = fmax(m, fabs(q->d.ds[i])/(fabs(q->cur->s[i])+1));
  bool tiny = m <= 10*DBL_EPSILON && q->cur->theta <= 1e-4;
  if (l->wd && tiny) unwatch(q, l), tiny = false;
  if (!l->wd && !tiny && !l->soft && l->short_count >= 10) {  // watchdog
    l->wd = true; l->wd_count = 0; l->wd_theta = q->cur->theta; l->wd_bar = q->cur->bar + q->cur->f; l->wd_gbd = decrease(q, q->cur, &q->d); l->wd_alpha = max_primal(q, q->cur, q->d.ds);
    *q->sto = *q->cur; q->dsto = q->d;
  }
  if (tiny) { trial(q, &q->d, max_primal(q, q->cur, q->d.ds)); if (l->tiny_last) l->tiny_flag = true; l->tiny_last = norminf(q->d.dy, NE) >= 1e-2 || norminf(q->d.dyi, NS) >= 1e-2; ok = true; }
  else {
    l->tiny_last = false;
    if (l->soft) { if (++l->soft_count <= 10) { ok = soft_step(q, l, &orig); if (ok && orig) l->soft = false, l->soft_count = 0; } }
    else for (bool skip = false, done = false, bad; !done;) {
      ok = backtrack(q, l, skip, &al, &steps, &bad);
      if (l->wd && ok) { l->wd = false; done = true; }
      if (l->wd && !ok) { ++l->wd_count; if (bad || l->wd_count >= 3) unwatch(q, l), skip = true; else done = true, ok = true; }
      if (!l->wd) done = true;
    }
  }
  if (!ok) { if (l->soft) return false; augment(l); ok = soft_step(q, l, &orig); if (ok && !orig) l->soft = true; return ok; }
  if (!l->soft || tiny) { dual_step(q, al, max_dual(q, q->cur, &q->d)); if (steps) ++l->short_count; else l->short_count = 0; }
  return ok;
}
static int ipm_solve(ipm* q, const double* x0, const double* par, double tol, int max_iter) {
  tables(); vx lb, ub; vs lg, ug;
  q->par = par; q->tol = tol; q->max_iter = max_iter; q->mu = 0.1; q->iter = 0; q->delta_w_last = 0; q->nfact = q->nsolve = q->neval = 0; q->rho = 1e4;
  oracle_bounds(par, lb, ub, lg, ug);
  FOR(i, NG) q->lo[i] = -INFINITY, q->hi[i] = 1e-8;
  FOR(i, NB) { double a = lb[bvar[i]], b = ub[bvar[i]]; q->lo[NG+i] = a - fmin(1e-4, 1e-8*fmax(1, fabs(a))); q->hi[NG+i] = b + fmin(1e-4, 1e-8*fmax(1, fabs(b))); }
  FOR(i, NS) { q->ml[i] = blo[i]; q->mh[i] = bhi[i]; if (!blo[i]) q->lo[i] = 0; if (!bhi[i]) q->hi[i] = 0; }
  q->cur = &q->it[0]; q->tri = &q->it[1]; q->sto = &q->it[2];
  iterate* a = q->cur; memcpy(a->x, x0, sizeof a->x); memset(a->s, 0, sizeof a->s); memset(a->y, 0, sizeof a->y); memset(a->yi, 0, sizeof a->yi); residuals(q, a);
  FOR(i, NS) { double l = q->lo[i], u = q->hi[i], s = a->gs[i];
    if (blo[i] && bhi[i]) { double pl = fmin(1e-2*fmax(1, fabs(l)), 1e-2*(u-l)), pr = fmin(1e-2*fmax(1, fabs(u)), 1e-2*(u-l)); s = fmin(fmax(s, l+pl), u-pr); }
    else s = blo[i] ? fmax(s, l + 1e-2*fmax(1, fabs(l))) : fmin(s, u - 1e-2*fmax(1, fabs(u)));
    a->gs[i] -= s; a->s[i] = s; a->zl[i] = blo[i]; a->zu[i] = bhi[i]; }
  a->theta = norm1(a->ge, NE) + norm1(a->gs, NS); a->cinf = fmax(norminf(a->ge, NE), norminf(a->gs, NS)); barrier(q, a); reciprocals(q, a); derivatives(q, a); dual(a);
  { // least-squares multipliers
    vs one, gi; ve zero = {0}; FOR(i, NS) one[i] = 1, gi[i] = a->dfs[i];
    if (factor(q, a->jac, 0, 1, one)) { kkt_solve(q, a->dfx, zero, gi, q->d.dx, q->d.dy, q->d.dyi);
      if (norminf(q->d.dy, NE) < 1e3 && norminf(q->d.dyi, NS) < 1e3) { memcpy(a->y, q->d.dy, sizeof a->y); memcpy(a->yi, q->d.dyi, sizeof a->yi); dual(a); } }
  }
  search l = {.theta_min = -1, .theta_max = -1, .last_mu = -1}; 
  for (;; ++q->iter) {
    a = q->cur;
    if (emu(q, a, 0) <= tol && a->cinf <= 1e-4) return IPM_OK;
    if (q->iter > max_iter) return IPM_MAX_ITER;  // one more step than max_iter, as Fatrop
    { // barrier parameter
      double mu = q->mu, err = emu(q, a, mu); bool tiny = l.tiny_flag, done = false; l.tiny_flag = false;
      while ((err < 10*mu || tiny) && !done) {
        double nw = fmax(fmin(0.2*mu, pow(mu, 1.5)), fmin(tol, 1e-4)/11); bool ch = nw != mu; mu = q->mu = nw;
        if (!ch) done = true; else { err = emu(q, a, mu); done = err > 10*mu; }
        if (done && ch) l.reject_count = 0, l.rej_filter = false, l.nf = 0;
        tiny = false;
      }
      barrier(q, a);
    }
    { double lam[NE+NG] __attribute__((aligned(16))), one __attribute__((aligned(16))) = 1; memcpy(lam, a->y, sizeof a->y); memcpy(lam+NE, a->yi, NG*sizeof(double)); oracle_hess(a->x, par, &one, lam, q->hess); }
    double dw = 0; vs D;
    for (bool try1 = true;; ) {
      slack_system(q, a, dw, D);
      if (factor(q, a->jac, q->hess, dw, D)) break;
      if (try1) dw = q->delta_w_last == 0 ? 1e-4 : fmax(q->delta_w_last/3, 1e-20), try1 = false; else dw *= q->delta_w_last == 0 ? 100 : 8;
      if (!(dw <= 1e40)) return IPM_STEP;
    }
    if (dw > 0) q->delta_w_last = dw;
    q->delta_w = dw; newton(q, a, a->ge, a->gs, &q->d);
#ifdef TRACE
    printf("%3d mu %.1e f %.8e theta %.3e emu %.3e dw %.1e |dx| %.3e nf %d\n", q->iter, q->mu, a->f, a->theta, emu(q, a, 0), dw, norminf(q->d.dx, NX), l.nf);
#endif
    if (!find_trial(q, &l)) return IPM_RESTO;
    iterate* t = q->cur; q->cur = q->tri; q->tri = t; derivatives(q, q->cur); dual(q->cur);
  }
}
