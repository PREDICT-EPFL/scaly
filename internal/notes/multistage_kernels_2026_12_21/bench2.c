// M=2, T=10: 9 stages D 6x6, B 4x6, then D 10x10.  gen_* = Scaly's loop bodies; bf_* = the BLASFEO calls of PIQP; ref_* = hand-written C, same algebra
#define _GNU_SOURCE
#include "regions.c"
#include "data.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef BF
#include <blasfeo.h>
#endif
enum { NS = 9, N = 64, P = 44, M = 60 };
#define A64 __attribute__((aligned(64)))
static double delta[1], xreg[N], zreg[M], zri[M], out1d[1], sqz[M], rx[N], ry[P], rz[M];
static double A64 Lb[NS*36], A64 Ln[100], A64 Cb[NS*24], A64 W1[4096], A64 W2[4096], A64 x[N], A64 y[P], A64 z[M], A64 wz[M], A64 s0l[36], A64 l1[32], A64 l2[54], A64 l3[54], A64 l4[12];
static uint8_t ok;
#define FARGS P_D0,P_D1,P_D2,AT_D0,AT_D1,AT_D2,AT_B0,AT_B1,GT_D0,GT_D1,GT_D2,AtA_D0,AtA_D1,AtA_D2,AtA_B0,AtA_B1,delta,xreg,zreg,&ok,out1d,zri,Lb,Ln,Cb,W1
#define KARGS delta,zri,Lb,Ln,Cb,P_D0,P_D1,P_D2,AT_D0,AT_D1,AT_D2,AT_B0,AT_B1,GT_D0,GT_D1,GT_D2,rx,ry,rz,x,y,z,wz,W2
#define LOC l1,l2,l3,l4

// ---------- hand-written: the factor stored as U = L^T beside C^T, one 6x10 row-major panel [U | C^T] per stage, reciprocal pivots ----------
typedef double v4 __attribute__((vector_size(32), aligned(8), may_alias));
typedef double v2 __attribute__((vector_size(16), aligned(8), may_alias));
#define V4(p) (*(v4*)(p))
#define V2(p) (*(v2*)(p))
static double A64 Up[NS*60], A64 ri[NS*6], A64 Un[100], A64 rin[10], A64 DD[NS*36], A64 BB[NS*24], A64 DN0[100];
#define NI __attribute__((noinline,noclone))
NI int ref_stage_factor(const double* restrict D, const double* restrict B, double* restrict U, double* restrict r, double* restrict S) {
  int good = 1; v4 s0={0},s1={0},s2={0},s3={0};
  for (int i = 0; i < NS; i++, D += 36, B += 24, U += 60, r += 6) {
    // row j of [D | B^T], lower triangle of D read by columns
    for (int j = 0; j < 6; j++) { for (int c = j; c < 6; c++) U[j*10+c] = D[c*6+j]; for (int c = 0; c < 4; c++) U[j*10+6+c] = B[c*6+j]; }
    V4(U) -= s0; V4(U+10) -= s1; V4(U+20) -= s2; V4(U+30) -= s3;   // D - C C^T
    s0=s1=s2=s3=(v4){0};
#pragma GCC unroll 6
    for (int j = 0; j < 6; j++) {
      v4 a = V4(U+j*10); v2 b = V2(U+j*10+4); v4 c = V4(U+j*10+6);
#pragma GCC unroll 6
      for (int k = 0; k < j; k++) { double u = U[k*10+j]; if (j < 4) a -= u*V4(U+k*10); b -= u*V2(U+k*10+4); c -= u*V4(U+k*10+6); }
      double piv = j < 4 ? a[j & 3] : b[j & 1];
      good &= 2.220446049250313e-16*fabs(D[j*7]) < piv;
      double q = 1.0/sqrt(piv); r[j] = q;
      if (j < 4) V4(U+j*10) = a*q; V2(U+j*10+4) = b*q; c *= q; V4(U+j*10+6) = c;
      s0 += c[0]*c; s1 += c[1]*c; s2 += c[2]*c; s3 += c[3]*c;      // C C^T
    }
  }
  V4(S)=s0; V4(S+4)=s1; V4(S+8)=s2; V4(S+12)=s3; return good;
}
NI int ref_factor_last(const double* restrict D, double* restrict U, double* restrict r) {
  int good = 1;
#pragma GCC unroll 10
  for (int j = 0; j < 10; j++) {
    double w[10]; for (int c_ = j; c_ < 10; c_++) w[c_] = D[c_*10+j]; for (int c_ = 0; c_ < j; c_++) w[c_] = 0; v4 a = V4(w), b = V4(w+4); v2 c = V2(w+8);
#pragma GCC unroll 10
    for (int k = 0; k < j; k++) { double u = U[k*10+j]; if (j < 4) a -= u*V4(U+k*10); if (j < 8) b -= u*V4(U+k*10+4); c -= u*V2(U+k*10+8); }
    double piv = j < 4 ? a[j&3] : j < 8 ? b[j&3] : c[j&1];
    good &= 2.220446049250313e-16*fabs(D[j*11]) < piv;
    double q = 1.0/sqrt(piv); r[j] = q;
    if (j < 4) V4(U+j*10) = a*q; if (j < 8) V4(U+j*10+4) = b*q; V2(U+j*10+8) = c*q;
  }
  return good;
}
NI void ref_forward(const double* restrict U, const double* restrict r, const double* restrict b, double* restrict yy, double* restrict u) {
  v4 c = {0}; 
  for (int i = 0; i < NS; i++, U += 60, r += 6, b += 6, yy += 6) {
    v4 a = V4(b) - c; v2 d = V2(b+4); c = (v4){0};
#pragma GCC unroll 6
    for (int j = 0; j < 6; j++) { double t = (j < 4 ? a[j&3] : d[j&1])*r[j]; yy[j] = t; if (j < 3) a -= t*V4(U+j*10); if (j < 5) d -= t*V2(U+j*10+4); c += t*V4(U+j*10+6); }
  }
  V4(u) = c;
}
NI void ref_last(const double* restrict U, const double* restrict r, const double* restrict b, const double* restrict u, double* restrict xx) {
  double t[10]; for (int j = 0; j < 10; j++) t[j] = b[j] - (j < 4 ? u[j] : 0.0);
#pragma GCC unroll 10
  for (int j = 0; j < 10; j++) { double q = t[j]*r[j]; t[j] = q;
#pragma GCC unroll 10
    for (int k = j+1; k < 10; k++) t[k] -= q*U[j*10+k]; }
#pragma GCC unroll 10
  for (int j = 9; j >= 0; j--) { double q = t[j];
#pragma GCC unroll 10
    for (int k = 9; k > j; k--) q -= U[j*10+k]*t[k]; t[j] = q*r[j]; }
  memcpy(xx, t, sizeof t);
}
NI void ref_backward(const double* restrict U, const double* restrict r, const double* restrict yy, const double* restrict xn, double* restrict xx) {
  v4 w = V4(xn);
  for (int i = NS-1; i >= 0; i--) {
    const double *Ui = U+i*60, *ri_ = r+i*6; double q[6];
#pragma GCC unroll 6
    for (int j = 0; j < 6; j++) { v4 p = V4(Ui+j*10+6)*w; q[j] = yy[i*6+j] - ((p[0]+p[1])+(p[2]+p[3])); }
#pragma GCC unroll 6
    for (int j = 5; j >= 0; j--) { double s = q[j];
#pragma GCC unroll 6
      for (int k = 5; k > j; k--) s -= Ui[j*10+k]*q[k]; q[j] = s*ri_[j]; }
    memcpy(xx+i*6, q, sizeof q); w = V4(q);
  }
}
// same dense blocks as the generated right-hand side, one loop per segment instead of one guarded loop over all 64 entries
NI void ref_rhs(double* restrict s, double* restrict w) {
  double di = 1.0/delta[0], nx[4], nn[4] = {0};
  for (int i = 0; i < M; i++) w[i] = zri[i]*rz[i];
  for (int i = 0; i < NS+1; i++) {
    int last = i == NS, d = last ? 10 : 6, p = i ? 4 : 8, yo = i ? 4+4*i : 0;
    const double *G = last ? GT_D2 : i ? GT_D1+(i-1)*36 : GT_D0, *A = last ? AT_D2 : i ? AT_D1+(i-1)*24 : AT_D0, *B = i ? AT_B1+(i-1)*16 : AT_B0;
    if (!last) for (int c = 0; c < 4; c++) { double a = 0; for (int k = 0; k < p; k++) a += B[c*p+k]*ry[yo+k]; nx[c] = a; }
    for (int c = 0; c < d; c++) { double g = 0, a = c < 4 ? nn[c] : 0.0; for (int k = 0; k < 6; k++) g += G[c*6+k]*w[6*i+k]; for (int k = 0; k < p; k++) a += A[c*p+k]*ry[yo+k]; s[6*i+c] = rx[6*i+c]+g+di*a; }
    memcpy(nn, nx, sizeof nn);
  }
}
// ---------- BLASFEO, as PIQP's factor_kkt and solve_llt_in_place ----------
#ifdef BF
static struct blasfeo_dmat Dm[NS+1], Dw[NS+1], Lm[NS+1], Bm[NS], Cm[NS]; static struct blasfeo_dvec bv[NS+1], xv[NS+1];
static void bf_setup(void) {
  double cm[100];
  for (int i = 0; i <= NS; i++) { int d = i < NS ? 6 : 10; double* D = i < NS ? DD+i*36 : DN0;
    for (int r = 0; r < d; r++) for (int c = 0; c < d; c++) cm[c*d+r] = D[r*d+c];
    blasfeo_allocate_dmat(d,d,&Dm[i]); blasfeo_allocate_dmat(d,d,&Dw[i]); blasfeo_allocate_dmat(d,d,&Lm[i]); blasfeo_allocate_dvec(d,&bv[i]); blasfeo_allocate_dvec(d,&xv[i]);
    blasfeo_pack_dmat(d,d,cm,d,&Dm[i],0,0); blasfeo_pack_dmat(d,d,cm,d,&Dw[i],0,0);
    if (i < NS) { blasfeo_allocate_dmat(4,6,&Bm[i]); blasfeo_allocate_dmat(4,6,&Cm[i]); for (int r=0;r<4;r++) for (int c=0;c<6;c++) cm[c*4+r]=BB[i*24+r*6+c]; blasfeo_pack_dmat(4,6,cm,4,&Bm[i],0,0); } }
}
NI void bf_stage_factor(void) { for (int i = 0; i < NS; i++) { if (i) blasfeo_dsyrk_ln(4,6,-1.0,&Cm[i-1],0,0,&Cm[i-1],0,0,1.0,&Dm[i],0,0,&Dw[i],0,0); blasfeo_dpotrf_l(6,i?&Dw[i]:&Dm[i],0,0,&Lm[i],0,0); blasfeo_dtrsm_rltn(4,6,1.0,&Lm[i],0,0,&Bm[i],0,0,&Cm[i],0,0); } }
NI void bf_factor_last(void) { blasfeo_dpotrf_l(10,&Dw[NS],0,0,&Lm[NS],0,0); }
NI void bf_forward(void) { for (int i = 0; i < NS; i++) { if (i) { blasfeo_dgemv_n(4,6,-1.0,&Cm[i-1],0,0,&xv[i-1],0,1.0,&bv[i],0,&xv[i],0); blasfeo_dveccp(2,&bv[i],4,&xv[i],4); blasfeo_dtrsv_lnn(6,&Lm[i],0,0,&xv[i],0,&xv[i],0);} else blasfeo_dtrsv_lnn(6,&Lm[i],0,0,&bv[i],0,&xv[i],0); } }
NI void bf_last(void) { blasfeo_dgemv_n(4,6,-1.0,&Cm[NS-1],0,0,&xv[NS-1],0,1.0,&bv[NS],0,&xv[NS],0); blasfeo_dveccp(6,&bv[NS],4,&xv[NS],4); blasfeo_dtrsv_lnn(10,&Lm[NS],0,0,&xv[NS],0,&xv[NS],0); blasfeo_dtrsv_ltn(10,&Lm[NS],0,0,&xv[NS],0,&xv[NS],0); }
NI void bf_backward(void) { for (int i = NS-1; i >= 0; i--) { blasfeo_dgemv_t(4,6,-1.0,&Cm[i],0,0,&xv[i+1],0,1.0,&xv[i],0,&xv[i],0); blasfeo_dtrsv_ltn(6,&Lm[i],0,0,&xv[i],0,&xv[i],0); } }
#endif

static double A64 DA[NS*36], A64 BA[NS*24], A64 DNA[100];
// the generated assembly's algebra with dense blocks: lower triangles only, one pass, one loop per segment (S of the last stage not subtracted)
NI void ref_assemble(int diag) {
  double di = 1.0/delta[0];
  for (int i = 0; i < M; i++) zri[i] = 1.0/zreg[i];
  for (int i = 0; i < NS+1; i++) {
    int last = i == NS, d = last ? 10 : 6;
    const double *G = last ? GT_D2 : i ? GT_D1+(i-1)*36 : GT_D0, *Pb = last ? P_D2 : i ? P_D1+(i-1)*36 : P_D0, *Q = last ? AtA_D2 : i ? AtA_D1+(i-1)*36 : AtA_D0;
    double *D = last ? DNA : DA+i*36;
    for (int r = 0; r < d; r++) for (int c = 0; c < d; c++) D[r*d+c] = di*Q[r*d+c];
    if (diag) for (int r = 0; r < d; r++) D[r*d+r] += Pb[r*d+r] + (r < 6 ? G[r*6+r]*G[r*6+r]*zri[i*6+r] : 0.0);
    else for (int r = 0; r < d; r++) { double g[6]; for (int k = 0; k < 6; k++) g[k] = G[r*6+k]*zri[i*6+k]; for (int c = 0; c <= r; c++) { double a = 0; for (int k = 0; k < 6; k++) a += g[k]*G[c*6+k]; D[r*d+c] += Pb[r*d+c] + a; } }
    for (int r = 0; r < d; r++) D[r*d+r] += xreg[6*i+r];
    if (!last) { const double* E = i ? AtA_B1+(i-1)*24 : AtA_B0; for (int k = 0; k < 24; k++) BA[i*24+k] = di*E[k]; }
  }
}
NI void ref_rhs_diag(double* restrict s, double* restrict w) {
  double di = 1.0/delta[0], nx[4], nn[4] = {0};
  for (int i = 0; i < M; i++) w[i] = zri[i]*rz[i];
  for (int i = 0; i < NS+1; i++) {
    int last = i == NS, d = last ? 10 : 6, p = i ? 4 : 8, yo = i ? 4+4*i : 0;
    const double *G = last ? GT_D2 : i ? GT_D1+(i-1)*36 : GT_D0, *A = last ? AT_D2 : i ? AT_D1+(i-1)*24 : AT_D0, *B = i ? AT_B1+(i-1)*16 : AT_B0;
    if (!last) for (int c = 0; c < 4; c++) nx[c] = B[c*p+(i?c:4+c)]*ry[yo+(i?c:4+c)];
    for (int c = 0; c < d; c++) { double a = c < 4 ? nn[c] : 0.0; for (int k = 0; k < p; k++) a += A[c*p+k]*ry[yo+k]; s[6*i+c] = rx[6*i+c]+(c < 6 ? G[c*6+c]*w[6*i+c] : 0.0)+di*a; }
    memcpy(nn, nx, sizeof nn);
  }
}
NI void ref_recover(const double* restrict xx, double* restrict yo_, double* restrict zo, int diag) {
  double di = 1.0/delta[0];
  for (int i = 0; i < NS+1; i++) {
    int last = i == NS, d = last ? 10 : 6, p = i ? 4 : 8, yo = i ? 4+4*i : 0;
    const double *G = last ? GT_D2 : i ? GT_D1+(i-1)*36 : GT_D0, *A = last ? AT_D2 : i ? AT_D1+(i-1)*24 : AT_D0, *B = i ? AT_B1+(i-1)*16 : AT_B0;
    double t[8] = {0}, g[6] = {0};
    for (int c = 0; c < d; c++) { double v = xx[6*i+c]; for (int k = 0; k < p; k++) t[k] += A[c*p+k]*v; if (!diag) for (int k = 0; k < 6; k++) g[k] += G[c*6+k]*v; else if (c < 6) g[c] = G[c*6+c]*v; }
    if (!last) for (int c = 0; c < 4; c++) { double v = xx[6*i+6+c]; if (diag) t[i?c:4+c] += B[c*p+(i?c:4+c)]*v; else for (int k = 0; k < p; k++) t[k] += B[c*p+k]*v; }
    for (int k = 0; k < p; k++) yo_[yo+k] = di*(t[k]-ry[yo+k]);
    for (int k = 0; k < 6; k++) zo[6*i+k] = (g[k]-rz[6*i+k])*zri[6*i+k];
  }
}
#ifdef BF
static struct blasfeo_dmat Pm[NS+1], GTm[NS+1], GTs[NS+1], GtG[NS+1], Qm[NS+1], QB[NS], ATm[NS+1], ABm[NS], Km[NS+1], KB[NS]; static struct blasfeo_dvec gs[NS+1], xr[NS+1], yv[NS+1], zv[NS+1], rv[NS+1];
static void pk(struct blasfeo_dmat* m, int r, int c, const double* a) { blasfeo_allocate_dmat(r,c,m); double t[100]; for (int i=0;i<r;i++) for (int j=0;j<c;j++) t[j*r+i]=a[i*c+j]; blasfeo_pack_dmat(r,c,t,r,m,0,0); }
static void bf_setup2(void) {
  for (int i = 0; i <= NS; i++) { int last = i==NS, d = last?10:6, p = i?4:8;
    pk(&Pm[i],d,d,last?P_D2:i?P_D1+(i-1)*36:P_D0); pk(&Qm[i],d,d,last?AtA_D2:i?AtA_D1+(i-1)*36:AtA_D0); pk(&GTm[i],d,6,last?GT_D2:i?GT_D1+(i-1)*36:GT_D0); pk(&ATm[i],d,p,last?AT_D2:i?AT_D1+(i-1)*24:AT_D0);
    blasfeo_allocate_dmat(d,6,&GTs[i]); blasfeo_allocate_dmat(d,d,&GtG[i]); blasfeo_allocate_dmat(d,d,&Km[i]); blasfeo_dgese(d,d,0.0,&GtG[i],0,0);
    blasfeo_allocate_dvec(6,&gs[i]); blasfeo_allocate_dvec(d,&xr[i]); blasfeo_allocate_dvec(p,&yv[i]); blasfeo_allocate_dvec(6,&zv[i]); blasfeo_allocate_dvec(d,&rv[i]); blasfeo_pack_dvec(d,xreg+6*i,1,&xr[i],0);
    if (!last) { pk(&QB[i],4,6,i?AtA_B1+(i-1)*24:AtA_B0); pk(&ABm[i],4,p,i?AT_B1+(i-1)*16:AT_B0); blasfeo_allocate_dmat(4,6,&KB[i]); } }
}
NI void bf_assemble(void) {
  double di = 1.0/delta[0], sq[M]; for (int i=0;i<M;i++) zri[i]=1.0/zreg[i]; for (int i=0;i<M;i++) sq[i]=sqrt(zri[i]);
  for (int i = 0; i <= NS; i++) { int d = i==NS?10:6; blasfeo_pack_dvec(6,sq+6*i,1,&gs[i],0); blasfeo_dgemm_nd(d,6,1.0,&GTm[i],0,0,&gs[i],0,0.0,&GTs[i],0,0,&GTs[i],0,0); blasfeo_dsyrk_ln(d,6,1.0,&GTs[i],0,0,&GTs[i],0,0,0.0,&GtG[i],0,0,&GtG[i],0,0);
    blasfeo_dtrcp_l(d,&Pm[i],0,0,&Km[i],0,0); blasfeo_dgead(d,d,di,&Qm[i],0,0,&Km[i],0,0); blasfeo_dgead(d,d,1.0,&GtG[i],0,0,&Km[i],0,0); blasfeo_ddiaad(d,1.0,&xr[i],0,&Km[i],0,0); if (i<NS) blasfeo_dgecpsc(4,6,di,&QB[i],0,0,&KB[i],0,0); }
}
NI void bf_rhs(double* out) {
  double di = 1.0/delta[0], w[M]; for (int i=0;i<M;i++) w[i]=zri[i]*rz[i];
  for (int i = 0; i <= NS; i++) { int d=i==NS?10:6,p=i?4:8; blasfeo_pack_dvec(d,rx+6*i,1,&rv[i],0); blasfeo_pack_dvec(p,ry+(i?4+4*i:0),1,&yv[i],0); blasfeo_pack_dvec(6,w+6*i,1,&zv[i],0); }
  for (int i = 0; i <= NS; i++) { int d=i==NS?10:6,p=i?4:8; blasfeo_dgemv_n(d,6,1.0,&GTm[i],0,0,&zv[i],0,1.0,&rv[i],0,&rv[i],0); blasfeo_dgemv_n(d,p,di,&ATm[i],0,0,&yv[i],0,1.0,&rv[i],0,&rv[i],0); if (i) { int q=i>1?4:8; blasfeo_dgemv_n(4,q,di,&ABm[i-1],0,0,&yv[i-1],0,1.0,&rv[i],0,&rv[i],0); } }
  if (out) for (int i = 0; i <= NS; i++) blasfeo_unpack_dvec(i==NS?10:6,&rv[i],0,out+6*i,1);
}
NI void bf_recover(double* xo, double* yo_, double* zo) {
  double di = 1.0/delta[0];
  for (int i = 0; i <= NS; i++) { int d=i==NS?10:6,p=i?4:8; blasfeo_dgemv_t(d,p,di,&ATm[i],0,0,&xv[i],0,0.0,&yv[i],0,&yv[i],0); if (i<NS) blasfeo_dgemv_t(4,p,di,&ABm[i],0,0,&xv[i+1],0,1.0,&yv[i],0,&yv[i],0); blasfeo_dgemv_t(d,6,1.0,&GTm[i],0,0,&xv[i],0,0.0,&zv[i],0,&zv[i],0); }
  for (int i = 0; i <= NS; i++) { int d=i==NS?10:6,p=i?4:8; blasfeo_unpack_dvec(d,&xv[i],0,xo+6*i,1); blasfeo_unpack_dvec(p,&yv[i],0,yo_+(i?4+4*i:0),1); blasfeo_unpack_dvec(6,&zv[i],0,zo+6*i,1); }
  for (int i=0;i<P;i++) yo_[i]-=di*ry[i]; for (int i=0;i<M;i++) zo[i]=(zo[i]-rz[i])*zri[i];
}
#endif
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
static int cmp(const void*a,const void*b){double u=*(double*)a,v=*(double*)b;return(u>v)-(u<v);}
#ifndef BATCH
#define BATCH 200
#endif
#define TIME(l,...) do{double ts[301];for(int w=0;w<400;w++){__VA_ARGS__;}for(int b=0;b<301;b++){double t=now();for(int r=0;r<BATCH;r++){__VA_ARGS__;__asm__ volatile("":::"memory");}ts[b]=(now()-t)/BATCH;}qsort(ts,301,8,cmp);printf("%-22s %8.1f ns  (p10 %.1f p90 %.1f)\n",l,ts[150],ts[30],ts[270]);fflush(stdout);}while(0)
static double rnd(void){static unsigned long long s=12345;s=s*6364136223846793005ULL+1442695040888963407ULL;return(s>>11)*(1.0/9007199254740992.0);}
static double dmax(const double*a,const double*b,int n){double e=0,m=0;for(int i=0;i<n;i++){e=fmax(e,fabs(a[i]-b[i]));m=fmax(m,fabs(b[i]));}return e/m;}
int main(void){
  delta[0]=1e-4; for(int i=0;i<N;i++){xreg[i]=1e-6;rx[i]=rnd()-.5;} for(int i=0;i<M;i++){zreg[i]=exp(6*rnd()-3);rz[i]=rnd()-.5;} for(int i=0;i<P;i++)ry[i]=rnd()-.5;
  // whole functions first, as the reference the regions must reproduce
  static double L_[NS*36],Ln_[100],C_[NS*24],x_[N],y_[P],z_[M]; static double Wr[4096];
  factor_kkt_21_raw(P_D0,P_D1,P_D2,AT_D0,AT_D1,AT_D2,AT_B0,AT_B1,GT_D0,GT_D1,GT_D2,AtA_D0,AtA_D1,AtA_D2,AtA_B0,AtA_B1,delta,xreg,zreg,&ok,out1d,zri,L_,Ln_,C_,Wr);
  kkt_solve_23_raw(delta,zri,L_,Ln_,C_,P_D0,P_D1,P_D2,AT_D0,AT_D1,AT_D2,AT_B0,AT_B1,GT_D0,GT_D1,GT_D2,rx,ry,rz,x_,y_,z_,wz,Wr);
  double v3=1.0/delta[0];
  gen_assemble(FARGS,s0l); memcpy(DD,W1,sizeof DD); memcpy(BB,W1+328,sizeof BB);
  gen_stage_factor(FARGS,s0l); static double Sg[36]; memcpy(Sg,s0l,sizeof Sg); static double sq[60]; memcpy(sq,W1+616,sizeof sq);
  gen_assemble_last(FARGS,s0l,v3); memcpy(DN0,W1+616,sizeof DN0); gen_factor_last(FARGS);
  gen_rhs(KARGS,LOC); static double rhs[N]; memcpy(rhs,W2,sizeof rhs); gen_forward(KARGS,LOC); static double u1[12],ys[54]; memcpy(u1,l1,sizeof u1); memcpy(ys,l2,sizeof ys); gen_last(KARGS,LOC); static double xn[10]; memcpy(xn,W2,sizeof xn); gen_backward(KARGS,LOC); static double xs[54]; memcpy(xs,l3,sizeof xs); gen_recover(KARGS,LOC);
  printf("ok %d; regions vs whole function: L %.1e LN %.1e C %.1e x %.1e y %.1e z %.1e\n",ok,dmax(Lb,L_,NS*36),dmax(Ln,Ln_,100),dmax(Cb,C_,NS*24),dmax(x,x_,N),dmax(y,y_,P),dmax(z,z_,M));
  double S4[16],uu[4],yy[54],xnr[10],xx[54],rr[N],ww[M]; int g1=ref_stage_factor(DD,BB,Up,ri,S4), g2=ref_factor_last(DN0,Un,rin);
  ref_rhs(rr,ww); ref_forward(Up,ri,rhs,yy,uu); ref_last(Un,rin,rhs+54,uu,xnr); ref_backward(Up,ri,yy,xnr,xx);
  printf("hand-written vs generated: ok %d %d rhs %.1e y %.1e xN %.1e x %.1e\n",g1,g2,dmax(rr,rhs,N),dmax(yy,ys,54),dmax(xnr,xn,10),dmax(xx,x_,54));
#ifdef BF
  bf_setup(); for(int i=0;i<=NS;i++) blasfeo_pack_dvec(i<NS?6:10,rhs+6*i,1,&bv[i],0);
  bf_stage_factor(); blasfeo_dsyrk_ln(4,6,0.0,&Cm[NS-1],0,0,&Cm[NS-1],0,0,1.0,&Dm[NS],0,0,&Dw[NS],0,0); bf_factor_last(); bf_forward(); bf_last(); bf_backward();
  double xb[N]; for(int i=0;i<=NS;i++) blasfeo_unpack_dvec(i<NS?6:10,&xv[i],0,xb+6*i,1); printf("BLASFEO vs generated: x %.1e\n",dmax(xb,x_,N));
#endif

  { double r2[N],w2[M],y2[P],z2[M]; double e=0,m=0;
    for(int dg=0;dg<2;dg++){ ref_assemble(dg); e=m=0; for(int i=0;i<NS;i++)for(int r=0;r<6;r++)for(int c=0;c<=r;c++){double a=DA[i*36+r*6+c],b=DD[i*36+r*6+c];e=fmax(e,fabs(a-b));m=fmax(m,fabs(b));}
      printf("ref assemble(diag %d): D %.1e B %.1e; ",dg,e/m,dmax(BA,BB,NS*24)); if(dg)ref_rhs_diag(r2,w2);else ref_rhs(r2,w2); ref_recover(x_,y2,z2,dg); printf("rhs %.1e y %.1e z %.1e\n",dmax(r2,rhs,N),dmax(y2,y_,P),dmax(z2,z_,M)); }
#ifdef BF
    bf_setup2(); bf_assemble(); bf_rhs(r2); double x2[N]; for(int i=0;i<=NS;i++) blasfeo_pack_dvec(i<NS?6:10,x_+6*i,1,&xv[i],0); bf_recover(x2,y2,z2); e=0; for(int i=0;i<NS;i++)for(int r=0;r<6;r++)for(int c=0;c<=r;c++) e=fmax(e,fabs(BLASFEO_DMATEL(&Km[i],r,c)-DD[i*36+r*6+c])); printf("bf assemble D %.1e rhs %.1e y %.1e z %.1e\n",e/m,dmax(r2,rhs,N),dmax(y2,y_,P),dmax(z2,z_,M));
#endif
  }
  double r2[N],w2[M],y2[P],z2[M],x2[N]; (void)x2;
#ifdef COUNT
#undef TIME
#define TIME(l,...) do{ __VA_ARGS__; }while(0)
#endif
  TIME("WHOLE factor_kkt", factor_kkt_21_raw(FARGS));
  TIME("gen assemble", gen_assemble(FARGS,s0l));
  TIME("gen stage factor x9", memcpy(W1,DD,sizeof DD); memcpy(W1+328,BB,sizeof BB); gen_stage_factor(FARGS,s0l));
  TIME("  (its two copies)", memcpy(W1,DD,sizeof DD); memcpy(W1+328,BB,sizeof BB));
  TIME("gen assemble last", memcpy(W1+616,sq,sizeof sq); gen_assemble_last(FARGS,s0l,v3));
  memcpy(W1+616,DN0,sizeof DN0); TIME("gen factor last", gen_factor_last(FARGS));
  TIME("ref stage factor x9", ref_stage_factor(DD,BB,Up,ri,S4)); TIME("ref factor last", ref_factor_last(DN0,Un,rin));
#ifdef BF
  TIME("bf  stage factor x9", bf_stage_factor()); TIME("bf  factor last", bf_factor_last());
#endif
  TIME("ref assemble all", ref_assemble(0)); TIME("ref assemble all, diag", ref_assemble(1));
#ifdef BF
  TIME("bf  assemble all", bf_assemble());
#endif
  TIME("WHOLE kkt_solve", kkt_solve_23_raw(KARGS));
  TIME("gen rhs", gen_rhs(KARGS,LOC)); 
  TIME("gen forward x9", gen_forward(KARGS,LOC));
  TIME("gen last fwd+bwd", W2[54]=rhs[54]; gen_last(KARGS,LOC));
  TIME("gen backward x9", gen_backward(KARGS,LOC));
  TIME("gen recover", memcpy(W2,xn,sizeof xn); gen_recover(KARGS,LOC));
  TIME("ref rhs, diag", ref_rhs_diag(r2,w2)); TIME("ref recover", ref_recover(x_,y2,z2,0)); TIME("ref recover, diag", ref_recover(x_,y2,z2,1));
#ifdef BF
  TIME("bf  rhs", bf_rhs(0)); TIME("bf  recover", bf_recover(x2,y2,z2));
#endif
  TIME("ref rhs", ref_rhs(rr,ww)); TIME("ref forward x9", ref_forward(Up,ri,rhs,yy,uu)); TIME("ref last fwd+bwd", ref_last(Un,rin,rhs+54,uu,xnr)); TIME("ref backward x9", ref_backward(Up,ri,yy,xnr,xx));
#ifdef BF
  TIME("bf  forward x9", bf_forward()); TIME("bf  last fwd+bwd", bf_last()); TIME("bf  backward x9", bf_backward());
#endif
  return 0; }
