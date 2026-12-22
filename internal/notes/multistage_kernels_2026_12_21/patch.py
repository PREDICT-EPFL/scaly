t=open('bench.c').read()
# last-stage reference: read row j of the upper triangle from column j of the lower one
t=t.replace("v4 a = V4(D+j*10), b = V4(D+j*10+4); v2 c = V2(D+j*10+8);","double w[10]; for (int c_ = j; c_ < 10; c_++) w[c_] = D[c_*10+j]; for (int c_ = 0; c_ < j; c_++) w[c_] = 0; v4 a = V4(w), b = V4(w+4); v2 c = V2(w+8);")
new=r'''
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
static double now(void)'''
t=t.replace("static double now(void)",new,1)
chk=r'''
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
  TIME("WHOLE factor_kkt",'''
t=t.replace('''  TIME("WHOLE factor_kkt",''',chk,1)
t=t.replace('''  TIME("WHOLE kkt_solve"''','''  TIME("ref assemble all", ref_assemble(0)); TIME("ref assemble all, diag", ref_assemble(1));
#ifdef BF
  TIME("bf  assemble all", bf_assemble());
#endif
  TIME("WHOLE kkt_solve"''',1)
t=t.replace('''  TIME("ref rhs",''','''  TIME("ref rhs, diag", ref_rhs_diag(r2,w2)); TIME("ref recover", ref_recover(x_,y2,z2,0)); TIME("ref recover, diag", ref_recover(x_,y2,z2,1));
#ifdef BF
  TIME("bf  rhs", bf_rhs(0)); TIME("bf  recover", bf_recover(x2,y2,z2));
#endif
  TIME("ref rhs",''',1)
open('bench2.c','w').write(t)
