static inline void eval_A_xn_and_AT_xt_34_raw(const double* in_AT_D0, const double* in_AT_D1, const double* in_AT_D2, const double* in_AT_B0, const double* in_AT_B1, const double* in_xn, const double* in_xt, double* out0, double* out1) {
  double u[28], w[24], t[28], g[28];
  const nv z = NZERO;
  /* first stage: 24 rows, D0 (16 x 24) and B0 (12 x 24) */
  nsq_gemv2(1, 16, 24, in_AT_D0, in_xn, in_xt, u, out1);
  nsq_gemv2(0, 12, 24, in_AT_B0, in_xn + 16, in_xt, w, g);
  for (long i = 0; i < 24; i += 2) NST(out0 + i, NLD(u + i) + NLD(w + i));
#pragma clang loop unroll(disable)
  for (long k = 0; k < 8; ++k) {
    double v[12];
    const double* nx = k < 7 ? in_xn + 32 + 16 * k : in_xn + 144;
    for (long i = 0; i < 12; i += 2) NST(v + i, k < 7 ? NLD(nx + i) + z : z + NLD(nx + i));
    nsq_gemv2(0, 16, 12, in_AT_D1 + 192 * k, in_xn + 16 + 16 * k, in_xt + 24 + 12 * k, u, t);
    double* o = out1 + 16 + 16 * k;
    for (long i = 0; i < 12; i += 2) NST(o + i, NLD(t + i) + NLD(g + i));
    NST(o + 12, NLD(t + 12)); NST(o + 14, NLD(t + 14));
    nsq_gemv2(0, 12, 12, in_AT_B1 + 144 * k, v, in_xt + 24 + 12 * k, w, g);
    for (long i = 0; i < 12; i += 2) NST(out0 + 24 + 12 * k + i, NLD(u + i) + NLD(w + i));
  }
  nsq_gemv2(0, 28, 12, in_AT_D2, in_xn + 144, in_xt + 120, u, t);
  for (long i = 0; i < 12; i += 2) { NST(out0 + 120 + i, NLD(u + i)); NST(out1 + 144 + i, NLD(t + i) + NLD(g + i)); }
  for (long i = 12; i < 28; i += 2) NST(out1 + 144 + i, NLD(t + i));
}
