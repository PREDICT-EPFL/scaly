/* Forward step of one 16-wide block: solve T v = s, then g = B v (12 x 16). Single accumulators in ascending order. */
#define F1(i, j) (s##i = (s##i - (T[16 * i + j] * v##j)))
#define F4(i, a, b, c, d) F1(i, a); F1(i, b); F1(i, c); F1(i, d)
static __attribute__((noinline)) void nsq_fwd16(const double* T, const double* B, const double* rhs, const double* sub, double* v, double* g) {
  double x[16];
  for (long i = 0; i < 12; i += 2) NST(x + i, NLD(rhs + i) - NLD(sub + i));
  for (long i = 12; i < 16; i += 2) NST(x + i, NLD(rhs + i));
#pragma clang loop unroll(disable)
  for (long j = 0; j < 16; j += 4) {
    const double* D = T + 17 * j;
    double v0 = x[j] / D[0];
    double v1 = (x[j + 1] - (D[16] * v0)) / D[17];
    double v2 = ((x[j + 2] - (D[32] * v0)) - (D[33] * v1)) / D[34];
    double v3 = (((x[j + 3] - (D[48] * v0)) - (D[49] * v1)) - (D[50] * v2)) / D[51];
    v[j] = v0; v[j + 1] = v1; v[j + 2] = v2; v[j + 3] = v3;
    const double* R = D + 64;
#pragma clang loop unroll(disable)
    for (long i = j + 4; i < 16; i += 4, R += 64) {
      double a0 = x[i], a1 = x[i + 1], a2 = x[i + 2], a3 = x[i + 3];
      a0 = (a0 - (R[0] * v0)); a1 = (a1 - (R[16] * v0)); a2 = (a2 - (R[32] * v0)); a3 = (a3 - (R[48] * v0));
      a0 = (a0 - (R[1] * v1)); a1 = (a1 - (R[17] * v1)); a2 = (a2 - (R[33] * v1)); a3 = (a3 - (R[49] * v1));
      a0 = (a0 - (R[2] * v2)); a1 = (a1 - (R[18] * v2)); a2 = (a2 - (R[34] * v2)); a3 = (a3 - (R[50] * v2));
      a0 = (a0 - (R[3] * v3)); a1 = (a1 - (R[19] * v3)); a2 = (a2 - (R[35] * v3)); a3 = (a3 - (R[51] * v3));
      x[i] = a0; x[i + 1] = a1; x[i + 2] = a2; x[i + 3] = a3;
    }
  }
  nsq_gemvt_from(1, 12, 16, 16, B, v, g);
}
/* 28 x 28 forward substitution: even and odd terms in two accumulators, four rows at a time. */
static __attribute__((noinline)) void nsq_fwd28(const double* T, const double* b, double* x) {
#pragma clang loop unroll(disable)
  for (long v = 0; v < 28; v += 4, T += 112) {
    nv a0 = NZERO, a1 = NZERO, a2 = NZERO, a3 = NZERO;
#pragma clang loop unroll(disable)
    for (long r = 0; r < v; r += 2) {
      nv u = NLD(x + r);
      a0 = (a0 + (-(NLD(T + r) * u))); a1 = (a1 + (-(NLD(T + 28 + r) * u))); a2 = (a2 + (-(NLD(T + 56 + r) * u))); a3 = (a3 + (-(NLD(T + 84 + r) * u)));
    }
    const double* D = T + v;
    double x0 = ((b[v] + a0[0]) + a0[1]) / D[0];
    double acc = ((b[v + 1] + a1[0]) + a1[1]); acc = (acc + (-(D[28] * x0)));
    double x1 = acc / D[29];
    double e = a2[0], o = a2[1]; e = (e + (-(D[56] * x0))); o = (o + (-(D[57] * x1)));
    double x2 = ((b[v + 2] + e) + o) / D[58];
    e = a3[0]; o = a3[1]; e = (e + (-(D[84] * x0))); o = (o + (-(D[85] * x1))); acc = ((b[v + 3] + e) + o); acc = (acc + (-(D[86] * x2)));
    double x3 = acc / D[87];
    x[v] = x0; x[v + 1] = x1; x[v + 2] = x2; x[v + 3] = x3;
  }
}
/* 16-wide backward step: v = T^-T (s - B^T n); each row's terms start with the newest unknown, as in the baseline. */
static __attribute__((noinline)) void nsq_bwd16(const double* T, const double* s, double* v) {
#pragma clang loop unroll(full)
  for (long i = 15; i >= 0; --i) {
    double a = s[i];
#pragma clang loop unroll(full)
    for (long j = i + 1; j < 16; ++j) a = (a - (T[16 * j + i] * v[j]));
    v[i] = a / T[17 * i];
  }
}
static inline void kkt_solve_32_raw(const double* in_m_delta, const double* in_m_z_reg_inv, const double* in_kkt_fac_D0, const double* in_kkt_fac_D1, const double* in_kkt_fac_B0, const double* in_P_D0, const double* in_P_D1, const double* in_P_D2, const double* in_AT_D0, const double* in_AT_D1, const double* in_AT_D2, const double* in_AT_B0, const double* in_AT_B1, const double* in_rhs_x, const double* in_rhs_y, const double* in_rhs_z, double* out0, double* out1, double* out2, double* out3, double* SCALY_W_f64) {
  (void)in_m_z_reg_inv;
  (void)in_P_D0;
  (void)in_P_D1;
  (void)in_P_D2;
  (void)in_rhs_z;
  (void)out2;
  (void)out3;
  double* s0 = SCALY_W_f64;
  double* s1 = (SCALY_W_f64 + 176);
  double* s2 = (SCALY_W_f64 + 320);
  double t[28], g[12], h[24], s4[28], s5[28];
  const double v_5 = (1.0 / in_m_delta[0]);
  const nv b = NDUP(v_5), z = NZERO;
  /* s0 = rhs_x + v_5 * A^T rhs_y */
  nsq_gemvt_split(16, 24, in_AT_D0, in_rhs_y, t);
  for (long i = 0; i < 16; i += 2) NST(s0 + i, (NLD(in_rhs_x + i) + (b * NLD(t + i))));
  nsq_gemvt(12, 24, 24, in_AT_B0, in_rhs_y, g);
#pragma clang loop unroll(disable)
  for (long k = 0; k < 8; ++k) {
    nsq_gemvt(16, 12, 12, in_AT_D1 + 192 * k, in_rhs_y + 24 + 12 * k, t);
    double* o = s0 + 16 + 16 * k; const double* x = in_rhs_x + 16 + 16 * k;
    for (long i = 0; i < 12; i += 2) NST(o + i, (NLD(x + i) + (b * (NLD(t + i) + NLD(g + i)))));
    for (long i = 12; i < 16; i += 2) NST(o + i, (NLD(x + i) + (b * NLD(t + i))));
    nsq_gemvt(12, 12, 12, in_AT_B1 + 144 * k, in_rhs_y + 24 + 12 * k, g);
  }
  nsq_gemvt(28, 12, 12, in_AT_D2, in_rhs_y + 120, t);
  for (long i = 0; i < 12; i += 2) NST(s0 + 144 + i, (NLD(in_rhs_x + 144 + i) + (b * (NLD(t + i) + NLD(g + i)))));
  for (long i = 12; i < 28; i += 2) NST(s0 + 144 + i, (NLD(in_rhs_x + 144 + i) + (b * NLD(t + i))));
  /* block forward and backward substitution */
  for (long i = 0; i < 12; i += 2) NST(g + i, z);
#pragma clang loop unroll(disable)
  for (long k = 0; k < 9; ++k) nsq_fwd16(in_kkt_fac_D0 + 256 * k, in_kkt_fac_B0 + 192 * k, s0 + 16 * k, g, s2 + 16 * k, g);
  for (long i = 0; i < 12; i += 2) NST(t + i, NLD(s0 + 144 + i) - NLD(g + i));
  for (long i = 12; i < 28; i += 2) NST(t + i, NLD(s0 + 144 + i));
  nsq_fwd28(in_kkt_fac_D1, t, s4);
  solve_triangular_ltn_28x28_28x1_t9e26d8_2_raw(in_kkt_fac_D1, s4, s5);
  const double* nx = s5;
#pragma clang loop unroll(disable)
  for (long k = 8; k >= 0; --k) {
    double q[16];
    nsq_gemvn(12, 16, in_kkt_fac_B0 + 192 * k, nx, q);
    for (long i = 0; i < 16; i += 2) NST(q + i, NLD(s2 + 16 * k + i) - NLD(q + i));
    nsq_bwd16(in_kkt_fac_D0 + 256 * k, q, s1 + 16 * k);
    nx = s1 + 16 * k;
  }
  for (long i = 0; i < 144; i += 2) NST(out0 + i, NLD(s1 + i) + z);
  for (long i = 0; i < 28; i += 2) NST(out0 + 144 + i, z + NLD(s5 + i));
  /* out1 = v_5 * A out0 - v_5 * rhs_y */
  nsq_gemvn(28, 12, in_AT_D2, out0 + 144, t);
  for (long i = 0; i < 12; i += 2) NST(out1 + 120 + i, ((b * NLD(t + i)) - (b * NLD(in_rhs_y + 120 + i))));
#pragma clang loop unroll(disable)
  for (long k = 0; k < 8; ++k) {
    nsq_gemvn(16, 12, in_AT_D1 + 192 * k, out0 + 16 + 16 * k, t);
    nsq_gemvn(12, 12, in_AT_B1 + 144 * k, k < 7 ? out0 + 32 + 16 * k : out0 + 144, g);
    for (long i = 0; i < 12; i += 2) NST(out1 + 24 + 12 * k + i, ((b * (NLD(t + i) + NLD(g + i))) - (b * NLD(in_rhs_y + 24 + 12 * k + i))));
  }
  nsq_gemvn(16, 24, in_AT_D0, out0, t);
  nsq_gemvn(12, 24, in_AT_B0, out0 + 16, h);
  for (long i = 0; i < 24; i += 2) NST(out1 + i, ((b * (NLD(t + i) + NLD(h + i))) - (b * NLD(in_rhs_y + i))));
}
