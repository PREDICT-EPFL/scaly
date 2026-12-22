static inline void factor_kkt_30_raw(const double* in_P_D0, const double* in_P_D1, const double* in_P_D2, const double* in_AT_D0, const double* in_AT_D1, const double* in_AT_D2, const double* in_AT_B0, const double* in_AT_B1, const double* in_AtA_D0, const double* in_AtA_D1, const double* in_AtA_D2, const double* in_AtA_B0, const double* in_AtA_B1, const double* in_delta, const double* in_x_reg, const double* in_z_reg, uint8_t* out0, double* out1, double* out2, double* out3, double* out4, double* out5, double* SCALY_W_f64) {
  (void)in_AT_D0;
  (void)in_AT_D1;
  (void)in_AT_D2;
  (void)in_AT_B0;
  (void)in_AT_B1;
  (void)in_z_reg;
  (void)out2;
  double* s0 = (SCALY_W_f64 + 4032);
  double* s1 = SCALY_W_f64;
  double* s3 = (SCALY_W_f64 + 4288);
  int32_t s4[1];
#if !NSQ_TILE
  double* s5 = (SCALY_W_f64 + 4544);
#endif
  double* s6 = (SCALY_W_f64 + 4736);
  const double v_2 = (1.0 / in_delta[0]);
  uint8_t ok = 1;
#if NSQ_POISON
  for (long i = 0; i < 9 * 256; ++i) out3[i] = __builtin_nan("0x777");
  for (long i = 0; i < 784; ++i) out4[i] = __builtin_nan("0x777");
#endif
  for (long long i_loop = 0; i_loop < 9; ++i_loop) {
    const double* P = i_loop ? in_P_D1 + (i_loop - 1) * 256 : in_P_D0;
    const double* Q = i_loop ? in_AtA_D1 + (i_loop - 1) * 256 : in_AtA_D0;
    const double* B = i_loop ? in_AtA_B1 + (i_loop - 1) * 192 : in_AtA_B0;
    nsq_assemble(16, i_loop ? 12 : 0, P, Q, v_2, in_x_reg + i_loop * 16, s0, 16, s3);
#if NSQ_TILE
    nsq_chol16(s3, out3 + i_loop * 256, s4);
    ok = (ok && (s4[0] == 0));
    nsq_trsm16x12(out3 + i_loop * 256, B, v_2, out5 + i_loop * 192, s6);
#else
    cholesky_16x16_t772c30_raw(s3, (out3 + (i_loop * 256)), s4);
    ok = (ok && (s4[0] == 0));
    for (long long i_20 = 0; i_20 < 16; ++i_20)
      for (long long i_21 = 0; i_21 < 12; ++i_21) s5[i_20 * 12 + i_21] = (v_2 * B[i_20 + (i_21 * 16)]);
    solve_triangular_lnn_16x16_16x12_t9e26d8_raw((out3 + (i_loop * 256)), s5, s6);
    for (long long i_25 = 0; i_25 < 12; ++i_25)
      for (long long i_26 = 0; i_26 < 16; i_26 += 2) NST(out5 + i_loop * 192 + i_25 * 16 + i_26, ((nv){s6[i_25 + i_26 * 12], s6[i_25 + (i_26 + 1) * 12]}));
#endif
#if NSQ_KEEPFILL
    for (long long i = 0; i < 256; ++i) s0[i] = 0.0;
#endif
#if NSQ_REGACC
    nsq_syrk16x12(s6, s0);
#else
    for (long long i_22 = 0; i_22 < 12; ++i_22) {
      for (long long j = 0; j < 12; j += 2) NST(s0 + i_22 * 16 + j, NZERO);
      for (long long r = 0; r < 16; ++r) {
        nv b = NDUP(s6[r * 12 + i_22]);
#if NSQ_TRI
        for (long long j = 0; j <= i_22; j += 2) NST(s0 + i_22 * 16 + j, (NLD(s0 + i_22 * 16 + j) + (b * NLD(s6 + r * 12 + j))));
#else
        for (long long j = 0; j < 12; j += 2) NST(s0 + i_22 * 16 + j, (NLD(s0 + i_22 * 16 + j) + (b * NLD(s6 + r * 12 + j))));
#endif
      }
    }
#endif
  }
  nsq_assemble(28, 12, in_P_D2, in_AtA_D2, v_2, in_x_reg + 144, s0, 16, s1);
#if NSQ_TILE
  nsq_chol28(s1, out4, s4);
#else
  cholesky_28x28_t772c30_raw(s1, out4, s4);
#endif
  ok = (ok && (s4[0] == 0));
  out0[0] = ok;
  out1[0] = in_delta[0];
}
