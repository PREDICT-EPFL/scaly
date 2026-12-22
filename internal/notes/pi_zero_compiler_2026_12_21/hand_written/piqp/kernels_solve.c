/* y[c] = sum_r M[r, c] * x[r], one accumulator per output, r ascending: the outputs stay in registers. cols in {12, 16, 24}. */
NAL void nsq_gemvn(const long rows, const long cols, const double* M, const double* x, double* y) {
#if NSQ_REGACC
#define G(k) nv y##k = NZERO
#define S(k) y##k = (y##k + (NLD(M + 2 * k) * b))
#define W(k) NST(y + 2 * k, y##k)
  G(0); G(1); G(2); G(3); G(4); G(5); G(6); G(7); G(8); G(9); G(10); G(11);
#if NSQ_AHEAD
#define R(k) nv m##k = NLD(M + 2 * k)
#define N(k, l) NPIN(y##k, y##l); y##k = (y##k + (m##k * b)); y##l = (y##l + (m##l * b)); NPIN(y##k, y##l); m##k = NLD(M + 2 * k); m##l = NLD(M + 2 * l)
#define L(k) y##k = (y##k + (m##k * b))
  R(0); R(1); R(2); R(3); R(4); R(5);
  nv m6 = NZERO, m7 = NZERO, m8 = NZERO, m9 = NZERO, m10 = NZERO, m11 = NZERO, b = NDUP(x[0]);
  if (cols > 12) { m6 = NLD(M + 12); m7 = NLD(M + 14); }
  if (cols > 16) { m8 = NLD(M + 16); m9 = NLD(M + 18); m10 = NLD(M + 20); m11 = NLD(M + 22); }
#pragma clang loop unroll(disable)
  for (long r = 1; r < rows; ++r) {
    M += cols;
    nv next = NDUP(x[r]); NPIN(next, y0);
    N(0, 1); N(2, 3); N(4, 5);
    if (cols > 12) { N(6, 7); }
    if (cols > 16) { N(8, 9); N(10, 11); }
    b = next;
  }
  L(0); L(1); L(2); L(3); L(4); L(5);
  if (cols > 12) { L(6); L(7); }
  if (cols > 16) { L(8); L(9); L(10); L(11); }
#undef R
#undef N
#undef L
#else
#pragma clang loop unroll(disable)
  for (long r = 0; r < rows; ++r, M += cols) {
    const nv b = NDUP(x[r]);
    S(0); S(1); S(2); S(3); S(4); S(5);
    if (cols > 12) { S(6); S(7); }
    if (cols > 16) { S(8); S(9); S(10); S(11); }
  }
#endif
  W(0); W(1); W(2); W(3); W(4); W(5);
  if (cols > 12) { W(6); W(7); }
  if (cols > 16) { W(8); W(9); W(10); W(11); }
#undef G
#undef S
#undef W
#else
  for (long c = 0; c < cols; c += 2) NST(y + c, NZERO);
  for (long r = 0; r < rows; ++r) for (long c = 0; c < cols; c += 2) NST(y + c, (NLD(y + c) + (NLD(M + r * cols + c) * NDUP(x[r]))));
#endif
}
/* The 24-term products with the first stage's 16 x 24 block are the one place where the frozen A53 binary does not fuse:
   clang's superword vectoriser turned the source's `acc + (x * y)` into separate multiplies and adds there, although the
   C allows (and the laptop's compiler performs) a fused multiply-add. Follow whichever binary is the reference. */
#if defined(__APPLE__) && !defined(NSQ_A53_REFERENCE)
#define NSQ_MA(split, a, x, y) ((a) + ((x) * (y)))
#else
NAL nv nsq_ma2(nv a, nv x, nv y) { nv p = x * y; return a + p; }
#define NSQ_MA(split, a, x, y) ((split) ? nsq_ma2(a, x, y) : ((a) + ((x) * (y))))
#endif
/* The same product with row pairs in vector lanes, used where the reference does not fuse. */
NAL void nsq_gemvt_split(const long rows, const long cols, const double* M, const double* x, double* y) {
#pragma clang loop unroll(disable)
  for (long r = 0; r < rows; r += 4, M += 4 * cols, y += 4) {
    nv a = NZERO, b = NZERO;
#pragma clang loop unroll_count(2)
    for (long c = 0; c < cols; c += 2) {
      nv m0 = NLD(M + c), m1 = NLD(M + cols + c), m2 = NLD(M + 2 * cols + c), m3 = NLD(M + 3 * cols + c), v = NLD(x + c);
      a = NSQ_MA(1, a, NZ1(m0, m1), ND0(v)); b = NSQ_MA(1, b, NZ1(m2, m3), ND0(v));
      a = NSQ_MA(1, a, NZ2(m0, m1), ND1(v)); b = NSQ_MA(1, b, NZ2(m2, m3), ND1(v));
    }
    NST(y, a); NST(y + 2, b);
  }
}
/* y[r] = sum_c M[r, c] * x[c], one accumulator per output, c ascending, four rows at a time. pair: the first two terms are
   one expression without a leading zero, as in the baseline's scalar loops. */
NAL void nsq_gemvt_from(const int pair, const long rows, const long cols, const long stride, const double* M, const double* x, double* y) {
#pragma clang loop unroll(disable)
  for (long r = 0; r < rows; r += 4, M += 4 * stride, y += 4) {
    const double *M1 = M + stride, *M2 = M + 2 * stride, *M3 = M + 3 * stride;
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    if (pair) {
      a0 = ((M[0] * x[0]) + (M[1] * x[1])); a1 = ((M1[0] * x[0]) + (M1[1] * x[1])); a2 = ((M2[0] * x[0]) + (M2[1] * x[1])); a3 = ((M3[0] * x[0]) + (M3[1] * x[1]));
    }
    const long s = pair ? 2 : 0;
#if NSQ_AHEAD
#define E(a, i, c, v) a = (a + (m##i##c * v))
    double x0 = x[s], x1 = x[s + 1], m00 = M[s], m01 = M[s + 1], m10 = M1[s], m11 = M1[s + 1], m20 = M2[s], m21 = M2[s + 1], m30 = M3[s], m31 = M3[s + 1];
#pragma clang loop unroll(disable)
    for (long c = s + 2; c < cols; c += 2) {
      NPIN(a0, a1); E(a0, 0, 0, x0); E(a1, 1, 0, x0); NPIN(a0, a1);
      double n00 = M[c], n01 = M[c + 1];
      NPIN(a2, a3); E(a2, 2, 0, x0); E(a3, 3, 0, x0); NPIN(a2, a3);
      double n10 = M1[c], n11 = M1[c + 1];
      NPIN(a0, a1); E(a0, 0, 1, x1); E(a1, 1, 1, x1); NPIN(a0, a1);
      m20 = M2[c]; double n21 = M2[c + 1];
      NPIN(a2, a3); E(a2, 2, 1, x1); E(a3, 3, 1, x1); NPIN(a2, a3);
      m30 = M3[c]; m31 = M3[c + 1]; x0 = x[c]; x1 = x[c + 1];
      m00 = n00; m01 = n01; m10 = n10; m11 = n11; m21 = n21;
    }
    E(a0, 0, 0, x0); E(a1, 1, 0, x0); E(a2, 2, 0, x0); E(a3, 3, 0, x0); E(a0, 0, 1, x1); E(a1, 1, 1, x1); E(a2, 2, 1, x1); E(a3, 3, 1, x1);
#undef E
#else
#pragma clang loop unroll_count(2)
    for (long c = s; c < cols; ++c) {
      a0 = (a0 + (M[c] * x[c])); a1 = (a1 + (M1[c] * x[c])); a2 = (a2 + (M2[c] * x[c])); a3 = (a3 + (M3[c] * x[c]));
    }
#endif
    y[0] = a0; y[1] = a1; y[2] = a2; y[3] = a3;
  }
}
NAL void nsq_gemvt(const long rows, const long cols, const long stride, const double* M, const double* x, double* y) { nsq_gemvt_from(0, rows, cols, stride, M, x, y); }
/* Both products of one block in one pass: yc[c] = sum_r M[r, c] * xr[r] and yr[r] = sum_c M[r, c] * xc[c]. */
NAL void nsq_gemv2(const int split, const long rows, const long cols, const double* M, const double* xr, const double* xc, double* yc, double* yr) {
#pragma clang loop unroll(full)
  for (long c = 0; c < cols; c += 2) NST(yc + c, NZERO);
#pragma clang loop unroll(disable)
  for (long r = 0; r < rows; r += 4, M += 4 * cols) {
    nv a = NZERO, b = NZERO;
    const nv xa = NLD(xr + r), xb = NLD(xr + r + 2);
#pragma clang loop unroll_count(2)
    for (long c = 0; c < cols; c += 2) {
      nv m0 = NLD(M + c), m1 = NLD(M + cols + c), m2 = NLD(M + 2 * cols + c), m3 = NLD(M + 3 * cols + c), v = NLD(xc + c), y = NLD(yc + c);
      a = NSQ_MA(split, a, NZ1(m0, m1), ND0(v)); b = NSQ_MA(split, b, NZ1(m2, m3), ND0(v));
      y = (y + (m0 * ND0(xa))); y = (y + (m1 * ND1(xa))); y = (y + (m2 * ND0(xb))); y = (y + (m3 * ND1(xb)));
      a = NSQ_MA(split, a, NZ2(m0, m1), ND1(v)); b = NSQ_MA(split, b, NZ2(m2, m3), ND1(v));
      NST(yc + c, y);
    }
    NST(yr + r, a); NST(yr + r + 2, b);
  }
}
