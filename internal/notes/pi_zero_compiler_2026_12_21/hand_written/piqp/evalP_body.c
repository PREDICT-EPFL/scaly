/* y = L x + strict(L)^T x for the lower triangle L of P, one pass over the triangle. Returns through y; the masked zero
   products of the baseline only matter for a non-finite x or a -0.0 result, which the caller replays. */
NAL void nsq_symv(const long n, const double* P, const double* x, double* y) {
  double hi[28];
#pragma clang loop unroll(disable)
  for (long i = 0; i < n; i += 4) {
    const double *p0 = P + i * n, *p1 = p0 + n, *p2 = p1 + n, *p3 = p2 + n;
    nv a = NZERO, b = NZERO;
    const nv xa = NLD(x + i), xb = NLD(x + i + 2);
#pragma clang loop unroll_count(2)
    for (long c = 0; c < i; c += 2) {
      nv m0 = NLD(p0 + c), m1 = NLD(p1 + c), m2 = NLD(p2 + c), m3 = NLD(p3 + c), v = NLD(x + c), h = NLD(hi + c);
      a = (a + (NZ1(m0, m1) * ND0(v))); b = (b + (NZ1(m2, m3) * ND0(v)));
      h = (h + (m0 * ND0(xa))); h = (h + (m1 * ND1(xa))); h = (h + (m2 * ND0(xb))); h = (h + (m3 * ND1(xb)));
      a = (a + (NZ2(m0, m1) * ND1(v))); b = (b + (NZ2(m2, m3) * ND1(v)));
      NST(hi + c, h);
    }
    const double x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
    double a0 = a[0], a1 = a[1], a2 = b[0], a3 = b[1], h0 = 0.0, h1 = 0.0, h2 = 0.0;
    p0 += i; p1 += i; p2 += i; p3 += i;
    a0 = (a0 + (p0[0] * x0)); a1 = (a1 + (p1[0] * x0)); a2 = (a2 + (p2[0] * x0)); a3 = (a3 + (p3[0] * x0));
    h0 = (h0 + (p1[0] * x1)); h1 = (h1 + (p2[1] * x2)); h2 = (h2 + (p3[2] * x3));
    a1 = (a1 + (p1[1] * x1)); a2 = (a2 + (p2[1] * x1)); a3 = (a3 + (p3[1] * x1));
    h0 = (h0 + (p2[0] * x2)); h1 = (h1 + (p3[1] * x3));
    a2 = (a2 + (p2[2] * x2)); a3 = (a3 + (p3[2] * x2));
    h0 = (h0 + (p3[0] * x3));
    a3 = (a3 + (p3[3] * x3));
    y[i] = a0; y[i + 1] = a1; y[i + 2] = a2; y[i + 3] = a3;
    hi[i] = h0; hi[i + 1] = h1; hi[i + 2] = h2; hi[i + 3] = 0.0;
  }
  for (long i = 0; i < n; i += 2) NST(y + i, NLD(y + i) + NLD(hi + i));
}
static __attribute__((noinline)) void nsq_symv16(const double* P, const double* x, double* y) { nsq_symv(16, P, x, y); }
static __attribute__((noinline)) void nsq_symv28(const double* P, const double* x, double* y) { nsq_symv(28, P, x, y); }
typedef int64_t ni __attribute__((vector_size(16), aligned(8), may_alias));
/* 1 when every x is finite and no y is -0.0 */
static __attribute__((noinline)) int nsq_plain(const double* x, const double* y, long n) {
  const ni e = {0x7ff0000000000000, 0x7ff0000000000000}, m = {(int64_t)0x8000000000000000, (int64_t)0x8000000000000000};
  ni bad = {0, 0};
#pragma clang loop unroll_count(2)
  for (long i = 0; i < n; i += 2) bad |= (((*(const ni*)(x + i)) & e) == e) | ((*(const ni*)(y + i)) == m);
  return !(bad[0] | bad[1]);
}
static inline void eval_P_x_33_raw(const double* in_P_D0, const double* in_P_D1, const double* in_P_D2, const double* in_x, double* eval_P_x_33_2) {
  nsq_symv16(in_P_D0, in_x, eval_P_x_33_2);
#pragma clang loop unroll(disable)
  for (long k = 0; k < 8; ++k) nsq_symv16(in_P_D1 + 256 * k, in_x + 16 + 16 * k, eval_P_x_33_2 + 16 + 16 * k);
  nsq_symv28(in_P_D2, in_x + 144, eval_P_x_33_2 + 144);
  if (__builtin_expect(!nsq_plain(in_x, eval_P_x_33_2, 172), 0)) eval_P_x_33_masked(in_P_D0, in_P_D1, in_P_D2, in_x, eval_P_x_33_2);
}
