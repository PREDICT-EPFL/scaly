/* ==== nsm: lower triangle of P + v Q + x I + S S^T with S = G diag(sc) (n x 6), all accumulators in registers.
   Same terms in the same order as the entry-by-entry loops; entries right of the diagonal inside a pair are written and never read. */
#define NPIN(a, b) __asm__ volatile("" : "+w"(a), "+w"(b))
#define ND0(a) __builtin_shufflevector(a, a, 0, 0)
#define ND1(a) __builtin_shufflevector(a, a, 1, 1)
/* rows i0 and i0 + 1 of the triangle, columns 0 .. i0 + 1, for i0 in FROM, FROM + 2 (< TO) */
static inline __attribute__((always_inline)) void nsm_rows(const long n, const long from, const long to, const double* S, const double* P, const double* Q, double v, const double* x, double* dst) {
  double2 q[3][2][5]; const double2 vv = {v, v};
#pragma clang loop unroll(full)
  for (long t = 0; t < 3; ++t) {
#pragma clang loop unroll(full)
    for (long j = 0; j < 5; ++j) q[t][0][j] = q[t][1][j] = (double2){0.0, 0.0};
  }
#pragma clang loop unroll(disable)
  for (long r = 0; r < 6; ++r, S += n) {
    double2 s[5];
#pragma clang loop unroll(full)
    for (long j = 0; 2 * j < to; ++j) s[j] = ns_ld2(S + 2 * j);
#pragma clang loop unroll(full)
    for (long i0 = from; i0 < to; i0 += 2) {
      const long t = (i0 - from) / 2; const double2 a = ND0(s[i0 / 2]), b = ND1(s[i0 / 2]);
#pragma clang loop unroll(full)
      for (long j = 0; 2 * j <= i0; ++j) { q[t][0][j] = (q[t][0][j] + (a * s[j])); q[t][1][j] = (q[t][1][j] + (b * s[j])); }
    }
  }
#pragma clang loop unroll(full)
  for (long i0 = from; i0 < to; i0 += 2) {
    const long t = (i0 - from) / 2;
#pragma clang loop unroll(full)
    for (long k = 0; k < 2; ++k) {
      const long o = (i0 + k) * n;
#pragma clang loop unroll(full)
      for (long j = 0; 2 * j <= i0; ++j) {
        double2 e = ((ns_ld2(P + o + 2 * j) + (vv * ns_ld2(Q + o + 2 * j))) + q[t][k][j]);
        if (2 * j == i0) e[k] = e[k] + x[i0 + k];
        ns_st2(dst + o + 2 * j, e);
      }
    }
  }
}
static __attribute__((noinline)) void nsm_gram6(const double* restrict G, const double* restrict sc, const double* restrict P, const double* restrict Q, double v, const double* restrict x, double* restrict dst) {
  double S[36];
#pragma clang loop unroll(full)
  for (long r = 0; r < 6; ++r) for (long i = 0; i < 6; ++i) S[r * 6 + i] = G[i * 6 + r] * sc[r];
  nsm_rows(6, 0, 6, S, P, Q, v, x, dst);
}
static __attribute__((noinline)) void nsm_gram10(const double* restrict G, const double* restrict sc, const double* restrict P, const double* restrict Q, double v, const double* restrict x, double* restrict dst) {
  double S[60];
  for (long r = 0; r < 6; ++r) for (long i = 0; i < 10; ++i) S[r * 10 + i] = G[i * 6 + r] * sc[r];
  nsm_rows(10, 0, 6, S, P, Q, v, x, dst);
  nsm_rows(10, 6, 8, S, P, Q, v, x, dst);
  nsm_rows(10, 8, 10, S, P, Q, v, x, dst);
}
/* y[i] = sum_c M[i, c] x[c], c ascending, one register per output, all rows of the block at once (rows <= 6) */
static inline __attribute__((always_inline)) void nsm_dots(const long rows, const long cols, const double* M, const double* x, double* y) {
  double a[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
#pragma clang loop unroll(full)
  for (long c = 0; c < cols; ++c) {
    const double v = x[c];
#pragma clang loop unroll(full)
    for (long i = 0; i < rows; ++i) a[i] = a[i] + M[i * cols + c] * v;
  }
#pragma clang loop unroll(full)
  for (long i = 0; i < rows; ++i) y[i] = a[i];
}
