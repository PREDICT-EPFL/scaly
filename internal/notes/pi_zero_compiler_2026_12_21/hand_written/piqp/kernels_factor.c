/* ==== nsq prelude: two-lane helpers. Every multiply-add keeps the baseline's `acc + (x * y)` source form, so the
   compiler makes the same contraction decisions as in the frozen code. ==== */
typedef double nv __attribute__((vector_size(16), aligned(8), may_alias));
#define NAL static inline __attribute__((always_inline))
#define NLD(p) (*(const nv*)(p))
#define NST(p, v) (*(nv*)(p) = (v))
#define NZ1(a, b) __builtin_shufflevector(a, b, 0, 2)
#define NZ2(a, b) __builtin_shufflevector(a, b, 1, 3)
#define ND0(a) __builtin_shufflevector(a, a, 0, 0)
#define ND1(a) __builtin_shufflevector(a, a, 1, 1)
#define NDUP(x) ((nv){(x), (x)})
#define NZERO ((nv){0.0, 0.0})
/* Keeps the loads written after it behind the arithmetic that produced a and b. It emits no instruction. An in-order core
   stalls on a load that sits right before its use, and clang's block-local scheduler does not see a use in the next iteration. */
#define NPIN(a, b) __asm__ volatile("" : "+w"(a), "+w"(b))

/* Division of a pair by a shared scalar divisor d. NSQ_RECIP: Markstein-corrected reciprocal, bit-identical in the
   guarded range (see README); otherwise the plain division. */
typedef struct { nv d; } ndiv;
NAL ndiv ndiv_make(double d) { return (ndiv){NDUP(d)}; }
NAL nv ndiv_do(nv a, ndiv k) { return a / k.d; }

/* Left-looking Cholesky of the lower triangle, 4x4 tiles of independent dot products. The baseline sums even and odd
   terms in two accumulators, adds them, then adds the odd tail term. Lane 0 / lane 1 of each accumulator are those two. */
#define NSQ_ACC(a, b) nv t##a##b = NZERO
#define NSQ_MAC(a, b) t##a##b = (t##a##b + (li##a * lj##b))
NAL void nsq_chol(const long n, const double* A, double* L, int32_t* status) {
  int32_t st = 0;
#define NSQ_PIVOT(k, s) st = ((!((2.2204460492503131e-16 * fabs(A[(j0 + (k)) * (n + 1)])) < (s))) && (st == 0)) ? (int32_t)(j0 + (k) + 1) : st
#if NSQ_KEEPFILL
  for (long i = 0; i < n * n; ++i) L[i] = 0.0;
#endif
  for (long j0 = 0; j0 < n; j0 += 4) {
    double* Lj = L + j0 * n;
    double d0, d1, d2, d3, l10, l20, l30, l21, l31, l32;
    {
      NSQ_ACC(0, 0); NSQ_ACC(1, 0); NSQ_ACC(2, 0); NSQ_ACC(3, 0); NSQ_ACC(1, 1); NSQ_ACC(2, 1); NSQ_ACC(3, 1); NSQ_ACC(2, 2); NSQ_ACC(3, 2); NSQ_ACC(3, 3);
#pragma clang loop unroll(disable)
      for (long r = 0; r < j0; r += 2) {
        nv lj0 = NLD(Lj + r), lj1 = NLD(Lj + n + r), lj2 = NLD(Lj + 2 * n + r), lj3 = NLD(Lj + 3 * n + r);
        nv li0 = lj0, li1 = lj1, li2 = lj2, li3 = lj3;
        NSQ_MAC(0, 0); NSQ_MAC(1, 0); NSQ_MAC(2, 0); NSQ_MAC(3, 0); NSQ_MAC(1, 1); NSQ_MAC(2, 1); NSQ_MAC(3, 1); NSQ_MAC(2, 2); NSQ_MAC(3, 2); NSQ_MAC(3, 3);
      }
      const double* Aj = A + j0 * n + j0;
      double s = Aj[0] - ((0.0 + t00[0]) + t00[1]);
      NSQ_PIVOT(0, s); d0 = sqrt(s);
      l10 = (Aj[n] - ((0.0 + t10[0]) + t10[1])) / d0;
      l20 = (Aj[2 * n] - ((0.0 + t20[0]) + t20[1])) / d0;
      l30 = (Aj[3 * n] - ((0.0 + t30[0]) + t30[1])) / d0;
      double acc = ((0.0 + t11[0]) + t11[1]); acc = (acc + (l10 * l10)); s = Aj[n + 1] - acc;
      NSQ_PIVOT(1, s); d1 = sqrt(s);
      acc = ((0.0 + t21[0]) + t21[1]); acc = (acc + (l20 * l10)); l21 = (Aj[2 * n + 1] - acc) / d1;
      acc = ((0.0 + t31[0]) + t31[1]); acc = (acc + (l30 * l10)); l31 = (Aj[3 * n + 1] - acc) / d1;
      double e = t22[0], o = t22[1]; e = (e + (l20 * l20)); o = (o + (l21 * l21)); s = Aj[2 * n + 2] - ((0.0 + e) + o);
      NSQ_PIVOT(2, s); d2 = sqrt(s);
      e = t32[0]; o = t32[1]; e = (e + (l30 * l20)); o = (o + (l31 * l21)); l32 = (Aj[3 * n + 2] - ((0.0 + e) + o)) / d2;
      e = t33[0]; o = t33[1]; e = (e + (l30 * l30)); o = (o + (l31 * l31)); acc = ((0.0 + e) + o); acc = (acc + (l32 * l32)); s = Aj[3 * n + 3] - acc;
      NSQ_PIVOT(3, s); d3 = sqrt(s);
      double* D = Lj + j0;
      D[0] = d0; D[n] = l10; D[n + 1] = d1; D[2 * n] = l20; D[2 * n + 1] = l21; D[2 * n + 2] = d2; D[3 * n] = l30; D[3 * n + 1] = l31; D[3 * n + 2] = l32; D[3 * n + 3] = d3;
    }
    const ndiv k0 = ndiv_make(d0), k1 = ndiv_make(d1), k2 = ndiv_make(d2), k3 = ndiv_make(d3);
#pragma clang loop unroll(disable)
    for (long i0 = j0 + 4; i0 < n; i0 += 4) {
      double* Li = L + i0 * n;
      NSQ_ACC(0, 0); NSQ_ACC(1, 0); NSQ_ACC(2, 0); NSQ_ACC(3, 0); NSQ_ACC(0, 1); NSQ_ACC(1, 1); NSQ_ACC(2, 1); NSQ_ACC(3, 1);
      NSQ_ACC(0, 2); NSQ_ACC(1, 2); NSQ_ACC(2, 2); NSQ_ACC(3, 2); NSQ_ACC(0, 3); NSQ_ACC(1, 3); NSQ_ACC(2, 3); NSQ_ACC(3, 3);
#pragma clang loop unroll(disable)
      for (long r = 0; r < j0; r += 2) {
        nv lj0 = NLD(Lj + r), lj1 = NLD(Lj + n + r), lj2 = NLD(Lj + 2 * n + r), lj3 = NLD(Lj + 3 * n + r);
        nv li0 = NLD(Li + r), li1 = NLD(Li + n + r), li2 = NLD(Li + 2 * n + r), li3 = NLD(Li + 3 * n + r);
        NSQ_MAC(0, 0); NSQ_MAC(1, 0); NSQ_MAC(2, 0); NSQ_MAC(3, 0); NSQ_MAC(0, 1); NSQ_MAC(1, 1); NSQ_MAC(2, 1); NSQ_MAC(3, 1);
        NSQ_MAC(0, 2); NSQ_MAC(1, 2); NSQ_MAC(2, 2); NSQ_MAC(3, 2); NSQ_MAC(0, 3); NSQ_MAC(1, 3); NSQ_MAC(2, 3); NSQ_MAC(3, 3);
      }
      const double* Ai = A + i0 * n + j0;
      const nv z = NZERO;
      nv a0p = NLD(Ai), a1p = NLD(Ai + n), a0q = NLD(Ai + 2 * n), a1q = NLD(Ai + 3 * n);
      nv b0p = NLD(Ai + 2), b1p = NLD(Ai + n + 2), b0q = NLD(Ai + 2 * n + 2), b1q = NLD(Ai + 3 * n + 2);
      nv c0p = ndiv_do(NZ1(a0p, a1p) - ((z + NZ1(t00, t10)) + NZ2(t00, t10)), k0);
      nv c0q = ndiv_do(NZ1(a0q, a1q) - ((z + NZ1(t20, t30)) + NZ2(t20, t30)), k0);
      nv p = ((z + NZ1(t01, t11)) + NZ2(t01, t11)), q = ((z + NZ1(t21, t31)) + NZ2(t21, t31));
      p = (p + (c0p * l10)); q = (q + (c0q * l10));
      nv c1p = ndiv_do(NZ2(a0p, a1p) - p, k1), c1q = ndiv_do(NZ2(a0q, a1q) - q, k1);
      NST(Li + j0, NZ1(c0p, c1p)); NST(Li + n + j0, NZ2(c0p, c1p)); NST(Li + 2 * n + j0, NZ1(c0q, c1q)); NST(Li + 3 * n + j0, NZ2(c0q, c1q));
      nv ep = NZ1(t02, t12), op = NZ2(t02, t12), eq = NZ1(t22, t32), oq = NZ2(t22, t32);
      ep = (ep + (c0p * l20)); eq = (eq + (c0q * l20)); op = (op + (c1p * l21)); oq = (oq + (c1q * l21));
      nv c2p = ndiv_do(NZ1(b0p, b1p) - ((z + ep) + op), k2), c2q = ndiv_do(NZ1(b0q, b1q) - ((z + eq) + oq), k2);
      ep = NZ1(t03, t13); op = NZ2(t03, t13); eq = NZ1(t23, t33); oq = NZ2(t23, t33);
      ep = (ep + (c0p * l30)); eq = (eq + (c0q * l30)); op = (op + (c1p * l31)); oq = (oq + (c1q * l31));
      p = ((z + ep) + op); q = ((z + eq) + oq);
      p = (p + (c2p * l32)); q = (q + (c2q * l32));
      nv c3p = ndiv_do(NZ2(b0p, b1p) - p, k3), c3q = ndiv_do(NZ2(b0q, b1q) - q, k3);
      NST(Li + j0 + 2, NZ1(c2p, c3p)); NST(Li + n + j0 + 2, NZ2(c2p, c3p)); NST(Li + 2 * n + j0 + 2, NZ1(c2q, c3q)); NST(Li + 3 * n + j0 + 2, NZ2(c2q, c3q));
    }
  }
#undef NSQ_PIVOT
  status[0] = st;
}
#undef NSQ_MAC
/* X = T^-1 B for m right-hand sides held as rows: XT[c, v]. Also writes X[v, c]. b(c, v) = scale * S[c, v]. */
#define NSQ_MAC(a, b) t##a##b = (t##a##b + (-(lt##b * lx##a)))
NAL void nsq_trsm(const long n, const long m, const double* T, const double* S, double scale, double* XT, double* X) {
#if NSQ_KEEPFILL
  for (long i = 0; i < n * m; ++i) X[i] = 0.0;
#endif
#pragma clang loop unroll(disable)
  for (long v0 = 0; v0 < n; v0 += 4) {
    const double* Tv = T + v0 * n;
    const double l10 = Tv[n + v0], l20 = Tv[2 * n + v0], l21 = Tv[2 * n + v0 + 1], l30 = Tv[3 * n + v0], l31 = Tv[3 * n + v0 + 1], l32 = Tv[3 * n + v0 + 2];
    const ndiv k0 = ndiv_make(Tv[v0]), k1 = ndiv_make(Tv[n + v0 + 1]), k2 = ndiv_make(Tv[2 * n + v0 + 2]), k3 = ndiv_make(Tv[3 * n + v0 + 3]);
    const nv sc = NDUP(scale);
#pragma clang loop unroll(disable)
    for (long c0 = 0; c0 < m; c0 += 4) {
      double* Xc = XT + c0 * n;
      NSQ_ACC(0, 0); NSQ_ACC(1, 0); NSQ_ACC(2, 0); NSQ_ACC(3, 0); NSQ_ACC(0, 1); NSQ_ACC(1, 1); NSQ_ACC(2, 1); NSQ_ACC(3, 1);
      NSQ_ACC(0, 2); NSQ_ACC(1, 2); NSQ_ACC(2, 2); NSQ_ACC(3, 2); NSQ_ACC(0, 3); NSQ_ACC(1, 3); NSQ_ACC(2, 3); NSQ_ACC(3, 3);
#pragma clang loop unroll(disable)
      for (long r = 0; r < v0; r += 2) {
        nv lt0 = NLD(Tv + r), lt1 = NLD(Tv + n + r), lt2 = NLD(Tv + 2 * n + r), lt3 = NLD(Tv + 3 * n + r);
        nv lx0 = NLD(Xc + r), lx1 = NLD(Xc + n + r), lx2 = NLD(Xc + 2 * n + r), lx3 = NLD(Xc + 3 * n + r);
        NSQ_MAC(0, 0); NSQ_MAC(1, 0); NSQ_MAC(2, 0); NSQ_MAC(3, 0); NSQ_MAC(0, 1); NSQ_MAC(1, 1); NSQ_MAC(2, 1); NSQ_MAC(3, 1);
        NSQ_MAC(0, 2); NSQ_MAC(1, 2); NSQ_MAC(2, 2); NSQ_MAC(3, 2); NSQ_MAC(0, 3); NSQ_MAC(1, 3); NSQ_MAC(2, 3); NSQ_MAC(3, 3);
      }
      const double* Sc = S + c0 * n + v0;
      nv a0p = (sc * NLD(Sc)), a1p = (sc * NLD(Sc + n)), a0q = (sc * NLD(Sc + 2 * n)), a1q = (sc * NLD(Sc + 3 * n));
      nv b0p = (sc * NLD(Sc + 2)), b1p = (sc * NLD(Sc + n + 2)), b0q = (sc * NLD(Sc + 2 * n + 2)), b1q = (sc * NLD(Sc + 3 * n + 2));
      nv x0p = ndiv_do((NZ1(a0p, a1p) + NZ1(t00, t10)) + NZ2(t00, t10), k0);
      nv x0q = ndiv_do((NZ1(a0q, a1q) + NZ1(t20, t30)) + NZ2(t20, t30), k0);
      nv p = ((NZ2(a0p, a1p) + NZ1(t01, t11)) + NZ2(t01, t11)), q = ((NZ2(a0q, a1q) + NZ1(t21, t31)) + NZ2(t21, t31));
      p = (p + (-(l10 * x0p))); q = (q + (-(l10 * x0q)));
      nv x1p = ndiv_do(p, k1), x1q = ndiv_do(q, k1);
      nv ep = NZ1(t02, t12), op = NZ2(t02, t12), eq = NZ1(t22, t32), oq = NZ2(t22, t32);
      ep = (ep + (-(l20 * x0p))); eq = (eq + (-(l20 * x0q))); op = (op + (-(l21 * x1p))); oq = (oq + (-(l21 * x1q)));
      nv x2p = ndiv_do((NZ1(b0p, b1p) + ep) + op, k2), x2q = ndiv_do((NZ1(b0q, b1q) + eq) + oq, k2);
      ep = NZ1(t03, t13); op = NZ2(t03, t13); eq = NZ1(t23, t33); oq = NZ2(t23, t33);
      ep = (ep + (-(l30 * x0p))); eq = (eq + (-(l30 * x0q))); op = (op + (-(l31 * x1p))); oq = (oq + (-(l31 * x1q)));
      p = ((NZ2(b0p, b1p) + ep) + op); q = ((NZ2(b0q, b1q) + eq) + oq);
      p = (p + (-(l32 * x2p))); q = (q + (-(l32 * x2q)));
      nv x3p = ndiv_do(p, k3), x3q = ndiv_do(q, k3);
      double* o = X + v0 * m + c0;
      NST(o, x0p); NST(o + 2, x0q); NST(o + m, x1p); NST(o + m + 2, x1q); NST(o + 2 * m, x2p); NST(o + 2 * m + 2, x2q); NST(o + 3 * m, x3p); NST(o + 3 * m + 2, x3q);
      o = Xc + v0;
      NST(o, NZ1(x0p, x1p)); NST(o + n, NZ2(x0p, x1p)); NST(o + 2 * n, NZ1(x0q, x1q)); NST(o + 3 * n, NZ2(x0q, x1q));
      NST(o + 2, NZ1(x2p, x3p)); NST(o + n + 2, NZ2(x2p, x3p)); NST(o + 2 * n + 2, NZ1(x2q, x3q)); NST(o + 3 * n + 2, NZ2(x2q, x3q));
    }
  }
}
#undef NSQ_MAC
#undef NSQ_ACC
/* C[i, j] = sum_r X[r, i] * X[r, j] in the baseline's order (one accumulator per entry, r ascending), 4x4 tiles held in
   registers. NSQ_TRI: tiles on and below the diagonal only. */
NAL void nsq_syrk(const long k, const long m, const long ldc, const double* X, double* C) {
#pragma clang loop unroll(disable)
  for (long i0 = 0; i0 < m; i0 += 4) {
#pragma clang loop unroll(disable)
    for (long j0 = 0; j0 < (NSQ_TRI ? i0 + 4 : m); j0 += 4) {
      nv a0 = NZERO, b0 = NZERO, a1 = NZERO, b1 = NZERO, a2 = NZERO, b2 = NZERO, a3 = NZERO, b3 = NZERO;
      const double *xi = X + i0, *xj = X + j0;
#if NSQ_AHEAD
#define G(a, b, l) NPIN(a, b); a = (a + (l * p)); b = (b + (l * q)); NPIN(a, b)
      nv p = NLD(xj), q = NLD(xj + 2), u = NLD(xi), v = NLD(xi + 2);
#pragma clang loop unroll_count(3)
      for (long r = 1; r < k; ++r) {
        xi += m; xj += m;
        nv p1 = NLD(xj), q1 = NLD(xj + 2);
        G(a0, b0, ND0(u)); G(a1, b1, ND1(u)); u = NLD(xi); nv w = NLD(xi + 2); G(a2, b2, ND0(v)); G(a3, b3, ND1(v)); v = w; p = p1; q = q1;
      }
      a0 = (a0 + (ND0(u) * p)); b0 = (b0 + (ND0(u) * q)); a1 = (a1 + (ND1(u) * p)); b1 = (b1 + (ND1(u) * q));
      a2 = (a2 + (ND0(v) * p)); b2 = (b2 + (ND0(v) * q)); a3 = (a3 + (ND1(v) * p)); b3 = (b3 + (ND1(v) * q));
#undef G
#else
#pragma clang loop unroll(disable)
      for (long r = 0; r < k; ++r, xi += m, xj += m) {
        nv p = NLD(xj), q = NLD(xj + 2), u = NLD(xi), v = NLD(xi + 2);
        a0 = (a0 + (ND0(u) * p)); b0 = (b0 + (ND0(u) * q)); a1 = (a1 + (ND1(u) * p)); b1 = (b1 + (ND1(u) * q));
        a2 = (a2 + (ND0(v) * p)); b2 = (b2 + (ND0(v) * q)); a3 = (a3 + (ND1(v) * p)); b3 = (b3 + (ND1(v) * q));
      }
#endif
      double* c = C + i0 * ldc + j0;
      NST(c, a0); NST(c + 2, b0); NST(c + ldc, a1); NST(c + ldc + 2, b1); NST(c + 2 * ldc, a2); NST(c + 2 * ldc + 2, b2); NST(c + 3 * ldc, a3); NST(c + 3 * ldc + 2, b3);
    }
  }
}
/* S = (P + v * Q) + diag(x) - [C 0; 0 0], lower triangle only under NSQ_TRI. C is m x m with stride ldc. */
NAL void nsq_assemble(const long n, const long m, const double* P, const double* Q, double v, const double* x, const double* C, const long ldc, double* S) {
  const nv b = NDUP(v);
#pragma clang loop unroll(disable)
  for (long i = 0; i < n; ++i, P += n, Q += n, S += n, C += ldc) {
#if NSQ_AHEAD
    /* four columns per step; the up to three entries past the diagonal are never read */
    const long end = NSQ_TRI ? (i + 4) & ~3L : n, sub = i < m ? (end < m ? end : m) : 0;
    nv p0 = NLD(P), p1 = NLD(P + 2), q0 = NLD(Q), q1 = NLD(Q + 2);
    long j = 0;
#define NSQ_ROW(SUB) \
    for (; j < (SUB ? sub : end); j += 4) { \
      const long k = j + 4 < end ? j + 4 : j; \
      nv n0 = NLD(P + k), n1 = NLD(P + k + 2); NPIN(n0, n1); NPIN(p0, p1); \
      nv s0 = (p0 + (b * q0)), s1 = (p1 + (b * q1)); \
      if (SUB) { nv c0 = NLD(C + j), c1 = NLD(C + j + 2); NPIN(c0, c1); q0 = NLD(Q + k); q1 = NLD(Q + k + 2); s0 = s0 - c0; s1 = s1 - c1; } \
      else { NPIN(s0, s1); q0 = NLD(Q + k); q1 = NLD(Q + k + 2); } \
      NST(S + j, s0); NST(S + j + 2, s1); p0 = n0; p1 = n1; \
    }
#pragma clang loop unroll(disable)
    NSQ_ROW(1)
#pragma clang loop unroll(disable)
    NSQ_ROW(0)
#undef NSQ_ROW
#else
    const long end = NSQ_TRI ? i + 1 : n, sub = i < m ? (end < m ? end : m) : 0;
    long j = 0;
#pragma clang loop unroll(disable)
    for (; j < sub; j += 2) NST(S + j, (NLD(P + j) + (b * NLD(Q + j))) - NLD(C + j));
#pragma clang loop unroll(disable)
    for (; j < end; j += 2) NST(S + j, (NLD(P + j) + (b * NLD(Q + j))));
#endif
    double d = ((P[i] + (v * Q[i])) + x[i]);
    S[i] = i < m ? d - C[i] : d;
  }
}
static __attribute__((noinline)) void nsq_chol16(const double* A, double* L, int32_t* status) { nsq_chol(16, A, L, status); }
static __attribute__((noinline)) void nsq_chol28(const double* A, double* L, int32_t* status) { nsq_chol(28, A, L, status); }
static __attribute__((noinline)) void nsq_trsm16x12(const double* T, const double* S, double scale, double* XT, double* X) { nsq_trsm(16, 12, T, S, scale, XT, X); }
static __attribute__((noinline)) void nsq_syrk16x12(const double* X, double* C) { nsq_syrk(16, 12, 16, X, C); }
