// One MPPI update over blocks [first, last) of U vectors of L samples, in one pass.
//
// The state is (s, v, d) = (sin theta, 1 - cos theta, dt * omega). theta itself is never needed: each step
// turns the unit vector by d, |d| <= 0.4, with three shears, so there is no libm call and no range reduction.
// v rather than cos theta keeps the running cost accurate near the top, where 1 - cos theta is tiny.
//
// Parameters: NAME, T (state), S (cost), V, L (lanes), U (vectors in flight), DUP, VMIN, VMAX, FMA, FMS, SIN_N/SIN_C, TAN_N/TAN_C (terms, NT >= NS),
// LAYOUT 0: noise[block][H][B], the native order. 1: noise[N][H], scaly's order, transposed per block.
//        2: no input noise, each block draws its own.
#define B (L * U)
#define EACH for (int i = 0; i < U; ++i)
static void NAME(const args_t* a, const void* noise_, int first, int last, part_t* out) {
  enum { NS = SIN_N, NT = TAN_N };
  static const T constants[24] = {DT * DT * 15, DT * DT * 3, 4, 0.05 / (DT * DT), SIN_C, TAN_C};
  V KV[(4 + NS + NT + L - 1) / L];
  for (int i = 0; i < (4 + NS + NT + L - 1) / L; ++i) {
    KV[i] = LOAD(constants + i * L);
    HIDE(KV[i]);  // or the compiler turns each lane back into a constant of its own
  }
  T nom[H], gn[H];
  const double gamma = a->temperature / (a->sigma * a->sigma);
  for (int k = 0; k < H; ++k) nom[k] = (T)a->nominal[k], gn[k] = (T)(gamma * a->nominal[k]);
  const double h0 = sin(0.5 * a->x[0]);
  const V s0 = DUP((T)sin(a->x[0])), v0 = DUP((T)(2 * h0 * h0)), d0 = DUP((T)(DT * a->x[1]));
  V ulo = DUP((T)-U_MAX), uhi = DUP((T)U_MAX), dlo = DUP((T)-D_MAX), dhi = DUP((T)D_MAX);
  HIDE(ulo); HIDE(uhi); HIDE(dlo); HIDE(dhi);
  const S beta = (S)(1 / a->temperature);
  S best = INFINITY, wsum = 0;
  ACC acc[H];
  memset(acc, 0, sizeof acc);
#if LAYOUT == 2
  rng_t rng;
  rng_seed(&rng, a->seed + 0x1234567ull * (uint64_t)first);
#endif
  for (int b = first; b < last; ++b) {
#if LAYOUT == 0
    const T* noise = (const T*)noise_ + (size_t)b * B * H;
    __builtin_prefetch(noise + B * H);
#elif LAYOUT == 1
    T noise[B * H];
    TRANSPOSE((const T*)noise_ + (size_t)b * B * H, noise);
#else
    T noise[B * H];
    DRAW(&rng, (float)a->sigma, noise);
#endif
    V s[U], v[U], d[U];
    COST c[U];
    EACH s[i] = s0, v[i] = v0, d[i] = d0;
    COST_ZERO(c);
    for (int k0 = 0; k0 < H; k0 += CHUNK) {
      V q[U];  // running cost of this chunk, widened into c after it
      EACH q[i] = DUP(0);
      for (int k = k0; k < k0 + CHUNK; ++k) {
        MCA("BEGIN");
        const T* e = noise + k * B;
        V u[U], d2[U], sd[U], td[U], pw[U];
        EACH u[i] = LOAD(e + i * L);
        EACH q[i] = FMAN(q[i], u[i], gn[k]);
        EACH u[i] = VMAX(VMIN(u[i] + DUP(nom[k]), uhi), ulo);
        EACH d[i] = FMAC(d[i], s[i], 0);
        EACH d[i] = FMAC(d[i], u[i], 1);
        EACH d[i] = VMAX(VMIN(d[i], dhi), dlo);
        // sin(d) and tan(d/2) from shared odd powers of d. Every constant is a lane of a register, so no fused
        // multiply-add overwrites a constant and the A55 spends no slot copying one.
        EACH d2[i] = d[i] * d[i];
        EACH sd[i] = MULC(d[i], 4), td[i] = MULC(d[i], 4 + NS);
        EACH pw[i] = d[i];
        for (int j = 1; j < NT; ++j) {
          EACH pw[i] = pw[i] * d2[i];
          if (j < NS) EACH sd[i] = FMAC(sd[i], pw[i], 4 + j);
          EACH td[i] = FMAC(td[i], pw[i], 4 + NS + j);
        }
        EACH v[i] = FMA(v[i], td[i], s[i]);
        EACH s[i] = FMS(s[i] + sd[i], sd[i], v[i]);
        EACH v[i] = FMA(v[i], td[i], s[i]);
        EACH q[i] = FMAC(q[i], v[i], 2);
        EACH q[i] = FMAC(q[i], d2[i], 3);
        MCA("END");
      }
      COST_ADD(c, q);
    }
    S m = COST_MIN(c);
    if (m < best) {
      S f = best == INFINITY ? 0 : (S)exp((m - best) * beta);
      wsum *= f;
      for (int k = 0; k < H; ++k) acc[k] = ACC_SCALE(acc[k], f);
      best = m;
    } else if (!a->noskip && (m - best) * beta > SKIP_TEMPERATURES) continue;
    V w[U];
    wsum += WEIGHTS(c, best, beta, w);
    for (int k = 0; k < H; ++k) {
      const T* e = noise + k * B;
      V n = DUP(nom[k]), t = VMAX(VMIN(LOAD(e) + n, uhi), ulo) * w[0];
      for (int i = 1; i < U; ++i) t = FMA(t, VMAX(VMIN(LOAD(e + i * L) + n, uhi), ulo), w[i]);
      acc[k] = ACC_ADD(acc[k], t);
    }
  }
  out->min = best;
  out->wsum = wsum;
  for (int k = 0; k < H; ++k) out->acc[k] = ACC_SUM(acc[k]);
}
#undef B
#undef EACH
#undef NAME
#undef LAYOUT
#undef U
