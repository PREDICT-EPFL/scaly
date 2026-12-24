#include "dial.h"
tables_t T;
int PACK = 1, PHASE = 3;
static float STEP_STD[ND];
static void init_std(void) { if (!STEP_STD[0]) for (int i = 0; i < ND; ++i) STEP_STD[i] = expf(-i / (2 * 0.25f * ND)); }

void plan_scalar(const call_t* c, const float* W, uint64_t seed, int threads, plan_t* p, float* cost0, int* seq0) {
  static float kn[NW][K][3], tf[NW], cost[NW], w[NW], buf[NW * NV];
  static int seq[NW];
  init_std();
  memcpy(p->knots, c->mean, sizeof p->knots), p->tf = c->tf;
  rng_t rng; rng_seed(&rng, seed);
  for (int d = 0; d < ND; ++d) {
    const float* n = W ? W + d * NW * NV : buf;
    if (!W) for (int i = 0; i < NW * NV; i += 8) {
      float32x4_t a, b; normal8(&rng, 1, &a, &b); vst1q_f32(buf + i, a), vst1q_f32(buf + i + 4, b);
      for (int l = i; l < i + 8; ++l) buf[l] *= T.std[l % NV] * STEP_STD[d];
    }
    for (int i = 0; i < NW; ++i) {
      for (int j = 0; j < K; ++j) for (int a = 0; a < 3; ++a) kn[i][j][a] = clampf(p->knots[j][a] + n[i * NV + 3 * j + a], -UMAX[a], UMAX[a]);
      tf[i] = clampf(p->tf + n[i * NV + 3 * K], 0, 5);
      cost[i] = rollout_scalar(c, kn[i], tf[i], &seq[i]);
    }
    if (!d && cost0) memcpy(cost0, cost, sizeof cost), memcpy(seq0, seq, sizeof seq);
    weigh(cost, seq, w, p);
    memset(p->knots, 0, sizeof p->knots), p->tf = 0;
    for (int i = 0; i < NW; ++i) {
      for (int j = 0; j < K; ++j) for (int a = 0; a < 3; ++a) p->knots[j][a] += w[i] * kn[i][j][a];
      p->tf += w[i] * tf[i];
    }
  }
  p->valid = final_valid(c, p->knots, p->tf);
}

// ---- vector version: L samples side by side, in clang/gcc vector types
#ifndef L
#define L 8
#endif
typedef float vf __attribute__((vector_size(4 * L)));
typedef int32_t vi __attribute__((vector_size(4 * L)));
typedef struct { vf x, y, vx, vy; } body;
#define V(c) ((vf){0} + (float)(c))
INL vf sel(vi m, vf a, vf b) { return (vf)((m & (vi)a) | (~m & (vi)b)); }
typedef union { vf v; vi i; float32x4_t q[L / 4]; uint32x4_t u[L / 4]; float f[L]; int32_t s[L]; } uv;
INL int any(vi m) { uv a = {.i = m}; uint32x4_t o = a.u[0]; for (int i = 1; i < L / 4; ++i) o = vorrq_u32(o, a.u[i]); return vmaxvq_u32(o) != 0; }
INL vf vminf(vf a, float b) { uv x = {.v = a}; for (int i = 0; i < L / 4; ++i) x.q[i] = vminq_f32(x.q[i], vdupq_n_f32(b)); return x.v; }
INL vf vmaxf(vf a, float b) { uv x = {.v = a}; for (int i = 0; i < L / 4; ++i) x.q[i] = vmaxq_f32(x.q[i], vdupq_n_f32(b)); return x.v; }
INL vf clampv(vf a, float m) { return vminf(vmaxf(a, -m), m); }
INL vf vabd(vf a, float b) { uv x = {.v = a}; for (int i = 0; i < L / 4; ++i) x.q[i] = vabdq_f32(x.q[i], vdupq_n_f32(b)); return x.v; }
INL vf inv_sqrt(vf a) {
  uv x = {.v = a}, y;
  for (int i = 0; i < L / 4; ++i) {
    float32x4_t q = vmaxq_f32(x.q[i], vdupq_n_f32(1e-20f)), r = vrsqrteq_f32(q);
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(q, r), r));
    y.q[i] = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(q, r), r));
  }
  return y.v;
}
INL vf vfloor(vf a) { uv x = {.v = a}; for (int i = 0; i < L / 4; ++i) x.q[i] = vrndmq_f32(x.q[i]); return x.v; }
INL vi outside(const body* b, float r) { return (vabd(b->x, 0.5f * TW) > 0.5f * TW - r) | (vabd(b->y, 0.5f * TH) > 0.5f * TH - r); }

typedef struct { vi r1, r2, hit; vf hit_y; vi bounce[6]; } vevents;
INL void reflect(vf* x, vf* v, float lo, float hi, vi* a, vi* b) {
  *a = *x < lo; *x = sel(*a, 2 * lo - *x, *x), *v = sel(*a, -*v, *v);
  *b = *x > hi; *x = sel(*b, 2 * hi - *x, *x), *v = sel(*b, -*v, *v);
}
INL vi vcollide(body* a, body* p) {
  vf dx = a->x - p->x, dy = a->y - p->y, d2 = dx * dx + dy * dy;
  vi on = (d2 < (RR + RP) * (RR + RP)) & (d2 > 1e-12f);
  vf ir = inv_sqrt(d2), s = ((a->vx - p->vx) * dx + (a->vy - p->vy) * dy) * ir * ir, c = 0.5f * ((RR + RP) * ir - 1);
  s = (vf)((vi)s & on), c = (vf)((vi)c & on);
  vf s1 = s * (2 * MP / (MR + MP)), s2 = s * (2 * MR / (MR + MP));
  a->vx -= s1 * dx, a->vy -= s1 * dy, p->vx += s2 * dx, p->vy += s2 * dy;
  a->x += c * dx, a->y += c * dy, p->x -= c * dx, p->y -= c * dy;
  return on;
}
// walls and contacts of the three bodies after they moved; only called when some sample touches something
static __attribute__((noinline)) void contacts(body* r1, body* r2, body* p, vevents* e) {
  vi a, b;
  vi top = p->y >= YMAX, bottom = p->y <= YMIN;
  e->hit_y = p->y, e->hit = p->x < RP;
  reflect(&p->x, &p->vx, RP, TW - RP, &a, &b);
  e->bounce[0] = a & top, e->bounce[5] = a & bottom, e->bounce[2] = b & top, e->bounce[3] = b & bottom;
  reflect(&p->y, &p->vy, RP, TH - RP, &e->bounce[4], &e->bounce[1]);
  reflect(&r1->x, &r1->vx, RR, TW - RR, &a, &b), reflect(&r1->y, &r1->vy, RR, TH - RR, &a, &b);
  reflect(&r2->x, &r2->vx, RR, TW - RR, &a, &b), reflect(&r2->y, &r2->vy, RR, TH - RR, &a, &b);
  e->r1 = vcollide(r1, p), e->r2 = vcollide(r2, p);
}
INL void coast(body* b, vf dt, vf drag) { b->x += b->vx * dt, b->y += b->vy * dt, b->vx *= drag, b->vy *= drag; }
INL vf dist2(const body* a, const body* b) { vf dx = a->x - b->x, dy = a->y - b->y; return dx * dx + dy * dy; }

// ---- work shared by the threads
enum { NB = NW / L, CHUNK = 40 / L };
static struct {
  const call_t* c; const float* W; uint64_t seed; int threads, d; plan_t* p; float* cost0; int* seq0;
  vf kn[NB][3 * K], tf[NB]; float cost[NW] __attribute__((aligned(64))), w[NW]; int seq[NW] __attribute__((aligned(64)));
  atomic_int next[ND], ready, go;
} S;
typedef struct { int n, idx[2 * L], moved[2 * L]; float v[13][2 * L]; } queue_t;  // samples that head to the goal: r1, r2, puck, cost

static __attribute__((noinline)) void goal_batch(queue_t* q, int n) {
  body r1, r2, p; vf base;
  int moving = 0;
  uv on;
  for (int l = 0; l < L; ++l) on.s[l] = l < n ? -1 : 0, moving |= l < n && q->moved[l];
  for (int v = 0; v < 13; ++v) memcpy(v < 4 ? (vf*)&r1 + v : v < 8 ? (vf*)&r2 + v - 4 : v < 12 ? (vf*)&p + v - 8 : &base, q->v[v], sizeof(vf));
  vi active = on.i, r2c = {0}, hit = {0}, stopped = {0};
  vf sum = {0}, hit_y = V(-1), drag = V(1 - FRICTION * DTG), dt = V(DTG);
  int seq[L] = {0}, pw[L]; for (int l = 0; l < L; ++l) pw[l] = 1;
  const float cx = -T.J[0][0] * T.home[0], cy = -T.J[1][1] * T.home[1], kp = T.J[0][0], kd = T.J[0][3];
  for (int k = 0; k < HG; ++k) {
    vf ux = clampv(cx + kp * r1.x + kd * r1.vx, UMAX[0]), uy = clampv(cy + kp * r1.y + kd * r1.vy, UMAX[1]);
    vf d2 = dist2(&p, &r2), d = d2 * inv_sqrt(d2);
    coast(&r1, dt, drag);
    r1.x += ux * (0.5f * DTG * DTG / MR), r1.y += uy * (0.5f * DTG * DTG / MR), r1.vx += ux * (DTG / MR), r1.vy += uy * (DTG / MR);
    coast(&p, dt, drag);
    if (moving) coast(&r2, dt, drag);
    vi touch = outside(&p, RP) | outside(&r1, RR) | (dist2(&r1, &p) < (RR + RP) * (RR + RP)) | (dist2(&r2, &p) < (RR + RP) * (RR + RP));
    if (__builtin_expect(moving || any(touch & active), 0)) {
      vevents e;
      contacts(&r1, &r2, &p, &e);
      moving |= any(e.r2 & active);
      r2c |= e.r2 & active;
      uv a = {.i = active}, b[6];
      for (int w = 0; w < 6; ++w) b[w].i = e.bounce[w];
      for (int l = 0; l < L; ++l) if (a.s[l]) for (int w = 0, m = 0; w < 6; ++w) if (b[w].s[l] && m < 2) seq[l] += (w + 1) * pw[l], pw[l] *= 10, ++m;
      vi now = e.hit & active;
      hit |= now, hit_y = sel(now, e.hit_y, hit_y), stopped = (vi)sel(now, (vf)(((vi){0}) + k), (vf)stopped), active &= ~now;
      sum += (vf)((vi)d & active);
      if (!any(active)) break;
    } else sum += (vf)((vi)d & active);
  }
  vf g = hit_y - 0.5f * TH;
  uv c = {.v = base + 1e3f * g * g}, h = {.i = hit & ~r2c}, h0 = {.i = hit}, s = {.v = sum}, st = {.i = stopped};
  for (int l = 0; l < n; ++l) {
    float t = (float)st.s[l] / HG;
    S.cost[q->idx[l]] = c.f[l] - (h0.s[l] && st.s[l] ? 3e1f * s.f[l] / st.s[l] : 0) + 3e1f * t * t;
    S.seq[q->idx[l]] = h.s[l] ? seq[l] : INVALID;
  }
}
INL void flush(queue_t* q, int n) {
  goal_batch(q, n);
  q->n -= n;
  for (int v = 0; v < 13; ++v) memcpy(q->v[v], q->v[v] + L, sizeof(float) * L);
  memcpy(q->idx, q->idx + L, sizeof(int) * L), memcpy(q->moved, q->moved + L, sizeof(int) * L);
}
static __attribute__((noinline)) void block(int d, int b, queue_t* q) {
  const call_t* c = S.c;
  vf* kn = S.kn[b]; vf tf;
  if (S.W) for (int v = 0; v < NV; ++v) { uv x; for (int l = 0; l < L; ++l) x.f[l] = S.W[(size_t)(d * NW + b * L + l) * NV + v]; if (v < 3 * K) kn[v] = x.v; else tf = x.v; }
  else {
    rng_t rng; rng_seed(&rng, S.seed + (uint64_t)(d * NB + b) * 0x632be59bd9b4e019ull);
    for (int v = 0; v < NV; v += 8 / L) {
      union { vf v[8 / L]; float32x4_t q[2]; } x;
      normal8(&rng, 1, &x.q[0], &x.q[1]);
      for (int i = 0; i < 8 / L; ++i) { vf y = x.v[i] * (T.std[v + i] * STEP_STD[d]); if (v + i < 3 * K) kn[v + i] = y; else tf = y; }
    }
  }
  for (int v = 0; v < 3 * K; ++v) kn[v] = clampv(kn[v] + S.p->knots[v / 3][v % 3], UMAX[v % 3]);
  S.tf[b] = tf = vminf(vmaxf(tf + S.p->tf, 0), 5);
  if (PHASE < 2) return;
  body r1, r2, p;
  for (int i = 0; i < 4; ++i) { int s = (int[]){0, 1, 3, 4}[i]; ((vf*)&r1)[i] = V(c->x0[s]), ((vf*)&r2)[i] = V(c->x0[6 + s]), ((vf*)&p)[i] = V(c->x0[12 + s]); }
  int moving = c->x0[9] != 0 || c->x0[10] != 0;
  vf dt = tf * (1.0f / H), drag = 1 - FRICTION * dt, f1 = dt * (1 / MR), f0 = 0.5f * dt * f1, itf = 1 / tf, rt = tf * (1 / c->tf);
  vf d2 = dist2(&r1, &p), dist = d2 * inv_sqrt(d2), cost = {0}, side = {0};
  vf rx = rt * c->rate[0], ry = rt * c->rate[1];
  for (int k = 0; k < H; ++k) {
    const float* A = T.A[k];
    vf ux = A[0] * c->k0[0] + T.r[k] * rx, uy = A[0] * c->k0[1] + T.r[k] * ry;
    for (int j = 0; j < K; ++j) ux += A[j + 1] * kn[3 * j], uy += A[j + 1] * kn[3 * j + 1];
    ux = clampv(ux, UMAX[0]), uy = clampv(uy, UMAX[1]);
    r1.x += r1.vx * dt + ux * f0, r1.y += r1.vy * dt + uy * f0, r1.vx = r1.vx * drag + ux * f1, r1.vy = r1.vy * drag + uy * f1;
    coast(&p, dt, drag);
    if (moving) coast(&r2, dt, drag);
    d2 = dist2(&r1, &p);
    vi touch = outside(&p, RP) | outside(&r1, RR) | (d2 < (RR + RP) * (RR + RP)) | (dist2(&r2, &p) < (RR + RP) * (RR + RP));
    if (moving || any(touch)) {
      vevents e;
      contacts(&r1, &r2, &p, &e);
      moving |= any(e.r2);
      d2 = dist2(&r1, &p);
    }
    vf dn = d2 * inv_sqrt(d2), s = (dn - dist) * itf, o = r1.x - 0.5f * TW;
    dist = dn, cost += s * s * s, side += (vf)((r1.x < 0.52f * TW) & (vi)(o * o));
  }
  cost = 1e2f * cost + 1e4f * side + 4e2f * d2 + 1e1f * tf * tf;
  for (int v = 0; v < 3 * (K - 1); ++v) { vf e = kn[v + 3] - kn[v]; cost += e * e; }
  vf a = p.vy / (p.vx + 1e-8f), y = a * RP + (p.y - a * p.x);
  const float m = TH - 2 * RP;
  y -= m * vfloor(y * (1 / m));
  uv go = {.i = (y >= YMIN) & (y <= YMAX) & (p.vx < 0)};
  for (int l = 0; l < L; ++l) S.cost[b * L + l] = INFINITY, S.seq[b * L + l] = INVALID;
  if (PHASE < 3 || !any(go.i)) return;
  uv out[13] = {{r1.x}, {r1.y}, {r1.vx}, {r1.vy}, {r2.x}, {r2.y}, {r2.vx}, {r2.vy}, {p.x}, {p.y}, {p.vx}, {p.vy}, {cost}};
  for (int l = 0; l < L; ++l) if (go.s[l]) {
    for (int v = 0; v < 13; ++v) q->v[v][q->n] = out[v].f[l];
    q->idx[q->n] = b * L + l, q->moved[q->n] = moving, ++q->n;
  }
  if (q->n >= L) flush(q, L);
  if (!PACK && q->n) flush(q, q->n);
}
static void average(void) {
  plan_t* p = S.p;
  weigh(S.cost, S.seq, S.w, p);
  vf sum[3 * K + 1] = {0};
  for (int b = 0; b < NB; ++b) {
    vf w; memcpy(&w, S.w + b * L, sizeof w);
    if (!any(w > 0)) continue;
    for (int v = 0; v < 3 * K; ++v) sum[v] += w * S.kn[b][v];
    sum[3 * K] += w * S.tf[b];
  }
  for (int v = 0; v <= 3 * K; ++v) { uv s = {.v = sum[v]}; float t = 0; for (int l = 0; l < L; ++l) t += s.f[l]; if (v < 3 * K) p->knots[v / 3][v % 3] = t; else p->tf = t; }
}
static void work(int t) {
  queue_t q = {0};
  for (int d = 0; d < ND; ++d) {
    int b;
    while ((b = atomic_fetch_add_explicit(&S.next[d], CHUNK, memory_order_relaxed)) < NB)
      for (int e = b + CHUNK < NB ? b + CHUNK : NB; b < e; ++b) block(d, b, &q);
    if (q.n) flush(&q, q.n);
    if (t) {
      atomic_fetch_add_explicit(&S.ready, 1, memory_order_release);
      while (atomic_load_explicit(&S.go, memory_order_acquire) <= d) __asm__ volatile("yield");
    } else {
      while (atomic_load_explicit(&S.ready, memory_order_acquire) < (S.threads - 1) * (d + 1)) __asm__ volatile("yield");
      if (!d && S.cost0) memcpy(S.cost0, S.cost, sizeof S.cost), memcpy(S.seq0, S.seq, sizeof S.seq);
      if (PHASE >= 3) average();
      atomic_store_explicit(&S.go, d + 1, memory_order_release);
    }
  }
}
void plan_vector(const call_t* c, const float* W, uint64_t seed, int threads, plan_t* p, float* cost0, int* seq0) {
  init_std();
  S.c = c, S.W = W, S.seed = seed, S.threads = threads, S.p = p, S.cost0 = cost0, S.seq0 = seq0;
  for (int d = 0; d < ND; ++d) atomic_store(&S.next[d], 0);
  atomic_store(&S.ready, 0), atomic_store(&S.go, 0);
  memcpy(p->knots, c->mean, sizeof p->knots), p->tf = c->tf;
  pool_run(work, threads);
  p->valid = final_valid(c, p->knots, p->tf);
}
