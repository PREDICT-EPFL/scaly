// DIAL planner (holohover python-sim/controllers/dial) by hand: a plain scalar version and a vector one.
#pragma once
#include "x/mppi.h"
#undef H
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
enum { NW = 2000, ND = 8, H = 15, K = 5, HG = 25, NV = 3 * K + 1 };
#define TW 2.13f
#define TH 1.06f
#define GOAL 0.34f
#define FRICTION 0.3f
#define RR 0.07f
#define RP 0.035f
#define MR 0.116f
#define MP 0.023f
#define DTG 0.04f
#define INVALID 67
static const float UMAX[3] = {0.35f, 0.35f, 0.005f};
#define YMIN (0.5f * TH - 0.5f * GOAL)
#define YMAX (0.5f * TH + 0.5f * GOAL)

typedef struct { float A[H][K + 1], r[H], A2[H][K + 1], J[3][6], home[6], std[NV]; } tables_t;  // J: d(LQR input)/d(state)
typedef struct { float x0[18], k0[3], rate[3], mean[K][3], tf, knots[K][3], tf_out, cost, valid; } call_t;
typedef struct { float knots[K][3], tf, cost; int seq, valid, uniform, survivors; } plan_t;
extern tables_t T;
INL float clampf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }

// ---- plain scalar C, line by line after the JAX code
typedef struct { int r1, r2, scored, bounce[6]; float hit_y; } events_t;
static void wall(float* x, float* y, float* vx, float* vy, float r, events_t* e) {
  int in = *y >= YMIN && *y <= YMAX, top = *y >= YMAX, bottom = *y <= YMIN;
  memset(e, 0, sizeof *e), e->hit_y = -1;
  if (*x - r < 0) e->hit_y = *y;
  e->scored = *x - r < 0 && in ? 1 : *x + r > TW && in ? 2 : 0;
  if (*x - r < 0) *x = 2 * r - *x, *vx = -*vx, e->bounce[0] += top, e->bounce[5] += bottom;
  if (*x + r > TW) *x = 2 * (TW - r) - *x, *vx = -*vx, e->bounce[2] += top, e->bounce[3] += bottom;
  if (*y - r < 0) *y = 2 * r - *y, *vy = -*vy, e->bounce[4]++;
  if (*y + r > TH) *y = 2 * (TH - r) - *y, *vy = -*vy, e->bounce[1]++;
}
static int collide(float* a, float* p) {  // robot, puck: x y . vx vy
  float dx = a[0] - p[0], dy = a[1] - p[1], dist = sqrtf(dx * dx + dy * dy);
  if (!(dist < RR + RP && dist > 1e-6f)) return 0;
  float s = ((a[3] - p[3]) * dx + (a[4] - p[4]) * dy) / (dist * dist), c = 0.5f * (RR + RP - dist) / dist;
  a[3] -= 2 * MP / (MR + MP) * s * dx, a[4] -= 2 * MP / (MR + MP) * s * dy;
  p[3] += 2 * MR / (MR + MP) * s * dx, p[4] += 2 * MR / (MR + MP) * s * dy;
  a[0] += c * dx, a[1] += c * dy, p[0] -= c * dx, p[1] -= c * dy;
  return 1;
}
static void physics(float* x, const float* u, float dt, events_t* e) {
  events_t none;
  for (int b = 0; b < 3; ++b) {
    float *s = x + 6 * b, m = b < 2 ? MR : MP;
    for (int i = 0; i < 2; ++i) {
      float a = b == 0 ? clampf(u[i], -UMAX[i], UMAX[i]) / m : 0;
      s[i] += s[3 + i] * dt + 0.5f * a * dt * dt;
      s[3 + i] = s[3 + i] * (1 - FRICTION * dt) + a * dt;
    }
    wall(&s[0], &s[1], &s[3], &s[4], b < 2 ? RR : RP, b < 2 ? &none : e);
  }
  e->r1 = collide(x, x + 12), e->r2 = collide(x + 6, x + 12);
}
typedef struct { int r1, r2, scored, seq, stopped; float hit_y, avg; } shot_t;
static void goal_check(float* x, shot_t* s) {
  memset(s, 0, sizeof *s), s->hit_y = -1;
  float sum = 0;
  int pow10 = 1;
  for (int k = 0; k < HG && s->hit_y == -1; ++k) {
    float u[3] = {0}, d = hypotf(x[12] - x[6], x[13] - x[7]);
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 6; ++j) u[i] += T.J[i][j] * (x[j] - T.home[j]);
    events_t e;
    physics(x, u, DTG, &e);
    for (int w = 0, n = 0; w < 6; ++w) if (e.bounce[w] && n < 2) s->seq += (w + 1) * pow10, pow10 *= 10, ++n;
    s->r1 |= e.r1, s->r2 |= e.r2, s->scored = e.scored, s->hit_y = e.hit_y;
    if (s->hit_y == -1) sum += d; else s->stopped = k;
  }
  s->avg = s->stopped ? sum / s->stopped : 0;
}
INL int heading(const float* p) {
  float a = p[4] / (p[3] + 1e-8f), y = a * RP + (p[1] - a * p[0]), m = TH - 2 * RP;
  y -= m * floorf(y / m);
  return y >= YMIN && y <= YMAX && p[3] < 0;
}
static float rollout_scalar(const call_t* c, const float kn[K][3], float tf, int* seq) {
  float x[18], dt = tf / H, cost = 0;
  memcpy(x, c->x0, sizeof x);
  for (int k = 0; k < H; ++k) {
    float u[3];
    for (int i = 0; i < 3; ++i) {
      u[i] = T.A[k][0] * c->k0[i] + T.r[k] * c->rate[i] * tf / c->tf;
      for (int j = 0; j < K; ++j) u[i] += T.A[k][j + 1] * kn[j][i];
    }
    float d = hypotf(x[0] - x[12], x[1] - x[13]);
    events_t e;
    physics(x, u, dt, &e);
    float s = (hypotf(x[0] - x[12], x[1] - x[13]) - d) / tf;
    cost += 1e2f * s * s * s;
    if (x[0] < 0.52f * TW) cost += 1e4f * (x[0] - 0.5f * TW) * (x[0] - 0.5f * TW);
  }
  for (int j = 0; j + 1 < K; ++j) for (int i = 0; i < 3; ++i) cost += (kn[j + 1][i] - kn[j][i]) * (kn[j + 1][i] - kn[j][i]);
  float dx = x[0] - x[12], dy = x[1] - x[13];
  cost += 4e2f * (dx * dx + dy * dy) + 1e1f * tf * tf;
  *seq = INVALID;
  if (!heading(x + 12)) return INFINITY;
  shot_t s;
  goal_check(x, &s);
  float g = s.hit_y - 0.5f * TH, t = (float)s.stopped / HG;
  if (s.hit_y != -1 && !s.r2) *seq = s.seq;
  return cost + 1e3f * g * g - 3e1f * s.avg + 3e1f * t * t;
}
static int final_valid(const call_t* c, const float kn[K][3], float tf) {
  float x[18]; memcpy(x, c->x0, sizeof x);
  int r1 = 0, r2 = 0;
  for (int k = 0; k < H; ++k) {
    float u[3];
    for (int i = 0; i < 3; ++i) { u[i] = T.A2[k][0] * c->k0[i]; for (int j = 0; j < K; ++j) u[i] += T.A2[k][j + 1] * kn[j][i]; }
    events_t e;
    physics(x, u, tf / H, &e), r1 |= e.r1, r2 |= e.r2;
  }
  int ours = x[0] > 0.5f * TW && x[12] > 0.5f * TW;
  shot_t s;
  goal_check(x, &s);
  return s.scored == 1 && (r1 || s.r1) && !r2 && !s.r2 && ours;
}
// the update of one diffusion step, from all costs; returns through w the weight of each sample (relative)
static void weigh(const float* cost, const int* seq, float* w, plan_t* p) {
  float min = INFINITY, sum[INVALID] = {0};
  int count[INVALID] = {0}, nan = 0, best = -1;
  p->survivors = 0;
  for (int i = 0; i < NW; ++i) min = cost[i] < min ? cost[i] : min, nan |= cost[i] != cost[i], p->survivors += cost[i] < INFINITY;
  p->uniform = nan || min == INFINITY;
  float bc = INFINITY, total = 0;
  if (!p->uniform) {
    for (int i = 0; i < NW; ++i) if (seq[i] < INVALID) sum[seq[i]] += cost[i] - min, count[seq[i]]++;
    for (int g = 0; g < INVALID; ++g) if (count[g] >= 20 && sum[g] / count[g] < bc) bc = sum[g] / count[g], best = g;
    for (int i = 0; i < NW; i += 4) {
      float32x4_t d = vsubq_f32(vld1q_f32(cost + i), vdupq_n_f32(min));
      uint32x4_t on = best < 0 ? vdupq_n_u32(~0u) : vceqq_s32(vld1q_s32(seq + i), vdupq_n_s32(best));
      float32x4_t e = vreinterpretq_f32_u32(vandq_u32(on, vreinterpretq_u32_f32(exp_f32(vmaxq_f32(vmulq_n_f32(d, -0.1f), vdupq_n_f32(-100))))));
      vst1q_f32(w + i, e), total += vaddvq_f32(e);
    }
    p->uniform = !(total > 1e-12f);
  }
  if (p->uniform) for (int i = 0; i < NW; ++i) w[i] = 1.0f / NW;
  else for (int i = 0; i < NW; ++i) w[i] /= total;
  p->seq = best, p->cost = bc;
}
typedef void (*plan_fn)(const call_t* c, const float* W, uint64_t seed, int threads, plan_t* p, float* cost0, int* seq0);
void plan_scalar(const call_t* c, const float* W, uint64_t seed, int threads, plan_t* p, float* cost0, int* seq0);
void plan_vector(const call_t* c, const float* W, uint64_t seed, int threads, plan_t* p, float* cost0, int* seq0);
extern int PACK, PHASE;  // PACK: pack the samples that head to the goal; PHASE: stop after 1 noise, 2 rollout
void pool_run(void (*f)(int), int threads);
