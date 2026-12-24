// check calls.bin: against the JAX results, same noise | quality all.bin SEEDS | time all.bin THREADS SECONDS
#define _GNU_SOURCE
#include "dial.h"
#include <pthread.h>
#include <time.h>
#ifdef __linux__
#include <sched.h>
static void pin(int c) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(c, &s); sched_setaffinity(0, sizeof s, &s); }
#else
static void pin(int c) { (void)c; }
#endif
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static int cmp(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
static atomic_int go, done; static void (*fn)(int); static int active;
static void* worker(void* a) {
  int t = (int)(intptr_t)a, seen = 0; pin(t);
  for (;;) { int g; while ((g = atomic_load_explicit(&go, memory_order_acquire)) == seen) __asm__ volatile("yield"); seen = g; if (t < active) fn(t); atomic_fetch_add_explicit(&done, 1, memory_order_release); }
}
static int spawned = 1;
void pool_run(void (*f)(int), int n) {
  for (; spawned < n; ++spawned) { pthread_t h; pthread_create(&h, NULL, worker, (void*)(intptr_t)spawned); }
  fn = f, active = n;
  if (n > 1) atomic_store(&done, 0), atomic_fetch_add_explicit(&go, 1, memory_order_release);
  f(0);
  if (n > 1) while (atomic_load_explicit(&done, memory_order_acquire) < spawned - 1) __asm__ volatile("yield");
}
static float maxdiff(const plan_t* p, const call_t* c) { float m = 0; for (int i = 0; i < K; ++i) for (int a = 0; a < 2; ++a) m = fmaxf(m, fabsf(p->knots[i][a] - c->knots[i][a])); return m; }
int main(int argc, char** argv) {
  pin(0);
  FILE* f = fopen("dial/calls.bin", "rb"); int h[4];
  if (!f || fread(h, 4, 4, f) != 4 || fread(&T, sizeof T, 1, f) != 1) return 1;
  if (!strcmp(argv[1], "check")) {
    float *W = malloc(sizeof(float) * ND * NW * NV), *c0 = malloc(4 * NW), *s0 = malloc(4 * NW), *cost = malloc(4 * NW); int* seq = malloc(4 * NW);
    plan_fn fns[] = {plan_scalar, plan_vector};
    long same[2] = {0}, close[2] = {0}, n = 0, fin = 0; int valid[2] = {0}, near[2] = {0};
    for (int i = 0; i < h[0]; ++i) {
      call_t c; if (fread(&c, sizeof c, 1, f) != 1 || fread(c0, 4, NW, f) != NW || fread(s0, 4, NW, f) != NW || fread(W, 4, ND * NW * NV, f) != ND * NW * NV) return 1;
      printf("%2d  JAX tf %.3f cost %7.2f valid %d", i, c.tf_out, c.cost, (int)c.valid);
      for (int v = 0; v < 2; ++v) {
        plan_t p; fns[v](&c, W, 0, argc > 2 ? atoi(argv[2]) : 1, &p, cost, seq);
        for (int j = 0; j < NW; ++j) { int a = isfinite(c0[j]), b = isfinite(cost[j]); if (!v) n++, fin += a; same[v] += seq[j] == (int)s0[j] && a == b; close[v] += a && b && fabsf(cost[j] - c0[j]) < 0.01f + 1e-3f * fabsf(c0[j]); }
        float md = maxdiff(&p, &c); valid[v] += p.valid == (int)c.valid, near[v] += md < 0.0035f && fabsf(p.tf - c.tf_out) < 0.005f;
        printf(" | %s tf %.3f cost %7.2f valid %d seq %2d knots diff %.4f%s", v ? "vector" : "scalar", p.tf, p.cost, p.valid, p.seq, md, p.uniform ? " uniform" : "");
      }
      puts("");
    }
    for (int v = 0; v < 2; ++v) printf("%s: first step: same shot or rejection %ld/%ld, same cost %ld/%ld; after 8 steps: same valid flag %d/%d, plan within 1%% of the force limit and 5 ms %d/%d\n", v ? "vector" : "scalar", same[v], n, close[v], fin, valid[v], h[0], near[v], h[0]);
    return 0;
  }
  static call_t all[1000]; int n = fread(all, sizeof *all, 1000, fopen("dial/all.bin", "rb"));
  if (!strcmp(argv[1], "quality")) {
    int seeds = atoi(argv[2]); double jv = 0;
    for (int i = 0; i < n; ++i) jv += all[i].valid;
    printf("JAX: %.0f of %d plans valid\n", jv, n);
    for (int v = 0; v < 2; ++v) {
      double val = 0, agree = 0, tf = 0; int m = 0;
      for (int i = 0; i < n; ++i) { int a = 0; for (int s = 0; s < seeds; ++s) { plan_t p; (v ? plan_vector : plan_scalar)(&all[i], NULL, s * 7919 + i + 1, 1, &p, NULL, NULL); a += p.valid; if (all[i].valid && p.valid) tf += fabsf(p.tf - all[i].tf_out), ++m; } val += (double)a / seeds; agree += all[i].valid ? (double)a / seeds : 1 - (double)a / seeds; }
      printf("%s, own noise, %d seeds: %.1f valid on average, agrees with JAX on %.1f of %d, mean |tf difference| of valid plans %.1f ms\n", v ? "vector" : "scalar", seeds, val, agree, n, 1e3 * tf / m);
    }
    return 0;
  }
  int threads = atoi(argv[2]); double secs = atof(argv[3]);
  static double t[100000];
  struct { const char* name; plan_fn f; int pack, phase; } vs[] = {{"scalar", plan_scalar, 1, 3}, {"noise only", plan_vector, 1, 1}, {"+ rollouts", plan_vector, 1, 2}, {"full, not packed", plan_vector, 0, 3}, {"full, packed", plan_vector, 1, 3}};
  for (int v = 0; v < 5; ++v) {
    if (vs[v].f == plan_scalar && threads > 1) continue;
    PACK = vs[v].pack, PHASE = vs[v].phase;
    int m = 0, worst = 0; double s0 = now(), sv = 0;
    for (int r = 0; r < 1000 && (r == 0 || now() - s0 < secs * 1e3); ++r) for (int i = 0; i < n; i += v ? 1 : 6) {
      if (r && now() - s0 > secs * 1e3) break;
      plan_t p; double a = now(); vs[v].f(&all[i], NULL, r * 1000 + i + 1, threads, &p, NULL, NULL); t[m] = now() - a; sv += p.survivors; if (t[m] > t[worst]) worst = m; ++m;
    }
    qsort(t, m, sizeof *t, cmp);
    printf("%-18s %d threads: median %7.2f  p90 %7.2f  p99 %7.2f  max %7.2f ms  (%d plans)\n", vs[v].name, threads, t[m / 2], t[(int)(m * .9)], t[(int)(m * .99)], t[m - 1], m);
    fflush(stdout);
  }
  _Exit(0);
}
