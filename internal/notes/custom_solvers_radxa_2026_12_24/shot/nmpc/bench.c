// Replays the recorded planner solves with the Scaly/Fatrop solver.
//   bench solve          every solve alone, one core: times and agreement with CasADi's solutions
//   bench update T       every planning update, its bounce sequences shared by T processes
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#ifdef NIPM  // the solver written in Scaly
#include "shot_ipm.h"
#include "oracles.h"
#include <stdbool.h>
enum { N = 20, NX = 247 };
static inline int off(int k) { return k ? 7 + 12*(k-1) : 0; }
static struct { int iter; double t_fe; int status; } st;
static struct { _Alignas(16) double data[NX]; } zo; static double f_, cinf_;
#define X_ zo.data
#define F_ f_
#define C_ cinf_
#elif defined(IPM)
#include "ipm.h"
#define X_ q_.cur->x
#define F_ q_.cur->f
#define C_ q_.cur->cinf
static ipm q_; static struct { int iter; double t_fe; int status; } st;
static struct { double data[NX]; } zo;
#else
#include "shot_fatrop.h"
#endif
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9*t.tv_nsec; }
static int cmp(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
static double pct(double* v, int n, double q) { qsort(v, n, sizeof *v, cmp); return v[(int)(q*(n-1))]; }
static int n, nt, nw, np, *cold, *iters, *valid, *tick, *first, *cnt, *outer;
static double *w0, *p, *w, *cost;
static void* rd(FILE* f, size_t size, size_t count) { void* x = malloc(size*count); if (fread(x, size, count, f) != count) exit(1); return x; }
#ifdef NIPM
static double solve(int i) {
  static shot_ipm_z_t z; static shot_ipm_par_t par; static shot_ipm_workspace_t ws; static shot_ipm_out1_t f; static shot_ipm_out2_t s; static shot_ipm_out3_t k; static shot_ipm_out4_t c;
  double t = now(); memcpy(z.data, w0+(size_t)i*nw, sizeof z.data); memcpy(par.data, p+(size_t)i*np, sizeof par.data);
  shot_ipm(&z, &par, (shot_ipm_out0_t*)&zo, &f, &s, &k, &c, &ws); t = now()-t;
  f_ = f.data[0]; cinf_ = c.data[0]; st.status = s.data[0]; st.iter = (int)k.data[0]; return t; }
#elif defined(IPM)
static double solve(int i) { double t = now(); _Alignas(16) static double pp[26]; memcpy(pp, p+(size_t)i*np, 200); st.status = ipm_solve(&q_, w0+(size_t)i*nw, pp, 1e-4, 40); memcpy(zo.data, q_.cur->x, sizeof zo.data); t = now()-t; st.iter = q_.iter; return t; }
#else
static shot_fatrop_z_in_t z; static shot_fatrop_par_t par; static shot_fatrop_z_out_t zo;
static scaly_solver_stats st;
static double solve(int i) {
  static shot_fatrop_lam_z_in_t lz; static shot_fatrop_lam_eq_in_t le; static shot_fatrop_lam_ineq_in_t li;
  static shot_fatrop_lam_z_out_t lzo; static shot_fatrop_lam_eq_out_t leo; static shot_fatrop_lam_ineq_out_t lio; static shot_fatrop_workspace_t ws;
  double t = now();
  memcpy(z.data, w0+(size_t)i*nw, sizeof z.data); memcpy(par.data, p+(size_t)i*np, sizeof par.data);
  static const scaly_solver_option opt[] = {{"print_level", 0, 0, 0, 0}, {"tol", 1, 0, 1e-4, 0}, {"max_iter", 0, 40, 0, 0}, {0}};
  static const scaly_solver_option* const opts[] = {opt};
  if (shot_fatrop_call_with_options(&z, &lz, &le, &li, &par, &zo, &lzo, &leo, &lio, &ws, opts)) exit(2);
  t = now()-t;
  shot_fatrop_stats(&st);
  return t;
}
#endif
typedef struct { pthread_barrier_t start, end; atomic_int next; int from[32], to[32], tasks, stop; } shared_t;
static void work(shared_t* s) { for (int j; (j = atomic_fetch_add(&s->next, 1)) < s->tasks;) for (int i = s->from[j]; i < s->to[j]; ++i) solve(i); }
#if defined(IPM) || defined(NIPM)
// The planner's validity test and choice: the cheapest valid sequence of an update (slack limit 1e-3; the wall clearance does not count)
static bool ok_plan(void) { if (st.status > 1 || !isfinite(F_) || C_ > 1e-3) return false;
  for (int k = 1; k <= N; ++k) if (X_[off(k)+9] > 1e-3 || X_[off(k)+10] > 1e-3) return false; return true; }
static void choices(void) {
  int same = 0, none = 0, nsame = 0, ups = 0, extra = 0, lost = 0;
  for (int t = 0; t < nt; ++t) { if (!cnt[t]) continue; ++ups; int best = -1, ref = -1; double bc = 1e9, rc = 1e9;
    for (int i = first[t]; i < first[t]+cnt[t]; ++i) { solve(i); if (ok_plan() && F_ < bc) bc = F_, best = i; if (valid[i] && cost[i] < rc) rc = cost[i], ref = i; }
    if (ref < 0) { ++none; nsame += best < 0; extra += best >= 0; } else { same += best == ref || (best >= 0 && fabs(bc-rc) < 1e-6*(1+fabs(rc))); lost += best < 0; } }
  printf("updates with a plan: %d, same choice %d, no plan found %d | updates without: %d, also none %d, plan found %d\n", ups-none, same, lost, none, nsame, extra);
}
#endif
// Both planner loops in real time: loops OUTER_WORKERS SHARED OUTER_DEADLINE_MS WHICH(3 both, 1 outer, 2 inner)
// Outer updates run on cores 1 (and 2), inner updates on core 3 (core 1 when SHARED, with a higher priority), a 1 kHz tick on core 0.
static void pin(int core, int prio) { cpu_set_t c; CPU_ZERO(&c); CPU_SET(core, &c); sched_setaffinity(0, sizeof c, &c);
  struct sched_param q = {.sched_priority = prio}; if (sched_setscheduler(0, SCHED_FIFO, &q)) perror("fifo"); }
static void until(double t) { struct timespec s = {(time_t)t, (long)((t-(time_t)t)*1e9)}; clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &s, 0); }
static void split(shared_t* s, int t) { s->tasks = 0; for (int i = first[t]; i < first[t]+cnt[t]; ++i) {
  if (i > first[t] && cold[i] && !cold[i-1] && !valid[i-1]) s->to[s->tasks-1] = i+1; else { s->from[s->tasks] = i; s->to[s->tasks++] = i+1; } } }
static void side(int kind, int T, int core, int prio, double t0, const int* ms, double dead) {
  shared_t* s = mmap(0, sizeof *s, PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANONYMOUS, -1, 0);
  pthread_barrierattr_t at; pthread_barrierattr_init(&at); pthread_barrierattr_setpshared(&at, PTHREAD_PROCESS_SHARED);
  pthread_barrier_init(&s->start, &at, T); pthread_barrier_init(&s->end, &at, T);
  int me = 0; for (int k = 1; k < T; ++k) if (!fork()) { me = k; break; }
  pin(core+me, prio); for (int i = 0; i < 3; ++i) solve(i);
  if (me) for (;;) { pthread_barrier_wait(&s->start); if (s->stop) _exit(0); work(s); pthread_barrier_wait(&s->end); }
  double *lat = malloc(8*nt), *run = malloc(8*nt), busy = 0; int m = 0, miss = 0, late = 0;
  for (int t = 0; t < nt; ++t) if (outer[t] == kind) { double rel = t0+1e-3*ms[t]; if (now() > rel+1e-3) ++late; until(rel);
    split(s, t); atomic_store(&s->next, 0); double b = now();
    if (T > 1) pthread_barrier_wait(&s->start); work(s); if (T > 1) pthread_barrier_wait(&s->end);
    double e = now(); run[m] = 1e3*(e-b); lat[m] = 1e3*(e-rel); busy += e-b; miss += lat[m++] > dead; }
  s->stop = 1; if (T > 1) pthread_barrier_wait(&s->start);
  double r = pct(run,m,.5), a = pct(lat,m,.5), b9 = pct(lat,m,.9), c = pct(lat,m,.99);
  printf("  %s n=%d run median %.1f | done after: median %.1f p90 %.1f p99 %.1f max %.1f ms, over %.0f ms: %d, released while busy %d, busy %.0f%%\n", kind ? "outer" : "inner", m, r, a, b9, c, lat[m-1], dead, miss, late, 100*busy/(1e-3*ms[nt-1])); fflush(stdout); _exit(0);
}
static int loops(int T, int shared, double dead, int which, const int* ms) {
  double t0 = now()+0.3, end = t0+1e-3*ms[nt-1]+0.3; fflush(stdout);
  if (which & 1 && !fork()) side(1, T, 1, 20, t0, ms, dead);
  if (which & 2 && !fork()) side(0, 1, shared ? 1 : 3, 30, t0, ms, 10);
  pin(0, 40); double worst = 0, sum = 0; int k = 0; for (double t = t0; t < end; t += 1e-3, ++k) { until(t); double d = now()-t; worst = fmax(worst, d); sum += d; }
  while (wait(0) > 0); printf("  1 kHz tick on core 0: wakes %.0f us late on average, %.0f us at worst\n", 1e6*sum/k, 1e6*worst); return 0;
}
int main(int argc, char** argv) {
  FILE* f = fopen(getenv("CALLS") ? getenv("CALLS") : "calls.bin", "rb"); int* h = rd(f, 4, 4); n = h[0]; nt = h[1]; nw = h[2]; np = h[3];
  cold = rd(f,4,n); iters = rd(f,4,n); valid = rd(f,4,n); tick = rd(f,4,n); first = rd(f,4,nt); cnt = rd(f,4,nt); outer = rd(f,4,nt);
  w0 = rd(f,8,(size_t)n*nw); p = rd(f,8,(size_t)n*np); w = rd(f,8,(size_t)n*nw); cost = rd(f,8,n);
  double* v = malloc(8*(n+nt));
  for (int i = 0; i < 3; ++i) solve(i);
  if (!strcmp(argv[1], "loops")) return loops(atoi(argv[2]), atoi(argv[3]), atof(argv[4]), atoi(argv[5]), rd(f,4,nt));
  if (!strcmp(argv[1], "solve")) {
    int resto = 0; double *ms = malloc(8*n), *fe = malloc(8*n), *it = malloc(8*n), worst = 0; int same = 0, nv = 0, si = 0;
    for (int i = 0; i < n; ++i) {
      ms[i] = 1e3*solve(i); fe[i] = 1e3*st.t_fe; it[i] = st.iter; si += st.iter == iters[i]; resto += st.status == 9;
      if (valid[i]) { double e = 0; for (int k = 0; k < nw; ++k) e = fmax(e, fabs(zo.data[k]-w[(size_t)i*nw+k])); ++nv; same += e < 1e-6; worst = fmax(worst, e); }
    }
    if (getenv("DUMP")) { FILE* o = fopen(getenv("DUMP"), "w"); for (int i = 0; i < n; ++i) { double e = 0; solve(i); for (int k = 0; k < nw; ++k) e = fmax(e, fabs(zo.data[k]-w[(size_t)i*nw+k])); fprintf(o, "%d %d %d %d %d %g\n", i, cold[i], valid[i], iters[i], st.iter, e); } fclose(o); }
    printf("restoration wanted %d, ", resto); printf("same iterations %d/%d, same solution %d/%d, worst difference %.1e\n", si, n, same, nv, worst);
    for (int c = 0; c < 2; ++c) {
      int m = 0; double s = 0, sf = 0, si = 0; for (int i = 0; i < n; ++i) if (cold[i] == c) { v[m++] = ms[i]; s += ms[i]; sf += fe[i]; si += it[i]; }
      double a = pct(v,m,.5), b = pct(v,m,.9), d = pct(v,m,.99);
      printf("%s n=%d  ms: median %.2f p90 %.2f p99 %.2f max %.2f | %.3f ms/iteration, model and derivatives %.0f%%\n", c ? "cold" : "warm", m, a, b, d, v[m-1], s/si, 100*sf/s);
    }
    return 0;
  }
#if defined(IPM) || defined(NIPM)
  if (!strcmp(argv[1], "choice")) { choices(); return 0; }
#endif
  int T = atoi(argv[2]);
  shared_t* s = mmap(0, sizeof *s, PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANONYMOUS, -1, 0);
  pthread_barrierattr_t at; pthread_barrierattr_init(&at); pthread_barrierattr_setpshared(&at, PTHREAD_PROCESS_SHARED);
  pthread_barrier_init(&s->start, &at, T); pthread_barrier_init(&s->end, &at, T);
  for (int k = 1; k < T; ++k) if (!fork()) for (;;) { pthread_barrier_wait(&s->start); if (s->stop) _exit(0); work(s); pthread_barrier_wait(&s->end); }
  double* tt = malloc(8*nt); int* nk = malloc(4*nt);
  for (int t = 0; t < nt; ++t) {
    s->tasks = 0;
    for (int i = first[t]; i < first[t]+cnt[t]; ++i) {
      if (i > first[t] && cold[i] && !cold[i-1] && !valid[i-1]) s->to[s->tasks-1] = i+1;  // the same sequence's cold start after a failed warm one
      else { s->from[s->tasks] = i; s->to[s->tasks++] = i+1; }
    }
    nk[t] = s->tasks; atomic_store(&s->next, 0);
    double b = now(); if (T > 1) pthread_barrier_wait(&s->start); work(s); if (T > 1) pthread_barrier_wait(&s->end); tt[t] = 1e3*(now()-b);
  }
  s->stop = 1; if (T > 1) pthread_barrier_wait(&s->start); while (wait(0) > 0);
  const char* name[] = {"one sequence", "2-5 sequences", "6-10 sequences"}; int lo[] = {1,2,6}, hi[] = {1,5,10};
  for (int g = 0; g < 3; ++g) {
    int m = 0, late = 0; for (int t = 0; t < nt; ++t) if (nk[t] >= lo[g] && nk[t] <= hi[g]) { v[m++] = tt[t]; late += tt[t] > 50; }
    if (m) { double a = pct(v,m,.5), b = pct(v,m,.9), d = pct(v,m,.99); printf("T=%d %-15s n=%d ms: median %.1f p90 %.1f p99 %.1f max %.1f  over 50 ms: %d\n", T, name[g], m, a, b, d, v[m-1], late); }
  }
}
