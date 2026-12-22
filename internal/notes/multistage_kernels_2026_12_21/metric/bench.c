/*
 * Board harness for one generated piqp_scaly solver (glue.c from generate.py adapts it).
 *
 *   bench [reps=200] [x_out.bin]
 *
 * Every timed solve is a cold solve right after a setup, as in the earlier board studies: one
 * warm-up setup + solve, then `reps` times setup (untimed) and one timed solve. It prints the
 * median and minimum solve time, and with PHASES (solve.c instrumented by instrument.py) one line
 * per generated procedure: the median per solve of its self time (without the procedures it calls)
 * and of its inclusive time, and its calls per solve.
 * With LATSUM (PIQP built with lat_timer.h), one line per timed PIQP function: the median per solve
 * of its time and its calls per solve.
 * The timer is the generic timer (cntvct_el0), read with isb on both sides.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "adapter.h"

static inline uint64_t tick(void) {
  uint64_t v;
  __asm__ volatile("isb; mrs %0, cntvct_el0; isb" : "=r"(v)::"memory");
  return v;
}
static double tick_ns(void) {
  uint64_t f;
  __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
  return 1e9 / (double)f;
}

#ifdef PHASES
#define MAXPH 64
extern const int phase_count;
extern const char* const phase_names[];
extern uint64_t phase_incl[], phase_child[], phase_calls[];
extern double hot_ns[];
static double ph_self[MAXPH][2000], ph_incl[MAXPH][2000];
static uint64_t ph_calls[MAXPH];
#endif

#ifdef LATSUM
#define LAT_KINDS 8
extern uint64_t lat_sum[LAT_KINDS], lat_calls[LAT_KINDS];
static double lat_t[LAT_KINDS][2000];
static uint64_t lat_c[LAT_KINDS];
#endif

static int cmp_d(const void* a, const void* b) {
  double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}
static double median(double* v, int n) {
  qsort(v, n, sizeof(double), cmp_d);
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 200;
  if (reps < 1 || reps > 100000) return 1;
  static double t[100000];
#ifdef PHASES
  if (reps > 2000 || phase_count > MAXPH) return 1;
#endif
#ifdef LATSUM
  if (reps > 2000) return 1;
#endif
  double ns = tick_ns();
  if (solver_setup()) return 1;
  solver_solve(); /* warm-up */
  int iters0 = solver_iters(), bad = 0;
  for (int r = 0; r < reps; ++r) {
    if (solver_setup()) return 1;
#ifdef PHASES
    for (int k = 0; k < phase_count; ++k) phase_incl[k] = phase_child[k] = phase_calls[k] = 0;
#endif
#ifdef LATSUM
    for (int k = 0; k < LAT_KINDS; ++k) lat_sum[k] = lat_calls[k] = 0;
#endif
    uint64_t t0 = tick();
    solver_solve();
    uint64_t t1 = tick();
    t[r] = (double)(t1 - t0) * ns;
#ifdef PHASES
    for (int k = 0; k < phase_count; ++k) {
      ph_self[k][r] = (double)(phase_incl[k] - phase_child[k]) * ns;
      ph_incl[k][r] = (double)phase_incl[k] * ns;
      ph_calls[k] = phase_calls[k];
    }
#endif
#ifdef LATSUM
    for (int k = 0; k < LAT_KINDS; ++k) lat_t[k][r] = (double)lat_sum[k] * ns, lat_c[k] = lat_calls[k];
#endif
    bad += !solver_solved() || solver_iters() != iters0;
  }
  printf("status=%d iters=%d reps=%d bad=%d\n", solver_status(), iters0, reps, bad);
  double tmin = t[0];
  for (int r = 1; r < reps; ++r) tmin = t[r] < tmin ? t[r] : tmin;
  printf("solve_ns_median=%.0f solve_ns_min=%.0f\n", median(t, reps), tmin);
#ifdef PHASES
  for (int k = 0; k < phase_count; ++k)
    printf("phase=%s self_ns=%.0f incl_ns=%.0f calls=%llu\n", phase_names[k], median(ph_self[k], reps), median(ph_incl[k], reps),
           (unsigned long long)ph_calls[k]);
  for (int k = 0; k < phase_count; ++k)
    if (hot_ns[k] > 0) printf("hot=%s ns=%.0f\n", phase_names[k], hot_ns[k] * ns);
#endif
#ifdef LATSUM
  for (int k = 0; k < LAT_KINDS; ++k)
    if (lat_c[k]) printf("lat=%d ns=%.0f calls=%llu\n", k, median(lat_t[k], reps), (unsigned long long)lat_c[k]);
#endif
  if (argc > 2) {
    FILE* f = fopen(argv[2], "wb");
    if (!f) return 1;
    fwrite(solver_x(), sizeof(double), (size_t)solver_n(), f);
    fclose(f);
  }
  return bad != 0;
}
