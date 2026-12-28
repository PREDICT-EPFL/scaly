/* What bench.c needs from a solver, and the timers it shares with the adapters. */
#pragma once
#include <stdint.h>

/* The generic timer of the A53, 19.2 MHz on the rpi0 (52 ns). */
static inline uint64_t tick(void) {
  uint64_t v;
  __asm__ volatile("isb; mrs %0, cntvct_el0; isb" : "=r"(v)::"memory");
  return v;
}

/* One run: the data loading or setup before the solve, then the solve itself. Not 0 when a call failed. */
int solver_run(uint64_t* setup_ticks, uint64_t* solve_ticks);
/* Another right-hand side of the equalities for the runs that follow. */
extern int solver_p;
void solver_set_b(const double* b);
int solver_solved(void);
int solver_iters(void);
int solver_n(void);
const double* solver_x(void);

/* The regions of the timed binary. A region entered inside another is counted in the outer one. */
enum { FACTOR = 0, KKT_SOLVE = 1 };
extern uint64_t region_ticks[2];
extern int region_calls[2], region_depth;
static inline uint64_t region_enter(void) { return region_depth++ ? 0 : tick(); }
static inline void region_exit(int k, uint64_t t0) {
  if (--region_depth) return;
  region_ticks[k] += tick() - t0;
  region_calls[k] += 1;
}
