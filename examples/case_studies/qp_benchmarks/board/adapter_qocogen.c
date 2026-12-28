/* A QOCOGEN solver for bench.c, with abstol = reltol = EPS. In the timed binary the linker sends the
 * calls of ldl, compute_WtW and kkt_solve here (--wrap). Their callers are in other files, so the
 * generated objects are the same in both binaries. */
#include "bench.h"
#include "qoco_custom.h"

static Workspace work;
static double* other_b;
int solver_p = sizeof(work.b) / sizeof(work.b[0]);
void solver_set_b(const double* b) { other_b = (double*)b; }

int solver_run(uint64_t* setup_ticks, uint64_t* solve_ticks) {
  uint64_t t0 = tick();
  set_default_settings(&work);
  load_data(&work);
  if (other_b) update_b(&work, other_b);
  work.settings.verbose = 0;
  work.settings.abstol = EPS;
  work.settings.reltol = EPS;
  uint64_t t1 = tick();
  qoco_custom_solve(&work);
  *solve_ticks = tick() - t1;
  *setup_ticks = t1 - t0;
  return 0;
}
int solver_solved(void) { return work.sol.status == 1; } /* QOCO_CUSTOM_SOLVED, not SOLVED_INACCURATE */
int solver_iters(void) { return work.sol.iters; }
int solver_n(void) { return work.n; }
const double* solver_x(void) { return work.sol.x; }

#ifdef TIMED
void __real_ldl(Workspace*);
void __real_compute_WtW(Workspace*);
void __real_kkt_solve(Workspace*);
void __wrap_ldl(Workspace* w) { uint64_t t0 = region_enter(); __real_ldl(w); region_exit(FACTOR, t0); }
void __wrap_compute_WtW(Workspace* w) { uint64_t t0 = region_enter(); __real_compute_WtW(w); region_exit(FACTOR, t0); --region_calls[FACTOR]; } /* only ldl counts as a factorization */
void __wrap_kkt_solve(Workspace* w) { uint64_t t0 = region_enter(); __real_kkt_solve(w); region_exit(KKT_SOLVE, t0); }
#endif
