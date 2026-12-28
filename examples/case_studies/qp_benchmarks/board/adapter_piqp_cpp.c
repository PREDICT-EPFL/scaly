/* PIQP C++ called by the wrapper Scaly generates (data.h: its name, header, parameter and options), for bench.c.
 * The wrapper evaluates the problem data, updates PIQP and calls piqp_solve. The linker sends that
 * call here (--wrap), so the solve is timed without the rest. The regions are PIQP's own timers. */
#include "bench.h"
#include <stdio.h>
#include <stdlib.h>
#include "piqp.h"
#include "data.h"

static double z[N], lam_z[N], lam_eq[P_EQ], lam_ineq[M_INEQ];
static double x[N], x_lam[N], x_eq[P_EQ], x_ineq[M_INEQ];
static const double* param = param_b;
static uint64_t in_solve;
static piqp_result* result;

/* stops the benchmark if the options did not reach PIQP */
void __real_piqp_setup_sparse(piqp_workspace**, const piqp_data_sparse*, const piqp_settings*);
void __wrap_piqp_setup_sparse(piqp_workspace** w, const piqp_data_sparse* data, const piqp_settings* s) {
  if (s->kkt_solver != PIQP_SPARSE_MULTISTAGE || s->eps_abs != EPS || s->eps_rel != EPS || s->eps_duality_gap_abs != EPS || s->eps_duality_gap_rel != EPS) {
    fprintf(stderr, "PIQP did not get the benchmark's settings\n");
    exit(1);
  }
#ifdef TIMED
  if (!s->compute_timings) {
    fprintf(stderr, "PIQP does not time its regions\n");
    exit(1);
  }
#endif
  __real_piqp_setup_sparse(w, data, s);
}

piqp_status __real_piqp_solve(piqp_workspace*);
piqp_status __wrap_piqp_solve(piqp_workspace* w) {
  uint64_t t0 = tick();
  piqp_status status = __real_piqp_solve(w);
  in_solve = tick() - t0;
  result = w->result;
  return status;
}

int solver_p = P_EQ;
void solver_set_b(const double* b) { param = b; }

int solver_run(uint64_t* setup_ticks, uint64_t* solve_ticks) {
  const void* arg[] = {z, lam_z, lam_eq, lam_ineq, param};
  void* res[] = {x, x_lam, x_eq, x_ineq};
  static double w[WORKSPACE_DOUBLES];
  static const scaly_solver_option options[] = {
    OPTIONS
#ifdef TIMED
    {"compute_timings", 0, 1, 0.0, 0},
#endif
    {0}
  };
  const scaly_solver_option* solver_options[] = {options};
  uint64_t t0 = tick();
  int error = WRAPPER_ABI(arg, res, (void*)w, solver_options);
  if (error || !result) return 1;
  *setup_ticks = tick() - t0 - in_solve;
  *solve_ticks = in_solve;
#ifdef TIMED
  uint64_t freq;
  __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
  region_ticks[FACTOR] = (uint64_t)(result->info.kkt_factor_time * (double)freq);
  region_ticks[KKT_SOLVE] = (uint64_t)(result->info.kkt_solve_time * (double)freq);
#endif
  return 0;
}
int solver_solved(void) { return result->info.status == PIQP_SOLVED; }
int solver_iters(void) { return result->info.iter; }
int solver_n(void) { return N; }
const double* solver_x(void) { return x; }
