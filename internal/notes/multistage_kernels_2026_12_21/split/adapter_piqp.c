/* PIQP 0.7.0 (C++, BLASFEO) through its own C interface, kkt_solver = sparse_multistage. Setup runs once;
 * every timed solve is piqp_solve, a cold IPM solve (PIQP's C interface takes no warm start). */
#include <stddef.h>
#include "adapter.h"
#include "piqp.h"
#include "data.h"
const char* SOLVER_NAME = "piqp";
static piqp_workspace* work;
int solver_setup(void) {
  if (!work) {
    piqp_settings s;
    piqp_set_default_settings_sparse(&s);
    copy_settings(&s);
    piqp_setup_sparse(&work, &data, &s);
  }
  return work == NULL;
}
void solver_solve(void) { piqp_solve(work); }
int solver_status(void) { return work->result->info.status; }
int solver_solved(void) { return work->result->info.status == PIQP_SOLVED; }
int solver_iters(void) { return work->result->info.iter; }
int solver_n(void) { return NV; }
const double* solver_x(void) { return work->result->x; }
