/* QOCOGEN's generated solver for bench.c. Built with -DQEPS=x, both tolerances are set to x instead of QOCO's 1e-7. */
#include "adapter.h"
#include "qoco_custom.h"
const char* SOLVER_NAME = "qocogen";
static Workspace work; /* static: all of QOCOGEN's data and iterates */
int solver_setup(void) {
  set_default_settings(&work);
  load_data(&work);
  work.settings.verbose = 0;
#ifdef QEPS
  work.settings.abstol = QEPS;
  work.settings.reltol = QEPS;
#endif
  return 0;
}
void solver_solve(void) { qoco_custom_solve(&work); }
int solver_status(void) { return work.sol.status; }
int solver_solved(void) { return work.sol.status == 1; } /* QOCO_SOLVED */
int solver_iters(void) { return work.sol.iters; }
int solver_n(void) { return work.n; }
const double* solver_x(void) { return work.sol.x; }
