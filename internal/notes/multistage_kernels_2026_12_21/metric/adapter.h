/* What bench.c needs from a solver: generate.py writes glue.c, which implements it. */
#pragma once
int solver_setup(void); /* 0 on success */
void solver_solve(void); /* one full cold solve, the timed unit */
int solver_status(void);
int solver_solved(void);
int solver_iters(void);
int solver_n(void);
const double* solver_x(void);
extern const char* SOLVER_NAME;
