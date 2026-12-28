/* One measurement of a solver on the board: bench X [B]. A warm-up run, then the run it prints, whose
 * solution goes to the file X. The file B replaces the right-hand side of the equalities. */
#include "bench.h"
#include <stdio.h>
#include <stdlib.h>

uint64_t region_ticks[2];
int region_calls[2], region_depth;

static void require(int ok, const char* what) {
  if (ok) return;
  fprintf(stderr, "bench: %s\n", what);
  exit(1);
}

int main(int argc, char** argv) {
  uint64_t freq, setup, solve;
  __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
  double ns = 1e9 / (double)freq;
  require(argc > 1, "no file for the solution");
  if (argc > 2) {
    double* b = malloc((size_t)solver_p * sizeof(double));
    FILE* f = fopen(argv[2], "rb");
    require(b && f && fread(b, sizeof(double), (size_t)solver_p, f) == (size_t)solver_p && fgetc(f) == EOF, "could not read b");
    fclose(f);
    solver_set_b(b);
  }
  require(solver_run(&setup, &solve) == 0, "the warm-up run failed");
  int iters = solver_iters(), solved = solver_solved();
  for (int k = 0; k < 2; ++k) region_ticks[k] = 0, region_calls[k] = 0;
  require(solver_run(&setup, &solve) == 0, "the timed run failed");
  size_t n = (size_t)solver_n();
  FILE* f = fopen(argv[1], "wb");
  require(f && fwrite(solver_x(), sizeof(double), n, f) == n && fclose(f) == 0, "could not write the solution");
  printf("solved=%d iterations=%d setup_ns=%.0f solve_ns=%.0f factor_ns=%.0f kkt_solve_ns=%.0f factor_calls=%d kkt_solve_calls=%d\n",
         solved && solver_solved() && solver_iters() == iters, solver_iters(), (double)setup * ns, (double)solve * ns,
         (double)region_ticks[FACTOR] * ns, (double)region_ticks[KKT_SOLVE] * ns, region_calls[FACTOR], region_calls[KKT_SOLVE]);
  return 0;
}
