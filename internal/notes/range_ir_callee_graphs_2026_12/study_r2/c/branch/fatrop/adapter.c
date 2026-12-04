#include "paper_M6_N25_stages_mapped_hess.h"
int bench_entry(const double **arg, double **res, int *iw, double *w, int mem) {
  static paper_M6_N25_stages_mapped_hess_workspace_t workspace;
  const void *inputs[] = {arg[0], arg[1], arg[2], arg[3]};
  void *outputs[] = {res[0], res[1]};
  (void)iw; (void)w; (void)mem;
  return paper_M6_N25_stages_mapped_hess_abi(inputs, outputs, &workspace);
}
