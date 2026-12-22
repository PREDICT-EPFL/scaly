
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
struct Leaf { void *data; void *snapshot; size_t bytes; };
#include "cell.h"
extern long long g_step_calls, g_orig_divs, g_old_divs, g_fix_divs, g_updates, g_any_groups;
static void load_all(const char* dir) {
  for (size_t i = 0; i < N_INPUTS; ++i) {
    char buf[512];
    snprintf(buf, sizeof(buf), "%s/%s", dir, sample_paths[0][i]);
    FILE* f = fopen(buf, "rb");
    if (!f) { perror(buf); exit(1); }
    if (fread(inputs[i].data, 1, inputs[i].bytes, f) != inputs[i].bytes) exit(2);
    fclose(f);
  }
}
int main(int argc, char** argv) {
  load_all(argv[1]);
  int rc = SOLVE(arg, res, &workspace);
  printf("rc=%d calls=%lld orig_divs=%lld (%.1f/call) old_ns_divs=%lld (%.1f/call, %.1f groups/call) fix_inner_divs=%lld (%.1f/call) updates=%lld (%.1f/call)\n",
         rc, g_step_calls, g_orig_divs, (double)g_orig_divs/g_step_calls,
         g_old_divs, (double)g_old_divs/g_step_calls, (double)g_any_groups/g_step_calls,
         g_fix_divs, (double)g_fix_divs/g_step_calls,
         g_updates, (double)g_updates/g_step_calls);
  return 0;
}
