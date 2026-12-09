#include <valgrind/callgrind.h>

int profile_piqp(int (*solve)(void *), void *workspace) {
  CALLGRIND_TOGGLE_COLLECT;
  int status = solve(workspace);
  CALLGRIND_TOGGLE_COLLECT;
  return status;
}
