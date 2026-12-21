#include <stdint.h>

int synthetic_abi(const void *const *arg, void *const *res, void *workspace) {
  (void)workspace;
  unsigned count = *(const unsigned *)arg[0];
  unsigned state = 0;
#pragma clang loop unroll(disable)
  for (unsigned i = 0; i < 3 * count; ++i)
    __asm__ volatile("add %w0, %w0, #1" : "+r"(state));
#pragma clang loop unroll(disable)
  for (unsigned i = 0; i < count; ++i)
    __asm__ volatile("add %w0, %w0, #2" : "+r"(state));
  *(unsigned *)res[0] = state;
  return 0;
}
