/* Keep the workspace parameter's generated type at the call site, and
 * present the same function-pointer type to the four-way timing loop. */
#define chain_M9_N40_hess_lower_abi SWEEP_ABI
#include "chain_M9_N40_hess_lower.h"

int SWEEP_ADAPTER(const void *const *args, void *const *results, void *work) {
  return SWEEP_ABI(args, results, work);
}
