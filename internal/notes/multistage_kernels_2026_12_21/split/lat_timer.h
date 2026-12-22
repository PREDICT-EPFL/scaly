/* Per-kind accumulated time inside PIQP, read by bench.c (-DLATSUM) after each solve.
 * Kinds, as patch_piqp.py places them:
 *   0 piqp::Solver::solve_impl            the whole IPM solve
 *   1 MultistageKKT::update_scalings_and_factor   assembly of the KKT blocks + factorization
 *   2 MultistageKKT::factor_kkt           the block Cholesky alone
 *   3 MultistageKKT::solve                one KKT solve: right-hand side, substitutions, recovery
 *   4 MultistageKKT::solve_llt_in_place   forward + backward substitution alone
 *   5 KKTSystem::solve                    the outer KKT solve, with iterative refinement
 * The timer is the generic timer (cntvct_el0), as bench.c's. */
#ifndef LAT_TIMER_H
#define LAT_TIMER_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LAT_KINDS 8
extern uint64_t lat_sum[LAT_KINDS], lat_calls[LAT_KINDS];
static inline uint64_t lat_now(void) {
  uint64_t v;
  __asm__ volatile("isb; mrs %0, cntvct_el0; isb" : "=r"(v)::"memory");
  return v;
}
static inline void lat_record(int kind, uint64_t t0) { lat_sum[kind] += lat_now() - t0; lat_calls[kind]++; }
static inline void lat_dump(const char* path) { (void)path; }
#ifdef LAT_TIMER_IMPL
uint64_t lat_sum[LAT_KINDS], lat_calls[LAT_KINDS];
#endif
#ifdef __cplusplus
}
struct LatScope { int kind; uint64_t t0; explicit LatScope(int k) : kind(k), t0(lat_now()) {} ~LatScope() { lat_record(kind, t0); } };
#endif
#endif
