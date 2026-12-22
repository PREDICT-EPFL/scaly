/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -fno-math-errno -c qp_host.c
 * clang -O3 -fno-math-errno -c qp_host.c
 * Link with: -lm
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));

#include <stdbool.h>
#ifndef SCALY_ALIGNAS
#ifdef __cplusplus
#define SCALY_ALIGNAS(n) alignas(n)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define SCALY_ALIGNAS(n) _Alignas(n)
#elif defined(__GNUC__)
#define SCALY_ALIGNAS(n) __attribute__((aligned(n)))
#else
#define SCALY_ALIGNAS(n)
#endif
#endif
#ifndef SCALY_TYPES_qp_host
#define SCALY_TYPES_qp_host
typedef struct { SCALY_ALIGNAS(16) double data[2]; } qp_host_mu_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } qp_host_cost_t;
typedef struct {
  unsigned char unused;
} qp_host_workspace_t;
#endif
#ifdef SCALY_DEBUG_BUFFERS
#include <stdlib.h>
static inline void SCALY_ABORT_ON_ERROR(int status) { if (status) abort(); }
typedef struct { uintptr_t start; size_t bytes; } SCALY_BUFFER_RANGE;
static inline bool SCALY_RANGES_OVERLAP(SCALY_BUFFER_RANGE a, SCALY_BUFFER_RANGE b) {
  if (!a.bytes || !b.bytes) return false;
  return a.start <= b.start ? b.start - a.start < a.bytes : a.start - b.start < b.bytes;
}
static inline bool SCALY_BUFFERS_DISJOINT(const SCALY_BUFFER_RANGE* ranges, size_t count, size_t first_output) {
  // The workspace is first. Compare each input with it and each output with all earlier ranges.
  for (size_t i = 1; i < count; ++i) {
    size_t checks = i < first_output ? 1 : i;
    for (size_t j = 0; j < checks; ++j) {
      if (SCALY_RANGES_OVERLAP(ranges[i], ranges[j])) return false;
    }
  }
  return true;
}
#endif

#define SCALY_SUCCESS 0
#define SCALY_ERR_NULL_ABI 1
#define SCALY_ERR_NULL_WORK 2
#define SCALY_ERR_NULL_RESULT 3
#define SCALY_ERR_NULL_INPUT 4
#define SCALY_ERR_ALLOC_WORK 5
#define SCALY_ERR_OVERLAP 6

#ifndef SCALY_SOLVER_STATS_DEFINED
#define SCALY_SOLVER_STATS_DEFINED
#define SCALY_SOLVER_STATS_VERSION 3
#define SCALY_SOLVE_OK 0
#define SCALY_SOLVE_ACCEPTABLE 1
#define SCALY_SOLVE_MAX_ITER 2
#define SCALY_SOLVE_PRIMAL_INFEASIBLE 3
#define SCALY_SOLVE_DUAL_INFEASIBLE 4
#define SCALY_SOLVE_NUMERICS 5
#define SCALY_SOLVE_USER_STOP 6
#define SCALY_SOLVE_ERROR 7
typedef struct {
  int32_t version;
  int32_t status;
  int32_t native_status;
  int32_t iter;
  double obj;
  double t_total;
  double t_fe;
  double t_solver;
  double t_qp;
  double t_globalization;
  double t_glue;
  int32_t n_eval_f;
  int32_t n_eval_grad_f;
  int32_t n_eval_g;
  int32_t n_eval_jac_g;
  int32_t n_eval_h;
  int32_t _pad0;
  double primal_viol;
  double step_inf;
  double alpha;
  double merit_penalty;
  int32_t backtracks;
  int32_t qp_iter;
} scaly_solver_stats;
#endif
#ifndef SCALY_SOLVER_OPTION_DEFINED
#define SCALY_SOLVER_OPTION_DEFINED
typedef struct { const char* name; int kind; int64_t integer; double number; const char* text; } scaly_solver_option;
#endif

#ifdef __cplusplus
extern "C" {
#endif

void corpus_qp_solve(const double*, const double*, const double*, const double*, const double*, double*, double*, double*, double*);

void corpus_qp_set_options(const scaly_solver_option* options);
int corpus_qp_stats(scaly_solver_stats* out);
static inline void corpus_qp_support_raw(const double* decision, const double* lam_decision, const double* lam_eq, const double* lam_ineq, const double* mu, double* decision_2, double* lam_decision_2, double* lam_eq_2, double* lam_ineq_2) {
  (void)lam_eq_2;
  (void)lam_ineq_2;
  double s0[1];
  double s1[1];
  corpus_qp_solve(decision, lam_decision, lam_eq, lam_ineq, mu, decision_2, lam_decision_2, s0, s1);
}

static inline void SCALY_KERNEL_qp_host(const double* mu, double* cost) {
  double s0[2];
  double t_3[1];
  double s1[2];
  double s2[2];
  double s3[1];
  double s4[1];
  for (long long i = 0; i < 2; ++i) {
    s0[i] = 0.0;
  }
  corpus_qp_support_raw(s0, s0, t_3, t_3, mu, s1, s2, s3, s4);
  double acc = 0.0;
  for (long long r = 0; r < 2; ++r) {
    double v0 = s1[r];
    acc = (acc + (v0 * v0));
  }
  cost[0] = acc;
}

int qp_host_abi_with_options(const void* const* arg, void* const* res, qp_host_workspace_t* w, const scaly_solver_option* const* solver_options) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!solver_options) return SCALY_ERR_NULL_INPUT;
  if (!solver_options[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifdef SCALY_DEBUG_BUFFERS
  const SCALY_BUFFER_RANGE SCALY_RANGES[] = {
    {(uintptr_t)w, 0},
    {(uintptr_t)arg[0], 16},
    {(uintptr_t)res[0], 8},
  };
  if (!SCALY_BUFFERS_DISJOINT(SCALY_RANGES, 3, 2)) return SCALY_ERR_OVERLAP;
#endif
  corpus_qp_set_options(solver_options[0]);
  SCALY_KERNEL_qp_host((const double*)arg[0], (double*)res[0]);
  return SCALY_SUCCESS;
}

const scaly_solver_option* corpus_qp_default_options(void) {
  static const scaly_solver_option options[] = {
    { "verbose", 0, 0, 0.0, NULL },
    { NULL, 0, 0, 0.0, NULL }
  };
  return options;
}

int qp_host_abi(const void* const* arg, void* const* res, qp_host_workspace_t* w) {
  const scaly_solver_option* options[] = { corpus_qp_default_options() };
  return qp_host_abi_with_options(arg, res, w, options);
}

void qp_host(const qp_host_mu_t* mu, qp_host_cost_t* cost, qp_host_workspace_t* w) {
#ifdef SCALY_DEBUG_BUFFERS
  const void* arg[] = {mu ? mu->data : NULL};
  void* res[] = {cost ? cost->data : NULL};
  SCALY_ABORT_ON_ERROR(qp_host_abi(arg, res, w));
#else
  (void)w;
  corpus_qp_set_options(corpus_qp_default_options());
  SCALY_KERNEL_qp_host((const double*)mu->data, (double*)cost->data);
#endif
}

#ifdef __cplusplus
}
#endif
