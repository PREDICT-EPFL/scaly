// The Scaly-generated problem functions behind plain-array names.
#include "oracles/shot_base.h"
#include "oracles/shot_grad.h"
#include "oracles/shot_jac.h"
#include "oracles/shot_hess_lower.h"
#include "oracles/shot_bounds.h"
#include "oracles/tables.h"
#define P_(t, x) ((t*)(x))
static inline void oracle_base(const double* z, const double* p, double* f, double* g) { shot_base(P_(const shot_base_z_t, z), P_(const shot_base_par_t, p), P_(shot_base_f_t, f), P_(shot_base_g_t, g), 0); }
static inline void oracle_grad(const double* z, const double* p, double* g) { shot_grad(P_(const shot_grad_z_t, z), P_(const shot_grad_par_t, p), P_(shot_grad_grad_f_z_t, g), 0); }
static inline void oracle_jac(const double* z, const double* p, double* j) { shot_jac(P_(const shot_jac_z_t, z), P_(const shot_jac_par_t, p), P_(shot_jac_spjac_g_z_t, j), 0); }
static inline void oracle_hess(const double* z, const double* p, const double* s, const double* l, double* h) { shot_hess_lower(P_(const shot_hess_lower_z_t, z), P_(const shot_hess_lower_par_t, p), P_(const shot_hess_lower_lam_f_t, s), P_(const shot_hess_lower_lam_g_t, l), P_(shot_hess_lower_sphess_gamma_z_z_t, h), 0); }
static inline void oracle_bounds(const double* p, double* a, double* b, double* c, double* d) { shot_bounds(P_(const shot_bounds_par_t, p), P_(shot_bounds_x_lb_t, a), P_(shot_bounds_x_ub_t, b), P_(shot_bounds_l_ineq_t, c), P_(shot_bounds_u_ineq_t, d), 0); }
