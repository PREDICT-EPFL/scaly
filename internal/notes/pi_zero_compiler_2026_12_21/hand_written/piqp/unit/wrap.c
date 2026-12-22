#include SRC
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
void CAT(P, _evalA)(double** p) { eval_A_xn_and_AT_xt_34_raw(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[20], p[21]); }
void CAT(P, _evalP)(double** p) { eval_P_x_33_raw(p[0], p[1], p[2], p[5], p[20]); }
void CAT(P, _kkt)(double** p) { kkt_solve_32_raw(p[7], p[0], p[9], p[10], p[11], p[0], p[1], p[2], p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[0], p[20], p[21], p[22], p[23], p[24]); }
void CAT(P, _factor)(double** p) { factor_kkt_30_raw(p[12], p[13], p[14], p[0], p[1], p[2], p[3], p[4], p[12], p[13], p[14], p[3], p[4], p[7], p[8], p[8], (uint8_t*)p[23], p[20], p[22], p[21], p[25], p[26], p[24]); }
