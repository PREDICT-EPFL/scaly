#include <math.h>
#include <stdint.h>

/* The pivot status chain at the end of sparse_cholesky in banded_natural.c, without the factorization. */
void status_chain(const double* d, const double* p, int32_t* status) {
  int32_t v0 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[0])) < p[0]) || 0) ? 0 : 1));
  int32_t v1 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[1])) < p[1]) || (v0 != 0)) ? v0 : 2));
  int32_t v2 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[2])) < p[2]) || (v1 != 0)) ? v1 : 3));
  int32_t v3 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[3])) < p[3]) || (v2 != 0)) ? v2 : 4));
  int32_t v4 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[4])) < p[4]) || (v3 != 0)) ? v3 : 5));
  int32_t v5 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[5])) < p[5]) || (v4 != 0)) ? v4 : 6));
  int32_t v6 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[6])) < p[6]) || (v5 != 0)) ? v5 : 7));
  int32_t v7 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[7])) < p[7]) || (v6 != 0)) ? v6 : 8));
  int32_t v8 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[8])) < p[8]) || (v7 != 0)) ? v7 : 9));
  int32_t v9 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[9])) < p[9]) || (v8 != 0)) ? v8 : 10));
  int32_t v10 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[10])) < p[10]) || (v9 != 0)) ? v9 : 11));
  int32_t v11 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[11])) < p[11]) || (v10 != 0)) ? v10 : 12));
  int32_t v12 = ((int32_t)((((2.2204460492503131e-16 * fabs(d[12])) < p[12]) || (v11 != 0)) ? v11 : 13));
  status[0] = ((int32_t)((((2.2204460492503131e-16 * fabs(d[13])) < p[13]) || (v12 != 0)) ? v12 : 14));
}
