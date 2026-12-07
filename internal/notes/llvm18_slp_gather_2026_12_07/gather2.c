typedef double v8d __attribute__((vector_size(64)));
typedef v8d v8d_mem __attribute__((aligned(8), may_alias));
/* out[j] = d[a[j]] * d[b[j]], j < 8 */
void gather2(double* out, const double* d) {
  static const long a[8] = {65, 66, 67, 68, 69, 70, 70, 70};
  static const long b[8] = {65, 66, 67, 68, 69, 70, 71, 72};
  double x[8], y[8];
  for (long k = 0; k < 8; ++k) x[k] = d[a[k]];
  for (long k = 0; k < 8; ++k) y[k] = d[b[k]];
  *(v8d_mem*)out = *(v8d_mem*)x * *(v8d_mem*)y;
}
