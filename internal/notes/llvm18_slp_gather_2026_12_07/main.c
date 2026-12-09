#include <stdio.h>
void gather2(double* out, const double* d);
int main(void) {
  static const long a[8] = {65, 66, 67, 68, 69, 70, 70, 70};
  static const long b[8] = {65, 66, 67, 68, 69, 70, 71, 72};
  double d[139], out[8]; int bad = 0;
  for (int i = 0; i < 139; ++i) d[i] = i;
  gather2(out, d);
  for (int j = 0; j < 8; ++j) if (out[j] != (double)a[j] * b[j]) { printf("out[%d] = %g, want %g\n", j, out[j], (double)a[j] * b[j]); bad = 1; }
  puts(bad ? "WRONG" : "ok"); return bad;
}
