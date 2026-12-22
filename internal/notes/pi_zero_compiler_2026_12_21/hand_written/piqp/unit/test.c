#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define D(f) void base_##f(double**); void new_##f(double**)
D(evalA); D(evalP); D(kkt); D(factor);
static uint64_t s = 88172645463325252ull;
static double u(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (double)(s >> 11) * 0x1p-53 * 2 - 1; }
enum { N = 4096 };
static double* in[20]; static double *oa[8], *ob[8];
static void fill(double* p, int n, int mode) { for (int i = 0; i < n; i++) { double r = u(); p[i] = (mode & 1) && u() > 0.3 ? (u() > 0 ? 0.0 : -0.0) : r; if ((mode & 2) && u() > 0.998) p[i] = u() > 0 ? INFINITY : NAN; if (mode & 4) p[i] *= pow(10, 150 * u()); } }
static long nanbits;
static int cmp(const char* n, const char* o, double* a, double* b, int c, int t) { for (int i = 0; i < c; i++) if (memcmp(a + i, b + i, 8) && !(isnan(a[i]) && isnan(b[i]) && ++nanbits)) { printf("%s trial %d out %s[%d] %a %a (%016llx %016llx)\n", n, t, o, i, a[i], b[i], *(unsigned long long*)(a + i), *(unsigned long long*)(b + i)); return 1; } return 0; }
static void spd(double* p, int n) { for (int i = 0; i < n; i++) p[i * n + i] = 6 + u(); }
int main(void) {
  for (int i = 0; i < 20; i++) in[i] = malloc(N * 8);
  for (int i = 0; i < 8; i++) { oa[i] = calloc(N * 4, 8); ob[i] = calloc(N * 4, 8); }
  int bad[4] = {0};
  for (int t = 0; t < 4000; t++) {
    int mode = t % 8; for (int i = 0; i < 20; i++) fill(in[i], N, mode);
    double *a[28], *b[28]; for (int i = 0; i < 20; i++) a[i] = b[i] = in[i]; for (int i = 0; i < 8; i++) { a[20 + i] = oa[i]; b[20 + i] = ob[i]; }
    base_evalA(a); new_evalA(b); if (bad[0] < 3) bad[0] += cmp("evalA", "Ax", oa[0], ob[0], 132, t) + cmp("evalA", "ATy", oa[1], ob[1], 172, t);
    base_evalP(a); new_evalP(b); if (bad[1] < 3) bad[1] += cmp("evalP", "Px", oa[0], ob[0], 172, t);
    for (int k = 0; k < 9; k++) spd(in[9] + 256 * k, 16); spd(in[10], 28);
    base_kkt(a); new_kkt(b); if (bad[2] < 3) bad[2] += cmp("kkt", "x", oa[0], ob[0], 172, t) + cmp("kkt", "y", oa[1], ob[1], 132, t);
    for (int k = 0; k < 8; k++) spd(in[13] + 256 * k, 16); spd(in[12], 16); spd(in[14], 28); in[7][0] = 1.7; for (int i = 0; i < 1536; i++) in[4][i] *= .3;
    memset(oa[4], 0, 8 * N * 4); memset(ob[4], 0, 8 * N * 4);
    base_factor(a); new_factor(b);
    if (bad[3] < 6) { int e = cmp("factor", "ok", oa[3], ob[3], 1, t) + cmp("factor", "delta", oa[0], ob[0], 1, t) + cmp("factor", "B", oa[6], ob[6], 192 * 9, t);
      for (int k = 0; k < 9 && !e; k++) for (int i = 0; i < 16 && !e; i++) e += cmp("factor", "D", oa[1] + 256 * k + 16 * i, ob[1] + 256 * k + 16 * i, i + 1, t);
      for (int i = 0; i < 28 && !e; i++) e += cmp("factor", "D1", oa[5] + 28 * i, ob[5] + 28 * i, i + 1, t); bad[3] += e; }
  }
  printf("failures evalA %d evalP %d kkt %d factor %d; NaN sign or payload differences %ld\n", bad[0], bad[1], bad[2], bad[3], nanbits); return 0;
}
