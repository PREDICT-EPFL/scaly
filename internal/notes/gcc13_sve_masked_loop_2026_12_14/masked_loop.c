/* GCC 12 and 13 with SVE leave out[11] unwritten on 128-bit vectors. Prints "ok" or "WRONG". */
#include <stdint.h>
#include <stdio.h>

static const uint8_t k_15[12] = {1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1};

/* The loop of factor_kkt_0_support_raw that GCC miscompiles, with its local arrays. */
__attribute__((noipa)) void scale_block(const double* in_GT_D2, const double* in_s1, double* out) {
  double s1[100];
  double s2[144];
  for (int i = 0; i < 100; ++i) s1[i] = in_s1[i];
  for (long long i_12 = 0; i_12 < 6; ++i_12) {
    int64_t v_12 = ((int64_t)(((uint64_t)(i_12)) * ((uint64_t)(2))));
    for (long long i_13 = 0; i_13 < 2; ++i_13) {
      int64_t v255 = ((int64_t)(((uint64_t)(v_12)) + ((uint64_t)(i_13))));
      uint8_t v256 = k_15[v255];
      s2[v255] = (v256 ? ((v256 ? in_GT_D2[v255] : 0.0) * s1[(i_13 + 6)]) : 0.0);
    }
  }
  for (int i = 0; i < 12; ++i) out[i] = s2[i];
}

int main(void) {
  double g[12], s[100], out[12];
  for (int i = 0; i < 12; ++i) g[i] = i + 1;
  for (int i = 0; i < 100; ++i) s[i] = 100 + i;
  scale_block(g, s, out);
  int bad = 0;
  for (int i = 0; i < 12; ++i) {
    double want = k_15[i] ? g[i] * s[i % 2 + 6] : 0.0;
    printf("%g%s ", out[i], out[i] == want ? "" : "!");
    bad += out[i] != want;
  }
  printf("\n%s\n", bad ? "WRONG" : "ok");
  return bad != 0;
}
