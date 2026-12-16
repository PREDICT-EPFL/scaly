/* GCC 12 and 13 give every vector of a split masked load the first vector's mask. Prints "ok" or "WRONG" per case. */
#include <stdint.h>
#include <stdio.h>

/* The loop of the generated factor_kkt_0_support_raw that broke on 128-bit SVE, with its local arrays. */
#define BLOCK(name, ROWS, COLS, ...)                                                                   \
  static const uint8_t name##_k[ROWS * COLS] = {__VA_ARGS__};                                          \
  __attribute__((noipa)) static void name(const double* in_GT, const double* in_s1, double* out) {   \
    double s1[100];                                                                                    \
    double s2[ROWS * COLS];                                                                            \
    for (int i = 0; i < 100; ++i) s1[i] = in_s1[i];                                                    \
    for (long long i = 0; i < ROWS; ++i) {                                                             \
      int64_t v = ((int64_t)(((uint64_t)(i)) * ((uint64_t)(COLS))));                                   \
      for (long long j = 0; j < COLS; ++j) {                                                           \
        int64_t idx = ((int64_t)(((uint64_t)(v)) + ((uint64_t)(j))));                                  \
        uint8_t m = name##_k[idx];                                                                     \
        s2[idx] = (m ? ((m ? in_GT[idx] : 0.0) * s1[(j + 6)]) : 0.0);                                  \
      }                                                                                                \
    }                                                                                                  \
    for (int i = 0; i < ROWS * COLS; ++i) out[i] = s2[i];                                              \
  }                                                                                                    \
  static int check_##name(void) {                                                                      \
    double g[ROWS * COLS], s[100], out[ROWS * COLS];                                                   \
    for (int i = 0; i < ROWS * COLS; ++i) g[i] = i + 1;                                                \
    for (int i = 0; i < 100; ++i) s[i] = 100 + i;                                                      \
    name(g, s, out);                                                                                   \
    int bad = 0;                                                                                       \
    for (int i = 0; i < ROWS * COLS; ++i) bad += out[i] != (name##_k[i] ? g[i] * s[i % COLS + 6] : 0.0); \
    printf("%-12s %s\n", #name, bad ? "WRONG" : "ok");                                                 \
    return bad != 0;                                                                                   \
  }

/* k_15 of the generated mpc_no_arrow factorization: wrong at -O2 on 128-bit SVE. */
BLOCK(generated, 6, 2, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1)
/* Wrong on SVE at 128, 256 and 512 bits. */
BLOCK(sve_any, 6, 2, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1)
/* Wrong with AVX-512 at -O3. */
BLOCK(checker16x8, 16, 8,
      0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0,
      0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0,
      0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0,
      0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0)

int main(void) { return check_generated() | check_sve_any() | check_checker16x8(); }
