#include <stdio.h>

void assemble(const double *input, double *output) {
  double tmp[64];
  int cols[8];
  for (int j = 0; j < 8; ++j) cols[j] = j;
  for (int i = 0; i < 8; ++i) {
    tmp[i * 8 + 0] = cols[0] < i ? 0.0 : input[i * 8 + 0];
    tmp[i * 8 + 1] = cols[1] < i ? 0.0 : input[i * 8 + 1];
    tmp[i * 8 + 2] = cols[2] < i ? 0.0 : input[i * 8 + 2];
    tmp[i * 8 + 3] = cols[3] < i ? 0.0 : input[i * 8 + 3];
    tmp[i * 8 + 4] = cols[4] < i ? 0.0 : input[i * 8 + 4];
    tmp[i * 8 + 5] = cols[5] < i ? 0.0 : input[i * 8 + 5];
    tmp[i * 8 + 6] = cols[6] < i ? 0.0 : input[i * 8 + 6];
    tmp[i * 8 + 7] = cols[7] < i ? 0.0 : input[i * 8 + 7];
  }
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
      output[i * 8 + j] = tmp[j * 8 + i] + (i == j);
}
int main(void) {
  double input[64], output[64];
  for (int i = 0; i < 64; ++i) input[i] = i + 2;
  assemble(input, output);
  printf("%.0f\n", output[36]);
  return 0;
}
