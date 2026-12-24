// The scalar double-precision reference and helpers shared by the CPU and GPU harnesses.
#pragma once
#include "mppi.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define STEPS 120

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static int cmp(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }

static double clip(double x, double m) { return fmin(fmax(x, -m), m); }
static void pendulum(double* x, double u) {
  x[1] = clip(x[1] + DT * (15 * sin(x[0]) + 3 * u), 8);
  x[0] += DT * x[1];
}
static void reference(const args_t* a, const double* noise, double* u, double* next) {  // mppi_update_numpy
  double* c = malloc(a->n * sizeof *c), best = INFINITY;
  for (int i = 0; i < a->n; ++i) {
    double x[2] = {a->x[0], a->x[1]}, cost = 0, is = 0;
    for (int k = 0; k < H; ++k) {
      double e = noise[i * H + k];
      pendulum(x, clip(a->nominal[k] + e, U_MAX));
      cost += 4 * (1 - cos(x[0])) + 0.05 * x[1] * x[1];
      is += e * a->nominal[k];
    }
    c[i] = cost + a->temperature / (a->sigma * a->sigma) * is;
    best = fmin(best, c[i]);
  }
  part_t p = {best, 0, {0}};
  for (int i = 0; i < a->n; ++i) {
    double w = exp(-(c[i] - best) / a->temperature);
    p.wsum += w;
    for (int k = 0; k < H; ++k) p.acc[k] += w * clip(a->nominal[k] + noise[i * H + k], U_MAX);
  }
  part_finish(&p, u, next);
  free(c);
}

// Rewrites sample-major doubles in the element type and layout a variant reads.
static void convert(const double* src, void* dst, int n, char type, int block) {
#define FILL(T) for (int i = 0; i < n; ++i) for (int k = 0; k < H; ++k) ((T*)dst)[(size_t)(i / block * H + k) * block + i % block] = (T)src[(size_t)i * H + k]
  if (type == 'd') FILL(double); else if (type == 'f') FILL(float); else FILL(float16_t);
}

