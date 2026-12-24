// The closed-loop measurement shared by the Vulkan and OpenCL harnesses.
#pragma once
#include "../cpu/common.h"
typedef struct { float state[4], cfg[4]; uint32_t seed[4]; float nominal[H]; } params_t;  // the shader's uniforms
// Runs one update and writes the 32 averaged controls. *upload is the time spent copying noise, in seconds.
typedef void (*gpu_update)(const params_t*, uint32_t best_reset, const void* noise, float* average, double* upload);
static void run_loop(const char* name, int n, int P, int half, int draw, int shear, double budget, gpu_update update) {
  const int episodes = getenv("QUALITY") ? atoi(getenv("QUALITY")) : 0;
  double* noise = aligned_alloc(64, (size_t)n * H * 8);
  void* native = aligned_alloc(64, (size_t)n * H * 8);
  static double t[100000], tu[100000];
  int m = 0, held = 0;
  double err = 0, worst = 0, sum = 0, sum2 = 0, start = now();
  for (int seed = 0; episodes ? seed < episodes : seed < 1000 && now() - start < budget; ++seed) {
    double x[2] = {M_PI, 0}, total = 0, last = 0;
    args_t a = {.n = n};
    rng_t rng;
    rng_seed(&rng, 77 + seed);
    for (int step = 0; step < STEPS; ++step) {
      int near = cos(x[0]) > 0.98 && fabs(x[1]) < 0.7;
      a.sigma = near ? 0.2 : 2.0, a.temperature = near ? 0.0025 : 0.25;
      a.x[0] = x[0], a.x[1] = x[1];
      if (!draw) {
        for (long i = 0; i < (long)n * H; i += 8) {
          float32x4_t p, q; float e[8];
          normal8(&rng, (float)a.sigma, &p, &q);
          vst1q_f32(e, p); vst1q_f32(e + 4, q);
          for (int l = 0; l < 8; ++l) noise[i + l] = e[l];
        }
        convert(noise, native, n, half ? 'h' : 'f', 64 * P);
      }
      double t0 = now(), upload = 0, h0 = sin(0.5 * x[0]);
      params_t p = {{shear ? sin(x[0]) : x[0], 2 * h0 * h0, DT * x[1]}, {a.temperature, a.sigma, a.temperature / (a.sigma * a.sigma)}, {(uint32_t)seed * 7919u + 1, (uint32_t)step * 104729u + 1}, {0}};
      for (int k = 0; k < H; ++k) p.nominal[k] = a.nominal[k];
      uint32_t reset; float high = 1e30f, r[H];
      memcpy(&reset, &high, 4), reset |= 0x80000000u;
      update(&p, reset, native, r, &upload);
      double u = r[0], next[H] = {0};
      for (int k = 0; k + 1 < H; ++k) next[k] = r[k + 1];
      double t2 = now();
      if ((seed || step) && m < 100000) t[m] = (t2 - t0) * 1e6, tu[m++] = upload * 1e6;
      if (!draw && seed == 0 && step % 4 == 0 && n <= 4096) {
        double ur, nr[H];
        reference(&a, noise, &ur, nr);
        err = fmax(err, fabs(u - ur));
        for (int k = 0; k < H; ++k) err = fmax(err, fabs(next[k] - nr[k]));
      }
      pendulum(x, u);
      memcpy(a.nominal, next, sizeof next);
      total += 4 * (1 - cos(x[0])) + 0.05 * x[1] * x[1];
      if (step >= STEPS - 20) last = fmax(last, fabs(atan2(sin(x[0]), cos(x[0]))));
      if (!episodes && now() - start > 4 * budget) break;
    }
    worst = fmax(worst, last), held += last < 0.1, sum += total, sum2 += total * total;
  }
  if (episodes) {
    double mean = sum / episodes;
    printf("%-26s %7d  mean closed-loop cost %8.3f +- %.3f, held %d/%d, worst final angle %.3f\n", name, n, mean, sqrt((sum2 / episodes - mean * mean) / episodes), held, episodes, worst);
    return;
  }
  qsort(t, m, sizeof *t, cmp), qsort(tu, m, sizeof *tu, cmp);
  printf("%-26s %7d median %9.1f  min %9.1f  p99 %9.1f us | upload %8.1f us | ns/roll %7.2f  err %.1e  updates %d\n", name, n, t[m / 2], t[0], t[(int)(m * 0.99)], tu[m / 2], t[m / 2] * 1e3 / n, err, m);
}
