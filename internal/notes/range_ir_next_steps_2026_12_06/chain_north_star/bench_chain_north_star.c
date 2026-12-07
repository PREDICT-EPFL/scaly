#define _GNU_SOURCE
#include "chain_m9.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int bench_default(const void *const *args, void *const *results, void *work);
int bench_range(const void *const *args, void *const *results, void *work);

enum { KERNELS = 4, BATCHES = 9, CHUNK = 32 };
static const int64_t minimum_cpu_ns = INT64_C(500000000);

static _Alignas(64) unsigned char range_work[RANGE_WORK_BYTES];
static _Alignas(64) double z[DECISIONS], p[PARAMS], lam_f[1], lam_g[MULTIPLIERS];
static _Alignas(64) double out[NNZ], reference[NNZ];
static const void *args[] = {z, p, lam_f, lam_g};
static void *results[] = {out};

typedef struct {
  const char *name;
  ChainAbi function;
  void *work;
} Kernel;

static int bench_tier1(const void *const *args, void *const *results, void *work) {
  return chain_m9_tier1_abi(args, results, work);
}

static int bench_tier2(const void *const *args, void *const *results, void *work) {
  return chain_m9_tier2_abi(args, results, work);
}

static const Kernel kernels[KERNELS] = {
  {"default", bench_default, NULL},
  {"range", bench_range, range_work},
  {"tier1", bench_tier1, NULL},
  {"tier2", bench_tier2, NULL},
};

static void read_input(const char *directory, const char *name, double *data, size_t count) {
  char path[4096];
  int len = snprintf(path, sizeof(path), "%s/sample_%s.bin", directory, name);
  if (len < 0 || (size_t)len >= sizeof(path)) {
    fprintf(stderr, "Sample path is too long\n");
    exit(EXIT_FAILURE);
  }
  FILE *file = fopen(path, "rb");
  if (!file) {
    perror(path);
    exit(EXIT_FAILURE);
  }
  if (fread(data, sizeof(*data), count, file) != count || fgetc(file) != EOF || ferror(file)) {
    fprintf(stderr, "Unexpected sample size in %s\n", path);
    exit(EXIT_FAILURE);
  }
  fclose(file);
}

static void check_kernels(void) {
  for (int k = 0; k < KERNELS; ++k) {
    const Kernel *kernel = &kernels[k];
    for (int i = 0; i < NNZ; ++i)
      out[i] = NAN;
    int status = kernel->function(args, results, kernel->work);
    if (status) {
      fprintf(stderr, "%s returned %d\n", kernel->name, status);
      exit(EXIT_FAILURE);
    }
    for (int i = 0; i < NNZ; ++i) {
      if (!isfinite(out[i]) || (k && fabs(out[i] - reference[i]) >= 1e-11)) {
        fprintf(stderr, "%s failed nominal check at packed offset %d\n", kernel->name, i);
        exit(EXIT_FAILURE);
      }
    }
    if (k == 0)
      memcpy(reference, out, sizeof(reference));
  }
}

static int64_t now_ns(clockid_t clock_id) {
  struct timespec value;
  if (clock_gettime(clock_id, &value) != 0) {
    perror("clock_gettime");
    exit(EXIT_FAILURE);
  }
  return INT64_C(1000000000) * value.tv_sec + value.tv_nsec;
}

static void time_batch(const Kernel *kernel, int batch, double *cpu, double *wall) {
  ChainAbi call = kernel->function;
  void *work = kernel->work;
  int status = 0;
  uint64_t calls = 0;
  int64_t cpu_start = now_ns(CLOCK_THREAD_CPUTIME_ID);
  int64_t wall_start = now_ns(CLOCK_MONOTONIC_RAW);
  int64_t cpu_total;
  do {
    for (int i = 0; i < CHUNK; ++i)
      status |= call(args, results, work);
    calls += CHUNK;
    cpu_total = now_ns(CLOCK_THREAD_CPUTIME_ID) - cpu_start;
  } while (cpu_total < minimum_cpu_ns);
  int64_t wall_total = now_ns(CLOCK_MONOTONIC_RAW) - wall_start;
  if (status) {
    fprintf(stderr, "%s returned %d\n", kernel->name, status);
    exit(EXIT_FAILURE);
  }
  *cpu = (double)cpu_total / calls;
  *wall = (double)wall_total / calls;
  printf("%s,%d,%" PRIu64 ",%.3f,%.3f\n", kernel->name, batch + 1, calls, *cpu, *wall);
  fflush(stdout);
}

static int compare_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

int main(int argc, char **argv) {
  const int check_only = argc == 3 && strcmp(argv[2], "--check") == 0;
  if (argc != 2 && !check_only) {
    fprintf(stderr, "Usage: %s SAMPLE_DIRECTORY [--check]\n", argv[0]);
    return EXIT_FAILURE;
  }
  read_input(argv[1], "z", z, DECISIONS);
  read_input(argv[1], "p", p, PARAMS);
  read_input(argv[1], "lam_f", lam_f, 1);
  read_input(argv[1], "lam_g", lam_g, MULTIPLIERS);
  check_kernels();
  if (check_only) {
    puts("Nominal input passed for all four statically linked kernels.");
    return 0;
  }

  double cpu[KERNELS][BATCHES], wall[KERNELS][BATCHES];
  puts("kernel,batch,calls,cpu_ns_per_call,wall_ns_per_call");
  for (int batch = 0; batch < BATCHES; ++batch) {
    for (int i = 0; i < KERNELS; ++i) {
      int k = (batch + i) % KERNELS;
      time_batch(&kernels[k], batch, &cpu[k][batch], &wall[k][batch]);
    }
  }
  for (int k = 0; k < KERNELS; ++k) {
    qsort(cpu[k], BATCHES, sizeof(double), compare_double);
    qsort(wall[k], BATCHES, sizeof(double), compare_double);
    printf("%s,median,,%.3f,%.3f\n", kernels[k].name, cpu[k][BATCHES / 2], wall[k][BATCHES / 2]);
  }
  return 0;
}
