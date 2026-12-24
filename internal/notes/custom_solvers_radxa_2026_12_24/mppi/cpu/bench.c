// Closed-loop pendulum swing-up with every MPPI variant: time per update, error against a scalar reference, and
// whether the pendulum is held. Usage: bench N [threads] [filter] [seconds per variant] [noskip]
// QUALITY=200 runs that many episodes per variant and reports the mean closed-loop cost and its standard error.
#define _GNU_SOURCE
#include "common.h"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>

typedef int (*abi_fn)(const void* const*, void* const*, void*);
typedef struct { const char* name; abi_fn fn; char type; } scaly_t;
#ifdef SCALY_LIST  // generated for each N by build.sh
#define X(name, type) extern int name##_abi(const void* const*, void* const*, void*);
#include SCALY_LIST
#undef X
static const scaly_t scaly[] = {
#define X(name, type) {#name, name##_abi, type},
#include SCALY_LIST
};
static const int n_scaly = sizeof scaly / sizeof *scaly;
#else
static const scaly_t scaly[1];
static const int n_scaly = 0;
#endif

// ---- worker pool: threads spin between updates, as a control loop with a reserved core would ----
static struct { atomic_int go, done; const variant_t* v; const args_t* a; const void* noise; int threads; part_t part[4]; } pool;
static void run_part(int t) {
  int blocks = pool.a->n / pool.v->block;
  pool.v->fn(pool.a, pool.noise, (int)((long)blocks * t / pool.threads), (int)((long)blocks * (t + 1) / pool.threads), &pool.part[t]);
}
static void pin(int cpu) {
  cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s);
}
static void* worker(void* arg) {
  int t = (int)(intptr_t)arg, seen = 0;
  pin(t);
  for (;;) {
    int g;
    while ((g = atomic_load_explicit(&pool.go, memory_order_acquire)) == seen) __asm__ volatile("yield");
    seen = g;
    if (g < 0) return NULL;
    if (t < pool.threads) run_part(t);
    atomic_fetch_add_explicit(&pool.done, 1, memory_order_release);
  }
}
static void update(const variant_t* v, const args_t* a, const void* noise, int threads, double* u, double* next) {
  static int gen = 0;
  pool.v = v, pool.a = a, pool.noise = noise, pool.threads = threads;
  if (threads > 1) {
    atomic_store_explicit(&pool.done, 0, memory_order_relaxed);
    atomic_store_explicit(&pool.go, ++gen, memory_order_release);
  }
  run_part(0);
  if (threads > 1) while (atomic_load_explicit(&pool.done, memory_order_acquire) < threads - 1) __asm__ volatile("yield");
  for (int t = 1; t < threads; ++t) part_merge(&pool.part[0], &pool.part[t], a->temperature);
  part_finish(&pool.part[0], u, next);
}

int main(int argc, char** argv) {
  int n = atoi(argv[1]), threads = argc > 2 ? atoi(argv[2]) : 1, noskip = argc > 5 && !strcmp(argv[5], "noskip");
  const char* filter = argc > 3 ? argv[3] : "";
  double budget = argc > 4 ? atof(argv[4]) : 1;
  const int episodes = getenv("QUALITY") ? atoi(getenv("QUALITY")) : 0;
  double* noise = aligned_alloc(64, (size_t)n * H * 8);
  void* native = aligned_alloc(64, (size_t)n * H * 8);
  void* work = aligned_alloc(64, (size_t)n * H * 8 * 2);
  memset(work, 0, (size_t)n * H * 16);
  pthread_t th[3];
  pin(0);
  if (threads > 1) for (int t = 1; t < threads; ++t) pthread_create(&th[t - 1], NULL, worker, (void*)(intptr_t)t);
  if (!episodes) printf("%-18s %7s %2s %10s %10s %10s %10s %9s %9s %7s\n", "variant", "N", "T", "median_us", "min_us", "p99_us", "max_us", "ns/roll", "max_err", "theta");
  for (int j = 0; j < n_scaly + n_variants; ++j) {
    const scaly_t* s = j < n_scaly ? &scaly[j] : NULL;
    const variant_t* v = s ? NULL : &variants[j - n_scaly];
    const char* name = s ? s->name : v->name;
    char type = s ? s->type : v->type;
    if (!strstr(name, filter) || (s && threads > 1) || n % (s ? 1 : v->block * threads)) continue;
    static double t[200000];
    int m = 0;
    double err = 0, worst = 0, start = now(), sum = 0, sum2 = 0;
    int held = 0;
    for (int seed = 0; episodes ? seed < episodes : seed < 1000 && now() - start < budget; ++seed) {
      double x[2] = {M_PI, 0};
      args_t a = {.n = n, .noskip = noskip};
      double total = 0, last = 0;
      rng_t rng;
      rng_seed(&rng, 77 + seed);
      for (int step = 0; step < STEPS; ++step) {
        int near = cos(x[0]) > 0.98 && fabs(x[1]) < 0.7;
        a.sigma = near ? 0.2 : 2.0, a.temperature = near ? 0.0025 : 0.25;
        a.x[0] = x[0], a.x[1] = x[1], a.seed = seed * 1000003ull + step;
        if (s || v->layout < 2) {
          for (long i = 0; i < (long)n * H; i += 8) {
            float32x4_t p, q;
            normal8(&rng, (float)a.sigma, &p, &q);
            float e[8]; vst1q_f32(e, p); vst1q_f32(e + 4, q);
            for (int l = 0; l < 8; ++l) noise[i + l] = e[l];
          }
          convert(noise, native, n, type, s || v->layout == 1 ? 1 : v->block);
        }
        double u, next[H], t0, t1;
        if (s && type == 'd') {
          const void* arg[] = {a.x, a.nominal, native, &a.temperature, &a.sigma};
          void* res[] = {&u, next};
          t0 = now(), s->fn(arg, res, work), t1 = now();
        } else if (s) {
          float xf[2] = {a.x[0], a.x[1]}, nf[H], tf = a.temperature, sf = a.sigma, uf, of[H];
          for (int k = 0; k < H; ++k) nf[k] = a.nominal[k];
          const void* arg[] = {xf, nf, native, &tf, &sf};
          void* res[] = {&uf, of};
          t0 = now(), s->fn(arg, res, work), t1 = now();
          u = uf;
          for (int k = 0; k < H; ++k) next[k] = of[k];
        } else t0 = now(), update(v, &a, native, threads, &u, next), t1 = now();
        if (m < 200000) t[m++] = (t1 - t0) * 1e6;
        if (v && v->layout == 3) continue;
        if (seed == 0 && step % 4 == 0 && (s || v->layout < 2) && n <= 4096) {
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
      printf("%-18s %7d  mean closed-loop cost %8.3f +- %.3f, held %d/%d, worst final angle %.3f\n", name, n, mean, sqrt((sum2 / episodes - mean * mean) / episodes), held, episodes, worst);
      continue;
    }
    qsort(t, m, sizeof *t, cmp);
    printf("%-18s %7d %2d %10.2f %10.2f %10.2f %10.2f %9.3f %9.1e %7.3f\n", name, n, threads, t[m / 2], t[0], t[(int)(m * 0.99)], t[m - 1], t[m / 2] * 1e3 / n, err, worst);
    fflush(stdout);
  }
  return 0;
}
