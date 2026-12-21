#define main timing_main
#include "harness.c"
#undef main

#ifdef PROFILE_ONCE
int main(int argc, char **argv) {
  if (argc != 3)
    fail("usage: once sample output_path");
  size_t sample = number(argv[1]);
  if (sample >= sizeof(sample_paths) / sizeof(*sample_paths))
    fail("sample out of range");
  load_sample(sample);
  int rc = solve();
  prepare();
  uint64_t hash = output_hash(argv[2]);
  printf("{\"rc\":%d,\"hash\":\"%016" PRIx64 "\",\"input_restores\":%zu}\n", rc, hash, input_restores);
  return ferror(stdout) ? 2 : 0;
}
#else

#include <signal.h>
#include <stdatomic.h>
#include <ucontext.h>

_Static_assert(ATOMIC_INT_LOCK_FREE == 2 && ATOMIC_LONG_LOCK_FREE == 2 && ATOMIC_LLONG_LOCK_FREE == 2,
               "signal handler requires lock-free atomics");

struct Hit {
  uint64_t pc, lr, active;
};

static struct {
  _Atomic uint64_t pc, lr, active;
} hits[32768];
static unsigned char alt_stack[128 * 1024] __attribute__((aligned(16)));
static _Atomic unsigned int active, used, inactive, dropped, overruns;

static void record(int signum, siginfo_t *info, void *data) {
  (void)signum;
  const ucontext_t *context = data;
  unsigned int inside = atomic_load_explicit(&active, memory_order_relaxed);
  unsigned int index = atomic_load_explicit(&used, memory_order_relaxed);
  if (!inside)
    atomic_fetch_add_explicit(&inactive, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&overruns, (unsigned int)info->si_overrun, memory_order_relaxed);
  if (index == sizeof(hits) / sizeof(*hits)) {
    atomic_fetch_add_explicit(&dropped, 1, memory_order_relaxed);
    return;
  }
  atomic_store_explicit(&hits[index].pc, context->uc_mcontext.pc, memory_order_relaxed);
  atomic_store_explicit(&hits[index].lr, context->uc_mcontext.regs[30], memory_order_relaxed);
  atomic_store_explicit(&hits[index].active, inside, memory_order_relaxed);
  atomic_store_explicit(&used, index + 1, memory_order_release);
}

static struct timespec microseconds(unsigned long us) {
  return (struct timespec){(time_t)(us / 1000000), (long)(us % 1000000) * 1000};
}

static unsigned int random_offset(uint32_t *state, unsigned int period) {
  *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
  return *state % period + 1;
}

static void window(FILE *raw, timer_t timer, const sigset_t *mask, unsigned int index,
                   unsigned int measured_period, unsigned int period, unsigned int offset, uint64_t duration) {
  atomic_store(&used, 0);
  atomic_store(&inactive, 0);
  atomic_store(&dropped, 0);
  atomic_store(&overruns, 0);

  long before = frequency_khz();
  struct itimerspec schedule = {microseconds(period), microseconds(offset)};
  if (period && timer_settime(timer, 0, &schedule, NULL))
    fail("timer_settime failed");
  if (sigprocmask(SIG_UNBLOCK, mask, NULL))
    fail("could not unblock sampler");

  uint64_t start = now(), end;
  size_t solves = 0;
  do {
    prepare();
    atomic_store_explicit(&active, 1, memory_order_seq_cst);
    int rc = solve();
    atomic_store_explicit(&active, 0, memory_order_seq_cst);
    check_outputs(rc);
    ++solves;
    end = now();
  } while (end - start < duration);

  if (sigprocmask(SIG_BLOCK, mask, NULL))
    fail("could not block sampler");
  unsigned int pending = 0, pending_overruns = 0;
  if (period) {
    // Drain queued deliveries before disarming, which can discard them.
    const struct timespec zero = {0, 0};
    siginfo_t info;
    if (sigtimedwait(mask, &info, &zero) > 0) {
      pending = 1;
      pending_overruns = (unsigned int)info.si_overrun;
    } else if (errno != EAGAIN) {
      fail("sigtimedwait failed");
    }
    if (timer_delete(timer))
      fail("timer_delete failed");
  }
  unsigned int count = atomic_load_explicit(&used, memory_order_acquire);
  printf("{\"window\":%u,\"paired_period_us\":%u,\"period_us\":%u,\"offset_us\":%u,"
         "\"elapsed_ns\":%" PRIu64 ",\"solves\":%zu,\"hits\":%u,\"inactive\":%u,"
         "\"dropped\":%u,\"overruns\":%u,\"pending\":%u,\"pending_overruns\":%u,"
         "\"cpu\":%d,\"freq_start_khz\":%ld,\"freq_end_khz\":%ld}\n",
         index, measured_period, period, offset, end - start, solves, count, atomic_load(&inactive),
         atomic_load(&dropped), atomic_load(&overruns), pending, pending_overruns, cpu(), before, frequency_khz());
  for (unsigned int i = 0; i < count; ++i) {
    struct Hit hit = {atomic_load_explicit(&hits[i].pc, memory_order_relaxed),
                      atomic_load_explicit(&hits[i].lr, memory_order_relaxed),
                      atomic_load_explicit(&hits[i].active, memory_order_relaxed)};
    if (fwrite(&hit, sizeof(hit), 1, raw) != 1)
      fail("could not write sample");
  }
}

int main(int argc, char **argv) {
  if (argc != 9)
    fail("usage: profile sample warmup_ms window_ms windows seed period_a_us period_b_us raw_path");
  size_t sample = number(argv[1]);
  uint64_t warmup = number(argv[2]) * UINT64_C(1000000);
  uint64_t duration = number(argv[3]) * UINT64_C(1000000);
  unsigned int windows = (unsigned int)number(argv[4]);
  uint32_t seed = (uint32_t)number(argv[5]);
  unsigned int periods[] = {(unsigned int)number(argv[6]), (unsigned int)number(argv[7])};
  if (sample >= sizeof(sample_paths) / sizeof(*sample_paths) || !windows || !duration || !periods[0] || !periods[1])
    fail("sample, duration, windows or periods out of range");

  int signum = SIGRTMIN;
  sigset_t mask;
  sigemptyset(&mask);
  sigaddset(&mask, signum);
  if (sigprocmask(SIG_BLOCK, &mask, NULL))
    fail("could not block sampler");
  for (size_t i = 0; i < sizeof(alt_stack); i += 1024)
    ((volatile unsigned char *)alt_stack)[i] = 0;
  for (size_t i = 0; i < sizeof(hits) / sizeof(*hits); ++i) {
    atomic_store_explicit(&hits[i].pc, 0, memory_order_relaxed);
    atomic_store_explicit(&hits[i].lr, 0, memory_order_relaxed);
    atomic_store_explicit(&hits[i].active, 0, memory_order_relaxed);
  }
  stack_t stack = {.ss_sp = alt_stack, .ss_size = sizeof(alt_stack)};
  struct sigaction action = {.sa_sigaction = record, .sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART};
  sigemptyset(&action.sa_mask);
  if (sigaltstack(&stack, NULL) || sigaction(signum, &action, NULL))
    fail("could not install sampler");

  FILE *raw = open_file(argv[8], "wb");
  load_sample(sample);
  prepare();
  check_status(solve());
  for (size_t i = 0; i < N_OUTPUTS; ++i)
    memcpy(outputs[i].snapshot, outputs[i].buffer, outputs[i].bytes);
  probe_stack();
  uint64_t start = now();
  while (now() - start < warmup) {
    prepare();
    check_outputs(solve());
  }

  for (unsigned int i = 0; i < windows; ++i) {
    unsigned int period = periods[i % 2];
    unsigned int offset = random_offset(&seed, period);
    // Alternate pair order independently of period across each four windows.
    int off_first = i % 4 < 2;
    if (off_first)
      window(raw, (timer_t)0, &mask, i, period, 0, 0, duration);
    struct sigevent event = {.sigev_notify = SIGEV_SIGNAL, .sigev_signo = signum};
    timer_t timer;
    if (timer_create(CLOCK_MONOTONIC, &event, &timer))
      fail("timer_create failed");
    window(raw, timer, &mask, i, period, period, offset, duration);
    if (!off_first)
      window(raw, (timer_t)0, &mask, i, period, 0, 0, duration);
    fflush(stdout);
  }
  if (fclose(raw))
    fail("could not close raw trace");
  return ferror(stdout) ? 2 : 0;
}
#endif
