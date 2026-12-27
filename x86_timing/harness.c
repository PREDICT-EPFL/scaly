#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#if defined(__linux__) && defined(__aarch64__)
#include <sched.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
// user-space instructions, cycles, L1D refills, L1D accesses, L2D refills
static const uint64_t EVENTS[5] = {0x08, 0x11, 0x03, 0x04, 0x17};
static int event_fd[5] = {-1, -1, -1, -1, -1};
static uint64_t event_count[5];
static void open_events(void) {
  for (int i = 0; i < 5; ++i) {
    struct perf_event_attr a = {0};
    a.size = sizeof(a), a.type = PERF_TYPE_RAW, a.config = EVENTS[i], a.disabled = i == 0, a.exclude_kernel = 1, a.exclude_hv = 1;
    event_fd[i] = (int)syscall(SYS_perf_event_open, &a, 0, -1, event_fd[0], 0);
  }
}
static void count_events(int on) {
  if (event_fd[0] < 0) return;
  if (on) { ioctl(event_fd[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP); ioctl(event_fd[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP); return; }
  ioctl(event_fd[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
  for (int i = 0; i < 5; ++i) if (event_fd[i] < 0 || read(event_fd[i], &event_count[i], 8) != 8) event_count[i] = 0;
}
#else
static uint64_t event_count[5];
static void open_events(void) {}
static void count_events(int on) { (void)on; }
#endif

struct Leaf {
  void *buffer;
  void *snapshot;
  size_t bytes;
};

#include "cell.h"

static void fail(const char *message) {
  fprintf(stderr, "%s\n", message);
  exit(2);
}

static FILE *open_file(const char *path, const char *mode) {
  FILE *file = fopen(path, mode);
  if (!file) {
    perror(path);
    exit(2);
  }
  return file;
}

static void load_sample(size_t sample) {
  for (size_t i = 0; i < N_INPUTS; ++i) {
    FILE *file = open_file(sample_paths[sample][i], "rb");
    const struct Leaf *leaf = &inputs[i];
    if (fread(leaf->buffer, 1, leaf->bytes, file) != leaf->bytes || fgetc(file) != EOF || ferror(file) || fclose(file))
      fail("input file does not match the declared leaf");
    memcpy(leaf->snapshot, leaf->buffer, leaf->bytes);
  }
  memset(&workspace, 0, sizeof(workspace));
  for (size_t i = 0; i < N_OUTPUTS; ++i) {
    memset(outputs[i].buffer, 0, outputs[i].bytes);
    memset(outputs[i].snapshot, 0, outputs[i].bytes);
  }
}

static size_t input_restores;
static void prepare(void) {
  for (size_t i = 0; i < N_INPUTS; ++i) {
    const struct Leaf *leaf = &inputs[i];
    if (memcmp(leaf->buffer, leaf->snapshot, leaf->bytes)) {
      memcpy(leaf->buffer, leaf->snapshot, leaf->bytes);
      ++input_restores;
    }
  }
}

static void check_status(int rc) {
  if (rc) {
    fprintf(stderr, "ABI return code %d\n", rc);
    exit(2);
  }
}

static void check_outputs(int rc) {
  check_status(rc);
  for (size_t i = 0; i < N_OUTPUTS; ++i) {
    if (memcmp(outputs[i].buffer, outputs[i].snapshot, outputs[i].bytes)) {
      fprintf(stderr, "output leaf %zu changed between calls\n", i);
      exit(2);
    }
  }
}

struct StackProbe {
  unsigned char *stack;
  size_t size;
  int (*entry)(void);
  size_t used;
};

static int solve(void) { return SOLVE(arg, res, &workspace); }
static int noop(void) { return 0; }

static void *probe_call(void *data) {
  struct StackProbe *probe = data;
  // Repaint below this frame after pthread startup, as in the benchmark harness.
  size_t top = (uintptr_t)__builtin_alloca(0) - (uintptr_t)probe->stack;
  if (top > probe->size)
    fail("stack probe could not locate its frame");
  volatile unsigned char *stack = probe->stack;
  for (size_t i = 0; i < top; ++i)
    stack[i] = 0xa5;
  check_status(probe->entry());
  size_t unused = 0;
  while (unused < top && stack[unused] == 0xa5)
    ++unused;
  if (!unused)
    fail("stack probe exhausted its stack");
  probe->used = top - unused;
  return NULL;
}

static size_t stack_use(unsigned char *stack, size_t size, int (*entry)(void)) {
  pthread_attr_t attr;
  pthread_t thread;
  struct StackProbe probe = {stack, size, entry, 0};
  if (pthread_attr_init(&attr) || pthread_attr_setstack(&attr, stack, size) ||
      pthread_create(&thread, &attr, probe_call, &probe) || pthread_join(thread, NULL))
    fail("could not run the stack probe");
  pthread_attr_destroy(&attr);
  return probe.used;
}

static size_t probe_stack(void) {
  const size_t size = 16 * 1024 * 1024;
  long page = sysconf(_SC_PAGESIZE);
  if (page <= 0)
    fail("could not read page size");
  unsigned char *region = mmap(NULL, (size_t)page + size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (region == MAP_FAILED || mprotect(region, (size_t)page, PROT_NONE))
    fail("could not allocate the guarded stack");
  size_t idle = stack_use(region + page, size, noop);
  prepare();
  size_t used = stack_use(region + page, size, solve);
  check_outputs(0);
  if (munmap(region, (size_t)page + size))
    fail("could not unmap probe stack");
  return used > idle ? used - idle : 0;
}

static uint64_t ns(struct timespec t) {
  return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static uint64_t now(void) {
  struct timespec time;
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &time))
    fail("clock_gettime failed");
  return ns(time);
}

static int compare_u64(const void *left, const void *right) {
  uint64_t a = *(const uint64_t *)left, b = *(const uint64_t *)right;
  return (a > b) - (a < b);
}

static uint64_t empty_bracket(void) {
  uint64_t costs[101];
  for (size_t i = 0; i < sizeof(costs) / sizeof(*costs); ++i) {
    struct timespec start, end;
    int start_rc = clock_gettime(CLOCK_MONOTONIC_RAW, &start);
    int end_rc = clock_gettime(CLOCK_MONOTONIC_RAW, &end);
    if (start_rc || end_rc)
      fail("clock_gettime failed");
    costs[i] = ns(end) - ns(start);
  }
  qsort(costs, sizeof(costs) / sizeof(*costs), sizeof(*costs), compare_u64);
  return costs[50];
}

static int cpu(void) {
#if defined(__linux__) && defined(__aarch64__)
  return sched_getcpu();
#else
  return -1;
#endif
}

// The governor's frequency for this CPU while the process is busy, or -1 where the file is absent.
static long frequency_khz(void) {
  char path[96];
  long value = -1;
  snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu());
  FILE *file = fopen(path, "r");
  if (!file)
    return -1;
  if (fscanf(file, "%ld", &value) != 1)
    value = -1;
  fclose(file);
  return value;
}

static unsigned long number(const char *arg) {
  char *end;
  errno = 0;
  unsigned long value = strtoul(arg, &end, 10);
  if (arg[0] < '0' || arg[0] > '9' || *end || errno || value > INT_MAX)
    fail("expected a nonnegative integer argument");
  return value;
}

static uint64_t output_hash(const char *path) {
  FILE *file = path ? open_file(path, "wb") : NULL;
  uint64_t hash = UINT64_C(14695981039346656037);
  for (size_t i = 0; i < N_OUTPUTS; ++i) {
    const unsigned char *bytes = outputs[i].buffer;
    for (size_t j = 0; j < outputs[i].bytes; ++j)
      hash = (hash ^ bytes[j]) * UINT64_C(1099511628211);
    if (file && fwrite(bytes, 1, outputs[i].bytes, file) != outputs[i].bytes)
      fail("could not write output leaf");
  }
  if (file && fclose(file))
    fail("could not close output file");
  return hash;
}

int main(int argc, char **argv) {
#ifdef __APPLE__
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  if (argc != 4 && argc != 5)
    fail("usage: run sample warmup_ms calls [output_path]");
  size_t sample = number(argv[1]), calls = number(argv[3]);
  uint64_t warmup_ns = number(argv[2]) * UINT64_C(1000000);
  if (sample >= sizeof(sample_paths) / sizeof(*sample_paths) || (!calls && warmup_ns) || calls > SIZE_MAX / sizeof(uint64_t))
    fail("sample or call count out of range");

  uint64_t *times = malloc((calls ? calls : 1) * sizeof(*times));
  if (!times)
    fail("could not allocate timings");
  for (size_t i = 0; i < calls; ++i)
    ((volatile uint64_t *)times)[i] = 0;
  load_sample(sample);
  prepare();
  check_status(solve());
  for (size_t i = 0; i < N_OUTPUTS; ++i)
    memcpy(outputs[i].snapshot, outputs[i].buffer, outputs[i].bytes);
  size_t stack_bytes = probe_stack();
  if (!calls) {
    prepare();
    check_outputs(solve());
    prepare();
    uint64_t hash = output_hash(argc == 5 ? argv[4] : NULL);
    printf("{\"sample\":%zu,\"rc\":0,\"hash\":\"%016" PRIx64 "\",\"input_restores\":%zu,\"stack_bytes\":%zu,\"ns\":[]}\n",
           sample, hash, input_restores, stack_bytes);
    free(times);
    return ferror(stdout) ? 2 : 0;
  }
  uint64_t overhead = empty_bracket();

  uint64_t warmup_start = now();
  while (now() - warmup_start < warmup_ns) {
    prepare();
    check_outputs(solve());
  }

  open_events();
  prepare();
  count_events(1);
  check_status(solve());
  count_events(0);
  // Clocks tick every 42 ns on both machines: repeat short calls inside one bracket so that it lasts at least 20 us.
  size_t repeat = 1;
  if (!input_restores) {
    uint64_t start = now(), took;
    for (size_t i = 0; i < 16; ++i) check_status(SOLVE(arg, res, &workspace));
    took = (now() - start) / 16 + 1;
    repeat = took < 20000 ? 20000 / took + 1 : 1;
  }
  struct rusage before, after;
  long freq_warm = frequency_khz();
  int cpu_before = cpu();
  if (getrusage(RUSAGE_SELF, &before))
    fail("getrusage failed");
  int rc = 0;
  for (size_t i = 0; i < calls; ++i) {
    prepare();
    struct timespec start, end;
    int start_rc = clock_gettime(CLOCK_MONOTONIC_RAW, &start);
    for (size_t k = 0; k < repeat; ++k) rc |= SOLVE(arg, res, &workspace);
    int end_rc = clock_gettime(CLOCK_MONOTONIC_RAW, &end);
    if (start_rc || end_rc)
      fail("clock_gettime failed");
    times[i] = ns(end) - ns(start);
    check_outputs(rc);
  }
  if (getrusage(RUSAGE_SELF, &after))
    fail("getrusage failed");
  int cpu_after = cpu();
  long freq_end = frequency_khz();
  prepare();  // Also record any input write by the final timed call.

  uint64_t hash = output_hash(argc == 5 ? argv[4] : NULL);
  printf("{\"sample\":%zu,\"rc\":%d,\"hash\":\"%016" PRIx64 "\",\"input_restores\":%zu,\"stack_bytes\":%zu,"
         "\"repeat\":%zu,\"empty_ns\":%" PRIu64 ",\"events\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],\"minor_faults\":%ld,\"major_faults\":%ld,\"voluntary_switches\":%ld,"
         "\"involuntary_switches\":%ld,\"cpu_before\":%d,\"cpu_after\":%d,\"freq_warm_khz\":%ld,\"freq_end_khz\":%ld,\"ns\":[",
         sample, rc, hash, input_restores, stack_bytes, repeat, overhead, event_count[0], event_count[1], event_count[2], event_count[3], event_count[4], after.ru_minflt - before.ru_minflt,
         after.ru_majflt - before.ru_majflt, after.ru_nvcsw - before.ru_nvcsw, after.ru_nivcsw - before.ru_nivcsw,
         cpu_before, cpu_after, freq_warm, freq_end);
  for (size_t i = 0; i < calls; ++i)
    printf("%s%" PRIu64, i ? "," : "", times[i]);
  puts("]}");
  free(times);
  return ferror(stdout) ? 2 : 0;
}
