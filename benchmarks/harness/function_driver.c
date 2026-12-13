#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

extern int ENTRY(const void *const *args, void *const *results, void *workspace);

typedef int (*Entry)(const void *const *, void *const *, void *);

typedef struct {
  size_t count;
  size_t *sizes;
  void **ptrs;
} Buffers;

typedef struct {
  Buffers inputs, outputs;
  void *workspace;
} Call;

static void fail(const char *message) {
  fprintf(stderr, "%s\n", message);
  exit(EXIT_FAILURE);
}

static FILE *open_file(const char *path, const char *mode) {
  FILE *file = fopen(path, mode);
  if (!file) {
    perror(path);
    exit(EXIT_FAILURE);
  }
  return file;
}

static void *aligned_buffer(size_t alignment, size_t size) {
  void *buffer;
  if (posix_memalign(&buffer, alignment, size ? size : 1))
    fail("could not allocate an aligned buffer");
  return buffer;
}

static Buffers read_layout(FILE *metadata, size_t count) {
  Buffers buffers = {count, calloc(count ? count : 1, sizeof(size_t)), calloc(count ? count : 1, sizeof(void *))};
  if (!buffers.sizes || !buffers.ptrs)
    fail("could not allocate buffer metadata");
  for (size_t i = 0; i < count; ++i) {
    if (fscanf(metadata, "%zu", &buffers.sizes[i]) != 1)
      fail("missing buffer size in metadata");
    buffers.ptrs[i] = aligned_buffer(64, buffers.sizes[i]);
  }
  return buffers;
}

static void free_buffers(Buffers buffers) {
  for (size_t i = 0; i < buffers.count; ++i)
    free(buffers.ptrs[i]);
  free(buffers.ptrs);
  free(buffers.sizes);
}

static void transfer(size_t index, Buffers buffers, int writing) {
  char path[64];
  snprintf(path, sizeof(path), "%s_%zu.bin", writing ? "output" : "input", index);
  FILE *file = open_file(path, writing ? "wb" : "rb");
  for (size_t i = 0; i < buffers.count; ++i) {
    size_t size = buffers.sizes[i];
    size_t count = writing ? fwrite(buffers.ptrs[i], 1, size, file) : fread(buffers.ptrs[i], 1, size, file);
    if (count != size)
      fail("incomplete buffer transfer");
  }
  if (!writing && (fgetc(file) != EOF || ferror(file)))
    fail("input file does not match its declared buffers");
  if (fclose(file))
    fail("could not close buffer file");
}

static void check_status(int status) {
  if (status) {
    fprintf(stderr, "entry returned nonzero ABI status %d\n", status);
    exit(EXIT_FAILURE);
  }
}

typedef struct {
  Call call;
  Entry entry;
  unsigned char *stack;
  size_t size;
  size_t used;
  int status;
} StackProbe;

static int noop(const void *const *args, void *const *results, void *workspace) {
  (void)args;
  (void)results;
  (void)workspace;
  return 0;
}

static void *probe_call(void *data) {
  StackProbe *probe = data;
  Call call = probe->call;
  // Repaint below this frame after pthread startup, whose stack use can hide small calls.
  size_t top = (uintptr_t)__builtin_alloca(0) - (uintptr_t)probe->stack;
  if (top > probe->size)
    fail("stack probe could not locate its frame");
  volatile unsigned char *stack = probe->stack;
  for (size_t i = 0; i < top; ++i)
    stack[i] = 0xa5;
  probe->status = probe->entry((const void *const *)call.inputs.ptrs, call.outputs.ptrs, call.workspace);
  size_t unused = 0;
  while (unused < top && stack[unused] == 0xa5)
    ++unused;
  probe->used = top - unused;
  return NULL;
}

static size_t measure_stack(unsigned char *stack, size_t size, Call call, Entry entry) {
  pthread_attr_t attributes;
  pthread_t thread;
  StackProbe probe = {.call = call, .entry = entry, .stack = stack, .size = size};
  if (pthread_attr_init(&attributes) || pthread_attr_setstack(&attributes, stack, size))
    fail("could not set up the stack probe");
  if (pthread_create(&thread, &attributes, probe_call, &probe) || pthread_join(thread, NULL))
    fail("could not run the stack probe");
  pthread_attr_destroy(&attributes);
  check_status(probe.status);

  return probe.used;
}

static uint64_t now_ns(void) {
  struct timespec time;
  if (clock_gettime(CLOCK_MONOTONIC, &time))
    fail("could not read the monotonic clock");
  return (uint64_t)time.tv_sec * 1000000000 + (uint64_t)time.tv_nsec;
}

static double batch(Call call, size_t count) {
  const void *const *args = (const void *const *)call.inputs.ptrs;
  int status = 0;
  uint64_t start = now_ns();
  for (size_t i = 0; i < count; ++i)
    status |= ENTRY(args, call.outputs.ptrs, call.workspace);
  double elapsed = (double)(now_ns() - start);
  check_status(status);
  return elapsed;
}

static int compare(const void *left, const void *right) {
  double a = *(const double *)left, b = *(const double *)right;
  return (a > b) - (a < b);
}

static void measure_time(Call call, double budget_ns, FILE *report) {
  check_status(ENTRY((const void *const *)call.inputs.ptrs, call.outputs.ptrs, call.workspace));
  size_t calls = 1;
  while (batch(call, calls) < 10000)
    calls *= 2;

  size_t count = 0, capacity = 0;
  double *samples = NULL;
  double total = 0;
  do {
    if (count == capacity) {
      capacity = capacity ? 2 * capacity : 64;
      samples = realloc(samples, capacity * sizeof(*samples));
      if (!samples)
        fail("could not allocate batch measurements");
    }
    double elapsed = batch(call, calls);
    samples[count++] = elapsed / (double)calls;
    total += elapsed;
  } while (count < 3 || total < budget_ns);

  qsort(samples, count, sizeof(*samples), compare);
  double median = (samples[(count - 1) / 2] + samples[count / 2]) / 2;
  fprintf(report, "%.17g %.17g %zu\n", median, samples[0], count * calls);
  free(samples);
}

int main(int argc, char **argv) {
  int checking = argc == 2 && strcmp(argv[1], "check") == 0;
  double budget_ns = 0;
  if (!checking) {
    if (argc != 3 || strcmp(argv[1], "time") != 0)
      fail("usage: driver check | driver time SECONDS");
    char *end;
    budget_ns = strtod(argv[2], &end) * 1e9;
    if (*end || !isfinite(budget_ns) || budget_ns <= 0)
      fail("timing budget must be finite and positive");
  }

  size_t sets, inputs, outputs, workspace;
  FILE *metadata = open_file("metadata.txt", "r");
  if (fscanf(metadata, "%zu %zu %zu %zu", &sets, &inputs, &outputs, &workspace) != 4 || !sets)
    fail("invalid benchmark metadata");
  Buffers args = read_layout(metadata, inputs);
  Buffers results = read_layout(metadata, outputs);
  Call call = {args, results, aligned_buffer(64, workspace)};
  fclose(metadata);

  if (checking) {
    size_t stack_size = 16 * 1024 * 1024;
    unsigned char *stack = aligned_buffer((size_t)sysconf(_SC_PAGESIZE), stack_size);
    size_t baseline = measure_stack(stack, stack_size, call, noop), peak = baseline;
    for (size_t index = 0; index < sets; ++index) {
      transfer(index, call.inputs, 0);
      size_t used = measure_stack(stack, stack_size, call, ENTRY);
      if (used > peak)
        peak = used;
      transfer(index, call.outputs, 1);
    }
    FILE *report = open_file("stack.txt", "w");
    fprintf(report, "%zu\n", peak - baseline);
    if (fclose(report))
      fail("could not write the stack report");
    free(stack);
  } else {
    FILE *report = open_file("runs.txt", "w");
    for (size_t index = 0; index < sets; ++index) {
      transfer(index, call.inputs, 0);
      measure_time(call, budget_ns, report);
    }
    if (fclose(report))
      fail("could not write the timing report");
  }
  free_buffers(call.inputs);
  free_buffers(call.outputs);
  free(call.workspace);
  return EXIT_SUCCESS;
}
