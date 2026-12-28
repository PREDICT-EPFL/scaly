/* Runs the random programs of one library, as standard input asks: for each program its name, its number of inputs, of
 * outputs and of runs, and the size in bytes of every input and output, then the inputs of every run.
 *
 * It is a process of its own, so that a crash or a sanitizer report is a result like any other. Every buffer has exactly
 * the size it needs. The outputs, the workspace and the stack start as NaN, so that an entry a program reads before
 * writing it, or never writes, shows in its results. */
#define _POSIX_C_SOURCE 200112L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Zig accepts -fsanitize=address and ignores it. */
#if defined(CHECK_ADDRESSES) && !defined(__SANITIZE_ADDRESS__)
#if !defined(__has_feature)
#error "no address sanitizer"
#elif !__has_feature(address_sanitizer)
#error "no address sanitizer"
#endif
#endif

typedef int (*program_t)(const void **, void **, void *);

/* On a little-endian machine: NaN as a double and as a float, too large as an integer, and neither value of a flag. */
static const unsigned char NOT_A_NUMBER[4] = {0xad, 0xde, 0xf8, 0x7f};

static void poison(void *buffer, size_t size) {
  for (size_t i = 0; i < size; ++i) ((unsigned char *)buffer)[i] = NOT_A_NUMBER[i % 4];
}

/* Leaves NaN in the half megabyte of stack below this function's own saved registers. */
static __attribute__((noinline)) void poison_stack(void) {
  volatile unsigned char frames[1 << 19];
  for (size_t i = 0; i < sizeof frames; ++i) frames[i] = NOT_A_NUMBER[(uintptr_t)&frames[i] % 4];
}

/* Calls a program with its frames below the bytes that poison_stack could not fill. */
static __attribute__((noinline)) void call(program_t program, const void **arg, void **res, void *w) {
  volatile unsigned char gap[1024];
  gap[0] = (unsigned char)program(arg, res, w);
}

static void *symbol(void *library, const char *name, const char *suffix) {
  char full[256];
  snprintf(full, sizeof full, "%s%s", name, suffix);
  return dlsym(library, full);
}

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  void *library = dlopen(argv[1], RTLD_NOW);
  if (!library) return fprintf(stderr, "%s\n", dlerror()), 2;
  char name[128];
  int n, m, runs;
  while (scanf("%127s %d %d %d", name, &n, &m, &runs) == 4) {
    program_t program;
    *(void **)&program = symbol(library, name, "_run");
    const size_t *workspace = symbol(library, name, "_workspace_size");
    size_t *size = malloc((n + m) * sizeof *size);
    void **buffer = malloc((n + m) * sizeof *buffer), **kept = malloc(n * sizeof *kept), *w;
    if (posix_memalign(&w, 64, *workspace)) return 2;
    for (int i = 0; i < n + m; ++i) {
      if (scanf("%zu", &size[i]) != 1) return 2;
      buffer[i] = malloc(size[i]);
      if (i < n) kept[i] = malloc(size[i]);
    }
    getchar();
    while (runs--) {
      for (int i = 0; i < n; ++i) {
        if (fread(buffer[i], 1, size[i], stdin) != size[i]) return 2;
        memcpy(kept[i], buffer[i], size[i]);
      }
      for (int i = n; i < n + m; ++i) poison(buffer[i], size[i]);
      poison(w, *workspace);
      poison_stack();
      call(program, (const void **)buffer, buffer + n, w);
      for (int i = 0; i < n; ++i)
        if (memcmp(kept[i], buffer[i], size[i])) return fprintf(stderr, "%s changed its input %d\n", name, i), 3;
      for (int i = n; i < n + m; ++i) fwrite(buffer[i], 1, size[i], stdout);
    }
    for (int i = 0; i < n + m; ++i) free(buffer[i]);
    for (int i = 0; i < n; ++i) free(kept[i]);
    free(size), free(buffer), free(kept), free(w);
  }
  return 0;
}
