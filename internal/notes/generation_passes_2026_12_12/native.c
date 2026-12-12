#include "solve.h"
#include <stdint.h>
#include <time.h>

typedef __typeof__(&ENTRY) entry_t;

static uint64_t nanoseconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC_RAW, &now);
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

uint64_t time_solves(entry_t entry, const void* const* arg, void* const* res, WORKSPACE* w, int repeats) {
    uint64_t start = nanoseconds();
    for (int i = 0; i < repeats; ++i) {
        if (entry(arg, res, w)) return 0;
    }
    return nanoseconds() - start;
}
