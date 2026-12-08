#define _GNU_SOURCE
#include <inttypes.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <ucontext.h>

static uintptr_t samples[65536];
static volatile sig_atomic_t sample_count;

static void sample(int signal, siginfo_t *info, void *context) {
    (void)signal;
    (void)info;
    sig_atomic_t index = sample_count;
    if (index < (sig_atomic_t)(sizeof(samples) / sizeof(samples[0]))) {
        samples[index] = (uintptr_t)((ucontext_t *)context)->uc_mcontext.gregs[REG_RIP];
        sample_count = index + 1;
    }
}

__attribute__((constructor)) static void start_samples(void) {
    struct sigaction action = {.sa_sigaction = sample, .sa_flags = SA_SIGINFO | SA_RESTART};
    sigemptyset(&action.sa_mask);
    struct itimerval period = {.it_interval = {.tv_usec = 1003}, .it_value = {.tv_usec = 1003}};
    if (sigaction(SIGPROF, &action, NULL) || setitimer(ITIMER_PROF, &period, NULL)) {
        perror("SIGPROF");
        exit(1);
    }
}

__attribute__((destructor)) static void save_samples(void) {
    struct itimerval stop = {0};
    if (setitimer(ITIMER_PROF, &stop, NULL)) {
        perror("stop SIGPROF");
        exit(1);
    }
    FILE *report = fopen("samples.pc", "w");
    if (!report) {
        perror("samples.pc");
        exit(1);
    }
    for (sig_atomic_t i = 0; i < sample_count; ++i) {
        fprintf(report, "0x%" PRIxPTR "\n", samples[i]);
    }
    fclose(report);
}
