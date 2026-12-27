/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -DNDEBUG -fno-math-errno -c dynamics.c
 * clang -O3 -DNDEBUG -fno-math-errno -c dynamics.c
 * Link with: -lm
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include <stdbool.h>
#if !defined(NDEBUG) && !defined(SCALY_CHECKS)
#define SCALY_CHECKS
#include <assert.h>
struct SCALY_BUFFER { const void* start; size_t bytes; };
static inline int SCALY_APART(const struct SCALY_BUFFER* buffers, int i, int n) {
  uintptr_t x = (uintptr_t)buffers[i].start;
  for (int j = i + 1; j < n; ++j) {
    uintptr_t y = (uintptr_t)buffers[j].start;
    if (x <= y ? y - x < buffers[i].bytes : x - y < buffers[j].bytes) return 0;
  }
  return 1;
}
#endif
#ifndef SCALY_ALIGNAS
#ifdef __cplusplus
#define SCALY_ALIGNAS(n) alignas(n)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define SCALY_ALIGNAS(n) _Alignas(n)
#elif defined(__GNUC__)
#define SCALY_ALIGNAS(n) __attribute__((aligned(n)))
#else
#define SCALY_ALIGNAS(n)
#endif
#endif
#ifndef SCALY_TYPES_dynamics
#define SCALY_TYPES_dynamics
typedef struct { SCALY_ALIGNAS(16) double data[4]; } dynamics_z_t;
typedef struct { SCALY_ALIGNAS(16) double data[2]; } dynamics_u_t;
typedef struct { SCALY_ALIGNAS(16) double data[4]; } dynamics_znext_t;
typedef struct {
  unsigned char unused;
} dynamics_workspace_t;
#endif

#define SCALY_SUCCESS 0
#define SCALY_ERR_NULL_ABI 1
#define SCALY_ERR_NULL_WORK 2
#define SCALY_ERR_NULL_RESULT 3
#define SCALY_ERR_NULL_INPUT 4
#define SCALY_ERR_ALLOC_WORK 5

#ifdef __cplusplus
extern "C" {
#endif

static inline void SCALY_KERNEL_dynamics(const double* __restrict z, const double* __restrict u, double* __restrict znext) {
  double s0[1];
  double acc = 0.0;
  for (long long r = 0; r < 2; ++r) {
    double v0 = z[(r + 2)];
    acc = (acc + (v0 * v0));
  }
  s0[0] = (0.10000000000000001 * acc);
  double v = s0[0];
  for (long long i = 0; i < 2; ++i) {
    int64_t v1 = (i + 2);
    double v2 = z[v1];
    znext[v1] = (v2 + (0.050000000000000003 * (u[i] - (v * v2))));
  }
  for (long long i_2 = 0; i_2 < 2; ++i_2) {
    znext[i_2] = (z[i_2] + (0.050000000000000003 * z[(i_2 + 2)]));
  }
}

int dynamics_abi(const void* const* arg, void* const* res, dynamics_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {res[0], 32},
      {arg[0], 32},
      {arg[1], 16},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "znext overlaps another buffer");
  }
#endif
  SCALY_KERNEL_dynamics((const double*)arg[0], (const double*)arg[1], (double*)res[0]);
  return SCALY_SUCCESS;
}

void dynamics(const dynamics_z_t* z, const dynamics_u_t* u, dynamics_znext_t* znext, dynamics_workspace_t* w) {
  (void)w;
#ifndef NDEBUG
  {
    const struct SCALY_BUFFER SCALY_buffers[] = {
      {znext, 32},
      {z, 32},
      {u, 16},
    };
    assert(SCALY_APART(SCALY_buffers, 0, 3) && "znext overlaps another buffer");
  }
#endif
  SCALY_KERNEL_dynamics((const double*)z->data, (const double*)u->data, (double*)znext->data);
}

#ifdef __cplusplus
}
#endif
