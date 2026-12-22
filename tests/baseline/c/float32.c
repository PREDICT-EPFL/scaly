/* Scaly build recipe
 * CPU baseline: generic
 * vector_width=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -fno-math-errno -c dynamics_float32.c
 * clang -O3 -fno-math-errno -c dynamics_float32.c
 * Link with: -lm
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));

#include <stdbool.h>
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
#ifndef SCALY_TYPES_dynamics_float32
#define SCALY_TYPES_dynamics_float32
typedef struct { SCALY_ALIGNAS(16) float data[4]; } dynamics_float32_z_t;
typedef struct { SCALY_ALIGNAS(16) float data[2]; } dynamics_float32_u_t;
typedef struct { SCALY_ALIGNAS(16) float data[4]; } dynamics_float32_znext_t;
typedef struct {
  unsigned char unused;
} dynamics_float32_workspace_t;
#endif
#ifdef SCALY_DEBUG_BUFFERS
#include <stdlib.h>
static inline void SCALY_ABORT_ON_ERROR(int status) { if (status) abort(); }
typedef struct { uintptr_t start; size_t bytes; } SCALY_BUFFER_RANGE;
static inline bool SCALY_RANGES_OVERLAP(SCALY_BUFFER_RANGE a, SCALY_BUFFER_RANGE b) {
  if (!a.bytes || !b.bytes) return false;
  return a.start <= b.start ? b.start - a.start < a.bytes : a.start - b.start < b.bytes;
}
static inline bool SCALY_BUFFERS_DISJOINT(const SCALY_BUFFER_RANGE* ranges, size_t count, size_t first_output) {
  // The workspace is first. Compare each input with it and each output with all earlier ranges.
  for (size_t i = 1; i < count; ++i) {
    size_t checks = i < first_output ? 1 : i;
    for (size_t j = 0; j < checks; ++j) {
      if (SCALY_RANGES_OVERLAP(ranges[i], ranges[j])) return false;
    }
  }
  return true;
}
#endif

#define SCALY_SUCCESS 0
#define SCALY_ERR_NULL_ABI 1
#define SCALY_ERR_NULL_WORK 2
#define SCALY_ERR_NULL_RESULT 3
#define SCALY_ERR_NULL_INPUT 4
#define SCALY_ERR_ALLOC_WORK 5
#define SCALY_ERR_OVERLAP 6

#ifdef __cplusplus
extern "C" {
#endif

static inline void SCALY_KERNEL_dynamics_float32(const float* z, const float* u, float* znext) {
  float s0[1];
  float acc = 0.0f;
  for (long long r = 0; r < 2; ++r) {
    float v0 = z[(r + 2)];
    acc = (acc + (v0 * v0));
  }
  s0[0] = (0.100000001f * acc);
  float v = s0[0];
  for (long long i = 0; i < 2; ++i) {
    int64_t v1 = (i + 2);
    float v2 = z[v1];
    znext[v1] = (v2 + (0.0500000007f * (u[i] - (v * v2))));
  }
  for (long long i_2 = 0; i_2 < 2; ++i_2) {
    znext[i_2] = (z[i_2] + (0.0500000007f * z[(i_2 + 2)]));
  }
}

int dynamics_float32_abi(const void* const* arg, void* const* res, dynamics_float32_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  (void)w;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
#ifdef SCALY_DEBUG_BUFFERS
  const SCALY_BUFFER_RANGE SCALY_RANGES[] = {
    {(uintptr_t)w, 0},
    {(uintptr_t)arg[0], 16},
    {(uintptr_t)arg[1], 8},
    {(uintptr_t)res[0], 16},
  };
  if (!SCALY_BUFFERS_DISJOINT(SCALY_RANGES, 4, 3)) return SCALY_ERR_OVERLAP;
#endif
  SCALY_KERNEL_dynamics_float32((const float*)arg[0], (const float*)arg[1], (float*)res[0]);
  return SCALY_SUCCESS;
}

void dynamics_float32(const dynamics_float32_z_t* z, const dynamics_float32_u_t* u, dynamics_float32_znext_t* znext, dynamics_float32_workspace_t* w) {
#ifdef SCALY_DEBUG_BUFFERS
  const void* arg[] = {z ? z->data : NULL, u ? u->data : NULL};
  void* res[] = {znext ? znext->data : NULL};
  SCALY_ABORT_ON_ERROR(dynamics_float32_abi(arg, res, w));
#else
  (void)w;
  SCALY_KERNEL_dynamics_float32((const float*)z->data, (const float*)u->data, (float*)znext->data);
#endif
}

#ifdef __cplusplus
}
#endif
