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

#define SCALY_SUCCESS 0
#define SCALY_ERR_NULL_ABI 1
#define SCALY_ERR_NULL_WORK 2
#define SCALY_ERR_NULL_RESULT 3
#define SCALY_ERR_NULL_INPUT 4
#define SCALY_ERR_ALLOC_WORK 5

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
  SCALY_KERNEL_dynamics_float32((const float*)arg[0], (const float*)arg[1], (float*)res[0]);
  return SCALY_SUCCESS;
}

void dynamics_float32(const dynamics_float32_z_t* z, const dynamics_float32_u_t* u, dynamics_float32_znext_t* znext, dynamics_float32_workspace_t* w) {
  (void)w;
  SCALY_KERNEL_dynamics_float32((const float*)z->data, (const float*)u->data, (float*)znext->data);
}

#ifdef __cplusplus
}
#endif
