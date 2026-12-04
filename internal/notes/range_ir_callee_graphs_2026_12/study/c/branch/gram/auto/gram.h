/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * lanes=auto, dialect=gnu, vector_libm=none, reciprocal=False, frame_budget=65536
 * Math library: scalar libm
 * gcc -O3 -march=native -mno-avx512f -fno-math-errno -c gram.c
 * clang -O3 -march=native -mno-avx512f -fno-math-errno -c gram.c
 * Link with: -lm
 */
#pragma once

#include <stddef.h>

#ifndef SCALY_SUCCESS
#define SCALY_SUCCESS 0
#endif
#ifndef SCALY_ERR_NULL_ABI
#define SCALY_ERR_NULL_ABI 1
#endif
#ifndef SCALY_ERR_NULL_WORK
#define SCALY_ERR_NULL_WORK 2
#endif
#ifndef SCALY_ERR_NULL_RESULT
#define SCALY_ERR_NULL_RESULT 3
#endif
#ifndef SCALY_ERR_NULL_INPUT
#define SCALY_ERR_NULL_INPUT 4
#endif
#ifndef SCALY_ERR_ALLOC_WORK
#define SCALY_ERR_ALLOC_WORK 5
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

#ifndef SCALY_TYPES_gram
#define SCALY_TYPES_gram
typedef struct { SCALY_ALIGNAS(16) double data[128]; } gram_a_t;
typedef struct { SCALY_ALIGNAS(16) double data[64]; } gram_y_t;
typedef struct {
  unsigned char unused;
} gram_workspace_t;
#endif

#define gram_SZ_ARG 1
#define gram_SZ_RES 1
#define gram_WORKSPACE_BYTES 0
#define gram_FRAME_BYTES 5120

#ifdef __cplusplus
extern "C" {
#endif
void gram(const gram_a_t* a, gram_y_t* y, gram_workspace_t* w);
int gram_abi(const void* const* arg, void* const* res, gram_workspace_t* w);
#ifdef __cplusplus
}
#endif

static inline int gram_call(const gram_a_t* a, gram_y_t* y, gram_workspace_t* workspace) {
  const void* arg[gram_SZ_ARG > 0 ? gram_SZ_ARG : 1] = {a->data};
  void* res[gram_SZ_RES > 0 ? gram_SZ_RES : 1] = {y->data};
  return gram_abi(arg, res, workspace);
}
