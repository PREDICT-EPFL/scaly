/* Scaly build recipe
 * CPU baseline: host-local native CPU
 * lanes=auto, dialect=gnu, vector_libm=glibc, reciprocal=False, frame_budget=65536
 * Math library: glibc x86-64; tanh requires glibc >= 2.35
 * gcc -O3 -march=native -mno-avx512f -fno-math-errno -c explicit_product.c
 * clang -O3 -march=native -mno-avx512f -fno-math-errno -fveclib=libmvec -c explicit_product.c
 * Link with: -lmvec -lm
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

#ifndef SCALY_TYPES_explicit_product
#define SCALY_TYPES_explicit_product
typedef struct { SCALY_ALIGNAS(16) double data[32768]; } explicit_product_X_t;
typedef struct { SCALY_ALIGNAS(16) double data[768]; } explicit_product_Y_t;
typedef struct {
  unsigned char unused;
} explicit_product_workspace_t;
#endif

#define explicit_product_SZ_ARG 1
#define explicit_product_SZ_RES 1
#define explicit_product_WORKSPACE_BYTES 0
#define explicit_product_FRAME_BYTES 36864

#ifdef __cplusplus
extern "C" {
#endif
void explicit_product(const explicit_product_X_t* X, explicit_product_Y_t* Y, explicit_product_workspace_t* w);
int explicit_product_abi(const void* const* arg, void* const* res, explicit_product_workspace_t* w);
#ifdef __cplusplus
}
#endif

static inline int explicit_product_call(const explicit_product_X_t* X, explicit_product_Y_t* Y, explicit_product_workspace_t* workspace) {
  const void* arg[explicit_product_SZ_ARG > 0 ? explicit_product_SZ_ARG : 1] = {X->data};
  void* res[explicit_product_SZ_RES > 0 ? explicit_product_SZ_RES : 1] = {Y->data};
  return explicit_product_abi(arg, res, workspace);
}
