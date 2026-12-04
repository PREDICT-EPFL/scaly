/* Scaly build recipe
 * CPU baseline: generic
 * lanes=auto, dialect=gnu, vector_libm=glibc, reciprocal=False, frame_budget=65536
 * Math library: glibc x86-64; tanh requires glibc >= 2.35
 * gcc -O3 -fno-math-errno -c ctdt_scaly_problem_N8_walls_hess_lower.c
 * clang -O3 -fno-math-errno -fveclib=libmvec -c ctdt_scaly_problem_N8_walls_hess_lower.c
 * Link with: -lmvec -lm
 */
#include "ctdt_scaly_problem_N8_walls_hess_lower.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
typedef double double2 __attribute__((vector_size(16), aligned(8), may_alias));
#ifndef SCALY_LANES
#if defined(__AVX512F__)
#define SCALY_LANES 8
#elif defined(__AVX__) || (defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS >= 256)
#define SCALY_LANES 4
#elif defined(__SSE2__) || defined(__aarch64__)
#define SCALY_LANES 2
#else
#define SCALY_LANES 1
#endif
#endif
#if SCALY_LANES != 1 && SCALY_LANES != 2 && SCALY_LANES != 4 && SCALY_LANES != 8
#error "SCALY_LANES must be 1, 2, 4 or 8"
#endif
#if defined(__AVX512F__)
#define SCALY_REGISTER_SLOTS 256
#elif defined(__AVX__) || defined(__aarch64__)
#define SCALY_REGISTER_SLOTS 64
#elif defined(__SSE2__)
#define SCALY_REGISTER_SLOTS 32
#else
#define SCALY_REGISTER_SLOTS 16
#endif
#define SCALY_WIDTH_8_8_8_8 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 8) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 8 : 8))
typedef double lanes_8_8_8_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_8_8_8_8)));
typedef lanes_8_8_8_8_vec lanes_8_8_8_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_8_8_8_8_vec_st(double* p, lanes_8_8_8_8_vec v, long long n) {
  if (n == SCALY_WIDTH_8_8_8_8) *(lanes_8_8_8_8_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
#ifdef __cplusplus
extern "C" {
#endif
static inline __attribute__((always_inline)) lanes_8_8_8_8_vec lanes_8_8_8_8_vec_sqrt(lanes_8_8_8_8_vec x) {
  lanes_8_8_8_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_8_8_8_8; ++i) result[i] = sqrt(x[i]);
  return result;
}
#ifdef __cplusplus
}
#endif
#define SCALY_WIDTH_1_2_4_8 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 2 : 1) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 2 : 1))
typedef double lanes_1_2_4_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_1_2_4_8)));
typedef lanes_1_2_4_8_vec lanes_1_2_4_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_1_2_4_8_vec_st(double* p, lanes_1_2_4_8_vec v, long long n) {
  if (n == SCALY_WIDTH_1_2_4_8) *(lanes_1_2_4_8_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
#ifdef __cplusplus
extern "C" {
#endif
static inline __attribute__((always_inline)) lanes_1_2_4_8_vec lanes_1_2_4_8_vec_cos(lanes_1_2_4_8_vec x) {
#if SCALY_WIDTH_1_2_4_8 > 1
#if !defined(__x86_64__) || !defined(__GLIBC__)
#error "vector_libm=glibc requires x86-64 glibc and -lmvec"
#endif
#if SCALY_WIDTH_1_2_4_8 == 8
#ifndef __AVX512F__
#error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
#endif
  extern lanes_1_2_4_8_vec _ZGVeN8v_cos(lanes_1_2_4_8_vec);
  return _ZGVeN8v_cos(x);
#elif SCALY_WIDTH_1_2_4_8 == 4
#ifndef __AVX__
#error "vector_libm=glibc width 4 requires __AVX__ and -lmvec"
#endif
  extern lanes_1_2_4_8_vec _ZGVdN4v_cos(lanes_1_2_4_8_vec);
  return _ZGVdN4v_cos(x);
#elif SCALY_WIDTH_1_2_4_8 == 2
#ifndef __SSE2__
#error "vector_libm=glibc width 2 requires __SSE2__ and -lmvec"
#endif
  extern lanes_1_2_4_8_vec _ZGVbN2v_cos(lanes_1_2_4_8_vec);
  return _ZGVbN2v_cos(x);
#endif
#else
  lanes_1_2_4_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_1_2_4_8; ++i) result[i] = cos(x[i]);
  return result;
#endif
}
static inline __attribute__((always_inline)) lanes_1_2_4_8_vec lanes_1_2_4_8_vec_pow(lanes_1_2_4_8_vec x, lanes_1_2_4_8_vec y) {
#if SCALY_WIDTH_1_2_4_8 > 1
#if !defined(__x86_64__) || !defined(__GLIBC__)
#error "vector_libm=glibc requires x86-64 glibc and -lmvec"
#endif
#if SCALY_WIDTH_1_2_4_8 == 8
#ifndef __AVX512F__
#error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
#endif
  extern lanes_1_2_4_8_vec _ZGVeN8vv_pow(lanes_1_2_4_8_vec, lanes_1_2_4_8_vec);
  return _ZGVeN8vv_pow(x, y);
#elif SCALY_WIDTH_1_2_4_8 == 4
#ifndef __AVX__
#error "vector_libm=glibc width 4 requires __AVX__ and -lmvec"
#endif
  extern lanes_1_2_4_8_vec _ZGVdN4vv_pow(lanes_1_2_4_8_vec, lanes_1_2_4_8_vec);
  return _ZGVdN4vv_pow(x, y);
#elif SCALY_WIDTH_1_2_4_8 == 2
#ifndef __SSE2__
#error "vector_libm=glibc width 2 requires __SSE2__ and -lmvec"
#endif
  extern lanes_1_2_4_8_vec _ZGVbN2vv_pow(lanes_1_2_4_8_vec, lanes_1_2_4_8_vec);
  return _ZGVbN2vv_pow(x, y);
#endif
#else
  lanes_1_2_4_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_1_2_4_8; ++i) result[i] = pow(x[i], y[i]);
  return result;
#endif
}
static inline __attribute__((always_inline)) lanes_1_2_4_8_vec lanes_1_2_4_8_vec_sin(lanes_1_2_4_8_vec x) {
#if SCALY_WIDTH_1_2_4_8 > 1
#if !defined(__x86_64__) || !defined(__GLIBC__)
#error "vector_libm=glibc requires x86-64 glibc and -lmvec"
#endif
#if SCALY_WIDTH_1_2_4_8 == 8
#ifndef __AVX512F__
#error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
#endif
  extern lanes_1_2_4_8_vec _ZGVeN8v_sin(lanes_1_2_4_8_vec);
  return _ZGVeN8v_sin(x);
#elif SCALY_WIDTH_1_2_4_8 == 4
#ifndef __AVX__
#error "vector_libm=glibc width 4 requires __AVX__ and -lmvec"
#endif
  extern lanes_1_2_4_8_vec _ZGVdN4v_sin(lanes_1_2_4_8_vec);
  return _ZGVdN4v_sin(x);
#elif SCALY_WIDTH_1_2_4_8 == 2
#ifndef __SSE2__
#error "vector_libm=glibc width 2 requires __SSE2__ and -lmvec"
#endif
  extern lanes_1_2_4_8_vec _ZGVbN2v_sin(lanes_1_2_4_8_vec);
  return _ZGVbN2v_sin(x);
#endif
#else
  lanes_1_2_4_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_1_2_4_8; ++i) result[i] = sin(x[i]);
  return result;
#endif
}
static inline __attribute__((always_inline)) lanes_1_2_4_8_vec lanes_1_2_4_8_vec_sqrt(lanes_1_2_4_8_vec x) {
  lanes_1_2_4_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_1_2_4_8; ++i) result[i] = sqrt(x[i]);
  return result;
}
#ifdef __cplusplus
}
#endif
#define SCALY_WIDTH_2_4_8_8 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 4 : 2) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 8 : SCALY_REGISTER_SLOTS == 32 ? 4 : 2))
typedef double lanes_2_4_8_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_2_4_8_8)));
typedef lanes_2_4_8_8_vec lanes_2_4_8_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_2_4_8_8_vec_st(double* p, lanes_2_4_8_8_vec v, long long n) {
  if (n == SCALY_WIDTH_2_4_8_8) *(lanes_2_4_8_8_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
#ifdef __cplusplus
extern "C" {
#endif
static inline __attribute__((always_inline)) lanes_2_4_8_8_vec lanes_2_4_8_8_vec_cos(lanes_2_4_8_8_vec x) {
#if SCALY_WIDTH_2_4_8_8 > 1
#if !defined(__x86_64__) || !defined(__GLIBC__)
#error "vector_libm=glibc requires x86-64 glibc and -lmvec"
#endif
#if SCALY_WIDTH_2_4_8_8 == 8
#ifndef __AVX512F__
#error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
#endif
  extern lanes_2_4_8_8_vec _ZGVeN8v_cos(lanes_2_4_8_8_vec);
  return _ZGVeN8v_cos(x);
#elif SCALY_WIDTH_2_4_8_8 == 4
#ifndef __AVX__
#error "vector_libm=glibc width 4 requires __AVX__ and -lmvec"
#endif
  extern lanes_2_4_8_8_vec _ZGVdN4v_cos(lanes_2_4_8_8_vec);
  return _ZGVdN4v_cos(x);
#elif SCALY_WIDTH_2_4_8_8 == 2
#ifndef __SSE2__
#error "vector_libm=glibc width 2 requires __SSE2__ and -lmvec"
#endif
  extern lanes_2_4_8_8_vec _ZGVbN2v_cos(lanes_2_4_8_8_vec);
  return _ZGVbN2v_cos(x);
#endif
#else
  lanes_2_4_8_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_2_4_8_8; ++i) result[i] = cos(x[i]);
  return result;
#endif
}
static inline __attribute__((always_inline)) lanes_2_4_8_8_vec lanes_2_4_8_8_vec_pow(lanes_2_4_8_8_vec x, lanes_2_4_8_8_vec y) {
#if SCALY_WIDTH_2_4_8_8 > 1
#if !defined(__x86_64__) || !defined(__GLIBC__)
#error "vector_libm=glibc requires x86-64 glibc and -lmvec"
#endif
#if SCALY_WIDTH_2_4_8_8 == 8
#ifndef __AVX512F__
#error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
#endif
  extern lanes_2_4_8_8_vec _ZGVeN8vv_pow(lanes_2_4_8_8_vec, lanes_2_4_8_8_vec);
  return _ZGVeN8vv_pow(x, y);
#elif SCALY_WIDTH_2_4_8_8 == 4
#ifndef __AVX__
#error "vector_libm=glibc width 4 requires __AVX__ and -lmvec"
#endif
  extern lanes_2_4_8_8_vec _ZGVdN4vv_pow(lanes_2_4_8_8_vec, lanes_2_4_8_8_vec);
  return _ZGVdN4vv_pow(x, y);
#elif SCALY_WIDTH_2_4_8_8 == 2
#ifndef __SSE2__
#error "vector_libm=glibc width 2 requires __SSE2__ and -lmvec"
#endif
  extern lanes_2_4_8_8_vec _ZGVbN2vv_pow(lanes_2_4_8_8_vec, lanes_2_4_8_8_vec);
  return _ZGVbN2vv_pow(x, y);
#endif
#else
  lanes_2_4_8_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_2_4_8_8; ++i) result[i] = pow(x[i], y[i]);
  return result;
#endif
}
static inline __attribute__((always_inline)) lanes_2_4_8_8_vec lanes_2_4_8_8_vec_sin(lanes_2_4_8_8_vec x) {
#if SCALY_WIDTH_2_4_8_8 > 1
#if !defined(__x86_64__) || !defined(__GLIBC__)
#error "vector_libm=glibc requires x86-64 glibc and -lmvec"
#endif
#if SCALY_WIDTH_2_4_8_8 == 8
#ifndef __AVX512F__
#error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
#endif
  extern lanes_2_4_8_8_vec _ZGVeN8v_sin(lanes_2_4_8_8_vec);
  return _ZGVeN8v_sin(x);
#elif SCALY_WIDTH_2_4_8_8 == 4
#ifndef __AVX__
#error "vector_libm=glibc width 4 requires __AVX__ and -lmvec"
#endif
  extern lanes_2_4_8_8_vec _ZGVdN4v_sin(lanes_2_4_8_8_vec);
  return _ZGVdN4v_sin(x);
#elif SCALY_WIDTH_2_4_8_8 == 2
#ifndef __SSE2__
#error "vector_libm=glibc width 2 requires __SSE2__ and -lmvec"
#endif
  extern lanes_2_4_8_8_vec _ZGVbN2v_sin(lanes_2_4_8_8_vec);
  return _ZGVbN2v_sin(x);
#endif
#else
  lanes_2_4_8_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_2_4_8_8; ++i) result[i] = sin(x[i]);
  return result;
#endif
}
static inline __attribute__((always_inline)) lanes_2_4_8_8_vec lanes_2_4_8_8_vec_sqrt(lanes_2_4_8_8_vec x) {
  lanes_2_4_8_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_2_4_8_8; ++i) result[i] = sqrt(x[i]);
  return result;
}
#ifdef __cplusplus
}
#endif
#define SCALY_WIDTH_1_1_2_8 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 2 : SCALY_REGISTER_SLOTS == 32 ? 1 : 1) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 8 : SCALY_REGISTER_SLOTS == 64 ? 2 : SCALY_REGISTER_SLOTS == 32 ? 1 : 1))
typedef double lanes_1_1_2_8_vec __attribute__((vector_size(8 * SCALY_WIDTH_1_1_2_8)));
typedef lanes_1_1_2_8_vec lanes_1_1_2_8_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_1_1_2_8_vec_st(double* p, lanes_1_1_2_8_vec v, long long n) {
  if (n == SCALY_WIDTH_1_1_2_8) *(lanes_1_1_2_8_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
#ifdef __cplusplus
extern "C" {
#endif
static inline __attribute__((always_inline)) lanes_1_1_2_8_vec lanes_1_1_2_8_vec_cos(lanes_1_1_2_8_vec x) {
#if SCALY_WIDTH_1_1_2_8 > 1
#if !defined(__x86_64__) || !defined(__GLIBC__)
#error "vector_libm=glibc requires x86-64 glibc and -lmvec"
#endif
#if SCALY_WIDTH_1_1_2_8 == 8
#ifndef __AVX512F__
#error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
#endif
  extern lanes_1_1_2_8_vec _ZGVeN8v_cos(lanes_1_1_2_8_vec);
  return _ZGVeN8v_cos(x);
#elif SCALY_WIDTH_1_1_2_8 == 4
#ifndef __AVX__
#error "vector_libm=glibc width 4 requires __AVX__ and -lmvec"
#endif
  extern lanes_1_1_2_8_vec _ZGVdN4v_cos(lanes_1_1_2_8_vec);
  return _ZGVdN4v_cos(x);
#elif SCALY_WIDTH_1_1_2_8 == 2
#ifndef __SSE2__
#error "vector_libm=glibc width 2 requires __SSE2__ and -lmvec"
#endif
  extern lanes_1_1_2_8_vec _ZGVbN2v_cos(lanes_1_1_2_8_vec);
  return _ZGVbN2v_cos(x);
#endif
#else
  lanes_1_1_2_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_1_1_2_8; ++i) result[i] = cos(x[i]);
  return result;
#endif
}
static inline __attribute__((always_inline)) lanes_1_1_2_8_vec lanes_1_1_2_8_vec_pow(lanes_1_1_2_8_vec x, lanes_1_1_2_8_vec y) {
#if SCALY_WIDTH_1_1_2_8 > 1
#if !defined(__x86_64__) || !defined(__GLIBC__)
#error "vector_libm=glibc requires x86-64 glibc and -lmvec"
#endif
#if SCALY_WIDTH_1_1_2_8 == 8
#ifndef __AVX512F__
#error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
#endif
  extern lanes_1_1_2_8_vec _ZGVeN8vv_pow(lanes_1_1_2_8_vec, lanes_1_1_2_8_vec);
  return _ZGVeN8vv_pow(x, y);
#elif SCALY_WIDTH_1_1_2_8 == 4
#ifndef __AVX__
#error "vector_libm=glibc width 4 requires __AVX__ and -lmvec"
#endif
  extern lanes_1_1_2_8_vec _ZGVdN4vv_pow(lanes_1_1_2_8_vec, lanes_1_1_2_8_vec);
  return _ZGVdN4vv_pow(x, y);
#elif SCALY_WIDTH_1_1_2_8 == 2
#ifndef __SSE2__
#error "vector_libm=glibc width 2 requires __SSE2__ and -lmvec"
#endif
  extern lanes_1_1_2_8_vec _ZGVbN2vv_pow(lanes_1_1_2_8_vec, lanes_1_1_2_8_vec);
  return _ZGVbN2vv_pow(x, y);
#endif
#else
  lanes_1_1_2_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_1_1_2_8; ++i) result[i] = pow(x[i], y[i]);
  return result;
#endif
}
static inline __attribute__((always_inline)) lanes_1_1_2_8_vec lanes_1_1_2_8_vec_sin(lanes_1_1_2_8_vec x) {
#if SCALY_WIDTH_1_1_2_8 > 1
#if !defined(__x86_64__) || !defined(__GLIBC__)
#error "vector_libm=glibc requires x86-64 glibc and -lmvec"
#endif
#if SCALY_WIDTH_1_1_2_8 == 8
#ifndef __AVX512F__
#error "vector_libm=glibc width 8 requires __AVX512F__ and -lmvec"
#endif
  extern lanes_1_1_2_8_vec _ZGVeN8v_sin(lanes_1_1_2_8_vec);
  return _ZGVeN8v_sin(x);
#elif SCALY_WIDTH_1_1_2_8 == 4
#ifndef __AVX__
#error "vector_libm=glibc width 4 requires __AVX__ and -lmvec"
#endif
  extern lanes_1_1_2_8_vec _ZGVdN4v_sin(lanes_1_1_2_8_vec);
  return _ZGVdN4v_sin(x);
#elif SCALY_WIDTH_1_1_2_8 == 2
#ifndef __SSE2__
#error "vector_libm=glibc width 2 requires __SSE2__ and -lmvec"
#endif
  extern lanes_1_1_2_8_vec _ZGVbN2v_sin(lanes_1_1_2_8_vec);
  return _ZGVbN2v_sin(x);
#endif
#else
  lanes_1_1_2_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_1_1_2_8; ++i) result[i] = sin(x[i]);
  return result;
#endif
}
static inline __attribute__((always_inline)) lanes_1_1_2_8_vec lanes_1_1_2_8_vec_sqrt(lanes_1_1_2_8_vec x) {
  lanes_1_1_2_8_vec result;
  for (int i = 0; i < SCALY_WIDTH_1_1_2_8; ++i) result[i] = sqrt(x[i]);
  return result;
}
#ifdef __cplusplus
}
#endif
#define SCALY_WIDTH_4_4_4_4 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4))
typedef double lanes_4_4_4_4_vec __attribute__((vector_size(8 * SCALY_WIDTH_4_4_4_4)));
typedef lanes_4_4_4_4_vec lanes_4_4_4_4_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_4_4_4_4_vec_st(double* p, lanes_4_4_4_4_vec v, long long n) {
  if (n == SCALY_WIDTH_4_4_4_4) *(lanes_4_4_4_4_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}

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
#ifndef SCALY_TYPES_ctdt_scaly_problem_N8_walls_hess_lower
#define SCALY_TYPES_ctdt_scaly_problem_N8_walls_hess_lower
typedef struct { SCALY_ALIGNAS(16) double data[76]; } ctdt_scaly_problem_N8_walls_hess_lower_u_s_t;
typedef struct { SCALY_ALIGNAS(16) double data[56]; } ctdt_scaly_problem_N8_walls_hess_lower_bar_x_t;
typedef struct { SCALY_ALIGNAS(16) double data[16]; } ctdt_scaly_problem_N8_walls_hess_lower_u_des_t;
typedef struct { SCALY_ALIGNAS(16) double data[35079]; } ctdt_scaly_problem_N8_walls_hess_lower_pw_t;
typedef struct { SCALY_ALIGNAS(16) double data[8]; } ctdt_scaly_problem_N8_walls_hess_lower_physics_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } ctdt_scaly_problem_N8_walls_hess_lower_dt_t;
typedef struct { SCALY_ALIGNAS(16) double data[1]; } ctdt_scaly_problem_N8_walls_hess_lower_lam_f_t;
typedef struct { SCALY_ALIGNAS(16) double data[60]; } ctdt_scaly_problem_N8_walls_hess_lower_lam_g_t;
typedef struct { SCALY_ALIGNAS(16) double data[136]; } ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_t;
typedef struct {
  SCALY_ALIGNAS(64) double f64[65824];
} ctdt_scaly_problem_N8_walls_hess_lower_workspace_t;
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const double* bar_x, const double* dt, const double* physics, const double* pw, const double* s1, double* s10, double* s11, double* s12, double* s13, double* s14, double* s15, double* s2, double* s3, double* s4, double* s5, double* s6, double* s7, double* s8, double* s9) {
  static const double k[2] = {0, 1};
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) ls[k_2] = dt[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + 0)];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec v = l;
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_2s[k_2] = physics[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + 2)];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec v_2 = l_2;
  double l_3s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_3s[k_2] = physics[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + 3)];
  lanes_8_8_8_8_vec l_3 = *(const lanes_8_8_8_8_vec_mem*)l_3s;
  lanes_8_8_8_8_vec v_3 = l_3;
  for (long long i_3 = 0; i_3 < 2; i_3 += 1) {
    double l_4s[SCALY_WIDTH_8_8_8_8];
    for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_4s[k_2] = k[i_3];
    lanes_8_8_8_8_vec l_4 = *(const lanes_8_8_8_8_vec_mem*)l_4s;
    *(lanes_8_8_8_8_vec_mem*)(&s4[(((i_3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((v * (l_4 * v_2)) / v_3);
  }
  for (long long i_4 = 0; i_4 < 2; i_4 += 1) {
    lanes_8_8_8_8_vec l_5 = *(const lanes_8_8_8_8_vec_mem*)(&s4[((i_4 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s3[(((((i_4 * 7) + 6) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_5;
  }
  for (long long i_5 = 0; i_5 < 2; i_5 += 1) {
    int64_t v_4 = (i_5 * 256);
    for (long long i_6 = 0; i_6 < 256; i_6 += 1) {
      lanes_8_8_8_8_vec b;
      for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b[k_2] = 0.0;
      lanes_8_8_8_8_vec acc = b;
      int64_t v_5 = (i_6 * 6);
      for (long long r = 0; r < 6; r += 1) {
        double l_6s[SCALY_WIDTH_8_8_8_8];
        for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_6s[k_2] = pw[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + ((v_5 + r) + 4))];
        lanes_8_8_8_8_vec l_6 = *(const lanes_8_8_8_8_vec_mem*)l_6s;
        double l_7s[SCALY_WIDTH_8_8_8_8];
        for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_7s[k_2] = k[((i_5 * ((int64_t)((4 <= r) ? ((r * -2) + 9) : 0))) + ((int64_t)((5 <= r) ? 1 : 0)))];
        lanes_8_8_8_8_vec l_7 = *(const lanes_8_8_8_8_vec_mem*)l_7s;
        acc = (acc + (l_6 * l_7));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s5[((((v_4 + i_6) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = acc;
    }
  }
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) v0[k_2] = (0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 2));
  int64_t v1[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) v1[k_2] = (0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 7));
  double l_8s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_8s[k_2] = bar_x[(v1[k_2] + 6)];
  lanes_8_8_8_8_vec l_8 = *(const lanes_8_8_8_8_vec_mem*)l_8s;
  lanes_8_8_8_8_vec v2 = l_8;
  int64_t v3[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) v3[k_2] = (0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0));
  double l_9s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_9s[k_2] = s1[(v0[k_2] + 0)];
  lanes_8_8_8_8_vec l_9 = *(const lanes_8_8_8_8_vec_mem*)l_9s;
  *(lanes_8_8_8_8_vec_mem*)(&s6[(((5 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_9;
  double l_10s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_10s[k_2] = s1[(v0[k_2] + 1)];
  lanes_8_8_8_8_vec l_10 = *(const lanes_8_8_8_8_vec_mem*)l_10s;
  *(lanes_8_8_8_8_vec_mem*)(&s6[(((4 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_10;
  double l_11s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_11s[k_2] = pw[(v3[k_2] + 3)];
  lanes_8_8_8_8_vec l_11 = *(const lanes_8_8_8_8_vec_mem*)l_11s;
  *(lanes_8_8_8_8_vec_mem*)(&s6[(((3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (v2 / l_11);
  double l_12s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_12s[k_2] = bar_x[(v1[k_2] + 5)];
  lanes_8_8_8_8_vec l_12 = *(const lanes_8_8_8_8_vec_mem*)l_12s;
  double l_13s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_13s[k_2] = pw[(v3[k_2] + 2)];
  lanes_8_8_8_8_vec l_13 = *(const lanes_8_8_8_8_vec_mem*)l_13s;
  *(lanes_8_8_8_8_vec_mem*)(&s6[(((2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_12 / l_13);
  double l_14s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_14s[k_2] = bar_x[(v1[k_2] + 4)];
  lanes_8_8_8_8_vec l_14 = *(const lanes_8_8_8_8_vec_mem*)l_14s;
  double l_15s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_15s[k_2] = pw[(v3[k_2] + 1)];
  lanes_8_8_8_8_vec l_15 = *(const lanes_8_8_8_8_vec_mem*)l_15s;
  *(lanes_8_8_8_8_vec_mem*)(&s6[(((1 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((l_14 - v2) / l_15);
  double l_16s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_16s[k_2] = bar_x[(v1[k_2] + 3)];
  lanes_8_8_8_8_vec l_16 = *(const lanes_8_8_8_8_vec_mem*)l_16s;
  double l_17s[SCALY_WIDTH_8_8_8_8];
  for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_17s[k_2] = pw[(v3[k_2] + 0)];
  lanes_8_8_8_8_vec l_17 = *(const lanes_8_8_8_8_vec_mem*)l_17s;
  *(lanes_8_8_8_8_vec_mem*)(&s6[(((0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_16 / l_17);
  for (long long i_7 = 0; i_7 < 256; i_7 += 1) {
    lanes_8_8_8_8_vec b_2;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_2[k_2] = 0.0;
    lanes_8_8_8_8_vec acc_2 = b_2;
    int64_t v_6 = (i_7 * 6);
    for (long long r_2 = 0; r_2 < 6; r_2 += 1) {
      double l_18s[SCALY_WIDTH_8_8_8_8];
      for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_18s[k_2] = pw[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + ((v_6 + r_2) + 4))];
      lanes_8_8_8_8_vec l_18 = *(const lanes_8_8_8_8_vec_mem*)l_18s;
      lanes_8_8_8_8_vec l_19 = *(const lanes_8_8_8_8_vec_mem*)(&s6[((r_2 * SCALY_WIDTH_8_8_8_8) + 0)]);
      acc_2 = (acc_2 + (l_18 * l_19));
    }
    double l_20s[SCALY_WIDTH_8_8_8_8];
    for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_20s[k_2] = pw[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + (i_7 + 1540))];
    lanes_8_8_8_8_vec l_20 = *(const lanes_8_8_8_8_vec_mem*)l_20s;
    *(lanes_8_8_8_8_vec_mem*)(&s7[(((i_7 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (acc_2 + l_20);
  }
  for (long long i_8 = 0; i_8 < 256; i_8 += 1) {
    lanes_8_8_8_8_vec l_21 = *(const lanes_8_8_8_8_vec_mem*)(&s7[((i_8 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec v4 = l_21;
    lanes_8_8_8_8_vec b_3;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_3[k_2] = 0.0001;
    *(lanes_8_8_8_8_vec_mem*)(&s8[(((i_8 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lanes_8_8_8_8_vec_sqrt(((v4 * v4) + b_3));
  }
  for (long long i_9 = 0; i_9 < 256; i_9 += 1) {
    int64_t v316[SCALY_WIDTH_8_8_8_8];
    for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) v316[k_2] = ((i_9 * SCALY_WIDTH_8_8_8_8) + k_2);
    lanes_8_8_8_8_vec b_4;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_4[k_2] = 0.5;
    lanes_8_8_8_8_vec l_22 = *(const lanes_8_8_8_8_vec_mem*)(&s8[v316[0]]);
    *(lanes_8_8_8_8_vec_mem*)(&s9[(v316[0]) + 0]) = (b_4 / l_22);
  }
  for (long long i_10 = 0; i_10 < 2; i_10 += 1) {
    int64_t v_7 = (i_10 * 256);
    for (long long i_11 = 0; i_11 < 256; i_11 += 1) {
      int64_t v5 = (v_7 + i_11);
      lanes_8_8_8_8_vec l_23 = *(const lanes_8_8_8_8_vec_mem*)(&s5[((v5 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lanes_8_8_8_8_vec v6 = l_23;
      int64_t v317[SCALY_WIDTH_8_8_8_8];
      for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) v317[k_2] = ((i_11 * SCALY_WIDTH_8_8_8_8) + k_2);
      lanes_8_8_8_8_vec b_5;
      for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_5[k_2] = 0.5;
      lanes_8_8_8_8_vec l_24 = *(const lanes_8_8_8_8_vec_mem*)(&s9[v317[0]]);
      lanes_8_8_8_8_vec b_6;
      for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_6[k_2] = 2.0;
      lanes_8_8_8_8_vec l_25 = *(const lanes_8_8_8_8_vec_mem*)(&s7[v317[0]]);
      *(lanes_8_8_8_8_vec_mem*)(&s10[(((v5 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_5 * (v6 + (l_24 * ((b_6 * l_25) * v6))));
    }
  }
  for (long long i_12 = 0; i_12 < 256; i_12 += 1) {
    int64_t v318[SCALY_WIDTH_8_8_8_8];
    for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) v318[k_2] = ((i_12 * SCALY_WIDTH_8_8_8_8) + k_2);
    lanes_8_8_8_8_vec b_7;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_7[k_2] = 0.5;
    lanes_8_8_8_8_vec l_26 = *(const lanes_8_8_8_8_vec_mem*)(&s7[v318[0]]);
    lanes_8_8_8_8_vec l_27 = *(const lanes_8_8_8_8_vec_mem*)(&s8[v318[0]]);
    *(lanes_8_8_8_8_vec_mem*)(&s11[(v318[0]) + 0]) = (b_7 * (l_26 + l_27));
  }
  for (long long i_13 = 0; i_13 < 128; i_13 += 1) {
    lanes_8_8_8_8_vec b_8;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_8[k_2] = 0.0;
    lanes_8_8_8_8_vec acc_3 = b_8;
    int64_t v_8 = (i_13 * 256);
    for (long long r_3 = 0; r_3 < 256; r_3 += 1) {
      double l_28s[SCALY_WIDTH_8_8_8_8];
      for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_28s[k_2] = pw[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + ((v_8 + r_3) + 1796))];
      lanes_8_8_8_8_vec l_28 = *(const lanes_8_8_8_8_vec_mem*)l_28s;
      lanes_8_8_8_8_vec l_29 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((r_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
      acc_3 = (acc_3 + (l_28 * l_29));
    }
    double l_30s[SCALY_WIDTH_8_8_8_8];
    for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_30s[k_2] = pw[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + (i_13 + 34564))];
    lanes_8_8_8_8_vec l_30 = *(const lanes_8_8_8_8_vec_mem*)l_30s;
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((i_13 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (acc_3 + l_30);
  }
  for (long long i_14 = 0; i_14 < 128; i_14 += 1) {
    lanes_8_8_8_8_vec l_31 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((i_14 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec v7 = l_31;
    lanes_8_8_8_8_vec b_9;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_9[k_2] = 0.5;
    lanes_8_8_8_8_vec b_10;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_10[k_2] = 0.0001;
    *(lanes_8_8_8_8_vec_mem*)(&s13[(((i_14 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_9 / lanes_8_8_8_8_vec_sqrt(((v7 * v7) + b_10)));
  }
  for (long long i_15 = 0; i_15 < 2; i_15 += 1) {
    int64_t v_9 = (i_15 * 128);
    int64_t v_11 = (i_15 * 256);
    for (long long i_16 = 0; i_16 < 128; i_16 += 1) {
      lanes_8_8_8_8_vec b_11;
      for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_11[k_2] = 0.0;
      lanes_8_8_8_8_vec acc_4 = b_11;
      int64_t v_10 = (i_16 * 256);
      for (long long r_4 = 0; r_4 < 256; r_4 += 1) {
        double l_32s[SCALY_WIDTH_8_8_8_8];
        for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_32s[k_2] = pw[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + ((v_10 + r_4) + 1796))];
        lanes_8_8_8_8_vec l_32 = *(const lanes_8_8_8_8_vec_mem*)l_32s;
        lanes_8_8_8_8_vec l_33 = *(const lanes_8_8_8_8_vec_mem*)(&s10[(((v_11 + r_4) * SCALY_WIDTH_8_8_8_8) + 0)]);
        acc_4 = (acc_4 + (l_32 * l_33));
      }
      int64_t v319[SCALY_WIDTH_8_8_8_8];
      for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) v319[k_2] = ((i_16 * SCALY_WIDTH_8_8_8_8) + k_2);
      lanes_8_8_8_8_vec b_12;
      for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_12[k_2] = 0.5;
      lanes_8_8_8_8_vec l_34 = *(const lanes_8_8_8_8_vec_mem*)(&s13[v319[0]]);
      lanes_8_8_8_8_vec b_13;
      for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_13[k_2] = 2.0;
      lanes_8_8_8_8_vec l_35 = *(const lanes_8_8_8_8_vec_mem*)(&s12[v319[0]]);
      *(lanes_8_8_8_8_vec_mem*)(&s14[((((v_9 + i_16) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_12 * (acc_4 + (l_34 * ((b_13 * l_35) * acc_4))));
    }
  }
  for (long long i_17 = 0; i_17 < 2; i_17 += 1) {
    int64_t v_12 = (i_17 * 3);
    int64_t v_14 = (i_17 * 128);
    for (long long i_18 = 0; i_18 < 3; i_18 += 1) {
      lanes_8_8_8_8_vec b_14;
      for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_14[k_2] = 0.0;
      lanes_8_8_8_8_vec acc_5 = b_14;
      int64_t v_13 = (i_18 * 128);
      for (long long r_5 = 0; r_5 < 128; r_5 += 1) {
        double l_36s[SCALY_WIDTH_8_8_8_8];
        for (long long k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) l_36s[k_2] = pw[((0 + (((i + k_2) < 7 ? (i + k_2) : 7) * 0)) + ((v_13 + r_5) + 34692))];
        lanes_8_8_8_8_vec l_36 = *(const lanes_8_8_8_8_vec_mem*)l_36s;
        lanes_8_8_8_8_vec l_37 = *(const lanes_8_8_8_8_vec_mem*)(&s14[(((v_14 + r_5) * SCALY_WIDTH_8_8_8_8) + 0)]);
        acc_5 = (acc_5 + (l_36 * l_37));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s15[((((v_12 + i_18) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = acc_5;
    }
  }
  for (long long i_19 = 0; i_19 < 2; i_19 += 1) {
    lanes_8_8_8_8_vec l_38 = *(const lanes_8_8_8_8_vec_mem*)(&s15[((((i_19 * 3) + 2) * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s3[(((((i_19 * 7) + 5) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_38;
  }
  for (long long i_20 = 0; i_20 < 2; i_20 += 1) {
    lanes_8_8_8_8_vec l_39 = *(const lanes_8_8_8_8_vec_mem*)(&s15[((((i_20 * 3) + 1) * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_40 = *(const lanes_8_8_8_8_vec_mem*)(&s4[((i_20 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s3[(((((i_20 * 7) + 4) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_39 + l_40);
  }
  for (long long i_21 = 0; i_21 < 2; i_21 += 1) {
    lanes_8_8_8_8_vec l_41 = *(const lanes_8_8_8_8_vec_mem*)(&s15[(((i_21 * 3) * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s3[(((((i_21 * 7) + 3) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_41;
  }
  for (long long i_22 = 0; i_22 < 2; i_22 += 1) {
    lanes_8_8_8_8_vec b_15;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_15[k_2] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s3[(((((i_22 * 7) + 2) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_15;
  }
  for (long long i_23 = 0; i_23 < 2; i_23 += 1) {
    lanes_8_8_8_8_vec b_16;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_16[k_2] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s3[(((((i_23 * 7) + 1) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_16;
  }
  for (long long i_24 = 0; i_24 < 2; i_24 += 1) {
    lanes_8_8_8_8_vec b_17;
    for (int k_2 = 0; k_2 < SCALY_WIDTH_8_8_8_8; ++k_2) b_17[k_2] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s3[((((i_24 * 7) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_17;
  }
  for (long long i_25 = 0; i_25 < 14; i_25 += 1) {
    int64_t v8 = (0 + i_25);
    lanes_8_8_8_8_vec l_42 = *(const lanes_8_8_8_8_vec_mem*)(&s3[((v8 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec r_6 = l_42;
    for (long long k_2 = 0; k_2 < n; ++k_2) s2[(((((i + k_2) < 7 ? (i + k_2) : 7) * 14) + v8)) + 0] = r_6[k_2];
  }
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, double* s0, int64_t v_17) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s0[(((v_17 + i) + 4)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, double* s0, int64_t v_20) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s0[(((v_20 + i) + 36)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_4(long long i, long long n, double* s0) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s0[((i + 480)) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_5(long long i, long long n, const double* pw, const double* s4, double* s5, double* s6, int64_t it_2) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec acc_6 = b;
  int64_t v_21[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v_21[k] = (((i + k) < 255 ? (i + k) : 255) * 6);
  for (long long i_39 = 0; i_39 < 6; i_39 += 1) {
    double ls[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = pw[((0 + (0 * it_2)) + ((v_21[k] + i_39) + 4))];
    lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
    *(lanes_8_8_8_8_vec_mem*)(&s6[(((i_39 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l;
  }
  for (long long r_6 = 0; r_6 < 6; r_6 += 1) {
    lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s6[((r_6 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_3s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_3s[k] = s4[r_6];
    lanes_8_8_8_8_vec l_3 = *(const lanes_8_8_8_8_vec_mem*)l_3s;
    acc_6 = (acc_6 + (l_2 * l_3));
  }
  lanes_8_8_8_8_vec l_4;
  if (n == SCALY_WIDTH_8_8_8_8) l_4 = *(const lanes_8_8_8_8_vec_mem*)(&pw[((0 + (0 * it_2)) + (i + 1540))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_4[k] = pw[((0 + (0 * it_2)) + (((i + k) < 255 ? (i + k) : 255) + 1540))];
  lanes_8_8_8_8_vec v9 = (acc_6 + l_4);
  lanes_8_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_2[k] = 0.5;
  lanes_8_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_3[k] = 0.0001;
  lanes_8_8_8_8_vec_st(&s5[(i) + 0], (b_2 * (v9 + lanes_8_8_8_8_vec_sqrt(((v9 * v9) + b_3)))), n);
}
static inline __attribute__((always_inline)) void lanes_6(long long i, long long n, const double* pw, const double* s5, double* s7, double* s8, int64_t it_2) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec acc_7 = b;
  int64_t v_22[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v_22[k] = (((i + k) < 127 ? (i + k) : 127) * 256);
  for (long long i_41 = 0; i_41 < 256; i_41 += 1) {
    double ls[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = pw[((0 + (0 * it_2)) + ((v_22[k] + i_41) + 1796))];
    lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
    *(lanes_8_8_8_8_vec_mem*)(&s8[(((i_41 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l;
  }
  for (long long r_7 = 0; r_7 < 256; r_7 += 1) {
    lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s8[((r_7 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_3s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_3s[k] = s5[r_7];
    lanes_8_8_8_8_vec l_3 = *(const lanes_8_8_8_8_vec_mem*)l_3s;
    acc_7 = (acc_7 + (l_2 * l_3));
  }
  lanes_8_8_8_8_vec l_4;
  if (n == SCALY_WIDTH_8_8_8_8) l_4 = *(const lanes_8_8_8_8_vec_mem*)(&pw[((0 + (0 * it_2)) + (i + 34564))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_4[k] = pw[((0 + (0 * it_2)) + (((i + k) < 127 ? (i + k) : 127) + 34564))];
  lanes_8_8_8_8_vec v10 = (acc_7 + l_4);
  lanes_8_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_2[k] = 0.5;
  lanes_8_8_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_3[k] = 0.0001;
  lanes_8_8_8_8_vec_st(&s7[(i) + 0], (b_2 * (v10 + lanes_8_8_8_8_vec_sqrt(((v10 * v10) + b_3)))), n);
}
static inline __attribute__((always_inline)) void lanes_7(long long i, long long n, double* s6) {
  lanes_4_4_4_4_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b[k] = 0.0;
  lanes_4_4_4_4_vec r = b;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 3 ? (i + k) : 3) * 7) + 6)) + 0] = r[k];
}
static inline __attribute__((always_inline)) void lanes_8(long long i, long long n, const double* physics, double* s10, double* s11, double* s12, double* s13, double* s14, double* s15, double* s16, double* s17, double* s18, double* s19, const double* s2, double* s20, double* s21, double* s22, double* s23, double* s24, double* s25, double* s26, double* s27, double* s28, double* s29, double* s30, double* s31, double* s32, double* s33, double* s34, double* s35, double* s36, double* s37, double* s38, double* s39, double* s40, double* s41, double* s42, double* s43, double* s44, double* s45, double* s46, double* s47, double* s48, double* s49, double* s50, double* s51, double* s52, double* s53, double* s54, double* s55, double* s56, double* s57, double* s58, double* s59, const double* s6, double* s60, double* s61, double* s62, double* s63, double* s64, double* s65, double* s66, double* s67, double* s68, double* s69, const double* s7, double* s70, double* s71, double* s72, double* s73, double* s74, double* s75, double* s76, double* s77, double* s78, double* s79, double* s8, double* s80, double* s81, double* s82, double* s83, double* s84, double* s85, double* s86, double* s9) {
  static const int64_t k_17[6] = {1, 0, 0, 0, 0, 0};
  static const double k_18[2] = {0, 1};
  static const int64_t k_19[6] = {0, 1, 0, 0, 0, 0};
  static const int64_t k_20[6] = {0, 0, 0, 0, 1, 0};
  static const int64_t k_21[6] = {0, 0, 0, 1, 0, 0};
  static const int64_t k_22[6] = {0, 0, 1, 0, 0, 0};
  static const int64_t k_23[6] = {0, 0, 0, 0, 1, 2};
  static const double k_24[3] = {0, 1, -1};
  static const int64_t k_25[6] = {0, 0, 0, 0, 0, 1};
  static const double k_26[2] = {-0.0, -1};
  for (long long i_61 = 0; i_61 < 6; i_61 += 1) {
    lanes_1_1_2_8_vec b;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_61 * 14) + 97) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b;
  }
  double ls[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) ls[k] = s7[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 0)];
  lanes_1_1_2_8_vec l = *(const lanes_1_1_2_8_vec_mem*)ls;
  lanes_1_1_2_8_vec v_48 = l;
  double l_2s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_2s[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 0)];
  lanes_1_1_2_8_vec l_2 = *(const lanes_1_1_2_8_vec_mem*)l_2s;
  lanes_1_1_2_8_vec v_49 = l_2;
  lanes_1_1_2_8_vec v_50 = (v_48 - v_49);
  lanes_1_1_2_8_vec v_51 = (v_50 * v_50);
  double l_3s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_3s[k] = s7[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 1)];
  lanes_1_1_2_8_vec l_3 = *(const lanes_1_1_2_8_vec_mem*)l_3s;
  lanes_1_1_2_8_vec v_52 = l_3;
  double l_4s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_4s[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 1)];
  lanes_1_1_2_8_vec l_4 = *(const lanes_1_1_2_8_vec_mem*)l_4s;
  lanes_1_1_2_8_vec v_53 = l_4;
  lanes_1_1_2_8_vec v_54 = (v_52 - v_53);
  lanes_1_1_2_8_vec v_55 = (v_54 * v_54);
  lanes_1_1_2_8_vec v_56 = (v_51 + v_55);
  lanes_1_1_2_8_vec v_57 = lanes_1_1_2_8_vec_sqrt(v_56);
  lanes_1_1_2_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_2[k] = 0.5;
  lanes_1_1_2_8_vec v_58 = (b_2 / v_57);
  lanes_1_1_2_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_3[k] = 2.0;
  lanes_1_1_2_8_vec v_59 = (b_3 * v_50);
  lanes_1_1_2_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_4[k] = 2.0;
  lanes_1_1_2_8_vec v_60 = (b_4 * v_54);
  for (long long i_62 = 0; i_62 < 6; i_62 += 1) {
    double l_5s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_5s[k] = k_18[k_17[i_62]];
    lanes_1_1_2_8_vec l_5 = *(const lanes_1_1_2_8_vec_mem*)l_5s;
    double l_6s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_6s[k] = k_18[k_19[i_62]];
    lanes_1_1_2_8_vec l_6 = *(const lanes_1_1_2_8_vec_mem*)l_6s;
    *(lanes_1_1_2_8_vec_mem*)(&s10[(((i_62 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_58 * ((v_59 * l_5) + (v_60 * l_6)));
  }
  lanes_1_1_2_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_5[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_61 = (v_57 - b_5);
  lanes_1_1_2_8_vec v_62 = (v_61 * v_61);
  lanes_1_1_2_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_6[k] = 0.0025000000000000005;
  lanes_1_1_2_8_vec v_63 = (v_62 + b_6);
  lanes_1_1_2_8_vec v_64 = lanes_1_1_2_8_vec_sqrt(v_63);
  lanes_1_1_2_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_7[k] = 0.5;
  lanes_1_1_2_8_vec v_65 = (b_7 / v_64);
  lanes_1_1_2_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_8[k] = 2.0;
  lanes_1_1_2_8_vec v_66 = (b_8 * v_61);
  for (long long i_63 = 0; i_63 < 6; i_63 += 1) {
    int64_t v321[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v321[k] = ((i_63 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_7 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v321[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s11[(v321[0]) + 0]) = (v_65 * (v_66 * l_7));
  }
  lanes_1_1_2_8_vec v_67 = (v_61 / v_64);
  for (long long i_64 = 0; i_64 < 6; i_64 += 1) {
    int64_t v322[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v322[k] = ((i_64 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_8 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v322[0]]);
    lanes_1_1_2_8_vec l_9 = *(const lanes_1_1_2_8_vec_mem*)(&s11[v322[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s12[(v322[0]) + 0]) = ((l_8 - (v_67 * l_9)) / v_64);
  }
  int64_t v122[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v122[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 0));
  double l_10s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_10s[k] = physics[(v122[k] + 0)];
  lanes_1_1_2_8_vec l_10 = *(const lanes_1_1_2_8_vec_mem*)l_10s;
  double l_11s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_11s[k] = physics[(v122[k] + 1)];
  lanes_1_1_2_8_vec l_11 = *(const lanes_1_1_2_8_vec_mem*)l_11s;
  *(lanes_1_1_2_8_vec_mem*)(&s13[(((0 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_10 + l_11);
  lanes_1_1_2_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_9[k] = -0.16449999999999998;
  lanes_1_1_2_8_vec v_68 = lanes_1_1_2_8_vec_pow(v_64, b_9);
  lanes_1_1_2_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_10[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec v_69 = (b_10 * v_68);
  for (long long i_65 = 0; i_65 < 6; i_65 += 1) {
    int64_t v323[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v323[k] = ((i_65 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec b_11;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_11[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec l_12 = *(const lanes_1_1_2_8_vec_mem*)(&s11[v323[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s14[(v323[0]) + 0]) = (b_11 * (v_69 * l_12));
  }
  lanes_1_1_2_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_12[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_70 = (v_57 + b_12);
  lanes_1_1_2_8_vec v_71 = (v_64 * v_70);
  lanes_1_1_2_8_vec v_72 = lanes_1_1_2_8_vec_sqrt(v_71);
  lanes_1_1_2_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_13[k] = 0.5;
  lanes_1_1_2_8_vec v_73 = (b_13 / v_72);
  for (long long i_66 = 0; i_66 < 6; i_66 += 1) {
    int64_t v324[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v324[k] = ((i_66 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_13 = *(const lanes_1_1_2_8_vec_mem*)(&s11[v324[0]]);
    lanes_1_1_2_8_vec l_14 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v324[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s15[(v324[0]) + 0]) = (v_73 * ((l_13 * v_70) + (v_64 * l_14)));
  }
  for (long long i_67 = 0; i_67 < 6; i_67 += 1) {
    int64_t v325[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v325[k] = ((i_67 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_15 = *(const lanes_1_1_2_8_vec_mem*)(&s15[v325[0]]);
    lanes_1_1_2_8_vec b_14;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_14[k] = 2.2799999999999998;
    *(lanes_1_1_2_8_vec_mem*)(&s16[(v325[0]) + 0]) = (l_15 / b_14);
  }
  double l_16s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_16s[k] = s7[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 4)];
  lanes_1_1_2_8_vec l_16 = *(const lanes_1_1_2_8_vec_mem*)l_16s;
  lanes_1_1_2_8_vec v_74 = l_16;
  lanes_1_1_2_8_vec v_75 = lanes_1_1_2_8_vec_sin(v_74);
  for (long long i_68 = 0; i_68 < 6; i_68 += 1) {
    double l_17s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_17s[k] = k_18[k_20[i_68]];
    lanes_1_1_2_8_vec l_17 = *(const lanes_1_1_2_8_vec_mem*)l_17s;
    *(lanes_1_1_2_8_vec_mem*)(&s17[(((i_68 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-(v_75 * l_17));
  }
  lanes_1_1_2_8_vec v_76 = lanes_1_1_2_8_vec_cos(v_74);
  double l_18s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_18s[k] = s7[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 3)];
  lanes_1_1_2_8_vec l_18 = *(const lanes_1_1_2_8_vec_mem*)l_18s;
  lanes_1_1_2_8_vec v_77 = l_18;
  for (long long i_69 = 0; i_69 < 6; i_69 += 1) {
    int64_t v326[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v326[k] = ((i_69 * SCALY_WIDTH_1_1_2_8) + k);
    double l_19s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_19s[k] = k_18[k_21[i_69]];
    lanes_1_1_2_8_vec l_19 = *(const lanes_1_1_2_8_vec_mem*)l_19s;
    lanes_1_1_2_8_vec l_20 = *(const lanes_1_1_2_8_vec_mem*)(&s17[v326[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s18[(v326[0]) + 0]) = ((l_19 * v_76) + (v_77 * l_20));
  }
  double l_21s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_21s[k] = s7[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 2)];
  lanes_1_1_2_8_vec l_21 = *(const lanes_1_1_2_8_vec_mem*)l_21s;
  lanes_1_1_2_8_vec v_78 = l_21;
  lanes_1_1_2_8_vec v_79 = lanes_1_1_2_8_vec_cos(v_78);
  for (long long i_70 = 0; i_70 < 6; i_70 += 1) {
    double l_22s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_22s[k] = k_18[k_22[i_70]];
    lanes_1_1_2_8_vec l_22 = *(const lanes_1_1_2_8_vec_mem*)l_22s;
    *(lanes_1_1_2_8_vec_mem*)(&s19[(((i_70 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_79 * l_22);
  }
  for (long long i_71 = 0; i_71 < 6; i_71 += 1) {
    double l_23s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_23s[k] = k_18[k_20[i_71]];
    lanes_1_1_2_8_vec l_23 = *(const lanes_1_1_2_8_vec_mem*)l_23s;
    *(lanes_1_1_2_8_vec_mem*)(&s20[(((i_71 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_76 * l_23);
  }
  double l_24s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_24s[k] = s7[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 5)];
  lanes_1_1_2_8_vec l_24 = *(const lanes_1_1_2_8_vec_mem*)l_24s;
  lanes_1_1_2_8_vec v_80 = l_24;
  lanes_1_1_2_8_vec v_81 = (v_74 - v_80);
  lanes_1_1_2_8_vec v_82 = lanes_1_1_2_8_vec_cos(v_81);
  for (long long i_72 = 0; i_72 < 6; i_72 += 1) {
    double l_25s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_25s[k] = k_24[k_23[i_72]];
    lanes_1_1_2_8_vec l_25 = *(const lanes_1_1_2_8_vec_mem*)l_25s;
    *(lanes_1_1_2_8_vec_mem*)(&s21[(((i_72 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_82 * l_25);
  }
  lanes_1_1_2_8_vec l_26 = *(const lanes_1_1_2_8_vec_mem*)(&s13[((0 * SCALY_WIDTH_1_1_2_8) + 0)]);
  lanes_1_1_2_8_vec v_83 = l_26;
  lanes_1_1_2_8_vec v_84 = lanes_1_1_2_8_vec_sin(v_80);
  for (long long i_73 = 0; i_73 < 6; i_73 += 1) {
    double l_27s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_27s[k] = k_18[k_25[i_73]];
    lanes_1_1_2_8_vec l_27 = *(const lanes_1_1_2_8_vec_mem*)l_27s;
    *(lanes_1_1_2_8_vec_mem*)(&s22[(((i_73 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-(v_83 * (v_84 * l_27)));
  }
  lanes_1_1_2_8_vec v_85 = lanes_1_1_2_8_vec_sin(v_81);
  lanes_1_1_2_8_vec v_86 = (v_77 * v_85);
  lanes_1_1_2_8_vec v_87 = lanes_1_1_2_8_vec_cos(v_80);
  lanes_1_1_2_8_vec v_88 = (v_83 * v_87);
  lanes_1_1_2_8_vec v_89 = (v_86 / v_88);
  for (long long i_74 = 0; i_74 < 6; i_74 += 1) {
    int64_t v327[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v327[k] = ((i_74 * SCALY_WIDTH_1_1_2_8) + k);
    double l_28s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_28s[k] = k_18[k_21[i_74]];
    lanes_1_1_2_8_vec l_28 = *(const lanes_1_1_2_8_vec_mem*)l_28s;
    lanes_1_1_2_8_vec l_29 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v327[0]]);
    lanes_1_1_2_8_vec l_30 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v327[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s23[(v327[0]) + 0]) = ((((l_28 * v_85) + (v_77 * l_29)) - (v_89 * l_30)) / v_88);
  }
  for (long long i_75 = 0; i_75 < 6; i_75 += 1) {
    int64_t v328[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v328[k] = ((i_75 * SCALY_WIDTH_1_1_2_8) + k);
    double l_31s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_31s[k] = k_18[k_21[i_75]];
    lanes_1_1_2_8_vec l_31 = *(const lanes_1_1_2_8_vec_mem*)l_31s;
    lanes_1_1_2_8_vec l_32 = *(const lanes_1_1_2_8_vec_mem*)(&s20[v328[0]]);
    double l_33s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_33s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_33 = *(const lanes_1_1_2_8_vec_mem*)l_33s;
    lanes_1_1_2_8_vec l_34 = *(const lanes_1_1_2_8_vec_mem*)(&s23[v328[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s24[(v328[0]) + 0]) = (((l_31 * v_75) + (v_77 * l_32)) - (l_33 * l_34));
  }
  lanes_1_1_2_8_vec v_90 = lanes_1_1_2_8_vec_sin(v_78);
  for (long long i_76 = 0; i_76 < 6; i_76 += 1) {
    double l_35s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_35s[k] = k_18[k_22[i_76]];
    lanes_1_1_2_8_vec l_35 = *(const lanes_1_1_2_8_vec_mem*)l_35s;
    *(lanes_1_1_2_8_vec_mem*)(&s25[(((i_76 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-(v_90 * l_35));
  }
  lanes_1_1_2_8_vec v_91 = (v_77 * v_76);
  lanes_1_1_2_8_vec v_92 = (v_77 * v_75);
  double l_36s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_36s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_1_2_8_vec l_36 = *(const lanes_1_1_2_8_vec_mem*)l_36s;
  lanes_1_1_2_8_vec v_93 = (l_36 * v_89);
  lanes_1_1_2_8_vec v_94 = (v_92 - v_93);
  for (long long i_77 = 0; i_77 < 6; i_77 += 1) {
    int64_t v329[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v329[k] = ((i_77 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_37 = *(const lanes_1_1_2_8_vec_mem*)(&s18[v329[0]]);
    lanes_1_1_2_8_vec l_38 = *(const lanes_1_1_2_8_vec_mem*)(&s19[v329[0]]);
    lanes_1_1_2_8_vec l_39 = *(const lanes_1_1_2_8_vec_mem*)(&s24[v329[0]]);
    lanes_1_1_2_8_vec l_40 = *(const lanes_1_1_2_8_vec_mem*)(&s25[v329[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s26[(v329[0]) + 0]) = (((l_37 * v_90) + (v_91 * l_38)) + ((l_39 * v_79) + (v_94 * l_40)));
  }
  for (long long i_78 = 0; i_78 < 6; i_78 += 1) {
    int64_t v330[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v330[k] = ((i_78 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_41 = *(const lanes_1_1_2_8_vec_mem*)(&s18[v330[0]]);
    lanes_1_1_2_8_vec l_42 = *(const lanes_1_1_2_8_vec_mem*)(&s25[v330[0]]);
    lanes_1_1_2_8_vec l_43 = *(const lanes_1_1_2_8_vec_mem*)(&s24[v330[0]]);
    lanes_1_1_2_8_vec l_44 = *(const lanes_1_1_2_8_vec_mem*)(&s19[v330[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s27[(v330[0]) + 0]) = (((l_41 * v_79) + (v_91 * l_42)) - ((l_43 * v_90) + (v_94 * l_44)));
  }
  lanes_1_1_2_8_vec v_95 = (v_91 * v_90);
  lanes_1_1_2_8_vec v_96 = (v_94 * v_79);
  lanes_1_1_2_8_vec v_97 = (v_95 + v_96);
  double l_45s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_45s[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 3)];
  lanes_1_1_2_8_vec l_45 = *(const lanes_1_1_2_8_vec_mem*)l_45s;
  lanes_1_1_2_8_vec v_98 = l_45;
  double l_46s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_46s[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 4)];
  lanes_1_1_2_8_vec l_46 = *(const lanes_1_1_2_8_vec_mem*)l_46s;
  lanes_1_1_2_8_vec v_99 = l_46;
  lanes_1_1_2_8_vec v_100 = lanes_1_1_2_8_vec_cos(v_99);
  lanes_1_1_2_8_vec v_101 = (v_98 * v_100);
  double l_47s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_47s[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 2)];
  lanes_1_1_2_8_vec l_47 = *(const lanes_1_1_2_8_vec_mem*)l_47s;
  lanes_1_1_2_8_vec v_102 = l_47;
  lanes_1_1_2_8_vec v_103 = lanes_1_1_2_8_vec_sin(v_102);
  lanes_1_1_2_8_vec v_104 = (v_101 * v_103);
  lanes_1_1_2_8_vec v_105 = lanes_1_1_2_8_vec_sin(v_99);
  lanes_1_1_2_8_vec v_106 = (v_98 * v_105);
  double l_48s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_48s[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 5)];
  lanes_1_1_2_8_vec l_48 = *(const lanes_1_1_2_8_vec_mem*)l_48s;
  lanes_1_1_2_8_vec v_107 = l_48;
  lanes_1_1_2_8_vec v_108 = (v_99 - v_107);
  lanes_1_1_2_8_vec v_109 = lanes_1_1_2_8_vec_sin(v_108);
  lanes_1_1_2_8_vec v_110 = (v_98 * v_109);
  lanes_1_1_2_8_vec v_111 = lanes_1_1_2_8_vec_cos(v_107);
  lanes_1_1_2_8_vec v_112 = (v_83 * v_111);
  lanes_1_1_2_8_vec v_113 = (v_110 / v_112);
  double l_49s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_49s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_1_2_8_vec l_49 = *(const lanes_1_1_2_8_vec_mem*)l_49s;
  lanes_1_1_2_8_vec v_114 = (l_49 * v_113);
  lanes_1_1_2_8_vec v_115 = (v_106 - v_114);
  lanes_1_1_2_8_vec v_116 = lanes_1_1_2_8_vec_cos(v_102);
  lanes_1_1_2_8_vec v_117 = (v_115 * v_116);
  lanes_1_1_2_8_vec v_118 = (v_104 + v_117);
  lanes_1_1_2_8_vec v_119 = (v_97 - v_118);
  lanes_1_1_2_8_vec v_120 = (v_91 * v_79);
  lanes_1_1_2_8_vec v_121 = (v_94 * v_90);
  lanes_1_1_2_8_vec v_122 = (v_120 - v_121);
  lanes_1_1_2_8_vec v_123 = (v_101 * v_116);
  lanes_1_1_2_8_vec v_124 = (v_115 * v_103);
  lanes_1_1_2_8_vec v_125 = (v_123 - v_124);
  lanes_1_1_2_8_vec v_126 = (v_122 - v_125);
  lanes_1_1_2_8_vec v_127 = (v_50 * v_119);
  lanes_1_1_2_8_vec v_128 = (v_54 * v_126);
  lanes_1_1_2_8_vec v_129 = (v_127 - v_128);
  lanes_1_1_2_8_vec v_130 = (v_129 / v_57);
  for (long long i_79 = 0; i_79 < 6; i_79 += 1) {
    int64_t v331[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v331[k] = ((i_79 * SCALY_WIDTH_1_1_2_8) + k);
    double l_50s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_50s[k] = k_18[k_17[i_79]];
    lanes_1_1_2_8_vec l_50 = *(const lanes_1_1_2_8_vec_mem*)l_50s;
    lanes_1_1_2_8_vec l_51 = *(const lanes_1_1_2_8_vec_mem*)(&s26[v331[0]]);
    double l_52s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_52s[k] = k_18[k_19[i_79]];
    lanes_1_1_2_8_vec l_52 = *(const lanes_1_1_2_8_vec_mem*)l_52s;
    lanes_1_1_2_8_vec l_53 = *(const lanes_1_1_2_8_vec_mem*)(&s27[v331[0]]);
    lanes_1_1_2_8_vec l_54 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v331[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s28[(v331[0]) + 0]) = (((((l_50 * v_119) + (v_50 * l_51)) - ((l_52 * v_126) + (v_54 * l_53))) - (v_130 * l_54)) / v_57);
  }
  lanes_1_1_2_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_15[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_131 = (v_72 / b_15);
  for (long long i_80 = 0; i_80 < 6; i_80 += 1) {
    int64_t v332[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v332[k] = ((i_80 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_55 = *(const lanes_1_1_2_8_vec_mem*)(&s16[v332[0]]);
    lanes_1_1_2_8_vec l_56 = *(const lanes_1_1_2_8_vec_mem*)(&s28[v332[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s29[(v332[0]) + 0]) = ((l_55 * v_130) + (v_131 * l_56));
  }
  lanes_1_1_2_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_16[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec v_132 = lanes_1_1_2_8_vec_pow(v_64, b_16);
  lanes_1_1_2_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_17[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec v_133 = (b_17 * v_132);
  lanes_1_1_2_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_18[k] = 4.0;
  lanes_1_1_2_8_vec v_134 = lanes_1_1_2_8_vec_pow(v_133, b_18);
  lanes_1_1_2_8_vec v_135 = (v_131 * v_130);
  lanes_1_1_2_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_19[k] = 4.0;
  lanes_1_1_2_8_vec v_136 = lanes_1_1_2_8_vec_pow(v_135, b_19);
  lanes_1_1_2_8_vec v_137 = (v_134 + v_136);
  lanes_1_1_2_8_vec v_138 = lanes_1_1_2_8_vec_sqrt(v_137);
  lanes_1_1_2_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_20[k] = 0.5;
  lanes_1_1_2_8_vec v_139 = (b_20 / v_138);
  lanes_1_1_2_8_vec v_140 = (v_133 * v_133);
  lanes_1_1_2_8_vec v_141 = (v_140 * v_133);
  lanes_1_1_2_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_21[k] = 4.0;
  lanes_1_1_2_8_vec v_142 = (b_21 * v_141);
  lanes_1_1_2_8_vec v_143 = (v_135 * v_135);
  lanes_1_1_2_8_vec v_144 = (v_143 * v_135);
  lanes_1_1_2_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_22[k] = 4.0;
  lanes_1_1_2_8_vec v_145 = (b_22 * v_144);
  for (long long i_81 = 0; i_81 < 6; i_81 += 1) {
    int64_t v333[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v333[k] = ((i_81 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_57 = *(const lanes_1_1_2_8_vec_mem*)(&s14[v333[0]]);
    lanes_1_1_2_8_vec l_58 = *(const lanes_1_1_2_8_vec_mem*)(&s29[v333[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s30[(v333[0]) + 0]) = (v_139 * ((v_142 * l_57) + (v_145 * l_58)));
  }
  lanes_1_1_2_8_vec l_59;
  if (n == SCALY_WIDTH_1_1_2_8) l_59 = *(const lanes_1_1_2_8_vec_mem*)(&s2[((0 + (i * 1)) + 0)]);
  else for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_59[k] = s2[((0 + (((i + k) < 27 ? (i + k) : 27) * 1)) + 0)];
  lanes_1_1_2_8_vec v_146 = l_59;
  lanes_1_1_2_8_vec v_147 = lanes_1_1_2_8_vec_sqrt(v_138);
  lanes_1_1_2_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_23[k] = 0.5;
  lanes_1_1_2_8_vec v_148 = (b_23 / v_147);
  lanes_1_1_2_8_vec v_149 = (v_146 * v_67);
  lanes_1_1_2_8_vec v_150 = (v_149 * v_148);
  for (long long i_82 = 0; i_82 < 6; i_82 += 1) {
    lanes_1_1_2_8_vec l_60 = *(const lanes_1_1_2_8_vec_mem*)(&s30[((i_82 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v123 = l_60;
    int64_t v334[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v334[k] = ((i_82 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_61 = *(const lanes_1_1_2_8_vec_mem*)(&s12[v334[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s31[(v334[0]) + 0]) = (((((v_146 * l_61) * v_148) - (v_149 * ((v_148 * (v_148 * v123)) / v_147))) * v_139) - (v_150 * ((v_139 * v123) / v_138)));
  }
  lanes_1_1_2_8_vec v_151 = (v_150 * v_139);
  lanes_1_1_2_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_24[k] = 2.0;
  lanes_1_1_2_8_vec v_152 = (b_24 * v_135);
  for (long long i_83 = 0; i_83 < 6; i_83 += 1) {
    lanes_1_1_2_8_vec l_62 = *(const lanes_1_1_2_8_vec_mem*)(&s29[((i_83 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v124 = l_62;
    int64_t v335[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v335[k] = ((i_83 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_63 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v335[0]]);
    lanes_1_1_2_8_vec b_25;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_25[k] = 4.0;
    *(lanes_1_1_2_8_vec_mem*)(&s32[(v335[0]) + 0]) = ((l_63 * v_145) + (v_151 * (b_25 * (((v_152 * v124) * v_135) + (v_143 * v124)))));
  }
  lanes_1_1_2_8_vec v_153 = (v_151 * v_145);
  for (long long i_84 = 0; i_84 < 6; i_84 += 1) {
    int64_t v336[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v336[k] = ((i_84 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_64 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v336[0]]);
    lanes_1_1_2_8_vec l_65 = *(const lanes_1_1_2_8_vec_mem*)(&s16[v336[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s33[(v336[0]) + 0]) = ((l_64 * v_131) + (v_153 * l_65));
  }
  lanes_1_1_2_8_vec v_154 = (v_153 * v_130);
  lanes_1_1_2_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_26[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_155 = (v_154 / b_26);
  lanes_1_1_2_8_vec v_156 = (v_155 * v_73);
  lanes_1_1_2_8_vec v_157 = (v_153 * v_131);
  lanes_1_1_2_8_vec v_158 = (v_157 * v_130);
  lanes_1_1_2_8_vec v_159 = (v_158 / v_57);
  lanes_1_1_2_8_vec v_160 = (v_146 * v_147);
  lanes_1_1_2_8_vec v_161 = (v_160 / v_64);
  lanes_1_1_2_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_27[k] = 2.0;
  lanes_1_1_2_8_vec v_162 = (b_27 * v_133);
  lanes_1_1_2_8_vec v_163 = (v_151 * v_142);
  lanes_1_1_2_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_28[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec v_164 = (v_163 * b_28);
  lanes_1_1_2_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_29[k] = -1.1644999999999999;
  lanes_1_1_2_8_vec v_165 = lanes_1_1_2_8_vec_pow(v_64, b_29);
  lanes_1_1_2_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_30[k] = -0.16449999999999998;
  lanes_1_1_2_8_vec v_166 = (b_30 * v_165);
  lanes_1_1_2_8_vec v_167 = (v_160 * v_67);
  lanes_1_1_2_8_vec v_168 = (v_167 / v_64);
  lanes_1_1_2_8_vec v_169 = (v_156 * v_70);
  lanes_1_1_2_8_vec v_170 = (v_164 * v_69);
  lanes_1_1_2_8_vec v_171 = (v_169 + v_170);
  lanes_1_1_2_8_vec v_172 = (v_171 - v_168);
  lanes_1_1_2_8_vec v_173 = (v_172 * v_65);
  lanes_1_1_2_8_vec v_174 = (v_50 * v_126);
  lanes_1_1_2_8_vec v_175 = (v_54 * v_119);
  lanes_1_1_2_8_vec v_176 = (v_174 + v_175);
  lanes_1_1_2_8_vec v_177 = (v_176 / v_57);
  lanes_1_1_2_8_vec v_178 = (v_146 * v_177);
  lanes_1_1_2_8_vec v_179 = (v_178 / v_57);
  lanes_1_1_2_8_vec v_180 = (v_156 * v_64);
  lanes_1_1_2_8_vec v_181 = (v_180 - v_159);
  lanes_1_1_2_8_vec v_182 = (v_173 * v_61);
  lanes_1_1_2_8_vec v_183 = (v_161 + v_182);
  lanes_1_1_2_8_vec v_184 = (v_183 + v_182);
  lanes_1_1_2_8_vec v_185 = (v_181 + v_184);
  lanes_1_1_2_8_vec v_186 = (v_185 - v_179);
  for (long long i_85 = 0; i_85 < 6; i_85 += 1) {
    lanes_1_1_2_8_vec l_66 = *(const lanes_1_1_2_8_vec_mem*)(&s28[((i_85 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v125 = l_66;
    int64_t v415[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v415[k] = ((i_85 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_67 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v415[0]]);
    lanes_1_1_2_8_vec b_31;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_31[k] = 2.2799999999999998;
    lanes_1_1_2_8_vec l_68 = *(const lanes_1_1_2_8_vec_mem*)(&s15[v415[0]]);
    lanes_1_1_2_8_vec v126 = (((((l_67 * v_130) + (v_153 * v125)) / b_31) * v_73) - (v_155 * ((v_73 * l_68) / v_72)));
    lanes_1_1_2_8_vec l_69 = *(const lanes_1_1_2_8_vec_mem*)(&s11[((i_85 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v127 = l_69;
    lanes_1_1_2_8_vec l_70 = *(const lanes_1_1_2_8_vec_mem*)(&s10[((i_85 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v128 = l_70;
    lanes_1_1_2_8_vec l_71 = *(const lanes_1_1_2_8_vec_mem*)(&s30[((i_85 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v129 = (v_146 * (v_148 * l_71));
    lanes_1_1_2_8_vec l_72 = *(const lanes_1_1_2_8_vec_mem*)(&s14[((i_85 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v130 = l_72;
    int64_t v416[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v416[k] = ((i_85 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_73 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v416[0]]);
    lanes_1_1_2_8_vec b_32;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_32[k] = 4.0;
    lanes_1_1_2_8_vec b_33;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_33[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec b_34;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_34[k] = 0.83550000000000002;
    lanes_1_1_2_8_vec l_74 = *(const lanes_1_1_2_8_vec_mem*)(&s12[v416[0]]);
    lanes_1_1_2_8_vec v131 = ((((((((v126 * v_70) + (v_156 * v128)) + (((((l_73 * v_142) + (v_151 * (b_32 * (((v_162 * v130) * v_133) + (v_140 * v130))))) * b_33) * v_69) + (v_164 * (b_34 * (v_166 * v127))))) - ((((v129 * v_67) + (v_160 * l_74)) - (v_168 * v127)) / v_64)) * v_65) - (v_172 * ((v_65 * v127) / v_64))) * v_61) + (v_173 * v128));
    int64_t v337[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v337[k] = ((i_85 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_75 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v337[0]]);
    double l_76s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_76s[k] = k_18[k_17[i_85]];
    lanes_1_1_2_8_vec l_76 = *(const lanes_1_1_2_8_vec_mem*)l_76s;
    lanes_1_1_2_8_vec l_77 = *(const lanes_1_1_2_8_vec_mem*)(&s27[v337[0]]);
    double l_78s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_78s[k] = k_18[k_19[i_85]];
    lanes_1_1_2_8_vec l_78 = *(const lanes_1_1_2_8_vec_mem*)l_78s;
    lanes_1_1_2_8_vec l_79 = *(const lanes_1_1_2_8_vec_mem*)(&s26[v337[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s34[(v337[0]) + 0]) = (((((((v126 * v_64) + (v_156 * v127)) - ((((l_75 * v_130) + (v_157 * v125)) - (v_159 * v128)) / v_57)) + ((((v129 - (v_161 * v127)) / v_64) + v131) + v131)) - (((v_146 * (((((l_76 * v_126) + (v_50 * l_77)) + ((l_78 * v_119) + (v_54 * l_79))) - (v_177 * v128)) / v_57)) - (v_179 * v128)) / v_57)) * v_58) - (v_186 * ((v_58 * v128) / v_57)));
  }
  lanes_1_1_2_8_vec v_187 = (v_157 / v_57);
  for (long long i_86 = 0; i_86 < 6; i_86 += 1) {
    int64_t v338[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v338[k] = ((i_86 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_80 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v338[0]]);
    lanes_1_1_2_8_vec l_81 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v338[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s35[(v338[0]) + 0]) = ((l_80 - (v_187 * l_81)) / v_57);
  }
  lanes_1_1_2_8_vec v_188 = (v_146 / v_57);
  for (long long i_87 = 0; i_87 < 6; i_87 += 1) {
    int64_t v339[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v339[k] = ((i_87 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_82 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v339[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s36[(v339[0]) + 0]) = ((v_188 * l_82) / v_57);
  }
  lanes_1_1_2_8_vec v_189 = (v_186 * v_58);
  for (long long i_88 = 0; i_88 < 6; i_88 += 1) {
    lanes_1_1_2_8_vec l_83 = *(const lanes_1_1_2_8_vec_mem*)(&s34[((i_88 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_84s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_84s[k] = k_18[k_19[i_88]];
    lanes_1_1_2_8_vec l_84 = *(const lanes_1_1_2_8_vec_mem*)l_84s;
    lanes_1_1_2_8_vec v132 = ((l_83 * v_54) + (v_189 * l_84));
    int64_t v340[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v340[k] = ((i_88 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_85 = *(const lanes_1_1_2_8_vec_mem*)(&s35[v340[0]]);
    lanes_1_1_2_8_vec l_86 = *(const lanes_1_1_2_8_vec_mem*)(&s27[v340[0]]);
    lanes_1_1_2_8_vec l_87 = *(const lanes_1_1_2_8_vec_mem*)(&s26[v340[0]]);
    lanes_1_1_2_8_vec l_88 = *(const lanes_1_1_2_8_vec_mem*)(&s36[v340[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s37[(v340[0]) + 0]) = (((v132 - ((l_85 * v_126) + (v_187 * l_86))) + v132) + ((v_188 * l_87) - (l_88 * v_119)));
  }
  for (long long i_89 = 0; i_89 < 6; i_89 += 1) {
    lanes_1_1_2_8_vec l_89 = *(const lanes_1_1_2_8_vec_mem*)(&s37[((i_89 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_89 * 14) + 92) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_89;
  }
  for (long long i_90 = 0; i_90 < 6; i_90 += 1) {
    int64_t v341[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v341[k] = ((i_90 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_90 = *(const lanes_1_1_2_8_vec_mem*)(&s35[v341[0]]);
    double l_91s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_91s[k] = k_18[k_17[i_90]];
    lanes_1_1_2_8_vec l_91 = *(const lanes_1_1_2_8_vec_mem*)l_91s;
    double l_92s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_92s[k] = k_18[k_19[i_90]];
    lanes_1_1_2_8_vec l_92 = *(const lanes_1_1_2_8_vec_mem*)l_92s;
    lanes_1_1_2_8_vec l_93 = *(const lanes_1_1_2_8_vec_mem*)(&s36[v341[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s38[(v341[0]) + 0]) = (((l_90 * v_50) + (v_187 * l_91)) + ((v_188 * l_92) - (l_93 * v_54)));
  }
  for (long long i_91 = 0; i_91 < 6; i_91 += 1) {
    int64_t v342[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v342[k] = ((i_91 * SCALY_WIDTH_1_1_2_8) + k);
    double l_94s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_94s[k] = k_18[k_17[i_91]];
    lanes_1_1_2_8_vec l_94 = *(const lanes_1_1_2_8_vec_mem*)l_94s;
    lanes_1_1_2_8_vec l_95 = *(const lanes_1_1_2_8_vec_mem*)(&s36[v342[0]]);
    lanes_1_1_2_8_vec l_96 = *(const lanes_1_1_2_8_vec_mem*)(&s35[v342[0]]);
    double l_97s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_97s[k] = k_18[k_19[i_91]];
    lanes_1_1_2_8_vec l_97 = *(const lanes_1_1_2_8_vec_mem*)l_97s;
    *(lanes_1_1_2_8_vec_mem*)(&s39[(v342[0]) + 0]) = (((v_188 * l_94) - (l_95 * v_50)) - ((l_96 * v_54) + (v_187 * l_97)));
  }
  lanes_1_1_2_8_vec v_190 = (v_187 * v_50);
  lanes_1_1_2_8_vec v_191 = (v_188 * v_54);
  lanes_1_1_2_8_vec v_192 = (v_190 + v_191);
  lanes_1_1_2_8_vec v_193 = (v_188 * v_50);
  lanes_1_1_2_8_vec v_194 = (v_187 * v_54);
  lanes_1_1_2_8_vec v_195 = (v_193 - v_194);
  for (long long i_92 = 0; i_92 < 6; i_92 += 1) {
    int64_t v343[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v343[k] = ((i_92 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_98 = *(const lanes_1_1_2_8_vec_mem*)(&s38[v343[0]]);
    lanes_1_1_2_8_vec l_99 = *(const lanes_1_1_2_8_vec_mem*)(&s25[v343[0]]);
    lanes_1_1_2_8_vec l_100 = *(const lanes_1_1_2_8_vec_mem*)(&s39[v343[0]]);
    lanes_1_1_2_8_vec l_101 = *(const lanes_1_1_2_8_vec_mem*)(&s19[v343[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s40[(v343[0]) + 0]) = (((l_98 * v_79) + (v_192 * l_99)) - ((l_100 * v_90) + (v_195 * l_101)));
  }
  lanes_1_1_2_8_vec v_196 = (v_192 * v_79);
  lanes_1_1_2_8_vec v_197 = (v_195 * v_90);
  lanes_1_1_2_8_vec v_198 = (v_196 - v_197);
  double l_102s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_102s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_1_2_8_vec l_102 = *(const lanes_1_1_2_8_vec_mem*)l_102s;
  lanes_1_1_2_8_vec v_199 = (v_198 * l_102);
  lanes_1_1_2_8_vec v_200 = (v_199 / v_88);
  for (long long i_93 = 0; i_93 < 6; i_93 += 1) {
    int64_t v344[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v344[k] = ((i_93 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_103 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v344[0]]);
    double l_104s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_104s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_104 = *(const lanes_1_1_2_8_vec_mem*)l_104s;
    lanes_1_1_2_8_vec l_105 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v344[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s41[(v344[0]) + 0]) = (((l_103 * l_104) - (v_200 * l_105)) / v_88);
  }
  lanes_1_1_2_8_vec v_201 = (v_200 * v_77);
  for (long long i_94 = 0; i_94 < 6; i_94 += 1) {
    int64_t v345[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v345[k] = ((i_94 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_106 = *(const lanes_1_1_2_8_vec_mem*)(&s41[v345[0]]);
    double l_107s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_107s[k] = k_18[k_21[i_94]];
    lanes_1_1_2_8_vec l_107 = *(const lanes_1_1_2_8_vec_mem*)l_107s;
    double l_108s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_108s[k] = k_24[k_23[i_94]];
    lanes_1_1_2_8_vec l_108 = *(const lanes_1_1_2_8_vec_mem*)l_108s;
    *(lanes_1_1_2_8_vec_mem*)(&s42[(v345[0]) + 0]) = ((((l_106 * v_77) + (v_200 * l_107)) * v_82) - (v_201 * (v_85 * l_108)));
  }
  lanes_1_1_2_8_vec v_202 = (v_199 * v_89);
  lanes_1_1_2_8_vec v_203 = (v_202 / v_88);
  lanes_1_1_2_8_vec v_204 = (v_203 * v_83);
  for (long long i_95 = 0; i_95 < 6; i_95 += 1) {
    int64_t v346[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v346[k] = ((i_95 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_109 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v346[0]]);
    lanes_1_1_2_8_vec l_110 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v346[0]]);
    double l_111s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_111s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_111 = *(const lanes_1_1_2_8_vec_mem*)l_111s;
    lanes_1_1_2_8_vec l_112 = *(const lanes_1_1_2_8_vec_mem*)(&s23[v346[0]]);
    lanes_1_1_2_8_vec l_113 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v346[0]]);
    double l_114s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_114s[k] = k_18[k_25[i_95]];
    lanes_1_1_2_8_vec l_114 = *(const lanes_1_1_2_8_vec_mem*)l_114s;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_95 * 14) + 96) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_109 - ((((((((l_110 * l_111) * v_89) + (v_199 * l_112)) - (v_203 * l_113)) / v_88) * v_83) * v_84) + (v_204 * (v_87 * l_114))));
  }
  lanes_1_1_2_8_vec v_205 = (v_192 * v_91);
  lanes_1_1_2_8_vec v_206 = (v_195 * v_94);
  lanes_1_1_2_8_vec v_207 = (v_205 - v_206);
  lanes_1_1_2_8_vec v_208 = (v_192 * v_94);
  lanes_1_1_2_8_vec v_209 = (v_195 * v_91);
  lanes_1_1_2_8_vec v_210 = (v_208 + v_209);
  for (long long i_96 = 0; i_96 < 6; i_96 += 1) {
    lanes_1_1_2_8_vec l_115 = *(const lanes_1_1_2_8_vec_mem*)(&s38[((i_96 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v133 = l_115;
    lanes_1_1_2_8_vec l_116 = *(const lanes_1_1_2_8_vec_mem*)(&s18[((i_96 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v134 = l_116;
    lanes_1_1_2_8_vec l_117 = *(const lanes_1_1_2_8_vec_mem*)(&s39[((i_96 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v135 = l_117;
    lanes_1_1_2_8_vec l_118 = *(const lanes_1_1_2_8_vec_mem*)(&s24[((i_96 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v136 = l_118;
    int64_t v347[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v347[k] = ((i_96 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_119 = *(const lanes_1_1_2_8_vec_mem*)(&s25[v347[0]]);
    lanes_1_1_2_8_vec l_120 = *(const lanes_1_1_2_8_vec_mem*)(&s19[v347[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_96 * 14) + 93) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v133 * v_91) + (v_192 * v134)) - ((v135 * v_94) + (v_195 * v136))) * v_79) + (v_207 * l_119)) - (((((v133 * v_94) + (v_192 * v136)) + ((v135 * v_91) + (v_195 * v134))) * v_90) + (v_210 * l_120)));
  }
  for (long long i_97 = 0; i_97 < 6; i_97 += 1) {
    int64_t v348[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v348[k] = ((i_97 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_121 = *(const lanes_1_1_2_8_vec_mem*)(&s38[v348[0]]);
    lanes_1_1_2_8_vec l_122 = *(const lanes_1_1_2_8_vec_mem*)(&s19[v348[0]]);
    lanes_1_1_2_8_vec l_123 = *(const lanes_1_1_2_8_vec_mem*)(&s39[v348[0]]);
    lanes_1_1_2_8_vec l_124 = *(const lanes_1_1_2_8_vec_mem*)(&s25[v348[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s43[(v348[0]) + 0]) = (((l_121 * v_90) + (v_192 * l_122)) + ((l_123 * v_79) + (v_195 * l_124)));
  }
  lanes_1_1_2_8_vec v_211 = (v_198 * v_77);
  lanes_1_1_2_8_vec v_212 = (v_192 * v_90);
  lanes_1_1_2_8_vec v_213 = (v_195 * v_79);
  lanes_1_1_2_8_vec v_214 = (v_212 + v_213);
  lanes_1_1_2_8_vec v_215 = (v_214 * v_77);
  for (long long i_98 = 0; i_98 < 6; i_98 += 1) {
    double l_125s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_125s[k] = k_18[k_21[i_98]];
    lanes_1_1_2_8_vec l_125 = *(const lanes_1_1_2_8_vec_mem*)l_125s;
    lanes_1_1_2_8_vec v137 = l_125;
    int64_t v349[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v349[k] = ((i_98 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_126 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v349[0]]);
    lanes_1_1_2_8_vec l_127 = *(const lanes_1_1_2_8_vec_mem*)(&s17[v349[0]]);
    lanes_1_1_2_8_vec l_128 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v349[0]]);
    lanes_1_1_2_8_vec l_129 = *(const lanes_1_1_2_8_vec_mem*)(&s43[v349[0]]);
    lanes_1_1_2_8_vec l_130 = *(const lanes_1_1_2_8_vec_mem*)(&s20[v349[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_98 * 14) + 95) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((l_126 * v_77) + (v_198 * v137)) * v_76) + (v_211 * l_127)) - l_128) - ((((l_129 * v_77) + (v_214 * v137)) * v_75) + (v_215 * l_130)));
  }
  for (long long i_99 = 0; i_99 < 6; i_99 += 1) {
    int64_t v350[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v350[k] = ((i_99 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_131 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v350[0]]);
    lanes_1_1_2_8_vec l_132 = *(const lanes_1_1_2_8_vec_mem*)(&s20[v350[0]]);
    lanes_1_1_2_8_vec l_133 = *(const lanes_1_1_2_8_vec_mem*)(&s41[v350[0]]);
    lanes_1_1_2_8_vec l_134 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v350[0]]);
    lanes_1_1_2_8_vec l_135 = *(const lanes_1_1_2_8_vec_mem*)(&s43[v350[0]]);
    lanes_1_1_2_8_vec l_136 = *(const lanes_1_1_2_8_vec_mem*)(&s17[v350[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_99 * 14) + 94) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((l_131 * v_75) + (v_198 * l_132)) - ((l_133 * v_85) + (v_200 * l_134))) + ((l_135 * v_76) + (v_214 * l_136)));
  }
  for (long long i_100 = 0; i_100 < 6; i_100 += 1) {
    lanes_1_1_2_8_vec l_137 = *(const lanes_1_1_2_8_vec_mem*)(&s34[((i_100 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_138s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_138s[k] = k_18[k_17[i_100]];
    lanes_1_1_2_8_vec l_138 = *(const lanes_1_1_2_8_vec_mem*)l_138s;
    lanes_1_1_2_8_vec v138 = ((l_137 * v_50) + (v_189 * l_138));
    int64_t v351[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v351[k] = ((i_100 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_139 = *(const lanes_1_1_2_8_vec_mem*)(&s35[v351[0]]);
    lanes_1_1_2_8_vec l_140 = *(const lanes_1_1_2_8_vec_mem*)(&s26[v351[0]]);
    lanes_1_1_2_8_vec l_141 = *(const lanes_1_1_2_8_vec_mem*)(&s27[v351[0]]);
    lanes_1_1_2_8_vec l_142 = *(const lanes_1_1_2_8_vec_mem*)(&s36[v351[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s44[(v351[0]) + 0]) = (((((l_139 * v_119) + (v_187 * l_140)) + v138) + v138) + ((v_188 * l_141) - (l_142 * v_126)));
  }
  for (long long i_101 = 0; i_101 < 6; i_101 += 1) {
    lanes_1_1_2_8_vec l_143 = *(const lanes_1_1_2_8_vec_mem*)(&s44[((i_101 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_101 * 14) + 91) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_143;
  }
  for (long long i_102 = 0; i_102 < 6; i_102 += 1) {
    lanes_1_1_2_8_vec b_35;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_35[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_102 * 14) + 90) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b_35;
  }
  for (long long i_103 = 0; i_103 < 6; i_103 += 1) {
    lanes_1_1_2_8_vec l_144 = *(const lanes_1_1_2_8_vec_mem*)(&s37[((i_103 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_103 * 14) + 85) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_144);
  }
  for (long long i_104 = 0; i_104 < 6; i_104 += 1) {
    int64_t v352[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v352[k] = ((i_104 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_145 = *(const lanes_1_1_2_8_vec_mem*)(&s39[v352[0]]);
    lanes_1_1_2_8_vec l_146 = *(const lanes_1_1_2_8_vec_mem*)(&s38[v352[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s45[(v352[0]) + 0]) = ((l_145 * v_103) - (l_146 * v_116));
  }
  for (long long i_105 = 0; i_105 < 6; i_105 += 1) {
    int64_t v353[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v353[k] = ((i_105 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_147 = *(const lanes_1_1_2_8_vec_mem*)(&s45[v353[0]]);
    double l_148s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_148s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_148 = *(const lanes_1_1_2_8_vec_mem*)l_148s;
    *(lanes_1_1_2_8_vec_mem*)(&s46[(v353[0]) + 0]) = ((l_147 * l_148) / v_112);
  }
  lanes_1_1_2_8_vec v_216 = lanes_1_1_2_8_vec_cos(v_108);
  for (long long i_106 = 0; i_106 < 6; i_106 += 1) {
    int64_t v354[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v354[k] = ((i_106 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_149 = *(const lanes_1_1_2_8_vec_mem*)(&s46[v354[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s47[(v354[0]) + 0]) = ((l_149 * v_98) * v_216);
  }
  lanes_1_1_2_8_vec v_217 = lanes_1_1_2_8_vec_sin(v_107);
  for (long long i_107 = 0; i_107 < 6; i_107 += 1) {
    int64_t v355[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v355[k] = ((i_107 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_150 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v355[0]]);
    lanes_1_1_2_8_vec l_151 = *(const lanes_1_1_2_8_vec_mem*)(&s45[v355[0]]);
    double l_152s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_152s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_152 = *(const lanes_1_1_2_8_vec_mem*)l_152s;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_107 * 14) + 89) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_150 - (((((l_151 * l_152) * v_113) / v_112) * v_83) * v_217));
  }
  for (long long i_108 = 0; i_108 < 6; i_108 += 1) {
    lanes_1_1_2_8_vec l_153 = *(const lanes_1_1_2_8_vec_mem*)(&s39[((i_108 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v139 = l_153;
    lanes_1_1_2_8_vec l_154 = *(const lanes_1_1_2_8_vec_mem*)(&s38[((i_108 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v140 = l_154;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_108 * 14) + 86) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((v139 * v_115) - (v140 * v_101)) * v_116) - (((-(v140 * v_115)) - (v139 * v_101)) * v_103));
  }
  for (long long i_109 = 0; i_109 < 6; i_109 += 1) {
    int64_t v356[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v356[k] = ((i_109 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_155 = *(const lanes_1_1_2_8_vec_mem*)(&s38[v356[0]]);
    lanes_1_1_2_8_vec l_156 = *(const lanes_1_1_2_8_vec_mem*)(&s39[v356[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s48[(v356[0]) + 0]) = ((-(l_155 * v_103)) - (l_156 * v_116));
  }
  for (long long i_110 = 0; i_110 < 6; i_110 += 1) {
    int64_t v357[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v357[k] = ((i_110 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_157 = *(const lanes_1_1_2_8_vec_mem*)(&s45[v357[0]]);
    lanes_1_1_2_8_vec l_158 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v357[0]]);
    lanes_1_1_2_8_vec l_159 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v357[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_110 * 14) + 88) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((l_157 * v_98) * v_100) - l_158) - ((l_159 * v_98) * v_105));
  }
  for (long long i_111 = 0; i_111 < 6; i_111 += 1) {
    int64_t v358[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v358[k] = ((i_111 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_160 = *(const lanes_1_1_2_8_vec_mem*)(&s45[v358[0]]);
    lanes_1_1_2_8_vec l_161 = *(const lanes_1_1_2_8_vec_mem*)(&s46[v358[0]]);
    lanes_1_1_2_8_vec l_162 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v358[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_111 * 14) + 87) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (((l_160 * v_105) - (l_161 * v_109)) + (l_162 * v_100));
  }
  for (long long i_112 = 0; i_112 < 6; i_112 += 1) {
    lanes_1_1_2_8_vec l_163 = *(const lanes_1_1_2_8_vec_mem*)(&s44[((i_112 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_112 * 14) + 84) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_163);
  }
  for (long long i_113 = 0; i_113 < 6; i_113 += 1) {
    lanes_1_1_2_8_vec b_36;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_36[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_113 * 14) + 13) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b_36;
  }
  for (long long i_114 = 0; i_114 < 6; i_114 += 1) {
    double l_164s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_164s[k] = k_26[k_17[i_114]];
    lanes_1_1_2_8_vec l_164 = *(const lanes_1_1_2_8_vec_mem*)l_164s;
    double l_165s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_165s[k] = k_26[k_19[i_114]];
    lanes_1_1_2_8_vec l_165 = *(const lanes_1_1_2_8_vec_mem*)l_165s;
    *(lanes_1_1_2_8_vec_mem*)(&s49[(((i_114 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_58 * ((v_59 * l_164) + (v_60 * l_165)));
  }
  for (long long i_115 = 0; i_115 < 6; i_115 += 1) {
    int64_t v359[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v359[k] = ((i_115 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_166 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v359[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s50[(v359[0]) + 0]) = (v_65 * (v_66 * l_166));
  }
  for (long long i_116 = 0; i_116 < 6; i_116 += 1) {
    int64_t v360[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v360[k] = ((i_116 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_167 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v360[0]]);
    lanes_1_1_2_8_vec l_168 = *(const lanes_1_1_2_8_vec_mem*)(&s50[v360[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s51[(v360[0]) + 0]) = ((l_167 - (v_67 * l_168)) / v_64);
  }
  for (long long i_117 = 0; i_117 < 6; i_117 += 1) {
    int64_t v361[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v361[k] = ((i_117 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec b_37;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_37[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec l_169 = *(const lanes_1_1_2_8_vec_mem*)(&s50[v361[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s52[(v361[0]) + 0]) = (b_37 * (v_69 * l_169));
  }
  for (long long i_118 = 0; i_118 < 6; i_118 += 1) {
    int64_t v362[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v362[k] = ((i_118 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_170 = *(const lanes_1_1_2_8_vec_mem*)(&s50[v362[0]]);
    lanes_1_1_2_8_vec l_171 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v362[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s53[(v362[0]) + 0]) = (v_73 * ((l_170 * v_70) + (v_64 * l_171)));
  }
  for (long long i_119 = 0; i_119 < 6; i_119 += 1) {
    int64_t v363[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v363[k] = ((i_119 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_172 = *(const lanes_1_1_2_8_vec_mem*)(&s53[v363[0]]);
    lanes_1_1_2_8_vec b_38;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_38[k] = 2.2799999999999998;
    *(lanes_1_1_2_8_vec_mem*)(&s54[(v363[0]) + 0]) = (l_172 / b_38);
  }
  for (long long i_120 = 0; i_120 < 6; i_120 += 1) {
    double l_173s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_173s[k] = k_18[k_20[i_120]];
    lanes_1_1_2_8_vec l_173 = *(const lanes_1_1_2_8_vec_mem*)l_173s;
    *(lanes_1_1_2_8_vec_mem*)(&s55[(((i_120 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-(v_105 * l_173));
  }
  for (long long i_121 = 0; i_121 < 6; i_121 += 1) {
    int64_t v364[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v364[k] = ((i_121 * SCALY_WIDTH_1_1_2_8) + k);
    double l_174s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_174s[k] = k_18[k_21[i_121]];
    lanes_1_1_2_8_vec l_174 = *(const lanes_1_1_2_8_vec_mem*)l_174s;
    lanes_1_1_2_8_vec l_175 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v364[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s56[(v364[0]) + 0]) = ((l_174 * v_100) + (v_98 * l_175));
  }
  for (long long i_122 = 0; i_122 < 6; i_122 += 1) {
    double l_176s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_176s[k] = k_18[k_22[i_122]];
    lanes_1_1_2_8_vec l_176 = *(const lanes_1_1_2_8_vec_mem*)l_176s;
    *(lanes_1_1_2_8_vec_mem*)(&s57[(((i_122 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_116 * l_176);
  }
  for (long long i_123 = 0; i_123 < 6; i_123 += 1) {
    double l_177s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_177s[k] = k_18[k_20[i_123]];
    lanes_1_1_2_8_vec l_177 = *(const lanes_1_1_2_8_vec_mem*)l_177s;
    *(lanes_1_1_2_8_vec_mem*)(&s58[(((i_123 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_100 * l_177);
  }
  for (long long i_124 = 0; i_124 < 6; i_124 += 1) {
    double l_178s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_178s[k] = k_24[k_23[i_124]];
    lanes_1_1_2_8_vec l_178 = *(const lanes_1_1_2_8_vec_mem*)l_178s;
    *(lanes_1_1_2_8_vec_mem*)(&s59[(((i_124 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_216 * l_178);
  }
  for (long long i_125 = 0; i_125 < 6; i_125 += 1) {
    double l_179s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_179s[k] = k_18[k_25[i_125]];
    lanes_1_1_2_8_vec l_179 = *(const lanes_1_1_2_8_vec_mem*)l_179s;
    *(lanes_1_1_2_8_vec_mem*)(&s60[(((i_125 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-(v_83 * (v_217 * l_179)));
  }
  for (long long i_126 = 0; i_126 < 6; i_126 += 1) {
    int64_t v365[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v365[k] = ((i_126 * SCALY_WIDTH_1_1_2_8) + k);
    double l_180s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_180s[k] = k_18[k_21[i_126]];
    lanes_1_1_2_8_vec l_180 = *(const lanes_1_1_2_8_vec_mem*)l_180s;
    lanes_1_1_2_8_vec l_181 = *(const lanes_1_1_2_8_vec_mem*)(&s59[v365[0]]);
    lanes_1_1_2_8_vec l_182 = *(const lanes_1_1_2_8_vec_mem*)(&s60[v365[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s61[(v365[0]) + 0]) = ((((l_180 * v_109) + (v_98 * l_181)) - (v_113 * l_182)) / v_112);
  }
  for (long long i_127 = 0; i_127 < 6; i_127 += 1) {
    int64_t v366[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v366[k] = ((i_127 * SCALY_WIDTH_1_1_2_8) + k);
    double l_183s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_183s[k] = k_18[k_21[i_127]];
    lanes_1_1_2_8_vec l_183 = *(const lanes_1_1_2_8_vec_mem*)l_183s;
    lanes_1_1_2_8_vec l_184 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v366[0]]);
    double l_185s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_185s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_185 = *(const lanes_1_1_2_8_vec_mem*)l_185s;
    lanes_1_1_2_8_vec l_186 = *(const lanes_1_1_2_8_vec_mem*)(&s61[v366[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s62[(v366[0]) + 0]) = (((l_183 * v_105) + (v_98 * l_184)) - (l_185 * l_186));
  }
  for (long long i_128 = 0; i_128 < 6; i_128 += 1) {
    double l_187s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_187s[k] = k_18[k_22[i_128]];
    lanes_1_1_2_8_vec l_187 = *(const lanes_1_1_2_8_vec_mem*)l_187s;
    *(lanes_1_1_2_8_vec_mem*)(&s63[(((i_128 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-(v_103 * l_187));
  }
  for (long long i_129 = 0; i_129 < 6; i_129 += 1) {
    int64_t v367[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v367[k] = ((i_129 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_188 = *(const lanes_1_1_2_8_vec_mem*)(&s56[v367[0]]);
    lanes_1_1_2_8_vec l_189 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v367[0]]);
    lanes_1_1_2_8_vec l_190 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v367[0]]);
    lanes_1_1_2_8_vec l_191 = *(const lanes_1_1_2_8_vec_mem*)(&s63[v367[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s64[(v367[0]) + 0]) = (((l_188 * v_103) + (v_101 * l_189)) + ((l_190 * v_116) + (v_115 * l_191)));
  }
  for (long long i_130 = 0; i_130 < 6; i_130 += 1) {
    int64_t v368[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v368[k] = ((i_130 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_192 = *(const lanes_1_1_2_8_vec_mem*)(&s56[v368[0]]);
    lanes_1_1_2_8_vec l_193 = *(const lanes_1_1_2_8_vec_mem*)(&s63[v368[0]]);
    lanes_1_1_2_8_vec l_194 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v368[0]]);
    lanes_1_1_2_8_vec l_195 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v368[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s65[(v368[0]) + 0]) = (((l_192 * v_116) + (v_101 * l_193)) - ((l_194 * v_103) + (v_115 * l_195)));
  }
  for (long long i_131 = 0; i_131 < 6; i_131 += 1) {
    int64_t v369[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v369[k] = ((i_131 * SCALY_WIDTH_1_1_2_8) + k);
    double l_196s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_196s[k] = k_26[k_17[i_131]];
    lanes_1_1_2_8_vec l_196 = *(const lanes_1_1_2_8_vec_mem*)l_196s;
    lanes_1_1_2_8_vec l_197 = *(const lanes_1_1_2_8_vec_mem*)(&s64[v369[0]]);
    double l_198s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_198s[k] = k_26[k_19[i_131]];
    lanes_1_1_2_8_vec l_198 = *(const lanes_1_1_2_8_vec_mem*)l_198s;
    lanes_1_1_2_8_vec l_199 = *(const lanes_1_1_2_8_vec_mem*)(&s65[v369[0]]);
    lanes_1_1_2_8_vec l_200 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v369[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s66[(v369[0]) + 0]) = (((((l_196 * v_119) - (v_50 * l_197)) - ((l_198 * v_126) - (v_54 * l_199))) - (v_130 * l_200)) / v_57);
  }
  for (long long i_132 = 0; i_132 < 6; i_132 += 1) {
    int64_t v370[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v370[k] = ((i_132 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_201 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v370[0]]);
    lanes_1_1_2_8_vec l_202 = *(const lanes_1_1_2_8_vec_mem*)(&s66[v370[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s67[(v370[0]) + 0]) = ((l_201 * v_130) + (v_131 * l_202));
  }
  for (long long i_133 = 0; i_133 < 6; i_133 += 1) {
    int64_t v371[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v371[k] = ((i_133 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_203 = *(const lanes_1_1_2_8_vec_mem*)(&s52[v371[0]]);
    lanes_1_1_2_8_vec l_204 = *(const lanes_1_1_2_8_vec_mem*)(&s67[v371[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s68[(v371[0]) + 0]) = (v_139 * ((v_142 * l_203) + (v_145 * l_204)));
  }
  for (long long i_134 = 0; i_134 < 6; i_134 += 1) {
    lanes_1_1_2_8_vec l_205 = *(const lanes_1_1_2_8_vec_mem*)(&s68[((i_134 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v141 = l_205;
    int64_t v372[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v372[k] = ((i_134 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_206 = *(const lanes_1_1_2_8_vec_mem*)(&s51[v372[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s69[(v372[0]) + 0]) = (((((v_146 * l_206) * v_148) - (v_149 * ((v_148 * (v_148 * v141)) / v_147))) * v_139) - (v_150 * ((v_139 * v141) / v_138)));
  }
  for (long long i_135 = 0; i_135 < 6; i_135 += 1) {
    lanes_1_1_2_8_vec l_207 = *(const lanes_1_1_2_8_vec_mem*)(&s67[((i_135 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v142 = l_207;
    int64_t v373[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v373[k] = ((i_135 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_208 = *(const lanes_1_1_2_8_vec_mem*)(&s69[v373[0]]);
    lanes_1_1_2_8_vec b_39;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_39[k] = 4.0;
    *(lanes_1_1_2_8_vec_mem*)(&s70[(v373[0]) + 0]) = ((l_208 * v_145) + (v_151 * (b_39 * (((v_152 * v142) * v_135) + (v_143 * v142)))));
  }
  for (long long i_136 = 0; i_136 < 6; i_136 += 1) {
    int64_t v374[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v374[k] = ((i_136 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_209 = *(const lanes_1_1_2_8_vec_mem*)(&s70[v374[0]]);
    lanes_1_1_2_8_vec l_210 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v374[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s71[(v374[0]) + 0]) = ((l_209 * v_131) + (v_153 * l_210));
  }
  for (long long i_137 = 0; i_137 < 6; i_137 += 1) {
    lanes_1_1_2_8_vec l_211 = *(const lanes_1_1_2_8_vec_mem*)(&s66[((i_137 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v143 = l_211;
    int64_t v417[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v417[k] = ((i_137 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_212 = *(const lanes_1_1_2_8_vec_mem*)(&s70[v417[0]]);
    lanes_1_1_2_8_vec b_40;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_40[k] = 2.2799999999999998;
    lanes_1_1_2_8_vec l_213 = *(const lanes_1_1_2_8_vec_mem*)(&s53[v417[0]]);
    lanes_1_1_2_8_vec v144 = (((((l_212 * v_130) + (v_153 * v143)) / b_40) * v_73) - (v_155 * ((v_73 * l_213) / v_72)));
    lanes_1_1_2_8_vec l_214 = *(const lanes_1_1_2_8_vec_mem*)(&s50[((i_137 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v145 = l_214;
    lanes_1_1_2_8_vec l_215 = *(const lanes_1_1_2_8_vec_mem*)(&s49[((i_137 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v146 = l_215;
    lanes_1_1_2_8_vec l_216 = *(const lanes_1_1_2_8_vec_mem*)(&s68[((i_137 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v147 = (v_146 * (v_148 * l_216));
    lanes_1_1_2_8_vec l_217 = *(const lanes_1_1_2_8_vec_mem*)(&s52[((i_137 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v148 = l_217;
    int64_t v418[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v418[k] = ((i_137 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_218 = *(const lanes_1_1_2_8_vec_mem*)(&s69[v418[0]]);
    lanes_1_1_2_8_vec b_41;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_41[k] = 4.0;
    lanes_1_1_2_8_vec b_42;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_42[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec b_43;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_43[k] = 0.83550000000000002;
    lanes_1_1_2_8_vec l_219 = *(const lanes_1_1_2_8_vec_mem*)(&s51[v418[0]]);
    lanes_1_1_2_8_vec v149 = ((((((((v144 * v_70) + (v_156 * v146)) + (((((l_218 * v_142) + (v_151 * (b_41 * (((v_162 * v148) * v_133) + (v_140 * v148))))) * b_42) * v_69) + (v_164 * (b_43 * (v_166 * v145))))) - ((((v147 * v_67) + (v_160 * l_219)) - (v_168 * v145)) / v_64)) * v_65) - (v_172 * ((v_65 * v145) / v_64))) * v_61) + (v_173 * v146));
    int64_t v375[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v375[k] = ((i_137 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_220 = *(const lanes_1_1_2_8_vec_mem*)(&s71[v375[0]]);
    double l_221s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_221s[k] = k_26[k_17[i_137]];
    lanes_1_1_2_8_vec l_221 = *(const lanes_1_1_2_8_vec_mem*)l_221s;
    lanes_1_1_2_8_vec l_222 = *(const lanes_1_1_2_8_vec_mem*)(&s65[v375[0]]);
    double l_223s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_223s[k] = k_26[k_19[i_137]];
    lanes_1_1_2_8_vec l_223 = *(const lanes_1_1_2_8_vec_mem*)l_223s;
    lanes_1_1_2_8_vec l_224 = *(const lanes_1_1_2_8_vec_mem*)(&s64[v375[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s72[(v375[0]) + 0]) = (((((((v144 * v_64) + (v_156 * v145)) - ((((l_220 * v_130) + (v_157 * v143)) - (v_159 * v146)) / v_57)) + ((((v147 - (v_161 * v145)) / v_64) + v149) + v149)) - (((v_146 * (((((l_221 * v_126) - (v_50 * l_222)) + ((l_223 * v_119) - (v_54 * l_224))) - (v_177 * v146)) / v_57)) - (v_179 * v146)) / v_57)) * v_58) - (v_186 * ((v_58 * v146) / v_57)));
  }
  for (long long i_138 = 0; i_138 < 6; i_138 += 1) {
    int64_t v376[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v376[k] = ((i_138 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_225 = *(const lanes_1_1_2_8_vec_mem*)(&s71[v376[0]]);
    lanes_1_1_2_8_vec l_226 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v376[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s73[(v376[0]) + 0]) = ((l_225 - (v_187 * l_226)) / v_57);
  }
  for (long long i_139 = 0; i_139 < 6; i_139 += 1) {
    int64_t v377[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v377[k] = ((i_139 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_227 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v377[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s74[(v377[0]) + 0]) = ((v_188 * l_227) / v_57);
  }
  for (long long i_140 = 0; i_140 < 6; i_140 += 1) {
    lanes_1_1_2_8_vec l_228 = *(const lanes_1_1_2_8_vec_mem*)(&s72[((i_140 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_229s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_229s[k] = k_26[k_19[i_140]];
    lanes_1_1_2_8_vec l_229 = *(const lanes_1_1_2_8_vec_mem*)l_229s;
    lanes_1_1_2_8_vec v150 = ((l_228 * v_54) + (v_189 * l_229));
    int64_t v378[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v378[k] = ((i_140 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_230 = *(const lanes_1_1_2_8_vec_mem*)(&s73[v378[0]]);
    lanes_1_1_2_8_vec l_231 = *(const lanes_1_1_2_8_vec_mem*)(&s65[v378[0]]);
    lanes_1_1_2_8_vec l_232 = *(const lanes_1_1_2_8_vec_mem*)(&s74[v378[0]]);
    lanes_1_1_2_8_vec l_233 = *(const lanes_1_1_2_8_vec_mem*)(&s64[v378[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s75[(v378[0]) + 0]) = (((v150 - ((l_230 * v_126) - (v_187 * l_231))) + v150) + ((-(l_232 * v_119)) - (v_188 * l_233)));
  }
  for (long long i_141 = 0; i_141 < 6; i_141 += 1) {
    lanes_1_1_2_8_vec l_234 = *(const lanes_1_1_2_8_vec_mem*)(&s75[((i_141 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_141 * 14) + 8) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_234;
  }
  for (long long i_142 = 0; i_142 < 6; i_142 += 1) {
    int64_t v379[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v379[k] = ((i_142 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_235 = *(const lanes_1_1_2_8_vec_mem*)(&s73[v379[0]]);
    double l_236s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_236s[k] = k_26[k_17[i_142]];
    lanes_1_1_2_8_vec l_236 = *(const lanes_1_1_2_8_vec_mem*)l_236s;
    double l_237s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_237s[k] = k_26[k_19[i_142]];
    lanes_1_1_2_8_vec l_237 = *(const lanes_1_1_2_8_vec_mem*)l_237s;
    lanes_1_1_2_8_vec l_238 = *(const lanes_1_1_2_8_vec_mem*)(&s74[v379[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s76[(v379[0]) + 0]) = (((l_235 * v_50) + (v_187 * l_236)) + ((v_188 * l_237) - (l_238 * v_54)));
  }
  for (long long i_143 = 0; i_143 < 6; i_143 += 1) {
    int64_t v380[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v380[k] = ((i_143 * SCALY_WIDTH_1_1_2_8) + k);
    double l_239s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_239s[k] = k_26[k_17[i_143]];
    lanes_1_1_2_8_vec l_239 = *(const lanes_1_1_2_8_vec_mem*)l_239s;
    lanes_1_1_2_8_vec l_240 = *(const lanes_1_1_2_8_vec_mem*)(&s74[v380[0]]);
    lanes_1_1_2_8_vec l_241 = *(const lanes_1_1_2_8_vec_mem*)(&s73[v380[0]]);
    double l_242s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_242s[k] = k_26[k_19[i_143]];
    lanes_1_1_2_8_vec l_242 = *(const lanes_1_1_2_8_vec_mem*)l_242s;
    *(lanes_1_1_2_8_vec_mem*)(&s77[(v380[0]) + 0]) = (((v_188 * l_239) - (l_240 * v_50)) - ((l_241 * v_54) + (v_187 * l_242)));
  }
  for (long long i_144 = 0; i_144 < 6; i_144 += 1) {
    int64_t v381[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v381[k] = ((i_144 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_243 = *(const lanes_1_1_2_8_vec_mem*)(&s76[v381[0]]);
    lanes_1_1_2_8_vec l_244 = *(const lanes_1_1_2_8_vec_mem*)(&s77[v381[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s78[(v381[0]) + 0]) = ((l_243 * v_79) - (l_244 * v_90));
  }
  for (long long i_145 = 0; i_145 < 6; i_145 += 1) {
    int64_t v382[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v382[k] = ((i_145 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_245 = *(const lanes_1_1_2_8_vec_mem*)(&s78[v382[0]]);
    double l_246s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_246s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_246 = *(const lanes_1_1_2_8_vec_mem*)l_246s;
    *(lanes_1_1_2_8_vec_mem*)(&s79[(v382[0]) + 0]) = ((l_245 * l_246) / v_88);
  }
  for (long long i_146 = 0; i_146 < 6; i_146 += 1) {
    int64_t v383[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v383[k] = ((i_146 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_247 = *(const lanes_1_1_2_8_vec_mem*)(&s79[v383[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s80[(v383[0]) + 0]) = ((l_247 * v_77) * v_82);
  }
  for (long long i_147 = 0; i_147 < 6; i_147 += 1) {
    int64_t v384[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v384[k] = ((i_147 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_248 = *(const lanes_1_1_2_8_vec_mem*)(&s80[v384[0]]);
    lanes_1_1_2_8_vec l_249 = *(const lanes_1_1_2_8_vec_mem*)(&s78[v384[0]]);
    double l_250s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_250s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_250 = *(const lanes_1_1_2_8_vec_mem*)l_250s;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_147 * 14) + 12) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_248 - (((((l_249 * l_250) * v_89) / v_88) * v_83) * v_84));
  }
  for (long long i_148 = 0; i_148 < 6; i_148 += 1) {
    lanes_1_1_2_8_vec l_251 = *(const lanes_1_1_2_8_vec_mem*)(&s76[((i_148 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v151 = l_251;
    lanes_1_1_2_8_vec l_252 = *(const lanes_1_1_2_8_vec_mem*)(&s77[((i_148 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v152 = l_252;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_148 * 14) + 9) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((v151 * v_91) - (v152 * v_94)) * v_79) - (((v151 * v_94) + (v152 * v_91)) * v_90));
  }
  for (long long i_149 = 0; i_149 < 6; i_149 += 1) {
    int64_t v385[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v385[k] = ((i_149 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_253 = *(const lanes_1_1_2_8_vec_mem*)(&s76[v385[0]]);
    lanes_1_1_2_8_vec l_254 = *(const lanes_1_1_2_8_vec_mem*)(&s77[v385[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s81[(v385[0]) + 0]) = ((l_253 * v_90) + (l_254 * v_79));
  }
  for (long long i_150 = 0; i_150 < 6; i_150 += 1) {
    int64_t v386[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v386[k] = ((i_150 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_255 = *(const lanes_1_1_2_8_vec_mem*)(&s78[v386[0]]);
    lanes_1_1_2_8_vec l_256 = *(const lanes_1_1_2_8_vec_mem*)(&s80[v386[0]]);
    lanes_1_1_2_8_vec l_257 = *(const lanes_1_1_2_8_vec_mem*)(&s81[v386[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_150 * 14) + 11) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((l_255 * v_77) * v_76) - l_256) - ((l_257 * v_77) * v_75));
  }
  for (long long i_151 = 0; i_151 < 6; i_151 += 1) {
    int64_t v387[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v387[k] = ((i_151 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_258 = *(const lanes_1_1_2_8_vec_mem*)(&s78[v387[0]]);
    lanes_1_1_2_8_vec l_259 = *(const lanes_1_1_2_8_vec_mem*)(&s79[v387[0]]);
    lanes_1_1_2_8_vec l_260 = *(const lanes_1_1_2_8_vec_mem*)(&s81[v387[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_151 * 14) + 10) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (((l_258 * v_75) - (l_259 * v_85)) + (l_260 * v_76));
  }
  for (long long i_152 = 0; i_152 < 6; i_152 += 1) {
    lanes_1_1_2_8_vec l_261 = *(const lanes_1_1_2_8_vec_mem*)(&s72[((i_152 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_262s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_262s[k] = k_26[k_17[i_152]];
    lanes_1_1_2_8_vec l_262 = *(const lanes_1_1_2_8_vec_mem*)l_262s;
    lanes_1_1_2_8_vec v153 = ((l_261 * v_50) + (v_189 * l_262));
    int64_t v388[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v388[k] = ((i_152 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_263 = *(const lanes_1_1_2_8_vec_mem*)(&s73[v388[0]]);
    lanes_1_1_2_8_vec l_264 = *(const lanes_1_1_2_8_vec_mem*)(&s64[v388[0]]);
    lanes_1_1_2_8_vec l_265 = *(const lanes_1_1_2_8_vec_mem*)(&s74[v388[0]]);
    lanes_1_1_2_8_vec l_266 = *(const lanes_1_1_2_8_vec_mem*)(&s65[v388[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s82[(v388[0]) + 0]) = (((((l_263 * v_119) - (v_187 * l_264)) + v153) + v153) + ((-(l_265 * v_126)) - (v_188 * l_266)));
  }
  for (long long i_153 = 0; i_153 < 6; i_153 += 1) {
    lanes_1_1_2_8_vec l_267 = *(const lanes_1_1_2_8_vec_mem*)(&s82[((i_153 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_153 * 14) + 7) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_267;
  }
  for (long long i_154 = 0; i_154 < 6; i_154 += 1) {
    lanes_1_1_2_8_vec b_44;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_44[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_154 * 14) + 6) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b_44;
  }
  for (long long i_155 = 0; i_155 < 6; i_155 += 1) {
    lanes_1_1_2_8_vec l_268 = *(const lanes_1_1_2_8_vec_mem*)(&s75[((i_155 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_155 * 14) + 1) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_268);
  }
  for (long long i_156 = 0; i_156 < 6; i_156 += 1) {
    int64_t v389[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v389[k] = ((i_156 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_269 = *(const lanes_1_1_2_8_vec_mem*)(&s77[v389[0]]);
    lanes_1_1_2_8_vec l_270 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v389[0]]);
    lanes_1_1_2_8_vec l_271 = *(const lanes_1_1_2_8_vec_mem*)(&s76[v389[0]]);
    lanes_1_1_2_8_vec l_272 = *(const lanes_1_1_2_8_vec_mem*)(&s63[v389[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s83[(v389[0]) + 0]) = (((l_269 * v_103) + (v_195 * l_270)) - ((l_271 * v_116) + (v_192 * l_272)));
  }
  lanes_1_1_2_8_vec v_218 = (v_195 * v_103);
  lanes_1_1_2_8_vec v_219 = (v_192 * v_116);
  lanes_1_1_2_8_vec v_220 = (v_218 - v_219);
  double l_273s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_273s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_1_2_8_vec l_273 = *(const lanes_1_1_2_8_vec_mem*)l_273s;
  lanes_1_1_2_8_vec v_221 = (v_220 * l_273);
  lanes_1_1_2_8_vec v_222 = (v_221 / v_112);
  for (long long i_157 = 0; i_157 < 6; i_157 += 1) {
    int64_t v390[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v390[k] = ((i_157 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_274 = *(const lanes_1_1_2_8_vec_mem*)(&s83[v390[0]]);
    double l_275s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_275s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_275 = *(const lanes_1_1_2_8_vec_mem*)l_275s;
    lanes_1_1_2_8_vec l_276 = *(const lanes_1_1_2_8_vec_mem*)(&s60[v390[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s84[(v390[0]) + 0]) = (((l_274 * l_275) - (v_222 * l_276)) / v_112);
  }
  lanes_1_1_2_8_vec v_223 = (v_222 * v_98);
  for (long long i_158 = 0; i_158 < 6; i_158 += 1) {
    int64_t v391[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v391[k] = ((i_158 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_277 = *(const lanes_1_1_2_8_vec_mem*)(&s84[v391[0]]);
    double l_278s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_278s[k] = k_18[k_21[i_158]];
    lanes_1_1_2_8_vec l_278 = *(const lanes_1_1_2_8_vec_mem*)l_278s;
    double l_279s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_279s[k] = k_24[k_23[i_158]];
    lanes_1_1_2_8_vec l_279 = *(const lanes_1_1_2_8_vec_mem*)l_279s;
    *(lanes_1_1_2_8_vec_mem*)(&s85[(v391[0]) + 0]) = ((((l_277 * v_98) + (v_222 * l_278)) * v_216) - (v_223 * (v_109 * l_279)));
  }
  lanes_1_1_2_8_vec v_224 = (v_221 * v_113);
  lanes_1_1_2_8_vec v_225 = (v_224 / v_112);
  lanes_1_1_2_8_vec v_226 = (v_225 * v_83);
  for (long long i_159 = 0; i_159 < 6; i_159 += 1) {
    int64_t v392[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v392[k] = ((i_159 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_280 = *(const lanes_1_1_2_8_vec_mem*)(&s85[v392[0]]);
    lanes_1_1_2_8_vec l_281 = *(const lanes_1_1_2_8_vec_mem*)(&s83[v392[0]]);
    double l_282s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_282s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
    lanes_1_1_2_8_vec l_282 = *(const lanes_1_1_2_8_vec_mem*)l_282s;
    lanes_1_1_2_8_vec l_283 = *(const lanes_1_1_2_8_vec_mem*)(&s61[v392[0]]);
    lanes_1_1_2_8_vec l_284 = *(const lanes_1_1_2_8_vec_mem*)(&s60[v392[0]]);
    double l_285s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_285s[k] = k_18[k_25[i_159]];
    lanes_1_1_2_8_vec l_285 = *(const lanes_1_1_2_8_vec_mem*)l_285s;
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_159 * 14) + 5) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_280 - ((((((((l_281 * l_282) * v_113) + (v_221 * l_283)) - (v_225 * l_284)) / v_112) * v_83) * v_217) + (v_226 * (v_111 * l_285))));
  }
  lanes_1_1_2_8_vec v_227 = (v_195 * v_115);
  lanes_1_1_2_8_vec v_228 = (v_192 * v_101);
  lanes_1_1_2_8_vec v_229 = (v_227 - v_228);
  lanes_1_1_2_8_vec v_230 = (v_192 * v_115);
  lanes_1_1_2_8_vec v_231 = (-v_230);
  lanes_1_1_2_8_vec v_232 = (v_195 * v_101);
  lanes_1_1_2_8_vec v_233 = (v_231 - v_232);
  for (long long i_160 = 0; i_160 < 6; i_160 += 1) {
    lanes_1_1_2_8_vec l_286 = *(const lanes_1_1_2_8_vec_mem*)(&s77[((i_160 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v154 = l_286;
    lanes_1_1_2_8_vec l_287 = *(const lanes_1_1_2_8_vec_mem*)(&s62[((i_160 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v155 = l_287;
    lanes_1_1_2_8_vec l_288 = *(const lanes_1_1_2_8_vec_mem*)(&s76[((i_160 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v156 = l_288;
    lanes_1_1_2_8_vec l_289 = *(const lanes_1_1_2_8_vec_mem*)(&s56[((i_160 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v157 = l_289;
    int64_t v393[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v393[k] = ((i_160 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_290 = *(const lanes_1_1_2_8_vec_mem*)(&s63[v393[0]]);
    lanes_1_1_2_8_vec l_291 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v393[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_160 * 14) + 2) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v154 * v_115) + (v_195 * v155)) - ((v156 * v_101) + (v_192 * v157))) * v_116) + (v_229 * l_290)) - ((((-((v156 * v_115) + (v_192 * v155))) - ((v154 * v_101) + (v_195 * v157))) * v_103) + (v_233 * l_291)));
  }
  for (long long i_161 = 0; i_161 < 6; i_161 += 1) {
    int64_t v394[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v394[k] = ((i_161 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_292 = *(const lanes_1_1_2_8_vec_mem*)(&s76[v394[0]]);
    lanes_1_1_2_8_vec l_293 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v394[0]]);
    lanes_1_1_2_8_vec l_294 = *(const lanes_1_1_2_8_vec_mem*)(&s77[v394[0]]);
    lanes_1_1_2_8_vec l_295 = *(const lanes_1_1_2_8_vec_mem*)(&s63[v394[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s86[(v394[0]) + 0]) = ((-((l_292 * v_103) + (v_192 * l_293))) - ((l_294 * v_116) + (v_195 * l_295)));
  }
  lanes_1_1_2_8_vec v_234 = (v_220 * v_98);
  lanes_1_1_2_8_vec v_235 = (v_192 * v_103);
  lanes_1_1_2_8_vec v_236 = (-v_235);
  lanes_1_1_2_8_vec v_237 = (v_195 * v_116);
  lanes_1_1_2_8_vec v_238 = (v_236 - v_237);
  lanes_1_1_2_8_vec v_239 = (v_238 * v_98);
  for (long long i_162 = 0; i_162 < 6; i_162 += 1) {
    double l_296s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_296s[k] = k_18[k_21[i_162]];
    lanes_1_1_2_8_vec l_296 = *(const lanes_1_1_2_8_vec_mem*)l_296s;
    lanes_1_1_2_8_vec v158 = l_296;
    int64_t v395[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v395[k] = ((i_162 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_297 = *(const lanes_1_1_2_8_vec_mem*)(&s83[v395[0]]);
    lanes_1_1_2_8_vec l_298 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v395[0]]);
    lanes_1_1_2_8_vec l_299 = *(const lanes_1_1_2_8_vec_mem*)(&s85[v395[0]]);
    lanes_1_1_2_8_vec l_300 = *(const lanes_1_1_2_8_vec_mem*)(&s86[v395[0]]);
    lanes_1_1_2_8_vec l_301 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v395[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_162 * 14) + 4) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((l_297 * v_98) + (v_220 * v158)) * v_100) + (v_234 * l_298)) - l_299) - ((((l_300 * v_98) + (v_238 * v158)) * v_105) + (v_239 * l_301)));
  }
  for (long long i_163 = 0; i_163 < 6; i_163 += 1) {
    int64_t v396[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v396[k] = ((i_163 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_302 = *(const lanes_1_1_2_8_vec_mem*)(&s83[v396[0]]);
    lanes_1_1_2_8_vec l_303 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v396[0]]);
    lanes_1_1_2_8_vec l_304 = *(const lanes_1_1_2_8_vec_mem*)(&s84[v396[0]]);
    lanes_1_1_2_8_vec l_305 = *(const lanes_1_1_2_8_vec_mem*)(&s59[v396[0]]);
    lanes_1_1_2_8_vec l_306 = *(const lanes_1_1_2_8_vec_mem*)(&s86[v396[0]]);
    lanes_1_1_2_8_vec l_307 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v396[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[(((((i_163 * 14) + 3) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((l_302 * v_105) + (v_220 * l_303)) - ((l_304 * v_109) + (v_222 * l_305))) + ((l_306 * v_100) + (v_238 * l_307)));
  }
  for (long long i_164 = 0; i_164 < 6; i_164 += 1) {
    lanes_1_1_2_8_vec l_308 = *(const lanes_1_1_2_8_vec_mem*)(&s82[((i_164 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s9[((((i_164 * 14) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_308);
  }
  for (long long i_165 = 0; i_165 < 168; i_165 += 1) {
    int64_t v159 = (0 + i_165);
    lanes_1_1_2_8_vec l_309 = *(const lanes_1_1_2_8_vec_mem*)(&s9[((v159 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec r = l_309;
    for (long long k = 0; k < n; ++k) s8[(((((i + k) < 27 ? (i + k) : 27) * 168) + v159)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_9(long long i, long long n, const double* physics, double* s0, double* s11, double* s12, double* s13, const double* s3, const double* s4, double* s5, double* s8, double* s9) {
  int64_t v212[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v212[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  int64_t v398[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v398[k] = ((0 * SCALY_WIDTH_2_4_8_8) + k);
  lanes_2_4_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b[k] = 0.0;
  *(lanes_2_4_8_8_vec_mem*)(&s5[(((6 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = b;
  double ls[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) ls[k] = physics[(v212[k] + 4)];
  lanes_2_4_8_8_vec l = *(const lanes_2_4_8_8_vec_mem*)ls;
  lanes_2_4_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_2[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s8[(v398[0]) + 0]) = (l + b_2);
  double l_2s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_2s[k] = physics[(v212[k] + 5)];
  lanes_2_4_8_8_vec l_2 = *(const lanes_2_4_8_8_vec_mem*)l_2s;
  lanes_2_4_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_3[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s9[(v398[0]) + 0]) = (l_2 - b_3);
  int64_t v160[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v160[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 4));
  double l_3s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_3s[k] = s4[(v160[k] + 0)];
  lanes_2_4_8_8_vec l_3 = *(const lanes_2_4_8_8_vec_mem*)l_3s;
  lanes_2_4_8_8_vec v161 = l_3;
  double l_4s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_4s[k] = s3[((0 + (((i + k) < 7 ? (i + k) : 7) * 7)) + 0)];
  lanes_2_4_8_8_vec l_4 = *(const lanes_2_4_8_8_vec_mem*)l_4s;
  lanes_2_4_8_8_vec v162 = l_4;
  lanes_2_4_8_8_vec l_5 = *(const lanes_2_4_8_8_vec_mem*)(&s8[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v163 = (v162 - l_5);
  lanes_2_4_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_4[k] = 1e-08;
  lanes_2_4_8_8_vec v164 = lanes_2_4_8_8_vec_sqrt(((v163 * v163) + b_4));
  lanes_2_4_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_5[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_6[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v165 = (v161 * (b_5 * lanes_2_4_8_8_vec_pow(v164, b_6)));
  lanes_2_4_8_8_vec v166 = (v163 / v164);
  lanes_2_4_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_7[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_8[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_9[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_10[k] = 0.5;
  lanes_2_4_8_8_vec v167 = ((((((v161 * v166) * b_7) * (b_8 * lanes_2_4_8_8_vec_pow(v164, b_9))) - ((v165 * v166) / v164)) * (b_10 / v164)) * v163);
  double l_6s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_6s[k] = s4[(v160[k] + 1)];
  lanes_2_4_8_8_vec l_6 = *(const lanes_2_4_8_8_vec_mem*)l_6s;
  lanes_2_4_8_8_vec v168 = l_6;
  lanes_2_4_8_8_vec l_7 = *(const lanes_2_4_8_8_vec_mem*)(&s9[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v169 = (l_7 - v162);
  lanes_2_4_8_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_11[k] = 1e-08;
  lanes_2_4_8_8_vec v170 = lanes_2_4_8_8_vec_sqrt(((v169 * v169) + b_11));
  lanes_2_4_8_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_12[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_13[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v171 = (v168 * (b_12 * lanes_2_4_8_8_vec_pow(v170, b_13)));
  lanes_2_4_8_8_vec v172 = (v169 / v170);
  lanes_2_4_8_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_14[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_15[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_16[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_17[k] = 0.5;
  lanes_2_4_8_8_vec v173 = ((((((v168 * v172) * b_14) * (b_15 * lanes_2_4_8_8_vec_pow(v170, b_16))) - ((v171 * v172) / v170)) * (b_17 / v170)) * v169);
  *(lanes_2_4_8_8_vec_mem*)(&s5[(((0 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v165 / v164) + v167) + v167) - (((v171 / v170) + v173) + v173));
  int64_t v174[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v174[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  double l_8s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_8s[k] = physics[(v174[k] + 0)];
  lanes_2_4_8_8_vec l_8 = *(const lanes_2_4_8_8_vec_mem*)l_8s;
  double l_9s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_9s[k] = physics[(v174[k] + 1)];
  lanes_2_4_8_8_vec l_9 = *(const lanes_2_4_8_8_vec_mem*)l_9s;
  *(lanes_2_4_8_8_vec_mem*)(&s11[(((0 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = (l_8 + l_9);
  int64_t v175[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v175[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 4));
  double l_10s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_10s[k] = s4[(v175[k] + 2)];
  lanes_2_4_8_8_vec l_10 = *(const lanes_2_4_8_8_vec_mem*)l_10s;
  double l_11s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_11s[k] = s4[(v175[k] + 3)];
  lanes_2_4_8_8_vec l_11 = *(const lanes_2_4_8_8_vec_mem*)l_11s;
  lanes_2_4_8_8_vec v176 = (l_10 - l_11);
  int64_t v177[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v177[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 7));
  double l_12s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_12s[k] = s3[(v177[k] + 2)];
  lanes_2_4_8_8_vec l_12 = *(const lanes_2_4_8_8_vec_mem*)l_12s;
  lanes_2_4_8_8_vec v178 = l_12;
  lanes_2_4_8_8_vec v179 = lanes_2_4_8_8_vec_cos(v178);
  double l_13s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_13s[k] = s4[(v175[k] + 0)];
  lanes_2_4_8_8_vec l_13 = *(const lanes_2_4_8_8_vec_mem*)l_13s;
  double l_14s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_14s[k] = s4[(v175[k] + 1)];
  lanes_2_4_8_8_vec l_14 = *(const lanes_2_4_8_8_vec_mem*)l_14s;
  lanes_2_4_8_8_vec v180 = (l_13 - l_14);
  lanes_2_4_8_8_vec v181 = lanes_2_4_8_8_vec_sin(v178);
  lanes_2_4_8_8_vec v182 = ((v176 * v179) - (v180 * v181));
  double l_15s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_15s[k] = s3[(v177[k] + 4)];
  lanes_2_4_8_8_vec l_15 = *(const lanes_2_4_8_8_vec_mem*)l_15s;
  lanes_2_4_8_8_vec v183 = l_15;
  lanes_2_4_8_8_vec v184 = lanes_2_4_8_8_vec_sin(v183);
  double l_16s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_16s[k] = physics[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + 0)];
  lanes_2_4_8_8_vec l_16 = *(const lanes_2_4_8_8_vec_mem*)l_16s;
  lanes_2_4_8_8_vec v185 = l_16;
  lanes_2_4_8_8_vec l_17 = *(const lanes_2_4_8_8_vec_mem*)(&s11[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v186 = l_17;
  double l_18s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_18s[k] = s3[(v177[k] + 5)];
  lanes_2_4_8_8_vec l_18 = *(const lanes_2_4_8_8_vec_mem*)l_18s;
  lanes_2_4_8_8_vec v187 = l_18;
  lanes_2_4_8_8_vec v188 = (v186 * lanes_2_4_8_8_vec_cos(v187));
  lanes_2_4_8_8_vec v189 = ((v182 * v185) / v188);
  lanes_2_4_8_8_vec v190 = (v183 - v187);
  lanes_2_4_8_8_vec v191 = lanes_2_4_8_8_vec_sin(v190);
  lanes_2_4_8_8_vec v192 = ((v176 * v181) + (v180 * v179));
  lanes_2_4_8_8_vec v193 = lanes_2_4_8_8_vec_cos(v183);
  double l_19s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_19s[k] = s3[(v177[k] + 3)];
  lanes_2_4_8_8_vec l_19 = *(const lanes_2_4_8_8_vec_mem*)l_19s;
  lanes_2_4_8_8_vec v194 = l_19;
  lanes_2_4_8_8_vec v195 = ((v189 * v194) * lanes_2_4_8_8_vec_cos(v190));
  lanes_2_4_8_8_vec v196 = ((v194 * v191) / v188);
  lanes_2_4_8_8_vec v197 = ((v194 * v184) - (v185 * v196));
  int64_t v213[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v213[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  int64_t v399[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v399[k] = ((0 * SCALY_WIDTH_2_4_8_8) + k);
  *(lanes_2_4_8_8_vec_mem*)(&s5[(((3 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = (((v182 * v184) - (v189 * v191)) + (v192 * v193));
  *(lanes_2_4_8_8_vec_mem*)(&s5[(((4 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v182 * v194) * v193) - v195) - ((v192 * v194) * v184));
  *(lanes_2_4_8_8_vec_mem*)(&s5[(((2 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v176 * (v194 * v193)) - (v180 * v197)) * v179) - (((v176 * v197) + (v180 * (v194 * v193))) * v181));
  *(lanes_2_4_8_8_vec_mem*)(&s5[(((5 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = (v195 - (((((v182 * v185) * v196) / v188) * v186) * lanes_2_4_8_8_vec_sin(v187)));
  double l_20s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_20s[k] = physics[(v213[k] + 6)];
  lanes_2_4_8_8_vec l_20 = *(const lanes_2_4_8_8_vec_mem*)l_20s;
  lanes_2_4_8_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_18[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s12[(v399[0]) + 0]) = (l_20 + b_18);
  double l_21s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_21s[k] = physics[(v213[k] + 7)];
  lanes_2_4_8_8_vec l_21 = *(const lanes_2_4_8_8_vec_mem*)l_21s;
  lanes_2_4_8_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_19[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s13[(v399[0]) + 0]) = (l_21 - b_19);
  int64_t v198[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v198[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 4));
  double l_22s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_22s[k] = s4[(v198[k] + 2)];
  lanes_2_4_8_8_vec l_22 = *(const lanes_2_4_8_8_vec_mem*)l_22s;
  lanes_2_4_8_8_vec v199 = l_22;
  double l_23s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_23s[k] = s3[((0 + (((i + k) < 7 ? (i + k) : 7) * 7)) + 1)];
  lanes_2_4_8_8_vec l_23 = *(const lanes_2_4_8_8_vec_mem*)l_23s;
  lanes_2_4_8_8_vec v200 = l_23;
  lanes_2_4_8_8_vec l_24 = *(const lanes_2_4_8_8_vec_mem*)(&s12[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v201 = (v200 - l_24);
  lanes_2_4_8_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_20[k] = 1e-08;
  lanes_2_4_8_8_vec v202 = lanes_2_4_8_8_vec_sqrt(((v201 * v201) + b_20));
  lanes_2_4_8_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_21[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_22[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v203 = (v199 * (b_21 * lanes_2_4_8_8_vec_pow(v202, b_22)));
  lanes_2_4_8_8_vec v204 = (v201 / v202);
  lanes_2_4_8_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_23[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_24[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_25[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_26[k] = 0.5;
  lanes_2_4_8_8_vec v205 = ((((((v199 * v204) * b_23) * (b_24 * lanes_2_4_8_8_vec_pow(v202, b_25))) - ((v203 * v204) / v202)) * (b_26 / v202)) * v201);
  double l_25s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_25s[k] = s4[(v198[k] + 3)];
  lanes_2_4_8_8_vec l_25 = *(const lanes_2_4_8_8_vec_mem*)l_25s;
  lanes_2_4_8_8_vec v206 = l_25;
  lanes_2_4_8_8_vec l_26 = *(const lanes_2_4_8_8_vec_mem*)(&s13[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v207 = (l_26 - v200);
  lanes_2_4_8_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_27[k] = 1e-08;
  lanes_2_4_8_8_vec v208 = lanes_2_4_8_8_vec_sqrt(((v207 * v207) + b_27));
  lanes_2_4_8_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_28[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_29[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v209 = (v206 * (b_28 * lanes_2_4_8_8_vec_pow(v208, b_29)));
  lanes_2_4_8_8_vec v210 = (v207 / v208);
  lanes_2_4_8_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_30[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_31;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_31[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_32;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_32[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_33;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_33[k] = 0.5;
  lanes_2_4_8_8_vec v211 = ((((((v206 * v210) * b_30) * (b_31 * lanes_2_4_8_8_vec_pow(v208, b_32))) - ((v209 * v210) / v208)) * (b_33 / v208)) * v207);
  *(lanes_2_4_8_8_vec_mem*)(&s5[(((1 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v203 / v202) + v205) + v205) - (((v209 / v208) + v211) + v211));
  for (long long i_177 = 0; i_177 < 7; i_177 += 1) {
    int64_t v214 = (0 + i_177);
    lanes_2_4_8_8_vec l_27 = *(const lanes_2_4_8_8_vec_mem*)(&s5[((v214 * SCALY_WIDTH_2_4_8_8) + 0)]);
    lanes_2_4_8_8_vec r = l_27;
    for (long long k = 0; k < n; ++k) s0[(((((i + k) < 7 ? (i + k) : 7) * 7) + v214)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_10(long long i, long long n, const double* physics, const double* s2, double* s3, double* s4, double* s5, const double* s6, const double* s7) {
  lanes_1_2_4_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b[k] = 0.0;
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((6 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = b;
  lanes_1_2_4_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_2[k] = 0.0;
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((13 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = b_2;
  int64_t v215[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v215[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 0));
  double ls[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) ls[k] = physics[(v215[k] + 0)];
  lanes_1_2_4_8_vec l = *(const lanes_1_2_4_8_vec_mem*)ls;
  double l_2s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_2s[k] = physics[(v215[k] + 1)];
  lanes_1_2_4_8_vec l_2 = *(const lanes_1_2_4_8_vec_mem*)l_2s;
  *(lanes_1_2_4_8_vec_mem*)(&s5[(((0 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (l + l_2);
  lanes_1_2_4_8_vec l_3;
  if (n == SCALY_WIDTH_1_2_4_8) l_3 = *(const lanes_1_2_4_8_vec_mem*)(&s2[((0 + (i * 1)) + 0)]);
  else for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_3[k] = s2[((0 + (((i + k) < 27 ? (i + k) : 27) * 1)) + 0)];
  lanes_1_2_4_8_vec v216 = l_3;
  int64_t v217[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v217[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 7));
  int64_t v218[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v218[k] = (v217[k] + 0);
  double l_4s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_4s[k] = s7[v218[k]];
  lanes_1_2_4_8_vec l_4 = *(const lanes_1_2_4_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_5s[k] = s6[v218[k]];
  lanes_1_2_4_8_vec l_5 = *(const lanes_1_2_4_8_vec_mem*)l_5s;
  lanes_1_2_4_8_vec v219 = (l_4 - l_5);
  int64_t v220[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v220[k] = (v217[k] + 1);
  double l_6s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_6s[k] = s7[v220[k]];
  lanes_1_2_4_8_vec l_6 = *(const lanes_1_2_4_8_vec_mem*)l_6s;
  double l_7s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_7s[k] = s6[v220[k]];
  lanes_1_2_4_8_vec l_7 = *(const lanes_1_2_4_8_vec_mem*)l_7s;
  lanes_1_2_4_8_vec v221 = (l_6 - l_7);
  lanes_1_2_4_8_vec v222 = lanes_1_2_4_8_vec_sqrt(((v219 * v219) + (v221 * v221)));
  lanes_1_2_4_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_3[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec v223 = (v222 - b_3);
  lanes_1_2_4_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_4[k] = 0.0025000000000000005;
  lanes_1_2_4_8_vec v224 = lanes_1_2_4_8_vec_sqrt(((v223 * v223) + b_4));
  lanes_1_2_4_8_vec v225 = (v223 / v224);
  lanes_1_2_4_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_5[k] = 1.0099400000000001;
  lanes_1_2_4_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_6[k] = 0.83550000000000002;
  lanes_1_2_4_8_vec v226 = (b_5 * lanes_1_2_4_8_vec_pow(v224, b_6));
  lanes_1_2_4_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_7[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec v227 = (v222 + b_7);
  lanes_1_2_4_8_vec v228 = lanes_1_2_4_8_vec_sqrt((v224 * v227));
  lanes_1_2_4_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_8[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec v229 = (v228 / b_8);
  int64_t v230[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v230[k] = (v217[k] + 3);
  double l_8s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_8s[k] = s7[v230[k]];
  lanes_1_2_4_8_vec l_8 = *(const lanes_1_2_4_8_vec_mem*)l_8s;
  lanes_1_2_4_8_vec v231 = l_8;
  int64_t v232[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v232[k] = (v217[k] + 4);
  double l_9s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_9s[k] = s7[v232[k]];
  lanes_1_2_4_8_vec l_9 = *(const lanes_1_2_4_8_vec_mem*)l_9s;
  lanes_1_2_4_8_vec v233 = l_9;
  lanes_1_2_4_8_vec v234 = lanes_1_2_4_8_vec_cos(v233);
  lanes_1_2_4_8_vec v235 = (v231 * v234);
  int64_t v236[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v236[k] = (v217[k] + 2);
  double l_10s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_10s[k] = s7[v236[k]];
  lanes_1_2_4_8_vec l_10 = *(const lanes_1_2_4_8_vec_mem*)l_10s;
  lanes_1_2_4_8_vec v237 = l_10;
  lanes_1_2_4_8_vec v238 = lanes_1_2_4_8_vec_sin(v237);
  lanes_1_2_4_8_vec v239 = lanes_1_2_4_8_vec_sin(v233);
  double l_11s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_11s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_2_4_8_vec l_11 = *(const lanes_1_2_4_8_vec_mem*)l_11s;
  lanes_1_2_4_8_vec v240 = l_11;
  int64_t v241[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v241[k] = (v217[k] + 5);
  double l_12s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_12s[k] = s7[v241[k]];
  lanes_1_2_4_8_vec l_12 = *(const lanes_1_2_4_8_vec_mem*)l_12s;
  lanes_1_2_4_8_vec v242 = l_12;
  lanes_1_2_4_8_vec v243 = (v233 - v242);
  lanes_1_2_4_8_vec v244 = lanes_1_2_4_8_vec_sin(v243);
  lanes_1_2_4_8_vec l_13 = *(const lanes_1_2_4_8_vec_mem*)(&s5[((0 * SCALY_WIDTH_1_2_4_8) + 0)]);
  lanes_1_2_4_8_vec v245 = l_13;
  lanes_1_2_4_8_vec v246 = (v245 * lanes_1_2_4_8_vec_cos(v242));
  lanes_1_2_4_8_vec v247 = ((v231 * v244) / v246);
  lanes_1_2_4_8_vec v248 = ((v231 * v239) - (v240 * v247));
  lanes_1_2_4_8_vec v249 = lanes_1_2_4_8_vec_cos(v237);
  double l_14s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_14s[k] = s6[v230[k]];
  lanes_1_2_4_8_vec l_14 = *(const lanes_1_2_4_8_vec_mem*)l_14s;
  lanes_1_2_4_8_vec v250 = l_14;
  double l_15s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_15s[k] = s6[v232[k]];
  lanes_1_2_4_8_vec l_15 = *(const lanes_1_2_4_8_vec_mem*)l_15s;
  lanes_1_2_4_8_vec v251 = l_15;
  lanes_1_2_4_8_vec v252 = lanes_1_2_4_8_vec_cos(v251);
  lanes_1_2_4_8_vec v253 = (v250 * v252);
  double l_16s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_16s[k] = s6[v236[k]];
  lanes_1_2_4_8_vec l_16 = *(const lanes_1_2_4_8_vec_mem*)l_16s;
  lanes_1_2_4_8_vec v254 = l_16;
  lanes_1_2_4_8_vec v255 = lanes_1_2_4_8_vec_sin(v254);
  lanes_1_2_4_8_vec v256 = lanes_1_2_4_8_vec_sin(v251);
  double l_17s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_17s[k] = s6[v241[k]];
  lanes_1_2_4_8_vec l_17 = *(const lanes_1_2_4_8_vec_mem*)l_17s;
  lanes_1_2_4_8_vec v257 = l_17;
  lanes_1_2_4_8_vec v258 = (v251 - v257);
  lanes_1_2_4_8_vec v259 = lanes_1_2_4_8_vec_sin(v258);
  lanes_1_2_4_8_vec v260 = (v245 * lanes_1_2_4_8_vec_cos(v257));
  lanes_1_2_4_8_vec v261 = ((v250 * v259) / v260);
  lanes_1_2_4_8_vec v262 = ((v250 * v256) - (v240 * v261));
  lanes_1_2_4_8_vec v263 = lanes_1_2_4_8_vec_cos(v254);
  lanes_1_2_4_8_vec v264 = (((v235 * v238) + (v248 * v249)) - ((v253 * v255) + (v262 * v263)));
  lanes_1_2_4_8_vec v265 = (((v235 * v249) - (v248 * v238)) - ((v253 * v263) - (v262 * v255)));
  lanes_1_2_4_8_vec v266 = (((v219 * v264) - (v221 * v265)) / v222);
  lanes_1_2_4_8_vec v267 = (v229 * v266);
  lanes_1_2_4_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_9[k] = 4.0;
  lanes_1_2_4_8_vec v268 = lanes_1_2_4_8_vec_sqrt((lanes_1_2_4_8_vec_pow(v226, b_9) + lanes_1_2_4_8_vec_pow(v267, b_9)));
  lanes_1_2_4_8_vec v269 = lanes_1_2_4_8_vec_sqrt(v268);
  lanes_1_2_4_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_10[k] = 0.5;
  lanes_1_2_4_8_vec v270 = (((v216 * v225) * (b_10 / v269)) * (b_10 / v268));
  lanes_1_2_4_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_11[k] = 4.0;
  lanes_1_2_4_8_vec v271 = (v270 * (b_11 * ((v267 * v267) * v267)));
  lanes_1_2_4_8_vec v272 = ((v271 * v229) / v222);
  lanes_1_2_4_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_12[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_13[k] = 0.5;
  lanes_1_2_4_8_vec v273 = (((v271 * v266) / b_12) * (b_13 / v228));
  lanes_1_2_4_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_14[k] = 4.0;
  lanes_1_2_4_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_15[k] = 1.0099400000000001;
  lanes_1_2_4_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_16[k] = 0.83550000000000002;
  lanes_1_2_4_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_17[k] = -0.16449999999999998;
  lanes_1_2_4_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_18[k] = 0.5;
  lanes_1_2_4_8_vec v274 = (((((v273 * v227) + (((v270 * (b_14 * ((v226 * v226) * v226))) * b_15) * (b_16 * lanes_1_2_4_8_vec_pow(v224, b_17)))) - (((v216 * v269) * v225) / v224)) * (b_18 / v224)) * v223);
  lanes_1_2_4_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_19[k] = 0.5;
  lanes_1_2_4_8_vec v275 = (((((v273 * v224) - (((v271 * v229) * v266) / v222)) + ((((v216 * v269) / v224) + v274) + v274)) - ((v216 * (((v219 * v265) + (v221 * v264)) / v222)) / v222)) * (b_19 / v222));
  lanes_1_2_4_8_vec v276 = (v216 / v222);
  lanes_1_2_4_8_vec v277 = ((((v272 * v264) + (v275 * v219)) + (v275 * v219)) + (v276 * v265));
  lanes_1_2_4_8_vec v278 = ((v272 * v219) + (v276 * v221));
  lanes_1_2_4_8_vec v279 = ((v276 * v219) - (v272 * v221));
  lanes_1_2_4_8_vec v280 = ((v278 * v249) - (v279 * v238));
  lanes_1_2_4_8_vec v281 = ((v280 * v240) / v246);
  lanes_1_2_4_8_vec v282 = ((v278 * v238) + (v279 * v249));
  lanes_1_2_4_8_vec v283 = ((v281 * v231) * lanes_1_2_4_8_vec_cos(v243));
  lanes_1_2_4_8_vec v284 = ((((v275 * v221) - (v272 * v265)) + (v275 * v221)) + (v276 * v264));
  lanes_1_2_4_8_vec v285 = ((v279 * v255) - (v278 * v263));
  lanes_1_2_4_8_vec v286 = ((v285 * v240) / v260);
  lanes_1_2_4_8_vec v287 = ((-(v278 * v255)) - (v279 * v263));
  lanes_1_2_4_8_vec v288 = ((v286 * v250) * lanes_1_2_4_8_vec_cos(v258));
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((7 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = v277;
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((10 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (((v280 * v239) - (v281 * v244)) + (v282 * v234));
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((11 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v280 * v231) * v234) - v283) - ((v282 * v231) * v239));
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((9 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v278 * v235) - (v279 * v248)) * v249) - (((v278 * v248) + (v279 * v235)) * v238));
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((12 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (v283 - (((((v280 * v240) * v247) / v246) * v245) * lanes_1_2_4_8_vec_sin(v242)));
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((8 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = v284;
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((0 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (-v277);
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((3 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (((v285 * v256) - (v286 * v259)) + (v287 * v252));
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((4 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v285 * v250) * v252) - v288) - ((v287 * v250) * v256));
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((2 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v279 * v262) - (v278 * v253)) * v263) - (((-(v278 * v262)) - (v279 * v253)) * v255));
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((5 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (v288 - (((((v285 * v240) * v261) / v260) * v245) * lanes_1_2_4_8_vec_sin(v257)));
  *(lanes_1_2_4_8_vec_mem*)(&s4[(((1 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (-v284);
  for (long long i_178 = 0; i_178 < 14; i_178 += 1) {
    int64_t v289 = (0 + i_178);
    lanes_1_2_4_8_vec l_18 = *(const lanes_1_2_4_8_vec_mem*)(&s4[((v289 * SCALY_WIDTH_1_2_4_8) + 0)]);
    lanes_1_2_4_8_vec r = l_18;
    for (long long k = 0; k < n; ++k) s3[(((((i + k) < 27 ? (i + k) : 27) * 14) + v289)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_11(long long i, long long n, const double* bar_x, const double* dt, const double* physics, const double* pw, double* s0, const double* s1, double* s11, double* s12, double* s13, double* s14, double* s15, double* s16, double* s17, double* s18, double* s19, const double* s2, double* s20, double* s21, double* s22, double* s23, double* s24, double* s25, double* s26, double* s27, double* s28, double* s29, double* s3, double* s4, double* s5, double* s6, double* s7, double* s8, double* s9) {
  static const int64_t k_71[4] = {1, 0, 0, 0};
  static const double k_72[2] = {0, 1};
  for (long long i_180 = 0; i_180 < 4; i_180 += 1) {
    int64_t v_261 = (i_180 * 128);
    int64_t v_262 = (i_180 * 3);
    for (long long i_181 = 0; i_181 < 128; i_181 += 1) {
      lanes_8_8_8_8_vec b;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
      lanes_8_8_8_8_vec acc_15 = b;
      for (long long r_15 = 0; r_15 < 3; r_15 += 1) {
        double ls[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = k_72[k_71[((v_262 + r_15) % 4)]];
        lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
        double l_2s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + ((i_181 + (r_15 * 128)) + 34692))];
        lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
        acc_15 = (acc_15 + (l * l_2));
      }
      lanes_8_8_8_8_vec b_2;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_2[k] = 0.5;
      *(lanes_8_8_8_8_vec_mem*)(&s4[((((v_261 + i_181) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (acc_15 * b_2);
    }
  }
  int64_t v299[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v299[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 2));
  int64_t v300[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v300[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 7));
  double l_3s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_3s[k] = bar_x[(v300[k] + 6)];
  lanes_8_8_8_8_vec l_3 = *(const lanes_8_8_8_8_vec_mem*)l_3s;
  lanes_8_8_8_8_vec v301 = l_3;
  int64_t v302[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v302[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  double l_4s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_4s[k] = s1[(v299[k] + 0)];
  lanes_8_8_8_8_vec l_4 = *(const lanes_8_8_8_8_vec_mem*)l_4s;
  *(lanes_8_8_8_8_vec_mem*)(&s5[(((5 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_4;
  double l_5s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_5s[k] = s1[(v299[k] + 1)];
  lanes_8_8_8_8_vec l_5 = *(const lanes_8_8_8_8_vec_mem*)l_5s;
  *(lanes_8_8_8_8_vec_mem*)(&s5[(((4 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_5;
  double l_6s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_6s[k] = pw[(v302[k] + 3)];
  lanes_8_8_8_8_vec l_6 = *(const lanes_8_8_8_8_vec_mem*)l_6s;
  *(lanes_8_8_8_8_vec_mem*)(&s5[(((3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (v301 / l_6);
  double l_7s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_7s[k] = bar_x[(v300[k] + 5)];
  lanes_8_8_8_8_vec l_7 = *(const lanes_8_8_8_8_vec_mem*)l_7s;
  double l_8s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_8s[k] = pw[(v302[k] + 2)];
  lanes_8_8_8_8_vec l_8 = *(const lanes_8_8_8_8_vec_mem*)l_8s;
  *(lanes_8_8_8_8_vec_mem*)(&s5[(((2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_7 / l_8);
  double l_9s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_9s[k] = bar_x[(v300[k] + 4)];
  lanes_8_8_8_8_vec l_9 = *(const lanes_8_8_8_8_vec_mem*)l_9s;
  double l_10s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_10s[k] = pw[(v302[k] + 1)];
  lanes_8_8_8_8_vec l_10 = *(const lanes_8_8_8_8_vec_mem*)l_10s;
  *(lanes_8_8_8_8_vec_mem*)(&s5[(((1 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((l_9 - v301) / l_10);
  double l_11s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_11s[k] = bar_x[(v300[k] + 3)];
  lanes_8_8_8_8_vec l_11 = *(const lanes_8_8_8_8_vec_mem*)l_11s;
  double l_12s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_12s[k] = pw[(v302[k] + 0)];
  lanes_8_8_8_8_vec l_12 = *(const lanes_8_8_8_8_vec_mem*)l_12s;
  *(lanes_8_8_8_8_vec_mem*)(&s5[(((0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_11 / l_12);
  for (long long i_182 = 0; i_182 < 256; i_182 += 1) {
    lanes_8_8_8_8_vec b_3;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_3[k] = 0.0;
    lanes_8_8_8_8_vec acc_16 = b_3;
    int64_t v_263 = (i_182 * 6);
    for (long long r_16 = 0; r_16 < 6; r_16 += 1) {
      double l_13s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_13s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + ((v_263 + r_16) + 4))];
      lanes_8_8_8_8_vec l_13 = *(const lanes_8_8_8_8_vec_mem*)l_13s;
      lanes_8_8_8_8_vec l_14 = *(const lanes_8_8_8_8_vec_mem*)(&s5[((r_16 * SCALY_WIDTH_8_8_8_8) + 0)]);
      acc_16 = (acc_16 + (l_13 * l_14));
    }
    double l_15s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_15s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + (i_182 + 1540))];
    lanes_8_8_8_8_vec l_15 = *(const lanes_8_8_8_8_vec_mem*)l_15s;
    *(lanes_8_8_8_8_vec_mem*)(&s6[(((i_182 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (acc_16 + l_15);
  }
  for (long long i_183 = 0; i_183 < 256; i_183 += 1) {
    lanes_8_8_8_8_vec l_16 = *(const lanes_8_8_8_8_vec_mem*)(&s6[((i_183 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec v303 = l_16;
    lanes_8_8_8_8_vec b_4;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_4[k] = 0.0001;
    *(lanes_8_8_8_8_vec_mem*)(&s7[(((i_183 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lanes_8_8_8_8_vec_sqrt(((v303 * v303) + b_4));
  }
  for (long long i_184 = 0; i_184 < 256; i_184 += 1) {
    int64_t v400[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v400[k] = ((i_184 * SCALY_WIDTH_8_8_8_8) + k);
    lanes_8_8_8_8_vec b_5;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_5[k] = 0.5;
    lanes_8_8_8_8_vec l_17 = *(const lanes_8_8_8_8_vec_mem*)(&s6[v400[0]]);
    lanes_8_8_8_8_vec l_18 = *(const lanes_8_8_8_8_vec_mem*)(&s7[v400[0]]);
    *(lanes_8_8_8_8_vec_mem*)(&s8[(v400[0]) + 0]) = (b_5 * (l_17 + l_18));
  }
  for (long long i_185 = 0; i_185 < 128; i_185 += 1) {
    lanes_8_8_8_8_vec b_6;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_6[k] = 0.0;
    lanes_8_8_8_8_vec acc_17 = b_6;
    int64_t v_264 = (i_185 * 256);
    for (long long r_17 = 0; r_17 < 256; r_17 += 1) {
      double l_19s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_19s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + ((v_264 + r_17) + 1796))];
      lanes_8_8_8_8_vec l_19 = *(const lanes_8_8_8_8_vec_mem*)l_19s;
      lanes_8_8_8_8_vec l_20 = *(const lanes_8_8_8_8_vec_mem*)(&s8[((r_17 * SCALY_WIDTH_8_8_8_8) + 0)]);
      acc_17 = (acc_17 + (l_19 * l_20));
    }
    double l_21s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_21s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + (i_185 + 34564))];
    lanes_8_8_8_8_vec l_21 = *(const lanes_8_8_8_8_vec_mem*)l_21s;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((i_185 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (acc_17 + l_21);
  }
  for (long long i_186 = 0; i_186 < 128; i_186 += 1) {
    lanes_8_8_8_8_vec l_22 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((i_186 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec v304 = l_22;
    lanes_8_8_8_8_vec b_7;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_7[k] = 0.0001;
    *(lanes_8_8_8_8_vec_mem*)(&s11[(((i_186 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lanes_8_8_8_8_vec_sqrt(((v304 * v304) + b_7));
  }
  for (long long i_187 = 0; i_187 < 128; i_187 += 1) {
    int64_t v401[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v401[k] = ((i_187 * SCALY_WIDTH_8_8_8_8) + k);
    lanes_8_8_8_8_vec b_8;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_8[k] = 0.5;
    lanes_8_8_8_8_vec l_23 = *(const lanes_8_8_8_8_vec_mem*)(&s11[v401[0]]);
    *(lanes_8_8_8_8_vec_mem*)(&s12[(v401[0]) + 0]) = (b_8 / l_23);
  }
  for (long long i_188 = 0; i_188 < 4; i_188 += 1) {
    int64_t v_265 = (i_188 * 128);
    for (long long i_189 = 0; i_189 < 128; i_189 += 1) {
      int64_t v305 = (v_265 + i_189);
      lanes_8_8_8_8_vec l_24 = *(const lanes_8_8_8_8_vec_mem*)(&s4[((v305 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lanes_8_8_8_8_vec v306 = l_24;
      int64_t v419[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v419[k] = ((i_189 * SCALY_WIDTH_8_8_8_8) + k);
      lanes_8_8_8_8_vec l_25 = *(const lanes_8_8_8_8_vec_mem*)(&s12[v419[0]]);
      lanes_8_8_8_8_vec l_26 = *(const lanes_8_8_8_8_vec_mem*)(&s9[v419[0]]);
      lanes_8_8_8_8_vec v307 = ((v306 * l_25) * l_26);
      *(lanes_8_8_8_8_vec_mem*)(&s13[(((v305 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((v306 + v307) + v307);
    }
  }
  for (long long i_190 = 0; i_190 < 4; i_190 += 1) {
    int64_t v_266 = (i_190 * 256);
    int64_t v_267 = (i_190 * 128);
    for (long long i_191 = 0; i_191 < 256; i_191 += 1) {
      lanes_8_8_8_8_vec b_9;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_9[k] = 0.0;
      lanes_8_8_8_8_vec acc_18 = b_9;
      for (long long r_18 = 0; r_18 < 128; r_18 += 1) {
        lanes_8_8_8_8_vec l_27 = *(const lanes_8_8_8_8_vec_mem*)(&s13[(((r_18 + v_267) * SCALY_WIDTH_8_8_8_8) + 0)]);
        double l_28s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_28s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + ((i_191 + (r_18 * 256)) + 1796))];
        lanes_8_8_8_8_vec l_28 = *(const lanes_8_8_8_8_vec_mem*)l_28s;
        acc_18 = (acc_18 + (l_27 * l_28));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s14[((((i_191 + v_266) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = acc_18;
    }
  }
  for (long long i_192 = 0; i_192 < 256; i_192 += 1) {
    int64_t v402[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v402[k] = ((i_192 * SCALY_WIDTH_8_8_8_8) + k);
    lanes_8_8_8_8_vec b_10;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_10[k] = 0.5;
    lanes_8_8_8_8_vec l_29 = *(const lanes_8_8_8_8_vec_mem*)(&s7[v402[0]]);
    *(lanes_8_8_8_8_vec_mem*)(&s15[(v402[0]) + 0]) = (b_10 / l_29);
  }
  for (long long i_193 = 0; i_193 < 4; i_193 += 1) {
    int64_t v_268 = (i_193 * 2);
    int64_t v_269 = (i_193 * 256);
    for (long long i_194 = 0; i_194 < 2; i_194 += 1) {
      lanes_8_8_8_8_vec b_11;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_11[k] = 0.0;
      lanes_8_8_8_8_vec acc_19 = b_11;
      for (long long r_19 = 0; r_19 < 256; r_19 += 1) {
        lanes_8_8_8_8_vec l_30 = *(const lanes_8_8_8_8_vec_mem*)(&s14[(((r_19 + v_269) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lanes_8_8_8_8_vec b_12;
        for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_12[k] = 0.5;
        lanes_8_8_8_8_vec v290 = (l_30 * b_12);
        int64_t v420[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v420[k] = ((r_19 * SCALY_WIDTH_8_8_8_8) + k);
        lanes_8_8_8_8_vec l_31 = *(const lanes_8_8_8_8_vec_mem*)(&s15[v420[0]]);
        lanes_8_8_8_8_vec l_32 = *(const lanes_8_8_8_8_vec_mem*)(&s6[v420[0]]);
        lanes_8_8_8_8_vec v291 = ((v290 * l_31) * l_32);
        double l_33s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_33s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + (((r_19 * 6) + i_194) + 8))];
        lanes_8_8_8_8_vec l_33 = *(const lanes_8_8_8_8_vec_mem*)l_33s;
        acc_19 = (acc_19 + (((v290 + v291) + v291) * l_33));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s16[((((v_268 + i_194) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = acc_19;
    }
  }
  for (long long i_195 = 0; i_195 < 4; i_195 += 1) {
    int64_t v308 = (i_195 * 2);
    lanes_8_8_8_8_vec l_34 = *(const lanes_8_8_8_8_vec_mem*)(&s16[(((v308 + 1) * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s3[((((v308 + 4) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_34;
  }
  double l_35s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_35s[k] = physics[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + 3)];
  lanes_8_8_8_8_vec l_35 = *(const lanes_8_8_8_8_vec_mem*)l_35s;
  lanes_8_8_8_8_vec v_271 = l_35;
  double l_36s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_36s[k] = dt[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + 0)];
  lanes_8_8_8_8_vec l_36 = *(const lanes_8_8_8_8_vec_mem*)l_36s;
  lanes_8_8_8_8_vec v_272 = l_36;
  double l_37s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_37s[k] = physics[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + 2)];
  lanes_8_8_8_8_vec l_37 = *(const lanes_8_8_8_8_vec_mem*)l_37s;
  lanes_8_8_8_8_vec v_273 = l_37;
  for (long long i_196 = 0; i_196 < 2; i_196 += 1) {
    int64_t v_270 = (i_196 * 2);
    for (long long i_197 = 0; i_197 < 2; i_197 += 1) {
      double l_38s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_38s[k] = k_72[i_197];
      lanes_8_8_8_8_vec l_38 = *(const lanes_8_8_8_8_vec_mem*)l_38s;
      *(lanes_8_8_8_8_vec_mem*)(&s17[((((v_270 + i_197) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (((l_38 / v_271) * v_272) * v_273);
    }
  }
  for (long long i_198 = 0; i_198 < 4; i_198 += 1) {
    int64_t v309 = (i_198 * 2);
    lanes_8_8_8_8_vec l_39 = *(const lanes_8_8_8_8_vec_mem*)(&s17[((i_198 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_40 = *(const lanes_8_8_8_8_vec_mem*)(&s16[((v309 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s3[((((v309 + 5) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_39 + l_40);
  }
  for (long long i_199 = 0; i_199 < 128; i_199 += 1) {
    lanes_8_8_8_8_vec b_13;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_13[k] = 0.0;
    lanes_8_8_8_8_vec acc_20 = b_13;
    for (long long r_20 = 0; r_20 < 3; r_20 += 1) {
      int64_t v292 = ((r_20 * -1) + 2);
      int64_t v421[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v421[k] = ((i + k) < 7 ? (i + k) : 7);
      double l_41s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_41s[k] = s2[((0 + (v421[k] * 7)) + ((int64_t)((v292 < 1) ? 5 : ((int64_t)((v292 < 2) ? 4 : 3)))))];
      lanes_8_8_8_8_vec l_41 = *(const lanes_8_8_8_8_vec_mem*)l_41s;
      double l_42s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_42s[k] = pw[((0 + (v421[k] * 0)) + ((i_199 + (r_20 * 128)) + 34692))];
      lanes_8_8_8_8_vec l_42 = *(const lanes_8_8_8_8_vec_mem*)l_42s;
      acc_20 = (acc_20 + (l_41 * l_42));
    }
    lanes_8_8_8_8_vec b_14;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_14[k] = 0.5;
    *(lanes_8_8_8_8_vec_mem*)(&s18[(((i_199 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (acc_20 * b_14);
  }
  for (long long i_200 = 0; i_200 < 128; i_200 += 1) {
    int64_t v403[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v403[k] = ((i_200 * SCALY_WIDTH_8_8_8_8) + k);
    lanes_8_8_8_8_vec l_43 = *(const lanes_8_8_8_8_vec_mem*)(&s18[v403[0]]);
    lanes_8_8_8_8_vec l_44 = *(const lanes_8_8_8_8_vec_mem*)(&s12[v403[0]]);
    *(lanes_8_8_8_8_vec_mem*)(&s19[(v403[0]) + 0]) = (l_43 * l_44);
  }
  for (long long i_201 = 0; i_201 < 2; i_201 += 1) {
    int64_t v_274 = (i_201 * 256);
    for (long long i_202 = 0; i_202 < 256; i_202 += 1) {
      lanes_8_8_8_8_vec b_15;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_15[k] = 0.0;
      lanes_8_8_8_8_vec acc_21 = b_15;
      int64_t v_275 = (i_202 * 6);
      for (long long r_21 = 0; r_21 < 6; r_21 += 1) {
        double l_45s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_45s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + ((v_275 + r_21) + 4))];
        lanes_8_8_8_8_vec l_45 = *(const lanes_8_8_8_8_vec_mem*)l_45s;
        double l_46s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_46s[k] = k_72[((i_201 * ((int64_t)((4 <= r_21) ? ((r_21 * -2) + 9) : 0))) + ((int64_t)((5 <= r_21) ? 1 : 0)))];
        lanes_8_8_8_8_vec l_46 = *(const lanes_8_8_8_8_vec_mem*)l_46s;
        acc_21 = (acc_21 + (l_45 * l_46));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s20[((((v_274 + i_202) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = acc_21;
    }
  }
  for (long long i_203 = 0; i_203 < 2; i_203 += 1) {
    int64_t v_276 = (i_203 * 256);
    for (long long i_204 = 0; i_204 < 256; i_204 += 1) {
      int64_t v310 = (v_276 + i_204);
      int64_t v404[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v404[k] = ((v310 * SCALY_WIDTH_8_8_8_8) + k);
      int64_t v405[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v405[k] = ((i_204 * SCALY_WIDTH_8_8_8_8) + k);
      lanes_8_8_8_8_vec l_47 = *(const lanes_8_8_8_8_vec_mem*)(&s15[v405[0]]);
      lanes_8_8_8_8_vec b_16;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_16[k] = 2.0;
      lanes_8_8_8_8_vec l_48 = *(const lanes_8_8_8_8_vec_mem*)(&s6[v405[0]]);
      lanes_8_8_8_8_vec l_49 = *(const lanes_8_8_8_8_vec_mem*)(&s20[v404[0]]);
      *(lanes_8_8_8_8_vec_mem*)(&s21[(v404[0]) + 0]) = (l_47 * ((b_16 * l_48) * l_49));
    }
  }
  for (long long i_205 = 0; i_205 < 2; i_205 += 1) {
    int64_t v_277 = (i_205 * 256);
    for (long long i_206 = 0; i_206 < 256; i_206 += 1) {
      int64_t v311 = (v_277 + i_206);
      int64_t v406[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v406[k] = ((v311 * SCALY_WIDTH_8_8_8_8) + k);
      lanes_8_8_8_8_vec b_17;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_17[k] = 0.5;
      lanes_8_8_8_8_vec l_50 = *(const lanes_8_8_8_8_vec_mem*)(&s20[v406[0]]);
      lanes_8_8_8_8_vec l_51 = *(const lanes_8_8_8_8_vec_mem*)(&s21[v406[0]]);
      *(lanes_8_8_8_8_vec_mem*)(&s22[(v406[0]) + 0]) = (b_17 * (l_50 + l_51));
    }
  }
  for (long long i_207 = 0; i_207 < 2; i_207 += 1) {
    int64_t v_278 = (i_207 * 128);
    int64_t v_280 = (i_207 * 256);
    for (long long i_208 = 0; i_208 < 128; i_208 += 1) {
      lanes_8_8_8_8_vec b_18;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_18[k] = 0.0;
      lanes_8_8_8_8_vec acc_22 = b_18;
      int64_t v_279 = (i_208 * 256);
      for (long long r_22 = 0; r_22 < 256; r_22 += 1) {
        double l_52s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_52s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + ((v_279 + r_22) + 1796))];
        lanes_8_8_8_8_vec l_52 = *(const lanes_8_8_8_8_vec_mem*)l_52s;
        lanes_8_8_8_8_vec l_53 = *(const lanes_8_8_8_8_vec_mem*)(&s22[(((r_22 + v_280) * SCALY_WIDTH_8_8_8_8) + 0)]);
        acc_22 = (acc_22 + (l_52 * l_53));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s23[((((i_208 + v_278) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = acc_22;
    }
  }
  for (long long i_209 = 0; i_209 < 128; i_209 += 1) {
    int64_t v407[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v407[k] = ((i_209 * SCALY_WIDTH_8_8_8_8) + k);
    lanes_8_8_8_8_vec b_19;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_19[k] = 2.0;
    lanes_8_8_8_8_vec l_54 = *(const lanes_8_8_8_8_vec_mem*)(&s9[v407[0]]);
    *(lanes_8_8_8_8_vec_mem*)(&s24[(v407[0]) + 0]) = (b_19 * l_54);
  }
  for (long long i_210 = 0; i_210 < 2; i_210 += 1) {
    int64_t v_281 = (i_210 * 256);
    int64_t v_282 = (i_210 * 128);
    for (long long i_211 = 0; i_211 < 256; i_211 += 1) {
      lanes_8_8_8_8_vec b_20;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_20[k] = 0.0;
      lanes_8_8_8_8_vec acc_23 = b_20;
      for (long long r_23 = 0; r_23 < 128; r_23 += 1) {
        lanes_8_8_8_8_vec l_55 = *(const lanes_8_8_8_8_vec_mem*)(&s23[(((r_23 + v_282) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lanes_8_8_8_8_vec v293 = l_55;
        lanes_8_8_8_8_vec l_56 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((r_23 * SCALY_WIDTH_8_8_8_8) + 0)]);
        lanes_8_8_8_8_vec v294 = l_56;
        int64_t v422[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v422[k] = ((r_23 * SCALY_WIDTH_8_8_8_8) + k);
        lanes_8_8_8_8_vec b_21;
        for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_21[k] = 2.0;
        lanes_8_8_8_8_vec l_57 = *(const lanes_8_8_8_8_vec_mem*)(&s19[v422[0]]);
        lanes_8_8_8_8_vec l_58 = *(const lanes_8_8_8_8_vec_mem*)(&s18[v422[0]]);
        lanes_8_8_8_8_vec l_59 = *(const lanes_8_8_8_8_vec_mem*)(&s24[v422[0]]);
        lanes_8_8_8_8_vec l_60 = *(const lanes_8_8_8_8_vec_mem*)(&s11[v422[0]]);
        lanes_8_8_8_8_vec l_61 = *(const lanes_8_8_8_8_vec_mem*)(&s9[v422[0]]);
        double l_62s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_62s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + ((i_211 + (r_23 * 256)) + 1796))];
        lanes_8_8_8_8_vec l_62 = *(const lanes_8_8_8_8_vec_mem*)l_62s;
        acc_23 = (acc_23 + ((b_21 * ((l_57 * v293) - ((l_58 * ((v294 * (v294 * (l_59 * v293))) / l_60)) * l_61))) * l_62));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s25[((((i_211 + v_281) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = acc_23;
    }
  }
  for (long long i_212 = 0; i_212 < 128; i_212 += 1) {
    int64_t v423[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v423[k] = ((i_212 * SCALY_WIDTH_8_8_8_8) + k);
    lanes_8_8_8_8_vec l_63 = *(const lanes_8_8_8_8_vec_mem*)(&s19[v423[0]]);
    lanes_8_8_8_8_vec l_64 = *(const lanes_8_8_8_8_vec_mem*)(&s9[v423[0]]);
    lanes_8_8_8_8_vec v312 = (l_63 * l_64);
    int64_t v408[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v408[k] = ((i_212 * SCALY_WIDTH_8_8_8_8) + k);
    lanes_8_8_8_8_vec l_65 = *(const lanes_8_8_8_8_vec_mem*)(&s18[v408[0]]);
    *(lanes_8_8_8_8_vec_mem*)(&s26[(v408[0]) + 0]) = ((l_65 + v312) + v312);
  }
  for (long long i_213 = 0; i_213 < 256; i_213 += 1) {
    lanes_8_8_8_8_vec b_22;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_22[k] = 0.0;
    lanes_8_8_8_8_vec acc_24 = b_22;
    for (long long r_24 = 0; r_24 < 128; r_24 += 1) {
      lanes_8_8_8_8_vec l_66 = *(const lanes_8_8_8_8_vec_mem*)(&s26[((r_24 * SCALY_WIDTH_8_8_8_8) + 0)]);
      double l_67s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_67s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + ((i_213 + (r_24 * 256)) + 1796))];
      lanes_8_8_8_8_vec l_67 = *(const lanes_8_8_8_8_vec_mem*)l_67s;
      acc_24 = (acc_24 + (l_66 * l_67));
    }
    lanes_8_8_8_8_vec b_23;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_23[k] = 0.5;
    *(lanes_8_8_8_8_vec_mem*)(&s27[(((i_213 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (acc_24 * b_23);
  }
  for (long long i_214 = 0; i_214 < 256; i_214 += 1) {
    int64_t v409[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v409[k] = ((i_214 * SCALY_WIDTH_8_8_8_8) + k);
    lanes_8_8_8_8_vec l_68 = *(const lanes_8_8_8_8_vec_mem*)(&s27[v409[0]]);
    lanes_8_8_8_8_vec l_69 = *(const lanes_8_8_8_8_vec_mem*)(&s15[v409[0]]);
    *(lanes_8_8_8_8_vec_mem*)(&s28[(v409[0]) + 0]) = (l_68 * l_69);
  }
  for (long long i_215 = 0; i_215 < 2; i_215 += 1) {
    int64_t v_283 = (i_215 * 2);
    int64_t v_284 = (i_215 * 256);
    for (long long i_216 = 0; i_216 < 2; i_216 += 1) {
      lanes_8_8_8_8_vec b_24;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_24[k] = 0.0;
      lanes_8_8_8_8_vec acc_25 = b_24;
      for (long long r_25 = 0; r_25 < 256; r_25 += 1) {
        int64_t v295 = (r_25 + v_284);
        lanes_8_8_8_8_vec l_70 = *(const lanes_8_8_8_8_vec_mem*)(&s25[((v295 * SCALY_WIDTH_8_8_8_8) + 0)]);
        lanes_8_8_8_8_vec b_25;
        for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_25[k] = 0.5;
        lanes_8_8_8_8_vec v296 = (l_70 * b_25);
        lanes_8_8_8_8_vec l_71 = *(const lanes_8_8_8_8_vec_mem*)(&s15[((r_25 * SCALY_WIDTH_8_8_8_8) + 0)]);
        lanes_8_8_8_8_vec v297 = l_71;
        int64_t v424[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v424[k] = ((r_25 * SCALY_WIDTH_8_8_8_8) + k);
        int64_t v425[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v425[k] = ((v295 * SCALY_WIDTH_8_8_8_8) + k);
        lanes_8_8_8_8_vec l_72 = *(const lanes_8_8_8_8_vec_mem*)(&s27[v424[0]]);
        lanes_8_8_8_8_vec l_73 = *(const lanes_8_8_8_8_vec_mem*)(&s21[v425[0]]);
        lanes_8_8_8_8_vec l_74 = *(const lanes_8_8_8_8_vec_mem*)(&s7[v424[0]]);
        lanes_8_8_8_8_vec l_75 = *(const lanes_8_8_8_8_vec_mem*)(&s6[v424[0]]);
        lanes_8_8_8_8_vec l_76 = *(const lanes_8_8_8_8_vec_mem*)(&s28[v424[0]]);
        lanes_8_8_8_8_vec l_77 = *(const lanes_8_8_8_8_vec_mem*)(&s20[v425[0]]);
        lanes_8_8_8_8_vec v298 = ((((v296 * v297) - (l_72 * ((v297 * l_73) / l_74))) * l_75) + (l_76 * l_77));
        double l_78s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_78s[k] = pw[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + (((r_25 * 6) + i_216) + 8))];
        lanes_8_8_8_8_vec l_78 = *(const lanes_8_8_8_8_vec_mem*)l_78s;
        acc_25 = (acc_25 + (((v296 + v298) + v298) * l_78));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s29[((((v_283 + i_216) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = acc_25;
    }
  }
  for (long long i_217 = 0; i_217 < 2; i_217 += 1) {
    int64_t v313 = (i_217 * 2);
    lanes_8_8_8_8_vec l_79 = *(const lanes_8_8_8_8_vec_mem*)(&s29[(((v313 + 1) * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s3[(((v313 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_79;
  }
  for (long long i_218 = 0; i_218 < 2; i_218 += 1) {
    int64_t v314 = (i_218 * 2);
    lanes_8_8_8_8_vec l_80 = *(const lanes_8_8_8_8_vec_mem*)(&s29[((v314 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s3[((((v314 + 1) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_80;
  }
  for (long long i_219 = 0; i_219 < 12; i_219 += 1) {
    int64_t v315 = (0 + i_219);
    lanes_8_8_8_8_vec l_81 = *(const lanes_8_8_8_8_vec_mem*)(&s3[((v315 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec r = l_81;
    for (long long k = 0; k < n; ++k) s0[(((((i + k) < 7 ? (i + k) : 7) * 12) + v315)) + 0] = r[k];
  }
}
static inline void SCALY_KERNEL_ctdt_scaly_problem_N8_walls_hess_lower(const double* u_s, const double* bar_x, const double* u_des, const double* pw, const double* physics, const double* dt, const double* lam_f, const double* lam_g, double* sphess_gamma_u_s_u_s, double* SCALY_W_f64) {
  (void)u_des;
  double s0[512];
  double s1[76];
  double s2[112];
  double s3[392];
  double* s4 = (SCALY_W_f64 + 12896);
  double* s5 = (SCALY_W_f64 + 16992);
  double* s6 = (SCALY_W_f64 + 51488);
  double* s7 = (SCALY_W_f64 + 53536);
  double* s8 = (SCALY_W_f64 + 8192);
  double* s9 = (SCALY_W_f64 + 48688);
  double* s10 = (SCALY_W_f64 + 21088);
  double* s11 = (SCALY_W_f64 + 45664);
  double* s12 = (SCALY_W_f64 + 63776);
  double* s13 = (SCALY_W_f64 + 25184);
  double* s14 = SCALY_W_f64;
  double* s15 = (SCALY_W_f64 + 55584);
  double s16[64];
  double s17[48];
  double* s18 = (SCALY_W_f64 + 64800);
  double s19[1024];
  double* s20 = (SCALY_W_f64 + 29280);
  static const uint8_t k_2[4] = {1, 0, 0, 0};
  static const int64_t k_3[4] = {1, 0, 0, 0};
  static const double k_4[2] = {0, 1};
  static const uint8_t k_5[4] = {0, 0, 0, 1};
  static const int64_t k_6[4] = {0, 0, 0, 1};
  static const uint8_t k_7[4] = {1, 0, 0, 1};
  static const uint8_t k_8[4] = {1, 1, 0, 1};
  static const uint8_t k_9[4] = {0, 1, 0, 0};
  static const int64_t k_10[4] = {0, 1, 0, 0};
  static const uint8_t k_11[4] = {0, 0, 1, 1};
  static const int64_t k_12[4] = {0, 0, 1, 2};
  static const double k_13[3] = {0, 1, -1};
  static const uint8_t k_14[4] = {0, 1, 1, 1};
  static const int64_t k_15[196] = {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 28, 29, 30, 31, 32, 33, 34, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48};
  static const int64_t k_16[196] = {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 49, 50, 51, 52, 53, 54, 55};
  double* s21 = (SCALY_W_f64 + 33376);
  double* s22 = (SCALY_W_f64 + 37472);
  double* s23 = (SCALY_W_f64 + 57632);
  double s24[1024];
  double* s25 = (SCALY_W_f64 + 41568);
  double s26[1024];
  double* s27 = (SCALY_W_f64 + 59680);
  double* s28 = (SCALY_W_f64 + 61728);
  double s29[48];
  double s30[48];
  double s31[48];
  double s32[48];
  double s33[48];
  double s34[48];
  double s35[48];
  double s36[48];
  double s37[48];
  double s38[48];
  double s39[48];
  double s40[48];
  double s41[48];
  double s42[48];
  double s43[48];
  double s44[48];
  double s45[48];
  double s46[48];
  double s47[48];
  double s48[48];
  double s49[48];
  double s50[48];
  double s51[48];
  double s52[48];
  double s53[48];
  double s54[48];
  double s55[48];
  double s56[48];
  double s57[48];
  double s58[48];
  double s59[48];
  double s60[48];
  double s61[48];
  double s62[48];
  double s63[48];
  double s64[48];
  double s65[48];
  double s66[48];
  double s67[48];
  double s68[48];
  double s69[48];
  double s70[48];
  double s71[48];
  double s72[48];
  double s73[48];
  double s74[48];
  double s75[48];
  double s76[48];
  double s77[48];
  double s78[48];
  double s79[48];
  double s80[48];
  double s81[48];
  double s82[48];
  double s83[48];
  double s84[48];
  double s85[48];
  double s86[48];
  static const int64_t k_27[175] = {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24};
  static const int64_t k_28[175] = {45, 46, 47, 48, 213, 214, 215, 216, 381, 382, 383, 384, 549, 550, 551, 552, 717, 718, 719, 720, 885, 886, 887, 888, 1053, 1054, 1055, 1056, 1218, 1219, 1220, 1221, 1222, 1223, 1224, 1386, 1387, 1388, 1389, 1390, 1391, 1392, 1554, 1555, 1556, 1557, 1558, 1559, 1560, 1722, 1723, 1724, 1725, 1726, 1727, 1728, 1890, 1891, 1892, 1893, 1894, 1895, 1896, 2058, 2059, 2060, 2061, 2062, 2063, 2064, 2226, 2227, 2228, 2229, 2230, 2231, 2232, 2394, 2395, 2396, 2397, 2398, 2399, 2400, 2562, 2563, 2564, 2565, 2566, 2567, 2568, 2730, 2731, 2732, 2733, 2734, 2735, 2736, 2898, 2899, 2900, 2901, 2902, 2903, 2904, 3066, 3067, 3068, 3069, 3070, 3071, 3072, 3234, 3235, 3236, 3237, 3238, 3239, 3240, 3402, 3403, 3404, 3405, 3406, 3407, 3408, 3570, 3571, 3572, 3573, 3574, 3575, 3576, 3738, 3739, 3740, 3741, 3742, 3743, 3744, 3906, 3907, 3908, 3909, 3910, 3911, 3912, 4074, 4075, 4076, 4077, 4078, 4079, 4080, 4242, 4243, 4244, 4245, 4246, 4247, 4248, 4410, 4411, 4412, 4413, 4414, 4415, 4416, 4578, 4579, 4580, 4581, 4582, 4583, 4584};
  static const int64_t k_29[175] = {2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 2, 0, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24};
  static const int64_t k_30[175] = {59, 60, 61, 62, 227, 228, 229, 230, 395, 396, 397, 398, 563, 564, 565, 566, 731, 732, 733, 734, 899, 900, 901, 902, 1067, 1068, 1069, 1070, 1232, 1233, 1234, 1235, 1236, 1237, 1238, 1400, 1401, 1402, 1403, 1404, 1405, 1406, 1568, 1569, 1570, 1571, 1572, 1573, 1574, 1736, 1737, 1738, 1739, 1740, 1741, 1742, 1904, 1905, 1906, 1907, 1908, 1909, 1910, 2072, 2073, 2074, 2075, 2076, 2077, 2078, 2240, 2241, 2242, 2243, 2244, 2245, 2246, 2408, 2409, 2410, 2411, 2412, 2413, 2414, 2576, 2577, 2578, 2579, 2580, 2581, 2582, 2744, 2745, 2746, 2747, 2748, 2749, 2750, 2912, 2913, 2914, 2915, 2916, 2917, 2918, 3080, 3081, 3082, 3083, 3084, 3085, 3086, 3248, 3249, 3250, 3251, 3252, 3253, 3254, 3416, 3417, 3418, 3419, 3420, 3421, 3422, 3584, 3585, 3586, 3587, 3588, 3589, 3590, 3752, 3753, 3754, 3755, 3756, 3757, 3758, 3920, 3921, 3922, 3923, 3924, 3925, 3926, 4088, 4089, 4090, 4091, 4092, 4093, 4094, 4256, 4257, 4258, 4259, 4260, 4261, 4262, 4424, 4425, 4426, 4427, 4428, 4429, 4430, 4592, 4593, 4594, 4595, 4596, 4597, 4598};
  static const int64_t k_31[175] = {3, 3, 3, 0, 3, 3, 3, 0, 3, 3, 3, 0, 3, 3, 3, 0, 3, 3, 3, 0, 3, 3, 3, 0, 3, 3, 3, 0, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24};
  static const int64_t k_32[175] = {73, 74, 75, 76, 241, 242, 243, 244, 409, 410, 411, 412, 577, 578, 579, 580, 745, 746, 747, 748, 913, 914, 915, 916, 1081, 1082, 1083, 1084, 1246, 1247, 1248, 1249, 1250, 1251, 1252, 1414, 1415, 1416, 1417, 1418, 1419, 1420, 1582, 1583, 1584, 1585, 1586, 1587, 1588, 1750, 1751, 1752, 1753, 1754, 1755, 1756, 1918, 1919, 1920, 1921, 1922, 1923, 1924, 2086, 2087, 2088, 2089, 2090, 2091, 2092, 2254, 2255, 2256, 2257, 2258, 2259, 2260, 2422, 2423, 2424, 2425, 2426, 2427, 2428, 2590, 2591, 2592, 2593, 2594, 2595, 2596, 2758, 2759, 2760, 2761, 2762, 2763, 2764, 2926, 2927, 2928, 2929, 2930, 2931, 2932, 3094, 3095, 3096, 3097, 3098, 3099, 3100, 3262, 3263, 3264, 3265, 3266, 3267, 3268, 3430, 3431, 3432, 3433, 3434, 3435, 3436, 3598, 3599, 3600, 3601, 3602, 3603, 3604, 3766, 3767, 3768, 3769, 3770, 3771, 3772, 3934, 3935, 3936, 3937, 3938, 3939, 3940, 4102, 4103, 4104, 4105, 4106, 4107, 4108, 4270, 4271, 4272, 4273, 4274, 4275, 4276, 4438, 4439, 4440, 4441, 4442, 4443, 4444, 4606, 4607, 4608, 4609, 4610, 4611, 4612};
  static const int64_t k_33[175] = {5, 5, 5, 4, 9, 9, 9, 8, 13, 13, 13, 12, 17, 17, 17, 16, 21, 21, 21, 20, 25, 25, 25, 24, 29, 29, 29, 28, 9, 9, 9, 9, 9, 9, 8, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 29, 29, 29, 29, 29, 29, 28};
  static const int64_t k_34[175] = {129, 130, 131, 132, 297, 298, 299, 300, 465, 466, 467, 468, 633, 634, 635, 636, 801, 802, 803, 804, 969, 970, 971, 972, 1137, 1138, 1139, 1140, 1302, 1303, 1304, 1305, 1306, 1307, 1308, 1470, 1471, 1472, 1473, 1474, 1475, 1476, 1638, 1639, 1640, 1641, 1642, 1643, 1644, 1806, 1807, 1808, 1809, 1810, 1811, 1812, 1974, 1975, 1976, 1977, 1978, 1979, 1980, 2142, 2143, 2144, 2145, 2146, 2147, 2148, 2310, 2311, 2312, 2313, 2314, 2315, 2316, 2478, 2479, 2480, 2481, 2482, 2483, 2484, 2646, 2647, 2648, 2649, 2650, 2651, 2652, 2814, 2815, 2816, 2817, 2818, 2819, 2820, 2982, 2983, 2984, 2985, 2986, 2987, 2988, 3150, 3151, 3152, 3153, 3154, 3155, 3156, 3318, 3319, 3320, 3321, 3322, 3323, 3324, 3486, 3487, 3488, 3489, 3490, 3491, 3492, 3654, 3655, 3656, 3657, 3658, 3659, 3660, 3822, 3823, 3824, 3825, 3826, 3827, 3828, 3990, 3991, 3992, 3993, 3994, 3995, 3996, 4158, 4159, 4160, 4161, 4162, 4163, 4164, 4326, 4327, 4328, 4329, 4330, 4331, 4332, 4494, 4495, 4496, 4497, 4498, 4499, 4500, 4662, 4663, 4664, 4665, 4666, 4667, 4668};
  static const int64_t k_35[175] = {6, 6, 6, 4, 10, 10, 10, 8, 14, 14, 14, 12, 18, 18, 18, 16, 22, 22, 22, 20, 26, 26, 26, 24, 30, 30, 30, 28, 10, 10, 10, 10, 10, 10, 8, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 28};
  static const int64_t k_36[175] = {143, 144, 145, 146, 311, 312, 313, 314, 479, 480, 481, 482, 647, 648, 649, 650, 815, 816, 817, 818, 983, 984, 985, 986, 1151, 1152, 1153, 1154, 1316, 1317, 1318, 1319, 1320, 1321, 1322, 1484, 1485, 1486, 1487, 1488, 1489, 1490, 1652, 1653, 1654, 1655, 1656, 1657, 1658, 1820, 1821, 1822, 1823, 1824, 1825, 1826, 1988, 1989, 1990, 1991, 1992, 1993, 1994, 2156, 2157, 2158, 2159, 2160, 2161, 2162, 2324, 2325, 2326, 2327, 2328, 2329, 2330, 2492, 2493, 2494, 2495, 2496, 2497, 2498, 2660, 2661, 2662, 2663, 2664, 2665, 2666, 2828, 2829, 2830, 2831, 2832, 2833, 2834, 2996, 2997, 2998, 2999, 3000, 3001, 3002, 3164, 3165, 3166, 3167, 3168, 3169, 3170, 3332, 3333, 3334, 3335, 3336, 3337, 3338, 3500, 3501, 3502, 3503, 3504, 3505, 3506, 3668, 3669, 3670, 3671, 3672, 3673, 3674, 3836, 3837, 3838, 3839, 3840, 3841, 3842, 4004, 4005, 4006, 4007, 4008, 4009, 4010, 4172, 4173, 4174, 4175, 4176, 4177, 4178, 4340, 4341, 4342, 4343, 4344, 4345, 4346, 4508, 4509, 4510, 4511, 4512, 4513, 4514, 4676, 4677, 4678, 4679, 4680, 4681, 4682};
  static const int64_t k_37[175] = {7, 7, 7, 4, 11, 11, 11, 8, 15, 15, 15, 12, 19, 19, 19, 16, 23, 23, 23, 20, 27, 27, 27, 24, 31, 31, 31, 28, 11, 11, 11, 11, 11, 11, 8, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 31, 31, 31, 31, 31, 31, 28};
  static const int64_t k_38[175] = {157, 158, 159, 160, 325, 326, 327, 328, 493, 494, 495, 496, 661, 662, 663, 664, 829, 830, 831, 832, 997, 998, 999, 1000, 1165, 1166, 1167, 1168, 1330, 1331, 1332, 1333, 1334, 1335, 1336, 1498, 1499, 1500, 1501, 1502, 1503, 1504, 1666, 1667, 1668, 1669, 1670, 1671, 1672, 1834, 1835, 1836, 1837, 1838, 1839, 1840, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2170, 2171, 2172, 2173, 2174, 2175, 2176, 2338, 2339, 2340, 2341, 2342, 2343, 2344, 2506, 2507, 2508, 2509, 2510, 2511, 2512, 2674, 2675, 2676, 2677, 2678, 2679, 2680, 2842, 2843, 2844, 2845, 2846, 2847, 2848, 3010, 3011, 3012, 3013, 3014, 3015, 3016, 3178, 3179, 3180, 3181, 3182, 3183, 3184, 3346, 3347, 3348, 3349, 3350, 3351, 3352, 3514, 3515, 3516, 3517, 3518, 3519, 3520, 3682, 3683, 3684, 3685, 3686, 3687, 3688, 3850, 3851, 3852, 3853, 3854, 3855, 3856, 4018, 4019, 4020, 4021, 4022, 4023, 4024, 4186, 4187, 4188, 4189, 4190, 4191, 4192, 4354, 4355, 4356, 4357, 4358, 4359, 4360, 4522, 4523, 4524, 4525, 4526, 4527, 4528, 4690, 4691, 4692, 4693, 4694, 4695, 4696};
  static const int64_t k_39[4] = {0, 1, 1, 0};
  static const int64_t k_40[4] = {2, 2, 2, 0};
  static const int64_t k_41[4] = {3, 3, 3, 0};
  static const int64_t k_42[189] = {1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 25, 25, 25, 25, 25, 25};
  static const int64_t k_43[189] = {49, 50, 51, 52, 53, 54, 55, 217, 218, 219, 220, 221, 222, 223, 385, 386, 387, 388, 389, 390, 391, 553, 554, 555, 556, 557, 558, 559, 721, 722, 723, 724, 725, 726, 727, 889, 890, 891, 892, 893, 894, 895, 1057, 1058, 1059, 1060, 1061, 1062, 1225, 1226, 1227, 1228, 1229, 1230, 1231, 1393, 1394, 1395, 1396, 1397, 1398, 1399, 1561, 1562, 1563, 1564, 1565, 1566, 1567, 1729, 1730, 1731, 1732, 1733, 1734, 1735, 1897, 1898, 1899, 1900, 1901, 1902, 1903, 2065, 2066, 2067, 2068, 2069, 2070, 2233, 2234, 2235, 2236, 2237, 2238, 2239, 2401, 2402, 2403, 2404, 2405, 2406, 2407, 2569, 2570, 2571, 2572, 2573, 2574, 2575, 2737, 2738, 2739, 2740, 2741, 2742, 2743, 2905, 2906, 2907, 2908, 2909, 2910, 3073, 3074, 3075, 3076, 3077, 3078, 3079, 3241, 3242, 3243, 3244, 3245, 3246, 3247, 3409, 3410, 3411, 3412, 3413, 3414, 3415, 3577, 3578, 3579, 3580, 3581, 3582, 3745, 3746, 3747, 3748, 3749, 3750, 3751, 3913, 3914, 3915, 3916, 3917, 3918, 3919, 4081, 4082, 4083, 4084, 4085, 4086, 4249, 4250, 4251, 4252, 4253, 4254, 4255, 4417, 4418, 4419, 4420, 4421, 4422, 4585, 4586, 4587, 4588, 4589, 4590};
  static const int64_t k_44[189] = {2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 26, 26, 26, 26, 26, 26};
  static const int64_t k_45[189] = {63, 64, 65, 66, 67, 68, 69, 231, 232, 233, 234, 235, 236, 237, 399, 400, 401, 402, 403, 404, 405, 567, 568, 569, 570, 571, 572, 573, 735, 736, 737, 738, 739, 740, 741, 903, 904, 905, 906, 907, 908, 909, 1071, 1072, 1073, 1074, 1075, 1076, 1239, 1240, 1241, 1242, 1243, 1244, 1245, 1407, 1408, 1409, 1410, 1411, 1412, 1413, 1575, 1576, 1577, 1578, 1579, 1580, 1581, 1743, 1744, 1745, 1746, 1747, 1748, 1749, 1911, 1912, 1913, 1914, 1915, 1916, 1917, 2079, 2080, 2081, 2082, 2083, 2084, 2247, 2248, 2249, 2250, 2251, 2252, 2253, 2415, 2416, 2417, 2418, 2419, 2420, 2421, 2583, 2584, 2585, 2586, 2587, 2588, 2589, 2751, 2752, 2753, 2754, 2755, 2756, 2757, 2919, 2920, 2921, 2922, 2923, 2924, 3087, 3088, 3089, 3090, 3091, 3092, 3093, 3255, 3256, 3257, 3258, 3259, 3260, 3261, 3423, 3424, 3425, 3426, 3427, 3428, 3429, 3591, 3592, 3593, 3594, 3595, 3596, 3759, 3760, 3761, 3762, 3763, 3764, 3765, 3927, 3928, 3929, 3930, 3931, 3932, 3933, 4095, 4096, 4097, 4098, 4099, 4100, 4263, 4264, 4265, 4266, 4267, 4268, 4269, 4431, 4432, 4433, 4434, 4435, 4436, 4599, 4600, 4601, 4602, 4603, 4604};
  static const int64_t k_46[189] = {3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 27, 27, 27, 27, 27, 27};
  static const int64_t k_47[189] = {77, 78, 79, 80, 81, 82, 83, 245, 246, 247, 248, 249, 250, 251, 413, 414, 415, 416, 417, 418, 419, 581, 582, 583, 584, 585, 586, 587, 749, 750, 751, 752, 753, 754, 755, 917, 918, 919, 920, 921, 922, 923, 1085, 1086, 1087, 1088, 1089, 1090, 1253, 1254, 1255, 1256, 1257, 1258, 1259, 1421, 1422, 1423, 1424, 1425, 1426, 1427, 1589, 1590, 1591, 1592, 1593, 1594, 1595, 1757, 1758, 1759, 1760, 1761, 1762, 1763, 1925, 1926, 1927, 1928, 1929, 1930, 1931, 2093, 2094, 2095, 2096, 2097, 2098, 2261, 2262, 2263, 2264, 2265, 2266, 2267, 2429, 2430, 2431, 2432, 2433, 2434, 2435, 2597, 2598, 2599, 2600, 2601, 2602, 2603, 2765, 2766, 2767, 2768, 2769, 2770, 2771, 2933, 2934, 2935, 2936, 2937, 2938, 3101, 3102, 3103, 3104, 3105, 3106, 3107, 3269, 3270, 3271, 3272, 3273, 3274, 3275, 3437, 3438, 3439, 3440, 3441, 3442, 3443, 3605, 3606, 3607, 3608, 3609, 3610, 3773, 3774, 3775, 3776, 3777, 3778, 3779, 3941, 3942, 3943, 3944, 3945, 3946, 3947, 4109, 4110, 4111, 4112, 4113, 4114, 4277, 4278, 4279, 4280, 4281, 4282, 4283, 4445, 4446, 4447, 4448, 4449, 4450, 4613, 4614, 4615, 4616, 4617, 4618};
  static const int64_t k_48[189] = {5, 5, 5, 5, 5, 5, 4, 9, 9, 9, 9, 9, 9, 8, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 9, 9, 9, 9, 9, 9, 8, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29};
  static const int64_t k_49[189] = {133, 134, 135, 136, 137, 138, 139, 301, 302, 303, 304, 305, 306, 307, 469, 470, 471, 472, 473, 474, 475, 637, 638, 639, 640, 641, 642, 643, 805, 806, 807, 808, 809, 810, 811, 973, 974, 975, 976, 977, 978, 979, 1141, 1142, 1143, 1144, 1145, 1146, 1309, 1310, 1311, 1312, 1313, 1314, 1315, 1477, 1478, 1479, 1480, 1481, 1482, 1483, 1645, 1646, 1647, 1648, 1649, 1650, 1651, 1813, 1814, 1815, 1816, 1817, 1818, 1819, 1981, 1982, 1983, 1984, 1985, 1986, 1987, 2149, 2150, 2151, 2152, 2153, 2154, 2317, 2318, 2319, 2320, 2321, 2322, 2323, 2485, 2486, 2487, 2488, 2489, 2490, 2491, 2653, 2654, 2655, 2656, 2657, 2658, 2659, 2821, 2822, 2823, 2824, 2825, 2826, 2827, 2989, 2990, 2991, 2992, 2993, 2994, 3157, 3158, 3159, 3160, 3161, 3162, 3163, 3325, 3326, 3327, 3328, 3329, 3330, 3331, 3493, 3494, 3495, 3496, 3497, 3498, 3499, 3661, 3662, 3663, 3664, 3665, 3666, 3829, 3830, 3831, 3832, 3833, 3834, 3835, 3997, 3998, 3999, 4000, 4001, 4002, 4003, 4165, 4166, 4167, 4168, 4169, 4170, 4333, 4334, 4335, 4336, 4337, 4338, 4339, 4501, 4502, 4503, 4504, 4505, 4506, 4669, 4670, 4671, 4672, 4673, 4674};
  static const int64_t k_50[189] = {6, 6, 6, 6, 6, 6, 4, 10, 10, 10, 10, 10, 10, 8, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 10, 10, 10, 10, 10, 10, 8, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30};
  static const int64_t k_51[189] = {147, 148, 149, 150, 151, 152, 153, 315, 316, 317, 318, 319, 320, 321, 483, 484, 485, 486, 487, 488, 489, 651, 652, 653, 654, 655, 656, 657, 819, 820, 821, 822, 823, 824, 825, 987, 988, 989, 990, 991, 992, 993, 1155, 1156, 1157, 1158, 1159, 1160, 1323, 1324, 1325, 1326, 1327, 1328, 1329, 1491, 1492, 1493, 1494, 1495, 1496, 1497, 1659, 1660, 1661, 1662, 1663, 1664, 1665, 1827, 1828, 1829, 1830, 1831, 1832, 1833, 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2163, 2164, 2165, 2166, 2167, 2168, 2331, 2332, 2333, 2334, 2335, 2336, 2337, 2499, 2500, 2501, 2502, 2503, 2504, 2505, 2667, 2668, 2669, 2670, 2671, 2672, 2673, 2835, 2836, 2837, 2838, 2839, 2840, 2841, 3003, 3004, 3005, 3006, 3007, 3008, 3171, 3172, 3173, 3174, 3175, 3176, 3177, 3339, 3340, 3341, 3342, 3343, 3344, 3345, 3507, 3508, 3509, 3510, 3511, 3512, 3513, 3675, 3676, 3677, 3678, 3679, 3680, 3843, 3844, 3845, 3846, 3847, 3848, 3849, 4011, 4012, 4013, 4014, 4015, 4016, 4017, 4179, 4180, 4181, 4182, 4183, 4184, 4347, 4348, 4349, 4350, 4351, 4352, 4353, 4515, 4516, 4517, 4518, 4519, 4520, 4683, 4684, 4685, 4686, 4687, 4688};
  static const int64_t k_52[189] = {7, 7, 7, 7, 7, 7, 4, 11, 11, 11, 11, 11, 11, 8, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 11, 11, 11, 11, 11, 11, 8, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31};
  static const int64_t k_53[189] = {161, 162, 163, 164, 165, 166, 167, 329, 330, 331, 332, 333, 334, 335, 497, 498, 499, 500, 501, 502, 503, 665, 666, 667, 668, 669, 670, 671, 833, 834, 835, 836, 837, 838, 839, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1169, 1170, 1171, 1172, 1173, 1174, 1337, 1338, 1339, 1340, 1341, 1342, 1343, 1505, 1506, 1507, 1508, 1509, 1510, 1511, 1673, 1674, 1675, 1676, 1677, 1678, 1679, 1841, 1842, 1843, 1844, 1845, 1846, 1847, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2177, 2178, 2179, 2180, 2181, 2182, 2345, 2346, 2347, 2348, 2349, 2350, 2351, 2513, 2514, 2515, 2516, 2517, 2518, 2519, 2681, 2682, 2683, 2684, 2685, 2686, 2687, 2849, 2850, 2851, 2852, 2853, 2854, 2855, 3017, 3018, 3019, 3020, 3021, 3022, 3185, 3186, 3187, 3188, 3189, 3190, 3191, 3353, 3354, 3355, 3356, 3357, 3358, 3359, 3521, 3522, 3523, 3524, 3525, 3526, 3527, 3689, 3690, 3691, 3692, 3693, 3694, 3857, 3858, 3859, 3860, 3861, 3862, 3863, 4025, 4026, 4027, 4028, 4029, 4030, 4031, 4193, 4194, 4195, 4196, 4197, 4198, 4361, 4362, 4363, 4364, 4365, 4366, 4367, 4529, 4530, 4531, 4532, 4533, 4534, 4697, 4698, 4699, 4700, 4701, 4702};
  static const int64_t k_54[7] = {4, 4, 5, 4, 5, 5, 4};
  static const int64_t k_55[7] = {4, 4, 6, 6, 6, 6, 4};
  static const int64_t k_56[7] = {4, 4, 7, 7, 7, 7, 4};
  static const int64_t k_57[673] = {0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 19, 21, 24, 27, 30, 33, 36, 39, 42, 46, 50, 54, 58, 62, 66, 70, 75, 80, 85, 90, 95, 100, 105, 111, 117, 123, 129, 135, 141, 147, 148, 149, 150, 151, 152, 153, 154, 156, 158, 160, 162, 164, 166, 168, 171, 174, 177, 180, 183, 186, 189, 193, 197, 201, 205, 209, 213, 217, 222, 227, 232, 237, 242, 247, 252, 258, 264, 270, 276, 282, 288, 294, 295, 296, 297, 298, 299, 300, 301, 303, 305, 307, 309, 311, 313, 315, 318, 321, 324, 327, 330, 333, 336, 340, 344, 348, 352, 356, 360, 364, 369, 374, 379, 384, 389, 394, 399, 405, 411, 417, 423, 429, 435, 441, 442, 443, 444, 445, 446, 447, 448, 450, 452, 454, 456, 458, 460, 462, 465, 468, 471, 474, 477, 480, 483, 487, 491, 495, 499, 503, 507, 511, 516, 521, 526, 531, 536, 541, 546, 552, 558, 564, 570, 576, 582, 588, 589, 590, 591, 592, 593, 594, 595, 597, 599, 601, 603, 605, 607, 609, 612, 615, 618, 621, 624, 627, 630, 634, 638, 642, 646, 650, 654, 658, 663, 668, 673, 678, 683, 688, 693, 699, 705, 711, 717, 723, 729, 735, 736, 737, 738, 739, 740, 741, 742, 744, 746, 748, 750, 752, 754, 756, 759, 762, 765, 768, 771, 774, 777, 781, 785, 789, 793, 797, 801, 805, 810, 815, 820, 825, 830, 835, 840, 846, 852, 858, 864, 870, 876, 882, 883, 884, 885, 886, 887, 888, 889, 891, 893, 895, 897, 899, 901, 903, 906, 909, 912, 915, 918, 921, 924, 928, 932, 936, 940, 944, 948, 952, 957, 962, 967, 972, 977, 982, 987, 993, 999, 1005, 1011, 1017, 1023, 1029, 1030, 1031, 1032, 1033, 1034, 1035, 1036, 1038, 1040, 1042, 1044, 1046, 1048, 1050, 1053, 1056, 1059, 1062, 1065, 1068, 1071, 1075, 1079, 1083, 1087, 1091, 1095, 1099, 1104, 1109, 1114, 1119, 1124, 1129, 1134, 1140, 1146, 1152, 1158, 1164, 1170, 1176, 1177, 1178, 1179, 1180, 1181, 1182, 1183, 1185, 1187, 1189, 1191, 1193, 1195, 1197, 1200, 1203, 1206, 1209, 1212, 1215, 1218, 1222, 1226, 1230, 1234, 1238, 1242, 1246, 1251, 1256, 1261, 1266, 1271, 1276, 1281, 1287, 1293, 1299, 1305, 1311, 1317, 1323, 1324, 1325, 1326, 1327, 1328, 1329, 1330, 1332, 1334, 1336, 1338, 1340, 1342, 1344, 1347, 1350, 1353, 1356, 1359, 1362, 1365, 1369, 1373, 1377, 1381, 1385, 1389, 1393, 1398, 1403, 1408, 1413, 1418, 1423, 1428, 1434, 1440, 1446, 1452, 1458, 1464, 1470, 1471, 1472, 1473, 1474, 1475, 1476, 1477, 1479, 1481, 1483, 1485, 1487, 1489, 1491, 1494, 1497, 1500, 1503, 1506, 1509, 1512, 1516, 1520, 1524, 1528, 1532, 1536, 1540, 1545, 1550, 1555, 1560, 1565, 1570, 1575, 1581, 1587, 1593, 1599, 1605, 1611, 1617, 1618, 1619, 1620, 1621, 1622, 1623, 1624, 1626, 1628, 1630, 1632, 1634, 1636, 1638, 1641, 1644, 1647, 1650, 1653, 1656, 1659, 1663, 1667, 1671, 1675, 1679, 1683, 1687, 1692, 1697, 1702, 1707, 1712, 1717, 1722, 1728, 1734, 1740, 1746, 1752, 1758, 1764, 1765, 1766, 1767, 1768, 1769, 1770, 1771, 1773, 1775, 1777, 1779, 1781, 1783, 1785, 1788, 1791, 1794, 1797, 1800, 1803, 1806, 1810, 1814, 1818, 1822, 1826, 1830, 1834, 1839, 1844, 1849, 1854, 1859, 1864, 1869, 1875, 1881, 1887, 1893, 1899, 1905, 1911, 1912, 1913, 1914, 1915, 1916, 1917, 1918, 1920, 1922, 1924, 1926, 1928, 1930, 1932, 1935, 1938, 1941, 1944, 1947, 1950, 1953, 1957, 1961, 1965, 1969, 1973, 1977, 1981, 1986, 1991, 1996, 2001, 2006, 2011, 2016, 2022, 2028, 2034, 2040, 2046, 2052, 2058, 2059, 2060, 2061, 2062, 2063, 2064, 2065, 2067, 2069, 2071, 2073, 2075, 2077, 2079, 2082, 2085, 2088, 2091, 2094, 2097, 2100, 2104, 2108, 2112, 2116, 2120, 2124, 2128, 2133, 2138, 2143, 2148, 2153, 2158, 2163, 2169, 2175, 2181, 2187, 2193, 2199, 2205, 2206, 2207, 2208, 2209, 2210, 2211, 2212, 2214, 2216, 2218, 2220, 2222, 2224, 2226, 2229, 2232, 2235, 2238, 2241, 2244, 2247, 2251, 2255, 2259, 2263, 2267, 2271, 2275, 2280, 2285, 2290, 2295, 2300, 2305, 2310, 2316, 2322, 2328, 2334, 2340, 2346, 2352};
  static const int64_t k_58[189] = {0, 1, 2, 3, 4, 5, 6, 7, 48, 8, 49, 9, 50, 10, 51, 11, 52, 12, 53, 13, 54, 14, 55, 89, 15, 56, 90, 16, 57, 91, 17, 58, 92, 18, 59, 93, 19, 60, 94, 20, 61, 95, 21, 62, 96, 123, 22, 63, 97, 124, 23, 64, 98, 125, 24, 65, 99, 126, 25, 66, 100, 127, 26, 67, 101, 128, 27, 68, 102, 129, 28, 69, 103, 130, 150, 29, 70, 104, 131, 151, 30, 71, 105, 132, 152, 31, 72, 106, 133, 153, 32, 73, 107, 134, 154, 33, 74, 108, 135, 155, 34, 75, 109, 136, 156, 35, 76, 110, 137, 157, 170, 36, 77, 111, 138, 158, 171, 37, 78, 112, 139, 159, 172, 38, 79, 113, 140, 160, 173, 39, 80, 114, 141, 161, 174, 40, 81, 115, 142, 162, 175, 41, 82, 116, 143, 163, 176, 42, 83, 117, 144, 164, 177, 183, 43, 84, 118, 145, 165, 178, 184, 44, 85, 119, 146, 166, 179, 185, 45, 86, 120, 147, 167, 180, 186, 46, 87, 121, 148, 168, 181, 187, 47, 88, 122, 149, 169, 182, 188};
  static const int64_t k_59[673] = {0, 6, 12, 18, 24, 30, 36, 42, 47, 52, 57, 62, 67, 72, 77, 81, 85, 89, 93, 97, 101, 105, 108, 111, 114, 117, 120, 123, 126, 128, 130, 132, 134, 136, 138, 140, 141, 142, 143, 144, 145, 146, 147, 153, 159, 165, 171, 177, 183, 189, 194, 199, 204, 209, 214, 219, 224, 228, 232, 236, 240, 244, 248, 252, 255, 258, 261, 264, 267, 270, 273, 275, 277, 279, 281, 283, 285, 287, 288, 289, 290, 291, 292, 293, 294, 300, 306, 312, 318, 324, 330, 336, 341, 346, 351, 356, 361, 366, 371, 375, 379, 383, 387, 391, 395, 399, 402, 405, 408, 411, 414, 417, 420, 422, 424, 426, 428, 430, 432, 434, 435, 436, 437, 438, 439, 440, 441, 447, 453, 459, 465, 471, 477, 483, 488, 493, 498, 503, 508, 513, 518, 522, 526, 530, 534, 538, 542, 546, 549, 552, 555, 558, 561, 564, 567, 569, 571, 573, 575, 577, 579, 581, 582, 583, 584, 585, 586, 587, 588, 594, 600, 606, 612, 618, 624, 630, 635, 640, 645, 650, 655, 660, 665, 669, 673, 677, 681, 685, 689, 693, 696, 699, 702, 705, 708, 711, 714, 716, 718, 720, 722, 724, 726, 728, 729, 730, 731, 732, 733, 734, 735, 741, 747, 753, 759, 765, 771, 777, 782, 787, 792, 797, 802, 807, 812, 816, 820, 824, 828, 832, 836, 840, 843, 846, 849, 852, 855, 858, 861, 863, 865, 867, 869, 871, 873, 875, 876, 877, 878, 879, 880, 881, 882, 888, 894, 900, 906, 912, 918, 924, 929, 934, 939, 944, 949, 954, 959, 963, 967, 971, 975, 979, 983, 987, 990, 993, 996, 999, 1002, 1005, 1008, 1010, 1012, 1014, 1016, 1018, 1020, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029, 1035, 1041, 1047, 1053, 1059, 1065, 1071, 1076, 1081, 1086, 1091, 1096, 1101, 1106, 1110, 1114, 1118, 1122, 1126, 1130, 1134, 1137, 1140, 1143, 1146, 1149, 1152, 1155, 1157, 1159, 1161, 1163, 1165, 1167, 1169, 1170, 1171, 1172, 1173, 1174, 1175, 1176, 1182, 1188, 1194, 1200, 1206, 1212, 1218, 1223, 1228, 1233, 1238, 1243, 1248, 1253, 1257, 1261, 1265, 1269, 1273, 1277, 1281, 1284, 1287, 1290, 1293, 1296, 1299, 1302, 1304, 1306, 1308, 1310, 1312, 1314, 1316, 1317, 1318, 1319, 1320, 1321, 1322, 1323, 1329, 1335, 1341, 1347, 1353, 1359, 1365, 1370, 1375, 1380, 1385, 1390, 1395, 1400, 1404, 1408, 1412, 1416, 1420, 1424, 1428, 1431, 1434, 1437, 1440, 1443, 1446, 1449, 1451, 1453, 1455, 1457, 1459, 1461, 1463, 1464, 1465, 1466, 1467, 1468, 1469, 1470, 1476, 1482, 1488, 1494, 1500, 1506, 1512, 1517, 1522, 1527, 1532, 1537, 1542, 1547, 1551, 1555, 1559, 1563, 1567, 1571, 1575, 1578, 1581, 1584, 1587, 1590, 1593, 1596, 1598, 1600, 1602, 1604, 1606, 1608, 1610, 1611, 1612, 1613, 1614, 1615, 1616, 1617, 1623, 1629, 1635, 1641, 1647, 1653, 1659, 1664, 1669, 1674, 1679, 1684, 1689, 1694, 1698, 1702, 1706, 1710, 1714, 1718, 1722, 1725, 1728, 1731, 1734, 1737, 1740, 1743, 1745, 1747, 1749, 1751, 1753, 1755, 1757, 1758, 1759, 1760, 1761, 1762, 1763, 1764, 1770, 1776, 1782, 1788, 1794, 1800, 1806, 1811, 1816, 1821, 1826, 1831, 1836, 1841, 1845, 1849, 1853, 1857, 1861, 1865, 1869, 1872, 1875, 1878, 1881, 1884, 1887, 1890, 1892, 1894, 1896, 1898, 1900, 1902, 1904, 1905, 1906, 1907, 1908, 1909, 1910, 1911, 1917, 1923, 1929, 1935, 1941, 1947, 1953, 1958, 1963, 1968, 1973, 1978, 1983, 1988, 1992, 1996, 2000, 2004, 2008, 2012, 2016, 2019, 2022, 2025, 2028, 2031, 2034, 2037, 2039, 2041, 2043, 2045, 2047, 2049, 2051, 2052, 2053, 2054, 2055, 2056, 2057, 2058, 2064, 2070, 2076, 2082, 2088, 2094, 2100, 2105, 2110, 2115, 2120, 2125, 2130, 2135, 2139, 2143, 2147, 2151, 2155, 2159, 2163, 2166, 2169, 2172, 2175, 2178, 2181, 2184, 2186, 2188, 2190, 2192, 2194, 2196, 2198, 2199, 2200, 2201, 2202, 2203, 2204, 2205, 2211, 2217, 2223, 2229, 2235, 2241, 2247, 2252, 2257, 2262, 2267, 2272, 2277, 2282, 2286, 2290, 2294, 2298, 2302, 2306, 2310, 2313, 2316, 2319, 2322, 2325, 2328, 2331, 2333, 2335, 2337, 2339, 2341, 2343, 2345, 2346, 2347, 2348, 2349, 2350, 2351, 2352};
  static const int64_t k_60[175] = {0, 4, 8, 12, 16, 20, 24, 1, 5, 9, 13, 17, 21, 25, 2, 6, 10, 14, 18, 22, 26, 3, 7, 11, 15, 19, 23, 27, 28, 35, 42, 49, 56, 63, 29, 36, 43, 50, 57, 64, 30, 37, 44, 51, 58, 65, 31, 38, 45, 52, 59, 66, 32, 39, 46, 53, 60, 67, 33, 40, 47, 54, 61, 68, 34, 41, 48, 55, 62, 69, 70, 77, 84, 91, 98, 71, 78, 85, 92, 99, 72, 79, 86, 93, 100, 73, 80, 87, 94, 101, 74, 81, 88, 95, 102, 75, 82, 89, 96, 103, 76, 83, 90, 97, 104, 105, 112, 119, 126, 106, 113, 120, 127, 107, 114, 121, 128, 108, 115, 122, 129, 109, 116, 123, 130, 110, 117, 124, 131, 111, 118, 125, 132, 133, 140, 147, 134, 141, 148, 135, 142, 149, 136, 143, 150, 137, 144, 151, 138, 145, 152, 139, 146, 153, 154, 161, 155, 162, 156, 163, 157, 164, 158, 165, 159, 166, 160, 167, 168, 169, 170, 171, 172, 173, 174};
  static const int64_t k_61[6] = {28, 28, 29, 28, 29, 29};
  static const int64_t k_62[6] = {28, 28, 30, 30, 30, 30};
  static const int64_t k_63[6] = {28, 28, 31, 31, 31, 31};
  static const int64_t k_64[7] = {42, 83, 117, 144, 164, 177, 183};
  static const uint8_t k_65[56] = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  static const int64_t k_66[57] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 19, 21, 24, 27, 30, 33, 36, 39, 42, 46, 50, 54, 58, 62, 66, 70, 75, 80, 85, 90, 95, 100, 105, 111, 117, 123, 129, 135, 141, 147, 154, 161, 168, 175, 182, 189, 196};
  static const int64_t k_67[196] = {7, 8, 9, 10, 11, 12, 13, 21, 105, 22, 106, 23, 107, 24, 108, 25, 109, 26, 110, 27, 111, 35, 119, 189, 36, 120, 190, 37, 121, 191, 38, 122, 192, 39, 123, 193, 40, 124, 194, 41, 125, 195, 49, 133, 203, 259, 50, 134, 204, 260, 51, 135, 205, 261, 52, 136, 206, 262, 53, 137, 207, 263, 54, 138, 208, 264, 55, 139, 209, 265, 63, 147, 217, 273, 315, 64, 148, 218, 274, 316, 65, 149, 219, 275, 317, 66, 150, 220, 276, 318, 67, 151, 221, 277, 319, 68, 152, 222, 278, 320, 69, 153, 223, 279, 321, 77, 161, 231, 287, 329, 357, 78, 162, 232, 288, 330, 358, 79, 163, 233, 289, 331, 359, 80, 164, 234, 290, 332, 360, 81, 165, 235, 291, 333, 361, 82, 166, 236, 292, 334, 362, 83, 167, 237, 293, 335, 363, 91, 175, 245, 301, 343, 371, 385, 92, 176, 246, 302, 344, 372, 386, 93, 177, 247, 303, 345, 373, 387, 94, 178, 248, 304, 346, 374, 388, 95, 179, 249, 305, 347, 375, 389, 96, 180, 250, 306, 348, 376, 390, 97, 181, 251, 307, 349, 377, 391};
  static const uint8_t k_68[56] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
  static const int64_t k_69[57] = {0, 7, 14, 21, 28, 35, 42, 49, 55, 61, 67, 73, 79, 85, 91, 96, 101, 106, 111, 116, 121, 126, 130, 134, 138, 142, 146, 150, 154, 157, 160, 163, 166, 169, 172, 175, 177, 179, 181, 183, 185, 187, 189, 190, 191, 192, 193, 194, 195, 196, 196, 196, 196, 196, 196, 196, 196};
  static const int64_t k_70[196] = {0, 14, 28, 42, 56, 70, 84, 1, 15, 29, 43, 57, 71, 85, 2, 16, 30, 44, 58, 72, 86, 3, 17, 31, 45, 59, 73, 87, 4, 18, 32, 46, 60, 74, 88, 5, 19, 33, 47, 61, 75, 89, 6, 20, 34, 48, 62, 76, 90, 98, 112, 126, 140, 154, 168, 99, 113, 127, 141, 155, 169, 100, 114, 128, 142, 156, 170, 101, 115, 129, 143, 157, 171, 102, 116, 130, 144, 158, 172, 103, 117, 131, 145, 159, 173, 104, 118, 132, 146, 160, 174, 182, 196, 210, 224, 238, 183, 197, 211, 225, 239, 184, 198, 212, 226, 240, 185, 199, 213, 227, 241, 186, 200, 214, 228, 242, 187, 201, 215, 229, 243, 188, 202, 216, 230, 244, 252, 266, 280, 294, 253, 267, 281, 295, 254, 268, 282, 296, 255, 269, 283, 297, 256, 270, 284, 298, 257, 271, 285, 299, 258, 272, 286, 300, 308, 322, 336, 309, 323, 337, 310, 324, 338, 311, 325, 339, 312, 326, 340, 313, 327, 341, 314, 328, 342, 350, 364, 351, 365, 352, 366, 353, 367, 354, 368, 355, 369, 356, 370, 378, 379, 380, 381, 382, 383, 384};
  static const int64_t k_73[60] = {3, 4, 6, 7, 10, 11, 12, 13, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 45, 46, 47, 48, 49, 50, 51, 52, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75};
  static const int64_t k_74[60] = {10, 66, 10, 66, 17, 73, 129, 185, 17, 73, 129, 185, 24, 80, 136, 192, 248, 304, 24, 80, 136, 192, 248, 304, 31, 87, 143, 199, 255, 311, 367, 423, 31, 87, 143, 199, 255, 311, 367, 423, 38, 94, 150, 206, 262, 318, 374, 430, 486, 542, 38, 94, 150, 206, 262, 318, 374, 430, 486, 542};
  static const int64_t k_75[60] = {16, 16, 17, 17, 28, 28, 28, 28, 29, 29, 29, 29, 40, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 52, 52, 52, 52, 52, 52, 52, 52, 53, 53, 53, 53, 53, 53, 53, 53, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65};
  static const int64_t k_76[60] = {11, 67, 11, 67, 18, 74, 130, 186, 18, 74, 130, 186, 25, 81, 137, 193, 249, 305, 25, 81, 137, 193, 249, 305, 32, 88, 144, 200, 256, 312, 368, 424, 32, 88, 144, 200, 256, 312, 368, 424, 39, 95, 151, 207, 263, 319, 375, 431, 487, 543, 39, 95, 151, 207, 263, 319, 375, 431, 487, 543};
  static const int64_t k_77[60] = {18, 18, 19, 19, 30, 30, 30, 30, 31, 31, 31, 31, 42, 42, 42, 42, 42, 42, 43, 43, 43, 43, 43, 43, 54, 54, 54, 54, 54, 54, 54, 54, 55, 55, 55, 55, 55, 55, 55, 55, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67};
  static const int64_t k_78[60] = {12, 68, 12, 68, 19, 75, 131, 187, 19, 75, 131, 187, 26, 82, 138, 194, 250, 306, 26, 82, 138, 194, 250, 306, 33, 89, 145, 201, 257, 313, 369, 425, 33, 89, 145, 201, 257, 313, 369, 425, 40, 96, 152, 208, 264, 320, 376, 432, 488, 544, 40, 96, 152, 208, 264, 320, 376, 432, 488, 544};
  static const int64_t k_79[60] = {20, 20, 21, 21, 32, 32, 32, 32, 33, 33, 33, 33, 44, 44, 44, 44, 44, 44, 45, 45, 45, 45, 45, 45, 56, 56, 56, 56, 56, 56, 56, 56, 57, 57, 57, 57, 57, 57, 57, 57, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 69, 69, 69, 69, 69, 69, 69, 69, 69, 69};
  static const int64_t k_80[60] = {1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  static const double k_81[2] = {1, 10};
  static const int64_t k_82[24] = {0, 1, 2, 5, 8, 9, 14, 19, 20, 27, 34, 35, 44, 53, 54, 65, 76, 77, 90, 103, 104, 119, 134, 135};
  static const int64_t k_83[3] = {0, 1, 3};
  static const int64_t k_84[3] = {3, 3, 59};
  static const int64_t k_85[3] = {4, 5, 5};
  static const int64_t k_86[3] = {4, 4, 60};
  static const int64_t k_87[3] = {6, 7, 7};
  static const int64_t k_88[3] = {5, 5, 61};
  static const int64_t k_89[3] = {8, 9, 9};
  static const int64_t k_90[3] = {1, 0, 1};
  static const double k_91[2] = {0, 1};
  static const int64_t k_92[3] = {1, 0, 0};
  static const int64_t k_93[3] = {2, 0, 1};
  static const double k_94[3] = {0, 1, 10};
  for (long long i = 0; i < 7; ++i) {
    s0[(i * 68)] = 0.0;
  }
  for (long long i_2 = 0; i_2 < 76; ++i_2) {
    s1[i_2] = u_s[((int64_t)((i_2 < 16) ? (i_2 < 15 ? i_2 : 15) : (((i_2 + -16) > 0 ? (i_2 + -16) : 0) + 16)))];
  }
  for (long long it_start = 0; it_start <= 8 - SCALY_WIDTH_8_8_8_8; it_start += SCALY_WIDTH_8_8_8_8) {
    lanes_1(it_start, SCALY_WIDTH_8_8_8_8, bar_x, dt, physics, pw, s1, s10, s11, s12, s13, s14, s15, s2, s3, s4, s5, s6, s7, s8, s9);
  }
#if (8 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_1(8 - 8 % SCALY_WIDTH_8_8_8_8, 8 % SCALY_WIDTH_8_8_8_8, bar_x, dt, physics, pw, s1, s10, s11, s12, s13, s14, s15, s2, s3, s4, s5, s6, s7, s8, s9);
#endif
  for (long long i_26 = 0; i_26 < 7; ++i_26) {
    s0[((i_26 * 68) + 1)] = s2[((i_26 * 14) + 3)];
  }
  for (long long i_27 = 0; i_27 < 7; ++i_27) {
    int64_t v_15 = (i_27 * 68);
    int64_t v_16 = (i_27 * 14);
    for (long long i_28 = 0; i_28 < 2; ++i_28) {
      s0[((v_15 + i_28) + 2)] = s2[((v_16 + i_28) + 4)];
    }
  }
  for (long long i_29 = 0; i_29 < 7; ++i_29) {
    int64_t v_17 = (i_29 * 68);
    for (long long i_30_start = 0; i_30_start <= 29 - SCALY_WIDTH_8_8_8_8; i_30_start += SCALY_WIDTH_8_8_8_8) {
      lanes_2(i_30_start, SCALY_WIDTH_8_8_8_8, s0, v_17);
    }
#if (29 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_2(29 - 29 % SCALY_WIDTH_8_8_8_8, 29 % SCALY_WIDTH_8_8_8_8, s0, v_17);
#endif
  }
  for (long long i_31 = 0; i_31 < 7; ++i_31) {
    int64_t v_18 = (i_31 * 68);
    int64_t v_19 = (i_31 * 14);
    for (long long i_32 = 0; i_32 < 3; ++i_32) {
      s0[((v_18 + i_32) + 33)] = s2[((v_19 + i_32) + 10)];
    }
  }
  for (long long i_33 = 0; i_33 < 7; ++i_33) {
    int64_t v_20 = (i_33 * 68);
    for (long long i_34_start = 0; i_34_start <= 32 - SCALY_WIDTH_8_8_8_8; i_34_start += SCALY_WIDTH_8_8_8_8) {
      lanes_3(i_34_start, SCALY_WIDTH_8_8_8_8, s0, v_20);
    }
#if (32 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_3(32 - 32 % SCALY_WIDTH_8_8_8_8, 32 % SCALY_WIDTH_8_8_8_8, s0, v_20);
#endif
  }
  *(double2*)(s0 + 476) = (double2){0.0, s2[101]};
  for (long long i_35 = 0; i_35 < 2; ++i_35) {
    s0[(i_35 + 478)] = s2[(i_35 + 102)];
  }
  for (long long i_36_start = 0; i_36_start <= 29 - SCALY_WIDTH_8_8_8_8; i_36_start += SCALY_WIDTH_8_8_8_8) {
    lanes_4(i_36_start, SCALY_WIDTH_8_8_8_8, s0);
  }
#if (29 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_4(29 - 29 % SCALY_WIDTH_8_8_8_8, 29 % SCALY_WIDTH_8_8_8_8, s0);
#endif
  for (long long i_37 = 0; i_37 < 3; ++i_37) {
    s0[(i_37 + 509)] = s2[(i_37 + 108)];
  }
  double v320 = dt[(0 + 0)];
  s16[0] = (0.5 * v320);
  s17[0] = (v320 / 6.0);
  for (long long it_2 = 0; it_2 < 8; ++it_2) {
    double v11 = bar_x[((0 + (7 * it_2)) + 6)];
    int64_t v12 = (0 + (0 * it_2));
    s3[6] = (v11 + ((dt[(v12 + 0)] * ((s1[((0 + (2 * it_2)) + 1)] * physics[(v12 + 2)]) - v11)) / physics[(v12 + 3)]));
    int64_t v13 = (0 + (2 * it_2));
    int64_t v14 = (0 + (7 * it_2));
    double v15 = bar_x[(v14 + 6)];
    int64_t v16 = (0 + (0 * it_2));
    s4[5] = s1[(v13 + 0)];
    s4[4] = s1[(v13 + 1)];
    s4[3] = (v15 / pw[(v16 + 3)]);
    s4[2] = (bar_x[(v14 + 5)] / pw[(v16 + 2)]);
    s4[1] = ((bar_x[(v14 + 4)] - v15) / pw[(v16 + 1)]);
    s4[0] = (bar_x[(v14 + 3)] / pw[(v16 + 0)]);
    for (long long i_38_start = 0; i_38_start <= 256 - SCALY_WIDTH_8_8_8_8; i_38_start += SCALY_WIDTH_8_8_8_8) {
      lanes_5(i_38_start, SCALY_WIDTH_8_8_8_8, pw, s4, s5, s6, it_2);
    }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_5(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s4, s5, s6, it_2);
#endif
    for (long long i_40_start = 0; i_40_start <= 128 - SCALY_WIDTH_8_8_8_8; i_40_start += SCALY_WIDTH_8_8_8_8) {
      lanes_6(i_40_start, SCALY_WIDTH_8_8_8_8, pw, s5, s7, s8, it_2);
    }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_6(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s5, s7, s8, it_2);
#endif
    for (long long i_42 = 0; i_42 < 3; ++i_42) {
      double acc_8 = 0.0;
      int64_t v_23 = (i_42 * 128);
      for (long long r_8 = 0; r_8 < 128; ++r_8) {
        acc_8 = (acc_8 + (pw[((0 + (0 * it_2)) + ((v_23 + r_8) + 34692))] * s7[r_8]));
      }
      s9[i_42] = (acc_8 + pw[((0 + (0 * it_2)) + (i_42 + 35076))]);
    }
    int64_t v17 = (0 + (7 * it_2));
    double v18 = bar_x[(v17 + 6)];
    int64_t v19 = (0 + (0 * it_2));
    int64_t v20 = (v19 + 0);
    double v21 = dt[v20];
    double v22 = bar_x[(v17 + 2)];
    double v23 = s17[0];
    double v24 = bar_x[(v17 + 3)];
    double v25 = bar_x[(v17 + 4)];
    double v26 = bar_x[(v17 + 5)];
    double v27 = physics[v20];
    double v28 = ((v24 * sin((v25 - v26))) / ((v27 + physics[(v19 + 1)]) * cos(v26)));
    double v29 = (v24 * cos(v25));
    double v30 = sin(v22);
    double v31 = ((v24 * sin(v25)) - (v27 * v28));
    double v32 = cos(v22);
    double v33 = (v22 + (s16[0] * v28));
    double v34 = sin(v33);
    double v35 = cos(v33);
    double v36 = (2.0 * ((v29 * v34) + (v31 * v35)));
    double v37 = (v22 + (v21 * v28));
    double v38 = sin(v37);
    double v39 = cos(v37);
    double v40 = (2.0 * ((v29 * v35) - (v31 * v34)));
    s3[5] = s9[2];
    s3[4] = (s9[1] + (v18 + ((v21 * ((s1[((0 + (2 * it_2)) + 1)] * physics[(v19 + 2)]) - v18)) / physics[(v19 + 3)])));
    s3[3] = s9[0];
    s3[2] = (v22 + (v23 * (((v28 + (2.0 * v28)) + (2.0 * v28)) + v28)));
    s3[1] = (bar_x[(v17 + 1)] + (v23 * (((((v29 * v30) + (v31 * v32)) + v36) + v36) + ((v29 * v38) + (v31 * v39)))));
    s3[0] = (bar_x[(v17 + 0)] + (v23 * (((((v29 * v32) - (v31 * v30)) + v40) + v40) + ((v29 * v39) - (v31 * v38)))));
    for (long long i_43 = 0; i_43 < 7; ++i_43) {
      s2[((it_2 * 7) + i_43)] = s3[(0 + i_43)];
    }
  }
  for (long long i_44 = 0; i_44 < 56; ++i_44) {
    s3[i_44] = s2[i_44];
  }
  for (long long i_45 = 0; i_45 < 32; ++i_45) {
    s4[i_45] = lam_g[(i_45 + 28)];
  }
  s16[0] = (physics[(0 + 6)] + 1.0);
  s17[0] = (physics[(0 + 7)] - 1.0);
  s18[0] = (physics[(0 + 0)] + physics[(0 + 1)]);
  s19[0] = (physics[(0 + 4)] + 1.0);
  s20[0] = (physics[(0 + 5)] - 1.0);
  for (long long it_3 = 0; it_3 < 8; ++it_3) {
    for (long long i_46_start = 0; i_46_start <= 4 - SCALY_WIDTH_4_4_4_4; i_46_start += SCALY_WIDTH_4_4_4_4) {
      lanes_7(i_46_start, SCALY_WIDTH_4_4_4_4, s6);
    }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
    lanes_7(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, s6);
#endif
    for (long long i_47 = 0; i_47 < 3; ++i_47) {
      s6[((i_47 * 7) + 8)] = 0.0;
    }
    int64_t v41 = (0 + (4 * it_3));
    double v42 = s4[(v41 + 2)];
    double v43 = s3[((0 + (7 * it_3)) + 1)];
    double v44 = (v43 - s16[0]);
    double v45 = sqrt(((v44 * v44) + 1e-08));
    double v46 = (0.83550000000000002 * pow(v45, -0.16449999999999998));
    double v47 = (0.5 / v45);
    double v48 = (v47 * (2.0 * v44));
    double v49 = (v42 * (0.90110653451885392 * (v46 * v48)));
    double v50 = (v42 * (0.90110653451885392 * pow(v45, 0.83550000000000002)));
    double v51 = (v44 / v45);
    double v52 = ((1.0 - (v51 * v48)) / v45);
    double v53 = ((v42 * v51) * 0.90110653451885392);
    double v54 = ((v50 * v51) / v45);
    double v55 = ((v53 * v46) - v54);
    double v56 = (((((((((v42 * v52) * 0.90110653451885392) * v46) + (v53 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v45, -1.1644999999999999)) * v48)))) - ((((v49 * v51) + (v50 * v52)) - (v54 * v48)) / v45)) * v47) - (v55 * ((v47 * v48) / v45))) * v44) + (v55 * v47));
    double v57 = s4[(v41 + 3)];
    double v58 = (s17[0] - v43);
    double v59 = sqrt(((v58 * v58) + 1e-08));
    double v60 = (v57 * (0.90110653451885392 * pow(v59, 0.83550000000000002)));
    double v61 = (0.5 / v59);
    double v62 = (v61 * (2.0 * v58));
    double v63 = (0.83550000000000002 * pow(v59, -0.16449999999999998));
    double v64 = (v57 * (0.90110653451885392 * (v63 * v62)));
    double v65 = (v58 / v59);
    double v66 = ((-1.0 + (v65 * v62)) / v59);
    double v67 = ((v57 * v65) * 0.90110653451885392);
    double v68 = ((v60 * v65) / v59);
    double v69 = ((v67 * v63) - v68);
    double v70 = (((((((((v57 * v66) * 0.90110653451885392) * v63) - (v67 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v59, -1.1644999999999999)) * v62)))) - ((((v60 * v66) - (v64 * v65)) + (v68 * v62)) / v59)) * v61) + (v69 * ((v61 * v62) / v59))) * v58) - (v69 * v61));
    s6[1] = (((((v49 - ((v50 / v45) * v48)) / v45) + v56) + v56) - ((((((v60 / v59) * v62) - v64) / v59) + v70) + v70));
    double v_24 = s3[((0 + (7 * it_3)) + 2)];
    double v_25 = sin(v_24);
    for (long long i_48 = 0; i_48 < 4; ++i_48) {
      s7[i_48] = (k_2[i_48] ? (-(v_25 * k_4[k_3[i_48]])) : 0.0);
    }
    double v_26 = cos(v_24);
    for (long long i_49 = 0; i_49 < 4; ++i_49) {
      s8[i_49] = (k_2[i_49] ? (v_26 * k_4[k_3[i_49]]) : 0.0);
    }
    int64_t v414 = (0 + (4 * it_3));
    double v_27 = (s4[(v414 + 2)] - s4[(v414 + 3)]);
    double v_28 = s4[((0 + (4 * it_3)) + 0)];
    double v_29 = s4[((0 + (4 * it_3)) + 1)];
    double v_30 = (v_28 - v_29);
    for (long long i_50 = 0; i_50 < 4; ++i_50) {
      uint8_t v71 = k_2[i_50];
      s9[i_50] = (v71 ? ((v71 ? (v_27 * s7[i_50]) : 0.0) - (v71 ? (v_30 * s8[i_50]) : 0.0)) : 0.0);
    }
    double v_31 = s18[0];
    double v_32 = s3[((0 + (7 * it_3)) + 5)];
    double v_33 = sin(v_32);
    for (long long i_51 = 0; i_51 < 4; ++i_51) {
      uint8_t v72 = k_5[i_51];
      s10[i_51] = (v72 ? (v_31 * (v72 ? (-(v_33 * k_4[k_6[i_51]])) : 0.0)) : 0.0);
    }
    double v_34 = physics[((0 + (0 * it_3)) + 0)];
    double v_35 = (v_27 * v_26);
    double v_36 = (v_30 * v_25);
    double v_37 = (v_35 - v_36);
    double v_38 = (v_37 * v_34);
    double v_39 = cos(v_32);
    double v_40 = (v_31 * v_39);
    double v_41 = (v_38 / v_40);
    for (long long i_52 = 0; i_52 < 4; ++i_52) {
      uint8_t v73 = k_7[i_52];
      s11[i_52] = (v73 ? ((v73 ? ((k_2[i_52] ? (s9[i_52] * v_34) : 0.0) - (k_5[i_52] ? (v_41 * s10[i_52]) : 0.0)) : 0.0) / v_40) : 0.0);
    }
    double v_42 = s3[((0 + (7 * it_3)) + 3)];
    double v_43 = s3[((0 + (7 * it_3)) + 4)];
    double v_44 = (v_43 - v_32);
    double v_45 = cos(v_44);
    double v_46 = (v_41 * v_42);
    double v_47 = sin(v_44);
    for (long long i_53 = 0; i_53 < 4; ++i_53) {
      uint8_t v74 = k_8[i_53];
      uint8_t v75 = k_11[i_53];
      s12[i_53] = ((v74 ? ((v74 ? ((k_7[i_53] ? (s11[i_53] * v_42) : 0.0) + (k_9[i_53] ? (v_41 * k_4[k_10[i_53]]) : 0.0)) : 0.0) * v_45) : 0.0) + (v75 ? (v_46 * (v75 ? (-(v_47 * k_13[k_12[i_53]])) : 0.0)) : 0.0));
    }
    s6[5] = (s12[0] - (((((s9[0] * v_34) * ((v_42 * v_47) / v_40)) / v_40) * v_31) * v_33));
    for (long long i_54 = 0; i_54 < 4; ++i_54) {
      uint8_t v76 = k_14[i_54];
      uint8_t v77 = k_11[i_54];
      s13[i_54] = (v76 ? ((v76 ? ((v76 ? ((k_9[i_54] ? (k_4[k_10[i_54]] * v_47) : 0.0) + (v77 ? (v_42 * (v77 ? (v_45 * k_13[k_12[i_54]]) : 0.0)) : 0.0)) : 0.0) - (k_5[i_54] ? (((v_42 * v_47) / v_40) * s10[i_54]) : 0.0)) : 0.0) / v_40) : 0.0);
    }
    for (long long i_55 = 0; i_55 < 2; ++i_55) {
      int64_t v78 = (i_55 + 1);
      s6[((i_55 * 7) + 12)] = (s12[v78] - ((((v_38 * s13[v78]) / v_40) * v_31) * v_33));
    }
    double v79 = s12[3];
    double v80 = s13[3];
    double v81 = ((v_42 * v_47) / v_40);
    double v82 = ((v_38 * v81) / v_40);
    double v83 = cos(v_43);
    double v84 = sin(v_43);
    double v85 = (v84 - (v_34 * s13[1]));
    double v86 = (v_42 * v84);
    double v87 = (v_42 * v83);
    double v88 = (v87 - (v_34 * s13[2]));
    double v89 = (v86 - (v_34 * v81));
    double v90 = s7[0];
    double v91 = s8[0];
    double v92 = s9[0];
    double v93 = ((v_27 * v91) + (v_30 * v90));
    double v94 = ((v_27 * v_25) + (v_30 * v_26));
    s6[26] = (v79 - ((((((v_38 * v80) - (v82 * s10[3])) / v_40) * v_31) * v_33) + ((v82 * v_31) * v_39)));
    s6[23] = (((v_30 * (v_34 * v80)) * v_26) + ((v_27 * (v_34 * v80)) * v_25));
    s6[9] = ((((v_27 * v83) - (v_30 * v85)) * v_26) - (((v_27 * v85) + (v_30 * v83)) * v_25));
    s6[16] = ((((-(v_27 * v86)) - (v_30 * v88)) * v_26) - (((v_27 * v88) - (v_30 * v86)) * v_25));
    s6[2] = ((((v_27 * v87) - (v_30 * v89)) * v90) - (((v_27 * v89) + (v_30 * v87)) * v91));
    s6[25] = (-v79);
    s6[4] = ((((v92 * v_42) * v83) - s12[0]) - ((v93 * v_42) * v84));
    s6[11] = (((v_37 * v83) - s12[1]) - (v94 * v84));
    s6[18] = (((-((v_37 * v_42) * v84)) - s12[2]) - ((v94 * v_42) * v83));
    s6[10] = 0.0;
    s6[24] = (-((s11[3] * v_47) - (v_41 * v_45)));
    s6[3] = (((v92 * v84) - (s11[0] * v_47)) + (v93 * v83));
    s6[17] = (((v_37 * v83) - (v_41 * v_45)) - (v94 * v84));
    for (long long i_56 = 0; i_56 < 3; ++i_56) {
      s6[((i_56 * 7) + 7)] = 0.0;
    }
    double v95 = s3[((0 + (7 * it_3)) + 0)];
    double v96 = (v95 - s19[0]);
    double v97 = sqrt(((v96 * v96) + 1e-08));
    double v98 = (0.83550000000000002 * pow(v97, -0.16449999999999998));
    double v99 = (0.5 / v97);
    double v100 = (v99 * (2.0 * v96));
    double v101 = (v_28 * (0.90110653451885392 * (v98 * v100)));
    double v102 = (v_28 * (0.90110653451885392 * pow(v97, 0.83550000000000002)));
    double v103 = (v96 / v97);
    double v104 = ((1.0 - (v103 * v100)) / v97);
    double v105 = ((v_28 * v103) * 0.90110653451885392);
    double v106 = ((v102 * v103) / v97);
    double v107 = ((v105 * v98) - v106);
    double v108 = (((((((((v_28 * v104) * 0.90110653451885392) * v98) + (v105 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v97, -1.1644999999999999)) * v100)))) - ((((v101 * v103) + (v102 * v104)) - (v106 * v100)) / v97)) * v99) - (v107 * ((v99 * v100) / v97))) * v96) + (v107 * v99));
    double v109 = (s20[0] - v95);
    double v110 = sqrt(((v109 * v109) + 1e-08));
    double v111 = (v_29 * (0.90110653451885392 * pow(v110, 0.83550000000000002)));
    double v112 = (0.5 / v110);
    double v113 = (v112 * (2.0 * v109));
    double v114 = (0.83550000000000002 * pow(v110, -0.16449999999999998));
    double v115 = (v_29 * (0.90110653451885392 * (v114 * v113)));
    double v116 = (v109 / v110);
    double v117 = ((-1.0 + (v116 * v113)) / v110);
    double v118 = ((v_29 * v116) * 0.90110653451885392);
    double v119 = ((v111 * v116) / v110);
    double v120 = ((v118 * v114) - v119);
    double v121 = (((((((((v_29 * v117) * 0.90110653451885392) * v114) - (v118 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v110, -1.1644999999999999)) * v113)))) - ((((v111 * v117) - (v115 * v116)) + (v119 * v113)) / v110)) * v112) + (v120 * ((v112 * v113) / v110))) * v109) - (v120 * v112));
    s6[0] = (((((v101 - ((v102 / v97) * v100)) / v97) + v108) + v108) - ((((((v111 / v110) * v113) - v115) / v110) + v121) + v121));
    for (long long i_57 = 0; i_57 < 28; ++i_57) {
      s5[((it_3 * 28) + i_57)] = s6[(0 + i_57)];
    }
  }
  for (long long i_58 = 0; i_58 < 196; ++i_58) {
    s6[i_58] = s2[k_15[i_58]];
  }
  for (long long i_59 = 0; i_59 < 196; ++i_59) {
    s7[i_59] = s2[k_16[i_59]];
  }
  for (long long i_60 = 0; i_60 < 28; ++i_60) {
    s2[i_60] = lam_g[i_60];
  }
  for (long long it_4_start = 0; it_4_start <= 28 - SCALY_WIDTH_1_1_2_8; it_4_start += SCALY_WIDTH_1_1_2_8) {
    lanes_8(it_4_start, SCALY_WIDTH_1_1_2_8, physics, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s2, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s30, s31, s32, s33, s34, s35, s36, s37, s38, s39, s40, s41, s42, s43, s44, s45, s46, s47, s48, s49, s50, s51, s52, s53, s54, s55, s56, s57, s58, s59, s6, s60, s61, s62, s63, s64, s65, s66, s67, s68, s69, s7, s70, s71, s72, s73, s74, s75, s76, s77, s78, s79, s8, s80, s81, s82, s83, s84, s85, s86, s9);
  }
#if (28 % SCALY_WIDTH_1_1_2_8) != 0
  lanes_8(28 - 28 % SCALY_WIDTH_1_1_2_8, 28 % SCALY_WIDTH_1_1_2_8, physics, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s2, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s30, s31, s32, s33, s34, s35, s36, s37, s38, s39, s40, s41, s42, s43, s44, s45, s46, s47, s48, s49, s50, s51, s52, s53, s54, s55, s56, s57, s58, s59, s6, s60, s61, s62, s63, s64, s65, s66, s67, s68, s69, s7, s70, s71, s72, s73, s74, s75, s76, s77, s78, s79, s8, s80, s81, s82, s83, s84, s85, s86, s9);
#endif
  for (long long i_166 = 0; i_166 < 16; ++i_166) {
    int64_t v_240 = (i_166 * 175);
    int64_t v_241 = (i_166 * 32);
    for (long long i_167 = 0; i_167 < 175; ++i_167) {
      s9[(v_240 + i_167)] = ((((((s0[(v_241 + k_27[i_167])] * s8[k_28[i_167]]) + (s0[(v_241 + k_29[i_167])] * s8[k_30[i_167]])) + (s0[(v_241 + k_31[i_167])] * s8[k_32[i_167]])) + (s0[(v_241 + k_33[i_167])] * s8[k_34[i_167]])) + (s0[(v_241 + k_35[i_167])] * s8[k_36[i_167]])) + (s0[(v_241 + k_37[i_167])] * s8[k_38[i_167]]));
    }
  }
  for (long long i_168 = 0; i_168 < 16; ++i_168) {
    int64_t v_242 = (i_168 * 56);
    int64_t v_243 = (i_168 * 32);
    int64_t v_244 = (i_168 * 175);
    for (long long i_169 = 0; i_169 < 4; ++i_169) {
      double acc_9 = 0.0;
      int64_t v_245 = (v_244 + i_169);
      for (long long r_9 = 0; r_9 < 7; ++r_9) {
        acc_9 = (acc_9 + s9[(v_245 + (r_9 * 4))]);
      }
      s10[((v_242 + i_169) + 3)] = ((((s0[(v_243 + k_39[i_169])] * s5[(i_169 + 10)]) + (s0[(v_243 + k_40[i_169])] * s5[(i_169 + 17)])) + (s0[(v_243 + k_41[i_169])] * s5[(i_169 + 24)])) + (0.0 + acc_9));
    }
  }
  for (long long i_170 = 0; i_170 < 16; ++i_170) {
    int64_t v_246 = (i_170 * 189);
    int64_t v_247 = (i_170 * 32);
    for (long long i_171 = 0; i_171 < 189; ++i_171) {
      s11[(v_246 + i_171)] = ((((((s0[(v_247 + k_42[i_171])] * s8[k_43[i_171]]) + (s0[(v_247 + k_44[i_171])] * s8[k_45[i_171]])) + (s0[(v_247 + k_46[i_171])] * s8[k_47[i_171]])) + (s0[(v_247 + k_48[i_171])] * s8[k_49[i_171]])) + (s0[(v_247 + k_50[i_171])] * s8[k_51[i_171]])) + (s0[(v_247 + k_52[i_171])] * s8[k_53[i_171]]));
    }
  }
  for (long long i_172 = 0; i_172 < 16; ++i_172) {
    int64_t v_248 = (i_172 * 56);
    int64_t v_251 = (i_172 * 32);
    int64_t v_255 = (i_172 * 42);
    for (long long i_173 = 0; i_173 < 6; ++i_173) {
      int64_t v_249 = (i_173 * 7);
      int64_t v_250 = (v_248 + v_249);
      int64_t v_252 = (i_173 * 4);
      int64_t v_253 = (v_251 + v_252);
      int64_t v_254 = (i_173 * 28);
      int64_t v_256 = (v_255 + v_249);
      for (long long i_174 = 0; i_174 < 7; ++i_174) {
        double acc_10 = 0.0;
        for (long long r_10 = k_57[(v_256 + i_174)]; r_10 < k_57[((v_256 + i_174) + 1)]; ++r_10) {
          acc_10 = (acc_10 + s11[(((r_10 / 147) * 189) + k_58[(r_10 % 147)])]);
        }
        double acc_11 = 0.0;
        for (long long r_11 = k_59[(v_256 + i_174)]; r_11 < k_59[((v_256 + i_174) + 1)]; ++r_11) {
          acc_11 = (acc_11 + s9[(((r_11 / 147) * 175) + k_60[((r_11 % 147) + 28)])]);
        }
        int64_t v397 = (v_254 + i_174);
        s10[((v_250 + i_174) + 7)] = ((((s0[(v_253 + k_54[i_174])] * s5[(v397 + 35)]) + (s0[(v_253 + k_55[i_174])] * s5[(v397 + 42)])) + (s0[(v_253 + k_56[i_174])] * s5[(v397 + 49)])) + (acc_10 + acc_11));
      }
    }
  }
  for (long long i_175 = 0; i_175 < 16; ++i_175) {
    int64_t v_257 = (i_175 * 56);
    int64_t v_258 = (i_175 * 32);
    int64_t v_259 = (i_175 * 189);
    for (long long i_176 = 0; i_176 < 6; ++i_176) {
      double acc_12 = 0.0;
      int64_t v_260 = (v_259 + i_176);
      for (long long r_12 = 0; r_12 < 7; ++r_12) {
        acc_12 = (acc_12 + s11[(v_260 + k_64[r_12])]);
      }
      s10[((v_257 + i_176) + 49)] = ((((s0[(v_258 + k_61[i_176])] * s5[(i_176 + 203)]) + (s0[(v_258 + k_62[i_176])] * s5[(i_176 + 210)])) + (s0[(v_258 + k_63[i_176])] * s5[(i_176 + 217)])) + (acc_12 + 0.0));
    }
  }
  for (long long it_5_start = 0; it_5_start <= 8 - SCALY_WIDTH_2_4_8_8; it_5_start += SCALY_WIDTH_2_4_8_8) {
    lanes_9(it_5_start, SCALY_WIDTH_2_4_8_8, physics, s0, s11, s12, s13, s3, s4, s5, s8, s9);
  }
#if (8 % SCALY_WIDTH_2_4_8_8) != 0
  lanes_9(8 - 8 % SCALY_WIDTH_2_4_8_8, 8 % SCALY_WIDTH_2_4_8_8, physics, s0, s11, s12, s13, s3, s4, s5, s8, s9);
#endif
  for (long long it_6_start = 0; it_6_start <= 28 - SCALY_WIDTH_1_2_4_8; it_6_start += SCALY_WIDTH_1_2_4_8) {
    lanes_10(it_6_start, SCALY_WIDTH_1_2_4_8, physics, s2, s3, s4, s5, s6, s7);
  }
#if (28 % SCALY_WIDTH_1_2_4_8) != 0
  lanes_10(28 - 28 % SCALY_WIDTH_1_2_4_8, 28 % SCALY_WIDTH_1_2_4_8, physics, s2, s3, s4, s5, s6, s7);
#endif
  for (long long i_179 = 0; i_179 < 56; ++i_179) {
    double acc_13 = 0.0;
    for (long long r_13 = k_66[i_179]; r_13 < k_66[(i_179 + 1)]; ++r_13) {
      acc_13 = (acc_13 + s3[k_67[r_13]]);
    }
    double acc_14 = 0.0;
    for (long long r_14 = k_69[i_179]; r_14 < k_69[(i_179 + 1)]; ++r_14) {
      acc_14 = (acc_14 + s3[k_70[r_14]]);
    }
    s2[i_179] = (s0[i_179] + ((k_65[i_179] ? acc_13 : 0.0) + (k_68[i_179] ? acc_14 : 0.0)));
  }
  for (long long it_7_start = 0; it_7_start <= 8 - SCALY_WIDTH_8_8_8_8; it_7_start += SCALY_WIDTH_8_8_8_8) {
    lanes_11(it_7_start, SCALY_WIDTH_8_8_8_8, bar_x, dt, physics, pw, s0, s1, s11, s12, s13, s14, s15, s16, s17, s18, s19, s2, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s3, s4, s5, s6, s7, s8, s9);
  }
#if (8 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_11(8 - 8 % SCALY_WIDTH_8_8_8_8, 8 % SCALY_WIDTH_8_8_8_8, bar_x, dt, physics, pw, s0, s1, s11, s12, s13, s14, s15, s16, s17, s18, s19, s2, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s3, s4, s5, s6, s7, s8, s9);
#endif
  double v_285 = lam_f[0];
  double v_286 = (v_285 * 1.0);
  double v_287 = (v_286 * 0.0);
  for (long long i_220 = 0; i_220 < 60; ++i_220) {
    sphess_gamma_u_s_u_s[k_73[i_220]] = ((((0.0 + (s10[k_74[i_220]] * s0[k_75[i_220]])) + (s10[k_76[i_220]] * s0[k_77[i_220]])) + (s10[k_78[i_220]] * s0[k_79[i_220]])) + ((v_287 * k_81[k_80[i_220]]) + v_287));
  }
  double v_288 = s0[76];
  double v_289 = s0[78];
  double v_290 = s0[80];
  double v_291 = (v_287 * 10.0);
  double v_292 = (v_291 + v_287);
  for (long long i_221 = 0; i_221 < 12; ++i_221) {
    int64_t v410 = (i_221 * 56);
    sphess_gamma_u_s_u_s[(i_221 + 78)] = ((((0.0 + (s10[(v410 + 45)] * v_288)) + (s10[(v410 + 46)] * v_289)) + (s10[(v410 + 47)] * v_290)) + v_292);
  }
  double v_293 = s0[77];
  double v_294 = s0[79];
  double v_295 = s0[81];
  double v_296 = (v_287 * 1.0);
  double v_297 = (v_296 + v_287);
  for (long long i_222 = 0; i_222 < 12; ++i_222) {
    int64_t v411 = (i_222 * 56);
    sphess_gamma_u_s_u_s[(i_222 + 91)] = ((((0.0 + (s10[(v411 + 45)] * v_293)) + (s10[(v411 + 46)] * v_294)) + (s10[(v411 + 47)] * v_295)) + v_297);
  }
  double v_298 = s0[88];
  double v_299 = s0[90];
  double v_300 = s0[92];
  for (long long i_223 = 0; i_223 < 14; ++i_223) {
    int64_t v412 = (i_223 * 56);
    sphess_gamma_u_s_u_s[(i_223 + 105)] = ((((0.0 + (s10[(v412 + 52)] * v_298)) + (s10[(v412 + 53)] * v_299)) + (s10[(v412 + 54)] * v_300)) + v_292);
  }
  double v_301 = s0[89];
  double v_302 = s0[91];
  double v_303 = s0[93];
  for (long long i_224 = 0; i_224 < 14; ++i_224) {
    int64_t v413 = (i_224 * 56);
    sphess_gamma_u_s_u_s[(i_224 + 120)] = ((((0.0 + (s10[(v413 + 52)] * v_301)) + (s10[(v413 + 53)] * v_302)) + (s10[(v413 + 54)] * v_303)) + v_297);
  }
  for (long long i_225 = 0; i_225 < 8; ++i_225) {
    int64_t v_304 = (i_225 * 3);
    int64_t v_305 = (i_225 * 12);
    int64_t v_306 = (i_225 * 119);
    for (long long i_226 = 0; i_226 < 3; ++i_226) {
      sphess_gamma_u_s_u_s[k_82[(v_304 + i_226)]] = ((((s0[(v_305 + k_83[i_226])] + (s10[(v_306 + k_84[i_226])] * s0[(v_305 + k_85[i_226])])) + (s10[(v_306 + k_86[i_226])] * s0[(v_305 + k_87[i_226])])) + (s10[(v_306 + k_88[i_226])] * s0[(v_305 + k_89[i_226])])) + (((v_286 * k_91[k_90[i_226]]) * k_81[k_92[i_226]]) + (v_286 * k_94[k_93[i_226]])));
    }
  }
}

int ctdt_scaly_problem_N8_walls_hess_lower_abi(const void* const* arg, void* const* res, ctdt_scaly_problem_N8_walls_hess_lower_workspace_t* w) {
  if (!arg || !res) return SCALY_ERR_NULL_ABI;
  if (!w) return SCALY_ERR_NULL_WORK;
  if (!arg[0]) return SCALY_ERR_NULL_INPUT;
  if (!arg[1]) return SCALY_ERR_NULL_INPUT;
  if (!arg[2]) return SCALY_ERR_NULL_INPUT;
  if (!arg[3]) return SCALY_ERR_NULL_INPUT;
  if (!arg[4]) return SCALY_ERR_NULL_INPUT;
  if (!arg[5]) return SCALY_ERR_NULL_INPUT;
  if (!arg[6]) return SCALY_ERR_NULL_INPUT;
  if (!arg[7]) return SCALY_ERR_NULL_INPUT;
  if (!res[0]) return SCALY_ERR_NULL_RESULT;
  SCALY_KERNEL_ctdt_scaly_problem_N8_walls_hess_lower((const double*)arg[0], (const double*)arg[1], (const double*)arg[2], (const double*)arg[3], (const double*)arg[4], (const double*)arg[5], (const double*)arg[6], (const double*)arg[7], (double*)res[0], (double*)w->f64);
  return SCALY_SUCCESS;
}

void ctdt_scaly_problem_N8_walls_hess_lower(const ctdt_scaly_problem_N8_walls_hess_lower_u_s_t* u_s, const ctdt_scaly_problem_N8_walls_hess_lower_bar_x_t* bar_x, const ctdt_scaly_problem_N8_walls_hess_lower_u_des_t* u_des, const ctdt_scaly_problem_N8_walls_hess_lower_pw_t* pw, const ctdt_scaly_problem_N8_walls_hess_lower_physics_t* physics, const ctdt_scaly_problem_N8_walls_hess_lower_dt_t* dt, const ctdt_scaly_problem_N8_walls_hess_lower_lam_f_t* lam_f, const ctdt_scaly_problem_N8_walls_hess_lower_lam_g_t* lam_g, ctdt_scaly_problem_N8_walls_hess_lower_sphess_gamma_u_s_u_s_t* sphess_gamma_u_s_u_s, ctdt_scaly_problem_N8_walls_hess_lower_workspace_t* w) {
  SCALY_KERNEL_ctdt_scaly_problem_N8_walls_hess_lower((const double*)u_s->data, (const double*)bar_x->data, (const double*)u_des->data, (const double*)pw->data, (const double*)physics->data, (const double*)dt->data, (const double*)lam_f->data, (const double*)lam_g->data, (double*)sphess_gamma_u_s_u_s->data, (double*)w->f64);
}

#ifdef __cplusplus
}
#endif
