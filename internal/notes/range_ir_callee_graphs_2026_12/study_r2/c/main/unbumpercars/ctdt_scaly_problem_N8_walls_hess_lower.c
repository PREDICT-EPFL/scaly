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
  SCALY_ALIGNAS(64) double f64[59648];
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

static inline void ctdt_pose_dot_raw(const double* state, const double* physics, double* posedot) {
  double v0 = state[3];
  double v1 = state[4];
  double v2 = (v0 * cos(v1));
  double v3 = state[2];
  double v4 = cos(v3);
  double v5 = physics[0];
  double v6 = state[5];
  double v7 = ((v0 * sin((v1 - v6))) / ((v5 + physics[1]) * cos(v6)));
  double v8 = ((v0 * sin(v1)) - (v5 * v7));
  double v9 = sin(v3);
  *(double2*)(posedot) = (double2){((v2 * v4) - (v8 * v9)), ((v2 * v9) + (v8 * v4))};
  *(double2*)(posedot + 2) = (double2){v7, 0.0};
  *(double2*)(posedot + 4) = (double2){0.0, 0.0};
  posedot[6] = 0.0;
}

static inline void ctdt_dt_mlp_step_hoist_2_3_4_raw(const double* dt, double* t0, double* t2) {
  t0[0] = (dt[0] / 6.0);
  t2[0] = (0.5 * dt[0]);
}

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const double* s0, double* s1, const double* t2) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = t2[0];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s0[((i + k) < 6 ? (i + k) : 6)];
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], (l * l_2), n);
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, const double* s1, double* s2, const double* state) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&state[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = state[((i + k) < 6 ? (i + k) : 6)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s1[((i + k) < 6 ? (i + k) : 6)];
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, const double* s3, double* s4, const double* t2) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = t2[0];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s3[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s3[((i + k) < 6 ? (i + k) : 6)];
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], (l * l_2), n);
}
static inline __attribute__((always_inline)) void lanes_4(long long i, long long n, const double* s4, double* s6, const double* state) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&state[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = state[((i + k) < 6 ? (i + k) : 6)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s4[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s4[((i + k) < 6 ? (i + k) : 6)];
  lanes_8_8_8_8_vec_st(&s6[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_5(long long i, long long n, const double* dt, double* s5, const double* s7) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = dt[0];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s7[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s7[((i + k) < 6 ? (i + k) : 6)];
  lanes_8_8_8_8_vec_st(&s5[(i) + 0], (l * l_2), n);
}
static inline __attribute__((always_inline)) void lanes_6(long long i, long long n, const double* s5, double* s8, const double* state) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&state[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = state[((i + k) < 6 ? (i + k) : 6)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s5[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s5[((i + k) < 6 ? (i + k) : 6)];
  lanes_8_8_8_8_vec_st(&s8[(i) + 0], (l + l_2), n);
}
static inline __attribute__((always_inline)) void lanes_7(long long i, long long n, const double* pw, const double* s1, double* s3) {
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = s1[((i + k) < 3 ? (i + k) : 3)];
  lanes_4_4_4_4_vec l_2;
  if (n == SCALY_WIDTH_4_4_4_4) l_2 = *(const lanes_4_4_4_4_vec_mem*)(&pw[i]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2[k] = pw[((i + k) < 3 ? (i + k) : 3)];
  lanes_4_4_4_4_vec_st(&s3[(i) + 0], (l / l_2), n);
}
static inline __attribute__((always_inline)) void lanes_8(long long i, long long n, const double* pw, const double* s1, double* s2) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[((i + k) < 255 ? (i + k) : 255)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&pw[(1540 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = pw[(1540 + ((i + k) < 255 ? (i + k) : 255))];
  lanes_8_8_8_8_vec v0 = (l + l_2);
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.5;
  lanes_8_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_2[k] = 0.0001;
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], (b * (v0 + lanes_8_8_8_8_vec_sqrt(((v0 * v0) + b_2)))), n);
}
static inline __attribute__((always_inline)) void lanes_9(long long i, long long n, const double* pw, const double* s1, double* s2) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[((i + k) < 127 ? (i + k) : 127)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&pw[(34564 + i)]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = pw[(34564 + ((i + k) < 127 ? (i + k) : 127))];
  lanes_8_8_8_8_vec v1 = (l + l_2);
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.5;
  lanes_8_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_2[k] = 0.0001;
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], (b * (v1 + lanes_8_8_8_8_vec_sqrt(((v1 * v1) + b_2)))), n);
}
static inline __attribute__((always_inline)) void lanes_10(long long i, long long n, double* acc_t26, const double* pw, const double* s2, int64_t i_t26) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s2[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s2[((i + k) < 127 ? (i + k) : 127)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&pw[(34692 + ((i_t26 * 128) + i))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = pw[(34692 + ((i_t26 * 128) + ((i + k) < 127 ? (i + k) : 127)))];
  for (long long k = 0; k < n; ++k) acc_t26[0] = (acc_t26[0] + (l_2[k] * l[k]));
}
static inline void ctdt_dt_mlp_step_hoisted_2_3_4_raw(const double* state, const double* u, const double* pw, const double* physics, const double* dt, const double* t0, const double* t2, double* next) {
  double s0[7];
  double s1[256];
  double s2[256];
  double s3[7];
  double s4[7];
  double s5[7];
  double s6[7];
  double s7[7];
  double s8[7];
  double s9[7];
  double s10[7];
  double s11[1];
  ctdt_pose_dot_raw(state, physics, s0);
  for (long long i_t3_start = 0; i_t3_start <= 7 - SCALY_WIDTH_8_8_8_8; i_t3_start += SCALY_WIDTH_8_8_8_8) {
    lanes_1(i_t3_start, SCALY_WIDTH_8_8_8_8, s0, s1, t2);
  }
#if (7 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_1(7 - 7 % SCALY_WIDTH_8_8_8_8, 7 % SCALY_WIDTH_8_8_8_8, s0, s1, t2);
#endif
  for (long long i_t4_start = 0; i_t4_start <= 7 - SCALY_WIDTH_8_8_8_8; i_t4_start += SCALY_WIDTH_8_8_8_8) {
    lanes_2(i_t4_start, SCALY_WIDTH_8_8_8_8, s1, s2, state);
  }
#if (7 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_2(7 - 7 % SCALY_WIDTH_8_8_8_8, 7 % SCALY_WIDTH_8_8_8_8, s1, s2, state);
#endif
  ctdt_pose_dot_raw(s2, physics, s3);
  for (long long i_t6 = 0; i_t6 < 3; ++i_t6) {
    s4[i_t6] = (2.0 * s3[i_t6]);
  }
  for (long long i_t7 = 0; i_t7 < 3; ++i_t7) {
    s5[i_t7] = (s0[i_t7] + s4[i_t7]);
  }
  for (long long i_t8_start = 0; i_t8_start <= 7 - SCALY_WIDTH_8_8_8_8; i_t8_start += SCALY_WIDTH_8_8_8_8) {
    lanes_3(i_t8_start, SCALY_WIDTH_8_8_8_8, s3, s4, t2);
  }
#if (7 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_3(7 - 7 % SCALY_WIDTH_8_8_8_8, 7 % SCALY_WIDTH_8_8_8_8, s3, s4, t2);
#endif
  for (long long i_t9_start = 0; i_t9_start <= 7 - SCALY_WIDTH_8_8_8_8; i_t9_start += SCALY_WIDTH_8_8_8_8) {
    lanes_4(i_t9_start, SCALY_WIDTH_8_8_8_8, s4, s6, state);
  }
#if (7 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_4(7 - 7 % SCALY_WIDTH_8_8_8_8, 7 % SCALY_WIDTH_8_8_8_8, s4, s6, state);
#endif
  ctdt_pose_dot_raw(s6, physics, s7);
  for (long long i_t11 = 0; i_t11 < 3; ++i_t11) {
    s8[i_t11] = (2.0 * s7[i_t11]);
  }
  for (long long i_t12 = 0; i_t12 < 3; ++i_t12) {
    s9[i_t12] = (s5[i_t12] + s8[i_t12]);
  }
  for (long long i_t13_start = 0; i_t13_start <= 7 - SCALY_WIDTH_8_8_8_8; i_t13_start += SCALY_WIDTH_8_8_8_8) {
    lanes_5(i_t13_start, SCALY_WIDTH_8_8_8_8, dt, s5, s7);
  }
#if (7 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_5(7 - 7 % SCALY_WIDTH_8_8_8_8, 7 % SCALY_WIDTH_8_8_8_8, dt, s5, s7);
#endif
  for (long long i_t14_start = 0; i_t14_start <= 7 - SCALY_WIDTH_8_8_8_8; i_t14_start += SCALY_WIDTH_8_8_8_8) {
    lanes_6(i_t14_start, SCALY_WIDTH_8_8_8_8, s5, s8, state);
  }
#if (7 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_6(7 - 7 % SCALY_WIDTH_8_8_8_8, 7 % SCALY_WIDTH_8_8_8_8, s5, s8, state);
#endif
  ctdt_pose_dot_raw(s8, physics, s10);
  for (long long i_t16 = 0; i_t16 < 3; ++i_t16) {
    s0[i_t16] = (s9[i_t16] + s10[i_t16]);
  }
  for (long long i_t17 = 0; i_t17 < 3; ++i_t17) {
    s1[i_t17] = (t0[0] * s0[i_t17]);
  }
  for (long long i_t18 = 0; i_t18 < 3; ++i_t18) {
    s0[i_t18] = (state[i_t18] + s1[i_t18]);
  }
  *(double2*)(s1) = (double2){state[3], (state[4] - state[6])};
  *(double2*)(s1 + 2) = (double2){state[5], state[6]};
  *(double2*)(s2) = (double2){u[1], u[0]};
  for (long long j_t21_0_start = 0; j_t21_0_start <= 4 - SCALY_WIDTH_4_4_4_4; j_t21_0_start += SCALY_WIDTH_4_4_4_4) {
    lanes_7(j_t21_0_start, SCALY_WIDTH_4_4_4_4, pw, s1, s3);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_7(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, pw, s1, s3);
#endif
  for (long long j_t21_1 = 0; j_t21_1 < 2; ++j_t21_1) {
    s3[(4 + j_t21_1)] = s2[j_t21_1];
  }
  for (long long i_t22_block = 0; i_t22_block < 64; ++i_t22_block) {
    double acc_t22 = 0.0;
    double acc_t22_2 = 0.0;
    double acc_t22_3 = 0.0;
    double acc_t22_4 = 0.0;
    for (long long k_t22 = 0; k_t22 < 6; ++k_t22) {
      acc_t22 = (acc_t22 + (pw[(4 + (((i_t22_block * 4) * 6) + k_t22))] * s3[k_t22]));
      acc_t22_2 = (acc_t22_2 + (pw[(4 + ((((i_t22_block * 4) + 1) * 6) + k_t22))] * s3[k_t22]));
      acc_t22_3 = (acc_t22_3 + (pw[(4 + ((((i_t22_block * 4) + 2) * 6) + k_t22))] * s3[k_t22]));
      acc_t22_4 = (acc_t22_4 + (pw[(4 + ((((i_t22_block * 4) + 3) * 6) + k_t22))] * s3[k_t22]));
    }
    s1[(i_t22_block * 4)] = acc_t22;
    s1[((i_t22_block * 4) + 1)] = acc_t22_2;
    s1[((i_t22_block * 4) + 2)] = acc_t22_3;
    s1[((i_t22_block * 4) + 3)] = acc_t22_4;
  }
  for (long long i_t23_start = 0; i_t23_start <= 256 - SCALY_WIDTH_8_8_8_8; i_t23_start += SCALY_WIDTH_8_8_8_8) {
    lanes_8(i_t23_start, SCALY_WIDTH_8_8_8_8, pw, s1, s2);
  }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_8(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s1, s2);
#endif
  for (long long i_t24_block = 0; i_t24_block < 32; ++i_t24_block) {
    double acc_t24 = 0.0;
    double acc_t24_2 = 0.0;
    double acc_t24_3 = 0.0;
    double acc_t24_4 = 0.0;
    for (long long k_t24 = 0; k_t24 < 256; ++k_t24) {
      acc_t24 = (acc_t24 + (pw[(1796 + (((i_t24_block * 4) * 256) + k_t24))] * s2[k_t24]));
      acc_t24_2 = (acc_t24_2 + (pw[(1796 + ((((i_t24_block * 4) + 1) * 256) + k_t24))] * s2[k_t24]));
      acc_t24_3 = (acc_t24_3 + (pw[(1796 + ((((i_t24_block * 4) + 2) * 256) + k_t24))] * s2[k_t24]));
      acc_t24_4 = (acc_t24_4 + (pw[(1796 + ((((i_t24_block * 4) + 3) * 256) + k_t24))] * s2[k_t24]));
    }
    s1[(i_t24_block * 4)] = acc_t24;
    s1[((i_t24_block * 4) + 1)] = acc_t24_2;
    s1[((i_t24_block * 4) + 2)] = acc_t24_3;
    s1[((i_t24_block * 4) + 3)] = acc_t24_4;
  }
  for (long long i_t25_start = 0; i_t25_start <= 128 - SCALY_WIDTH_8_8_8_8; i_t25_start += SCALY_WIDTH_8_8_8_8) {
    lanes_9(i_t25_start, SCALY_WIDTH_8_8_8_8, pw, s1, s2);
  }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_9(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s1, s2);
#endif
  for (long long i_t26 = 0; i_t26 < 3; ++i_t26) {
    double acc_t26 = 0.0;
    for (long long k_t26_start = 0; k_t26_start <= 128 - SCALY_WIDTH_8_8_8_8; k_t26_start += SCALY_WIDTH_8_8_8_8) {
      lanes_10(k_t26_start, SCALY_WIDTH_8_8_8_8, &acc_t26, pw, s2, i_t26);
    }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_10(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, &acc_t26, pw, s2, i_t26);
#endif
    s1[i_t26] = acc_t26;
  }
  for (long long i_t27 = 0; i_t27 < 3; ++i_t27) {
    s2[i_t27] = (s1[i_t27] + pw[(35076 + i_t27)]);
  }
  double v2 = state[6];
  s11[0] = (v2 + ((dt[0] * ((u[1] * physics[2]) - v2)) / physics[3]));
  *(double2*)(next) = (double2){s0[0], s0[1]};
  *(double2*)(next + 2) = (double2){s0[2], s2[0]};
  *(double2*)(next + 4) = (double2){(s2[1] + s11[0]), s2[2]};
  next[6] = s11[0];
}

static inline void wall_hcbf_adj_7027c40181_hoist_1_raw(const double* physics, double* t0, double* t1, double* t16, double* t27, double* t28) {
  t0[0] = (physics[6] + 1.0);
  t1[0] = (physics[7] - 1.0);
  t16[0] = (physics[0] + physics[1]);
  t27[0] = (physics[4] + 1.0);
  t28[0] = (physics[5] - 1.0);
}

static inline void pair_hcbf_adj_8122e51cae_hoist_2_raw(const double* physics, double* t9) {
  t9[0] = (physics[0] + physics[1]);
}

static inline __attribute__((always_inline)) void lanes_11(long long i, long long n, double* s0) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s0[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_12(long long i, long long n, const double* k34, const double* pw, double* s0, int64_t i_t33_0, int64_t k_t33) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = ((i_t33_0 * 128) + ((i + k) < 127 ? (i + k) : 127));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[v0[k]];
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = k34[((i_t33_0 * 3) + k_t33)];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  lanes_8_8_8_8_vec l_3;
  if (n == SCALY_WIDTH_8_8_8_8) l_3 = *(const lanes_8_8_8_8_vec_mem*)(&pw[(34692 + ((k_t33 * 128) + i))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_3[k] = pw[(34692 + ((k_t33 * 128) + ((i + k) < 127 ? (i + k) : 127)))];
  lanes_8_8_8_8_vec_st(&s0[(v0[0]) + 0], (l + (l_2 * l_3)), n);
}
static inline __attribute__((always_inline)) void lanes_13(long long i, long long n, double* t35) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&t35[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_14(long long i, long long n, const double* s0, double* t35) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s0[((i + k) < 383 ? (i + k) : 383)];
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.5;
  lanes_8_8_8_8_vec_st(&t35[(i) + 0], (l * b), n);
}
static inline __attribute__((always_inline)) void lanes_15(long long i, long long n, const double* k44, const double* physics, double* s0) {
  double ls[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = k44[(((i + k) < 3 ? (i + k) : 3) % 2)];
  lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
  double l_2s[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2s[k] = physics[3];
  lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
  lanes_4_4_4_4_vec_st(&s0[(i) + 0], (l / l_2), n);
}
static inline __attribute__((always_inline)) void lanes_16(long long i, long long n, const double* dt, const double* s0, double* s1) {
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&s0[i]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = s0[((i + k) < 3 ? (i + k) : 3)];
  double l_2s[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2s[k] = dt[0];
  lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
  lanes_4_4_4_4_vec_st(&s1[(i) + 0], (l * l_2), n);
}
static inline __attribute__((always_inline)) void lanes_17(long long i, long long n, const double* physics, const double* s1, double* t46) {
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = s1[((i + k) < 3 ? (i + k) : 3)];
  double l_2s[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2s[k] = physics[2];
  lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
  lanes_4_4_4_4_vec_st(&t46[(i) + 0], (l * l_2), n);
}
static __attribute__((noinline)) void ctdt_dt_mlp_step_adj_7027c40181_fwd_pack_07b778dce8_support_hoist_2_4_5_raw(const double* pw, const double* physics, const double* dt, double* t15, double* t35, double* t46) {
  static const double k16[12] = {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  double s0[512];
  static const double k34[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
  static const double k44[2] = {0, 1};
  double s1[4];
  for (long long i_t15_0 = 0; i_t15_0 < 2; ++i_t15_0) {
    for (long long i_t15_block = 0; i_t15_block < 64; ++i_t15_block) {
      double acc_t15 = 0.0;
      double acc_t15_2 = 0.0;
      double acc_t15_3 = 0.0;
      double acc_t15_4 = 0.0;
      for (long long k_t15 = 0; k_t15 < 6; ++k_t15) {
        acc_t15 = (acc_t15 + (pw[(4 + (((i_t15_block * 4) * 6) + k_t15))] * k16[((i_t15_0 * 6) + k_t15)]));
        acc_t15_2 = (acc_t15_2 + (pw[(4 + ((((i_t15_block * 4) + 1) * 6) + k_t15))] * k16[((i_t15_0 * 6) + k_t15)]));
        acc_t15_3 = (acc_t15_3 + (pw[(4 + ((((i_t15_block * 4) + 2) * 6) + k_t15))] * k16[((i_t15_0 * 6) + k_t15)]));
        acc_t15_4 = (acc_t15_4 + (pw[(4 + ((((i_t15_block * 4) + 3) * 6) + k_t15))] * k16[((i_t15_0 * 6) + k_t15)]));
      }
      t15[((i_t15_0 * 256) + (i_t15_block * 4))] = acc_t15;
      t15[((i_t15_0 * 256) + ((i_t15_block * 4) + 1))] = acc_t15_2;
      t15[((i_t15_0 * 256) + ((i_t15_block * 4) + 2))] = acc_t15_3;
      t15[((i_t15_0 * 256) + ((i_t15_block * 4) + 3))] = acc_t15_4;
    }
  }
  for (long long i_t33_start = 0; i_t33_start <= 512 - SCALY_WIDTH_8_8_8_8; i_t33_start += SCALY_WIDTH_8_8_8_8) {
    lanes_11(i_t33_start, SCALY_WIDTH_8_8_8_8, s0);
  }
#if (512 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_11(512 - 512 % SCALY_WIDTH_8_8_8_8, 512 % SCALY_WIDTH_8_8_8_8, s0);
#endif
  for (long long i_t33_0 = 0; i_t33_0 < 4; ++i_t33_0) {
    for (long long k_t33 = 0; k_t33 < 3; ++k_t33) {
      for (long long i_t33_start_2 = 0; i_t33_start_2 <= 128 - SCALY_WIDTH_8_8_8_8; i_t33_start_2 += SCALY_WIDTH_8_8_8_8) {
        lanes_12(i_t33_start_2, SCALY_WIDTH_8_8_8_8, k34, pw, s0, i_t33_0, k_t33);
      }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
      lanes_12(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, k34, pw, s0, i_t33_0, k_t33);
#endif
    }
  }
  for (long long zero_t35_start = 0; zero_t35_start <= 512 - SCALY_WIDTH_8_8_8_8; zero_t35_start += SCALY_WIDTH_8_8_8_8) {
    lanes_13(zero_t35_start, SCALY_WIDTH_8_8_8_8, t35);
  }
#if (512 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_13(512 - 512 % SCALY_WIDTH_8_8_8_8, 512 % SCALY_WIDTH_8_8_8_8, t35);
#endif
  for (long long seed_t35_start = 0; seed_t35_start <= 384 - SCALY_WIDTH_8_8_8_8; seed_t35_start += SCALY_WIDTH_8_8_8_8) {
    lanes_14(seed_t35_start, SCALY_WIDTH_8_8_8_8, s0, t35);
  }
#if (384 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_14(384 - 384 % SCALY_WIDTH_8_8_8_8, 384 % SCALY_WIDTH_8_8_8_8, s0, t35);
#endif
  for (long long i_t43_start = 0; i_t43_start <= 4 - SCALY_WIDTH_4_4_4_4; i_t43_start += SCALY_WIDTH_4_4_4_4) {
    lanes_15(i_t43_start, SCALY_WIDTH_4_4_4_4, k44, physics, s0);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_15(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, k44, physics, s0);
#endif
  for (long long i_t45_start = 0; i_t45_start <= 4 - SCALY_WIDTH_4_4_4_4; i_t45_start += SCALY_WIDTH_4_4_4_4) {
    lanes_16(i_t45_start, SCALY_WIDTH_4_4_4_4, dt, s0, s1);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_16(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, dt, s0, s1);
#endif
  for (long long i_t46_start = 0; i_t46_start <= 4 - SCALY_WIDTH_4_4_4_4; i_t46_start += SCALY_WIDTH_4_4_4_4) {
    lanes_17(i_t46_start, SCALY_WIDTH_4_4_4_4, physics, s1, t46);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_17(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, physics, s1, t46);
#endif
}

static __attribute__((noinline)) void ctdt_dt_mlp_step_fwd_67b047f677_hoist_2_3_4_raw(const double* pw, const double* physics, const double* dt, double* t0, double* t19) {
  static const double k1[12] = {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  double s0[2];
  static const double k17[2] = {0, 1};
  double s1[2];
  for (long long i_t0_0 = 0; i_t0_0 < 2; ++i_t0_0) {
    for (long long i_t0_block = 0; i_t0_block < 64; ++i_t0_block) {
      double acc_t0 = 0.0;
      double acc_t0_2 = 0.0;
      double acc_t0_3 = 0.0;
      double acc_t0_4 = 0.0;
      for (long long k_t0 = 0; k_t0 < 6; ++k_t0) {
        acc_t0 = (acc_t0 + (pw[(4 + (((i_t0_block * 4) * 6) + k_t0))] * k1[((i_t0_0 * 6) + k_t0)]));
        acc_t0_2 = (acc_t0_2 + (pw[(4 + ((((i_t0_block * 4) + 1) * 6) + k_t0))] * k1[((i_t0_0 * 6) + k_t0)]));
        acc_t0_3 = (acc_t0_3 + (pw[(4 + ((((i_t0_block * 4) + 2) * 6) + k_t0))] * k1[((i_t0_0 * 6) + k_t0)]));
        acc_t0_4 = (acc_t0_4 + (pw[(4 + ((((i_t0_block * 4) + 3) * 6) + k_t0))] * k1[((i_t0_0 * 6) + k_t0)]));
      }
      t0[((i_t0_0 * 256) + (i_t0_block * 4))] = acc_t0;
      t0[((i_t0_0 * 256) + ((i_t0_block * 4) + 1))] = acc_t0_2;
      t0[((i_t0_0 * 256) + ((i_t0_block * 4) + 2))] = acc_t0_3;
      t0[((i_t0_0 * 256) + ((i_t0_block * 4) + 3))] = acc_t0_4;
    }
  }
  for (long long i_t16 = 0; i_t16 < 2; ++i_t16) {
    s0[i_t16] = (k17[i_t16] * physics[2]);
  }
  for (long long i_t18 = 0; i_t18 < 2; ++i_t18) {
    s1[i_t18] = (dt[0] * s0[i_t18]);
  }
  for (long long i_t19 = 0; i_t19 < 2; ++i_t19) {
    t19[i_t19] = (s1[i_t19] / physics[3]);
  }
}

static __attribute__((noinline)) void wall_hcbf_adj_7027c40181_fwd_bca3ceefe2_hoist_1_raw(const double* physics, double* t0, double* t1, double* t114, double* t209, double* t210) {
  t0[0] = (physics[6] + 1.0);
  t1[0] = (physics[7] - 1.0);
  t114[0] = (physics[0] + physics[1]);
  t209[0] = (physics[4] + 1.0);
  t210[0] = (physics[5] - 1.0);
}

static __attribute__((noinline)) void pair_hcbf_adj_8122e51cae_fwd_pack_ce37faec7d_hoist_2_raw(const double* physics, double* t34) {
  t34[0] = (physics[0] + physics[1]);
}

static inline __attribute__((always_inline)) void lanes_71(long long i, long long n, double* s0, const double* u_s) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&u_s[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = u_s[((i + k) < 15 ? (i + k) : 15)];
  lanes_8_8_8_8_vec_st(&s0[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_72(long long i, long long n, double* s0, const double* u_s) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = (16 + ((i + k) < 59 ? (i + k) : 59));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&u_s[v0[0]]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = u_s[v0[k]];
  lanes_8_8_8_8_vec_st(&s0[(v0[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_73(long long i, long long n, const double* physics, const double* s1, const double* s2, const double* s3, const double* s4, const double* s5, const double* s6, double* s7, const double* t9) {
  double ls[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) ls[k] = t9[((4 * ((i + k) < 7 ? (i + k) : 7)) + 0)];
  lanes_2_4_8_8_vec l = *(const lanes_2_4_8_8_vec_mem*)ls;
  lanes_2_4_8_8_vec lane_v0 = l;
  double l_2s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_2s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 0)];
  lanes_2_4_8_8_vec l_2 = *(const lanes_2_4_8_8_vec_mem*)l_2s;
  lanes_2_4_8_8_vec lane_v1 = l_2;
  double l_3s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_3s[k] = s5[0];
  lanes_2_4_8_8_vec l_3 = *(const lanes_2_4_8_8_vec_mem*)l_3s;
  lanes_2_4_8_8_vec lane_v2 = (lane_v1 - l_3);
  double l_4s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_4s[k] = t9[((4 * ((i + k) < 7 ? (i + k) : 7)) + 1)];
  lanes_2_4_8_8_vec l_4 = *(const lanes_2_4_8_8_vec_mem*)l_4s;
  lanes_2_4_8_8_vec lane_v7 = l_4;
  double l_5s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_5s[k] = s6[0];
  lanes_2_4_8_8_vec l_5 = *(const lanes_2_4_8_8_vec_mem*)l_5s;
  lanes_2_4_8_8_vec lane_v8 = (l_5 - lane_v1);
  double l_6s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_6s[k] = t9[((4 * ((i + k) < 7 ? (i + k) : 7)) + 2)];
  lanes_2_4_8_8_vec l_6 = *(const lanes_2_4_8_8_vec_mem*)l_6s;
  lanes_2_4_8_8_vec lane_v13 = l_6;
  double l_7s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_7s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 1)];
  lanes_2_4_8_8_vec l_7 = *(const lanes_2_4_8_8_vec_mem*)l_7s;
  lanes_2_4_8_8_vec lane_v14 = l_7;
  double l_8s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_8s[k] = s1[0];
  lanes_2_4_8_8_vec l_8 = *(const lanes_2_4_8_8_vec_mem*)l_8s;
  lanes_2_4_8_8_vec lane_v15 = (lane_v14 - l_8);
  double l_9s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_9s[k] = t9[((4 * ((i + k) < 7 ? (i + k) : 7)) + 3)];
  lanes_2_4_8_8_vec l_9 = *(const lanes_2_4_8_8_vec_mem*)l_9s;
  lanes_2_4_8_8_vec lane_v20 = l_9;
  double l_10s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_10s[k] = s2[0];
  lanes_2_4_8_8_vec l_10 = *(const lanes_2_4_8_8_vec_mem*)l_10s;
  lanes_2_4_8_8_vec lane_v21 = (l_10 - lane_v14);
  double l_11s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_11s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 3)];
  lanes_2_4_8_8_vec l_11 = *(const lanes_2_4_8_8_vec_mem*)l_11s;
  lanes_2_4_8_8_vec lane_v27 = l_11;
  double l_12s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_12s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 4)];
  lanes_2_4_8_8_vec l_12 = *(const lanes_2_4_8_8_vec_mem*)l_12s;
  lanes_2_4_8_8_vec lane_v28 = l_12;
  double l_13s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_13s[k] = physics[(0 + 0)];
  lanes_2_4_8_8_vec l_13 = *(const lanes_2_4_8_8_vec_mem*)l_13s;
  lanes_2_4_8_8_vec lane_v32 = l_13;
  double l_14s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_14s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 5)];
  lanes_2_4_8_8_vec l_14 = *(const lanes_2_4_8_8_vec_mem*)l_14s;
  lanes_2_4_8_8_vec lane_v33 = l_14;
  double l_15s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_15s[k] = s4[0];
  lanes_2_4_8_8_vec l_15 = *(const lanes_2_4_8_8_vec_mem*)l_15s;
  lanes_2_4_8_8_vec lane_v36 = l_15;
  double l_16s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_16s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 2)];
  lanes_2_4_8_8_vec l_16 = *(const lanes_2_4_8_8_vec_mem*)l_16s;
  lanes_2_4_8_8_vec lane_v40 = l_16;
  lanes_2_4_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b[k] = 1e-08;
  lanes_2_4_8_8_vec lane_v3 = lanes_2_4_8_8_vec_sqrt(((lane_v2 * lane_v2) + b));
  lanes_2_4_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_2[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_3[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec lane_v4 = (lane_v0 * (b_2 * lanes_2_4_8_8_vec_pow(lane_v3, b_3)));
  lanes_2_4_8_8_vec lane_v5 = (lane_v2 / lane_v3);
  lanes_2_4_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_4[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_5[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_6[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_7[k] = 0.5;
  lanes_2_4_8_8_vec lane_v6 = ((((((lane_v0 * lane_v5) * b_4) * (b_5 * lanes_2_4_8_8_vec_pow(lane_v3, b_6))) - ((lane_v4 * lane_v5) / lane_v3)) * (b_7 / lane_v3)) * lane_v2);
  lanes_2_4_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_8[k] = 1e-08;
  lanes_2_4_8_8_vec lane_v9 = lanes_2_4_8_8_vec_sqrt(((lane_v8 * lane_v8) + b_8));
  lanes_2_4_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_9[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_10[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec lane_v10 = (lane_v7 * (b_9 * lanes_2_4_8_8_vec_pow(lane_v9, b_10)));
  lanes_2_4_8_8_vec lane_v11 = (lane_v8 / lane_v9);
  lanes_2_4_8_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_11[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_12[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_13[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_14[k] = 0.5;
  lanes_2_4_8_8_vec lane_v12 = ((((((lane_v7 * lane_v11) * b_11) * (b_12 * lanes_2_4_8_8_vec_pow(lane_v9, b_13))) - ((lane_v10 * lane_v11) / lane_v9)) * (b_14 / lane_v9)) * lane_v8);
  lanes_2_4_8_8_vec r = ((((lane_v4 / lane_v3) + lane_v6) + lane_v6) - (((lane_v10 / lane_v9) + lane_v12) + lane_v12));
  for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 7) + 0)) + 0] = r[k];
  lanes_2_4_8_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_15[k] = 1e-08;
  lanes_2_4_8_8_vec lane_v16 = lanes_2_4_8_8_vec_sqrt(((lane_v15 * lane_v15) + b_15));
  lanes_2_4_8_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_16[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_17[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec lane_v17 = (lane_v13 * (b_16 * lanes_2_4_8_8_vec_pow(lane_v16, b_17)));
  lanes_2_4_8_8_vec lane_v18 = (lane_v15 / lane_v16);
  lanes_2_4_8_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_18[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_19[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_20[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_21[k] = 0.5;
  lanes_2_4_8_8_vec lane_v19 = ((((((lane_v13 * lane_v18) * b_18) * (b_19 * lanes_2_4_8_8_vec_pow(lane_v16, b_20))) - ((lane_v17 * lane_v18) / lane_v16)) * (b_21 / lane_v16)) * lane_v15);
  lanes_2_4_8_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_22[k] = 1e-08;
  lanes_2_4_8_8_vec lane_v22 = lanes_2_4_8_8_vec_sqrt(((lane_v21 * lane_v21) + b_22));
  lanes_2_4_8_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_23[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_24[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec lane_v23 = (lane_v20 * (b_23 * lanes_2_4_8_8_vec_pow(lane_v22, b_24)));
  lanes_2_4_8_8_vec lane_v24 = (lane_v21 / lane_v22);
  lanes_2_4_8_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_25[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_26[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_27[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_28[k] = 0.5;
  lanes_2_4_8_8_vec lane_v25 = ((((((lane_v20 * lane_v24) * b_25) * (b_26 * lanes_2_4_8_8_vec_pow(lane_v22, b_27))) - ((lane_v23 * lane_v24) / lane_v22)) * (b_28 / lane_v22)) * lane_v21);
  lanes_2_4_8_8_vec r_2 = ((((lane_v17 / lane_v16) + lane_v19) + lane_v19) - (((lane_v23 / lane_v22) + lane_v25) + lane_v25));
  for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 7) + 1)) + 0] = r_2[k];
  lanes_2_4_8_8_vec lane_v26 = (lane_v13 - lane_v20);
  lanes_2_4_8_8_vec lane_v29 = lanes_2_4_8_8_vec_cos(lane_v28);
  lanes_2_4_8_8_vec lane_v30 = (lane_v0 - lane_v7);
  lanes_2_4_8_8_vec lane_v31 = lanes_2_4_8_8_vec_sin(lane_v28);
  lanes_2_4_8_8_vec lane_v34 = (lane_v28 - lane_v33);
  lanes_2_4_8_8_vec lane_v35 = lanes_2_4_8_8_vec_sin(lane_v34);
  lanes_2_4_8_8_vec lane_v37 = (lane_v36 * lanes_2_4_8_8_vec_cos(lane_v33));
  lanes_2_4_8_8_vec lane_v38 = ((lane_v27 * lane_v35) / lane_v37);
  lanes_2_4_8_8_vec lane_v39 = ((lane_v27 * lane_v31) - (lane_v32 * lane_v38));
  lanes_2_4_8_8_vec lane_v41 = lanes_2_4_8_8_vec_cos(lane_v40);
  lanes_2_4_8_8_vec lane_v42 = lanes_2_4_8_8_vec_sin(lane_v40);
  lanes_2_4_8_8_vec r_3 = ((((lane_v26 * (lane_v27 * lane_v29)) - (lane_v30 * lane_v39)) * lane_v41) - (((lane_v26 * lane_v39) + (lane_v30 * (lane_v27 * lane_v29))) * lane_v42));
  for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 7) + 2)) + 0] = r_3[k];
  lanes_2_4_8_8_vec lane_v43 = ((lane_v26 * lane_v41) - (lane_v30 * lane_v42));
  lanes_2_4_8_8_vec lane_v44 = ((lane_v43 * lane_v32) / lane_v37);
  lanes_2_4_8_8_vec lane_v45 = ((lane_v26 * lane_v42) + (lane_v30 * lane_v41));
  lanes_2_4_8_8_vec r_4 = (((lane_v43 * lane_v31) - (lane_v44 * lane_v35)) + (lane_v45 * lane_v29));
  for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 7) + 3)) + 0] = r_4[k];
  lanes_2_4_8_8_vec lane_v46 = ((lane_v44 * lane_v27) * lanes_2_4_8_8_vec_cos(lane_v34));
  lanes_2_4_8_8_vec r_5 = ((((lane_v43 * lane_v27) * lane_v29) - lane_v46) - ((lane_v45 * lane_v27) * lane_v31));
  for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 7) + 4)) + 0] = r_5[k];
  lanes_2_4_8_8_vec r_6 = (lane_v46 - (((((lane_v43 * lane_v32) * lane_v38) / lane_v37) * lane_v36) * lanes_2_4_8_8_vec_sin(lane_v33)));
  for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 7) + 5)) + 0] = r_6[k];
  lanes_2_4_8_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_29[k] = 0.0;
  lanes_2_4_8_8_vec r_7 = b_29;
  for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 7) + 6)) + 0] = r_7[k];
}
static inline __attribute__((always_inline)) void lanes_74(long long i, long long n, double* s1) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_75(long long i, long long n, double* s1, const double* s7) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s7[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s7[((i + k) < 55 ? (i + k) : 55)];
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_76(long long i, long long n, const int64_t* k13, double* s2, const double* s3) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s3[k13[((i + k) < 195 ? (i + k) : 195)]];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_77(long long i, long long n, const int64_t* k15, const double* s3, double* s4) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s3[k15[((i + k) < 195 ? (i + k) : 195)]];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_78(long long i, long long n, const double* physics, const double* s2, const double* s4, const double* s5, double* s6, const double* t16) {
  lanes_1_2_4_8_vec l;
  if (n == SCALY_WIDTH_1_2_4_8) l = *(const lanes_1_2_4_8_vec_mem*)(&t16[(i + 0)]);
  else for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l[k] = t16[(((i + k) < 27 ? (i + k) : 27) + 0)];
  lanes_1_2_4_8_vec lane_v0_2 = l;
  int64_t v1[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v1[k] = (7 * ((i + k) < 27 ? (i + k) : 27));
  double l_2s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_2s[k] = s4[(v1[k] + 0)];
  lanes_1_2_4_8_vec l_2 = *(const lanes_1_2_4_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_3s[k] = s2[(v1[k] + 0)];
  lanes_1_2_4_8_vec l_3 = *(const lanes_1_2_4_8_vec_mem*)l_3s;
  lanes_1_2_4_8_vec lane_v1_2 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_4s[k] = s4[(v1[k] + 1)];
  lanes_1_2_4_8_vec l_4 = *(const lanes_1_2_4_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_5s[k] = s2[(v1[k] + 1)];
  lanes_1_2_4_8_vec l_5 = *(const lanes_1_2_4_8_vec_mem*)l_5s;
  lanes_1_2_4_8_vec lane_v2_2 = (l_4 - l_5);
  double l_6s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_6s[k] = s4[(v1[k] + 3)];
  lanes_1_2_4_8_vec l_6 = *(const lanes_1_2_4_8_vec_mem*)l_6s;
  lanes_1_2_4_8_vec lane_v11_2 = l_6;
  double l_7s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_7s[k] = s4[(v1[k] + 4)];
  lanes_1_2_4_8_vec l_7 = *(const lanes_1_2_4_8_vec_mem*)l_7s;
  lanes_1_2_4_8_vec lane_v12_2 = l_7;
  double l_8s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_8s[k] = s4[(v1[k] + 2)];
  lanes_1_2_4_8_vec l_8 = *(const lanes_1_2_4_8_vec_mem*)l_8s;
  lanes_1_2_4_8_vec lane_v15_2 = l_8;
  double l_9s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_9s[k] = physics[(0 + 0)];
  lanes_1_2_4_8_vec l_9 = *(const lanes_1_2_4_8_vec_mem*)l_9s;
  lanes_1_2_4_8_vec lane_v18_2 = l_9;
  double l_10s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_10s[k] = s4[(v1[k] + 5)];
  lanes_1_2_4_8_vec l_10 = *(const lanes_1_2_4_8_vec_mem*)l_10s;
  lanes_1_2_4_8_vec lane_v19_2 = l_10;
  double l_11s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_11s[k] = s5[0];
  lanes_1_2_4_8_vec l_11 = *(const lanes_1_2_4_8_vec_mem*)l_11s;
  lanes_1_2_4_8_vec lane_v22_2 = l_11;
  double l_12s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_12s[k] = s2[(v1[k] + 3)];
  lanes_1_2_4_8_vec l_12 = *(const lanes_1_2_4_8_vec_mem*)l_12s;
  lanes_1_2_4_8_vec lane_v27_2 = l_12;
  double l_13s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_13s[k] = s2[(v1[k] + 4)];
  lanes_1_2_4_8_vec l_13 = *(const lanes_1_2_4_8_vec_mem*)l_13s;
  lanes_1_2_4_8_vec lane_v28_2 = l_13;
  double l_14s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_14s[k] = s2[(v1[k] + 2)];
  lanes_1_2_4_8_vec l_14 = *(const lanes_1_2_4_8_vec_mem*)l_14s;
  lanes_1_2_4_8_vec lane_v31_2 = l_14;
  double l_15s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_15s[k] = s2[(v1[k] + 5)];
  lanes_1_2_4_8_vec l_15 = *(const lanes_1_2_4_8_vec_mem*)l_15s;
  lanes_1_2_4_8_vec lane_v34_2 = l_15;
  lanes_1_2_4_8_vec lane_v13_2 = lanes_1_2_4_8_vec_cos(lane_v12_2);
  lanes_1_2_4_8_vec lane_v14_2 = (lane_v11_2 * lane_v13_2);
  lanes_1_2_4_8_vec lane_v16_2 = lanes_1_2_4_8_vec_sin(lane_v15_2);
  lanes_1_2_4_8_vec lane_v17_2 = lanes_1_2_4_8_vec_sin(lane_v12_2);
  lanes_1_2_4_8_vec lane_v20_2 = (lane_v12_2 - lane_v19_2);
  lanes_1_2_4_8_vec lane_v21_2 = lanes_1_2_4_8_vec_sin(lane_v20_2);
  lanes_1_2_4_8_vec lane_v23_2 = (lane_v22_2 * lanes_1_2_4_8_vec_cos(lane_v19_2));
  lanes_1_2_4_8_vec lane_v24_2 = ((lane_v11_2 * lane_v21_2) / lane_v23_2);
  lanes_1_2_4_8_vec lane_v25_2 = ((lane_v11_2 * lane_v17_2) - (lane_v18_2 * lane_v24_2));
  lanes_1_2_4_8_vec lane_v26_2 = lanes_1_2_4_8_vec_cos(lane_v15_2);
  lanes_1_2_4_8_vec lane_v29_2 = lanes_1_2_4_8_vec_cos(lane_v28_2);
  lanes_1_2_4_8_vec lane_v30_2 = (lane_v27_2 * lane_v29_2);
  lanes_1_2_4_8_vec lane_v32_2 = lanes_1_2_4_8_vec_sin(lane_v31_2);
  lanes_1_2_4_8_vec lane_v33_2 = lanes_1_2_4_8_vec_sin(lane_v28_2);
  lanes_1_2_4_8_vec lane_v35_2 = (lane_v28_2 - lane_v34_2);
  lanes_1_2_4_8_vec lane_v36_2 = lanes_1_2_4_8_vec_sin(lane_v35_2);
  lanes_1_2_4_8_vec lane_v37_2 = (lane_v22_2 * lanes_1_2_4_8_vec_cos(lane_v34_2));
  lanes_1_2_4_8_vec lane_v38_2 = ((lane_v27_2 * lane_v36_2) / lane_v37_2);
  lanes_1_2_4_8_vec lane_v39_2 = ((lane_v27_2 * lane_v33_2) - (lane_v18_2 * lane_v38_2));
  lanes_1_2_4_8_vec lane_v40_2 = lanes_1_2_4_8_vec_cos(lane_v31_2);
  lanes_1_2_4_8_vec lane_v41_2 = (((lane_v14_2 * lane_v16_2) + (lane_v25_2 * lane_v26_2)) - ((lane_v30_2 * lane_v32_2) + (lane_v39_2 * lane_v40_2)));
  lanes_1_2_4_8_vec lane_v42_2 = (((lane_v14_2 * lane_v26_2) - (lane_v25_2 * lane_v16_2)) - ((lane_v30_2 * lane_v40_2) - (lane_v39_2 * lane_v32_2)));
  lanes_1_2_4_8_vec lane_v3_2 = lanes_1_2_4_8_vec_sqrt(((lane_v1_2 * lane_v1_2) + (lane_v2_2 * lane_v2_2)));
  lanes_1_2_4_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec lane_v4_2 = (lane_v3_2 - b);
  lanes_1_2_4_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_2[k] = 0.0025000000000000005;
  lanes_1_2_4_8_vec lane_v5_2 = lanes_1_2_4_8_vec_sqrt(((lane_v4_2 * lane_v4_2) + b_2));
  lanes_1_2_4_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_3[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec lane_v8_2 = (lane_v3_2 + b_3);
  lanes_1_2_4_8_vec lane_v9_2 = lanes_1_2_4_8_vec_sqrt((lane_v5_2 * lane_v8_2));
  lanes_1_2_4_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_4[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec lane_v10_2 = (lane_v9_2 / b_4);
  lanes_1_2_4_8_vec lane_v43_2 = (((lane_v1_2 * lane_v41_2) - (lane_v2_2 * lane_v42_2)) / lane_v3_2);
  lanes_1_2_4_8_vec lane_v44_2 = (lane_v10_2 * lane_v43_2);
  lanes_1_2_4_8_vec lane_v6_2 = (lane_v4_2 / lane_v5_2);
  lanes_1_2_4_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_5[k] = 1.0099400000000001;
  lanes_1_2_4_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_6[k] = 0.83550000000000002;
  lanes_1_2_4_8_vec lane_v7_2 = (b_5 * lanes_1_2_4_8_vec_pow(lane_v5_2, b_6));
  lanes_1_2_4_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_7[k] = 4.0;
  lanes_1_2_4_8_vec lane_v45_2 = lanes_1_2_4_8_vec_sqrt((lanes_1_2_4_8_vec_pow(lane_v7_2, b_7) + lanes_1_2_4_8_vec_pow(lane_v44_2, b_7)));
  lanes_1_2_4_8_vec lane_v46_2 = lanes_1_2_4_8_vec_sqrt(lane_v45_2);
  lanes_1_2_4_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_8[k] = 0.5;
  lanes_1_2_4_8_vec lane_v47 = (((lane_v0_2 * lane_v6_2) * (b_8 / lane_v46_2)) * (b_8 / lane_v45_2));
  lanes_1_2_4_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_9[k] = 4.0;
  lanes_1_2_4_8_vec lane_v48 = (lane_v47 * (b_9 * ((lane_v44_2 * lane_v44_2) * lane_v44_2)));
  lanes_1_2_4_8_vec lane_v49 = ((lane_v48 * lane_v10_2) / lane_v3_2);
  lanes_1_2_4_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_10[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_11[k] = 0.5;
  lanes_1_2_4_8_vec lane_v50 = (((lane_v48 * lane_v43_2) / b_10) * (b_11 / lane_v9_2));
  lanes_1_2_4_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_12[k] = 4.0;
  lanes_1_2_4_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_13[k] = 1.0099400000000001;
  lanes_1_2_4_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_14[k] = 0.83550000000000002;
  lanes_1_2_4_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_15[k] = -0.16449999999999998;
  lanes_1_2_4_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_16[k] = 0.5;
  lanes_1_2_4_8_vec lane_v51 = (((((lane_v50 * lane_v8_2) + (((lane_v47 * (b_12 * ((lane_v7_2 * lane_v7_2) * lane_v7_2))) * b_13) * (b_14 * lanes_1_2_4_8_vec_pow(lane_v5_2, b_15)))) - (((lane_v0_2 * lane_v46_2) * lane_v6_2) / lane_v5_2)) * (b_16 / lane_v5_2)) * lane_v4_2);
  lanes_1_2_4_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_17[k] = 0.5;
  lanes_1_2_4_8_vec lane_v52 = (((((lane_v50 * lane_v5_2) - (((lane_v48 * lane_v10_2) * lane_v43_2) / lane_v3_2)) + ((((lane_v0_2 * lane_v46_2) / lane_v5_2) + lane_v51) + lane_v51)) - ((lane_v0_2 * (((lane_v1_2 * lane_v42_2) + (lane_v2_2 * lane_v41_2)) / lane_v3_2)) / lane_v3_2)) * (b_17 / lane_v3_2));
  lanes_1_2_4_8_vec lane_v53 = (lane_v0_2 / lane_v3_2);
  lanes_1_2_4_8_vec lane_v54 = ((((lane_v49 * lane_v41_2) + (lane_v52 * lane_v1_2)) + (lane_v52 * lane_v1_2)) + (lane_v53 * lane_v42_2));
  lanes_1_2_4_8_vec r = (-lane_v54);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 0)) + 0] = r[k];
  lanes_1_2_4_8_vec lane_v55 = ((((lane_v52 * lane_v2_2) - (lane_v49 * lane_v42_2)) + (lane_v52 * lane_v2_2)) + (lane_v53 * lane_v41_2));
  lanes_1_2_4_8_vec r_2 = (-lane_v55);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 1)) + 0] = r_2[k];
  lanes_1_2_4_8_vec lane_v56 = ((lane_v53 * lane_v1_2) - (lane_v49 * lane_v2_2));
  lanes_1_2_4_8_vec lane_v57 = ((lane_v49 * lane_v1_2) + (lane_v53 * lane_v2_2));
  lanes_1_2_4_8_vec r_3 = ((((lane_v56 * lane_v39_2) - (lane_v57 * lane_v30_2)) * lane_v40_2) - (((-(lane_v57 * lane_v39_2)) - (lane_v56 * lane_v30_2)) * lane_v32_2));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 2)) + 0] = r_3[k];
  lanes_1_2_4_8_vec lane_v58 = ((lane_v56 * lane_v32_2) - (lane_v57 * lane_v40_2));
  lanes_1_2_4_8_vec lane_v59 = ((lane_v58 * lane_v18_2) / lane_v37_2);
  lanes_1_2_4_8_vec lane_v60 = ((-(lane_v57 * lane_v32_2)) - (lane_v56 * lane_v40_2));
  lanes_1_2_4_8_vec r_4 = (((lane_v58 * lane_v33_2) - (lane_v59 * lane_v36_2)) + (lane_v60 * lane_v29_2));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 3)) + 0] = r_4[k];
  lanes_1_2_4_8_vec lane_v61 = ((lane_v59 * lane_v27_2) * lanes_1_2_4_8_vec_cos(lane_v35_2));
  lanes_1_2_4_8_vec r_5 = ((((lane_v58 * lane_v27_2) * lane_v29_2) - lane_v61) - ((lane_v60 * lane_v27_2) * lane_v33_2));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 4)) + 0] = r_5[k];
  lanes_1_2_4_8_vec r_6 = (lane_v61 - (((((lane_v58 * lane_v18_2) * lane_v38_2) / lane_v37_2) * lane_v22_2) * lanes_1_2_4_8_vec_sin(lane_v34_2)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 5)) + 0] = r_6[k];
  lanes_1_2_4_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_18[k] = 0.0;
  lanes_1_2_4_8_vec r_7 = b_18;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 6)) + 0] = r_7[k];
  lanes_1_2_4_8_vec r_8 = lane_v54;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 7)) + 0] = r_8[k];
  lanes_1_2_4_8_vec r_9 = lane_v55;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 8)) + 0] = r_9[k];
  lanes_1_2_4_8_vec r_10 = ((((lane_v57 * lane_v14_2) - (lane_v56 * lane_v25_2)) * lane_v26_2) - (((lane_v57 * lane_v25_2) + (lane_v56 * lane_v14_2)) * lane_v16_2));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 9)) + 0] = r_10[k];
  lanes_1_2_4_8_vec lane_v62 = ((lane_v57 * lane_v26_2) - (lane_v56 * lane_v16_2));
  lanes_1_2_4_8_vec lane_v63 = ((lane_v62 * lane_v18_2) / lane_v23_2);
  lanes_1_2_4_8_vec lane_v64 = ((lane_v57 * lane_v16_2) + (lane_v56 * lane_v26_2));
  lanes_1_2_4_8_vec r_11 = (((lane_v62 * lane_v17_2) - (lane_v63 * lane_v21_2)) + (lane_v64 * lane_v13_2));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 10)) + 0] = r_11[k];
  lanes_1_2_4_8_vec lane_v65 = ((lane_v63 * lane_v11_2) * lanes_1_2_4_8_vec_cos(lane_v20_2));
  lanes_1_2_4_8_vec r_12 = ((((lane_v62 * lane_v11_2) * lane_v13_2) - lane_v65) - ((lane_v64 * lane_v11_2) * lane_v17_2));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 11)) + 0] = r_12[k];
  lanes_1_2_4_8_vec r_13 = (lane_v65 - (((((lane_v62 * lane_v18_2) * lane_v24_2) / lane_v23_2) * lane_v22_2) * lanes_1_2_4_8_vec_sin(lane_v19_2)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 12)) + 0] = r_13[k];
  lanes_1_2_4_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_19[k] = 0.0;
  lanes_1_2_4_8_vec r_14 = b_19;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 14) + 13)) + 0] = r_14[k];
}
static inline __attribute__((always_inline)) void lanes_79(long long i, long long n, double* s5) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s5[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_80(long long i, long long n, double* s5, const double* s6) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s6[((7 + ((((i + k) < 195 ? (i + k) : 195) / 7) * 7)) + ((i + k) < 195 ? (i + k) : 195))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s5[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_81(long long i, long long n, double* s7) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s7[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_82(long long i, long long n, double* s5) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s5[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_83(long long i, long long n, double* s5, const double* s6) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s6[(((((i + k) < 195 ? (i + k) : 195) / 7) * 7) + ((i + k) < 195 ? (i + k) : 195))];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s5[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_84(long long i, long long n, double* s6) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s6[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_85(long long i, long long n, const double* s1, double* s5, const double* s6, const double* s7) {
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&s1[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = s1[((i + k) < 55 ? (i + k) : 55)];
  lanes_8_8_8_8_vec l_2;
  if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s7[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s7[((i + k) < 55 ? (i + k) : 55)];
  lanes_8_8_8_8_vec l_3;
  if (n == SCALY_WIDTH_8_8_8_8) l_3 = *(const lanes_8_8_8_8_vec_mem*)(&s6[i]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_3[k] = s6[((i + k) < 55 ? (i + k) : 55)];
  lanes_8_8_8_8_vec_st(&s5[(i) + 0], (l + (l_2 + l_3)), n);
}
static inline __attribute__((always_inline)) void lanes_86(long long i, long long n, const double* bar_x, const double* pw, const double* s0, const double* s1, double* s10, double* s11, double* s12, double* s13, double* s14, double* s15, double* s16, double* s17, double* s18, double* s19, double* s20, const double* s5, const double* s6, const double* s7, double* s8, double* s9) {
  int64_t v4[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v4[k] = (7 * ((i + k) < 7 ? (i + k) : 7));
  for (long long lane_z_t0 = 0; lane_z_t0 < 3; lane_z_t0 += 1) {
    lanes_8_8_8_8_vec b;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_z_t0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b;
  }
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s5[(v4[k] + 5)];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  *(lanes_8_8_8_8_vec_mem*)(&s9[(((2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l;
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((1 * SCALY_WIDTH_8_8_8_8) + 0)]);
  double l_3s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_3s[k] = s5[(v4[k] + 4)];
  lanes_8_8_8_8_vec l_3 = *(const lanes_8_8_8_8_vec_mem*)l_3s;
  *(lanes_8_8_8_8_vec_mem*)(&s9[(((1 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_2 + l_3);
  lanes_8_8_8_8_vec l_4 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((0 * SCALY_WIDTH_8_8_8_8) + 0)]);
  double l_5s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_5s[k] = s5[(v4[k] + 3)];
  lanes_8_8_8_8_vec l_5 = *(const lanes_8_8_8_8_vec_mem*)l_5s;
  *(lanes_8_8_8_8_vec_mem*)(&s9[(((0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_4 + l_5);
  for (long long lane_i_t1 = 0; lane_i_t1 < 128; lane_i_t1 += 1) {
    lanes_8_8_8_8_vec b_2;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_2[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_i_t1 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_2;
  }
  for (long long lane_k_t1 = 0; lane_k_t1 < 3; lane_k_t1 += 1) {
    for (long long lane_i_t1 = 0; lane_i_t1 < 128; lane_i_t1 += 1) {
      lanes_8_8_8_8_vec l_6 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_i_t1 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lanes_8_8_8_8_vec l_7 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_k_t1 * SCALY_WIDTH_8_8_8_8) + 0)]);
      double l_8s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_8s[k] = pw[(0 + (34692 + ((lane_k_t1 * 128) + lane_i_t1)))];
      lanes_8_8_8_8_vec l_8 = *(const lanes_8_8_8_8_vec_mem*)l_8s;
      *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_i_t1 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_6 + (l_7 * l_8));
    }
  }
  for (long long lane_i_t2 = 0; lane_i_t2 < 128; lane_i_t2 += 1) {
    lanes_8_8_8_8_vec l_9 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_i_t2 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec b_3;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_3[k] = 0.5;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_i_t2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_9 * b_3);
  }
  double l_10s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_10s[k] = bar_x[(v4[k] + 3)];
  lanes_8_8_8_8_vec l_10 = *(const lanes_8_8_8_8_vec_mem*)l_10s;
  *(lanes_8_8_8_8_vec_mem*)(&s10[(((0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_10;
  double l_11s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_11s[k] = bar_x[(v4[k] + 4)];
  lanes_8_8_8_8_vec l_11 = *(const lanes_8_8_8_8_vec_mem*)l_11s;
  double l_12s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_12s[k] = bar_x[(v4[k] + 6)];
  lanes_8_8_8_8_vec l_12 = *(const lanes_8_8_8_8_vec_mem*)l_12s;
  *(lanes_8_8_8_8_vec_mem*)(&s10[(((1 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_11 - l_12);
  double l_13s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_13s[k] = bar_x[(v4[k] + 5)];
  lanes_8_8_8_8_vec l_13 = *(const lanes_8_8_8_8_vec_mem*)l_13s;
  *(lanes_8_8_8_8_vec_mem*)(&s10[(((2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_13;
  double l_14s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_14s[k] = bar_x[(v4[k] + 6)];
  lanes_8_8_8_8_vec l_14 = *(const lanes_8_8_8_8_vec_mem*)l_14s;
  *(lanes_8_8_8_8_vec_mem*)(&s10[(((3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_14;
  double l_15s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_15s[k] = s0[((2 * ((i + k) < 7 ? (i + k) : 7)) + 1)];
  lanes_8_8_8_8_vec l_15 = *(const lanes_8_8_8_8_vec_mem*)l_15s;
  *(lanes_8_8_8_8_vec_mem*)(&s11[(((0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_15;
  double l_16s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_16s[k] = s0[((2 * ((i + k) < 7 ? (i + k) : 7)) + 0)];
  lanes_8_8_8_8_vec l_16 = *(const lanes_8_8_8_8_vec_mem*)l_16s;
  *(lanes_8_8_8_8_vec_mem*)(&s11[(((1 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_16;
  for (long long lane_j_t5_0 = 0; lane_j_t5_0 < 4; lane_j_t5_0 += 1) {
    lanes_8_8_8_8_vec l_17 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_j_t5_0 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_18s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_18s[k] = pw[(0 + lane_j_t5_0)];
    lanes_8_8_8_8_vec l_18 = *(const lanes_8_8_8_8_vec_mem*)l_18s;
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((lane_j_t5_0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_17 / l_18);
  }
  for (long long lane_j_t5_1 = 0; lane_j_t5_1 < 2; lane_j_t5_1 += 1) {
    lanes_8_8_8_8_vec l_19 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_j_t5_1 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s12[((((4 + lane_j_t5_1) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_19;
  }
  for (long long lane_i_t6_block = 0; lane_i_t6_block < 64; lane_i_t6_block += 1) {
    lanes_8_8_8_8_vec b_4;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_4[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t6 = b_4;
    lanes_8_8_8_8_vec b_5;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_5[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t6_2 = b_5;
    lanes_8_8_8_8_vec b_6;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_6[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t6_3 = b_6;
    lanes_8_8_8_8_vec b_7;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_7[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t6_4 = b_7;
    for (long long lane_k_t6 = 0; lane_k_t6 < 6; lane_k_t6 += 1) {
      double l_20s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_20s[k] = pw[(0 + (4 + (((lane_i_t6_block * 4) * 6) + lane_k_t6)))];
      lanes_8_8_8_8_vec l_20 = *(const lanes_8_8_8_8_vec_mem*)l_20s;
      lanes_8_8_8_8_vec l_21 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t6 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t6 = (lane_acc_t6 + (l_20 * l_21));
      double l_22s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_22s[k] = pw[(0 + (4 + ((((lane_i_t6_block * 4) + 1) * 6) + lane_k_t6)))];
      lanes_8_8_8_8_vec l_22 = *(const lanes_8_8_8_8_vec_mem*)l_22s;
      lanes_8_8_8_8_vec l_23 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t6 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t6_2 = (lane_acc_t6_2 + (l_22 * l_23));
      double l_24s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_24s[k] = pw[(0 + (4 + ((((lane_i_t6_block * 4) + 2) * 6) + lane_k_t6)))];
      lanes_8_8_8_8_vec l_24 = *(const lanes_8_8_8_8_vec_mem*)l_24s;
      lanes_8_8_8_8_vec l_25 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t6 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t6_3 = (lane_acc_t6_3 + (l_24 * l_25));
      double l_26s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_26s[k] = pw[(0 + (4 + ((((lane_i_t6_block * 4) + 3) * 6) + lane_k_t6)))];
      lanes_8_8_8_8_vec l_26 = *(const lanes_8_8_8_8_vec_mem*)l_26s;
      lanes_8_8_8_8_vec l_27 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t6 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t6_4 = (lane_acc_t6_4 + (l_26 * l_27));
    }
    *(lanes_8_8_8_8_vec_mem*)(&s10[((((lane_i_t6_block * 4) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t6;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((((lane_i_t6_block * 4) + 1) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t6_2;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((((lane_i_t6_block * 4) + 2) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t6_3;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((((lane_i_t6_block * 4) + 3) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t6_4;
  }
  for (long long lane_i_t7 = 0; lane_i_t7 < 256; lane_i_t7 += 1) {
    lanes_8_8_8_8_vec l_28 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_i_t7 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_29s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_29s[k] = pw[(0 + (1540 + lane_i_t7))];
    lanes_8_8_8_8_vec l_29 = *(const lanes_8_8_8_8_vec_mem*)l_29s;
    *(lanes_8_8_8_8_vec_mem*)(&s11[(((lane_i_t7 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_28 + l_29);
  }
  for (long long lane_i_t8 = 0; lane_i_t8 < 256; lane_i_t8 += 1) {
    lanes_8_8_8_8_vec l_30 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_i_t8 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec lane_v0_3 = l_30;
    lanes_8_8_8_8_vec b_8;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_8[k] = 0.0001;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_i_t8 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lanes_8_8_8_8_vec_sqrt(((lane_v0_3 * lane_v0_3) + b_8));
  }
  for (long long lane_i_t9 = 0; lane_i_t9 < 256; lane_i_t9 += 1) {
    lanes_8_8_8_8_vec b_9;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_9[k] = 0.5;
    lanes_8_8_8_8_vec l_31 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_i_t9 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_32 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_i_t9 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((lane_i_t9 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_9 * (l_31 + l_32));
  }
  for (long long lane_i_t10_block = 0; lane_i_t10_block < 32; lane_i_t10_block += 1) {
    lanes_8_8_8_8_vec b_10;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_10[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t10 = b_10;
    lanes_8_8_8_8_vec b_11;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_11[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t10_2 = b_11;
    lanes_8_8_8_8_vec b_12;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_12[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t10_3 = b_12;
    lanes_8_8_8_8_vec b_13;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_13[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t10_4 = b_13;
    for (long long lane_k_t10 = 0; lane_k_t10 < 256; lane_k_t10 += 1) {
      double l_33s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_33s[k] = pw[(0 + (1796 + (((lane_i_t10_block * 4) * 256) + lane_k_t10)))];
      lanes_8_8_8_8_vec l_33 = *(const lanes_8_8_8_8_vec_mem*)l_33s;
      lanes_8_8_8_8_vec l_34 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t10 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t10 = (lane_acc_t10 + (l_33 * l_34));
      double l_35s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_35s[k] = pw[(0 + (1796 + ((((lane_i_t10_block * 4) + 1) * 256) + lane_k_t10)))];
      lanes_8_8_8_8_vec l_35 = *(const lanes_8_8_8_8_vec_mem*)l_35s;
      lanes_8_8_8_8_vec l_36 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t10 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t10_2 = (lane_acc_t10_2 + (l_35 * l_36));
      double l_37s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_37s[k] = pw[(0 + (1796 + ((((lane_i_t10_block * 4) + 2) * 256) + lane_k_t10)))];
      lanes_8_8_8_8_vec l_37 = *(const lanes_8_8_8_8_vec_mem*)l_37s;
      lanes_8_8_8_8_vec l_38 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t10 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t10_3 = (lane_acc_t10_3 + (l_37 * l_38));
      double l_39s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_39s[k] = pw[(0 + (1796 + ((((lane_i_t10_block * 4) + 3) * 256) + lane_k_t10)))];
      lanes_8_8_8_8_vec l_39 = *(const lanes_8_8_8_8_vec_mem*)l_39s;
      lanes_8_8_8_8_vec l_40 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t10 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t10_4 = (lane_acc_t10_4 + (l_39 * l_40));
    }
    *(lanes_8_8_8_8_vec_mem*)(&s13[((((lane_i_t10_block * 4) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t10;
    *(lanes_8_8_8_8_vec_mem*)(&s13[(((((lane_i_t10_block * 4) + 1) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t10_2;
    *(lanes_8_8_8_8_vec_mem*)(&s13[(((((lane_i_t10_block * 4) + 2) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t10_3;
    *(lanes_8_8_8_8_vec_mem*)(&s13[(((((lane_i_t10_block * 4) + 3) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t10_4;
  }
  for (long long lane_i_t11 = 0; lane_i_t11 < 128; lane_i_t11 += 1) {
    lanes_8_8_8_8_vec l_41 = *(const lanes_8_8_8_8_vec_mem*)(&s13[((lane_i_t11 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_42s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_42s[k] = pw[(0 + (34564 + lane_i_t11))];
    lanes_8_8_8_8_vec l_42 = *(const lanes_8_8_8_8_vec_mem*)l_42s;
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((lane_i_t11 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_41 + l_42);
  }
  for (long long lane_i_t12 = 0; lane_i_t12 < 128; lane_i_t12 += 1) {
    lanes_8_8_8_8_vec l_43 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_i_t12 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec lane_v1_3 = l_43;
    lanes_8_8_8_8_vec b_14;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_14[k] = 0.0001;
    *(lanes_8_8_8_8_vec_mem*)(&s13[(((lane_i_t12 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lanes_8_8_8_8_vec_sqrt(((lane_v1_3 * lane_v1_3) + b_14));
  }
  for (long long lane_i_t13 = 0; lane_i_t13 < 128; lane_i_t13 += 1) {
    lanes_8_8_8_8_vec b_15;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_15[k] = 0.5;
    lanes_8_8_8_8_vec l_44 = *(const lanes_8_8_8_8_vec_mem*)(&s13[((lane_i_t13 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s14[(((lane_i_t13 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_15 / l_44);
  }
  for (long long lane_i_t14 = 0; lane_i_t14 < 128; lane_i_t14 += 1) {
    lanes_8_8_8_8_vec l_45 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_i_t14 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_46 = *(const lanes_8_8_8_8_vec_mem*)(&s14[((lane_i_t14 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s15[(((lane_i_t14 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_45 * l_46);
  }
  for (long long lane_i_t17 = 0; lane_i_t17 < 256; lane_i_t17 += 1) {
    lanes_8_8_8_8_vec b_16;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_16[k] = 0.5;
    lanes_8_8_8_8_vec l_47 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_i_t17 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s16[(((lane_i_t17 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_16 / l_47);
  }
  for (long long lane_i_t18 = 0; lane_i_t18 < 256; lane_i_t18 += 1) {
    lanes_8_8_8_8_vec b_17;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_17[k] = 2.0;
    lanes_8_8_8_8_vec l_48 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_i_t18 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s17[(((lane_i_t18 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_17 * l_48);
  }
  for (long long lane_i_t19 = 0; lane_i_t19 < 512; lane_i_t19 += 1) {
    int64_t lane_v2_3 = (lane_i_t19 % 256);
    lanes_8_8_8_8_vec l_49 = *(const lanes_8_8_8_8_vec_mem*)(&s16[((lane_v2_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_50 = *(const lanes_8_8_8_8_vec_mem*)(&s17[((lane_v2_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_51s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_51s[k] = s1[lane_i_t19];
    lanes_8_8_8_8_vec l_51 = *(const lanes_8_8_8_8_vec_mem*)l_51s;
    *(lanes_8_8_8_8_vec_mem*)(&s18[(((lane_i_t19 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_49 * (l_50 * l_51));
  }
  for (long long lane_i_t20 = 0; lane_i_t20 < 512; lane_i_t20 += 1) {
    lanes_8_8_8_8_vec b_18;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_18[k] = 0.5;
    double l_52s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_52s[k] = s1[lane_i_t20];
    lanes_8_8_8_8_vec l_52 = *(const lanes_8_8_8_8_vec_mem*)l_52s;
    lanes_8_8_8_8_vec l_53 = *(const lanes_8_8_8_8_vec_mem*)(&s18[((lane_i_t20 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s17[(((lane_i_t20 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_18 * (l_52 + l_53));
  }
  for (long long lane_i_t21_0 = 0; lane_i_t21_0 < 2; lane_i_t21_0 += 1) {
    for (long long lane_i_t21_block = 0; lane_i_t21_block < 32; lane_i_t21_block += 1) {
      lanes_8_8_8_8_vec b_19;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_19[k] = 0.0;
      lanes_8_8_8_8_vec lane_acc_t21 = b_19;
      lanes_8_8_8_8_vec b_20;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_20[k] = 0.0;
      lanes_8_8_8_8_vec lane_acc_t21_2 = b_20;
      lanes_8_8_8_8_vec b_21;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_21[k] = 0.0;
      lanes_8_8_8_8_vec lane_acc_t21_3 = b_21;
      lanes_8_8_8_8_vec b_22;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_22[k] = 0.0;
      lanes_8_8_8_8_vec lane_acc_t21_4 = b_22;
      for (long long lane_k_t21 = 0; lane_k_t21 < 256; lane_k_t21 += 1) {
        double l_54s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_54s[k] = pw[(0 + (1796 + (((lane_i_t21_block * 4) * 256) + lane_k_t21)))];
        lanes_8_8_8_8_vec l_54 = *(const lanes_8_8_8_8_vec_mem*)l_54s;
        lanes_8_8_8_8_vec l_55 = *(const lanes_8_8_8_8_vec_mem*)(&s17[((((lane_i_t21_0 * 256) + lane_k_t21) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lane_acc_t21 = (lane_acc_t21 + (l_54 * l_55));
        double l_56s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_56s[k] = pw[(0 + (1796 + ((((lane_i_t21_block * 4) + 1) * 256) + lane_k_t21)))];
        lanes_8_8_8_8_vec l_56 = *(const lanes_8_8_8_8_vec_mem*)l_56s;
        lanes_8_8_8_8_vec l_57 = *(const lanes_8_8_8_8_vec_mem*)(&s17[((((lane_i_t21_0 * 256) + lane_k_t21) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lane_acc_t21_2 = (lane_acc_t21_2 + (l_56 * l_57));
        double l_58s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_58s[k] = pw[(0 + (1796 + ((((lane_i_t21_block * 4) + 2) * 256) + lane_k_t21)))];
        lanes_8_8_8_8_vec l_58 = *(const lanes_8_8_8_8_vec_mem*)l_58s;
        lanes_8_8_8_8_vec l_59 = *(const lanes_8_8_8_8_vec_mem*)(&s17[((((lane_i_t21_0 * 256) + lane_k_t21) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lane_acc_t21_3 = (lane_acc_t21_3 + (l_58 * l_59));
        double l_60s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_60s[k] = pw[(0 + (1796 + ((((lane_i_t21_block * 4) + 3) * 256) + lane_k_t21)))];
        lanes_8_8_8_8_vec l_60 = *(const lanes_8_8_8_8_vec_mem*)l_60s;
        lanes_8_8_8_8_vec l_61 = *(const lanes_8_8_8_8_vec_mem*)(&s17[((((lane_i_t21_0 * 256) + lane_k_t21) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lane_acc_t21_4 = (lane_acc_t21_4 + (l_60 * l_61));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s19[(((((lane_i_t21_0 * 128) + (lane_i_t21_block * 4)) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t21;
      *(lanes_8_8_8_8_vec_mem*)(&s19[(((((lane_i_t21_0 * 128) + ((lane_i_t21_block * 4) + 1)) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t21_2;
      *(lanes_8_8_8_8_vec_mem*)(&s19[(((((lane_i_t21_0 * 128) + ((lane_i_t21_block * 4) + 2)) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t21_3;
      *(lanes_8_8_8_8_vec_mem*)(&s19[(((((lane_i_t21_0 * 128) + ((lane_i_t21_block * 4) + 3)) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t21_4;
    }
  }
  for (long long lane_i_t22 = 0; lane_i_t22 < 128; lane_i_t22 += 1) {
    lanes_8_8_8_8_vec b_23;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_23[k] = 2.0;
    lanes_8_8_8_8_vec l_62 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_i_t22 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s17[(((lane_i_t22 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_23 * l_62);
  }
  for (long long lane_i_t23 = 0; lane_i_t23 < 256; lane_i_t23 += 1) {
    int64_t lane_v3_3 = (lane_i_t23 % 128);
    lanes_8_8_8_8_vec l_63 = *(const lanes_8_8_8_8_vec_mem*)(&s19[((lane_i_t23 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec lane_v4_3 = l_63;
    lanes_8_8_8_8_vec l_64 = *(const lanes_8_8_8_8_vec_mem*)(&s14[((lane_v3_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec lane_v5_3 = l_64;
    lanes_8_8_8_8_vec b_24;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_24[k] = 2.0;
    lanes_8_8_8_8_vec l_65 = *(const lanes_8_8_8_8_vec_mem*)(&s15[((lane_v3_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_66 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_v3_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_67 = *(const lanes_8_8_8_8_vec_mem*)(&s17[((lane_v3_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_68 = *(const lanes_8_8_8_8_vec_mem*)(&s13[((lane_v3_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_69 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_v3_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s20[(((lane_i_t23 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_24 * ((l_65 * lane_v4_3) - ((l_66 * ((lane_v5_3 * (lane_v5_3 * (l_67 * lane_v4_3))) / l_68)) * l_69)));
  }
  for (long long lane_i_t24 = 0; lane_i_t24 < 512; lane_i_t24 += 1) {
    lanes_8_8_8_8_vec b_25;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_25[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s13[(((lane_i_t24 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_25;
  }
  for (long long lane_i_t24_0 = 0; lane_i_t24_0 < 2; lane_i_t24_0 += 1) {
    for (long long lane_k_t24 = 0; lane_k_t24 < 128; lane_k_t24 += 1) {
      for (long long lane_i_t24 = 0; lane_i_t24 < 256; lane_i_t24 += 1) {
        int64_t lane_v6_3 = ((lane_i_t24_0 * 256) + lane_i_t24);
        lanes_8_8_8_8_vec l_70 = *(const lanes_8_8_8_8_vec_mem*)(&s13[((lane_v6_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
        lanes_8_8_8_8_vec l_71 = *(const lanes_8_8_8_8_vec_mem*)(&s20[((((lane_i_t24_0 * 128) + lane_k_t24) * SCALY_WIDTH_8_8_8_8) + 0)]);
        double l_72s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_72s[k] = pw[(0 + (1796 + ((lane_k_t24 * 256) + lane_i_t24)))];
        lanes_8_8_8_8_vec l_72 = *(const lanes_8_8_8_8_vec_mem*)l_72s;
        *(lanes_8_8_8_8_vec_mem*)(&s13[(((lane_v6_3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_70 + (l_71 * l_72));
      }
    }
  }
  for (long long lane_i_t25 = 0; lane_i_t25 < 128; lane_i_t25 += 1) {
    lanes_8_8_8_8_vec l_73 = *(const lanes_8_8_8_8_vec_mem*)(&s15[((lane_i_t25 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_74 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_i_t25 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec lane_v7_3 = (l_73 * l_74);
    lanes_8_8_8_8_vec l_75 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_i_t25 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s17[(((lane_i_t25 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((l_75 + lane_v7_3) + lane_v7_3);
  }
  for (long long lane_i_t26 = 0; lane_i_t26 < 256; lane_i_t26 += 1) {
    lanes_8_8_8_8_vec b_26;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_26[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_i_t26 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_26;
  }
  for (long long lane_k_t26 = 0; lane_k_t26 < 128; lane_k_t26 += 1) {
    for (long long lane_i_t26 = 0; lane_i_t26 < 256; lane_i_t26 += 1) {
      lanes_8_8_8_8_vec l_76 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_i_t26 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lanes_8_8_8_8_vec l_77 = *(const lanes_8_8_8_8_vec_mem*)(&s17[((lane_k_t26 * SCALY_WIDTH_8_8_8_8) + 0)]);
      double l_78s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_78s[k] = pw[(0 + (1796 + ((lane_k_t26 * 256) + lane_i_t26)))];
      lanes_8_8_8_8_vec l_78 = *(const lanes_8_8_8_8_vec_mem*)l_78s;
      *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_i_t26 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_76 + (l_77 * l_78));
    }
  }
  for (long long lane_i_t27 = 0; lane_i_t27 < 256; lane_i_t27 += 1) {
    lanes_8_8_8_8_vec l_79 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_i_t27 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec b_27;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_27[k] = 0.5;
    *(lanes_8_8_8_8_vec_mem*)(&s15[(((lane_i_t27 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_79 * b_27);
  }
  for (long long lane_i_t28 = 0; lane_i_t28 < 256; lane_i_t28 += 1) {
    lanes_8_8_8_8_vec l_80 = *(const lanes_8_8_8_8_vec_mem*)(&s15[((lane_i_t28 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_81 = *(const lanes_8_8_8_8_vec_mem*)(&s16[((lane_i_t28 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_i_t28 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_80 * l_81);
  }
  for (long long lane_i_t29 = 0; lane_i_t29 < 512; lane_i_t29 += 1) {
    lanes_8_8_8_8_vec l_82 = *(const lanes_8_8_8_8_vec_mem*)(&s13[((lane_i_t29 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec b_28;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_28[k] = 0.5;
    lanes_8_8_8_8_vec lane_v8_3 = (l_82 * b_28);
    int64_t lane_v9_3 = (lane_i_t29 % 256);
    lanes_8_8_8_8_vec l_83 = *(const lanes_8_8_8_8_vec_mem*)(&s16[((lane_v9_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec lane_v10_3 = l_83;
    lanes_8_8_8_8_vec l_84 = *(const lanes_8_8_8_8_vec_mem*)(&s15[((lane_v9_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_85 = *(const lanes_8_8_8_8_vec_mem*)(&s18[((lane_i_t29 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_86 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_v9_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_87 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_v9_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_88 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_v9_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_89s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_89s[k] = s1[lane_i_t29];
    lanes_8_8_8_8_vec l_89 = *(const lanes_8_8_8_8_vec_mem*)l_89s;
    lanes_8_8_8_8_vec lane_v11_3 = ((((lane_v8_3 * lane_v10_3) - (l_84 * ((lane_v10_3 * l_85) / l_86))) * l_87) + (l_88 * l_89));
    *(lanes_8_8_8_8_vec_mem*)(&s17[(((lane_i_t29 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((lane_v8_3 + lane_v11_3) + lane_v11_3);
  }
  for (long long lane_i_t30 = 0; lane_i_t30 < 12; lane_i_t30 += 1) {
    lanes_8_8_8_8_vec b_29;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_29[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_i_t30 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_29;
  }
  for (long long lane_i_t30_0 = 0; lane_i_t30_0 < 2; lane_i_t30_0 += 1) {
    for (long long lane_k_t30 = 0; lane_k_t30 < 256; lane_k_t30 += 1) {
      for (long long lane_i_t30 = 0; lane_i_t30 < 6; lane_i_t30 += 1) {
        int64_t lane_v12_3 = ((lane_i_t30_0 * 6) + lane_i_t30);
        lanes_8_8_8_8_vec l_90 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_v12_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
        lanes_8_8_8_8_vec l_91 = *(const lanes_8_8_8_8_vec_mem*)(&s17[((((lane_i_t30_0 * 256) + lane_k_t30) * SCALY_WIDTH_8_8_8_8) + 0)]);
        double l_92s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_92s[k] = pw[(0 + (4 + ((lane_k_t30 * 6) + lane_i_t30)))];
        lanes_8_8_8_8_vec l_92 = *(const lanes_8_8_8_8_vec_mem*)l_92s;
        *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_v12_3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_90 + (l_91 * l_92));
      }
    }
  }
  for (long long lane_z_t31 = 0; lane_z_t31 < 4; lane_z_t31 += 1) {
    lanes_8_8_8_8_vec b_30;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_30[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_z_t31 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_30;
  }
  for (long long lane_i_t31 = 0; lane_i_t31 < 2; lane_i_t31 += 1) {
    lanes_8_8_8_8_vec l_93 = *(const lanes_8_8_8_8_vec_mem*)(&s9[(((5 + (lane_i_t31 * 6)) * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s10[((((lane_i_t31 * 2) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_93;
  }
  for (long long lane_i_t31_2 = 0; lane_i_t31_2 < 2; lane_i_t31_2 += 1) {
    int64_t lane_v13_3 = (1 + (lane_i_t31_2 * 2));
    lanes_8_8_8_8_vec l_94 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_v13_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_95 = *(const lanes_8_8_8_8_vec_mem*)(&s9[(((4 + (lane_i_t31_2 * 6)) * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_v13_3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_94 + l_95);
  }
  for (long long lane_j_t32_0 = 0; lane_j_t32_0 < 4; lane_j_t32_0 += 1) {
    lanes_8_8_8_8_vec l_96 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_j_t32_0 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_j_t32_0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_96;
  }
  for (long long lane_zero_t36 = 0; lane_zero_t36 < 512; lane_zero_t36 += 1) {
    lanes_8_8_8_8_vec b_31;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_31[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_zero_t36 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_31;
  }
  for (long long lane_seed_t36_0 = 0; lane_seed_t36_0 < 3; lane_seed_t36_0 += 1) {
    for (long long lane_seed_t36 = 0; lane_seed_t36 < 128; lane_seed_t36 += 1) {
      int64_t lane_v14_3 = ((lane_seed_t36_0 * 128) + lane_seed_t36);
      int64_t lane_v15_3 = ((lane_seed_t36_0 * -128) + lane_v14_3);
      double l_97s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_97s[k] = s6[lane_v14_3];
      lanes_8_8_8_8_vec l_97 = *(const lanes_8_8_8_8_vec_mem*)l_97s;
      lanes_8_8_8_8_vec l_98 = *(const lanes_8_8_8_8_vec_mem*)(&s14[((lane_v15_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lanes_8_8_8_8_vec l_99 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_v15_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
      *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_v14_3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((l_97 * l_98) * l_99);
    }
  }
  for (long long lane_zero_t37 = 0; lane_zero_t37 < 512; lane_zero_t37 += 1) {
    lanes_8_8_8_8_vec b_32;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_32[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((lane_zero_t37 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_32;
  }
  for (long long lane_seed_t37 = 0; lane_seed_t37 < 384; lane_seed_t37 += 1) {
    lanes_8_8_8_8_vec l_100 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_seed_t37 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec lane_v16_3 = l_100;
    double l_101s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_101s[k] = s6[lane_seed_t37];
    lanes_8_8_8_8_vec l_101 = *(const lanes_8_8_8_8_vec_mem*)l_101s;
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((lane_seed_t37 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((l_101 + lane_v16_3) + lane_v16_3);
  }
  for (long long lane_i_t38 = 0; lane_i_t38 < 1024; lane_i_t38 += 1) {
    lanes_8_8_8_8_vec b_33;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_33[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_i_t38 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_33;
  }
  for (long long lane_i_t38_0 = 0; lane_i_t38_0 < 4; lane_i_t38_0 += 1) {
    for (long long lane_k_t38 = 0; lane_k_t38 < 128; lane_k_t38 += 1) {
      for (long long lane_i_t38 = 0; lane_i_t38 < 256; lane_i_t38 += 1) {
        int64_t lane_v17_3 = ((lane_i_t38_0 * 256) + lane_i_t38);
        lanes_8_8_8_8_vec l_102 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_v17_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
        lanes_8_8_8_8_vec l_103 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((((lane_i_t38_0 * 128) + lane_k_t38) * SCALY_WIDTH_8_8_8_8) + 0)]);
        double l_104s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_104s[k] = pw[(0 + (1796 + ((lane_k_t38 * 256) + lane_i_t38)))];
        lanes_8_8_8_8_vec l_104 = *(const lanes_8_8_8_8_vec_mem*)l_104s;
        *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_v17_3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_102 + (l_103 * l_104));
      }
    }
  }
  for (long long lane_zero_t39 = 0; lane_zero_t39 < 1024; lane_zero_t39 += 1) {
    lanes_8_8_8_8_vec b_34;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_34[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((lane_zero_t39 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_34;
  }
  for (long long lane_seed_t39 = 0; lane_seed_t39 < 768; lane_seed_t39 += 1) {
    lanes_8_8_8_8_vec l_105 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_seed_t39 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec b_35;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_35[k] = 0.5;
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((lane_seed_t39 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_105 * b_35);
  }
  for (long long lane_zero_t40 = 0; lane_zero_t40 < 1024; lane_zero_t40 += 1) {
    lanes_8_8_8_8_vec b_36;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_36[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_zero_t40 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_36;
  }
  for (long long lane_seed_t40_0 = 0; lane_seed_t40_0 < 3; lane_seed_t40_0 += 1) {
    for (long long lane_seed_t40 = 0; lane_seed_t40 < 256; lane_seed_t40 += 1) {
      int64_t lane_v18_3 = ((lane_seed_t40_0 * 256) + lane_seed_t40);
      int64_t lane_v19_3 = ((lane_seed_t40_0 * -256) + lane_v18_3);
      lanes_8_8_8_8_vec l_106 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_v18_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lanes_8_8_8_8_vec l_107 = *(const lanes_8_8_8_8_vec_mem*)(&s16[((lane_v19_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lanes_8_8_8_8_vec l_108 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_v19_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
      *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_v18_3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((l_106 * l_107) * l_108);
    }
  }
  for (long long lane_zero_t41 = 0; lane_zero_t41 < 1024; lane_zero_t41 += 1) {
    lanes_8_8_8_8_vec b_37;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_37[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s11[(((lane_zero_t41 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_37;
  }
  for (long long lane_seed_t41 = 0; lane_seed_t41 < 768; lane_seed_t41 += 1) {
    lanes_8_8_8_8_vec l_109 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_seed_t41 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec lane_v20_3 = l_109;
    lanes_8_8_8_8_vec l_110 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_seed_t41 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s11[(((lane_seed_t41 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = ((l_110 + lane_v20_3) + lane_v20_3);
  }
  for (long long lane_i_t42 = 0; lane_i_t42 < 24; lane_i_t42 += 1) {
    lanes_8_8_8_8_vec b_38;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_38[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_i_t42 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_38;
  }
  for (long long lane_i_t42_0 = 0; lane_i_t42_0 < 4; lane_i_t42_0 += 1) {
    for (long long lane_k_t42 = 0; lane_k_t42 < 256; lane_k_t42 += 1) {
      for (long long lane_i_t42 = 0; lane_i_t42 < 6; lane_i_t42 += 1) {
        int64_t lane_v21_3 = ((lane_i_t42_0 * 6) + lane_i_t42);
        lanes_8_8_8_8_vec l_111 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_v21_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
        lanes_8_8_8_8_vec l_112 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((((lane_i_t42_0 * 256) + lane_k_t42) * SCALY_WIDTH_8_8_8_8) + 0)]);
        double l_113s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_113s[k] = pw[(0 + (4 + ((lane_k_t42 * 6) + lane_i_t42)))];
        lanes_8_8_8_8_vec l_113 = *(const lanes_8_8_8_8_vec_mem*)l_113s;
        *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_v21_3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_111 + (l_112 * l_113));
      }
    }
  }
  for (long long lane_z_t47 = 0; lane_z_t47 < 8; lane_z_t47 += 1) {
    lanes_8_8_8_8_vec b_39;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_39[k] = 0.0;
    *(lanes_8_8_8_8_vec_mem*)(&s11[(((lane_z_t47 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = b_39;
  }
  for (long long lane_i_t47 = 0; lane_i_t47 < 4; lane_i_t47 += 1) {
    lanes_8_8_8_8_vec l_114 = *(const lanes_8_8_8_8_vec_mem*)(&s10[(((5 + (lane_i_t47 * 6)) * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s11[((((lane_i_t47 * 2) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_114;
  }
  for (long long lane_i_t47_2 = 0; lane_i_t47_2 < 4; lane_i_t47_2 += 1) {
    int64_t lane_v22_3 = (1 + (lane_i_t47_2 * 2));
    lanes_8_8_8_8_vec l_115 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_v22_3 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_116s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_116s[k] = s7[lane_i_t47_2];
    lanes_8_8_8_8_vec l_116 = *(const lanes_8_8_8_8_vec_mem*)l_116s;
    lanes_8_8_8_8_vec l_117 = *(const lanes_8_8_8_8_vec_mem*)(&s10[(((4 + (lane_i_t47_2 * 6)) * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s11[(((lane_v22_3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_115 + (l_116 + l_117));
  }
  for (long long lane_j_t48_0 = 0; lane_j_t48_0 < 8; lane_j_t48_0 += 1) {
    lanes_8_8_8_8_vec l_118 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_j_t48_0 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_j_t48_0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_118;
  }
  for (long long lane_j_fwd_0 = 0; lane_j_fwd_0 < 4; lane_j_fwd_0 += 1) {
    lanes_8_8_8_8_vec l_119 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_j_fwd_0 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec r = l_119;
    for (long long k = 0; k < n; ++k) s8[(((((i + k) < 7 ? (i + k) : 7) * 12) + lane_j_fwd_0)) + 0] = r[k];
  }
  for (long long lane_j_fwd_1 = 0; lane_j_fwd_1 < 8; lane_j_fwd_1 += 1) {
    lanes_8_8_8_8_vec l_120 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_j_fwd_1 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec r_2 = l_120;
    for (long long k = 0; k < n; ++k) s8[(((((i + k) < 7 ? (i + k) : 7) * 12) + (4 + lane_j_fwd_1))) + 0] = r_2[k];
  }
}
static inline __attribute__((always_inline)) void lanes_87(long long i, long long n, double* s1) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s1[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_88(long long i, long long n, const double* bar_x, const double* pw, const double* s0, double* s10, double* s11, double* s12, const double* s5, const double* s6, double* s7, double* s9) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = bar_x[((7 * ((i + k) < 7 ? (i + k) : 7)) + 3)];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  *(lanes_8_8_8_8_vec_mem*)(&s9[(((0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l;
  double l_2s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2s[k] = bar_x[((7 * ((i + k) < 7 ? (i + k) : 7)) + 4)];
  lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_3s[k] = bar_x[((7 * ((i + k) < 7 ? (i + k) : 7)) + 6)];
  lanes_8_8_8_8_vec l_3 = *(const lanes_8_8_8_8_vec_mem*)l_3s;
  *(lanes_8_8_8_8_vec_mem*)(&s9[(((1 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_4s[k] = bar_x[((7 * ((i + k) < 7 ? (i + k) : 7)) + 5)];
  lanes_8_8_8_8_vec l_4 = *(const lanes_8_8_8_8_vec_mem*)l_4s;
  *(lanes_8_8_8_8_vec_mem*)(&s9[(((2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_4;
  double l_5s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_5s[k] = bar_x[((7 * ((i + k) < 7 ? (i + k) : 7)) + 6)];
  lanes_8_8_8_8_vec l_5 = *(const lanes_8_8_8_8_vec_mem*)l_5s;
  *(lanes_8_8_8_8_vec_mem*)(&s9[(((3 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_5;
  double l_6s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_6s[k] = s0[((2 * ((i + k) < 7 ? (i + k) : 7)) + 1)];
  lanes_8_8_8_8_vec l_6 = *(const lanes_8_8_8_8_vec_mem*)l_6s;
  *(lanes_8_8_8_8_vec_mem*)(&s10[(((0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_6;
  double l_7s[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_7s[k] = s0[((2 * ((i + k) < 7 ? (i + k) : 7)) + 0)];
  lanes_8_8_8_8_vec l_7 = *(const lanes_8_8_8_8_vec_mem*)l_7s;
  *(lanes_8_8_8_8_vec_mem*)(&s10[(((1 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_7;
  for (long long lane_j_t4_0 = 0; lane_j_t4_0 < 4; lane_j_t4_0 += 1) {
    lanes_8_8_8_8_vec l_8 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_j_t4_0 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_9s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_9s[k] = pw[(0 + lane_j_t4_0)];
    lanes_8_8_8_8_vec l_9 = *(const lanes_8_8_8_8_vec_mem*)l_9s;
    *(lanes_8_8_8_8_vec_mem*)(&s11[(((lane_j_t4_0 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (l_8 / l_9);
  }
  for (long long lane_j_t4_1 = 0; lane_j_t4_1 < 2; lane_j_t4_1 += 1) {
    lanes_8_8_8_8_vec l_10 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_j_t4_1 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s11[((((4 + lane_j_t4_1) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l_10;
  }
  for (long long lane_i_t5_block = 0; lane_i_t5_block < 64; lane_i_t5_block += 1) {
    lanes_8_8_8_8_vec b;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t5 = b;
    lanes_8_8_8_8_vec b_2;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_2[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t5_2 = b_2;
    lanes_8_8_8_8_vec b_3;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_3[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t5_3 = b_3;
    lanes_8_8_8_8_vec b_4;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_4[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t5_4 = b_4;
    for (long long lane_k_t5 = 0; lane_k_t5 < 6; lane_k_t5 += 1) {
      double l_11s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_11s[k] = pw[(0 + (4 + (((lane_i_t5_block * 4) * 6) + lane_k_t5)))];
      lanes_8_8_8_8_vec l_11 = *(const lanes_8_8_8_8_vec_mem*)l_11s;
      lanes_8_8_8_8_vec l_12 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_k_t5 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t5 = (lane_acc_t5 + (l_11 * l_12));
      double l_13s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_13s[k] = pw[(0 + (4 + ((((lane_i_t5_block * 4) + 1) * 6) + lane_k_t5)))];
      lanes_8_8_8_8_vec l_13 = *(const lanes_8_8_8_8_vec_mem*)l_13s;
      lanes_8_8_8_8_vec l_14 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_k_t5 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t5_2 = (lane_acc_t5_2 + (l_13 * l_14));
      double l_15s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_15s[k] = pw[(0 + (4 + ((((lane_i_t5_block * 4) + 2) * 6) + lane_k_t5)))];
      lanes_8_8_8_8_vec l_15 = *(const lanes_8_8_8_8_vec_mem*)l_15s;
      lanes_8_8_8_8_vec l_16 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_k_t5 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t5_3 = (lane_acc_t5_3 + (l_15 * l_16));
      double l_17s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_17s[k] = pw[(0 + (4 + ((((lane_i_t5_block * 4) + 3) * 6) + lane_k_t5)))];
      lanes_8_8_8_8_vec l_17 = *(const lanes_8_8_8_8_vec_mem*)l_17s;
      lanes_8_8_8_8_vec l_18 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_k_t5 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t5_4 = (lane_acc_t5_4 + (l_17 * l_18));
    }
    *(lanes_8_8_8_8_vec_mem*)(&s9[((((lane_i_t5_block * 4) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t5;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((((lane_i_t5_block * 4) + 1) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t5_2;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((((lane_i_t5_block * 4) + 2) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t5_3;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((((lane_i_t5_block * 4) + 3) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t5_4;
  }
  for (long long lane_i_t6 = 0; lane_i_t6 < 256; lane_i_t6 += 1) {
    lanes_8_8_8_8_vec l_19 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_i_t6 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_20s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_20s[k] = pw[(0 + (1540 + lane_i_t6))];
    lanes_8_8_8_8_vec l_20 = *(const lanes_8_8_8_8_vec_mem*)l_20s;
    lanes_8_8_8_8_vec lane_v0_4 = (l_19 + l_20);
    lanes_8_8_8_8_vec b_5;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_5[k] = 0.0001;
    lanes_8_8_8_8_vec lane_v1_4 = lanes_8_8_8_8_vec_sqrt(((lane_v0_4 * lane_v0_4) + b_5));
    lanes_8_8_8_8_vec b_6;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_6[k] = 0.5;
    *(lanes_8_8_8_8_vec_mem*)(&s10[(((lane_i_t6 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_6 / lane_v1_4);
    lanes_8_8_8_8_vec b_7;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_7[k] = 2.0;
    *(lanes_8_8_8_8_vec_mem*)(&s11[(((lane_i_t6 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_7 * lane_v0_4);
    lanes_8_8_8_8_vec b_8;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_8[k] = 0.5;
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((lane_i_t6 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_8 * (lane_v0_4 + lane_v1_4));
  }
  for (long long lane_i_t9_2 = 0; lane_i_t9_2 < 512; lane_i_t9_2 += 1) {
    double l_21s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_21s[k] = s5[lane_i_t9_2];
    lanes_8_8_8_8_vec l_21 = *(const lanes_8_8_8_8_vec_mem*)l_21s;
    lanes_8_8_8_8_vec lane_v3_4 = l_21;
    int64_t lane_v4_4 = (lane_i_t9_2 % 256);
    lanes_8_8_8_8_vec b_9;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_9[k] = 0.5;
    lanes_8_8_8_8_vec l_22 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_v4_4 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_23 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_v4_4 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_i_t9_2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_9 * (lane_v3_4 + (l_22 * (l_23 * lane_v3_4))));
  }
  for (long long lane_i_t10_0 = 0; lane_i_t10_0 < 2; lane_i_t10_0 += 1) {
    for (long long lane_i_t10_block_2 = 0; lane_i_t10_block_2 < 32; lane_i_t10_block_2 += 1) {
      lanes_8_8_8_8_vec b_10;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_10[k] = 0.0;
      lanes_8_8_8_8_vec lane_acc_t10_5 = b_10;
      lanes_8_8_8_8_vec b_11;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_11[k] = 0.0;
      lanes_8_8_8_8_vec lane_acc_t10_2_2 = b_11;
      lanes_8_8_8_8_vec b_12;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_12[k] = 0.0;
      lanes_8_8_8_8_vec lane_acc_t10_3_2 = b_12;
      lanes_8_8_8_8_vec b_13;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_13[k] = 0.0;
      lanes_8_8_8_8_vec lane_acc_t10_4_2 = b_13;
      for (long long lane_k_t10_2 = 0; lane_k_t10_2 < 256; lane_k_t10_2 += 1) {
        double l_24s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_24s[k] = pw[(0 + (1796 + (((lane_i_t10_block_2 * 4) * 256) + lane_k_t10_2)))];
        lanes_8_8_8_8_vec l_24 = *(const lanes_8_8_8_8_vec_mem*)l_24s;
        lanes_8_8_8_8_vec l_25 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((((lane_i_t10_0 * 256) + lane_k_t10_2) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lane_acc_t10_5 = (lane_acc_t10_5 + (l_24 * l_25));
        double l_26s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_26s[k] = pw[(0 + (1796 + ((((lane_i_t10_block_2 * 4) + 1) * 256) + lane_k_t10_2)))];
        lanes_8_8_8_8_vec l_26 = *(const lanes_8_8_8_8_vec_mem*)l_26s;
        lanes_8_8_8_8_vec l_27 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((((lane_i_t10_0 * 256) + lane_k_t10_2) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lane_acc_t10_2_2 = (lane_acc_t10_2_2 + (l_26 * l_27));
        double l_28s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_28s[k] = pw[(0 + (1796 + ((((lane_i_t10_block_2 * 4) + 2) * 256) + lane_k_t10_2)))];
        lanes_8_8_8_8_vec l_28 = *(const lanes_8_8_8_8_vec_mem*)l_28s;
        lanes_8_8_8_8_vec l_29 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((((lane_i_t10_0 * 256) + lane_k_t10_2) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lane_acc_t10_3_2 = (lane_acc_t10_3_2 + (l_28 * l_29));
        double l_30s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_30s[k] = pw[(0 + (1796 + ((((lane_i_t10_block_2 * 4) + 3) * 256) + lane_k_t10_2)))];
        lanes_8_8_8_8_vec l_30 = *(const lanes_8_8_8_8_vec_mem*)l_30s;
        lanes_8_8_8_8_vec l_31 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((((lane_i_t10_0 * 256) + lane_k_t10_2) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lane_acc_t10_4_2 = (lane_acc_t10_4_2 + (l_30 * l_31));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s10[(((((lane_i_t10_0 * 128) + (lane_i_t10_block_2 * 4)) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t10_5;
      *(lanes_8_8_8_8_vec_mem*)(&s10[(((((lane_i_t10_0 * 128) + ((lane_i_t10_block_2 * 4) + 1)) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t10_2_2;
      *(lanes_8_8_8_8_vec_mem*)(&s10[(((((lane_i_t10_0 * 128) + ((lane_i_t10_block_2 * 4) + 2)) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t10_3_2;
      *(lanes_8_8_8_8_vec_mem*)(&s10[(((((lane_i_t10_0 * 128) + ((lane_i_t10_block_2 * 4) + 3)) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t10_4_2;
    }
  }
  for (long long lane_i_t11_block = 0; lane_i_t11_block < 32; lane_i_t11_block += 1) {
    lanes_8_8_8_8_vec b_14;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_14[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t11 = b_14;
    lanes_8_8_8_8_vec b_15;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_15[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t11_2 = b_15;
    lanes_8_8_8_8_vec b_16;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_16[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t11_3 = b_16;
    lanes_8_8_8_8_vec b_17;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_17[k] = 0.0;
    lanes_8_8_8_8_vec lane_acc_t11_4 = b_17;
    for (long long lane_k_t11 = 0; lane_k_t11 < 256; lane_k_t11 += 1) {
      double l_32s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_32s[k] = pw[(0 + (1796 + (((lane_i_t11_block * 4) * 256) + lane_k_t11)))];
      lanes_8_8_8_8_vec l_32 = *(const lanes_8_8_8_8_vec_mem*)l_32s;
      lanes_8_8_8_8_vec l_33 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t11 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t11 = (lane_acc_t11 + (l_32 * l_33));
      double l_34s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_34s[k] = pw[(0 + (1796 + ((((lane_i_t11_block * 4) + 1) * 256) + lane_k_t11)))];
      lanes_8_8_8_8_vec l_34 = *(const lanes_8_8_8_8_vec_mem*)l_34s;
      lanes_8_8_8_8_vec l_35 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t11 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t11_2 = (lane_acc_t11_2 + (l_34 * l_35));
      double l_36s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_36s[k] = pw[(0 + (1796 + ((((lane_i_t11_block * 4) + 2) * 256) + lane_k_t11)))];
      lanes_8_8_8_8_vec l_36 = *(const lanes_8_8_8_8_vec_mem*)l_36s;
      lanes_8_8_8_8_vec l_37 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t11 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t11_3 = (lane_acc_t11_3 + (l_36 * l_37));
      double l_38s[SCALY_WIDTH_8_8_8_8];
      for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_38s[k] = pw[(0 + (1796 + ((((lane_i_t11_block * 4) + 3) * 256) + lane_k_t11)))];
      lanes_8_8_8_8_vec l_38 = *(const lanes_8_8_8_8_vec_mem*)l_38s;
      lanes_8_8_8_8_vec l_39 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_k_t11 * SCALY_WIDTH_8_8_8_8) + 0)]);
      lane_acc_t11_4 = (lane_acc_t11_4 + (l_38 * l_39));
    }
    *(lanes_8_8_8_8_vec_mem*)(&s9[((((lane_i_t11_block * 4) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t11;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((((lane_i_t11_block * 4) + 1) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t11_2;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((((lane_i_t11_block * 4) + 2) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t11_3;
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((((lane_i_t11_block * 4) + 3) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t11_4;
  }
  for (long long lane_i_t12_2 = 0; lane_i_t12_2 < 128; lane_i_t12_2 += 1) {
    lanes_8_8_8_8_vec l_40 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((lane_i_t12_2 * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_41s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_41s[k] = pw[(0 + (34564 + lane_i_t12_2))];
    lanes_8_8_8_8_vec l_41 = *(const lanes_8_8_8_8_vec_mem*)l_41s;
    lanes_8_8_8_8_vec lane_v2_4 = (l_40 + l_41);
    lanes_8_8_8_8_vec b_18;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_18[k] = 0.5;
    lanes_8_8_8_8_vec b_19;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_19[k] = 0.0001;
    *(lanes_8_8_8_8_vec_mem*)(&s11[(((lane_i_t12_2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_18 / lanes_8_8_8_8_vec_sqrt(((lane_v2_4 * lane_v2_4) + b_19)));
    lanes_8_8_8_8_vec b_20;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_20[k] = 2.0;
    *(lanes_8_8_8_8_vec_mem*)(&s12[(((lane_i_t12_2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_20 * lane_v2_4);
  }
  for (long long lane_i_t14_2 = 0; lane_i_t14_2 < 256; lane_i_t14_2 += 1) {
    lanes_8_8_8_8_vec l_42 = *(const lanes_8_8_8_8_vec_mem*)(&s10[((lane_i_t14_2 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec lane_v5_4 = l_42;
    int64_t lane_v6_4 = (lane_i_t14_2 % 128);
    lanes_8_8_8_8_vec b_21;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_21[k] = 0.5;
    lanes_8_8_8_8_vec l_43 = *(const lanes_8_8_8_8_vec_mem*)(&s11[((lane_v6_4 * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec l_44 = *(const lanes_8_8_8_8_vec_mem*)(&s12[((lane_v6_4 * SCALY_WIDTH_8_8_8_8) + 0)]);
    *(lanes_8_8_8_8_vec_mem*)(&s9[(((lane_i_t14_2 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = (b_21 * (lane_v5_4 + (l_43 * (l_44 * lane_v5_4))));
  }
  for (long long lane_i_t15_0 = 0; lane_i_t15_0 < 2; lane_i_t15_0 += 1) {
    for (long long lane_i_t15 = 0; lane_i_t15 < 3; lane_i_t15 += 1) {
      lanes_8_8_8_8_vec b_22;
      for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_22[k] = 0.0;
      lanes_8_8_8_8_vec lane_acc_t15 = b_22;
      for (long long lane_k_t15 = 0; lane_k_t15 < 128; lane_k_t15 += 1) {
        double l_45s[SCALY_WIDTH_8_8_8_8];
        for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_45s[k] = pw[(0 + (34692 + ((lane_i_t15 * 128) + lane_k_t15)))];
        lanes_8_8_8_8_vec l_45 = *(const lanes_8_8_8_8_vec_mem*)l_45s;
        lanes_8_8_8_8_vec l_46 = *(const lanes_8_8_8_8_vec_mem*)(&s9[((((lane_i_t15_0 * 128) + lane_k_t15) * SCALY_WIDTH_8_8_8_8) + 0)]);
        lane_acc_t15 = (lane_acc_t15 + (l_45 * l_46));
      }
      *(lanes_8_8_8_8_vec_mem*)(&s10[(((((lane_i_t15_0 * 3) + lane_i_t15) * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = lane_acc_t15;
    }
  }
  for (long long lane_j_fwd_next_u_0 = 0; lane_j_fwd_next_u_0 < 2; lane_j_fwd_next_u_0 += 1) {
    lanes_8_8_8_8_vec b_23;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_23[k] = 0.0;
    lanes_8_8_8_8_vec r = b_23;
    for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 14) + (lane_j_fwd_next_u_0 * 7))) + 0] = r[k];
  }
  for (long long lane_j_fwd_next_u_1 = 0; lane_j_fwd_next_u_1 < 2; lane_j_fwd_next_u_1 += 1) {
    lanes_8_8_8_8_vec b_24;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_24[k] = 0.0;
    lanes_8_8_8_8_vec r_2 = b_24;
    for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 14) + (1 + (lane_j_fwd_next_u_1 * 7)))) + 0] = r_2[k];
  }
  for (long long lane_j_fwd_next_u_2 = 0; lane_j_fwd_next_u_2 < 2; lane_j_fwd_next_u_2 += 1) {
    lanes_8_8_8_8_vec b_25;
    for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_25[k] = 0.0;
    lanes_8_8_8_8_vec r_3 = b_25;
    for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 14) + (2 + (lane_j_fwd_next_u_2 * 7)))) + 0] = r_3[k];
  }
  for (long long lane_j_fwd_next_u_3 = 0; lane_j_fwd_next_u_3 < 2; lane_j_fwd_next_u_3 += 1) {
    lanes_8_8_8_8_vec l_47 = *(const lanes_8_8_8_8_vec_mem*)(&s10[(((lane_j_fwd_next_u_3 * 3) * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec r_4 = l_47;
    for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 14) + (3 + (lane_j_fwd_next_u_3 * 7)))) + 0] = r_4[k];
  }
  for (long long lane_j_fwd_next_u_4 = 0; lane_j_fwd_next_u_4 < 2; lane_j_fwd_next_u_4 += 1) {
    lanes_8_8_8_8_vec l_48 = *(const lanes_8_8_8_8_vec_mem*)(&s10[(((1 + (lane_j_fwd_next_u_4 * 3)) * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_49s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_49s[k] = s6[lane_j_fwd_next_u_4];
    lanes_8_8_8_8_vec l_49 = *(const lanes_8_8_8_8_vec_mem*)l_49s;
    lanes_8_8_8_8_vec r_5 = (l_48 + l_49);
    for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 14) + (4 + (lane_j_fwd_next_u_4 * 7)))) + 0] = r_5[k];
  }
  for (long long lane_j_fwd_next_u_5 = 0; lane_j_fwd_next_u_5 < 2; lane_j_fwd_next_u_5 += 1) {
    lanes_8_8_8_8_vec l_50 = *(const lanes_8_8_8_8_vec_mem*)(&s10[(((2 + (lane_j_fwd_next_u_5 * 3)) * SCALY_WIDTH_8_8_8_8) + 0)]);
    lanes_8_8_8_8_vec r_6 = l_50;
    for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 14) + (5 + (lane_j_fwd_next_u_5 * 7)))) + 0] = r_6[k];
  }
  for (long long lane_j_fwd_next_u_6 = 0; lane_j_fwd_next_u_6 < 2; lane_j_fwd_next_u_6 += 1) {
    double l_51s[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_51s[k] = s6[lane_j_fwd_next_u_6];
    lanes_8_8_8_8_vec l_51 = *(const lanes_8_8_8_8_vec_mem*)l_51s;
    lanes_8_8_8_8_vec r_7 = l_51;
    for (long long k = 0; k < n; ++k) s7[(((((i + k) < 7 ? (i + k) : 7) * 14) + (6 + (lane_j_fwd_next_u_6 * 7)))) + 0] = r_7[k];
  }
}
static inline __attribute__((always_inline)) void lanes_89(long long i, long long n, double* s0) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec_st(&s0[(i) + 0], b, n);
}
static inline __attribute__((always_inline)) void lanes_90(long long i, long long n, const double* physics, const double* s21, const double* s22, const double* s23, const double* s24, const double* s25, const double* s3, double* s5, const double* t9) {
  double ls[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) ls[k] = t9[((4 * ((i + k) < 7 ? (i + k) : 7)) + 0)];
  lanes_2_4_8_8_vec l = *(const lanes_2_4_8_8_vec_mem*)ls;
  lanes_2_4_8_8_vec lane_v0_5 = l;
  double l_2s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_2s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 0)];
  lanes_2_4_8_8_vec l_2 = *(const lanes_2_4_8_8_vec_mem*)l_2s;
  lanes_2_4_8_8_vec lane_v1_5 = l_2;
  double l_3s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_3s[k] = s24[0];
  lanes_2_4_8_8_vec l_3 = *(const lanes_2_4_8_8_vec_mem*)l_3s;
  lanes_2_4_8_8_vec lane_v2_5 = (lane_v1_5 - l_3);
  double l_4s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_4s[k] = t9[((4 * ((i + k) < 7 ? (i + k) : 7)) + 1)];
  lanes_2_4_8_8_vec l_4 = *(const lanes_2_4_8_8_vec_mem*)l_4s;
  lanes_2_4_8_8_vec lane_v15_4 = l_4;
  double l_5s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_5s[k] = s25[0];
  lanes_2_4_8_8_vec l_5 = *(const lanes_2_4_8_8_vec_mem*)l_5s;
  lanes_2_4_8_8_vec lane_v16_4 = (l_5 - lane_v1_5);
  double l_6s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_6s[k] = t9[((4 * ((i + k) < 7 ? (i + k) : 7)) + 2)];
  lanes_2_4_8_8_vec l_6 = *(const lanes_2_4_8_8_vec_mem*)l_6s;
  lanes_2_4_8_8_vec lane_v29_3 = l_6;
  double l_7s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_7s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 1)];
  lanes_2_4_8_8_vec l_7 = *(const lanes_2_4_8_8_vec_mem*)l_7s;
  lanes_2_4_8_8_vec lane_v30_3 = l_7;
  double l_8s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_8s[k] = s21[0];
  lanes_2_4_8_8_vec l_8 = *(const lanes_2_4_8_8_vec_mem*)l_8s;
  lanes_2_4_8_8_vec lane_v31_3 = (lane_v30_3 - l_8);
  double l_9s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_9s[k] = t9[((4 * ((i + k) < 7 ? (i + k) : 7)) + 3)];
  lanes_2_4_8_8_vec l_9 = *(const lanes_2_4_8_8_vec_mem*)l_9s;
  lanes_2_4_8_8_vec lane_v44_3 = l_9;
  double l_10s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_10s[k] = s22[0];
  lanes_2_4_8_8_vec l_10 = *(const lanes_2_4_8_8_vec_mem*)l_10s;
  lanes_2_4_8_8_vec lane_v45_3 = (l_10 - lane_v30_3);
  double l_11s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_11s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 3)];
  lanes_2_4_8_8_vec l_11 = *(const lanes_2_4_8_8_vec_mem*)l_11s;
  lanes_2_4_8_8_vec lane_v59_2 = l_11;
  double l_12s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_12s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 4)];
  lanes_2_4_8_8_vec l_12 = *(const lanes_2_4_8_8_vec_mem*)l_12s;
  lanes_2_4_8_8_vec lane_v60_2 = l_12;
  double l_13s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_13s[k] = physics[(0 + 0)];
  lanes_2_4_8_8_vec l_13 = *(const lanes_2_4_8_8_vec_mem*)l_13s;
  lanes_2_4_8_8_vec lane_v66 = l_13;
  double l_14s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_14s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 5)];
  lanes_2_4_8_8_vec l_14 = *(const lanes_2_4_8_8_vec_mem*)l_14s;
  lanes_2_4_8_8_vec lane_v67 = l_14;
  double l_15s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_15s[k] = s23[0];
  lanes_2_4_8_8_vec l_15 = *(const lanes_2_4_8_8_vec_mem*)l_15s;
  lanes_2_4_8_8_vec lane_v70 = l_15;
  double l_16s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_16s[k] = s3[((7 * ((i + k) < 7 ? (i + k) : 7)) + 2)];
  lanes_2_4_8_8_vec l_16 = *(const lanes_2_4_8_8_vec_mem*)l_16s;
  lanes_2_4_8_8_vec lane_v75 = l_16;
  lanes_2_4_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b[k] = 1e-08;
  lanes_2_4_8_8_vec lane_v3_5 = lanes_2_4_8_8_vec_sqrt(((lane_v2_5 * lane_v2_5) + b));
  lanes_2_4_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_2[k] = 0.5;
  lanes_2_4_8_8_vec lane_v5_5 = (b_2 / lane_v3_5);
  lanes_2_4_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_3[k] = 2.0;
  lanes_2_4_8_8_vec lane_v6_5 = (lane_v5_5 * (b_3 * lane_v2_5));
  lanes_2_4_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_4[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_5[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec lane_v4_5 = (b_4 * lanes_2_4_8_8_vec_pow(lane_v3_5, b_5));
  lanes_2_4_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_6[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec lane_v7_4 = (lane_v0_5 * (b_6 * (lane_v4_5 * lane_v6_5)));
  lanes_2_4_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_7[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_8[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec lane_v8_4 = (lane_v0_5 * (b_7 * lanes_2_4_8_8_vec_pow(lane_v3_5, b_8)));
  lanes_2_4_8_8_vec lane_v9_4 = (lane_v2_5 / lane_v3_5);
  lanes_2_4_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_9[k] = 1.0;
  lanes_2_4_8_8_vec lane_v10_4 = ((b_9 - (lane_v9_4 * lane_v6_5)) / lane_v3_5);
  lanes_2_4_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_10[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec lane_v11_4 = ((lane_v0_5 * lane_v9_4) * b_10);
  lanes_2_4_8_8_vec lane_v12_4 = ((lane_v8_4 * lane_v9_4) / lane_v3_5);
  lanes_2_4_8_8_vec lane_v13_4 = ((lane_v11_4 * lane_v4_5) - lane_v12_4);
  lanes_2_4_8_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_11[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_12[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_13[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_14[k] = -1.1644999999999999;
  lanes_2_4_8_8_vec lane_v14_4 = (((((((((lane_v0_5 * lane_v10_4) * b_11) * lane_v4_5) + (lane_v11_4 * (b_12 * ((b_13 * lanes_2_4_8_8_vec_pow(lane_v3_5, b_14)) * lane_v6_5)))) - ((((lane_v7_4 * lane_v9_4) + (lane_v8_4 * lane_v10_4)) - (lane_v12_4 * lane_v6_5)) / lane_v3_5)) * lane_v5_5) - (lane_v13_4 * ((lane_v5_5 * lane_v6_5) / lane_v3_5))) * lane_v2_5) + (lane_v13_4 * lane_v5_5));
  lanes_2_4_8_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_15[k] = 1e-08;
  lanes_2_4_8_8_vec lane_v17_4 = lanes_2_4_8_8_vec_sqrt(((lane_v16_4 * lane_v16_4) + b_15));
  lanes_2_4_8_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_16[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_17[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec lane_v18_4 = (lane_v15_4 * (b_16 * lanes_2_4_8_8_vec_pow(lane_v17_4, b_17)));
  lanes_2_4_8_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_18[k] = 0.5;
  lanes_2_4_8_8_vec lane_v19_4 = (b_18 / lane_v17_4);
  lanes_2_4_8_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_19[k] = 2.0;
  lanes_2_4_8_8_vec lane_v20_4 = (lane_v19_4 * (b_19 * lane_v16_4));
  lanes_2_4_8_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_20[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_21[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec lane_v21_4 = (b_20 * lanes_2_4_8_8_vec_pow(lane_v17_4, b_21));
  lanes_2_4_8_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_22[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec lane_v22_4 = (lane_v15_4 * (b_22 * (lane_v21_4 * lane_v20_4)));
  lanes_2_4_8_8_vec lane_v23_3 = (lane_v16_4 / lane_v17_4);
  lanes_2_4_8_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_23[k] = -1.0;
  lanes_2_4_8_8_vec lane_v24_3 = ((b_23 + (lane_v23_3 * lane_v20_4)) / lane_v17_4);
  lanes_2_4_8_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_24[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec lane_v25_3 = ((lane_v15_4 * lane_v23_3) * b_24);
  lanes_2_4_8_8_vec lane_v26_3 = ((lane_v18_4 * lane_v23_3) / lane_v17_4);
  lanes_2_4_8_8_vec lane_v27_3 = ((lane_v25_3 * lane_v21_4) - lane_v26_3);
  lanes_2_4_8_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_25[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_26[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_27[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_28[k] = -1.1644999999999999;
  lanes_2_4_8_8_vec lane_v28_3 = (((((((((lane_v15_4 * lane_v24_3) * b_25) * lane_v21_4) - (lane_v25_3 * (b_26 * ((b_27 * lanes_2_4_8_8_vec_pow(lane_v17_4, b_28)) * lane_v20_4)))) - ((((lane_v18_4 * lane_v24_3) - (lane_v22_4 * lane_v23_3)) + (lane_v26_3 * lane_v20_4)) / lane_v17_4)) * lane_v19_4) + (lane_v27_3 * ((lane_v19_4 * lane_v20_4) / lane_v17_4))) * lane_v16_4) - (lane_v27_3 * lane_v19_4));
  lanes_2_4_8_8_vec r = (((((lane_v7_4 - ((lane_v8_4 / lane_v3_5) * lane_v6_5)) / lane_v3_5) + lane_v14_4) + lane_v14_4) - ((((((lane_v18_4 / lane_v17_4) * lane_v20_4) - lane_v22_4) / lane_v17_4) + lane_v28_3) + lane_v28_3));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 0)) + 0] = r[k];
  lanes_2_4_8_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_29[k] = 1e-08;
  lanes_2_4_8_8_vec lane_v32_3 = lanes_2_4_8_8_vec_sqrt(((lane_v31_3 * lane_v31_3) + b_29));
  lanes_2_4_8_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_30[k] = 0.5;
  lanes_2_4_8_8_vec lane_v34_3 = (b_30 / lane_v32_3);
  lanes_2_4_8_8_vec b_31;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_31[k] = 2.0;
  lanes_2_4_8_8_vec lane_v35_3 = (lane_v34_3 * (b_31 * lane_v31_3));
  lanes_2_4_8_8_vec b_32;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_32[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_33;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_33[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec lane_v33_3 = (b_32 * lanes_2_4_8_8_vec_pow(lane_v32_3, b_33));
  lanes_2_4_8_8_vec b_34;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_34[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec lane_v36_3 = (lane_v29_3 * (b_34 * (lane_v33_3 * lane_v35_3)));
  lanes_2_4_8_8_vec b_35;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_35[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_36;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_36[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec lane_v37_3 = (lane_v29_3 * (b_35 * lanes_2_4_8_8_vec_pow(lane_v32_3, b_36)));
  lanes_2_4_8_8_vec lane_v38_3 = (lane_v31_3 / lane_v32_3);
  lanes_2_4_8_8_vec b_37;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_37[k] = 1.0;
  lanes_2_4_8_8_vec lane_v39_3 = ((b_37 - (lane_v38_3 * lane_v35_3)) / lane_v32_3);
  lanes_2_4_8_8_vec b_38;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_38[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec lane_v40_3 = ((lane_v29_3 * lane_v38_3) * b_38);
  lanes_2_4_8_8_vec lane_v41_3 = ((lane_v37_3 * lane_v38_3) / lane_v32_3);
  lanes_2_4_8_8_vec lane_v42_3 = ((lane_v40_3 * lane_v33_3) - lane_v41_3);
  lanes_2_4_8_8_vec b_39;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_39[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_40;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_40[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_41;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_41[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_42;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_42[k] = -1.1644999999999999;
  lanes_2_4_8_8_vec lane_v43_3 = (((((((((lane_v29_3 * lane_v39_3) * b_39) * lane_v33_3) + (lane_v40_3 * (b_40 * ((b_41 * lanes_2_4_8_8_vec_pow(lane_v32_3, b_42)) * lane_v35_3)))) - ((((lane_v36_3 * lane_v38_3) + (lane_v37_3 * lane_v39_3)) - (lane_v41_3 * lane_v35_3)) / lane_v32_3)) * lane_v34_3) - (lane_v42_3 * ((lane_v34_3 * lane_v35_3) / lane_v32_3))) * lane_v31_3) + (lane_v42_3 * lane_v34_3));
  lanes_2_4_8_8_vec b_43;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_43[k] = 1e-08;
  lanes_2_4_8_8_vec lane_v46_3 = lanes_2_4_8_8_vec_sqrt(((lane_v45_3 * lane_v45_3) + b_43));
  lanes_2_4_8_8_vec b_44;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_44[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_45;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_45[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec lane_v47_2 = (lane_v44_3 * (b_44 * lanes_2_4_8_8_vec_pow(lane_v46_3, b_45)));
  lanes_2_4_8_8_vec b_46;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_46[k] = 0.5;
  lanes_2_4_8_8_vec lane_v48_2 = (b_46 / lane_v46_3);
  lanes_2_4_8_8_vec b_47;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_47[k] = 2.0;
  lanes_2_4_8_8_vec lane_v49_2 = (lane_v48_2 * (b_47 * lane_v45_3));
  lanes_2_4_8_8_vec b_48;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_48[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_49;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_49[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec lane_v50_2 = (b_48 * lanes_2_4_8_8_vec_pow(lane_v46_3, b_49));
  lanes_2_4_8_8_vec b_50;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_50[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec lane_v51_2 = (lane_v44_3 * (b_50 * (lane_v50_2 * lane_v49_2)));
  lanes_2_4_8_8_vec lane_v52_2 = (lane_v45_3 / lane_v46_3);
  lanes_2_4_8_8_vec b_51;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_51[k] = -1.0;
  lanes_2_4_8_8_vec lane_v53_2 = ((b_51 + (lane_v52_2 * lane_v49_2)) / lane_v46_3);
  lanes_2_4_8_8_vec b_52;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_52[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec lane_v54_2 = ((lane_v44_3 * lane_v52_2) * b_52);
  lanes_2_4_8_8_vec lane_v55_2 = ((lane_v47_2 * lane_v52_2) / lane_v46_3);
  lanes_2_4_8_8_vec lane_v56_2 = ((lane_v54_2 * lane_v50_2) - lane_v55_2);
  lanes_2_4_8_8_vec b_53;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_53[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_54;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_54[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_55;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_55[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_56;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_56[k] = -1.1644999999999999;
  lanes_2_4_8_8_vec lane_v57_2 = (((((((((lane_v44_3 * lane_v53_2) * b_53) * lane_v50_2) - (lane_v54_2 * (b_54 * ((b_55 * lanes_2_4_8_8_vec_pow(lane_v46_3, b_56)) * lane_v49_2)))) - ((((lane_v47_2 * lane_v53_2) - (lane_v51_2 * lane_v52_2)) + (lane_v55_2 * lane_v49_2)) / lane_v46_3)) * lane_v48_2) + (lane_v56_2 * ((lane_v48_2 * lane_v49_2) / lane_v46_3))) * lane_v45_3) - (lane_v56_2 * lane_v48_2));
  lanes_2_4_8_8_vec r_2 = (((((lane_v36_3 - ((lane_v37_3 / lane_v32_3) * lane_v35_3)) / lane_v32_3) + lane_v43_3) + lane_v43_3) - ((((((lane_v47_2 / lane_v46_3) * lane_v49_2) - lane_v51_2) / lane_v46_3) + lane_v57_2) + lane_v57_2));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 1)) + 0] = r_2[k];
  lanes_2_4_8_8_vec lane_v58_2 = (lane_v29_3 - lane_v44_3);
  lanes_2_4_8_8_vec lane_v61_2 = lanes_2_4_8_8_vec_cos(lane_v60_2);
  lanes_2_4_8_8_vec lane_v62_2 = (lane_v59_2 * lane_v61_2);
  lanes_2_4_8_8_vec lane_v63_2 = (lane_v0_5 - lane_v15_4);
  lanes_2_4_8_8_vec lane_v64_2 = lanes_2_4_8_8_vec_sin(lane_v60_2);
  lanes_2_4_8_8_vec lane_v65_2 = (lane_v59_2 * lane_v64_2);
  lanes_2_4_8_8_vec lane_v68 = (lane_v60_2 - lane_v67);
  lanes_2_4_8_8_vec lane_v69 = lanes_2_4_8_8_vec_sin(lane_v68);
  lanes_2_4_8_8_vec lane_v71 = lanes_2_4_8_8_vec_cos(lane_v67);
  lanes_2_4_8_8_vec lane_v72 = (lane_v70 * lane_v71);
  lanes_2_4_8_8_vec lane_v73 = ((lane_v59_2 * lane_v69) / lane_v72);
  lanes_2_4_8_8_vec lane_v74 = (lane_v65_2 - (lane_v66 * lane_v73));
  lanes_2_4_8_8_vec lane_v76 = lanes_2_4_8_8_vec_sin(lane_v75);
  lanes_2_4_8_8_vec lane_v77 = lanes_2_4_8_8_vec_cos(lane_v75);
  lanes_2_4_8_8_vec r_3 = ((-(((lane_v58_2 * lane_v62_2) - (lane_v63_2 * lane_v74)) * lane_v76)) - (((lane_v58_2 * lane_v74) + (lane_v63_2 * lane_v62_2)) * lane_v77));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 2)) + 0] = r_3[k];
  lanes_2_4_8_8_vec lane_v78 = ((-(lane_v58_2 * lane_v76)) - (lane_v63_2 * lane_v77));
  lanes_2_4_8_8_vec lane_v79 = ((lane_v78 * lane_v66) / lane_v72);
  lanes_2_4_8_8_vec lane_v80 = ((lane_v58_2 * lane_v77) - (lane_v63_2 * lane_v76));
  lanes_2_4_8_8_vec r_4 = (((lane_v78 * lane_v64_2) - (lane_v79 * lane_v69)) + (lane_v80 * lane_v61_2));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 3)) + 0] = r_4[k];
  lanes_2_4_8_8_vec lane_v81 = lanes_2_4_8_8_vec_cos(lane_v68);
  lanes_2_4_8_8_vec lane_v82 = ((lane_v79 * lane_v59_2) * lane_v81);
  lanes_2_4_8_8_vec lane_v83 = ((lane_v80 * lane_v59_2) * lane_v64_2);
  lanes_2_4_8_8_vec r_5 = ((((lane_v78 * lane_v59_2) * lane_v61_2) - lane_v82) - lane_v83);
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 4)) + 0] = r_5[k];
  lanes_2_4_8_8_vec lane_v84 = lanes_2_4_8_8_vec_sin(lane_v67);
  lanes_2_4_8_8_vec r_6 = (lane_v82 - (((((lane_v78 * lane_v66) * lane_v73) / lane_v72) * lane_v70) * lane_v84));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 5)) + 0] = r_6[k];
  lanes_2_4_8_8_vec b_57;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_57[k] = 0.0;
  lanes_2_4_8_8_vec r_7 = b_57;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 6)) + 0] = r_7[k];
  lanes_2_4_8_8_vec b_58;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_58[k] = 0.0;
  lanes_2_4_8_8_vec r_8 = b_58;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 7)) + 0] = r_8[k];
  lanes_2_4_8_8_vec b_59;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_59[k] = 0.0;
  lanes_2_4_8_8_vec r_9 = b_59;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 8)) + 0] = r_9[k];
  lanes_2_4_8_8_vec lane_v85 = (lane_v69 / lane_v72);
  lanes_2_4_8_8_vec lane_v86 = (lane_v64_2 - (lane_v66 * lane_v85));
  lanes_2_4_8_8_vec r_10 = ((((lane_v58_2 * lane_v61_2) - (lane_v63_2 * lane_v86)) * lane_v77) - (((lane_v58_2 * lane_v86) + (lane_v63_2 * lane_v61_2)) * lane_v76));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 9)) + 0] = r_10[k];
  lanes_2_4_8_8_vec b_60;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_60[k] = 0.0;
  lanes_2_4_8_8_vec r_11 = b_60;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 10)) + 0] = r_11[k];
  lanes_2_4_8_8_vec lane_v87 = (lane_v80 * lane_v66);
  lanes_2_4_8_8_vec lane_v88 = (lane_v87 / lane_v72);
  lanes_2_4_8_8_vec lane_v89 = (lane_v88 * lane_v81);
  lanes_2_4_8_8_vec lane_v90 = ((lane_v58_2 * lane_v76) + (lane_v63_2 * lane_v77));
  lanes_2_4_8_8_vec lane_v91 = (((lane_v80 * lane_v61_2) - lane_v89) - (lane_v90 * lane_v64_2));
  lanes_2_4_8_8_vec r_12 = lane_v91;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 11)) + 0] = r_12[k];
  lanes_2_4_8_8_vec r_13 = (lane_v89 - ((((lane_v87 * lane_v85) / lane_v72) * lane_v70) * lane_v84));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 12)) + 0] = r_13[k];
  lanes_2_4_8_8_vec b_61;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_61[k] = 0.0;
  lanes_2_4_8_8_vec r_14 = b_61;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 13)) + 0] = r_14[k];
  lanes_2_4_8_8_vec b_62;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_62[k] = 0.0;
  lanes_2_4_8_8_vec r_15 = b_62;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 14)) + 0] = r_15[k];
  lanes_2_4_8_8_vec b_63;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_63[k] = 0.0;
  lanes_2_4_8_8_vec r_16 = b_63;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 15)) + 0] = r_16[k];
  lanes_2_4_8_8_vec lane_v92 = ((lane_v59_2 * lane_v81) / lane_v72);
  lanes_2_4_8_8_vec lane_v93 = (lane_v62_2 - (lane_v66 * lane_v92));
  lanes_2_4_8_8_vec r_17 = ((((-(lane_v58_2 * lane_v65_2)) - (lane_v63_2 * lane_v93)) * lane_v77) - (((lane_v58_2 * lane_v93) - (lane_v63_2 * lane_v65_2)) * lane_v76));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 16)) + 0] = r_17[k];
  lanes_2_4_8_8_vec r_18 = lane_v91;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 17)) + 0] = r_18[k];
  lanes_2_4_8_8_vec lane_v94 = ((lane_v88 * lane_v59_2) * lane_v69);
  lanes_2_4_8_8_vec r_19 = ((lane_v94 - lane_v83) - ((lane_v90 * lane_v59_2) * lane_v61_2));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 18)) + 0] = r_19[k];
  lanes_2_4_8_8_vec r_20 = ((-lane_v94) - ((((lane_v87 * lane_v92) / lane_v72) * lane_v70) * lane_v84));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 19)) + 0] = r_20[k];
  lanes_2_4_8_8_vec b_64;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_64[k] = 0.0;
  lanes_2_4_8_8_vec r_21 = b_64;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 20)) + 0] = r_21[k];
  lanes_2_4_8_8_vec b_65;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_65[k] = 0.0;
  lanes_2_4_8_8_vec r_22 = b_65;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 21)) + 0] = r_22[k];
  lanes_2_4_8_8_vec b_66;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_66[k] = 0.0;
  lanes_2_4_8_8_vec r_23 = b_66;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 22)) + 0] = r_23[k];
  lanes_2_4_8_8_vec lane_v95 = (lane_v70 * lane_v84);
  lanes_2_4_8_8_vec lane_v96 = (((lane_v73 * lane_v95) - (lane_v59_2 * lane_v81)) / lane_v72);
  lanes_2_4_8_8_vec r_24 = (((lane_v63_2 * (lane_v66 * lane_v96)) * lane_v77) + ((lane_v58_2 * (lane_v66 * lane_v96)) * lane_v76));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 23)) + 0] = r_24[k];
  lanes_2_4_8_8_vec lane_v97 = ((lane_v88 * lane_v95) / lane_v72);
  lanes_2_4_8_8_vec r_25 = (-((lane_v97 * lane_v69) - lane_v89));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 24)) + 0] = r_25[k];
  lanes_2_4_8_8_vec lane_v98 = (((lane_v97 * lane_v59_2) * lane_v81) + lane_v94);
  lanes_2_4_8_8_vec r_26 = (-lane_v98);
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 25)) + 0] = r_26[k];
  lanes_2_4_8_8_vec lane_v99 = ((lane_v87 * lane_v73) / lane_v72);
  lanes_2_4_8_8_vec r_27 = (lane_v98 - ((((((lane_v87 * lane_v96) + (lane_v99 * lane_v95)) / lane_v72) * lane_v70) * lane_v84) + ((lane_v99 * lane_v70) * lane_v71)));
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 26)) + 0] = r_27[k];
  lanes_2_4_8_8_vec b_67;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_67[k] = 0.0;
  lanes_2_4_8_8_vec r_28 = b_67;
  for (long long k = 0; k < n; ++k) s5[(((((i + k) < 7 ? (i + k) : 7) * 28) + 27)) + 0] = r_28[k];
}
static inline __attribute__((always_inline)) void lanes_91(long long i, long long n, const double* physics, const double* s2, const double* s21, const double* s4, double* s6, const double* t16) {
  lanes_1_1_2_8_vec l;
  if (n == SCALY_WIDTH_1_1_2_8) l = *(const lanes_1_1_2_8_vec_mem*)(&t16[(i + 0)]);
  else for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l[k] = t16[(((i + k) < 27 ? (i + k) : 27) + 0)];
  lanes_1_1_2_8_vec lane_v0_6 = l;
  int64_t v17[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v17[k] = (7 * ((i + k) < 27 ? (i + k) : 27));
  double l_2s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_2s[k] = s4[(v17[k] + 0)];
  lanes_1_1_2_8_vec l_2 = *(const lanes_1_1_2_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_3s[k] = s2[(v17[k] + 0)];
  lanes_1_1_2_8_vec l_3 = *(const lanes_1_1_2_8_vec_mem*)l_3s;
  lanes_1_1_2_8_vec lane_v1_6 = (l_2 - l_3);
  double l_4s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_4s[k] = s4[(v17[k] + 1)];
  lanes_1_1_2_8_vec l_4 = *(const lanes_1_1_2_8_vec_mem*)l_4s;
  double l_5s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_5s[k] = s2[(v17[k] + 1)];
  lanes_1_1_2_8_vec l_5 = *(const lanes_1_1_2_8_vec_mem*)l_5s;
  lanes_1_1_2_8_vec lane_v2_6 = (l_4 - l_5);
  double l_6s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_6s[k] = s4[(v17[k] + 3)];
  lanes_1_1_2_8_vec l_6 = *(const lanes_1_1_2_8_vec_mem*)l_6s;
  lanes_1_1_2_8_vec lane_v16_5 = l_6;
  double l_7s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_7s[k] = s4[(v17[k] + 4)];
  lanes_1_1_2_8_vec l_7 = *(const lanes_1_1_2_8_vec_mem*)l_7s;
  lanes_1_1_2_8_vec lane_v17_5 = l_7;
  double l_8s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_8s[k] = s4[(v17[k] + 2)];
  lanes_1_1_2_8_vec l_8 = *(const lanes_1_1_2_8_vec_mem*)l_8s;
  lanes_1_1_2_8_vec lane_v20_5 = l_8;
  double l_9s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_9s[k] = physics[(0 + 0)];
  lanes_1_1_2_8_vec l_9 = *(const lanes_1_1_2_8_vec_mem*)l_9s;
  lanes_1_1_2_8_vec lane_v24_4 = l_9;
  double l_10s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_10s[k] = s4[(v17[k] + 5)];
  lanes_1_1_2_8_vec l_10 = *(const lanes_1_1_2_8_vec_mem*)l_10s;
  lanes_1_1_2_8_vec lane_v25_4 = l_10;
  double l_11s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_11s[k] = s21[0];
  lanes_1_1_2_8_vec l_11 = *(const lanes_1_1_2_8_vec_mem*)l_11s;
  lanes_1_1_2_8_vec lane_v28_4 = l_11;
  double l_12s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_12s[k] = s2[(v17[k] + 3)];
  lanes_1_1_2_8_vec l_12 = *(const lanes_1_1_2_8_vec_mem*)l_12s;
  lanes_1_1_2_8_vec lane_v34_4 = l_12;
  double l_13s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_13s[k] = s2[(v17[k] + 4)];
  lanes_1_1_2_8_vec l_13 = *(const lanes_1_1_2_8_vec_mem*)l_13s;
  lanes_1_1_2_8_vec lane_v35_4 = l_13;
  double l_14s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_14s[k] = s2[(v17[k] + 2)];
  lanes_1_1_2_8_vec l_14 = *(const lanes_1_1_2_8_vec_mem*)l_14s;
  lanes_1_1_2_8_vec lane_v38_4 = l_14;
  double l_15s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_15s[k] = s2[(v17[k] + 5)];
  lanes_1_1_2_8_vec l_15 = *(const lanes_1_1_2_8_vec_mem*)l_15s;
  lanes_1_1_2_8_vec lane_v42_4 = l_15;
  lanes_1_1_2_8_vec lane_v18_5 = lanes_1_1_2_8_vec_cos(lane_v17_5);
  lanes_1_1_2_8_vec lane_v19_5 = (lane_v16_5 * lane_v18_5);
  lanes_1_1_2_8_vec lane_v21_5 = lanes_1_1_2_8_vec_sin(lane_v20_5);
  lanes_1_1_2_8_vec lane_v22_5 = lanes_1_1_2_8_vec_sin(lane_v17_5);
  lanes_1_1_2_8_vec lane_v23_4 = (lane_v16_5 * lane_v22_5);
  lanes_1_1_2_8_vec lane_v26_4 = (lane_v17_5 - lane_v25_4);
  lanes_1_1_2_8_vec lane_v27_4 = lanes_1_1_2_8_vec_sin(lane_v26_4);
  lanes_1_1_2_8_vec lane_v29_4 = lanes_1_1_2_8_vec_cos(lane_v25_4);
  lanes_1_1_2_8_vec lane_v30_4 = (lane_v28_4 * lane_v29_4);
  lanes_1_1_2_8_vec lane_v31_4 = ((lane_v16_5 * lane_v27_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v32_4 = (lane_v23_4 - (lane_v24_4 * lane_v31_4));
  lanes_1_1_2_8_vec lane_v33_4 = lanes_1_1_2_8_vec_cos(lane_v20_5);
  lanes_1_1_2_8_vec lane_v36_4 = lanes_1_1_2_8_vec_cos(lane_v35_4);
  lanes_1_1_2_8_vec lane_v37_4 = (lane_v34_4 * lane_v36_4);
  lanes_1_1_2_8_vec lane_v39_4 = lanes_1_1_2_8_vec_sin(lane_v38_4);
  lanes_1_1_2_8_vec lane_v40_4 = lanes_1_1_2_8_vec_sin(lane_v35_4);
  lanes_1_1_2_8_vec lane_v41_4 = (lane_v34_4 * lane_v40_4);
  lanes_1_1_2_8_vec lane_v43_4 = (lane_v35_4 - lane_v42_4);
  lanes_1_1_2_8_vec lane_v44_4 = lanes_1_1_2_8_vec_sin(lane_v43_4);
  lanes_1_1_2_8_vec lane_v45_4 = lanes_1_1_2_8_vec_cos(lane_v42_4);
  lanes_1_1_2_8_vec lane_v46_4 = (lane_v28_4 * lane_v45_4);
  lanes_1_1_2_8_vec lane_v47_3 = ((lane_v34_4 * lane_v44_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v48_3 = (lane_v41_4 - (lane_v24_4 * lane_v47_3));
  lanes_1_1_2_8_vec lane_v49_3 = lanes_1_1_2_8_vec_cos(lane_v38_4);
  lanes_1_1_2_8_vec lane_v50_3 = (((lane_v19_5 * lane_v21_5) + (lane_v32_4 * lane_v33_4)) - ((lane_v37_4 * lane_v39_4) + (lane_v48_3 * lane_v49_3)));
  lanes_1_1_2_8_vec lane_v51_3 = ((lane_v19_5 * lane_v33_4) - (lane_v32_4 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v52_3 = ((lane_v37_4 * lane_v49_3) - (lane_v48_3 * lane_v39_4));
  lanes_1_1_2_8_vec lane_v53_3 = (lane_v51_3 - lane_v52_3);
  lanes_1_1_2_8_vec lane_v3_6 = lanes_1_1_2_8_vec_sqrt(((lane_v1_6 * lane_v1_6) + (lane_v2_6 * lane_v2_6)));
  lanes_1_1_2_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b[k] = 0.5;
  lanes_1_1_2_8_vec lane_v8_5 = (b / lane_v3_6);
  lanes_1_1_2_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_2[k] = 2.0;
  lanes_1_1_2_8_vec lane_v9_5 = (lane_v8_5 * (b_2 * lane_v1_6));
  lanes_1_1_2_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_3[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v4_6 = (lane_v3_6 - b_3);
  lanes_1_1_2_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_4[k] = 0.0025000000000000005;
  lanes_1_1_2_8_vec lane_v5_6 = lanes_1_1_2_8_vec_sqrt(((lane_v4_6 * lane_v4_6) + b_4));
  lanes_1_1_2_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_5[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v13_5 = (lane_v3_6 + b_5);
  lanes_1_1_2_8_vec lane_v14_5 = lanes_1_1_2_8_vec_sqrt((lane_v5_6 * lane_v13_5));
  lanes_1_1_2_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_6[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v15_5 = (lane_v14_5 / b_6);
  lanes_1_1_2_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_7[k] = 0.5;
  lanes_1_1_2_8_vec lane_v7_5 = (b_7 / lane_v5_6);
  lanes_1_1_2_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_8[k] = 2.0;
  lanes_1_1_2_8_vec lane_v10_5 = (lane_v7_5 * ((b_8 * lane_v4_6) * lane_v9_5));
  lanes_1_1_2_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_9[k] = 0.5;
  lanes_1_1_2_8_vec lane_v63_3 = (b_9 / lane_v14_5);
  lanes_1_1_2_8_vec lane_v64_3 = (lane_v63_3 * ((-(lane_v10_5 * lane_v13_5)) - (lane_v5_6 * lane_v9_5)));
  lanes_1_1_2_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_10[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v65_3 = (lane_v64_3 / b_10);
  lanes_1_1_2_8_vec lane_v54_3 = (((lane_v1_6 * lane_v50_3) - (lane_v2_6 * lane_v53_3)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v55_3 = (lane_v15_5 * lane_v54_3);
  lanes_1_1_2_8_vec lane_v61_3 = (lane_v55_3 * lane_v55_3);
  lanes_1_1_2_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_11[k] = 4.0;
  lanes_1_1_2_8_vec lane_v62_3 = (b_11 * (lane_v61_3 * lane_v55_3));
  lanes_1_1_2_8_vec lane_v66_2 = (((lane_v54_3 * lane_v9_5) - lane_v50_3) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v67_2 = ((lane_v65_3 * lane_v54_3) + (lane_v15_5 * lane_v66_2));
  lanes_1_1_2_8_vec lane_v6_6 = (lane_v4_6 / lane_v5_6);
  lanes_1_1_2_8_vec lane_v11_5 = (((lane_v6_6 * lane_v10_5) - lane_v9_5) / lane_v5_6);
  lanes_1_1_2_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_12[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_13[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec lane_v12_5 = (b_12 * lanes_1_1_2_8_vec_pow(lane_v5_6, b_13));
  lanes_1_1_2_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_14[k] = 4.0;
  lanes_1_1_2_8_vec lane_v56_3 = lanes_1_1_2_8_vec_sqrt((lanes_1_1_2_8_vec_pow(lane_v12_5, b_14) + lanes_1_1_2_8_vec_pow(lane_v55_3, b_14)));
  lanes_1_1_2_8_vec lane_v57_3 = lanes_1_1_2_8_vec_sqrt(lane_v56_3);
  lanes_1_1_2_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_15[k] = 0.5;
  lanes_1_1_2_8_vec lane_v58_3 = (b_15 / lane_v57_3);
  lanes_1_1_2_8_vec lane_v59_3 = (lane_v0_6 * lane_v6_6);
  lanes_1_1_2_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_16[k] = 0.5;
  lanes_1_1_2_8_vec lane_v60_3 = (b_16 / lane_v56_3);
  lanes_1_1_2_8_vec lane_v68_2 = (lane_v12_5 * lane_v12_5);
  lanes_1_1_2_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_17[k] = 4.0;
  lanes_1_1_2_8_vec lane_v69_2 = (b_17 * (lane_v68_2 * lane_v12_5));
  lanes_1_1_2_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_18[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_19[k] = -0.16449999999999998;
  lanes_1_1_2_8_vec lane_v70_2 = (b_18 * lanes_1_1_2_8_vec_pow(lane_v5_6, b_19));
  lanes_1_1_2_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_20[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v71_2 = (b_20 * (lane_v70_2 * lane_v10_5));
  lanes_1_1_2_8_vec lane_v72_2 = (lane_v60_3 * ((lane_v62_3 * lane_v67_2) - (lane_v69_2 * lane_v71_2)));
  lanes_1_1_2_8_vec lane_v73_2 = (lane_v59_3 * lane_v58_3);
  lanes_1_1_2_8_vec lane_v74_2 = (((((lane_v0_6 * lane_v11_5) * lane_v58_3) - (lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v72_2)) / lane_v57_3))) * lane_v60_3) - (lane_v73_2 * ((lane_v60_3 * lane_v72_2) / lane_v56_3)));
  lanes_1_1_2_8_vec lane_v75_2 = (lane_v73_2 * lane_v60_3);
  lanes_1_1_2_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_21[k] = 2.0;
  lanes_1_1_2_8_vec lane_v76_2 = (b_21 * lane_v55_3);
  lanes_1_1_2_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_22[k] = 4.0;
  lanes_1_1_2_8_vec lane_v77_2 = ((lane_v74_2 * lane_v62_3) + (lane_v75_2 * (b_22 * (((lane_v76_2 * lane_v67_2) * lane_v55_3) + (lane_v61_3 * lane_v67_2)))));
  lanes_1_1_2_8_vec lane_v78_2 = (lane_v75_2 * lane_v62_3);
  lanes_1_1_2_8_vec lane_v79_2 = ((lane_v77_2 * lane_v15_5) + (lane_v78_2 * lane_v65_3));
  lanes_1_1_2_8_vec lane_v80_2 = (lane_v78_2 * lane_v15_5);
  lanes_1_1_2_8_vec lane_v81_2 = (lane_v80_2 / lane_v3_6);
  lanes_1_1_2_8_vec lane_v82_2 = ((lane_v79_2 + (lane_v81_2 * lane_v9_5)) / lane_v3_6);
  lanes_1_1_2_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_23[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v83_2 = ((lane_v78_2 * lane_v54_3) / b_23);
  lanes_1_1_2_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_24[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v84_2 = (((((lane_v77_2 * lane_v54_3) + (lane_v78_2 * lane_v66_2)) / b_24) * lane_v63_3) - (lane_v83_2 * ((lane_v63_3 * lane_v64_3) / lane_v14_5)));
  lanes_1_1_2_8_vec lane_v85_2 = (lane_v83_2 * lane_v63_3);
  lanes_1_1_2_8_vec lane_v86_2 = ((lane_v80_2 * lane_v54_3) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v87_2 = (lane_v0_6 * (lane_v58_3 * lane_v72_2));
  lanes_1_1_2_8_vec lane_v88_2 = (lane_v0_6 * lane_v57_3);
  lanes_1_1_2_8_vec lane_v89_2 = (lane_v88_2 / lane_v5_6);
  lanes_1_1_2_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_25[k] = 2.0;
  lanes_1_1_2_8_vec lane_v90_2 = (((b_25 * lane_v12_5) * lane_v71_2) * lane_v12_5);
  lanes_1_1_2_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_26[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v91_2 = ((lane_v75_2 * lane_v69_2) * b_26);
  lanes_1_1_2_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_27[k] = -0.16449999999999998;
  lanes_1_1_2_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_28[k] = -1.1644999999999999;
  lanes_1_1_2_8_vec lane_v92_2 = (b_27 * lanes_1_1_2_8_vec_pow(lane_v5_6, b_28));
  lanes_1_1_2_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_29[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec lane_v93_2 = (lane_v91_2 * (b_29 * (lane_v92_2 * lane_v10_5)));
  lanes_1_1_2_8_vec lane_v94_2 = ((lane_v88_2 * lane_v6_6) / lane_v5_6);
  lanes_1_1_2_8_vec lane_v95_2 = (((lane_v85_2 * lane_v13_5) + (lane_v91_2 * lane_v70_2)) - lane_v94_2);
  lanes_1_1_2_8_vec lane_v96_2 = (lane_v95_2 * ((lane_v7_5 * lane_v10_5) / lane_v5_6));
  lanes_1_1_2_8_vec lane_v97_2 = (lane_v95_2 * lane_v7_5);
  lanes_1_1_2_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_30[k] = 4.0;
  lanes_1_1_2_8_vec b_31;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_31[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v98_2 = ((((((((lane_v84_2 * lane_v13_5) - (lane_v85_2 * lane_v9_5)) + (((((lane_v74_2 * lane_v69_2) + (lane_v75_2 * (b_30 * ((-lane_v90_2) - (lane_v68_2 * lane_v71_2))))) * b_31) * lane_v70_2) - lane_v93_2)) - ((((lane_v87_2 * lane_v6_6) + (lane_v88_2 * lane_v11_5)) + (lane_v94_2 * lane_v10_5)) / lane_v5_6)) * lane_v7_5) + lane_v96_2) * lane_v4_6) - (lane_v97_2 * lane_v9_5));
  lanes_1_1_2_8_vec lane_v99_2 = (((lane_v1_6 * lane_v53_3) + (lane_v2_6 * lane_v50_3)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v100 = ((lane_v0_6 * lane_v99_2) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v101 = ((((lane_v85_2 * lane_v5_6) - lane_v86_2) + ((lane_v89_2 + (lane_v97_2 * lane_v4_6)) + (lane_v97_2 * lane_v4_6))) - lane_v100);
  lanes_1_1_2_8_vec lane_v102 = (lane_v101 * ((lane_v8_5 * lane_v9_5) / lane_v3_6));
  lanes_1_1_2_8_vec lane_v103 = (((((((lane_v84_2 * lane_v5_6) - (lane_v85_2 * lane_v10_5)) - ((((lane_v79_2 * lane_v54_3) + (lane_v80_2 * lane_v66_2)) + (lane_v86_2 * lane_v9_5)) / lane_v3_6)) + ((((lane_v87_2 + (lane_v89_2 * lane_v10_5)) / lane_v5_6) + lane_v98_2) + lane_v98_2)) - (((lane_v0_6 * (((lane_v99_2 * lane_v9_5) - lane_v53_3) / lane_v3_6)) + (lane_v100 * lane_v9_5)) / lane_v3_6)) * lane_v8_5) + lane_v102);
  lanes_1_1_2_8_vec lane_v104 = (lane_v101 * lane_v8_5);
  lanes_1_1_2_8_vec lane_v105 = ((lane_v103 * lane_v1_6) - lane_v104);
  lanes_1_1_2_8_vec lane_v106 = (lane_v0_6 / lane_v3_6);
  lanes_1_1_2_8_vec lane_v107 = ((lane_v106 * lane_v9_5) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v108 = ((((lane_v82_2 * lane_v50_3) + lane_v105) + lane_v105) + (lane_v107 * lane_v53_3));
  lanes_1_1_2_8_vec r = (-lane_v108);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 0)) + 0] = r[k];
  lanes_1_1_2_8_vec lane_v109 = ((((lane_v103 * lane_v2_6) - (lane_v82_2 * lane_v53_3)) + (lane_v103 * lane_v2_6)) + (lane_v107 * lane_v50_3));
  lanes_1_1_2_8_vec r_2 = (-lane_v109);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 1)) + 0] = r_2[k];
  lanes_1_1_2_8_vec lane_v110 = (((lane_v107 * lane_v1_6) - lane_v106) - (lane_v82_2 * lane_v2_6));
  lanes_1_1_2_8_vec lane_v111 = (((lane_v82_2 * lane_v1_6) - lane_v81_2) + (lane_v107 * lane_v2_6));
  lanes_1_1_2_8_vec r_3 = ((((lane_v110 * lane_v48_3) - (lane_v111 * lane_v37_4)) * lane_v49_3) - (((-(lane_v111 * lane_v48_3)) - (lane_v110 * lane_v37_4)) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 2)) + 0] = r_3[k];
  lanes_1_1_2_8_vec lane_v112 = ((lane_v110 * lane_v39_4) - (lane_v111 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v113 = ((lane_v112 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v114 = ((-(lane_v111 * lane_v39_4)) - (lane_v110 * lane_v49_3));
  lanes_1_1_2_8_vec r_4 = (((lane_v112 * lane_v40_4) - (lane_v113 * lane_v44_4)) + (lane_v114 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 3)) + 0] = r_4[k];
  lanes_1_1_2_8_vec lane_v115 = lanes_1_1_2_8_vec_cos(lane_v43_4);
  lanes_1_1_2_8_vec lane_v116 = ((lane_v113 * lane_v34_4) * lane_v115);
  lanes_1_1_2_8_vec r_5 = ((((lane_v112 * lane_v34_4) * lane_v36_4) - lane_v116) - ((lane_v114 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 4)) + 0] = r_5[k];
  lanes_1_1_2_8_vec lane_v117 = lanes_1_1_2_8_vec_sin(lane_v42_4);
  lanes_1_1_2_8_vec r_6 = (lane_v116 - (((((lane_v112 * lane_v24_4) * lane_v47_3) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 5)) + 0] = r_6[k];
  lanes_1_1_2_8_vec b_32;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_32[k] = 0.0;
  lanes_1_1_2_8_vec r_7 = b_32;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 6)) + 0] = r_7[k];
  lanes_1_1_2_8_vec r_8 = lane_v108;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 7)) + 0] = r_8[k];
  lanes_1_1_2_8_vec r_9 = lane_v109;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 8)) + 0] = r_9[k];
  lanes_1_1_2_8_vec r_10 = ((((lane_v111 * lane_v19_5) - (lane_v110 * lane_v32_4)) * lane_v33_4) - (((lane_v111 * lane_v32_4) + (lane_v110 * lane_v19_5)) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 9)) + 0] = r_10[k];
  lanes_1_1_2_8_vec lane_v118 = ((lane_v111 * lane_v33_4) - (lane_v110 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v119 = ((lane_v118 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v120 = ((lane_v111 * lane_v21_5) + (lane_v110 * lane_v33_4));
  lanes_1_1_2_8_vec r_11 = (((lane_v118 * lane_v22_5) - (lane_v119 * lane_v27_4)) + (lane_v120 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 10)) + 0] = r_11[k];
  lanes_1_1_2_8_vec lane_v121 = lanes_1_1_2_8_vec_cos(lane_v26_4);
  lanes_1_1_2_8_vec lane_v122 = ((lane_v119 * lane_v16_5) * lane_v121);
  lanes_1_1_2_8_vec r_12 = ((((lane_v118 * lane_v16_5) * lane_v18_5) - lane_v122) - ((lane_v120 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 11)) + 0] = r_12[k];
  lanes_1_1_2_8_vec lane_v123 = lanes_1_1_2_8_vec_sin(lane_v25_4);
  lanes_1_1_2_8_vec r_13 = (lane_v122 - (((((lane_v118 * lane_v24_4) * lane_v31_4) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 12)) + 0] = r_13[k];
  lanes_1_1_2_8_vec b_33;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_33[k] = 0.0;
  lanes_1_1_2_8_vec r_14 = b_33;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 13)) + 0] = r_14[k];
  lanes_1_1_2_8_vec b_34;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_34[k] = 2.0;
  lanes_1_1_2_8_vec lane_v124 = (lane_v8_5 * (b_34 * lane_v2_6));
  lanes_1_1_2_8_vec b_35;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_35[k] = 2.0;
  lanes_1_1_2_8_vec lane_v125 = (lane_v7_5 * ((b_35 * lane_v4_6) * lane_v124));
  lanes_1_1_2_8_vec lane_v127 = (lane_v63_3 * ((-(lane_v125 * lane_v13_5)) - (lane_v5_6 * lane_v124)));
  lanes_1_1_2_8_vec b_36;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_36[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v128 = (lane_v127 / b_36);
  lanes_1_1_2_8_vec lane_v129 = ((lane_v53_3 + (lane_v54_3 * lane_v124)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v130 = ((lane_v128 * lane_v54_3) + (lane_v15_5 * lane_v129));
  lanes_1_1_2_8_vec lane_v126 = (((lane_v6_6 * lane_v125) - lane_v124) / lane_v5_6);
  lanes_1_1_2_8_vec b_37;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_37[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v131 = (b_37 * (lane_v70_2 * lane_v125));
  lanes_1_1_2_8_vec lane_v132 = (lane_v60_3 * ((lane_v62_3 * lane_v130) - (lane_v69_2 * lane_v131)));
  lanes_1_1_2_8_vec lane_v133 = (((((lane_v0_6 * lane_v126) * lane_v58_3) - (lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v132)) / lane_v57_3))) * lane_v60_3) - (lane_v73_2 * ((lane_v60_3 * lane_v132) / lane_v56_3)));
  lanes_1_1_2_8_vec b_38;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_38[k] = 4.0;
  lanes_1_1_2_8_vec lane_v134 = ((lane_v133 * lane_v62_3) + (lane_v75_2 * (b_38 * (((lane_v76_2 * lane_v130) * lane_v55_3) + (lane_v61_3 * lane_v130)))));
  lanes_1_1_2_8_vec lane_v135 = ((lane_v134 * lane_v15_5) + (lane_v78_2 * lane_v128));
  lanes_1_1_2_8_vec lane_v136 = ((lane_v135 + (lane_v81_2 * lane_v124)) / lane_v3_6);
  lanes_1_1_2_8_vec b_39;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_39[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v137 = (((((lane_v134 * lane_v54_3) + (lane_v78_2 * lane_v129)) / b_39) * lane_v63_3) - (lane_v83_2 * ((lane_v63_3 * lane_v127) / lane_v14_5)));
  lanes_1_1_2_8_vec lane_v138 = (lane_v0_6 * (lane_v58_3 * lane_v132));
  lanes_1_1_2_8_vec b_40;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_40[k] = 2.0;
  lanes_1_1_2_8_vec lane_v139 = (((b_40 * lane_v12_5) * lane_v131) * lane_v12_5);
  lanes_1_1_2_8_vec b_41;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_41[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec lane_v140 = (lane_v91_2 * (b_41 * (lane_v92_2 * lane_v125)));
  lanes_1_1_2_8_vec lane_v141 = (lane_v95_2 * ((lane_v7_5 * lane_v125) / lane_v5_6));
  lanes_1_1_2_8_vec b_42;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_42[k] = 4.0;
  lanes_1_1_2_8_vec b_43;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_43[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v142 = ((((((((lane_v137 * lane_v13_5) - (lane_v85_2 * lane_v124)) + (((((lane_v133 * lane_v69_2) + (lane_v75_2 * (b_42 * ((-lane_v139) - (lane_v68_2 * lane_v131))))) * b_43) * lane_v70_2) - lane_v140)) - ((((lane_v138 * lane_v6_6) + (lane_v88_2 * lane_v126)) + (lane_v94_2 * lane_v125)) / lane_v5_6)) * lane_v7_5) + lane_v141) * lane_v4_6) - (lane_v97_2 * lane_v124));
  lanes_1_1_2_8_vec lane_v143 = (lane_v101 * ((lane_v8_5 * lane_v124) / lane_v3_6));
  lanes_1_1_2_8_vec lane_v144 = (((((((lane_v137 * lane_v5_6) - (lane_v85_2 * lane_v125)) - ((((lane_v135 * lane_v54_3) + (lane_v80_2 * lane_v129)) + (lane_v86_2 * lane_v124)) / lane_v3_6)) + ((((lane_v138 + (lane_v89_2 * lane_v125)) / lane_v5_6) + lane_v142) + lane_v142)) - (((lane_v0_6 * (((lane_v99_2 * lane_v124) - lane_v50_3) / lane_v3_6)) + (lane_v100 * lane_v124)) / lane_v3_6)) * lane_v8_5) + lane_v143);
  lanes_1_1_2_8_vec lane_v145 = ((lane_v106 * lane_v124) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v146 = ((((lane_v136 * lane_v50_3) + (lane_v144 * lane_v1_6)) + (lane_v144 * lane_v1_6)) + (lane_v145 * lane_v53_3));
  lanes_1_1_2_8_vec r_15 = (-lane_v146);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 14)) + 0] = r_15[k];
  lanes_1_1_2_8_vec lane_v147 = ((lane_v144 * lane_v2_6) - lane_v104);
  lanes_1_1_2_8_vec lane_v148 = (((lane_v147 - (lane_v136 * lane_v53_3)) + lane_v147) + (lane_v145 * lane_v50_3));
  lanes_1_1_2_8_vec r_16 = (-lane_v148);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 15)) + 0] = r_16[k];
  lanes_1_1_2_8_vec lane_v149 = ((lane_v145 * lane_v1_6) - ((lane_v136 * lane_v2_6) - lane_v81_2));
  lanes_1_1_2_8_vec lane_v150 = ((lane_v136 * lane_v1_6) + ((lane_v145 * lane_v2_6) - lane_v106));
  lanes_1_1_2_8_vec r_17 = ((((lane_v149 * lane_v48_3) - (lane_v150 * lane_v37_4)) * lane_v49_3) - (((-(lane_v150 * lane_v48_3)) - (lane_v149 * lane_v37_4)) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 16)) + 0] = r_17[k];
  lanes_1_1_2_8_vec lane_v151 = ((lane_v149 * lane_v39_4) - (lane_v150 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v152 = ((lane_v151 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v153 = ((-(lane_v150 * lane_v39_4)) - (lane_v149 * lane_v49_3));
  lanes_1_1_2_8_vec r_18 = (((lane_v151 * lane_v40_4) - (lane_v152 * lane_v44_4)) + (lane_v153 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 17)) + 0] = r_18[k];
  lanes_1_1_2_8_vec lane_v154 = ((lane_v152 * lane_v34_4) * lane_v115);
  lanes_1_1_2_8_vec r_19 = ((((lane_v151 * lane_v34_4) * lane_v36_4) - lane_v154) - ((lane_v153 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 18)) + 0] = r_19[k];
  lanes_1_1_2_8_vec r_20 = (lane_v154 - (((((lane_v151 * lane_v24_4) * lane_v47_3) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 19)) + 0] = r_20[k];
  lanes_1_1_2_8_vec b_44;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_44[k] = 0.0;
  lanes_1_1_2_8_vec r_21 = b_44;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 20)) + 0] = r_21[k];
  lanes_1_1_2_8_vec r_22 = lane_v146;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 21)) + 0] = r_22[k];
  lanes_1_1_2_8_vec r_23 = lane_v148;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 22)) + 0] = r_23[k];
  lanes_1_1_2_8_vec r_24 = ((((lane_v150 * lane_v19_5) - (lane_v149 * lane_v32_4)) * lane_v33_4) - (((lane_v150 * lane_v32_4) + (lane_v149 * lane_v19_5)) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 23)) + 0] = r_24[k];
  lanes_1_1_2_8_vec lane_v155 = ((lane_v150 * lane_v33_4) - (lane_v149 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v156 = ((lane_v155 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v157 = ((lane_v150 * lane_v21_5) + (lane_v149 * lane_v33_4));
  lanes_1_1_2_8_vec r_25 = (((lane_v155 * lane_v22_5) - (lane_v156 * lane_v27_4)) + (lane_v157 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 24)) + 0] = r_25[k];
  lanes_1_1_2_8_vec lane_v158 = ((lane_v156 * lane_v16_5) * lane_v121);
  lanes_1_1_2_8_vec r_26 = ((((lane_v155 * lane_v16_5) * lane_v18_5) - lane_v158) - ((lane_v157 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 25)) + 0] = r_26[k];
  lanes_1_1_2_8_vec r_27 = (lane_v158 - (((((lane_v155 * lane_v24_4) * lane_v31_4) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 26)) + 0] = r_27[k];
  lanes_1_1_2_8_vec b_45;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_45[k] = 0.0;
  lanes_1_1_2_8_vec r_28 = b_45;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 27)) + 0] = r_28[k];
  lanes_1_1_2_8_vec lane_v159 = ((-(lane_v37_4 * lane_v39_4)) - (lane_v48_3 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v160 = (((lane_v2_6 * lane_v159) - (lane_v1_6 * lane_v52_3)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v161 = (lane_v15_5 * lane_v160);
  lanes_1_1_2_8_vec lane_v162 = (lane_v60_3 * (lane_v62_3 * lane_v161));
  lanes_1_1_2_8_vec lane_v163 = ((-((lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v162)) / lane_v57_3)) * lane_v60_3)) - (lane_v73_2 * ((lane_v60_3 * lane_v162) / lane_v56_3)));
  lanes_1_1_2_8_vec b_46;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_46[k] = 4.0;
  lanes_1_1_2_8_vec lane_v164 = ((lane_v163 * lane_v62_3) + (lane_v75_2 * (b_46 * (((lane_v76_2 * lane_v161) * lane_v55_3) + (lane_v61_3 * lane_v161)))));
  lanes_1_1_2_8_vec lane_v165 = ((lane_v164 * lane_v15_5) / lane_v3_6);
  lanes_1_1_2_8_vec b_47;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_47[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v166 = ((((lane_v164 * lane_v54_3) + (lane_v78_2 * lane_v160)) / b_47) * lane_v63_3);
  lanes_1_1_2_8_vec lane_v167 = (lane_v0_6 * (lane_v58_3 * lane_v162));
  lanes_1_1_2_8_vec b_48;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_48[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v168 = (((((lane_v166 * lane_v13_5) + (((lane_v163 * lane_v69_2) * b_48) * lane_v70_2)) - ((lane_v167 * lane_v6_6) / lane_v5_6)) * lane_v7_5) * lane_v4_6);
  lanes_1_1_2_8_vec lane_v169 = (((((lane_v166 * lane_v5_6) - ((((lane_v164 * lane_v15_5) * lane_v54_3) + (lane_v80_2 * lane_v160)) / lane_v3_6)) + (((lane_v167 / lane_v5_6) + lane_v168) + lane_v168)) - ((lane_v0_6 * (((-(lane_v1_6 * lane_v159)) - (lane_v2_6 * lane_v52_3)) / lane_v3_6)) / lane_v3_6)) * lane_v8_5);
  lanes_1_1_2_8_vec lane_v170 = (((((lane_v165 * lane_v50_3) - (lane_v81_2 * lane_v52_3)) + (lane_v169 * lane_v1_6)) + (lane_v169 * lane_v1_6)) - (lane_v106 * lane_v159));
  lanes_1_1_2_8_vec r_29 = (-lane_v170);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 28)) + 0] = r_29[k];
  lanes_1_1_2_8_vec lane_v171 = ((((lane_v169 * lane_v2_6) - ((lane_v165 * lane_v53_3) - (lane_v81_2 * lane_v159))) + (lane_v169 * lane_v2_6)) - (lane_v106 * lane_v52_3));
  lanes_1_1_2_8_vec r_30 = (-lane_v171);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 29)) + 0] = r_30[k];
  lanes_1_1_2_8_vec lane_v172 = (lane_v165 * lane_v2_6);
  lanes_1_1_2_8_vec lane_v173 = (lane_v165 * lane_v1_6);
  lanes_1_1_2_8_vec lane_v174 = ((lane_v106 * lane_v1_6) - (lane_v81_2 * lane_v2_6));
  lanes_1_1_2_8_vec lane_v175 = ((lane_v81_2 * lane_v1_6) + (lane_v106 * lane_v2_6));
  lanes_1_1_2_8_vec r_31 = (((((-(lane_v172 * lane_v48_3)) - (lane_v173 * lane_v37_4)) * lane_v49_3) - (((lane_v174 * lane_v48_3) - (lane_v175 * lane_v37_4)) * lane_v39_4)) - ((((lane_v172 * lane_v37_4) - (lane_v173 * lane_v48_3)) * lane_v39_4) + (((-(lane_v175 * lane_v48_3)) - (lane_v174 * lane_v37_4)) * lane_v49_3)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 30)) + 0] = r_31[k];
  lanes_1_1_2_8_vec lane_v176 = (((lane_v174 * lane_v49_3) - (lane_v172 * lane_v39_4)) - ((lane_v173 * lane_v49_3) - (lane_v175 * lane_v39_4)));
  lanes_1_1_2_8_vec lane_v177 = ((lane_v176 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v178 = ((-((lane_v173 * lane_v39_4) + (lane_v175 * lane_v49_3))) - ((-(lane_v172 * lane_v49_3)) - (lane_v174 * lane_v39_4)));
  lanes_1_1_2_8_vec r_32 = (((lane_v176 * lane_v40_4) - (lane_v177 * lane_v44_4)) + (lane_v178 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 31)) + 0] = r_32[k];
  lanes_1_1_2_8_vec lane_v179 = ((lane_v177 * lane_v34_4) * lane_v115);
  lanes_1_1_2_8_vec r_33 = ((((lane_v176 * lane_v34_4) * lane_v36_4) - lane_v179) - ((lane_v178 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 32)) + 0] = r_33[k];
  lanes_1_1_2_8_vec r_34 = (lane_v179 - (((((lane_v176 * lane_v24_4) * lane_v47_3) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 33)) + 0] = r_34[k];
  lanes_1_1_2_8_vec b_49;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_49[k] = 0.0;
  lanes_1_1_2_8_vec r_35 = b_49;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 34)) + 0] = r_35[k];
  lanes_1_1_2_8_vec r_36 = lane_v170;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 35)) + 0] = r_36[k];
  lanes_1_1_2_8_vec r_37 = lane_v171;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 36)) + 0] = r_37[k];
  lanes_1_1_2_8_vec r_38 = ((((lane_v173 * lane_v19_5) + (lane_v172 * lane_v32_4)) * lane_v33_4) - (((lane_v173 * lane_v32_4) - (lane_v172 * lane_v19_5)) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 37)) + 0] = r_38[k];
  lanes_1_1_2_8_vec lane_v180 = ((lane_v173 * lane_v33_4) + (lane_v172 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v181 = ((lane_v180 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v182 = ((lane_v173 * lane_v21_5) - (lane_v172 * lane_v33_4));
  lanes_1_1_2_8_vec r_39 = (((lane_v180 * lane_v22_5) - (lane_v181 * lane_v27_4)) + (lane_v182 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 38)) + 0] = r_39[k];
  lanes_1_1_2_8_vec lane_v183 = ((lane_v181 * lane_v16_5) * lane_v121);
  lanes_1_1_2_8_vec r_40 = ((((lane_v180 * lane_v16_5) * lane_v18_5) - lane_v183) - ((lane_v182 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 39)) + 0] = r_40[k];
  lanes_1_1_2_8_vec r_41 = (lane_v183 - (((((lane_v180 * lane_v24_4) * lane_v31_4) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 40)) + 0] = r_41[k];
  lanes_1_1_2_8_vec b_50;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_50[k] = 0.0;
  lanes_1_1_2_8_vec r_42 = b_50;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 41)) + 0] = r_42[k];
  lanes_1_1_2_8_vec lane_v184 = (lane_v44_4 / lane_v46_4);
  lanes_1_1_2_8_vec lane_v185 = (lane_v40_4 - (lane_v24_4 * lane_v184));
  lanes_1_1_2_8_vec lane_v186 = ((lane_v36_4 * lane_v49_3) - (lane_v185 * lane_v39_4));
  lanes_1_1_2_8_vec lane_v187 = ((lane_v36_4 * lane_v39_4) + (lane_v185 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v188 = (((lane_v2_6 * lane_v186) - (lane_v1_6 * lane_v187)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v189 = (lane_v15_5 * lane_v188);
  lanes_1_1_2_8_vec lane_v190 = (lane_v60_3 * (lane_v62_3 * lane_v189));
  lanes_1_1_2_8_vec lane_v191 = ((-((lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v190)) / lane_v57_3)) * lane_v60_3)) - (lane_v73_2 * ((lane_v60_3 * lane_v190) / lane_v56_3)));
  lanes_1_1_2_8_vec b_51;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_51[k] = 4.0;
  lanes_1_1_2_8_vec lane_v192 = ((lane_v191 * lane_v62_3) + (lane_v75_2 * (b_51 * (((lane_v76_2 * lane_v189) * lane_v55_3) + (lane_v61_3 * lane_v189)))));
  lanes_1_1_2_8_vec lane_v193 = ((lane_v192 * lane_v15_5) / lane_v3_6);
  lanes_1_1_2_8_vec b_52;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_52[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v194 = ((((lane_v192 * lane_v54_3) + (lane_v78_2 * lane_v188)) / b_52) * lane_v63_3);
  lanes_1_1_2_8_vec lane_v195 = (lane_v0_6 * (lane_v58_3 * lane_v190));
  lanes_1_1_2_8_vec b_53;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_53[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v196 = (((((lane_v194 * lane_v13_5) + (((lane_v191 * lane_v69_2) * b_53) * lane_v70_2)) - ((lane_v195 * lane_v6_6) / lane_v5_6)) * lane_v7_5) * lane_v4_6);
  lanes_1_1_2_8_vec lane_v197 = (((((lane_v194 * lane_v5_6) - ((((lane_v192 * lane_v15_5) * lane_v54_3) + (lane_v80_2 * lane_v188)) / lane_v3_6)) + (((lane_v195 / lane_v5_6) + lane_v196) + lane_v196)) - ((lane_v0_6 * (((-(lane_v1_6 * lane_v186)) - (lane_v2_6 * lane_v187)) / lane_v3_6)) / lane_v3_6)) * lane_v8_5);
  lanes_1_1_2_8_vec lane_v198 = (((((lane_v193 * lane_v50_3) - (lane_v81_2 * lane_v187)) + (lane_v197 * lane_v1_6)) + (lane_v197 * lane_v1_6)) - (lane_v106 * lane_v186));
  lanes_1_1_2_8_vec r_43 = (-lane_v198);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 42)) + 0] = r_43[k];
  lanes_1_1_2_8_vec lane_v199 = ((((lane_v197 * lane_v2_6) - ((lane_v193 * lane_v53_3) - (lane_v81_2 * lane_v186))) + (lane_v197 * lane_v2_6)) - (lane_v106 * lane_v187));
  lanes_1_1_2_8_vec r_44 = (-lane_v199);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 43)) + 0] = r_44[k];
  lanes_1_1_2_8_vec lane_v200 = (lane_v193 * lane_v2_6);
  lanes_1_1_2_8_vec lane_v201 = (lane_v193 * lane_v1_6);
  lanes_1_1_2_8_vec r_45 = (((((lane_v174 * lane_v185) - (lane_v200 * lane_v48_3)) - ((lane_v201 * lane_v37_4) + (lane_v175 * lane_v36_4))) * lane_v49_3) - (((-((lane_v201 * lane_v48_3) + (lane_v175 * lane_v185))) - ((lane_v174 * lane_v36_4) - (lane_v200 * lane_v37_4))) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 44)) + 0] = r_45[k];
  lanes_1_1_2_8_vec lane_v202 = ((-(lane_v200 * lane_v39_4)) - (lane_v201 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v203 = ((lane_v202 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v204 = ((lane_v200 * lane_v49_3) - (lane_v201 * lane_v39_4));
  lanes_1_1_2_8_vec r_46 = (((lane_v202 * lane_v40_4) - (lane_v203 * lane_v44_4)) + (lane_v204 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 45)) + 0] = r_46[k];
  lanes_1_1_2_8_vec lane_v205 = ((lane_v174 * lane_v39_4) - (lane_v175 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v206 = (lane_v205 * lane_v24_4);
  lanes_1_1_2_8_vec lane_v207 = (lane_v206 / lane_v46_4);
  lanes_1_1_2_8_vec lane_v208 = (((lane_v203 * lane_v34_4) + lane_v207) * lane_v115);
  lanes_1_1_2_8_vec lane_v209 = ((-(lane_v175 * lane_v39_4)) - (lane_v174 * lane_v49_3));
  lanes_1_1_2_8_vec r_47 = (((((lane_v202 * lane_v34_4) + lane_v205) * lane_v36_4) - lane_v208) - (((lane_v204 * lane_v34_4) + lane_v209) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 46)) + 0] = r_47[k];
  lanes_1_1_2_8_vec r_48 = (lane_v208 - ((((((lane_v202 * lane_v24_4) * lane_v47_3) + (lane_v206 * lane_v184)) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 47)) + 0] = r_48[k];
  lanes_1_1_2_8_vec b_54;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_54[k] = 0.0;
  lanes_1_1_2_8_vec r_49 = b_54;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 48)) + 0] = r_49[k];
  lanes_1_1_2_8_vec r_50 = lane_v198;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 49)) + 0] = r_50[k];
  lanes_1_1_2_8_vec r_51 = lane_v199;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 50)) + 0] = r_51[k];
  lanes_1_1_2_8_vec r_52 = ((((lane_v201 * lane_v19_5) + (lane_v200 * lane_v32_4)) * lane_v33_4) - (((lane_v201 * lane_v32_4) - (lane_v200 * lane_v19_5)) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 51)) + 0] = r_52[k];
  lanes_1_1_2_8_vec lane_v210 = ((lane_v201 * lane_v33_4) + (lane_v200 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v211 = ((lane_v210 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v212 = ((lane_v201 * lane_v21_5) - (lane_v200 * lane_v33_4));
  lanes_1_1_2_8_vec r_53 = (((lane_v210 * lane_v22_5) - (lane_v211 * lane_v27_4)) + (lane_v212 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 52)) + 0] = r_53[k];
  lanes_1_1_2_8_vec lane_v213 = ((lane_v211 * lane_v16_5) * lane_v121);
  lanes_1_1_2_8_vec r_54 = ((((lane_v210 * lane_v16_5) * lane_v18_5) - lane_v213) - ((lane_v212 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 53)) + 0] = r_54[k];
  lanes_1_1_2_8_vec r_55 = (lane_v213 - (((((lane_v210 * lane_v24_4) * lane_v31_4) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 54)) + 0] = r_55[k];
  lanes_1_1_2_8_vec b_55;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_55[k] = 0.0;
  lanes_1_1_2_8_vec r_56 = b_55;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 55)) + 0] = r_56[k];
  lanes_1_1_2_8_vec lane_v214 = ((lane_v34_4 * lane_v115) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v215 = (lane_v37_4 - (lane_v24_4 * lane_v214));
  lanes_1_1_2_8_vec lane_v216 = ((-(lane_v41_4 * lane_v49_3)) - (lane_v215 * lane_v39_4));
  lanes_1_1_2_8_vec lane_v217 = ((lane_v215 * lane_v49_3) - (lane_v41_4 * lane_v39_4));
  lanes_1_1_2_8_vec lane_v218 = (((lane_v2_6 * lane_v216) - (lane_v1_6 * lane_v217)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v219 = (lane_v15_5 * lane_v218);
  lanes_1_1_2_8_vec lane_v220 = (lane_v60_3 * (lane_v62_3 * lane_v219));
  lanes_1_1_2_8_vec lane_v221 = ((-((lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v220)) / lane_v57_3)) * lane_v60_3)) - (lane_v73_2 * ((lane_v60_3 * lane_v220) / lane_v56_3)));
  lanes_1_1_2_8_vec b_56;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_56[k] = 4.0;
  lanes_1_1_2_8_vec lane_v222 = ((lane_v221 * lane_v62_3) + (lane_v75_2 * (b_56 * (((lane_v76_2 * lane_v219) * lane_v55_3) + (lane_v61_3 * lane_v219)))));
  lanes_1_1_2_8_vec lane_v223 = ((lane_v222 * lane_v15_5) / lane_v3_6);
  lanes_1_1_2_8_vec b_57;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_57[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v224 = ((((lane_v222 * lane_v54_3) + (lane_v78_2 * lane_v218)) / b_57) * lane_v63_3);
  lanes_1_1_2_8_vec lane_v225 = (lane_v0_6 * (lane_v58_3 * lane_v220));
  lanes_1_1_2_8_vec b_58;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_58[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v226 = (((((lane_v224 * lane_v13_5) + (((lane_v221 * lane_v69_2) * b_58) * lane_v70_2)) - ((lane_v225 * lane_v6_6) / lane_v5_6)) * lane_v7_5) * lane_v4_6);
  lanes_1_1_2_8_vec lane_v227 = (((((lane_v224 * lane_v5_6) - ((((lane_v222 * lane_v15_5) * lane_v54_3) + (lane_v80_2 * lane_v218)) / lane_v3_6)) + (((lane_v225 / lane_v5_6) + lane_v226) + lane_v226)) - ((lane_v0_6 * (((-(lane_v1_6 * lane_v216)) - (lane_v2_6 * lane_v217)) / lane_v3_6)) / lane_v3_6)) * lane_v8_5);
  lanes_1_1_2_8_vec lane_v228 = (((((lane_v223 * lane_v50_3) - (lane_v81_2 * lane_v217)) + (lane_v227 * lane_v1_6)) + (lane_v227 * lane_v1_6)) - (lane_v106 * lane_v216));
  lanes_1_1_2_8_vec r_57 = (-lane_v228);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 56)) + 0] = r_57[k];
  lanes_1_1_2_8_vec lane_v229 = ((((lane_v227 * lane_v2_6) - ((lane_v223 * lane_v53_3) - (lane_v81_2 * lane_v216))) + (lane_v227 * lane_v2_6)) - (lane_v106 * lane_v217));
  lanes_1_1_2_8_vec r_58 = (-lane_v229);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 57)) + 0] = r_58[k];
  lanes_1_1_2_8_vec lane_v230 = (lane_v223 * lane_v2_6);
  lanes_1_1_2_8_vec lane_v231 = (lane_v223 * lane_v1_6);
  lanes_1_1_2_8_vec r_59 = (((((lane_v174 * lane_v215) - (lane_v230 * lane_v48_3)) - ((lane_v231 * lane_v37_4) - (lane_v175 * lane_v41_4))) * lane_v49_3) - (((-((lane_v231 * lane_v48_3) + (lane_v175 * lane_v215))) - ((-(lane_v230 * lane_v37_4)) - (lane_v174 * lane_v41_4))) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 58)) + 0] = r_59[k];
  lanes_1_1_2_8_vec lane_v232 = ((-(lane_v230 * lane_v39_4)) - (lane_v231 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v233 = ((lane_v232 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v234 = ((lane_v230 * lane_v49_3) - (lane_v231 * lane_v39_4));
  lanes_1_1_2_8_vec r_60 = ((((lane_v232 * lane_v40_4) + (lane_v205 * lane_v36_4)) - ((lane_v233 * lane_v44_4) + (lane_v207 * lane_v115))) + ((lane_v234 * lane_v36_4) - (lane_v209 * lane_v40_4)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 59)) + 0] = r_60[k];
  lanes_1_1_2_8_vec lane_v235 = ((lane_v207 * lane_v34_4) * lane_v44_4);
  lanes_1_1_2_8_vec lane_v236 = (((lane_v233 * lane_v34_4) * lane_v115) - lane_v235);
  lanes_1_1_2_8_vec r_61 = (((((lane_v232 * lane_v34_4) * lane_v36_4) - ((lane_v205 * lane_v34_4) * lane_v40_4)) - lane_v236) - (((lane_v234 * lane_v34_4) * lane_v40_4) + ((lane_v209 * lane_v34_4) * lane_v36_4)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 60)) + 0] = r_61[k];
  lanes_1_1_2_8_vec r_62 = (lane_v236 - ((((((lane_v232 * lane_v24_4) * lane_v47_3) + (lane_v206 * lane_v214)) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 61)) + 0] = r_62[k];
  lanes_1_1_2_8_vec b_59;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_59[k] = 0.0;
  lanes_1_1_2_8_vec r_63 = b_59;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 62)) + 0] = r_63[k];
  lanes_1_1_2_8_vec r_64 = lane_v228;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 63)) + 0] = r_64[k];
  lanes_1_1_2_8_vec r_65 = lane_v229;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 64)) + 0] = r_65[k];
  lanes_1_1_2_8_vec r_66 = ((((lane_v231 * lane_v19_5) + (lane_v230 * lane_v32_4)) * lane_v33_4) - (((lane_v231 * lane_v32_4) - (lane_v230 * lane_v19_5)) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 65)) + 0] = r_66[k];
  lanes_1_1_2_8_vec lane_v237 = ((lane_v231 * lane_v33_4) + (lane_v230 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v238 = ((lane_v237 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v239 = ((lane_v231 * lane_v21_5) - (lane_v230 * lane_v33_4));
  lanes_1_1_2_8_vec r_67 = (((lane_v237 * lane_v22_5) - (lane_v238 * lane_v27_4)) + (lane_v239 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 66)) + 0] = r_67[k];
  lanes_1_1_2_8_vec lane_v240 = ((lane_v238 * lane_v16_5) * lane_v121);
  lanes_1_1_2_8_vec r_68 = ((((lane_v237 * lane_v16_5) * lane_v18_5) - lane_v240) - ((lane_v239 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 67)) + 0] = r_68[k];
  lanes_1_1_2_8_vec r_69 = (lane_v240 - (((((lane_v237 * lane_v24_4) * lane_v31_4) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 68)) + 0] = r_69[k];
  lanes_1_1_2_8_vec b_60;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_60[k] = 0.0;
  lanes_1_1_2_8_vec r_70 = b_60;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 69)) + 0] = r_70[k];
  lanes_1_1_2_8_vec lane_v241 = (lane_v28_4 * lane_v117);
  lanes_1_1_2_8_vec lane_v242 = (((lane_v47_3 * lane_v241) - (lane_v34_4 * lane_v115)) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v243 = (lane_v24_4 * lane_v242);
  lanes_1_1_2_8_vec lane_v244 = (lane_v243 * lane_v49_3);
  lanes_1_1_2_8_vec lane_v245 = (lane_v243 * lane_v39_4);
  lanes_1_1_2_8_vec lane_v246 = (((lane_v1_6 * lane_v244) + (lane_v2_6 * lane_v245)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v247 = (lane_v15_5 * lane_v246);
  lanes_1_1_2_8_vec lane_v248 = (lane_v60_3 * (lane_v62_3 * lane_v247));
  lanes_1_1_2_8_vec lane_v249 = ((-((lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v248)) / lane_v57_3)) * lane_v60_3)) - (lane_v73_2 * ((lane_v60_3 * lane_v248) / lane_v56_3)));
  lanes_1_1_2_8_vec b_61;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_61[k] = 4.0;
  lanes_1_1_2_8_vec lane_v250 = ((lane_v249 * lane_v62_3) + (lane_v75_2 * (b_61 * (((lane_v76_2 * lane_v247) * lane_v55_3) + (lane_v61_3 * lane_v247)))));
  lanes_1_1_2_8_vec lane_v251 = ((lane_v250 * lane_v15_5) / lane_v3_6);
  lanes_1_1_2_8_vec b_62;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_62[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v252 = ((((lane_v250 * lane_v54_3) + (lane_v78_2 * lane_v246)) / b_62) * lane_v63_3);
  lanes_1_1_2_8_vec lane_v253 = (lane_v0_6 * (lane_v58_3 * lane_v248));
  lanes_1_1_2_8_vec b_63;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_63[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v254 = (((((lane_v252 * lane_v13_5) + (((lane_v249 * lane_v69_2) * b_63) * lane_v70_2)) - ((lane_v253 * lane_v6_6) / lane_v5_6)) * lane_v7_5) * lane_v4_6);
  lanes_1_1_2_8_vec lane_v255 = (((((lane_v252 * lane_v5_6) - ((((lane_v250 * lane_v15_5) * lane_v54_3) + (lane_v80_2 * lane_v246)) / lane_v3_6)) + (((lane_v253 / lane_v5_6) + lane_v254) + lane_v254)) - ((lane_v0_6 * (((lane_v2_6 * lane_v244) - (lane_v1_6 * lane_v245)) / lane_v3_6)) / lane_v3_6)) * lane_v8_5);
  lanes_1_1_2_8_vec lane_v256 = (((((lane_v251 * lane_v50_3) + (lane_v81_2 * lane_v244)) + (lane_v255 * lane_v1_6)) + (lane_v255 * lane_v1_6)) - (lane_v106 * lane_v245));
  lanes_1_1_2_8_vec r_71 = (-lane_v256);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 70)) + 0] = r_71[k];
  lanes_1_1_2_8_vec lane_v257 = ((((lane_v255 * lane_v2_6) - ((lane_v251 * lane_v53_3) - (lane_v81_2 * lane_v245))) + (lane_v255 * lane_v2_6)) + (lane_v106 * lane_v244));
  lanes_1_1_2_8_vec r_72 = (-lane_v257);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 71)) + 0] = r_72[k];
  lanes_1_1_2_8_vec lane_v258 = (lane_v251 * lane_v2_6);
  lanes_1_1_2_8_vec lane_v259 = (lane_v251 * lane_v1_6);
  lanes_1_1_2_8_vec r_73 = (((((-(lane_v258 * lane_v48_3)) - (lane_v174 * lane_v243)) - (lane_v259 * lane_v37_4)) * lane_v49_3) - (((lane_v258 * lane_v37_4) - ((lane_v259 * lane_v48_3) - (lane_v175 * lane_v243))) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 72)) + 0] = r_73[k];
  lanes_1_1_2_8_vec lane_v260 = ((-(lane_v258 * lane_v39_4)) - (lane_v259 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v261 = (((lane_v260 * lane_v24_4) + (lane_v207 * lane_v241)) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v262 = ((lane_v258 * lane_v49_3) - (lane_v259 * lane_v39_4));
  lanes_1_1_2_8_vec r_74 = (((lane_v260 * lane_v40_4) - ((lane_v261 * lane_v44_4) - (lane_v207 * lane_v115))) + (lane_v262 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 73)) + 0] = r_74[k];
  lanes_1_1_2_8_vec lane_v263 = (((lane_v261 * lane_v34_4) * lane_v115) + lane_v235);
  lanes_1_1_2_8_vec r_75 = ((((lane_v260 * lane_v34_4) * lane_v36_4) - lane_v263) - ((lane_v262 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 74)) + 0] = r_75[k];
  lanes_1_1_2_8_vec lane_v264 = ((lane_v206 * lane_v47_3) / lane_v46_4);
  lanes_1_1_2_8_vec r_76 = (lane_v263 - ((((((((lane_v260 * lane_v24_4) * lane_v47_3) + (lane_v206 * lane_v242)) + (lane_v264 * lane_v241)) / lane_v46_4) * lane_v28_4) * lane_v117) + ((lane_v264 * lane_v28_4) * lane_v45_4)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 75)) + 0] = r_76[k];
  lanes_1_1_2_8_vec b_64;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_64[k] = 0.0;
  lanes_1_1_2_8_vec r_77 = b_64;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 76)) + 0] = r_77[k];
  lanes_1_1_2_8_vec r_78 = lane_v256;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 77)) + 0] = r_78[k];
  lanes_1_1_2_8_vec r_79 = lane_v257;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 78)) + 0] = r_79[k];
  lanes_1_1_2_8_vec r_80 = ((((lane_v259 * lane_v19_5) + (lane_v258 * lane_v32_4)) * lane_v33_4) - (((lane_v259 * lane_v32_4) - (lane_v258 * lane_v19_5)) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 79)) + 0] = r_80[k];
  lanes_1_1_2_8_vec lane_v265 = ((lane_v259 * lane_v33_4) + (lane_v258 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v266 = ((lane_v265 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v267 = ((lane_v259 * lane_v21_5) - (lane_v258 * lane_v33_4));
  lanes_1_1_2_8_vec r_81 = (((lane_v265 * lane_v22_5) - (lane_v266 * lane_v27_4)) + (lane_v267 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 80)) + 0] = r_81[k];
  lanes_1_1_2_8_vec lane_v268 = ((lane_v266 * lane_v16_5) * lane_v121);
  lanes_1_1_2_8_vec r_82 = ((((lane_v265 * lane_v16_5) * lane_v18_5) - lane_v268) - ((lane_v267 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 81)) + 0] = r_82[k];
  lanes_1_1_2_8_vec r_83 = (lane_v268 - (((((lane_v265 * lane_v24_4) * lane_v31_4) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 82)) + 0] = r_83[k];
  lanes_1_1_2_8_vec b_65;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_65[k] = 0.0;
  lanes_1_1_2_8_vec r_84 = b_65;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 83)) + 0] = r_84[k];
  lanes_1_1_2_8_vec lane_v270 = (lane_v63_3 * ((lane_v10_5 * lane_v13_5) + (lane_v5_6 * lane_v9_5)));
  lanes_1_1_2_8_vec b_66;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_66[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v271 = (lane_v270 / b_66);
  lanes_1_1_2_8_vec lane_v272 = ((lane_v50_3 - (lane_v54_3 * lane_v9_5)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v273 = ((lane_v271 * lane_v54_3) + (lane_v15_5 * lane_v272));
  lanes_1_1_2_8_vec lane_v269 = ((lane_v9_5 - (lane_v6_6 * lane_v10_5)) / lane_v5_6);
  lanes_1_1_2_8_vec lane_v274 = (lane_v60_3 * ((lane_v69_2 * lane_v71_2) + (lane_v62_3 * lane_v273)));
  lanes_1_1_2_8_vec lane_v275 = (((((lane_v0_6 * lane_v269) * lane_v58_3) - (lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v274)) / lane_v57_3))) * lane_v60_3) - (lane_v73_2 * ((lane_v60_3 * lane_v274) / lane_v56_3)));
  lanes_1_1_2_8_vec b_67;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_67[k] = 4.0;
  lanes_1_1_2_8_vec lane_v276 = ((lane_v275 * lane_v62_3) + (lane_v75_2 * (b_67 * (((lane_v76_2 * lane_v273) * lane_v55_3) + (lane_v61_3 * lane_v273)))));
  lanes_1_1_2_8_vec lane_v277 = ((lane_v276 * lane_v15_5) + (lane_v78_2 * lane_v271));
  lanes_1_1_2_8_vec lane_v278 = ((lane_v277 - (lane_v81_2 * lane_v9_5)) / lane_v3_6);
  lanes_1_1_2_8_vec b_68;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_68[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v279 = (((((lane_v276 * lane_v54_3) + (lane_v78_2 * lane_v272)) / b_68) * lane_v63_3) - (lane_v83_2 * ((lane_v63_3 * lane_v270) / lane_v14_5)));
  lanes_1_1_2_8_vec lane_v280 = (lane_v0_6 * (lane_v58_3 * lane_v274));
  lanes_1_1_2_8_vec b_69;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_69[k] = 4.0;
  lanes_1_1_2_8_vec b_70;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_70[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v281 = ((((((((lane_v279 * lane_v13_5) + (lane_v85_2 * lane_v9_5)) + (((((lane_v275 * lane_v69_2) + (lane_v75_2 * (b_69 * (lane_v90_2 + (lane_v68_2 * lane_v71_2))))) * b_70) * lane_v70_2) + lane_v93_2)) - ((((lane_v280 * lane_v6_6) + (lane_v88_2 * lane_v269)) - (lane_v94_2 * lane_v10_5)) / lane_v5_6)) * lane_v7_5) - lane_v96_2) * lane_v4_6) + (lane_v97_2 * lane_v9_5));
  lanes_1_1_2_8_vec lane_v282 = (((((((lane_v279 * lane_v5_6) + (lane_v85_2 * lane_v10_5)) - ((((lane_v277 * lane_v54_3) + (lane_v80_2 * lane_v272)) - (lane_v86_2 * lane_v9_5)) / lane_v3_6)) + ((((lane_v280 - (lane_v89_2 * lane_v10_5)) / lane_v5_6) + lane_v281) + lane_v281)) - (((lane_v0_6 * ((lane_v53_3 - (lane_v99_2 * lane_v9_5)) / lane_v3_6)) - (lane_v100 * lane_v9_5)) / lane_v3_6)) * lane_v8_5) - lane_v102);
  lanes_1_1_2_8_vec lane_v283 = ((lane_v282 * lane_v1_6) + lane_v104);
  lanes_1_1_2_8_vec lane_v284 = ((((lane_v278 * lane_v50_3) + lane_v283) + lane_v283) - (lane_v107 * lane_v53_3));
  lanes_1_1_2_8_vec r_85 = (-lane_v284);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 84)) + 0] = r_85[k];
  lanes_1_1_2_8_vec lane_v285 = ((((lane_v282 * lane_v2_6) - (lane_v278 * lane_v53_3)) + (lane_v282 * lane_v2_6)) - (lane_v107 * lane_v50_3));
  lanes_1_1_2_8_vec r_86 = (-lane_v285);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 85)) + 0] = r_86[k];
  lanes_1_1_2_8_vec lane_v286 = ((lane_v106 - (lane_v107 * lane_v1_6)) - (lane_v278 * lane_v2_6));
  lanes_1_1_2_8_vec lane_v287 = (((lane_v278 * lane_v1_6) + lane_v81_2) - (lane_v107 * lane_v2_6));
  lanes_1_1_2_8_vec r_87 = ((((lane_v286 * lane_v48_3) - (lane_v287 * lane_v37_4)) * lane_v49_3) - (((-(lane_v287 * lane_v48_3)) - (lane_v286 * lane_v37_4)) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 86)) + 0] = r_87[k];
  lanes_1_1_2_8_vec lane_v288 = ((lane_v286 * lane_v39_4) - (lane_v287 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v289 = ((lane_v288 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v290 = ((-(lane_v287 * lane_v39_4)) - (lane_v286 * lane_v49_3));
  lanes_1_1_2_8_vec r_88 = (((lane_v288 * lane_v40_4) - (lane_v289 * lane_v44_4)) + (lane_v290 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 87)) + 0] = r_88[k];
  lanes_1_1_2_8_vec lane_v291 = ((lane_v289 * lane_v34_4) * lane_v115);
  lanes_1_1_2_8_vec r_89 = ((((lane_v288 * lane_v34_4) * lane_v36_4) - lane_v291) - ((lane_v290 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 88)) + 0] = r_89[k];
  lanes_1_1_2_8_vec r_90 = (lane_v291 - (((((lane_v288 * lane_v24_4) * lane_v47_3) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 89)) + 0] = r_90[k];
  lanes_1_1_2_8_vec b_71;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_71[k] = 0.0;
  lanes_1_1_2_8_vec r_91 = b_71;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 90)) + 0] = r_91[k];
  lanes_1_1_2_8_vec r_92 = lane_v284;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 91)) + 0] = r_92[k];
  lanes_1_1_2_8_vec r_93 = lane_v285;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 92)) + 0] = r_93[k];
  lanes_1_1_2_8_vec r_94 = ((((lane_v287 * lane_v19_5) - (lane_v286 * lane_v32_4)) * lane_v33_4) - (((lane_v287 * lane_v32_4) + (lane_v286 * lane_v19_5)) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 93)) + 0] = r_94[k];
  lanes_1_1_2_8_vec lane_v292 = ((lane_v287 * lane_v33_4) - (lane_v286 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v293 = ((lane_v292 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v294 = ((lane_v287 * lane_v21_5) + (lane_v286 * lane_v33_4));
  lanes_1_1_2_8_vec r_95 = (((lane_v292 * lane_v22_5) - (lane_v293 * lane_v27_4)) + (lane_v294 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 94)) + 0] = r_95[k];
  lanes_1_1_2_8_vec lane_v295 = ((lane_v293 * lane_v16_5) * lane_v121);
  lanes_1_1_2_8_vec r_96 = ((((lane_v292 * lane_v16_5) * lane_v18_5) - lane_v295) - ((lane_v294 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 95)) + 0] = r_96[k];
  lanes_1_1_2_8_vec r_97 = (lane_v295 - (((((lane_v292 * lane_v24_4) * lane_v31_4) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 96)) + 0] = r_97[k];
  lanes_1_1_2_8_vec b_72;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_72[k] = 0.0;
  lanes_1_1_2_8_vec r_98 = b_72;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 97)) + 0] = r_98[k];
  lanes_1_1_2_8_vec lane_v297 = (lane_v63_3 * ((lane_v125 * lane_v13_5) + (lane_v5_6 * lane_v124)));
  lanes_1_1_2_8_vec b_73;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_73[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v298 = (lane_v297 / b_73);
  lanes_1_1_2_8_vec lane_v299 = (((-lane_v53_3) - (lane_v54_3 * lane_v124)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v300 = ((lane_v298 * lane_v54_3) + (lane_v15_5 * lane_v299));
  lanes_1_1_2_8_vec lane_v296 = ((lane_v124 - (lane_v6_6 * lane_v125)) / lane_v5_6);
  lanes_1_1_2_8_vec lane_v301 = (lane_v60_3 * ((lane_v69_2 * lane_v131) + (lane_v62_3 * lane_v300)));
  lanes_1_1_2_8_vec lane_v302 = (((((lane_v0_6 * lane_v296) * lane_v58_3) - (lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v301)) / lane_v57_3))) * lane_v60_3) - (lane_v73_2 * ((lane_v60_3 * lane_v301) / lane_v56_3)));
  lanes_1_1_2_8_vec b_74;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_74[k] = 4.0;
  lanes_1_1_2_8_vec lane_v303 = ((lane_v302 * lane_v62_3) + (lane_v75_2 * (b_74 * (((lane_v76_2 * lane_v300) * lane_v55_3) + (lane_v61_3 * lane_v300)))));
  lanes_1_1_2_8_vec lane_v304 = ((lane_v303 * lane_v15_5) + (lane_v78_2 * lane_v298));
  lanes_1_1_2_8_vec lane_v305 = ((lane_v304 - (lane_v81_2 * lane_v124)) / lane_v3_6);
  lanes_1_1_2_8_vec b_75;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_75[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v306 = (((((lane_v303 * lane_v54_3) + (lane_v78_2 * lane_v299)) / b_75) * lane_v63_3) - (lane_v83_2 * ((lane_v63_3 * lane_v297) / lane_v14_5)));
  lanes_1_1_2_8_vec lane_v307 = (lane_v0_6 * (lane_v58_3 * lane_v301));
  lanes_1_1_2_8_vec b_76;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_76[k] = 4.0;
  lanes_1_1_2_8_vec b_77;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_77[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v308 = ((((((((lane_v306 * lane_v13_5) + (lane_v85_2 * lane_v124)) + (((((lane_v302 * lane_v69_2) + (lane_v75_2 * (b_76 * (lane_v139 + (lane_v68_2 * lane_v131))))) * b_77) * lane_v70_2) + lane_v140)) - ((((lane_v307 * lane_v6_6) + (lane_v88_2 * lane_v296)) - (lane_v94_2 * lane_v125)) / lane_v5_6)) * lane_v7_5) - lane_v141) * lane_v4_6) + (lane_v97_2 * lane_v124));
  lanes_1_1_2_8_vec lane_v309 = (((((((lane_v306 * lane_v5_6) + (lane_v85_2 * lane_v125)) - ((((lane_v304 * lane_v54_3) + (lane_v80_2 * lane_v299)) - (lane_v86_2 * lane_v124)) / lane_v3_6)) + ((((lane_v307 - (lane_v89_2 * lane_v125)) / lane_v5_6) + lane_v308) + lane_v308)) - (((lane_v0_6 * ((lane_v50_3 - (lane_v99_2 * lane_v124)) / lane_v3_6)) - (lane_v100 * lane_v124)) / lane_v3_6)) * lane_v8_5) - lane_v143);
  lanes_1_1_2_8_vec lane_v310 = ((((lane_v305 * lane_v50_3) + (lane_v309 * lane_v1_6)) + (lane_v309 * lane_v1_6)) - (lane_v145 * lane_v53_3));
  lanes_1_1_2_8_vec r_99 = (-lane_v310);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 98)) + 0] = r_99[k];
  lanes_1_1_2_8_vec lane_v311 = ((lane_v309 * lane_v2_6) + lane_v104);
  lanes_1_1_2_8_vec lane_v312 = (((lane_v311 - (lane_v305 * lane_v53_3)) + lane_v311) - (lane_v145 * lane_v50_3));
  lanes_1_1_2_8_vec r_100 = (-lane_v312);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 99)) + 0] = r_100[k];
  lanes_1_1_2_8_vec lane_v313 = ((-(lane_v145 * lane_v1_6)) - ((lane_v305 * lane_v2_6) + lane_v81_2));
  lanes_1_1_2_8_vec lane_v314 = ((lane_v305 * lane_v1_6) + (lane_v106 - (lane_v145 * lane_v2_6)));
  lanes_1_1_2_8_vec r_101 = ((((lane_v313 * lane_v48_3) - (lane_v314 * lane_v37_4)) * lane_v49_3) - (((-(lane_v314 * lane_v48_3)) - (lane_v313 * lane_v37_4)) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 100)) + 0] = r_101[k];
  lanes_1_1_2_8_vec lane_v315 = ((lane_v313 * lane_v39_4) - (lane_v314 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v316 = ((lane_v315 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v317 = ((-(lane_v314 * lane_v39_4)) - (lane_v313 * lane_v49_3));
  lanes_1_1_2_8_vec r_102 = (((lane_v315 * lane_v40_4) - (lane_v316 * lane_v44_4)) + (lane_v317 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 101)) + 0] = r_102[k];
  lanes_1_1_2_8_vec lane_v318 = ((lane_v316 * lane_v34_4) * lane_v115);
  lanes_1_1_2_8_vec r_103 = ((((lane_v315 * lane_v34_4) * lane_v36_4) - lane_v318) - ((lane_v317 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 102)) + 0] = r_103[k];
  lanes_1_1_2_8_vec r_104 = (lane_v318 - (((((lane_v315 * lane_v24_4) * lane_v47_3) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 103)) + 0] = r_104[k];
  lanes_1_1_2_8_vec b_78;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_78[k] = 0.0;
  lanes_1_1_2_8_vec r_105 = b_78;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 104)) + 0] = r_105[k];
  lanes_1_1_2_8_vec r_106 = lane_v310;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 105)) + 0] = r_106[k];
  lanes_1_1_2_8_vec r_107 = lane_v312;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 106)) + 0] = r_107[k];
  lanes_1_1_2_8_vec r_108 = ((((lane_v314 * lane_v19_5) - (lane_v313 * lane_v32_4)) * lane_v33_4) - (((lane_v314 * lane_v32_4) + (lane_v313 * lane_v19_5)) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 107)) + 0] = r_108[k];
  lanes_1_1_2_8_vec lane_v319 = ((lane_v314 * lane_v33_4) - (lane_v313 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v320 = ((lane_v319 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v321 = ((lane_v314 * lane_v21_5) + (lane_v313 * lane_v33_4));
  lanes_1_1_2_8_vec r_109 = (((lane_v319 * lane_v22_5) - (lane_v320 * lane_v27_4)) + (lane_v321 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 108)) + 0] = r_109[k];
  lanes_1_1_2_8_vec lane_v322 = ((lane_v320 * lane_v16_5) * lane_v121);
  lanes_1_1_2_8_vec r_110 = ((((lane_v319 * lane_v16_5) * lane_v18_5) - lane_v322) - ((lane_v321 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 109)) + 0] = r_110[k];
  lanes_1_1_2_8_vec r_111 = (lane_v322 - (((((lane_v319 * lane_v24_4) * lane_v31_4) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 110)) + 0] = r_111[k];
  lanes_1_1_2_8_vec b_79;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_79[k] = 0.0;
  lanes_1_1_2_8_vec r_112 = b_79;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 111)) + 0] = r_112[k];
  lanes_1_1_2_8_vec lane_v323 = ((-(lane_v19_5 * lane_v21_5)) - (lane_v32_4 * lane_v33_4));
  lanes_1_1_2_8_vec lane_v324 = (((lane_v1_6 * lane_v51_3) - (lane_v2_6 * lane_v323)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v325 = (lane_v15_5 * lane_v324);
  lanes_1_1_2_8_vec lane_v326 = (lane_v60_3 * (lane_v62_3 * lane_v325));
  lanes_1_1_2_8_vec lane_v327 = ((-((lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v326)) / lane_v57_3)) * lane_v60_3)) - (lane_v73_2 * ((lane_v60_3 * lane_v326) / lane_v56_3)));
  lanes_1_1_2_8_vec b_80;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_80[k] = 4.0;
  lanes_1_1_2_8_vec lane_v328 = ((lane_v327 * lane_v62_3) + (lane_v75_2 * (b_80 * (((lane_v76_2 * lane_v325) * lane_v55_3) + (lane_v61_3 * lane_v325)))));
  lanes_1_1_2_8_vec lane_v329 = ((lane_v328 * lane_v15_5) / lane_v3_6);
  lanes_1_1_2_8_vec b_81;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_81[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v330 = ((((lane_v328 * lane_v54_3) + (lane_v78_2 * lane_v324)) / b_81) * lane_v63_3);
  lanes_1_1_2_8_vec lane_v331 = (lane_v0_6 * (lane_v58_3 * lane_v326));
  lanes_1_1_2_8_vec b_82;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_82[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v332 = (((((lane_v330 * lane_v13_5) + (((lane_v327 * lane_v69_2) * b_82) * lane_v70_2)) - ((lane_v331 * lane_v6_6) / lane_v5_6)) * lane_v7_5) * lane_v4_6);
  lanes_1_1_2_8_vec lane_v333 = (((((lane_v330 * lane_v5_6) - ((((lane_v328 * lane_v15_5) * lane_v54_3) + (lane_v80_2 * lane_v324)) / lane_v3_6)) + (((lane_v331 / lane_v5_6) + lane_v332) + lane_v332)) - ((lane_v0_6 * (((lane_v1_6 * lane_v323) + (lane_v2_6 * lane_v51_3)) / lane_v3_6)) / lane_v3_6)) * lane_v8_5);
  lanes_1_1_2_8_vec lane_v334 = (((((lane_v329 * lane_v50_3) + (lane_v81_2 * lane_v51_3)) + (lane_v333 * lane_v1_6)) + (lane_v333 * lane_v1_6)) + (lane_v106 * lane_v323));
  lanes_1_1_2_8_vec r_113 = (-lane_v334);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 112)) + 0] = r_113[k];
  lanes_1_1_2_8_vec lane_v335 = ((((lane_v333 * lane_v2_6) - ((lane_v329 * lane_v53_3) + (lane_v81_2 * lane_v323))) + (lane_v333 * lane_v2_6)) + (lane_v106 * lane_v51_3));
  lanes_1_1_2_8_vec r_114 = (-lane_v335);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 113)) + 0] = r_114[k];
  lanes_1_1_2_8_vec lane_v336 = (lane_v329 * lane_v2_6);
  lanes_1_1_2_8_vec lane_v337 = (lane_v329 * lane_v1_6);
  lanes_1_1_2_8_vec r_115 = ((((-(lane_v336 * lane_v48_3)) - (lane_v337 * lane_v37_4)) * lane_v49_3) - (((lane_v336 * lane_v37_4) - (lane_v337 * lane_v48_3)) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 114)) + 0] = r_115[k];
  lanes_1_1_2_8_vec lane_v338 = ((-(lane_v336 * lane_v39_4)) - (lane_v337 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v339 = ((lane_v338 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v340 = ((lane_v336 * lane_v49_3) - (lane_v337 * lane_v39_4));
  lanes_1_1_2_8_vec r_116 = (((lane_v338 * lane_v40_4) - (lane_v339 * lane_v44_4)) + (lane_v340 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 115)) + 0] = r_116[k];
  lanes_1_1_2_8_vec lane_v341 = ((lane_v339 * lane_v34_4) * lane_v115);
  lanes_1_1_2_8_vec r_117 = ((((lane_v338 * lane_v34_4) * lane_v36_4) - lane_v341) - ((lane_v340 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 116)) + 0] = r_117[k];
  lanes_1_1_2_8_vec r_118 = (lane_v341 - (((((lane_v338 * lane_v24_4) * lane_v47_3) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 117)) + 0] = r_118[k];
  lanes_1_1_2_8_vec b_83;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_83[k] = 0.0;
  lanes_1_1_2_8_vec r_119 = b_83;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 118)) + 0] = r_119[k];
  lanes_1_1_2_8_vec r_120 = lane_v334;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 119)) + 0] = r_120[k];
  lanes_1_1_2_8_vec r_121 = lane_v335;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 120)) + 0] = r_121[k];
  lanes_1_1_2_8_vec r_122 = (((((lane_v337 * lane_v19_5) + (lane_v336 * lane_v32_4)) * lane_v33_4) - (((lane_v175 * lane_v19_5) - (lane_v174 * lane_v32_4)) * lane_v21_5)) - ((((lane_v337 * lane_v32_4) - (lane_v336 * lane_v19_5)) * lane_v21_5) + (((lane_v175 * lane_v32_4) + (lane_v174 * lane_v19_5)) * lane_v33_4)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 121)) + 0] = r_122[k];
  lanes_1_1_2_8_vec lane_v342 = (((lane_v337 * lane_v33_4) - (lane_v175 * lane_v21_5)) - ((lane_v174 * lane_v33_4) - (lane_v336 * lane_v21_5)));
  lanes_1_1_2_8_vec lane_v343 = ((lane_v342 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v344 = (((lane_v337 * lane_v21_5) + (lane_v175 * lane_v33_4)) + ((-(lane_v336 * lane_v33_4)) - (lane_v174 * lane_v21_5)));
  lanes_1_1_2_8_vec r_123 = (((lane_v342 * lane_v22_5) - (lane_v343 * lane_v27_4)) + (lane_v344 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 122)) + 0] = r_123[k];
  lanes_1_1_2_8_vec lane_v345 = ((lane_v343 * lane_v16_5) * lane_v121);
  lanes_1_1_2_8_vec r_124 = ((((lane_v342 * lane_v16_5) * lane_v18_5) - lane_v345) - ((lane_v344 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 123)) + 0] = r_124[k];
  lanes_1_1_2_8_vec r_125 = (lane_v345 - (((((lane_v342 * lane_v24_4) * lane_v31_4) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 124)) + 0] = r_125[k];
  lanes_1_1_2_8_vec b_84;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_84[k] = 0.0;
  lanes_1_1_2_8_vec r_126 = b_84;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 125)) + 0] = r_126[k];
  lanes_1_1_2_8_vec lane_v346 = (lane_v27_4 / lane_v30_4);
  lanes_1_1_2_8_vec lane_v347 = (lane_v22_5 - (lane_v24_4 * lane_v346));
  lanes_1_1_2_8_vec lane_v348 = ((lane_v18_5 * lane_v21_5) + (lane_v347 * lane_v33_4));
  lanes_1_1_2_8_vec lane_v349 = ((lane_v18_5 * lane_v33_4) - (lane_v347 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v350 = (((lane_v1_6 * lane_v348) - (lane_v2_6 * lane_v349)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v351 = (lane_v15_5 * lane_v350);
  lanes_1_1_2_8_vec lane_v352 = (lane_v60_3 * (lane_v62_3 * lane_v351));
  lanes_1_1_2_8_vec lane_v353 = ((-((lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v352)) / lane_v57_3)) * lane_v60_3)) - (lane_v73_2 * ((lane_v60_3 * lane_v352) / lane_v56_3)));
  lanes_1_1_2_8_vec b_85;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_85[k] = 4.0;
  lanes_1_1_2_8_vec lane_v354 = ((lane_v353 * lane_v62_3) + (lane_v75_2 * (b_85 * (((lane_v76_2 * lane_v351) * lane_v55_3) + (lane_v61_3 * lane_v351)))));
  lanes_1_1_2_8_vec lane_v355 = ((lane_v354 * lane_v15_5) / lane_v3_6);
  lanes_1_1_2_8_vec b_86;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_86[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v356 = ((((lane_v354 * lane_v54_3) + (lane_v78_2 * lane_v350)) / b_86) * lane_v63_3);
  lanes_1_1_2_8_vec lane_v357 = (lane_v0_6 * (lane_v58_3 * lane_v352));
  lanes_1_1_2_8_vec b_87;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_87[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v358 = (((((lane_v356 * lane_v13_5) + (((lane_v353 * lane_v69_2) * b_87) * lane_v70_2)) - ((lane_v357 * lane_v6_6) / lane_v5_6)) * lane_v7_5) * lane_v4_6);
  lanes_1_1_2_8_vec lane_v359 = (((((lane_v356 * lane_v5_6) - ((((lane_v354 * lane_v15_5) * lane_v54_3) + (lane_v80_2 * lane_v350)) / lane_v3_6)) + (((lane_v357 / lane_v5_6) + lane_v358) + lane_v358)) - ((lane_v0_6 * (((lane_v1_6 * lane_v349) + (lane_v2_6 * lane_v348)) / lane_v3_6)) / lane_v3_6)) * lane_v8_5);
  lanes_1_1_2_8_vec lane_v360 = (((((lane_v355 * lane_v50_3) + (lane_v81_2 * lane_v348)) + (lane_v359 * lane_v1_6)) + (lane_v359 * lane_v1_6)) + (lane_v106 * lane_v349));
  lanes_1_1_2_8_vec r_127 = (-lane_v360);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 126)) + 0] = r_127[k];
  lanes_1_1_2_8_vec lane_v361 = ((((lane_v359 * lane_v2_6) - ((lane_v355 * lane_v53_3) + (lane_v81_2 * lane_v349))) + (lane_v359 * lane_v2_6)) + (lane_v106 * lane_v348));
  lanes_1_1_2_8_vec r_128 = (-lane_v361);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 127)) + 0] = r_128[k];
  lanes_1_1_2_8_vec lane_v362 = (lane_v355 * lane_v2_6);
  lanes_1_1_2_8_vec lane_v363 = (lane_v355 * lane_v1_6);
  lanes_1_1_2_8_vec r_129 = ((((-(lane_v362 * lane_v48_3)) - (lane_v363 * lane_v37_4)) * lane_v49_3) - (((lane_v362 * lane_v37_4) - (lane_v363 * lane_v48_3)) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 128)) + 0] = r_129[k];
  lanes_1_1_2_8_vec lane_v364 = ((-(lane_v362 * lane_v39_4)) - (lane_v363 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v365 = ((lane_v364 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v366 = ((lane_v362 * lane_v49_3) - (lane_v363 * lane_v39_4));
  lanes_1_1_2_8_vec r_130 = (((lane_v364 * lane_v40_4) - (lane_v365 * lane_v44_4)) + (lane_v366 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 129)) + 0] = r_130[k];
  lanes_1_1_2_8_vec lane_v367 = ((lane_v365 * lane_v34_4) * lane_v115);
  lanes_1_1_2_8_vec r_131 = ((((lane_v364 * lane_v34_4) * lane_v36_4) - lane_v367) - ((lane_v366 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 130)) + 0] = r_131[k];
  lanes_1_1_2_8_vec r_132 = (lane_v367 - (((((lane_v364 * lane_v24_4) * lane_v47_3) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 131)) + 0] = r_132[k];
  lanes_1_1_2_8_vec b_88;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_88[k] = 0.0;
  lanes_1_1_2_8_vec r_133 = b_88;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 132)) + 0] = r_133[k];
  lanes_1_1_2_8_vec r_134 = lane_v360;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 133)) + 0] = r_134[k];
  lanes_1_1_2_8_vec r_135 = lane_v361;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 134)) + 0] = r_135[k];
  lanes_1_1_2_8_vec r_136 = (((((lane_v363 * lane_v19_5) + (lane_v175 * lane_v18_5)) - ((lane_v174 * lane_v347) - (lane_v362 * lane_v32_4))) * lane_v33_4) - ((((lane_v363 * lane_v32_4) + (lane_v175 * lane_v347)) + ((lane_v174 * lane_v18_5) - (lane_v362 * lane_v19_5))) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 135)) + 0] = r_136[k];
  lanes_1_1_2_8_vec lane_v368 = ((lane_v363 * lane_v33_4) + (lane_v362 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v369 = ((lane_v368 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v370 = ((lane_v363 * lane_v21_5) - (lane_v362 * lane_v33_4));
  lanes_1_1_2_8_vec r_137 = (((lane_v368 * lane_v22_5) - (lane_v369 * lane_v27_4)) + (lane_v370 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 136)) + 0] = r_137[k];
  lanes_1_1_2_8_vec lane_v371 = ((lane_v175 * lane_v33_4) - (lane_v174 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v372 = (lane_v371 * lane_v24_4);
  lanes_1_1_2_8_vec lane_v373 = (lane_v372 / lane_v30_4);
  lanes_1_1_2_8_vec lane_v374 = (((lane_v369 * lane_v16_5) + lane_v373) * lane_v121);
  lanes_1_1_2_8_vec lane_v375 = ((lane_v175 * lane_v21_5) + (lane_v174 * lane_v33_4));
  lanes_1_1_2_8_vec r_138 = (((((lane_v368 * lane_v16_5) + lane_v371) * lane_v18_5) - lane_v374) - (((lane_v370 * lane_v16_5) + lane_v375) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 137)) + 0] = r_138[k];
  lanes_1_1_2_8_vec r_139 = (lane_v374 - ((((((lane_v368 * lane_v24_4) * lane_v31_4) + (lane_v372 * lane_v346)) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 138)) + 0] = r_139[k];
  lanes_1_1_2_8_vec b_89;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_89[k] = 0.0;
  lanes_1_1_2_8_vec r_140 = b_89;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 139)) + 0] = r_140[k];
  lanes_1_1_2_8_vec lane_v376 = ((lane_v16_5 * lane_v121) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v377 = (lane_v19_5 - (lane_v24_4 * lane_v376));
  lanes_1_1_2_8_vec lane_v378 = ((lane_v377 * lane_v33_4) - (lane_v23_4 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v379 = ((-(lane_v23_4 * lane_v33_4)) - (lane_v377 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v380 = (((lane_v1_6 * lane_v378) - (lane_v2_6 * lane_v379)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v381 = (lane_v15_5 * lane_v380);
  lanes_1_1_2_8_vec lane_v382 = (lane_v60_3 * (lane_v62_3 * lane_v381));
  lanes_1_1_2_8_vec lane_v383 = ((-((lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v382)) / lane_v57_3)) * lane_v60_3)) - (lane_v73_2 * ((lane_v60_3 * lane_v382) / lane_v56_3)));
  lanes_1_1_2_8_vec b_90;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_90[k] = 4.0;
  lanes_1_1_2_8_vec lane_v384 = ((lane_v383 * lane_v62_3) + (lane_v75_2 * (b_90 * (((lane_v76_2 * lane_v381) * lane_v55_3) + (lane_v61_3 * lane_v381)))));
  lanes_1_1_2_8_vec lane_v385 = ((lane_v384 * lane_v15_5) / lane_v3_6);
  lanes_1_1_2_8_vec b_91;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_91[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v386 = ((((lane_v384 * lane_v54_3) + (lane_v78_2 * lane_v380)) / b_91) * lane_v63_3);
  lanes_1_1_2_8_vec lane_v387 = (lane_v0_6 * (lane_v58_3 * lane_v382));
  lanes_1_1_2_8_vec b_92;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_92[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v388 = (((((lane_v386 * lane_v13_5) + (((lane_v383 * lane_v69_2) * b_92) * lane_v70_2)) - ((lane_v387 * lane_v6_6) / lane_v5_6)) * lane_v7_5) * lane_v4_6);
  lanes_1_1_2_8_vec lane_v389 = (((((lane_v386 * lane_v5_6) - ((((lane_v384 * lane_v15_5) * lane_v54_3) + (lane_v80_2 * lane_v380)) / lane_v3_6)) + (((lane_v387 / lane_v5_6) + lane_v388) + lane_v388)) - ((lane_v0_6 * (((lane_v1_6 * lane_v379) + (lane_v2_6 * lane_v378)) / lane_v3_6)) / lane_v3_6)) * lane_v8_5);
  lanes_1_1_2_8_vec lane_v390 = (((((lane_v385 * lane_v50_3) + (lane_v81_2 * lane_v378)) + (lane_v389 * lane_v1_6)) + (lane_v389 * lane_v1_6)) + (lane_v106 * lane_v379));
  lanes_1_1_2_8_vec r_141 = (-lane_v390);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 140)) + 0] = r_141[k];
  lanes_1_1_2_8_vec lane_v391 = ((((lane_v389 * lane_v2_6) - ((lane_v385 * lane_v53_3) + (lane_v81_2 * lane_v379))) + (lane_v389 * lane_v2_6)) + (lane_v106 * lane_v378));
  lanes_1_1_2_8_vec r_142 = (-lane_v391);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 141)) + 0] = r_142[k];
  lanes_1_1_2_8_vec lane_v392 = (lane_v385 * lane_v2_6);
  lanes_1_1_2_8_vec lane_v393 = (lane_v385 * lane_v1_6);
  lanes_1_1_2_8_vec r_143 = ((((-(lane_v392 * lane_v48_3)) - (lane_v393 * lane_v37_4)) * lane_v49_3) - (((lane_v392 * lane_v37_4) - (lane_v393 * lane_v48_3)) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 142)) + 0] = r_143[k];
  lanes_1_1_2_8_vec lane_v394 = ((-(lane_v392 * lane_v39_4)) - (lane_v393 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v395 = ((lane_v394 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v396 = ((lane_v392 * lane_v49_3) - (lane_v393 * lane_v39_4));
  lanes_1_1_2_8_vec r_144 = (((lane_v394 * lane_v40_4) - (lane_v395 * lane_v44_4)) + (lane_v396 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 143)) + 0] = r_144[k];
  lanes_1_1_2_8_vec lane_v397 = ((lane_v395 * lane_v34_4) * lane_v115);
  lanes_1_1_2_8_vec r_145 = ((((lane_v394 * lane_v34_4) * lane_v36_4) - lane_v397) - ((lane_v396 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 144)) + 0] = r_145[k];
  lanes_1_1_2_8_vec r_146 = (lane_v397 - (((((lane_v394 * lane_v24_4) * lane_v47_3) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 145)) + 0] = r_146[k];
  lanes_1_1_2_8_vec b_93;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_93[k] = 0.0;
  lanes_1_1_2_8_vec r_147 = b_93;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 146)) + 0] = r_147[k];
  lanes_1_1_2_8_vec r_148 = lane_v390;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 147)) + 0] = r_148[k];
  lanes_1_1_2_8_vec r_149 = lane_v391;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 148)) + 0] = r_149[k];
  lanes_1_1_2_8_vec r_150 = (((((lane_v393 * lane_v19_5) - (lane_v175 * lane_v23_4)) - ((lane_v174 * lane_v377) - (lane_v392 * lane_v32_4))) * lane_v33_4) - ((((lane_v393 * lane_v32_4) + (lane_v175 * lane_v377)) + ((-(lane_v392 * lane_v19_5)) - (lane_v174 * lane_v23_4))) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 149)) + 0] = r_150[k];
  lanes_1_1_2_8_vec lane_v398 = ((lane_v393 * lane_v33_4) + (lane_v392 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v399 = ((lane_v398 * lane_v24_4) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v400 = ((lane_v393 * lane_v21_5) - (lane_v392 * lane_v33_4));
  lanes_1_1_2_8_vec r_151 = ((((lane_v398 * lane_v22_5) + (lane_v371 * lane_v18_5)) - ((lane_v399 * lane_v27_4) + (lane_v373 * lane_v121))) + ((lane_v400 * lane_v18_5) - (lane_v375 * lane_v22_5)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 150)) + 0] = r_151[k];
  lanes_1_1_2_8_vec lane_v401 = ((lane_v373 * lane_v16_5) * lane_v27_4);
  lanes_1_1_2_8_vec lane_v402 = (((lane_v399 * lane_v16_5) * lane_v121) - lane_v401);
  lanes_1_1_2_8_vec r_152 = (((((lane_v398 * lane_v16_5) * lane_v18_5) - ((lane_v371 * lane_v16_5) * lane_v22_5)) - lane_v402) - (((lane_v400 * lane_v16_5) * lane_v22_5) + ((lane_v375 * lane_v16_5) * lane_v18_5)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 151)) + 0] = r_152[k];
  lanes_1_1_2_8_vec r_153 = (lane_v402 - ((((((lane_v398 * lane_v24_4) * lane_v31_4) + (lane_v372 * lane_v376)) / lane_v30_4) * lane_v28_4) * lane_v123));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 152)) + 0] = r_153[k];
  lanes_1_1_2_8_vec b_94;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_94[k] = 0.0;
  lanes_1_1_2_8_vec r_154 = b_94;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 153)) + 0] = r_154[k];
  lanes_1_1_2_8_vec lane_v403 = (lane_v28_4 * lane_v123);
  lanes_1_1_2_8_vec lane_v404 = (((lane_v31_4 * lane_v403) - (lane_v16_5 * lane_v121)) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v405 = (lane_v24_4 * lane_v404);
  lanes_1_1_2_8_vec lane_v406 = (lane_v405 * lane_v33_4);
  lanes_1_1_2_8_vec lane_v407 = (lane_v405 * lane_v21_5);
  lanes_1_1_2_8_vec lane_v408 = (((-(lane_v1_6 * lane_v406)) - (lane_v2_6 * lane_v407)) / lane_v3_6);
  lanes_1_1_2_8_vec lane_v409 = (lane_v15_5 * lane_v408);
  lanes_1_1_2_8_vec lane_v410 = (lane_v60_3 * (lane_v62_3 * lane_v409));
  lanes_1_1_2_8_vec lane_v411 = ((-((lane_v59_3 * ((lane_v58_3 * (lane_v58_3 * lane_v410)) / lane_v57_3)) * lane_v60_3)) - (lane_v73_2 * ((lane_v60_3 * lane_v410) / lane_v56_3)));
  lanes_1_1_2_8_vec b_95;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_95[k] = 4.0;
  lanes_1_1_2_8_vec lane_v412 = ((lane_v411 * lane_v62_3) + (lane_v75_2 * (b_95 * (((lane_v76_2 * lane_v409) * lane_v55_3) + (lane_v61_3 * lane_v409)))));
  lanes_1_1_2_8_vec lane_v413 = ((lane_v412 * lane_v15_5) / lane_v3_6);
  lanes_1_1_2_8_vec b_96;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_96[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec lane_v414 = ((((lane_v412 * lane_v54_3) + (lane_v78_2 * lane_v408)) / b_96) * lane_v63_3);
  lanes_1_1_2_8_vec lane_v415 = (lane_v0_6 * (lane_v58_3 * lane_v410));
  lanes_1_1_2_8_vec b_97;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_97[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec lane_v416 = (((((lane_v414 * lane_v13_5) + (((lane_v411 * lane_v69_2) * b_97) * lane_v70_2)) - ((lane_v415 * lane_v6_6) / lane_v5_6)) * lane_v7_5) * lane_v4_6);
  lanes_1_1_2_8_vec lane_v417 = (((((lane_v414 * lane_v5_6) - ((((lane_v412 * lane_v15_5) * lane_v54_3) + (lane_v80_2 * lane_v408)) / lane_v3_6)) + (((lane_v415 / lane_v5_6) + lane_v416) + lane_v416)) - ((lane_v0_6 * (((lane_v1_6 * lane_v407) - (lane_v2_6 * lane_v406)) / lane_v3_6)) / lane_v3_6)) * lane_v8_5);
  lanes_1_1_2_8_vec lane_v418 = (((((lane_v413 * lane_v50_3) - (lane_v81_2 * lane_v406)) + (lane_v417 * lane_v1_6)) + (lane_v417 * lane_v1_6)) + (lane_v106 * lane_v407));
  lanes_1_1_2_8_vec r_155 = (-lane_v418);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 154)) + 0] = r_155[k];
  lanes_1_1_2_8_vec lane_v419 = ((((lane_v417 * lane_v2_6) - ((lane_v413 * lane_v53_3) + (lane_v81_2 * lane_v407))) + (lane_v417 * lane_v2_6)) - (lane_v106 * lane_v406));
  lanes_1_1_2_8_vec r_156 = (-lane_v419);
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 155)) + 0] = r_156[k];
  lanes_1_1_2_8_vec lane_v420 = (lane_v413 * lane_v2_6);
  lanes_1_1_2_8_vec lane_v421 = (lane_v413 * lane_v1_6);
  lanes_1_1_2_8_vec r_157 = ((((-(lane_v420 * lane_v48_3)) - (lane_v421 * lane_v37_4)) * lane_v49_3) - (((lane_v420 * lane_v37_4) - (lane_v421 * lane_v48_3)) * lane_v39_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 156)) + 0] = r_157[k];
  lanes_1_1_2_8_vec lane_v422 = ((-(lane_v420 * lane_v39_4)) - (lane_v421 * lane_v49_3));
  lanes_1_1_2_8_vec lane_v423 = ((lane_v422 * lane_v24_4) / lane_v46_4);
  lanes_1_1_2_8_vec lane_v424 = ((lane_v420 * lane_v49_3) - (lane_v421 * lane_v39_4));
  lanes_1_1_2_8_vec r_158 = (((lane_v422 * lane_v40_4) - (lane_v423 * lane_v44_4)) + (lane_v424 * lane_v36_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 157)) + 0] = r_158[k];
  lanes_1_1_2_8_vec lane_v425 = ((lane_v423 * lane_v34_4) * lane_v115);
  lanes_1_1_2_8_vec r_159 = ((((lane_v422 * lane_v34_4) * lane_v36_4) - lane_v425) - ((lane_v424 * lane_v34_4) * lane_v40_4));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 158)) + 0] = r_159[k];
  lanes_1_1_2_8_vec r_160 = (lane_v425 - (((((lane_v422 * lane_v24_4) * lane_v47_3) / lane_v46_4) * lane_v28_4) * lane_v117));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 159)) + 0] = r_160[k];
  lanes_1_1_2_8_vec b_98;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_98[k] = 0.0;
  lanes_1_1_2_8_vec r_161 = b_98;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 160)) + 0] = r_161[k];
  lanes_1_1_2_8_vec r_162 = lane_v418;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 161)) + 0] = r_162[k];
  lanes_1_1_2_8_vec r_163 = lane_v419;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 162)) + 0] = r_163[k];
  lanes_1_1_2_8_vec r_164 = ((((lane_v421 * lane_v19_5) - ((-(lane_v420 * lane_v32_4)) - (lane_v174 * lane_v405))) * lane_v33_4) - ((((lane_v421 * lane_v32_4) - (lane_v175 * lane_v405)) - (lane_v420 * lane_v19_5)) * lane_v21_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 163)) + 0] = r_164[k];
  lanes_1_1_2_8_vec lane_v426 = ((lane_v421 * lane_v33_4) + (lane_v420 * lane_v21_5));
  lanes_1_1_2_8_vec lane_v427 = (((lane_v426 * lane_v24_4) + (lane_v373 * lane_v403)) / lane_v30_4);
  lanes_1_1_2_8_vec lane_v428 = ((lane_v421 * lane_v21_5) - (lane_v420 * lane_v33_4));
  lanes_1_1_2_8_vec r_165 = (((lane_v426 * lane_v22_5) - ((lane_v427 * lane_v27_4) - (lane_v373 * lane_v121))) + (lane_v428 * lane_v18_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 164)) + 0] = r_165[k];
  lanes_1_1_2_8_vec lane_v429 = (((lane_v427 * lane_v16_5) * lane_v121) + lane_v401);
  lanes_1_1_2_8_vec r_166 = ((((lane_v426 * lane_v16_5) * lane_v18_5) - lane_v429) - ((lane_v428 * lane_v16_5) * lane_v22_5));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 165)) + 0] = r_166[k];
  lanes_1_1_2_8_vec lane_v430 = ((lane_v372 * lane_v31_4) / lane_v30_4);
  lanes_1_1_2_8_vec r_167 = (lane_v429 - ((((((((lane_v426 * lane_v24_4) * lane_v31_4) + (lane_v372 * lane_v404)) + (lane_v430 * lane_v403)) / lane_v30_4) * lane_v28_4) * lane_v123) + ((lane_v430 * lane_v28_4) * lane_v29_4)));
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 166)) + 0] = r_167[k];
  lanes_1_1_2_8_vec b_99;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_99[k] = 0.0;
  lanes_1_1_2_8_vec r_168 = b_99;
  for (long long k = 0; k < n; ++k) s6[(((((i + k) < 27 ? (i + k) : 27) * 168) + 167)) + 0] = r_168[k];
}
static inline __attribute__((always_inline)) void lanes_92(long long i, long long n, double* s2, const double* s8) {
  int64_t v44[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v44[k] = (((((i + k) < 15 ? (i + k) : 15) / 2) * 8) + (((i + k) < 15 ? (i + k) : 15) % 2));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s8[((4 + ((v44[k] / 8) * 4)) + v44[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s2[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_93(long long i, long long n, double* s3, const double* s8) {
  int64_t v45[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v45[k] = (2 + (((((i + k) < 15 ? (i + k) : 15) / 2) * 8) + (((i + k) < 15 ? (i + k) : 15) % 2)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s8[((4 + ((v45[k] / 8) * 4)) + v45[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s3[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_94(long long i, long long n, double* s4, const double* s8) {
  int64_t v46[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v46[k] = (4 + (((((i + k) < 15 ? (i + k) : 15) / 2) * 8) + (((i + k) < 15 ? (i + k) : 15) % 2)));
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s8[((4 + ((v46[k] / 8) * 4)) + v46[k])];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s4[(i) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_95(long long i, long long n, const double* lam_f, double* s5) {
  double ls[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = lam_f[0];
  lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
  lanes_8_8_8_8_vec_st(&s5[(i) + 0], l, n);
}
static inline void SCALY_KERNEL_ctdt_scaly_problem_N8_walls_hess_lower(const double* u_s, const double* bar_x, const double* u_des, const double* pw, const double* physics, const double* dt, const double* lam_f, const double* lam_g, double* sphess_gamma_u_s_u_s, double* SCALY_W_f64) {
  (void)u_des;
  double* s9 = (SCALY_W_f64 + 30848);
  double* s10 = SCALY_W_f64;
  double* s11 = (SCALY_W_f64 + 8192);
  double* s12 = (SCALY_W_f64 + 16384);
  double* s13 = (SCALY_W_f64 + 34944);
  double s14[1024];
  double* s15 = (SCALY_W_f64 + 53504);
  double* s16 = (SCALY_W_f64 + 55552);
  double* s17 = (SCALY_W_f64 + 39040);
  double* s18 = (SCALY_W_f64 + 43136);
  double* s19 = (SCALY_W_f64 + 57600);
  double s20[2048];
  static const int64_t k2[7] = {5, 5, 5, 5, 5, 5, 0};
  static const int64_t k3[7] = {4, 4, 4, 4, 4, 4, 0};
  static const int64_t k4[7] = {3, 3, 3, 3, 3, 3, 0};
  static const int64_t k5[196] = {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 49, 50, 51, 52, 53, 54, 55};
  static const int64_t k6[196] = {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 28, 29, 30, 31, 32, 33, 34, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48};
  double* s0 = (SCALY_W_f64 + 47232);
  double* s3 = (SCALY_W_f64 + 50368);
  double s1[512];
  double s2[896];
  const double* t9 = (lam_g + 28);
  double s7[392];
  double s4[392];
  double s5[896];
  double* s6 = (SCALY_W_f64 + 24576);
  static const int64_t k13[196] = {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 28, 29, 30, 31, 32, 33, 34, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48};
  static const int64_t k15[196] = {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 49, 50, 51, 52, 53, 54, 55};
  const double* t16 = lam_g;
  double s8[96];
  static const int64_t k27[7] = {3, 4, 5, 10, 11, 12, 13};
  double s21[1];
  double s22[1];
  double s23[1];
  double s24[1];
  double s25[1];
  static const int64_t k33[7] = {0, 0, 5, 5, 5, 5, 0};
  static const int64_t k34[7] = {0, 0, 4, 4, 4, 4, 0};
  static const int64_t k35[7] = {0, 0, 3, 0, 3, 3, 0};
  static const int64_t k48[84] = {10, 11, 12, 17, 18, 19, 24, 25, 26, 31, 32, 33, 38, 39, 40, 45, 46, 47, 52, 53, 54, 17, 18, 19, 24, 25, 26, 31, 32, 33, 38, 39, 40, 45, 46, 47, 52, 53, 54, 24, 25, 26, 31, 32, 33, 38, 39, 40, 45, 46, 47, 52, 53, 54, 31, 32, 33, 38, 39, 40, 45, 46, 47, 52, 53, 54, 38, 39, 40, 45, 46, 47, 52, 53, 54, 45, 46, 47, 52, 53, 54, 52, 53, 54};
  static const int64_t k51[84] = {3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 10, 11, 12, 10, 11, 12, 10, 11, 12, 10, 11, 12, 10, 11, 12, 10, 11, 12, 17, 18, 19, 17, 18, 19, 17, 18, 19, 17, 18, 19, 17, 18, 19, 24, 25, 26, 24, 25, 26, 24, 25, 26, 24, 25, 26, 31, 32, 33, 31, 32, 33, 31, 32, 33, 38, 39, 40, 38, 39, 40, 45, 46, 47};
  static const double k58[256] = {10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
  static const double k59[16] = {10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1};
  static const double k60[256] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
  static const int64_t k61[136] = {0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 2, 4, 7, 11, 16, 22, 29, 37, 46, 56, 67, 79, 92, 106, 121, 5, 8, 12, 17, 23, 30, 38, 47, 57, 68, 80, 93, 107, 122, 9, 13, 18, 24, 31, 39, 48, 58, 69, 81, 94, 108, 123, 14, 19, 25, 32, 40, 49, 59, 70, 82, 95, 109, 124, 20, 26, 33, 41, 50, 60, 71, 83, 96, 110, 125, 27, 34, 42, 51, 61, 72, 84, 97, 111, 126, 35, 43, 52, 62, 73, 85, 98, 112, 127, 44, 53, 63, 74, 86, 99, 113, 128, 54, 64, 75, 87, 100, 114, 129, 65, 76, 88, 101, 115, 130, 77, 89, 102, 116, 131, 90, 103, 117, 132, 104, 118, 133, 119, 134, 135};
  static const int64_t k63[136] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 539, 540, 541, 542, 543, 544, 545, 546, 547, 616, 617, 618, 619, 620, 621, 622, 623, 693, 694, 695, 696, 697, 698, 699, 770, 771, 772, 773, 774, 775, 847, 848, 849, 850, 851, 924, 925, 926, 927, 1001, 1002, 1003, 1078, 1079, 1155};
  for (long long j_t7_0_start = 0; j_t7_0_start <= 16 - SCALY_WIDTH_8_8_8_8; j_t7_0_start += SCALY_WIDTH_8_8_8_8) {
    lanes_71(j_t7_0_start, SCALY_WIDTH_8_8_8_8, s0, u_s);
  }
#if (16 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_71(16 - 16 % SCALY_WIDTH_8_8_8_8, 16 % SCALY_WIDTH_8_8_8_8, s0, u_s);
#endif
  for (long long j_t7_1_start = 0; j_t7_1_start <= 60 - SCALY_WIDTH_8_8_8_8; j_t7_1_start += SCALY_WIDTH_8_8_8_8) {
    lanes_72(j_t7_1_start, SCALY_WIDTH_8_8_8_8, s0, u_s);
  }
#if (60 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_72(60 - 60 % SCALY_WIDTH_8_8_8_8, 60 % SCALY_WIDTH_8_8_8_8, s0, u_s);
#endif
  ctdt_dt_mlp_step_hoist_2_3_4_raw(dt, s1, s2);
  for (long long it_t8 = 0; it_t8 < 8; ++it_t8) {
    ctdt_dt_mlp_step_hoisted_2_3_4_raw((bar_x + (7 * it_t8)), (s0 + (2 * it_t8)), pw, physics, dt, s1, s2, (s3 + (it_t8 * 7)));
  }
  wall_hcbf_adj_7027c40181_hoist_1_raw(physics, s1, s2, s4, s5, s6);
  for (long long it_t10_start = 0; it_t10_start <= 8 - SCALY_WIDTH_2_4_8_8; it_t10_start += SCALY_WIDTH_2_4_8_8) {
    lanes_73(it_t10_start, SCALY_WIDTH_2_4_8_8, physics, s1, s2, s3, s4, s5, s6, s7, t9);
  }
#if (8 % SCALY_WIDTH_2_4_8_8) != 0
  lanes_73(8 - 8 % SCALY_WIDTH_2_4_8_8, 8 % SCALY_WIDTH_2_4_8_8, physics, s1, s2, s3, s4, s5, s6, s7, t9);
#endif
  for (long long z_t11_start = 0; z_t11_start <= 56 - SCALY_WIDTH_8_8_8_8; z_t11_start += SCALY_WIDTH_8_8_8_8) {
    lanes_74(z_t11_start, SCALY_WIDTH_8_8_8_8, s1);
  }
#if (56 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_74(56 - 56 % SCALY_WIDTH_8_8_8_8, 56 % SCALY_WIDTH_8_8_8_8, s1);
#endif
  for (long long i_t11_start = 0; i_t11_start <= 56 - SCALY_WIDTH_8_8_8_8; i_t11_start += SCALY_WIDTH_8_8_8_8) {
    lanes_75(i_t11_start, SCALY_WIDTH_8_8_8_8, s1, s7);
  }
#if (56 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_75(56 - 56 % SCALY_WIDTH_8_8_8_8, 56 % SCALY_WIDTH_8_8_8_8, s1, s7);
#endif
  for (long long i_t12_start = 0; i_t12_start <= 196 - SCALY_WIDTH_8_8_8_8; i_t12_start += SCALY_WIDTH_8_8_8_8) {
    lanes_76(i_t12_start, SCALY_WIDTH_8_8_8_8, k13, s2, s3);
  }
#if (196 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_76(196 - 196 % SCALY_WIDTH_8_8_8_8, 196 % SCALY_WIDTH_8_8_8_8, k13, s2, s3);
#endif
  for (long long i_t14_start = 0; i_t14_start <= 196 - SCALY_WIDTH_8_8_8_8; i_t14_start += SCALY_WIDTH_8_8_8_8) {
    lanes_77(i_t14_start, SCALY_WIDTH_8_8_8_8, k15, s3, s4);
  }
#if (196 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_77(196 - 196 % SCALY_WIDTH_8_8_8_8, 196 % SCALY_WIDTH_8_8_8_8, k15, s3, s4);
#endif
  pair_hcbf_adj_8122e51cae_hoist_2_raw(physics, s5);
  for (long long it_t17_start = 0; it_t17_start <= 28 - SCALY_WIDTH_1_2_4_8; it_t17_start += SCALY_WIDTH_1_2_4_8) {
    lanes_78(it_t17_start, SCALY_WIDTH_1_2_4_8, physics, s2, s4, s5, s6, t16);
  }
#if (28 % SCALY_WIDTH_1_2_4_8) != 0
  lanes_78(28 - 28 % SCALY_WIDTH_1_2_4_8, 28 % SCALY_WIDTH_1_2_4_8, physics, s2, s4, s5, s6, t16);
#endif
  for (long long z_t18_start = 0; z_t18_start <= 196 - SCALY_WIDTH_8_8_8_8; z_t18_start += SCALY_WIDTH_8_8_8_8) {
    lanes_79(z_t18_start, SCALY_WIDTH_8_8_8_8, s5);
  }
#if (196 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_79(196 - 196 % SCALY_WIDTH_8_8_8_8, 196 % SCALY_WIDTH_8_8_8_8, s5);
#endif
  for (long long i_t18_start = 0; i_t18_start <= 196 - SCALY_WIDTH_8_8_8_8; i_t18_start += SCALY_WIDTH_8_8_8_8) {
    lanes_80(i_t18_start, SCALY_WIDTH_8_8_8_8, s5, s6);
  }
#if (196 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_80(196 - 196 % SCALY_WIDTH_8_8_8_8, 196 % SCALY_WIDTH_8_8_8_8, s5, s6);
#endif
  for (long long z_t19_start = 0; z_t19_start <= 56 - SCALY_WIDTH_8_8_8_8; z_t19_start += SCALY_WIDTH_8_8_8_8) {
    lanes_81(z_t19_start, SCALY_WIDTH_8_8_8_8, s7);
  }
#if (56 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_81(56 - 56 % SCALY_WIDTH_8_8_8_8, 56 % SCALY_WIDTH_8_8_8_8, s7);
#endif
  for (long long i_t19 = 0; i_t19 < 196; ++i_t19) {
    int64_t v2 = k5[i_t19];
    s7[v2] = (s7[v2] + s5[i_t19]);
  }
  for (long long z_t20_start = 0; z_t20_start <= 196 - SCALY_WIDTH_8_8_8_8; z_t20_start += SCALY_WIDTH_8_8_8_8) {
    lanes_82(z_t20_start, SCALY_WIDTH_8_8_8_8, s5);
  }
#if (196 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_82(196 - 196 % SCALY_WIDTH_8_8_8_8, 196 % SCALY_WIDTH_8_8_8_8, s5);
#endif
  for (long long i_t20_start = 0; i_t20_start <= 196 - SCALY_WIDTH_8_8_8_8; i_t20_start += SCALY_WIDTH_8_8_8_8) {
    lanes_83(i_t20_start, SCALY_WIDTH_8_8_8_8, s5, s6);
  }
#if (196 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_83(196 - 196 % SCALY_WIDTH_8_8_8_8, 196 % SCALY_WIDTH_8_8_8_8, s5, s6);
#endif
  for (long long z_t21_start = 0; z_t21_start <= 56 - SCALY_WIDTH_8_8_8_8; z_t21_start += SCALY_WIDTH_8_8_8_8) {
    lanes_84(z_t21_start, SCALY_WIDTH_8_8_8_8, s6);
  }
#if (56 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_84(56 - 56 % SCALY_WIDTH_8_8_8_8, 56 % SCALY_WIDTH_8_8_8_8, s6);
#endif
  for (long long i_t21 = 0; i_t21 < 196; ++i_t21) {
    int64_t v3 = k6[i_t21];
    s6[v3] = (s6[v3] + s5[i_t21]);
  }
  for (long long i_t22_start = 0; i_t22_start <= 56 - SCALY_WIDTH_8_8_8_8; i_t22_start += SCALY_WIDTH_8_8_8_8) {
    lanes_85(i_t22_start, SCALY_WIDTH_8_8_8_8, s1, s5, s6, s7);
  }
#if (56 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_85(56 - 56 % SCALY_WIDTH_8_8_8_8, 56 % SCALY_WIDTH_8_8_8_8, s1, s5, s6, s7);
#endif
  ctdt_dt_mlp_step_adj_7027c40181_fwd_pack_07b778dce8_support_hoist_2_4_5_raw(pw, physics, dt, s1, s6, s7);
  for (long long it_t23_start = 0; it_t23_start <= 8 - SCALY_WIDTH_8_8_8_8; it_t23_start += SCALY_WIDTH_8_8_8_8) {
    lanes_86(it_t23_start, SCALY_WIDTH_8_8_8_8, bar_x, pw, s0, s1, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s5, s6, s7, s8, s9);
  }
#if (8 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_86(8 - 8 % SCALY_WIDTH_8_8_8_8, 8 % SCALY_WIDTH_8_8_8_8, bar_x, pw, s0, s1, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s5, s6, s7, s8, s9);
#endif
  for (long long z_t24_start = 0; z_t24_start <= 256 - SCALY_WIDTH_8_8_8_8; z_t24_start += SCALY_WIDTH_8_8_8_8) {
    lanes_87(z_t24_start, SCALY_WIDTH_8_8_8_8, s1);
  }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_87(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, s1);
#endif
  for (long long i_t24 = 0; i_t24 < 32; ++i_t24) {
    int64_t v5 = (i_t24 / 4);
    s1[(((v5 * 2) + ((i_t24 / 2) * 14)) + i_t24)] = s8[((v5 * 8) + i_t24)];
  }
  ctdt_dt_mlp_step_fwd_67b047f677_hoist_2_3_4_raw(pw, physics, dt, s5, s6);
  for (long long it_t25_start = 0; it_t25_start <= 8 - SCALY_WIDTH_8_8_8_8; it_t25_start += SCALY_WIDTH_8_8_8_8) {
    lanes_88(it_t25_start, SCALY_WIDTH_8_8_8_8, bar_x, pw, s0, s10, s11, s12, s5, s6, s7, s9);
  }
#if (8 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_88(8 - 8 % SCALY_WIDTH_8_8_8_8, 8 % SCALY_WIDTH_8_8_8_8, bar_x, pw, s0, s10, s11, s12, s5, s6, s7, s9);
#endif
  for (long long z_t26_start = 0; z_t26_start <= 896 - SCALY_WIDTH_8_8_8_8; z_t26_start += SCALY_WIDTH_8_8_8_8) {
    lanes_89(z_t26_start, SCALY_WIDTH_8_8_8_8, s0);
  }
#if (896 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_89(896 - 896 % SCALY_WIDTH_8_8_8_8, 896 % SCALY_WIDTH_8_8_8_8, s0);
#endif
  for (long long i_t26 = 0; i_t26 < 48; ++i_t26) {
    int64_t v6 = (i_t26 / 6);
    int64_t v7 = (v6 + i_t26);
    s0[(((3 + (v6 * 7)) + ((i_t26 / 3) * 53)) + i_t26)] = s7[(k27[(v7 % 7)] + ((v7 / 7) * 14))];
  }
  wall_hcbf_adj_7027c40181_fwd_bca3ceefe2_hoist_1_raw(physics, s21, s22, s23, s24, s25);
  for (long long it_t28_start = 0; it_t28_start <= 8 - SCALY_WIDTH_2_4_8_8; it_t28_start += SCALY_WIDTH_2_4_8_8) {
    lanes_90(it_t28_start, SCALY_WIDTH_2_4_8_8, physics, s21, s22, s23, s24, s25, s3, s5, t9);
  }
#if (8 % SCALY_WIDTH_2_4_8_8) != 0
  lanes_90(8 - 8 % SCALY_WIDTH_2_4_8_8, 8 % SCALY_WIDTH_2_4_8_8, physics, s21, s22, s23, s24, s25, s3, s5, t9);
#endif
  for (long long i_t29 = 0; i_t29 < 24; ++i_t29) {
    int64_t v8 = ((3 + ((i_t29 / 3) * 4)) + i_t29);
    s3[v8] = s5[(7 + (((v8 / 7) * 28) + (v8 % 7)))];
  }
  for (long long i_t30 = 0; i_t30 < 24; ++i_t30) {
    int64_t v9 = ((3 + ((i_t30 / 3) * 4)) + i_t30);
    s6[v9] = s5[(14 + (((v9 / 7) * 28) + (v9 % 7)))];
  }
  for (long long i_t31 = 0; i_t31 < 24; ++i_t31) {
    int64_t v10 = ((3 + ((i_t31 / 3) * 4)) + i_t31);
    s7[v10] = s5[(21 + (((v10 / 7) * 28) + (v10 % 7)))];
  }
  for (long long i_t32 = 0; i_t32 < 384; ++i_t32) {
    int64_t v11 = ((3 + ((i_t32 / 3) * 4)) + i_t32);
    int64_t v12 = (v11 % 7);
    int64_t v13 = (v11 / 7);
    int64_t v14 = (v13 * 7);
    int64_t v15 = (((v13 % 8) * 7) + v12);
    s5[v11] = (((s0[(k35[v12] + v14)] * s3[v15]) + (s0[(k34[v12] + v14)] * s6[v15])) + (s0[(k33[v12] + v14)] * s7[v15]));
  }
  for (long long i_t36 = 0; i_t36 < 1344; ++i_t36) {
    int64_t v16 = ((3 + ((i_t36 / 3) * 4)) + i_t36);
    s3[v16] = s0[(k6[(v16 % 196)] + ((v16 / 196) * 56))];
  }
  pair_hcbf_adj_8122e51cae_fwd_pack_ce37faec7d_hoist_2_raw(physics, s21);
  for (long long it_t37_start = 0; it_t37_start <= 28 - SCALY_WIDTH_1_1_2_8; it_t37_start += SCALY_WIDTH_1_1_2_8) {
    lanes_91(it_t37_start, SCALY_WIDTH_1_1_2_8, physics, s2, s21, s4, s6, t16);
  }
#if (28 % SCALY_WIDTH_1_1_2_8) != 0
  lanes_91(28 - 28 % SCALY_WIDTH_1_1_2_8, 28 % SCALY_WIDTH_1_1_2_8, physics, s2, s21, s4, s6, t16);
#endif
  for (long long i_t38 = 0; i_t38 < 168; ++i_t38) {
    int64_t v18 = ((3 + ((i_t38 / 3) * 4)) + i_t38);
    int64_t v19 = (42 + (((v18 / 14) * 84) + (v18 % 14)));
    s2[v18] = s6[(((v19 / 84) * 84) + v19)];
  }
  for (long long i_t39 = 0; i_t39 < 168; ++i_t39) {
    int64_t v20 = ((3 + ((i_t39 / 3) * 4)) + i_t39);
    int64_t v21 = (56 + (((v20 / 14) * 84) + (v20 % 14)));
    s4[v20] = s6[(((v21 / 84) * 84) + v21)];
  }
  for (long long i_t40 = 0; i_t40 < 168; ++i_t40) {
    int64_t v22 = ((3 + ((i_t40 / 3) * 4)) + i_t40);
    int64_t v23 = (70 + (((v22 / 14) * 84) + (v22 % 14)));
    s7[v22] = s6[(((v23 / 84) * 84) + v23)];
  }
  for (long long i_t41 = 0; i_t41 < 1344; ++i_t41) {
    int64_t v24 = ((3 + ((i_t41 / 3) * 4)) + i_t41);
    s9[v24] = s0[(k5[(v24 % 196)] + ((v24 / 196) * 56))];
  }
  for (long long i_t42 = 0; i_t42 < 168; ++i_t42) {
    int64_t v25 = ((3 + ((i_t42 / 3) * 4)) + i_t42);
    int64_t v26 = (42 + (((v25 / 14) * 84) + (v25 % 14)));
    s0[v25] = s6[((84 + ((v26 / 84) * 84)) + v26)];
  }
  for (long long i_t43 = 0; i_t43 < 168; ++i_t43) {
    int64_t v27 = ((3 + ((i_t43 / 3) * 4)) + i_t43);
    int64_t v28 = (56 + (((v27 / 14) * 84) + (v27 % 14)));
    s10[v27] = s6[((84 + ((v28 / 84) * 84)) + v28)];
  }
  for (long long i_t44 = 0; i_t44 < 168; ++i_t44) {
    int64_t v29 = ((3 + ((i_t44 / 3) * 4)) + i_t44);
    int64_t v30 = (70 + (((v29 / 14) * 84) + (v29 % 14)));
    s11[v29] = s6[((84 + ((v30 / 84) * 84)) + v30)];
  }
  for (long long i_t45 = 0; i_t45 < 2688; ++i_t45) {
    int64_t v31 = ((3 + ((i_t45 / 3) * 4)) + i_t45);
    int64_t v32 = (v31 % 7);
    int64_t v33 = (v31 / 14);
    int64_t v34 = (v33 * 7);
    int64_t v35 = (k4[v32] + v34);
    int64_t v36 = (((v33 % 28) * 14) + (v31 % 14));
    int64_t v37 = (k3[v32] + v34);
    int64_t v38 = (k2[v32] + v34);
    s6[v31] = ((((((s3[v35] * s2[v36]) + (s3[v37] * s4[v36])) + (s3[v38] * s7[v36])) + (s9[v35] * s0[v36])) + (s9[v37] * s10[v36])) + (s9[v38] * s11[v36]));
  }
  for (long long i_t46 = 0; i_t46 < 1344; ++i_t46) {
    int64_t v39 = ((3 + ((i_t46 / 3) * 4)) + i_t46);
    s0[v39] = s6[((7 + ((v39 / 7) * 7)) + v39)];
  }
  for (long long z_t47 = 0; z_t47 < 384; ++z_t47) {
    s2[((3 + ((z_t47 / 3) * 4)) + z_t47)] = 0.0;
  }
  for (long long i_t47 = 0; i_t47 < 1344; ++i_t47) {
    int64_t v40 = (k48[(i_t47 % 84)] + ((i_t47 / 84) * 56));
    s2[v40] = (s2[v40] + s0[((3 + ((i_t47 / 3) * 4)) + i_t47)]);
  }
  for (long long i_t49 = 0; i_t49 < 1344; ++i_t49) {
    int64_t v41 = ((3 + ((i_t49 / 3) * 4)) + i_t49);
    s0[v41] = s6[(((v41 / 7) * 7) + v41)];
  }
  for (long long z_t50 = 0; z_t50 < 384; ++z_t50) {
    s3[((3 + ((z_t50 / 3) * 4)) + z_t50)] = 0.0;
  }
  for (long long i_t50 = 0; i_t50 < 1344; ++i_t50) {
    int64_t v42 = (k51[(i_t50 % 84)] + ((i_t50 / 84) * 56));
    s3[v42] = (s3[v42] + s0[((3 + ((i_t50 / 3) * 4)) + i_t50)]);
  }
  for (long long i_t52 = 0; i_t52 < 384; ++i_t52) {
    int64_t v43 = ((3 + ((i_t52 / 3) * 4)) + i_t52);
    s0[v43] = (s5[v43] + (s2[v43] + s3[v43]));
  }
  for (long long i_t53_start = 0; i_t53_start <= 16 - SCALY_WIDTH_8_8_8_8; i_t53_start += SCALY_WIDTH_8_8_8_8) {
    lanes_92(i_t53_start, SCALY_WIDTH_8_8_8_8, s2, s8);
  }
#if (16 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_92(16 - 16 % SCALY_WIDTH_8_8_8_8, 16 % SCALY_WIDTH_8_8_8_8, s2, s8);
#endif
  for (long long i_t54_start = 0; i_t54_start <= 16 - SCALY_WIDTH_8_8_8_8; i_t54_start += SCALY_WIDTH_8_8_8_8) {
    lanes_93(i_t54_start, SCALY_WIDTH_8_8_8_8, s3, s8);
  }
#if (16 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_93(16 - 16 % SCALY_WIDTH_8_8_8_8, 16 % SCALY_WIDTH_8_8_8_8, s3, s8);
#endif
  for (long long i_t55_start = 0; i_t55_start <= 16 - SCALY_WIDTH_8_8_8_8; i_t55_start += SCALY_WIDTH_8_8_8_8) {
    lanes_94(i_t55_start, SCALY_WIDTH_8_8_8_8, s4, s8);
  }
#if (16 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_94(16 - 16 % SCALY_WIDTH_8_8_8_8, 16 % SCALY_WIDTH_8_8_8_8, s4, s8);
#endif
  for (long long i_t56_start = 0; i_t56_start <= 16 - SCALY_WIDTH_8_8_8_8; i_t56_start += SCALY_WIDTH_8_8_8_8) {
    lanes_95(i_t56_start, SCALY_WIDTH_8_8_8_8, lam_f, s5);
  }
#if (16 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_95(16 - 16 % SCALY_WIDTH_8_8_8_8, 16 % SCALY_WIDTH_8_8_8_8, lam_f, s5);
#endif
  for (long long i_t57 = 0; i_t57 < 256; ++i_t57) {
    int64_t v47 = (i_t57 / 2);
    int64_t v48 = (v47 * 7);
    int64_t v49 = (((v47 % 8) * 2) + (i_t57 % 2));
    s6[(((i_t57 / 16) * 60) + i_t57)] = (((s1[i_t57] + (s0[(3 + v48)] * s2[v49])) + (s0[(4 + v48)] * s3[v49])) + (s0[(5 + v48)] * s4[v49]));
  }
  for (long long i_t57_2 = 0; i_t57_2 < 256; ++i_t57_2) {
    int64_t v50 = (((i_t57_2 / 16) * 60) + i_t57_2);
    int64_t v51 = (i_t57_2 % 16);
    double v52 = s5[v51];
    s6[v50] = (s6[v50] + (((v52 * k60[i_t57_2]) * k59[v51]) + (v52 * k58[i_t57_2])));
  }
  for (long long i_sphess_gamma_u_s_u_s = 0; i_sphess_gamma_u_s_u_s < 136; ++i_sphess_gamma_u_s_u_s) {
    sphess_gamma_u_s_u_s[k61[i_sphess_gamma_u_s_u_s]] = s6[k63[i_sphess_gamma_u_s_u_s]];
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
