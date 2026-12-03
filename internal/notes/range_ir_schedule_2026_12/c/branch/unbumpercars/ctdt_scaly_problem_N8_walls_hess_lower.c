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
#define SCALY_WIDTH_4_4_4_4 (SCALY_LANES < (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4) ? SCALY_LANES : (SCALY_REGISTER_SLOTS == 256 ? 4 : SCALY_REGISTER_SLOTS == 64 ? 4 : SCALY_REGISTER_SLOTS == 32 ? 4 : 4))
typedef double lanes_4_4_4_4_vec __attribute__((vector_size(8 * SCALY_WIDTH_4_4_4_4)));
typedef lanes_4_4_4_4_vec lanes_4_4_4_4_vec_mem __attribute__((aligned(8), may_alias));
static inline __attribute__((always_inline, unused)) void lanes_4_4_4_4_vec_st(double* p, lanes_4_4_4_4_vec v, long long n) {
  if (n == SCALY_WIDTH_4_4_4_4) *(lanes_4_4_4_4_vec_mem*)p = v;
  else for (long long i = 0; i < n; ++i) p[i] = v[i];
}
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
  SCALY_ALIGNAS(64) double f64[110816];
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

static inline __attribute__((always_inline)) void lanes_1(long long i, long long n, const double* pw, double* s1) {
  int64_t v3[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v3[k] = ((i + k) < 3 ? (i + k) : 3);
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&pw[(0 + v3[0])]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = pw[(0 + v3[k])];
  lanes_4_4_4_4_vec_st(&s1[(v3[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_2(long long i, long long n, const double* pw, double* s2, int64_t v) {
  int64_t v0[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v0[k] = (v + ((i + k) < 5 ? (i + k) : 5));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v0[0] + 4))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v0[k] + 4))];
  lanes_8_8_8_8_vec_st(&s2[(v0[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_3(long long i, long long n, const double* pw, double* s3) {
  int64_t v4[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v4[k] = ((i + k) < 255 ? (i + k) : 255);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v4[0] + 1540))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v4[k] + 1540))];
  lanes_8_8_8_8_vec_st(&s3[(v4[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_4(long long i, long long n, const int64_t* k, const int64_t* k_2, const double* k_3, const double* pw, double* s4, double* s5, int64_t i_6, int64_t v_2) {
  lanes_8_8_8_8_vec b;
  for (int k_4 = 0; k_4 < SCALY_WIDTH_8_8_8_8; ++k_4) b[k_4] = 0.0;
  lanes_8_8_8_8_vec acc = b;
  int64_t v_3[SCALY_WIDTH_8_8_8_8];
  for (long long k_4 = 0; k_4 < SCALY_WIDTH_8_8_8_8; ++k_4) v_3[k_4] = (((i + k_4) < 255 ? (i + k_4) : 255) * 6);
  for (long long i_8 = 0; i_8 < 6; i_8 += 1) {
    double ls[SCALY_WIDTH_8_8_8_8];
    for (long long k_4 = 0; k_4 < SCALY_WIDTH_8_8_8_8; ++k_4) ls[k_4] = pw[(0 + ((v_3[k_4] + i_8) + 4))];
    lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
    *(lanes_8_8_8_8_vec_mem*)(&s5[(((i_8 * SCALY_WIDTH_8_8_8_8) + 0)) + 0]) = l;
  }
  for (long long r = 0; r < 6; r += 1) {
    lanes_8_8_8_8_vec l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s5[((r * SCALY_WIDTH_8_8_8_8) + 0)]);
    double l_3s[SCALY_WIDTH_8_8_8_8];
    for (long long k_4 = 0; k_4 < SCALY_WIDTH_8_8_8_8; ++k_4) l_3s[k_4] = k_3[(k[r] + (i_6 * k_2[r]))];
    lanes_8_8_8_8_vec l_3 = *(const lanes_8_8_8_8_vec_mem*)l_3s;
    acc = (acc + (l_2 * l_3));
  }
  lanes_8_8_8_8_vec_st(&s4[((v_2 + i)) + 0], acc, n);
}
static inline __attribute__((always_inline)) void lanes_5(long long i, long long n, const double* pw, double* s5, int64_t v_4) {
  int64_t v1[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v1[k] = (v_4 + ((i + k) < 255 ? (i + k) : 255));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v1[0] + 1796))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v1[k] + 1796))];
  lanes_8_8_8_8_vec_st(&s5[(v1[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_6(long long i, long long n, const double* pw, double* s6) {
  int64_t v5[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v5[k] = ((i + k) < 127 ? (i + k) : 127);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v5[0] + 34564))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v5[k] + 34564))];
  lanes_8_8_8_8_vec_st(&s6[(v5[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_7(long long i, long long n, const double* pw, double* s7, int64_t v_5) {
  int64_t v2[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v2[k] = (v_5 + ((i + k) < 127 ? (i + k) : 127));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v2[0] + 34692))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v2[k] + 34692))];
  lanes_8_8_8_8_vec_st(&s7[(v2[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_8(long long i, long long n, const double* pw, double* s1) {
  int64_t v13[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v13[k] = ((i + k) < 3 ? (i + k) : 3);
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&pw[(0 + v13[0])]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = pw[(0 + v13[k])];
  lanes_4_4_4_4_vec_st(&s1[(v13[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_9(long long i, long long n, const double* pw, double* s2, int64_t v_18) {
  int64_t v10[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v10[k] = (v_18 + ((i + k) < 5 ? (i + k) : 5));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v10[0] + 4))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v10[k] + 4))];
  lanes_8_8_8_8_vec_st(&s2[(v10[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_10(long long i, long long n, const double* pw, double* s3) {
  int64_t v14[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v14[k] = ((i + k) < 255 ? (i + k) : 255);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v14[0] + 1540))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v14[k] + 1540))];
  lanes_8_8_8_8_vec_st(&s3[(v14[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_11(long long i, long long n, const double* pw, double* s4, int64_t v_19) {
  int64_t v11[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v11[k] = (v_19 + ((i + k) < 255 ? (i + k) : 255));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v11[0] + 1796))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v11[k] + 1796))];
  lanes_8_8_8_8_vec_st(&s4[(v11[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_12(long long i, long long n, const double* pw, double* s5) {
  int64_t v15[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v15[k] = ((i + k) < 127 ? (i + k) : 127);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v15[0] + 34564))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v15[k] + 34564))];
  lanes_8_8_8_8_vec_st(&s5[(v15[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_13(long long i, long long n, const double* pw, double* s6, int64_t v_20) {
  int64_t v12[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v12[k] = (v_20 + ((i + k) < 127 ? (i + k) : 127));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v12[0] + 34692))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v12[k] + 34692))];
  lanes_8_8_8_8_vec_st(&s6[(v12[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_14(long long i, long long n, double* s4) {
  lanes_4_4_4_4_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b[k] = 0.0;
  lanes_4_4_4_4_vec r = b;
  for (long long k = 0; k < n; ++k) s4[(((((i + k) < 3 ? (i + k) : 3) * 7) + 6)) + 0] = r[k];
}
static inline __attribute__((always_inline)) void lanes_15(long long i, long long n, const double* physics, double* s10, double* s11, double* s12, double* s13, double* s14, double* s15, double* s16, double* s17, double* s18, double* s19, double* s20, double* s21, double* s22, double* s23, double* s24, double* s25, double* s26, double* s27, double* s28, double* s29, double* s30, double* s31, double* s32, double* s33, double* s34, double* s35, double* s36, double* s37, double* s38, double* s39, const double* s4, double* s40, double* s41, double* s42, double* s43, double* s44, double* s45, double* s46, double* s47, double* s48, double* s49, const double* s5, double* s50, double* s51, double* s52, double* s53, double* s54, double* s55, double* s56, double* s57, double* s58, double* s59, const double* s6, double* s60, double* s61, double* s62, double* s63, double* s64, double* s65, double* s7, double* s8) {
  static const int64_t k_19[6] = {1, 0, 0, 0, 0, 0};
  static const double k_20[2] = {0, 1};
  static const int64_t k_21[6] = {0, 1, 0, 0, 0, 0};
  static const int64_t k_22[6] = {0, 0, 0, 1, 0, 0};
  static const int64_t k_23[6] = {0, 0, 0, 0, 1, 0};
  static const int64_t k_24[6] = {0, 0, 0, 0, 1, 2};
  static const double k_25[3] = {0, 1, -1};
  static const int64_t k_26[6] = {0, 0, 0, 0, 0, 1};
  static const int64_t k_27[6] = {0, 0, 1, 0, 0, 0};
  static const double k_28[2] = {-0.0, -1};
  for (long long i_54 = 0; i_54 < 6; i_54 += 1) {
    lanes_1_1_2_8_vec b;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_54 * 14) + 97) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b;
  }
  double ls[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) ls[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 0)];
  lanes_1_1_2_8_vec l = *(const lanes_1_1_2_8_vec_mem*)ls;
  lanes_1_1_2_8_vec v_53 = l;
  double l_2s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_2s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 0)];
  lanes_1_1_2_8_vec l_2 = *(const lanes_1_1_2_8_vec_mem*)l_2s;
  lanes_1_1_2_8_vec v_54 = l_2;
  lanes_1_1_2_8_vec v_55 = (v_53 - v_54);
  lanes_1_1_2_8_vec v_56 = (v_55 * v_55);
  double l_3s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_3s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 1)];
  lanes_1_1_2_8_vec l_3 = *(const lanes_1_1_2_8_vec_mem*)l_3s;
  lanes_1_1_2_8_vec v_57 = l_3;
  double l_4s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_4s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 1)];
  lanes_1_1_2_8_vec l_4 = *(const lanes_1_1_2_8_vec_mem*)l_4s;
  lanes_1_1_2_8_vec v_58 = l_4;
  lanes_1_1_2_8_vec v_59 = (v_57 - v_58);
  lanes_1_1_2_8_vec v_60 = (v_59 * v_59);
  lanes_1_1_2_8_vec v_61 = (v_56 + v_60);
  lanes_1_1_2_8_vec v_62 = lanes_1_1_2_8_vec_sqrt(v_61);
  lanes_1_1_2_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_2[k] = 0.5;
  lanes_1_1_2_8_vec v_63 = (b_2 / v_62);
  lanes_1_1_2_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_3[k] = 2.0;
  lanes_1_1_2_8_vec v_64 = (b_3 * v_55);
  lanes_1_1_2_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_4[k] = 2.0;
  lanes_1_1_2_8_vec v_65 = (b_4 * v_59);
  for (long long i_55 = 0; i_55 < 6; i_55 += 1) {
    double l_5s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_5s[k] = k_20[k_19[i_55]];
    lanes_1_1_2_8_vec l_5 = *(const lanes_1_1_2_8_vec_mem*)l_5s;
    double l_6s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_6s[k] = k_20[k_21[i_55]];
    lanes_1_1_2_8_vec l_6 = *(const lanes_1_1_2_8_vec_mem*)l_6s;
    *(lanes_1_1_2_8_vec_mem*)(&s10[(((i_55 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_63 * ((v_64 * l_5) + (v_65 * l_6)));
  }
  lanes_1_1_2_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_5[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_66 = (v_62 - b_5);
  lanes_1_1_2_8_vec v_67 = (v_66 * v_66);
  lanes_1_1_2_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_6[k] = 0.0025000000000000005;
  lanes_1_1_2_8_vec v_68 = (v_67 + b_6);
  lanes_1_1_2_8_vec v_69 = lanes_1_1_2_8_vec_sqrt(v_68);
  lanes_1_1_2_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_7[k] = 0.5;
  lanes_1_1_2_8_vec v_70 = (b_7 / v_69);
  lanes_1_1_2_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_8[k] = 2.0;
  lanes_1_1_2_8_vec v_71 = (b_8 * v_66);
  for (long long i_56 = 0; i_56 < 6; i_56 += 1) {
    int64_t v350[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v350[k] = ((i_56 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_7 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v350[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s11[(v350[0]) + 0]) = (v_70 * (v_71 * l_7));
  }
  double l_8s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_8s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_1_2_8_vec l_8 = *(const lanes_1_1_2_8_vec_mem*)l_8s;
  *(lanes_1_1_2_8_vec_mem*)(&s12[(((0 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_8;
  int64_t v122[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v122[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 0));
  double l_9s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_9s[k] = physics[(v122[k] + 0)];
  lanes_1_1_2_8_vec l_9 = *(const lanes_1_1_2_8_vec_mem*)l_9s;
  double l_10s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_10s[k] = physics[(v122[k] + 1)];
  lanes_1_1_2_8_vec l_10 = *(const lanes_1_1_2_8_vec_mem*)l_10s;
  *(lanes_1_1_2_8_vec_mem*)(&s13[(((0 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_9 + l_10);
  lanes_1_1_2_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_9[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_72 = (v_62 + b_9);
  lanes_1_1_2_8_vec v_73 = (v_69 * v_72);
  lanes_1_1_2_8_vec v_74 = lanes_1_1_2_8_vec_sqrt(v_73);
  lanes_1_1_2_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_10[k] = 0.5;
  lanes_1_1_2_8_vec v_75 = (b_10 / v_74);
  for (long long i_57 = 0; i_57 < 6; i_57 += 1) {
    int64_t v351[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v351[k] = ((i_57 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_11 = *(const lanes_1_1_2_8_vec_mem*)(&s11[v351[0]]);
    lanes_1_1_2_8_vec l_12 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v351[0]]);
    lanes_1_1_2_8_vec b_11;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_11[k] = 2.2799999999999998;
    *(lanes_1_1_2_8_vec_mem*)(&s14[(v351[0]) + 0]) = ((v_75 * ((l_11 * v_72) + (v_69 * l_12))) / b_11);
  }
  double l_13s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_13s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 4)];
  lanes_1_1_2_8_vec l_13 = *(const lanes_1_1_2_8_vec_mem*)l_13s;
  lanes_1_1_2_8_vec v_76 = l_13;
  lanes_1_1_2_8_vec v_77 = lanes_1_1_2_8_vec_cos(v_76);
  double l_14s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_14s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 3)];
  lanes_1_1_2_8_vec l_14 = *(const lanes_1_1_2_8_vec_mem*)l_14s;
  lanes_1_1_2_8_vec v_78 = l_14;
  lanes_1_1_2_8_vec v_79 = lanes_1_1_2_8_vec_sin(v_76);
  for (long long i_58 = 0; i_58 < 6; i_58 += 1) {
    double l_15s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_15s[k] = k_20[k_22[i_58]];
    lanes_1_1_2_8_vec l_15 = *(const lanes_1_1_2_8_vec_mem*)l_15s;
    double l_16s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_16s[k] = k_20[k_23[i_58]];
    lanes_1_1_2_8_vec l_16 = *(const lanes_1_1_2_8_vec_mem*)l_16s;
    *(lanes_1_1_2_8_vec_mem*)(&s15[(((i_58 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((l_15 * v_77) - (v_78 * (v_79 * l_16)));
  }
  double l_17s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_17s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_1_2_8_vec l_17 = *(const lanes_1_1_2_8_vec_mem*)l_17s;
  *(lanes_1_1_2_8_vec_mem*)(&s16[(((0 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_17;
  double l_18s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_18s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 5)];
  lanes_1_1_2_8_vec l_18 = *(const lanes_1_1_2_8_vec_mem*)l_18s;
  lanes_1_1_2_8_vec v_80 = l_18;
  lanes_1_1_2_8_vec v_81 = (v_76 - v_80);
  lanes_1_1_2_8_vec v_82 = lanes_1_1_2_8_vec_cos(v_81);
  for (long long i_59 = 0; i_59 < 6; i_59 += 1) {
    double l_19s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_19s[k] = k_25[k_24[i_59]];
    lanes_1_1_2_8_vec l_19 = *(const lanes_1_1_2_8_vec_mem*)l_19s;
    *(lanes_1_1_2_8_vec_mem*)(&s17[(((i_59 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_82 * l_19);
  }
  int64_t v123[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v123[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 0));
  double l_20s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_20s[k] = physics[(v123[k] + 0)];
  lanes_1_1_2_8_vec l_20 = *(const lanes_1_1_2_8_vec_mem*)l_20s;
  double l_21s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_21s[k] = physics[(v123[k] + 1)];
  lanes_1_1_2_8_vec l_21 = *(const lanes_1_1_2_8_vec_mem*)l_21s;
  *(lanes_1_1_2_8_vec_mem*)(&s18[(((0 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_20 + l_21);
  lanes_1_1_2_8_vec v_83 = lanes_1_1_2_8_vec_sin(v_81);
  lanes_1_1_2_8_vec v_84 = (v_78 * v_83);
  lanes_1_1_2_8_vec l_22 = *(const lanes_1_1_2_8_vec_mem*)(&s13[((0 * SCALY_WIDTH_1_1_2_8) + 0)]);
  lanes_1_1_2_8_vec v_85 = l_22;
  lanes_1_1_2_8_vec v_86 = lanes_1_1_2_8_vec_cos(v_80);
  lanes_1_1_2_8_vec v_87 = (v_85 * v_86);
  lanes_1_1_2_8_vec v_88 = (v_84 / v_87);
  lanes_1_1_2_8_vec l_23 = *(const lanes_1_1_2_8_vec_mem*)(&s18[((0 * SCALY_WIDTH_1_1_2_8) + 0)]);
  lanes_1_1_2_8_vec v_89 = l_23;
  lanes_1_1_2_8_vec v_90 = lanes_1_1_2_8_vec_sin(v_80);
  for (long long i_60 = 0; i_60 < 6; i_60 += 1) {
    int64_t v352[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v352[k] = ((i_60 * SCALY_WIDTH_1_1_2_8) + k);
    double l_24s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_24s[k] = k_20[k_22[i_60]];
    lanes_1_1_2_8_vec l_24 = *(const lanes_1_1_2_8_vec_mem*)l_24s;
    lanes_1_1_2_8_vec l_25 = *(const lanes_1_1_2_8_vec_mem*)(&s17[v352[0]]);
    double l_26s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_26s[k] = k_20[k_26[i_60]];
    lanes_1_1_2_8_vec l_26 = *(const lanes_1_1_2_8_vec_mem*)l_26s;
    *(lanes_1_1_2_8_vec_mem*)(&s19[(v352[0]) + 0]) = ((((l_24 * v_83) + (v_78 * l_25)) + (v_88 * (v_89 * (v_90 * l_26)))) / v_87);
  }
  lanes_1_1_2_8_vec l_27 = *(const lanes_1_1_2_8_vec_mem*)(&s16[((0 * SCALY_WIDTH_1_1_2_8) + 0)]);
  lanes_1_1_2_8_vec v_91 = l_27;
  for (long long i_61 = 0; i_61 < 6; i_61 += 1) {
    int64_t v353[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v353[k] = ((i_61 * SCALY_WIDTH_1_1_2_8) + k);
    double l_28s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_28s[k] = k_20[k_22[i_61]];
    lanes_1_1_2_8_vec l_28 = *(const lanes_1_1_2_8_vec_mem*)l_28s;
    double l_29s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_29s[k] = k_20[k_23[i_61]];
    lanes_1_1_2_8_vec l_29 = *(const lanes_1_1_2_8_vec_mem*)l_29s;
    lanes_1_1_2_8_vec l_30 = *(const lanes_1_1_2_8_vec_mem*)(&s19[v353[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s20[(v353[0]) + 0]) = (((l_28 * v_79) + (v_78 * (v_77 * l_29))) - (v_91 * l_30));
  }
  double l_31s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_31s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 2)];
  lanes_1_1_2_8_vec l_31 = *(const lanes_1_1_2_8_vec_mem*)l_31s;
  lanes_1_1_2_8_vec v_92 = l_31;
  lanes_1_1_2_8_vec v_93 = lanes_1_1_2_8_vec_sin(v_92);
  lanes_1_1_2_8_vec v_94 = (v_78 * v_77);
  lanes_1_1_2_8_vec v_95 = lanes_1_1_2_8_vec_cos(v_92);
  lanes_1_1_2_8_vec v_96 = (v_78 * v_79);
  lanes_1_1_2_8_vec l_32 = *(const lanes_1_1_2_8_vec_mem*)(&s12[((0 * SCALY_WIDTH_1_1_2_8) + 0)]);
  lanes_1_1_2_8_vec v_97 = l_32;
  lanes_1_1_2_8_vec v_98 = (v_97 * v_88);
  lanes_1_1_2_8_vec v_99 = (v_96 - v_98);
  for (long long i_62 = 0; i_62 < 6; i_62 += 1) {
    double l_33s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_33s[k] = k_20[k_27[i_62]];
    lanes_1_1_2_8_vec l_33 = *(const lanes_1_1_2_8_vec_mem*)l_33s;
    lanes_1_1_2_8_vec v124 = l_33;
    int64_t v354[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v354[k] = ((i_62 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_34 = *(const lanes_1_1_2_8_vec_mem*)(&s15[v354[0]]);
    lanes_1_1_2_8_vec l_35 = *(const lanes_1_1_2_8_vec_mem*)(&s20[v354[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s21[(v354[0]) + 0]) = (((l_34 * v_93) + (v_94 * (v_95 * v124))) + ((l_35 * v_95) - (v_99 * (v_93 * v124))));
  }
  for (long long i_63 = 0; i_63 < 6; i_63 += 1) {
    double l_36s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_36s[k] = k_20[k_27[i_63]];
    lanes_1_1_2_8_vec l_36 = *(const lanes_1_1_2_8_vec_mem*)l_36s;
    lanes_1_1_2_8_vec v125 = l_36;
    int64_t v355[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v355[k] = ((i_63 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_37 = *(const lanes_1_1_2_8_vec_mem*)(&s15[v355[0]]);
    lanes_1_1_2_8_vec l_38 = *(const lanes_1_1_2_8_vec_mem*)(&s20[v355[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s22[(v355[0]) + 0]) = (((l_37 * v_95) - (v_94 * (v_93 * v125))) - ((l_38 * v_93) + (v_99 * (v_95 * v125))));
  }
  lanes_1_1_2_8_vec v_100 = (v_94 * v_93);
  lanes_1_1_2_8_vec v_101 = (v_99 * v_95);
  lanes_1_1_2_8_vec v_102 = (v_100 + v_101);
  double l_39s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_39s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 3)];
  lanes_1_1_2_8_vec l_39 = *(const lanes_1_1_2_8_vec_mem*)l_39s;
  lanes_1_1_2_8_vec v_103 = l_39;
  double l_40s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_40s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 4)];
  lanes_1_1_2_8_vec l_40 = *(const lanes_1_1_2_8_vec_mem*)l_40s;
  lanes_1_1_2_8_vec v_104 = l_40;
  lanes_1_1_2_8_vec v_105 = lanes_1_1_2_8_vec_cos(v_104);
  lanes_1_1_2_8_vec v_106 = (v_103 * v_105);
  double l_41s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_41s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 2)];
  lanes_1_1_2_8_vec l_41 = *(const lanes_1_1_2_8_vec_mem*)l_41s;
  lanes_1_1_2_8_vec v_107 = l_41;
  lanes_1_1_2_8_vec v_108 = lanes_1_1_2_8_vec_sin(v_107);
  lanes_1_1_2_8_vec v_109 = (v_106 * v_108);
  lanes_1_1_2_8_vec v_110 = lanes_1_1_2_8_vec_sin(v_104);
  lanes_1_1_2_8_vec v_111 = (v_103 * v_110);
  double l_42s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_42s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 5)];
  lanes_1_1_2_8_vec l_42 = *(const lanes_1_1_2_8_vec_mem*)l_42s;
  lanes_1_1_2_8_vec v_112 = l_42;
  lanes_1_1_2_8_vec v_113 = (v_104 - v_112);
  lanes_1_1_2_8_vec v_114 = lanes_1_1_2_8_vec_sin(v_113);
  lanes_1_1_2_8_vec v_115 = (v_103 * v_114);
  lanes_1_1_2_8_vec v_116 = lanes_1_1_2_8_vec_cos(v_112);
  lanes_1_1_2_8_vec v_117 = (v_85 * v_116);
  lanes_1_1_2_8_vec v_118 = (v_115 / v_117);
  lanes_1_1_2_8_vec v_119 = (v_97 * v_118);
  lanes_1_1_2_8_vec v_120 = (v_111 - v_119);
  lanes_1_1_2_8_vec v_121 = lanes_1_1_2_8_vec_cos(v_107);
  lanes_1_1_2_8_vec v_122 = (v_120 * v_121);
  lanes_1_1_2_8_vec v_123 = (v_109 + v_122);
  lanes_1_1_2_8_vec v_124 = (v_102 - v_123);
  lanes_1_1_2_8_vec v_125 = (v_94 * v_95);
  lanes_1_1_2_8_vec v_126 = (v_99 * v_93);
  lanes_1_1_2_8_vec v_127 = (v_125 - v_126);
  lanes_1_1_2_8_vec v_128 = (v_106 * v_121);
  lanes_1_1_2_8_vec v_129 = (v_120 * v_108);
  lanes_1_1_2_8_vec v_130 = (v_128 - v_129);
  lanes_1_1_2_8_vec v_131 = (v_127 - v_130);
  lanes_1_1_2_8_vec v_132 = (v_55 * v_124);
  lanes_1_1_2_8_vec v_133 = (v_59 * v_131);
  lanes_1_1_2_8_vec v_134 = (v_132 - v_133);
  lanes_1_1_2_8_vec v_135 = (v_134 / v_62);
  for (long long i_64 = 0; i_64 < 6; i_64 += 1) {
    int64_t v356[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v356[k] = ((i_64 * SCALY_WIDTH_1_1_2_8) + k);
    double l_43s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_43s[k] = k_20[k_19[i_64]];
    lanes_1_1_2_8_vec l_43 = *(const lanes_1_1_2_8_vec_mem*)l_43s;
    lanes_1_1_2_8_vec l_44 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v356[0]]);
    double l_45s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_45s[k] = k_20[k_21[i_64]];
    lanes_1_1_2_8_vec l_45 = *(const lanes_1_1_2_8_vec_mem*)l_45s;
    lanes_1_1_2_8_vec l_46 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v356[0]]);
    lanes_1_1_2_8_vec l_47 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v356[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s23[(v356[0]) + 0]) = (((((l_43 * v_124) + (v_55 * l_44)) - ((l_45 * v_131) + (v_59 * l_46))) - (v_135 * l_47)) / v_62);
  }
  lanes_1_1_2_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_12[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec v_136 = lanes_1_1_2_8_vec_pow(v_69, b_12);
  lanes_1_1_2_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_13[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec v_137 = (b_13 * v_136);
  lanes_1_1_2_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_14[k] = 4.0;
  lanes_1_1_2_8_vec v_138 = lanes_1_1_2_8_vec_pow(v_137, b_14);
  lanes_1_1_2_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_15[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_139 = (v_74 / b_15);
  lanes_1_1_2_8_vec v_140 = (v_139 * v_135);
  lanes_1_1_2_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_16[k] = 4.0;
  lanes_1_1_2_8_vec v_141 = lanes_1_1_2_8_vec_pow(v_140, b_16);
  lanes_1_1_2_8_vec v_142 = (v_138 + v_141);
  lanes_1_1_2_8_vec v_143 = lanes_1_1_2_8_vec_sqrt(v_142);
  lanes_1_1_2_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_17[k] = 0.5;
  lanes_1_1_2_8_vec v_144 = (b_17 / v_143);
  lanes_1_1_2_8_vec v_145 = (v_137 * v_137);
  lanes_1_1_2_8_vec v_146 = (v_145 * v_137);
  lanes_1_1_2_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_18[k] = 4.0;
  lanes_1_1_2_8_vec v_147 = (b_18 * v_146);
  lanes_1_1_2_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_19[k] = -0.16449999999999998;
  lanes_1_1_2_8_vec v_148 = lanes_1_1_2_8_vec_pow(v_69, b_19);
  lanes_1_1_2_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_20[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec v_149 = (b_20 * v_148);
  lanes_1_1_2_8_vec v_150 = (v_140 * v_140);
  lanes_1_1_2_8_vec v_151 = (v_150 * v_140);
  lanes_1_1_2_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_21[k] = 4.0;
  lanes_1_1_2_8_vec v_152 = (b_21 * v_151);
  for (long long i_65 = 0; i_65 < 6; i_65 += 1) {
    int64_t v357[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v357[k] = ((i_65 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec b_22;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_22[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec l_48 = *(const lanes_1_1_2_8_vec_mem*)(&s11[v357[0]]);
    lanes_1_1_2_8_vec l_49 = *(const lanes_1_1_2_8_vec_mem*)(&s14[v357[0]]);
    lanes_1_1_2_8_vec l_50 = *(const lanes_1_1_2_8_vec_mem*)(&s23[v357[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s24[(v357[0]) + 0]) = (v_144 * ((v_147 * (b_22 * (v_149 * l_48))) + (v_152 * ((l_49 * v_135) + (v_139 * l_50)))));
  }
  lanes_1_1_2_8_vec l_51;
  if (n == SCALY_WIDTH_1_1_2_8) l_51 = *(const lanes_1_1_2_8_vec_mem*)(&s6[((0 + (i * 1)) + 0)]);
  else for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_51[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 1)) + 0)];
  lanes_1_1_2_8_vec v_153 = l_51;
  lanes_1_1_2_8_vec v_154 = (v_66 / v_69);
  lanes_1_1_2_8_vec v_155 = lanes_1_1_2_8_vec_sqrt(v_143);
  lanes_1_1_2_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_23[k] = 0.5;
  lanes_1_1_2_8_vec v_156 = (b_23 / v_155);
  lanes_1_1_2_8_vec v_157 = (v_153 * v_154);
  lanes_1_1_2_8_vec v_158 = (v_157 * v_156);
  for (long long i_66 = 0; i_66 < 6; i_66 += 1) {
    lanes_1_1_2_8_vec l_52 = *(const lanes_1_1_2_8_vec_mem*)(&s24[((i_66 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v126 = l_52;
    int64_t v358[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v358[k] = ((i_66 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_53 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v358[0]]);
    lanes_1_1_2_8_vec l_54 = *(const lanes_1_1_2_8_vec_mem*)(&s11[v358[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s25[(v358[0]) + 0]) = (((((v_153 * ((l_53 - (v_154 * l_54)) / v_69)) * v_156) - (v_157 * ((v_156 * (v_156 * v126)) / v_155))) * v_144) - (v_158 * ((v_144 * v126) / v_143)));
  }
  lanes_1_1_2_8_vec v_159 = (v_158 * v_144);
  lanes_1_1_2_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_24[k] = 2.0;
  lanes_1_1_2_8_vec v_160 = (b_24 * v_140);
  for (long long i_67 = 0; i_67 < 6; i_67 += 1) {
    int64_t v570[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v570[k] = ((i_67 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_55 = *(const lanes_1_1_2_8_vec_mem*)(&s14[v570[0]]);
    lanes_1_1_2_8_vec l_56 = *(const lanes_1_1_2_8_vec_mem*)(&s23[v570[0]]);
    lanes_1_1_2_8_vec v127 = ((l_55 * v_135) + (v_139 * l_56));
    int64_t v359[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v359[k] = ((i_67 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_57 = *(const lanes_1_1_2_8_vec_mem*)(&s25[v359[0]]);
    lanes_1_1_2_8_vec b_25;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_25[k] = 4.0;
    *(lanes_1_1_2_8_vec_mem*)(&s26[(v359[0]) + 0]) = ((l_57 * v_152) + (v_159 * (b_25 * (((v_160 * v127) * v_140) + (v_150 * v127)))));
  }
  lanes_1_1_2_8_vec v_161 = (v_159 * v_152);
  lanes_1_1_2_8_vec v_162 = (v_161 * v_135);
  lanes_1_1_2_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_26[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_163 = (v_162 / b_26);
  lanes_1_1_2_8_vec v_164 = (v_163 * v_75);
  lanes_1_1_2_8_vec v_165 = (v_161 * v_139);
  lanes_1_1_2_8_vec v_166 = (v_165 * v_135);
  lanes_1_1_2_8_vec v_167 = (v_166 / v_62);
  lanes_1_1_2_8_vec v_168 = (v_153 * v_155);
  lanes_1_1_2_8_vec v_169 = (v_168 / v_69);
  lanes_1_1_2_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_27[k] = 2.0;
  lanes_1_1_2_8_vec v_170 = (b_27 * v_137);
  lanes_1_1_2_8_vec v_171 = (v_159 * v_147);
  lanes_1_1_2_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_28[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec v_172 = (v_171 * b_28);
  lanes_1_1_2_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_29[k] = -1.1644999999999999;
  lanes_1_1_2_8_vec v_173 = lanes_1_1_2_8_vec_pow(v_69, b_29);
  lanes_1_1_2_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_30[k] = -0.16449999999999998;
  lanes_1_1_2_8_vec v_174 = (b_30 * v_173);
  lanes_1_1_2_8_vec v_175 = (v_168 * v_154);
  lanes_1_1_2_8_vec v_176 = (v_175 / v_69);
  lanes_1_1_2_8_vec v_177 = (v_164 * v_72);
  lanes_1_1_2_8_vec v_178 = (v_172 * v_149);
  lanes_1_1_2_8_vec v_179 = (v_177 + v_178);
  lanes_1_1_2_8_vec v_180 = (v_179 - v_176);
  lanes_1_1_2_8_vec v_181 = (v_180 * v_70);
  lanes_1_1_2_8_vec v_182 = (v_55 * v_131);
  lanes_1_1_2_8_vec v_183 = (v_59 * v_124);
  lanes_1_1_2_8_vec v_184 = (v_182 + v_183);
  lanes_1_1_2_8_vec v_185 = (v_184 / v_62);
  lanes_1_1_2_8_vec v_186 = (v_153 * v_185);
  lanes_1_1_2_8_vec v_187 = (v_186 / v_62);
  lanes_1_1_2_8_vec v_188 = (v_164 * v_69);
  lanes_1_1_2_8_vec v_189 = (v_188 - v_167);
  lanes_1_1_2_8_vec v_190 = (v_181 * v_66);
  lanes_1_1_2_8_vec v_191 = (v_169 + v_190);
  lanes_1_1_2_8_vec v_192 = (v_191 + v_190);
  lanes_1_1_2_8_vec v_193 = (v_189 + v_192);
  lanes_1_1_2_8_vec v_194 = (v_193 - v_187);
  for (long long i_68 = 0; i_68 < 6; i_68 += 1) {
    lanes_1_1_2_8_vec l_58 = *(const lanes_1_1_2_8_vec_mem*)(&s26[((i_68 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v128 = l_58;
    lanes_1_1_2_8_vec l_59 = *(const lanes_1_1_2_8_vec_mem*)(&s23[((i_68 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v129 = l_59;
    lanes_1_1_2_8_vec l_60 = *(const lanes_1_1_2_8_vec_mem*)(&s11[((i_68 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v130 = l_60;
    lanes_1_1_2_8_vec l_61 = *(const lanes_1_1_2_8_vec_mem*)(&s10[((i_68 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v131 = l_61;
    lanes_1_1_2_8_vec b_31;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_31[k] = 2.2799999999999998;
    lanes_1_1_2_8_vec v132 = (((((v128 * v_135) + (v_161 * v129)) / b_31) * v_75) - (v_163 * ((v_75 * (v_75 * ((v130 * v_72) + (v_69 * v131)))) / v_74)));
    lanes_1_1_2_8_vec l_62 = *(const lanes_1_1_2_8_vec_mem*)(&s24[((i_68 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v133 = (v_153 * (v_156 * l_62));
    lanes_1_1_2_8_vec b_32;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_32[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec v134 = (b_32 * (v_149 * v130));
    lanes_1_1_2_8_vec l_63 = *(const lanes_1_1_2_8_vec_mem*)(&s25[((i_68 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec b_33;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_33[k] = 4.0;
    lanes_1_1_2_8_vec b_34;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_34[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec b_35;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_35[k] = 0.83550000000000002;
    lanes_1_1_2_8_vec v135 = ((((((((v132 * v_72) + (v_164 * v131)) + (((((l_63 * v_147) + (v_159 * (b_33 * (((v_170 * v134) * v_137) + (v_145 * v134))))) * b_34) * v_149) + (v_172 * (b_35 * (v_174 * v130))))) - ((((v133 * v_154) + (v_168 * ((v131 - (v_154 * v130)) / v_69))) - (v_176 * v130)) / v_69)) * v_70) - (v_180 * ((v_70 * v130) / v_69))) * v_66) + (v_181 * v131));
    int64_t v360[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v360[k] = ((i_68 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_64 = *(const lanes_1_1_2_8_vec_mem*)(&s14[v360[0]]);
    double l_65s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_65s[k] = k_20[k_19[i_68]];
    lanes_1_1_2_8_vec l_65 = *(const lanes_1_1_2_8_vec_mem*)l_65s;
    lanes_1_1_2_8_vec l_66 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v360[0]]);
    double l_67s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_67s[k] = k_20[k_21[i_68]];
    lanes_1_1_2_8_vec l_67 = *(const lanes_1_1_2_8_vec_mem*)l_67s;
    lanes_1_1_2_8_vec l_68 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v360[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s27[(v360[0]) + 0]) = (((((((v132 * v_69) + (v_164 * v130)) - ((((((v128 * v_139) + (v_161 * l_64)) * v_135) + (v_165 * v129)) - (v_167 * v131)) / v_62)) + ((((v133 - (v_169 * v130)) / v_69) + v135) + v135)) - (((v_153 * (((((l_65 * v_131) + (v_55 * l_66)) + ((l_67 * v_124) + (v_59 * l_68))) - (v_185 * v131)) / v_62)) - (v_187 * v131)) / v_62)) * v_63) - (v_194 * ((v_63 * v131) / v_62)));
  }
  lanes_1_1_2_8_vec v_195 = (v_165 / v_62);
  for (long long i_69 = 0; i_69 < 6; i_69 += 1) {
    int64_t v361[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v361[k] = ((i_69 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_69 = *(const lanes_1_1_2_8_vec_mem*)(&s26[v361[0]]);
    lanes_1_1_2_8_vec l_70 = *(const lanes_1_1_2_8_vec_mem*)(&s14[v361[0]]);
    lanes_1_1_2_8_vec l_71 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v361[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s28[(v361[0]) + 0]) = ((((l_69 * v_139) + (v_161 * l_70)) - (v_195 * l_71)) / v_62);
  }
  lanes_1_1_2_8_vec v_196 = (v_153 / v_62);
  for (long long i_70 = 0; i_70 < 6; i_70 += 1) {
    int64_t v362[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v362[k] = ((i_70 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_72 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v362[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s29[(v362[0]) + 0]) = ((v_196 * l_72) / v_62);
  }
  lanes_1_1_2_8_vec v_197 = (v_194 * v_63);
  for (long long i_71 = 0; i_71 < 6; i_71 += 1) {
    lanes_1_1_2_8_vec l_73 = *(const lanes_1_1_2_8_vec_mem*)(&s27[((i_71 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_74s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_74s[k] = k_20[k_21[i_71]];
    lanes_1_1_2_8_vec l_74 = *(const lanes_1_1_2_8_vec_mem*)l_74s;
    lanes_1_1_2_8_vec v136 = ((l_73 * v_59) + (v_197 * l_74));
    int64_t v363[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v363[k] = ((i_71 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_75 = *(const lanes_1_1_2_8_vec_mem*)(&s28[v363[0]]);
    lanes_1_1_2_8_vec l_76 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v363[0]]);
    lanes_1_1_2_8_vec l_77 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v363[0]]);
    lanes_1_1_2_8_vec l_78 = *(const lanes_1_1_2_8_vec_mem*)(&s29[v363[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s30[(v363[0]) + 0]) = (((v136 - ((l_75 * v_131) + (v_195 * l_76))) + v136) + ((v_196 * l_77) - (l_78 * v_124)));
  }
  for (long long i_72 = 0; i_72 < 6; i_72 += 1) {
    lanes_1_1_2_8_vec l_79 = *(const lanes_1_1_2_8_vec_mem*)(&s30[((i_72 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_72 * 14) + 92) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_79;
  }
  for (long long i_73 = 0; i_73 < 6; i_73 += 1) {
    int64_t v364[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v364[k] = ((i_73 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_80 = *(const lanes_1_1_2_8_vec_mem*)(&s28[v364[0]]);
    double l_81s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_81s[k] = k_20[k_19[i_73]];
    lanes_1_1_2_8_vec l_81 = *(const lanes_1_1_2_8_vec_mem*)l_81s;
    double l_82s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_82s[k] = k_20[k_21[i_73]];
    lanes_1_1_2_8_vec l_82 = *(const lanes_1_1_2_8_vec_mem*)l_82s;
    lanes_1_1_2_8_vec l_83 = *(const lanes_1_1_2_8_vec_mem*)(&s29[v364[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s31[(v364[0]) + 0]) = (((l_80 * v_55) + (v_195 * l_81)) + ((v_196 * l_82) - (l_83 * v_59)));
  }
  for (long long i_74 = 0; i_74 < 6; i_74 += 1) {
    int64_t v365[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v365[k] = ((i_74 * SCALY_WIDTH_1_1_2_8) + k);
    double l_84s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_84s[k] = k_20[k_19[i_74]];
    lanes_1_1_2_8_vec l_84 = *(const lanes_1_1_2_8_vec_mem*)l_84s;
    lanes_1_1_2_8_vec l_85 = *(const lanes_1_1_2_8_vec_mem*)(&s29[v365[0]]);
    lanes_1_1_2_8_vec l_86 = *(const lanes_1_1_2_8_vec_mem*)(&s28[v365[0]]);
    double l_87s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_87s[k] = k_20[k_21[i_74]];
    lanes_1_1_2_8_vec l_87 = *(const lanes_1_1_2_8_vec_mem*)l_87s;
    *(lanes_1_1_2_8_vec_mem*)(&s32[(v365[0]) + 0]) = (((v_196 * l_84) - (l_85 * v_55)) - ((l_86 * v_59) + (v_195 * l_87)));
  }
  lanes_1_1_2_8_vec v_198 = (v_195 * v_55);
  lanes_1_1_2_8_vec v_199 = (v_196 * v_59);
  lanes_1_1_2_8_vec v_200 = (v_198 + v_199);
  lanes_1_1_2_8_vec v_201 = (v_196 * v_55);
  lanes_1_1_2_8_vec v_202 = (v_195 * v_59);
  lanes_1_1_2_8_vec v_203 = (v_201 - v_202);
  for (long long i_75 = 0; i_75 < 6; i_75 += 1) {
    double l_88s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_88s[k] = k_20[k_27[i_75]];
    lanes_1_1_2_8_vec l_88 = *(const lanes_1_1_2_8_vec_mem*)l_88s;
    lanes_1_1_2_8_vec v137 = l_88;
    int64_t v366[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v366[k] = ((i_75 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_89 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v366[0]]);
    lanes_1_1_2_8_vec l_90 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v366[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s33[(v366[0]) + 0]) = (((l_89 * v_95) - (v_200 * (v_93 * v137))) - ((l_90 * v_93) + (v_203 * (v_95 * v137))));
  }
  lanes_1_1_2_8_vec v_204 = (v_200 * v_95);
  lanes_1_1_2_8_vec v_205 = (v_203 * v_93);
  lanes_1_1_2_8_vec v_206 = (v_204 - v_205);
  lanes_1_1_2_8_vec v_207 = (v_206 * v_97);
  lanes_1_1_2_8_vec v_208 = (v_207 / v_87);
  for (long long i_76 = 0; i_76 < 6; i_76 += 1) {
    int64_t v367[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v367[k] = ((i_76 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_91 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v367[0]]);
    double l_92s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_92s[k] = k_20[k_26[i_76]];
    lanes_1_1_2_8_vec l_92 = *(const lanes_1_1_2_8_vec_mem*)l_92s;
    *(lanes_1_1_2_8_vec_mem*)(&s34[(v367[0]) + 0]) = (((l_91 * v_91) + (v_208 * (v_89 * (v_90 * l_92)))) / v_87);
  }
  lanes_1_1_2_8_vec v_209 = (v_208 * v_78);
  for (long long i_77 = 0; i_77 < 6; i_77 += 1) {
    int64_t v368[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v368[k] = ((i_77 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_93 = *(const lanes_1_1_2_8_vec_mem*)(&s34[v368[0]]);
    double l_94s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_94s[k] = k_20[k_22[i_77]];
    lanes_1_1_2_8_vec l_94 = *(const lanes_1_1_2_8_vec_mem*)l_94s;
    double l_95s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_95s[k] = k_25[k_24[i_77]];
    lanes_1_1_2_8_vec l_95 = *(const lanes_1_1_2_8_vec_mem*)l_95s;
    *(lanes_1_1_2_8_vec_mem*)(&s35[(v368[0]) + 0]) = ((((l_93 * v_78) + (v_208 * l_94)) * v_82) - (v_209 * (v_83 * l_95)));
  }
  lanes_1_1_2_8_vec v_210 = (v_207 * v_88);
  lanes_1_1_2_8_vec v_211 = (v_210 / v_87);
  lanes_1_1_2_8_vec v_212 = (v_211 * v_85);
  for (long long i_78 = 0; i_78 < 6; i_78 += 1) {
    double l_96s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_96s[k] = k_20[k_26[i_78]];
    lanes_1_1_2_8_vec l_96 = *(const lanes_1_1_2_8_vec_mem*)l_96s;
    lanes_1_1_2_8_vec v138 = l_96;
    int64_t v369[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v369[k] = ((i_78 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_97 = *(const lanes_1_1_2_8_vec_mem*)(&s35[v369[0]]);
    lanes_1_1_2_8_vec l_98 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v369[0]]);
    lanes_1_1_2_8_vec l_99 = *(const lanes_1_1_2_8_vec_mem*)(&s19[v369[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_78 * 14) + 96) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_97 - ((((((((l_98 * v_91) * v_88) + (v_207 * l_99)) + (v_211 * (v_89 * (v_90 * v138)))) / v_87) * v_89) * v_90) + (v_212 * (v_86 * v138))));
  }
  lanes_1_1_2_8_vec v_213 = (v_200 * v_94);
  lanes_1_1_2_8_vec v_214 = (v_203 * v_99);
  lanes_1_1_2_8_vec v_215 = (v_213 - v_214);
  lanes_1_1_2_8_vec v_216 = (v_200 * v_99);
  lanes_1_1_2_8_vec v_217 = (v_203 * v_94);
  lanes_1_1_2_8_vec v_218 = (v_216 + v_217);
  for (long long i_79 = 0; i_79 < 6; i_79 += 1) {
    lanes_1_1_2_8_vec l_100 = *(const lanes_1_1_2_8_vec_mem*)(&s31[((i_79 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v139 = l_100;
    lanes_1_1_2_8_vec l_101 = *(const lanes_1_1_2_8_vec_mem*)(&s15[((i_79 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v140 = l_101;
    lanes_1_1_2_8_vec l_102 = *(const lanes_1_1_2_8_vec_mem*)(&s32[((i_79 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v141 = l_102;
    lanes_1_1_2_8_vec l_103 = *(const lanes_1_1_2_8_vec_mem*)(&s20[((i_79 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v142 = l_103;
    double l_104s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_104s[k] = k_20[k_27[i_79]];
    lanes_1_1_2_8_vec l_104 = *(const lanes_1_1_2_8_vec_mem*)l_104s;
    lanes_1_1_2_8_vec v143 = l_104;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_79 * 14) + 93) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v139 * v_94) + (v_200 * v140)) - ((v141 * v_99) + (v_203 * v142))) * v_95) - (v_215 * (v_93 * v143))) - (((((v139 * v_99) + (v_200 * v142)) + ((v141 * v_94) + (v_203 * v140))) * v_93) + (v_218 * (v_95 * v143))));
  }
  for (long long i_80 = 0; i_80 < 6; i_80 += 1) {
    double l_105s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_105s[k] = k_20[k_27[i_80]];
    lanes_1_1_2_8_vec l_105 = *(const lanes_1_1_2_8_vec_mem*)l_105s;
    lanes_1_1_2_8_vec v144 = l_105;
    int64_t v370[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v370[k] = ((i_80 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_106 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v370[0]]);
    lanes_1_1_2_8_vec l_107 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v370[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s36[(v370[0]) + 0]) = (((l_106 * v_93) + (v_200 * (v_95 * v144))) + ((l_107 * v_95) - (v_203 * (v_93 * v144))));
  }
  lanes_1_1_2_8_vec v_219 = (v_206 * v_78);
  lanes_1_1_2_8_vec v_220 = (v_200 * v_93);
  lanes_1_1_2_8_vec v_221 = (v_203 * v_95);
  lanes_1_1_2_8_vec v_222 = (v_220 + v_221);
  lanes_1_1_2_8_vec v_223 = (v_222 * v_78);
  for (long long i_81 = 0; i_81 < 6; i_81 += 1) {
    double l_108s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_108s[k] = k_20[k_22[i_81]];
    lanes_1_1_2_8_vec l_108 = *(const lanes_1_1_2_8_vec_mem*)l_108s;
    lanes_1_1_2_8_vec v145 = l_108;
    double l_109s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_109s[k] = k_20[k_23[i_81]];
    lanes_1_1_2_8_vec l_109 = *(const lanes_1_1_2_8_vec_mem*)l_109s;
    lanes_1_1_2_8_vec v146 = l_109;
    int64_t v371[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v371[k] = ((i_81 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_110 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v371[0]]);
    lanes_1_1_2_8_vec l_111 = *(const lanes_1_1_2_8_vec_mem*)(&s35[v371[0]]);
    lanes_1_1_2_8_vec l_112 = *(const lanes_1_1_2_8_vec_mem*)(&s36[v371[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_81 * 14) + 95) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((l_110 * v_78) + (v_206 * v145)) * v_77) - (v_219 * (v_79 * v146))) - l_111) - ((((l_112 * v_78) + (v_222 * v145)) * v_79) + (v_223 * (v_77 * v146))));
  }
  for (long long i_82 = 0; i_82 < 6; i_82 += 1) {
    double l_113s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_113s[k] = k_20[k_23[i_82]];
    lanes_1_1_2_8_vec l_113 = *(const lanes_1_1_2_8_vec_mem*)l_113s;
    lanes_1_1_2_8_vec v147 = l_113;
    int64_t v372[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v372[k] = ((i_82 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_114 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v372[0]]);
    lanes_1_1_2_8_vec l_115 = *(const lanes_1_1_2_8_vec_mem*)(&s34[v372[0]]);
    lanes_1_1_2_8_vec l_116 = *(const lanes_1_1_2_8_vec_mem*)(&s17[v372[0]]);
    lanes_1_1_2_8_vec l_117 = *(const lanes_1_1_2_8_vec_mem*)(&s36[v372[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_82 * 14) + 94) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((l_114 * v_79) + (v_206 * (v_77 * v147))) - ((l_115 * v_83) + (v_208 * l_116))) + ((l_117 * v_77) - (v_222 * (v_79 * v147))));
  }
  for (long long i_83 = 0; i_83 < 6; i_83 += 1) {
    lanes_1_1_2_8_vec l_118 = *(const lanes_1_1_2_8_vec_mem*)(&s27[((i_83 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_119s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_119s[k] = k_20[k_19[i_83]];
    lanes_1_1_2_8_vec l_119 = *(const lanes_1_1_2_8_vec_mem*)l_119s;
    lanes_1_1_2_8_vec v148 = ((l_118 * v_55) + (v_197 * l_119));
    int64_t v373[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v373[k] = ((i_83 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_120 = *(const lanes_1_1_2_8_vec_mem*)(&s28[v373[0]]);
    lanes_1_1_2_8_vec l_121 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v373[0]]);
    lanes_1_1_2_8_vec l_122 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v373[0]]);
    lanes_1_1_2_8_vec l_123 = *(const lanes_1_1_2_8_vec_mem*)(&s29[v373[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s37[(v373[0]) + 0]) = (((((l_120 * v_124) + (v_195 * l_121)) + v148) + v148) + ((v_196 * l_122) - (l_123 * v_131)));
  }
  for (long long i_84 = 0; i_84 < 6; i_84 += 1) {
    lanes_1_1_2_8_vec l_124 = *(const lanes_1_1_2_8_vec_mem*)(&s37[((i_84 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_84 * 14) + 91) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_124;
  }
  for (long long i_85 = 0; i_85 < 6; i_85 += 1) {
    lanes_1_1_2_8_vec b_36;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_36[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_85 * 14) + 90) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b_36;
  }
  for (long long i_86 = 0; i_86 < 6; i_86 += 1) {
    lanes_1_1_2_8_vec l_125 = *(const lanes_1_1_2_8_vec_mem*)(&s30[((i_86 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_86 * 14) + 85) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_125);
  }
  for (long long i_87 = 0; i_87 < 6; i_87 += 1) {
    int64_t v374[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v374[k] = ((i_87 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_126 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v374[0]]);
    lanes_1_1_2_8_vec l_127 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v374[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s38[(v374[0]) + 0]) = ((((l_126 * v_108) - (l_127 * v_121)) * v_91) / v_117);
  }
  lanes_1_1_2_8_vec v_224 = lanes_1_1_2_8_vec_cos(v_113);
  for (long long i_88 = 0; i_88 < 6; i_88 += 1) {
    int64_t v375[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v375[k] = ((i_88 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_128 = *(const lanes_1_1_2_8_vec_mem*)(&s38[v375[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s39[(v375[0]) + 0]) = ((l_128 * v_103) * v_224);
  }
  lanes_1_1_2_8_vec v_225 = lanes_1_1_2_8_vec_sin(v_112);
  for (long long i_89 = 0; i_89 < 6; i_89 += 1) {
    int64_t v376[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v376[k] = ((i_89 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_129 = *(const lanes_1_1_2_8_vec_mem*)(&s39[v376[0]]);
    lanes_1_1_2_8_vec l_130 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v376[0]]);
    lanes_1_1_2_8_vec l_131 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v376[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_89 * 14) + 89) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_129 - (((((((l_130 * v_108) - (l_131 * v_121)) * v_91) * v_118) / v_117) * v_89) * v_225));
  }
  for (long long i_90 = 0; i_90 < 6; i_90 += 1) {
    lanes_1_1_2_8_vec l_132 = *(const lanes_1_1_2_8_vec_mem*)(&s32[((i_90 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v149 = l_132;
    lanes_1_1_2_8_vec l_133 = *(const lanes_1_1_2_8_vec_mem*)(&s31[((i_90 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v150 = l_133;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_90 * 14) + 86) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((v149 * v_120) - (v150 * v_106)) * v_121) - (((-(v150 * v_120)) - (v149 * v_106)) * v_108));
  }
  for (long long i_91 = 0; i_91 < 6; i_91 += 1) {
    lanes_1_1_2_8_vec l_134 = *(const lanes_1_1_2_8_vec_mem*)(&s32[((i_91 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v151 = l_134;
    lanes_1_1_2_8_vec l_135 = *(const lanes_1_1_2_8_vec_mem*)(&s31[((i_91 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v152 = l_135;
    lanes_1_1_2_8_vec l_136 = *(const lanes_1_1_2_8_vec_mem*)(&s39[((i_91 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_91 * 14) + 88) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v151 * v_108) - (v152 * v_121)) * v_103) * v_105) - l_136) - ((((-(v152 * v_108)) - (v151 * v_121)) * v_103) * v_110));
  }
  for (long long i_92 = 0; i_92 < 6; i_92 += 1) {
    lanes_1_1_2_8_vec l_137 = *(const lanes_1_1_2_8_vec_mem*)(&s32[((i_92 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v153 = l_137;
    lanes_1_1_2_8_vec l_138 = *(const lanes_1_1_2_8_vec_mem*)(&s31[((i_92 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v154 = l_138;
    lanes_1_1_2_8_vec l_139 = *(const lanes_1_1_2_8_vec_mem*)(&s38[((i_92 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_92 * 14) + 87) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (((((v153 * v_108) - (v154 * v_121)) * v_110) - (l_139 * v_114)) + (((-(v154 * v_108)) - (v153 * v_121)) * v_105));
  }
  for (long long i_93 = 0; i_93 < 6; i_93 += 1) {
    lanes_1_1_2_8_vec l_140 = *(const lanes_1_1_2_8_vec_mem*)(&s37[((i_93 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_93 * 14) + 84) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_140);
  }
  for (long long i_94 = 0; i_94 < 6; i_94 += 1) {
    lanes_1_1_2_8_vec b_37;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_37[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_94 * 14) + 13) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b_37;
  }
  for (long long i_95 = 0; i_95 < 6; i_95 += 1) {
    double l_141s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_141s[k] = k_28[k_19[i_95]];
    lanes_1_1_2_8_vec l_141 = *(const lanes_1_1_2_8_vec_mem*)l_141s;
    double l_142s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_142s[k] = k_28[k_21[i_95]];
    lanes_1_1_2_8_vec l_142 = *(const lanes_1_1_2_8_vec_mem*)l_142s;
    *(lanes_1_1_2_8_vec_mem*)(&s40[(((i_95 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_63 * ((v_64 * l_141) + (v_65 * l_142)));
  }
  for (long long i_96 = 0; i_96 < 6; i_96 += 1) {
    int64_t v377[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v377[k] = ((i_96 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_143 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v377[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s41[(v377[0]) + 0]) = (v_70 * (v_71 * l_143));
  }
  for (long long i_97 = 0; i_97 < 6; i_97 += 1) {
    int64_t v378[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v378[k] = ((i_97 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_144 = *(const lanes_1_1_2_8_vec_mem*)(&s41[v378[0]]);
    lanes_1_1_2_8_vec l_145 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v378[0]]);
    lanes_1_1_2_8_vec b_38;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_38[k] = 2.2799999999999998;
    *(lanes_1_1_2_8_vec_mem*)(&s42[(v378[0]) + 0]) = ((v_75 * ((l_144 * v_72) + (v_69 * l_145))) / b_38);
  }
  for (long long i_98 = 0; i_98 < 6; i_98 += 1) {
    double l_146s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_146s[k] = k_20[k_22[i_98]];
    lanes_1_1_2_8_vec l_146 = *(const lanes_1_1_2_8_vec_mem*)l_146s;
    double l_147s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_147s[k] = k_20[k_23[i_98]];
    lanes_1_1_2_8_vec l_147 = *(const lanes_1_1_2_8_vec_mem*)l_147s;
    *(lanes_1_1_2_8_vec_mem*)(&s43[(((i_98 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((l_146 * v_105) - (v_103 * (v_110 * l_147)));
  }
  for (long long i_99 = 0; i_99 < 6; i_99 += 1) {
    double l_148s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_148s[k] = k_25[k_24[i_99]];
    lanes_1_1_2_8_vec l_148 = *(const lanes_1_1_2_8_vec_mem*)l_148s;
    *(lanes_1_1_2_8_vec_mem*)(&s44[(((i_99 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_224 * l_148);
  }
  for (long long i_100 = 0; i_100 < 6; i_100 += 1) {
    int64_t v379[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v379[k] = ((i_100 * SCALY_WIDTH_1_1_2_8) + k);
    double l_149s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_149s[k] = k_20[k_22[i_100]];
    lanes_1_1_2_8_vec l_149 = *(const lanes_1_1_2_8_vec_mem*)l_149s;
    lanes_1_1_2_8_vec l_150 = *(const lanes_1_1_2_8_vec_mem*)(&s44[v379[0]]);
    double l_151s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_151s[k] = k_20[k_26[i_100]];
    lanes_1_1_2_8_vec l_151 = *(const lanes_1_1_2_8_vec_mem*)l_151s;
    *(lanes_1_1_2_8_vec_mem*)(&s45[(v379[0]) + 0]) = ((((l_149 * v_114) + (v_103 * l_150)) + (v_118 * (v_89 * (v_225 * l_151)))) / v_117);
  }
  for (long long i_101 = 0; i_101 < 6; i_101 += 1) {
    int64_t v380[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v380[k] = ((i_101 * SCALY_WIDTH_1_1_2_8) + k);
    double l_152s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_152s[k] = k_20[k_22[i_101]];
    lanes_1_1_2_8_vec l_152 = *(const lanes_1_1_2_8_vec_mem*)l_152s;
    double l_153s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_153s[k] = k_20[k_23[i_101]];
    lanes_1_1_2_8_vec l_153 = *(const lanes_1_1_2_8_vec_mem*)l_153s;
    lanes_1_1_2_8_vec l_154 = *(const lanes_1_1_2_8_vec_mem*)(&s45[v380[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s46[(v380[0]) + 0]) = (((l_152 * v_110) + (v_103 * (v_105 * l_153))) - (v_91 * l_154));
  }
  for (long long i_102 = 0; i_102 < 6; i_102 += 1) {
    double l_155s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_155s[k] = k_20[k_27[i_102]];
    lanes_1_1_2_8_vec l_155 = *(const lanes_1_1_2_8_vec_mem*)l_155s;
    lanes_1_1_2_8_vec v155 = l_155;
    int64_t v381[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v381[k] = ((i_102 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_156 = *(const lanes_1_1_2_8_vec_mem*)(&s43[v381[0]]);
    lanes_1_1_2_8_vec l_157 = *(const lanes_1_1_2_8_vec_mem*)(&s46[v381[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s47[(v381[0]) + 0]) = (((l_156 * v_108) + (v_106 * (v_121 * v155))) + ((l_157 * v_121) - (v_120 * (v_108 * v155))));
  }
  for (long long i_103 = 0; i_103 < 6; i_103 += 1) {
    double l_158s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_158s[k] = k_20[k_27[i_103]];
    lanes_1_1_2_8_vec l_158 = *(const lanes_1_1_2_8_vec_mem*)l_158s;
    lanes_1_1_2_8_vec v156 = l_158;
    int64_t v382[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v382[k] = ((i_103 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_159 = *(const lanes_1_1_2_8_vec_mem*)(&s43[v382[0]]);
    lanes_1_1_2_8_vec l_160 = *(const lanes_1_1_2_8_vec_mem*)(&s46[v382[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s48[(v382[0]) + 0]) = (((l_159 * v_121) - (v_106 * (v_108 * v156))) - ((l_160 * v_108) + (v_120 * (v_121 * v156))));
  }
  for (long long i_104 = 0; i_104 < 6; i_104 += 1) {
    int64_t v383[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v383[k] = ((i_104 * SCALY_WIDTH_1_1_2_8) + k);
    double l_161s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_161s[k] = k_28[k_19[i_104]];
    lanes_1_1_2_8_vec l_161 = *(const lanes_1_1_2_8_vec_mem*)l_161s;
    lanes_1_1_2_8_vec l_162 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v383[0]]);
    double l_163s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_163s[k] = k_28[k_21[i_104]];
    lanes_1_1_2_8_vec l_163 = *(const lanes_1_1_2_8_vec_mem*)l_163s;
    lanes_1_1_2_8_vec l_164 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v383[0]]);
    lanes_1_1_2_8_vec l_165 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v383[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s49[(v383[0]) + 0]) = (((((l_161 * v_124) - (v_55 * l_162)) - ((l_163 * v_131) - (v_59 * l_164))) - (v_135 * l_165)) / v_62);
  }
  for (long long i_105 = 0; i_105 < 6; i_105 += 1) {
    int64_t v384[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v384[k] = ((i_105 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec b_39;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_39[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec l_166 = *(const lanes_1_1_2_8_vec_mem*)(&s41[v384[0]]);
    lanes_1_1_2_8_vec l_167 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v384[0]]);
    lanes_1_1_2_8_vec l_168 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v384[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s50[(v384[0]) + 0]) = (v_144 * ((v_147 * (b_39 * (v_149 * l_166))) + (v_152 * ((l_167 * v_135) + (v_139 * l_168)))));
  }
  for (long long i_106 = 0; i_106 < 6; i_106 += 1) {
    lanes_1_1_2_8_vec l_169 = *(const lanes_1_1_2_8_vec_mem*)(&s50[((i_106 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v157 = l_169;
    int64_t v385[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v385[k] = ((i_106 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_170 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v385[0]]);
    lanes_1_1_2_8_vec l_171 = *(const lanes_1_1_2_8_vec_mem*)(&s41[v385[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s51[(v385[0]) + 0]) = (((((v_153 * ((l_170 - (v_154 * l_171)) / v_69)) * v_156) - (v_157 * ((v_156 * (v_156 * v157)) / v_155))) * v_144) - (v_158 * ((v_144 * v157) / v_143)));
  }
  for (long long i_107 = 0; i_107 < 6; i_107 += 1) {
    int64_t v571[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v571[k] = ((i_107 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_172 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v571[0]]);
    lanes_1_1_2_8_vec l_173 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v571[0]]);
    lanes_1_1_2_8_vec v158 = ((l_172 * v_135) + (v_139 * l_173));
    int64_t v386[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v386[k] = ((i_107 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_174 = *(const lanes_1_1_2_8_vec_mem*)(&s51[v386[0]]);
    lanes_1_1_2_8_vec b_40;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_40[k] = 4.0;
    *(lanes_1_1_2_8_vec_mem*)(&s52[(v386[0]) + 0]) = ((l_174 * v_152) + (v_159 * (b_40 * (((v_160 * v158) * v_140) + (v_150 * v158)))));
  }
  for (long long i_108 = 0; i_108 < 6; i_108 += 1) {
    lanes_1_1_2_8_vec l_175 = *(const lanes_1_1_2_8_vec_mem*)(&s52[((i_108 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v159 = l_175;
    lanes_1_1_2_8_vec l_176 = *(const lanes_1_1_2_8_vec_mem*)(&s49[((i_108 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v160 = l_176;
    lanes_1_1_2_8_vec l_177 = *(const lanes_1_1_2_8_vec_mem*)(&s41[((i_108 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v161 = l_177;
    lanes_1_1_2_8_vec l_178 = *(const lanes_1_1_2_8_vec_mem*)(&s40[((i_108 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v162 = l_178;
    lanes_1_1_2_8_vec b_41;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_41[k] = 2.2799999999999998;
    lanes_1_1_2_8_vec v163 = (((((v159 * v_135) + (v_161 * v160)) / b_41) * v_75) - (v_163 * ((v_75 * (v_75 * ((v161 * v_72) + (v_69 * v162)))) / v_74)));
    lanes_1_1_2_8_vec l_179 = *(const lanes_1_1_2_8_vec_mem*)(&s50[((i_108 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v164 = (v_153 * (v_156 * l_179));
    lanes_1_1_2_8_vec b_42;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_42[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec v165 = (b_42 * (v_149 * v161));
    lanes_1_1_2_8_vec l_180 = *(const lanes_1_1_2_8_vec_mem*)(&s51[((i_108 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec b_43;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_43[k] = 4.0;
    lanes_1_1_2_8_vec b_44;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_44[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec b_45;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_45[k] = 0.83550000000000002;
    lanes_1_1_2_8_vec v166 = ((((((((v163 * v_72) + (v_164 * v162)) + (((((l_180 * v_147) + (v_159 * (b_43 * (((v_170 * v165) * v_137) + (v_145 * v165))))) * b_44) * v_149) + (v_172 * (b_45 * (v_174 * v161))))) - ((((v164 * v_154) + (v_168 * ((v162 - (v_154 * v161)) / v_69))) - (v_176 * v161)) / v_69)) * v_70) - (v_180 * ((v_70 * v161) / v_69))) * v_66) + (v_181 * v162));
    int64_t v387[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v387[k] = ((i_108 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_181 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v387[0]]);
    double l_182s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_182s[k] = k_28[k_19[i_108]];
    lanes_1_1_2_8_vec l_182 = *(const lanes_1_1_2_8_vec_mem*)l_182s;
    lanes_1_1_2_8_vec l_183 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v387[0]]);
    double l_184s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_184s[k] = k_28[k_21[i_108]];
    lanes_1_1_2_8_vec l_184 = *(const lanes_1_1_2_8_vec_mem*)l_184s;
    lanes_1_1_2_8_vec l_185 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v387[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s53[(v387[0]) + 0]) = (((((((v163 * v_69) + (v_164 * v161)) - ((((((v159 * v_139) + (v_161 * l_181)) * v_135) + (v_165 * v160)) - (v_167 * v162)) / v_62)) + ((((v164 - (v_169 * v161)) / v_69) + v166) + v166)) - (((v_153 * (((((l_182 * v_131) - (v_55 * l_183)) + ((l_184 * v_124) - (v_59 * l_185))) - (v_185 * v162)) / v_62)) - (v_187 * v162)) / v_62)) * v_63) - (v_194 * ((v_63 * v162) / v_62)));
  }
  for (long long i_109 = 0; i_109 < 6; i_109 += 1) {
    int64_t v388[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v388[k] = ((i_109 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_186 = *(const lanes_1_1_2_8_vec_mem*)(&s52[v388[0]]);
    lanes_1_1_2_8_vec l_187 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v388[0]]);
    lanes_1_1_2_8_vec l_188 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v388[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s54[(v388[0]) + 0]) = ((((l_186 * v_139) + (v_161 * l_187)) - (v_195 * l_188)) / v_62);
  }
  for (long long i_110 = 0; i_110 < 6; i_110 += 1) {
    int64_t v389[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v389[k] = ((i_110 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_189 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v389[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s55[(v389[0]) + 0]) = ((v_196 * l_189) / v_62);
  }
  for (long long i_111 = 0; i_111 < 6; i_111 += 1) {
    lanes_1_1_2_8_vec l_190 = *(const lanes_1_1_2_8_vec_mem*)(&s53[((i_111 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_191s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_191s[k] = k_28[k_21[i_111]];
    lanes_1_1_2_8_vec l_191 = *(const lanes_1_1_2_8_vec_mem*)l_191s;
    lanes_1_1_2_8_vec v167 = ((l_190 * v_59) + (v_197 * l_191));
    int64_t v390[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v390[k] = ((i_111 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_192 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v390[0]]);
    lanes_1_1_2_8_vec l_193 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v390[0]]);
    lanes_1_1_2_8_vec l_194 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v390[0]]);
    lanes_1_1_2_8_vec l_195 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v390[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s56[(v390[0]) + 0]) = (((v167 - ((l_192 * v_131) - (v_195 * l_193))) + v167) + ((-(l_194 * v_124)) - (v_196 * l_195)));
  }
  for (long long i_112 = 0; i_112 < 6; i_112 += 1) {
    lanes_1_1_2_8_vec l_196 = *(const lanes_1_1_2_8_vec_mem*)(&s56[((i_112 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_112 * 14) + 8) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_196;
  }
  for (long long i_113 = 0; i_113 < 6; i_113 += 1) {
    int64_t v391[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v391[k] = ((i_113 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_197 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v391[0]]);
    double l_198s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_198s[k] = k_28[k_19[i_113]];
    lanes_1_1_2_8_vec l_198 = *(const lanes_1_1_2_8_vec_mem*)l_198s;
    double l_199s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_199s[k] = k_28[k_21[i_113]];
    lanes_1_1_2_8_vec l_199 = *(const lanes_1_1_2_8_vec_mem*)l_199s;
    lanes_1_1_2_8_vec l_200 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v391[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s57[(v391[0]) + 0]) = (((l_197 * v_55) + (v_195 * l_198)) + ((v_196 * l_199) - (l_200 * v_59)));
  }
  for (long long i_114 = 0; i_114 < 6; i_114 += 1) {
    int64_t v392[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v392[k] = ((i_114 * SCALY_WIDTH_1_1_2_8) + k);
    double l_201s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_201s[k] = k_28[k_19[i_114]];
    lanes_1_1_2_8_vec l_201 = *(const lanes_1_1_2_8_vec_mem*)l_201s;
    lanes_1_1_2_8_vec l_202 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v392[0]]);
    lanes_1_1_2_8_vec l_203 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v392[0]]);
    double l_204s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_204s[k] = k_28[k_21[i_114]];
    lanes_1_1_2_8_vec l_204 = *(const lanes_1_1_2_8_vec_mem*)l_204s;
    *(lanes_1_1_2_8_vec_mem*)(&s58[(v392[0]) + 0]) = (((v_196 * l_201) - (l_202 * v_55)) - ((l_203 * v_59) + (v_195 * l_204)));
  }
  for (long long i_115 = 0; i_115 < 6; i_115 += 1) {
    int64_t v393[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v393[k] = ((i_115 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_205 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v393[0]]);
    lanes_1_1_2_8_vec l_206 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v393[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s59[(v393[0]) + 0]) = ((((l_205 * v_95) - (l_206 * v_93)) * v_91) / v_87);
  }
  for (long long i_116 = 0; i_116 < 6; i_116 += 1) {
    int64_t v394[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v394[k] = ((i_116 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_207 = *(const lanes_1_1_2_8_vec_mem*)(&s59[v394[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s60[(v394[0]) + 0]) = ((l_207 * v_78) * v_82);
  }
  for (long long i_117 = 0; i_117 < 6; i_117 += 1) {
    int64_t v395[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v395[k] = ((i_117 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_208 = *(const lanes_1_1_2_8_vec_mem*)(&s60[v395[0]]);
    lanes_1_1_2_8_vec l_209 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v395[0]]);
    lanes_1_1_2_8_vec l_210 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v395[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_117 * 14) + 12) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_208 - (((((((l_209 * v_95) - (l_210 * v_93)) * v_91) * v_88) / v_87) * v_89) * v_90));
  }
  for (long long i_118 = 0; i_118 < 6; i_118 += 1) {
    lanes_1_1_2_8_vec l_211 = *(const lanes_1_1_2_8_vec_mem*)(&s57[((i_118 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v168 = l_211;
    lanes_1_1_2_8_vec l_212 = *(const lanes_1_1_2_8_vec_mem*)(&s58[((i_118 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v169 = l_212;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_118 * 14) + 9) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((v168 * v_94) - (v169 * v_99)) * v_95) - (((v168 * v_99) + (v169 * v_94)) * v_93));
  }
  for (long long i_119 = 0; i_119 < 6; i_119 += 1) {
    lanes_1_1_2_8_vec l_213 = *(const lanes_1_1_2_8_vec_mem*)(&s57[((i_119 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v170 = l_213;
    lanes_1_1_2_8_vec l_214 = *(const lanes_1_1_2_8_vec_mem*)(&s58[((i_119 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v171 = l_214;
    lanes_1_1_2_8_vec l_215 = *(const lanes_1_1_2_8_vec_mem*)(&s60[((i_119 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_119 * 14) + 11) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v170 * v_95) - (v171 * v_93)) * v_78) * v_77) - l_215) - ((((v170 * v_93) + (v171 * v_95)) * v_78) * v_79));
  }
  for (long long i_120 = 0; i_120 < 6; i_120 += 1) {
    lanes_1_1_2_8_vec l_216 = *(const lanes_1_1_2_8_vec_mem*)(&s57[((i_120 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v172 = l_216;
    lanes_1_1_2_8_vec l_217 = *(const lanes_1_1_2_8_vec_mem*)(&s58[((i_120 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v173 = l_217;
    lanes_1_1_2_8_vec l_218 = *(const lanes_1_1_2_8_vec_mem*)(&s59[((i_120 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_120 * 14) + 10) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (((((v172 * v_95) - (v173 * v_93)) * v_79) - (l_218 * v_83)) + (((v172 * v_93) + (v173 * v_95)) * v_77));
  }
  for (long long i_121 = 0; i_121 < 6; i_121 += 1) {
    lanes_1_1_2_8_vec l_219 = *(const lanes_1_1_2_8_vec_mem*)(&s53[((i_121 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_220s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_220s[k] = k_28[k_19[i_121]];
    lanes_1_1_2_8_vec l_220 = *(const lanes_1_1_2_8_vec_mem*)l_220s;
    lanes_1_1_2_8_vec v174 = ((l_219 * v_55) + (v_197 * l_220));
    int64_t v396[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v396[k] = ((i_121 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_221 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v396[0]]);
    lanes_1_1_2_8_vec l_222 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v396[0]]);
    lanes_1_1_2_8_vec l_223 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v396[0]]);
    lanes_1_1_2_8_vec l_224 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v396[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s61[(v396[0]) + 0]) = (((((l_221 * v_124) - (v_195 * l_222)) + v174) + v174) + ((-(l_223 * v_131)) - (v_196 * l_224)));
  }
  for (long long i_122 = 0; i_122 < 6; i_122 += 1) {
    lanes_1_1_2_8_vec l_225 = *(const lanes_1_1_2_8_vec_mem*)(&s61[((i_122 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_122 * 14) + 7) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_225;
  }
  for (long long i_123 = 0; i_123 < 6; i_123 += 1) {
    lanes_1_1_2_8_vec b_46;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_46[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_123 * 14) + 6) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b_46;
  }
  for (long long i_124 = 0; i_124 < 6; i_124 += 1) {
    lanes_1_1_2_8_vec l_226 = *(const lanes_1_1_2_8_vec_mem*)(&s56[((i_124 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_124 * 14) + 1) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_226);
  }
  for (long long i_125 = 0; i_125 < 6; i_125 += 1) {
    double l_227s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_227s[k] = k_20[k_27[i_125]];
    lanes_1_1_2_8_vec l_227 = *(const lanes_1_1_2_8_vec_mem*)l_227s;
    lanes_1_1_2_8_vec v175 = l_227;
    int64_t v397[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v397[k] = ((i_125 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_228 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v397[0]]);
    lanes_1_1_2_8_vec l_229 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v397[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s62[(v397[0]) + 0]) = (((l_228 * v_108) + (v_203 * (v_121 * v175))) - ((l_229 * v_121) - (v_200 * (v_108 * v175))));
  }
  lanes_1_1_2_8_vec v_226 = (v_203 * v_108);
  lanes_1_1_2_8_vec v_227 = (v_200 * v_121);
  lanes_1_1_2_8_vec v_228 = (v_226 - v_227);
  lanes_1_1_2_8_vec v_229 = (v_228 * v_97);
  lanes_1_1_2_8_vec v_230 = (v_229 / v_117);
  for (long long i_126 = 0; i_126 < 6; i_126 += 1) {
    int64_t v398[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v398[k] = ((i_126 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_230 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v398[0]]);
    double l_231s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_231s[k] = k_20[k_26[i_126]];
    lanes_1_1_2_8_vec l_231 = *(const lanes_1_1_2_8_vec_mem*)l_231s;
    *(lanes_1_1_2_8_vec_mem*)(&s63[(v398[0]) + 0]) = (((l_230 * v_91) + (v_230 * (v_89 * (v_225 * l_231)))) / v_117);
  }
  lanes_1_1_2_8_vec v_231 = (v_230 * v_103);
  for (long long i_127 = 0; i_127 < 6; i_127 += 1) {
    int64_t v399[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v399[k] = ((i_127 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_232 = *(const lanes_1_1_2_8_vec_mem*)(&s63[v399[0]]);
    double l_233s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_233s[k] = k_20[k_22[i_127]];
    lanes_1_1_2_8_vec l_233 = *(const lanes_1_1_2_8_vec_mem*)l_233s;
    double l_234s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_234s[k] = k_25[k_24[i_127]];
    lanes_1_1_2_8_vec l_234 = *(const lanes_1_1_2_8_vec_mem*)l_234s;
    *(lanes_1_1_2_8_vec_mem*)(&s64[(v399[0]) + 0]) = ((((l_232 * v_103) + (v_230 * l_233)) * v_224) - (v_231 * (v_114 * l_234)));
  }
  lanes_1_1_2_8_vec v_232 = (v_229 * v_118);
  lanes_1_1_2_8_vec v_233 = (v_232 / v_117);
  lanes_1_1_2_8_vec v_234 = (v_233 * v_85);
  for (long long i_128 = 0; i_128 < 6; i_128 += 1) {
    double l_235s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_235s[k] = k_20[k_26[i_128]];
    lanes_1_1_2_8_vec l_235 = *(const lanes_1_1_2_8_vec_mem*)l_235s;
    lanes_1_1_2_8_vec v176 = l_235;
    int64_t v400[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v400[k] = ((i_128 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_236 = *(const lanes_1_1_2_8_vec_mem*)(&s64[v400[0]]);
    lanes_1_1_2_8_vec l_237 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v400[0]]);
    lanes_1_1_2_8_vec l_238 = *(const lanes_1_1_2_8_vec_mem*)(&s45[v400[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_128 * 14) + 5) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_236 - ((((((((l_237 * v_91) * v_118) + (v_229 * l_238)) + (v_233 * (v_89 * (v_225 * v176)))) / v_117) * v_89) * v_225) + (v_234 * (v_116 * v176))));
  }
  lanes_1_1_2_8_vec v_235 = (v_203 * v_120);
  lanes_1_1_2_8_vec v_236 = (v_200 * v_106);
  lanes_1_1_2_8_vec v_237 = (v_235 - v_236);
  lanes_1_1_2_8_vec v_238 = (v_200 * v_120);
  lanes_1_1_2_8_vec v_239 = (-v_238);
  lanes_1_1_2_8_vec v_240 = (v_203 * v_106);
  lanes_1_1_2_8_vec v_241 = (v_239 - v_240);
  for (long long i_129 = 0; i_129 < 6; i_129 += 1) {
    lanes_1_1_2_8_vec l_239 = *(const lanes_1_1_2_8_vec_mem*)(&s58[((i_129 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v177 = l_239;
    lanes_1_1_2_8_vec l_240 = *(const lanes_1_1_2_8_vec_mem*)(&s46[((i_129 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v178 = l_240;
    lanes_1_1_2_8_vec l_241 = *(const lanes_1_1_2_8_vec_mem*)(&s57[((i_129 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v179 = l_241;
    lanes_1_1_2_8_vec l_242 = *(const lanes_1_1_2_8_vec_mem*)(&s43[((i_129 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v180 = l_242;
    double l_243s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_243s[k] = k_20[k_27[i_129]];
    lanes_1_1_2_8_vec l_243 = *(const lanes_1_1_2_8_vec_mem*)l_243s;
    lanes_1_1_2_8_vec v181 = l_243;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_129 * 14) + 2) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v177 * v_120) + (v_203 * v178)) - ((v179 * v_106) + (v_200 * v180))) * v_121) - (v_237 * (v_108 * v181))) - ((((-((v179 * v_120) + (v_200 * v178))) - ((v177 * v_106) + (v_203 * v180))) * v_108) + (v_241 * (v_121 * v181))));
  }
  for (long long i_130 = 0; i_130 < 6; i_130 += 1) {
    double l_244s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_244s[k] = k_20[k_27[i_130]];
    lanes_1_1_2_8_vec l_244 = *(const lanes_1_1_2_8_vec_mem*)l_244s;
    lanes_1_1_2_8_vec v182 = l_244;
    int64_t v401[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v401[k] = ((i_130 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_245 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v401[0]]);
    lanes_1_1_2_8_vec l_246 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v401[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s65[(v401[0]) + 0]) = ((-((l_245 * v_108) + (v_200 * (v_121 * v182)))) - ((l_246 * v_121) - (v_203 * (v_108 * v182))));
  }
  lanes_1_1_2_8_vec v_242 = (v_228 * v_103);
  lanes_1_1_2_8_vec v_243 = (v_200 * v_108);
  lanes_1_1_2_8_vec v_244 = (-v_243);
  lanes_1_1_2_8_vec v_245 = (v_203 * v_121);
  lanes_1_1_2_8_vec v_246 = (v_244 - v_245);
  lanes_1_1_2_8_vec v_247 = (v_246 * v_103);
  for (long long i_131 = 0; i_131 < 6; i_131 += 1) {
    double l_247s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_247s[k] = k_20[k_22[i_131]];
    lanes_1_1_2_8_vec l_247 = *(const lanes_1_1_2_8_vec_mem*)l_247s;
    lanes_1_1_2_8_vec v183 = l_247;
    double l_248s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_248s[k] = k_20[k_23[i_131]];
    lanes_1_1_2_8_vec l_248 = *(const lanes_1_1_2_8_vec_mem*)l_248s;
    lanes_1_1_2_8_vec v184 = l_248;
    int64_t v402[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v402[k] = ((i_131 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_249 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v402[0]]);
    lanes_1_1_2_8_vec l_250 = *(const lanes_1_1_2_8_vec_mem*)(&s64[v402[0]]);
    lanes_1_1_2_8_vec l_251 = *(const lanes_1_1_2_8_vec_mem*)(&s65[v402[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_131 * 14) + 4) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((l_249 * v_103) + (v_228 * v183)) * v_105) - (v_242 * (v_110 * v184))) - l_250) - ((((l_251 * v_103) + (v_246 * v183)) * v_110) + (v_247 * (v_105 * v184))));
  }
  for (long long i_132 = 0; i_132 < 6; i_132 += 1) {
    double l_252s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_252s[k] = k_20[k_23[i_132]];
    lanes_1_1_2_8_vec l_252 = *(const lanes_1_1_2_8_vec_mem*)l_252s;
    lanes_1_1_2_8_vec v185 = l_252;
    int64_t v403[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v403[k] = ((i_132 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_253 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v403[0]]);
    lanes_1_1_2_8_vec l_254 = *(const lanes_1_1_2_8_vec_mem*)(&s63[v403[0]]);
    lanes_1_1_2_8_vec l_255 = *(const lanes_1_1_2_8_vec_mem*)(&s44[v403[0]]);
    lanes_1_1_2_8_vec l_256 = *(const lanes_1_1_2_8_vec_mem*)(&s65[v403[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_132 * 14) + 3) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((l_253 * v_110) + (v_228 * (v_105 * v185))) - ((l_254 * v_114) + (v_230 * l_255))) + ((l_256 * v_105) - (v_246 * (v_110 * v185))));
  }
  for (long long i_133 = 0; i_133 < 6; i_133 += 1) {
    lanes_1_1_2_8_vec l_257 = *(const lanes_1_1_2_8_vec_mem*)(&s61[((i_133 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[((((i_133 * 14) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_257);
  }
  for (long long i_134 = 0; i_134 < 168; i_134 += 1) {
    int64_t v186 = (0 + i_134);
    lanes_1_1_2_8_vec l_258 = *(const lanes_1_1_2_8_vec_mem*)(&s8[((v186 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec r = l_258;
    for (long long k = 0; k < n; ++k) s7[(((((i + k) < 27 ? (i + k) : 27) * 168) + v186)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_16(long long i, long long n, const double* physics, const double* s1, double* s10, double* s11, double* s12, double* s13, double* s14, const double* s2, double* s3, double* s8, double* s9) {
  int64_t v241[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v241[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  int64_t v561[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v561[k] = ((0 * SCALY_WIDTH_2_4_8_8) + k);
  lanes_2_4_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b[k] = 0.0;
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((6 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = b;
  double ls[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) ls[k] = physics[(v241[k] + 4)];
  lanes_2_4_8_8_vec l = *(const lanes_2_4_8_8_vec_mem*)ls;
  lanes_2_4_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_2[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s9[(v561[0]) + 0]) = (l + b_2);
  double l_2s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_2s[k] = physics[(v241[k] + 5)];
  lanes_2_4_8_8_vec l_2 = *(const lanes_2_4_8_8_vec_mem*)l_2s;
  lanes_2_4_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_3[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s10[(v561[0]) + 0]) = (l_2 - b_3);
  int64_t v189[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v189[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 4));
  double l_3s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_3s[k] = s2[(v189[k] + 0)];
  lanes_2_4_8_8_vec l_3 = *(const lanes_2_4_8_8_vec_mem*)l_3s;
  lanes_2_4_8_8_vec v190 = l_3;
  double l_4s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_4s[k] = s1[((0 + (((i + k) < 7 ? (i + k) : 7) * 7)) + 0)];
  lanes_2_4_8_8_vec l_4 = *(const lanes_2_4_8_8_vec_mem*)l_4s;
  lanes_2_4_8_8_vec v191 = l_4;
  lanes_2_4_8_8_vec l_5 = *(const lanes_2_4_8_8_vec_mem*)(&s9[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v192 = (v191 - l_5);
  lanes_2_4_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_4[k] = 1e-08;
  lanes_2_4_8_8_vec v193 = lanes_2_4_8_8_vec_sqrt(((v192 * v192) + b_4));
  lanes_2_4_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_5[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_6[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v194 = (v190 * (b_5 * lanes_2_4_8_8_vec_pow(v193, b_6)));
  lanes_2_4_8_8_vec v195 = (v192 / v193);
  lanes_2_4_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_7[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_8[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_9[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_10[k] = 0.5;
  lanes_2_4_8_8_vec v196 = ((((((v190 * v195) * b_7) * (b_8 * lanes_2_4_8_8_vec_pow(v193, b_9))) - ((v194 * v195) / v193)) * (b_10 / v193)) * v192);
  double l_6s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_6s[k] = s2[(v189[k] + 1)];
  lanes_2_4_8_8_vec l_6 = *(const lanes_2_4_8_8_vec_mem*)l_6s;
  lanes_2_4_8_8_vec v197 = l_6;
  lanes_2_4_8_8_vec l_7 = *(const lanes_2_4_8_8_vec_mem*)(&s10[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v198 = (l_7 - v191);
  lanes_2_4_8_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_11[k] = 1e-08;
  lanes_2_4_8_8_vec v199 = lanes_2_4_8_8_vec_sqrt(((v198 * v198) + b_11));
  lanes_2_4_8_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_12[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_13[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v200 = (v197 * (b_12 * lanes_2_4_8_8_vec_pow(v199, b_13)));
  lanes_2_4_8_8_vec v201 = (v198 / v199);
  lanes_2_4_8_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_14[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_15[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_16[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_17[k] = 0.5;
  lanes_2_4_8_8_vec v202 = ((((((v197 * v201) * b_14) * (b_15 * lanes_2_4_8_8_vec_pow(v199, b_16))) - ((v200 * v201) / v199)) * (b_17 / v199)) * v198);
  int64_t v562[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v562[k] = ((0 * SCALY_WIDTH_2_4_8_8) + k);
  *(lanes_2_4_8_8_vec_mem*)(&s8[(v562[0]) + 0]) = ((((v194 / v193) + v196) + v196) - (((v200 / v199) + v202) + v202));
  double l_8s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_8s[k] = physics[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + 0)];
  lanes_2_4_8_8_vec l_8 = *(const lanes_2_4_8_8_vec_mem*)l_8s;
  *(lanes_2_4_8_8_vec_mem*)(&s11[(v562[0]) + 0]) = l_8;
  int64_t v203[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v203[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  double l_9s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_9s[k] = physics[(v203[k] + 0)];
  lanes_2_4_8_8_vec l_9 = *(const lanes_2_4_8_8_vec_mem*)l_9s;
  double l_10s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_10s[k] = physics[(v203[k] + 1)];
  lanes_2_4_8_8_vec l_10 = *(const lanes_2_4_8_8_vec_mem*)l_10s;
  *(lanes_2_4_8_8_vec_mem*)(&s12[(((0 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = (l_9 + l_10);
  int64_t v204[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v204[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 4));
  double l_11s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_11s[k] = s2[(v204[k] + 2)];
  lanes_2_4_8_8_vec l_11 = *(const lanes_2_4_8_8_vec_mem*)l_11s;
  double l_12s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_12s[k] = s2[(v204[k] + 3)];
  lanes_2_4_8_8_vec l_12 = *(const lanes_2_4_8_8_vec_mem*)l_12s;
  lanes_2_4_8_8_vec v205 = (l_11 - l_12);
  int64_t v206[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v206[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 7));
  double l_13s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_13s[k] = s1[(v206[k] + 2)];
  lanes_2_4_8_8_vec l_13 = *(const lanes_2_4_8_8_vec_mem*)l_13s;
  lanes_2_4_8_8_vec v207 = l_13;
  lanes_2_4_8_8_vec v208 = lanes_2_4_8_8_vec_cos(v207);
  double l_14s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_14s[k] = s2[(v204[k] + 0)];
  lanes_2_4_8_8_vec l_14 = *(const lanes_2_4_8_8_vec_mem*)l_14s;
  double l_15s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_15s[k] = s2[(v204[k] + 1)];
  lanes_2_4_8_8_vec l_15 = *(const lanes_2_4_8_8_vec_mem*)l_15s;
  lanes_2_4_8_8_vec v209 = (l_14 - l_15);
  lanes_2_4_8_8_vec v210 = lanes_2_4_8_8_vec_sin(v207);
  lanes_2_4_8_8_vec v211 = ((v205 * v208) - (v209 * v210));
  double l_16s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_16s[k] = s1[(v206[k] + 4)];
  lanes_2_4_8_8_vec l_16 = *(const lanes_2_4_8_8_vec_mem*)l_16s;
  lanes_2_4_8_8_vec v212 = l_16;
  lanes_2_4_8_8_vec v213 = lanes_2_4_8_8_vec_sin(v212);
  lanes_2_4_8_8_vec l_17 = *(const lanes_2_4_8_8_vec_mem*)(&s11[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v214 = l_17;
  lanes_2_4_8_8_vec l_18 = *(const lanes_2_4_8_8_vec_mem*)(&s12[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v215 = l_18;
  double l_19s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_19s[k] = s1[(v206[k] + 5)];
  lanes_2_4_8_8_vec l_19 = *(const lanes_2_4_8_8_vec_mem*)l_19s;
  lanes_2_4_8_8_vec v216 = l_19;
  lanes_2_4_8_8_vec v217 = (v215 * lanes_2_4_8_8_vec_cos(v216));
  lanes_2_4_8_8_vec v218 = ((v211 * v214) / v217);
  lanes_2_4_8_8_vec v219 = (v212 - v216);
  lanes_2_4_8_8_vec v220 = lanes_2_4_8_8_vec_sin(v219);
  lanes_2_4_8_8_vec v221 = ((v205 * v210) + (v209 * v208));
  lanes_2_4_8_8_vec v222 = lanes_2_4_8_8_vec_cos(v212);
  double l_20s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_20s[k] = s1[(v206[k] + 3)];
  lanes_2_4_8_8_vec l_20 = *(const lanes_2_4_8_8_vec_mem*)l_20s;
  lanes_2_4_8_8_vec v223 = l_20;
  lanes_2_4_8_8_vec v224 = ((v218 * v223) * lanes_2_4_8_8_vec_cos(v219));
  lanes_2_4_8_8_vec v225 = ((v223 * v220) / v217);
  lanes_2_4_8_8_vec v226 = ((v223 * v213) - (v214 * v225));
  int64_t v242[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v242[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  int64_t v563[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v563[k] = ((0 * SCALY_WIDTH_2_4_8_8) + k);
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((3 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = (((v211 * v213) - (v218 * v220)) + (v221 * v222));
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((4 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v211 * v223) * v222) - v224) - ((v221 * v223) * v213));
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((2 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v205 * (v223 * v222)) - (v209 * v226)) * v208) - (((v205 * v226) + (v209 * (v223 * v222))) * v210));
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((5 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = (v224 - (((((v211 * v214) * v225) / v217) * v215) * lanes_2_4_8_8_vec_sin(v216)));
  double l_21s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_21s[k] = physics[(v242[k] + 6)];
  lanes_2_4_8_8_vec l_21 = *(const lanes_2_4_8_8_vec_mem*)l_21s;
  lanes_2_4_8_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_18[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s13[(v563[0]) + 0]) = (l_21 + b_18);
  double l_22s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_22s[k] = physics[(v242[k] + 7)];
  lanes_2_4_8_8_vec l_22 = *(const lanes_2_4_8_8_vec_mem*)l_22s;
  lanes_2_4_8_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_19[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s14[(v563[0]) + 0]) = (l_22 - b_19);
  int64_t v227[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v227[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 4));
  double l_23s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_23s[k] = s2[(v227[k] + 2)];
  lanes_2_4_8_8_vec l_23 = *(const lanes_2_4_8_8_vec_mem*)l_23s;
  lanes_2_4_8_8_vec v228 = l_23;
  double l_24s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_24s[k] = s1[((0 + (((i + k) < 7 ? (i + k) : 7) * 7)) + 1)];
  lanes_2_4_8_8_vec l_24 = *(const lanes_2_4_8_8_vec_mem*)l_24s;
  lanes_2_4_8_8_vec v229 = l_24;
  lanes_2_4_8_8_vec l_25 = *(const lanes_2_4_8_8_vec_mem*)(&s13[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v230 = (v229 - l_25);
  lanes_2_4_8_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_20[k] = 1e-08;
  lanes_2_4_8_8_vec v231 = lanes_2_4_8_8_vec_sqrt(((v230 * v230) + b_20));
  lanes_2_4_8_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_21[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_22[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v232 = (v228 * (b_21 * lanes_2_4_8_8_vec_pow(v231, b_22)));
  lanes_2_4_8_8_vec v233 = (v230 / v231);
  lanes_2_4_8_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_23[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_24[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_25[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_26[k] = 0.5;
  lanes_2_4_8_8_vec v234 = ((((((v228 * v233) * b_23) * (b_24 * lanes_2_4_8_8_vec_pow(v231, b_25))) - ((v232 * v233) / v231)) * (b_26 / v231)) * v230);
  double l_26s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_26s[k] = s2[(v227[k] + 3)];
  lanes_2_4_8_8_vec l_26 = *(const lanes_2_4_8_8_vec_mem*)l_26s;
  lanes_2_4_8_8_vec v235 = l_26;
  lanes_2_4_8_8_vec l_27 = *(const lanes_2_4_8_8_vec_mem*)(&s14[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v236 = (l_27 - v229);
  lanes_2_4_8_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_27[k] = 1e-08;
  lanes_2_4_8_8_vec v237 = lanes_2_4_8_8_vec_sqrt(((v236 * v236) + b_27));
  lanes_2_4_8_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_28[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_29[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v238 = (v235 * (b_28 * lanes_2_4_8_8_vec_pow(v237, b_29)));
  lanes_2_4_8_8_vec v239 = (v236 / v237);
  lanes_2_4_8_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_30[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_31;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_31[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_32;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_32[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_33;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_33[k] = 0.5;
  lanes_2_4_8_8_vec v240 = ((((((v235 * v239) * b_30) * (b_31 * lanes_2_4_8_8_vec_pow(v237, b_32))) - ((v238 * v239) / v237)) * (b_33 / v237)) * v236);
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((1 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v232 / v231) + v234) + v234) - (((v238 / v237) + v240) + v240));
  for (long long i_145 = 0; i_145 < 7; i_145 += 1) {
    int64_t v243 = (0 + i_145);
    lanes_2_4_8_8_vec l_28 = *(const lanes_2_4_8_8_vec_mem*)(&s8[((v243 * SCALY_WIDTH_2_4_8_8) + 0)]);
    lanes_2_4_8_8_vec r = l_28;
    for (long long k = 0; k < n; ++k) s3[(((((i + k) < 7 ? (i + k) : 7) * 7) + v243)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_17(long long i, long long n, const double* physics, double* s1, double* s2, const double* s4, const double* s5, const double* s6, double* s8, double* s9) {
  lanes_1_2_4_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b[k] = 0.0;
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((6 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = b;
  lanes_1_2_4_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_2[k] = 0.0;
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((13 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = b_2;
  double ls[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) ls[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_2_4_8_vec l = *(const lanes_1_2_4_8_vec_mem*)ls;
  *(lanes_1_2_4_8_vec_mem*)(&s8[(((0 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = l;
  int64_t v244[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v244[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 0));
  double l_2s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_2s[k] = physics[(v244[k] + 0)];
  lanes_1_2_4_8_vec l_2 = *(const lanes_1_2_4_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_3s[k] = physics[(v244[k] + 1)];
  lanes_1_2_4_8_vec l_3 = *(const lanes_1_2_4_8_vec_mem*)l_3s;
  *(lanes_1_2_4_8_vec_mem*)(&s9[(((0 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (l_2 + l_3);
  lanes_1_2_4_8_vec l_4;
  if (n == SCALY_WIDTH_1_2_4_8) l_4 = *(const lanes_1_2_4_8_vec_mem*)(&s6[((0 + (i * 1)) + 0)]);
  else for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_4[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 1)) + 0)];
  lanes_1_2_4_8_vec v245 = l_4;
  int64_t v246[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v246[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 7));
  int64_t v247[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v247[k] = (v246[k] + 0);
  double l_5s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_5s[k] = s5[v247[k]];
  lanes_1_2_4_8_vec l_5 = *(const lanes_1_2_4_8_vec_mem*)l_5s;
  double l_6s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_6s[k] = s4[v247[k]];
  lanes_1_2_4_8_vec l_6 = *(const lanes_1_2_4_8_vec_mem*)l_6s;
  lanes_1_2_4_8_vec v248 = (l_5 - l_6);
  int64_t v249[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v249[k] = (v246[k] + 1);
  double l_7s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_7s[k] = s5[v249[k]];
  lanes_1_2_4_8_vec l_7 = *(const lanes_1_2_4_8_vec_mem*)l_7s;
  double l_8s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_8s[k] = s4[v249[k]];
  lanes_1_2_4_8_vec l_8 = *(const lanes_1_2_4_8_vec_mem*)l_8s;
  lanes_1_2_4_8_vec v250 = (l_7 - l_8);
  lanes_1_2_4_8_vec v251 = lanes_1_2_4_8_vec_sqrt(((v248 * v248) + (v250 * v250)));
  lanes_1_2_4_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_3[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec v252 = (v251 - b_3);
  lanes_1_2_4_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_4[k] = 0.0025000000000000005;
  lanes_1_2_4_8_vec v253 = lanes_1_2_4_8_vec_sqrt(((v252 * v252) + b_4));
  lanes_1_2_4_8_vec v254 = (v252 / v253);
  lanes_1_2_4_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_5[k] = 1.0099400000000001;
  lanes_1_2_4_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_6[k] = 0.83550000000000002;
  lanes_1_2_4_8_vec v255 = (b_5 * lanes_1_2_4_8_vec_pow(v253, b_6));
  lanes_1_2_4_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_7[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec v256 = (v251 + b_7);
  lanes_1_2_4_8_vec v257 = lanes_1_2_4_8_vec_sqrt((v253 * v256));
  lanes_1_2_4_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_8[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec v258 = (v257 / b_8);
  int64_t v259[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v259[k] = (v246[k] + 3);
  double l_9s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_9s[k] = s5[v259[k]];
  lanes_1_2_4_8_vec l_9 = *(const lanes_1_2_4_8_vec_mem*)l_9s;
  lanes_1_2_4_8_vec v260 = l_9;
  int64_t v261[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v261[k] = (v246[k] + 4);
  double l_10s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_10s[k] = s5[v261[k]];
  lanes_1_2_4_8_vec l_10 = *(const lanes_1_2_4_8_vec_mem*)l_10s;
  lanes_1_2_4_8_vec v262 = l_10;
  lanes_1_2_4_8_vec v263 = lanes_1_2_4_8_vec_cos(v262);
  lanes_1_2_4_8_vec v264 = (v260 * v263);
  int64_t v265[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v265[k] = (v246[k] + 2);
  double l_11s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_11s[k] = s5[v265[k]];
  lanes_1_2_4_8_vec l_11 = *(const lanes_1_2_4_8_vec_mem*)l_11s;
  lanes_1_2_4_8_vec v266 = l_11;
  lanes_1_2_4_8_vec v267 = lanes_1_2_4_8_vec_sin(v266);
  lanes_1_2_4_8_vec v268 = lanes_1_2_4_8_vec_sin(v262);
  lanes_1_2_4_8_vec l_12 = *(const lanes_1_2_4_8_vec_mem*)(&s8[((0 * SCALY_WIDTH_1_2_4_8) + 0)]);
  lanes_1_2_4_8_vec v269 = l_12;
  int64_t v270[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v270[k] = (v246[k] + 5);
  double l_13s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_13s[k] = s5[v270[k]];
  lanes_1_2_4_8_vec l_13 = *(const lanes_1_2_4_8_vec_mem*)l_13s;
  lanes_1_2_4_8_vec v271 = l_13;
  lanes_1_2_4_8_vec v272 = (v262 - v271);
  lanes_1_2_4_8_vec v273 = lanes_1_2_4_8_vec_sin(v272);
  lanes_1_2_4_8_vec l_14 = *(const lanes_1_2_4_8_vec_mem*)(&s9[((0 * SCALY_WIDTH_1_2_4_8) + 0)]);
  lanes_1_2_4_8_vec v274 = l_14;
  lanes_1_2_4_8_vec v275 = (v274 * lanes_1_2_4_8_vec_cos(v271));
  lanes_1_2_4_8_vec v276 = ((v260 * v273) / v275);
  lanes_1_2_4_8_vec v277 = ((v260 * v268) - (v269 * v276));
  lanes_1_2_4_8_vec v278 = lanes_1_2_4_8_vec_cos(v266);
  double l_15s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_15s[k] = s4[v259[k]];
  lanes_1_2_4_8_vec l_15 = *(const lanes_1_2_4_8_vec_mem*)l_15s;
  lanes_1_2_4_8_vec v279 = l_15;
  double l_16s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_16s[k] = s4[v261[k]];
  lanes_1_2_4_8_vec l_16 = *(const lanes_1_2_4_8_vec_mem*)l_16s;
  lanes_1_2_4_8_vec v280 = l_16;
  lanes_1_2_4_8_vec v281 = lanes_1_2_4_8_vec_cos(v280);
  lanes_1_2_4_8_vec v282 = (v279 * v281);
  double l_17s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_17s[k] = s4[v265[k]];
  lanes_1_2_4_8_vec l_17 = *(const lanes_1_2_4_8_vec_mem*)l_17s;
  lanes_1_2_4_8_vec v283 = l_17;
  lanes_1_2_4_8_vec v284 = lanes_1_2_4_8_vec_sin(v283);
  lanes_1_2_4_8_vec v285 = lanes_1_2_4_8_vec_sin(v280);
  double l_18s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_18s[k] = s4[v270[k]];
  lanes_1_2_4_8_vec l_18 = *(const lanes_1_2_4_8_vec_mem*)l_18s;
  lanes_1_2_4_8_vec v286 = l_18;
  lanes_1_2_4_8_vec v287 = (v280 - v286);
  lanes_1_2_4_8_vec v288 = lanes_1_2_4_8_vec_sin(v287);
  lanes_1_2_4_8_vec v289 = (v274 * lanes_1_2_4_8_vec_cos(v286));
  lanes_1_2_4_8_vec v290 = ((v279 * v288) / v289);
  lanes_1_2_4_8_vec v291 = ((v279 * v285) - (v269 * v290));
  lanes_1_2_4_8_vec v292 = lanes_1_2_4_8_vec_cos(v283);
  lanes_1_2_4_8_vec v293 = (((v264 * v267) + (v277 * v278)) - ((v282 * v284) + (v291 * v292)));
  lanes_1_2_4_8_vec v294 = (((v264 * v278) - (v277 * v267)) - ((v282 * v292) - (v291 * v284)));
  lanes_1_2_4_8_vec v295 = (((v248 * v293) - (v250 * v294)) / v251);
  lanes_1_2_4_8_vec v296 = (v258 * v295);
  lanes_1_2_4_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_9[k] = 4.0;
  lanes_1_2_4_8_vec v297 = lanes_1_2_4_8_vec_sqrt((lanes_1_2_4_8_vec_pow(v255, b_9) + lanes_1_2_4_8_vec_pow(v296, b_9)));
  lanes_1_2_4_8_vec v298 = lanes_1_2_4_8_vec_sqrt(v297);
  lanes_1_2_4_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_10[k] = 0.5;
  lanes_1_2_4_8_vec v299 = (((v245 * v254) * (b_10 / v298)) * (b_10 / v297));
  lanes_1_2_4_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_11[k] = 4.0;
  lanes_1_2_4_8_vec v300 = (v299 * (b_11 * ((v296 * v296) * v296)));
  lanes_1_2_4_8_vec v301 = ((v300 * v258) / v251);
  lanes_1_2_4_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_12[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_13[k] = 0.5;
  lanes_1_2_4_8_vec v302 = (((v300 * v295) / b_12) * (b_13 / v257));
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
  lanes_1_2_4_8_vec v303 = (((((v302 * v256) + (((v299 * (b_14 * ((v255 * v255) * v255))) * b_15) * (b_16 * lanes_1_2_4_8_vec_pow(v253, b_17)))) - (((v245 * v298) * v254) / v253)) * (b_18 / v253)) * v252);
  lanes_1_2_4_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_19[k] = 0.5;
  lanes_1_2_4_8_vec v304 = (((((v302 * v253) - (((v300 * v258) * v295) / v251)) + ((((v245 * v298) / v253) + v303) + v303)) - ((v245 * (((v248 * v294) + (v250 * v293)) / v251)) / v251)) * (b_19 / v251));
  lanes_1_2_4_8_vec v305 = (v245 / v251);
  lanes_1_2_4_8_vec v306 = ((((v301 * v293) + (v304 * v248)) + (v304 * v248)) + (v305 * v294));
  lanes_1_2_4_8_vec v307 = ((v301 * v248) + (v305 * v250));
  lanes_1_2_4_8_vec v308 = ((v305 * v248) - (v301 * v250));
  lanes_1_2_4_8_vec v309 = ((v307 * v278) - (v308 * v267));
  lanes_1_2_4_8_vec v310 = ((v309 * v269) / v275);
  lanes_1_2_4_8_vec v311 = ((v307 * v267) + (v308 * v278));
  lanes_1_2_4_8_vec v312 = ((v310 * v260) * lanes_1_2_4_8_vec_cos(v272));
  lanes_1_2_4_8_vec v313 = ((((v304 * v250) - (v301 * v294)) + (v304 * v250)) + (v305 * v293));
  lanes_1_2_4_8_vec v314 = ((v308 * v284) - (v307 * v292));
  lanes_1_2_4_8_vec v315 = ((v314 * v269) / v289);
  lanes_1_2_4_8_vec v316 = ((-(v307 * v284)) - (v308 * v292));
  lanes_1_2_4_8_vec v317 = ((v315 * v279) * lanes_1_2_4_8_vec_cos(v287));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((7 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = v306;
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((10 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (((v309 * v268) - (v310 * v273)) + (v311 * v263));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((11 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v309 * v260) * v263) - v312) - ((v311 * v260) * v268));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((9 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v307 * v264) - (v308 * v277)) * v278) - (((v307 * v277) + (v308 * v264)) * v267));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((12 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (v312 - (((((v309 * v269) * v276) / v275) * v274) * lanes_1_2_4_8_vec_sin(v271)));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((8 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = v313;
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((0 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (-v306);
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((3 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (((v314 * v285) - (v315 * v288)) + (v316 * v281));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((4 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v314 * v279) * v281) - v317) - ((v316 * v279) * v285));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((2 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v308 * v291) - (v307 * v282)) * v292) - (((-(v307 * v291)) - (v308 * v282)) * v284));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((5 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (v317 - (((((v314 * v269) * v290) / v289) * v274) * lanes_1_2_4_8_vec_sin(v286)));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((1 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (-v313);
  for (long long i_146 = 0; i_146 < 14; i_146 += 1) {
    int64_t v318 = (0 + i_146);
    lanes_1_2_4_8_vec l_19 = *(const lanes_1_2_4_8_vec_mem*)(&s2[((v318 * SCALY_WIDTH_1_2_4_8) + 0)]);
    lanes_1_2_4_8_vec r = l_19;
    for (long long k = 0; k < n; ++k) s1[(((((i + k) < 27 ? (i + k) : 27) * 14) + v318)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_18(long long i, long long n, const double* pw, double* s1, int64_t v_273) {
  int64_t v319[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v319[k] = (v_273 + ((i + k) < 127 ? (i + k) : 127));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v319[0] + 34692))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v319[k] + 34692))];
  lanes_8_8_8_8_vec_st(&s1[(v319[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_19(long long i, long long n, const double* pw, double* s3) {
  int64_t v322[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v322[k] = ((i + k) < 3 ? (i + k) : 3);
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&pw[(0 + v322[0])]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = pw[(0 + v322[k])];
  lanes_4_4_4_4_vec_st(&s3[(v322[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_20(long long i, long long n, const double* pw, double* s4, int64_t v_274) {
  int64_t v320[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v320[k] = (v_274 + ((i + k) < 5 ? (i + k) : 5));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v320[0] + 4))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v320[k] + 4))];
  lanes_8_8_8_8_vec_st(&s4[(v320[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_21(long long i, long long n, const double* pw, double* s5) {
  int64_t v323[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v323[k] = ((i + k) < 255 ? (i + k) : 255);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v323[0] + 1540))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v323[k] + 1540))];
  lanes_8_8_8_8_vec_st(&s5[(v323[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_22(long long i, long long n, const double* pw, double* s6, int64_t v_275) {
  int64_t v321[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v321[k] = (v_275 + ((i + k) < 255 ? (i + k) : 255));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v321[0] + 1796))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v321[k] + 1796))];
  lanes_8_8_8_8_vec_st(&s6[(v321[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_23(long long i, long long n, const double* pw, double* s8) {
  int64_t v324[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v324[k] = ((i + k) < 127 ? (i + k) : 127);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v324[0] + 34564))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v324[k] + 34564))];
  lanes_8_8_8_8_vec_st(&s8[(v324[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_24(long long i, long long n, const double* k_57, const int64_t* k_58, const double* pw, double* s10) {
  int64_t v_278[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v_278[k] = (((i + k) < 3 ? (i + k) : 3) * 128);
  int64_t v_279[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v_279[k] = (((i + k) < 3 ? (i + k) : 3) * 3);
  for (long long i_160 = 0; i_160 < 128; i_160 += 1) {
    lanes_4_4_4_4_vec b;
    for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b[k] = 0.0;
    lanes_4_4_4_4_vec acc_16 = b;
    for (long long r_16 = 0; r_16 < 3; r_16 += 1) {
      double ls[SCALY_WIDTH_4_4_4_4];
      for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = k_57[k_58[((v_279[k] + r_16) % 4)]];
      lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
      double l_2s[SCALY_WIDTH_4_4_4_4];
      for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2s[k] = pw[(0 + ((i_160 + (r_16 * 128)) + 34692))];
      lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
      acc_16 = (acc_16 + (l * l_2));
    }
    lanes_4_4_4_4_vec b_2;
    for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_2[k] = 0.5;
    lanes_4_4_4_4_vec r = (acc_16 * b_2);
    for (long long k = 0; k < n; ++k) s10[((v_278[k] + i_160)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_25(long long i, long long n, const double* k_57, double* s11, double v_280, double v_281, double v_282) {
  int64_t v325[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v325[k] = ((i + k) < 3 ? (i + k) : 3);
  double ls[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = k_57[(v325[k] % 2)];
  lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
  lanes_4_4_4_4_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b[k] = v_280;
  lanes_4_4_4_4_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_2[k] = v_281;
  lanes_4_4_4_4_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_3[k] = v_282;
  lanes_4_4_4_4_vec_st(&s11[(v325[0]) + 0], (((l / b) * b_2) * b_3), n);
}
static inline __attribute__((always_inline)) void lanes_26(long long i, long long n, const double* s1, const double* s2, double* s21, int64_t it_7) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec acc_21 = b;
  for (long long r_21 = 0; r_21 < 3; r_21 += 1) {
    int64_t v330 = ((r_21 * -1) + 2);
    double ls[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s2[((0 + (7 * it_7)) + ((int64_t)((v330 < 1) ? 5 : ((int64_t)((v330 < 2) ? 4 : 3)))))];
    lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
    lanes_8_8_8_8_vec l_2;
    if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s1[(i + (r_21 * 128))]);
    else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s1[(((i + k) < 127 ? (i + k) : 127) + (r_21 * 128))];
    acc_21 = (acc_21 + (l * l_2));
  }
  lanes_8_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_2[k] = 0.5;
  lanes_8_8_8_8_vec_st(&s21[(i) + 0], (acc_21 * b_2), n);
}
static inline void SCALY_KERNEL_ctdt_scaly_problem_N8_walls_hess_lower(const double* u_s, const double* bar_x, const double* u_des, const double* pw, const double* physics, const double* dt, const double* lam_f, const double* lam_g, double* sphess_gamma_u_s_u_s, double* SCALY_W_f64) {
  (void)u_des;
  double s0[76];
  double s9[512];
  double s10[512];
  double s1[392];
  double* s2 = (SCALY_W_f64 + 109280);
  double s3[256];
  double* s4 = SCALY_W_f64;
  static const int64_t k[6] = {0, 0, 0, 0, 0, 1};
  static const int64_t k_2[6] = {0, 0, 0, 0, 1, -1};
  static const double k_3[2] = {0, 1};
  double* s5 = (SCALY_W_f64 + 32768);
  double* s6 = (SCALY_W_f64 + 65536);
  double* s7 = (SCALY_W_f64 + 104576);
  double* s8 = (SCALY_W_f64 + 98304);
  double s11[256];
  double s12[256];
  double s13[12];
  double s14[256];
  double s15[256];
  double s16[128];
  double s17[128];
  double s18[128];
  double s19[256];
  double s20[48];
  double s21[128];
  static const uint8_t k_4[4] = {1, 0, 0, 0};
  static const int64_t k_5[4] = {1, 0, 0, 0};
  static const double k_6[2] = {0, 1};
  static const uint8_t k_7[4] = {1, 0, 0, 1};
  static const uint8_t k_8[4] = {0, 0, 0, 1};
  static const int64_t k_9[4] = {0, 0, 0, 1};
  static const uint8_t k_10[4] = {1, 1, 0, 1};
  static const uint8_t k_11[4] = {0, 1, 0, 0};
  static const int64_t k_12[4] = {0, 1, 0, 0};
  static const uint8_t k_13[4] = {0, 0, 1, 1};
  static const int64_t k_14[4] = {0, 0, 1, 2};
  static const double k_15[3] = {0, 1, -1};
  static const uint8_t k_16[4] = {0, 1, 1, 1};
  static const int64_t k_17[196] = {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 28, 29, 30, 31, 32, 33, 34, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48};
  static const int64_t k_18[196] = {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 49, 50, 51, 52, 53, 54, 55};
  double s22[512];
  double s23[48];
  double s24[48];
  double s25[48];
  double s26[48];
  double s27[48];
  double s28[48];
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
  static const int64_t k_29[392] = {1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 25, 25, 25, 25, 25, 25, 24};
  static const int64_t k_30[392] = {2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 26, 26, 26, 26, 26, 26, 24};
  static const int64_t k_31[392] = {3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 3, 3, 3, 3, 3, 3, 0, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 27, 27, 27, 27, 27, 27, 24};
  static const int64_t k_32[392] = {5, 5, 5, 5, 5, 5, 4, 5, 5, 5, 5, 5, 5, 4, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 29, 29, 29, 29, 29, 29, 28, 9, 9, 9, 9, 9, 9, 8, 9, 9, 9, 9, 9, 9, 8, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 29, 29, 29, 29, 29, 29, 28, 13, 13, 13, 13, 13, 13, 12, 13, 13, 13, 13, 13, 13, 12, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 29, 29, 29, 29, 29, 29, 28, 17, 17, 17, 17, 17, 17, 16, 17, 17, 17, 17, 17, 17, 16, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 29, 29, 29, 29, 29, 29, 28, 21, 21, 21, 21, 21, 21, 20, 21, 21, 21, 21, 21, 21, 20, 25, 25, 25, 25, 25, 25, 24, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 29, 29, 29, 29, 29, 29, 28, 25, 25, 25, 25, 25, 25, 24, 25, 25, 25, 25, 25, 25, 24, 29, 29, 29, 29, 29, 29, 28, 29, 29, 29, 29, 29, 29, 28, 29, 29, 29, 29, 29, 29, 28, 29, 29, 29, 29, 29, 29, 28};
  static const int64_t k_33[392] = {6, 6, 6, 6, 6, 6, 4, 6, 6, 6, 6, 6, 6, 4, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 28, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 10, 10, 10, 8, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 28, 14, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14, 14, 14, 12, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 28, 18, 18, 18, 18, 18, 18, 16, 18, 18, 18, 18, 18, 18, 16, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 28, 22, 22, 22, 22, 22, 22, 20, 22, 22, 22, 22, 22, 22, 20, 26, 26, 26, 26, 26, 26, 24, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 28, 26, 26, 26, 26, 26, 26, 24, 26, 26, 26, 26, 26, 26, 24, 30, 30, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 28};
  static const int64_t k_34[392] = {7, 7, 7, 7, 7, 7, 4, 7, 7, 7, 7, 7, 7, 4, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 31, 31, 31, 31, 31, 31, 28, 11, 11, 11, 11, 11, 11, 8, 11, 11, 11, 11, 11, 11, 8, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 31, 31, 31, 31, 31, 31, 28, 15, 15, 15, 15, 15, 15, 12, 15, 15, 15, 15, 15, 15, 12, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 31, 31, 31, 31, 31, 31, 28, 19, 19, 19, 19, 19, 19, 16, 19, 19, 19, 19, 19, 19, 16, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 31, 31, 31, 31, 31, 31, 28, 23, 23, 23, 23, 23, 23, 20, 23, 23, 23, 23, 23, 23, 20, 27, 27, 27, 27, 27, 27, 24, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 31, 31, 31, 31, 31, 31, 28, 27, 27, 27, 27, 27, 27, 24, 27, 27, 27, 27, 27, 27, 24, 31, 31, 31, 31, 31, 31, 28, 31, 31, 31, 31, 31, 31, 28, 31, 31, 31, 31, 31, 31, 28, 31, 31, 31, 31, 31, 31, 28};
  static const int64_t k_35[4] = {0, 1, 1, 0};
  static const int64_t k_36[4] = {2, 2, 2, 0};
  static const int64_t k_37[4] = {3, 3, 3, 0};
  static const int64_t k_38[7] = {4, 4, 5, 4, 5, 5, 4};
  static const int64_t k_39[7] = {4, 4, 6, 6, 6, 6, 4};
  static const int64_t k_40[7] = {4, 4, 7, 7, 7, 7, 4};
  static const int64_t k_41[673] = {0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 19, 21, 24, 27, 30, 33, 36, 39, 42, 46, 50, 54, 58, 62, 66, 70, 75, 80, 85, 90, 95, 100, 105, 111, 117, 123, 129, 135, 141, 147, 148, 149, 150, 151, 152, 153, 154, 156, 158, 160, 162, 164, 166, 168, 171, 174, 177, 180, 183, 186, 189, 193, 197, 201, 205, 209, 213, 217, 222, 227, 232, 237, 242, 247, 252, 258, 264, 270, 276, 282, 288, 294, 295, 296, 297, 298, 299, 300, 301, 303, 305, 307, 309, 311, 313, 315, 318, 321, 324, 327, 330, 333, 336, 340, 344, 348, 352, 356, 360, 364, 369, 374, 379, 384, 389, 394, 399, 405, 411, 417, 423, 429, 435, 441, 442, 443, 444, 445, 446, 447, 448, 450, 452, 454, 456, 458, 460, 462, 465, 468, 471, 474, 477, 480, 483, 487, 491, 495, 499, 503, 507, 511, 516, 521, 526, 531, 536, 541, 546, 552, 558, 564, 570, 576, 582, 588, 589, 590, 591, 592, 593, 594, 595, 597, 599, 601, 603, 605, 607, 609, 612, 615, 618, 621, 624, 627, 630, 634, 638, 642, 646, 650, 654, 658, 663, 668, 673, 678, 683, 688, 693, 699, 705, 711, 717, 723, 729, 735, 736, 737, 738, 739, 740, 741, 742, 744, 746, 748, 750, 752, 754, 756, 759, 762, 765, 768, 771, 774, 777, 781, 785, 789, 793, 797, 801, 805, 810, 815, 820, 825, 830, 835, 840, 846, 852, 858, 864, 870, 876, 882, 883, 884, 885, 886, 887, 888, 889, 891, 893, 895, 897, 899, 901, 903, 906, 909, 912, 915, 918, 921, 924, 928, 932, 936, 940, 944, 948, 952, 957, 962, 967, 972, 977, 982, 987, 993, 999, 1005, 1011, 1017, 1023, 1029, 1030, 1031, 1032, 1033, 1034, 1035, 1036, 1038, 1040, 1042, 1044, 1046, 1048, 1050, 1053, 1056, 1059, 1062, 1065, 1068, 1071, 1075, 1079, 1083, 1087, 1091, 1095, 1099, 1104, 1109, 1114, 1119, 1124, 1129, 1134, 1140, 1146, 1152, 1158, 1164, 1170, 1176, 1177, 1178, 1179, 1180, 1181, 1182, 1183, 1185, 1187, 1189, 1191, 1193, 1195, 1197, 1200, 1203, 1206, 1209, 1212, 1215, 1218, 1222, 1226, 1230, 1234, 1238, 1242, 1246, 1251, 1256, 1261, 1266, 1271, 1276, 1281, 1287, 1293, 1299, 1305, 1311, 1317, 1323, 1324, 1325, 1326, 1327, 1328, 1329, 1330, 1332, 1334, 1336, 1338, 1340, 1342, 1344, 1347, 1350, 1353, 1356, 1359, 1362, 1365, 1369, 1373, 1377, 1381, 1385, 1389, 1393, 1398, 1403, 1408, 1413, 1418, 1423, 1428, 1434, 1440, 1446, 1452, 1458, 1464, 1470, 1471, 1472, 1473, 1474, 1475, 1476, 1477, 1479, 1481, 1483, 1485, 1487, 1489, 1491, 1494, 1497, 1500, 1503, 1506, 1509, 1512, 1516, 1520, 1524, 1528, 1532, 1536, 1540, 1545, 1550, 1555, 1560, 1565, 1570, 1575, 1581, 1587, 1593, 1599, 1605, 1611, 1617, 1618, 1619, 1620, 1621, 1622, 1623, 1624, 1626, 1628, 1630, 1632, 1634, 1636, 1638, 1641, 1644, 1647, 1650, 1653, 1656, 1659, 1663, 1667, 1671, 1675, 1679, 1683, 1687, 1692, 1697, 1702, 1707, 1712, 1717, 1722, 1728, 1734, 1740, 1746, 1752, 1758, 1764, 1765, 1766, 1767, 1768, 1769, 1770, 1771, 1773, 1775, 1777, 1779, 1781, 1783, 1785, 1788, 1791, 1794, 1797, 1800, 1803, 1806, 1810, 1814, 1818, 1822, 1826, 1830, 1834, 1839, 1844, 1849, 1854, 1859, 1864, 1869, 1875, 1881, 1887, 1893, 1899, 1905, 1911, 1912, 1913, 1914, 1915, 1916, 1917, 1918, 1920, 1922, 1924, 1926, 1928, 1930, 1932, 1935, 1938, 1941, 1944, 1947, 1950, 1953, 1957, 1961, 1965, 1969, 1973, 1977, 1981, 1986, 1991, 1996, 2001, 2006, 2011, 2016, 2022, 2028, 2034, 2040, 2046, 2052, 2058, 2059, 2060, 2061, 2062, 2063, 2064, 2065, 2067, 2069, 2071, 2073, 2075, 2077, 2079, 2082, 2085, 2088, 2091, 2094, 2097, 2100, 2104, 2108, 2112, 2116, 2120, 2124, 2128, 2133, 2138, 2143, 2148, 2153, 2158, 2163, 2169, 2175, 2181, 2187, 2193, 2199, 2205, 2206, 2207, 2208, 2209, 2210, 2211, 2212, 2214, 2216, 2218, 2220, 2222, 2224, 2226, 2229, 2232, 2235, 2238, 2241, 2244, 2247, 2251, 2255, 2259, 2263, 2267, 2271, 2275, 2280, 2285, 2290, 2295, 2300, 2305, 2310, 2316, 2322, 2328, 2334, 2340, 2346, 2352};
  static const int64_t k_42[189] = {0, 1, 2, 3, 4, 5, 6, 7, 49, 8, 50, 9, 51, 10, 52, 11, 53, 12, 54, 13, 55, 14, 56, 91, 15, 57, 92, 16, 58, 93, 17, 59, 94, 18, 60, 95, 19, 61, 96, 20, 62, 97, 21, 63, 98, 126, 22, 64, 99, 127, 23, 65, 100, 128, 24, 66, 101, 129, 25, 67, 102, 130, 26, 68, 103, 131, 27, 69, 104, 132, 28, 70, 105, 133, 154, 29, 71, 106, 134, 155, 30, 72, 107, 135, 156, 31, 73, 108, 136, 157, 32, 74, 109, 137, 158, 33, 75, 110, 138, 159, 34, 76, 111, 139, 160, 35, 77, 112, 140, 161, 175, 36, 78, 113, 141, 162, 176, 37, 79, 114, 142, 163, 177, 38, 80, 115, 143, 164, 178, 39, 81, 116, 144, 165, 179, 40, 82, 117, 145, 166, 180, 41, 83, 118, 146, 167, 181, 42, 84, 119, 147, 168, 182, 189, 43, 85, 120, 148, 169, 183, 190, 44, 86, 121, 149, 170, 184, 191, 45, 87, 122, 150, 171, 185, 192, 46, 88, 123, 151, 172, 186, 193, 47, 89, 124, 152, 173, 187, 194};
  static const int64_t k_43[673] = {0, 6, 12, 18, 24, 30, 36, 42, 47, 52, 57, 62, 67, 72, 77, 81, 85, 89, 93, 97, 101, 105, 108, 111, 114, 117, 120, 123, 126, 128, 130, 132, 134, 136, 138, 140, 141, 142, 143, 144, 145, 146, 147, 153, 159, 165, 171, 177, 183, 189, 194, 199, 204, 209, 214, 219, 224, 228, 232, 236, 240, 244, 248, 252, 255, 258, 261, 264, 267, 270, 273, 275, 277, 279, 281, 283, 285, 287, 288, 289, 290, 291, 292, 293, 294, 300, 306, 312, 318, 324, 330, 336, 341, 346, 351, 356, 361, 366, 371, 375, 379, 383, 387, 391, 395, 399, 402, 405, 408, 411, 414, 417, 420, 422, 424, 426, 428, 430, 432, 434, 435, 436, 437, 438, 439, 440, 441, 447, 453, 459, 465, 471, 477, 483, 488, 493, 498, 503, 508, 513, 518, 522, 526, 530, 534, 538, 542, 546, 549, 552, 555, 558, 561, 564, 567, 569, 571, 573, 575, 577, 579, 581, 582, 583, 584, 585, 586, 587, 588, 594, 600, 606, 612, 618, 624, 630, 635, 640, 645, 650, 655, 660, 665, 669, 673, 677, 681, 685, 689, 693, 696, 699, 702, 705, 708, 711, 714, 716, 718, 720, 722, 724, 726, 728, 729, 730, 731, 732, 733, 734, 735, 741, 747, 753, 759, 765, 771, 777, 782, 787, 792, 797, 802, 807, 812, 816, 820, 824, 828, 832, 836, 840, 843, 846, 849, 852, 855, 858, 861, 863, 865, 867, 869, 871, 873, 875, 876, 877, 878, 879, 880, 881, 882, 888, 894, 900, 906, 912, 918, 924, 929, 934, 939, 944, 949, 954, 959, 963, 967, 971, 975, 979, 983, 987, 990, 993, 996, 999, 1002, 1005, 1008, 1010, 1012, 1014, 1016, 1018, 1020, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029, 1035, 1041, 1047, 1053, 1059, 1065, 1071, 1076, 1081, 1086, 1091, 1096, 1101, 1106, 1110, 1114, 1118, 1122, 1126, 1130, 1134, 1137, 1140, 1143, 1146, 1149, 1152, 1155, 1157, 1159, 1161, 1163, 1165, 1167, 1169, 1170, 1171, 1172, 1173, 1174, 1175, 1176, 1182, 1188, 1194, 1200, 1206, 1212, 1218, 1223, 1228, 1233, 1238, 1243, 1248, 1253, 1257, 1261, 1265, 1269, 1273, 1277, 1281, 1284, 1287, 1290, 1293, 1296, 1299, 1302, 1304, 1306, 1308, 1310, 1312, 1314, 1316, 1317, 1318, 1319, 1320, 1321, 1322, 1323, 1329, 1335, 1341, 1347, 1353, 1359, 1365, 1370, 1375, 1380, 1385, 1390, 1395, 1400, 1404, 1408, 1412, 1416, 1420, 1424, 1428, 1431, 1434, 1437, 1440, 1443, 1446, 1449, 1451, 1453, 1455, 1457, 1459, 1461, 1463, 1464, 1465, 1466, 1467, 1468, 1469, 1470, 1476, 1482, 1488, 1494, 1500, 1506, 1512, 1517, 1522, 1527, 1532, 1537, 1542, 1547, 1551, 1555, 1559, 1563, 1567, 1571, 1575, 1578, 1581, 1584, 1587, 1590, 1593, 1596, 1598, 1600, 1602, 1604, 1606, 1608, 1610, 1611, 1612, 1613, 1614, 1615, 1616, 1617, 1623, 1629, 1635, 1641, 1647, 1653, 1659, 1664, 1669, 1674, 1679, 1684, 1689, 1694, 1698, 1702, 1706, 1710, 1714, 1718, 1722, 1725, 1728, 1731, 1734, 1737, 1740, 1743, 1745, 1747, 1749, 1751, 1753, 1755, 1757, 1758, 1759, 1760, 1761, 1762, 1763, 1764, 1770, 1776, 1782, 1788, 1794, 1800, 1806, 1811, 1816, 1821, 1826, 1831, 1836, 1841, 1845, 1849, 1853, 1857, 1861, 1865, 1869, 1872, 1875, 1878, 1881, 1884, 1887, 1890, 1892, 1894, 1896, 1898, 1900, 1902, 1904, 1905, 1906, 1907, 1908, 1909, 1910, 1911, 1917, 1923, 1929, 1935, 1941, 1947, 1953, 1958, 1963, 1968, 1973, 1978, 1983, 1988, 1992, 1996, 2000, 2004, 2008, 2012, 2016, 2019, 2022, 2025, 2028, 2031, 2034, 2037, 2039, 2041, 2043, 2045, 2047, 2049, 2051, 2052, 2053, 2054, 2055, 2056, 2057, 2058, 2064, 2070, 2076, 2082, 2088, 2094, 2100, 2105, 2110, 2115, 2120, 2125, 2130, 2135, 2139, 2143, 2147, 2151, 2155, 2159, 2163, 2166, 2169, 2172, 2175, 2178, 2181, 2184, 2186, 2188, 2190, 2192, 2194, 2196, 2198, 2199, 2200, 2201, 2202, 2203, 2204, 2205, 2211, 2217, 2223, 2229, 2235, 2241, 2247, 2252, 2257, 2262, 2267, 2272, 2277, 2282, 2286, 2290, 2294, 2298, 2302, 2306, 2310, 2313, 2316, 2319, 2322, 2325, 2328, 2331, 2333, 2335, 2337, 2339, 2341, 2343, 2345, 2346, 2347, 2348, 2349, 2350, 2351, 2352};
  static const int64_t k_44[175] = {3, 10, 17, 24, 31, 38, 45, 4, 11, 18, 25, 32, 39, 46, 5, 12, 19, 26, 33, 40, 47, 6, 13, 20, 27, 34, 41, 48, 49, 56, 63, 70, 77, 84, 50, 57, 64, 71, 78, 85, 51, 58, 65, 72, 79, 86, 52, 59, 66, 73, 80, 87, 53, 60, 67, 74, 81, 88, 54, 61, 68, 75, 82, 89, 55, 62, 69, 76, 83, 90, 91, 98, 105, 112, 119, 92, 99, 106, 113, 120, 93, 100, 107, 114, 121, 94, 101, 108, 115, 122, 95, 102, 109, 116, 123, 96, 103, 110, 117, 124, 97, 104, 111, 118, 125, 126, 133, 140, 147, 127, 134, 141, 148, 128, 135, 142, 149, 129, 136, 143, 150, 130, 137, 144, 151, 131, 138, 145, 152, 132, 139, 146, 153, 154, 161, 168, 155, 162, 169, 156, 163, 170, 157, 164, 171, 158, 165, 172, 159, 166, 173, 160, 167, 174, 175, 182, 176, 183, 177, 184, 178, 185, 179, 186, 180, 187, 181, 188, 189, 190, 191, 192, 193, 194, 195};
  static const int64_t k_45[6] = {28, 28, 29, 28, 29, 29};
  static const int64_t k_46[6] = {28, 28, 30, 30, 30, 30};
  static const int64_t k_47[6] = {28, 28, 31, 31, 31, 31};
  static const int64_t k_48[7] = {42, 84, 119, 147, 168, 182, 189};
  static const uint8_t k_49[56] = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  static const int64_t k_50[57] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 19, 21, 24, 27, 30, 33, 36, 39, 42, 46, 50, 54, 58, 62, 66, 70, 75, 80, 85, 90, 95, 100, 105, 111, 117, 123, 129, 135, 141, 147, 154, 161, 168, 175, 182, 189, 196};
  static const int64_t k_51[196] = {7, 8, 9, 10, 11, 12, 13, 21, 105, 22, 106, 23, 107, 24, 108, 25, 109, 26, 110, 27, 111, 35, 119, 189, 36, 120, 190, 37, 121, 191, 38, 122, 192, 39, 123, 193, 40, 124, 194, 41, 125, 195, 49, 133, 203, 259, 50, 134, 204, 260, 51, 135, 205, 261, 52, 136, 206, 262, 53, 137, 207, 263, 54, 138, 208, 264, 55, 139, 209, 265, 63, 147, 217, 273, 315, 64, 148, 218, 274, 316, 65, 149, 219, 275, 317, 66, 150, 220, 276, 318, 67, 151, 221, 277, 319, 68, 152, 222, 278, 320, 69, 153, 223, 279, 321, 77, 161, 231, 287, 329, 357, 78, 162, 232, 288, 330, 358, 79, 163, 233, 289, 331, 359, 80, 164, 234, 290, 332, 360, 81, 165, 235, 291, 333, 361, 82, 166, 236, 292, 334, 362, 83, 167, 237, 293, 335, 363, 91, 175, 245, 301, 343, 371, 385, 92, 176, 246, 302, 344, 372, 386, 93, 177, 247, 303, 345, 373, 387, 94, 178, 248, 304, 346, 374, 388, 95, 179, 249, 305, 347, 375, 389, 96, 180, 250, 306, 348, 376, 390, 97, 181, 251, 307, 349, 377, 391};
  static const uint8_t k_52[56] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
  static const int64_t k_53[57] = {0, 7, 14, 21, 28, 35, 42, 49, 55, 61, 67, 73, 79, 85, 91, 96, 101, 106, 111, 116, 121, 126, 130, 134, 138, 142, 146, 150, 154, 157, 160, 163, 166, 169, 172, 175, 177, 179, 181, 183, 185, 187, 189, 190, 191, 192, 193, 194, 195, 196, 196, 196, 196, 196, 196, 196, 196};
  static const int64_t k_54[196] = {0, 14, 28, 42, 56, 70, 84, 1, 15, 29, 43, 57, 71, 85, 2, 16, 30, 44, 58, 72, 86, 3, 17, 31, 45, 59, 73, 87, 4, 18, 32, 46, 60, 74, 88, 5, 19, 33, 47, 61, 75, 89, 6, 20, 34, 48, 62, 76, 90, 98, 112, 126, 140, 154, 168, 99, 113, 127, 141, 155, 169, 100, 114, 128, 142, 156, 170, 101, 115, 129, 143, 157, 171, 102, 116, 130, 144, 158, 172, 103, 117, 131, 145, 159, 173, 104, 118, 132, 146, 160, 174, 182, 196, 210, 224, 238, 183, 197, 211, 225, 239, 184, 198, 212, 226, 240, 185, 199, 213, 227, 241, 186, 200, 214, 228, 242, 187, 201, 215, 229, 243, 188, 202, 216, 230, 244, 252, 266, 280, 294, 253, 267, 281, 295, 254, 268, 282, 296, 255, 269, 283, 297, 256, 270, 284, 298, 257, 271, 285, 299, 258, 272, 286, 300, 308, 322, 336, 309, 323, 337, 310, 324, 338, 311, 325, 339, 312, 326, 340, 313, 327, 341, 314, 328, 342, 350, 364, 351, 365, 352, 366, 353, 367, 354, 368, 355, 369, 356, 370, 378, 379, 380, 381, 382, 383, 384};
  static const int64_t k_55[6] = {0, 0, 0, 0, 0, 1};
  static const int64_t k_56[6] = {0, 0, 0, 0, 1, -1};
  static const double k_57[2] = {0, 1};
  static const int64_t k_58[4] = {1, 0, 0, 0};
  static const int64_t k_59[60] = {3, 4, 6, 7, 10, 11, 12, 13, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 45, 46, 47, 48, 49, 50, 51, 52, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75};
  static const int64_t k_60[60] = {10, 66, 10, 66, 17, 73, 129, 185, 17, 73, 129, 185, 24, 80, 136, 192, 248, 304, 24, 80, 136, 192, 248, 304, 31, 87, 143, 199, 255, 311, 367, 423, 31, 87, 143, 199, 255, 311, 367, 423, 38, 94, 150, 206, 262, 318, 374, 430, 486, 542, 38, 94, 150, 206, 262, 318, 374, 430, 486, 542};
  static const int64_t k_61[60] = {16, 16, 17, 17, 28, 28, 28, 28, 29, 29, 29, 29, 40, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 52, 52, 52, 52, 52, 52, 52, 52, 53, 53, 53, 53, 53, 53, 53, 53, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65};
  static const int64_t k_62[60] = {11, 67, 11, 67, 18, 74, 130, 186, 18, 74, 130, 186, 25, 81, 137, 193, 249, 305, 25, 81, 137, 193, 249, 305, 32, 88, 144, 200, 256, 312, 368, 424, 32, 88, 144, 200, 256, 312, 368, 424, 39, 95, 151, 207, 263, 319, 375, 431, 487, 543, 39, 95, 151, 207, 263, 319, 375, 431, 487, 543};
  static const int64_t k_63[60] = {18, 18, 19, 19, 30, 30, 30, 30, 31, 31, 31, 31, 42, 42, 42, 42, 42, 42, 43, 43, 43, 43, 43, 43, 54, 54, 54, 54, 54, 54, 54, 54, 55, 55, 55, 55, 55, 55, 55, 55, 66, 66, 66, 66, 66, 66, 66, 66, 66, 66, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67};
  static const int64_t k_64[60] = {12, 68, 12, 68, 19, 75, 131, 187, 19, 75, 131, 187, 26, 82, 138, 194, 250, 306, 26, 82, 138, 194, 250, 306, 33, 89, 145, 201, 257, 313, 369, 425, 33, 89, 145, 201, 257, 313, 369, 425, 40, 96, 152, 208, 264, 320, 376, 432, 488, 544, 40, 96, 152, 208, 264, 320, 376, 432, 488, 544};
  static const int64_t k_65[60] = {20, 20, 21, 21, 32, 32, 32, 32, 33, 33, 33, 33, 44, 44, 44, 44, 44, 44, 45, 45, 45, 45, 45, 45, 56, 56, 56, 56, 56, 56, 56, 56, 57, 57, 57, 57, 57, 57, 57, 57, 68, 68, 68, 68, 68, 68, 68, 68, 68, 68, 69, 69, 69, 69, 69, 69, 69, 69, 69, 69};
  static const int64_t k_66[60] = {1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  static const double k_67[2] = {1, 10};
  static const int64_t k_68[24] = {0, 1, 2, 5, 8, 9, 14, 19, 20, 27, 34, 35, 44, 53, 54, 65, 76, 77, 90, 103, 104, 119, 134, 135};
  static const int64_t k_69[3] = {0, 1, 3};
  static const int64_t k_70[3] = {3, 3, 59};
  static const int64_t k_71[3] = {4, 5, 5};
  static const int64_t k_72[3] = {4, 4, 60};
  static const int64_t k_73[3] = {6, 7, 7};
  static const int64_t k_74[3] = {5, 5, 61};
  static const int64_t k_75[3] = {8, 9, 9};
  static const int64_t k_76[3] = {1, 0, 1};
  static const double k_77[2] = {0, 1};
  static const int64_t k_78[3] = {1, 0, 0};
  static const int64_t k_79[3] = {2, 0, 1};
  static const double k_80[3] = {0, 1, 10};
  for (long long i = 0; i < 76; ++i) {
    s0[i] = u_s[((int64_t)((i < 16) ? (i < 15 ? i : 15) : (((i + -16) > 0 ? (i + -16) : 0) + 16)))];
  }
  for (long long i_2_start = 0; i_2_start <= 4 - SCALY_WIDTH_4_4_4_4; i_2_start += SCALY_WIDTH_4_4_4_4) {
    lanes_1(i_2_start, SCALY_WIDTH_4_4_4_4, pw, s1);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_1(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, pw, s1);
#endif
  for (long long i_3 = 0; i_3 < 256; ++i_3) {
    int64_t v = (i_3 * 6);
    for (long long i_4_start = 0; i_4_start <= 6 - SCALY_WIDTH_8_8_8_8; i_4_start += SCALY_WIDTH_8_8_8_8) {
      lanes_2(i_4_start, SCALY_WIDTH_8_8_8_8, pw, s2, v);
    }
#if (6 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_2(6 - 6 % SCALY_WIDTH_8_8_8_8, 6 % SCALY_WIDTH_8_8_8_8, pw, s2, v);
#endif
  }
  for (long long i_5_start = 0; i_5_start <= 256 - SCALY_WIDTH_8_8_8_8; i_5_start += SCALY_WIDTH_8_8_8_8) {
    lanes_3(i_5_start, SCALY_WIDTH_8_8_8_8, pw, s3);
  }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_3(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s3);
#endif
  for (long long i_6 = 0; i_6 < 2; ++i_6) {
    int64_t v_2 = (i_6 * 256);
    for (long long i_7_start = 0; i_7_start <= 256 - SCALY_WIDTH_8_8_8_8; i_7_start += SCALY_WIDTH_8_8_8_8) {
      lanes_4(i_7_start, SCALY_WIDTH_8_8_8_8, k, k_2, k_3, pw, s4, s5, i_6, v_2);
    }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_4(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, k, k_2, k_3, pw, s4, s5, i_6, v_2);
#endif
  }
  for (long long i_9 = 0; i_9 < 128; ++i_9) {
    int64_t v_4 = (i_9 * 256);
    for (long long i_10_start = 0; i_10_start <= 256 - SCALY_WIDTH_8_8_8_8; i_10_start += SCALY_WIDTH_8_8_8_8) {
      lanes_5(i_10_start, SCALY_WIDTH_8_8_8_8, pw, s5, v_4);
    }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_5(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s5, v_4);
#endif
  }
  for (long long i_11_start = 0; i_11_start <= 128 - SCALY_WIDTH_8_8_8_8; i_11_start += SCALY_WIDTH_8_8_8_8) {
    lanes_6(i_11_start, SCALY_WIDTH_8_8_8_8, pw, s6);
  }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_6(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s6);
#endif
  for (long long i_12 = 0; i_12 < 3; ++i_12) {
    int64_t v_5 = (i_12 * 128);
    for (long long i_13_start = 0; i_13_start <= 128 - SCALY_WIDTH_8_8_8_8; i_13_start += SCALY_WIDTH_8_8_8_8) {
      lanes_7(i_13_start, SCALY_WIDTH_8_8_8_8, pw, s7, v_5);
    }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_7(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s7, v_5);
#endif
  }
  double v_6 = dt[(0 + 0)];
  double v_7 = physics[(0 + 2)];
  double v_8 = physics[(0 + 3)];
  for (long long i_14 = 0; i_14 < 2; ++i_14) {
    s8[i_14] = ((v_6 * (k_3[i_14] * v_7)) / v_8);
  }
  for (long long it = 0; it < 8; ++it) {
    for (long long i_15 = 0; i_15 < 2; ++i_15) {
      s10[((i_15 * 7) + 6)] = s8[i_15];
    }
    double v_10 = bar_x[((0 + (7 * it)) + 3)];
    double v_11 = bar_x[((0 + (7 * it)) + 4)];
    double v_12 = bar_x[((0 + (7 * it)) + 6)];
    double v_13 = (v_11 - v_12);
    for (long long i_16 = 0; i_16 < 256; ++i_16) {
      double acc_2 = 0.0;
      int64_t v_9 = (i_16 * 6);
      for (long long r_2 = 0; r_2 < 6; ++r_2) {
        int64_t v6 = (r_2 < 3 ? r_2 : 3);
        acc_2 = (acc_2 + (s2[(v_9 + r_2)] * ((r_2 < 4) ? (((v6 < 1) ? v_10 : ((v6 < 2) ? v_13 : bar_x[((0 + (7 * it)) + ((int64_t)((v6 < 3) ? 5 : 6)))])) / s1[v6]) : s0[((0 + (2 * it)) + ((int64_t)((((r_2 + -4) > 0 ? (r_2 + -4) : 0) < 1) ? 1 : 0)))])));
      }
      s11[i_16] = (acc_2 + s3[i_16]);
    }
    for (long long i_17 = 0; i_17 < 256; ++i_17) {
      double v9 = s11[i_17];
      s12[i_17] = sqrt(((v9 * v9) + 0.0001));
    }
    for (long long i_18 = 0; i_18 < 2; ++i_18) {
      int64_t v_14 = (i_18 * 3);
      int64_t v_17 = (i_18 * 256);
      for (long long i_19 = 0; i_19 < 3; ++i_19) {
        double acc_3 = 0.0;
        int64_t v_15 = (i_19 * 128);
        for (long long r_3 = 0; r_3 < 128; ++r_3) {
          double acc_4 = 0.0;
          int64_t v_16 = (r_3 * 256);
          for (long long r_4 = 0; r_4 < 256; ++r_4) {
            double v7 = s4[(v_17 + r_4)];
            acc_4 = (acc_4 + (s5[(v_16 + r_4)] * (0.5 * (v7 + ((0.5 / s12[r_4]) * ((2.0 * s11[r_4]) * v7))))));
          }
          double acc_5 = 0.0;
          for (long long r_5 = 0; r_5 < 256; ++r_5) {
            acc_5 = (acc_5 + (s5[(v_16 + r_5)] * (0.5 * (s11[r_5] + s12[r_5]))));
          }
          double v8 = (acc_5 + s6[r_3]);
          acc_3 = (acc_3 + (s7[(v_15 + r_3)] * (0.5 * (acc_4 + ((0.5 / sqrt(((v8 * v8) + 0.0001))) * ((2.0 * v8) * acc_4))))));
        }
        s13[(v_14 + i_19)] = acc_3;
      }
    }
    for (long long i_20 = 0; i_20 < 2; ++i_20) {
      s10[((i_20 * 7) + 5)] = s13[((i_20 * 3) + 2)];
    }
    for (long long i_21 = 0; i_21 < 2; ++i_21) {
      s10[((i_21 * 7) + 4)] = (s13[((i_21 * 3) + 1)] + s8[i_21]);
    }
    for (long long i_22 = 0; i_22 < 2; ++i_22) {
      s10[((i_22 * 7) + 3)] = s13[(i_22 * 3)];
    }
    for (long long i_23 = 0; i_23 < 2; ++i_23) {
      s10[((i_23 * 7) + 2)] = 0.0;
    }
    for (long long i_24 = 0; i_24 < 2; ++i_24) {
      s10[((i_24 * 7) + 1)] = 0.0;
    }
    for (long long i_25 = 0; i_25 < 2; ++i_25) {
      s10[(i_25 * 7)] = 0.0;
    }
    for (long long i_26 = 0; i_26 < 14; ++i_26) {
      s9[((it * 14) + i_26)] = s10[(0 + i_26)];
    }
  }
  double v347 = dt[(0 + 0)];
  s14[0] = (0.5 * v347);
  s15[0] = v347;
  s16[0] = (v347 / 6.0);
  for (long long i_27_start = 0; i_27_start <= 4 - SCALY_WIDTH_4_4_4_4; i_27_start += SCALY_WIDTH_4_4_4_4) {
    lanes_8(i_27_start, SCALY_WIDTH_4_4_4_4, pw, s1);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_8(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, pw, s1);
#endif
  for (long long i_28 = 0; i_28 < 256; ++i_28) {
    int64_t v_18 = (i_28 * 6);
    for (long long i_29_start = 0; i_29_start <= 6 - SCALY_WIDTH_8_8_8_8; i_29_start += SCALY_WIDTH_8_8_8_8) {
      lanes_9(i_29_start, SCALY_WIDTH_8_8_8_8, pw, s2, v_18);
    }
#if (6 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_9(6 - 6 % SCALY_WIDTH_8_8_8_8, 6 % SCALY_WIDTH_8_8_8_8, pw, s2, v_18);
#endif
  }
  for (long long i_30_start = 0; i_30_start <= 256 - SCALY_WIDTH_8_8_8_8; i_30_start += SCALY_WIDTH_8_8_8_8) {
    lanes_10(i_30_start, SCALY_WIDTH_8_8_8_8, pw, s3);
  }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_10(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s3);
#endif
  for (long long i_31 = 0; i_31 < 128; ++i_31) {
    int64_t v_19 = (i_31 * 256);
    for (long long i_32_start = 0; i_32_start <= 256 - SCALY_WIDTH_8_8_8_8; i_32_start += SCALY_WIDTH_8_8_8_8) {
      lanes_11(i_32_start, SCALY_WIDTH_8_8_8_8, pw, s4, v_19);
    }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_11(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s4, v_19);
#endif
  }
  for (long long i_33_start = 0; i_33_start <= 128 - SCALY_WIDTH_8_8_8_8; i_33_start += SCALY_WIDTH_8_8_8_8) {
    lanes_12(i_33_start, SCALY_WIDTH_8_8_8_8, pw, s5);
  }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_12(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s5);
#endif
  for (long long i_34 = 0; i_34 < 3; ++i_34) {
    int64_t v_20 = (i_34 * 128);
    for (long long i_35_start = 0; i_35_start <= 128 - SCALY_WIDTH_8_8_8_8; i_35_start += SCALY_WIDTH_8_8_8_8) {
      lanes_13(i_35_start, SCALY_WIDTH_8_8_8_8, pw, s6, v_20);
    }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_13(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s6, v_20);
#endif
  }
  for (long long i_36 = 0; i_36 < 3; ++i_36) {
    s7[i_36] = pw[(0 + (i_36 + 35076))];
  }
  s17[0] = physics[(0 + 2)];
  s18[0] = physics[(0 + 3)];
  for (long long it_2 = 0; it_2 < 8; ++it_2) {
    double v19 = bar_x[((0 + (7 * it_2)) + 6)];
    s10[6] = (v19 + ((s15[0] * ((s0[((0 + (2 * it_2)) + 1)] * s17[0]) - v19)) / s18[0]));
    double v_24 = bar_x[((0 + (7 * it_2)) + 3)];
    double v_25 = bar_x[((0 + (7 * it_2)) + 4)];
    double v_26 = (v_25 - bar_x[((0 + (7 * it_2)) + 6)]);
    for (long long i_37 = 0; i_37 < 3; ++i_37) {
      double acc_6 = 0.0;
      int64_t v_21 = (i_37 * 128);
      for (long long r_6 = 0; r_6 < 128; ++r_6) {
        double acc_7 = 0.0;
        int64_t v_22 = (r_6 * 256);
        for (long long r_7 = 0; r_7 < 256; ++r_7) {
          double acc_8 = 0.0;
          int64_t v_23 = (r_7 * 6);
          for (long long r_8 = 0; r_8 < 6; ++r_8) {
            int64_t v16 = (r_8 < 3 ? r_8 : 3);
            acc_8 = (acc_8 + (s2[(v_23 + r_8)] * ((r_8 < 4) ? (((v16 < 1) ? v_24 : ((v16 < 2) ? v_26 : bar_x[((0 + (7 * it_2)) + ((int64_t)((v16 < 3) ? 5 : 6)))])) / s1[v16]) : s0[((0 + (2 * it_2)) + ((int64_t)((((r_8 + -4) > 0 ? (r_8 + -4) : 0) < 1) ? 1 : 0)))])));
          }
          double v17 = (acc_8 + s3[r_7]);
          acc_7 = (acc_7 + (s4[(v_22 + r_7)] * (0.5 * (v17 + sqrt(((v17 * v17) + 0.0001))))));
        }
        double v18 = (acc_7 + s5[r_6]);
        acc_6 = (acc_6 + (s6[(v_21 + r_6)] * (0.5 * (v18 + sqrt(((v18 * v18) + 0.0001))))));
      }
      s11[i_37] = (acc_6 + s7[i_37]);
    }
    int64_t v20 = (0 + (7 * it_2));
    double v21 = bar_x[(v20 + 6)];
    double v22 = s15[0];
    double v23 = bar_x[(v20 + 2)];
    double v24 = s16[0];
    double v25 = bar_x[(v20 + 5)];
    int64_t v26 = (0 + (0 * it_2));
    double v27 = physics[(v26 + 0)];
    double v28 = ((v_24 * sin((v_25 - v25))) / ((v27 + physics[(v26 + 1)]) * cos(v25)));
    double v29 = (v_24 * cos(v_25));
    double v30 = sin(v23);
    double v31 = ((v_24 * sin(v_25)) - (v27 * v28));
    double v32 = cos(v23);
    double v33 = (v23 + (s14[0] * v28));
    double v34 = sin(v33);
    double v35 = cos(v33);
    double v36 = (2.0 * ((v29 * v34) + (v31 * v35)));
    double v37 = (v23 + (v22 * v28));
    double v38 = sin(v37);
    double v39 = cos(v37);
    double v40 = (2.0 * ((v29 * v35) - (v31 * v34)));
    s10[5] = s11[2];
    s10[4] = (s11[1] + (v21 + ((v22 * ((s0[((0 + (2 * it_2)) + 1)] * s17[0]) - v21)) / s18[0])));
    s10[3] = s11[0];
    double v568 = (2.0 * v28);
    s10[2] = (v23 + (v24 * (((v28 + v568) + v568) + v28)));
    s10[1] = (bar_x[(v20 + 1)] + (v24 * (((((v29 * v30) + (v31 * v32)) + v36) + v36) + ((v29 * v38) + (v31 * v39)))));
    s10[0] = (bar_x[(v20 + 0)] + (v24 * (((((v29 * v32) - (v31 * v30)) + v40) + v40) + ((v29 * v39) - (v31 * v38)))));
    for (long long i_38 = 0; i_38 < 7; ++i_38) {
      s8[((it_2 * 7) + i_38)] = s10[(0 + i_38)];
    }
  }
  for (long long i_39 = 0; i_39 < 56; ++i_39) {
    s1[i_39] = s8[i_39];
  }
  for (long long i_40 = 0; i_40 < 32; ++i_40) {
    s2[i_40] = lam_g[(i_40 + 28)];
  }
  double v348 = physics[(0 + 0)];
  double v349 = (v348 + physics[(0 + 1)]);
  s14[0] = (physics[(0 + 6)] + 1.0);
  s15[0] = (physics[(0 + 7)] - 1.0);
  s16[0] = v348;
  s17[0] = v348;
  s18[0] = v349;
  s19[0] = v349;
  s20[0] = (physics[(0 + 4)] + 1.0);
  s21[0] = (physics[(0 + 5)] - 1.0);
  for (long long it_3 = 0; it_3 < 8; ++it_3) {
    for (long long i_41_start = 0; i_41_start <= 4 - SCALY_WIDTH_4_4_4_4; i_41_start += SCALY_WIDTH_4_4_4_4) {
      lanes_14(i_41_start, SCALY_WIDTH_4_4_4_4, s4);
    }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
    lanes_14(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, s4);
#endif
    for (long long i_42 = 0; i_42 < 3; ++i_42) {
      s4[((i_42 * 7) + 8)] = 0.0;
    }
    int64_t v41 = (0 + (4 * it_3));
    double v42 = s2[(v41 + 2)];
    double v43 = s1[((0 + (7 * it_3)) + 1)];
    double v44 = (v43 - s14[0]);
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
    double v57 = s2[(v41 + 3)];
    double v58 = (s15[0] - v43);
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
    s4[1] = (((((v49 - ((v50 / v45) * v48)) / v45) + v56) + v56) - ((((((v60 / v59) * v62) - v64) / v59) + v70) + v70));
    int64_t v569 = (0 + (4 * it_3));
    double v_27 = (s2[(v569 + 2)] - s2[(v569 + 3)]);
    double v_28 = s1[((0 + (7 * it_3)) + 2)];
    double v_29 = sin(v_28);
    double v_30 = s2[((0 + (4 * it_3)) + 0)];
    double v_31 = s2[((0 + (4 * it_3)) + 1)];
    double v_32 = (v_30 - v_31);
    double v_33 = cos(v_28);
    for (long long i_43 = 0; i_43 < 4; ++i_43) {
      uint8_t v71 = k_4[i_43];
      double v72 = k_6[k_5[i_43]];
      s5[i_43] = (v71 ? ((v71 ? (v_27 * (v71 ? (-(v_29 * v72)) : 0.0)) : 0.0) - (v71 ? (v_32 * (v71 ? (v_33 * v72) : 0.0)) : 0.0)) : 0.0);
    }
    double v_34 = s16[0];
    double v_35 = (v_27 * v_33);
    double v_36 = (v_32 * v_29);
    double v_37 = (v_35 - v_36);
    double v_38 = s17[0];
    double v_39 = (v_37 * v_38);
    double v_40 = s18[0];
    double v_41 = s1[((0 + (7 * it_3)) + 5)];
    double v_42 = cos(v_41);
    double v_43 = (v_40 * v_42);
    double v_44 = (v_39 / v_43);
    double v_45 = s19[0];
    double v_46 = sin(v_41);
    for (long long i_44 = 0; i_44 < 4; ++i_44) {
      uint8_t v73 = k_7[i_44];
      uint8_t v74 = k_8[i_44];
      s6[i_44] = (v73 ? ((v73 ? ((k_4[i_44] ? (s5[i_44] * v_34) : 0.0) - (v74 ? (v_44 * (v74 ? (v_45 * (v74 ? (-(v_46 * k_6[k_9[i_44]])) : 0.0)) : 0.0)) : 0.0)) : 0.0) / v_43) : 0.0);
    }
    double v_47 = s1[((0 + (7 * it_3)) + 3)];
    double v_48 = s1[((0 + (7 * it_3)) + 4)];
    double v_49 = (v_48 - v_41);
    double v_50 = cos(v_49);
    double v_51 = (v_44 * v_47);
    double v_52 = sin(v_49);
    for (long long i_45 = 0; i_45 < 4; ++i_45) {
      uint8_t v75 = k_10[i_45];
      uint8_t v76 = k_13[i_45];
      s7[i_45] = ((v75 ? ((v75 ? ((k_7[i_45] ? (s6[i_45] * v_47) : 0.0) + (k_11[i_45] ? (v_44 * k_6[k_12[i_45]]) : 0.0)) : 0.0) * v_50) : 0.0) + (v76 ? (v_51 * (v76 ? (-(v_52 * k_15[k_14[i_45]])) : 0.0)) : 0.0));
    }
    s4[5] = (s7[0] - (((((s5[0] * v_34) * ((v_47 * v_52) / v_43)) / v_43) * v_45) * v_46));
    for (long long i_46 = 0; i_46 < 4; ++i_46) {
      s10[i_46] = (k_13[i_46] ? (v_50 * k_15[k_14[i_46]]) : 0.0);
    }
    for (long long i_47 = 0; i_47 < 4; ++i_47) {
      uint8_t v77 = k_16[i_47];
      uint8_t v78 = k_8[i_47];
      s11[i_47] = (v77 ? ((v77 ? ((v77 ? ((k_11[i_47] ? (k_6[k_12[i_47]] * v_52) : 0.0) + (k_13[i_47] ? (v_47 * s10[i_47]) : 0.0)) : 0.0) - (v78 ? (((v_47 * v_52) / v_43) * (v78 ? (v_45 * (v78 ? (-(v_46 * k_6[k_9[i_47]])) : 0.0)) : 0.0)) : 0.0)) : 0.0) / v_43) : 0.0);
    }
    for (long long i_48 = 0; i_48 < 2; ++i_48) {
      int64_t v79 = (i_48 + 1);
      s4[((i_48 * 7) + 12)] = (s7[v79] - ((((v_39 * s11[v79]) / v_43) * v_45) * v_46));
    }
    double v80 = s7[3];
    double v81 = s11[3];
    double v82 = ((v_47 * v_52) / v_43);
    double v83 = ((v_39 * v82) / v_43);
    double v84 = cos(v_48);
    double v85 = sin(v_48);
    double v86 = (v85 - (v_34 * s11[1]));
    double v87 = (v_47 * v85);
    double v88 = (v_47 * v84);
    double v89 = (v88 - (v_34 * s11[2]));
    double v90 = (v87 - (v_38 * v82));
    double v91 = s5[0];
    double v92 = ((v_37 * v_47) * v85);
    double v93 = (v_37 * v84);
    double v94 = ((v_27 * v_29) + (v_32 * v_33));
    s4[26] = (v80 - ((((((v_39 * v81) + (v83 * (v_45 * v_46))) / v_43) * v_45) * v_46) + ((v83 * v_40) * v_42)));
    s4[23] = (((v_32 * (v_34 * v81)) * v_33) + ((v_27 * (v_34 * v81)) * v_29));
    s4[9] = ((((v_27 * v84) - (v_32 * v86)) * v_33) - (((v_27 * v86) + (v_32 * v84)) * v_29));
    s4[16] = ((((-(v_27 * v87)) - (v_32 * v89)) * v_33) - (((v_27 * v89) - (v_32 * v87)) * v_29));
    s4[2] = ((-(((v_27 * v88) - (v_32 * v90)) * v_29)) - (((v_27 * v90) + (v_32 * v88)) * v_33));
    s4[25] = (-v80);
    s4[4] = ((((v91 * v_47) * v84) - s7[0]) - v92);
    s4[11] = ((v93 - s7[1]) - (v94 * v85));
    s4[18] = (((-v92) - s7[2]) - ((v94 * v_47) * v84));
    s4[10] = 0.0;
    s4[24] = (-((s6[3] * v_52) + (v_44 * s10[3])));
    s4[3] = (((v91 * v85) - (s6[0] * v_52)) + v93);
    s4[17] = ((v93 - (v_44 * s10[2])) - (v94 * v85));
    for (long long i_49 = 0; i_49 < 3; ++i_49) {
      s4[((i_49 * 7) + 7)] = 0.0;
    }
    double v95 = s1[((0 + (7 * it_3)) + 0)];
    double v96 = (v95 - s20[0]);
    double v97 = sqrt(((v96 * v96) + 1e-08));
    double v98 = (0.83550000000000002 * pow(v97, -0.16449999999999998));
    double v99 = (0.5 / v97);
    double v100 = (v99 * (2.0 * v96));
    double v101 = (v_30 * (0.90110653451885392 * (v98 * v100)));
    double v102 = (v_30 * (0.90110653451885392 * pow(v97, 0.83550000000000002)));
    double v103 = (v96 / v97);
    double v104 = ((1.0 - (v103 * v100)) / v97);
    double v105 = ((v_30 * v103) * 0.90110653451885392);
    double v106 = ((v102 * v103) / v97);
    double v107 = ((v105 * v98) - v106);
    double v108 = (((((((((v_30 * v104) * 0.90110653451885392) * v98) + (v105 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v97, -1.1644999999999999)) * v100)))) - ((((v101 * v103) + (v102 * v104)) - (v106 * v100)) / v97)) * v99) - (v107 * ((v99 * v100) / v97))) * v96) + (v107 * v99));
    double v109 = (s21[0] - v95);
    double v110 = sqrt(((v109 * v109) + 1e-08));
    double v111 = (v_31 * (0.90110653451885392 * pow(v110, 0.83550000000000002)));
    double v112 = (0.5 / v110);
    double v113 = (v112 * (2.0 * v109));
    double v114 = (0.83550000000000002 * pow(v110, -0.16449999999999998));
    double v115 = (v_31 * (0.90110653451885392 * (v114 * v113)));
    double v116 = (v109 / v110);
    double v117 = ((-1.0 + (v116 * v113)) / v110);
    double v118 = ((v_31 * v116) * 0.90110653451885392);
    double v119 = ((v111 * v116) / v110);
    double v120 = ((v118 * v114) - v119);
    double v121 = (((((((((v_31 * v117) * 0.90110653451885392) * v114) - (v118 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v110, -1.1644999999999999)) * v113)))) - ((((v111 * v117) - (v115 * v116)) + (v119 * v113)) / v110)) * v112) + (v120 * ((v112 * v113) / v110))) * v109) - (v120 * v112));
    s4[0] = (((((v101 - ((v102 / v97) * v100)) / v97) + v108) + v108) - ((((((v111 / v110) * v113) - v115) / v110) + v121) + v121));
    for (long long i_50 = 0; i_50 < 28; ++i_50) {
      s3[((it_3 * 28) + i_50)] = s4[(0 + i_50)];
    }
  }
  for (long long i_51 = 0; i_51 < 196; ++i_51) {
    s4[i_51] = s8[k_17[i_51]];
  }
  for (long long i_52 = 0; i_52 < 196; ++i_52) {
    s5[i_52] = s8[k_18[i_52]];
  }
  for (long long i_53 = 0; i_53 < 28; ++i_53) {
    s6[i_53] = lam_g[i_53];
  }
  for (long long it_4_start = 0; it_4_start <= 28 - SCALY_WIDTH_1_1_2_8; it_4_start += SCALY_WIDTH_1_1_2_8) {
    lanes_15(it_4_start, SCALY_WIDTH_1_1_2_8, physics, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s30, s31, s32, s33, s34, s35, s36, s37, s38, s39, s4, s40, s41, s42, s43, s44, s45, s46, s47, s48, s49, s5, s50, s51, s52, s53, s54, s55, s56, s57, s58, s59, s6, s60, s61, s62, s63, s64, s65, s7, s8);
  }
#if (28 % SCALY_WIDTH_1_1_2_8) != 0
  lanes_15(28 - 28 % SCALY_WIDTH_1_1_2_8, 28 % SCALY_WIDTH_1_1_2_8, physics, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s30, s31, s32, s33, s34, s35, s36, s37, s38, s39, s4, s40, s41, s42, s43, s44, s45, s46, s47, s48, s49, s5, s50, s51, s52, s53, s54, s55, s56, s57, s58, s59, s6, s60, s61, s62, s63, s64, s65, s7, s8);
#endif
  double v_252 = s9[101];
  double v_254 = s9[102];
  double v_255 = s9[108];
  for (long long i_135 = 0; i_135 < 16; ++i_135) {
    int64_t v_248 = (i_135 * 392);
    int64_t v_251 = (i_135 * 32);
    for (long long i_136 = 0; i_136 < 28; ++i_136) {
      int64_t v_249 = (i_136 * 14);
      int64_t v_250 = (v_248 + v_249);
      int64_t v_253 = (i_136 * 168);
      for (long long i_137 = 0; i_137 < 14; ++i_137) {
        int64_t v404 = (v_249 + i_137);
        int64_t v405 = (v_251 + k_29[v404]);
        int64_t v406 = (((v405 + -478) > 0 ? (v405 + -478) : 0) % 2);
        int64_t v407 = ((v405 + -36) > 0 ? (v405 + -36) : 0);
        int64_t v408 = ((v405 + -33) > 0 ? (v405 + -33) : 0);
        int64_t v409 = (v408 / 68);
        int64_t v410 = ((v408 % 68) % 3);
        int64_t v411 = ((v405 + -4) > 0 ? (v405 + -4) : 0);
        int64_t v412 = ((v405 + -2) > 0 ? (v405 + -2) : 0);
        int64_t v413 = ((v412 / 68) % 7);
        int64_t v414 = ((v412 % 68) % 2);
        int64_t v415 = ((((v405 + -1) > 0 ? (v405 + -1) : 0) / 68) % 7);
        int64_t v416 = (v_253 + i_137);
        int64_t v417 = (v_251 + k_30[v404]);
        int64_t v418 = ((v417 + -36) > 0 ? (v417 + -36) : 0);
        int64_t v419 = ((v417 + -33) > 0 ? (v417 + -33) : 0);
        int64_t v420 = (v419 / 68);
        int64_t v421 = ((v419 % 68) % 3);
        int64_t v422 = ((v417 + -4) > 0 ? (v417 + -4) : 0);
        int64_t v423 = ((((v417 + -2) > 0 ? (v417 + -2) : 0) / 68) % 7);
        int64_t v424 = ((((v417 + -1) > 0 ? (v417 + -1) : 0) / 68) % 7);
        int64_t v425 = (v_251 + k_31[v404]);
        int64_t v426 = (((v425 + -478) > 0 ? (v425 + -478) : 0) % 2);
        int64_t v427 = ((v425 + -36) > 0 ? (v425 + -36) : 0);
        int64_t v428 = ((v425 + -33) > 0 ? (v425 + -33) : 0);
        int64_t v429 = (v428 / 68);
        int64_t v430 = ((v428 % 68) % 3);
        int64_t v431 = ((v425 + -4) > 0 ? (v425 + -4) : 0);
        int64_t v432 = ((v425 + -2) > 0 ? (v425 + -2) : 0);
        int64_t v433 = ((v432 / 68) % 7);
        int64_t v434 = ((v432 % 68) % 2);
        int64_t v435 = ((((v425 + -1) > 0 ? (v425 + -1) : 0) / 68) % 7);
        int64_t v436 = (v_251 + k_32[v404]);
        int64_t v437 = (((v436 + -478) > 0 ? (v436 + -478) : 0) % 2);
        int64_t v438 = ((v436 + -36) > 0 ? (v436 + -36) : 0);
        int64_t v439 = ((v436 + -33) > 0 ? (v436 + -33) : 0);
        int64_t v440 = ((v439 / 68) % 7);
        int64_t v441 = ((v439 % 68) % 3);
        int64_t v442 = (v436 + -4);
        int64_t v443 = (v436 + -2);
        int64_t v444 = ((v443 / 68) % 7);
        int64_t v445 = ((v443 % 68) % 2);
        int64_t v446 = (((v436 + -1) / 68) % 7);
        int64_t v447 = (v_251 + k_33[v404]);
        int64_t v448 = ((v447 + -509) > 0 ? (v447 + -509) : 0);
        int64_t v449 = ((v447 + -36) > 0 ? (v447 + -36) : 0);
        int64_t v450 = ((v447 + -33) > 0 ? (v447 + -33) : 0);
        int64_t v451 = ((v450 / 68) % 7);
        int64_t v452 = ((v450 % 68) % 3);
        int64_t v453 = (v447 + -4);
        int64_t v454 = (((v447 + -2) / 68) % 7);
        int64_t v455 = (((v447 + -1) / 68) % 7);
        int64_t v456 = (v_251 + k_34[v404]);
        int64_t v457 = ((v456 + -509) > 0 ? (v456 + -509) : 0);
        int64_t v458 = (((v456 + -478) > 0 ? (v456 + -478) : 0) % 2);
        int64_t v459 = ((v456 + -36) > 0 ? (v456 + -36) : 0);
        int64_t v460 = ((v456 + -33) > 0 ? (v456 + -33) : 0);
        int64_t v461 = ((v460 / 68) % 7);
        int64_t v462 = ((v460 % 68) % 3);
        int64_t v463 = (v456 + -4);
        int64_t v464 = (v456 + -2);
        int64_t v465 = ((v464 / 68) % 7);
        int64_t v466 = ((v464 % 68) % 2);
        int64_t v467 = (((v456 + -1) / 68) % 7);
        s8[(v_250 + i_137)] = ((((((((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v405)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v405)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v405) ? 0.0 : ((((int64_t)(((uint64_t)(v406)) + ((uint64_t)(478)))) == v405) ? s9[(v406 + 102)] : ((477 == v405) ? v_252 : ((476 == v405) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v407 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v407 % 68) % 32))))))) + ((uint64_t)(36)))) == v405) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v409)) * ((uint64_t)(68)))))) + ((uint64_t)(v410)))))) + ((uint64_t)(33)))) == v405) ? s9[(((v409 * 14) + v410) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v411 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v411 % 68) % 29))))))) + ((uint64_t)(4)))) == v405) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v413)) * ((uint64_t)(68)))))) + ((uint64_t)(v414)))))) + ((uint64_t)(2)))) == v405) ? s9[(((v413 * 14) + v414) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v415)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v405) ? s9[((v415 * 14) + 3)] : 0.0))))))))) * s7[(v416 + 42)]) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v417)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v417)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v417) ? 0.0 : ((478 == v417) ? v_254 : ((477 == v417) ? v_252 : ((476 == v417) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v418 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v418 % 68) % 32))))))) + ((uint64_t)(36)))) == v417) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v420)) * ((uint64_t)(68)))))) + ((uint64_t)(v421)))))) + ((uint64_t)(33)))) == v417) ? s9[(((v420 * 14) + v421) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v422 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v422 % 68) % 29))))))) + ((uint64_t)(4)))) == v417) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v423)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v417) ? s9[((v423 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v424)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v417) ? s9[((v424 * 14) + 3)] : 0.0))))))))) * s7[(v416 + 56)])) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v425)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v425)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v425) ? 0.0 : ((((int64_t)(((uint64_t)(v426)) + ((uint64_t)(478)))) == v425) ? s9[(v426 + 102)] : ((477 == v425) ? v_252 : ((476 == v425) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v427 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v427 % 68) % 32))))))) + ((uint64_t)(36)))) == v425) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v429)) * ((uint64_t)(68)))))) + ((uint64_t)(v430)))))) + ((uint64_t)(33)))) == v425) ? s9[(((v429 * 14) + v430) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v431 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v431 % 68) % 29))))))) + ((uint64_t)(4)))) == v425) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v433)) * ((uint64_t)(68)))))) + ((uint64_t)(v434)))))) + ((uint64_t)(2)))) == v425) ? s9[(((v433 * 14) + v434) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v435)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v425) ? s9[((v435 * 14) + 3)] : 0.0))))))))) * s7[(v416 + 70)])) + (((509 == v436) ? v_255 : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v436)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v436)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v436) ? 0.0 : ((((int64_t)(((uint64_t)(v437)) + ((uint64_t)(478)))) == v436) ? s9[(v437 + 102)] : ((477 == v436) ? v_252 : ((476 == v436) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v438 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v438 % 68) % 32))))))) + ((uint64_t)(36)))) == v436) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v440)) * ((uint64_t)(68)))))) + ((uint64_t)(v441)))))) + ((uint64_t)(33)))) == v436) ? s9[(((v440 * 14) + v441) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v442 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v442 % 68) % 29))))))) + ((uint64_t)(4)))) == v436) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v444)) * ((uint64_t)(68)))))) + ((uint64_t)(v445)))))) + ((uint64_t)(2)))) == v436) ? s9[(((v444 * 14) + v445) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v446)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v436) ? s9[((v446 * 14) + 3)] : 0.0)))))))))) * s7[(v416 + 126)])) + (((((int64_t)(((uint64_t)(v448)) + ((uint64_t)(509)))) == v447) ? s9[(v448 + 108)] : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v447)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v447)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v447) ? 0.0 : ((478 == v447) ? v_254 : ((477 == v447) ? v_252 : ((476 == v447) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v449 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v449 % 68) % 32))))))) + ((uint64_t)(36)))) == v447) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v451)) * ((uint64_t)(68)))))) + ((uint64_t)(v452)))))) + ((uint64_t)(33)))) == v447) ? s9[(((v451 * 14) + v452) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v453 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v453 % 68) % 29))))))) + ((uint64_t)(4)))) == v447) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v454)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v447) ? s9[((v454 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v455)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v447) ? s9[((v455 * 14) + 3)] : 0.0)))))))))) * s7[(v416 + 140)])) + (((((int64_t)(((uint64_t)(v457)) + ((uint64_t)(509)))) == v456) ? s9[(v457 + 108)] : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v456)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v456)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v456) ? 0.0 : ((((int64_t)(((uint64_t)(v458)) + ((uint64_t)(478)))) == v456) ? s9[(v458 + 102)] : ((477 == v456) ? v_252 : ((476 == v456) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v459 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v459 % 68) % 32))))))) + ((uint64_t)(36)))) == v456) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v461)) * ((uint64_t)(68)))))) + ((uint64_t)(v462)))))) + ((uint64_t)(33)))) == v456) ? s9[(((v461 * 14) + v462) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v463 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v463 % 68) % 29))))))) + ((uint64_t)(4)))) == v456) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v465)) * ((uint64_t)(68)))))) + ((uint64_t)(v466)))))) + ((uint64_t)(2)))) == v456) ? s9[(((v465 * 14) + v466) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v467)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v456) ? s9[((v467 * 14) + 3)] : 0.0)))))))))) * s7[(v416 + 154)]));
      }
    }
  }
  for (long long i_138 = 0; i_138 < 16; ++i_138) {
    int64_t v_256 = (i_138 * 56);
    int64_t v_257 = (i_138 * 32);
    int64_t v_258 = (i_138 * 392);
    for (long long i_139 = 0; i_139 < 4; ++i_139) {
      double acc_9 = 0.0;
      int64_t v_259 = (v_258 + i_139);
      for (long long r_9 = 0; r_9 < 7; ++r_9) {
        acc_9 = (acc_9 + s8[((v_259 + (r_9 * 14)) + 3)]);
      }
      int64_t v468 = (v_257 + k_35[i_139]);
      int64_t v469 = (((v468 + -478) > 0 ? (v468 + -478) : 0) % 2);
      int64_t v470 = ((v468 + -36) > 0 ? (v468 + -36) : 0);
      int64_t v471 = ((v468 + -33) > 0 ? (v468 + -33) : 0);
      int64_t v472 = (v471 / 68);
      int64_t v473 = ((v471 % 68) % 3);
      int64_t v474 = ((v468 + -4) > 0 ? (v468 + -4) : 0);
      int64_t v475 = ((v468 + -2) > 0 ? (v468 + -2) : 0);
      int64_t v476 = ((v475 / 68) % 7);
      int64_t v477 = ((v475 % 68) % 2);
      int64_t v478 = ((((v468 + -1) > 0 ? (v468 + -1) : 0) / 68) % 7);
      int64_t v479 = (v_257 + k_36[i_139]);
      int64_t v480 = ((v479 + -36) > 0 ? (v479 + -36) : 0);
      int64_t v481 = ((v479 + -33) > 0 ? (v479 + -33) : 0);
      int64_t v482 = (v481 / 68);
      int64_t v483 = ((v481 % 68) % 3);
      int64_t v484 = ((v479 + -4) > 0 ? (v479 + -4) : 0);
      int64_t v485 = ((((v479 + -2) > 0 ? (v479 + -2) : 0) / 68) % 7);
      int64_t v486 = ((((v479 + -1) > 0 ? (v479 + -1) : 0) / 68) % 7);
      int64_t v487 = (v_257 + k_37[i_139]);
      int64_t v488 = (((v487 + -478) > 0 ? (v487 + -478) : 0) % 2);
      int64_t v489 = ((v487 + -36) > 0 ? (v487 + -36) : 0);
      int64_t v490 = ((v487 + -33) > 0 ? (v487 + -33) : 0);
      int64_t v491 = (v490 / 68);
      int64_t v492 = ((v490 % 68) % 3);
      int64_t v493 = ((v487 + -4) > 0 ? (v487 + -4) : 0);
      int64_t v494 = ((v487 + -2) > 0 ? (v487 + -2) : 0);
      int64_t v495 = ((v494 / 68) % 7);
      int64_t v496 = ((v494 % 68) % 2);
      int64_t v497 = ((((v487 + -1) > 0 ? (v487 + -1) : 0) / 68) % 7);
      s7[((v_256 + i_139) + 3)] = ((((((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v468)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v468)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v468) ? 0.0 : ((((int64_t)(((uint64_t)(v469)) + ((uint64_t)(478)))) == v468) ? s9[(v469 + 102)] : ((477 == v468) ? v_252 : ((476 == v468) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v470 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v470 % 68) % 32))))))) + ((uint64_t)(36)))) == v468) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v472)) * ((uint64_t)(68)))))) + ((uint64_t)(v473)))))) + ((uint64_t)(33)))) == v468) ? s9[(((v472 * 14) + v473) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v474 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v474 % 68) % 29))))))) + ((uint64_t)(4)))) == v468) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v476)) * ((uint64_t)(68)))))) + ((uint64_t)(v477)))))) + ((uint64_t)(2)))) == v468) ? s9[(((v476 * 14) + v477) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v478)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v468) ? s9[((v478 * 14) + 3)] : 0.0))))))))) * s3[(i_139 + 10)]) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v479)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v479)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v479) ? 0.0 : ((478 == v479) ? v_254 : ((477 == v479) ? v_252 : ((476 == v479) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v480 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v480 % 68) % 32))))))) + ((uint64_t)(36)))) == v479) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v482)) * ((uint64_t)(68)))))) + ((uint64_t)(v483)))))) + ((uint64_t)(33)))) == v479) ? s9[(((v482 * 14) + v483) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v484 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v484 % 68) % 29))))))) + ((uint64_t)(4)))) == v479) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v485)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v479) ? s9[((v485 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v486)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v479) ? s9[((v486 * 14) + 3)] : 0.0))))))))) * s3[(i_139 + 17)])) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v487)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v487)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v487) ? 0.0 : ((((int64_t)(((uint64_t)(v488)) + ((uint64_t)(478)))) == v487) ? s9[(v488 + 102)] : ((477 == v487) ? v_252 : ((476 == v487) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v489 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v489 % 68) % 32))))))) + ((uint64_t)(36)))) == v487) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v491)) * ((uint64_t)(68)))))) + ((uint64_t)(v492)))))) + ((uint64_t)(33)))) == v487) ? s9[(((v491 * 14) + v492) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v493 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v493 % 68) % 29))))))) + ((uint64_t)(4)))) == v487) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v495)) * ((uint64_t)(68)))))) + ((uint64_t)(v496)))))) + ((uint64_t)(2)))) == v487) ? s9[(((v495 * 14) + v496) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v497)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v487) ? s9[((v497 * 14) + 3)] : 0.0))))))))) * s3[(i_139 + 24)])) + (0.0 + acc_9));
    }
  }
  for (long long i_140 = 0; i_140 < 16; ++i_140) {
    int64_t v_260 = (i_140 * 56);
    int64_t v_263 = (i_140 * 32);
    int64_t v_267 = (i_140 * 42);
    for (long long i_141 = 0; i_141 < 6; ++i_141) {
      int64_t v_261 = (i_141 * 7);
      int64_t v_262 = (v_260 + v_261);
      int64_t v_264 = (i_141 * 4);
      int64_t v_265 = (v_263 + v_264);
      int64_t v_266 = (i_141 * 28);
      int64_t v_268 = (v_267 + v_261);
      for (long long i_142 = 0; i_142 < 7; ++i_142) {
        double acc_10 = 0.0;
        for (long long r_10 = k_41[(v_268 + i_142)]; r_10 < k_41[((v_268 + i_142) + 1)]; ++r_10) {
          int64_t v187 = k_42[(r_10 % 147)];
          acc_10 = (acc_10 + s8[(((((r_10 / 147) * 392) + ((v187 / 7) * 14)) + (v187 % 7)) + 7)]);
        }
        double acc_11 = 0.0;
        for (long long r_11 = k_43[(v_268 + i_142)]; r_11 < k_43[((v_268 + i_142) + 1)]; ++r_11) {
          int64_t v188 = k_44[((r_11 % 147) + 28)];
          acc_11 = (acc_11 + s8[((((r_11 / 147) * 392) + ((v188 / 7) * 14)) + (v188 % 7))]);
        }
        int64_t v498 = (v_265 + k_38[i_142]);
        int64_t v499 = (((v498 + -478) > 0 ? (v498 + -478) : 0) % 2);
        int64_t v500 = ((v498 + -36) > 0 ? (v498 + -36) : 0);
        int64_t v501 = ((v498 + -33) > 0 ? (v498 + -33) : 0);
        int64_t v502 = (v501 / 68);
        int64_t v503 = ((v501 % 68) % 3);
        int64_t v504 = (v498 + -4);
        int64_t v505 = (v498 + -2);
        int64_t v506 = ((v505 / 68) % 7);
        int64_t v507 = ((v505 % 68) % 2);
        int64_t v508 = (((v498 + -1) / 68) % 7);
        int64_t v509 = (v_266 + i_142);
        int64_t v510 = (v_265 + k_39[i_142]);
        int64_t v511 = ((v510 + -36) > 0 ? (v510 + -36) : 0);
        int64_t v512 = ((v510 + -33) > 0 ? (v510 + -33) : 0);
        int64_t v513 = (v512 / 68);
        int64_t v514 = ((v512 % 68) % 3);
        int64_t v515 = (v510 + -4);
        int64_t v516 = (((v510 + -2) / 68) % 7);
        int64_t v517 = (((v510 + -1) / 68) % 7);
        int64_t v518 = (v_265 + k_40[i_142]);
        int64_t v519 = (((v518 + -478) > 0 ? (v518 + -478) : 0) % 2);
        int64_t v520 = ((v518 + -36) > 0 ? (v518 + -36) : 0);
        int64_t v521 = ((v518 + -33) > 0 ? (v518 + -33) : 0);
        int64_t v522 = (v521 / 68);
        int64_t v523 = ((v521 % 68) % 3);
        int64_t v524 = (v518 + -4);
        int64_t v525 = (v518 + -2);
        int64_t v526 = ((v525 / 68) % 7);
        int64_t v527 = ((v525 % 68) % 2);
        int64_t v528 = (((v518 + -1) / 68) % 7);
        s7[((v_262 + i_142) + 7)] = ((((((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v498)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v498)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v498) ? 0.0 : ((((int64_t)(((uint64_t)(v499)) + ((uint64_t)(478)))) == v498) ? s9[(v499 + 102)] : ((477 == v498) ? v_252 : ((476 == v498) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v500 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v500 % 68) % 32))))))) + ((uint64_t)(36)))) == v498) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v502)) * ((uint64_t)(68)))))) + ((uint64_t)(v503)))))) + ((uint64_t)(33)))) == v498) ? s9[(((v502 * 14) + v503) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v504 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v504 % 68) % 29))))))) + ((uint64_t)(4)))) == v498) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v506)) * ((uint64_t)(68)))))) + ((uint64_t)(v507)))))) + ((uint64_t)(2)))) == v498) ? s9[(((v506 * 14) + v507) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v508)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v498) ? s9[((v508 * 14) + 3)] : 0.0))))))))) * s3[(v509 + 35)]) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v510)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v510)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v510) ? 0.0 : ((478 == v510) ? v_254 : ((477 == v510) ? v_252 : ((476 == v510) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v511 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v511 % 68) % 32))))))) + ((uint64_t)(36)))) == v510) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v513)) * ((uint64_t)(68)))))) + ((uint64_t)(v514)))))) + ((uint64_t)(33)))) == v510) ? s9[(((v513 * 14) + v514) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v515 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v515 % 68) % 29))))))) + ((uint64_t)(4)))) == v510) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v516)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v510) ? s9[((v516 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v517)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v510) ? s9[((v517 * 14) + 3)] : 0.0))))))))) * s3[(v509 + 42)])) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v518)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v518)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v518) ? 0.0 : ((((int64_t)(((uint64_t)(v519)) + ((uint64_t)(478)))) == v518) ? s9[(v519 + 102)] : ((477 == v518) ? v_252 : ((476 == v518) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v520 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v520 % 68) % 32))))))) + ((uint64_t)(36)))) == v518) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v522)) * ((uint64_t)(68)))))) + ((uint64_t)(v523)))))) + ((uint64_t)(33)))) == v518) ? s9[(((v522 * 14) + v523) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v524 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v524 % 68) % 29))))))) + ((uint64_t)(4)))) == v518) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v526)) * ((uint64_t)(68)))))) + ((uint64_t)(v527)))))) + ((uint64_t)(2)))) == v518) ? s9[(((v526 * 14) + v527) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v528)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v518) ? s9[((v528 * 14) + 3)] : 0.0))))))))) * s3[(v509 + 49)])) + (acc_10 + acc_11));
      }
    }
  }
  for (long long i_143 = 0; i_143 < 16; ++i_143) {
    int64_t v_269 = (i_143 * 56);
    int64_t v_270 = (i_143 * 32);
    int64_t v_271 = (i_143 * 392);
    for (long long i_144 = 0; i_144 < 6; ++i_144) {
      double acc_12 = 0.0;
      int64_t v_272 = (v_271 + i_144);
      for (long long r_12 = 0; r_12 < 7; ++r_12) {
        acc_12 = (acc_12 + s8[((v_272 + (((i_144 + k_48[r_12]) / 7) * 14)) + 7)]);
      }
      int64_t v529 = (v_270 + k_45[i_144]);
      int64_t v530 = (((v529 + -478) > 0 ? (v529 + -478) : 0) % 2);
      int64_t v531 = ((v529 + -36) > 0 ? (v529 + -36) : 0);
      int64_t v532 = ((v529 + -33) > 0 ? (v529 + -33) : 0);
      int64_t v533 = ((v532 / 68) % 7);
      int64_t v534 = ((v532 % 68) % 3);
      int64_t v535 = (v529 + -4);
      int64_t v536 = (v529 + -2);
      int64_t v537 = ((v536 / 68) % 7);
      int64_t v538 = ((v536 % 68) % 2);
      int64_t v539 = (((v529 + -1) / 68) % 7);
      int64_t v540 = (v_270 + k_46[i_144]);
      int64_t v541 = ((v540 + -509) > 0 ? (v540 + -509) : 0);
      int64_t v542 = ((v540 + -36) > 0 ? (v540 + -36) : 0);
      int64_t v543 = ((v540 + -33) > 0 ? (v540 + -33) : 0);
      int64_t v544 = ((v543 / 68) % 7);
      int64_t v545 = ((v543 % 68) % 3);
      int64_t v546 = (v540 + -4);
      int64_t v547 = (((v540 + -2) / 68) % 7);
      int64_t v548 = (((v540 + -1) / 68) % 7);
      int64_t v549 = (v_270 + k_47[i_144]);
      int64_t v550 = ((v549 + -509) > 0 ? (v549 + -509) : 0);
      int64_t v551 = (((v549 + -478) > 0 ? (v549 + -478) : 0) % 2);
      int64_t v552 = ((v549 + -36) > 0 ? (v549 + -36) : 0);
      int64_t v553 = ((v549 + -33) > 0 ? (v549 + -33) : 0);
      int64_t v554 = ((v553 / 68) % 7);
      int64_t v555 = ((v553 % 68) % 3);
      int64_t v556 = (v549 + -4);
      int64_t v557 = (v549 + -2);
      int64_t v558 = ((v557 / 68) % 7);
      int64_t v559 = ((v557 % 68) % 2);
      int64_t v560 = (((v549 + -1) / 68) % 7);
      s7[((v_269 + i_144) + 49)] = ((((((509 == v529) ? v_255 : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v529)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v529)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v529) ? 0.0 : ((((int64_t)(((uint64_t)(v530)) + ((uint64_t)(478)))) == v529) ? s9[(v530 + 102)] : ((477 == v529) ? v_252 : ((476 == v529) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v531 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v531 % 68) % 32))))))) + ((uint64_t)(36)))) == v529) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v533)) * ((uint64_t)(68)))))) + ((uint64_t)(v534)))))) + ((uint64_t)(33)))) == v529) ? s9[(((v533 * 14) + v534) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v535 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v535 % 68) % 29))))))) + ((uint64_t)(4)))) == v529) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v537)) * ((uint64_t)(68)))))) + ((uint64_t)(v538)))))) + ((uint64_t)(2)))) == v529) ? s9[(((v537 * 14) + v538) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v539)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v529) ? s9[((v539 * 14) + 3)] : 0.0)))))))))) * s3[(i_144 + 203)]) + (((((int64_t)(((uint64_t)(v541)) + ((uint64_t)(509)))) == v540) ? s9[(v541 + 108)] : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v540)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v540)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v540) ? 0.0 : ((478 == v540) ? v_254 : ((477 == v540) ? v_252 : ((476 == v540) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v542 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v542 % 68) % 32))))))) + ((uint64_t)(36)))) == v540) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v544)) * ((uint64_t)(68)))))) + ((uint64_t)(v545)))))) + ((uint64_t)(33)))) == v540) ? s9[(((v544 * 14) + v545) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v546 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v546 % 68) % 29))))))) + ((uint64_t)(4)))) == v540) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v547)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v540) ? s9[((v547 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v548)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v540) ? s9[((v548 * 14) + 3)] : 0.0)))))))))) * s3[(i_144 + 210)])) + (((((int64_t)(((uint64_t)(v550)) + ((uint64_t)(509)))) == v549) ? s9[(v550 + 108)] : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v549)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v549)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v549) ? 0.0 : ((((int64_t)(((uint64_t)(v551)) + ((uint64_t)(478)))) == v549) ? s9[(v551 + 102)] : ((477 == v549) ? v_252 : ((476 == v549) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v552 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v552 % 68) % 32))))))) + ((uint64_t)(36)))) == v549) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v554)) * ((uint64_t)(68)))))) + ((uint64_t)(v555)))))) + ((uint64_t)(33)))) == v549) ? s9[(((v554 * 14) + v555) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v556 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v556 % 68) % 29))))))) + ((uint64_t)(4)))) == v549) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v558)) * ((uint64_t)(68)))))) + ((uint64_t)(v559)))))) + ((uint64_t)(2)))) == v549) ? s9[(((v558 * 14) + v559) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v560)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v549) ? s9[((v560 * 14) + 3)] : 0.0)))))))))) * s3[(i_144 + 217)])) + (acc_12 + 0.0));
    }
  }
  for (long long it_5_start = 0; it_5_start <= 8 - SCALY_WIDTH_2_4_8_8; it_5_start += SCALY_WIDTH_2_4_8_8) {
    lanes_16(it_5_start, SCALY_WIDTH_2_4_8_8, physics, s1, s10, s11, s12, s13, s14, s2, s3, s8, s9);
  }
#if (8 % SCALY_WIDTH_2_4_8_8) != 0
  lanes_16(8 - 8 % SCALY_WIDTH_2_4_8_8, 8 % SCALY_WIDTH_2_4_8_8, physics, s1, s10, s11, s12, s13, s14, s2, s3, s8, s9);
#endif
  for (long long it_6_start = 0; it_6_start <= 28 - SCALY_WIDTH_1_2_4_8; it_6_start += SCALY_WIDTH_1_2_4_8) {
    lanes_17(it_6_start, SCALY_WIDTH_1_2_4_8, physics, s1, s2, s4, s5, s6, s8, s9);
  }
#if (28 % SCALY_WIDTH_1_2_4_8) != 0
  lanes_17(28 - 28 % SCALY_WIDTH_1_2_4_8, 28 % SCALY_WIDTH_1_2_4_8, physics, s1, s2, s4, s5, s6, s8, s9);
#endif
  for (long long i_147 = 0; i_147 < 56; ++i_147) {
    double acc_13 = 0.0;
    for (long long r_13 = k_50[i_147]; r_13 < k_50[(i_147 + 1)]; ++r_13) {
      acc_13 = (acc_13 + s1[k_51[r_13]]);
    }
    double acc_14 = 0.0;
    for (long long r_14 = k_53[i_147]; r_14 < k_53[(i_147 + 1)]; ++r_14) {
      acc_14 = (acc_14 + s1[k_54[r_14]]);
    }
    s2[i_147] = (s3[i_147] + ((k_49[i_147] ? acc_13 : 0.0) + (k_52[i_147] ? acc_14 : 0.0)));
  }
  for (long long i_148 = 0; i_148 < 3; ++i_148) {
    int64_t v_273 = (i_148 * 128);
    for (long long i_149_start = 0; i_149_start <= 128 - SCALY_WIDTH_8_8_8_8; i_149_start += SCALY_WIDTH_8_8_8_8) {
      lanes_18(i_149_start, SCALY_WIDTH_8_8_8_8, pw, s1, v_273);
    }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_18(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s1, v_273);
#endif
  }
  for (long long i_150_start = 0; i_150_start <= 4 - SCALY_WIDTH_4_4_4_4; i_150_start += SCALY_WIDTH_4_4_4_4) {
    lanes_19(i_150_start, SCALY_WIDTH_4_4_4_4, pw, s3);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_19(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, pw, s3);
#endif
  for (long long i_151 = 0; i_151 < 256; ++i_151) {
    int64_t v_274 = (i_151 * 6);
    for (long long i_152_start = 0; i_152_start <= 6 - SCALY_WIDTH_8_8_8_8; i_152_start += SCALY_WIDTH_8_8_8_8) {
      lanes_20(i_152_start, SCALY_WIDTH_8_8_8_8, pw, s4, v_274);
    }
#if (6 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_20(6 - 6 % SCALY_WIDTH_8_8_8_8, 6 % SCALY_WIDTH_8_8_8_8, pw, s4, v_274);
#endif
  }
  for (long long i_153_start = 0; i_153_start <= 256 - SCALY_WIDTH_8_8_8_8; i_153_start += SCALY_WIDTH_8_8_8_8) {
    lanes_21(i_153_start, SCALY_WIDTH_8_8_8_8, pw, s5);
  }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_21(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s5);
#endif
  for (long long i_154 = 0; i_154 < 128; ++i_154) {
    int64_t v_275 = (i_154 * 256);
    for (long long i_155_start = 0; i_155_start <= 256 - SCALY_WIDTH_8_8_8_8; i_155_start += SCALY_WIDTH_8_8_8_8) {
      lanes_22(i_155_start, SCALY_WIDTH_8_8_8_8, pw, s6, v_275);
    }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_22(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s6, v_275);
#endif
  }
  for (long long i_156_start = 0; i_156_start <= 128 - SCALY_WIDTH_8_8_8_8; i_156_start += SCALY_WIDTH_8_8_8_8) {
    lanes_23(i_156_start, SCALY_WIDTH_8_8_8_8, pw, s8);
  }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_23(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s8);
#endif
  for (long long i_157 = 0; i_157 < 2; ++i_157) {
    int64_t v_276 = (i_157 * 256);
    for (long long i_158 = 0; i_158 < 256; ++i_158) {
      double acc_15 = 0.0;
      int64_t v_277 = (i_158 * 6);
      for (long long r_15 = 0; r_15 < 6; ++r_15) {
        acc_15 = (acc_15 + (pw[(0 + ((v_277 + r_15) + 4))] * k_57[(k_55[r_15] + (i_157 * k_56[r_15]))]));
      }
      s9[(v_276 + i_158)] = acc_15;
    }
  }
  for (long long i_159_start = 0; i_159_start <= 4 - SCALY_WIDTH_4_4_4_4; i_159_start += SCALY_WIDTH_4_4_4_4) {
    lanes_24(i_159_start, SCALY_WIDTH_4_4_4_4, k_57, k_58, pw, s10);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_24(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, k_57, k_58, pw, s10);
#endif
  double v_280 = physics[(0 + 3)];
  double v_281 = dt[(0 + 0)];
  double v_282 = physics[(0 + 2)];
  for (long long i_161_start = 0; i_161_start <= 4 - SCALY_WIDTH_4_4_4_4; i_161_start += SCALY_WIDTH_4_4_4_4) {
    lanes_25(i_161_start, SCALY_WIDTH_4_4_4_4, k_57, s11, v_280, v_281, v_282);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_25(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, k_57, s11, v_280, v_281, v_282);
#endif
  for (long long it_7 = 0; it_7 < 8; ++it_7) {
    double v_284 = bar_x[((0 + (7 * it_7)) + 3)];
    double v_285 = bar_x[((0 + (7 * it_7)) + 4)];
    double v_286 = bar_x[((0 + (7 * it_7)) + 6)];
    double v_287 = (v_285 - v_286);
    for (long long i_162 = 0; i_162 < 256; ++i_162) {
      double acc_17 = 0.0;
      int64_t v_283 = (i_162 * 6);
      for (long long r_17 = 0; r_17 < 6; ++r_17) {
        int64_t v326 = (r_17 < 3 ? r_17 : 3);
        acc_17 = (acc_17 + (s4[(v_283 + r_17)] * ((r_17 < 4) ? (((v326 < 1) ? v_284 : ((v326 < 2) ? v_287 : bar_x[((0 + (7 * it_7)) + ((int64_t)((v326 < 3) ? 5 : 6)))])) / s3[v326]) : s0[((0 + (2 * it_7)) + ((int64_t)((((r_17 + -4) > 0 ? (r_17 + -4) : 0) < 1) ? 1 : 0)))])));
      }
      s14[i_162] = (acc_17 + s5[i_162]);
    }
    for (long long i_163 = 0; i_163 < 256; ++i_163) {
      double v340 = s14[i_163];
      s15[i_163] = sqrt(((v340 * v340) + 0.0001));
    }
    for (long long i_164 = 0; i_164 < 128; ++i_164) {
      double acc_18 = 0.0;
      int64_t v_288 = (i_164 * 256);
      for (long long r_18 = 0; r_18 < 256; ++r_18) {
        acc_18 = (acc_18 + (s6[(v_288 + r_18)] * (0.5 * (s14[r_18] + s15[r_18]))));
      }
      s16[i_164] = (acc_18 + s8[i_164]);
    }
    for (long long i_165 = 0; i_165 < 128; ++i_165) {
      double v341 = s16[i_165];
      s17[i_165] = sqrt(((v341 * v341) + 0.0001));
    }
    for (long long i_166 = 0; i_166 < 128; ++i_166) {
      s18[i_166] = (0.5 / s17[i_166]);
    }
    for (long long i_167 = 0; i_167 < 256; ++i_167) {
      s19[i_167] = (0.5 / s15[i_167]);
    }
    for (long long i_168 = 0; i_168 < 4; ++i_168) {
      int64_t v_289 = (i_168 * 2);
      int64_t v_290 = (i_168 * 128);
      for (long long i_169 = 0; i_169 < 2; ++i_169) {
        double acc_19 = 0.0;
        for (long long r_19 = 0; r_19 < 256; ++r_19) {
          double acc_20 = 0.0;
          for (long long r_20 = 0; r_20 < 128; ++r_20) {
            double v327 = s10[(r_20 + v_290)];
            double v328 = ((v327 * s18[r_20]) * s16[r_20]);
            acc_20 = (acc_20 + (((v327 + v328) + v328) * s6[(r_19 + (r_20 * 256))]));
          }
          double v329 = (((acc_20 * 0.5) * s19[r_19]) * s14[r_19]);
          acc_19 = (acc_19 + ((((acc_20 * 0.5) + v329) + v329) * s4[(((r_19 * 6) + i_169) + 4)]));
        }
        s20[(v_289 + i_169)] = acc_19;
      }
    }
    for (long long i_170 = 0; i_170 < 4; ++i_170) {
      int64_t v342 = (i_170 * 2);
      s13[(v342 + 4)] = s20[(v342 + 1)];
    }
    for (long long i_171 = 0; i_171 < 4; ++i_171) {
      int64_t v343 = (i_171 * 2);
      s13[(v343 + 5)] = (s11[i_171] + s20[v343]);
    }
    for (long long i_172_start = 0; i_172_start <= 128 - SCALY_WIDTH_8_8_8_8; i_172_start += SCALY_WIDTH_8_8_8_8) {
      lanes_26(i_172_start, SCALY_WIDTH_8_8_8_8, s1, s2, s21, it_7);
    }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_26(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, s1, s2, s21, it_7);
#endif
    for (long long i_173 = 0; i_173 < 2; ++i_173) {
      int64_t v_291 = (i_173 * 256);
      for (long long i_174 = 0; i_174 < 256; ++i_174) {
        int64_t v344 = (v_291 + i_174);
        s22[v344] = (s19[i_174] * ((2.0 * s14[i_174]) * s9[v344]));
      }
    }
    for (long long i_175 = 0; i_175 < 2; ++i_175) {
      int64_t v_292 = (i_175 * 2);
      int64_t v_294 = (i_175 * 256);
      int64_t v_295 = (i_175 * 256);
      for (long long i_176 = 0; i_176 < 2; ++i_176) {
        double acc_22 = 0.0;
        for (long long r_22 = 0; r_22 < 256; ++r_22) {
          double acc_23 = 0.0;
          for (long long r_23 = 0; r_23 < 128; ++r_23) {
            double acc_24 = 0.0;
            int64_t v_293 = (r_23 * 256);
            for (long long r_24 = 0; r_24 < 256; ++r_24) {
              int64_t v331 = (r_24 + v_294);
              acc_24 = (acc_24 + (s6[(v_293 + r_24)] * (0.5 * (s9[v331] + s22[v331]))));
            }
            double v332 = s21[r_23];
            double v333 = s18[r_23];
            double v334 = s16[r_23];
            acc_23 = (acc_23 + ((2.0 * (((v332 * v333) * acc_24) - ((v332 * ((v333 * (v333 * ((2.0 * v334) * acc_24))) / s17[r_23])) * v334))) * s6[(r_22 + (r_23 * 256))]));
          }
          double acc_25 = 0.0;
          for (long long r_25 = 0; r_25 < 128; ++r_25) {
            double v335 = s21[r_25];
            double v336 = ((v335 * s18[r_25]) * s16[r_25]);
            acc_25 = (acc_25 + (((v335 + v336) + v336) * s6[(r_22 + (r_25 * 256))]));
          }
          double v337 = s19[r_22];
          int64_t v338 = (r_22 + v_295);
          double v339 = (((((acc_23 * 0.5) * v337) - ((acc_25 * 0.5) * ((v337 * s22[v338]) / s15[r_22]))) * s14[r_22]) + (((acc_25 * 0.5) * v337) * s9[v338]));
          acc_22 = (acc_22 + ((((acc_23 * 0.5) + v339) + v339) * s4[(((r_22 * 6) + i_176) + 4)]));
        }
        s23[(v_292 + i_176)] = acc_22;
      }
    }
    for (long long i_177 = 0; i_177 < 2; ++i_177) {
      int64_t v345 = (i_177 * 2);
      s13[v345] = s23[(v345 + 1)];
    }
    for (long long i_178 = 0; i_178 < 2; ++i_178) {
      int64_t v346 = (i_178 * 2);
      s13[(v346 + 1)] = s23[v346];
    }
    for (long long i_179 = 0; i_179 < 12; ++i_179) {
      s12[((it_7 * 12) + i_179)] = s13[(0 + i_179)];
    }
  }
  double v_296 = lam_f[0];
  double v_297 = (v_296 * 1.0);
  double v_298 = (v_297 * 0.0);
  for (long long i_180 = 0; i_180 < 60; ++i_180) {
    sphess_gamma_u_s_u_s[k_59[i_180]] = ((((0.0 + (s7[k_60[i_180]] * s12[k_61[i_180]])) + (s7[k_62[i_180]] * s12[k_63[i_180]])) + (s7[k_64[i_180]] * s12[k_65[i_180]])) + ((v_298 * k_67[k_66[i_180]]) + v_298));
  }
  double v_299 = s12[76];
  double v_300 = s12[78];
  double v_301 = s12[80];
  double v_302 = (v_298 * 10.0);
  double v_303 = (v_302 + v_298);
  for (long long i_181 = 0; i_181 < 12; ++i_181) {
    int64_t v564 = (i_181 * 56);
    sphess_gamma_u_s_u_s[(i_181 + 78)] = ((((0.0 + (s7[(v564 + 45)] * v_299)) + (s7[(v564 + 46)] * v_300)) + (s7[(v564 + 47)] * v_301)) + v_303);
  }
  double v_304 = s12[77];
  double v_305 = s12[79];
  double v_306 = s12[81];
  double v_307 = (v_298 * 1.0);
  double v_308 = (v_307 + v_298);
  for (long long i_182 = 0; i_182 < 12; ++i_182) {
    int64_t v565 = (i_182 * 56);
    sphess_gamma_u_s_u_s[(i_182 + 91)] = ((((0.0 + (s7[(v565 + 45)] * v_304)) + (s7[(v565 + 46)] * v_305)) + (s7[(v565 + 47)] * v_306)) + v_308);
  }
  double v_309 = s12[88];
  double v_310 = s12[90];
  double v_311 = s12[92];
  for (long long i_183 = 0; i_183 < 14; ++i_183) {
    int64_t v566 = (i_183 * 56);
    sphess_gamma_u_s_u_s[(i_183 + 105)] = ((((0.0 + (s7[(v566 + 52)] * v_309)) + (s7[(v566 + 53)] * v_310)) + (s7[(v566 + 54)] * v_311)) + v_303);
  }
  double v_312 = s12[89];
  double v_313 = s12[91];
  double v_314 = s12[93];
  for (long long i_184 = 0; i_184 < 14; ++i_184) {
    int64_t v567 = (i_184 * 56);
    sphess_gamma_u_s_u_s[(i_184 + 120)] = ((((0.0 + (s7[(v567 + 52)] * v_312)) + (s7[(v567 + 53)] * v_313)) + (s7[(v567 + 54)] * v_314)) + v_308);
  }
  for (long long i_185 = 0; i_185 < 8; ++i_185) {
    int64_t v_315 = (i_185 * 3);
    int64_t v_316 = (i_185 * 12);
    int64_t v_317 = (i_185 * 119);
    for (long long i_186 = 0; i_186 < 3; ++i_186) {
      sphess_gamma_u_s_u_s[k_68[(v_315 + i_186)]] = ((((s12[(v_316 + k_69[i_186])] + (s7[(v_317 + k_70[i_186])] * s12[(v_316 + k_71[i_186])])) + (s7[(v_317 + k_72[i_186])] * s12[(v_316 + k_73[i_186])])) + (s7[(v_317 + k_74[i_186])] * s12[(v_316 + k_75[i_186])])) + (((v_297 * k_77[k_76[i_186]]) * k_67[k_78[i_186]]) + (v_297 * k_80[k_79[i_186]])));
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
