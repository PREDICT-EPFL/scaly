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
  SCALY_ALIGNAS(64) double f64[111840];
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
  int64_t v14[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v14[k] = ((i + k) < 3 ? (i + k) : 3);
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&pw[(0 + v14[0])]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = pw[(0 + v14[k])];
  lanes_4_4_4_4_vec_st(&s1[(v14[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_9(long long i, long long n, const double* pw, double* s2, int64_t v_21) {
  int64_t v11[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v11[k] = (v_21 + ((i + k) < 5 ? (i + k) : 5));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v11[0] + 4))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v11[k] + 4))];
  lanes_8_8_8_8_vec_st(&s2[(v11[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_10(long long i, long long n, const double* pw, double* s3) {
  int64_t v15[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v15[k] = ((i + k) < 255 ? (i + k) : 255);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v15[0] + 1540))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v15[k] + 1540))];
  lanes_8_8_8_8_vec_st(&s3[(v15[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_11(long long i, long long n, const double* pw, double* s4, int64_t v_22) {
  int64_t v12[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v12[k] = (v_22 + ((i + k) < 255 ? (i + k) : 255));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v12[0] + 1796))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v12[k] + 1796))];
  lanes_8_8_8_8_vec_st(&s4[(v12[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_12(long long i, long long n, const double* pw, double* s5) {
  int64_t v16[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v16[k] = ((i + k) < 127 ? (i + k) : 127);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v16[0] + 34564))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v16[k] + 34564))];
  lanes_8_8_8_8_vec_st(&s5[(v16[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_13(long long i, long long n, const double* pw, double* s6, int64_t v_23) {
  int64_t v13[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v13[k] = (v_23 + ((i + k) < 127 ? (i + k) : 127));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v13[0] + 34692))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v13[k] + 34692))];
  lanes_8_8_8_8_vec_st(&s6[(v13[0]) + 0], l, n);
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
  for (long long i_59 = 0; i_59 < 6; i_59 += 1) {
    lanes_1_1_2_8_vec b;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_59 * 14) + 97) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b;
  }
  double ls[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) ls[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 0)];
  lanes_1_1_2_8_vec l = *(const lanes_1_1_2_8_vec_mem*)ls;
  lanes_1_1_2_8_vec v_56 = l;
  double l_2s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_2s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 0)];
  lanes_1_1_2_8_vec l_2 = *(const lanes_1_1_2_8_vec_mem*)l_2s;
  lanes_1_1_2_8_vec v_57 = l_2;
  lanes_1_1_2_8_vec v_58 = (v_56 - v_57);
  lanes_1_1_2_8_vec v_59 = (v_58 * v_58);
  double l_3s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_3s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 1)];
  lanes_1_1_2_8_vec l_3 = *(const lanes_1_1_2_8_vec_mem*)l_3s;
  lanes_1_1_2_8_vec v_60 = l_3;
  double l_4s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_4s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 1)];
  lanes_1_1_2_8_vec l_4 = *(const lanes_1_1_2_8_vec_mem*)l_4s;
  lanes_1_1_2_8_vec v_61 = l_4;
  lanes_1_1_2_8_vec v_62 = (v_60 - v_61);
  lanes_1_1_2_8_vec v_63 = (v_62 * v_62);
  lanes_1_1_2_8_vec v_64 = (v_59 + v_63);
  lanes_1_1_2_8_vec v_65 = lanes_1_1_2_8_vec_sqrt(v_64);
  lanes_1_1_2_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_2[k] = 0.5;
  lanes_1_1_2_8_vec v_66 = (b_2 / v_65);
  lanes_1_1_2_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_3[k] = 2.0;
  lanes_1_1_2_8_vec v_67 = (b_3 * v_58);
  lanes_1_1_2_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_4[k] = 2.0;
  lanes_1_1_2_8_vec v_68 = (b_4 * v_62);
  for (long long i_60 = 0; i_60 < 6; i_60 += 1) {
    double l_5s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_5s[k] = k_20[k_19[i_60]];
    lanes_1_1_2_8_vec l_5 = *(const lanes_1_1_2_8_vec_mem*)l_5s;
    double l_6s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_6s[k] = k_20[k_21[i_60]];
    lanes_1_1_2_8_vec l_6 = *(const lanes_1_1_2_8_vec_mem*)l_6s;
    *(lanes_1_1_2_8_vec_mem*)(&s10[(((i_60 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_66 * ((v_67 * l_5) + (v_68 * l_6)));
  }
  lanes_1_1_2_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_5[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_69 = (v_65 - b_5);
  lanes_1_1_2_8_vec v_70 = (v_69 * v_69);
  lanes_1_1_2_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_6[k] = 0.0025000000000000005;
  lanes_1_1_2_8_vec v_71 = (v_70 + b_6);
  lanes_1_1_2_8_vec v_72 = lanes_1_1_2_8_vec_sqrt(v_71);
  lanes_1_1_2_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_7[k] = 0.5;
  lanes_1_1_2_8_vec v_73 = (b_7 / v_72);
  lanes_1_1_2_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_8[k] = 2.0;
  lanes_1_1_2_8_vec v_74 = (b_8 * v_69);
  for (long long i_61 = 0; i_61 < 6; i_61 += 1) {
    int64_t v355[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v355[k] = ((i_61 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_7 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v355[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s11[(v355[0]) + 0]) = (v_73 * (v_74 * l_7));
  }
  double l_8s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_8s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_1_2_8_vec l_8 = *(const lanes_1_1_2_8_vec_mem*)l_8s;
  *(lanes_1_1_2_8_vec_mem*)(&s12[(((0 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_8;
  int64_t v123[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v123[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 0));
  double l_9s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_9s[k] = physics[(v123[k] + 0)];
  lanes_1_1_2_8_vec l_9 = *(const lanes_1_1_2_8_vec_mem*)l_9s;
  double l_10s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_10s[k] = physics[(v123[k] + 1)];
  lanes_1_1_2_8_vec l_10 = *(const lanes_1_1_2_8_vec_mem*)l_10s;
  *(lanes_1_1_2_8_vec_mem*)(&s13[(((0 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_9 + l_10);
  lanes_1_1_2_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_9[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_75 = (v_65 + b_9);
  lanes_1_1_2_8_vec v_76 = (v_72 * v_75);
  lanes_1_1_2_8_vec v_77 = lanes_1_1_2_8_vec_sqrt(v_76);
  lanes_1_1_2_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_10[k] = 0.5;
  lanes_1_1_2_8_vec v_78 = (b_10 / v_77);
  for (long long i_62 = 0; i_62 < 6; i_62 += 1) {
    int64_t v356[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v356[k] = ((i_62 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_11 = *(const lanes_1_1_2_8_vec_mem*)(&s11[v356[0]]);
    lanes_1_1_2_8_vec l_12 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v356[0]]);
    lanes_1_1_2_8_vec b_11;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_11[k] = 2.2799999999999998;
    *(lanes_1_1_2_8_vec_mem*)(&s14[(v356[0]) + 0]) = ((v_78 * ((l_11 * v_75) + (v_72 * l_12))) / b_11);
  }
  double l_13s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_13s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 4)];
  lanes_1_1_2_8_vec l_13 = *(const lanes_1_1_2_8_vec_mem*)l_13s;
  lanes_1_1_2_8_vec v_79 = l_13;
  lanes_1_1_2_8_vec v_80 = lanes_1_1_2_8_vec_cos(v_79);
  double l_14s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_14s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 3)];
  lanes_1_1_2_8_vec l_14 = *(const lanes_1_1_2_8_vec_mem*)l_14s;
  lanes_1_1_2_8_vec v_81 = l_14;
  lanes_1_1_2_8_vec v_82 = lanes_1_1_2_8_vec_sin(v_79);
  for (long long i_63 = 0; i_63 < 6; i_63 += 1) {
    double l_15s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_15s[k] = k_20[k_22[i_63]];
    lanes_1_1_2_8_vec l_15 = *(const lanes_1_1_2_8_vec_mem*)l_15s;
    double l_16s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_16s[k] = k_20[k_23[i_63]];
    lanes_1_1_2_8_vec l_16 = *(const lanes_1_1_2_8_vec_mem*)l_16s;
    *(lanes_1_1_2_8_vec_mem*)(&s15[(((i_63 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((l_15 * v_80) - (v_81 * (v_82 * l_16)));
  }
  double l_17s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_17s[k] = physics[((0 + (((i + k) < 27 ? (i + k) : 27) * 0)) + 0)];
  lanes_1_1_2_8_vec l_17 = *(const lanes_1_1_2_8_vec_mem*)l_17s;
  *(lanes_1_1_2_8_vec_mem*)(&s16[(((0 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_17;
  double l_18s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_18s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 5)];
  lanes_1_1_2_8_vec l_18 = *(const lanes_1_1_2_8_vec_mem*)l_18s;
  lanes_1_1_2_8_vec v_83 = l_18;
  lanes_1_1_2_8_vec v_84 = (v_79 - v_83);
  lanes_1_1_2_8_vec v_85 = lanes_1_1_2_8_vec_cos(v_84);
  for (long long i_64 = 0; i_64 < 6; i_64 += 1) {
    double l_19s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_19s[k] = k_25[k_24[i_64]];
    lanes_1_1_2_8_vec l_19 = *(const lanes_1_1_2_8_vec_mem*)l_19s;
    *(lanes_1_1_2_8_vec_mem*)(&s17[(((i_64 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_85 * l_19);
  }
  int64_t v124[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v124[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 0));
  double l_20s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_20s[k] = physics[(v124[k] + 0)];
  lanes_1_1_2_8_vec l_20 = *(const lanes_1_1_2_8_vec_mem*)l_20s;
  double l_21s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_21s[k] = physics[(v124[k] + 1)];
  lanes_1_1_2_8_vec l_21 = *(const lanes_1_1_2_8_vec_mem*)l_21s;
  *(lanes_1_1_2_8_vec_mem*)(&s18[(((0 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_20 + l_21);
  lanes_1_1_2_8_vec v_86 = lanes_1_1_2_8_vec_sin(v_84);
  lanes_1_1_2_8_vec v_87 = (v_81 * v_86);
  lanes_1_1_2_8_vec l_22 = *(const lanes_1_1_2_8_vec_mem*)(&s13[((0 * SCALY_WIDTH_1_1_2_8) + 0)]);
  lanes_1_1_2_8_vec v_88 = l_22;
  lanes_1_1_2_8_vec v_89 = lanes_1_1_2_8_vec_cos(v_83);
  lanes_1_1_2_8_vec v_90 = (v_88 * v_89);
  lanes_1_1_2_8_vec v_91 = (v_87 / v_90);
  lanes_1_1_2_8_vec l_23 = *(const lanes_1_1_2_8_vec_mem*)(&s18[((0 * SCALY_WIDTH_1_1_2_8) + 0)]);
  lanes_1_1_2_8_vec v_92 = l_23;
  lanes_1_1_2_8_vec v_93 = lanes_1_1_2_8_vec_sin(v_83);
  for (long long i_65 = 0; i_65 < 6; i_65 += 1) {
    int64_t v357[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v357[k] = ((i_65 * SCALY_WIDTH_1_1_2_8) + k);
    double l_24s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_24s[k] = k_20[k_22[i_65]];
    lanes_1_1_2_8_vec l_24 = *(const lanes_1_1_2_8_vec_mem*)l_24s;
    lanes_1_1_2_8_vec l_25 = *(const lanes_1_1_2_8_vec_mem*)(&s17[v357[0]]);
    double l_26s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_26s[k] = k_20[k_26[i_65]];
    lanes_1_1_2_8_vec l_26 = *(const lanes_1_1_2_8_vec_mem*)l_26s;
    *(lanes_1_1_2_8_vec_mem*)(&s19[(v357[0]) + 0]) = ((((l_24 * v_86) + (v_81 * l_25)) + (v_91 * (v_92 * (v_93 * l_26)))) / v_90);
  }
  lanes_1_1_2_8_vec l_27 = *(const lanes_1_1_2_8_vec_mem*)(&s16[((0 * SCALY_WIDTH_1_1_2_8) + 0)]);
  lanes_1_1_2_8_vec v_94 = l_27;
  for (long long i_66 = 0; i_66 < 6; i_66 += 1) {
    int64_t v358[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v358[k] = ((i_66 * SCALY_WIDTH_1_1_2_8) + k);
    double l_28s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_28s[k] = k_20[k_22[i_66]];
    lanes_1_1_2_8_vec l_28 = *(const lanes_1_1_2_8_vec_mem*)l_28s;
    double l_29s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_29s[k] = k_20[k_23[i_66]];
    lanes_1_1_2_8_vec l_29 = *(const lanes_1_1_2_8_vec_mem*)l_29s;
    lanes_1_1_2_8_vec l_30 = *(const lanes_1_1_2_8_vec_mem*)(&s19[v358[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s20[(v358[0]) + 0]) = (((l_28 * v_82) + (v_81 * (v_80 * l_29))) - (v_94 * l_30));
  }
  double l_31s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_31s[k] = s5[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 2)];
  lanes_1_1_2_8_vec l_31 = *(const lanes_1_1_2_8_vec_mem*)l_31s;
  lanes_1_1_2_8_vec v_95 = l_31;
  lanes_1_1_2_8_vec v_96 = lanes_1_1_2_8_vec_sin(v_95);
  lanes_1_1_2_8_vec v_97 = (v_81 * v_80);
  lanes_1_1_2_8_vec v_98 = lanes_1_1_2_8_vec_cos(v_95);
  lanes_1_1_2_8_vec v_99 = (v_81 * v_82);
  lanes_1_1_2_8_vec l_32 = *(const lanes_1_1_2_8_vec_mem*)(&s12[((0 * SCALY_WIDTH_1_1_2_8) + 0)]);
  lanes_1_1_2_8_vec v_100 = l_32;
  lanes_1_1_2_8_vec v_101 = (v_100 * v_91);
  lanes_1_1_2_8_vec v_102 = (v_99 - v_101);
  for (long long i_67 = 0; i_67 < 6; i_67 += 1) {
    double l_33s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_33s[k] = k_20[k_27[i_67]];
    lanes_1_1_2_8_vec l_33 = *(const lanes_1_1_2_8_vec_mem*)l_33s;
    lanes_1_1_2_8_vec v125 = l_33;
    int64_t v359[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v359[k] = ((i_67 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_34 = *(const lanes_1_1_2_8_vec_mem*)(&s15[v359[0]]);
    lanes_1_1_2_8_vec l_35 = *(const lanes_1_1_2_8_vec_mem*)(&s20[v359[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s21[(v359[0]) + 0]) = (((l_34 * v_96) + (v_97 * (v_98 * v125))) + ((l_35 * v_98) - (v_102 * (v_96 * v125))));
  }
  for (long long i_68 = 0; i_68 < 6; i_68 += 1) {
    double l_36s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_36s[k] = k_20[k_27[i_68]];
    lanes_1_1_2_8_vec l_36 = *(const lanes_1_1_2_8_vec_mem*)l_36s;
    lanes_1_1_2_8_vec v126 = l_36;
    int64_t v360[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v360[k] = ((i_68 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_37 = *(const lanes_1_1_2_8_vec_mem*)(&s15[v360[0]]);
    lanes_1_1_2_8_vec l_38 = *(const lanes_1_1_2_8_vec_mem*)(&s20[v360[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s22[(v360[0]) + 0]) = (((l_37 * v_98) - (v_97 * (v_96 * v126))) - ((l_38 * v_96) + (v_102 * (v_98 * v126))));
  }
  lanes_1_1_2_8_vec v_103 = (v_97 * v_96);
  lanes_1_1_2_8_vec v_104 = (v_102 * v_98);
  lanes_1_1_2_8_vec v_105 = (v_103 + v_104);
  double l_39s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_39s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 3)];
  lanes_1_1_2_8_vec l_39 = *(const lanes_1_1_2_8_vec_mem*)l_39s;
  lanes_1_1_2_8_vec v_106 = l_39;
  double l_40s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_40s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 4)];
  lanes_1_1_2_8_vec l_40 = *(const lanes_1_1_2_8_vec_mem*)l_40s;
  lanes_1_1_2_8_vec v_107 = l_40;
  lanes_1_1_2_8_vec v_108 = lanes_1_1_2_8_vec_cos(v_107);
  lanes_1_1_2_8_vec v_109 = (v_106 * v_108);
  double l_41s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_41s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 2)];
  lanes_1_1_2_8_vec l_41 = *(const lanes_1_1_2_8_vec_mem*)l_41s;
  lanes_1_1_2_8_vec v_110 = l_41;
  lanes_1_1_2_8_vec v_111 = lanes_1_1_2_8_vec_sin(v_110);
  lanes_1_1_2_8_vec v_112 = (v_109 * v_111);
  lanes_1_1_2_8_vec v_113 = lanes_1_1_2_8_vec_sin(v_107);
  lanes_1_1_2_8_vec v_114 = (v_106 * v_113);
  double l_42s[SCALY_WIDTH_1_1_2_8];
  for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_42s[k] = s4[((0 + (((i + k) < 27 ? (i + k) : 27) * 7)) + 5)];
  lanes_1_1_2_8_vec l_42 = *(const lanes_1_1_2_8_vec_mem*)l_42s;
  lanes_1_1_2_8_vec v_115 = l_42;
  lanes_1_1_2_8_vec v_116 = (v_107 - v_115);
  lanes_1_1_2_8_vec v_117 = lanes_1_1_2_8_vec_sin(v_116);
  lanes_1_1_2_8_vec v_118 = (v_106 * v_117);
  lanes_1_1_2_8_vec v_119 = lanes_1_1_2_8_vec_cos(v_115);
  lanes_1_1_2_8_vec v_120 = (v_88 * v_119);
  lanes_1_1_2_8_vec v_121 = (v_118 / v_120);
  lanes_1_1_2_8_vec v_122 = (v_100 * v_121);
  lanes_1_1_2_8_vec v_123 = (v_114 - v_122);
  lanes_1_1_2_8_vec v_124 = lanes_1_1_2_8_vec_cos(v_110);
  lanes_1_1_2_8_vec v_125 = (v_123 * v_124);
  lanes_1_1_2_8_vec v_126 = (v_112 + v_125);
  lanes_1_1_2_8_vec v_127 = (v_105 - v_126);
  lanes_1_1_2_8_vec v_128 = (v_97 * v_98);
  lanes_1_1_2_8_vec v_129 = (v_102 * v_96);
  lanes_1_1_2_8_vec v_130 = (v_128 - v_129);
  lanes_1_1_2_8_vec v_131 = (v_109 * v_124);
  lanes_1_1_2_8_vec v_132 = (v_123 * v_111);
  lanes_1_1_2_8_vec v_133 = (v_131 - v_132);
  lanes_1_1_2_8_vec v_134 = (v_130 - v_133);
  lanes_1_1_2_8_vec v_135 = (v_58 * v_127);
  lanes_1_1_2_8_vec v_136 = (v_62 * v_134);
  lanes_1_1_2_8_vec v_137 = (v_135 - v_136);
  lanes_1_1_2_8_vec v_138 = (v_137 / v_65);
  for (long long i_69 = 0; i_69 < 6; i_69 += 1) {
    int64_t v361[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v361[k] = ((i_69 * SCALY_WIDTH_1_1_2_8) + k);
    double l_43s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_43s[k] = k_20[k_19[i_69]];
    lanes_1_1_2_8_vec l_43 = *(const lanes_1_1_2_8_vec_mem*)l_43s;
    lanes_1_1_2_8_vec l_44 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v361[0]]);
    double l_45s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_45s[k] = k_20[k_21[i_69]];
    lanes_1_1_2_8_vec l_45 = *(const lanes_1_1_2_8_vec_mem*)l_45s;
    lanes_1_1_2_8_vec l_46 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v361[0]]);
    lanes_1_1_2_8_vec l_47 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v361[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s23[(v361[0]) + 0]) = (((((l_43 * v_127) + (v_58 * l_44)) - ((l_45 * v_134) + (v_62 * l_46))) - (v_138 * l_47)) / v_65);
  }
  lanes_1_1_2_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_12[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec v_139 = lanes_1_1_2_8_vec_pow(v_72, b_12);
  lanes_1_1_2_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_13[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec v_140 = (b_13 * v_139);
  lanes_1_1_2_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_14[k] = 4.0;
  lanes_1_1_2_8_vec v_141 = lanes_1_1_2_8_vec_pow(v_140, b_14);
  lanes_1_1_2_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_15[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_142 = (v_77 / b_15);
  lanes_1_1_2_8_vec v_143 = (v_142 * v_138);
  lanes_1_1_2_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_16[k] = 4.0;
  lanes_1_1_2_8_vec v_144 = lanes_1_1_2_8_vec_pow(v_143, b_16);
  lanes_1_1_2_8_vec v_145 = (v_141 + v_144);
  lanes_1_1_2_8_vec v_146 = lanes_1_1_2_8_vec_sqrt(v_145);
  lanes_1_1_2_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_17[k] = 0.5;
  lanes_1_1_2_8_vec v_147 = (b_17 / v_146);
  lanes_1_1_2_8_vec v_148 = (v_140 * v_140);
  lanes_1_1_2_8_vec v_149 = (v_148 * v_140);
  lanes_1_1_2_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_18[k] = 4.0;
  lanes_1_1_2_8_vec v_150 = (b_18 * v_149);
  lanes_1_1_2_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_19[k] = -0.16449999999999998;
  lanes_1_1_2_8_vec v_151 = lanes_1_1_2_8_vec_pow(v_72, b_19);
  lanes_1_1_2_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_20[k] = 0.83550000000000002;
  lanes_1_1_2_8_vec v_152 = (b_20 * v_151);
  lanes_1_1_2_8_vec v_153 = (v_143 * v_143);
  lanes_1_1_2_8_vec v_154 = (v_153 * v_143);
  lanes_1_1_2_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_21[k] = 4.0;
  lanes_1_1_2_8_vec v_155 = (b_21 * v_154);
  for (long long i_70 = 0; i_70 < 6; i_70 += 1) {
    int64_t v362[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v362[k] = ((i_70 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec b_22;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_22[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec l_48 = *(const lanes_1_1_2_8_vec_mem*)(&s11[v362[0]]);
    lanes_1_1_2_8_vec l_49 = *(const lanes_1_1_2_8_vec_mem*)(&s14[v362[0]]);
    lanes_1_1_2_8_vec l_50 = *(const lanes_1_1_2_8_vec_mem*)(&s23[v362[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s24[(v362[0]) + 0]) = (v_147 * ((v_150 * (b_22 * (v_152 * l_48))) + (v_155 * ((l_49 * v_138) + (v_142 * l_50)))));
  }
  lanes_1_1_2_8_vec l_51;
  if (n == SCALY_WIDTH_1_1_2_8) l_51 = *(const lanes_1_1_2_8_vec_mem*)(&s6[((0 + (i * 1)) + 0)]);
  else for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_51[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 1)) + 0)];
  lanes_1_1_2_8_vec v_156 = l_51;
  lanes_1_1_2_8_vec v_157 = (v_69 / v_72);
  lanes_1_1_2_8_vec v_158 = lanes_1_1_2_8_vec_sqrt(v_146);
  lanes_1_1_2_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_23[k] = 0.5;
  lanes_1_1_2_8_vec v_159 = (b_23 / v_158);
  lanes_1_1_2_8_vec v_160 = (v_156 * v_157);
  lanes_1_1_2_8_vec v_161 = (v_160 * v_159);
  for (long long i_71 = 0; i_71 < 6; i_71 += 1) {
    lanes_1_1_2_8_vec l_52 = *(const lanes_1_1_2_8_vec_mem*)(&s24[((i_71 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v127 = l_52;
    int64_t v363[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v363[k] = ((i_71 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_53 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v363[0]]);
    lanes_1_1_2_8_vec l_54 = *(const lanes_1_1_2_8_vec_mem*)(&s11[v363[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s25[(v363[0]) + 0]) = (((((v_156 * ((l_53 - (v_157 * l_54)) / v_72)) * v_159) - (v_160 * ((v_159 * (v_159 * v127)) / v_158))) * v_147) - (v_161 * ((v_147 * v127) / v_146)));
  }
  lanes_1_1_2_8_vec v_162 = (v_161 * v_147);
  lanes_1_1_2_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_24[k] = 2.0;
  lanes_1_1_2_8_vec v_163 = (b_24 * v_143);
  for (long long i_72 = 0; i_72 < 6; i_72 += 1) {
    int64_t v575[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v575[k] = ((i_72 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_55 = *(const lanes_1_1_2_8_vec_mem*)(&s14[v575[0]]);
    lanes_1_1_2_8_vec l_56 = *(const lanes_1_1_2_8_vec_mem*)(&s23[v575[0]]);
    lanes_1_1_2_8_vec v128 = ((l_55 * v_138) + (v_142 * l_56));
    int64_t v364[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v364[k] = ((i_72 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_57 = *(const lanes_1_1_2_8_vec_mem*)(&s25[v364[0]]);
    lanes_1_1_2_8_vec b_25;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_25[k] = 4.0;
    *(lanes_1_1_2_8_vec_mem*)(&s26[(v364[0]) + 0]) = ((l_57 * v_155) + (v_162 * (b_25 * (((v_163 * v128) * v_143) + (v_153 * v128)))));
  }
  lanes_1_1_2_8_vec v_164 = (v_162 * v_155);
  lanes_1_1_2_8_vec v_165 = (v_164 * v_138);
  lanes_1_1_2_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_26[k] = 2.2799999999999998;
  lanes_1_1_2_8_vec v_166 = (v_165 / b_26);
  lanes_1_1_2_8_vec v_167 = (v_166 * v_78);
  lanes_1_1_2_8_vec v_168 = (v_164 * v_142);
  lanes_1_1_2_8_vec v_169 = (v_168 * v_138);
  lanes_1_1_2_8_vec v_170 = (v_169 / v_65);
  lanes_1_1_2_8_vec v_171 = (v_156 * v_158);
  lanes_1_1_2_8_vec v_172 = (v_171 / v_72);
  lanes_1_1_2_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_27[k] = 2.0;
  lanes_1_1_2_8_vec v_173 = (b_27 * v_140);
  lanes_1_1_2_8_vec v_174 = (v_162 * v_150);
  lanes_1_1_2_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_28[k] = 1.0099400000000001;
  lanes_1_1_2_8_vec v_175 = (v_174 * b_28);
  lanes_1_1_2_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_29[k] = -1.1644999999999999;
  lanes_1_1_2_8_vec v_176 = lanes_1_1_2_8_vec_pow(v_72, b_29);
  lanes_1_1_2_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_30[k] = -0.16449999999999998;
  lanes_1_1_2_8_vec v_177 = (b_30 * v_176);
  lanes_1_1_2_8_vec v_178 = (v_171 * v_157);
  lanes_1_1_2_8_vec v_179 = (v_178 / v_72);
  lanes_1_1_2_8_vec v_180 = (v_167 * v_75);
  lanes_1_1_2_8_vec v_181 = (v_175 * v_152);
  lanes_1_1_2_8_vec v_182 = (v_180 + v_181);
  lanes_1_1_2_8_vec v_183 = (v_182 - v_179);
  lanes_1_1_2_8_vec v_184 = (v_183 * v_73);
  lanes_1_1_2_8_vec v_185 = (v_58 * v_134);
  lanes_1_1_2_8_vec v_186 = (v_62 * v_127);
  lanes_1_1_2_8_vec v_187 = (v_185 + v_186);
  lanes_1_1_2_8_vec v_188 = (v_187 / v_65);
  lanes_1_1_2_8_vec v_189 = (v_156 * v_188);
  lanes_1_1_2_8_vec v_190 = (v_189 / v_65);
  lanes_1_1_2_8_vec v_191 = (v_167 * v_72);
  lanes_1_1_2_8_vec v_192 = (v_191 - v_170);
  lanes_1_1_2_8_vec v_193 = (v_184 * v_69);
  lanes_1_1_2_8_vec v_194 = (v_172 + v_193);
  lanes_1_1_2_8_vec v_195 = (v_194 + v_193);
  lanes_1_1_2_8_vec v_196 = (v_192 + v_195);
  lanes_1_1_2_8_vec v_197 = (v_196 - v_190);
  for (long long i_73 = 0; i_73 < 6; i_73 += 1) {
    lanes_1_1_2_8_vec l_58 = *(const lanes_1_1_2_8_vec_mem*)(&s26[((i_73 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v129 = l_58;
    lanes_1_1_2_8_vec l_59 = *(const lanes_1_1_2_8_vec_mem*)(&s23[((i_73 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v130 = l_59;
    lanes_1_1_2_8_vec l_60 = *(const lanes_1_1_2_8_vec_mem*)(&s11[((i_73 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v131 = l_60;
    lanes_1_1_2_8_vec l_61 = *(const lanes_1_1_2_8_vec_mem*)(&s10[((i_73 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v132 = l_61;
    lanes_1_1_2_8_vec b_31;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_31[k] = 2.2799999999999998;
    lanes_1_1_2_8_vec v133 = (((((v129 * v_138) + (v_164 * v130)) / b_31) * v_78) - (v_166 * ((v_78 * (v_78 * ((v131 * v_75) + (v_72 * v132)))) / v_77)));
    lanes_1_1_2_8_vec l_62 = *(const lanes_1_1_2_8_vec_mem*)(&s24[((i_73 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v134 = (v_156 * (v_159 * l_62));
    lanes_1_1_2_8_vec b_32;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_32[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec v135 = (b_32 * (v_152 * v131));
    lanes_1_1_2_8_vec l_63 = *(const lanes_1_1_2_8_vec_mem*)(&s25[((i_73 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec b_33;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_33[k] = 4.0;
    lanes_1_1_2_8_vec b_34;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_34[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec b_35;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_35[k] = 0.83550000000000002;
    lanes_1_1_2_8_vec v136 = ((((((((v133 * v_75) + (v_167 * v132)) + (((((l_63 * v_150) + (v_162 * (b_33 * (((v_173 * v135) * v_140) + (v_148 * v135))))) * b_34) * v_152) + (v_175 * (b_35 * (v_177 * v131))))) - ((((v134 * v_157) + (v_171 * ((v132 - (v_157 * v131)) / v_72))) - (v_179 * v131)) / v_72)) * v_73) - (v_183 * ((v_73 * v131) / v_72))) * v_69) + (v_184 * v132));
    int64_t v365[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v365[k] = ((i_73 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_64 = *(const lanes_1_1_2_8_vec_mem*)(&s14[v365[0]]);
    double l_65s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_65s[k] = k_20[k_19[i_73]];
    lanes_1_1_2_8_vec l_65 = *(const lanes_1_1_2_8_vec_mem*)l_65s;
    lanes_1_1_2_8_vec l_66 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v365[0]]);
    double l_67s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_67s[k] = k_20[k_21[i_73]];
    lanes_1_1_2_8_vec l_67 = *(const lanes_1_1_2_8_vec_mem*)l_67s;
    lanes_1_1_2_8_vec l_68 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v365[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s27[(v365[0]) + 0]) = (((((((v133 * v_72) + (v_167 * v131)) - ((((((v129 * v_142) + (v_164 * l_64)) * v_138) + (v_168 * v130)) - (v_170 * v132)) / v_65)) + ((((v134 - (v_172 * v131)) / v_72) + v136) + v136)) - (((v_156 * (((((l_65 * v_134) + (v_58 * l_66)) + ((l_67 * v_127) + (v_62 * l_68))) - (v_188 * v132)) / v_65)) - (v_190 * v132)) / v_65)) * v_66) - (v_197 * ((v_66 * v132) / v_65)));
  }
  lanes_1_1_2_8_vec v_198 = (v_168 / v_65);
  for (long long i_74 = 0; i_74 < 6; i_74 += 1) {
    int64_t v366[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v366[k] = ((i_74 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_69 = *(const lanes_1_1_2_8_vec_mem*)(&s26[v366[0]]);
    lanes_1_1_2_8_vec l_70 = *(const lanes_1_1_2_8_vec_mem*)(&s14[v366[0]]);
    lanes_1_1_2_8_vec l_71 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v366[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s28[(v366[0]) + 0]) = ((((l_69 * v_142) + (v_164 * l_70)) - (v_198 * l_71)) / v_65);
  }
  lanes_1_1_2_8_vec v_199 = (v_156 / v_65);
  for (long long i_75 = 0; i_75 < 6; i_75 += 1) {
    int64_t v367[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v367[k] = ((i_75 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_72 = *(const lanes_1_1_2_8_vec_mem*)(&s10[v367[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s29[(v367[0]) + 0]) = ((v_199 * l_72) / v_65);
  }
  lanes_1_1_2_8_vec v_200 = (v_197 * v_66);
  for (long long i_76 = 0; i_76 < 6; i_76 += 1) {
    lanes_1_1_2_8_vec l_73 = *(const lanes_1_1_2_8_vec_mem*)(&s27[((i_76 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_74s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_74s[k] = k_20[k_21[i_76]];
    lanes_1_1_2_8_vec l_74 = *(const lanes_1_1_2_8_vec_mem*)l_74s;
    lanes_1_1_2_8_vec v137 = ((l_73 * v_62) + (v_200 * l_74));
    int64_t v368[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v368[k] = ((i_76 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_75 = *(const lanes_1_1_2_8_vec_mem*)(&s28[v368[0]]);
    lanes_1_1_2_8_vec l_76 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v368[0]]);
    lanes_1_1_2_8_vec l_77 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v368[0]]);
    lanes_1_1_2_8_vec l_78 = *(const lanes_1_1_2_8_vec_mem*)(&s29[v368[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s30[(v368[0]) + 0]) = (((v137 - ((l_75 * v_134) + (v_198 * l_76))) + v137) + ((v_199 * l_77) - (l_78 * v_127)));
  }
  for (long long i_77 = 0; i_77 < 6; i_77 += 1) {
    lanes_1_1_2_8_vec l_79 = *(const lanes_1_1_2_8_vec_mem*)(&s30[((i_77 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_77 * 14) + 92) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_79;
  }
  for (long long i_78 = 0; i_78 < 6; i_78 += 1) {
    int64_t v369[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v369[k] = ((i_78 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_80 = *(const lanes_1_1_2_8_vec_mem*)(&s28[v369[0]]);
    double l_81s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_81s[k] = k_20[k_19[i_78]];
    lanes_1_1_2_8_vec l_81 = *(const lanes_1_1_2_8_vec_mem*)l_81s;
    double l_82s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_82s[k] = k_20[k_21[i_78]];
    lanes_1_1_2_8_vec l_82 = *(const lanes_1_1_2_8_vec_mem*)l_82s;
    lanes_1_1_2_8_vec l_83 = *(const lanes_1_1_2_8_vec_mem*)(&s29[v369[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s31[(v369[0]) + 0]) = (((l_80 * v_58) + (v_198 * l_81)) + ((v_199 * l_82) - (l_83 * v_62)));
  }
  for (long long i_79 = 0; i_79 < 6; i_79 += 1) {
    int64_t v370[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v370[k] = ((i_79 * SCALY_WIDTH_1_1_2_8) + k);
    double l_84s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_84s[k] = k_20[k_19[i_79]];
    lanes_1_1_2_8_vec l_84 = *(const lanes_1_1_2_8_vec_mem*)l_84s;
    lanes_1_1_2_8_vec l_85 = *(const lanes_1_1_2_8_vec_mem*)(&s29[v370[0]]);
    lanes_1_1_2_8_vec l_86 = *(const lanes_1_1_2_8_vec_mem*)(&s28[v370[0]]);
    double l_87s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_87s[k] = k_20[k_21[i_79]];
    lanes_1_1_2_8_vec l_87 = *(const lanes_1_1_2_8_vec_mem*)l_87s;
    *(lanes_1_1_2_8_vec_mem*)(&s32[(v370[0]) + 0]) = (((v_199 * l_84) - (l_85 * v_58)) - ((l_86 * v_62) + (v_198 * l_87)));
  }
  lanes_1_1_2_8_vec v_201 = (v_198 * v_58);
  lanes_1_1_2_8_vec v_202 = (v_199 * v_62);
  lanes_1_1_2_8_vec v_203 = (v_201 + v_202);
  lanes_1_1_2_8_vec v_204 = (v_199 * v_58);
  lanes_1_1_2_8_vec v_205 = (v_198 * v_62);
  lanes_1_1_2_8_vec v_206 = (v_204 - v_205);
  for (long long i_80 = 0; i_80 < 6; i_80 += 1) {
    double l_88s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_88s[k] = k_20[k_27[i_80]];
    lanes_1_1_2_8_vec l_88 = *(const lanes_1_1_2_8_vec_mem*)l_88s;
    lanes_1_1_2_8_vec v138 = l_88;
    int64_t v371[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v371[k] = ((i_80 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_89 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v371[0]]);
    lanes_1_1_2_8_vec l_90 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v371[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s33[(v371[0]) + 0]) = (((l_89 * v_98) - (v_203 * (v_96 * v138))) - ((l_90 * v_96) + (v_206 * (v_98 * v138))));
  }
  lanes_1_1_2_8_vec v_207 = (v_203 * v_98);
  lanes_1_1_2_8_vec v_208 = (v_206 * v_96);
  lanes_1_1_2_8_vec v_209 = (v_207 - v_208);
  lanes_1_1_2_8_vec v_210 = (v_209 * v_100);
  lanes_1_1_2_8_vec v_211 = (v_210 / v_90);
  for (long long i_81 = 0; i_81 < 6; i_81 += 1) {
    int64_t v372[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v372[k] = ((i_81 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_91 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v372[0]]);
    double l_92s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_92s[k] = k_20[k_26[i_81]];
    lanes_1_1_2_8_vec l_92 = *(const lanes_1_1_2_8_vec_mem*)l_92s;
    *(lanes_1_1_2_8_vec_mem*)(&s34[(v372[0]) + 0]) = (((l_91 * v_94) + (v_211 * (v_92 * (v_93 * l_92)))) / v_90);
  }
  lanes_1_1_2_8_vec v_212 = (v_211 * v_81);
  for (long long i_82 = 0; i_82 < 6; i_82 += 1) {
    int64_t v373[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v373[k] = ((i_82 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_93 = *(const lanes_1_1_2_8_vec_mem*)(&s34[v373[0]]);
    double l_94s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_94s[k] = k_20[k_22[i_82]];
    lanes_1_1_2_8_vec l_94 = *(const lanes_1_1_2_8_vec_mem*)l_94s;
    double l_95s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_95s[k] = k_25[k_24[i_82]];
    lanes_1_1_2_8_vec l_95 = *(const lanes_1_1_2_8_vec_mem*)l_95s;
    *(lanes_1_1_2_8_vec_mem*)(&s35[(v373[0]) + 0]) = ((((l_93 * v_81) + (v_211 * l_94)) * v_85) - (v_212 * (v_86 * l_95)));
  }
  lanes_1_1_2_8_vec v_213 = (v_210 * v_91);
  lanes_1_1_2_8_vec v_214 = (v_213 / v_90);
  lanes_1_1_2_8_vec v_215 = (v_214 * v_88);
  for (long long i_83 = 0; i_83 < 6; i_83 += 1) {
    double l_96s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_96s[k] = k_20[k_26[i_83]];
    lanes_1_1_2_8_vec l_96 = *(const lanes_1_1_2_8_vec_mem*)l_96s;
    lanes_1_1_2_8_vec v139 = l_96;
    int64_t v374[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v374[k] = ((i_83 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_97 = *(const lanes_1_1_2_8_vec_mem*)(&s35[v374[0]]);
    lanes_1_1_2_8_vec l_98 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v374[0]]);
    lanes_1_1_2_8_vec l_99 = *(const lanes_1_1_2_8_vec_mem*)(&s19[v374[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_83 * 14) + 96) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_97 - ((((((((l_98 * v_94) * v_91) + (v_210 * l_99)) + (v_214 * (v_92 * (v_93 * v139)))) / v_90) * v_92) * v_93) + (v_215 * (v_89 * v139))));
  }
  lanes_1_1_2_8_vec v_216 = (v_203 * v_97);
  lanes_1_1_2_8_vec v_217 = (v_206 * v_102);
  lanes_1_1_2_8_vec v_218 = (v_216 - v_217);
  lanes_1_1_2_8_vec v_219 = (v_203 * v_102);
  lanes_1_1_2_8_vec v_220 = (v_206 * v_97);
  lanes_1_1_2_8_vec v_221 = (v_219 + v_220);
  for (long long i_84 = 0; i_84 < 6; i_84 += 1) {
    lanes_1_1_2_8_vec l_100 = *(const lanes_1_1_2_8_vec_mem*)(&s31[((i_84 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v140 = l_100;
    lanes_1_1_2_8_vec l_101 = *(const lanes_1_1_2_8_vec_mem*)(&s15[((i_84 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v141 = l_101;
    lanes_1_1_2_8_vec l_102 = *(const lanes_1_1_2_8_vec_mem*)(&s32[((i_84 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v142 = l_102;
    lanes_1_1_2_8_vec l_103 = *(const lanes_1_1_2_8_vec_mem*)(&s20[((i_84 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v143 = l_103;
    double l_104s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_104s[k] = k_20[k_27[i_84]];
    lanes_1_1_2_8_vec l_104 = *(const lanes_1_1_2_8_vec_mem*)l_104s;
    lanes_1_1_2_8_vec v144 = l_104;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_84 * 14) + 93) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v140 * v_97) + (v_203 * v141)) - ((v142 * v_102) + (v_206 * v143))) * v_98) - (v_218 * (v_96 * v144))) - (((((v140 * v_102) + (v_203 * v143)) + ((v142 * v_97) + (v_206 * v141))) * v_96) + (v_221 * (v_98 * v144))));
  }
  for (long long i_85 = 0; i_85 < 6; i_85 += 1) {
    double l_105s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_105s[k] = k_20[k_27[i_85]];
    lanes_1_1_2_8_vec l_105 = *(const lanes_1_1_2_8_vec_mem*)l_105s;
    lanes_1_1_2_8_vec v145 = l_105;
    int64_t v375[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v375[k] = ((i_85 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_106 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v375[0]]);
    lanes_1_1_2_8_vec l_107 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v375[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s36[(v375[0]) + 0]) = (((l_106 * v_96) + (v_203 * (v_98 * v145))) + ((l_107 * v_98) - (v_206 * (v_96 * v145))));
  }
  lanes_1_1_2_8_vec v_222 = (v_209 * v_81);
  lanes_1_1_2_8_vec v_223 = (v_203 * v_96);
  lanes_1_1_2_8_vec v_224 = (v_206 * v_98);
  lanes_1_1_2_8_vec v_225 = (v_223 + v_224);
  lanes_1_1_2_8_vec v_226 = (v_225 * v_81);
  for (long long i_86 = 0; i_86 < 6; i_86 += 1) {
    double l_108s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_108s[k] = k_20[k_22[i_86]];
    lanes_1_1_2_8_vec l_108 = *(const lanes_1_1_2_8_vec_mem*)l_108s;
    lanes_1_1_2_8_vec v146 = l_108;
    double l_109s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_109s[k] = k_20[k_23[i_86]];
    lanes_1_1_2_8_vec l_109 = *(const lanes_1_1_2_8_vec_mem*)l_109s;
    lanes_1_1_2_8_vec v147 = l_109;
    int64_t v376[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v376[k] = ((i_86 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_110 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v376[0]]);
    lanes_1_1_2_8_vec l_111 = *(const lanes_1_1_2_8_vec_mem*)(&s35[v376[0]]);
    lanes_1_1_2_8_vec l_112 = *(const lanes_1_1_2_8_vec_mem*)(&s36[v376[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_86 * 14) + 95) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((l_110 * v_81) + (v_209 * v146)) * v_80) - (v_222 * (v_82 * v147))) - l_111) - ((((l_112 * v_81) + (v_225 * v146)) * v_82) + (v_226 * (v_80 * v147))));
  }
  for (long long i_87 = 0; i_87 < 6; i_87 += 1) {
    double l_113s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_113s[k] = k_20[k_23[i_87]];
    lanes_1_1_2_8_vec l_113 = *(const lanes_1_1_2_8_vec_mem*)l_113s;
    lanes_1_1_2_8_vec v148 = l_113;
    int64_t v377[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v377[k] = ((i_87 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_114 = *(const lanes_1_1_2_8_vec_mem*)(&s33[v377[0]]);
    lanes_1_1_2_8_vec l_115 = *(const lanes_1_1_2_8_vec_mem*)(&s34[v377[0]]);
    lanes_1_1_2_8_vec l_116 = *(const lanes_1_1_2_8_vec_mem*)(&s17[v377[0]]);
    lanes_1_1_2_8_vec l_117 = *(const lanes_1_1_2_8_vec_mem*)(&s36[v377[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_87 * 14) + 94) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((l_114 * v_82) + (v_209 * (v_80 * v148))) - ((l_115 * v_86) + (v_211 * l_116))) + ((l_117 * v_80) - (v_225 * (v_82 * v148))));
  }
  for (long long i_88 = 0; i_88 < 6; i_88 += 1) {
    lanes_1_1_2_8_vec l_118 = *(const lanes_1_1_2_8_vec_mem*)(&s27[((i_88 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_119s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_119s[k] = k_20[k_19[i_88]];
    lanes_1_1_2_8_vec l_119 = *(const lanes_1_1_2_8_vec_mem*)l_119s;
    lanes_1_1_2_8_vec v149 = ((l_118 * v_58) + (v_200 * l_119));
    int64_t v378[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v378[k] = ((i_88 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_120 = *(const lanes_1_1_2_8_vec_mem*)(&s28[v378[0]]);
    lanes_1_1_2_8_vec l_121 = *(const lanes_1_1_2_8_vec_mem*)(&s21[v378[0]]);
    lanes_1_1_2_8_vec l_122 = *(const lanes_1_1_2_8_vec_mem*)(&s22[v378[0]]);
    lanes_1_1_2_8_vec l_123 = *(const lanes_1_1_2_8_vec_mem*)(&s29[v378[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s37[(v378[0]) + 0]) = (((((l_120 * v_127) + (v_198 * l_121)) + v149) + v149) + ((v_199 * l_122) - (l_123 * v_134)));
  }
  for (long long i_89 = 0; i_89 < 6; i_89 += 1) {
    lanes_1_1_2_8_vec l_124 = *(const lanes_1_1_2_8_vec_mem*)(&s37[((i_89 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_89 * 14) + 91) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_124;
  }
  for (long long i_90 = 0; i_90 < 6; i_90 += 1) {
    lanes_1_1_2_8_vec b_36;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_36[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_90 * 14) + 90) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b_36;
  }
  for (long long i_91 = 0; i_91 < 6; i_91 += 1) {
    lanes_1_1_2_8_vec l_125 = *(const lanes_1_1_2_8_vec_mem*)(&s30[((i_91 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_91 * 14) + 85) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_125);
  }
  for (long long i_92 = 0; i_92 < 6; i_92 += 1) {
    int64_t v379[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v379[k] = ((i_92 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_126 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v379[0]]);
    lanes_1_1_2_8_vec l_127 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v379[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s38[(v379[0]) + 0]) = ((((l_126 * v_111) - (l_127 * v_124)) * v_94) / v_120);
  }
  lanes_1_1_2_8_vec v_227 = lanes_1_1_2_8_vec_cos(v_116);
  for (long long i_93 = 0; i_93 < 6; i_93 += 1) {
    int64_t v380[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v380[k] = ((i_93 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_128 = *(const lanes_1_1_2_8_vec_mem*)(&s38[v380[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s39[(v380[0]) + 0]) = ((l_128 * v_106) * v_227);
  }
  lanes_1_1_2_8_vec v_228 = lanes_1_1_2_8_vec_sin(v_115);
  for (long long i_94 = 0; i_94 < 6; i_94 += 1) {
    int64_t v381[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v381[k] = ((i_94 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_129 = *(const lanes_1_1_2_8_vec_mem*)(&s39[v381[0]]);
    lanes_1_1_2_8_vec l_130 = *(const lanes_1_1_2_8_vec_mem*)(&s32[v381[0]]);
    lanes_1_1_2_8_vec l_131 = *(const lanes_1_1_2_8_vec_mem*)(&s31[v381[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_94 * 14) + 89) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_129 - (((((((l_130 * v_111) - (l_131 * v_124)) * v_94) * v_121) / v_120) * v_92) * v_228));
  }
  for (long long i_95 = 0; i_95 < 6; i_95 += 1) {
    lanes_1_1_2_8_vec l_132 = *(const lanes_1_1_2_8_vec_mem*)(&s32[((i_95 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v150 = l_132;
    lanes_1_1_2_8_vec l_133 = *(const lanes_1_1_2_8_vec_mem*)(&s31[((i_95 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v151 = l_133;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_95 * 14) + 86) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((v150 * v_123) - (v151 * v_109)) * v_124) - (((-(v151 * v_123)) - (v150 * v_109)) * v_111));
  }
  for (long long i_96 = 0; i_96 < 6; i_96 += 1) {
    lanes_1_1_2_8_vec l_134 = *(const lanes_1_1_2_8_vec_mem*)(&s32[((i_96 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v152 = l_134;
    lanes_1_1_2_8_vec l_135 = *(const lanes_1_1_2_8_vec_mem*)(&s31[((i_96 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v153 = l_135;
    lanes_1_1_2_8_vec l_136 = *(const lanes_1_1_2_8_vec_mem*)(&s39[((i_96 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_96 * 14) + 88) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v152 * v_111) - (v153 * v_124)) * v_106) * v_108) - l_136) - ((((-(v153 * v_111)) - (v152 * v_124)) * v_106) * v_113));
  }
  for (long long i_97 = 0; i_97 < 6; i_97 += 1) {
    lanes_1_1_2_8_vec l_137 = *(const lanes_1_1_2_8_vec_mem*)(&s32[((i_97 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v154 = l_137;
    lanes_1_1_2_8_vec l_138 = *(const lanes_1_1_2_8_vec_mem*)(&s31[((i_97 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v155 = l_138;
    lanes_1_1_2_8_vec l_139 = *(const lanes_1_1_2_8_vec_mem*)(&s38[((i_97 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_97 * 14) + 87) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (((((v154 * v_111) - (v155 * v_124)) * v_113) - (l_139 * v_117)) + (((-(v155 * v_111)) - (v154 * v_124)) * v_108));
  }
  for (long long i_98 = 0; i_98 < 6; i_98 += 1) {
    lanes_1_1_2_8_vec l_140 = *(const lanes_1_1_2_8_vec_mem*)(&s37[((i_98 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_98 * 14) + 84) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_140);
  }
  for (long long i_99 = 0; i_99 < 6; i_99 += 1) {
    lanes_1_1_2_8_vec b_37;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_37[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_99 * 14) + 13) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b_37;
  }
  for (long long i_100 = 0; i_100 < 6; i_100 += 1) {
    double l_141s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_141s[k] = k_28[k_19[i_100]];
    lanes_1_1_2_8_vec l_141 = *(const lanes_1_1_2_8_vec_mem*)l_141s;
    double l_142s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_142s[k] = k_28[k_21[i_100]];
    lanes_1_1_2_8_vec l_142 = *(const lanes_1_1_2_8_vec_mem*)l_142s;
    *(lanes_1_1_2_8_vec_mem*)(&s40[(((i_100 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_66 * ((v_67 * l_141) + (v_68 * l_142)));
  }
  for (long long i_101 = 0; i_101 < 6; i_101 += 1) {
    int64_t v382[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v382[k] = ((i_101 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_143 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v382[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s41[(v382[0]) + 0]) = (v_73 * (v_74 * l_143));
  }
  for (long long i_102 = 0; i_102 < 6; i_102 += 1) {
    int64_t v383[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v383[k] = ((i_102 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_144 = *(const lanes_1_1_2_8_vec_mem*)(&s41[v383[0]]);
    lanes_1_1_2_8_vec l_145 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v383[0]]);
    lanes_1_1_2_8_vec b_38;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_38[k] = 2.2799999999999998;
    *(lanes_1_1_2_8_vec_mem*)(&s42[(v383[0]) + 0]) = ((v_78 * ((l_144 * v_75) + (v_72 * l_145))) / b_38);
  }
  for (long long i_103 = 0; i_103 < 6; i_103 += 1) {
    double l_146s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_146s[k] = k_20[k_22[i_103]];
    lanes_1_1_2_8_vec l_146 = *(const lanes_1_1_2_8_vec_mem*)l_146s;
    double l_147s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_147s[k] = k_20[k_23[i_103]];
    lanes_1_1_2_8_vec l_147 = *(const lanes_1_1_2_8_vec_mem*)l_147s;
    *(lanes_1_1_2_8_vec_mem*)(&s43[(((i_103 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((l_146 * v_108) - (v_106 * (v_113 * l_147)));
  }
  for (long long i_104 = 0; i_104 < 6; i_104 += 1) {
    double l_148s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_148s[k] = k_25[k_24[i_104]];
    lanes_1_1_2_8_vec l_148 = *(const lanes_1_1_2_8_vec_mem*)l_148s;
    *(lanes_1_1_2_8_vec_mem*)(&s44[(((i_104 * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (v_227 * l_148);
  }
  for (long long i_105 = 0; i_105 < 6; i_105 += 1) {
    int64_t v384[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v384[k] = ((i_105 * SCALY_WIDTH_1_1_2_8) + k);
    double l_149s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_149s[k] = k_20[k_22[i_105]];
    lanes_1_1_2_8_vec l_149 = *(const lanes_1_1_2_8_vec_mem*)l_149s;
    lanes_1_1_2_8_vec l_150 = *(const lanes_1_1_2_8_vec_mem*)(&s44[v384[0]]);
    double l_151s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_151s[k] = k_20[k_26[i_105]];
    lanes_1_1_2_8_vec l_151 = *(const lanes_1_1_2_8_vec_mem*)l_151s;
    *(lanes_1_1_2_8_vec_mem*)(&s45[(v384[0]) + 0]) = ((((l_149 * v_117) + (v_106 * l_150)) + (v_121 * (v_92 * (v_228 * l_151)))) / v_120);
  }
  for (long long i_106 = 0; i_106 < 6; i_106 += 1) {
    int64_t v385[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v385[k] = ((i_106 * SCALY_WIDTH_1_1_2_8) + k);
    double l_152s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_152s[k] = k_20[k_22[i_106]];
    lanes_1_1_2_8_vec l_152 = *(const lanes_1_1_2_8_vec_mem*)l_152s;
    double l_153s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_153s[k] = k_20[k_23[i_106]];
    lanes_1_1_2_8_vec l_153 = *(const lanes_1_1_2_8_vec_mem*)l_153s;
    lanes_1_1_2_8_vec l_154 = *(const lanes_1_1_2_8_vec_mem*)(&s45[v385[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s46[(v385[0]) + 0]) = (((l_152 * v_113) + (v_106 * (v_108 * l_153))) - (v_94 * l_154));
  }
  for (long long i_107 = 0; i_107 < 6; i_107 += 1) {
    double l_155s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_155s[k] = k_20[k_27[i_107]];
    lanes_1_1_2_8_vec l_155 = *(const lanes_1_1_2_8_vec_mem*)l_155s;
    lanes_1_1_2_8_vec v156 = l_155;
    int64_t v386[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v386[k] = ((i_107 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_156 = *(const lanes_1_1_2_8_vec_mem*)(&s43[v386[0]]);
    lanes_1_1_2_8_vec l_157 = *(const lanes_1_1_2_8_vec_mem*)(&s46[v386[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s47[(v386[0]) + 0]) = (((l_156 * v_111) + (v_109 * (v_124 * v156))) + ((l_157 * v_124) - (v_123 * (v_111 * v156))));
  }
  for (long long i_108 = 0; i_108 < 6; i_108 += 1) {
    double l_158s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_158s[k] = k_20[k_27[i_108]];
    lanes_1_1_2_8_vec l_158 = *(const lanes_1_1_2_8_vec_mem*)l_158s;
    lanes_1_1_2_8_vec v157 = l_158;
    int64_t v387[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v387[k] = ((i_108 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_159 = *(const lanes_1_1_2_8_vec_mem*)(&s43[v387[0]]);
    lanes_1_1_2_8_vec l_160 = *(const lanes_1_1_2_8_vec_mem*)(&s46[v387[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s48[(v387[0]) + 0]) = (((l_159 * v_124) - (v_109 * (v_111 * v157))) - ((l_160 * v_111) + (v_123 * (v_124 * v157))));
  }
  for (long long i_109 = 0; i_109 < 6; i_109 += 1) {
    int64_t v388[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v388[k] = ((i_109 * SCALY_WIDTH_1_1_2_8) + k);
    double l_161s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_161s[k] = k_28[k_19[i_109]];
    lanes_1_1_2_8_vec l_161 = *(const lanes_1_1_2_8_vec_mem*)l_161s;
    lanes_1_1_2_8_vec l_162 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v388[0]]);
    double l_163s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_163s[k] = k_28[k_21[i_109]];
    lanes_1_1_2_8_vec l_163 = *(const lanes_1_1_2_8_vec_mem*)l_163s;
    lanes_1_1_2_8_vec l_164 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v388[0]]);
    lanes_1_1_2_8_vec l_165 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v388[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s49[(v388[0]) + 0]) = (((((l_161 * v_127) - (v_58 * l_162)) - ((l_163 * v_134) - (v_62 * l_164))) - (v_138 * l_165)) / v_65);
  }
  for (long long i_110 = 0; i_110 < 6; i_110 += 1) {
    int64_t v389[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v389[k] = ((i_110 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec b_39;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_39[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec l_166 = *(const lanes_1_1_2_8_vec_mem*)(&s41[v389[0]]);
    lanes_1_1_2_8_vec l_167 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v389[0]]);
    lanes_1_1_2_8_vec l_168 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v389[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s50[(v389[0]) + 0]) = (v_147 * ((v_150 * (b_39 * (v_152 * l_166))) + (v_155 * ((l_167 * v_138) + (v_142 * l_168)))));
  }
  for (long long i_111 = 0; i_111 < 6; i_111 += 1) {
    lanes_1_1_2_8_vec l_169 = *(const lanes_1_1_2_8_vec_mem*)(&s50[((i_111 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v158 = l_169;
    int64_t v390[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v390[k] = ((i_111 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_170 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v390[0]]);
    lanes_1_1_2_8_vec l_171 = *(const lanes_1_1_2_8_vec_mem*)(&s41[v390[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s51[(v390[0]) + 0]) = (((((v_156 * ((l_170 - (v_157 * l_171)) / v_72)) * v_159) - (v_160 * ((v_159 * (v_159 * v158)) / v_158))) * v_147) - (v_161 * ((v_147 * v158) / v_146)));
  }
  for (long long i_112 = 0; i_112 < 6; i_112 += 1) {
    int64_t v576[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v576[k] = ((i_112 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_172 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v576[0]]);
    lanes_1_1_2_8_vec l_173 = *(const lanes_1_1_2_8_vec_mem*)(&s49[v576[0]]);
    lanes_1_1_2_8_vec v159 = ((l_172 * v_138) + (v_142 * l_173));
    int64_t v391[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v391[k] = ((i_112 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_174 = *(const lanes_1_1_2_8_vec_mem*)(&s51[v391[0]]);
    lanes_1_1_2_8_vec b_40;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_40[k] = 4.0;
    *(lanes_1_1_2_8_vec_mem*)(&s52[(v391[0]) + 0]) = ((l_174 * v_155) + (v_162 * (b_40 * (((v_163 * v159) * v_143) + (v_153 * v159)))));
  }
  for (long long i_113 = 0; i_113 < 6; i_113 += 1) {
    lanes_1_1_2_8_vec l_175 = *(const lanes_1_1_2_8_vec_mem*)(&s52[((i_113 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v160 = l_175;
    lanes_1_1_2_8_vec l_176 = *(const lanes_1_1_2_8_vec_mem*)(&s49[((i_113 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v161 = l_176;
    lanes_1_1_2_8_vec l_177 = *(const lanes_1_1_2_8_vec_mem*)(&s41[((i_113 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v162 = l_177;
    lanes_1_1_2_8_vec l_178 = *(const lanes_1_1_2_8_vec_mem*)(&s40[((i_113 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v163 = l_178;
    lanes_1_1_2_8_vec b_41;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_41[k] = 2.2799999999999998;
    lanes_1_1_2_8_vec v164 = (((((v160 * v_138) + (v_164 * v161)) / b_41) * v_78) - (v_166 * ((v_78 * (v_78 * ((v162 * v_75) + (v_72 * v163)))) / v_77)));
    lanes_1_1_2_8_vec l_179 = *(const lanes_1_1_2_8_vec_mem*)(&s50[((i_113 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v165 = (v_156 * (v_159 * l_179));
    lanes_1_1_2_8_vec b_42;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_42[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec v166 = (b_42 * (v_152 * v162));
    lanes_1_1_2_8_vec l_180 = *(const lanes_1_1_2_8_vec_mem*)(&s51[((i_113 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec b_43;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_43[k] = 4.0;
    lanes_1_1_2_8_vec b_44;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_44[k] = 1.0099400000000001;
    lanes_1_1_2_8_vec b_45;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_45[k] = 0.83550000000000002;
    lanes_1_1_2_8_vec v167 = ((((((((v164 * v_75) + (v_167 * v163)) + (((((l_180 * v_150) + (v_162 * (b_43 * (((v_173 * v166) * v_140) + (v_148 * v166))))) * b_44) * v_152) + (v_175 * (b_45 * (v_177 * v162))))) - ((((v165 * v_157) + (v_171 * ((v163 - (v_157 * v162)) / v_72))) - (v_179 * v162)) / v_72)) * v_73) - (v_183 * ((v_73 * v162) / v_72))) * v_69) + (v_184 * v163));
    int64_t v392[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v392[k] = ((i_113 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_181 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v392[0]]);
    double l_182s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_182s[k] = k_28[k_19[i_113]];
    lanes_1_1_2_8_vec l_182 = *(const lanes_1_1_2_8_vec_mem*)l_182s;
    lanes_1_1_2_8_vec l_183 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v392[0]]);
    double l_184s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_184s[k] = k_28[k_21[i_113]];
    lanes_1_1_2_8_vec l_184 = *(const lanes_1_1_2_8_vec_mem*)l_184s;
    lanes_1_1_2_8_vec l_185 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v392[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s53[(v392[0]) + 0]) = (((((((v164 * v_72) + (v_167 * v162)) - ((((((v160 * v_142) + (v_164 * l_181)) * v_138) + (v_168 * v161)) - (v_170 * v163)) / v_65)) + ((((v165 - (v_172 * v162)) / v_72) + v167) + v167)) - (((v_156 * (((((l_182 * v_134) - (v_58 * l_183)) + ((l_184 * v_127) - (v_62 * l_185))) - (v_188 * v163)) / v_65)) - (v_190 * v163)) / v_65)) * v_66) - (v_197 * ((v_66 * v163) / v_65)));
  }
  for (long long i_114 = 0; i_114 < 6; i_114 += 1) {
    int64_t v393[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v393[k] = ((i_114 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_186 = *(const lanes_1_1_2_8_vec_mem*)(&s52[v393[0]]);
    lanes_1_1_2_8_vec l_187 = *(const lanes_1_1_2_8_vec_mem*)(&s42[v393[0]]);
    lanes_1_1_2_8_vec l_188 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v393[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s54[(v393[0]) + 0]) = ((((l_186 * v_142) + (v_164 * l_187)) - (v_198 * l_188)) / v_65);
  }
  for (long long i_115 = 0; i_115 < 6; i_115 += 1) {
    int64_t v394[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v394[k] = ((i_115 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_189 = *(const lanes_1_1_2_8_vec_mem*)(&s40[v394[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s55[(v394[0]) + 0]) = ((v_199 * l_189) / v_65);
  }
  for (long long i_116 = 0; i_116 < 6; i_116 += 1) {
    lanes_1_1_2_8_vec l_190 = *(const lanes_1_1_2_8_vec_mem*)(&s53[((i_116 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_191s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_191s[k] = k_28[k_21[i_116]];
    lanes_1_1_2_8_vec l_191 = *(const lanes_1_1_2_8_vec_mem*)l_191s;
    lanes_1_1_2_8_vec v168 = ((l_190 * v_62) + (v_200 * l_191));
    int64_t v395[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v395[k] = ((i_116 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_192 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v395[0]]);
    lanes_1_1_2_8_vec l_193 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v395[0]]);
    lanes_1_1_2_8_vec l_194 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v395[0]]);
    lanes_1_1_2_8_vec l_195 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v395[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s56[(v395[0]) + 0]) = (((v168 - ((l_192 * v_134) - (v_198 * l_193))) + v168) + ((-(l_194 * v_127)) - (v_199 * l_195)));
  }
  for (long long i_117 = 0; i_117 < 6; i_117 += 1) {
    lanes_1_1_2_8_vec l_196 = *(const lanes_1_1_2_8_vec_mem*)(&s56[((i_117 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_117 * 14) + 8) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_196;
  }
  for (long long i_118 = 0; i_118 < 6; i_118 += 1) {
    int64_t v396[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v396[k] = ((i_118 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_197 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v396[0]]);
    double l_198s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_198s[k] = k_28[k_19[i_118]];
    lanes_1_1_2_8_vec l_198 = *(const lanes_1_1_2_8_vec_mem*)l_198s;
    double l_199s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_199s[k] = k_28[k_21[i_118]];
    lanes_1_1_2_8_vec l_199 = *(const lanes_1_1_2_8_vec_mem*)l_199s;
    lanes_1_1_2_8_vec l_200 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v396[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s57[(v396[0]) + 0]) = (((l_197 * v_58) + (v_198 * l_198)) + ((v_199 * l_199) - (l_200 * v_62)));
  }
  for (long long i_119 = 0; i_119 < 6; i_119 += 1) {
    int64_t v397[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v397[k] = ((i_119 * SCALY_WIDTH_1_1_2_8) + k);
    double l_201s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_201s[k] = k_28[k_19[i_119]];
    lanes_1_1_2_8_vec l_201 = *(const lanes_1_1_2_8_vec_mem*)l_201s;
    lanes_1_1_2_8_vec l_202 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v397[0]]);
    lanes_1_1_2_8_vec l_203 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v397[0]]);
    double l_204s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_204s[k] = k_28[k_21[i_119]];
    lanes_1_1_2_8_vec l_204 = *(const lanes_1_1_2_8_vec_mem*)l_204s;
    *(lanes_1_1_2_8_vec_mem*)(&s58[(v397[0]) + 0]) = (((v_199 * l_201) - (l_202 * v_58)) - ((l_203 * v_62) + (v_198 * l_204)));
  }
  for (long long i_120 = 0; i_120 < 6; i_120 += 1) {
    int64_t v398[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v398[k] = ((i_120 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_205 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v398[0]]);
    lanes_1_1_2_8_vec l_206 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v398[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s59[(v398[0]) + 0]) = ((((l_205 * v_98) - (l_206 * v_96)) * v_94) / v_90);
  }
  for (long long i_121 = 0; i_121 < 6; i_121 += 1) {
    int64_t v399[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v399[k] = ((i_121 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_207 = *(const lanes_1_1_2_8_vec_mem*)(&s59[v399[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s60[(v399[0]) + 0]) = ((l_207 * v_81) * v_85);
  }
  for (long long i_122 = 0; i_122 < 6; i_122 += 1) {
    int64_t v400[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v400[k] = ((i_122 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_208 = *(const lanes_1_1_2_8_vec_mem*)(&s60[v400[0]]);
    lanes_1_1_2_8_vec l_209 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v400[0]]);
    lanes_1_1_2_8_vec l_210 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v400[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_122 * 14) + 12) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_208 - (((((((l_209 * v_98) - (l_210 * v_96)) * v_94) * v_91) / v_90) * v_92) * v_93));
  }
  for (long long i_123 = 0; i_123 < 6; i_123 += 1) {
    lanes_1_1_2_8_vec l_211 = *(const lanes_1_1_2_8_vec_mem*)(&s57[((i_123 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v169 = l_211;
    lanes_1_1_2_8_vec l_212 = *(const lanes_1_1_2_8_vec_mem*)(&s58[((i_123 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v170 = l_212;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_123 * 14) + 9) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((v169 * v_97) - (v170 * v_102)) * v_98) - (((v169 * v_102) + (v170 * v_97)) * v_96));
  }
  for (long long i_124 = 0; i_124 < 6; i_124 += 1) {
    lanes_1_1_2_8_vec l_213 = *(const lanes_1_1_2_8_vec_mem*)(&s57[((i_124 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v171 = l_213;
    lanes_1_1_2_8_vec l_214 = *(const lanes_1_1_2_8_vec_mem*)(&s58[((i_124 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v172 = l_214;
    lanes_1_1_2_8_vec l_215 = *(const lanes_1_1_2_8_vec_mem*)(&s60[((i_124 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_124 * 14) + 11) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v171 * v_98) - (v172 * v_96)) * v_81) * v_80) - l_215) - ((((v171 * v_96) + (v172 * v_98)) * v_81) * v_82));
  }
  for (long long i_125 = 0; i_125 < 6; i_125 += 1) {
    lanes_1_1_2_8_vec l_216 = *(const lanes_1_1_2_8_vec_mem*)(&s57[((i_125 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v173 = l_216;
    lanes_1_1_2_8_vec l_217 = *(const lanes_1_1_2_8_vec_mem*)(&s58[((i_125 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v174 = l_217;
    lanes_1_1_2_8_vec l_218 = *(const lanes_1_1_2_8_vec_mem*)(&s59[((i_125 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_125 * 14) + 10) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (((((v173 * v_98) - (v174 * v_96)) * v_82) - (l_218 * v_86)) + (((v173 * v_96) + (v174 * v_98)) * v_80));
  }
  for (long long i_126 = 0; i_126 < 6; i_126 += 1) {
    lanes_1_1_2_8_vec l_219 = *(const lanes_1_1_2_8_vec_mem*)(&s53[((i_126 * SCALY_WIDTH_1_1_2_8) + 0)]);
    double l_220s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_220s[k] = k_28[k_19[i_126]];
    lanes_1_1_2_8_vec l_220 = *(const lanes_1_1_2_8_vec_mem*)l_220s;
    lanes_1_1_2_8_vec v175 = ((l_219 * v_58) + (v_200 * l_220));
    int64_t v401[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v401[k] = ((i_126 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_221 = *(const lanes_1_1_2_8_vec_mem*)(&s54[v401[0]]);
    lanes_1_1_2_8_vec l_222 = *(const lanes_1_1_2_8_vec_mem*)(&s47[v401[0]]);
    lanes_1_1_2_8_vec l_223 = *(const lanes_1_1_2_8_vec_mem*)(&s55[v401[0]]);
    lanes_1_1_2_8_vec l_224 = *(const lanes_1_1_2_8_vec_mem*)(&s48[v401[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s61[(v401[0]) + 0]) = (((((l_221 * v_127) - (v_198 * l_222)) + v175) + v175) + ((-(l_223 * v_134)) - (v_199 * l_224)));
  }
  for (long long i_127 = 0; i_127 < 6; i_127 += 1) {
    lanes_1_1_2_8_vec l_225 = *(const lanes_1_1_2_8_vec_mem*)(&s61[((i_127 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_127 * 14) + 7) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = l_225;
  }
  for (long long i_128 = 0; i_128 < 6; i_128 += 1) {
    lanes_1_1_2_8_vec b_46;
    for (int k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) b_46[k] = 0.0;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_128 * 14) + 6) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = b_46;
  }
  for (long long i_129 = 0; i_129 < 6; i_129 += 1) {
    lanes_1_1_2_8_vec l_226 = *(const lanes_1_1_2_8_vec_mem*)(&s56[((i_129 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_129 * 14) + 1) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_226);
  }
  for (long long i_130 = 0; i_130 < 6; i_130 += 1) {
    double l_227s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_227s[k] = k_20[k_27[i_130]];
    lanes_1_1_2_8_vec l_227 = *(const lanes_1_1_2_8_vec_mem*)l_227s;
    lanes_1_1_2_8_vec v176 = l_227;
    int64_t v402[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v402[k] = ((i_130 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_228 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v402[0]]);
    lanes_1_1_2_8_vec l_229 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v402[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s62[(v402[0]) + 0]) = (((l_228 * v_111) + (v_206 * (v_124 * v176))) - ((l_229 * v_124) - (v_203 * (v_111 * v176))));
  }
  lanes_1_1_2_8_vec v_229 = (v_206 * v_111);
  lanes_1_1_2_8_vec v_230 = (v_203 * v_124);
  lanes_1_1_2_8_vec v_231 = (v_229 - v_230);
  lanes_1_1_2_8_vec v_232 = (v_231 * v_100);
  lanes_1_1_2_8_vec v_233 = (v_232 / v_120);
  for (long long i_131 = 0; i_131 < 6; i_131 += 1) {
    int64_t v403[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v403[k] = ((i_131 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_230 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v403[0]]);
    double l_231s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_231s[k] = k_20[k_26[i_131]];
    lanes_1_1_2_8_vec l_231 = *(const lanes_1_1_2_8_vec_mem*)l_231s;
    *(lanes_1_1_2_8_vec_mem*)(&s63[(v403[0]) + 0]) = (((l_230 * v_94) + (v_233 * (v_92 * (v_228 * l_231)))) / v_120);
  }
  lanes_1_1_2_8_vec v_234 = (v_233 * v_106);
  for (long long i_132 = 0; i_132 < 6; i_132 += 1) {
    int64_t v404[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v404[k] = ((i_132 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_232 = *(const lanes_1_1_2_8_vec_mem*)(&s63[v404[0]]);
    double l_233s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_233s[k] = k_20[k_22[i_132]];
    lanes_1_1_2_8_vec l_233 = *(const lanes_1_1_2_8_vec_mem*)l_233s;
    double l_234s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_234s[k] = k_25[k_24[i_132]];
    lanes_1_1_2_8_vec l_234 = *(const lanes_1_1_2_8_vec_mem*)l_234s;
    *(lanes_1_1_2_8_vec_mem*)(&s64[(v404[0]) + 0]) = ((((l_232 * v_106) + (v_233 * l_233)) * v_227) - (v_234 * (v_117 * l_234)));
  }
  lanes_1_1_2_8_vec v_235 = (v_232 * v_121);
  lanes_1_1_2_8_vec v_236 = (v_235 / v_120);
  lanes_1_1_2_8_vec v_237 = (v_236 * v_88);
  for (long long i_133 = 0; i_133 < 6; i_133 += 1) {
    double l_235s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_235s[k] = k_20[k_26[i_133]];
    lanes_1_1_2_8_vec l_235 = *(const lanes_1_1_2_8_vec_mem*)l_235s;
    lanes_1_1_2_8_vec v177 = l_235;
    int64_t v405[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v405[k] = ((i_133 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_236 = *(const lanes_1_1_2_8_vec_mem*)(&s64[v405[0]]);
    lanes_1_1_2_8_vec l_237 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v405[0]]);
    lanes_1_1_2_8_vec l_238 = *(const lanes_1_1_2_8_vec_mem*)(&s45[v405[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_133 * 14) + 5) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (l_236 - ((((((((l_237 * v_94) * v_121) + (v_232 * l_238)) + (v_236 * (v_92 * (v_228 * v177)))) / v_120) * v_92) * v_228) + (v_237 * (v_119 * v177))));
  }
  lanes_1_1_2_8_vec v_238 = (v_206 * v_123);
  lanes_1_1_2_8_vec v_239 = (v_203 * v_109);
  lanes_1_1_2_8_vec v_240 = (v_238 - v_239);
  lanes_1_1_2_8_vec v_241 = (v_203 * v_123);
  lanes_1_1_2_8_vec v_242 = (-v_241);
  lanes_1_1_2_8_vec v_243 = (v_206 * v_109);
  lanes_1_1_2_8_vec v_244 = (v_242 - v_243);
  for (long long i_134 = 0; i_134 < 6; i_134 += 1) {
    lanes_1_1_2_8_vec l_239 = *(const lanes_1_1_2_8_vec_mem*)(&s58[((i_134 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v178 = l_239;
    lanes_1_1_2_8_vec l_240 = *(const lanes_1_1_2_8_vec_mem*)(&s46[((i_134 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v179 = l_240;
    lanes_1_1_2_8_vec l_241 = *(const lanes_1_1_2_8_vec_mem*)(&s57[((i_134 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v180 = l_241;
    lanes_1_1_2_8_vec l_242 = *(const lanes_1_1_2_8_vec_mem*)(&s43[((i_134 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec v181 = l_242;
    double l_243s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_243s[k] = k_20[k_27[i_134]];
    lanes_1_1_2_8_vec l_243 = *(const lanes_1_1_2_8_vec_mem*)l_243s;
    lanes_1_1_2_8_vec v182 = l_243;
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_134 * 14) + 2) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((v178 * v_123) + (v_206 * v179)) - ((v180 * v_109) + (v_203 * v181))) * v_124) - (v_240 * (v_111 * v182))) - ((((-((v180 * v_123) + (v_203 * v179))) - ((v178 * v_109) + (v_206 * v181))) * v_111) + (v_244 * (v_124 * v182))));
  }
  for (long long i_135 = 0; i_135 < 6; i_135 += 1) {
    double l_244s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_244s[k] = k_20[k_27[i_135]];
    lanes_1_1_2_8_vec l_244 = *(const lanes_1_1_2_8_vec_mem*)l_244s;
    lanes_1_1_2_8_vec v183 = l_244;
    int64_t v406[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v406[k] = ((i_135 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_245 = *(const lanes_1_1_2_8_vec_mem*)(&s57[v406[0]]);
    lanes_1_1_2_8_vec l_246 = *(const lanes_1_1_2_8_vec_mem*)(&s58[v406[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s65[(v406[0]) + 0]) = ((-((l_245 * v_111) + (v_203 * (v_124 * v183)))) - ((l_246 * v_124) - (v_206 * (v_111 * v183))));
  }
  lanes_1_1_2_8_vec v_245 = (v_231 * v_106);
  lanes_1_1_2_8_vec v_246 = (v_203 * v_111);
  lanes_1_1_2_8_vec v_247 = (-v_246);
  lanes_1_1_2_8_vec v_248 = (v_206 * v_124);
  lanes_1_1_2_8_vec v_249 = (v_247 - v_248);
  lanes_1_1_2_8_vec v_250 = (v_249 * v_106);
  for (long long i_136 = 0; i_136 < 6; i_136 += 1) {
    double l_247s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_247s[k] = k_20[k_22[i_136]];
    lanes_1_1_2_8_vec l_247 = *(const lanes_1_1_2_8_vec_mem*)l_247s;
    lanes_1_1_2_8_vec v184 = l_247;
    double l_248s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_248s[k] = k_20[k_23[i_136]];
    lanes_1_1_2_8_vec l_248 = *(const lanes_1_1_2_8_vec_mem*)l_248s;
    lanes_1_1_2_8_vec v185 = l_248;
    int64_t v407[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v407[k] = ((i_136 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_249 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v407[0]]);
    lanes_1_1_2_8_vec l_250 = *(const lanes_1_1_2_8_vec_mem*)(&s64[v407[0]]);
    lanes_1_1_2_8_vec l_251 = *(const lanes_1_1_2_8_vec_mem*)(&s65[v407[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_136 * 14) + 4) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((((l_249 * v_106) + (v_231 * v184)) * v_108) - (v_245 * (v_113 * v185))) - l_250) - ((((l_251 * v_106) + (v_249 * v184)) * v_113) + (v_250 * (v_108 * v185))));
  }
  for (long long i_137 = 0; i_137 < 6; i_137 += 1) {
    double l_252s[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) l_252s[k] = k_20[k_23[i_137]];
    lanes_1_1_2_8_vec l_252 = *(const lanes_1_1_2_8_vec_mem*)l_252s;
    lanes_1_1_2_8_vec v186 = l_252;
    int64_t v408[SCALY_WIDTH_1_1_2_8];
    for (long long k = 0; k < SCALY_WIDTH_1_1_2_8; ++k) v408[k] = ((i_137 * SCALY_WIDTH_1_1_2_8) + k);
    lanes_1_1_2_8_vec l_253 = *(const lanes_1_1_2_8_vec_mem*)(&s62[v408[0]]);
    lanes_1_1_2_8_vec l_254 = *(const lanes_1_1_2_8_vec_mem*)(&s63[v408[0]]);
    lanes_1_1_2_8_vec l_255 = *(const lanes_1_1_2_8_vec_mem*)(&s44[v408[0]]);
    lanes_1_1_2_8_vec l_256 = *(const lanes_1_1_2_8_vec_mem*)(&s65[v408[0]]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[(((((i_137 * 14) + 3) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = ((((l_253 * v_113) + (v_231 * (v_108 * v186))) - ((l_254 * v_117) + (v_233 * l_255))) + ((l_256 * v_108) - (v_249 * (v_113 * v186))));
  }
  for (long long i_138 = 0; i_138 < 6; i_138 += 1) {
    lanes_1_1_2_8_vec l_257 = *(const lanes_1_1_2_8_vec_mem*)(&s61[((i_138 * SCALY_WIDTH_1_1_2_8) + 0)]);
    *(lanes_1_1_2_8_vec_mem*)(&s8[((((i_138 * 14) * SCALY_WIDTH_1_1_2_8) + 0)) + 0]) = (-l_257);
  }
  for (long long i_139 = 0; i_139 < 168; i_139 += 1) {
    int64_t v187 = (0 + i_139);
    lanes_1_1_2_8_vec l_258 = *(const lanes_1_1_2_8_vec_mem*)(&s8[((v187 * SCALY_WIDTH_1_1_2_8) + 0)]);
    lanes_1_1_2_8_vec r = l_258;
    for (long long k = 0; k < n; ++k) s7[(((((i + k) < 27 ? (i + k) : 27) * 168) + v187)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_16(long long i, long long n, const double* physics, const double* s1, double* s10, double* s11, double* s12, double* s13, double* s14, const double* s2, double* s3, double* s8, double* s9) {
  int64_t v242[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v242[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  int64_t v566[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v566[k] = ((0 * SCALY_WIDTH_2_4_8_8) + k);
  lanes_2_4_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b[k] = 0.0;
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((6 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = b;
  double ls[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) ls[k] = physics[(v242[k] + 4)];
  lanes_2_4_8_8_vec l = *(const lanes_2_4_8_8_vec_mem*)ls;
  lanes_2_4_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_2[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s9[(v566[0]) + 0]) = (l + b_2);
  double l_2s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_2s[k] = physics[(v242[k] + 5)];
  lanes_2_4_8_8_vec l_2 = *(const lanes_2_4_8_8_vec_mem*)l_2s;
  lanes_2_4_8_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_3[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s10[(v566[0]) + 0]) = (l_2 - b_3);
  int64_t v190[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v190[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 4));
  double l_3s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_3s[k] = s2[(v190[k] + 0)];
  lanes_2_4_8_8_vec l_3 = *(const lanes_2_4_8_8_vec_mem*)l_3s;
  lanes_2_4_8_8_vec v191 = l_3;
  double l_4s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_4s[k] = s1[((0 + (((i + k) < 7 ? (i + k) : 7) * 7)) + 0)];
  lanes_2_4_8_8_vec l_4 = *(const lanes_2_4_8_8_vec_mem*)l_4s;
  lanes_2_4_8_8_vec v192 = l_4;
  lanes_2_4_8_8_vec l_5 = *(const lanes_2_4_8_8_vec_mem*)(&s9[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v193 = (v192 - l_5);
  lanes_2_4_8_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_4[k] = 1e-08;
  lanes_2_4_8_8_vec v194 = lanes_2_4_8_8_vec_sqrt(((v193 * v193) + b_4));
  lanes_2_4_8_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_5[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_6[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v195 = (v191 * (b_5 * lanes_2_4_8_8_vec_pow(v194, b_6)));
  lanes_2_4_8_8_vec v196 = (v193 / v194);
  lanes_2_4_8_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_7[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_8[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_9[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_10[k] = 0.5;
  lanes_2_4_8_8_vec v197 = ((((((v191 * v196) * b_7) * (b_8 * lanes_2_4_8_8_vec_pow(v194, b_9))) - ((v195 * v196) / v194)) * (b_10 / v194)) * v193);
  double l_6s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_6s[k] = s2[(v190[k] + 1)];
  lanes_2_4_8_8_vec l_6 = *(const lanes_2_4_8_8_vec_mem*)l_6s;
  lanes_2_4_8_8_vec v198 = l_6;
  lanes_2_4_8_8_vec l_7 = *(const lanes_2_4_8_8_vec_mem*)(&s10[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v199 = (l_7 - v192);
  lanes_2_4_8_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_11[k] = 1e-08;
  lanes_2_4_8_8_vec v200 = lanes_2_4_8_8_vec_sqrt(((v199 * v199) + b_11));
  lanes_2_4_8_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_12[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_13[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v201 = (v198 * (b_12 * lanes_2_4_8_8_vec_pow(v200, b_13)));
  lanes_2_4_8_8_vec v202 = (v199 / v200);
  lanes_2_4_8_8_vec b_14;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_14[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_15;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_15[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_16;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_16[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_17;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_17[k] = 0.5;
  lanes_2_4_8_8_vec v203 = ((((((v198 * v202) * b_14) * (b_15 * lanes_2_4_8_8_vec_pow(v200, b_16))) - ((v201 * v202) / v200)) * (b_17 / v200)) * v199);
  int64_t v567[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v567[k] = ((0 * SCALY_WIDTH_2_4_8_8) + k);
  *(lanes_2_4_8_8_vec_mem*)(&s8[(v567[0]) + 0]) = ((((v195 / v194) + v197) + v197) - (((v201 / v200) + v203) + v203));
  double l_8s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_8s[k] = physics[((0 + (((i + k) < 7 ? (i + k) : 7) * 0)) + 0)];
  lanes_2_4_8_8_vec l_8 = *(const lanes_2_4_8_8_vec_mem*)l_8s;
  *(lanes_2_4_8_8_vec_mem*)(&s11[(v567[0]) + 0]) = l_8;
  int64_t v204[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v204[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  double l_9s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_9s[k] = physics[(v204[k] + 0)];
  lanes_2_4_8_8_vec l_9 = *(const lanes_2_4_8_8_vec_mem*)l_9s;
  double l_10s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_10s[k] = physics[(v204[k] + 1)];
  lanes_2_4_8_8_vec l_10 = *(const lanes_2_4_8_8_vec_mem*)l_10s;
  *(lanes_2_4_8_8_vec_mem*)(&s12[(((0 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = (l_9 + l_10);
  int64_t v205[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v205[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 4));
  double l_11s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_11s[k] = s2[(v205[k] + 2)];
  lanes_2_4_8_8_vec l_11 = *(const lanes_2_4_8_8_vec_mem*)l_11s;
  double l_12s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_12s[k] = s2[(v205[k] + 3)];
  lanes_2_4_8_8_vec l_12 = *(const lanes_2_4_8_8_vec_mem*)l_12s;
  lanes_2_4_8_8_vec v206 = (l_11 - l_12);
  int64_t v207[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v207[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 7));
  double l_13s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_13s[k] = s1[(v207[k] + 2)];
  lanes_2_4_8_8_vec l_13 = *(const lanes_2_4_8_8_vec_mem*)l_13s;
  lanes_2_4_8_8_vec v208 = l_13;
  lanes_2_4_8_8_vec v209 = lanes_2_4_8_8_vec_cos(v208);
  double l_14s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_14s[k] = s2[(v205[k] + 0)];
  lanes_2_4_8_8_vec l_14 = *(const lanes_2_4_8_8_vec_mem*)l_14s;
  double l_15s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_15s[k] = s2[(v205[k] + 1)];
  lanes_2_4_8_8_vec l_15 = *(const lanes_2_4_8_8_vec_mem*)l_15s;
  lanes_2_4_8_8_vec v210 = (l_14 - l_15);
  lanes_2_4_8_8_vec v211 = lanes_2_4_8_8_vec_sin(v208);
  lanes_2_4_8_8_vec v212 = ((v206 * v209) - (v210 * v211));
  double l_16s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_16s[k] = s1[(v207[k] + 4)];
  lanes_2_4_8_8_vec l_16 = *(const lanes_2_4_8_8_vec_mem*)l_16s;
  lanes_2_4_8_8_vec v213 = l_16;
  lanes_2_4_8_8_vec v214 = lanes_2_4_8_8_vec_sin(v213);
  lanes_2_4_8_8_vec l_17 = *(const lanes_2_4_8_8_vec_mem*)(&s11[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v215 = l_17;
  lanes_2_4_8_8_vec l_18 = *(const lanes_2_4_8_8_vec_mem*)(&s12[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v216 = l_18;
  double l_19s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_19s[k] = s1[(v207[k] + 5)];
  lanes_2_4_8_8_vec l_19 = *(const lanes_2_4_8_8_vec_mem*)l_19s;
  lanes_2_4_8_8_vec v217 = l_19;
  lanes_2_4_8_8_vec v218 = (v216 * lanes_2_4_8_8_vec_cos(v217));
  lanes_2_4_8_8_vec v219 = ((v212 * v215) / v218);
  lanes_2_4_8_8_vec v220 = (v213 - v217);
  lanes_2_4_8_8_vec v221 = lanes_2_4_8_8_vec_sin(v220);
  lanes_2_4_8_8_vec v222 = ((v206 * v211) + (v210 * v209));
  lanes_2_4_8_8_vec v223 = lanes_2_4_8_8_vec_cos(v213);
  double l_20s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_20s[k] = s1[(v207[k] + 3)];
  lanes_2_4_8_8_vec l_20 = *(const lanes_2_4_8_8_vec_mem*)l_20s;
  lanes_2_4_8_8_vec v224 = l_20;
  lanes_2_4_8_8_vec v225 = ((v219 * v224) * lanes_2_4_8_8_vec_cos(v220));
  lanes_2_4_8_8_vec v226 = ((v224 * v221) / v218);
  lanes_2_4_8_8_vec v227 = ((v224 * v214) - (v215 * v226));
  int64_t v243[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v243[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 0));
  int64_t v568[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v568[k] = ((0 * SCALY_WIDTH_2_4_8_8) + k);
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((3 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = (((v212 * v214) - (v219 * v221)) + (v222 * v223));
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((4 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v212 * v224) * v223) - v225) - ((v222 * v224) * v214));
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((2 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v206 * (v224 * v223)) - (v210 * v227)) * v209) - (((v206 * v227) + (v210 * (v224 * v223))) * v211));
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((5 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = (v225 - (((((v212 * v215) * v226) / v218) * v216) * lanes_2_4_8_8_vec_sin(v217)));
  double l_21s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_21s[k] = physics[(v243[k] + 6)];
  lanes_2_4_8_8_vec l_21 = *(const lanes_2_4_8_8_vec_mem*)l_21s;
  lanes_2_4_8_8_vec b_18;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_18[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s13[(v568[0]) + 0]) = (l_21 + b_18);
  double l_22s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_22s[k] = physics[(v243[k] + 7)];
  lanes_2_4_8_8_vec l_22 = *(const lanes_2_4_8_8_vec_mem*)l_22s;
  lanes_2_4_8_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_19[k] = 1.0;
  *(lanes_2_4_8_8_vec_mem*)(&s14[(v568[0]) + 0]) = (l_22 - b_19);
  int64_t v228[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) v228[k] = (0 + (((i + k) < 7 ? (i + k) : 7) * 4));
  double l_23s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_23s[k] = s2[(v228[k] + 2)];
  lanes_2_4_8_8_vec l_23 = *(const lanes_2_4_8_8_vec_mem*)l_23s;
  lanes_2_4_8_8_vec v229 = l_23;
  double l_24s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_24s[k] = s1[((0 + (((i + k) < 7 ? (i + k) : 7) * 7)) + 1)];
  lanes_2_4_8_8_vec l_24 = *(const lanes_2_4_8_8_vec_mem*)l_24s;
  lanes_2_4_8_8_vec v230 = l_24;
  lanes_2_4_8_8_vec l_25 = *(const lanes_2_4_8_8_vec_mem*)(&s13[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v231 = (v230 - l_25);
  lanes_2_4_8_8_vec b_20;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_20[k] = 1e-08;
  lanes_2_4_8_8_vec v232 = lanes_2_4_8_8_vec_sqrt(((v231 * v231) + b_20));
  lanes_2_4_8_8_vec b_21;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_21[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_22;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_22[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v233 = (v229 * (b_21 * lanes_2_4_8_8_vec_pow(v232, b_22)));
  lanes_2_4_8_8_vec v234 = (v231 / v232);
  lanes_2_4_8_8_vec b_23;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_23[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_24;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_24[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_25;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_25[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_26;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_26[k] = 0.5;
  lanes_2_4_8_8_vec v235 = ((((((v229 * v234) * b_23) * (b_24 * lanes_2_4_8_8_vec_pow(v232, b_25))) - ((v233 * v234) / v232)) * (b_26 / v232)) * v231);
  double l_26s[SCALY_WIDTH_2_4_8_8];
  for (long long k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) l_26s[k] = s2[(v228[k] + 3)];
  lanes_2_4_8_8_vec l_26 = *(const lanes_2_4_8_8_vec_mem*)l_26s;
  lanes_2_4_8_8_vec v236 = l_26;
  lanes_2_4_8_8_vec l_27 = *(const lanes_2_4_8_8_vec_mem*)(&s14[((0 * SCALY_WIDTH_2_4_8_8) + 0)]);
  lanes_2_4_8_8_vec v237 = (l_27 - v230);
  lanes_2_4_8_8_vec b_27;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_27[k] = 1e-08;
  lanes_2_4_8_8_vec v238 = lanes_2_4_8_8_vec_sqrt(((v237 * v237) + b_27));
  lanes_2_4_8_8_vec b_28;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_28[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_29;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_29[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec v239 = (v236 * (b_28 * lanes_2_4_8_8_vec_pow(v238, b_29)));
  lanes_2_4_8_8_vec v240 = (v237 / v238);
  lanes_2_4_8_8_vec b_30;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_30[k] = 0.90110653451885392;
  lanes_2_4_8_8_vec b_31;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_31[k] = 0.83550000000000002;
  lanes_2_4_8_8_vec b_32;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_32[k] = -0.16449999999999998;
  lanes_2_4_8_8_vec b_33;
  for (int k = 0; k < SCALY_WIDTH_2_4_8_8; ++k) b_33[k] = 0.5;
  lanes_2_4_8_8_vec v241 = ((((((v236 * v240) * b_30) * (b_31 * lanes_2_4_8_8_vec_pow(v238, b_32))) - ((v239 * v240) / v238)) * (b_33 / v238)) * v237);
  *(lanes_2_4_8_8_vec_mem*)(&s8[(((1 * SCALY_WIDTH_2_4_8_8) + 0)) + 0]) = ((((v233 / v232) + v235) + v235) - (((v239 / v238) + v241) + v241));
  for (long long i_150 = 0; i_150 < 7; i_150 += 1) {
    int64_t v244 = (0 + i_150);
    lanes_2_4_8_8_vec l_28 = *(const lanes_2_4_8_8_vec_mem*)(&s8[((v244 * SCALY_WIDTH_2_4_8_8) + 0)]);
    lanes_2_4_8_8_vec r = l_28;
    for (long long k = 0; k < n; ++k) s3[(((((i + k) < 7 ? (i + k) : 7) * 7) + v244)) + 0] = r[k];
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
  int64_t v245[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v245[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 0));
  double l_2s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_2s[k] = physics[(v245[k] + 0)];
  lanes_1_2_4_8_vec l_2 = *(const lanes_1_2_4_8_vec_mem*)l_2s;
  double l_3s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_3s[k] = physics[(v245[k] + 1)];
  lanes_1_2_4_8_vec l_3 = *(const lanes_1_2_4_8_vec_mem*)l_3s;
  *(lanes_1_2_4_8_vec_mem*)(&s9[(((0 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (l_2 + l_3);
  lanes_1_2_4_8_vec l_4;
  if (n == SCALY_WIDTH_1_2_4_8) l_4 = *(const lanes_1_2_4_8_vec_mem*)(&s6[((0 + (i * 1)) + 0)]);
  else for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_4[k] = s6[((0 + (((i + k) < 27 ? (i + k) : 27) * 1)) + 0)];
  lanes_1_2_4_8_vec v246 = l_4;
  int64_t v247[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v247[k] = (0 + (((i + k) < 27 ? (i + k) : 27) * 7));
  int64_t v248[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v248[k] = (v247[k] + 0);
  double l_5s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_5s[k] = s5[v248[k]];
  lanes_1_2_4_8_vec l_5 = *(const lanes_1_2_4_8_vec_mem*)l_5s;
  double l_6s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_6s[k] = s4[v248[k]];
  lanes_1_2_4_8_vec l_6 = *(const lanes_1_2_4_8_vec_mem*)l_6s;
  lanes_1_2_4_8_vec v249 = (l_5 - l_6);
  int64_t v250[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v250[k] = (v247[k] + 1);
  double l_7s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_7s[k] = s5[v250[k]];
  lanes_1_2_4_8_vec l_7 = *(const lanes_1_2_4_8_vec_mem*)l_7s;
  double l_8s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_8s[k] = s4[v250[k]];
  lanes_1_2_4_8_vec l_8 = *(const lanes_1_2_4_8_vec_mem*)l_8s;
  lanes_1_2_4_8_vec v251 = (l_7 - l_8);
  lanes_1_2_4_8_vec v252 = lanes_1_2_4_8_vec_sqrt(((v249 * v249) + (v251 * v251)));
  lanes_1_2_4_8_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_3[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec v253 = (v252 - b_3);
  lanes_1_2_4_8_vec b_4;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_4[k] = 0.0025000000000000005;
  lanes_1_2_4_8_vec v254 = lanes_1_2_4_8_vec_sqrt(((v253 * v253) + b_4));
  lanes_1_2_4_8_vec v255 = (v253 / v254);
  lanes_1_2_4_8_vec b_5;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_5[k] = 1.0099400000000001;
  lanes_1_2_4_8_vec b_6;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_6[k] = 0.83550000000000002;
  lanes_1_2_4_8_vec v256 = (b_5 * lanes_1_2_4_8_vec_pow(v254, b_6));
  lanes_1_2_4_8_vec b_7;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_7[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec v257 = (v252 + b_7);
  lanes_1_2_4_8_vec v258 = lanes_1_2_4_8_vec_sqrt((v254 * v257));
  lanes_1_2_4_8_vec b_8;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_8[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec v259 = (v258 / b_8);
  int64_t v260[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v260[k] = (v247[k] + 3);
  double l_9s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_9s[k] = s5[v260[k]];
  lanes_1_2_4_8_vec l_9 = *(const lanes_1_2_4_8_vec_mem*)l_9s;
  lanes_1_2_4_8_vec v261 = l_9;
  int64_t v262[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v262[k] = (v247[k] + 4);
  double l_10s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_10s[k] = s5[v262[k]];
  lanes_1_2_4_8_vec l_10 = *(const lanes_1_2_4_8_vec_mem*)l_10s;
  lanes_1_2_4_8_vec v263 = l_10;
  lanes_1_2_4_8_vec v264 = lanes_1_2_4_8_vec_cos(v263);
  lanes_1_2_4_8_vec v265 = (v261 * v264);
  int64_t v266[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v266[k] = (v247[k] + 2);
  double l_11s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_11s[k] = s5[v266[k]];
  lanes_1_2_4_8_vec l_11 = *(const lanes_1_2_4_8_vec_mem*)l_11s;
  lanes_1_2_4_8_vec v267 = l_11;
  lanes_1_2_4_8_vec v268 = lanes_1_2_4_8_vec_sin(v267);
  lanes_1_2_4_8_vec v269 = lanes_1_2_4_8_vec_sin(v263);
  lanes_1_2_4_8_vec l_12 = *(const lanes_1_2_4_8_vec_mem*)(&s8[((0 * SCALY_WIDTH_1_2_4_8) + 0)]);
  lanes_1_2_4_8_vec v270 = l_12;
  int64_t v271[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) v271[k] = (v247[k] + 5);
  double l_13s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_13s[k] = s5[v271[k]];
  lanes_1_2_4_8_vec l_13 = *(const lanes_1_2_4_8_vec_mem*)l_13s;
  lanes_1_2_4_8_vec v272 = l_13;
  lanes_1_2_4_8_vec v273 = (v263 - v272);
  lanes_1_2_4_8_vec v274 = lanes_1_2_4_8_vec_sin(v273);
  lanes_1_2_4_8_vec l_14 = *(const lanes_1_2_4_8_vec_mem*)(&s9[((0 * SCALY_WIDTH_1_2_4_8) + 0)]);
  lanes_1_2_4_8_vec v275 = l_14;
  lanes_1_2_4_8_vec v276 = (v275 * lanes_1_2_4_8_vec_cos(v272));
  lanes_1_2_4_8_vec v277 = ((v261 * v274) / v276);
  lanes_1_2_4_8_vec v278 = ((v261 * v269) - (v270 * v277));
  lanes_1_2_4_8_vec v279 = lanes_1_2_4_8_vec_cos(v267);
  double l_15s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_15s[k] = s4[v260[k]];
  lanes_1_2_4_8_vec l_15 = *(const lanes_1_2_4_8_vec_mem*)l_15s;
  lanes_1_2_4_8_vec v280 = l_15;
  double l_16s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_16s[k] = s4[v262[k]];
  lanes_1_2_4_8_vec l_16 = *(const lanes_1_2_4_8_vec_mem*)l_16s;
  lanes_1_2_4_8_vec v281 = l_16;
  lanes_1_2_4_8_vec v282 = lanes_1_2_4_8_vec_cos(v281);
  lanes_1_2_4_8_vec v283 = (v280 * v282);
  double l_17s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_17s[k] = s4[v266[k]];
  lanes_1_2_4_8_vec l_17 = *(const lanes_1_2_4_8_vec_mem*)l_17s;
  lanes_1_2_4_8_vec v284 = l_17;
  lanes_1_2_4_8_vec v285 = lanes_1_2_4_8_vec_sin(v284);
  lanes_1_2_4_8_vec v286 = lanes_1_2_4_8_vec_sin(v281);
  double l_18s[SCALY_WIDTH_1_2_4_8];
  for (long long k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) l_18s[k] = s4[v271[k]];
  lanes_1_2_4_8_vec l_18 = *(const lanes_1_2_4_8_vec_mem*)l_18s;
  lanes_1_2_4_8_vec v287 = l_18;
  lanes_1_2_4_8_vec v288 = (v281 - v287);
  lanes_1_2_4_8_vec v289 = lanes_1_2_4_8_vec_sin(v288);
  lanes_1_2_4_8_vec v290 = (v275 * lanes_1_2_4_8_vec_cos(v287));
  lanes_1_2_4_8_vec v291 = ((v280 * v289) / v290);
  lanes_1_2_4_8_vec v292 = ((v280 * v286) - (v270 * v291));
  lanes_1_2_4_8_vec v293 = lanes_1_2_4_8_vec_cos(v284);
  lanes_1_2_4_8_vec v294 = (((v265 * v268) + (v278 * v279)) - ((v283 * v285) + (v292 * v293)));
  lanes_1_2_4_8_vec v295 = (((v265 * v279) - (v278 * v268)) - ((v283 * v293) - (v292 * v285)));
  lanes_1_2_4_8_vec v296 = (((v249 * v294) - (v251 * v295)) / v252);
  lanes_1_2_4_8_vec v297 = (v259 * v296);
  lanes_1_2_4_8_vec b_9;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_9[k] = 4.0;
  lanes_1_2_4_8_vec v298 = lanes_1_2_4_8_vec_sqrt((lanes_1_2_4_8_vec_pow(v256, b_9) + lanes_1_2_4_8_vec_pow(v297, b_9)));
  lanes_1_2_4_8_vec v299 = lanes_1_2_4_8_vec_sqrt(v298);
  lanes_1_2_4_8_vec b_10;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_10[k] = 0.5;
  lanes_1_2_4_8_vec v300 = (((v246 * v255) * (b_10 / v299)) * (b_10 / v298));
  lanes_1_2_4_8_vec b_11;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_11[k] = 4.0;
  lanes_1_2_4_8_vec v301 = (v300 * (b_11 * ((v297 * v297) * v297)));
  lanes_1_2_4_8_vec v302 = ((v301 * v259) / v252);
  lanes_1_2_4_8_vec b_12;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_12[k] = 2.2799999999999998;
  lanes_1_2_4_8_vec b_13;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_13[k] = 0.5;
  lanes_1_2_4_8_vec v303 = (((v301 * v296) / b_12) * (b_13 / v258));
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
  lanes_1_2_4_8_vec v304 = (((((v303 * v257) + (((v300 * (b_14 * ((v256 * v256) * v256))) * b_15) * (b_16 * lanes_1_2_4_8_vec_pow(v254, b_17)))) - (((v246 * v299) * v255) / v254)) * (b_18 / v254)) * v253);
  lanes_1_2_4_8_vec b_19;
  for (int k = 0; k < SCALY_WIDTH_1_2_4_8; ++k) b_19[k] = 0.5;
  lanes_1_2_4_8_vec v305 = (((((v303 * v254) - (((v301 * v259) * v296) / v252)) + ((((v246 * v299) / v254) + v304) + v304)) - ((v246 * (((v249 * v295) + (v251 * v294)) / v252)) / v252)) * (b_19 / v252));
  lanes_1_2_4_8_vec v306 = (v246 / v252);
  lanes_1_2_4_8_vec v307 = ((((v302 * v294) + (v305 * v249)) + (v305 * v249)) + (v306 * v295));
  lanes_1_2_4_8_vec v308 = ((v302 * v249) + (v306 * v251));
  lanes_1_2_4_8_vec v309 = ((v306 * v249) - (v302 * v251));
  lanes_1_2_4_8_vec v310 = ((v308 * v279) - (v309 * v268));
  lanes_1_2_4_8_vec v311 = ((v310 * v270) / v276);
  lanes_1_2_4_8_vec v312 = ((v308 * v268) + (v309 * v279));
  lanes_1_2_4_8_vec v313 = ((v311 * v261) * lanes_1_2_4_8_vec_cos(v273));
  lanes_1_2_4_8_vec v314 = ((((v305 * v251) - (v302 * v295)) + (v305 * v251)) + (v306 * v294));
  lanes_1_2_4_8_vec v315 = ((v309 * v285) - (v308 * v293));
  lanes_1_2_4_8_vec v316 = ((v315 * v270) / v290);
  lanes_1_2_4_8_vec v317 = ((-(v308 * v285)) - (v309 * v293));
  lanes_1_2_4_8_vec v318 = ((v316 * v280) * lanes_1_2_4_8_vec_cos(v288));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((7 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = v307;
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((10 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (((v310 * v269) - (v311 * v274)) + (v312 * v264));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((11 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v310 * v261) * v264) - v313) - ((v312 * v261) * v269));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((9 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v308 * v265) - (v309 * v278)) * v279) - (((v308 * v278) + (v309 * v265)) * v268));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((12 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (v313 - (((((v310 * v270) * v277) / v276) * v275) * lanes_1_2_4_8_vec_sin(v272)));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((8 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = v314;
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((0 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (-v307);
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((3 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (((v315 * v286) - (v316 * v289)) + (v317 * v282));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((4 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v315 * v280) * v282) - v318) - ((v317 * v280) * v286));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((2 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = ((((v309 * v292) - (v308 * v283)) * v293) - (((-(v308 * v292)) - (v309 * v283)) * v285));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((5 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (v318 - (((((v315 * v270) * v291) / v290) * v275) * lanes_1_2_4_8_vec_sin(v287)));
  *(lanes_1_2_4_8_vec_mem*)(&s2[(((1 * SCALY_WIDTH_1_2_4_8) + 0)) + 0]) = (-v314);
  for (long long i_151 = 0; i_151 < 14; i_151 += 1) {
    int64_t v319 = (0 + i_151);
    lanes_1_2_4_8_vec l_19 = *(const lanes_1_2_4_8_vec_mem*)(&s2[((v319 * SCALY_WIDTH_1_2_4_8) + 0)]);
    lanes_1_2_4_8_vec r = l_19;
    for (long long k = 0; k < n; ++k) s1[(((((i + k) < 27 ? (i + k) : 27) * 14) + v319)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_18(long long i, long long n, const double* pw, double* s1, int64_t v_276) {
  int64_t v320[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v320[k] = (v_276 + ((i + k) < 127 ? (i + k) : 127));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v320[0] + 34692))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v320[k] + 34692))];
  lanes_8_8_8_8_vec_st(&s1[(v320[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_19(long long i, long long n, const double* pw, double* s3) {
  int64_t v323[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v323[k] = ((i + k) < 3 ? (i + k) : 3);
  lanes_4_4_4_4_vec l;
  if (n == SCALY_WIDTH_4_4_4_4) l = *(const lanes_4_4_4_4_vec_mem*)(&pw[(0 + v323[0])]);
  else for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l[k] = pw[(0 + v323[k])];
  lanes_4_4_4_4_vec_st(&s3[(v323[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_20(long long i, long long n, const double* pw, double* s4, int64_t v_277) {
  int64_t v321[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v321[k] = (v_277 + ((i + k) < 5 ? (i + k) : 5));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v321[0] + 4))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v321[k] + 4))];
  lanes_8_8_8_8_vec_st(&s4[(v321[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_21(long long i, long long n, const double* pw, double* s5) {
  int64_t v324[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v324[k] = ((i + k) < 255 ? (i + k) : 255);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v324[0] + 1540))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v324[k] + 1540))];
  lanes_8_8_8_8_vec_st(&s5[(v324[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_22(long long i, long long n, const double* pw, double* s6, int64_t v_278) {
  int64_t v322[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v322[k] = (v_278 + ((i + k) < 255 ? (i + k) : 255));
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v322[0] + 1796))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v322[k] + 1796))];
  lanes_8_8_8_8_vec_st(&s6[(v322[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_23(long long i, long long n, const double* pw, double* s8) {
  int64_t v325[SCALY_WIDTH_8_8_8_8];
  for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) v325[k] = ((i + k) < 127 ? (i + k) : 127);
  lanes_8_8_8_8_vec l;
  if (n == SCALY_WIDTH_8_8_8_8) l = *(const lanes_8_8_8_8_vec_mem*)(&pw[(0 + (v325[0] + 34564))]);
  else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l[k] = pw[(0 + (v325[k] + 34564))];
  lanes_8_8_8_8_vec_st(&s8[(v325[0]) + 0], l, n);
}
static inline __attribute__((always_inline)) void lanes_24(long long i, long long n, const double* k_57, const int64_t* k_58, const double* pw, double* s10) {
  int64_t v_281[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v_281[k] = (((i + k) < 3 ? (i + k) : 3) * 128);
  int64_t v_282[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v_282[k] = (((i + k) < 3 ? (i + k) : 3) * 3);
  for (long long i_165 = 0; i_165 < 128; i_165 += 1) {
    lanes_4_4_4_4_vec b;
    for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b[k] = 0.0;
    lanes_4_4_4_4_vec acc_16 = b;
    for (long long r_16 = 0; r_16 < 3; r_16 += 1) {
      double ls[SCALY_WIDTH_4_4_4_4];
      for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = k_57[k_58[((v_282[k] + r_16) % 4)]];
      lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
      double l_2s[SCALY_WIDTH_4_4_4_4];
      for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) l_2s[k] = pw[(0 + ((i_165 + (r_16 * 128)) + 34692))];
      lanes_4_4_4_4_vec l_2 = *(const lanes_4_4_4_4_vec_mem*)l_2s;
      acc_16 = (acc_16 + (l * l_2));
    }
    lanes_4_4_4_4_vec b_2;
    for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_2[k] = 0.5;
    lanes_4_4_4_4_vec r = (acc_16 * b_2);
    for (long long k = 0; k < n; ++k) s10[((v_281[k] + i_165)) + 0] = r[k];
  }
}
static inline __attribute__((always_inline)) void lanes_25(long long i, long long n, const double* k_57, double* s11, double v_283, double v_284, double v_285) {
  int64_t v326[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) v326[k] = ((i + k) < 3 ? (i + k) : 3);
  double ls[SCALY_WIDTH_4_4_4_4];
  for (long long k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) ls[k] = k_57[(v326[k] % 2)];
  lanes_4_4_4_4_vec l = *(const lanes_4_4_4_4_vec_mem*)ls;
  lanes_4_4_4_4_vec b;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b[k] = v_283;
  lanes_4_4_4_4_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_2[k] = v_284;
  lanes_4_4_4_4_vec b_3;
  for (int k = 0; k < SCALY_WIDTH_4_4_4_4; ++k) b_3[k] = v_285;
  lanes_4_4_4_4_vec_st(&s11[(v326[0]) + 0], (((l / b) * b_2) * b_3), n);
}
static inline __attribute__((always_inline)) void lanes_26(long long i, long long n, const double* s1, const double* s2, double* s22, int64_t it_7) {
  lanes_8_8_8_8_vec b;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b[k] = 0.0;
  lanes_8_8_8_8_vec acc_21 = b;
  for (long long r_21 = 0; r_21 < 3; r_21 += 1) {
    int64_t v332 = ((r_21 * -1) + 2);
    double ls[SCALY_WIDTH_8_8_8_8];
    for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) ls[k] = s2[((0 + (7 * it_7)) + ((int64_t)((v332 < 1) ? 5 : ((int64_t)((v332 < 2) ? 4 : 3)))))];
    lanes_8_8_8_8_vec l = *(const lanes_8_8_8_8_vec_mem*)ls;
    lanes_8_8_8_8_vec l_2;
    if (n == SCALY_WIDTH_8_8_8_8) l_2 = *(const lanes_8_8_8_8_vec_mem*)(&s1[(i + (r_21 * 128))]);
    else for (long long k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) l_2[k] = s1[(((i + k) < 127 ? (i + k) : 127) + (r_21 * 128))];
    acc_21 = (acc_21 + (l * l_2));
  }
  lanes_8_8_8_8_vec b_2;
  for (int k = 0; k < SCALY_WIDTH_8_8_8_8; ++k) b_2[k] = 0.5;
  lanes_8_8_8_8_vec_st(&s22[(i) + 0], (acc_21 * b_2), n);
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
  double s13[256];
  double s14[256];
  double s15[256];
  double s16[128];
  double s17[128];
  double s18[128];
  double* s19 = (SCALY_W_f64 + 110816);
  double s20[256];
  double s21[48];
  double s22[128];
  double s23[512];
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
  double s24[256];
  double s25[512];
  double s26[256];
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
      double v10 = s11[i_17];
      s12[i_17] = sqrt(((v10 * v10) + 0.0001));
    }
    for (long long i_18 = 0; i_18 < 2; ++i_18) {
      int64_t v_14 = (i_18 * 128);
      int64_t v_16 = (i_18 * 256);
      for (long long i_19 = 0; i_19 < 128; ++i_19) {
        double acc_3 = 0.0;
        int64_t v_15 = (i_19 * 256);
        for (long long r_3 = 0; r_3 < 256; ++r_3) {
          double v7 = s4[(v_16 + r_3)];
          acc_3 = (acc_3 + (s5[(v_15 + r_3)] * (0.5 * (v7 + ((0.5 / s12[r_3]) * ((2.0 * s11[r_3]) * v7))))));
        }
        s13[(v_14 + i_19)] = acc_3;
      }
    }
    for (long long i_20 = 0; i_20 < 128; ++i_20) {
      double acc_4 = 0.0;
      int64_t v_17 = (i_20 * 256);
      for (long long r_4 = 0; r_4 < 256; ++r_4) {
        acc_4 = (acc_4 + (s5[(v_17 + r_4)] * (0.5 * (s11[r_4] + s12[r_4]))));
      }
      s14[i_20] = acc_4;
    }
    for (long long i_21 = 0; i_21 < 2; ++i_21) {
      int64_t v_18 = (i_21 * 3);
      int64_t v_20 = (i_21 * 128);
      for (long long i_22 = 0; i_22 < 3; ++i_22) {
        double acc_5 = 0.0;
        int64_t v_19 = (i_22 * 128);
        for (long long r_5 = 0; r_5 < 128; ++r_5) {
          double v8 = s13[(v_20 + r_5)];
          double v9 = (s14[r_5] + s6[r_5]);
          acc_5 = (acc_5 + (s7[(v_19 + r_5)] * (0.5 * (v8 + ((0.5 / sqrt(((v9 * v9) + 0.0001))) * ((2.0 * v9) * v8))))));
        }
        s15[(v_18 + i_22)] = acc_5;
      }
    }
    for (long long i_23 = 0; i_23 < 2; ++i_23) {
      s10[((i_23 * 7) + 5)] = s15[((i_23 * 3) + 2)];
    }
    for (long long i_24 = 0; i_24 < 2; ++i_24) {
      s10[((i_24 * 7) + 4)] = (s15[((i_24 * 3) + 1)] + s8[i_24]);
    }
    for (long long i_25 = 0; i_25 < 2; ++i_25) {
      s10[((i_25 * 7) + 3)] = s15[(i_25 * 3)];
    }
    for (long long i_26 = 0; i_26 < 2; ++i_26) {
      s10[((i_26 * 7) + 2)] = 0.0;
    }
    for (long long i_27 = 0; i_27 < 2; ++i_27) {
      s10[((i_27 * 7) + 1)] = 0.0;
    }
    for (long long i_28 = 0; i_28 < 2; ++i_28) {
      s10[(i_28 * 7)] = 0.0;
    }
    for (long long i_29 = 0; i_29 < 14; ++i_29) {
      s9[((it * 14) + i_29)] = s10[(0 + i_29)];
    }
  }
  double v352 = dt[(0 + 0)];
  s16[0] = (0.5 * v352);
  s17[0] = v352;
  s18[0] = (v352 / 6.0);
  for (long long i_30_start = 0; i_30_start <= 4 - SCALY_WIDTH_4_4_4_4; i_30_start += SCALY_WIDTH_4_4_4_4) {
    lanes_8(i_30_start, SCALY_WIDTH_4_4_4_4, pw, s1);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_8(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, pw, s1);
#endif
  for (long long i_31 = 0; i_31 < 256; ++i_31) {
    int64_t v_21 = (i_31 * 6);
    for (long long i_32_start = 0; i_32_start <= 6 - SCALY_WIDTH_8_8_8_8; i_32_start += SCALY_WIDTH_8_8_8_8) {
      lanes_9(i_32_start, SCALY_WIDTH_8_8_8_8, pw, s2, v_21);
    }
#if (6 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_9(6 - 6 % SCALY_WIDTH_8_8_8_8, 6 % SCALY_WIDTH_8_8_8_8, pw, s2, v_21);
#endif
  }
  for (long long i_33_start = 0; i_33_start <= 256 - SCALY_WIDTH_8_8_8_8; i_33_start += SCALY_WIDTH_8_8_8_8) {
    lanes_10(i_33_start, SCALY_WIDTH_8_8_8_8, pw, s3);
  }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_10(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s3);
#endif
  for (long long i_34 = 0; i_34 < 128; ++i_34) {
    int64_t v_22 = (i_34 * 256);
    for (long long i_35_start = 0; i_35_start <= 256 - SCALY_WIDTH_8_8_8_8; i_35_start += SCALY_WIDTH_8_8_8_8) {
      lanes_11(i_35_start, SCALY_WIDTH_8_8_8_8, pw, s4, v_22);
    }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_11(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s4, v_22);
#endif
  }
  for (long long i_36_start = 0; i_36_start <= 128 - SCALY_WIDTH_8_8_8_8; i_36_start += SCALY_WIDTH_8_8_8_8) {
    lanes_12(i_36_start, SCALY_WIDTH_8_8_8_8, pw, s5);
  }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_12(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s5);
#endif
  for (long long i_37 = 0; i_37 < 3; ++i_37) {
    int64_t v_23 = (i_37 * 128);
    for (long long i_38_start = 0; i_38_start <= 128 - SCALY_WIDTH_8_8_8_8; i_38_start += SCALY_WIDTH_8_8_8_8) {
      lanes_13(i_38_start, SCALY_WIDTH_8_8_8_8, pw, s6, v_23);
    }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_13(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s6, v_23);
#endif
  }
  for (long long i_39 = 0; i_39 < 3; ++i_39) {
    s7[i_39] = pw[(0 + (i_39 + 35076))];
  }
  s19[0] = physics[(0 + 2)];
  s20[0] = physics[(0 + 3)];
  for (long long it_2 = 0; it_2 < 8; ++it_2) {
    double v20 = bar_x[((0 + (7 * it_2)) + 6)];
    s10[6] = (v20 + ((s17[0] * ((s0[((0 + (2 * it_2)) + 1)] * s19[0]) - v20)) / s20[0]));
    double v_25 = bar_x[((0 + (7 * it_2)) + 3)];
    double v_26 = bar_x[((0 + (7 * it_2)) + 4)];
    double v_27 = (v_26 - bar_x[((0 + (7 * it_2)) + 6)]);
    for (long long i_40 = 0; i_40 < 256; ++i_40) {
      double acc_6 = 0.0;
      int64_t v_24 = (i_40 * 6);
      for (long long r_6 = 0; r_6 < 6; ++r_6) {
        int64_t v17 = (r_6 < 3 ? r_6 : 3);
        acc_6 = (acc_6 + (s2[(v_24 + r_6)] * ((r_6 < 4) ? (((v17 < 1) ? v_25 : ((v17 < 2) ? v_27 : bar_x[((0 + (7 * it_2)) + ((int64_t)((v17 < 3) ? 5 : 6)))])) / s1[v17]) : s0[((0 + (2 * it_2)) + ((int64_t)((((r_6 + -4) > 0 ? (r_6 + -4) : 0) < 1) ? 1 : 0)))])));
      }
      s11[i_40] = acc_6;
    }
    for (long long i_41 = 0; i_41 < 128; ++i_41) {
      double acc_7 = 0.0;
      int64_t v_28 = (i_41 * 256);
      for (long long r_7 = 0; r_7 < 256; ++r_7) {
        double v18 = (s11[r_7] + s3[r_7]);
        acc_7 = (acc_7 + (s4[(v_28 + r_7)] * (0.5 * (v18 + sqrt(((v18 * v18) + 0.0001))))));
      }
      s12[i_41] = acc_7;
    }
    for (long long i_42 = 0; i_42 < 3; ++i_42) {
      double acc_8 = 0.0;
      int64_t v_29 = (i_42 * 128);
      for (long long r_8 = 0; r_8 < 128; ++r_8) {
        double v19 = (s12[r_8] + s5[r_8]);
        acc_8 = (acc_8 + (s6[(v_29 + r_8)] * (0.5 * (v19 + sqrt(((v19 * v19) + 0.0001))))));
      }
      s13[i_42] = (acc_8 + s7[i_42]);
    }
    int64_t v21 = (0 + (7 * it_2));
    double v22 = bar_x[(v21 + 6)];
    double v23 = s17[0];
    double v24 = bar_x[(v21 + 2)];
    double v25 = s18[0];
    double v26 = bar_x[(v21 + 5)];
    int64_t v27 = (0 + (0 * it_2));
    double v28 = physics[(v27 + 0)];
    double v29 = ((v_25 * sin((v_26 - v26))) / ((v28 + physics[(v27 + 1)]) * cos(v26)));
    double v30 = (v_25 * cos(v_26));
    double v31 = sin(v24);
    double v32 = ((v_25 * sin(v_26)) - (v28 * v29));
    double v33 = cos(v24);
    double v34 = (v24 + (s16[0] * v29));
    double v35 = sin(v34);
    double v36 = cos(v34);
    double v37 = (2.0 * ((v30 * v35) + (v32 * v36)));
    double v38 = (v24 + (v23 * v29));
    double v39 = sin(v38);
    double v40 = cos(v38);
    double v41 = (2.0 * ((v30 * v36) - (v32 * v35)));
    s10[5] = s13[2];
    s10[4] = (s13[1] + (v22 + ((v23 * ((s0[((0 + (2 * it_2)) + 1)] * s19[0]) - v22)) / s20[0])));
    s10[3] = s13[0];
    double v573 = (2.0 * v29);
    s10[2] = (v24 + (v25 * (((v29 + v573) + v573) + v29)));
    s10[1] = (bar_x[(v21 + 1)] + (v25 * (((((v30 * v31) + (v32 * v33)) + v37) + v37) + ((v30 * v39) + (v32 * v40)))));
    s10[0] = (bar_x[(v21 + 0)] + (v25 * (((((v30 * v33) - (v32 * v31)) + v41) + v41) + ((v30 * v40) - (v32 * v39)))));
    for (long long i_43 = 0; i_43 < 7; ++i_43) {
      s8[((it_2 * 7) + i_43)] = s10[(0 + i_43)];
    }
  }
  for (long long i_44 = 0; i_44 < 56; ++i_44) {
    s1[i_44] = s8[i_44];
  }
  for (long long i_45 = 0; i_45 < 32; ++i_45) {
    s2[i_45] = lam_g[(i_45 + 28)];
  }
  double v353 = physics[(0 + 0)];
  double v354 = (v353 + physics[(0 + 1)]);
  s16[0] = (physics[(0 + 6)] + 1.0);
  s17[0] = (physics[(0 + 7)] - 1.0);
  s18[0] = v353;
  s19[0] = v353;
  s20[0] = v354;
  s21[0] = v354;
  s22[0] = (physics[(0 + 4)] + 1.0);
  s23[0] = (physics[(0 + 5)] - 1.0);
  for (long long it_3 = 0; it_3 < 8; ++it_3) {
    for (long long i_46_start = 0; i_46_start <= 4 - SCALY_WIDTH_4_4_4_4; i_46_start += SCALY_WIDTH_4_4_4_4) {
      lanes_14(i_46_start, SCALY_WIDTH_4_4_4_4, s4);
    }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
    lanes_14(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, s4);
#endif
    for (long long i_47 = 0; i_47 < 3; ++i_47) {
      s4[((i_47 * 7) + 8)] = 0.0;
    }
    int64_t v42 = (0 + (4 * it_3));
    double v43 = s2[(v42 + 2)];
    double v44 = s1[((0 + (7 * it_3)) + 1)];
    double v45 = (v44 - s16[0]);
    double v46 = sqrt(((v45 * v45) + 1e-08));
    double v47 = (0.83550000000000002 * pow(v46, -0.16449999999999998));
    double v48 = (0.5 / v46);
    double v49 = (v48 * (2.0 * v45));
    double v50 = (v43 * (0.90110653451885392 * (v47 * v49)));
    double v51 = (v43 * (0.90110653451885392 * pow(v46, 0.83550000000000002)));
    double v52 = (v45 / v46);
    double v53 = ((1.0 - (v52 * v49)) / v46);
    double v54 = ((v43 * v52) * 0.90110653451885392);
    double v55 = ((v51 * v52) / v46);
    double v56 = ((v54 * v47) - v55);
    double v57 = (((((((((v43 * v53) * 0.90110653451885392) * v47) + (v54 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v46, -1.1644999999999999)) * v49)))) - ((((v50 * v52) + (v51 * v53)) - (v55 * v49)) / v46)) * v48) - (v56 * ((v48 * v49) / v46))) * v45) + (v56 * v48));
    double v58 = s2[(v42 + 3)];
    double v59 = (s17[0] - v44);
    double v60 = sqrt(((v59 * v59) + 1e-08));
    double v61 = (v58 * (0.90110653451885392 * pow(v60, 0.83550000000000002)));
    double v62 = (0.5 / v60);
    double v63 = (v62 * (2.0 * v59));
    double v64 = (0.83550000000000002 * pow(v60, -0.16449999999999998));
    double v65 = (v58 * (0.90110653451885392 * (v64 * v63)));
    double v66 = (v59 / v60);
    double v67 = ((-1.0 + (v66 * v63)) / v60);
    double v68 = ((v58 * v66) * 0.90110653451885392);
    double v69 = ((v61 * v66) / v60);
    double v70 = ((v68 * v64) - v69);
    double v71 = (((((((((v58 * v67) * 0.90110653451885392) * v64) - (v68 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v60, -1.1644999999999999)) * v63)))) - ((((v61 * v67) - (v65 * v66)) + (v69 * v63)) / v60)) * v62) + (v70 * ((v62 * v63) / v60))) * v59) - (v70 * v62));
    s4[1] = (((((v50 - ((v51 / v46) * v49)) / v46) + v57) + v57) - ((((((v61 / v60) * v63) - v65) / v60) + v71) + v71));
    int64_t v574 = (0 + (4 * it_3));
    double v_30 = (s2[(v574 + 2)] - s2[(v574 + 3)]);
    double v_31 = s1[((0 + (7 * it_3)) + 2)];
    double v_32 = sin(v_31);
    double v_33 = s2[((0 + (4 * it_3)) + 0)];
    double v_34 = s2[((0 + (4 * it_3)) + 1)];
    double v_35 = (v_33 - v_34);
    double v_36 = cos(v_31);
    for (long long i_48 = 0; i_48 < 4; ++i_48) {
      uint8_t v72 = k_4[i_48];
      double v73 = k_6[k_5[i_48]];
      s5[i_48] = (v72 ? ((v72 ? (v_30 * (v72 ? (-(v_32 * v73)) : 0.0)) : 0.0) - (v72 ? (v_35 * (v72 ? (v_36 * v73) : 0.0)) : 0.0)) : 0.0);
    }
    double v_37 = s18[0];
    double v_38 = (v_30 * v_36);
    double v_39 = (v_35 * v_32);
    double v_40 = (v_38 - v_39);
    double v_41 = s19[0];
    double v_42 = (v_40 * v_41);
    double v_43 = s20[0];
    double v_44 = s1[((0 + (7 * it_3)) + 5)];
    double v_45 = cos(v_44);
    double v_46 = (v_43 * v_45);
    double v_47 = (v_42 / v_46);
    double v_48 = s21[0];
    double v_49 = sin(v_44);
    for (long long i_49 = 0; i_49 < 4; ++i_49) {
      uint8_t v74 = k_7[i_49];
      uint8_t v75 = k_8[i_49];
      s6[i_49] = (v74 ? ((v74 ? ((k_4[i_49] ? (s5[i_49] * v_37) : 0.0) - (v75 ? (v_47 * (v75 ? (v_48 * (v75 ? (-(v_49 * k_6[k_9[i_49]])) : 0.0)) : 0.0)) : 0.0)) : 0.0) / v_46) : 0.0);
    }
    double v_50 = s1[((0 + (7 * it_3)) + 3)];
    double v_51 = s1[((0 + (7 * it_3)) + 4)];
    double v_52 = (v_51 - v_44);
    double v_53 = cos(v_52);
    double v_54 = (v_47 * v_50);
    double v_55 = sin(v_52);
    for (long long i_50 = 0; i_50 < 4; ++i_50) {
      uint8_t v76 = k_10[i_50];
      uint8_t v77 = k_13[i_50];
      s7[i_50] = ((v76 ? ((v76 ? ((k_7[i_50] ? (s6[i_50] * v_50) : 0.0) + (k_11[i_50] ? (v_47 * k_6[k_12[i_50]]) : 0.0)) : 0.0) * v_53) : 0.0) + (v77 ? (v_54 * (v77 ? (-(v_55 * k_15[k_14[i_50]])) : 0.0)) : 0.0));
    }
    s4[5] = (s7[0] - (((((s5[0] * v_37) * ((v_50 * v_55) / v_46)) / v_46) * v_48) * v_49));
    for (long long i_51 = 0; i_51 < 4; ++i_51) {
      s10[i_51] = (k_13[i_51] ? (v_53 * k_15[k_14[i_51]]) : 0.0);
    }
    for (long long i_52 = 0; i_52 < 4; ++i_52) {
      uint8_t v78 = k_16[i_52];
      uint8_t v79 = k_8[i_52];
      s11[i_52] = (v78 ? ((v78 ? ((v78 ? ((k_11[i_52] ? (k_6[k_12[i_52]] * v_55) : 0.0) + (k_13[i_52] ? (v_50 * s10[i_52]) : 0.0)) : 0.0) - (v79 ? (((v_50 * v_55) / v_46) * (v79 ? (v_48 * (v79 ? (-(v_49 * k_6[k_9[i_52]])) : 0.0)) : 0.0)) : 0.0)) : 0.0) / v_46) : 0.0);
    }
    for (long long i_53 = 0; i_53 < 2; ++i_53) {
      int64_t v80 = (i_53 + 1);
      s4[((i_53 * 7) + 12)] = (s7[v80] - ((((v_42 * s11[v80]) / v_46) * v_48) * v_49));
    }
    double v81 = s7[3];
    double v82 = s11[3];
    double v83 = ((v_50 * v_55) / v_46);
    double v84 = ((v_42 * v83) / v_46);
    double v85 = cos(v_51);
    double v86 = sin(v_51);
    double v87 = (v86 - (v_37 * s11[1]));
    double v88 = (v_50 * v86);
    double v89 = (v_50 * v85);
    double v90 = (v89 - (v_37 * s11[2]));
    double v91 = (v88 - (v_41 * v83));
    double v92 = s5[0];
    double v93 = ((v_40 * v_50) * v86);
    double v94 = (v_40 * v85);
    double v95 = ((v_30 * v_32) + (v_35 * v_36));
    s4[26] = (v81 - ((((((v_42 * v82) + (v84 * (v_48 * v_49))) / v_46) * v_48) * v_49) + ((v84 * v_43) * v_45)));
    s4[23] = (((v_35 * (v_37 * v82)) * v_36) + ((v_30 * (v_37 * v82)) * v_32));
    s4[9] = ((((v_30 * v85) - (v_35 * v87)) * v_36) - (((v_30 * v87) + (v_35 * v85)) * v_32));
    s4[16] = ((((-(v_30 * v88)) - (v_35 * v90)) * v_36) - (((v_30 * v90) - (v_35 * v88)) * v_32));
    s4[2] = ((-(((v_30 * v89) - (v_35 * v91)) * v_32)) - (((v_30 * v91) + (v_35 * v89)) * v_36));
    s4[25] = (-v81);
    s4[4] = ((((v92 * v_50) * v85) - s7[0]) - v93);
    s4[11] = ((v94 - s7[1]) - (v95 * v86));
    s4[18] = (((-v93) - s7[2]) - ((v95 * v_50) * v85));
    s4[10] = 0.0;
    s4[24] = (-((s6[3] * v_55) + (v_47 * s10[3])));
    s4[3] = (((v92 * v86) - (s6[0] * v_55)) + v94);
    s4[17] = ((v94 - (v_47 * s10[2])) - (v95 * v86));
    for (long long i_54 = 0; i_54 < 3; ++i_54) {
      s4[((i_54 * 7) + 7)] = 0.0;
    }
    double v96 = s1[((0 + (7 * it_3)) + 0)];
    double v97 = (v96 - s22[0]);
    double v98 = sqrt(((v97 * v97) + 1e-08));
    double v99 = (0.83550000000000002 * pow(v98, -0.16449999999999998));
    double v100 = (0.5 / v98);
    double v101 = (v100 * (2.0 * v97));
    double v102 = (v_33 * (0.90110653451885392 * (v99 * v101)));
    double v103 = (v_33 * (0.90110653451885392 * pow(v98, 0.83550000000000002)));
    double v104 = (v97 / v98);
    double v105 = ((1.0 - (v104 * v101)) / v98);
    double v106 = ((v_33 * v104) * 0.90110653451885392);
    double v107 = ((v103 * v104) / v98);
    double v108 = ((v106 * v99) - v107);
    double v109 = (((((((((v_33 * v105) * 0.90110653451885392) * v99) + (v106 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v98, -1.1644999999999999)) * v101)))) - ((((v102 * v104) + (v103 * v105)) - (v107 * v101)) / v98)) * v100) - (v108 * ((v100 * v101) / v98))) * v97) + (v108 * v100));
    double v110 = (s23[0] - v96);
    double v111 = sqrt(((v110 * v110) + 1e-08));
    double v112 = (v_34 * (0.90110653451885392 * pow(v111, 0.83550000000000002)));
    double v113 = (0.5 / v111);
    double v114 = (v113 * (2.0 * v110));
    double v115 = (0.83550000000000002 * pow(v111, -0.16449999999999998));
    double v116 = (v_34 * (0.90110653451885392 * (v115 * v114)));
    double v117 = (v110 / v111);
    double v118 = ((-1.0 + (v117 * v114)) / v111);
    double v119 = ((v_34 * v117) * 0.90110653451885392);
    double v120 = ((v112 * v117) / v111);
    double v121 = ((v119 * v115) - v120);
    double v122 = (((((((((v_34 * v118) * 0.90110653451885392) * v115) - (v119 * (0.83550000000000002 * ((-0.16449999999999998 * pow(v111, -1.1644999999999999)) * v114)))) - ((((v112 * v118) - (v116 * v117)) + (v120 * v114)) / v111)) * v113) + (v121 * ((v113 * v114) / v111))) * v110) - (v121 * v113));
    s4[0] = (((((v102 - ((v103 / v98) * v101)) / v98) + v109) + v109) - ((((((v112 / v111) * v114) - v116) / v111) + v122) + v122));
    for (long long i_55 = 0; i_55 < 28; ++i_55) {
      s3[((it_3 * 28) + i_55)] = s4[(0 + i_55)];
    }
  }
  for (long long i_56 = 0; i_56 < 196; ++i_56) {
    s4[i_56] = s8[k_17[i_56]];
  }
  for (long long i_57 = 0; i_57 < 196; ++i_57) {
    s5[i_57] = s8[k_18[i_57]];
  }
  for (long long i_58 = 0; i_58 < 28; ++i_58) {
    s6[i_58] = lam_g[i_58];
  }
  for (long long it_4_start = 0; it_4_start <= 28 - SCALY_WIDTH_1_1_2_8; it_4_start += SCALY_WIDTH_1_1_2_8) {
    lanes_15(it_4_start, SCALY_WIDTH_1_1_2_8, physics, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s30, s31, s32, s33, s34, s35, s36, s37, s38, s39, s4, s40, s41, s42, s43, s44, s45, s46, s47, s48, s49, s5, s50, s51, s52, s53, s54, s55, s56, s57, s58, s59, s6, s60, s61, s62, s63, s64, s65, s7, s8);
  }
#if (28 % SCALY_WIDTH_1_1_2_8) != 0
  lanes_15(28 - 28 % SCALY_WIDTH_1_1_2_8, 28 % SCALY_WIDTH_1_1_2_8, physics, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22, s23, s24, s25, s26, s27, s28, s29, s30, s31, s32, s33, s34, s35, s36, s37, s38, s39, s4, s40, s41, s42, s43, s44, s45, s46, s47, s48, s49, s5, s50, s51, s52, s53, s54, s55, s56, s57, s58, s59, s6, s60, s61, s62, s63, s64, s65, s7, s8);
#endif
  double v_255 = s9[101];
  double v_257 = s9[102];
  double v_258 = s9[108];
  for (long long i_140 = 0; i_140 < 16; ++i_140) {
    int64_t v_251 = (i_140 * 392);
    int64_t v_254 = (i_140 * 32);
    for (long long i_141 = 0; i_141 < 28; ++i_141) {
      int64_t v_252 = (i_141 * 14);
      int64_t v_253 = (v_251 + v_252);
      int64_t v_256 = (i_141 * 168);
      for (long long i_142 = 0; i_142 < 14; ++i_142) {
        int64_t v409 = (v_252 + i_142);
        int64_t v410 = (v_254 + k_29[v409]);
        int64_t v411 = (((v410 + -478) > 0 ? (v410 + -478) : 0) % 2);
        int64_t v412 = ((v410 + -36) > 0 ? (v410 + -36) : 0);
        int64_t v413 = ((v410 + -33) > 0 ? (v410 + -33) : 0);
        int64_t v414 = (v413 / 68);
        int64_t v415 = ((v413 % 68) % 3);
        int64_t v416 = ((v410 + -4) > 0 ? (v410 + -4) : 0);
        int64_t v417 = ((v410 + -2) > 0 ? (v410 + -2) : 0);
        int64_t v418 = ((v417 / 68) % 7);
        int64_t v419 = ((v417 % 68) % 2);
        int64_t v420 = ((((v410 + -1) > 0 ? (v410 + -1) : 0) / 68) % 7);
        int64_t v421 = (v_256 + i_142);
        int64_t v422 = (v_254 + k_30[v409]);
        int64_t v423 = ((v422 + -36) > 0 ? (v422 + -36) : 0);
        int64_t v424 = ((v422 + -33) > 0 ? (v422 + -33) : 0);
        int64_t v425 = (v424 / 68);
        int64_t v426 = ((v424 % 68) % 3);
        int64_t v427 = ((v422 + -4) > 0 ? (v422 + -4) : 0);
        int64_t v428 = ((((v422 + -2) > 0 ? (v422 + -2) : 0) / 68) % 7);
        int64_t v429 = ((((v422 + -1) > 0 ? (v422 + -1) : 0) / 68) % 7);
        int64_t v430 = (v_254 + k_31[v409]);
        int64_t v431 = (((v430 + -478) > 0 ? (v430 + -478) : 0) % 2);
        int64_t v432 = ((v430 + -36) > 0 ? (v430 + -36) : 0);
        int64_t v433 = ((v430 + -33) > 0 ? (v430 + -33) : 0);
        int64_t v434 = (v433 / 68);
        int64_t v435 = ((v433 % 68) % 3);
        int64_t v436 = ((v430 + -4) > 0 ? (v430 + -4) : 0);
        int64_t v437 = ((v430 + -2) > 0 ? (v430 + -2) : 0);
        int64_t v438 = ((v437 / 68) % 7);
        int64_t v439 = ((v437 % 68) % 2);
        int64_t v440 = ((((v430 + -1) > 0 ? (v430 + -1) : 0) / 68) % 7);
        int64_t v441 = (v_254 + k_32[v409]);
        int64_t v442 = (((v441 + -478) > 0 ? (v441 + -478) : 0) % 2);
        int64_t v443 = ((v441 + -36) > 0 ? (v441 + -36) : 0);
        int64_t v444 = ((v441 + -33) > 0 ? (v441 + -33) : 0);
        int64_t v445 = ((v444 / 68) % 7);
        int64_t v446 = ((v444 % 68) % 3);
        int64_t v447 = (v441 + -4);
        int64_t v448 = (v441 + -2);
        int64_t v449 = ((v448 / 68) % 7);
        int64_t v450 = ((v448 % 68) % 2);
        int64_t v451 = (((v441 + -1) / 68) % 7);
        int64_t v452 = (v_254 + k_33[v409]);
        int64_t v453 = ((v452 + -509) > 0 ? (v452 + -509) : 0);
        int64_t v454 = ((v452 + -36) > 0 ? (v452 + -36) : 0);
        int64_t v455 = ((v452 + -33) > 0 ? (v452 + -33) : 0);
        int64_t v456 = ((v455 / 68) % 7);
        int64_t v457 = ((v455 % 68) % 3);
        int64_t v458 = (v452 + -4);
        int64_t v459 = (((v452 + -2) / 68) % 7);
        int64_t v460 = (((v452 + -1) / 68) % 7);
        int64_t v461 = (v_254 + k_34[v409]);
        int64_t v462 = ((v461 + -509) > 0 ? (v461 + -509) : 0);
        int64_t v463 = (((v461 + -478) > 0 ? (v461 + -478) : 0) % 2);
        int64_t v464 = ((v461 + -36) > 0 ? (v461 + -36) : 0);
        int64_t v465 = ((v461 + -33) > 0 ? (v461 + -33) : 0);
        int64_t v466 = ((v465 / 68) % 7);
        int64_t v467 = ((v465 % 68) % 3);
        int64_t v468 = (v461 + -4);
        int64_t v469 = (v461 + -2);
        int64_t v470 = ((v469 / 68) % 7);
        int64_t v471 = ((v469 % 68) % 2);
        int64_t v472 = (((v461 + -1) / 68) % 7);
        s8[(v_253 + i_142)] = ((((((((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v410)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v410)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v410) ? 0.0 : ((((int64_t)(((uint64_t)(v411)) + ((uint64_t)(478)))) == v410) ? s9[(v411 + 102)] : ((477 == v410) ? v_255 : ((476 == v410) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v412 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v412 % 68) % 32))))))) + ((uint64_t)(36)))) == v410) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v414)) * ((uint64_t)(68)))))) + ((uint64_t)(v415)))))) + ((uint64_t)(33)))) == v410) ? s9[(((v414 * 14) + v415) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v416 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v416 % 68) % 29))))))) + ((uint64_t)(4)))) == v410) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v418)) * ((uint64_t)(68)))))) + ((uint64_t)(v419)))))) + ((uint64_t)(2)))) == v410) ? s9[(((v418 * 14) + v419) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v420)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v410) ? s9[((v420 * 14) + 3)] : 0.0))))))))) * s7[(v421 + 42)]) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v422)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v422)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v422) ? 0.0 : ((478 == v422) ? v_257 : ((477 == v422) ? v_255 : ((476 == v422) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v423 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v423 % 68) % 32))))))) + ((uint64_t)(36)))) == v422) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v425)) * ((uint64_t)(68)))))) + ((uint64_t)(v426)))))) + ((uint64_t)(33)))) == v422) ? s9[(((v425 * 14) + v426) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v427 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v427 % 68) % 29))))))) + ((uint64_t)(4)))) == v422) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v428)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v422) ? s9[((v428 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v429)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v422) ? s9[((v429 * 14) + 3)] : 0.0))))))))) * s7[(v421 + 56)])) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v430)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v430)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v430) ? 0.0 : ((((int64_t)(((uint64_t)(v431)) + ((uint64_t)(478)))) == v430) ? s9[(v431 + 102)] : ((477 == v430) ? v_255 : ((476 == v430) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v432 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v432 % 68) % 32))))))) + ((uint64_t)(36)))) == v430) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v434)) * ((uint64_t)(68)))))) + ((uint64_t)(v435)))))) + ((uint64_t)(33)))) == v430) ? s9[(((v434 * 14) + v435) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v436 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v436 % 68) % 29))))))) + ((uint64_t)(4)))) == v430) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v438)) * ((uint64_t)(68)))))) + ((uint64_t)(v439)))))) + ((uint64_t)(2)))) == v430) ? s9[(((v438 * 14) + v439) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v440)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v430) ? s9[((v440 * 14) + 3)] : 0.0))))))))) * s7[(v421 + 70)])) + (((509 == v441) ? v_258 : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v441)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v441)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v441) ? 0.0 : ((((int64_t)(((uint64_t)(v442)) + ((uint64_t)(478)))) == v441) ? s9[(v442 + 102)] : ((477 == v441) ? v_255 : ((476 == v441) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v443 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v443 % 68) % 32))))))) + ((uint64_t)(36)))) == v441) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v445)) * ((uint64_t)(68)))))) + ((uint64_t)(v446)))))) + ((uint64_t)(33)))) == v441) ? s9[(((v445 * 14) + v446) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v447 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v447 % 68) % 29))))))) + ((uint64_t)(4)))) == v441) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v449)) * ((uint64_t)(68)))))) + ((uint64_t)(v450)))))) + ((uint64_t)(2)))) == v441) ? s9[(((v449 * 14) + v450) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v451)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v441) ? s9[((v451 * 14) + 3)] : 0.0)))))))))) * s7[(v421 + 126)])) + (((((int64_t)(((uint64_t)(v453)) + ((uint64_t)(509)))) == v452) ? s9[(v453 + 108)] : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v452)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v452)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v452) ? 0.0 : ((478 == v452) ? v_257 : ((477 == v452) ? v_255 : ((476 == v452) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v454 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v454 % 68) % 32))))))) + ((uint64_t)(36)))) == v452) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v456)) * ((uint64_t)(68)))))) + ((uint64_t)(v457)))))) + ((uint64_t)(33)))) == v452) ? s9[(((v456 * 14) + v457) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v458 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v458 % 68) % 29))))))) + ((uint64_t)(4)))) == v452) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v459)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v452) ? s9[((v459 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v460)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v452) ? s9[((v460 * 14) + 3)] : 0.0)))))))))) * s7[(v421 + 140)])) + (((((int64_t)(((uint64_t)(v462)) + ((uint64_t)(509)))) == v461) ? s9[(v462 + 108)] : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v461)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v461)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v461) ? 0.0 : ((((int64_t)(((uint64_t)(v463)) + ((uint64_t)(478)))) == v461) ? s9[(v463 + 102)] : ((477 == v461) ? v_255 : ((476 == v461) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v464 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v464 % 68) % 32))))))) + ((uint64_t)(36)))) == v461) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v466)) * ((uint64_t)(68)))))) + ((uint64_t)(v467)))))) + ((uint64_t)(33)))) == v461) ? s9[(((v466 * 14) + v467) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v468 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v468 % 68) % 29))))))) + ((uint64_t)(4)))) == v461) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v470)) * ((uint64_t)(68)))))) + ((uint64_t)(v471)))))) + ((uint64_t)(2)))) == v461) ? s9[(((v470 * 14) + v471) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v472)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v461) ? s9[((v472 * 14) + 3)] : 0.0)))))))))) * s7[(v421 + 154)]));
      }
    }
  }
  for (long long i_143 = 0; i_143 < 16; ++i_143) {
    int64_t v_259 = (i_143 * 56);
    int64_t v_260 = (i_143 * 32);
    int64_t v_261 = (i_143 * 392);
    for (long long i_144 = 0; i_144 < 4; ++i_144) {
      double acc_9 = 0.0;
      int64_t v_262 = (v_261 + i_144);
      for (long long r_9 = 0; r_9 < 7; ++r_9) {
        acc_9 = (acc_9 + s8[((v_262 + (r_9 * 14)) + 3)]);
      }
      int64_t v473 = (v_260 + k_35[i_144]);
      int64_t v474 = (((v473 + -478) > 0 ? (v473 + -478) : 0) % 2);
      int64_t v475 = ((v473 + -36) > 0 ? (v473 + -36) : 0);
      int64_t v476 = ((v473 + -33) > 0 ? (v473 + -33) : 0);
      int64_t v477 = (v476 / 68);
      int64_t v478 = ((v476 % 68) % 3);
      int64_t v479 = ((v473 + -4) > 0 ? (v473 + -4) : 0);
      int64_t v480 = ((v473 + -2) > 0 ? (v473 + -2) : 0);
      int64_t v481 = ((v480 / 68) % 7);
      int64_t v482 = ((v480 % 68) % 2);
      int64_t v483 = ((((v473 + -1) > 0 ? (v473 + -1) : 0) / 68) % 7);
      int64_t v484 = (v_260 + k_36[i_144]);
      int64_t v485 = ((v484 + -36) > 0 ? (v484 + -36) : 0);
      int64_t v486 = ((v484 + -33) > 0 ? (v484 + -33) : 0);
      int64_t v487 = (v486 / 68);
      int64_t v488 = ((v486 % 68) % 3);
      int64_t v489 = ((v484 + -4) > 0 ? (v484 + -4) : 0);
      int64_t v490 = ((((v484 + -2) > 0 ? (v484 + -2) : 0) / 68) % 7);
      int64_t v491 = ((((v484 + -1) > 0 ? (v484 + -1) : 0) / 68) % 7);
      int64_t v492 = (v_260 + k_37[i_144]);
      int64_t v493 = (((v492 + -478) > 0 ? (v492 + -478) : 0) % 2);
      int64_t v494 = ((v492 + -36) > 0 ? (v492 + -36) : 0);
      int64_t v495 = ((v492 + -33) > 0 ? (v492 + -33) : 0);
      int64_t v496 = (v495 / 68);
      int64_t v497 = ((v495 % 68) % 3);
      int64_t v498 = ((v492 + -4) > 0 ? (v492 + -4) : 0);
      int64_t v499 = ((v492 + -2) > 0 ? (v492 + -2) : 0);
      int64_t v500 = ((v499 / 68) % 7);
      int64_t v501 = ((v499 % 68) % 2);
      int64_t v502 = ((((v492 + -1) > 0 ? (v492 + -1) : 0) / 68) % 7);
      s7[((v_259 + i_144) + 3)] = ((((((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v473)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v473)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v473) ? 0.0 : ((((int64_t)(((uint64_t)(v474)) + ((uint64_t)(478)))) == v473) ? s9[(v474 + 102)] : ((477 == v473) ? v_255 : ((476 == v473) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v475 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v475 % 68) % 32))))))) + ((uint64_t)(36)))) == v473) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v477)) * ((uint64_t)(68)))))) + ((uint64_t)(v478)))))) + ((uint64_t)(33)))) == v473) ? s9[(((v477 * 14) + v478) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v479 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v479 % 68) % 29))))))) + ((uint64_t)(4)))) == v473) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v481)) * ((uint64_t)(68)))))) + ((uint64_t)(v482)))))) + ((uint64_t)(2)))) == v473) ? s9[(((v481 * 14) + v482) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v483)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v473) ? s9[((v483 * 14) + 3)] : 0.0))))))))) * s3[(i_144 + 10)]) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v484)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v484)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v484) ? 0.0 : ((478 == v484) ? v_257 : ((477 == v484) ? v_255 : ((476 == v484) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v485 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v485 % 68) % 32))))))) + ((uint64_t)(36)))) == v484) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v487)) * ((uint64_t)(68)))))) + ((uint64_t)(v488)))))) + ((uint64_t)(33)))) == v484) ? s9[(((v487 * 14) + v488) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v489 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v489 % 68) % 29))))))) + ((uint64_t)(4)))) == v484) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v490)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v484) ? s9[((v490 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v491)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v484) ? s9[((v491 * 14) + 3)] : 0.0))))))))) * s3[(i_144 + 17)])) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v492)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v492)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v492) ? 0.0 : ((((int64_t)(((uint64_t)(v493)) + ((uint64_t)(478)))) == v492) ? s9[(v493 + 102)] : ((477 == v492) ? v_255 : ((476 == v492) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v494 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v494 % 68) % 32))))))) + ((uint64_t)(36)))) == v492) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v496)) * ((uint64_t)(68)))))) + ((uint64_t)(v497)))))) + ((uint64_t)(33)))) == v492) ? s9[(((v496 * 14) + v497) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v498 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v498 % 68) % 29))))))) + ((uint64_t)(4)))) == v492) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v500)) * ((uint64_t)(68)))))) + ((uint64_t)(v501)))))) + ((uint64_t)(2)))) == v492) ? s9[(((v500 * 14) + v501) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v502)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v492) ? s9[((v502 * 14) + 3)] : 0.0))))))))) * s3[(i_144 + 24)])) + (0.0 + acc_9));
    }
  }
  for (long long i_145 = 0; i_145 < 16; ++i_145) {
    int64_t v_263 = (i_145 * 56);
    int64_t v_266 = (i_145 * 32);
    int64_t v_270 = (i_145 * 42);
    for (long long i_146 = 0; i_146 < 6; ++i_146) {
      int64_t v_264 = (i_146 * 7);
      int64_t v_265 = (v_263 + v_264);
      int64_t v_267 = (i_146 * 4);
      int64_t v_268 = (v_266 + v_267);
      int64_t v_269 = (i_146 * 28);
      int64_t v_271 = (v_270 + v_264);
      for (long long i_147 = 0; i_147 < 7; ++i_147) {
        double acc_10 = 0.0;
        for (long long r_10 = k_41[(v_271 + i_147)]; r_10 < k_41[((v_271 + i_147) + 1)]; ++r_10) {
          int64_t v188 = k_42[(r_10 % 147)];
          acc_10 = (acc_10 + s8[(((((r_10 / 147) * 392) + ((v188 / 7) * 14)) + (v188 % 7)) + 7)]);
        }
        double acc_11 = 0.0;
        for (long long r_11 = k_43[(v_271 + i_147)]; r_11 < k_43[((v_271 + i_147) + 1)]; ++r_11) {
          int64_t v189 = k_44[((r_11 % 147) + 28)];
          acc_11 = (acc_11 + s8[((((r_11 / 147) * 392) + ((v189 / 7) * 14)) + (v189 % 7))]);
        }
        int64_t v503 = (v_268 + k_38[i_147]);
        int64_t v504 = (((v503 + -478) > 0 ? (v503 + -478) : 0) % 2);
        int64_t v505 = ((v503 + -36) > 0 ? (v503 + -36) : 0);
        int64_t v506 = ((v503 + -33) > 0 ? (v503 + -33) : 0);
        int64_t v507 = (v506 / 68);
        int64_t v508 = ((v506 % 68) % 3);
        int64_t v509 = (v503 + -4);
        int64_t v510 = (v503 + -2);
        int64_t v511 = ((v510 / 68) % 7);
        int64_t v512 = ((v510 % 68) % 2);
        int64_t v513 = (((v503 + -1) / 68) % 7);
        int64_t v514 = (v_269 + i_147);
        int64_t v515 = (v_268 + k_39[i_147]);
        int64_t v516 = ((v515 + -36) > 0 ? (v515 + -36) : 0);
        int64_t v517 = ((v515 + -33) > 0 ? (v515 + -33) : 0);
        int64_t v518 = (v517 / 68);
        int64_t v519 = ((v517 % 68) % 3);
        int64_t v520 = (v515 + -4);
        int64_t v521 = (((v515 + -2) / 68) % 7);
        int64_t v522 = (((v515 + -1) / 68) % 7);
        int64_t v523 = (v_268 + k_40[i_147]);
        int64_t v524 = (((v523 + -478) > 0 ? (v523 + -478) : 0) % 2);
        int64_t v525 = ((v523 + -36) > 0 ? (v523 + -36) : 0);
        int64_t v526 = ((v523 + -33) > 0 ? (v523 + -33) : 0);
        int64_t v527 = (v526 / 68);
        int64_t v528 = ((v526 % 68) % 3);
        int64_t v529 = (v523 + -4);
        int64_t v530 = (v523 + -2);
        int64_t v531 = ((v530 / 68) % 7);
        int64_t v532 = ((v530 % 68) % 2);
        int64_t v533 = (((v523 + -1) / 68) % 7);
        s7[((v_265 + i_147) + 7)] = ((((((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v503)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v503)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v503) ? 0.0 : ((((int64_t)(((uint64_t)(v504)) + ((uint64_t)(478)))) == v503) ? s9[(v504 + 102)] : ((477 == v503) ? v_255 : ((476 == v503) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v505 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v505 % 68) % 32))))))) + ((uint64_t)(36)))) == v503) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v507)) * ((uint64_t)(68)))))) + ((uint64_t)(v508)))))) + ((uint64_t)(33)))) == v503) ? s9[(((v507 * 14) + v508) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v509 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v509 % 68) % 29))))))) + ((uint64_t)(4)))) == v503) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v511)) * ((uint64_t)(68)))))) + ((uint64_t)(v512)))))) + ((uint64_t)(2)))) == v503) ? s9[(((v511 * 14) + v512) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v513)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v503) ? s9[((v513 * 14) + 3)] : 0.0))))))))) * s3[(v514 + 35)]) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v515)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v515)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v515) ? 0.0 : ((478 == v515) ? v_257 : ((477 == v515) ? v_255 : ((476 == v515) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v516 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v516 % 68) % 32))))))) + ((uint64_t)(36)))) == v515) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v518)) * ((uint64_t)(68)))))) + ((uint64_t)(v519)))))) + ((uint64_t)(33)))) == v515) ? s9[(((v518 * 14) + v519) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v520 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v520 % 68) % 29))))))) + ((uint64_t)(4)))) == v515) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v521)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v515) ? s9[((v521 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v522)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v515) ? s9[((v522 * 14) + 3)] : 0.0))))))))) * s3[(v514 + 42)])) + (((((int64_t)(((uint64_t)((((int64_t)(((uint64_t)(v523)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v523)) + ((uint64_t)(-480)))) : 0))) + ((uint64_t)(480)))) == v523) ? 0.0 : ((((int64_t)(((uint64_t)(v524)) + ((uint64_t)(478)))) == v523) ? s9[(v524 + 102)] : ((477 == v523) ? v_255 : ((476 == v523) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v525 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v525 % 68) % 32))))))) + ((uint64_t)(36)))) == v523) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v527)) * ((uint64_t)(68)))))) + ((uint64_t)(v528)))))) + ((uint64_t)(33)))) == v523) ? s9[(((v527 * 14) + v528) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v529 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v529 % 68) % 29))))))) + ((uint64_t)(4)))) == v523) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v531)) * ((uint64_t)(68)))))) + ((uint64_t)(v532)))))) + ((uint64_t)(2)))) == v523) ? s9[(((v531 * 14) + v532) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v533)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v523) ? s9[((v533 * 14) + 3)] : 0.0))))))))) * s3[(v514 + 49)])) + (acc_10 + acc_11));
      }
    }
  }
  for (long long i_148 = 0; i_148 < 16; ++i_148) {
    int64_t v_272 = (i_148 * 56);
    int64_t v_273 = (i_148 * 32);
    int64_t v_274 = (i_148 * 392);
    for (long long i_149 = 0; i_149 < 6; ++i_149) {
      double acc_12 = 0.0;
      int64_t v_275 = (v_274 + i_149);
      for (long long r_12 = 0; r_12 < 7; ++r_12) {
        acc_12 = (acc_12 + s8[((v_275 + (((i_149 + k_48[r_12]) / 7) * 14)) + 7)]);
      }
      int64_t v534 = (v_273 + k_45[i_149]);
      int64_t v535 = (((v534 + -478) > 0 ? (v534 + -478) : 0) % 2);
      int64_t v536 = ((v534 + -36) > 0 ? (v534 + -36) : 0);
      int64_t v537 = ((v534 + -33) > 0 ? (v534 + -33) : 0);
      int64_t v538 = ((v537 / 68) % 7);
      int64_t v539 = ((v537 % 68) % 3);
      int64_t v540 = (v534 + -4);
      int64_t v541 = (v534 + -2);
      int64_t v542 = ((v541 / 68) % 7);
      int64_t v543 = ((v541 % 68) % 2);
      int64_t v544 = (((v534 + -1) / 68) % 7);
      int64_t v545 = (v_273 + k_46[i_149]);
      int64_t v546 = ((v545 + -509) > 0 ? (v545 + -509) : 0);
      int64_t v547 = ((v545 + -36) > 0 ? (v545 + -36) : 0);
      int64_t v548 = ((v545 + -33) > 0 ? (v545 + -33) : 0);
      int64_t v549 = ((v548 / 68) % 7);
      int64_t v550 = ((v548 % 68) % 3);
      int64_t v551 = (v545 + -4);
      int64_t v552 = (((v545 + -2) / 68) % 7);
      int64_t v553 = (((v545 + -1) / 68) % 7);
      int64_t v554 = (v_273 + k_47[i_149]);
      int64_t v555 = ((v554 + -509) > 0 ? (v554 + -509) : 0);
      int64_t v556 = (((v554 + -478) > 0 ? (v554 + -478) : 0) % 2);
      int64_t v557 = ((v554 + -36) > 0 ? (v554 + -36) : 0);
      int64_t v558 = ((v554 + -33) > 0 ? (v554 + -33) : 0);
      int64_t v559 = ((v558 / 68) % 7);
      int64_t v560 = ((v558 % 68) % 3);
      int64_t v561 = (v554 + -4);
      int64_t v562 = (v554 + -2);
      int64_t v563 = ((v562 / 68) % 7);
      int64_t v564 = ((v562 % 68) % 2);
      int64_t v565 = (((v554 + -1) / 68) % 7);
      s7[((v_272 + i_149) + 49)] = ((((((509 == v534) ? v_258 : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v534)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v534)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v534) ? 0.0 : ((((int64_t)(((uint64_t)(v535)) + ((uint64_t)(478)))) == v534) ? s9[(v535 + 102)] : ((477 == v534) ? v_255 : ((476 == v534) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v536 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v536 % 68) % 32))))))) + ((uint64_t)(36)))) == v534) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v538)) * ((uint64_t)(68)))))) + ((uint64_t)(v539)))))) + ((uint64_t)(33)))) == v534) ? s9[(((v538 * 14) + v539) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v540 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v540 % 68) % 29))))))) + ((uint64_t)(4)))) == v534) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v542)) * ((uint64_t)(68)))))) + ((uint64_t)(v543)))))) + ((uint64_t)(2)))) == v534) ? s9[(((v542 * 14) + v543) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v544)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v534) ? s9[((v544 * 14) + 3)] : 0.0)))))))))) * s3[(i_149 + 203)]) + (((((int64_t)(((uint64_t)(v546)) + ((uint64_t)(509)))) == v545) ? s9[(v546 + 108)] : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v545)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v545)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v545) ? 0.0 : ((478 == v545) ? v_257 : ((477 == v545) ? v_255 : ((476 == v545) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v547 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v547 % 68) % 32))))))) + ((uint64_t)(36)))) == v545) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v549)) * ((uint64_t)(68)))))) + ((uint64_t)(v550)))))) + ((uint64_t)(33)))) == v545) ? s9[(((v549 * 14) + v550) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v551 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v551 % 68) % 29))))))) + ((uint64_t)(4)))) == v545) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v552)) * ((uint64_t)(68)))))) + ((uint64_t)(2)))) == v545) ? s9[((v552 * 14) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v553)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v545) ? s9[((v553 * 14) + 3)] : 0.0)))))))))) * s3[(i_149 + 210)])) + (((((int64_t)(((uint64_t)(v555)) + ((uint64_t)(509)))) == v554) ? s9[(v555 + 108)] : ((((int64_t)(((uint64_t)(((((int64_t)(((uint64_t)(v554)) + ((uint64_t)(-480)))) > 0 ? ((int64_t)(((uint64_t)(v554)) + ((uint64_t)(-480)))) : 0) % 29))) + ((uint64_t)(480)))) == v554) ? 0.0 : ((((int64_t)(((uint64_t)(v556)) + ((uint64_t)(478)))) == v554) ? s9[(v556 + 102)] : ((477 == v554) ? v_255 : ((476 == v554) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)((v557 / 68))) * ((uint64_t)(68)))))) + ((uint64_t)(((v557 % 68) % 32))))))) + ((uint64_t)(36)))) == v554) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v559)) * ((uint64_t)(68)))))) + ((uint64_t)(v560)))))) + ((uint64_t)(33)))) == v554) ? s9[(((v559 * 14) + v560) + 10)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((v561 / 68) % 7))) * ((uint64_t)(68)))))) + ((uint64_t)(((v561 % 68) % 29))))))) + ((uint64_t)(4)))) == v554) ? 0.0 : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v563)) * ((uint64_t)(68)))))) + ((uint64_t)(v564)))))) + ((uint64_t)(2)))) == v554) ? s9[(((v563 * 14) + v564) + 4)] : ((((int64_t)(((uint64_t)(((int64_t)(((uint64_t)(v565)) * ((uint64_t)(68)))))) + ((uint64_t)(1)))) == v554) ? s9[((v565 * 14) + 3)] : 0.0)))))))))) * s3[(i_149 + 217)])) + (acc_12 + 0.0));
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
  for (long long i_152 = 0; i_152 < 56; ++i_152) {
    double acc_13 = 0.0;
    for (long long r_13 = k_50[i_152]; r_13 < k_50[(i_152 + 1)]; ++r_13) {
      acc_13 = (acc_13 + s1[k_51[r_13]]);
    }
    double acc_14 = 0.0;
    for (long long r_14 = k_53[i_152]; r_14 < k_53[(i_152 + 1)]; ++r_14) {
      acc_14 = (acc_14 + s1[k_54[r_14]]);
    }
    s2[i_152] = (s3[i_152] + ((k_49[i_152] ? acc_13 : 0.0) + (k_52[i_152] ? acc_14 : 0.0)));
  }
  for (long long i_153 = 0; i_153 < 3; ++i_153) {
    int64_t v_276 = (i_153 * 128);
    for (long long i_154_start = 0; i_154_start <= 128 - SCALY_WIDTH_8_8_8_8; i_154_start += SCALY_WIDTH_8_8_8_8) {
      lanes_18(i_154_start, SCALY_WIDTH_8_8_8_8, pw, s1, v_276);
    }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_18(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s1, v_276);
#endif
  }
  for (long long i_155_start = 0; i_155_start <= 4 - SCALY_WIDTH_4_4_4_4; i_155_start += SCALY_WIDTH_4_4_4_4) {
    lanes_19(i_155_start, SCALY_WIDTH_4_4_4_4, pw, s3);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_19(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, pw, s3);
#endif
  for (long long i_156 = 0; i_156 < 256; ++i_156) {
    int64_t v_277 = (i_156 * 6);
    for (long long i_157_start = 0; i_157_start <= 6 - SCALY_WIDTH_8_8_8_8; i_157_start += SCALY_WIDTH_8_8_8_8) {
      lanes_20(i_157_start, SCALY_WIDTH_8_8_8_8, pw, s4, v_277);
    }
#if (6 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_20(6 - 6 % SCALY_WIDTH_8_8_8_8, 6 % SCALY_WIDTH_8_8_8_8, pw, s4, v_277);
#endif
  }
  for (long long i_158_start = 0; i_158_start <= 256 - SCALY_WIDTH_8_8_8_8; i_158_start += SCALY_WIDTH_8_8_8_8) {
    lanes_21(i_158_start, SCALY_WIDTH_8_8_8_8, pw, s5);
  }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_21(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s5);
#endif
  for (long long i_159 = 0; i_159 < 128; ++i_159) {
    int64_t v_278 = (i_159 * 256);
    for (long long i_160_start = 0; i_160_start <= 256 - SCALY_WIDTH_8_8_8_8; i_160_start += SCALY_WIDTH_8_8_8_8) {
      lanes_22(i_160_start, SCALY_WIDTH_8_8_8_8, pw, s6, v_278);
    }
#if (256 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_22(256 - 256 % SCALY_WIDTH_8_8_8_8, 256 % SCALY_WIDTH_8_8_8_8, pw, s6, v_278);
#endif
  }
  for (long long i_161_start = 0; i_161_start <= 128 - SCALY_WIDTH_8_8_8_8; i_161_start += SCALY_WIDTH_8_8_8_8) {
    lanes_23(i_161_start, SCALY_WIDTH_8_8_8_8, pw, s8);
  }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
  lanes_23(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, pw, s8);
#endif
  for (long long i_162 = 0; i_162 < 2; ++i_162) {
    int64_t v_279 = (i_162 * 256);
    for (long long i_163 = 0; i_163 < 256; ++i_163) {
      double acc_15 = 0.0;
      int64_t v_280 = (i_163 * 6);
      for (long long r_15 = 0; r_15 < 6; ++r_15) {
        acc_15 = (acc_15 + (pw[(0 + ((v_280 + r_15) + 4))] * k_57[(k_55[r_15] + (i_162 * k_56[r_15]))]));
      }
      s9[(v_279 + i_163)] = acc_15;
    }
  }
  for (long long i_164_start = 0; i_164_start <= 4 - SCALY_WIDTH_4_4_4_4; i_164_start += SCALY_WIDTH_4_4_4_4) {
    lanes_24(i_164_start, SCALY_WIDTH_4_4_4_4, k_57, k_58, pw, s10);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_24(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, k_57, k_58, pw, s10);
#endif
  double v_283 = physics[(0 + 3)];
  double v_284 = dt[(0 + 0)];
  double v_285 = physics[(0 + 2)];
  for (long long i_166_start = 0; i_166_start <= 4 - SCALY_WIDTH_4_4_4_4; i_166_start += SCALY_WIDTH_4_4_4_4) {
    lanes_25(i_166_start, SCALY_WIDTH_4_4_4_4, k_57, s11, v_283, v_284, v_285);
  }
#if (4 % SCALY_WIDTH_4_4_4_4) != 0
  lanes_25(4 - 4 % SCALY_WIDTH_4_4_4_4, 4 % SCALY_WIDTH_4_4_4_4, k_57, s11, v_283, v_284, v_285);
#endif
  for (long long it_7 = 0; it_7 < 8; ++it_7) {
    double v_287 = bar_x[((0 + (7 * it_7)) + 3)];
    double v_288 = bar_x[((0 + (7 * it_7)) + 4)];
    double v_289 = bar_x[((0 + (7 * it_7)) + 6)];
    double v_290 = (v_288 - v_289);
    for (long long i_167 = 0; i_167 < 256; ++i_167) {
      double acc_17 = 0.0;
      int64_t v_286 = (i_167 * 6);
      for (long long r_17 = 0; r_17 < 6; ++r_17) {
        int64_t v327 = (r_17 < 3 ? r_17 : 3);
        acc_17 = (acc_17 + (s4[(v_286 + r_17)] * ((r_17 < 4) ? (((v327 < 1) ? v_287 : ((v327 < 2) ? v_290 : bar_x[((0 + (7 * it_7)) + ((int64_t)((v327 < 3) ? 5 : 6)))])) / s3[v327]) : s0[((0 + (2 * it_7)) + ((int64_t)((((r_17 + -4) > 0 ? (r_17 + -4) : 0) < 1) ? 1 : 0)))])));
      }
      s14[i_167] = (acc_17 + s5[i_167]);
    }
    for (long long i_168 = 0; i_168 < 256; ++i_168) {
      double v345 = s14[i_168];
      s15[i_168] = sqrt(((v345 * v345) + 0.0001));
    }
    for (long long i_169 = 0; i_169 < 128; ++i_169) {
      double acc_18 = 0.0;
      int64_t v_291 = (i_169 * 256);
      for (long long r_18 = 0; r_18 < 256; ++r_18) {
        acc_18 = (acc_18 + (s6[(v_291 + r_18)] * (0.5 * (s14[r_18] + s15[r_18]))));
      }
      s16[i_169] = (acc_18 + s8[i_169]);
    }
    for (long long i_170 = 0; i_170 < 128; ++i_170) {
      double v346 = s16[i_170];
      s17[i_170] = sqrt(((v346 * v346) + 0.0001));
    }
    for (long long i_171 = 0; i_171 < 128; ++i_171) {
      s18[i_171] = (0.5 / s17[i_171]);
    }
    for (long long i_172 = 0; i_172 < 4; ++i_172) {
      int64_t v_292 = (i_172 * 256);
      int64_t v_293 = (i_172 * 128);
      for (long long i_173 = 0; i_173 < 256; ++i_173) {
        double acc_19 = 0.0;
        for (long long r_19 = 0; r_19 < 128; ++r_19) {
          double v328 = s10[(r_19 + v_293)];
          double v329 = ((v328 * s18[r_19]) * s16[r_19]);
          acc_19 = (acc_19 + (((v328 + v329) + v329) * s6[(i_173 + (r_19 * 256))]));
        }
        s19[(i_173 + v_292)] = acc_19;
      }
    }
    for (long long i_174 = 0; i_174 < 256; ++i_174) {
      s20[i_174] = (0.5 / s15[i_174]);
    }
    for (long long i_175 = 0; i_175 < 4; ++i_175) {
      int64_t v_294 = (i_175 * 2);
      int64_t v_295 = (i_175 * 256);
      for (long long i_176 = 0; i_176 < 2; ++i_176) {
        double acc_20 = 0.0;
        for (long long r_20 = 0; r_20 < 256; ++r_20) {
          double v330 = (s19[(r_20 + v_295)] * 0.5);
          double v331 = ((v330 * s20[r_20]) * s14[r_20]);
          acc_20 = (acc_20 + (((v330 + v331) + v331) * s4[(((r_20 * 6) + i_176) + 4)]));
        }
        s21[(v_294 + i_176)] = acc_20;
      }
    }
    for (long long i_177 = 0; i_177 < 4; ++i_177) {
      int64_t v347 = (i_177 * 2);
      s13[(v347 + 4)] = s21[(v347 + 1)];
    }
    for (long long i_178 = 0; i_178 < 4; ++i_178) {
      int64_t v348 = (i_178 * 2);
      s13[(v348 + 5)] = (s11[i_178] + s21[v348]);
    }
    for (long long i_179_start = 0; i_179_start <= 128 - SCALY_WIDTH_8_8_8_8; i_179_start += SCALY_WIDTH_8_8_8_8) {
      lanes_26(i_179_start, SCALY_WIDTH_8_8_8_8, s1, s2, s22, it_7);
    }
#if (128 % SCALY_WIDTH_8_8_8_8) != 0
    lanes_26(128 - 128 % SCALY_WIDTH_8_8_8_8, 128 % SCALY_WIDTH_8_8_8_8, s1, s2, s22, it_7);
#endif
    for (long long i_180 = 0; i_180 < 2; ++i_180) {
      int64_t v_296 = (i_180 * 256);
      for (long long i_181 = 0; i_181 < 256; ++i_181) {
        int64_t v349 = (v_296 + i_181);
        s23[v349] = (s20[i_181] * ((2.0 * s14[i_181]) * s9[v349]));
      }
    }
    for (long long i_182 = 0; i_182 < 2; ++i_182) {
      int64_t v_297 = (i_182 * 128);
      int64_t v_299 = (i_182 * 256);
      for (long long i_183 = 0; i_183 < 128; ++i_183) {
        double acc_22 = 0.0;
        int64_t v_298 = (i_183 * 256);
        for (long long r_22 = 0; r_22 < 256; ++r_22) {
          int64_t v333 = (r_22 + v_299);
          acc_22 = (acc_22 + (s6[(v_298 + r_22)] * (0.5 * (s9[v333] + s23[v333]))));
        }
        s24[(i_183 + v_297)] = acc_22;
      }
    }
    for (long long i_184 = 0; i_184 < 2; ++i_184) {
      int64_t v_300 = (i_184 * 256);
      int64_t v_301 = (i_184 * 128);
      for (long long i_185 = 0; i_185 < 256; ++i_185) {
        double acc_23 = 0.0;
        for (long long r_23 = 0; r_23 < 128; ++r_23) {
          double v334 = s22[r_23];
          double v335 = s18[r_23];
          double v336 = s24[(r_23 + v_301)];
          double v337 = s16[r_23];
          acc_23 = (acc_23 + ((2.0 * (((v334 * v335) * v336) - ((v334 * ((v335 * (v335 * ((2.0 * v337) * v336))) / s17[r_23])) * v337))) * s6[(i_185 + (r_23 * 256))]));
        }
        s25[(i_185 + v_300)] = acc_23;
      }
    }
    for (long long i_186 = 0; i_186 < 256; ++i_186) {
      double acc_24 = 0.0;
      for (long long r_24 = 0; r_24 < 128; ++r_24) {
        double v338 = s22[r_24];
        double v339 = ((v338 * s18[r_24]) * s16[r_24]);
        acc_24 = (acc_24 + (((v338 + v339) + v339) * s6[(i_186 + (r_24 * 256))]));
      }
      s26[i_186] = acc_24;
    }
    for (long long i_187 = 0; i_187 < 2; ++i_187) {
      int64_t v_302 = (i_187 * 2);
      int64_t v_303 = (i_187 * 256);
      for (long long i_188 = 0; i_188 < 2; ++i_188) {
        double acc_25 = 0.0;
        for (long long r_25 = 0; r_25 < 256; ++r_25) {
          int64_t v340 = (r_25 + v_303);
          double v341 = (s25[v340] * 0.5);
          double v342 = s20[r_25];
          double v343 = (s26[r_25] * 0.5);
          double v344 = ((((v341 * v342) - (v343 * ((v342 * s23[v340]) / s15[r_25]))) * s14[r_25]) + ((v343 * v342) * s9[v340]));
          acc_25 = (acc_25 + (((v341 + v344) + v344) * s4[(((r_25 * 6) + i_188) + 4)]));
        }
        s27[(v_302 + i_188)] = acc_25;
      }
    }
    for (long long i_189 = 0; i_189 < 2; ++i_189) {
      int64_t v350 = (i_189 * 2);
      s13[v350] = s27[(v350 + 1)];
    }
    for (long long i_190 = 0; i_190 < 2; ++i_190) {
      int64_t v351 = (i_190 * 2);
      s13[(v351 + 1)] = s27[v351];
    }
    for (long long i_191 = 0; i_191 < 12; ++i_191) {
      s12[((it_7 * 12) + i_191)] = s13[(0 + i_191)];
    }
  }
  double v_304 = lam_f[0];
  double v_305 = (v_304 * 1.0);
  double v_306 = (v_305 * 0.0);
  for (long long i_192 = 0; i_192 < 60; ++i_192) {
    sphess_gamma_u_s_u_s[k_59[i_192]] = ((((0.0 + (s7[k_60[i_192]] * s12[k_61[i_192]])) + (s7[k_62[i_192]] * s12[k_63[i_192]])) + (s7[k_64[i_192]] * s12[k_65[i_192]])) + ((v_306 * k_67[k_66[i_192]]) + v_306));
  }
  double v_307 = s12[76];
  double v_308 = s12[78];
  double v_309 = s12[80];
  double v_310 = (v_306 * 10.0);
  double v_311 = (v_310 + v_306);
  for (long long i_193 = 0; i_193 < 12; ++i_193) {
    int64_t v569 = (i_193 * 56);
    sphess_gamma_u_s_u_s[(i_193 + 78)] = ((((0.0 + (s7[(v569 + 45)] * v_307)) + (s7[(v569 + 46)] * v_308)) + (s7[(v569 + 47)] * v_309)) + v_311);
  }
  double v_312 = s12[77];
  double v_313 = s12[79];
  double v_314 = s12[81];
  double v_315 = (v_306 * 1.0);
  double v_316 = (v_315 + v_306);
  for (long long i_194 = 0; i_194 < 12; ++i_194) {
    int64_t v570 = (i_194 * 56);
    sphess_gamma_u_s_u_s[(i_194 + 91)] = ((((0.0 + (s7[(v570 + 45)] * v_312)) + (s7[(v570 + 46)] * v_313)) + (s7[(v570 + 47)] * v_314)) + v_316);
  }
  double v_317 = s12[88];
  double v_318 = s12[90];
  double v_319 = s12[92];
  for (long long i_195 = 0; i_195 < 14; ++i_195) {
    int64_t v571 = (i_195 * 56);
    sphess_gamma_u_s_u_s[(i_195 + 105)] = ((((0.0 + (s7[(v571 + 52)] * v_317)) + (s7[(v571 + 53)] * v_318)) + (s7[(v571 + 54)] * v_319)) + v_311);
  }
  double v_320 = s12[89];
  double v_321 = s12[91];
  double v_322 = s12[93];
  for (long long i_196 = 0; i_196 < 14; ++i_196) {
    int64_t v572 = (i_196 * 56);
    sphess_gamma_u_s_u_s[(i_196 + 120)] = ((((0.0 + (s7[(v572 + 52)] * v_320)) + (s7[(v572 + 53)] * v_321)) + (s7[(v572 + 54)] * v_322)) + v_316);
  }
  for (long long i_197 = 0; i_197 < 8; ++i_197) {
    int64_t v_323 = (i_197 * 3);
    int64_t v_324 = (i_197 * 12);
    int64_t v_325 = (i_197 * 119);
    for (long long i_198 = 0; i_198 < 3; ++i_198) {
      sphess_gamma_u_s_u_s[k_68[(v_323 + i_198)]] = ((((s12[(v_324 + k_69[i_198])] + (s7[(v_325 + k_70[i_198])] * s12[(v_324 + k_71[i_198])])) + (s7[(v_325 + k_72[i_198])] * s12[(v_324 + k_73[i_198])])) + (s7[(v_325 + k_74[i_198])] * s12[(v_324 + k_75[i_198])])) + (((v_305 * k_77[k_76[i_198]]) * k_67[k_78[i_198]]) + (v_305 * k_80[k_79[i_198]])));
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
