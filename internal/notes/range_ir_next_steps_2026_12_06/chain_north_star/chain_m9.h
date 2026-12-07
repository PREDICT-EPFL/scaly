#pragma once

#include <immintrin.h>

enum {
  FREE = 7, MASSES = 8, AXES = 3, Q = MASSES * AXES,
  NX = (MASSES + FREE) * AXES, NZ = NX + 3, N = 40, LANES = 4,
  PARAMS = NX + 5, DECISIONS = N * NZ + NX, MULTIPLIERS = (N + 1) * NX,
  STAGE_NNZ = 816, NNZ = N * STAGE_NNZ + 3,
};

typedef double Vec __attribute__((ext_vector_type(4)));
typedef Vec Field[MASSES][AXES];
typedef Vec Mat[AXES][AXES];

typedef struct {
  Vec d[AXES];
  Vec a, b, inv_r2;
} Spring;

typedef struct {
  Mat jac[2][MASSES];
  Mat curv[4][MASSES];
} Derivatives;

typedef int (*ChainAbi)(const void *const *, void *const *, void *);

int chain_m9_tier1_abi(const void *const *args, void *const *results, void *work);
int chain_m9_tier2_abi(const void *const *args, void *const *results, void *work);

static inline int min_int(int a, int b) { return a < b ? a : b; }
static inline int max_int(int a, int b) { return a > b ? a : b; }

static inline Vec load_stages(const double *p, int stride) {
  return (Vec){p[0], p[stride], p[2 * stride], p[3 * stride]};
}

static inline void store_stages(double *out, Vec value) {
  out[0] = value[0];
  out[STAGE_NNZ] = value[1];
  out[2 * STAGE_NNZ] = value[2];
  out[3 * STAGE_NNZ] = value[3];
}

static inline Vec dot(const Vec a[AXES], const Vec b[AXES]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/* A link joins mass e-1 to mass e. Its force accelerates the left free mass
 * and decelerates the right free mass. The anchor and actuated end have no
 * acceleration degrees of freedom. */
static inline void spring_geometry(const Field q, double k, double rest, Spring links[MASSES]) {
  for (int e = 0; e < MASSES; ++e) {
    Spring *s = &links[e];
    for (int a = 0; a < AXES; ++a)
      s->d[a] = e ? q[e][a] - q[e - 1][a] : q[0][a];
    Vec inv_r = 1.0 / (Vec)_mm256_sqrt_pd((__m256d)dot(s->d, s->d));
    Vec stretch = rest * inv_r;
    s->a = k * (1.0 - stretch);
    s->inv_r2 = inv_r * inv_r;
    s->b = k * stretch * s->inv_r2;
  }
}

static inline void accelerate(const Spring links[MASSES], double gravity, Field out) {
  Vec left[AXES];
  for (int a = 0; a < AXES; ++a)
    left[a] = links[0].a * links[0].d[a];
  for (int e = 1; e < MASSES; ++e) {
    for (int a = 0; a < AXES; ++a) {
      Vec right = links[e].a * links[e].d[a];
      out[e - 1][a] = right - left[a];
      left[a] = right;
    }
    out[e - 1][2] += gravity;
  }
  for (int a = 0; a < AXES; ++a)
    out[FREE][a] = 0;
}

static inline void spring_jac(const Spring *s, Mat j) {
  for (int r = 0; r < AXES; ++r) {
    Vec bd = s->b * s->d[r];
    for (int c = 0; c <= r; ++c) {
      Vec entry = bd * s->d[c];
      if (c == r)
        entry += s->a;
      j[r][c] = j[c][r] = entry;
    }
  }
}

/* Hessian of weight . (a(d) d). Its entries contract the third-order force
 * derivative with weight before either kernel propagates them to inputs. */
static inline void spring_curv(const Spring *s, const Vec weight[AXES], Mat h) {
  Vec bw[AXES], mix[AXES];
  for (int a = 0; a < AXES; ++a)
    bw[a] = s->b * weight[a];
  Vec diagonal = dot(bw, s->d);
  Vec radial = (-1.5 * s->inv_r2) * diagonal;
  for (int a = 0; a < AXES; ++a)
    mix[a] = bw[a] + radial * s->d[a];
  for (int r = 0; r < AXES; ++r) {
    for (int c = 0; c <= r; ++c) {
      Vec entry = mix[r] * s->d[c] + s->d[r] * mix[c];
      if (c == r)
        entry += diagonal;
      h[r][c] = h[c][r] = entry;
    }
  }
}

/* Apply -I' B I, where I takes adjacent differences and B is the matrix
 * on each spring. Mask the input or output to drop the actuated-end row
 * of an acceleration Jacobian or the corresponding column of its transpose. */
static inline void apply_links(const Mat links[MASSES], const Field in, Field out,
                               int input_masses, int output_masses) {
  Vec left[AXES];
  for (int a = 0; a < AXES; ++a)
    left[a] = dot(links[0][a], in[0]);
  for (int e = 1; e < MASSES; ++e) {
    Vec diff[AXES];
    for (int a = 0; a < AXES; ++a)
      diff[a] = e < input_masses ? in[e][a] - in[e - 1][a] : -in[e - 1][a];
    for (int a = 0; a < AXES; ++a) {
      Vec right = dot(links[e][a], diff);
      out[e - 1][a] = right - left[a];
      left[a] = right;
    }
  }
  for (int a = 0; a < AXES; ++a)
    out[FREE][a] = output_masses == MASSES ? -left[a] : 0;
}

/* Eliminate the affine RK4 states. With t=h/2 and w=(v,u), the four force
 * positions are q, q+t*w, q+t*w+t*t*A(q), and q+h*w+h*t*A(q+t*w).
 * Reverse their two dependencies to weight each local spring Hessian. */
static inline void stage_derivatives(const double *z, const double *lam, const double *p,
                                     Derivatives *d) {
  Field q0, q1, w, q2, q3, a0, a1;
  Field weight[4], adjoint;
  Spring spring[4][MASSES];
  const double k = p[1] / p[0], rest = p[2], gravity = p[3], h = p[4];
  const double t = 0.5 * h, ht = h * t, tt = t * t, sixth = h / 6.0;

  for (int i = 0; i < MASSES; ++i) {
    for (int a = 0; a < AXES; ++a) {
      const int j = AXES * i + a;
      q0[i][a] = load_stages(z + j, NZ);
      w[i][a] = load_stages(z + Q + j, NZ);
      q1[i][a] = q0[i][a] + t * w[i][a];
      if (i < FREE) {
        Vec lq = load_stages(lam + j, NX);
        Vec lv = load_stages(lam + Q + j, NX);
        Vec q_term = (h * sixth) * lq;
        weight[3][i][a] = sixth * lv;
        weight[0][i][a] = weight[3][i][a] + q_term;
        weight[1][i][a] = weight[2][i][a] = (2.0 * sixth) * lv + q_term;
      } else {
        for (int s = 0; s < 4; ++s)
          weight[s][i][a] = 0;
      }
    }
  }
  spring_geometry(q0, k, rest, spring[0]);
  spring_geometry(q1, k, rest, spring[1]);
  accelerate(spring[0], gravity, a0);
  accelerate(spring[1], gravity, a1);
  for (int i = 0; i < MASSES; ++i) {
    for (int a = 0; a < AXES; ++a) {
      q2[i][a] = i < FREE ? q1[i][a] + tt * a0[i][a] : q1[i][a];
      q3[i][a] = q0[i][a] + h * w[i][a];
      if (i < FREE)
        q3[i][a] += ht * a1[i][a];
    }
  }
  spring_geometry(q2, k, rest, spring[2]);
  spring_geometry(q3, k, rest, spring[3]);

  Mat jac_later[MASSES];
  for (int s = 0; s < 4; ++s) {
    Mat *jac = s < 2 ? d->jac[s] : jac_later;
    for (int e = 0; e < MASSES; ++e)
      spring_jac(&spring[s][e], jac[e]);
    if (s >= 2) {
      apply_links(jac, weight[s], adjoint, FREE, FREE);
      for (int i = 0; i < FREE; ++i)
        for (int a = 0; a < AXES; ++a)
          weight[s - 2][i][a] += (s == 2 ? tt : ht) * adjoint[i][a];
    }
  }

  for (int s = 0; s < 4; ++s) {
    for (int e = 0; e < MASSES; ++e) {
      Vec spring_weight[AXES];
      for (int a = 0; a < AXES; ++a)
        spring_weight[a] = e ? weight[s][e - 1][a] - weight[s][e][a] : -weight[s][0][a];
      spring_curv(&spring[s][e], spring_weight, d->curv[s][e]);
    }
  }
}

static inline void terminal(double *out, double lam_f) {
  for (int i = 0; i < 3; ++i)
    out[N * STAGE_NNZ + i] = 10.0 * lam_f;
}
