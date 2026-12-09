#include "chain_m9.h"

/* A unit tangent only visits the links touching its mass. */
static inline void link_column(const Mat links[MASSES], int mass, int axis,
                               double seed, int limit, Field out) {
  for (int a = 0; a < AXES; ++a) {
    Vec left = links[mass][a][axis];
    Vec right = mass == FREE ? (Vec){0} : links[mass + 1][a][axis];
    if (mass > 0)
      out[mass - 1][a] = seed * left;
    if (mass < limit)
      out[mass][a] = -seed * (left + right);
    if (mass + 1 < limit)
      out[mass + 1][a] = seed * right;
  }
}

/* A link pass grows the tangent's support by at most one mass. The caller
 * clears the entries outside that support before reusing the result. */
static inline void apply_window(const Mat links[MASSES], const Field in, Field out,
                                int first, int last) {
  Vec left[AXES] = {0};
  for (int a = 0; a < AXES; ++a)
    left[a] = dot(links[first][a], in[first]);
  if (first > 0)
    for (int a = 0; a < AXES; ++a)
      out[first - 1][a] = left[a];

  int edge = first + 1;
  for (; edge <= min_int(FREE, last + 1); ++edge) {
    Vec diff[AXES];
    for (int a = 0; a < AXES; ++a)
      diff[a] = edge <= last ? in[edge][a] - in[edge - 1][a] : -in[edge - 1][a];
    for (int a = 0; a < AXES; ++a) {
      Vec right = dot(links[edge][a], diff);
      out[edge - 1][a] = right - left[a];
      left[a] = right;
    }
  }
  for (int a = 0; a < AXES; ++a)
    out[edge - 1][a] = -left[a];
}

/* Differentiate one row by propagating a unit tangent and applying the
 * transpose of the two RK4 dependencies to the weighted link curvatures. */
static void hessian_row(const Derivatives *d, double h, int row, Field q_row, Field w_row) {
  const double t = 0.5 * h, tt = t * t, ht = h * t;
  const int position = row < Q, mass = row % Q / AXES, axis = row % AXES;
  const int first = max_int(0, mass - 1), last = min_int(FREE, mass + 1);
  const int first2 = max_int(0, mass - 2), last2 = min_int(FREE - 1, mass + 2);
  Field d2 = {0}, d3 = {0}, r0 = {0}, r1 = {0}, r2 = {0}, r3 = {0}, b0 = {0}, b1 = {0};

  if (position) {
    link_column(d->jac[0], mass, axis, tt, FREE, d2);
    link_column(d->curv[0], mass, axis, 1.0, MASSES, r0);
  }
  link_column(d->jac[1], mass, axis, position ? ht : ht * t, FREE, d3);
  link_column(d->curv[1], mass, axis, position ? 1.0 : t, MASSES, r1);
  d2[mass][axis] += position ? 1.0 : t;
  d3[mass][axis] += position ? 1.0 : h;

  /* The link pass supplies the acceleration sign. Curvature already carries
   * that sign in its weights, so negate the final pullback. */
  apply_window(d->curv[2], d2, r2, position ? first : mass, position ? last : mass);
  apply_window(d->curv[3], d3, r3, first, last);
  apply_window(d->jac[0], r2, b0, position ? first2 : first,
               position ? last2 : min_int(FREE - 1, last));
  apply_window(d->jac[1], r3, b1, first2, last2);
  for (int i = max_int(0, mass - 3); i <= min_int(FREE, mass + 3); ++i) {
    for (int a = 0; a < AXES; ++a) {
      Vec common = r1[i][a] + r2[i][a] + ht * b1[i][a];
      q_row[i][a] = -(r0[i][a] + common + r3[i][a] + tt * b0[i][a]);
      w_row[i][a] = -(t * common + h * r3[i][a]);
    }
  }
}

int chain_m9_tier1_abi(const void *const *args, void *const *results, void *work) {
  const double *z = args[0], *p = args[1], *lam_g = args[3];
  const double lam_f = *(const double *)args[2];
  double *out = results[0];
  (void)work;

  const double cost_q = (2.5 / N) * lam_f, cost_v = (25.0 / N) * lam_f;
  const double cost_u = (0.1 / N) * lam_f;
  for (int stage = 0; stage < N; stage += LANES) {
    Derivatives d;
    stage_derivatives(z + stage * NZ, lam_g + (stage + 1) * NX, p + NX, &d);
    double *dst = out + stage * STAGE_NNZ;
    for (int row = 0; row < NZ; ++row) {
      Field qr, wr;
      hessian_row(&d, p[NX + 4], row, qr, wr);
      int mass = row % Q / AXES, axis = row % AXES;
      int first = max_int(0, mass - 3), last = min_int(MASSES - 1, mass + 3);
      if (row < Q) {
        for (int col = first; col <= mass; ++col)
          for (int a = 0; a <= (col == mass ? axis : AXES - 1); ++a) {
            Vec value = qr[col][a];
            if (mass == FREE && col == mass && a == axis)
              value += cost_q;
            store_stages(dst++, value);
          }
      } else {
        for (int col = first; col <= last; ++col)
          for (int a = 0; a < AXES; ++a)
            store_stages(dst++, qr[col][a]);
        for (int col = first; col <= mass; ++col)
          for (int a = 0; a <= (col == mass ? axis : AXES - 1); ++a) {
            Vec value = wr[col][a];
            if (col == mass && a == axis)
              value += mass == FREE ? cost_u : cost_v;
            store_stages(dst++, value);
          }
      }
    }
  }
  terminal(out, lam_f);
  return 0;
}
