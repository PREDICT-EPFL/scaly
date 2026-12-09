#include "chain_m9.h"

typedef struct {
  Mat dist[2];
  Mat weighted[2];
} Pullback;

typedef struct {
  Pullback mass[4];
  Mat qq, wq, ww;
} Link;

static inline int incidence(int edge, int mass) {
  return (edge == mass) - (edge == mass + 1);
}

/* Cache D_2, D_3 and C_s D_s for each link. D_s differentiates that
 * link's RK4 distance with respect to q. Only the two adjacent links
 * can extend this derivative beyond the link's two endpoints. */
static void link_pullbacks(const Derivatives *d, double h, Link links[MASSES]) {
  Mat scaled[2][MASSES];
  const double t = 0.5 * h, scales[] = {t * t, h * t};
  for (int s = 0; s < 2; ++s)
    for (int e = 0; e < MASSES; ++e)
      for (int a = 0; a < AXES; ++a)
        for (int b = 0; b <= a; ++b)
          scaled[s][e][a][b] = scaled[s][e][b][a] = scales[s] * d->jac[s][e][a][b];

  for (int e = 0; e < MASSES; ++e) {
    Link *link = &links[e];
    for (int s = 0; s < 2; ++s) {
      const Mat *j = scaled[s];
      Mat center;
      for (int a = 0; a < AXES; ++a) {
        for (int b = 0; b <= a; ++b) {
          Vec v = j[e][a][b];
          if (e > 0 && e < FREE)
            v += v;
          center[a][b] = center[b][a] = a == b ? v - 1.0 : v;
        }
      }
      for (int m = max_int(0, e - 2); m <= min_int(FREE, e + 1); ++m) {
        Pullback *p = &link->mass[m + 2 - e];
        for (int a = 0; a < AXES; ++a) {
          for (int b = 0; b <= a; ++b) {
            Vec value;
            if (m == e - 2)
              value = -j[e - 1][a][b];
            else if (m == e - 1)
              value = j[e - 1][a][b] + center[a][b];
            else if (m == e)
              value = e == FREE ? -center[a][b] : -center[a][b] - j[e + 1][a][b];
            else
              value = j[e + 1][a][b];
            p->dist[s][a][b] = p->dist[s][b][a] = value;
          }
        }
        for (int a = 0; a < AXES; ++a)
          for (int b = 0; b < AXES; ++b)
            p->weighted[s][b][a] = dot(d->curv[s + 2][e][a], p->dist[s][b]);
      }
    }
    for (int a = 0; a < AXES; ++a) {
      for (int b = 0; b <= a; ++b) {
        link->qq[a][b] = link->qq[b][a] = d->curv[0][e][a][b] + d->curv[1][e][a][b];
        link->wq[a][b] = link->wq[b][a] = d->curv[1][e][a][b];
        link->ww[a][b] = link->ww[b][a] = d->curv[1][e][a][b] + d->curv[2][e][a][b] + d->curv[3][e][a][b];
      }
    }
  }
}

/* Packed row offsets. A block row has three scalar rows. Earlier block
 * rows have 6 entries on their diagonal and 9 per preceding neighbor.
 * The w/q rectangle loses 3, 2, 1 neighbors at each boundary. */
static inline int lower_before(int mass) {
  int early = min_int(mass, 3);
  return 6 * mass + 9 * (early * (early - 1) / 2 + 3 * (mass - early));
}

static inline int cross_before(int mass) {
  int left = min_int(mass, 3), right = max_int(0, mass - 5);
  return 9 * (7 * mass - left * (7 - left) / 2 - right * (right + 1) / 2);
}

static inline int packed_lower(int r, int c, int a, int b) {
  int first = max_int(0, r - 3);
  return lower_before(r) + AXES * ((r - first) * a + c - first) + a * (a + 1) / 2 + b;
}

static inline int cross_width(int mass) {
  return AXES * (min_int(FREE, mass + 3) - max_int(0, mass - 3) + 1);
}

static inline int packed_wq(int r, int c, int a, int b) {
  return lower_before(MASSES) + lower_before(r) + cross_before(r)
         + a * cross_width(r) + AXES * (a * min_int(3, r) + c - max_int(0, r - 3))
         + a * (a + 1) / 2 + b;
}

/* Each link's curvature pulls back as J' C J. In q,w order the two late
 * link Jacobians are [D2, t*I] and [D3, t*(D3+I)], where I is incidence.
 * Share the D3' C3 D3 contraction across all four variable blocks. */
static void store_tile(double *out, const Link links[MASSES], int r, int c, double t,
                       double cost_q, double cost_w) {
  const int start = max_int(0, r - 1), stop = min_int(FREE, c + 2);
  const double tt = t * t;
  for (int a = 0; a < AXES; ++a) {
    for (int b = 0; b <= (r == c ? a : AXES - 1); ++b) {
      Vec qq = {0}, late = {0}, left_wq = {0}, right_wq = {0}, ww = {0};
      for (int e = start; e <= stop; ++e) {
        const Link *link = &links[e];
        const Pullback *rp = &link->mass[r + 2 - e], *cp = &link->mass[c + 2 - e];
        qq += dot(rp->dist[0][a], cp->weighted[0][b]);
        late += dot(rp->dist[1][a], cp->weighted[1][b]);
        int ri = incidence(e, r), ci = incidence(e, c);
        if (ri) {
          Vec term = cp->weighted[1][b][a];
          if (ri < 0)
            term = -term;
          left_wq += term + (ri < 0 ? -cp->weighted[0][b][a] : cp->weighted[0][b][a]);
          ww += term;
        }
        if (ci) {
          Vec term = rp->weighted[1][a][b];
          if (ci < 0)
            term = -term;
          right_wq += term + (ci < 0 ? -rp->weighted[0][a][b] : rp->weighted[0][a][b]);
          ww += term;
        }
        if (ri && ci) {
          const Vec wq = ri == ci ? link->wq[a][b] : -link->wq[a][b];
          qq += ri == ci ? link->qq[a][b] : -link->qq[a][b];
          ww += ri == ci ? link->ww[a][b] : -link->ww[a][b];
          left_wq += wq;
          right_wq += wq;
        }
      }
      int lower = packed_lower(r, c, a, b);
      int cross = r != c || a != b;
      Vec q_value = qq + late, w_value = tt * (ww + late);
      if (!cross) {
        q_value += cost_q;
        w_value += cost_w;
      }
      store_stages(out + lower, q_value);
      store_stages(out + lower + lower_before(MASSES) + cross_before(r)
                   + (a + 1) * cross_width(r), w_value);
      store_stages(out + packed_wq(r, c, a, b), t * (left_wq + late));
      if (cross)
        store_stages(out + packed_wq(c, r, b, a), t * (right_wq + late));
    }
  }
}

int chain_m9_tier2_abi(const void *const *args, void *const *results, void *work) {
  const double *z = args[0], *p = args[1], *lam_g = args[3];
  const double lam_f = *(const double *)args[2];
  double *out = results[0];
  (void)work;

  const double cost_q = (2.5 / N) * lam_f, cost_v = (25.0 / N) * lam_f;
  const double cost_u = (0.1 / N) * lam_f, h = p[NX + 4];
  for (int stage = 0; stage < N; stage += LANES) {
    Derivatives d;
    Link links[MASSES];
    stage_derivatives(z + stage * NZ, lam_g + (stage + 1) * NX, p + NX, &d);
    link_pullbacks(&d, h, links);
    double *dst = out + stage * STAGE_NNZ;
    for (int r = 0; r < MASSES; ++r)
      for (int c = max_int(0, r - 3); c <= r; ++c)
        store_tile(dst, links, r, c, 0.5 * h, r == FREE ? cost_q : 0, r == FREE ? cost_u : cost_v);
  }
  terminal(out, lam_f);
  return 0;
}
