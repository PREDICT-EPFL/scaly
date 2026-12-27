"""A whole nonlinear interior-point solver in Scaly for the hovercraft's shot problem: the algorithm of nmpc/ipm.h
(Fatrop's: filter line search, second-order correction, watchdog, soft restoration, monotone barrier), with its stage
linear algebra as scans. One Function (z0, par) -> (z, cost, status, iterations, violation), exported to C whole."""
import sys
from pathlib import Path
from typing import Annotated
import numpy as np
import scaly as sc
import nmpc_scaly as M
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "examples"))
from piqp_scaly.utils import Outlined, branch, loop, const_bool, const_int, to_float  # named values through loops and branches

N, P = M.N, M.P
NX, NE, NG, NB = 247, 147, 171, 103
NS, NBOUNDS, RHO, R = NG + NB, NG + NB + 42, 1e4, P.r_R + P.r_p
TOL, MAX_ITER, NFILTER = float(P.tol), int(P.max_iter), 96
OK, MAXIT, RESTO, STEP = 0, 1, 9, 10
RUN = -1
c, b = sc.const, sc.broadcast
eps = np.finfo(float).eps
type Vec7 = Annotated[sc.VectorXd, 7]
type Vec8 = Annotated[sc.VectorXd, 8]
type Vec5 = Annotated[sc.VectorXd, 5]
type Vec19 = Annotated[sc.VectorXd, 19]

# ---- which rows have which bounds: rows 0..170 are g <= 0, then the bounded variables in order
bvar = np.r_[4, 5, 6, np.concatenate([7 + 12 * k + np.r_[7:12] for k in range(N - 1)]), NX - 12 + np.r_[6, 8, 9, 10, 11]]
LOW, UPP = np.r_[np.zeros(NG), np.ones(NB)], np.r_[np.ones(NG), np.ones(NB)]
UPP[NG + np.flatnonzero(~np.isfinite(np.where(bvar == 4, 0.0, M.HI[bvar])))] = 0
assert UPP.sum() + NB == NBOUNDS


# ---- the problem by stages, and its derivatives
@sc.function
def move(z: M.Stage) -> Annotated[Vec7, "nxt"]:
  p, v = M.step(z[:4], z[7:9], z[4])
  return sc.concat([p, v, z[4:5], z[7:9]])


@sc.function
def move0(z: Vec7) -> Annotated[Vec7, "nxt"]:
  p, v = M.step(z[:4], z[5:7], z[4])
  return sc.concat([p, v, z[4:7]])


@sc.function
def cost0(z: Vec7, um: sc.Vector2d) -> Annotated[sc.Scalar64, "l"]:
  u = z[5:7] / c(M.UMAX)
  return P.w_u / N * z[4] * sc.sumsqr(u) + P.w_du * sc.sumsqr(u - um / c(M.UMAX))


@sc.function
def cost(z: M.Stage) -> Annotated[sc.Scalar64, "l"]:
  return M.stage_cost(z)


@sc.function
def rows(z: M.Stage, k: sc.Scalar64, par: M.Par) -> Annotated[Vec8, "g"]:
  return M.path(z, k, par)


@sc.function
def last(z: M.Stage, par: M.Par) -> sc.Tup[Annotated[Vec5, "h"], Annotated[Vec19, "g"], Annotated[sc.Scalar64, "l"]]:
  h, g, l = M.terminal(z, par)
  return h, sc.concat([g, M.clear_rows(z, par)]), l


@sc.function
def lag0(z: Vec7, lam: Vec7, um: sc.Vector2d) -> Annotated[sc.Scalar64, "L"]:
  return cost0(z, um) - sc.dot(lam, move0(z))


@sc.function
def lag(z: M.Stage, lam: Vec7, w: Vec8, k: sc.Scalar64, par: M.Par) -> Annotated[sc.Scalar64, "L"]:
  return cost(z) - sc.dot(lam, move(z)) + sc.dot(w, rows(z, k, par))


@sc.function
def lagN(z: M.Stage, lam: Vec5, w: Vec19, par: M.Par) -> Annotated[sc.Scalar64, "L"]:
  h, g, l = last(z, par)
  return l + sc.dot(lam, h) + sc.dot(w, g)


d_move, d_move0 = sc.sparse_jacobian(move, "nxt", "z"), sc.sparse_jacobian(move0, "nxt", "z")
d_rows, d_lasth, d_lastg = sc.sparse_jacobian(rows, "g", "z"), sc.jacobian(last, "h", "z"), sc.jacobian(last, "g", "z")
d_cost0, d_cost, d_costN = sc.gradient(cost0, "l", "z"), sc.gradient(cost, "l", "z"), sc.gradient(last, "l", "z")
h_lag0, h_lag, h_lagN = sc.hessian(lag0, "L", "z"), sc.hessian(lag, "L", "z"), sc.hessian(lagN, "L", "z")
KS = np.arange(1.0, N)
ZN = NX - 12


def split(x):  # stage 0, stages 1..N-1, stage N
  return x[:7], x[7:ZN].reshape((N - 1, 12)), x[ZN:]


@lambda f: Outlined(f, "evaluate")
def evaluate(v):
  """The objective, the rows' residuals ge and gs = (g, x_b) - s, the barrier and the infeasibility norms."""
  x, s, par, mu = v["x"], v["s"], v["par"], v["mu"]
  z0, z, zN = split(x)
  nxt = sc.concat([x[7:14][None, :], x[19:19 + 12 * (N - 2)].reshape((N - 2, 12))[:, :7]])
  hN, gN, lN = last(zN, par)
  mv = sc.vmap(move, N - 1)(z)
  ge = sc.concat([z0[:4] - par[:4], z[0, :7] - move0(z0), (z[1:, :7] - mv[: N - 2]).ravel(), zN[:5] - mv[N - 2, :5], hN])
  g = sc.concat([sc.vmap(rows, N - 1)(z, c(KS), b(par)).ravel(), gN])
  gs = sc.concat([g, sc.gather(x, c(bvar))]) - s
  f = cost0(z0, par[4:6]) + sc.vmap(cost, N - 1)(z).sum() + lN
  return {"f": f, "ge": ge, "gs": gs, "bar": barrier(s, v["blo"], v["bhi"], mu), "theta": ge.abs().sum() + gs.abs().sum(), "cinf": sc.maximum(sc.norm_inf(ge), sc.norm_inf(gs))}


def distances(s, blo, bhi):  # to the lower and the upper bound, 0 where there is none
  return c(LOW) * (s - blo), c(UPP) * (bhi - s)


def barrier(s, blo, bhi, mu):
  sl, su = distances(s, blo, bhi)
  one_sided = (sl * c(1 - UPP)).sum() + (su * c(1 - LOW)).sum()
  low = sc.minimum((sl + c(1 - LOW)).min(), (su + c(1 - UPP)).min())
  d = ((sl + c(1 - LOW)) * (su + c(1 - UPP))).reshape((NS // 2, 2))  # logs of products of four distances: fewer calls
  logs = (d[:, 0] * d[:, 1]).log().sum()
  return sc.where(low > 0, mu * (1e-5 * mu * one_sided - logs), np.nan)


@lambda f: Outlined(f, "derivatives")
def derivatives(v):
  x, par = v["x"], v["par"]
  z0, z, zN = split(x)
  grad = sc.concat([d_cost0(z0, par[4:6]), sc.vmap(d_cost, N - 1)(z).ravel(), d_costN(zN, par)])
  return {"grad": grad, "A0": d_move0(z0).to_dense(), "A": sc.vmap(d_move, N - 1)(z), "G": sc.vmap(d_rows, N - 1)(z, c(KS), b(par)), "EN": d_lasth(zN, par), "GN": d_lastg(zN, par)}


@lambda f: Outlined(f, "hessians")
def hessians(v):
  z0, z, zN = split(v["x"])
  y, w, par = v["y"], v["yi"], v["par"]
  lam = y[11:11 + 7 * (N - 2)].reshape((N - 2, 7))
  lam = sc.concat([lam, sc.concat([y[137:142], c(np.zeros(2))])[None, :]])
  return {"H0": h_lag0(z0, y[4:11], par[4:6]), "H": sc.vmap(h_lag, N - 1)(z, lam, w[:152].reshape((N - 1, 8)), c(KS), b(par)), "HN": h_lagN(zN, y[142:147], w[152:171], par)}


J_KEYS = ("A0", "A", "G", "EN", "GN")


@lambda f: Outlined(f, "add_jt")
def add_jt(v):
  """f + J' [y, yi]"""
  y, w = v["y"], v["yi"]
  dyn = sc.concat([y[4:142], c(np.zeros(2))]).reshape((N, 7))
  up = sc.concat([dyn[: N - 1], c(np.zeros((N - 1, 5)))], axis=1)
  zi = sc.vmap(stage_jt, N - 1)(v["A"], v["G"], dyn[1:], w[:152].reshape((N - 1, 8))) + up
  o0 = sc.concat([y[:4], c(np.zeros(3))]) - v["A0"].T @ dyn[0]
  oN = v["EN"].T @ y[142:147] + v["GN"].T @ w[152:171] + sc.concat([dyn[N - 1, :5], c(np.zeros(7))])
  return {"out": sc.index_add(v["f"] + sc.concat([o0, zi.ravel(), oN]), c(bvar), w[NG:])}


@sc.function
def stage_jt(A: sc.AnyTensor, G: sc.AnyTensor, lam: Vec7, w: Vec8):
  return G.T @ w - A.T @ lam


# ---- the stage factorization: slacks (a diagonal block), then inputs, states last
@sc.function
def eliminate(Pn, A, G, H, D, Db, dw):
  K = dense(H) + G.T @ dense(D[:, None] * G) + A.T @ dense(Pn @ A)
  diag = dw + sc.concat([c(np.zeros(7)), Db])
  Ks, Cx = 1.0 / (sc.stack([K[i, i] for i in range(9, 12)]) + diag[9:12]), K[9:12, :7]
  Mxx = K[:7, :7] + dw * c(np.eye(7)) - dense(Cx).T @ (Ks[:, None] * dense(Cx))
  W, l, d1, d2, ok = inputs(K[7:9, :7], K[7, 7] + diag[7], K[8, 7], K[8, 8] + diag[8])
  Pk = Mxx - W.T @ (sc.stack([d1, d2])[:, None] * W)
  return tuple(v if v is Pn else v.scalar() for v in (symmetric(Pk), Pn, Ks, dense(Cx), dense(W), sc.stack([l, d1, d2]), sc.minimum(ok, Ks.min())))


def dense(v):
  return v.to_dense() if v.type.pattern is not None else v


def symmetric(P):  # only the lower triangle is computed
  n = P.shape[0]
  i, j = np.indices((n, n))
  return sc.gather(dense(P).ravel(), c((np.maximum(i, j) * n + np.minimum(i, j)).ravel())).reshape((n, n))


@sc.function
def reduce_last(HN, E, G, Dg, Db, dw):
  """The last stage: phi, vp and zeta follow from the states through four of the impact rows, (phi, vp, zeta) = T x + t0.
  The normal contact row stays, as a border c' x = -d, with rho c c' added."""
  dN = sc.stack([c(0.0)] * 6 + [Db[0], c(0.0)] + [Db[i] for i in range(1, 5)])
  MN = symmetric(HN + G.T @ (Dg[:, None] * G) + sc.diag(dN + dw))
  cs, sn = E[1, 5] / R, -E[0, 5] / R
  zero = c(0.0)
  T0 = sc.stack([sn / R, -cs / R, zero, zero, (sn * E[0, 4] - cs * E[1, 4]) / R])
  T12 = -E[2:4, :5] - E[2:4, 5:6] @ T0[None, :]
  T3 = -E[4, 6] / E[4, 8] * T12[0] - sc.stack([zero] * 4 + [E[4, 4] / E[4, 8]])
  T = sc.concat([T0[None, :], T12, T3[None, :]])
  cn = sc.stack([cs, sn, zero, zero, cs * E[0, 4] + sn * E[1, 4]])
  CN = MN[9:, :5] + MN[9:, 5:9] @ T
  KsN = 1.0 / sc.stack([MN[i, i] for i in range(9, 12)])
  XT = MN[:5, 5:9] @ T
  PN = symmetric(MN[:5, :5] + XT + XT.T + T.T @ MN[5:9, 5:9] @ T + RHO * cn[:, None] * cn[None, :] - CN.T @ (KsN[:, None] * CN))
  return tuple(v.scalar() for v in (MN, T, cn, CN, KsN, sc.pad(PN, ((0, 2), (0, 2)))))


@sc.function
def eliminate0(P1, A0, H0, Db, dw):
  K = H0 + A0.T @ P1 @ A0
  W0, l, d1, d2, ok0 = inputs(K[5:7, :5], K[5, 5] + Db[1] + dw, K[6, 5], K[6, 6] + Db[2] + dw)
  P0 = symmetric(K[:5, :5] + sc.diag(dw + sc.stack([c(0.0)] * 4 + [Db[0]])) - W0.T @ (sc.stack([d1, d2])[:, None] * W0))
  return tuple(v.scalar() for v in (W0, sc.stack([l, d1, d2]), P0, ok0))


def inputs(Mu, a11, a21, a22):
  """L D L' of the 2 x 2 input block: L^-1 Mu, l, 1/d and a value that is positive when the pivots are usable."""
  l = a21 / a11
  p2 = a22 - l * a21
  return sc.stack([Mu[0], Mu[1] - l * Mu[0]]), l, 1.0 / a11, 1.0 / p2, sc.minimum(a11, p2 - 1e-8 * a22)


@lambda f: Outlined(f, "factor")
def factor(v):
  D, dw = v["D"], v["dw"]
  Dg, Db = D[:NG], D[NG:]
  MN, T, cn, CN, KsN, P7 = reduce_last(v["HN"], v["EN"], v["GN"], Dg[152:], Db[98:], dw)
  P1, (Ps, Ks, Cx, W, U, oks) = sc.scan(eliminate, P7, (v["A"], v["G"], v["H"], Dg[:152].reshape((N - 1, 8)), Db[3:98].reshape((N - 1, 5)), b(dw)), length=N - 1, reverse=True)
  W0, U0, P0, ok0 = eliminate0(P1, v["A0"], v["H0"], Db[:3], dw)
  ok = sc.minimum(sc.minimum(oks.min(), KsN.min()), sc.minimum(ok0, P0[4, 4]))
  return {"MN": MN, "T": T, "cn": cn, "CN": CN, "KsN": KsN, "P1": P1, "Ps": Ps, "Ks": Ks, "Cx": Cx, "W": W, "U": U, "W0": W0, "U0": U0, "P0": P0, "ok": ok > 0}


def input_step(U, W, r):
  l, d1, d2 = U[0], U[1], U[2]
  return sc.stack([r[0] * d1, (r[1] - l * r[0]) * d2]), (sc.stack([r[0] * d1, (r[1] - l * r[0]) * d2])[None, :] @ W)[0]


@sc.function
def back(p, m, g, A, Pn, Ks, Cx, W, U):
  r = m + A.T @ (p - Pn @ g)
  q, add = input_step(U, W, r[7:9])
  return r[:7] - Cx.T @ (Ks * r[9:12]) - add, p, q, r[9:12]


@sc.function
def forth(x, q, rs, p, g, A, Pn, Ks, Cx, W, U):
  z = sc.concat([x, input_forth(U, W, q, x), -Ks * (rs + Cx @ x)])
  nx = A @ z - g
  return nx, z, -(p + Pn @ nx)


def input_forth(U, W, q, x):
  t = W @ x
  u1 = -q[1] - U[2] * t[1]
  return sc.stack([-q[0] - U[1] * t[0] - U[0] * u1, u1])


F_KEYS = ("MN", "T", "cn", "CN", "KsN", "P1", "Ps", "Ks", "Cx", "W", "U", "W0", "U0", "P0")


@lambda f: Outlined(f, "substitute")
def substitute(v):
  """The step without the border, for the reduced stationarity residual f and the equality residual ge."""
  f, ge, E, T, cn, MN, A, A0 = v["f"], v["ge"], v["EN"], v["T"], v["cn"], v["MN"], v["A"], v["A0"]
  m0, m, mN = split(f)
  gd, e = sc.concat([ge[4:142], c(np.zeros(2))]).reshape((N, 7)), ge[142:]
  cs, sn = cn[0], cn[1]
  t00 = (sn * e[0] - cs * e[1]) / R
  t12 = -e[2:4] - E[2:4, 5] * t00
  t0 = sc.stack([t00, t12[0], t12[1], -(e[4] + E[4, 6] * t12[0]) / E[4, 8]])
  dn = cs * e[0] + sn * e[1]
  r = mN + MN[:, 5:9] @ t0
  rsN = r[9:]
  pN = sc.pad(r[:5] + T.T @ r[5:9] + RHO * dn * cn - v["CN"].T @ (v["KsN"] * rsN), ((0, 2),))
  p1, (ps, q, rs) = sc.scan(back, pN, (m, gd[1:], A, v["Ps"], v["Ks"], v["Cx"], v["W"], v["U"]), length=N - 1, reverse=True)
  r0 = m0 + A0.T @ (p1 - v["P1"] @ gd[0])
  q0, add = input_step(v["U0"], v["W0"], r0[5:7])
  p0, P0 = r0[:5] - add, v["P0"]
  x4 = -ge[:4]
  x0 = sc.concat([x4, (-(p0[4] + P0[4, :4] @ x4) / P0[4, 4])[None]])
  z0 = sc.concat([x0, input_forth(v["U0"], v["W0"], q0, x0)])
  x1 = A0 @ z0 - gd[0]
  xN, (z, dys) = sc.scan(forth, x1, (q, rs, ps, gd[1:], A, v["Ps"], v["Ks"], v["Cx"], v["W"], v["U"]), length=N - 1)
  x5 = xN[:5]
  zN = sc.concat([x5, t0 + T @ x5, -v["KsN"] * (rsN + v["CN"] @ x5)])
  w = mN[5:9] + MN[5:9] @ zN
  y4 = -w[3] / E[4, 8]
  y2, y3 = -w[1] - E[4, 6] * y4, -w[2]
  yt, yn = -(w[0] + E[2, 5] * y2 + E[3, 5] * y3) / R, RHO * (dn + cn @ x5)
  dy = sc.concat([-(p0[:4] + P0[:4] @ x0), -(p1 + v["P1"] @ x1), dys.ravel()[: 7 * (N - 1) - 2], sc.stack([cs * yn - sn * yt, sn * yn + cs * yt, y2, y3, y4])])
  return {"dx": sc.concat([z0, z.ravel(), zN]), "dy": dy}


CN5 = 142


@sc.function
def stage_gx(G: sc.AnyTensor, z: M.Stage):
  return G @ z


def solve_kkt(f, ge, gi, D, J, F):
  """[H+D J'; J -1/D] by the factorization and the border row; returns dx, dy, dyi."""
  zy = c(np.zeros(NE))
  rf = add_jt({**J, "f": f, "y": zy, "yi": gi * D})["out"]
  s = substitute({"f": rf, "ge": ge, **{k: J[k] for k in ("A0", "A", "EN")}, **{k: F[k] for k in F_KEYS}})
  cn, on = F["cn"], np.arange(ZN, ZN + 5)
  lam = -(cn[0] * ge[CN5] + cn[1] * ge[CN5 + 1] + cn @ s["dx"][ZN:ZN + 5]) / F["bdot"]
  dx = s["dx"] + lam * F["bx"]
  dy = sc.index_add(s["dy"] + lam * F["by"], c(np.r_[CN5, CN5 + 1]), lam * cn[:2])
  _, z, zN = split(dx)
  gx = sc.concat([sc.vmap(stage_gx, N - 1)(J["G"], z).ravel(), J["GN"] @ zN, sc.gather(dx, c(bvar))])
  return dx, dy, (gi + gx) * D


def with_border(F, J):
  cn = F["cn"]
  s = substitute({"f": sc.concat([c(np.zeros(ZN)), cn, c(np.zeros(7))]), "ge": c(np.zeros(NE)), **{k: J[k] for k in ("A0", "A", "EN")}, **{k: F[k] for k in F_KEYS}})
  return {**{k: F[k] for k in F_KEYS}, "bx": s["dx"], "by": s["dy"], "bdot": cn @ s["dx"][ZN:ZN + 5]}


@lambda f: Outlined(f, "newton")
def newton(v):
  """The full step of the perturbed optimality conditions for the rows' residuals ge, gs."""
  mu, D, rl, ru, zl, zu = v["mu"], v["D"], v["rl"], v["ru"], v["zl"], v["zu"]
  iv = 1.0 / D
  ss = v["dfs"] + zl - mu * rl - zu + mu * ru
  dx, dy, dyi = solve_kkt(v["dfx"], v["ge"], v["gs"] + ss * iv, D, {k: v[k] for k in J_KEYS}, {k: v[k] for k in (*F_KEYS, "bx", "by", "bdot")})
  ds = (dyi - ss) * iv
  return {"dx": dx, "dy": dy, "dyi": dyi, "ds": ds, "dzl": (mu - zl * ds) * rl - zl, "dzu": (mu + zu * ds) * ru - zu}


# ---- the algorithm's rules
def recip(s, blo, bhi):
  sl, su = distances(s, blo, bhi)
  return sl, su, c(LOW) / (sl + c(1 - LOW)), c(UPP) / (su + c(1 - UPP))


def tau_of(mu):
  return sc.maximum(0.99, 1 - mu)


def max_primal(mu, rl, ru, ds):
  t = tau_of(mu)
  return t / sc.maximum(t, sc.maximum(-ds * rl, ds * ru).max())


def max_dual(mu, zl, zu, dzl, dzu):  # z + al dz >= (1 - tau) z
  return sc.minimum(1.0, 1.0 / sc.maximum(1.0, sc.maximum((-dzl / sc.maximum(zl, 1e-300)).max(), (-dzu / sc.maximum(zu, 1e-300)).max()) / tau_of(mu)))


def optimality(mu, a, sl, su, dfx, dfs):
  zl1 = a["zl"].sum() + a["zu"].sum()
  lam, zm = (zl1 + a["y"].abs().sum() + a["yi"].abs().sum()) / (NBOUNDS + NE + NS), zl1 / NBOUNDS
  du = sc.maximum(sc.norm_inf(dfx), sc.norm_inf(dfs)) / sc.maximum(1.0, lam / 100)
  co = sc.maximum(sc.norm_inf(a["zl"] * sl - mu * c(LOW)), sc.norm_inf(a["zu"] * su - mu * c(UPP))) / sc.maximum(1.0, zm / 100)
  return sc.maximum(a["cinf"], sc.maximum(du, co))


def le(x, y, base):
  return x - y <= 10 * eps * base.abs()


def ftype(l, al):
  g = sc.where((l["theta_ref"] <= 0) & (l["gbd_ref"] > 0) & (l["gbd_ref"] < 100 * eps), -eps, l["gbd_ref"])
  g = sc.where(g < 0, -g, 0.0)
  return (g > 0) & (al * g**2.3 > sc.maximum(l["theta_ref"], 0.0) ** 1.1)


def armijo(l, bar, al):
  return le(bar - l["bar_ref"], 1e-8 * al * l["gbd_ref"], l["bar_ref"])


def acceptable(l, th, bar, al, soft=False):
  """The filter test of a trial point; returns (accepted, refused by the filter alone)."""
  ref = l["bar_ref"]
  jump = sc.where(bar > ref, sc.maximum(bar - ref, 1e-300), 1.0).log() / np.log(10) > 5 + sc.where(ref.abs() > 10, sc.maximum(ref.abs(), 10.0).log() / np.log(10), 1.0)
  better = (le(th, (1 - 1e-5) * l["theta_ref"], l["theta_ref"]) | le(bar - ref, -1e-8 * l["theta_ref"], ref)) & ~jump
  ok = better if soft else sc.where(ftype(l, al) & (l["theta_ref"] < l["theta_min"]), armijo(l, bar, al), better)
  ok = ok & (th <= l["theta_max"]) & sc.isfinite(bar)
  inside = to_float((c(np.arange(float(NFILTER))) < l["nf"]) & (bar > l["f_obj"]) & (th > l["f_theta"])).max() > 0.5
  return ok & ~inside, ok & inside


def augment(l, when):
  i = sc.equal(c(np.arange(float(NFILTER))), l["nf"]) & when
  return {**l, "f_obj": sc.where(i, l["bar_ref"] - 1e-8 * l["theta_ref"], l["f_obj"]), "f_theta": sc.where(i, (1 - 1e-5) * l["theta_ref"], l["f_theta"]), "nf": l["nf"] + to_float(when)}


def pd_error(mu, a, sl, su, dfx, dfs):
  co = (a["zl"] * sl - mu * c(LOW)).abs().sum() + (a["zu"] * su - mu * c(UPP)).abs().sum()
  return dfx.abs().sum() / NX + dfs.abs().sum() / NS + a["theta"] / (NE + NS) + co / NS


def dual_step(mu, a, d, s, al, ad, blo, bhi):
  _, _, rl, ru = recip(s, blo, bhi)
  l, u = mu * rl, mu * ru
  keep = lambda z, m: sc.maximum(sc.minimum(z, 1e10 * m), 1e-10 * m)
  return {"y": a["y"] + al * d["dy"], "yi": a["yi"] + al * d["dyi"], "zl": keep(a["zl"] + ad * d["dzl"], l), "zu": keep(a["zu"] + ad * d["dzu"], u)}


POINT, EVAL, STEPK = ("x", "s", "y", "yi", "zl", "zu"), ("f", "ge", "gs", "bar", "theta", "cinf"), ("dx", "dy", "dyi", "ds", "dzl", "dzu")
FILTER = ("f_obj", "f_theta", "nf")
fl = lambda x: c(float(x))


def trial(a, d, al, v):
  x, s = a["x"] + al * d["dx"], a["s"] + al * d["ds"]
  return {"x": x, "s": s, **evaluate({"x": x, "s": s, "par": v["par"], "blo": v["blo"], "bhi": v["bhi"], "mu": v["mu"]})}


REFS = ("theta_ref", "bar_ref", "gbd_ref", "theta_min", "theta_max")


def recover(o):
  """The full step was refused: correct it, shorten it, or fall back to a soft restoration step. `o` has the current
  point, its step, the stored watchdog point (w_), the references and the refused trial (t_)."""
  par = {k: o[k] for k in ("par", "blo", "bhi", "mu")}
  mu = o["mu"]
  refs = {k: o[k] for k in (*REFS, *FILTER)}
  # 1. second-order correction, only from the current point
  a, d = {k: o[k] for k in (*POINT, *EVAL)}, {k: o[k] for k in STEPK}
  want = o["finite"] & (o["theta"] <= o["t_theta"]) & ~o["use_sto"] & ~o["soft"]
  soc0 = {**{k: o["t_" + k] for k in ("x", "s", *EVAL)}, **d, "ce": a["ge"], "cs": a["gs"], "old": fl(np.inf), "th": o["t_theta"], "as": o["amax"], "n": fl(0), "ok": const_bool(False), "rej": o["rej"], "go": want}
  fixed = {**par, **refs, **{k: o[k] for k in (*J_KEYS, *F_KEYS, "bx", "by", "bdot", "D", "rl", "ru", "dfx", "dfs", "amax")}, **{"a_" + k: a[k] for k in ("x", "s", "zl", "zu")}}

  def soc_step(q, v):
    ce, cs_ = q["ce"] + q["as"] * q["ge"], q["cs"] + q["as"] * q["gs"]
    dn = newton({**{k: v[k] for k in (*J_KEYS, *F_KEYS, "bx", "by", "bdot", "D", "rl", "ru", "dfx", "dfs", "mu")}, "zl": v["a_zl"], "zu": v["a_zu"], "ge": ce, "gs": cs_})
    al = max_primal(v["mu"], v["rl"], v["ru"], dn["ds"])
    t = trial({"x": v["a_x"], "s": v["a_s"]}, dn, al, v)
    acc, rej = acceptable(v, t["theta"], t["bar"] + t["f"], v["amax"])
    n = q["n"] + 1
    return {**t, **dn, "ce": ce, "cs": cs_, "old": q["th"], "th": t["theta"], "as": al, "n": n, "ok": acc, "rej": q["rej"] | rej, "go": ~acc & (n < 4) & (t["theta"] < 0.99 * q["th"])}

  q = loop(lambda q, v: q["go"], soc_step, soc0, fixed, 4, "soc")
  # 2. backtracking, from the current point or, after a failed watchdog, from the stored one
  pick = lambda k: sc.where(o["use_sto"], o["w_" + k], o[k])
  base, db = {k: pick(k) for k in (*POINT, *EVAL)}, {k: pick(k) for k in STEPK}
  amax = sc.where(o["use_sto"], o["w_amax"], o["amax"])
  th, g = refs["theta_ref"], refs["gbd_ref"]
  gp = sc.where(g < 0, -g, 1.0)
  amin = sc.minimum(1e-5, 1e-8 * th / gp)
  amin = 0.05 * sc.where((g < 0) & (th > 0), sc.where(th <= refs["theta_min"], sc.minimum(amin, th**1.1 / gp**2.3), amin), 1e-5)
  bt0 = {**{k: q[k] for k in ("x", "s", *EVAL)}, "al": amax / 2, "ok": q["ok"], "rej": q["rej"], "n": fl(0)}

  def bt_step(q, v):
    al = sc.where(q["n"] > 0, q["al"] / 2, q["al"])
    t = trial({"x": v["b_x"], "s": v["b_s"]}, {"dx": v["dx"], "ds": v["ds"]}, al, v)
    acc, rej = acceptable(v, t["theta"], t["bar"] + t["f"], v["amax"])
    return {**t, "al": al, "ok": acc, "rej": q["rej"] | rej, "n": q["n"] + 1}

  bt = loop(lambda q, v: ~q["ok"] & (sc.where(q["n"] > 0, q["al"] / 2, q["al"]) > v["amin"]) & ~v["soft"], bt_step, bt0, {**par, **refs, "b_x": base["x"], "b_s": base["s"], "dx": db["dx"], "ds": db["ds"], "amax": amax, "amin": amin, "soft": o["soft"]}, 60, "backtrack")
  dn = {k: sc.where(q["ok"], q[k], db[k]) for k in STEPK}
  al = sc.where(q["ok"], q["as"], bt["al"])
  ad = max_dual(mu, base["zl"], base["zu"], dn["dzl"], dn["dzu"])
  new = {**{k: bt[k] for k in ("x", "s", *EVAL)}, **dual_step(mu, base, dn, bt["s"], al, ad, o["blo"], o["bhi"])}
  # 3. the soft restoration step
  sofar = {**new, "ok": bt["ok"], "orig": const_bool(False), "rej": bt["rej"]}
  sin = {**par, **refs, **{"b_" + k: base[k] for k in (*POINT, "theta")}, **db, "dfx": o["dfx"], "dfs": o["dfs"], "nrej": bt["rej"], **{"n_" + k: v for k, v in new.items()}}

  def soft_step(v):
    a, d = {k: v["b_" + k] for k in (*POINT, "theta")}, {k: v[k] for k in STEPK}
    sl, su, rl, ru = recip(a["s"], v["blo"], v["bhi"])
    al = sc.minimum(max_primal(v["mu"], rl, ru, d["ds"]), max_dual(v["mu"], a["zl"], a["zu"], d["dzl"], d["dzu"]))
    t = trial(a, d, al, v)
    t = {**t, **dual_step(v["mu"], a, d, t["s"], al, al, v["blo"], v["bhi"])}
    acc, rej = acceptable(v, t["theta"], t["bar"] + t["f"], fl(0), soft=True)
    J = derivatives({"x": t["x"], "par": v["par"]})
    dfx = add_jt({**{k: J[k] for k in J_KEYS}, "f": J["grad"], "y": t["y"], "yi": t["yi"]})["out"]
    tl, tu = distances(t["s"], v["blo"], v["bhi"])
    less = pd_error(v["mu"], t, tl, tu, dfx, t["zu"] - t["zl"] - t["yi"]) <= (1 - 1e-4) * pd_error(v["mu"], a, sl, su, v["dfx"], v["dfs"])
    return {**t, "ok": acc | less, "orig": acc, "rej": v["nrej"] | rej}

  from piqp_scaly.utils import Layout
  res = branch(bt["ok"], sin, soft_step, lambda v: {**{k: v["n_" + k] for k in (*POINT, *EVAL)}, "ok": const_bool(True), "orig": const_bool(False), "rej": v["nrej"]}, Layout.of(sofar), "soft")
  return {**{k: res[k] for k in (*POINT, *EVAL)}, "ok": res["ok"], "rej": res["rej"], "by_line": bt["ok"], "orig": res["orig"]}


SEARCH = ("wd_theta", "wd_bar", "wd_gbd", "wd_alpha", "wd_count", "short", "soft_count", "reject", "theta_min", "theta_max", *FILTER)
FLAGS = ("wd", "soft", "rej")


def iteration(q, par_):
  """One iteration: test, barrier update, factorization, step, search."""
  from piqp_scaly.utils import Layout
  par, blo, bhi = par_["par"], par_["blo"], par_["bhi"]
  J = derivatives({"x": q["x"], "par": par})
  dfx = add_jt({**{k: J[k] for k in J_KEYS}, "f": J["grad"], "y": q["y"], "yi": q["yi"]})["out"]
  dfs = q["zu"] - q["zl"] - q["yi"]
  sl, su, rl, ru = recip(q["s"], blo, bhi)
  err = optimality(fl(0), q, sl, su, dfx, dfs)
  done, out = (err <= TOL) & (q["cinf"] <= 1e-4), q["it"] > MAX_ITER
  carried = Layout.of(q)
  stop = lambda v: {**{k: v[k] for k in q}, "status": sc.where(v["done"], const_int(OK), const_int(MAXIT))}
  ops = {**q, **par_, **J, "dfx": dfx, "dfs": dfs, "sl": sl, "su": su, "rl": rl, "ru": ru, "done": done}
  return branch(done | out, ops, lambda v: advance(v, tuple(q)), stop, carried, "advance")


def advance(v, names):
  from piqp_scaly.utils import Layout
  q = {k: v[k] for k in names}
  J = {k: v[k] for k in J_KEYS}
  par, blo, bhi, dfx, dfs, sl, su, rl, ru = (v[k] for k in ("par", "blo", "bhi", "dfx", "dfs", "sl", "su", "rl", "ru"))
  # barrier parameter
  a = {k: q[k] for k in ("zl", "zu", "y", "yi", "cinf")}
  floor = min(TOL, 1e-4) / 11

  def lower(s, p):
    nw = sc.maximum(sc.minimum(0.2 * s["mu"], s["mu"] ** 1.5), floor)
    ch = sc.not_equal(nw, s["mu"])
    e = optimality(nw, p, p["sl"], p["su"], p["dfx"], p["dfs"])
    return {"mu": nw, "go": ch & (e < 10 * nw), "changed": s["changed"] | ch}

  start = {"mu": q["mu"], "go": optimality(q["mu"], a, sl, su, dfx, dfs) < 10 * q["mu"], "changed": const_bool(False)}
  m = loop(lambda s, p: s["go"], lower, start, {**a, "sl": sl, "su": su, "dfx": dfx, "dfs": dfs}, 30, "lower_mu")
  mu, changed = m["mu"], m["changed"]
  nf, reject, rej = sc.where(changed, 0.0, q["nf"]), sc.where(changed, 0.0, q["reject"]), q["rej"] & ~changed
  bar = barrier(q["s"], blo, bhi, mu)
  # factorization, with more regularization until the curvature is right
  H = hessians({"x": q["x"], "y": q["y"], "yi": q["yi"], "par": par})
  D0 = zz = q["zl"] * rl + q["zu"] * ru
  F0 = factor({**J, **H, "D": D0, "dw": fl(0)})
  Fk = (*F_KEYS, "ok")

  def more(s, p):
    first = s["dw"] <= 0
    dw = sc.where(first, sc.where(p["dw_last"] <= 0, 1e-4, sc.maximum(p["dw_last"] / 3, 1e-20)), s["dw"] * sc.where(p["dw_last"] <= 0, 100.0, 8.0))
    F = factor({**{k: p[k] for k in (*J_KEYS, "H0", "H", "HN")}, "D": p["zz"] + dw, "dw": dw})
    return {**{k: F[k] for k in Fk}, "dw": dw}

  F = loop(lambda s, p: ~s["ok"] & (s["dw"] <= 1e40), more, {**{k: F0[k] for k in Fk}, "dw": fl(0)}, {**J, **H, "zz": zz, "dw_last": q["dw_last"]}, 60, "regularize")
  dw, factored = F["dw"], F["ok"]
  D = zz + dw
  F = with_border(F, J)
  kkt = {**J, **F, "D": D, "rl": rl, "ru": ru, "dfx": dfx, "dfs": dfs, "mu": mu}
  d = newton({**kkt, "zl": q["zl"], "zu": q["zu"], "ge": q["ge"], "gs": q["gs"]})
  # search
  same_mu = sc.equal(mu, q["last_mu"])
  wd, short = q["wd"] & same_mu, sc.where(same_mu, q["short"], 0.0)
  cur = {**{k: q[k] for k in (*POINT, *EVAL)}, "bar": bar}
  gbd = v["grad"] @ d["dx"] + mu * ((ru - rl + 1e-5 * c(LOW - UPP)) @ d["ds"])
  amax = max_primal(mu, rl, ru, d["ds"])
  adual = max_dual(mu, q["zl"], q["zu"], d["dzl"], d["dzu"])
  small = sc.maximum((d["dx"].abs() / (q["x"].abs() + 1)).max(), (d["ds"].abs() / (q["s"].abs() + 1)).max())
  tiny = (small <= 10 * eps) & (q["theta"] <= 1e-4) & ~wd
  begin = ~wd & ~tiny & ~q["soft"] & (short >= 10)
  keep = lambda new, old: sc.where(begin, new, old)
  phi = bar + q["f"]
  l = {k: q[k] for k in ("f_obj", "f_theta")} | {"nf": nf}
  held = {"w_" + k: q["w_" + k] for k in (*POINT, *EVAL, *STEPK)}
  sto = branch(begin, {**{"c_" + k: cur[k] for k in (*POINT, *EVAL)}, **{"c_" + k: d[k] for k in STEPK}, **held}, lambda o: {k: o[k] for k in held}, lambda o: {k: o["c_" + k[2:]] for k in held}, Layout.of(held), "store")
  wds = {"wd_theta": keep(q["theta"], q["wd_theta"]), "wd_bar": keep(phi, q["wd_bar"]), "wd_gbd": keep(gbd, q["wd_gbd"]), "wd_alpha": keep(amax, q["wd_alpha"]), "wd_count": keep(0.0, q["wd_count"])}
  wd = wd | begin
  first = q["theta_max"] < 0
  l |= {"theta_ref": sc.where(wd, wds["wd_theta"], q["theta"]), "bar_ref": sc.where(wd, wds["wd_bar"], phi), "gbd_ref": sc.where(wd, wds["wd_gbd"], gbd)}
  l |= {"theta_max": sc.where(first, 1e4 * sc.maximum(1.0, l["theta_ref"]), q["theta_max"]), "theta_min": sc.where(first, 1e-4 * sc.maximum(1.0, l["theta_ref"]), q["theta_min"])}
  box = {"par": par, "blo": blo, "bhi": bhi, "mu": mu}
  t = trial(cur, d, amax, box)
  finite = sc.isfinite(t["theta"]) & sc.isfinite(t["f"]) & sc.isfinite(t["bar"])
  acc, r = acceptable(l, t["theta"], t["bar"] + t["f"], sc.where(wd, wds["wd_alpha"], amax))
  acc = acc & finite & ~q["soft"]
  rej = rej | (r & ~q["soft"])
  count = wds["wd_count"] + to_float(wd & ~acc)
  hold = wd & ~acc & finite & (count < 3)  # the watchdog takes the step although it was refused
  use_sto = wd & ~acc & ~hold
  took = acc | hold | tiny
  ops = {**{k: cur[k] for k in (*POINT, *EVAL)}, **d, **sto, **{"t_" + k: t[k] for k in ("x", "s", *EVAL)}, **kkt, **{k: l[k] for k in (*REFS, *FILTER)}, "par": par, "blo": blo, "bhi": bhi, "amax": amax, "adual": adual, "w_amax": wds["wd_alpha"], "use_sto": use_sto, "soft": q["soft"], "finite": finite, "rej": rej}
  result = {k: cur[k] for k in (*POINT, *EVAL)} | {"ok": acc, "rej": rej, "by_line": acc, "orig": acc}

  def full(o):
    return {**{k: o["t_" + k] for k in ("x", "s", *EVAL)}, **dual_step(o["mu"], o, o, o["t_s"], o["amax"], o["adual"], o["blo"], o["bhi"]), "ok": const_bool(True), "rej": o["rej"], "by_line": const_bool(True), "orig": const_bool(False)}

  n = branch(took, ops, recover, full, Layout.of(result), "recover")
  # what the search leaves behind
  line = n["by_line"] & ~tiny & ~hold  # accepted by the line search's test
  at = sc.where(use_sto, wds["wd_alpha"], amax)
  l = augment(l, (line & ~q["soft"] & ~(ftype(l, at) & armijo(l, n["bar"] + n["f"], at))) | (~n["by_line"] & ~q["soft"]))
  took_test = line | n["orig"]
  reject = sc.where(took_test, sc.where(n["rej"], reject + 1, 0.0), reject)
  clear = took_test & n["rej"] & (reject >= 5)
  softly = n["ok"] & ~n["by_line"] & ~n["orig"]
  soft_count = sc.where(q["soft"], q["soft_count"] + 1, 0.0)
  failed = ~n["ok"] | (soft_count > 10)
  status = sc.where(factored, sc.where(failed, const_int(RESTO), const_int(RUN)), const_int(STEP))
  return {
    **q, **{k: n[k] for k in (*POINT, *EVAL)}, **sto, **wds, "wd": hold, "wd_count": count, "mu": mu, "last_mu": mu, "dw_last": sc.where(dw > 0, dw, q["dw_last"]),
    "short": sc.where(q["soft"] | softly, short, sc.where(took, 0.0, short + 1)), "soft": softly, "soft_count": soft_count, "reject": reject, "rej": n["rej"] & ~took_test,
    "theta_min": l["theta_min"], "theta_max": l["theta_max"], "f_obj": l["f_obj"], "f_theta": l["f_theta"], "nf": sc.where(clear, 0.0, l["nf"]), "status": status, "it": q["it"] + 1,
  }  # fmt: skip


def bounds(par):
  t = np.zeros(NB); t[0] = 1
  lo, hi = c(t) * par[23] + c(np.where(t > 0, 0, M.LO[bvar])), c(t) * par[24] + c(np.where(np.isfinite(M.HI[bvar]) & (t == 0), M.HI[bvar], 0))
  room = lambda v: sc.minimum(1e-4, 1e-8 * sc.maximum(1.0, v.abs()))
  return sc.concat([c(np.zeros(NG)), lo - room(lo)]), sc.concat([c(np.full(NG, 1e-8)), c(UPP[NG:]) * (hi + room(hi))])


@sc.function
def shot_ipm(z: M.W, par: M.Par):
  blo, bhi = bounds(par)
  mu = fl(0.1)
  zero = c(np.zeros(NS))
  e = evaluate({"x": z, "s": zero, "par": par, "blo": blo, "bhi": bhi, "mu": mu})
  g, both = e["gs"], c(LOW * UPP)
  gap = 1e-2 * (bhi - blo)
  pad = lambda v: 1e-2 * sc.maximum(1.0, v.abs())
  s2 = sc.minimum(sc.maximum(g, blo + sc.minimum(pad(blo), gap)), bhi - sc.minimum(pad(bhi), gap))
  s1 = c(LOW) * sc.maximum(g, blo + pad(blo)) + c(UPP) * sc.minimum(g, bhi - pad(bhi))
  s = sc.where(both > 0.5, s2, s1)
  gs = g - s
  a = {"x": z, "s": s, "zl": c(LOW), "zu": c(UPP), "f": e["f"], "ge": e["ge"], "gs": gs, "bar": barrier(s, blo, bhi, mu), "theta": e["ge"].abs().sum() + gs.abs().sum(), "cinf": sc.maximum(sc.norm_inf(e["ge"]), sc.norm_inf(gs))}
  # least-squares multipliers
  J = derivatives({"x": z, "par": par})
  one = c(np.ones(NS))
  jac = {k: J[k] for k in J_KEYS}
  F = factor({**jac, "H0": c(np.zeros((7, 7))), "H": c(np.zeros((N - 1, 12, 12))), "HN": c(np.zeros((12, 12))), "D": one, "dw": fl(1)})
  _, y, yi = solve_kkt(J["grad"], c(np.zeros(NE)), a["zu"] - a["zl"], one, jac, with_border(F, J))
  good = F["ok"] & (sc.norm_inf(y) < 1e3) & (sc.norm_inf(yi) < 1e3)
  a |= {"y": sc.where(good, y, 0.0), "yi": sc.where(good, yi, 0.0)}
  state = {k: a[k] for k in (*POINT, *EVAL)}
  sizes = {"dx": NX, "dy": NE, "dyi": NS, "ds": NS, "dzl": NS, "dzu": NS}
  state |= {"w_" + k: c(np.zeros(state[k].shape)) for k in (*POINT, *EVAL)} | {"w_" + k: c(np.zeros(n)) for k, n in sizes.items()}
  state |= {k: fl(0) for k in SEARCH} | {k: const_bool(False) for k in FLAGS} | {"mu": mu, "last_mu": fl(-1), "dw_last": fl(0), "theta_min": fl(-1), "theta_max": fl(-1), "f_obj": c(np.zeros(NFILTER)), "f_theta": c(np.zeros(NFILTER)), "status": const_int(RUN), "it": fl(0)}
  q = loop(lambda q, p: sc.equal(q["status"], const_int(RUN)), iteration, state, {"par": par, "blo": blo, "bhi": bhi}, MAX_ITER + 3, "iterate")
  return q["x"], q["f"], q["status"], q["it"], q["cinf"]
