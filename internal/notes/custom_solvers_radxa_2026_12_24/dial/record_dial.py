"""Run the JAX DIAL planner on stored starts; keep planner calls: inputs, the noise it drew, its results and per-sample costs."""
import os, sys, time
from pathlib import Path
here = Path(__file__).resolve().parent; sim = here / "hh/src/holohover_simulator/python-sim"
os.chdir(sim); sys.path.insert(0, str(sim))
import numpy as np, jax, jax.numpy as jnp, interpax, scipy.interpolate as si
import controllers
from controllers.dial import controller as C, planner as PL, rollout as R
from controllers.dial.follower import build_lqr_controller
from controllers.pd import home_state
from simulation.episode import run_episode
from simulation.setup import load_config, load_starts, physics_from_config, start_state
config = load_config(); config["controller"] = "dial"; physics = physics_from_config(config); d = config["dial"]
H, K, N, Nw = d["H"], d["n_knots"], d["N"], d["Nw"]
kt, ct = np.arange(K+1)/(K+1), np.arange(H)/H
blocks = [np.array(d["path_planning_scale"])*np.exp(-(K-k)/(d["beta2"]*K)) for k in range(K)] + [np.array([d["tf_scale"]])]
base = np.concatenate(blocks); covs = [np.diag(base*np.exp(-i/(d["beta1"]*N))) for i in range(N)]
umax = jnp.array(config["simulation"]["u_limits"])
lqr = build_lqr_controller(home_state(config, 1), config, physics); enemy = lambda x: jnp.zeros(3)
# spline maps: samples = A knots + r rate (start slope given), and the plan's own (not-a-knot at both ends)
A = np.stack([si.CubicSpline(kt, e, bc_type=((1, 0.0), "not-a-knot"))(ct) for e in np.eye(K+1)], 1)
r = si.CubicSpline(kt, np.zeros(K+1), bc_type=((1, 1.0), "not-a-knot"))(ct); A2 = np.stack([si.CubicSpline(kt, e)(ct) for e in np.eye(K+1)], 1)
@jax.jit
def first_costs(W, x0, k0, rate, mean, tfm, tfp):
  tf = jnp.clip(W[:, -1] + tfm, 0, 5.0); kn = jnp.clip(W[:, :-1].reshape(Nw, K, 3) + mean, -umax, umax)
  def ctl(k, rt): return interpax.CubicSpline(jnp.array(kt), jnp.vstack((k0, k)), axis=0, bc_type=((1, rt), "not-a-knot"), check=False)(jnp.array(ct))
  u = jax.vmap(ctl)(kn, rate*tf[:, None]/tfp)
  _, c, b = jax.vmap(R.rollout_dial, in_axes=(None, 0, 0, 0, None, None, None, None, None, None))(x0, u, kn, tf, physics, H, 25, 0.04, lqr, enemy)
  return c, b
calls = []; factory = controllers.load(config); starts = load_starts(config["evaluation"]["starts"]); times = []
def wrap(ctrl):
  f = ctrl.planner
  def planner(key, x0, spline, tf, cost, ph):
    t = time.perf_counter(); out = jax.block_until_ready(f(key, x0, spline, tf, cost, ph)); times.append(time.perf_counter()-t)
    k, Ws = key, []
    for i in range(N): k, s = jax.random.split(k); Ws.append(jax.random.multivariate_normal(s, mean=jnp.zeros(3*K+1), cov=jnp.array(covs[i], dtype=jnp.float32), shape=(Nw,)))
    k0, rate, mean = spline(0.0), spline.derivative()(0.0), spline(jnp.array(kt))[1:]
    c, b = first_costs(Ws[0], x0, k0, rate, mean, tf, tf)
    calls.append(dict(x0=x0, k0=k0, rate=rate, mean=mean, tf=tf, W=np.stack(Ws), knots=out[1](jnp.array(kt))[1:], tf_out=out[3], cost=out[4], valid=out[8], cost0=c, seq0=b, att=ctrl.mode == controllers.ATT))
    return out
  ctrl.planner = planner; return ctrl
outcomes = []
for e in range(int(sys.argv[1])):
  init = start_state(config, starts[e]); n = len(calls); res = run_episode(config, physics, wrap(factory.new(physics, init)), init, 1.5, stop_on_goal=True, record=False)
  outcomes.append(res["outcome"]); print(e, res["outcome"], len(calls)-n, "plans", flush=True)
c0 = np.array([c["cost0"] for c in calls]); print("heading to goal", np.isfinite(c0).mean(1).round(2)); print("Mac JAX ms per plan", np.percentile(1e3*np.array(times[2:]), [50, 90]).round(1))
sel = np.linspace(0, len(calls)-1, 24).astype(int)
Kq = np.array(jax.jacobian(lqr)(jnp.zeros(18)))[:, :6]
print("LQR gain", Kq.round(4))
with open(here / "dial/calls.bin", "wb") as f:
  np.array([len(sel), Nw, N, H], np.int32).tofile(f)
  for a in (A, r, A2, Kq, np.array(home_state(config, 1)), np.sqrt(base)): a.astype(np.float32).tofile(f)
  for i in sel:
    c = calls[i]
    for k in ("x0", "k0", "rate", "mean", "tf", "knots", "tf_out", "cost", "valid", "cost0", "seq0", "W"): np.asarray(c[k]).astype(np.float32).tofile(f)
with open(here / "dial/all.bin", "wb") as f:  # every call, without the noise: for timings with the C noise
  for c in calls:
    for k in ("x0", "k0", "rate", "mean", "tf", "knots", "tf_out", "cost", "valid"): np.asarray(c[k]).astype(np.float32).tofile(f)
bad = [i for i, c in enumerate(calls) if np.isnan(c["cost0"]).any()]; print("calls whose first diffusion step has a NaN cost:", len(bad))
print("saved", len(sel), "of", len(calls), "attacking", sum(calls[i]["att"] for i in sel), "valid", sum(bool(calls[i]["valid"]) for i in sel))
