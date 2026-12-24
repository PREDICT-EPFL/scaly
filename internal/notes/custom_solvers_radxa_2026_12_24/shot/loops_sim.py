"""Closed loop in python-sim with the two planner loops running on their own, each with its own latency.
  loops_sim.py NAME FIRST COUNT outer_steps outer_latency inner_steps inner_latency rough(0/1) [record]
All in control steps of 10 ms. inner_steps 0: no inner loop. A loop's plan starts from the state at its start and
reaches the controller (the tracker, 100 Hz, true state) `latency` later; a loop never starts before it has ended."""
import json, os, pickle, sys
from pathlib import Path
here = Path(__file__).resolve().parent; sim = here / "hh/src/holohover_simulator/python-sim"
os.chdir(sim); sys.path.insert(0, str(sim))
import numpy as np
name, first, count, o_every, o_lat, i_every, i_lat, rough = sys.argv[1], *map(int, sys.argv[2:9]); record = len(sys.argv) > 9
from holohover_planner.shot_mpc import shot_nlp
from holohover_planner.shot_mpc.model import flight_after, gate_spin, puck_segments
from holohover_planner.shot_planner import advance
import controllers
from controllers.shot_mpc import frames
from controllers.shot_mpc.controller import ShotController, ShotFactory
from controllers.shot_mpc.frames import XY, state_world_to_table
from holohover_control.plan import Plan
from holohover_planner.shot_planner import PlanSet
from simulation.episode import run_episode
from simulation.setup import load_config, load_starts, physics_from_config, start_state
calls, ticks = [], []
orig = shot_nlp.ShotNLP.solve
def solve(self, w0, p, t_lo, t_hi, cold=False):
  s = orig(self, w0, p, t_lo, t_hi, cold)
  if record: calls.append(dict(tick=len(ticks), w0=np.array(w0), p=np.array(p), t_lo=float(t_lo), t_hi=float(t_hi), cold=cold, w=s.w, cost=s.cost, iters=s.iters, t=s.t_wall, valid=s.valid))
  return s
shot_nlp.ShotNLP.solve = solve

class Loops(ShotController):
  def __init__(self, *a, seed=0, **k):
    super().__init__(*a, **k); self.pending, self.free, self.rng, self.epoch, self.pause, self.bias = [], {"outer": 0, "inner": 0}, np.random.default_rng(seed), 0, -1.0, None
  def notify_contact(self, t):
    if t < self.pause: return
    self.pause = t + self.P.contact_cooldown; self.epoch += 1; self.pending = []; self.planner.reset_plan(); self.controller.on_plan(None, t)
  def solve(self, kind, i, t, robot, puck):
    pl, sel, P, fr = self.planner, self.planner.selector, self.P, self.planner.frame
    plan = pl.plan; u = fr.vec_to_planner(self.u_prev[:2])
    pos, vel = puck[:2].copy(), puck[3:5].copy()
    if rough: pos += self.rng.normal(0, .001, 2); vel += self.rng.normal(0, .02, 2)
    xR = np.concatenate([fr.pos_to_planner(robot[:2]), fr.vec_to_planner(robot[3:5])])
    q, v = fr.pos_to_planner(pos), fr.vec_to_planner(vel); spin = (0.0, 0.0)
    key = sel.key_prev; n = len(calls)
    commit = plan if plan is not None and (kind == "inner" and plan.remaining(t) < P.t_commit) else None
    new = sel.update(t, xR, u, puck_segments(q, v, P, P.segments, 0.0), outer=kind == "outer", commit=commit, spin=spin)
    if record: ticks.append(dict(first=n, n=len(calls) - n, kind=kind, i=i, episode=self.ep))
    if plan is not None and plan.key is None: pl.reset_plan(); self.controller.on_plan(None, t); new = None
    elif plan is not None: sel.key_prev = plan.key  # the outer choice counts once it has arrived
    else: sel.key_prev = None
    lat = o_lat if kind == "outer" else i_lat
    self.free[kind] = i + lat
    if new is not None: self.pending.append((i + lat, kind, self.epoch, new))
  def step(self, i, state):
    t = i * self.dt; pl = self.planner; state = np.asarray(state, float); robot = state_world_to_table(state[:6], self.P); puck = state_world_to_table(state[12:18], self.P)
    def deliver():
      for item in [x for x in self.pending if x[0] <= i]:
        self.pending.remove(item); _, kind, epoch, new = item
        if epoch != self.epoch or new.key is None: continue
        if kind == "inner" and (pl.plan is None or new.key != pl.plan.key): continue
        if kind == "outer" and pl.plan is not None and pl.plan.remaining(t) < self.P.t_commit: continue
        if kind == "outer" and pl.plan is not None and new.key == pl.plan.key and new.t0 < pl.plan.t0: continue  # the inner loop's is fresher
        pl.plan = new; pl.selector.key_prev = new.key; self.controller.on_plan(Plan.from_candidate(pl.candidate(new.label, new)), t)
        self.plan_history.append((t, new.label, new.tf))
    deliver()
    if pl.plan is not None and pl.plan.remaining(t) < -self.P.plan_expiry: pl.reset_plan(); self.controller.on_plan(None, t)
    left = pl.plan.remaining(t) if pl.plan is not None else np.inf
    if t >= self.pause and left > self.P.t_stop_replan:
      committed = left < self.P.t_commit
      if i % o_every == 0 and i >= self.free["outer"] and not (committed and i_every): self.solve("inner" if committed else "outer", i, t, robot, puck)
      if i_every and pl.plan is not None and i % i_every == 0 and i >= self.free["inner"]: self.solve("inner", i, t, robot, puck)
    deliver()
    F = np.clip(self.controller.step(t, robot) * self.mass, -self.F_max, self.F_max)
    self.u_prev = F / self.mass
    return F * (0.92 if rough else 1.0)

config = load_config(); config["controller"] = "shot_mpc"
real = frames.load_parameters(frames.PLANNER_CONFIG); inset = 2 * real["table.wall_inset"]
config["table"].update(width=real["table.width"] - inset, height=real["table.height"] - inset, goal_width=real["table.goal_width"])
config["robot"]["mass"] = real["robot.mass"]; config["puck"]["mass"] = real["puck.mass"]; config["simulation"]["u_limits"] = list(real["robot.force_max"])
frames.planner_parameters = lambda c: dict(real)
physics = physics_from_config(config); factory = ShotFactory(config, workers=0); starts = load_starts(config["evaluation"]["starts"])
out = []
for e in range(first, first + count):
  init = start_state(config, starts[e]); c = Loops(config, factory.P, factory.nlp, factory.tracker, verbose=False, seed=e); c.ep = e
  r = run_episode(config, physics, c, init, config["evaluation"]["duration"], stop_on_goal=True, record=False)
  out.append((e, r["outcome"], r.get("t_goal"), len(set(h[1] for h in c.plan_history))))
if record: pickle.dump(dict(calls=calls, ticks=ticks), open(here / f"{name}.pkl", "wb"))
(here / "results/loops").mkdir(parents=True, exist_ok=True)
json.dump(out, open(here / f"results/loops/{name}_{rough}_{first}.json", "w"))
print(name, "rough" if rough else "clean", first, {k: [x[1] for x in out].count(k) for k in sorted({x[1] for x in out})}, "median goal time", np.median([x[2] for x in out if x[1] == "goal"]) if any(x[1] == "goal" for x in out) else None)
