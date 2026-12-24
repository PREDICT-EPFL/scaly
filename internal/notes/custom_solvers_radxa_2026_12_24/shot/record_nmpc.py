"""Run the original shot planner on stored starts and keep every NLP solve: inputs, guess, result."""
import os, pickle, sys, time
from pathlib import Path
here = Path(__file__).resolve().parent
sim = here / "hh/src/holohover_simulator/python-sim"
os.chdir(sim); sys.path.insert(0, str(sim))
import numpy as np
from holohover_planner.shot_mpc import shot_nlp, shot_selector
from holohover_planner import shot_planner
calls, ticks = [], []
orig = shot_nlp.ShotNLP.solve
def solve(self, w0, p, t_lo, t_hi, cold=False):
  s = orig(self, w0, p, t_lo, t_hi, cold)
  calls.append(dict(tick=len(ticks), w0=np.array(w0), p=np.array(p), t_lo=float(t_lo), t_hi=float(t_hi), cold=cold, w=s.w, cost=s.cost,
                    status=s.status, iters=s.iters, t=s.t_wall, valid=s.valid, viol=s.viol, slack=s.slack))
  holder["nlp"] = self
  return s
shot_nlp.ShotNLP.solve = solve
holder = {}
up = shot_selector.ShotSelector.update
def update(self, *a, **k):
  n = len(calls); r = up(self, *a, **k)
  ticks.append(dict(first=n, n=len(calls) - n, kind=self.logs[-1].kind, chosen=self.logs[-1].chosen))
  return r
shot_selector.ShotSelector.update = update
import controllers
from simulation.episode import run_episode
from simulation.setup import load_config, load_starts, physics_from_config, start_state
import main as M, inspect
config = load_config(); config["controller"] = "shot_mpc"
# The real table, robot and puck (the ROS nodes' YAML), with their contact and wall friction. The simulated
# collisions stay elastic: the warm starts then see a plant that differs from the model, as on the table.
from controllers.shot_mpc import frames
real = frames.load_parameters(frames.PLANNER_CONFIG)
inset = 2 * real["table.wall_inset"]
config["table"].update(width=real["table.width"] - inset, height=real["table.height"] - inset, goal_width=real["table.goal_width"])
config["robot"]["mass"] = real["robot.mass"]; config["puck"]["mass"] = real["puck.mass"]
config["simulation"]["u_limits"] = list(real["robot.force_max"])
frames.planner_parameters = lambda config: dict(real)
physics = physics_from_config(config)
factory = controllers.load(config, 0) if len(inspect.signature(controllers.load).parameters) > 1 else controllers.load(config)
starts = load_starts(config["evaluation"]["starts"]) if isinstance(config["evaluation"]["starts"], str) else None
out = []
for e in range(int(sys.argv[1])):
  init = start_state(config, starts[e]); n = len(ticks)
  r = run_episode(config, physics, factory.new(physics, init), init, config["evaluation"]["duration"], stop_on_goal=True, record=False)
  out.append(r["outcome"]); print(e, r["outcome"], len(ticks) - n, "updates", flush=True)
nlp = holder["nlp"]
pickle.dump(dict(calls=calls, ticks=ticks, P=vars(nlp.P), idx=nlp.idx, outcomes=out), open(here / "nmpc_calls.pkl", "wb"))
it = np.array([c["iters"] for c in calls]); t = 1e3 * np.array([c["t"] for c in calls]); cold = np.array([c["cold"] for c in calls])
for n, m in (("warm", ~cold), ("cold", cold)):
  print(n, m.sum(), "valid", np.mean([c["valid"] for c in np.array(calls)[m]]).round(3), "iters", np.percentile(it[m], [50, 90, 100]), "ms", np.percentile(t[m], [50, 90, 100]).round(2))
k = np.array([x["n"] for x in ticks]); print("solves per update", np.bincount(k))
