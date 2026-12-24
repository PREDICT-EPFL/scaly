"""The generated solver against recorded CasADi solutions: check_nipm.py [step] [calls.npz]. The sample holds every 25th of the 2,003 solves."""
import sys, time
import numpy as np, nipm_scaly as S
d = np.load(sys.argv[2] if len(sys.argv) > 2 else "sample_calls.npz"); step = int(sys.argv[1]) if len(sys.argv) > 1 else 1
t = time.time(); S.shot_ipm(d["w0"][0], d["p"][0]); print("first call (generate, compile, run)", round(time.time() - t, 1), "s")
same = it = n = nv = resto = 0; worst = []
for i in range(0, len(d["w0"]), step):
  x, f, st, k, viol = S.shot_ipm(d["w0"][i], d["p"][i]); n += 1; it += int(k) == d["iters"][i]; resto += int(st) == 9
  if d["valid"][i]: e = abs(x - d["w"][i]).max(); nv += 1; same += e < 1e-6; worst.append((e, i, int(st), int(k), int(d["iters"][i])))
print(f"{n} solves: same iterations {it}, restoration wanted {resto}, same solution {same}/{nv}"); print([(f"{a:.1e}", *r) for a, *r in sorted(worst)[-8:]])
