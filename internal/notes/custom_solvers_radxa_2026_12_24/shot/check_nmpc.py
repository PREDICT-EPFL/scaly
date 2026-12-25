import time, numpy as np, nmpc_scaly as M
d = dict(np.load("nmpc_calls.npz"))
t = time.time(); s = M.solver(); print("build", round(time.time() - t, 2))
W, cost, it, ok, ms, fe = [], [], [], [], [], []
sel = np.arange(len(d["p"]))
for i in sel:
  z, *_ = s(d["p"][i], x0=d["w0"][i]); st = s.stats()
  W.append(z); it.append(st.iter); ok.append(st.to_solver_status().ok); cost.append(st.obj); ms.append(st.t_total*1e3 if hasattr(st,"t_total") else np.nan); fe.append(st.t_fe*1e3)
if True: print(st)
W, cost, it, ok, ms, fe = map(np.array, (W, cost, it, ok, ms, fe)); v, cold = d["valid"][sel], d["cold"][sel]
np.savez("nmpc_scaly_host.npz", W=W, cost=cost, it=it, ok=ok)
same = np.abs(cost - d["cost"][sel]) < 1e-3 * (1 + np.abs(d["cost"][sel]))
for name, m in (("warm", ~cold), ("cold", cold)):
  print(name, m.sum(), "ok", ok[m].mean().round(3), "casadi valid", v[m].mean().round(3), "same cost where valid", same[m & v].mean().round(4),
        "| iters", np.percentile(it[m], [50, 90, 100]), "casadi", np.percentile(d["iters"][sel][m], [50, 90, 100]), "same iters", (it == d["iters"][sel])[m].mean().round(3),
        "| ms", np.percentile(ms[m], [50, 90, 100]).round(3), "fe", np.median(fe[m]).round(3), "casadi", np.percentile(1e3*d["t"][sel][m], [50, 90, 100]).round(2))
print("w diff where valid & same", np.percentile(np.abs(W - d["w"][sel])[v & same].max(1), [50, 99, 100]))
