import sys,numpy as np, osc_mass as o
from piqp_scaly import build_solver
q=o.problem(10,2); s=build_solver(q["P"],q["A"],q["G"],**{a:q[a] for a in("h_l","h_u","x_l","x_u")},settings=o._settings(),backend=o._backend("sparse_multistage"),name="t")
st,sol,info=s.solve(s.setup(s.values(**q))); flat=lambda t:[l for p in t for l in flat(p)] if isinstance(t,(tuple,list)) else [np.asarray(t).ravel()]
np.save(sys.argv[1],np.concatenate(flat(sol)).astype(float)); print(int(st), [int(v[0]) for v in flat(info)[:1]])
