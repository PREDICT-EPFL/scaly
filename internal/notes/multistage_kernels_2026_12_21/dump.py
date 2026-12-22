# real setup data for M=2 T=10: every field of the state, as a C header
import sys,re,numpy as np
import osc_mass as o
from piqp_scaly import build_solver
q=o.problem(10,2)
s=build_solver(q["P"],q["A"],q["G"],**{a:q[a] for a in("h_l","h_u","x_l","x_u")},settings=o._settings(),backend=o._backend("sparse_multistage"),name="t")
st=s.setup(s.values(**q))
flat=lambda t:[l for p in t for l in flat(p)] if isinstance(t,(tuple,list)) else [np.asarray(t).ravel()]
L=flat(st)
hdr=open(sys.argv[1]).read()
names=re.findall(r'double data\[(\d+)\]; \} osc_mass_sparse_multistage_T10_solve_((?:problem|preconditioner|kkt)\w*)_t;',hdr)
assert len(names)==len(L),(len(names),len(L))
with open('data.h','w') as f:
  for (n,name),a in zip(names,L):
    if not name.startswith('kkt_') or name.startswith('kkt_system'): continue
    assert a.size==int(n),(name,a.size,n)
    f.write(f"static const double {name[4:]}[{n}] __attribute__((aligned(64))) = {{{','.join(map(repr,map(float,a)))}}};\n")
    d=a.size; nz=int((a!=0).sum()); print(f"{name[4:]:8s} {d:4d} entries {nz:4d} nonzero ({nz/d:.0%})")
