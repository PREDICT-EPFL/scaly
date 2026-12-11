import sys, re
sys.path.insert(0, "examples")
from scaly.codegen.aot import render_c_source
from piqp_scaly import Settings, build_solver
from piqp_scaly.benchmark_problems import oscillating_masses
from piqp_scaly.multistage import SPARSE_MULTISTAGE
N = int(sys.argv[1])
q = oscillating_masses(N)
s = build_solver(q.P, q.A, q.G, q.h_l, q.h_u, settings=Settings(), backend=SPARSE_MULTISTAGE, name=f"osc{N}")
src = render_c_source(getattr(s, sys.argv[2]))
open(sys.argv[3], "w").write(src)
tabs = sorted(((int(sz), nm) for nm, sz in re.findall(r"static const (?:u?int\w+|bool) (\w+)\[(\d+)\]", src)), reverse=True)
print(len(src), tabs[:12])
