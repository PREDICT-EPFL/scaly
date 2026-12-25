from pathlib import Path
import sys, time, nipm_scaly as S
from scaly.codegen import write_module
out, w = sys.argv[1], int(sys.argv[2]); t = time.time()
m = write_module(S.shot_ipm, Path(out), vector_width=w); print(out, round(time.time() - t, 1), "s", m.header_name)
