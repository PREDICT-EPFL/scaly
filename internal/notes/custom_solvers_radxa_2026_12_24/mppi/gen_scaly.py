"""Export the MPPI update from the example in f64 and f32 for several sample counts and vector widths."""
import re
from pathlib import Path
from scaly.codegen import write_module
here = Path(__file__).resolve().parent
src = (here.parents[3] / "examples/mppi_pendulum.py").read_text()
f32 = re.sub(r"(Scalar|Vector2|VectorX|MatrixX)(64|d)\b", lambda m: m[1] + ("32" if m[2] == "64" else "f"), src)
f32 = f32.replace("sc.const(np.zeros(1))", "sc.const(np.zeros(1, np.float32))")
for n in (256, 1024, 4096, 16384):
  for kind, text, widths in (("f64", src, (1, 2)), ("f32", f32, (1, 4))):
    ns = {"__name__": "mppi"}
    exec(compile(text.replace("SAMPLES, HORIZON, STEPS, DT = 256", f"SAMPLES, HORIZON, STEPS, DT = {n}"), kind, "exec"), ns)
    for w in widths:
      d = here / f"gen/{n}/{kind}_w{w}"; d.mkdir(parents=True, exist_ok=True)
      write_module(ns["mppi_update"], d, vector_width=w)
