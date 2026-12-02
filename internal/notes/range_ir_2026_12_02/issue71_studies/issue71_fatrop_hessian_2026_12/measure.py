"""Build the paper M=6 Fatrop stage derivatives at an archived Scaly revision."""

from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
from types import ModuleType

ROOT = Path(__file__).resolve().parents[3]
CFLAGS = ("-O2", "-march=native", "-fno-math-errno")


def december_paper():
  path = ROOT / "internal/notes/issue71_affine_derivatives_2026_12/measure.py"
  spec = importlib.util.spec_from_file_location("december_fatrop", path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def set_control_passes(args):
  from scaly.passes import program

  pipeline = list(program.PASS_PIPELINE)
  if args.omit_pass:
    assert args.omit_pass in dict(pipeline), args.omit_pass
    pipeline = [(name, run) for name, run in pipeline if name != args.omit_pass]
  if args.historical_affine:
    path = "src/scaly/passes/program/delinearize_loops.py"
    source = subprocess.check_output(["git", "show", f"6aa1e6b4:{path}"], cwd=ROOT, text=True)
    source = source.replace(", ProgramOp.BREAK_IF", "")
    assert sha256(source.encode()).hexdigest() == "208e7224f9a1c1990931642455d553ead69d32d48eb9bd08162a767870bacdca"
    source = source.replace(", stmt.dtype)", ", dtype=stmt.dtype)").replace(", node.dtype)", ", dtype=node.dtype)")
    module = ModuleType("scaly.passes.program._investigation_delinearize")
    exec(compile(source, path, "exec"), module.__dict__)
    position = next(i for i, (name, _) in enumerate(pipeline) if name == "pack_workspace")
    pipeline.insert(position, ("investigation_delinearize", module.delinearize_loops))
  program.PASS_PIPELINE = tuple(pipeline)


def build(args):
  import numpy as np

  import scaly as sc
  from scaly.codegen import write_module
  from scaly.solvers._stage import stage_oracles
  from scaly.utils.names import c_ident

  if args.omit_pass or args.historical_affine:
    set_control_passes(args)
  if args.december:
    paper = december_paper()
    problem = paper.paper_chain(6).stage_problem()
    sample, reference = paper.sample_and_reference(6, args.kernel)
  else:
    import november_paper as paper

    problem = paper.stage_problem(6, 25, guard=args.guard, box_bounds=args.box_bounds)
    sample, reference = paper.sample_and_reference(6, 25, args.kernel, box_bounds=args.box_bounds)
  fun = getattr(stage_oracles(problem), args.kernel)
  out = args.out
  out.mkdir(parents=True, exist_ok=True)
  module = write_module(fun, out, cpu="native", lanes=args.lanes, vector_libm="glibc")
  symbol = c_ident(fun.name)
  header = (out / module.header_name).read_text()
  typed = f"{symbol}_abi(" in header
  sources = [module.source_name]
  if typed:
    inputs = ", ".join(f"arg[{i}]" for i in range(len(sample)))
    outputs = ", ".join(f"res[{i}]" for i in range(len(reference)))
    (out / "adapter.c").write_text(
      f'#include "{module.header_name}"\n'
      "int bench_entry(const double **arg, double **res, int *iw, double *w, int mem) {\n"
      f"  static {symbol}_workspace_t workspace;\n"
      f"  const void *inputs[] = {{{inputs}}};\n"
      f"  void *outputs[] = {{{outputs}}};\n"
      "  (void)iw; (void)w; (void)mem;\n"
      f"  return {symbol}_abi(inputs, outputs, &workspace);\n"
      "}\n"
    )
    sources.append("adapter.c")
    symbol = "bench_entry"
  assert tuple(x.shape for x in sample) == tuple(x.shape for x in fun.inputs)
  assert all(expected.shape == actual.shape or expected.size == actual.size == 0 for expected, actual in zip(reference, fun.outputs, strict=True))
  (out / "reference.bin").write_bytes(b"".join(x.astype(np.float64).tobytes() for x in reference))
  sizes = [len(sample), len(reference), 0 if typed else module.workspace_size, 0, 0, 0, *(x.size for x in (*sample, *reference))]
  (out / "inputs.bin").write_bytes(np.array(sizes, dtype=np.int64).tobytes() + b"".join(x.astype(np.float64).tobytes() for x in sample))
  commands = [
    ["gcc", *CFLAGS, "-g", "-shared", "-fPIC", *sources, "-o", "kernel.so", "-lmvec", "-lm"],
    ["gcc", "-O2", str(Path(__file__).with_name("time_kernel.c")), "-ldl", "-o", "time_kernel"],
  ]
  with (out / "compile.log").open("w") as log:
    for command in commands:
      print(" ".join(command), file=log, flush=True)
      subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
  (out / "entry").write_text(symbol + "\n")
  info = {
    "scaly_path": str(Path(sc.__file__).resolve()),
    "symbol": symbol,
    "lanes": args.lanes,
    "kernel": args.kernel,
    "december": args.december,
    "guard": args.guard,
    "box_bounds": args.box_bounds,
    "historical_affine": args.historical_affine,
    "omit_pass": args.omit_pass,
    "input_shapes": [x.shape for x in sample],
    "output_shapes": [x.shape for x in reference],
    "input_data_sha256": sha256(b"".join(x.astype(np.float64).tobytes() for x in sample)).hexdigest(),
    "source_bytes": (out / module.source_name).stat().st_size,
    "source_sha256": sha256((out / module.source_name).read_bytes()).hexdigest(),
    "workspace": module.workspace_size,
    "workspace_unit": "bytes" if typed else "doubles",
  }
  print(json.dumps(info), flush=True)
  (out / "build.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out", type=Path)
  parser.add_argument("--december", action="store_true")
  parser.add_argument("--guard", action="store_true")
  parser.add_argument("--box-bounds", action="store_true")
  parser.add_argument("--lanes", type=lambda value: value if value == "auto" else int(value), default=8)
  parser.add_argument("--kernel", choices=("hess", "jac"), default="hess")
  parser.add_argument("--omit-pass", choices=("combine_scatter_sums", "fuse_elementwise"))
  parser.add_argument("--historical-affine", action="store_true")
  build(parser.parse_args())
