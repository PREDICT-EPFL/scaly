"""Compile a random program, run it, and compare its results with NumPy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Annotated, Any

import numpy as np
import scaly as sc
from scaly.codegen.aot import VectorWidth, render_c_module
from scaly.codegen.jit import compile_flags
from scaly.codegen.toolchain import find_c_compiler, no_avx512_flags, no_gather_flags, no_if_convert_flags, no_slp_flags
from scaly.function.concrete import ConcreteFunction
from tests.compilers import c_compiler

from . import numpy_scaly
from .programs import Program

NATIVE = compile_flags()
if _COMPILER := find_c_compiler():  # the JIT adds these too, since some compilers have bugs
  NATIVE += tuple(flag for flags in (no_avx512_flags, no_gather_flags, no_slp_flags, no_if_convert_flags) for flag in flags(_COMPILER.command))
_SANITIZE = ("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-DCHECK_ADDRESSES")
_KEEP = tempfile.TemporaryDirectory()  # the runners, for as long as the tests run


def _type(shape: tuple[int, ...], dtype: str) -> Any:
  return Annotated[sc.DenseTensor, sc.TensorType(shape, getattr(sc.dtypes, "bool_" if dtype == "bool" else dtype))]


def load(source: str, library: Any, name: str = "program") -> Any:
  """The function ``program`` of ``source`` under the given name. Its operations come from ``library``: ``scaly`` or its stand-in."""
  scope: dict[str, Any] = {"sc": library, "np": np, "T": _type}
  exec(source.replace("def program(", f"def {name}("), scope)
  return scope[name]


def reference(source: str, inputs: Sequence[np.ndarray]) -> list[np.ndarray]:
  out = load(source, numpy_scaly)(*map(numpy_scaly.const, inputs))
  return [np.asarray(x) for x in (out if isinstance(out, tuple) else (out,))]


@cache
def runner(flags: tuple[str, ...]) -> str | None:
  """The compiled runner, or nothing where these flags do not work. One runner serves every program of its flags."""
  path = Path(_KEEP.name, f"runner{len(list(Path(_KEEP.name).iterdir()))}")
  command = [*c_compiler(), *flags, str(Path(__file__).with_name("runner.c")), "-ldl", "-o", str(path)]
  if subprocess.run(command, capture_output=True).returncode or subprocess.run([path], capture_output=True).returncode != 2:
    return None
  return str(path)


def sanitizers() -> tuple[str, ...]:
  """Flags that stop a program at a bad address or undefined behaviour, or the usual ones where they do not work."""
  return _SANITIZE if runner(_SANITIZE) else NATIVE


@dataclass(frozen=True)
class Job:
  """A function to run at some points, and arrays with the shapes and dtypes of its results."""

  fun: Any
  points: Sequence[Sequence[np.ndarray]]
  like: Sequence[np.ndarray]
  width: VectorWidth = "auto"
  frame_budget: int = 65536


def execute(jobs: Sequence[Job], flags: tuple[str, ...]) -> list[list[list[np.ndarray]]]:
  """The results of each job at each of its points. The jobs share one library, since a new one is slow to load on macOS."""
  program, asked = runner(flags), []
  assert program is not None
  with tempfile.TemporaryDirectory() as work:
    for job in jobs:
      module = render_c_module(job.fun, vector_width=job.width, frame_budget=job.frame_budget)
      name = module.fun.name
      # Each workspace is its own type, and the sanitizer of Clang stops a call through a pointer of another type.
      run = f"int {name}_run(const void **arg, void **res, void *w) {{ return {name}_abi((const void *const *)arg, res, w); }}"
      size = f"const size_t {name}_workspace_size = sizeof({name}_workspace_t);"
      Path(work, f"{name}.c").write_text(f"{module.body}\n{size}\n{run}\n")
      sizes = " ".join(str(x.nbytes) for x in (*job.points[0], *job.like))
      asked += [f"{name} {len(job.points[0])} {len(job.like)} {len(job.points)} {sizes}\n".encode(), *(x.tobytes() for xs in job.points for x in xs)]
    sources = sorted(Path(work).iterdir())
    # About one program in five hundred has megabytes of C, for which GCC needs minutes and gigabytes when it optimizes.
    # LLVM 19, and so Apple Clang 17, crashes on one in a few thousand. GCC 15 can take over 20 minutes for a maximum written out as
    # 1,600 terms when the sanitizers are on, so each file gets five minutes of processor time. Past it the compiler is stopped, children included.
    large = any(path.stat().st_size > 1_000_000 for path in sources)
    for level in [["-O0"]] if large else [[], ["-O0"]]:
      command = [*c_compiler(), "-w", *flags, *level, "-shared", "-fPIC", *(path.name for path in sources), "-lm", "-o", "library.so"]
      limited = ["sh", "-c", 'ulimit -t 300; exec "$@"', "sh", *command]
      built = subprocess.run(limited, cwd=work, capture_output=True, text=True, timeout=1200)
      if not built.returncode:
        break
    assert not built.returncode, built.stderr
    run = subprocess.run([program, f"{work}/library.so"], input=b"".join(asked), capture_output=True, timeout=60)
  assert not run.returncode, f"the program stopped with {run.returncode}: {run.stderr.decode()[:3000]}"
  results, at = [], 0
  for job in jobs:
    results.append([])
    for _ in job.points:
      results[-1].append([])
      for x in job.like:
        results[-1][-1].append(np.frombuffer(run.stdout, x.dtype, x.size, at).reshape(x.shape))
        at += x.nbytes
  return results


def check(programs: Sequence[Program], widths: Sequence[VectorWidth], flags: tuple[str, ...], *, frame_budget: int = 65536) -> None:
  """Run each program at each lane width. Every result must equal NumPy's exactly.

  A frame budget of zero puts every array of a program in the workspace, which starts as NaN like the stack.
  """
  jobs, expected = [], []
  for j, program in enumerate(programs):
    points = program.points(12)
    results = [reference(program.source, xs) for xs in points]
    jobs += [Job(load(program.source, sc, f"program{j}_{width}"), points, results[0], width, frame_budget) for width in widths]
    expected += [results] * len(widths)
  for job, runs, wanted in zip(jobs, execute(jobs, flags), expected, strict=True):
    for xs, got, want in zip(job.points, runs, wanted, strict=True):
      for k, (g, w) in enumerate(zip(got, want, strict=True)):
        # Any byte but zero reads as true, so a flag that nothing wrote would pass as one.
        same = np.array_equal(g.view("u1"), w) if w.dtype == bool else np.array_equal(g, w)
        assert same, f"result {k} at width {job.width} for the inputs {xs}:\n{g}\nNumPy gives\n{w}"


def _derivatives(program: Program, name: str, pair: tuple[int, int]) -> ConcreteFunction:
  """The results, their derivatives along the directions ``d`` and those of the results weighted by ``w``.

  The Jacobian and the Hessian are those of one result with respect to one input, the ``pair``, each found in every way.
  """
  xs = [sc.sym(f"x{j}", k.shape, dtype=k.dtype) for j, k in enumerate(program.inputs)]
  ds = {j: sc.sym(f"d{j}", xs[j].shape, dtype=xs[j].type.dtype) for j in _free(program)}
  ws = [sc.sym(f"w{j}", k.shape, dtype=k.dtype) for j, k in enumerate(program.outputs)]
  ys = load(program.source, sc)(*xs)
  ys = ys if isinstance(ys, tuple) else (ys,)
  parts = {j: [sc.jvp(y, xs[j], d) for y in ys] for j, d in ds.items()}
  k, j = pair
  y, z, d = ys[k].reshape((ys[k].size,)), xs[j], ds[j]
  y, v = y.cast("float64"), d.reshape((d.size,))
  cost = (ws[k].reshape((ws[k].size,)).cast("float64") * y * y).sum()  # squared, so that a linear result has a second derivative too
  outputs = [
    *ys,
    *(sum(row[1:], row[0]) for row in zip(*parts.values(), strict=True)),
    *sc.vjp(ys, [xs[j] for j in ds], ws),
    parts[j][k].reshape(y.shape).cast("float64"),
    sc.jacobian(y, z).reshape((y.size, z.size)) @ v.cast("float64"),
    sc.sparse_jacobian(y, z) @ v.cast("float64"),
    sc.jvp(sc.gradient(cost, z), z, d).reshape(v.shape).cast("float64"),
    sc.gradient(sc.jvp(cost, z, d), z).reshape(v.shape).cast("float64"),
    (sc.hessian(cost, z).reshape((z.size, z.size)) @ v).cast("float64"),
    (sc.sparse_hessian(cost, z) @ v).cast("float64"),
  ]
  inputs = [*xs, *ds.values(), *ws]
  return ConcreteFunction._from_exprs(name, inputs, outputs, [str(x.name) for x in inputs], [f"o{j}" for j in range(len(outputs))])


def _free(program: Program) -> list[int]:
  """The inputs that have a derivative."""
  return [j for j, k in enumerate(program.inputs) if k.dtype.startswith("float")]


def _reference(program: Program, point: Sequence[np.ndarray], among: Sequence[int]) -> tuple[list[np.ndarray], list[np.ndarray]]:
  """NumPy's results and derivatives for ``point``, which holds the inputs, then the directions. Only the inputs ``among`` move."""
  n, free = len(program.inputs), _free(program)
  ds = [point[n + free.index(j)] if j in among else None for j in range(n)]
  xs = [x if x.dtype == np.int64 else x.astype(np.float64) for x in point[:n]]
  return numpy_scaly.along(load(program.source.replace("float32", "float64"), numpy_scaly), xs, ds)


def _dependent(program: Program, point: Sequence[np.ndarray]) -> tuple[int, int]:
  """A result and an input it changes with, the last ones there are."""
  slopes = {j: _reference(program, point, [j])[1] for j in _free(program)}
  pairs = [(k, j) for k in range(len(program.outputs)) for j in slopes if np.any(slopes[j][k])]
  return pairs[-1] if pairs else (len(program.outputs) - 1, len(program.inputs) - 1)


def check_derivatives(programs: Sequence[Program], widths: Sequence[VectorWidth], flags: tuple[str, ...]) -> None:
  """Compare the results and their derivatives with NumPy's, and the ways to find a derivative with each other."""
  jobs = []
  for j, program in enumerate(programs):
    free = [program.inputs[k] for k in _free(program)]
    rng = np.random.default_rng(program.seed)
    points = [[*xs, *(np.asarray(rng.integers(-4, 5, k.shape), k.dtype) for k in (*free, *program.outputs))] for xs in program.points(6)]
    pair = _dependent(program, points[-1])
    row, column = np.empty(math.prod(program.outputs[pair[0]].shape)), np.empty(math.prod(program.inputs[pair[1]].shape))
    like = [np.empty(k.shape, k.dtype) for k in (*program.outputs, *program.outputs, *free)] + [row] * 3 + [column] * 4
    jobs += [(program, pair[0], Job(_derivatives(program, f"program{j}_{width}", pair), points, like, width)) for width in widths]
  for (program, result, job), runs in zip(jobs, execute([job for *_, job in jobs], flags), strict=True):
    n, m, free = len(program.inputs), len(program.outputs), _free(program)
    for point, got in zip(job.points, runs, strict=True):
      d, w = point[n : n + len(free)], point[n + len(free) :]
      values, forward, adjoint, matrices = got[:m], got[m : 2 * m], got[2 * m : 2 * m + len(free)], got[2 * m + len(free) :]
      where = f"at width {job.width} for the inputs {point}"
      for k, (value, slope) in enumerate(zip(*_reference(program, point, free), strict=True)):
        _close(values[k], value, f"result {k} is wrong {where}")
        _close(forward[k], slope, f"the derivative of result {k} is wrong {where}")
      one, other = (np.concatenate([np.ravel(a.astype(float) * b) for a, b in zip(*p, strict=True)]) for p in ((forward, w), (adjoint, d)))
      _close(one.sum(), other.sum(), f"forward and reverse mode disagree {where}", np.concatenate([one, other]))
      for k, name in ((1, "the dense Jacobian"), (2, "the sparse Jacobian")):
        _close(matrices[k], matrices[0], f"{name} and forward mode disagree {where}")
      for k, name in ((4, "the gradient of the derivative"), (5, "the dense Hessian"), (6, "the sparse Hessian")):
        terms = np.append(matrices[3], w[result].astype(float) * values[result].astype(float) ** 2)  # of the cost, which can cancel
        _close(matrices[k], matrices[3], f"{name} and the derivative of the gradient disagree {where}", terms)


def _close(got: Any, want: Any, message: str, size: Any = None) -> None:
  """Compare up to rounding, which is relative to the largest entry, or to the largest of the terms in ``size``.

  Rounding in float32 grows along nested scans, to 2e-5 in one program of sixteen steps.
  """
  scale = 1 + np.abs(want if size is None else size).max(initial=0)
  assert np.allclose(got, want, rtol=0, atol=1e-4 * scale), f"{message}:\n{got}\n{want}"
