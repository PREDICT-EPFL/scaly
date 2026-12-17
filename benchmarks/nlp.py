"""Cases for the sparse derivatives of an NLP: the Lagrangian Hessian and the constraint Jacobian a solver asks for.

Each kernel is taken from Scaly's solver descriptor and from CasADi's ``nlpsol`` oracle in several
encodings, and each is checked against one dense reference. A problem states its Scaly and CasADi
formulations, its sizes and its sampled values, and ``nlp_cases`` returns its cases.

CasADi's generated C is called from a Scaly Function through ``sc.extern``, so the harness measures
every case the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, partial
import os
from pathlib import Path
import tempfile
from typing import Annotated, Any

import numpy as np

import scaly as sc
from scaly.function.concrete import ConcreteFunction
from scaly.solvers.graph import solver_descriptor
from benchmarks.harness.case import Case, Sample


class HyperDual:
  __slots__ = ("v", "e1", "e2", "e12")

  def __init__(self, v: float, e1: float = 0.0, e2=0.0, e12=0.0):
    self.v, self.e1, self.e2, self.e12 = v, e1, e2, e12

  @staticmethod
  def _lift(other) -> HyperDual | None:
    # Arrays are left to NumPy, which then applies the operator elementwise.
    if isinstance(other, np.ndarray):
      return None
    return other if isinstance(other, HyperDual) else HyperDual(float(other))

  def __add__(self, other):
    o = self._lift(other)
    if o is None:
      return NotImplemented
    return HyperDual(self.v + o.v, self.e1 + o.e1, self.e2 + o.e2, self.e12 + o.e12)

  __radd__ = __add__

  def __neg__(self) -> HyperDual:
    return HyperDual(-self.v, -self.e1, -self.e2, -self.e12)

  def __sub__(self, other):
    o = self._lift(other)
    return NotImplemented if o is None else self + (-o)

  def __rsub__(self, other):
    return NotImplemented if isinstance(other, np.ndarray) else self._lift(other) + (-self)

  def __mul__(self, other):
    o = self._lift(other)
    if o is None:
      return NotImplemented
    return HyperDual(
      self.v * o.v, self.e1 * o.v + self.v * o.e1, self.e2 * o.v + self.v * o.e2, self.e12 * o.v + self.e1 * o.e2 + self.e2 * o.e1 + self.v * o.e12
    )

  __rmul__ = __mul__

  def _apply(self, f: float, df: float, d2f: float) -> HyperDual:
    return HyperDual(f, df * self.e1, df * self.e2, df * self.e12 + d2f * self.e1 * self.e2)

  def __truediv__(self, other):
    o = self._lift(other)
    if o is None:
      return NotImplemented
    return self * o._apply(1.0 / o.v, -1.0 / o.v**2, 2.0 / o.v**3)

  def __rtruediv__(self, other):
    return NotImplemented if isinstance(other, np.ndarray) else self._lift(other) / self

  def __pow__(self, n) -> HyperDual:
    return self._apply(self.v**n, n * self.v ** (n - 1), n * (n - 1) * self.v ** (n - 2))

  def sin(self) -> HyperDual:
    return self._apply(np.sin(self.v), np.cos(self.v), -np.sin(self.v))

  def cos(self) -> HyperDual:
    return self._apply(np.cos(self.v), -np.sin(self.v), -np.cos(self.v))

  def tanh(self) -> HyperDual:
    t = np.tanh(self.v)
    return self._apply(t, 1.0 - t * t, -2.0 * t * (1.0 - t * t))

  def exp(self) -> HyperDual:
    e = np.exp(self.v)
    return self._apply(e, e, e)

  def sqrt(self) -> HyperDual:
    s = np.sqrt(self.v)
    return self._apply(s, 0.5 / s, -0.25 / (s * self.v))


def lagrangian_hessian_np(fn: Callable[[np.ndarray], Sequence], x: np.ndarray, lam: np.ndarray) -> np.ndarray:
  """Dense Hessian of ``dot(lam, fn(x))`` at ``x``.

  ``fn`` receives an object array of ``HyperDual`` and must be written with NumPy operators and the
  ``np.sin``-style ufuncs, which dispatch to the methods above elementwise.
  """
  x, lam = np.asarray(x, dtype=np.float64), np.asarray(lam, dtype=np.float64).reshape(-1)
  n = x.size
  hess = np.zeros((n, n), dtype=np.float64)
  for i in range(n):
    xs = np.empty(n, dtype=object)
    for j in range(n):
      e2 = np.zeros(n)
      e2[j] = 1.0
      xs[j] = HyperDual(float(x[j]), 1.0 if j == i else 0.0, e2, np.zeros(n))
    total = HyperDual(0.0)
    for weight, out in zip(lam, fn(xs), strict=True):
      total = total + float(weight) * out
    hess[i] = total.e12
  return hess


def check_dense_reference(
  compact,
  rows,
  cols,
  expected,
  shape: tuple[int, int],
  *,
  label: str,
  layout: str = "full",
) -> None:
  """Compare a compact result with a dense reference at the pattern's coordinates.

  ``full`` checks every position in the matrix, which also catches a nonzero reference entry
  omitted by the pattern. A triangular Hessian intentionally omits the reflected half, so
  ``lower`` and ``upper`` compare every position in the selected triangle and treat a missing
  coordinate as zero.
  """
  expected = np.asarray(expected, dtype=np.float64).reshape(-1)
  if expected.size != shape[0] * shape[1]:
    raise RuntimeError(f"{label}: expected dense {shape}, got {expected.shape}")
  n_rows, n_cols = shape
  for row in range(n_rows):
    if np.isnan(expected[row * n_cols : (row + 1) * n_cols]).any():
      raise RuntimeError(f"{label}: reference contains NaN - fix the sample inputs before benchmarking")
  compact = np.asarray(compact, dtype=np.float64).reshape(-1)
  rows = np.asarray(rows, dtype=np.int64).reshape(-1)
  cols = np.asarray(cols, dtype=np.int64).reshape(-1)
  if compact.size != rows.size or rows.size != cols.size:
    raise RuntimeError(f"{label}: compact result has {compact.size} values for {rows.size} coordinates")
  if layout not in {"full", "lower", "upper"}:
    raise ValueError(f"{label}: unsupported dense-reference layout {layout!r}")
  if np.any(rows < 0) or np.any(rows >= shape[0]) or np.any(cols < 0) or np.any(cols >= shape[1]):
    raise RuntimeError(f"{label}: compact pattern contains a coordinate outside {shape}")
  if layout == "lower" and np.any(rows < cols):
    raise RuntimeError(f"{label}: lower layout contains an upper-triangle coordinate")
  if layout == "upper" and np.any(rows > cols):
    raise RuntimeError(f"{label}: upper layout contains a lower-triangle coordinate")
  flat = rows * shape[1] + cols
  if np.unique(flat).size != flat.size:
    raise RuntimeError(f"{label}: compact pattern contains duplicate coordinates")
  entries = sorted(
    ((int(row), int(col), float(value)) for row, col, value in zip(rows, cols, compact, strict=True)),
    key=lambda entry: (entry[0], entry[1]),
  )
  cursor = 0

  def check_value(row: int, col: int, got: float, want: float) -> None:
    matches = np.isclose(got, want, atol=1e-9, rtol=1e-9)
    matches |= got == want  # inf == inf must pass without producing NaN in a diff
    matches |= np.isnan(got) & np.isnan(want)
    if not matches:
      raise RuntimeError(f"{label}: dense[{row},{col}]={got:.17g}, expected {want:.17g}")

  def check_zero_run(row: int, start: int, stop: int) -> None:
    if start >= stop:
      return
    expected_run = expected[row * n_cols + start : row * n_cols + stop]
    matches = np.isclose(expected_run, 0.0, atol=1e-9, rtol=1e-9)
    matches |= expected_run == 0.0  # exact zero also covers signed zero
    if not np.all(matches):
      bad = int(np.flatnonzero(~matches)[0])
      col = start + bad
      raise RuntimeError(f"{label}: dense[{row},{col}]=0, expected {expected[row * n_cols + col]:.17g}")

  for row in range(n_rows):
    if layout == "lower":
      start, stop = 0, min(row + 1, n_cols)
    elif layout == "upper":
      start, stop = row, n_cols
    else:
      start, stop = 0, n_cols
    col = start
    while cursor < len(entries) and entries[cursor][0] == row:
      _, entry_col, entry_value = entries[cursor]
      check_zero_run(row, col, entry_col)
      check_value(row, entry_col, entry_value, expected[row * n_cols + entry_col])
      col = entry_col + 1
      cursor += 1
    check_zero_run(row, col, stop)
  if cursor != len(entries):
    raise RuntimeError(f"{label}: compact pattern contains a coordinate outside the selected {layout} region")


@dataclass(frozen=True)
class DenseReference:
  """Check one compact derivative result against a dense reference."""

  expected: np.ndarray
  rows: np.ndarray
  cols: np.ndarray
  shape: tuple[int, int]
  label: str
  layout: str

  def __call__(self, index: int, outputs: tuple[np.ndarray, ...]) -> None:
    (result,) = outputs
    check_dense_reference(result, self.rows, self.cols, self.expected, self.shape, label=self.label, layout=self.layout)


def mixed_sign_multipliers(count: int) -> np.ndarray:
  """Multipliers of mixed sign, so the Hessian is not dominated by the objective block alone."""
  return np.linspace(-0.75, 0.75, count)


@dataclass(frozen=True)
class Encoding:
  """How a CasADi formulation states the NLP: with ``sym`` (``ca.SX`` or ``ca.MX``) symbols, each stage
  a call of one stage Function (``calls``), the stages mapped with ``Function.map`` (``mapped``), and
  the network layer of every stage batched into one product (``gemm``)."""

  sym: Any
  calls: bool = False
  mapped: bool = False
  gemm: bool = False


def _encoding(name: str) -> Encoding:
  import casadi as ca

  return {
    "sx": Encoding(ca.SX),
    "mx": Encoding(ca.MX),
    "call_mx": Encoding(ca.MX, calls=True),
    "map_sx": Encoding(ca.SX, calls=True, mapped=True),
    "mx_gemm": Encoding(ca.MX, gemm=True),
  }[name]


def repeat_stage(stage, count: int, args: tuple, *, mapped: bool):
  """``count`` calls of a CasADi stage Function on the columns of ``args``, mapped serially or called one by one."""
  import casadi as ca

  if mapped:
    return stage.map(count, "serial")(*args)
  return ca.horzcat(*(stage(*(arg[:, i] for arg in args)) for i in range(count)))


# The oracle IPOPT calls for each kernel and the output it requests. CasADi's nlp_jac_g also has g as
# output 0 for the separate eval_g callback, and IPOPT passes a null pointer for it in eval_jac_g.
_ORACLES = {"hess": ("nlp_hess_l", 0), "jac": ("nlp_jac_g", 1)}


def casadi_oracle(name: str, z, p, cost, constraints, kernel: str, *, expand: bool, cse: bool = False):
  """Build CasADi's IPOPT oracles and return the one IPOPT calls for ``kernel``.

  ``nlpsol`` builds the whole oracle set, so construction covers what the optimizer sees. CasADi has
  no ``cse`` option for ``nlpsol``; applying ``ca.cse`` to the NLP expressions first is the reachable
  equivalent.
  """
  import casadi as ca

  if cse:
    cost, constraints = ca.cse([cost, constraints])
  options = {"expand": expand, "ipopt.print_level": 0, "ipopt.sb": "yes", "print_time": False}
  return ca.nlpsol(name, "ipopt", {"x": z, "p": p, "f": cost, "g": constraints}, options).get_function(_ORACLES[kernel][0])


def casadi_function(fn, name: str, output: int) -> sc.Function:
  """CasADi's generated C for ``fn`` as a Scaly Function named ``name``, with ``fn``'s inputs and its output ``output``.

  The adapter passes a null pointer for every other output and carves CasADi's integer work array
  from the end of the extern workspace.
  """
  import casadi as ca

  with tempfile.TemporaryDirectory() as directory:
    cwd = Path.cwd()
    os.chdir(directory)
    try:
      generator = ca.CodeGenerator(f"{name}.c", {"with_header": True, "casadi_int": "int"})
      generator.add(fn)
      generator.generate()
    finally:
      os.chdir(cwd)
    source, header = (Path(directory, f"{name}.{suffix}").read_text() for suffix in "ch")
  names = [fn.name_in(i).replace(":", "_") for i in range(fn.n_in())]
  results = ", ".join("out" if i == output else "0" for i in range(fn.n_out()))
  adapter = f"""#include "{name}.h"

void {name}_extern({", ".join(f"const casadi_real* {arg}" for arg in names)}, casadi_real* out, casadi_real* w) {{
  const casadi_real* arg[{fn.sz_arg()}] = {{{", ".join(names)}}};
  casadi_real* res[{fn.sz_res()}] = {{{results}}};
  {fn.name()}(arg, res, {f"(casadi_int*)(w + {fn.sz_w()})" if fn.sz_iw() else "0"}, w, 0);
}}
"""
  library = sc.CLibrary(name, sources={f"{name}.c": source, f"{name}_extern.c": adapter}, headers={f"{name}.h": header})
  inputs = tuple(Annotated[sc.VectorXd, fn.nnz_in(i), arg] for i, arg in enumerate(names))
  result = Annotated[sc.VectorXd, fn.nnz_out(output), fn.name_out(output)]
  call = sc.extern(library, f"{name}_extern", inputs=inputs, outputs=result, workspace=fn.sz_w() + -(-fn.sz_iw() // 2))
  # One tuple parameter, since the number of inputs depends on the oracle.
  return sc.Function.build(lambda args: call(*args), (sc.Tup.of(*inputs),), outputs=result, name=name)


@dataclass(frozen=True)
class _Kernel:
  function: sc.Function | ConcreteFunction
  rows: np.ndarray
  cols: np.ndarray
  shape: tuple[int, int]
  layout: str
  coloring_width: int | str


@dataclass(frozen=True, eq=False)
class _NLP:
  scaly: Callable[[int], sc.Solver]
  casadi: Callable[[int, Encoding], tuple]
  values: Callable[[int, str], tuple[Mapping[str, np.ndarray], np.ndarray]]
  casadi_names: Mapping[str, str]
  cse: bool


def _scaly_kernel(solver: sc.Solver, kernel: str) -> _Kernel:
  descriptor = solver_descriptor(solver.function.instantiate())
  function = getattr(descriptor, kernel)
  sparsity = getattr(descriptor, f"{kernel}_sparsity")
  if not isinstance(function, ConcreteFunction) or sparsity is None:
    raise TypeError(f"{descriptor.name} has no Scaly {kernel} kernel")
  assert function.outputs[0].type.pattern is sparsity.canonicalize()[0]
  layout = "lower" if kernel == "hess" else "full"
  return _Kernel(function, np.asarray(sparsity.rows), np.asarray(sparsity.cols), sparsity.shape, layout, function.output_coloring_widths[0])


@cache
def _kernel(nlp: _NLP, kernel: str, implementation: str, size: int) -> _Kernel:
  if implementation == "scaly":
    return _scaly_kernel(nlp.scaly(size), kernel)
  encoding = implementation.removeprefix("casadi_")
  name = f"{implementation}_{nlp.casadi_names[kernel]}{size}"
  z, p, cost, constraints = nlp.casadi(size, _encoding(encoding))
  # Expanding MX would replace the call and map encodings with the scalar one.
  fn = casadi_oracle(name, z, p, cost, constraints, kernel, expand=encoding == "sx", cse=nlp.cse).transform({})
  output = _ORACLES[kernel][1]
  rows, cols = fn.sparsity_out(output).get_triplet()
  layout = "upper" if kernel == "hess" else "full"
  if layout == "upper" and any(row > col for row, col in zip(rows, cols, strict=True)):
    raise RuntimeError(f"CasADi {fn.name()!r} Hessian output is not upper triangular")
  return _Kernel(casadi_function(fn, name, output), np.asarray(rows), np.asarray(cols), tuple(fn.size_out(output)), layout, "")


def _build(nlp: _NLP, kernel: str, implementation: str, size: int):
  return _kernel(nlp, kernel, implementation, size).function


def _sample(nlp: _NLP, kernel: str, implementation: str, size: int, function: ConcreteFunction) -> Sample:
  built = _kernel(nlp, kernel, implementation, size)
  values, expected = nlp.values(size, kernel)
  # Both implementations name the multipliers lam:f and lam:g. The first input is the decision
  # vector, which each implementation names differently.
  names = [name.replace(":", "_") for name in function.input_names]
  names[0] = names[0] if names[0] in values else "z"
  inputs = tuple(values[name] for name in names)
  reference = DenseReference(np.asarray(expected, dtype=np.float64).reshape(-1), built.rows, built.cols, built.shape, implementation, built.layout)
  reference(0, (reference.expected.reshape(built.shape)[built.rows, built.cols],))
  return Sample((inputs,), reference, columns=dict(layout=built.layout, nnz=len(built.rows), coloring_width=built.coloring_width))


def nlp_cases(
  problem: str,
  sizes: tuple[int, ...],
  *,
  scaly: Callable[[int], sc.Solver],
  casadi: Callable[[int, Encoding], tuple],
  values: Callable[[int, str], tuple[Mapping[str, np.ndarray], np.ndarray]],
  casadi_names: Mapping[str, str],
  encodings: Sequence[str] = ("sx", "mx", "call_mx", "map_sx"),
  cse: bool = False,
) -> tuple[Case, ...]:
  """The cases ``<problem>/<kernel>/scaly`` and ``<problem>/<kernel>/casadi_<encoding>`` for each kernel in ``casadi_names``.

  ``scaly`` builds the Scaly solver at a size. ``casadi`` returns the decision vector, parameters,
  cost and constraints in CasADi for a size and encoding. ``values`` returns, for a size and kernel
  (``"hess"`` or ``"jac"``), the input values by name, with the decision vector as ``z``, and the
  dense reference. ``casadi_names`` gives each kernel's CasADi function name without its encoding
  prefix and size suffix. ``cse`` applies ``ca.cse`` to the CasADi formulation.
  """
  nlp = _NLP(scaly, casadi, values, dict(casadi_names), cse)
  return tuple(
    Case(f"{problem}/{kernel}/{implementation}", sizes, partial(_build, nlp, kernel, implementation), partial(_sample, nlp, kernel, implementation))
    for kernel in casadi_names
    for implementation in ("scaly", *(f"casadi_{encoding}" for encoding in encodings))
  )
