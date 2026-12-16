from __future__ import annotations

import contextlib
import csv
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import random
import statistics
import subprocess
import os
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
import shutil
import signal
import sys
import time

import numpy as np

from scaly.function.concrete import ConcreteFunction
from scaly.function.model import as_concrete
from scaly.ir.layout import DenseLayout
import scaly as sc
from scaly.codegen.abi import c_ident
from scaly.codegen.aot import render_c_module
from scaly.codegen.toolchain import native_recipe
from scaly.ir.expr import is_map, topo
from scaly.ir.program import walk_program, ProgramNode, ProgramOp
from scaly.solvers.graph import solver_descriptor
from benchmarks.harness import ROOT, constant_tables, gbench, object_bytes, object_constant_symbols, vector_libm
from benchmarks.harness.correctness import DenseReference, read_outputs, write_inputs
from benchmarks.harness.provenance import collect, write, require_headline_settings
from benchmarks.problems import chain, npmpc, race_cars

_CASADI_STAGES = ("scaly", "casadi_sx", "casadi_mx", "casadi_call_mx", "casadi_map_sx")
# The gemm encoding batches the dense network layer of every repetition into one product.
_CASADI_GEMM = "casadi_mx_gemm"

InputSets = tuple[tuple[np.ndarray, ...], ...]
Check = Callable[[int, tuple[np.ndarray, ...]], None]


@dataclass(frozen=True, eq=False)
class Sample:
  """ABI-ordered input sets, their correctness check, and the size of any prepared solver state."""

  inputs: InputSets
  check: Check
  state_bytes: int = 0


@dataclass(frozen=True)
class Problem:
  """A sized kernel and a sampler that supplies ABI-ordered input leaves and a result check."""

  sizes: tuple[int, ...]
  axis: str
  backends: tuple[str, ...]
  build: Callable[..., dict]
  sample: Callable[[int, dict], Sample]


FIELDS = [
  "process_id",
  "repetition",
  "backend_order",
  "problem",
  "size",
  "backend",
  "layout",
  "codegen_ms",
  "source_bytes",
  "source_constant_bytes",
  "executable_bytes",
  "executable_constant_bytes",
  "source_lines",
  "input_index",
  "inputs_sha256",
  "input_bytes",
  "output_bytes",
  "workspace_bytes",
  "state_bytes",
  "stack_bytes",
  "frame_bytes",
  "vector_width",
  "argument_pointers",
  "result_pointers",
  "dispatch_trip_count",
  "dispatch_workspace",
  "dispatch_arithmetic",
  "coloring_width",
  "nnz",
  "compile_ms",
  "kernel_compile_ms",
  "wrapper_compile_ms",
  "link_ms",
  "compile_status",
  "runtime_ns",
  "runtime_status",
  "note",
  "build_ms",
  "render_ms",
]

_ARITHMETIC_OPS = frozenset(
  {
    ProgramOp.ADD,
    ProgramOp.SUB,
    ProgramOp.MUL,
    ProgramOp.DIV,
    ProgramOp.MOD,
    ProgramOp.NEG,
    ProgramOp.SIN,
    ProgramOp.COS,
    ProgramOp.TAN,
    ProgramOp.ASIN,
    ProgramOp.ACOS,
    ProgramOp.ATAN,
    ProgramOp.SINH,
    ProgramOp.COSH,
    ProgramOp.TANH,
    ProgramOp.ERF,
    ProgramOp.EXP,
    ProgramOp.LOG,
    ProgramOp.SQRT,
    ProgramOp.ABS,
    ProgramOp.FLOOR,
    ProgramOp.CEIL,
    ProgramOp.POW,
    ProgramOp.ATAN2,
    ProgramOp.MINIMUM,
    ProgramOp.MAXIMUM,
  }
)


class CodegenTimeout(RuntimeError):
  pass


@contextlib.contextmanager
def codegen_deadline(seconds: float):
  def handler(signum, frame):  # noqa: ARG001
    raise CodegenTimeout(f"codegen exceeded {seconds:.0f}s")

  if seconds <= 0 or sys.platform == "win32":
    yield
    return
  previous = signal.signal(signal.SIGALRM, handler)
  signal.setitimer(signal.ITIMER_REAL, seconds)
  try:
    yield
  finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)


def _send_codegen(connection, function, args, kwargs, finish):
  try:
    result = function(*args, **kwargs)
    if finish is not None:
      # Tell the parent codegen finished before sampling, checking and timing in this process.
      connection.send((True, None))
      result = finish(result)
    connection.send((True, result))
  except Exception as error:
    connection.send((False, error))
  finally:
    connection.close()


def generate_with_deadline(function, args, kwargs, seconds: float, *, finish=None):
  if sys.platform != "win32" or seconds <= 0:
    with codegen_deadline(seconds):
      result = function(*args, **kwargs)
    return result if finish is None else finish(result)
  context = multiprocessing.get_context("spawn")
  receiver, sender = context.Pipe(duplex=False)
  process = context.Process(target=_send_codegen, args=(sender, function, args, kwargs, finish))
  process.start()
  sender.close()
  try:
    if not receiver.poll(seconds):
      raise CodegenTimeout(f"codegen exceeded {seconds:.0f}s")
    ok, result = receiver.recv()
    if ok and finish is not None:
      ok, result = receiver.recv()
    if not ok:
      raise result
    return result
  finally:
    receiver.close()
    process.join(timeout=1)
    if process.is_alive():
      subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
      process.terminate()
    process.join()


def row(**values) -> dict[str, object]:
  out: dict[str, object] = {field: "" for field in FIELDS}
  out.update({"size": 0, "compile_status": "", "runtime_status": "", **values})
  return out


def _static_trip_count(rng: ProgramNode) -> int | None:
  start, stop, step = rng.args
  if any(node.op != ProgramOp.CONST_INT for node in (start, stop, step)) or int(step.attrs["value"]) <= 0:
    return None
  span = int(stop.attrs["value"]) - int(start.attrs["value"])
  return max(0, -(-span // int(step.attrs["value"])))


def _dispatch_metrics(fun: ConcreteFunction, prog: ProgramNode) -> tuple[int | str, int | str, int | str]:
  """Return the retained mapped range trip count, workspace, and arithmetic per iteration.

  A function mapped over several axes (race-car stages ``N`` and ``N+1``, unbumpercars cars and
  pairs) groups its dispatch loops by trip count and reports the family whose trip count times
  per-iteration arithmetic is largest; the arithmetic column is that family's per-iteration figure
  and the workspace is the maximum over every dispatch.
  """
  vmaps = [node for node in topo(fun.outputs) if is_map(node)]
  trip_counts = {int(node.attrs["length"]) for node in vmaps}
  if not vmaps:
    return "", "", ""
  mapped_callees = {str(node.attrs["callee"].name) for node in vmaps}
  proc_count = int(prog.attrs.get("proc_count", 0))
  procs = {proc.attrs["name"]: proc for proc in prog.args[:proc_count]}
  arithmetic_cache: dict[str, int] = {}
  workspace_cache: dict[str, int] = {}

  def arithmetic(node: ProgramNode) -> int:
    if node.op == ProgramOp.FOR and "vector_helper" in node.attrs:
      return int(node.attrs["vector_count"]) * sum(arithmetic(child) for child in node.args[1].args[1:])
    if node.op == ProgramOp.FOR:
      count = _static_trip_count(node.args[0])
      if count is None:
        raise LookupError("dynamic loop has no static arithmetic count")
      return count * sum(arithmetic(child) for child in node.args[1:])
    if node.op == ProgramOp.CALL:
      callee = str(node.attrs["callee"])
      if callee not in procs:
        raise LookupError(f"callee {callee!r} has no Program IR procedure")
      return proc_arithmetic(callee)
    return (1 if node.op in _ARITHMETIC_OPS and node.dtype.is_floating else 0) + sum(arithmetic(child) for child in node.args)

  def proc_arithmetic(name: str) -> int:
    if name not in arithmetic_cache:
      proc = procs[name]
      param_count = int(proc.attrs["param_count"])
      arithmetic_cache[name] = 0
      arithmetic_cache[name] = sum(arithmetic(stmt) for stmt in proc.args[param_count:])
    return arithmetic_cache[name]

  def calls(node: ProgramNode) -> set[str]:
    found = {str(node.attrs["callee"])} if node.op == ProgramOp.CALL else set()
    for child in node.args:
      found.update(calls(child))
    return found

  def proc_workspace(name: str) -> int:
    if name not in workspace_cache:
      proc = procs[name]
      param_count = int(proc.attrs["param_count"])
      body = proc.args[param_count:]
      own = 0
      callees: set[str] = set()
      for stmt in body:
        callees.update(calls(stmt))
        if stmt.op != ProgramOp.BUFFER or stmt.attrs.get("address_space") != "private":
          continue
        if stmt.dtype.is_floating:
          size = 1
          for dim in stmt.attrs["shape"]:
            size *= int(dim)
          own += size or 1
      if callees - procs.keys():
        raise LookupError("callee has no Program IR procedure")
      workspace_cache[name] = own
      workspace_cache[name] = own + max((proc_workspace(callee) for callee in callees), default=0)
    return workspace_cache[name]

  dispatches: dict[int, list[str]] = {}
  fused: dict[int, int] = {}
  root = procs[fun.name]
  declarations = {node.attrs["name"]: node for node in walk_program(root) if node.op == ProgramOp.BUFFER}
  fused_workspace = 0
  for stmt in root.args[int(root.attrs["param_count"]) :]:
    retained_call = stmt.op == ProgramOp.FOR and stmt.args[-1].op == ProgramOp.CALL
    if stmt.op == ProgramOp.FOR and not retained_call and (stmt.args[0].attrs.get("mapped") or stmt.attrs.get("vector_mapped")):
      count = int(stmt.attrs["vector_count"]) if stmt.attrs.get("vector_mapped") else _static_trip_count(stmt.args[0])
      body = stmt.args[1].args[1:] if stmt.attrs.get("vector_mapped") else stmt.args[1:]
      if count is not None:
        try:
          fused[count] = fused.get(count, 0) + sum(arithmetic(child) for child in body)
          owners = {node.attrs["buffer"] for node in walk_program(stmt) if node.op == ProgramOp.VIEW}
          scratch = sum(
            int(np.prod(declarations[name].attrs["shape"]))
            for name in owners
            if name in declarations and declarations[name].dtype.is_floating and declarations[name].attrs.get("address_space") == "private"
          )
          fused_workspace = max(fused_workspace, scratch + max((proc_workspace(name) for name in calls(stmt)), default=0))
        except LookupError:
          return "", "", ""
      continue
    call, count = None, 1
    if stmt.op == ProgramOp.FOR and stmt.args[-1].op == ProgramOp.CALL and all(node.op == ProgramOp.ASSIGN for node in stmt.args[1:-1]):
      call, count = stmt.args[-1], _static_trip_count(stmt.args[0])
    elif stmt.op == ProgramOp.CALL:
      call = stmt
    if call is not None and count in trip_counts:
      callee = str(call.attrs["callee"])
      origin = procs[callee].attrs.get("hoisted_from", callee) if callee in procs else callee
      if origin in mapped_callees:
        dispatches.setdefault(count, []).append(callee)
  if not dispatches and not fused:
    return "", "", ""
  try:
    work = dict(fused)
    for count, callees in dispatches.items():
      work[count] = work.get(count, 0) + sum(proc_arithmetic(callee) for callee in callees)
    workspace = max(fused_workspace, max((proc_workspace(callee) for callees in dispatches.values() for callee in callees), default=0))
  except LookupError:
    return "", "", ""
  trip_count = max(work, key=lambda count: count * work[count])
  return trip_count, workspace, work[trip_count]


def function_kernel(fun: sc.Function | ConcreteFunction, out_dir: Path, *, build_ms: float, benchmark: str | None = None) -> dict:
  """Render a Scaly Function and describe its typed pointer ABI to the wrapper."""
  started = time.perf_counter()
  kernel = as_concrete(fun)
  name = kernel.name
  module = render_c_module(kernel, header_name=f"{name}.h", source_name=f"{name}.c", vector_libm=vector_libm())
  (out_dir / module.header_name).write_text(module.header)
  (out_dir / module.source_name).write_text(module.source)
  render_ms = (time.perf_counter() - started) * 1000
  dispatch_trip_count, dispatch_workspace, dispatch_arithmetic = _dispatch_metrics(module.fun, module.program)
  return dict(
    name=name,
    symbol=c_ident(name),
    backend="scaly",
    source=Path(module.source_name),
    header=module.header_name,
    source_bytes=len(module.source.encode()),
    source_lines=module.source.count("\n") + 1,
    inputs=tuple(
      (c_ident(name), sc.TensorType(type_.storage_shape, type_.dtype))
      for name, type_ in zip(kernel.input_names, kernel.input_tree.types, strict=True)
    ),
    outputs={index: sc.TensorType(type_.storage_shape, type_.dtype) for index, type_ in enumerate(kernel.output_tree.types)},
    output_layouts={index: layout for index, layout in enumerate(kernel.output_tree.layouts) if isinstance(layout, DenseLayout)},
    workspace_bytes=module.workspace_size,
    frame_bytes=module.frame_bytes,
    # "auto" resolves from the target macros of the flags the kernel is compiled with, which the probe shares
    vector_width=native_recipe(gbench.c_compiler()).vector_width if module.recipe.vector_width == "auto" else module.recipe.vector_width,
    arg_size=len(kernel.inputs),
    res_size=len(kernel.outputs),
    dispatch_trip_count=dispatch_trip_count,
    dispatch_workspace=dispatch_workspace,
    dispatch_arithmetic=dispatch_arithmetic,
    build_ms=build_ms,
    render_ms=render_ms,
    benchmark=benchmark or f"BM_{c_ident(name)}",
    callable=kernel,
  )


def _scaly_derivative(solver: sc.Solver, kind: str, out_dir: Path, benchmark: str, started: float) -> dict:
  kernel, sparsity, coloring_width = _descriptor_kernel(solver, kind)
  info = function_kernel(kernel, out_dir, build_ms=(time.perf_counter() - started) * 1000, benchmark=benchmark)
  info.update(
    layout="lower" if kind == "hess" else "full",
    nnz=sparsity.nnz,
    n_rows=sparsity.shape[0],
    n_cols=sparsity.shape[1],
    rows=tuple(int(x) for x in sparsity.rows),
    cols=tuple(int(x) for x in sparsity.cols),
    coloring_width=coloring_width,
  )
  return info


def _descriptor_kernel(solver: sc.Solver, kind: str):
  descriptor = solver_descriptor(solver.function.instantiate())
  function = getattr(descriptor, kind)
  sparsity = getattr(descriptor, f"{kind}_sparsity")
  if not isinstance(function, ConcreteFunction) or sparsity is None:
    raise TypeError(f"{descriptor.name} has no Scaly {kind} kernel")
  assert function.outputs[0].type.pattern is sparsity.canonicalize()[0]
  return function, sparsity, function.output_coloring_widths[0]


_CASADI_ORACLE_NAMES = {"hess": "nlp_hess_l", "jac": "nlp_jac_g"}
_CASADI_OUTPUT_INDEX = {"hess": 0, "jac": 1}
# The generated IPOPT callback requests only jac_g_x. CasADi's nlp_jac_g function exposes g as
# output 0 for the separate eval_g callback, then passes NULL for that slot in eval_jac_g.
_CASADI_REQUESTED_OUTPUTS = {"hess": (0,), "jac": (1,)}


def _casadi_descriptor_kernel(ca, name: str, z, p, cost, constraints, kind: str, *, expand: bool, cse: bool = False):
  """Build the CasADi IPOPT oracle and return the function used by its IPOPT callback.

  ``nlpsol`` owns the complete oracle set, so construction cost covers the same base, gradient,
  Jacobian, and Hessian construction that the optimizer sees. CasADi does not accept ``cse`` as an
  ``nlpsol`` option; applying ``ca.cse`` to the NLP expressions first is the reachable equivalent.
  ``nlp_jac_g`` deliberately remains a two-output function: IPOPT requests output 1 and leaves
  output 0 null, which the benchmark records explicitly.
  """
  if kind not in _CASADI_ORACLE_NAMES:
    raise ValueError(f"unsupported CasADi oracle kind {kind!r}")
  if cse:
    cost, constraints = ca.cse([cost, constraints])
  options = {"expand": expand, "ipopt.print_level": 0, "ipopt.sb": "yes", "print_time": False}
  solver = ca.nlpsol(name, "ipopt", {"x": z, "p": p, "f": cost, "g": constraints}, options)
  return solver.get_function(_CASADI_ORACLE_NAMES[kind])


def _casadi_output_metadata(fn, kind: str) -> dict[str, object]:
  """Return output-indexed sparsity and pointer metadata for a CasADi oracle function."""
  output_index = _CASADI_OUTPUT_INDEX[kind]
  requested_outputs = _CASADI_REQUESTED_OUTPUTS[kind]
  if output_index >= fn.n_out() or any(index >= fn.n_out() for index in requested_outputs):
    raise RuntimeError(f"CasADi {fn.name()!r} has {fn.n_out()} outputs, expected {requested_outputs}")
  output_sparsities = tuple(fn.sparsity_out(index) for index in range(fn.n_out()))
  selected = output_sparsities[output_index]
  rows, cols = selected.get_triplet()
  layout = "upper" if kind == "hess" else "full"
  if layout == "upper" and any(row > col for row, col in zip(rows, cols, strict=True)):
    raise RuntimeError(f"CasADi {fn.name()!r} Hessian output is not upper triangular")
  output_nnz = tuple(int(sp.nnz()) for sp in output_sparsities)
  return {
    "output_index": output_index,
    "requested_output_indices": requested_outputs,
    "output_names": tuple(fn.name_out(index) for index in range(fn.n_out())),
    "layout": layout,
    "output_nnz": output_nnz,
    "rows": tuple(int(value) for value in rows),
    "cols": tuple(int(value) for value in cols),
    "nnz": int(selected.nnz()),
    "n_rows": int(fn.size_out(output_index)[0]),
    "n_cols": int(fn.size_out(output_index)[1]),
    "arg_size": int(fn.sz_arg()),
    "res_size": int(fn.sz_res()),
  }


def _mixed_sign_multipliers(count: int) -> np.ndarray:
  """Multipliers of mixed sign, so the Hessian is not dominated by the objective block alone."""
  return np.linspace(-0.75, 0.75, count)


def _repeat_element(ca, element, count: int, args: tuple, *, mapped: bool):
  if mapped:
    return element.map(count, "serial")(*args)
  return ca.horzcat(*(element(*(arg[:, i] for arg in args)) for i in range(count)))


def _race_cars_repeated_pieces(config, stage_sym, *, mapped: bool):
  from benchmarks.problems.race_cars.casadi_nlp import build_casadi_race_car_nlp

  import casadi as ca

  pieces = build_casadi_race_car_nlp(config, ca.MX, dynamics=False)
  one = build_casadi_race_car_nlp(replace(config, horizon=1), stage_sym)
  stage = ca.Function("race_car_stage", [one["z"], one["p"]], [one["h_eq"][race_cars.NX :]])
  z, p = pieces["z"], pieces["p"]
  stages = ca.reshape(z, race_cars.NZ, config.horizon + 1)
  refs = ca.reshape(p[: race_cars.NX * (config.horizon + 1)], race_cars.NX, config.horizon + 1)
  params = p[race_cars.NX * (config.horizon + 1) :]
  stage_z = ca.vertcat(stages[:, : config.horizon], stages[:, 1:])
  stage_p = ca.vertcat(refs[:, : config.horizon], refs[:, 1:], ca.repmat(params, 1, config.horizon))
  rows = _repeat_element(ca, stage, config.horizon, (stage_z, stage_p), mapped=mapped)
  h_eq = ca.vertcat(z[: race_cars.NX] - p[: race_cars.NX], ca.reshape(rows, race_cars.NX * config.horizon, 1))
  return {**pieces, "h_eq": h_eq}


def _npmpc_repeated_pieces(horizon: int, decoder, stage_sym, *, mapped: bool):
  import casadi as ca

  pieces = npmpc._ca_npmpc_joint_parameter_pieces(horizon, decoder, ca.MX, dynamics=False)
  one = npmpc.ca_npmpc_pieces(1, decoder, stage_sym, cost=False)
  stage = ca.Function("npmpc_stage", [one["z"], one["pw"], one["dt"]], [one["h_eq"]])
  z, p = pieces["z"], pieces["p"]
  offset = npmpc.NX * (horizon + 1)
  states = ca.reshape(z[:offset], npmpc.NX, horizon + 1)
  controls = ca.reshape(z[offset : offset + npmpc.NU * horizon], npmpc.NU, horizon)
  stage_z = ca.vertcat(states[:, :horizon], states[:, 1:], controls, ca.repmat(z[-1], 1, horizon))
  pw = p[npmpc.NX : npmpc.NX + decoder.n_pw]
  dt = p[npmpc.NX + decoder.n_pw]
  rows = _repeat_element(ca, stage, horizon, (stage_z, ca.repmat(pw, 1, horizon), ca.repmat(dt, 1, horizon)), mapped=mapped)
  return {**pieces, "h_eq": ca.reshape(rows, npmpc.NX * horizon, 1)}


def _race_cars_scaly(_axis: str, kind: str, size: int, out_dir: Path, benchmark: str) -> dict:
  from benchmarks.problems.race_cars.nlp import EpisodeConfig, _race_car_nlp

  started = time.perf_counter()
  return _scaly_derivative(_race_car_nlp(EpisodeConfig(horizon=size)), kind, out_dir, benchmark, started)


def _chain_scaly(_axis: str, kind: str, size: int, out_dir: Path, benchmark: str) -> dict:
  started = time.perf_counter()
  return _scaly_derivative(chain.chain_nlp(size, chain.HORIZON), kind, out_dir, benchmark, started)


def _unbumpercars_scaly(_axis: str, kind: str, size: int, out_dir: Path, benchmark: str) -> dict:
  from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig
  from benchmarks.problems.unbumpercars.nlp import build_scaly_nlp

  started = time.perf_counter()
  return _scaly_derivative(build_scaly_nlp(ClosedLoopConfig(ncars=size), FilterConfig(model="dt")), kind, out_dir, benchmark, started)


def _npmpc_cell(axis: str, size: int) -> tuple[int, npmpc.Decoder, np.ndarray, np.ndarray | None]:
  """Resolve a cell on any npmpc axis into (horizon, decoder, weights, terminal weight).

  The horizon axes carry the trained decoder the paper deployed, with the Riccati terminal weight
  its linearization gives. The width axes are untrained at every width, including 32, so the axis
  stays homogeneous -- kernel timing and code size depend on the graph's shape, not on the numbers
  in it (see `npmpc.random_decoder_weights`). An untrained model has no reason to be stabilizable
  upright, so those cells take the plain terminal weight instead of solving the Riccati equation;
  the terminal matrix is a constant either way, so this cannot move a timing.
  """
  if axis == "N":
    decoder = npmpc.Decoder()
    weights = npmpc.load_decoder_weights(decoder)
    return size, decoder, weights, npmpc.terminal_P(decoder, npmpc.pack_params(decoder, weights))
  decoder = npmpc.Decoder((size, size))
  return npmpc.HORIZON, decoder, npmpc.random_decoder_weights(decoder), None


def _npmpc_scaly(axis: str, kind: str, size: int, out_dir: Path, benchmark: str) -> dict:
  horizon, decoder, _, _ = _npmpc_cell(axis, size)
  started = time.perf_counter()
  return _scaly_derivative(npmpc.npmpc_nlp(horizon, decoder), kind, out_dir, benchmark, started)


def _chain_casadi(_axis, size, sym_t, repeated, mapped, gemm):
  return chain._ca_nlp_pieces(size, chain.HORIZON, sym_t, map_stages=mapped, call_stages=repeated)


def _race_cars_casadi(_axis, size, sym_t, repeated, mapped, gemm):
  import casadi as ca
  from benchmarks.problems.race_cars.casadi_nlp import build_casadi_race_car_nlp
  from benchmarks.problems.race_cars.nlp import EpisodeConfig

  config = EpisodeConfig(horizon=size)
  pieces = _race_cars_repeated_pieces(config, sym_t, mapped=mapped) if repeated else build_casadi_race_car_nlp(config, sym_t)
  return pieces["z"], pieces["p"], pieces["f"], ca.vertcat(pieces["h_eq"], pieces["g_ineq"])


def _npmpc_casadi(axis, size, sym_t, repeated, mapped, gemm):
  import casadi as ca

  horizon, decoder, _, _ = _npmpc_cell(axis, size)
  pieces = (
    _npmpc_repeated_pieces(horizon, decoder, sym_t, mapped=mapped)
    if repeated
    else npmpc._ca_npmpc_joint_parameter_pieces(horizon, decoder, sym_t, batched=gemm)
  )
  return pieces["z"], pieces["p"], pieces["f"], ca.vertcat(pieces["h_eq"], pieces["g_ineq"])


def _unbumpercars_casadi(_axis, size, sym_t, repeated, mapped, gemm):
  from benchmarks.problems.unbumpercars.common import ClosedLoopConfig, FilterConfig, load_dt_mlp_weights
  from benchmarks.problems.unbumpercars.nlp import CasadiDTCBFSafetyFilter

  controller = CasadiDTCBFSafetyFilter(
    ClosedLoopConfig(ncars=size), FilterConfig(model="dt"), load_dt_mlp_weights(), _sym_t=sym_t, _mlp="batched" if gemm else "percar"
  )
  return controller.z_expr, controller.p_expr, controller.cost_expr, controller.g_expr


def _build_derivative(scaly, casadi, kernel, stem, label, axis, size: int, backend: str, out_dir: Path, *, cse: bool, transform: bool = True) -> dict:
  if backend == "scaly":
    return scaly(axis, kernel, size, out_dir, f"BM_Scaly{label}{axis}{size}")

  import casadi as ca

  kind = backend.removeprefix("casadi_")
  repeated = kind in {"call_mx", "map_sx"}
  mapped = kind == "map_sx"
  gemm = backend == _CASADI_GEMM
  sym_t = ca.SX if kind in {"sx", "map_sx"} else ca.MX
  encoding = {"sx": "Sx", "mx": "Mx", "call_mx": "CallMx", "map_sx": "MapSx", "mx_gemm": "MxGemm"}[kind]
  name = f"casadi_{kind}_{stem}_{kernel}_{axis}{size}"
  benchmark = f"BM_Casadi{encoding}{label}{axis}{size}"
  # Expanding MX would replace the call/map encodings with the scalar encoding.
  expand = kind == "sx"
  started = time.perf_counter()
  z, p, cost, constraints = casadi(axis, size, sym_t, repeated, mapped, gemm)
  fn = _casadi_descriptor_kernel(ca, name, z, p, cost, constraints, kernel, expand=expand, cse=cse)
  if transform:
    fn = fn.transform({})
  build_ms = (time.perf_counter() - started) * 1000

  started = time.perf_counter()
  cwd = Path.cwd()
  os.chdir(out_dir)
  try:
    generator = ca.CodeGenerator(f"{name}.c", {"with_header": True, "casadi_int": "int"})
    generator.add(fn)
    generator.generate()
  finally:
    os.chdir(cwd)
  render_ms = (time.perf_counter() - started) * 1000
  source = (out_dir / f"{name}.c").read_text()
  details = _casadi_output_metadata(fn, kernel)
  return {
    "name": name,
    "symbol": fn.name(),
    "backend": backend,
    "source": Path(f"{name}.c"),
    "header": f"{name}.h",
    "inputs": tuple((fn.name_in(index), sc.TensorType((int(fn.sparsity_in(index).nnz()),))) for index in range(fn.n_in())),
    "outputs": {index: sc.TensorType((int(fn.sparsity_out(index).nnz()),)) for index in _CASADI_REQUESTED_OUTPUTS[kernel]},
    "real_work_count": int(fn.sz_w()),
    "integer_work_count": int(fn.sz_iw()),
    "workspace_bytes": int(fn.sz_w()) * 8 + int(fn.sz_iw()) * 4,
    "source_bytes": len(source.encode()),
    "source_lines": source.count("\n") + 1,
    "dispatch_trip_count": "",
    "dispatch_workspace": "",
    "dispatch_arithmetic": "",
    "coloring_width": None,
    "expand": expand,
    "cse": cse,
    "build_ms": build_ms,
    "render_ms": render_ms,
    "benchmark": benchmark,
    "callable": fn,
    **details,
  }


def _unbumpercars_hessian_inputs(size: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
  from benchmarks.problems.unbumpercars.common import (
    ClosedLoopConfig,
    FilterConfig,
    load_dt_mlp_weights,
    sample_initial_states,
  )
  from benchmarks.problems.unbumpercars.nlp import CasadiDTCBFSafetyFilter

  cfg, filt_cfg, weights = ClosedLoopConfig(ncars=size), FilterConfig(model="dt"), load_dt_mlp_weights()
  bar_x = sample_initial_states(cfg, collision_free=False).reshape(-1)
  u_des = np.tile([cfg.nominal_speed, 0.0], size)
  pieces = {
    "z": np.concatenate([u_des, np.zeros(cfg.n_slack)]),
    "lam_f": np.array(1.0),
    "lam_g": np.linspace(0.1, 1.0, cfg.n_slack),
    "bar_x": bar_x,
    "u_des": u_des,
    "pw": weights.packed,
    "physics": cfg.physics.array(),
    "dt": np.array([cfg.dt]),
  }
  p = np.concatenate([pieces[name] for name in ("bar_x", "u_des", "pw", "physics", "dt")])
  reference = CasadiDTCBFSafetyFilter(cfg, filt_cfg, weights)
  assert reference.hess_fn is not None
  expected = np.asarray(reference.hess_fn(pieces["z"], p, pieces["lam_f"], pieces["lam_g"]), dtype=np.float64).reshape(-1)
  return pieces, expected


def _sample_chain(_axis: str, kind: str, size: int, info: dict):
  horizon = chain.HORIZON
  zv, pv = chain.sample_inputs(size, horizon)
  if kind == "jac":
    expected = chain.chain_eq_jac_dense_reference(size, horizon, zv, pv).reshape(-1)
    values = {"z": zv, "p": pv}
  else:
    lam_g = _mixed_sign_multipliers(chain.n_state(size) * (horizon + 1))
    expected = chain.chain_lag_hess_dense_reference(size, horizon, zv, pv, 1.0, lam_g).reshape(-1)
    values = {"z": zv, "lam_f": np.array(1.0), "lam_g": lam_g, "p": pv}
  return _derivative_sample(info, values, expected)


def _sample_race_cars(_axis: str, kind: str, size: int, info: dict):
  rng = np.random.default_rng(7)
  zv = rng.normal(scale=0.4, size=race_cars.NZ * (size + 1))
  pv = np.concatenate([rng.normal(scale=0.4, size=race_cars.NX * (size + 1)), race_cars.RaceCarParams().array()])
  if kind == "jac":
    expected = race_cars.race_car_constraint_jac_dense_reference(size, zv, pv).reshape(-1)
    values = {"z": zv, "p": pv}
  else:
    from benchmarks.problems.race_cars.nlp import EpisodeConfig, race_car_lag_hess_dense_reference

    lam_g = _mixed_sign_multipliers(race_cars.NX * (size + 1) + 2 * size)
    expected = race_car_lag_hess_dense_reference(EpisodeConfig(horizon=size), zv, pv, 1.0, lam_g).reshape(-1)
    values = {"z": zv, "lam_f": np.array(1.0), "lam_g": lam_g, "p": pv}
  return _derivative_sample(info, values, expected)


def _sample_npmpc(axis: str, kind: str, size: int, info: dict):
  horizon, decoder, weights, terminal = _npmpc_cell(axis, size)
  zv, pw = npmpc.sample_inputs(horizon, decoder, weights)
  terminal = np.diag(npmpc.CostWeights().x_end) if terminal is None else terminal
  pv = npmpc.pack_nlp_params(decoder, zv[: npmpc.NX], pw, terminal)
  if kind == "hess":
    lam_g = _mixed_sign_multipliers(sum(npmpc.constraint_counts(horizon)))
    expected = npmpc.npmpc_lag_hess_dense_reference(horizon, zv, pv, 1.0, lam_g, decoder).reshape(-1)
    values = {"z": zv, "lam_f": np.array(1.0), "lam_g": lam_g, "p": pv}
  else:
    expected = npmpc.npmpc_constraint_jac_dense_reference(horizon, zv, pv, decoder)
    values = {"z": zv, "p": pv}
  return _derivative_sample(info, values, expected)


def _sample_unbumpercars(_axis: str, _kind: str, size: int, info: dict):
  pieces, expected = _unbumpercars_hessian_inputs(size)
  values = (
    pieces
    if info["backend"] == "scaly"
    else {
      "z": pieces["z"],
      "lam_f": pieces["lam_f"],
      "lam_g": pieces["lam_g"],
      "p": np.concatenate([pieces[name] for name in ("bar_x", "u_des", "pw", "physics", "dt")]),
    }
  )
  return _derivative_sample(info, values, expected)


def _derivative_sample(info: dict, values: dict[str, np.ndarray], expected: np.ndarray) -> Sample:
  # CasADi uses x for z. The Scaly Unbumpercars descriptor names this input u_s.
  decision_name = info["inputs"][0][0]
  inputs = tuple(values[name] if name in values else values["z" if name == decision_name else name] for name, _ in info["inputs"])
  rows, cols = np.asarray(info["rows"], dtype=np.int64), np.asarray(info["cols"], dtype=np.int64)
  shape = info["n_rows"], info["n_cols"]
  reference = DenseReference(np.asarray(expected, dtype=np.float64).reshape(-1), rows, cols, shape, info["backend"], info["layout"])
  reference(0, (reference.expected.reshape(shape)[rows, cols],))
  return Sample((inputs,), reference)


def _build_cholesky(size: int, backend: str, out_dir: Path) -> dict:
  from scaly.linalg import cholesky

  started = time.perf_counter()

  @sc.function(sc.arg("A", (size, size)), name="benchmark_cholesky")
  def factor(A: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    return cholesky(A)

  return function_kernel(factor, out_dir, build_ms=(time.perf_counter() - started) * 1000)


def _sample_cholesky(size: int, info: dict) -> Sample:
  matrix = np.random.default_rng(0).standard_normal((size, size))
  A = matrix @ matrix.T + np.eye(size)
  expected = np.linalg.cholesky(A)

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    L, status = outputs
    np.testing.assert_equal(status, np.zeros((), np.int32))
    np.testing.assert_allclose(L, expected, rtol=1e-12, atol=1e-12)

  return Sample(((A,),), check)


def _build_piqp(piqp_backend: str, size: int, backend: str, out_dir: Path) -> dict:
  from examples.piqp_scaly import DENSE, SPARSE, Settings, build_solver
  from examples.piqp_scaly.benchmark_problems import oscillating_masses
  from examples.piqp_scaly.multistage import SPARSE_MULTISTAGE

  started = time.perf_counter()
  qp = oscillating_masses(size)._asdict()
  settings = Settings()
  selected = {"dense": DENSE, "sparse": SPARSE, "multistage": SPARSE_MULTISTAGE}[piqp_backend]
  structure = {name: value for name, value in qp.items() if name not in ("c", "b")}
  solver = build_solver(**structure, settings=settings, backend=selected)
  solve = solver.solve.instantiate()
  info = function_kernel(solve, out_dir, build_ms=(time.perf_counter() - started) * 1000)
  info["private"] = solver, qp, settings, piqp_backend
  return info


def _sample_piqp(size: int, info: dict) -> Sample:
  from examples.piqp_scaly import Status, reference
  from examples.piqp_scaly.build import FROM_SCALY_STATUS, INFO_FIELDS, SOLUTION_FIELDS

  solver, qp, settings, backend = info["private"]
  fun = info["callable"]
  state = solver.setup(solver.values(**qp))
  leaves = fun.input_tree.flatten_numerical((state,), fun.name)
  inputs = tuple(
    value.swapaxes(-1, -2).reshape(-1) if isinstance(layout, DenseLayout) else value
    for value, layout in zip(leaves, fun.input_tree.layouts, strict=True)
  )
  solve_ref = {
    "dense": reference.solve_dense,
    "sparse": reference.solve,
    "multistage": partial(reference.solve, kkt_solver=reference.SPARSE_MULTISTAGE),
  }[backend]
  expected = solve_ref(**qp, settings=settings)
  num_vars = len(SOLUTION_FIELDS)
  iteration = 1 + num_vars + INFO_FIELDS.index("iter")

  def check(index: int, outputs: tuple[np.ndarray, ...]) -> None:
    status = FROM_SCALY_STATUS.get(int(outputs[0].item()))
    assert status == Status.SOLVED, f"status {status}, expected SOLVED"
    assert status == expected.status, f"status {status}, expected {expected.status}"
    assert outputs[iteration] == expected.info["iter"], f"iterations {outputs[iteration]}, expected {expected.info['iter']}"
    result = dict(zip(SOLUTION_FIELDS, outputs[1 : 1 + num_vars], strict=True))
    for name, want in expected.variables.items():
      got = result[name]
      finite = np.isfinite(want)
      scale = max(1.0, np.abs(want[finite]).max(initial=0.0))
      np.testing.assert_array_equal(got[~finite], want[~finite], err_msg=name)
      np.testing.assert_allclose(got[finite], want[finite], rtol=0.0, atol=1e-6 * scale, err_msg=name)

  return Sample((inputs,), check, state_bytes=sum(value.nbytes for value in inputs))


def _derivative_problem(sizes, axis, backends, scaly, casadi, sample, kind, stem, label, *, cse: bool = False) -> Problem:
  return Problem(
    sizes,
    axis,
    backends,
    partial(_build_derivative, scaly, casadi, kind, stem, label, axis, cse=cse),
    partial(sample, axis, kind),
  )


_CHAIN_SIZES = (3, 5, 9, 17, 33, 65)
_RACE_CAR_SIZES = (5, 10, 25, 50, 100, 200, 400)
_NPMPC_SIZES = (6, 12, 25, 50, 100, 200)
_DECODER_SIZES = (16, 32, 64, 128, 256)
_NPMPC_BACKENDS = (*_CASADI_STAGES, _CASADI_GEMM)
_PIQP_SIZES = (3, 10, 20)

PROBLEMS = {
  "chain": _derivative_problem(
    _CHAIN_SIZES, "M", _CASADI_STAGES, _chain_scaly, _chain_casadi, _sample_chain, "hess", "chain_lag", "ChainLagHess", cse=True
  ),
  "chain_jac": _derivative_problem(
    _CHAIN_SIZES, "M", _CASADI_STAGES, _chain_scaly, _chain_casadi, _sample_chain, "jac", "chain_eq", "ChainEqJac", cse=True
  ),
  "race_cars": _derivative_problem(
    _RACE_CAR_SIZES, "N", _CASADI_STAGES, _race_cars_scaly, _race_cars_casadi, _sample_race_cars, "hess", "race_car_lag", "RaceCarLagHess"
  ),
  "race_cars_jac": _derivative_problem(
    _RACE_CAR_SIZES,
    "N",
    _CASADI_STAGES,
    _race_cars_scaly,
    _race_cars_casadi,
    _sample_race_cars,
    "jac",
    "race_car_constraints",
    "RaceCarConstraintJac",
  ),
  "unbumpercars": _derivative_problem(
    (2, 4, 8),
    "C",
    ("scaly", "casadi_sx", "casadi_mx", _CASADI_GEMM),
    _unbumpercars_scaly,
    _unbumpercars_casadi,
    _sample_unbumpercars,
    "hess",
    "unbumpercars_lag",
    "UnbumpercarsLagHess",
  ),
  "npmpc": _derivative_problem(_NPMPC_SIZES, "N", _NPMPC_BACKENDS, _npmpc_scaly, _npmpc_casadi, _sample_npmpc, "hess", "npmpc_lag", "NpmpcLagHess"),
  "npmpc_jac": _derivative_problem(
    _NPMPC_SIZES, "N", _NPMPC_BACKENDS, _npmpc_scaly, _npmpc_casadi, _sample_npmpc, "jac", "npmpc_constraints", "NpmpcConstraintJac"
  ),
  "npmpc_decoder": _derivative_problem(
    _DECODER_SIZES, "W", _NPMPC_BACKENDS, _npmpc_scaly, _npmpc_casadi, _sample_npmpc, "hess", "npmpc_lag", "NpmpcLagHess"
  ),
  "npmpc_decoder_jac": _derivative_problem(
    _DECODER_SIZES, "W", _NPMPC_BACKENDS, _npmpc_scaly, _npmpc_casadi, _sample_npmpc, "jac", "npmpc_constraints", "NpmpcConstraintJac"
  ),
  "cholesky": Problem((4, 16, 32), "N", ("scaly",), _build_cholesky, _sample_cholesky),
  "piqp_sparse": Problem(_PIQP_SIZES, "N", ("scaly",), partial(_build_piqp, "sparse"), _sample_piqp),
  "piqp_dense": Problem(_PIQP_SIZES, "N", ("scaly",), partial(_build_piqp, "dense"), _sample_piqp),
  "piqp_multistage": Problem(_PIQP_SIZES, "N", ("scaly",), partial(_build_piqp, "multistage"), _sample_piqp),
}


@contextlib.contextmanager
def _cell_cache(out_dir: Path):
  cache = out_dir / "scaly-cache"
  cache.mkdir()
  previous = os.environ.get("SCALY_CACHE_DIR")
  os.environ["SCALY_CACHE_DIR"] = str(cache)
  try:
    yield
  finally:
    if previous is None:
      os.environ.pop("SCALY_CACHE_DIR")
    else:
      os.environ["SCALY_CACHE_DIR"] = previous


def _build_cell(entry: Problem, size: int, backend: str, out_dir: Path, casadi_transform: bool):
  try:
    options = {"transform": False} if backend != "scaly" and not casadi_transform else {}
    return entry.build(size, backend, out_dir, **options), ""
  except CodegenTimeout:
    raise
  except Exception as e:
    return None, f"{type(e).__name__}: {e}"


def _measure_cell(
  problem: str,
  entry: Problem,
  size: int,
  backend: str,
  out_dir: Path,
  compile_timeout: float,
  max_source_mb: float,
  benchmark_min_time: str,
  built: tuple[dict | None, str],
) -> tuple[list[dict[str, object]], dict | None]:
  info, error = built
  base: dict[str, object] = dict(problem=problem, size=size, backend=backend)
  samples: list[dict[str, object]] = [{}]

  def records(**metrics):
    return [row(**(base | sample | metrics)) for sample in samples], info

  if info is None:
    return records(compile_status="codegen_error", runtime_status="skipped", note=error)
  tables = constant_tables((out_dir / info["source"]).read_bytes())
  base.update(
    layout=info.get("layout", ""),
    codegen_ms=f"{info['build_ms'] + info['render_ms']:.1f}",
    build_ms=f"{info['build_ms']:.1f}",
    render_ms=f"{info['render_ms']:.1f}",
    source_bytes=info["source_bytes"],
    source_constant_bytes=sum(tables),
    source_lines=info["source_lines"],
    input_bytes=sum(type_.storage_size * type_.dtype.itemsize for _, type_ in info["inputs"]),
    output_bytes=sum(type_.storage_size * type_.dtype.itemsize for type_ in info["outputs"].values()),
    workspace_bytes=info["workspace_bytes"],
    state_bytes=0,
    frame_bytes=info.get("frame_bytes", ""),
    vector_width=info.get("vector_width", ""),
    argument_pointers=info["arg_size"],
    result_pointers=info["res_size"],
    dispatch_trip_count=info["dispatch_trip_count"],
    dispatch_workspace=info["dispatch_workspace"],
    dispatch_arithmetic=info["dispatch_arithmetic"],
    coloring_width=info["coloring_width"] if info.get("coloring_width") is not None else "",
    nnz=info.get("nnz", ""),
  )
  source_mb = info["source_bytes"] / (1024 * 1024)
  try:
    if source_mb > max_source_mb:
      return records(compile_status="skipped_size", runtime_status="skipped", note=f"source {source_mb:.1f} MB > {max_source_mb:.1f} MB")
    try:
      sampled = entry.sample(size, info)
    except Exception as e:
      return records(compile_status="not_run", runtime_status="correctness_fail", note=str(e))
    samples = [dict(input_index=index) for index in range(len(sampled.inputs))] or [{}]
    base["state_bytes"] = sampled.state_bytes
    try:
      input_paths, hashes = write_inputs(out_dir, info["inputs"], sampled.inputs)
      for sample, digest in zip(samples, hashes, strict=True):
        sample["inputs_sha256"] = digest
      gbench.write_cpp(info, out_dir, input_paths)
    except Exception as e:
      return records(compile_status="not_run", runtime_status="runtime_error", note=str(e))
  finally:
    # Return only the public metadata through the Windows worker pipe.
    info.pop("callable", None)
    info.pop("private", None)

  compile_status, compile_ms, note = gbench.compile_kernel(info, out_dir, compile_timeout)
  if compile_status != "ok":
    return records(
      compile_ms=f"{compile_ms:.1f}" if compile_ms is not None else f">{compile_timeout * 1000:.0f}",
      compile_status=compile_status,
      runtime_status="skipped",
      note=note,
    )
  assert compile_ms is not None
  executable_bytes, executable_constant_bytes = object_bytes(out_dir / "kernel.o")
  if object_constant_symbols(out_dir / "kernel.o") > len(tables):
    raise RuntimeError(f"{out_dir.name}: kernel.o holds more constant tables than constant_tables found in the source")
  base.update(
    executable_bytes=executable_bytes,
    executable_constant_bytes=executable_constant_bytes,
    compile_status="ok",
    compile_ms=f"{compile_ms:.1f}",
    **{key: f"{value:.1f}" for key, value in info["compile_timings"].items()},
  )

  try:
    gbench.write_outputs(out_dir)
    if sys.platform in {"linux", "darwin"}:
      stack_bytes = (out_dir / "stack.txt").read_text().splitlines()
      for sample, measured in zip(samples, stack_bytes, strict=True):
        sample["stack_bytes"] = int(measured)
  except Exception as e:
    return records(runtime_status="runtime_error", note=str(e))

  errors = {}
  for index in range(len(samples)):
    try:
      outputs = read_outputs(out_dir / f"output_{index}.bin", info)
    except Exception as e:
      return records(runtime_status="runtime_error", note=f"input {index}: {e}")
    try:
      sampled.check(index, outputs)
    except Exception as e:
      errors[index] = str(e)
  if errors:
    return [
      row(
        **base,
        **sample,
        runtime_status="correctness_fail",
        note=f"input {index}: {errors[index]}" if index in errors else f"timing skipped after input {next(iter(errors))} failed its check",
      )
      for index, sample in enumerate(samples)
    ], info

  status, runtimes, note = gbench.run_kernel(info, out_dir, benchmark_min_time)
  for index, sample in enumerate(samples):
    runtime = runtimes.get(index)
    sample.update(
      runtime_ns=f"{runtime:.1f}" if runtime is not None else "",
      runtime_status="parse_fail" if status == "ok" and runtime is None else status,
      note="benchmark JSON contained no matching iteration" if status == "ok" and runtime is None else note,
    )
  return records()


def run_cell(
  problem: str,
  size: int,
  backend: str,
  out_dir: Path,
  *,
  codegen_timeout: float,
  compile_timeout: float,
  max_source_mb: float,
  benchmark_min_time: str,
  casadi_transform: bool = True,
) -> tuple[list[dict[str, object]], dict | None]:
  out_dir = out_dir.resolve()
  if out_dir.exists():
    shutil.rmtree(out_dir)
  out_dir.mkdir(parents=True)
  entry = PROBLEMS[problem]
  finish = partial(_measure_cell, problem, entry, size, backend, out_dir, compile_timeout, max_source_mb, benchmark_min_time)
  try:
    with _cell_cache(out_dir):
      return generate_with_deadline(_build_cell, (entry, size, backend, out_dir, casadi_transform), {}, codegen_timeout, finish=finish)
  except CodegenTimeout as e:
    return [row(problem=problem, size=size, backend=backend, compile_status="codegen_timeout", runtime_status="skipped", note=str(e))], None


def _fresh_cell(problem, size, backend, out_dir, options):
  results, _ = run_cell(problem, size, backend, out_dir, **options)
  for result in results:
    result["process_id"] = os.getpid()
  return results


def summarize_runs(rows: list[dict], out: Path) -> None:
  """Report dispersion across fresh processes while retaining every raw row."""
  groups = {}
  for result in rows:
    groups.setdefault((result["problem"], result["size"], result["backend"], result["input_index"]), []).append(result)
  metrics = (
    "runtime_ns",
    "build_ms",
    "render_ms",
    "kernel_compile_ms",
    "wrapper_compile_ms",
    "link_ms",
    "source_bytes",
    "source_constant_bytes",
    "executable_bytes",
    "executable_constant_bytes",
  )
  fields = [
    "problem",
    "size",
    "backend",
    "input_index",
    "attempts",
    "successful",
    *[f"{metric}_{stat}" for metric in metrics for stat in ("mean", "median", "stdev", "cv", "min", "max")],
  ]
  with out.open("w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=fields)
    writer.writeheader()
    for (problem, size, backend, input_index), attempts in groups.items():
      successful = [result for result in attempts if result["runtime_status"] == "ok"]
      summary = dict(problem=problem, size=size, backend=backend, input_index=input_index, attempts=len(attempts), successful=len(successful))
      for metric in metrics:
        values = [float(result[metric]) for result in successful if result.get(metric, "") != ""]
        if not values:
          continue
        mean = statistics.mean(values)
        stdev = statistics.stdev(values) if len(values) > 1 else None
        for stat, value in dict(
          mean=mean,
          median=statistics.median(values),
          stdev=stdev,
          cv=stdev / mean if stdev is not None and mean else None,
          min=min(values),
          max=max(values),
        ).items():
          summary[f"{metric}_{stat}"] = "" if value is None else value
      writer.writerow(summary)


def run_sweep(args, cli_args: list[str]) -> bool:
  args.out = args.out.resolve()
  repetitions = args.repetitions
  if args.headline:
    require_headline_settings(args.boost == "on")
  args.out.parent.mkdir(parents=True, exist_ok=True)
  write(args.out, collect(ROOT, gbench.compiler(), cli_args))
  options = dict(
    codegen_timeout=args.codegen_timeout,
    compile_timeout=args.compile_timeout,
    max_source_mb=args.max_source_mb,
    benchmark_min_time=args.benchmark_min_time,
    casadi_transform=args.casadi_transform,
  )
  ok, rows = True, []
  rng = random.Random(args.order_seed)
  orders = {}
  for problem in args.problems:
    orders[problem] = list(args.backends or PROBLEMS[problem].backends)
    rng.shuffle(orders[problem])
  gave_up: dict[tuple[str, str], tuple[int, str]] = {}
  with args.out.open("w", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=FIELDS)
    writer.writeheader()
    for repetition in range(repetitions):
      for problem in args.problems:
        initial = orders[problem]
        offset = repetition % len(initial)
        backends = initial[offset:] + initial[:offset]
        for size in sorted(args.sizes or PROBLEMS[problem].sizes):
          for order, backend in enumerate(backends):
            if args.headline:
              require_headline_settings(args.boost == "on")
            print(f"[repeat {repetition + 1}/{repetitions} {problem}] size={size} backend={backend} ... ", end="", flush=True)
            if backend not in PROBLEMS[problem].backends:
              results = [
                row(
                  problem=problem,
                  size=size,
                  backend=backend,
                  compile_status="not_applicable",
                  runtime_status="skipped",
                  note=f"{problem} does not define a {backend} kernel",
                )
              ]
            elif (problem, backend) in gave_up and size >= gave_up[problem, backend][0]:
              failed_size, status = gave_up[problem, backend]
              results = [
                row(
                  problem=problem,
                  size=size,
                  backend=backend,
                  compile_status="skipped_after_failure",
                  runtime_status="skipped",
                  note=f"{backend} {status} at size={failed_size}; this size and larger won't fit",
                )
              ]
            else:
              out_dir = args.out.parent / f"repeat_{repetition + 1}" / problem / f"{backend}_{PROBLEMS[problem].axis}{size}"
              with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
                results = pool.submit(_fresh_cell, problem, size, backend, out_dir, options).result()
            if args.headline:
              require_headline_settings(args.boost == "on")
            for result in results:
              result.update(repetition=repetition + 1, backend_order=order + 1)
              writer.writerow(result)
              fp.flush()
              rows.append(result)
              status = result["runtime_status"] or result["compile_status"]
              print(f"{status}" + (f": {result['note']}" if result["note"] else ""))
              if result["compile_status"] in {"timeout", "skipped_size", "compile_error", "codegen_timeout", "codegen_error"}:
                gave_up[problem, backend] = (size, str(result["compile_status"]))
              if result["runtime_status"] in {"runtime_error", "runtime_timeout", "correctness_fail", "parse_fail"} or result["compile_status"] in {
                "compile_error",
                "codegen_error",
              }:
                ok = False
  summarize_runs(rows, args.out.with_suffix(".summary.csv"))
  print(f"Results written to {args.out}")
  return ok
