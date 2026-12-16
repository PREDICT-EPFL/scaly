"""Box-constrained TinyMPC ADMM solver generated with Scaly.

Solves the linear MPC problem

    minimize    sum_{k=0}^{N-2} [1/2 (x_k - xref_k)' Q (x_k - xref_k) + 1/2 (u_k - uref_k)' R (u_k - uref_k)]
                + 1/2 x_{N-1}' P x_{N-1} - xref_{N-1}' P x_{N-1}
    subject to  x_{k+1} = A x_k + B u_k + f,   x_0 given,
                xmin_k <= x_k <= xmax_k,   umin_k <= u_k <= umax_k

where ``P`` is the infinite-horizon Riccati matrix (the terminal stage uses ``pnref = -P' xref_{N-1}``,
matching TinyMPC rather than a ``Q``-weighted terminal cost). The Riccati cache is baked into the
generated C as constants, the ADMM iterations run in one ``sc.while_loop`` with two ``sc.scan``
horizon loops inside it, and loop-invariant linear costs and bounds are passed via
``sc.while_loop(..., params=...)`` rather than copied through the carry buffers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

import scaly as sc

F64 = sc.dtypes.float64
I32 = sc.dtypes.int32
BOOL = sc.dtypes.bool_

STATE_FIELDS = ("v", "z", "vnew", "znew", "g", "y")
SOLUTION_FIELDS = ("x", "u")
INFO_FIELDS = ("iter",)
_BOUND_KEYS = frozenset({"xmin", "xmax", "umin", "umax"})


@dataclass(frozen=True)
class Settings:
  """TinyMPC ADMM parameters baked into the generated solver."""

  rho: float = 0.1
  abs_pri_tol: float = 1e-3
  abs_dua_tol: float = 1e-3
  max_iter: int = 1000
  en_state_bound: bool = True
  en_input_bound: bool = True


@dataclass(frozen=True)
class _RiccatiCache:
  K: NDArray[np.float64]
  P: NDArray[np.float64]
  Quu_inv: NDArray[np.float64]
  AmBKt: NDArray[np.float64]
  APf: NDArray[np.float64]
  BPf: NDArray[np.float64]


def _riccati_cache(
  A: NDArray[np.float64], B: NDArray[np.float64], Q: NDArray[np.float64], R: NDArray[np.float64], rho: float, f: NDArray[np.float64]
) -> _RiccatiCache:
  """Infinite-horizon Riccati recursion matching TinyMPC's ``tiny_precompute_and_set_cache``."""
  nx, nu = B.shape
  Q1 = np.diag(Q + rho)
  R1 = np.diag(R + rho)
  K = np.zeros((nu, nx), dtype=np.float64)
  P = np.eye(nx, dtype=np.float64) * rho
  for _ in range(1000):
    K_next = np.linalg.inv(R1 + B.T @ P @ B) @ B.T @ P @ A
    P = Q1 + A.T @ P @ (A - B @ K_next)
    if float(np.max(np.abs(K_next - K))) < 1e-5:
      K = K_next
      break
    K = K_next
  Quu_inv = np.linalg.inv(R1 + B.T @ P @ B)
  AmBKt = (A - B @ K).T
  return _RiccatiCache(K=K, P=P, Quu_inv=Quu_inv, AmBKt=AmBKt, APf=AmBKt @ (P @ f), BPf=B.T @ (P @ f))


def _check_array(value: ArrayLike, shape: tuple[int, ...], label: str) -> NDArray[np.float64]:
  arr = np.ascontiguousarray(value, dtype=np.float64)
  if arr.shape != shape:
    raise ValueError(f"{label} must have shape {shape}, got {arr.shape}")
  return arr


class Solver(NamedTuple):
  """The generated ``solve`` Function and input helpers."""

  solve: sc.Function
  inputs: tuple[str, ...]
  types: dict[str, sc.TensorType]
  state_shapes: dict[str, tuple[int, ...]]

  def values(self, **parts: ArrayLike) -> tuple[NDArray[np.float64], ...]:
    """Pack runtime problem inputs in the exact order ``solve`` expects."""
    result: list[NDArray[np.float64]] = []
    for name in self.inputs:
      if name not in parts:
        raise KeyError(f"missing input {name!r}; expected {self.inputs}")
      result.append(_check_array(parts[name], self.types[name].shape, name))
    return tuple(result)

  def zero_state(self) -> tuple[NDArray[np.float64], ...]:
    """An all-zero warm-start state matching ``solve``'s first argument."""
    return tuple(np.zeros(self.state_shapes[name], dtype=np.float64) for name in STATE_FIELDS)


def build_solver(
  A: ArrayLike,
  B: ArrayLike,
  Q: ArrayLike,
  R: ArrayLike,
  N: int,
  *,
  f: ArrayLike | None = None,
  settings: Settings | None = None,
  fixed_bounds: Mapping[str, ArrayLike] | None = None,
  name: str = "tinympc",
) -> Solver:
  """Generate ``{name}_solve`` for a box-constrained TinyMPC problem.

  From NumPy data::

    solver = build_solver(A, B, Q, R, N, settings=Settings(rho=0.1, max_iter=200))
    state = solver.zero_state()
    status, state_next, solution, info = solver.solve(
        state, solver.values(x0=x0, xref=xref, uref=uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax)
    )

  ``status`` is an int32 ``ScalySolveStatus`` (``OK`` or ``MAX_ITER``), ``state_next`` holds the
  slack and dual warm-start arrays ``STATE_FIELDS`` for the next solve, ``solution`` holds
  ``(x, u)``, and ``info`` holds ``(iter,)`` (int32). Any bound passed in ``fixed_bounds`` (keys
  ``xmin``, ``xmax``, ``umin``, ``umax``) is baked as a constant and omitted from ``solver.inputs``.
  """
  st = settings or Settings()
  A_arr = np.ascontiguousarray(A, dtype=np.float64)
  B_arr = np.ascontiguousarray(B, dtype=np.float64)
  nx, nu = B_arr.shape
  _check_array(A_arr, (nx, nx), "A")
  Q_arr = _check_array(Q, (nx,), "Q")
  R_arr = _check_array(R, (nu,), "R")
  if N < 2:
    raise ValueError(f"horizon N must be at least 2, got {N}")
  f_arr = np.zeros(nx, dtype=np.float64) if f is None else _check_array(f, (nx,), "f")
  has_f = bool(np.any(f_arr != 0.0))

  c = _riccati_cache(A_arr, B_arr, Q_arr, R_arr, st.rho, f_arr)
  x_shape = (N, nx)
  u_shape = (N - 1, nu)
  state_shapes: dict[str, tuple[int, ...]] = {
    "v": x_shape,
    "z": u_shape,
    "vnew": x_shape,
    "znew": u_shape,
    "g": x_shape,
    "y": u_shape,
  }

  fixed: dict[str, NDArray[np.float64]] = {}
  if fixed_bounds is not None:
    unknown = set(fixed_bounds) - _BOUND_KEYS
    if unknown:
      raise ValueError(f"unknown fixed_bounds keys: {sorted(unknown)}; expected subset of {sorted(_BOUND_KEYS)}")
    for key, shape in (("xmin", x_shape), ("xmax", x_shape), ("umin", u_shape), ("umax", u_shape)):
      if key in fixed_bounds:
        fixed[key] = _check_array(fixed_bounds[key], shape, key)

  types: dict[str, sc.TensorType] = {
    "x0": sc.TensorType((nx,), F64),
    "xref": sc.TensorType(x_shape, F64),
    "uref": sc.TensorType(u_shape, F64),
  }
  if st.en_state_bound:
    if "xmin" not in fixed:
      types["xmin"] = sc.TensorType(x_shape, F64)
    if "xmax" not in fixed:
      types["xmax"] = sc.TensorType(x_shape, F64)
  if st.en_input_bound:
    if "umin" not in fixed:
      types["umin"] = sc.TensorType(u_shape, F64)
    if "umax" not in fixed:
      types["umax"] = sc.TensorType(u_shape, F64)
  inputs = tuple(types)

  state_arg = sc.Tup.of(*(Annotated[sc.DenseTensor, sc.TensorType(state_shapes[field], F64), field] for field in STATE_FIELDS))
  state_out = sc.Tup.of(*(Annotated[sc.DenseTensor, sc.TensorType(state_shapes[field], F64), f"next_{field}"] for field in STATE_FIELDS))
  params_arg = sc.Tup.of(*(Annotated[sc.AnyTensor, types[key], key] for key in inputs))
  solution_arg = sc.Tup.of(Annotated[sc.DenseTensor, sc.TensorType(x_shape, F64), "x"], Annotated[sc.DenseTensor, sc.TensorType(u_shape, F64), "u"])
  solution_out = sc.Tup.of(
    Annotated[sc.DenseTensor, sc.TensorType(x_shape, F64), "result_x"], Annotated[sc.DenseTensor, sc.TensorType(u_shape, F64), "result_u"]
  )
  info_out = sc.Tup.of(Annotated[sc.DenseTensor, sc.TensorType((), I32), "info_iter"])

  loop_param_types: dict[str, sc.TensorType] = {
    "x0": sc.TensorType((nx,), F64),
    "qref": sc.TensorType(x_shape, F64),
    "rref": sc.TensorType(u_shape, F64),
    "pnref": sc.TensorType((nx,), F64),
    **{key: types[key] for key in ("xmin", "xmax", "umin", "umax") if key in types},
  }
  loop_params_arg = sc.Tup.of(*(Annotated[sc.AnyTensor, typ, key] for key, typ in loop_param_types.items()))
  done_arg = Annotated[sc.DenseTensor, sc.TensorType((), BOOL), "done"]

  type State = Annotated[sc.VectorXd, nx]
  type Control = Annotated[sc.VectorXd, nu]

  @sc.function(f"{name}_riccati_backward")
  def backward(p: State, r: Control, q: State) -> sc.Tup[State, Control]:
    p_next = q + sc.const(c.AmBKt) @ p - sc.const(c.K.T) @ r
    d_rhs = sc.const(B_arr.T) @ p + r
    if has_f:
      p_next = p_next + sc.const(c.APf)
      d_rhs = d_rhs + sc.const(c.BPf)
    return sc.tup(p_next, sc.const(c.Quu_inv) @ d_rhs)

  @sc.function(f"{name}_riccati_rollout")
  def rollout(x: State, d: Control) -> sc.Tup[State, Control, State]:
    u = -(sc.const(c.K) @ x) - d
    x_next = sc.const(A_arr) @ x + sc.const(B_arr) @ u
    if has_f:
      x_next = x_next + sc.const(f_arr)
    return sc.tup(x_next, u, x_next)

  def admm_cond(_sol: Any, _state: Any, done: sc.Expr, _loop_params: Any) -> sc.Expr:
    return sc.equal(done, sc.const(False, dtype=BOOL))

  def admm_step(_sol: Any, state: Any, _done: sc.Expr, loop_params: Any) -> tuple[tuple[sc.Expr, sc.Expr], tuple[sc.Expr, ...], sc.Expr]:
    v_prev, z_prev, vnew_prev, znew_prev, g_prev, y_prev = state
    lp = dict(zip(loop_param_types, loop_params, strict=True))

    q = lp["qref"] - st.rho * (vnew_prev - g_prev)
    r = lp["rref"] - st.rho * (znew_prev - y_prev)
    pn = lp["pnref"] - st.rho * (vnew_prev[-1] - g_prev[-1])

    _, (d,) = sc.scan(backward, pn, (r, q[:-1]), length=N - 1, reverse=True)
    x0 = lp["x0"]
    _, (u, tail) = sc.scan(rollout, x0, (d,), length=N - 1)
    x = sc.concat([x0.reshape((1, nx)), tail])

    vnew = x + g_prev
    if st.en_state_bound:
      xmin_expr = lp["xmin"] if "xmin" in lp else sc.const(fixed["xmin"])
      xmax_expr = lp["xmax"] if "xmax" in lp else sc.const(fixed["xmax"])
      vnew = sc.minimum(xmax_expr, sc.maximum(xmin_expr, vnew))

    znew = u + y_prev
    if st.en_input_bound:
      umin_expr = lp["umin"] if "umin" in lp else sc.const(fixed["umin"])
      umax_expr = lp["umax"] if "umax" in lp else sc.const(fixed["umax"])
      znew = sc.minimum(umax_expr, sc.maximum(umin_expr, znew))

    g = g_prev + x - vnew
    y = y_prev + u - znew

    done = (
      (sc.norm_inf(x - vnew) < st.abs_pri_tol)
      & (sc.norm_inf(u - znew) < st.abs_pri_tol)
      & (st.rho * sc.norm_inf(v_prev - vnew) < st.abs_dua_tol)
      & (st.rho * sc.norm_inf(z_prev - znew) < st.abs_dua_tol)
    )
    v = sc.where(done, v_prev, vnew)
    z = sc.where(done, z_prev, znew)
    return (x, u), (v, z, vnew, znew, g, y), done

  loop_inputs = (solution_arg, state_arg, done_arg, loop_params_arg)
  cond = sc.Function.build(admm_cond, loop_inputs, Annotated[sc.DenseTensor, sc.TensorType((), BOOL), "go"], f"{name}_admm_cond")
  step = sc.Function.build(admm_step, loop_inputs, sc.Tup.of(solution_arg, state_arg, done_arg), f"{name}_admm_step")

  def solve_body(state: Any, params: Any) -> tuple[sc.Expr, tuple[sc.Expr, ...], tuple[sc.Expr, sc.Expr], tuple[sc.Expr]]:
    p = dict(zip(inputs, params, strict=True))
    qref = -(p["xref"] * sc.const(Q_arr + st.rho))
    rref = -(p["uref"] * sc.const(R_arr + st.rho))
    pnref = -(sc.const(c.P.T) @ p["xref"][-1])
    loop_vals: dict[str, sc.Expr] = {"x0": p["x0"], "qref": qref, "rref": rref, "pnref": pnref}
    for key in ("xmin", "xmax", "umin", "umax"):
      if key in p:
        loop_vals[key] = p[key]
    loop_params = tuple(loop_vals[key] for key in loop_param_types)

    init_sol = (sc.const(np.zeros(x_shape)), sc.const(np.zeros(u_shape)))
    (final_sol, final_state, done_final), iters = sc.while_loop(
      cond,
      step,
      (init_sol, state, sc.const(False, dtype=BOOL)),
      max_iter=st.max_iter,
      params=(loop_params,),
    )
    status = sc.where(done_final, sc.const(int(sc.ScalySolveStatus.OK), dtype=I32), sc.const(int(sc.ScalySolveStatus.MAX_ITER), dtype=I32))
    return status, final_state, final_sol, (sc.cast(iters, I32),)

  solve = sc.Function.build(
    solve_body,
    (state_arg, params_arg),
    sc.Tup.of(Annotated[sc.DenseTensor, sc.TensorType((), I32), "status"], state_out, solution_out, info_out),
    f"{name}_solve",
  )
  return Solver(solve=solve, inputs=inputs, types=types, state_shapes=state_shapes)


def reference_solve(
  A: ArrayLike,
  B: ArrayLike,
  Q: ArrayLike,
  R: ArrayLike,
  N: int,
  state: tuple[NDArray[np.float64], ...],
  x0: ArrayLike,
  xref: ArrayLike,
  uref: ArrayLike,
  *,
  xmin: ArrayLike | None = None,
  xmax: ArrayLike | None = None,
  umin: ArrayLike | None = None,
  umax: ArrayLike | None = None,
  f: ArrayLike | None = None,
  settings: Settings | None = None,
) -> tuple[int, tuple[NDArray[np.float64], ...], tuple[NDArray[np.float64], NDArray[np.float64]], int]:
  """Line-by-line NumPy oracle matching ``build_solver``'s generated ADMM."""
  st = settings or Settings()
  A_arr = np.asarray(A, dtype=np.float64)
  B_arr = np.asarray(B, dtype=np.float64)
  Q_arr = np.asarray(Q, dtype=np.float64)
  R_arr = np.asarray(R, dtype=np.float64)
  nx, nu = B_arr.shape
  f_arr = np.zeros(nx, dtype=np.float64) if f is None else np.asarray(f, dtype=np.float64)
  c = _riccati_cache(A_arr, B_arr, Q_arr, R_arr, st.rho, f_arr)

  v, z, vnew, znew, g, y = (np.array(arr, dtype=np.float64, copy=True) for arr in state)
  x = np.zeros((N, nx), dtype=np.float64)
  u = np.zeros((N - 1, nu), dtype=np.float64)
  x[0] = np.asarray(x0, dtype=np.float64)
  xref_arr = np.asarray(xref, dtype=np.float64)
  uref_arr = np.asarray(uref, dtype=np.float64)
  xmin_arr = None if xmin is None else np.asarray(xmin, dtype=np.float64)
  xmax_arr = None if xmax is None else np.asarray(xmax, dtype=np.float64)
  umin_arr = None if umin is None else np.asarray(umin, dtype=np.float64)
  umax_arr = None if umax is None else np.asarray(umax, dtype=np.float64)

  for it in range(1, st.max_iter + 1):
    q = -(xref_arr * (Q_arr + st.rho)) - st.rho * (vnew - g)
    r = -(uref_arr * (R_arr + st.rho)) - st.rho * (znew - y)
    p = -(c.P.T @ xref_arr[-1]) - st.rho * (vnew[-1] - g[-1])

    d = np.empty_like(u)
    for k in range(N - 2, -1, -1):
      d[k] = c.Quu_inv @ (B_arr.T @ p + r[k] + c.BPf)
      p = q[k] + c.AmBKt @ p - c.K.T @ r[k] + c.APf

    for k in range(N - 1):
      u[k] = -(c.K @ x[k]) - d[k]
      x[k + 1] = A_arr @ x[k] + B_arr @ u[k] + f_arr

    vnew = x + g
    if st.en_state_bound:
      assert xmin_arr is not None and xmax_arr is not None
      vnew = np.minimum(xmax_arr, np.maximum(xmin_arr, vnew))
    znew = u + y
    if st.en_input_bound:
      assert umin_arr is not None and umax_arr is not None
      znew = np.minimum(umax_arr, np.maximum(umin_arr, znew))

    g = g + x - vnew
    y = y + u - znew

    done = bool(
      np.max(np.abs(x - vnew)) < st.abs_pri_tol
      and np.max(np.abs(u - znew)) < st.abs_pri_tol
      and st.rho * np.max(np.abs(v - vnew)) < st.abs_dua_tol
      and st.rho * np.max(np.abs(z - znew)) < st.abs_dua_tol
    )
    if done:
      return int(sc.ScalySolveStatus.OK), (v, z, vnew, znew, g, y), (x, u), it
    v = vnew.copy()
    z = znew.copy()

  return int(sc.ScalySolveStatus.MAX_ITER), (v, z, vnew, znew, g, y), (x, u), st.max_iter
