"""Box-constrained TinyMPC ADMM solver generated with Scaly.

Solves the linear MPC problem

    minimize    sum_k 1/2 (x_k - xref_k)' Q (x_k - xref_k) + 1/2 (u_k - uref_k)' R (u_k - uref_k)
    subject to  x_{k+1} = A x_k + B u_k + f,   x_0 given,
                xmin_k <= x_k <= xmax_k,   umin_k <= u_k <= umax_k

using the infinite-horizon Riccati cache baked into the generated C as constants, one
``sc.while_loop`` for the ADMM iterations, and two ``sc.scan`` loops inside it for the backward
Riccati pass and forward rollout. Loop-invariant linear costs and bounds are passed via
``sc.while_loop(..., params=...)`` rather than copied through the carry buffers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

import scaly as sc

F64 = sc.dtypes.float64
I32 = sc.dtypes.int32
BOOL = sc.dtypes.bool_

STATE_FIELDS = ("x", "u", "v", "z", "vnew", "znew", "g", "y")
SOLUTION_FIELDS = ("x", "u")
INFO_FIELDS = ("iter",)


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
class RiccatiCache:
  """Infinite-horizon LQR cache computed once at code generation."""

  K: NDArray[np.float64]
  P: NDArray[np.float64]
  Quu_inv: NDArray[np.float64]
  AmBKt: NDArray[np.float64]
  APf: NDArray[np.float64]
  BPf: NDArray[np.float64]


def riccati_cache(A: ArrayLike, B: ArrayLike, Q: ArrayLike, R: ArrayLike, rho: float, f: ArrayLike | None = None) -> RiccatiCache:
  """Infinite-horizon Riccati recursion matching TinyMPC's ``tiny_precompute_and_set_cache``."""
  A_arr = np.asarray(A, dtype=np.float64)
  B_arr = np.asarray(B, dtype=np.float64)
  Q_arr = np.asarray(Q, dtype=np.float64)
  R_arr = np.asarray(R, dtype=np.float64)
  nx, nu = B_arr.shape
  f_arr = np.zeros(nx, dtype=np.float64) if f is None else np.asarray(f, dtype=np.float64)
  Q1 = np.diag(Q_arr + rho)
  R1 = np.diag(R_arr + rho)
  K = np.zeros((nu, nx), dtype=np.float64)
  P = np.eye(nx, dtype=np.float64) * rho
  for _ in range(1000):
    K_next = np.linalg.inv(R1 + B_arr.T @ P @ B_arr) @ B_arr.T @ P @ A_arr
    P = Q1 + A_arr.T @ P @ (A_arr - B_arr @ K_next)
    if float(np.max(np.abs(K_next - K))) < 1e-5:
      K = K_next
      break
    K = K_next
  Quu_inv = np.linalg.inv(R1 + B_arr.T @ P @ B_arr)
  AmBKt = (A_arr - B_arr @ K).T
  APf = AmBKt @ (P @ f_arr)
  BPf = B_arr.T @ (P @ f_arr)
  return RiccatiCache(K=K, P=P, Quu_inv=Quu_inv, AmBKt=AmBKt, APf=APf, BPf=BPf)


class Solver(NamedTuple):
  """The generated ``solve`` Function and helpers matching ``piqp_scaly``'s ``Solver``."""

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
      array = np.ascontiguousarray(parts[name], dtype=np.float64)
      expected_shape = self.types[name].shape
      if array.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {array.shape}")
      result.append(array)
    return tuple(result)

  def zero_state(self) -> tuple[NDArray[np.float64], ...]:
    """An all-zero warm-start state matching ``solve``'s first argument."""
    return tuple(np.zeros(self.state_shapes[name], dtype=np.float64) for name in STATE_FIELDS)


def _const_bool(value: bool) -> sc.Expr:
  return sc.const(np.array(value, dtype=np.bool_), dtype=BOOL)


def _const_i32(value: int) -> sc.Expr:
  return sc.const(np.array(value, dtype=np.int32), dtype=I32)


def _as_bound(value: ArrayLike, shape: tuple[int, ...], label: str) -> NDArray[np.float64]:
  arr = np.ascontiguousarray(value, dtype=np.float64)
  if arr.shape != shape:
    raise ValueError(f"{label} must have shape {shape}, got {arr.shape}")
  return arr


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
  cache: RiccatiCache | None = None,
  name: str = "tinympc",
) -> Solver:
  """Generate ``{name}_solve`` for a box-constrained TinyMPC problem.

  From NumPy data::

    solver = build_solver(A, B, Q, R, N, settings=Settings(rho=0.1, max_iter=200))
    state = solver.zero_state()
    status, state_next, solution, info = solver.solve(
        state, solver.values(x0=x0, xref=xref, uref=uref, xmin=xmin, xmax=xmax, umin=umin, umax=umax)
    )

  ``status`` is an int32 ``ScalySolveStatus`` (``OK`` or ``MAX_ITER``), ``state_next`` has the
  same layout as ``state`` for warm-starting the next solve, ``solution`` holds ``(x, u)``, and
  ``info`` holds ``(iter,)`` (int32). Any bound passed in ``fixed_bounds`` (keys ``xmin``,
  ``xmax``, ``umin``, ``umax``) is baked as a constant and omitted from ``solver.inputs``.
  """
  st = settings or Settings()
  A_arr = np.ascontiguousarray(A, dtype=np.float64)
  B_arr = np.ascontiguousarray(B, dtype=np.float64)
  Q_arr = np.ascontiguousarray(Q, dtype=np.float64)
  R_arr = np.ascontiguousarray(R, dtype=np.float64)
  nx, nu = B_arr.shape
  if A_arr.shape != (nx, nx):
    raise ValueError(f"A must have shape {(nx, nx)}, got {A_arr.shape}")
  if Q_arr.shape != (nx,) or R_arr.shape != (nu,):
    raise ValueError(f"Q and R must have shapes {(nx,)} and {(nu,)}, got {Q_arr.shape} and {R_arr.shape}")
  if N < 2:
    raise ValueError(f"horizon N must be at least 2, got {N}")
  f_arr = None if f is None else np.ascontiguousarray(f, dtype=np.float64)
  if f_arr is not None and f_arr.shape != (nx,):
    raise ValueError(f"f must have shape {(nx,)}, got {f_arr.shape}")
  has_f = f_arr is not None and bool(np.any(f_arr != 0.0))

  c = riccati_cache(A_arr, B_arr, Q_arr, R_arr, st.rho, f_arr) if cache is None else cache
  x_shape = (N, nx)
  u_shape = (N - 1, nu)
  state_shapes: dict[str, tuple[int, ...]] = {
    "x": x_shape,
    "u": u_shape,
    "v": x_shape,
    "z": u_shape,
    "vnew": x_shape,
    "znew": u_shape,
    "g": x_shape,
    "y": u_shape,
  }

  fixed: dict[str, NDArray[np.float64]] = {}
  if fixed_bounds is not None:
    for key, shape in (("xmin", x_shape), ("xmax", x_shape), ("umin", u_shape), ("umax", u_shape)):
      if key in fixed_bounds:
        fixed[key] = _as_bound(fixed_bounds[key], shape, key)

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

  state_arg = sc.group(*(sc.arg(field, sc.TensorType(state_shapes[field], F64)) for field in STATE_FIELDS))
  state_out = sc.group(*(sc.arg(f"next_{field}", sc.TensorType(state_shapes[field], F64)) for field in STATE_FIELDS))
  params_arg = sc.group(*(sc.arg(key, types[key]) for key in inputs))
  solution_out = sc.group(sc.arg("result_x", sc.TensorType(x_shape, F64)), sc.arg("result_u", sc.TensorType(u_shape, F64)))
  info_out = sc.group(sc.arg("info_iter", sc.TensorType((), I32)))

  loop_param_names = ["qref", "rref", "pnref"]
  loop_param_types: dict[str, sc.TensorType] = {
    "qref": sc.TensorType(x_shape, F64),
    "rref": sc.TensorType(u_shape, F64),
    "pnref": sc.TensorType((nx,), F64),
  }
  for key in ("xmin", "xmax", "umin", "umax"):
    if key in types:
      loop_param_names.append(key)
      loop_param_types[key] = types[key]
  loop_params_arg = sc.group(*(sc.arg(key, loop_param_types[key]) for key in loop_param_names))
  done_arg = sc.arg("done", sc.TensorType((), BOOL))

  @sc.function(sc.arg("p", nx), sc.arg("r", nu), sc.arg("q", nx), name=f"{name}_riccati_backward")
  def backward(p: sc.Expr, r: sc.Expr, q: sc.Expr) -> tuple[sc.Expr, sc.Expr]:
    p_next = q + sc.const(c.AmBKt) @ p - sc.const(c.K.T) @ r
    d_rhs = sc.const(B_arr.T) @ p + r
    if has_f:
      p_next = p_next + sc.const(c.APf)
      d_rhs = d_rhs + sc.const(c.BPf)
    return p_next, sc.const(c.Quu_inv) @ d_rhs

  @sc.function(sc.arg("x", nx), sc.arg("d", nu), name=f"{name}_riccati_rollout")
  def rollout(x: sc.Expr, d: sc.Expr) -> tuple[sc.Expr, sc.Expr, sc.Expr]:
    u = -(sc.const(c.K) @ x) - d
    x_next = sc.const(A_arr) @ x + sc.const(B_arr) @ u
    if has_f and f_arr is not None:
      x_next = x_next + sc.const(f_arr)
    return x_next, u, x_next

  @sc.function(state_arg, done_arg, loop_params_arg, outputs=sc.arg("go", sc.TensorType((), BOOL)), name=f"{name}_admm_cond")
  def admm_cond(_state: Any, done: sc.Expr, _loop_params: Any) -> sc.Expr:
    return sc.equal(done, _const_bool(False))

  @sc.function(state_arg, done_arg, loop_params_arg, outputs=sc.group(state_arg, done_arg), name=f"{name}_admm_step")
  def admm_step(state: Any, _done: sc.Expr, loop_params: Any) -> tuple[tuple[sc.Expr, ...], sc.Expr]:
    x_prev, _u_prev, v_prev, z_prev, vnew_prev, znew_prev, g_prev, y_prev = state
    lp = dict(zip(loop_param_names, loop_params, strict=True))

    q = lp["qref"] - st.rho * (vnew_prev - g_prev)
    r = lp["rref"] - st.rho * (znew_prev - y_prev)
    pn = lp["pnref"] - st.rho * (vnew_prev[-1] - g_prev[-1])

    _, (d,) = sc.scan(backward, pn, (r, q[:-1]), length=N - 1, reverse=True)
    x0 = x_prev[0]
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
    return (x, u, v, z, vnew, znew, g, y), done

  @sc.function(
    state_arg,
    params_arg,
    outputs=sc.group(sc.arg("status", sc.TensorType((), I32)), state_out, solution_out, info_out),
    name=f"{name}_solve",
  )
  def solve(state: Any, params: Any) -> tuple[sc.Expr, tuple[sc.Expr, ...], tuple[sc.Expr, sc.Expr], tuple[sc.Expr]]:
    p = dict(zip(inputs, params, strict=True))
    x_init, u_init, v_init, z_init, vnew_init, znew_init, g_init, y_init = state
    x_start = sc.concat([p["x0"].reshape((1, nx)), x_init[1:]])
    init_state = (x_start, u_init, v_init, z_init, vnew_init, znew_init, g_init, y_init)

    qref = -(p["xref"] * sc.const(Q_arr + st.rho))
    rref = -(p["uref"] * sc.const(R_arr + st.rho))
    pnref = -(sc.const(c.P.T) @ p["xref"][-1])
    loop_vals: dict[str, sc.Expr] = {"qref": qref, "rref": rref, "pnref": pnref}
    for key in ("xmin", "xmax", "umin", "umax"):
      if key in p:
        loop_vals[key] = p[key]
    loop_params = tuple(loop_vals[key] for key in loop_param_names)

    (final_state, done_final), iters = sc.while_loop(
      admm_cond,
      admm_step,
      (init_state, _const_bool(False)),
      max_iter=st.max_iter,
      params=(loop_params,),
    )
    status = sc.where(done_final, _const_i32(int(sc.ScalySolveStatus.OK)), _const_i32(int(sc.ScalySolveStatus.MAX_ITER)))
    return status, final_state, (final_state[0], final_state[1]), (sc.cast(iters, I32),)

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
  cache: RiccatiCache | None = None,
) -> tuple[int, tuple[NDArray[np.float64], ...], tuple[NDArray[np.float64], NDArray[np.float64]], int]:
  """Line-by-line NumPy oracle matching ``build_solver``'s generated ADMM."""
  st = settings or Settings()
  A_arr = np.asarray(A, dtype=np.float64)
  B_arr = np.asarray(B, dtype=np.float64)
  Q_arr = np.asarray(Q, dtype=np.float64)
  R_arr = np.asarray(R, dtype=np.float64)
  nx, _ = B_arr.shape
  f_arr = np.zeros(nx, dtype=np.float64) if f is None else np.asarray(f, dtype=np.float64)
  c = riccati_cache(A_arr, B_arr, Q_arr, R_arr, st.rho, f_arr) if cache is None else cache

  x, u, v, z, vnew, znew, g, y = (np.array(arr, dtype=np.float64, copy=True) for arr in state)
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
      return int(sc.ScalySolveStatus.OK), (x, u, v, z, vnew, znew, g, y), (x, u), it
    v = vnew.copy()
    z = znew.copy()

  return int(sc.ScalySolveStatus.MAX_ITER), (x, u, v, z, vnew, znew, g, y), (x, u), st.max_iter
