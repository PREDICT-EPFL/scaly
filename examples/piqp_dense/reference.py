"""PIQP 0.7.0's ``DenseSolver`` itself, through the dense C interface of the library the ``scaly-piqp`` plugin vendors.

The bindings are ``piqp_sparse.reference``'s, with ``piqp_setup_dense`` and its data, whose matrices
are row-major arrays, as the C interface maps them.
"""

from __future__ import annotations

import ctypes
from dataclasses import fields
from typing import Any

import numpy as np

from piqp_sparse import reference as _sparse
from piqp_sparse.reference import ReferenceResult, parse_log
from piqp_sparse.results import Status
from piqp_sparse.settings import Settings

_int, _float, _ptr = ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
# piqp_kkt_solver in piqp_typedef.h
DENSE_CHOLESKY = 0


class _DataDense(ctypes.Structure):
  _fields_ = [("n", _int), ("p", _int), ("m", _int), *((name, _ptr) for name in ("P", "c", "A", "b", "G", "h_l", "h_u", "x_l", "x_u"))]


def _library() -> ctypes.CDLL:
  lib = _sparse._library()
  lib.piqp_set_default_settings_dense.argtypes = [ctypes.POINTER(_sparse._Settings)]
  lib.piqp_setup_dense.argtypes = [ctypes.POINTER(ctypes.POINTER(_sparse._Workspace)), ctypes.POINTER(_DataDense), ctypes.POINTER(_sparse._Settings)]
  return lib


def _array(value: Any, keep: list[Any]) -> Any:
  if value is None:
    return None
  array = np.ascontiguousarray(value, dtype=np.float64)
  keep.append(array)
  return array.ctypes.data_as(_ptr)


def solve(
  P: Any,
  c: Any,
  A: Any = None,
  b: Any = None,
  G: Any = None,
  h_l: Any = None,
  h_u: Any = None,
  x_l: Any = None,
  x_u: Any = None,
  settings: Settings | None = None,
) -> ReferenceResult:
  """Set up and solve one QP with PIQP's dense interface and its ``dense_cholesky`` KKT solver."""
  settings = settings or Settings()
  lib = _library()
  keep: list[Any] = []
  dense = lambda M: M.toarray() if hasattr(M, "toarray") else np.asarray(M, dtype=np.float64)  # noqa: E731
  P = dense(P)
  A, G = (None if M is None else dense(M) for M in (A, G))
  n = P.shape[0]
  data = _DataDense(
    n,
    0 if A is None else A.shape[0],
    0 if G is None else G.shape[0],
    _array(P, keep),
    _array(c, keep),
    _array(A, keep),
    _array(b, keep),
    _array(G, keep),
    _array(h_l, keep),
    _array(h_u, keep),
    _array(x_l, keep),
    _array(x_u, keep),
  )
  native = _sparse._Settings()
  lib.piqp_set_default_settings_dense(ctypes.byref(native))
  for field in fields(settings):
    if field.name != "verbose":
      setattr(native, field.name, getattr(settings, field.name))
  native.kkt_solver = DENSE_CHOLESKY
  native.verbose = int(settings.verbose)
  workspace = ctypes.POINTER(_sparse._Workspace)()
  with _sparse._captured_stdout(settings.verbose) as captured:
    lib.piqp_setup_dense(ctypes.byref(workspace), ctypes.byref(data), ctypes.byref(native))
    status = Status(lib.piqp_solve(workspace))
  log = captured.read()
  result = workspace.contents.result.contents
  sizes = {"x": n, "y": data.p, "z_l": data.m, "z_u": data.m, "z_bl": n, "z_bu": n, "s_l": data.m, "s_u": data.m, "s_bl": n, "s_bu": n}
  variables = {name: np.ctypeslib.as_array(getattr(result, name), shape=(size,)).copy() if size else np.zeros(0) for name, size in sizes.items()}
  info = {name: getattr(result.info, name) for name, _ in _sparse._INFO}
  lib.piqp_cleanup(workspace)
  return ReferenceResult(status, variables, info, parse_log(log))
