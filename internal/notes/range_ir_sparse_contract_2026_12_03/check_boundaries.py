"""Check runtime scatter order, fill bounds, and the new Range verifier rules."""

import numpy as np

import scaly as sc
import scaly.codegen.aot as aot
import scaly.codegen.jit as jit
from scaly.ir.range import RangeNode, RangeOp, toposort
from scaly.ir.range_spec import verify_range
from scaly.ir.spec import VerifyError
from scaly.ir.text import render_range_assembly
from scaly.ir.types import CanonicalPattern
from scaly.passes.range import lower_function_range

aot.lower_function = lambda fn, **kwargs: lower_function_range(fn)
jit._index_key = lambda *args: None
pattern = CanonicalPattern((4, 4), (0, 1, 2, 3), (0, 1, 2, 3))
functions = {
  RangeOp.SPARSE_CONTRACT: lambda: sc.function(sc.arg("a", sc.TensorType((5, 4, 4), pattern=pattern)), sc.arg("v", 4))(lambda a, v: a @ v),
  RangeOp.SCATTER_ADD: lambda: sc.function(sc.arg("x", 6), sc.arg("i", sc.TensorType((4,), sc.dtypes.int64)), sc.arg("v", 4))(
    lambda x, i, v: sc.scatter(x, i, v)
  ),
}

for op in (RangeOp.SPARSE_CONTRACT, RangeOp.SCATTER_ADD):
  seen = {}
  lower_function_range(functions[op](), observe_range=seen.__setitem__)
  roots = seen["rangeify"]
  verify_range(roots)
  assert "range." + op.value in render_range_assembly(roots)
  values = {}
  for n in toposort(roots):
    attrs = dict(n.attrs)
    if n.op == op:
      attrs["outer" if op == RangeOp.SPARSE_CONTRACT else "combine"] = -1
    values[n] = RangeNode(n.op, tuple(values[a] for a in n.args), attrs, dtype=n.dtype)
  try:
    verify_range([values[r] for r in roots])
  except VerifyError as exc:
    assert op.value in str(exc)
  else:
    raise AssertionError("malformed storage op verified")
print("storage listings and perturbed verifier rules passed", flush=True)

serial = 0
for shape, axis, index_shape in (((6,), None, (2, 2)), ((2, 3, 4), 1, (2, 2)), ((2, 3, 4), 2, (0,)), ((2, 0, 3), 1, (2,))):
  for combine in ("add", "set", "max", "min"):
    for mode in ("promise_in_bounds", "fill"):
      bound = np.prod(shape) if axis is None else shape[axis]
      if not bound and mode == "promise_in_bounds":
        continue
      ids = np.array([1, 1, -1, bound] if mode == "fill" else [1, 1, 0, 2], dtype=np.int64).flatten()[: np.prod(index_shape)]
      ids = np.resize(ids, index_shape) if np.prod(index_shape) else np.empty(index_shape, dtype=np.int64)
      vshape = index_shape if axis is None else (*shape[:axis], *index_shape, *shape[axis + 1 :])
      for dtype in (sc.dtypes.float64, sc.dtypes.int64):
        base = np.arange(np.prod(shape), dtype=dtype.numpy()).reshape(shape)
        updates = np.arange(np.prod(vshape), dtype=dtype.numpy()).reshape(vshape) - 4
        if dtype.is_floating and updates.size:
          updates.flat[0] = np.nan
          updates.flat[-1] = -0.0
        leaves = (
          sc.arg("b", sc.TensorType(shape, dtype)),
          sc.arg("i", sc.TensorType(index_shape, sc.dtypes.int64)),
          sc.arg("u", sc.TensorType(vshape, dtype)),
        )

        def body(b, i, u):
          return sc.scatter(b, i, u, axis=axis, combine=combine, mode=mode)

        fn = sc.function(*leaves, name=f"scatter_boundary_{serial}")(body)
        serial += 1
        expected = base.copy()
        for q in np.ndindex(updates.shape):
          iq = q if axis is None else q[axis : axis + len(index_shape)]
          raw = int(ids[iq])
          if not 0 <= raw < bound:
            continue
          target = np.unravel_index(raw, shape) if axis is None else (*q[:axis], raw, *q[axis + len(index_shape) :])
          old, value = expected[target], updates[q]
          expected[target] = (
            old + value if combine == "add" else np.maximum(old, value) if combine == "max" else np.minimum(old, value) if combine == "min" else value
          )
        actual = fn(base, ids, updates)
        np.testing.assert_array_equal(actual, expected)
        if dtype.is_floating:
          np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
print(serial, "runtime scatter boundary cases passed")
