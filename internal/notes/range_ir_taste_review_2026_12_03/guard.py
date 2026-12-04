import sys
sys.path.insert(0, ".")
from collections import Counter
from tests.passes.range.test_inline_stores import _hessian, _after_inline_stores, _private_stores, _direction_sized, DIRECTIONS, STATES
from scaly.passes.range import lower_function_range
from scaly.passes.lowering import lower_function
from scaly.ir.program import ProgramOp, walk_program

for guard in (False, True):
  stages = _after_inline_stores(_hessian(guard))
  sized = Counter((chain[-1].args[0].dtype.name, chain[-1].args[0].attrs["size"]) for chain, _ in _private_stores(stages) if chain[-1].args[0].attrs["size"] >= DIRECTIONS * STATES)
  bools = Counter(chain[-1].args[0].attrs["size"] for chain, _ in _private_stores(stages) if chain[-1].args[0].dtype.name == "bool")
  print("guard", guard, "direction-sized private stages", _direction_sized(stages), dict(sized), "| bool stages by size", dict(bools))
  for name, lower in (("range", lower_function_range), ("default", lower_function)):
    prog = lower(_hessian(guard))
    bufs = [n for n in walk_program(prog) if n.op == ProgramOp.BUFFER and n.attrs["address_space"] == "private"]
    big_bool = sorted({(n.dtype.name, n.attrs["shape"]) for n in bufs if n.dtype.name in ("bool", "uint8") and max(n.attrs["shape"], default=0) >= 1000})
    print("   ", name, "private buffers", len(bufs), "bool buffers >= 1000 entries", big_bool[:5])
