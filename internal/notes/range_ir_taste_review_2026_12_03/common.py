import scaly.codegen.aot as aot
import scaly.codegen.jit as jit
from scaly.passes.lowering import lower_function
from scaly.passes.range import lower_function_range

def use_range():
  aot.lower_function = lambda fun, *, lanes=1, **kw: lower_function_range(fun, vector_width=lanes, **kw)
  jit._index_key = lambda fun, compiler: None

def use_default():
  aot.lower_function = lower_function
  jit._index_key = lambda fun, compiler: None
