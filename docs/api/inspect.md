# Compiler report

`scaly.inspect` reports how scaly compiles one function to C: the time each compiler pass takes,
the intermediate representation (IR) after each pass, and counts for each generated procedure. It
compiles the function as `render_c_source` would, but does not build a library.

```python
from typing import Annotated

import scaly as sc
from scaly.inspect import inspect_function


@sc.function
def scaled(x: Annotated[sc.VectorXd, 16]) -> Annotated[sc.VectorXd, 16, "y"]:
    return x.sin() * 2.0 + 1.0


report = inspect_function(scaled, vector_width=4)
print(report.diff("scalarize", "schedule"))
```

```
--- scalarize
+++ schedule
@@ -1,4 +1,4 @@
 range.func @scaled(%x: param<16xfloat64, input>, %y: param<16xfloat64, output>) {
-  %r0 = range.range dense<16> {axis=loop} : int64
+  %r0 = range.range dense<16> {axis=vector, vector_width=4} : int64
   %0 = range.store %y[%r0] = range.add(range.mul(range.sin(range.index %x[%r0]), 2.0), 1.0) over (%r0) : float64
 }
```

The scheduling pass has turned the loop over the 16 entries into a loop over vectors of four.
`report.summary()` prints three tables. The first gives the milliseconds spent in each pass,
summed over every function the compilation reaches. The second gives, for each procedure, its
size in the C source, the floating-point operations it spells out, its copy and zero-fill loops
and its vector loops. The third is the call tree with the workspace each procedure needs. External functions, such as
solvers, appear in the tree with the workspace they ask for.
`report.listing(stage)` prints the IR after one stage. The stages are `normalized`, the range
passes `rangeify`, `inline_stores`, `stages`, `fuse`, `scalarize` and `schedule`, then `lowered`
and the program passes, and finally `c`. The [IR page](../how_it_works/ir.md) describes the three listings.

The same report is available from the command line. The target names a `Function` as
`module:attribute`, as for `scaly_codegen`. With the example above saved as `models.py` in the
current directory:

```bash
PYTHONPATH=. uv run scaly_inspect models:scaled --vector-width 4
PYTHONPATH=. uv run scaly_inspect models:scaled --vector-width 4 --diff scalarize schedule
PYTHONPATH=. uv run scaly_inspect models:scaled --listing prepare_scalar
```

::: scaly.inspect.inspect_function

::: scaly.inspect.Report

::: scaly.inspect.Procedure
