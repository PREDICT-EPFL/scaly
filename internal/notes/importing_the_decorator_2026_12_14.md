# Import the decorator's type

Design experiment, 2026-12-14. The [previous study](generated_function_types_feasibility_2026_12_13.md)
found that a stub for a model could not tell the checker about functions local
to a factory. A stub for the decorator can. The model imports that decorator
once, and the checker applies its type at every definition, in the original scope.

## The experiment

```python
from bindings import function

Dense = sc.Expr[np.ndarray]
Open = sc.Expr[NumericalArray]

def make(nx: int):
    @function
    def dense(x: Annotated[Dense, nx]) -> Dense:
        return x * x

    @function
    def sparse(x: Annotated[Open, (nx, nx)]) -> Open:
        return x
```

The scratch copy changes `class Expr` to `class Expr[Storage]`. The type argument
records the numerical boundary type. It adds no field to an expression node.
The shape stays in annotation metadata. `NumericalArray` includes supported sparse
arrays and NumPy arrays. A provisional runtime adapter reads the annotations and
constructs the current trees. The one-line `bindings.py` re-exports that adapter.

The generated `bindings.pyi` supplies a single generic rule for both definitions.

```python
def function[A, R](
    fn: Callable[[sc.Expr[A]], sc.Expr[R]], /
) -> sc.Function[tuple[sc.Expr], tuple[A], sc.Expr, R]: ...
```

Fable's earlier registry had to guess which overload matched two signatures both
erased to `(Expr) -> Expr`. Here the checker infers the numerical types from the
arguments of `Expr`. The generator only needs the nesting. For example, a pair
followed by one tensor takes `tuple[Expr[A], Expr[B]], Expr[C]`. A generic
record takes `State[Expr[A]]`. Returning a symbolic `Expr` to a caller still
uses the current public function interface.

This suggests shipping common rules in Scaly. A project could generate extras
for its particular tuple and record structures. A project-specific module must
expose the complete overload set it needs. Arbitrarily adding a second stub
does not merge overloads from two modules.

## Evidence

- The emitter produced two overloads for three nested definitions in the tuple
  fixture and one for two definitions in the record fixture. Renaming a function
  and changing a leaf from dense to open left the first stub byte-identical.
  An unseen two-argument structure raised an error at the decorator.
- Stock ty 1.0.0 and 1.4.0 passed 13 type assertions and rejected exactly the
  12 marked lines across both fixtures. The copied package and the original
  arity and sparse typing tests also passed with generic `Expr`. Those tests
  still use the original decorators. The factory case relies on the repository's
  `return-type-inference = "always"` and an omitted return annotation. A broad
  `-> sc.Function` still erases precision.
- The ty 1.4.0 language server received the original source. An unsaved change
  from open to dense produced new errors at the existing callers. Undoing the
  edit restored the expected diagnostics. No regenerated stub, transformed
  buffer, position mapping or editor adapter was involved in the edit.
- The tuple example compiled and ran with both NumPy and SciPy inputs, retained
  sparse storage, returned the expected dense values and rejected a mixed call.
  The record example was static only. Its module-level generic dataclass was
  imported back into the stub. A class defined inside a factory cannot be
  imported that way.

## Remaining risks

Bare `Expr` lets ty infer `Unknown` for a numerical slot. An unmarked identity
function accepted a string in a negative probe. The generator rejects unmarked
leaves, but a stale stub cannot enforce that restriction by itself. Test a
conservative default and how it affects ordinary symbolic arithmetic before
relying on this. Also test defaults, overload overlap, declarations with the
same structure but different external names, and record constructors that mix
modes. The generic rule by itself cannot recover names for derivative completion.
The adapter still inspects a defining frame for postponed annotations.

Counting only the nesting of `sc.Expr` and fixed tuples in existing `@sc.function`
headers, 61 of the 76 examples and benchmark functions fit 13 distinct patterns.
The other 15 hit `Any` or a variadic tuple. This is a syntax count, not a claim
of working coverage. It is worth testing a small shipped set of overloads before
requiring project generation. The compact `Tensor[nx]` spelling and fully
automatic typing of ordinary dataclasses remain separate problems.

Local probes are under the ignored directory
`internal/scratch/function_typing_2026_12_13/depth/bridge/branded/`.
Run `uv run --no-sync emit.py`, `uv run --no-sync auto_run.py` and
`uv run --no-sync editor.py` from there. The static examples are `auto.py`,
`records.py`, `holes.py` and `stale.py`. The first two mark expected errors.
`uv run --no-sync count.py` prints the pattern counts by directory.
