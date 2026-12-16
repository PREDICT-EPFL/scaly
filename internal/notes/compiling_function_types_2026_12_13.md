# Let Scaly generate the Python interface

Design experiment, 2026-12-13. The [previous design](function_signatures_without_trees_2026_12_13.md)
made users write a second decorator and tell Scaly what their own class looks like with
arrays. We can get rid of both if Scaly reads the declarations itself.

## The interface I would aim for

```python
@dataclass(frozen=True)
class Gains:
  kp: sc.Scalar
  kd: sc.Scalar


@dataclass(frozen=True)
class State:
  x: sc.Tensor[3]
  gains: Gains
  limit: int
  indices: np.ndarray


@sc.function
def step(s: State, dt: sc.Scalar) -> State:
  return State(s.x + dt * s.gains.kp, s.gains, s.limit, s.indices)
```

The same class and constructor work at both ends. Inside the function, `s.x` is an
expression. Outside, `step(numeric_state, array).x` is a NumPy array. A constructor
mixing expressions and arrays fails. The annotation tells Scaly which arrays are
data. The index array and the integer are static even in a numerical call.

`sc.Tensor[3]` is legal Python at runtime. Stock ty 1.4.0 rejects the integer in a
type expression. The portable spelling is `Vec3 = Annotated[sc.Expr, 3]` and
`x: Vec3`. Both spellings produced byte-identical Python type declarations in this
experiment. The compact spelling requires a tool that understands Scaly annotations.

## The change in approach

A model file contains enough information to derive the signatures without running it.
Read the classes, aliases and decorated function headers. Walk each annotation twice.
Substitute expressions in one walk and numerical buffers in the other. Preserve tuple
structure and use declared field types to separate data from static values. For
`step` the public declaration is equivalent to the following.

```python
step: sc.Function[
  tuple[State[sc.Expr], sc.Expr],
  tuple[State[np.ndarray], np.ndarray],
  State[sc.Expr],
  State[np.ndarray],
]
```

Only the generated type declarations make the classes generic. The runtime still
has one ordinary Python class. Evaluating `State[np.ndarray]` at runtime would
require extra support. Users can already construct `State(...)` and access fields
without writing a specialization.

A mixed record needs a little more generated code. Take a matrix whose stored
pattern is open and a dense right-hand side. Generate two constructor signatures
that choose one mode for the entire record, and type field access according to that
mode. This preserves a dense right-hand side and allows the matrix to be dense or
sparse. It rejects `System(sparse_matrix, symbolic_rhs)` at construction. The earlier
two-variable design allowed it until the call.

There is no overload per function width or tuple shape. The generator writes the
one concrete signature it sees. Existing rules for differentiation still apply,
including conservative seed and output types when the selected leaf is ambiguous.

## Two ways to deliver this

**For a package**, emit a Python stub (`.pyi`) beside the model. The model source
sees symbolic functions and checks their bodies. Importers see the complete public
interface in any of the tested checkers. A build must check the source explicitly
and regenerate or compare the stub. A stale stub can make a wrong call look correct.
The generator must also account for everything else the module exports. The
experiment uses a dedicated model file. It omits aliases from the exported interface.

**For a single file**, give the checker a second view of the open document. Replace
each decorator with a private decorator whose input and return types are known.
Replace the record definitions with imports of their generated declarations. Keep
the body and caller text in place. For example, the private decorator for `step`
accepts a callable taking a symbolic state and an expression and returns the
`Function` above. The checker can see a numerical call just after the definition.

I tested this over the Language Server Protocol with an unmodified ty 1.4.0 server.
The client sent an unsaved document and generated declarations. Hover showed
`Expr` for `s.gains.kp`, `ndarray` for `twice(n, a).x` and the dense or sparse union
for the open matrix. Completion after `twice(n, a).` offered all four fields.
Correcting one mixed call and misspelling a field moved the diagnostic to the body.
Adding a third argument to `cost` made an existing call to its gradient fail on
the next update.

This is a test client. A real editor integration would need to handle incomplete
edits, files that import each other, and navigation back to the original declarations.
The completion probe appended an incomplete expression to an already translated
document. The generator itself parses valid Python. It handles a narrow set of
top-level definitions, literal shapes and local aliases. Nested definitions,
factories, local shape variables, defaults, record methods, and arbitrary Python
type resolution remain open. Those are important in this repository.

## What ran

Local, ignored experiments are in `internal/scratch/function_typing_2026_12_13/generate/`.
From that directory the checks are reproducible with the following commands.

```sh
uv run --no-sync emit.py
uv run --no-sync live/build_buffer.py
uv run --no-sync verify.py
uv run --no-sync live/client.py
uv run --no-sync run.py
uv run --no-sync python -c "import compact,sys; sys.modules['model']=compact; import run"
```

- The portable source, importing client and translated single file were checked
  with ty 1.0.0, ty 1.4.0, Pyright 1.1.414 and mypy 2.4.1 targeting Python 3.12.
  The fixture uses Scaly's actual `Expr` and `Function`, NumPy and SciPy. All four
  reported exactly the 15 marked bad client lines and the three deliberately broken
  source lines. The generator separately rejected numerical input and output
  annotations, a string dimension and a defaulted parameter. The checks compare
  diagnostic locations and use `assert_type` for positive cases.
- Both source spellings ran with Python 3.14.6 through a scratch adapter over the
  current compiler. Numerical checks include two composed steps, a nested tuple
  argument alongside another parameter, nested multipliers for a Lagrangian
  Hessian, a gradient, a ten-argument function plus its forward seed, a dense and
  a sparse matrix, a mapped step and a loop carrying a state.
- The record wrapper binds static values, packs the dynamic fields and reconstructs
  the result. Directly passing it to today's `sc.vmap` failed because the mapped
  body saw a tuple. The scratch adapter instead binds the record first and maps
  the packed function. Its loop uses the same idea for one carry. This addresses
  part of [#578](https://github.com/PREDICT-EPFL/scaly/issues/578). It does not
  establish support for every transform or for differentiating a record function.
  The adapter assumes matching static input and output fields for record results.
  The mapped wrapper is a callable and lacks the full `Function` API. The model
  body's identity decorator stub also permits keyword calls that the runtime does
  not. These are gaps in the prototype.

## Recommendation

Make generation of the public Python interface the first experiment on a real
solver model. Keep the portable annotations as a way to use the model in a stock
Python editor. The compact spelling is worth pursuing if the same generator can
serve local definitions and unsaved buffers reliably. A checker fork would impose
a large maintenance cost. The language server experiment gives us a way to measure
how far we can go without one.

The main design risk is disagreement between the types and what Scaly traces.
The prototype has two readers, one for Python syntax and one for runtime annotations.
A production design needs a shared description of field order, names, shapes,
storage, static values and output structure, with an explicit error when a
declaration cannot be understood. Any general replacement for public trees also
has to cover the existing shape holes, layouts, stable external names and dynamic
groups. The examples here leave those decisions open.
