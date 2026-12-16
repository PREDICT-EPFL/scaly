# Records in Python and grouped arguments in C

Decision, 2026-12-16. Keep a single Python representation for structured
arguments and results. A function takes and returns tuples. A named tuple
declaration also asks the C exporter to emit a struct. The Python record
prototypes below are experiments and are absent from the public API.

## What ships

```python
type Position = Annotated[sc.Vector2d, "position"]
type Velocity = Annotated[sc.Vector2d, "velocity"]
type State = Annotated[sc.Tup[Position, Velocity], "state"]
```

An explicit name identifies a group even after Python type aliases are expanded.
The same declaration can be built with `sc.Tup.of(Position, Velocity, name="state")`.
Each name prefixes its leaf names for differentiation and the flat interface.
Two occurrences on one side need distinct names. Name the occurrences of
an unnamed alias separately, for example `Annotated[Pair, "left"]` and
`Annotated[Pair, "right"]`.

The [C guide](../../docs/guide/codegen.md#named-tuples-in-c) shows the public
entry. The grouped part of [#534](https://github.com/PREDICT-EPFL/scaly/issues/534)
uses the existing pointer-array entry. The wrapper returns its status and passes
addresses of aligned member buffers. Only the exported header gains declarations.
Automatic differentiation and vectorization can generate many helpers without
adding a family of structs for each one. The wrapper preserves explicitly named
nesting and flattens anonymous tuples, including chunks introduced to meet the
eight-item typing limit. One header can reuse a type for matching input and
output groups. No cross-function C type identity or optional update semantics
are implied.

The initial hand-built PIQP experiment used the test problem from
`tests/integration/test_piqp_sparse.py` with seed 42. Its grouped wrapper
took five pointers including workspace. The flat entry took 58. Both produced
identical bytes for all 38 output buffers, including the 27 statistics. This
was a feasibility check. The exporter tests compile independent C callers for
nested state updates and sparse arrays with different value orders.

## Why general Python records are still open

A useful record needs one declaration, checked constructors and field names,
and predictable field types through nested calls and transforms. Inside the
body, `state.position` must be an expression. A numerical caller needs an array
at the same path. The checker must also reject mixed calls. Python can rebuild
either representation from dataclass fields at runtime. The hard part is
projecting the user's class into both types before any Python executes.

- A frozen dataclass decorator plus `dataclass_transform` gave checked fields
  and a constructor. ty kept the declared class type and ignored the decorator's
  extra members. A runtime-generated subclass could not supply the missing
  symbolic and numerical types to the checker.
- A generic class with per-field descriptors worked if the author supplied
  the storage parameter, threaded it through nested records and spelled the
  numerical version of the class in its own base declaration. That required
  users to understand two layers of typing to write one field.
- Generated stubs made a separate declarations module work. The generator
  had to run after edits, and a stub shadows the entire module. A user could
  no longer put an ordinary function next to its record without also generating
  the function's signature. We removed the stub generator and runtime decorator.
- A plain base class plus a numerical marker let ty infer arrays through nested
  field access. A numerical instance was also a subtype of the symbolic record,
  so mixed calls slipped through in one direction. A descriptor on `Expr`
  also loosened constructors of unrelated dataclasses and broke assignments
  to some union-typed attributes. The experiment below isolated the descriptors
  and made the two modes disjoint, at the cost of new public type annotations.

Revisit records when a checker can express both projections with ordinary
field annotations in the same file, while preserving mixed-call rejection and
the typing of unrelated classes. Tuples already meet those requirements.
They provide positional access in Python and named fields in generated C.

## Same-file Python records

The following spelling worked in an isolated copy with ty 1.0.0 and 1.4.0.

```python
import scaly as sc
import scaly.fields as f

class State(sc.Struct):
    position: f.Vector3d
    velocity: f.Vector3d

@sc.function
def advance(s: sc.Sym[State], dt: sc.Scalar64) -> sc.Sym[State]:
    return State(s.position + dt * s.velocity, s.velocity)
```

The aliases in `scaly.fields` are descriptors only for the checker. At runtime
they resolve to the existing tensor declarations. This keeps descriptor methods
off `Expr`. Putting them on `Expr` also widens unrelated dataclass constructors
and causes false assignment errors for attributes such as `Expr | None`.

The checker reads `Numeric[R]` as the intersection of R with a marker and
`Sym[R]` as the intersection of R with its complement. Both the constructor
and function projections use these disjoint types. A bare R includes both,
so reading its fields safely gives a union. Use the explicit symbolic form
when passing a record through another symbolic function. A numerical helper
takes `sc.Numeric[State]`. Field types follow the enclosing mode through nesting.

Probes covered constructors, keyword arguments, composition, nested fields, tuple
returns, maps and derivatives. Removing the expected-error suppressions produced
diagnostics on all 22 marked lines, including both orders of mixed calls.
The runtime demo checked composition, a mapped call and a Jacobian.

Remaining limits include ty-specific intersection and negation, fixed dense
fields, and methods that need a mode on self. Exact-class tests can narrow a
marked value to Never. A final class has no numerical intersection. Replacing
one field via `dataclasses.replace` can bypass the constructor's mode check.
Keep the same-file approach experimental until these limits are acceptable.
