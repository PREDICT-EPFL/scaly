# Function signatures without public trees, 2026-12-13

Can a signature do the work of `arg`, `group` and `outputs=`? For tensors, named records
and a useful subset of tuples, yes. For the full set of declarations accepted by Scaly today,
I have two counterexamples to the claim in the [first exploration](function_typing_2026_12_13.md).
The one-decorator prototype accepts a body that takes an array where tracing supplies an
expression. The stricter prototype rejects some valid nested tuple declarations.

I would use the stricter version as the reference while exploring a shorter spelling. This
is a design experiment. Nothing has changed in Scaly.

## What a user writes

```python
from typing import Annotated
import scaly as sc

Vec3 = Annotated[sc.Leaf, 3]
Scalar = Annotated[sc.Leaf, ()]


@sc.function
@sc.signature
def cost(x: Vec3, p: Scalar) -> Scalar:
  return (x * x).sum() * p


class State(sc.Struct[sc.Leaf, "State[sc.Array]"]):
  k: Scalar[sc.Leaf]
  x: Vec3[sc.Leaf]
  limit: int


@sc.function
@sc.signature
def step(s: State, dt: Scalar) -> State:
  return State(s.k + 1.0, s.x * dt, s.limit)
```

These are proposed names. `sc.Array` stands for `np.ndarray` in the dense examples.
A shape appears once in an alias. A scalar alias could ship with the library. Parameters,
fields and returns all use annotations, with no default values. For one-off shapes the
corresponding long forms are `Annotated[sc.Expr, 3]` on a parameter and
`Annotated[sc.Leaf, 3]` on a generic field. The integer is runtime metadata. A checker
does not verify it. A richer declaration for layout, dtype, pattern or a stable external
name can occupy the same metadata position. Those options still need a runtime design.

`Leaf` is the old sketch's `K`. It stands for one choice throughout an object. In the
dense probe its definition is `TypeVar("Leaf", Expr, Array, default=Expr)`. The constraint
rejects a constructor mixing expressions and arrays. The default makes `Vec3` in a
function mean `Vec3[Expr]`. Writing `Vec3[Leaf]` inside the class keeps the choice open
until construction. This distinction matters. A bare `Vec3` field would be fixed to
expressions for the checker. The alias and its application to the same type variable can
look identical to runtime annotation inspection.

`Struct` supplies a dataclass constructor and records which type a numerical caller
uses. A field in `Leaf` follows the caller. A nested `Gains[Leaf]` follows it too. A field
declared directly as `int` or `np.ndarray` stays static, even in a numerical call.
The quoted `"State[sc.Array]"` is the remaining repetition. The class promises that
its numerical version is the same class with arrays. A misspelt promise such as
`"Gains[sc.Array]"` needs checking when the class is registered.

For example, with expression `e` and array `a`, the expected types are as follows.

```python
sym = State(e, e, 3)
num = State(a, a, 3)
step(sym, e)       # State[Expr]
step(num, a)       # State[Array]
step(num, a).x     # Array
step(num, e)       # error
step(sym, a)       # error
State(e, a, 3)     # error
```

## Why the two decorators matter

A numerical counterpart, called a twin in the first note, is a type association. It
does no conversion. For `step` the checker needs to construct this type.

```python
Function[tuple[State[Expr], Expr], tuple[State[Array], Array], State[Expr], State[Array]]
```

The two input tuples describe how to call the function. The two remaining arguments
describe the results. There is no second body. Scaly traces the symbolic one and runs
the generated code for numerical inputs.

1. `@signature` reads the callable, saves its exact input tuple twice in a temporary
   generic type and infers both results. The result protocol requires the symbolic
   leaf type. Returning a `State[Array]` fails here.
2. `@function` keeps the first tuple and matches the second against the common base
   of each symbolic input. For `step`, the first slot supplies `State[Array]` and the
   second supplies `Array`. A parameter declared as `Array` or `State[Array]` fails here.
   The temporary type disappears. Derivative wrappers can keep using ordinary tuples.

Matching the callable directly against a function taking any record would require
`step` to accept every type of record. Capturing the tuple first lets the checker
inspect the actual types in it. The two decorators express that order without repeating
a single parameter. Their cost is a second line on every definition. A direct overload
for plain tensors is possible, as in the first exploration. I would use one convention
while comparing designs.

The alternative in `positional/` takes just `@function`. It stores the original
parameters and a separate tuple of numerical arguments added by transforms. Numerical
calls look up the original types through a read-only view of the function. This fixes
the ninth argument of a seeded eight-parameter function, repeated seeds and tuple
multipliers. It also requires a separate set of overloads on each method that needs
the numerical inputs. More importantly, `signature/bad.py` shows ty and Pyright accepting
`def wrong_leaf(x: Array) -> Expr` and the call `wrong_leaf(a)` with result `Expr`.
The trace would actually supply an expression to a body written for arrays. Adding
bounds to parameter types left ty free to infer intersections in `bounded/`.

## Why the intersection failed

In the first experiment a numerical state has type `Intersection[State, Numerical]`.
That says the value meets both descriptions. It can go anywhere a `State` is expected.
For a symbolic overload taking `(State, Expr)`, the call `step(num, e)` therefore
matches. ty 1.4.0 reports `State` as its result. A descriptor can change what
`num.x` reads as without changing that relationship. The nested `num.gains` also
revealed plain `Gains` in this experiment.

I tried requiring `Intersection[State, Not[Numerical]]` on the symbolic side. It
rejects the mixed call, and it rejects `step(sym, e)` too. An ordinary `State`
annotation gives no proof that the object lacks the marker. The generic version
uses disjoint specializations from the start.

## Which trees can go

The dense two-decorator stub has nine overloads for zero to eight separate inputs,
eight for a single fixed tuple of one to eight tensors or records, and one for a
single variable-length tuple of tensors. The inner decorator handles a single result,
a pair, and a special case for the variable-length input. Each is independent of
the number of fields inside a record. The probe includes these cases.

- A tuple `(State, Vec3, Scalar)` can be one parameter. Wrong lengths and mixed
  leaves fail. A field of a record can contain arbitrary ordinary nesting such as
  `tuple[Leaf, tuple[Leaf, Leaf]]`, since the class already tells us how to replace
  its leaf type.
- `def total(parts: tuple[Expr, ...])` keeps a dynamic group as one parameter.
  Matching the variable-length case on the callable first is important. An earlier
  version widened a fixed triple to an arbitrary tuple and accepted a singleton.
  A catch-all `*parts` overload also let Pyright accept `cost(a)`.
- An anonymous `tuple[tuple[Expr, Expr], Expr]` as the input to a function fails
  at decoration. The probe pins that failure. A tuple among multiple arguments and
  arbitrary nested tuple outputs have no general rule either. A record containing
  the tuple is a change to the caller. Adding overloads for every nesting would
  quickly cost more than the existing tree constructors.
- The plain dataclass case from the first note remains useful for symbolic loops.
  The strict stub requires a numerical association on records crossing the boundary.
  It does not cover a plain dataclass with only symbolic fields.

I would remove public trees from the design of new record functions. Retiring them
across Scaly requires deciding whether to keep anonymous tuple calls unchanged.
The current examples in `tests/typing/test_arity.py` include deeply nested inputs.
There is also a separate job for a runtime representation of field paths, static data,
leaf order, binding and reconstruction. The type association alone cannot do that job.

## Evidence

The probes live under the local, ignored `internal/scratch/function_typing_2026_12_13/`.
Run `sh fable/check.sh strict 3.12` and `sh fable/check.sh strict 3.14` from there.
The same commands with `positional` exercise the one-decorator design.

- ty 1.0.0 and 1.4.0, Pyright 1.1.414 and mypy 2.4.1 agreed on both sets of
  positive assertions and expected error lines. The strict set includes 30 marked
  lines, one of which records the unsupported nested tuple. This is a stub with
  stand-in leaf classes. The tests cover representative widths, zero inputs, both
  explicit call methods, derivatives, one and two carries, and a solver sketch.
  The mapping, instantiation and sparsity methods model only propagation of types.
- `cond` kept its positional syntax. One overload per operand count, tested at one
  and two, closes the hole in ty's inference of `*operands`. A single tuple parameter
  also worked. Rejecting numerical operands is an exploratory restriction. Scaly
  currently permits constants and converts them to symbolic operands.
- `arrays/test_real.py` separately uses NumPy and SciPy with the one-decorator
  variant. A record has a dense right-hand side, a matrix accepting an array or
  a sparse array in coordinate, compressed column or compressed row format,
  and a static index array. Both ty versions passed
  at Python 3.12. Pyright and mypy reported errors on exactly the four intended
  lines. The dense output stays an array, the matrix stays a union, and a gradient
  over mixed inputs stays a union. This required an `Open` expression type, two
  field type variables and covariance of the numerical result for the Pyright
  gradient overloads. A mixed record can be constructed and is rejected at the
  function call. The dense-only constructor guarantee does not extend to that
  record. General symbolic composition with `Open` and the full derivative rules
  are unproven. Metadata alone cannot select a numerical type.
- `uv run --no-sync signature/trace.py` ran a separate runtime experiment with
  Scaly on Python 3.14.6. It rebuilt a state and nested parameters in a loop body,
  executed a numerical step and a three-iteration loop, and checked the values
  against NumPy. The C source (3,107 bytes) and header (2,167 bytes) matched
  an independently written flat loop byte for byte with identical names and order.
  Equal index arrays reused the trace. Changed contents or a changed integer
  selected another trace. A body changing the static limit failed with `State.limit`.
  This adapter handles two specific record parameters and fixed dense shapes. It
  builds existing flat declarations internally. It does not establish general
  equivalence, production cache naming, or the safety of arbitrary static objects.

The loop experiment addresses the runtime question in
[#578](https://github.com/PREDICT-EPFL/scaly/issues/578) independently of the
typing question. It is possible to remove the manual packing from a user's loop
while leaving the compiler's flat inputs alone. That is the part I would pursue
even if the public decorator stays unsettled.
