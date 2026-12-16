# What an imported decorator can infer

Design study, 2026-12-14. This revises the conclusion of
[Import the decorator's type](importing_the_decorator_2026_12_14.md).
Thirteen patterns in the examples and benchmarks tell us little about a
new user's first model. A fixed library of overloads cannot cover arbitrary
tuple nesting this way. Generating just the patterns a project uses looks
viable for a restricted set of declarations. The restriction that matters
most is whether two rules can match the same body.

## How ty distinguishes arities

Python applies `@function` to the function object. In `@function(name="cost")`
the first call receives options and returns a decorator. The checker can wait
until the second call to pick an overload. The argument at that point is the
body, whose callable type includes its parameter list.

```python
@function
def f(p: tuple[Dense, Open]) -> Dense: ...

@function
def g(x: Dense, y: Open) -> Dense: ...
```

Both calls to the decorator take one argument. With `E = sc.Expr`, they
match different callable types.

| Body | Decorator matches | Numerical parameter tuple |
| --- | --- | --- |
| `f` | `Callable[[tuple[E[A], E[B]]], E[R]]` | `tuple[tuple[A, B]]` |
| `g` | `Callable[[E[A], E[B]], E[R]]` | `tuple[A, B]` |

Here `A` is `np.ndarray` and `B` is `NumericalArray`. Each application
infers fresh type arguments. The existing `Function.__call__` unpacks only the
outer tuple. That is why `f((x, y))` and `g(x, y)` work and swapping them
fails. The runtime adapter reads the Python parameters separately and builds
one tree per positional parameter. No stub selects a runtime implementation.

## What grows

For this design, `Expr[N]` removes the dense/open choice from the overload
count. Changing a leaf's numerical type changes the inferred substitution.
Changing the number of parameters, their nesting or the result structure
usually changes the rule.

- With just three possible shapes per parameter, eight positions have
  6,561 ordered combinations before considering results. A single parameter
  with eight ordered leaves admits 429 binary tuple trees. Including singleton
  wrappers gives unbounded depth even for one leaf.
- With one rule per distinct observed signature, the count is at most the
  number of decorated definitions in the generation unit. File size also
  depends on signature length. This bounds the output for a particular
  project. It does not make overload resolution constant time.
- A generic record can hide its internal structure. One rule handled two
  variants of `(State[X, Y], dt) -> State[X, Y]` with nested gains, nested
  tuples and a static integer. New nominal record types in the signature
  still need a way to name them. A stub cannot import a local class.
- The current `sc.group` composes differently. Each call infers one subtree
  and packages its symbolic and numerical types. A parent uses those two
  types without re-reading the children's structure. Supporting another
  level of nesting requires no new overload. This is the property worth
  preserving if we replace the public tree constructors.

Fable's syntax scan found 526 fixed, countable `@sc.function` headers across
examples, benchmarks and tests. They used 38 complete patterns, 17 input
lists and eight output shapes. It skipped 1,079 headers. The scan counted
syntax only, including bare `Expr` that would need storage information.

## What ran

The main experiments used a scratch copy of Scaly with `Expr[Storage]` and the
repository's return inference setting. None changed production sources.

| Check | Observed result |
| --- | --- |
| 206 fixed whole signatures in one stub | ty 1.4.0 inferred every exact `Function` in both orders. The final order also passed ty 1.0.0, Pyright and mypy with a typed enclosing function. |
| Zero inputs, one pair, two inputs, a nested tuple plus one input and 16 inputs | Both ty versions checked direct and configured decorators. For explicit arguments, all eight positive assertions and nine deliberate errors matched. |
| Runtime of the direct decorator | All eight valid cases and nine invalid cases agreed, including a 17-argument forward derivative. The adapter is still built on Scaly's existing trees. |
| Nested generic record | Both ty versions passed six type assertions and rejected five bad calls. The mixed record was rejected when passed to the function. The constructor alone accepted it. Static test only. |
| Replay of Scaly's two typing fixtures | Replaced 29 of 34 function declarations with signatures carrying storage tags. The 12 inferred patterns passed 217 assertions and exactly the 72 expected errors on both ty versions in the working order. |

The 206 cases include flat arities 0 through 16, one grouped parameter of
width 1 through 16, corresponding tuple results, the 132 ordered binary trees
on seven leaves, and all 25 input/output combinations on four leaves per side.
This tests type inference, not compile times. The runtime still limits
`sc.group` to eight children per node. The 16-input numerical run used separate
parameters. Repeating a tuple with `*((x,) * 16)` lost length information in
the ty probe. The explicit calls above gave a stronger check.

The replay derived the tags from earlier declarations. Five functions
claiming `Any` kept the current decorator. Two problems used the prior
checking helper. This checks downstream types, including derivatives,
solvers and maps. It does not establish complete signature-only migration.

## Overlap is the failure mode

[Callable compatibility](https://typing.python.org/en/latest/spec/callables.html#assignability-rules-for-callables)
checks whether a body accepts the required calls. Several signatures can
satisfy that condition. [Overload order](https://typing.python.org/en/latest/spec/overload.html#overload-call-evaluation)
can then affect the answer.

| Body | Failure seen in ty 1.4.0 |
| --- | --- |
| `def f(x, y=...)` with tagged parameters | Short-first inferred one parameter, long-first two. The runtime adapter declares two. |
| `def f(*xs: Dense)` | The same definition inferred zero, one or two parameters under different orders. |
| Input `tuple[Dense, ...]` | A fixed-pair rule can win and reject a valid triple. This broke the existing dynamic group test when I reversed the stub. |
| Output `tuple[Dense, Dense]` | A variable-length result rule can win and erase the length. |
| A base record and a subclass | A body accepting the base can be narrowed to a subclass input. A subclass result can be widened to the base. |
| Broad inputs, unmarked leaves and missing returns | A rule can silently infer `Unknown` or one branch of a union. Bounds on the decorator's type variables alone admitted a spurious intersection for `Expr[str]`. |

I tested every combination of three input positions and one result drawn
from a tensor and two record classes. All 81 types were correct in both
orders with unrelated classes. Making one record inherit from the other
caused 57 wrong types in one order and 27 in reverse. Ordering broader
inputs and narrower results first fixed this fixture in ty and Pyright.
mypy still reported 245 overlapping pairs in the stub. Giving each declaration
a separate decorator attribute, as in `@fn.step`, passed all 81 checks in
both ty versions, Pyright and mypy. That variant repeats the function name
and requires the generated attribute to be current. A stale compatible
attribute can still be wrong.

Separating the variable-length group into a different decorator eliminated
the input ambiguity and mypy's overlapping-rule diagnostics in the typing
replay. With an explicit import of the legacy decorator to disambiguate
Scaly's same-named submodule, Pyright also matched exactly the 72 expected
lines. mypy flagged 68 of those lines plus 11 others. One was on the next
line of a multiline call. Full mypy parity remains open.

## Can we factor the rules?

Fable tried resolving inputs when decorating and outputs at call time.
Its three-parameter wrapper reduced the rule count. The stand-in picked a
symbolic result for a zero-argument call and could not be passed to today's
`sc.gradient`. Ordering numerical calls first should fix the first problem.
The second requires changes across the API.

I tried the alternative of keeping the current `Function` and checking the
body in two stages. An inner `@result` preserves the original parameter list
and computes both result types. An outer `@function` maps the captured
input list and returns the current four-parameter `Function`. Because the
intermediate object exposes input types as data, fixed tuples must precede
variable tuples here. This is the reverse of direct callable matching.

Both ty versions passed the replay and the separate arity probe with the two
stages. Crossing all 14 binary input trees with all 14 output trees on five
leaves per side took 196 direct rules or 28 split rules. All 196 inferred
types checked. On the combined replay and arity fixture the count was **14
either way**. Two stages still have to represent every distinct input list.
They cost a second decorator on every function.

## A compositional alternative that actually worked in ty

Neon found a way to make a tuple expose its two interpretations. The author's
annotation uses a special tuple subclass, here called `Tup`. Each leaf and
record exposes its symbolic and numerical types through two typing-only
properties. The tuple combines the corresponding properties of its children
using descriptors with one case per immediate width. The result of projecting
the tuple is a normal Python tuple type. An invariant wrapper around each
property's result prevents the checker from widening a numerical slot to
accept an expression in a mixed call.

Neon's single decorator stored the raw parameter types and result annotation
on a new two-parameter wrapper. Its call overloads looked up the two
interpretations when a user called the function. Both ty versions passed
its 17 type assertions and rejected all 14 bad calls. That prototype changes
the public type and defers some invalid declarations until a call.

I combined this idea with two-stage inference to keep the existing
`sc.Function`. **Treat the entire parameter list as one more tuple.** The
typing signatures below are the whole decorator interface. `Body` exposes
its two parameters through read-only members and `Dual` describes the two
properties.

```python
def signature[*Ps, R](f: Callable[[*Ps], R], /) -> Body[Tup[*Ps], R]: ...

def function[S, N, O, T](f: Body[Dual[S, N], Dual[O, T]], /) -> sc.Function[S, N, O, T]: ...
```

For a user this looks like the following. The aliases include shape metadata.

```python
@function
@signature
def step(t: Tup[Dense, Tup[Open, Dense]], gain: Dense) -> Tup[Open, Dense]:
    x, (y, z) = t
    return pack(y, x + z * gain)

matrix, x = step((a, (sparse_matrix, b)), gain)
```

The temporary `Body` is a type-checking fiction. The first decorator is a
runtime identity. The second reads the annotations and uses the tree adapter.
The implementation uses internal casts at these two boundaries. `pack` types
an ordinary tuple as the carrier inside the body. Callers pass and receive
ordinary tuples. The experiment requires no generated per-project types.

For widths zero through eight this uses nine cases on each of two descriptors,
plus an invalid fallback on each. The same cases serve argument lists, tuple
inputs and tuple results at every depth. The invalid fallback matters. Without
it a failed descriptor lookup sometimes became `Unknown` and accepted bad
leaves or too many parameters. Returning a type that cannot implement the
property rejected a numerical body parameter, an unmarked plain tuple, a
bad nested leaf, varargs and a ninth parameter in the ty probe.

With the stricter version I obtained the following results.

- Both ty versions checked all 182 fixed stress cases within the width limit.
  These include every ordered binary nesting of seven leaves. A depth-five
  mixed call was rejected. No claim about unlimited checker recursion follows.
- In the replay 28 function declarations use this mechanism. The variable
  tuple and five dynamic declarations retain their old decorators. Both ty
  versions passed the 217 assertions and diagnosed exactly the 72 marked
  lines with suppressions removed. An additional fixture contributed 12
  assertions and ten bad calls including nested arguments and derivatives.
- With the actual Scaly implementation in the scratch copy, the adapter
  compiled and evaluated zero-, one- and two-parameter calls, nested tuples,
  a gradient and two forward derivatives, including a grouped input. A separate
  nested example preserved dense and sparse storage using NumPy and SciPy.
  No end-to-end record tracing or solver run was attempted in this variant.
- A record still needs two property definitions per generic class. Both
  the symbolic and numerical types have to be expressible in its parameters.
  The earlier runtime adapter for records would need separate integration.
- Pyright 1.1.414 and mypy 2.4.1 rejected valid uses even when I moved
  declarations out of the factory. Pyright saw the descriptors instead of
  their projected results. Two direct assignments of the resulting Scaly
  function to ordinary callable annotations also failed in a ty fixture.
  Unannotated results, `Any`, bare `Expr` and arbitrary storage type arguments
  still lead to holes. Invariance can reject returning a dense input from
  a body declared open. The runtime and typing rules need agreement here.

## Decision

I would keep the current implementation while pursuing the recursive variant
as the strongest ty experiment. It recovers the compositional property of
`group`, and preserves the current result type. Its costs are visible in
the source. First decide whether `Tup`, the extra decorator and the record
properties are acceptable. Before relying on it, require invalid declarations
to fail consistently, handle sparse result promises, and exercise real
record transforms and derivative seeds. Keeping a single decorator with this
mechanism currently means a different wrapper and further work on transforms.

If ordinary tuple annotations and multiple checkers are more important,
generate only the observed fixed signatures, keep independent modules small,
and separate genuinely ambiguous cases. Keep a programmatic path for dynamic
groups. Generation must validate the source grammar and detect stale artifacts.
Using a large global fallback that returns `Any` can make a new signature
appear to work without any checking.

The named decorator escape hatch `@fn.model` worked on an unmodified Scaly
installation with a scratch runtime adapter. It compiled a nested sparse
and dense model. It also reproduced the stale stub hazard. After changing
a declared dense output to open and returning a sparse matrix, the unchanged
stub passed `assert_type(result, np.ndarray)` while the runtime returned
`csc_array`. A named entry alone does not close that gap.

## Reproduction

The ignored experiments live in `internal/scratch/function_typing_2026_12_13/depth/arity/`.
Run scripts from their own directories with `uv run --no-sync`. They depend on
the earlier scratch copy, adapters and declaration fixtures. They are local
research artifacts.

- `generate.py`, `parity.py`, `isolate.py`, `compare_isolated.py` and
  `factory_probe.py` exercise the replay and configured decorators.
- `scale.py`, `ambiguity.py`, `matrix.py`, `repair.py` and `contrast.py` cover
  shape count, overload order, inheritance and checker differences.
- `runtime.py`, `named_guard.py`, `named_run.py` and `concrete.py` cover
  direct and named decorators. `concrete/stale_probe.py` creates the stale cases.
- `split_keep.py` and `split_matrix.py` test the input/output split.
  `dual/compare.py` compares Neon's original example and the two-stage one.
- In `dual/integrated/`, `verify.py` checks the stricter replay and stress
  cases. `strict_run.py` and `sparse_demo.py` exercise compiled calls.
  `strict_edge.py` includes deliberately unsupported declarations.
