# Function typing from the signature, 2026-12-13

An exploration. Nothing here is decided or scheduled, and no project file was changed for it.

The question: can a Function's parameters be written once, in the body's signature, and can user
classes be parameters and results ([#578]), while keeping every guarantee listed in
`typing_playground/README.md`? The answer is yes. The proposal below passes ty 1.0.0, ty 1.4.0,
pyright 1.1.414 and mypy 2.4.1 on a stand-in library, with positive and negative cases.

Three agents worked independently from one brief: this session (Claude Fable 5.2), GPT-6.3 Astra and
Gemini 4 Neon. All three reached the same design for data structures. They reached three
different ways to type the decorator, and the proposal takes the simplest one that all four
checkers accept.

[#578]: https://github.com/PREDICT-EPFL/scaly/issues/578

## The proposal in one example

```python
class Gains(sc.Struct[sc.K, "Gains[np.ndarray]"]):
  kp: sc.K = sc.arg(())
  kd: sc.K = sc.arg(())

class State(sc.Struct[sc.K, "State[np.ndarray]"]):
  k: sc.K                    # a tensor, shape bound at the first call
  x: sc.K = sc.arg(3)        # a tensor of shape (3,)
  gains: Gains[sc.K]         # a nested structure
  n: int = 3                 # not typed K, so static

@sc.function
def step(s: State, dt: Annotated[sc.Expr, sc.arg(())]) -> State:
  return State(s.k + 1.0, 2.0 * s.x * dt, s.gains, s.n)

step(State(e, e, Gains(e, e)), e)         # State[Expr]
step(State(a, a, Gains(a, a)), a)         # State[np.ndarray], and .gains.kd is an array
step(State(a, a, Gains(a, a)), e)         # static error: mixed
State(e, a, Gains(e, e))                  # static error: mixed, already at construction
sc.forward(step, wrt="s_x")(num, a, seed) # derivatives keep the parameters and append the seed
last, count = sc.while_loop(go, step, state, dt, max_iter=5)   # the carry is the object
```

What a user writes, compared with today:

- **Each parameter once.** The decorator takes no declarations. A leaf is named after its
  parameter, so the declared name and the bound name can no longer drift. A shape, dtype, pattern
  or layout goes in `Annotated[sc.Expr, sc.arg(...)]`, and a parameter annotated `sc.Expr` alone
  has every part open, as `sc.arg("x")` has today.
- **No `outputs=`.** The result type is read off the return annotation, for one tensor, one
  structure, or a tuple of them. The numerical result is typed too, which today's inferred outputs
  give up as `Any`.
- **A data structure is a class generic in its leaf type.** `State` alone means `State[sc.Expr]`,
  because `sc.K` has that default, so bodies never write the parameter. The numerical side is
  `State[np.ndarray]`, built with the same constructor. Fields typed `K` are tensors, a field
  typed with another structure nests, and everything else is static. Field names are the leaf
  names and field specifiers carry the shapes, the same `sc.arg` as in a signature.
- **One extra token per class**: its numerical counterpart, `"State[np.ndarray]"`, stated in the
  base. Python cannot derive it (see "Why the counterpart must be stated").
- **A plain dataclass with `sc.Expr` fields works unchanged on the symbolic side.** It can be a
  loop carry, a loop parameter, a branch operand and a Function parameter, which is all [#578]
  asks. Only a numerical call needs the class to be a `Struct`; without it that call is a static
  error and not a silent `Any`.

## How it is typed

Four mechanisms, each small. The stub that the checkers ran is
`internal/scratch/function_typing_2026_12_13/fable/design/lib.pyi` on the machine that made this
note (the directory is gitignored), and its essential part is:

```python
class Twin[N]:
  # N is taken and returned, which makes it invariant: a checker may not widen it to make a call fit
  def __twin__(self, _: N, /) -> tuple[Self, N]: ...

class _Pair[S, N](Protocol):
  def __twin__(self, _: N, /) -> tuple[S, N]: ...

class Expr(Twin[np.ndarray]): ...

K = TypeVar("K", Expr, np.ndarray, default=Expr)

@dataclass_transform(field_specifiers=(arg,))
class Struct[KK, NN](Twin[NN]): ...

class _Inputs[SI]:
  @property
  def _inputs(self) -> SI: ...          # read-only, so covariant

class Function[SI, NI, SO, NO](_Inputs[SI]):
  signature: tuple[SI, NI, SO, NO]      # writable, so Function itself stays invariant
  @overload                             # declared by trees, as today
  def __call__[*Ns](self: Function[SI, tuple[*Ns], SO, NO], *args: *Ns) -> NO: ...
  @overload                             # declared by signature, one overload per width
  def __call__[NA, NB](self: _Inputs[tuple[Twin[NA], Twin[NB]]], a: NA, b: NB, /) -> NO: ...
  @overload                             # symbolic, as today
  def __call__[*Ss](self: Function[tuple[*Ss], NI, SO, NO], *args: *Ss) -> SO: ...

@overload                               # one overload per result width, none per parameter count
def function[*Ss, O, N](fn: Callable[[*Ss], _Pair[O, N]], /) -> Function[tuple[*Ss], Twins, O, N]: ...
@overload
def function[*Ss, O1, N1, O2, N2](
  fn: Callable[[*Ss], tuple[_Pair[O1, N1], _Pair[O2, N2]]], /
) -> Function[tuple[*Ss], Twins, tuple[O1, O2], tuple[N1, N2]]: ...
```

1. **A type that may cross a Function boundary knows its numerical counterpart.** `Twin[N]` is a
   base class: `Expr` is a `Twin[np.ndarray]` and a `Struct[K, N]` is a `Twin[N]`. This replaces
   the wrapper value `Tree[S, N]` as the place where the two sides are held together. The type-level
   map Python lacks is still not computed; each type simply carries its own answer.
2. **Results are solved at the decorator.** A return type is in a position where a protocol can
   read it, so `_Pair` yields both the exact result type and its counterpart in one step.
3. **Parameters are solved at the call.** A decorator cannot do it: a body taking `State[Expr]`
   does not accept every `Twin[N]`, so matching its parameters against `Twin[N]` fails, and a type
   variable's bound may not mention another type variable. A method can, by annotating `self`
   with the parameter tuple as a pattern. The decorator therefore records `Twins` in place of the
   numerical parameter list, and the numerical `__call__` reads each counterpart off `self`.
4. **The pattern is matched against a covariant base.** The match needs
   `Function[tuple[State, Expr], ...]` to be usable as `_Inputs[tuple[Twin[NA], Twin[NB]]]`, which
   needs covariance, while loops need `Function` invariant, or a numerical carry is accepted where
   a symbolic one is declared. A small covariant base class used only in the `self` annotation
   gives both.

Explicit trees keep working next to this: `@sc.function(sc.group(...), outputs=...)` still returns
a `Function` whose numerical parameter list is stored, and the two kinds call each other, share
the derivative wrappers and share `while_loop` and `cond`. A seeded wrapper needs two overloads,
one per kind. A solver has two fixed slots, variables and parameters, so it needs no ladder.

## What was checked

`fable/design/` and `fable/three_params/` each hold a stub and its tests, with `assert_type` for what
must be inferred and an ignore comment on every line that must be an error, run with unused ignores
as errors in ty and mypy and with type-ignore comments disabled in pyright. `three_params/` is the
same design without explicit trees, and holds the tuple-result and zero-parameter cases.

| | ty 1.0.0 | ty 1.4.0 | pyright 1.1.414 | mypy 2.4.1 |
| --- | --- | --- | --- | --- |
| Tensors and structures, both sides, nested, static fields | pass | pass | pass | pass |
| Mixed, wrong count, wrong class, wrong nesting rejected | pass | pass | pass | pass |
| Tuple results; nested tuple results fall back to `Any` | pass | pass | pass | pass |
| `forward`, `gradient` over both kinds of Function | pass | pass | pass | pass |
| `while_loop` carrying an object, numerical carry rejected | pass | pass | pass | pass |
| Solver over structure-valued variables and parameters | pass | pass | pass | pass |
| Plain dataclass on the symbolic side | pass | pass | pass | pass |

Not checked: widths above three (the ladder is the same line repeated, and Astra's variant ran
width eight), `numerical_call` and `sparsity` (same mechanism as `__call__`), `vmap`, anything at
run time. No Function was traced for this note.

## What it changes and what it costs

- `Function` keeps four type parameters and stays invariant. The second is `Twins` for a
  Function declared by signature. Code that reads it as a tuple, such as the dense-or-sparse
  overloads of `gradient`, needs a second case.
- `Expr` gains a base class and `Function` gains one. Both can be typing-only.
- Overloads: the decorator gains one per result width and none per parameter count. `__call__`,
  `numerical_call` and `sparsity` each gain one per parameter count. Today's ladders stay as long
  as explicit trees do.
- A wrong numerical call is reported as "no matching overload", as `__call__` reports it today.
  mypy and pyright report a narrower argument error.
- The base class syntax needs nothing newer than Python 3.12. The default on `sc.K` comes from
  `typing_extensions` at type-checking time only, so there is no new runtime dependency. On
  Python 3.13 a user may write `class State[K = sc.Expr](sc.Struct[K, "State[np.ndarray]"])`.
- Calls stay positional. Keyword calls are not typed today either.

Three limits a user will meet:

- **An anonymous tuple cannot be a parameter of a signature-declared Function** if it is to be
  called numerically: a tuple type has nowhere to state its counterpart. Use a `Struct`, which
  also names the parts, or keep the explicit tree. Tuple results are fine.
- **A wrong counterpart is not caught statically.** `class State(sc.Struct[sc.K,
  "Gains[np.ndarray]"])` type-checks. The class can check it when it is created.
- **Shapes cannot be default values.** `def cost(x: sc.Expr = sc.arg(3))` reads better than
  `Annotated`, and ty and mypy accept it, but pyright keeps "has a default" when it captures the
  parameters and then accepts calls with too few arguments (`fable/pyright_defaults/`). Fields
  are unaffected, since field specifiers are standard.

## Why the counterpart must be stated

Turning `State[Expr]` into `State[np.ndarray]` for an unknown class `State` needs a type variable
that stands for a generic class, which Python's type system does not have. Every route around it
was tried:

- A base-class method cannot name "my class with another parameter"; `Self` keeps the parameter.
- A bare generic class passed as a value, matched through a typed `cls`, gives `Box[Unknown]` in
  ty and pyright.
- ty's intersection types give a counterpart with no boilerplate, on an unmodified dataclass:
  `Self & Numerical`, with fields read through a typing-only descriptor on `Expr`
  (`fable/struct_alternatives/test_b.py`). It is ty only, and it has a hole that cannot be closed:
  the numerical object is then a subtype of the symbolic one, so a call mixing a numerical
  structure with a symbolic tensor is accepted as a symbolic call.
- `ty_extensions` 1.4.0 has `Intersection`, `Not`, `Top`, `Bottom` and, in its `_internal` module,
  `TypeOf` and `CallableTypeOf`. It has no operator that maps or rebuilds a type.

Stating it once per class, next to the class name, is the price of keeping the two sides
disjoint in every checker.

## The other designs that work

All were run; the reports and files are in `internal/scratch/function_typing_2026_12_13/astra/`
and `neon/`.

- **Two decorators** (Astra, all four checkers). `@sc.signature` captures the parameter tuple
  twice in a marker type, and `@sc.function` matches one copy exactly and the other against
  `Twin`. The numerical parameter list is then concrete at the decorator and nothing downstream
  changes. The cost is a second decorator on every Function that takes a structure. This is the
  fallback if `Twins` in the second type parameter turns out to disturb too many consumers.
- **A descriptor as `__call__`** (Astra, all four checkers). One decorator, with the numerical
  parameters computed by an overloaded `__get__`. It solves the same problem as mechanism 4 with
  more machinery and a `Via` type that every transform must understand.
- **Intersection aliases** (Neon, ty only). With `type Expr = _Expr & _InTwin[np.ndarray]`, ty
  solves the numerical parameters at the decorator even though parameters are matched in the
  wrong direction. One decorator and a concrete parameter list, but `Expr` stops being a class
  for `isinstance` and for the other checkers.
- **A method on the structure** (Neon, all four checkers). `@sc.method` on a `Struct` returns a
  descriptor, and reading `State.step` is the second step that a module-level name does not have.
  It suits Functions with one main structure and could be added later.
- **A Function written as a class** (Neon; one variant in all four checkers). Inputs are fields,
  the body is a method whose `self` is pinned to `Expr`. No ladders at all and keyword calls, at
  the price of class syntax, a double call or a second name, and separate types for derivatives.

## Dead ends

- A body generic in the leaf type, `def cost[K: (Expr, ndarray)](x: K) -> K`: the map comes for
  free, but the body no longer sees an `Expr`, and every `sc` operation would have to be generic.
- Declarations as the default values of unannotated parameters: ty gives the body `Unknown`.
- Typing an unannotated `def` from its decorator: only a `lambda` gets that.
- ty's `return-type-inference`: an inferred return type does not pass through a decorator.
- Solving the parameters in the decorator expression: a generic bound is refused by ty and
  pyright, `__new__` followed by `__init__` is ignored by ty and loses the exact types in pyright.
- A `Function` that is covariant in its parameters, which makes mechanism 4 unnecessary: loops
  then accept a numerical carry.
- A protocol instead of the `Twin` base class for parameters: ty and pyright accept it and mypy
  cannot solve it through `self`.

## Open questions

1. **Dense or sparse.** Today `arg("x", 3)` types the numerical side as `np.ndarray` and a hole as
   `np.ndarray | sparray`. Here the counterpart belongs to the annotation's type, so `sc.Expr` has
   one answer. Candidates: `sc.Expr` means dense and a typing-only sibling such as `sc.SparseExpr`
   carries the other counterpart (Neon ran this with intersections), or `sc.Expr` means the union
   and results lose precision. This needs a probe on a real mixed dense and sparse structure
   before anything is promised.
2. **Leaf names of fields.** A path such as `s_x` reaches the C header and the `of` and `wrt`
   strings. The separator, collisions with parameter names, and an override for a stable exported
   name are to be chosen, and `docs/dev/versioning.md` then has to state the rule.
3. **Static fields.** [#578] pins that they identify the traced Function and must match across a
   carry. How an index array is hashed, and what the error names, is run-time design not done here.
4. **The spelling of a nameless leaf.** `sc.arg` takes the name first today. Fields and signatures
   need a form without it.
5. **`lagrangian_hessian` over a tuple result** appends the result tree as a parameter, which is an
   anonymous tuple. It needs either a tail of stored numerical types after `Twins` or its own rule.
6. **`sc.problem`.** `vars=` and `params=` repeat the body's two parameters in the same way and
   can move to the signature with the same mechanism; the solver probe covers the typing only.
7. **Whether explicit trees stay public.** They are still needed for anonymous tuple parameters
   and for structure built at run time, such as `sc.group(*parts)`. Everything else could move.
8. **The names** `Struct`, `K`, `Twins` and the word "counterpart" are working names.
9. **ty accepts a numerical operand in `sc.cond`** with the signature tried here, where pyright
   and mypy refuse it. `while_loop` is strict in all four. The `cond` signature needs another form.

## If this goes ahead

In the order that keeps each step usable: move the stub and tests into `typing_playground/` so the
design is pinned by the repository's own checks; settle questions 1, 2 and 4, which fix the
surface; then the signature path for tensors only, which removes the double declaration for most
Functions and needs no `Struct`; then `Struct` with [#578]'s loops and branches; then `sc.problem`.
