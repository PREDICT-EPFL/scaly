# The helpers of `piqp_scaly`: what belongs in Scaly

Two custom solvers now share helpers: `examples/piqp_scaly`, and [`shot/nipm_scaly.py`](shot/nipm_scaly.py), which imports `Outlined`, `branch`, `loop`, `Layout`, `const_bool`, `const_int` and `to_float`. This note asks which of them Scaly should absorb. `sc.any` and `sc.all` are agreed. The rest is a proposal.

**Proposal:** don't move them. Let named tuples keep their class inside bare Functions and loops, add `sc.any` and `sc.all` ([#700](https://github.com/PREDICT-EPFL/scaly/issues/700)), and most of `utils.py` goes away. Dicts were considered and set aside for now.

## Why `Outlined` and its neighbours exist

They all do one job: give names to a long list of values that crosses a call, a branch or a loop.

A bare Function already does the rest of what `Outlined` does. Called from three places, it gives one C procedure. It takes nested tuples of any length; only annotations stop at eight parts. `sc.cond` and `sc.while_loop` take bare Functions without declarations. What is missing is the names.

## Named tuples

A `typing.NamedTuple` is a tuple whose elements have names, so it fits the rule that a Function takes and returns tuples. Today it is accepted, but the body and the result get a plain tuple, and `s.mu` fails. The type checker does not know that: ty already gives `S` for the result of a bare Function and of `sc.cond` on an `S`, and `sc.Expr` for its fields. So the runtime is what has to catch up.

```python
class Barrier(NamedTuple):
  mu: sc.Expr
  go: sc.Expr
  changed: sc.Expr

@sc.function(bare=True)
def running(s: Barrier, r: Residuals) -> sc.Expr:
  return s.go

@sc.function(bare=True)
def lower(s: Barrier, r: Residuals) -> Barrier:
  mu = sc.maximum(sc.minimum(0.2 * s.mu, s.mu**1.5), floor)
  moved = sc.not_equal(mu, s.mu)
  return Barrier(mu, go=moved & (optimality(mu, r) < 10 * mu), changed=s.changed | moved)

s, _ = sc.while_loop(running, lower, start, max_iter=30, params=(residuals,))
```

Named tuples nest, have no limit of eight fields in a bare Function, and `s._replace(mu=...)` updates one field.

A prototype of about 50 changed lines in `src/scaly/function/` does this for calls, `sc.cond`, `sc.scan` and `sc.while_loop`. With it, `nipm_scaly.py` runs on named tuples in place of `Outlined`, `loop` and `branch`, and gives the same results bit for bit on 21 recorded solves. Gradients through a named carry are right on a small example. It is kept as [`repro/named_tuples.patch`](repro/named_tuples.patch), against main at 1d885998, for reading rather than merging: the tests of `tests/function` pass with it, and the full suite was not run. It showed three things to settle:

- **A named tuple is one carry.** A loop spreads a tuple `init` over several parameters. A named tuple should arrive as one, as in the example above.
- **Two classes with the same field types need two traces.** Python compares named tuples as plain tuples, so the cache of traced bodies must look at the class too. Otherwise `s.x` can read the field of another class.
- **Sparse values need one order.** Bare Functions called directly or by `sc.cond` store them by column, and loops by row since [#620](https://github.com/PREDICT-EPFL/scaly/issues/620). The reordering took the solver from 10,195 to 11,332 lines of C. Row order everywhere inside the graph brings it back to 10,195.

Next steps that would shorten solvers further, not prototyped:

- `sc.while_loop`, `sc.scan` and `sc.cond` take a plain Python function as a bare one, which removes most decorators.
- `sc.where(c, new, old)` takes two named tuples of one class. The nonlinear solver writes this as a dict comprehension each time.
- The result type of `sc.while_loop` on a named tuple, which ty sees as `Any` today.
- Named tuples in annotated signatures. The fields would have to be arrays outside and expressions inside, which is the difficulty that [Records in Python and grouped arguments in C](../records_and_grouped_c_2026_12_16.md) describes. Exported entry points keep `sc.Tup` with named leaves until then.

## Helper by helper

Uses are call sites outside `utils.py`, in PIQP / in the nonlinear solver.

| Helper | Uses | Proposal |
|---|---:|---|
| `Outlined` | 1 / 7 | Replace by a bare Function on named tuples |
| `loop`, `branch` | 1, 1 / 5, 4 | Replace by `sc.while_loop` and `sc.cond` on named tuples |
| `Layout` | 10 / 4 | Same in loops and branches. `build.py` still needs it to name the arguments of the exported C |
| `declare`, `named`, `nested` | 5, 8, 2 / 0 | Same |
| `get_fields`, `set_fields`, `with_values` | 14, 7, 4 / 0 | Named tuples cover the values. Objects with methods and static fields wait for [#578](https://github.com/PREDICT-EPFL/scaly/issues/578) |
| `all_true`, `any_true`, `all_finite` | 7, 1, 4 / 0 | Replace by `sc.all` and `sc.any` ([#700](https://github.com/PREDICT-EPFL/scaly/issues/700)). The nonlinear solver and `examples/ilqr.py` write them by hand |
| `const_bool`, `const_int` | 6, 27 / 6, 4 | Delete. `sc.const(True)` is a bool and `sc.const(np.int32(3))` an int32 |
| `to_float` | 1 / 3 | Delete. A cast does it |
| `unique_name` | 2 / 0 | Delete. Two Functions of one name already get two names in C |
| `masked_min`, `inf_norm` | 2, 27 / 0 | Keep. They say what an empty vector gives |
| `std_max`, `std_min` | 38, 4 / 0 | Keep. They copy how C++ treats NaN, which [#478](https://github.com/PREDICT-EPFL/scaly/issues/478) does not |
| `at_rows`, `on_rows`, `set_head` | 10, 5, 32 / 0 | Keep. They follow PIQP's data layout |

From the nonlinear solver itself, one more piece looks general: computing one triangle of a symmetric matrix and mirroring it. `scaly.linalg` has a private version. The filter, the watchdog and the step-length rules should stay in the example until a second solver needs the same formulas.

## Fix first: a captured input can give a wrong result ([#699](https://github.com/PREDICT-EPFL/scaly/issues/699))

A nested Function that uses a value of its enclosing Function is refused, unless the names match. Then it silently computes something else ([`repro/captured_input.py`](repro/captured_input.py)):

```python
@sc.function(bare=True)
def outer(a, b):
  return sc.function(bare=True)(lambda v: v + a)(b)

outer(x, 10 * x)   # returns 20 x, should be 11 x or an error
```

Inputs are identified by name and type, so the inner Function's `in0` is the outer one's `in0`, and the check for undeclared inputs in `ConcreteFunction.__post_init__` passes. Annotated Functions do the same when a parameter has the same name and type. Solvers written with loops nest bodies all the time, so this comes first.
