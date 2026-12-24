# The helpers of `piqp_scaly`: what belongs in Scaly

Two custom solvers now share helpers: `examples/piqp_scaly`, and [`shot/nipm_scaly.py`](shot/nipm_scaly.py), which imports `Outlined`, `branch`, `loop`, `Layout`, `const_bool`, `const_int` and `to_float`. This note asks which of them Scaly should absorb. It is a proposal. No decision has been taken.

**Proposal:** don't move them. Let bare Functions take and return dicts, add `sc.any` and `sc.all`, and most of `utils.py` goes away.

## Why `Outlined` and its neighbours exist

They all do one job: give names to a long list of values that crosses a call, a branch or a loop.

A bare Function already does the rest of what `Outlined` does. Called from three places, it gives one C procedure. It takes nested tuples of any length; only annotations stop at eight parts. `sc.cond` and `sc.while_loop` take bare Functions without declarations. What is missing is the names: a dict is refused with "function body must return expressions, optionally nested in tuples".

```python
# today
@lambda f: Outlined(f, "factor")
def factor(v):
  D, dw = v["D"], v["dw"]
  ...
m = loop(lambda s, p: s["go"], lower, start, params, 30, "lower_mu")
sto = branch(begin, ops, keep_old, store_new, Layout.of(held), "store")

# with dicts in bare Functions, where go, lower, keep_old and store_new are bare Functions
@sc.function(bare=True)
def factor(v):
  D, dw = v["D"], v["dw"]
  ...
m, _ = sc.while_loop(go, lower, start, max_iter=30, params=(params,))
sto = sc.cond(begin, (keep_old, store_new), ops)
```

This adds no public name. Keys are fixed when the Function is traced, and a carry or a branch result matches by key.

A prototype replaced the three helpers in `nipm_scaly.py` by a thin dict adapter over bare Functions. The results were identical bit for bit on every 400th recorded solve. The C grew from 17,058 to 18,195 lines, and went back to 17,058 once every bare Function took its sparse values in row-major order, as loops do since [#620](https://github.com/PREDICT-EPFL/scaly/issues/620). So that order should come with the feature. (These counts are at the default vector width. The measured solver uses a width of 1, which gives 10,197 lines.)

## Helper by helper

Uses are call sites outside `utils.py`, in PIQP / in the nonlinear solver.

| Helper | Uses | Proposal |
|---|---:|---|
| `Outlined` | 1 / 7 | Replace by a bare Function with dicts |
| `loop`, `branch` | 1, 1 / 5, 4 | Replace by `sc.while_loop` and `sc.cond` with dicts |
| `Layout` | 10 / 4 | Same in loops and branches. `build.py` still needs it to name the arguments of the exported C |
| `declare`, `named`, `nested` | 5, 8, 2 / 0 | Same |
| `get_fields`, `set_fields`, `with_values` | 14, 7, 4 / 0 | Keep until [#578](https://github.com/PREDICT-EPFL/scaly/issues/578) lets loops take objects |
| `all_true`, `any_true`, `all_finite` | 7, 1, 4 / 0 | Replace by `sc.all` and `sc.any`, which do not exist. The nonlinear solver and `examples/ilqr.py` write them by hand |
| `const_bool`, `const_int` | 6, 27 / 6, 4 | Delete. `sc.const(True)` is a bool and `sc.const(np.int32(3))` an int32 |
| `to_float` | 1 / 3 | Delete. A cast does it |
| `unique_name` | 2 / 0 | Delete. Two Functions of one name already get two names in C |
| `masked_min`, `inf_norm` | 2, 27 / 0 | Keep. They say what an empty vector gives |
| `std_max`, `std_min` | 38, 4 / 0 | Keep. They copy how C++ treats NaN, which [#478](https://github.com/PREDICT-EPFL/scaly/issues/478) does not |
| `at_rows`, `on_rows`, `set_head` | 10, 5, 32 / 0 | Keep. They follow PIQP's data layout |

From the nonlinear solver itself, one more piece looks general: computing one triangle of a symmetric matrix and mirroring it. `scaly.linalg` has a private version. The filter, the watchdog and the step-length rules should stay in the example until a second solver needs the same formulas.

## Fix first: a captured input can give a wrong result

A nested Function that uses a value of its enclosing Function is refused, unless the names match. Then it silently computes something else ([`repro/captured_input.py`](repro/captured_input.py)):

```python
@sc.function(bare=True)
def outer(a, b):
  return sc.function(bare=True)(lambda v: v + a)(b)

outer(x, 10 * x)   # returns 20 x, should be 11 x or an error
```

Inputs are identified by name and type, so the inner Function's `in0` is the outer one's `in0`, and the check for undeclared inputs in `ConcreteFunction.__post_init__` passes. Annotated Functions do the same when a parameter has the same name and type. Dicts would encourage nested bodies, so this comes first.

## What this needs

1. A fix for captured inputs.
2. A decision that amends [Records in Python and grouped arguments in C](../records_and_grouped_c_2026_12_16.md), which says "Keep a single Python representation for structured arguments and results. A function takes and returns tuples." The difficulty it describes is static typing. Bare Functions are already typed `Any`, so the exception can be limited to them. Annotated signatures and the exported C stay as they are.
3. Dicts in bare Functions, with row-major sparse values in every bare call.
4. `sc.any` and `sc.all`, with a defined result for an empty vector.
5. A smaller `utils.py`. The constant helpers, `to_float` and `unique_name` can go without waiting.

Not checked yet: derivatives through a dict carry, and run time without the helpers.
