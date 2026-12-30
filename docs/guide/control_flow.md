# Control flow

A Python loop inside an `@sc.function` body runs when the function is traced. Each iteration adds
another copy of its expressions to the graph. `sc.scan` and `sc.while_loop` instead record a loop
whose body is a Scaly `Function`. The generated code repeats that body when the function is
evaluated, so its size need not grow with the number of steps. Storage and evaluation work still
grow with the number of steps.

## A fixed number of steps

`scan` threads a carry through a sequence of calls and stacks the outputs from each step. For
example, a double integrator has state $x_k = (p_k, v_k)$ and control $u_k$:

\[
x_{k+1} = x_k + 0.1\begin{bmatrix}v_k \\ u_k\end{bmatrix}.
\]

```python
from typing import Annotated

import numpy as np
import scaly as sc

@sc.function
def model(x: sc.Vector2d, u: sc.Scalar64) -> sc.Tup[sc.Vector2d, sc.Scalar64]:
    xnext = x + 0.1 * sc.stack([x[1], u])
    return sc.tup(xnext, sc.sumsqr(x))

@sc.function
def rollout(x0: sc.Vector2d, controls: Annotated[sc.VectorXd, 20]) -> sc.Tup[
    Annotated[sc.Vector2d, "final"],
    Annotated[sc.Scalar64, "cost"],
]:
    final, (costs,) = sc.scan(model, x0, (controls,), length=20)
    return sc.tup(final, costs.sum())

final, cost = rollout(np.array([1.0, 0.0]), np.zeros(20))
print(final, cost)
# [1. 0.] 20.0
```

The body takes its carry first and returns the next carry first. Further results become stacked
outputs. Here `costs` has shape `(20,)`. A body may return only its carry, in which case the second
result of `scan` is an empty tuple. A zero-length scan returns its initial carry and empty stacked
outputs.

Each entry of `xs`, the third argument to `scan`, supplies one body parameter. Its leading axis
indexes the steps, so controls of shape `(20, 2)` supply a two-element control at each step.
`sc.broadcast(parameter)` passes a whole parameter to every step. `sc.window(outer, start, stride)`
reads contiguous windows of a flat array, with the window width taken from the body's parameter
declaration. These are the same argument rules as [mapped calls](functions.md#regular-repetition-vmap).

For several carries, pass a tuple as `init` and declare one body parameter for each entry. The body
returns the next carries before its per-step outputs. Each carry keeps its shape, dtype and sparse
pattern throughout the loop. Carries may contain nested tuples. To carry a named state as a single
parameter, use a `typing.NamedTuple` of `sc.Expr` fields with `@sc.function(symbolic_only=True)`.
The loop keeps the `NamedTuple` class on the returned carry, and `sc.where(condition, a, b)` selects
between two instances of the same `NamedTuple` class field by field.
For a body written with `@sc.function(bare=True)`, carries and slices supply the input dtypes and sparse
patterns, so a sparse carry needs no layout declaration.

Scaly updates carries in place automatically when no old value is read after the new one is
written. It preserves any carry trajectory needed by the backward pass.

With `index=True`, the body takes an int64 scalar step number after its carries and before its
sliced inputs. `reverse=True` executes steps in descending order. Step `k` still reads input slice
`k` and writes stacked output `k`, so reversing execution does not reverse the output layout.

`trip=` accepts an int64 scalar expression for a run-time step count, clamped to `[0, length]`.
Unused stacked entries are zero. A reverse scan starts at this clamped count minus one. The shapes
stay fixed at the static `length`, regardless of the value of `trip`.

The standalone [linear-quadratic regulator (LQR) tuning example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/lqr_tuning.py) runs a Riccati recursion with
`reverse=True`, so that step `k` stores the gain of time `k`, and a closed loop that reads the step
number with `index=True`. The [pendulum example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/mppi_pendulum.py) swings up a
torque-limited pendulum with Model Predictive Path Integral control, mapping a rollout `scan` over
256 sampled control sequences with `vmap`.

## A condition that stops the loop

`while_loop` checks its condition before each step and stops at the first false result, up to a
fixed `max_iter`. The condition and body are Functions with the same inputs. Parameters in
`params=` are passed whole to each step. A condition or body written with `@sc.function(bare=True)`
takes the dtype and sparse pattern of each carry and parameter from the value passed to the loop. To start with an
int32 counter and a bool flag, pass `np.int32(0)` and `False` as initial carries.

For example, Newton iteration approximates $\sqrt{a}$:

```python
@sc.function
def unsolved(
    x: sc.Scalar64,
    a: sc.Scalar64,
) -> Annotated[sc.DenseTensor, sc.TensorType((), sc.dtypes.bool_), "go"]:
    return (x * x - a).abs() > 1e-12

@sc.function
def newton(x: sc.Scalar64, a: sc.Scalar64) -> sc.Scalar64:
    return 0.5 * (x + a / x)

@sc.function
def root(a: sc.Scalar64) -> sc.Scalar64:
    value, count = sc.while_loop(unsolved, newton, sc.const(1.0),
                               max_iter=30, params=(a,))
    return value

print(root(np.array(2.0)))
# 1.414213562373095
```

The body returns only its next carries. `while_loop` returns the final carry and the int64 count
of executed steps. If the condition is false at entry, or `max_iter=0`, the result is the initial
carry and the count is zero. Reaching `max_iter` returns the current carry. It does not signal
convergence or raise an error. The condition can inspect carries and parameters, including the
step number with `index=True`. Intermediate quantities needed by the next condition must be part
of the carry.

Several standalone examples put a whole iterative method in one `while_loop`. The
[periodic orbit example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/periodic_orbit.py) runs Newton's method on a flow map computed by
a Runge-Kutta `scan`. The [robot arm example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/robot_arm_ik.py) solves inverse kinematics by
damped least squares and maps the solver over 500 targets with `vmap`. The
[iterative LQR (iLQR) example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/ilqr.py) wraps a backward `scan` and a forward rollout mapped over eight
step sizes in an outer loop that adapts its regularization.

## A selected branch

`sc.cond` calls one of several Functions. For a boolean selector, False selects the first branch
and True the second. Only the selected branch runs, including any loops and prints inside it.
For example, the square root of an absolute value can choose a branch whose argument is positive:

```python
@sc.function
def negative_root(x: sc.Scalar64) -> Annotated[sc.Scalar64, "root"]:
    return (-x).sqrt()

@sc.function
def positive_root(x: sc.Scalar64) -> Annotated[sc.Scalar64, "root"]:
    return x.sqrt()

@sc.function
def absolute_root(x: sc.Scalar64) -> Annotated[sc.Scalar64, "root"]:
    return sc.cond(x > 0.0, (negative_root, positive_root), x)

print(absolute_root(np.array(-4.0)))
# 2.0
print(sc.gradient(absolute_root, "root", "x")(np.array(-4.0)))
# -0.25
```

The branches take the same operands and return matching tuple structures, shapes, dtypes and
sparse patterns. A branch written with `@sc.function(bare=True)` takes each input's dtype from its operand.
Python scalars bind as `np.asarray` reads them, so `False` binds bool and `0` binds int64.

An integer selector can choose among more than two branches. Its value is
clamped to the range of branch indices. The selector has no derivative. Derivatives follow the
selected branch, and structural sparsity includes the dependencies of every branch.

## Inline callables and automatic capture

A decorated `@sc.function` (including `@sc.function(symbolic_only=True)` and `@sc.function(bare=True)`)
is a standalone procedure and refuses expressions captured from an enclosing `@sc.function` or
`@sc.problem`, even when a parameter shares the same name. Top-level functions keep untagged
inputs, so a module-level `sc.sym` with the same name and type still matches a top-level parameter.

When a loop body, loop condition or branch is specific to one call site, pass a plain Python
function or lambda directly to `sc.scan`, `sc.while_loop` or `sc.cond`. Inline callables can use
`sc.Expr` values from the enclosing function. Scaly passes them to the loop or branch as extra
inputs:

```python
from typing import NamedTuple
import numpy as np
import scaly as sc

class Barrier(NamedTuple):
    mu: sc.Expr
    go: sc.Expr

@sc.function
def lower_to(mu0: sc.Scalar64, floor: sc.Scalar64, rate: sc.Scalar64) -> sc.Scalar64:
    def step(s: Barrier) -> Barrier:
        nw = sc.maximum(rate * s.mu, floor)
        return Barrier(nw, nw > floor)

    final, _ = sc.while_loop(lambda s: s.go, step, Barrier(mu0, mu0 > floor), max_iter=30)
    return final.mu

print(lower_to(np.array(1.0), np.array(1e-3), np.array(0.2)))
# 0.001
```

Only pre-existing outer expressions are captured. Expressions built inside an inline `cond` branch
stay inside that branch and run only when it is selected. Expressions built inside an inline `scan`
or `while_loop` body stay in the loop body graph (matching explicit `params=`), while lowering may
still compute pure loop-invariant values once instead of at every step. A loop that takes no step
computes none of them, so a condition can guard a division or an index built in the loop body.
Derivatives flow through captured expressions as through explicit parameters.

## Derivatives and trajectory storage

Both loops support forward and reverse derivatives. They differentiate the calculation along the
steps taken by the primal loop. A condition and a trip count choose the executed steps and have no
derivative. The derivative holds the number of steps fixed. It does not see the jump when a small
input change adds or removes a step.

```python
control_gradient = sc.gradient(rollout, "cost", "controls")
print(control_gradient(np.array([1.0, 0.0]), np.zeros(20)).shape)
# (20,)

root_derivative = sc.gradient(root, "root", "a")
root_second_derivative = sc.hessian(root, "root", "a")
print(root_derivative(np.array(2.0)))
# 0.35355339059327373
print(root_second_derivative(np.array(2.0)))
# [[-0.08838835]]
```

Reverse mode saves the entering values of the carries that the backward pass reads, then traverses
exactly those steps backwards.
A function returning both the value and its gradient runs the loop forwards once and reuses the
stored values in its backward pass. Forward over reverse computes second derivatives through the
same executed steps, as in `root_second_derivative` above.

When a conditional branch gathers one entry from an array, the backward loop can still process the
full array at each step.

`max_trajectory=` sets a conservative bound on primal trajectory storage for one user loop. The check
counts all carries and uses the static `length` or `max_iter`. For example, a four-element carry at
`length=200` counts as 800 trajectory elements. Stacked outputs do not count toward this limit. Each
nested loop has its own limit, so the limit does not bound the product of their storage. The
default `None` leaves it unlimited. Exceeding a limit raises `ValueError` and names
[`sc.custom_derivative`](../api/functions.md#custom-derivative-rules), which can supply a derivative
that avoids storing the full trajectory. Tangent and backward loops created by differentiation
do not inherit this limit. Higher derivatives can therefore require additional storage.

Forward mode propagates one direction per seeded input element through every step. It does not
compress those directions into a smaller Jacobian for each step. For a Jacobian with respect to a
control sequence, seed buffers and generated constants grow with the horizon. Use reverse mode
for scalar costs differentiated with respect to per-step inputs.

A step can accumulate the gradient of a single indexed read directly into the gradient of a
broadcast array. A `cond` branch that returns a full array gradient, or a step that combines
several masked contributions, can still do array-sized work at each step. The work is quadratic
when the array grows with the number of steps.

The standalone [Sinkhorn example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/sinkhorn_transport.py) differentiates a regularized
transport cost through the iterations of a `while_loop` and compares the gradient with the dual
potential that the envelope theorem predicts. The [system identification example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/ekf_identification.py)
fits model parameters with the gradient of a likelihood through 600 steps of an extended Kalman
filter, and the
[Lagrangian mechanics example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/lagrangian_mechanics.py) takes the Jacobian of a final state
through 5000 integration steps in forward mode.

## Printing inside a loop

`sc.print("x={}", x)` returns `x` and prints when generated code computes that value. A print in a
loop body runs once per executed step. A zero-trip loop does not execute its body prints. Use the
returned expression in the body's outputs. An unused print raises `ValueError` while the function
is traced, because the print does not reach its outputs.

A reverse gradient can print the step values again in reverse order when its partial derivatives
read those values:

```python
@sc.function
def printed_step(x: sc.Scalar64) -> sc.Scalar64:
    value = sc.print("x={}", x)
    return value * value + 1.0

@sc.function
def printed_rollout(initial: sc.Scalar64) -> Annotated[sc.Scalar64, "final"]:
    return sc.scan(printed_step, initial, length=3)[0]

printed_gradient = sc.gradient(printed_rollout, "final", "initial")
print(printed_gradient(np.array(1.0)))
# x=1
# x=2
# x=5
# x=5
# x=2
# x=1
# 80.0
```

The general [printing rules](functions.md#printing-from-generated-code) cover shared prints and
ordering. The [API reference](../api/functions.md#control-flow) lists the loop signatures.
