# Derivatives

Scaly differentiates the recorded expression graph. A derivative of a `Function`
is another `Function`, which you can evaluate, compose, and export as C. Named
derivative requests select which output to differentiate and with respect to
which input, while retaining the other inputs as parameters.

The examples assume basic multivariable calculus and familiarity with
[building a Function](functions.md). No experience with automatic differentiation
is needed.

## Gradients and Hessians

For a scalar cost, the gradient gives its rate of change with each input
component. The Hessian is the matrix of second derivatives and describes local
curvature. For a squared tracking cost,

\[
f(x,t)=\lVert x-t\rVert^2, \qquad
\nabla_x f(x,t)=2(x-t), \qquad
\nabla_x^2 f(x,t)=2I.
\]

The tracking cost measures the squared distance from `x` to `target`.

```python
from typing import Annotated

import numpy as np
import scaly as sc

@sc.function
def tracking_cost(x: sc.Vector2d, target: sc.Vector2d) -> Annotated[sc.Scalar64, "cost"]:
    return sc.sumsqr(x - target)

grad = sc.gradient(tracking_cost, wrt="x")
hess = sc.hessian(tracking_cost, wrt="x")
data = (np.array([3.0, 5.0]), np.array([1.0, 2.0]))
print(grad(*data))  # [4. 6.]
print(hess(*data))  # [[2. 0.]
                   #  [0. 2.]]
```

Here `wrt="x"` selects the input to differentiate, holding `target` fixed.
With one input you can omit `wrt`. Use `of` to select an output when a
function returns several. Both derivative functions
still take `(x, target)`, because their calculations may need both values.
A derivative of a function with [open input shapes](functions.md#leaving-shapes-out)
is itself a template, bound at the shapes of each call.

The gradient has the input's shape. The Hessian has shape `(x.size, x.size)`.
Gradient and Hessian requests require a scalar output. Use a Jacobian for a
vector output.

The standalone [quadratic example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/quadratic.py)
evaluates this cost and its derivatives, then exports their generated C.

## Jacobians and flattened dimensions

A Jacobian contains all first derivatives of a vector-valued function. Entry
`J[i, j]` is the derivative of output component `i` with respect to input
component `j`. For the following measurement model,

\[
y(x)=\begin{bmatrix}x_0x_1 \\ x_0+2x_1\end{bmatrix}, \qquad
J(x)=\frac{\partial y}{\partial x}
=\begin{bmatrix}x_1 & x_0 \\ 1 & 2\end{bmatrix}.
\]

```python
@sc.function
def measurements(x: sc.Vector2d) -> sc.Vector2d:
    return sc.stack([x[0] * x[1], x[0] + 2.0 * x[1]])

jac = sc.jacobian(measurements)
x_value = np.array([3.0, 4.0])
print(jac(x_value))  # [[4. 3.]
                     #  [1. 2.]]
```

The Jacobian shape is `(output.size, input.size)`. Matrix-valued inputs and
outputs are flattened in row-major order for these two axes.

The fixed row-major order matters when comparing with a NumPy calculation.
For a matrix input `X`, column `j` of the Jacobian corresponds to
`X.reshape(-1)[j]`, not to a column of `X`.

For large problems with many known zeros, use `sc.sparse_jacobian` or
`sc.sparse_hessian`. These store only the potentially nonzero entries and return
SciPy sparse arrays. See [Sparse derivatives](sparsity.md) for their patterns and
layouts. Sparse Hessians accept `triangle="full"`, `"lower"`, or `"upper"`.

### Choosing the mode

Scaly can compute a Jacobian row in forward mode or in reverse mode, and by default
[estimates](../how_it_works/autodiff.md#reverse-sweeps-for-long-rows) which is cheaper.
If you know better for a particular function, because you measured it or because one
mode is more accurate there, pass `mode` to `sc.jacobian` or `sc.sparse_jacobian`:

```python
jac = sc.jacobian(measurements, mode="reverse")
print(jac(x_value))  # [[4. 3.]
                     #  [1. 2.]]
```

`mode="forward"` and `mode="reverse"` compute every row in that mode. The default,
`mode="auto"`, can use both in one Jacobian. This is often fastest when only a few rows
are long. A forced reverse mode differentiates as `sc.gradient` does. It uses the
reverse rule of a [custom derivative](#custom-derivative-rules), and raises an error for a loop
longer than its trajectory limit.

!!! note "Very large or very small intermediate factors"

    By default, Scaly computes long rows of a Jacobian in reverse mode, as `sc.gradient`
    does, when it estimates that this is cheaper. `sc.sparse_jacobian` always makes this
    choice, and `sc.jacobian` makes it with fewer than a sixteenth as many outputs as inputs.

    Reverse mode multiplies the partial derivatives from the output back to the
    input. A product of factors near `1e200` can overflow in that order and give
    `inf` or NaN, even where `sc.forward`, which multiplies them from the input on,
    stays finite. For example, the derivative of `((x * 1e-200) * 1e200) * 1e200` is
    `1e200`, but reverse mode first forms `1e200 * 1e200`. In the same way, a product
    of factors near `1e-200` can underflow to zero, and a division by a value near
    `1e-310` can overflow. Scale the problem to avoid such intermediate values, or
    pass `mode="forward"`.

## Products with a Jacobian

If you only need `J @ direction`, use `sc.forward`. The direction, also called a
seed, has the input's shape. For the `measurements` function above,

\[
y(x+\varepsilon d)=y(x)+\varepsilon J(x)d+O(\varepsilon^2).
\]

`sc.forward` constructs the function for \(J(x)d\):

```python
fwd = sc.forward(measurements)
print(fwd(x_value, np.array([1.0, 0.0])))  # [4. 1.]
```

`sc.adjoint` constructs \(J(x)^T w\), the gradient of the scalar weighted
output \(w^T y(x)\). The weights have the output's shape:

```python
adj = sc.adjoint(measurements)
print(adj(x_value, np.array([1.0, 2.0])))  # [6. 7.]
```

Both functions append the seed as one parameter after the original parameters.
For `f(x, target)`, call `fwd(x, target, seed)`. For a single grouped
parameter `f((x, target))`, call `fwd((x, target), seed)`.

## Lagrangian Hessians and multiplier structure

Constrained optimization uses derivatives of both the cost and constraints.
For a scalar cost `f(x)` and constraints `g(x)`, the Lagrangian is the weighted
sum

\[
\mathcal{L}(x,\sigma,\lambda)=\sigma f(x)+\lambda^T g(x), \qquad
\nabla_x^2\mathcal{L}=\sigma\nabla_x^2 f+\sum_i\lambda_i\nabla_x^2 g_i.
\]

Scaly's solver interfaces construct this derivative automatically. A direct
request uses every output of a function as one term in that weighted sum:

```python
@sc.function
def model(x: sc.Vector2d) -> sc.Tup[
    Annotated[sc.DenseTensor, "cost"],
    Annotated[sc.DenseTensor, "constraint"],
]:
    return sc.tup(sc.sumsqr(x), sc.stack([x[0] * x[1]]))

lag_hess = sc.lagrangian_hessian(model, "x")
weights = (np.array(1.0), np.array([3.0]))
point = np.array([3.0, 4.0])
print(lag_hess(point, weights))  # [[2. 3.]
                                    #  [3. 2.]]
```

The multiplier structure matches the complete output structure. Every output
participates in the weighted sum. `sc.sparse_lagrangian_hessian` returns a sparse
matrix and accepts the same triangle and layout choices as `sc.sparse_hessian`.

## Values and derivatives in one function

For the `tracking_cost` function above, `Function.factory` can combine the value
and several derivatives into one call:

```python
combined = tracking_cost.factory(
    "tracking_all",
    ["x", "target"],
    ["cost", sc.factory.Grad("cost", "x"), sc.factory.Hess("cost", "x")],
)
cost, gradient, hessian = combined(*data)
print(combined.instantiate().output_names)
# ('cost', 'grad_cost_x', 'hess_cost_x_x')
```

The input list selects the declared leaves. Each leaf becomes one parameter
of the factory function, even if the source groups them. The output list mixes
output names with derivative requests. The [function API reference](../api/functions.md)
lists the request types, including sparse and seeded derivatives.

A factory request for a forward derivative also needs `fwd:<wrt>` in the input
list. An adjoint request needs `lam:<of>`. The `sc.forward` and `sc.adjoint`
wrappers construct those inputs for a single derivative request.

Factory requests also work on shape templates. The transform runs once for each
binding, so values and derivatives keep the shape selected by the call:

```python
@sc.function
def energy(x: sc.VectorXd) -> Annotated[sc.Scalar64, "cost"]:
    return sc.sumsqr(x)

combined = energy.factory("energy_all", ["x"], ["cost", sc.factory.Grad("cost", "x")])
print(combined(np.array([2.0, 3.0])))       # (array(13.), array([4., 6.]))
print(combined(np.array([2.0, 3.0, 4.0])))  # (array(29.), array([4., 6., 8.]))
```

An unbound factory source needs named input declarations. Include every input
with an open shape, dtype or sparse pattern in the selected input list. Fixed inputs may be omitted if
the requested outputs do not depend on them. Seed and weight shapes are checked
against the bound source.

## Derivatives of expressions

You can also differentiate before wrapping expressions in a function:

```python
x = sc.sym("x", 2)
y = sc.stack([x[0] * x[1], x[0] + 2.0 * x[1]])
J = sc.jacobian(y, x)

seed = sc.sym("seed", 2)
directional = sc.jvp(y, x, seed)
weights = sc.sym("weights", 2)
(transposed,) = sc.vjp((y,), (x,), (weights,))
```

`jvp` means Jacobian-vector product and `vjp` means vector-Jacobian product.
`sc.jvp_many(y, x, seeds)` handles several directions, with the seed number as
the first axis. Expression forms of sparse derivatives return a
[sparse matrix](sparse_matrices.md) `Expr`, with the pattern in its type.

## Differentiation inputs

An expression derivative accepts any calculation as its result. Its `wrt`
argument must be an independent input created by `sc.sym` or a `Function`
declaration. Both the result and the input have type `Expr`, but a value
computed from an input cannot itself be used as `wrt`.

```python
@sc.function
def total_derivative(x: sc.Scalar64) -> sc.Scalar64:
    y = 2.0 * x
    loss = y ** 2 + x ** 2
    return sc.gradient(loss, x)

print(total_derivative(np.array(3.0)))  # 30.0

x = sc.sym("x", ())
y = 2.0 * x
try:
    sc.gradient(y ** 2 + x ** 2, y)
except ValueError as error:
    print(error)
# wrt must be an independent input from sc.sym or a Function declaration
```

The derivative with respect to `x` includes both terms of the loss. Asking for
a derivative with respect to `y` leaves a choice: holding the separate use of
`x` fixed gives `2*y`, while substituting `x = y/2` gives `2.5*y`. Declare
separate inputs to request the first partial derivative explicitly:

```python
@sc.function
def partial_cost(y: sc.Scalar64, x: sc.Scalar64) -> sc.Scalar64:
    return y ** 2 + x ** 2

partial_y = sc.gradient(partial_cost, wrt="y")
print(partial_y(np.array(6.0), np.array(3.0)))  # 12.0
```

The function treats its inputs independently, even when the numerical values
passed to them are related. This rule also applies to Jacobians, Hessians,
Jacobian products and sparsity analysis. Slices, reshapes, call results and
constants cannot be used as differentiation inputs. They can appear anywhere
in the calculation being differentiated. An unused input has a zero derivative.

For a calculation that extracts state and parameters from one vector, define
the energy with separate inputs and call its derivative from the larger
calculation:

```python
@sc.function
def energy(x: sc.Vector2d, a: sc.Scalar64) -> sc.DenseTensor:
    return sc.sumsqr(x * x - a)

grad_energy = sc.gradient(energy, wrt="x")

@sc.function
def state_gradient(carry: sc.Vector3d) -> sc.Vector2d:
    return grad_energy(carry[:2], carry[2])

print(state_gradient(np.array([1.0, 3.0, 2.0])))  # [-4. 84.]
```

Here `x` is the differentiation input inside `energy`. The slices supply its
values when the derivative function is called. A Newton step can call its
Hessian in the same way.

## Holding a value fixed in derivatives

`sc.stop_gradient` returns its argument's value and treats it as a constant in
all derivatives. Other uses of the same expression still contribute normally:

```python
@sc.function
def frozen_product(x: sc.Vector2d) -> sc.Scalar64:
    return (x * sc.stop_gradient(x)).sum()

point = np.array([2.0, 3.0])
print(frozen_product(point))                 # 13.0
print(sc.gradient(frozen_product)(point))    # [2. 3.]
print(sc.hessian(frozen_product)(point))     # [[0. 0.]
                                            #  [0. 0.]]
```

Only the first factor contributes to the gradient. Differentiating again keeps
the second factor fixed, so the Hessian is zero. This convention applies in
forward mode, reverse mode and sparsity analysis, including inside calls and
maps. It changes the derivative without changing the evaluated value or its
generated C. Finite-difference checks perturb the input and recompute the
stopped value, so they need not agree with this derivative.

Quadratic-program extraction rejects problems containing `stop_gradient`,
including in their bounds or inside called functions. The proof that a problem
is quadratic requires derivatives of the evaluated cost and constraints.

## Custom derivative rules

`sc.custom_derivative` gives a function rules that replace differentiating its
body. It suits a calculation, such as an iterative solve, whose derivative has
a closed form that is cheaper or more accurate than differentiating every step
of the calculation. The function below solves
\(x^3 + x = p\) entry by entry with 30 Newton steps. Differentiating
\(x^3 + x - p = 0\) at the solution gives

\[
\frac{\partial x}{\partial p} = \frac{1}{3x^2 + 1},
\]

one division per entry, where differentiating the body would differentiate
every Newton step:

```python
@sc.function
def cubic_root(p: sc.VectorXd):
    x = p
    for _ in range(30):
        x = x - (x**3 + x - p) / (3.0 * x * x + 1.0)
    return x

@sc.function
def cubic_root_jvp(p, p_dot):
    x = cubic_root(p)
    return p_dot / (3.0 * x * x + 1.0)

root = sc.custom_derivative(cubic_root, jvp=cubic_root_jvp)
p = np.array([2.0, 10.0, 30.0])
print(root(p))                # [1. 2. 3.]
print(sc.jacobian(root)(p))   # [[0.25       0.         0.        ]
                              #  [0.         0.07692308 0.        ]
                              #  [0.         0.         0.03571429]]
```

The forward rule `jvp` computes the product of the Jacobian with a direction,
as `sc.forward` does. It takes the function's parameters and then one direction
per parameter, here `p_dot` for `p`, and returns the change of each output along
that direction. Every forward derivative of `root` uses it, whether `root` is
called directly, inside another function or in a `vmap`. For several directions
at once, such as the three columns of this Jacobian, scaly applies the rule to
each direction in one mapped loop. A direction the rule never reads is never
computed. Because `cubic_root` leaves its input
shape open, `root` and its rule are templates, bound at the shape of each call.

### Reverse rules and residuals

The reverse rule computes the product of output weights with the Jacobian, as
`sc.adjoint` does, and is what gradients use. It is a pair of functions. `fwd`
takes the parameters and returns `(outputs, residuals)`. `bwd` takes the
residuals and one weight per output, shaped like that output, and returns one
weighted derivative per parameter, shaped like that parameter. The residuals
hold what `bwd` needs, often the solution or a factorization. Readers who know
JAX will recognise its `custom_vjp`. Here the residual is the solution itself:

```python
@sc.function
def cubic_root_fwd(p):
    x = cubic_root(p)
    return x, x

@sc.function
def cubic_root_bwd(x, x_bar):
    return x_bar / (3.0 * x * x + 1.0)

root = sc.custom_derivative(cubic_root, jvp=cubic_root_jvp, fwd=cubic_root_fwd, bwd=cubic_root_bwd)

@sc.function
def cost(p: sc.Vector3d) -> sc.DenseTensor:
    return sc.sumsqr(root(p))

print(sc.gradient(cost)(p))  # [0.5        0.30769231 0.21428571]
print(sc.hessian(cost)(p))   # [[-0.0625      0.          0.        ]
                             #  [ 0.         -0.01001365  0.        ]
                             #  [ 0.          0.         -0.0023688 ]]
```

A call of `root` computes its outputs and residuals together, so the gradient
reuses the solution or the factorization of that call instead of computing it
again. The outputs of `fwd` replace those of the body and should equal them.
The residuals keep their dependence on the inputs, so a second derivative, such
as the Hessian above, differentiates `bwd` and the residuals it reads.

`bwd` needs `fwd`. A mode without a rule, forward or reverse, differentiates
the body. With only `jvp`, a gradient goes through the Newton steps. A `jvp`
rule receives no residuals, which is why `cubic_root_jvp` calls `cubic_root`
again to recover the solution.

The standalone [differentiable model predictive control (MPC) example](https://github.com/PREDICT-EPFL/scaly/blob/main/examples/diffmpc_episode.py)
solves a linear-quadratic MPC by a Riccati `scan` and gives it a reverse rule from the
implicit-function theorem. It checks that rule against reverse mode through the recursion, then
learns the MPC's state weights from the gradient of a closed-loop episode.

### Forward rules that read the residuals

The forward rule `tangent` reads the residuals of `fwd` instead of the
parameters. It mirrors `bwd`. `tangent(residuals, directions)` takes the
residuals and one direction per parameter, and returns the change of each
output along those directions. With the solution as the residual, the cubic
root's forward rule no longer solves the equation again:

```python
@sc.function
def cubic_root_tangent(x, p_dot):
    return p_dot / (3.0 * x * x + 1.0)

root = sc.custom_derivative(cubic_root, fwd=cubic_root_fwd, tangent=cubic_root_tangent, bwd=cubic_root_bwd)
print(sc.jacobian(root)(p))   # [[0.25       0.         0.        ]
                              #  [0.         0.07692308 0.        ]
                              #  [0.         0.         0.03571429]]
```

A call of `root` computes its residuals once, and every direction of the
Jacobian reads them. This matters when a residual is expensive to compute.
The solves in [`scaly.linalg`](linalg.md#derivatives) keep the factorization and the
solution as residuals, so a solution and its Jacobian factor the matrix once,
where a `jvp` rule would factor it again for every direction. As with `bwd`,
an input that the rule reads goes in the residuals, and a second derivative
differentiates the rule and the residuals it reads.

`tangent` needs `fwd`, and `fwd` is given with `bwd`, `tangent` or both.
Without `bwd`, a gradient differentiates the body. A function takes either
`jvp` or `tangent` as its forward rule, and passing both raises `TypeError`.

### Declared sparsity

Sparsity analysis cannot see the derivative a rule computes, so the Jacobian
pattern of a function with rules is dense unless it is declared. The callable
`sparsity(of, wrt, shape)` returns the pattern of output `of` in input `wrt`,
as a boolean mask of `shape` or a `SparsityPattern`:

```python
diagonal = sc.custom_derivative(
    cubic_root, jvp=cubic_root_jvp, sparsity=lambda of, wrt, shape: np.eye(*shape, dtype=bool)
)
print(sc.sparse_jacobian(diagonal)(p).data)  # [0.25       0.07692308 0.03571429]
print(sc.sparse_jacobian(root)(p).nnz)       # 9
```

!!! warning "A declared pattern is taken as given"
    Scaly does not compare the declared pattern with the rule. A pattern that
    leaves out an entry the rule computes gives wrong sparse derivatives
    without an error.

## Non-smooth conventions

`sc.minimum`, `sc.maximum`, `sc.min` and `sc.max` split derivatives equally
among tied extrema. `abs` has slope `sign(x)`, with slope zero at zero.
`floor` and `ceil` have zero derivative everywhere. These conventions apply
in forward and reverse mode. A branch that is not chosen contributes zero
even when its local derivative is NaN or infinite.

A selected zero also guards later partial derivatives across ordinary and mapped
calls. For example, `sqrt(maximum(x, 0))` has derivative zero at `x = -1` in both modes.
Activity comes from select conditions and structural zeros, never from the
numerical value of a derivative. Nested conditions intersect, and contributions
combine by union.

| Boundary | Forward select activity | Reverse select activity |
| --- | --- | --- |
| Ordinary calls and `vmap` | Preserved | Preserved |
| Carried `scan` and `while_loop` | Preserved through iterations and on results | Preserved through iterations and on results |
| Conditional branches | Dropped | Preserved |
| Products of dense matrices | Preserved on the product, dropped from its operands | Preserved in rows of a Jacobian, dropped in `sc.gradient`, `sc.adjoint` and `sc.vjp` |
| Products with a sparse matrix | Preserved on the product, dropped from its operands | Preserved |
| Custom rules, external functions and solver calls | No activity protocol | No activity protocol |

`argmin` and `argmax` return integer indices and have no derivative.
Quadratic-program backends refuse variable-dependent nonsmooth operations,
even when the chosen derivative has a zero Hessian. Express control limits as
variable bounds to keep a quadratic problem.

## Current limitations

Derivatives work through ordinary function calls and `vmap`. Ordinary calls may
expand during differentiation or compilation. Mapped repetition remains
represented as a loop. An active derivative through an optimization solve
raises `NotImplementedError`, including when the solve is inside an ordinary
or mapped function. A solve independent of the differentiated input does not
block its derivative. See [solver sensitivities](solvers.md#nesting-a-solver-in-a-graph)
for the limits of dependency analysis.

Comparisons, `sc.isfinite` and casts to integer or `bool` types have no
derivative, and a gradient of an integer or `bool` value raises `TypeError`.

Matrix products can propagate a nonfinite partial through a zero coefficient.
For example, `(x @ M).sqrt().sum()` with a zero column in `M` can give a NaN
gradient even when the composed function has a finite derivative. The rows that
`sc.jacobian` and `sc.sparse_jacobian` compute in reverse mode skip the zeros of
a constant `M`, so they can be finite where `sc.gradient` gives NaN.

A forward product also multiplies an entry of an operand that a select made
inactive. In `sc.where(a > 0.5, a.sqrt(), 1.0) @ b`, an infinite entry of `b`
turns the zero tangent of an inactive entry into NaN.

`sc.gradient`, `sc.adjoint` and `sc.vjp` drop a select's condition at a product of
dense matrices. For `sc.where(x > 0, x.sqrt() @ sc.const(np.ones((2, 2))), 0.0).sum()` at
`x = [0.0, 0.0]`, a forward product with seed `[1.0, 1.0]` is zero, but the gradient
is `[NaN, NaN]`. The rows that a Jacobian computes in reverse mode keep the condition,
so `sc.jacobian(..., mode="reverse")` gives `[[0.0, 0.0]]`.

See [How differentiation works](../how_it_works/autodiff.md) for the algorithms.
