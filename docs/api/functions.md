# Building functions

Declare the shape and structure of a function with `arg`, `group`, and `@function`. The derivative
wrappers, such as `gradient`, then create functions from that declaration. See the
[functions guide](../guide/functions.md) for examples and the
[derivatives guide](../guide/derivatives.md) for choosing a derivative.

## Declared trees

::: scaly.function.tree.Tree
    options:
      show_source: false
      filters:
        - "!^_"
        - "!^layouts$"

::: scaly.arg
    options:
      show_source: false
      show_signature: false
      heading: 'arg(name, shape=None, /, *, layout=None, pattern=None)'

::: scaly.group

## The decorator

::: scaly.function.api.function

## Derivative requests

Pass these request objects to `Function.factory` when you need several outputs or derivatives in
one function. For a single derivative, the named wrappers below are usually more convenient.

::: scaly.function.factory.DerivSpec

::: scaly.function.factory.Jac

::: scaly.function.factory.Grad

::: scaly.function.factory.Hess

::: scaly.function.factory.SpJac

::: scaly.function.factory.SpHess

::: scaly.function.factory.Fwd

::: scaly.function.factory.Adj

## Named wrappers

The common derivative functions accept either an Expr and an Expr input, or a Function, an output
name, and an input name.

::: scaly.function.api.jacobian

::: scaly.function.api.gradient
    options:
      show_overloads: false

::: scaly.function.api.hessian

::: scaly.function.api.sparse_jacobian

::: scaly.function.api.sparse_hessian

::: scaly.function.api.forward
    options:
      show_overloads: false

::: scaly.function.api.adjoint
    options:
      show_overloads: false

::: scaly.function.api.lagrangian_hessian

::: scaly.function.api.sparse_lagrangian_hessian

## Custom derivative rules

::: scaly.function.api.custom_derivative


## Mapped calls

::: scaly.function.sugar.vmap
    options:
      show_source: false

::: scaly.function.sugar.broadcast

::: scaly.function.sugar.window

## Control flow

::: scaly.function.sugar.scan
    options:
      show_source: false
      show_signature: false
      heading: "scan(body, init, xs=(), *, length, trip=None, index=False, reverse=False, in_place=(), max_trajectory=None)"

::: scaly.function.sugar.while_loop
    options:
      show_source: false
      show_signature: false
      heading: "while_loop(cond, body, init, *, max_iter, params=(), index=False, max_trajectory=None)"

::: scaly.function.sugar.cond
    options:
      show_source: false
      show_signature: false
      heading: "cond(selector, branches, *operands)"
