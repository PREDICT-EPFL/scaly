# How differentiation works

The [derivatives guide](../guide/derivatives.md) shows how to request
derivatives, and [Sparse derivatives](../guide/sparsity.md) shows how to read compact
values. This page shows how Scaly builds them: which automatic differentiation
(AD) mode each request uses, how known zeros reduce the work, and how a mapped
stage function stays mapped through differentiation. The general theory is in
Griewank and Walther's book[^griewank].

## The chain rule, one node at a time

Here is the gradient of \(f(x)=\sin(x^2)\) as Scaly builds it, printed with
`sc.render_expr_assembly`:

```python
from typing import Annotated

@sc.function
def f(x: sc.Scalar64) -> Annotated[sc.DenseTensor, "y"]:
    return (x * x).sin()

print(sc.render_expr_assembly(sc.gradient(f, "y", "x")))
```

```
expr.module {
  expr.func @f_grad_y_x(%x: tensor<float64 diff>) -> (%grad_y_x: tensor<float64 diff>) {
    %0 = expr.const {lowering="auto", value=1.} : tensor<float64>
    %1 = expr.input {lowering="auto", name="x"} : tensor<float64 diff>
    %2 = expr.mul(%1, %1) : tensor<float64 diff>
    %3 = expr.cos(%2) : tensor<float64 diff>
    %4 = expr.mul(%0, %3) : tensor<float64 diff>
    %5 = expr.mul(%4, %1) : tensor<float64 diff>
    %6 = expr.add(%5, %5) : tensor<float64 diff>
    expr.return %6
  }
}
```

A reverse pass starts from the output with weight one, `%0`, and visits the
nodes from the output back to the input. Each operation has a local rule that
adds new nodes. The sine contributes `%4`, the weight times \(\cos(x^2)\). The
product `x * x` contributes that value times `x` once for each operand, and
since both operands are the same node, the two contributions are the same node
`%5`, added to itself. [Interning](architecture.md#properties-of-the-ir) is what
makes them the same node.

The result is an ordinary expression graph, so the usual passes apply before
code generation. Simplification removes the multiplication by one and turns
`%5 + %5` into `2 * %5`, as the one statement of the lowered program shows:

```
prog.store prog.mul(2, prog.mul(prog.cos(prog.mul(%v0, %v0)), %v0)), %grad_y_x[0] : float64
```

## Which mode builds which derivative

Forward mode propagates an input direction \(v\) from the inputs to the outputs
and yields \(Jv\). Reverse mode propagates output weights \(w\) backwards and
yields \(J^Tw\). Every derivative request is built from these two passes:

| Request                                     | Construction                                          |
| ------------------------------------------- | ----------------------------------------------------- |
| `sc.forward`, `sc.jvp`                      | One forward pass                                      |
| `sc.adjoint`, `sc.vjp`, `sc.gradient`       | One reverse pass                                      |
| `sc.jacobian`                               | One batched forward pass seeded with the identity, or the sparse Jacobian with its zeros when there are few rows |
| `sc.hessian`                                | Forward over reverse: the Jacobian of the gradient    |
| `sc.sparse_jacobian`                        | A colored forward pass, and reverse sweeps for long rows |
| `sc.sparse_hessian`                         | Forward over reverse, seeded by star coloring         |
| `sc.lagrangian_hessian` and its sparse form | The Hessian of the scalar \(\sigma f+\lambda^Tg\)     |

The Hessian is built *forward over reverse*: one reverse pass gives the
gradient as an expression, and forward mode then differentiates that gradient.
Each forward direction costs a small multiple of one gradient evaluation, so
the number of directions decides the cost[^griewank]. Dense Hessians use one
direction per input, and sparse Hessians use one per color. A Lagrangian
Hessian first forms the weighted sum of all outputs as one scalar, so it needs
a single reverse pass however many constraints there are.

A batched forward pass carries all its directions through the graph together,
as an extra leading axis on every tangent. Work that does not depend on the
direction is then shared. The sine rule computes one cosine for every
direction, and chain-rule steps repeated per direction become small matrix
products. Single-direction products use the same pass with an axis of length
one. An operation without a derivative rule raises an error naming the
operation and the function whose body contains it.

## Finding the pattern

Before building a sparse derivative, Scaly finds which entries can be nonzero.
It walks the graph once and keeps, for every node, a Boolean matrix saying which
input elements each of its elements can depend on. An elementwise operation
takes the union of its operands' rows, an axis sum merges rows within each reduction group, a gather
picks rows, and a call composes the callee's pattern with its arguments'
patterns. No numbers and no derivatives are involved[^griewank].

```python
@sc.function
def f(x: sc.Vector3d) -> Annotated[sc.DenseTensor, "y"]:
    return sc.stack([x[0] * x[2], x[1] ** 2, 2.0 * x[0] + x[2] ** 2])

x = sc.sym("x", 3)
pattern = sc.jacobian_sparsity(f(x), x)
print(pattern.to_mask().astype(int))
# [[1 0 1]
#  [0 1 0]
#  [1 0 1]]
```

A sparse Hessian uses the same analysis on the gradient's expression graph,
then adds the transpose so that the pattern is symmetric.

## Sharing directions between columns

The Jacobian of `f` above is

\[
J(x)=\begin{bmatrix}
x_2 & 0 & x_0 \\
0 & 2x_1 & 0 \\
2 & 0 & 2x_2
\end{bmatrix}.
\]

Columns 0 and 1 have no row in common, so a single forward direction
\((1,1,0)^T\) gives both of them at once without mixing their entries. Column
coloring finds such groups[^cpr]:

```python
colors = sc.column_coloring(pattern)
print(colors)                   # (0, 0, 1)
print(sc.color_groups(colors))  # ((0, 1), (2,))
```

Each color becomes one column of a seed matrix \(S\), and forward mode computes
the compressed product \(JS\):

\[
S=\begin{bmatrix}1&0\\1&0\\0&1\end{bmatrix},
\qquad
JS=\begin{bmatrix}
x_2 & x_0 \\
2x_1 & 0 \\
2 & 2x_2
\end{bmatrix}.
\]

Evaluating those two directions at \(x=(1,2,3)\) with `sc.forward` gives the
same numbers as the compact values of `sc.sparse_jacobian`:

```python
seeds = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
fwd = sc.forward(f, "y", "x")
x_value = np.array([1.0, 2.0, 3.0])
print(np.stack([fwd(x_value, s) for s in seeds], axis=1))
# [[3. 1.]
#  [4. 0.]
#  [2. 6.]]

sparse_jac = sc.sparse_jacobian(f, "y", "x")
print(sparse_jac(x_value).data)  # [3. 2. 4. 1. 6.]
```

Entry \((i,j)\) of \(J\) is entry \((i,\,\text{color}(j))\) of \(JS\). The
recovery is therefore a fixed gather from the compressed product, computed when
the derivative is built:

| Entry of \(J\) | \((0,0)\) | \((0,2)\) | \((1,1)\) | \((2,0)\) | \((2,2)\) |
| -------------- | --------- | --------- | --------- | --------- | --------- |
| Entry of \(JS\) | \((0,0)\) | \((0,1)\) | \((1,0)\) | \((2,0)\) | \((2,1)\) |
| Value          | 3         | 1         | 4         | 2         | 6         |

The table lists entries by row. The output uses compressed sparse column, or
CSC, order by default, so its `.data` lists the five values column by column.

The coloring is greedy: each column, in order, takes the smallest color not
used by an earlier column that shares a row with it. Finding the fewest colors
is NP-hard[^color], so Scaly settles for this greedy choice. The defect
Jacobian of the
[multiple-shooting example](../guide/getting_started.md#bonus-repeated-stages-with-vmap)
needs three colors whether the horizon has 6 stages or 50. CasADi computes
sparse Jacobians and Hessians in the same way, from a propagated pattern and a
graph coloring[^casadi].

## Reverse sweeps for long rows

A row with many entries forces as many colors, because no two of its columns can
share a direction. One reverse pass computes that whole row. Scaly therefore
gives each row of a sparse Jacobian to one of the two modes. Here a model has one
equation per variable and a budget that sums over all of them:

```python
n = 16

@sc.function
def budgeted(x: Annotated[sc.VectorXd, n]) -> Annotated[sc.VectorXd, n + 1]:
    return sc.concat([x.sin(), sc.sumsqr(x).reshape((1,))])
```

Forward mode alone needs 16 directions. With the last row in reverse, one
direction gives the diagonal and one reverse sweep gives the budget row. Rows
that share no column can share a sweep, just as columns that share no row can
share a direction.

Scaly compares estimated passes over the graph. The directions of a batched
forward pass share the work that does not depend on them and run in vectorized
loops, while reverse sweeps run one after another. The estimate therefore counts
four forward directions as one pass and each sweep as one, on every processor. The
longest rows go to reverse mode if the total is then smaller. A single dense row
is computed in reverse from five entries on, and a dense block with as many rows
as columns stays in forward mode. `sc.jacobian` computes all its columns in one
batch, which is faster than the estimate says. It therefore uses reverse mode only with
fewer rows than a sixteenth of its columns. It then computes the entries of the sparse
Jacobian, with this choice of modes, and fills in the zeros. The `mode` argument
of both functions [replaces this estimate](../guide/derivatives.md#choosing-the-mode).

The two modes must also give the same derivative. The guide describes the
exceptions: [overflow and underflow](../guide/derivatives.md#jacobians-and-flattened-dimensions),
[zeros of a constant matrix](../guide/derivatives.md#current-limitations), and the inactive entries that
[forward mode does not skip](../guide/derivatives.md#non-smooth-conventions) in conditional branches and
matrix products. Forward mode keeps every row when the graph contains a custom derivative rule, whose two directions the user
writes separately, or a loop longer than its trajectory limit, which reverse mode
cannot store. It also keeps them when the graph converts between `float32` and
`float64`, because the two modes round the derivative at different places.
Each sweep selects its rows with a condition rather than a zero weight, so an
infinite partial derivative of another row does not turn an entry into NaN.

## Star coloring for Hessians

A parameter shared by every stage gives the Hessian an arrow shape, with a
diagonal and one dense row and column:

```python
N = 4

@sc.function
def stage(x: sc.Vector1d, p: sc.Vector1d) -> Annotated[sc.DenseTensor, "c"]:
    return (x * p).sin().sum()

@sc.function
def total(w: Annotated[sc.VectorXd, N + 1]) -> Annotated[sc.DenseTensor, "cost"]:
    return sc.vmap(stage, N)(w[:N].reshape((N, 1)), sc.broadcast(w[N:])).ravel().sum()

hess = sc.sparse_hessian(total, "cost", "w")
pattern = hess.sparsity()
assert pattern is not None
print(pattern.to_mask().astype(int))
# [[1 0 0 0 1]
#  [0 1 0 0 1]
#  [0 0 1 0 1]
#  [0 0 0 1 1]
#  [1 1 1 1 1]]
print(sc.column_coloring(pattern))  # (0, 1, 2, 3, 4)
print(sc.star_coloring(pattern))    # (0, 0, 0, 0, 1)
```

Column coloring needs a color per column, because every column meets the last
row. With 50 stages it needs 51 directions. Star coloring needs two for any
number of stages. It uses symmetry: an entry the compressed product cannot
separate in one place can be read at its mirror position.

With the star coloring, \(S\) groups the four stage columns and leaves the
parameter column alone:

\[
H=\begin{bmatrix}
a_0 & & & & b_0 \\
& a_1 & & & b_1 \\
& & a_2 & & b_2 \\
& & & a_3 & b_3 \\
b_0 & b_1 & b_2 & b_3 & c
\end{bmatrix},
\qquad
HS=\begin{bmatrix}
a_0 & b_0 \\
a_1 & b_1 \\
a_2 & b_2 \\
a_3 & b_3 \\
b_0+b_1+b_2+b_3 & c
\end{bmatrix}.
\]

The last row of the first column mixes four entries, so \(b_k\) cannot be read
there. It is read from row \(k\) of the second column instead, where it stands
alone. In general, entry \((i,j)\) is read from row \(i\) of column
\(\text{color}(j)\) when no other column of that color has an entry in row
\(i\), and otherwise from row \(j\) of column \(\text{color}(i)\). Star
coloring is the condition that makes one of the two always work: the coloring
is proper, and no path of three edges in the pattern's graph uses only two
colors[^cm]. Treating \(H\) as an ordinary Jacobian instead would need a
distance-2 coloring, which is the column coloring above[^color].

## Mapped derivatives

A mapped call is one stage function applied over slices of its inputs.
Differentiating it produces a mapped call of the stage function's derivative,
over the same slices, instead of a copy per stage. Scaly caches each stage
derivative function per callee, so repeated requests reuse it.

### Forward mode

Here is the sparse Jacobian of the mapped residual from
[Sparse derivatives](../guide/sparsity.md#sparse-derivatives-and-mapped-structure), with
`N = 4`:

```python
stage_jac = sc.sparse_jacobian(stages)
print(sc.render_expr_assembly(stage_jac))
```

The outer function of the printed module is one mapped call, one gather and a
`pack` operation (the stage derivative function is omitted):

```
  expr.func @stages_spjac_stages_zs(%zs: tensor<8xfloat64 diff>) -> (%spjac_stages_zs: tensor<8x8xfloat64 diff nnz=16 pattern=a3f5f14ab331>) {
    %0 = expr.input {lowering="auto", name="zs"} : tensor<8xfloat64 diff>
    %1 = expr.loop(%0) {callee="stage_fwd_d88f5d3f27", cond=None, index=False, length=4, n_carry=0, output=0, reverse=False, starts=[0], strides=[2]} : tensor<16xfloat64 diff>
    %2 = expr.const {lowering="auto", value=[ 0,  2,  1, ..., 14, 13, 15]} : tensor<16xint64>
    %3 = expr.gather(%1, %2) {axis=None, fill_value=0.0, mode="promise_in_bounds"} : tensor<16xfloat64 diff>
    %4 = expr.pack(%3) {pattern=pattern<8x8 nnz=16 digest=a3f5f14ab331>} : tensor<8x8xfloat64 diff nnz=16 pattern=a3f5f14ab331>
    expr.return %4
  }
```

Scaly colors the stage's own 2 by 2 pattern rather than the 8 by 8 global
one. The stage derivative takes only `z`, and its two seed directions are
constants inside its body, where the multiplications by zero and one fold away. The
gather puts the four values each stage returns into row-major pattern order.
The `pack` gives the resulting 8 by 8 sparse matrix its stored pattern. When
the stage reads the variable through several arguments, such as a state and a
control, one mapped call returns every derivative that depends on the stage's
inputs, so each stage runs its forward pass once. The choice between directions
and reverse sweeps is made on the stage's pattern too, so a stage with few
outputs and many inputs becomes a mapped call of reverse sweeps.

This path applies when each mapped input either consists of fixed slices of the
differentiation variable or does not depend on it. The
[multiple-shooting example](../guide/getting_started.md#bonus-repeated-stages-with-vmap)
is such a case. Scaly then colors one stage pattern for each input that reads
the variable. When a mapped input is computed from the
variable, Scaly colors the global pattern instead. The derivative is still one mapped
call of a stage derivative with constant seeds, and the number of directions
is the one the global coloring needs.

### Reverse mode

Reverse mode builds one stage adjoint function and maps it over the stages.
Each stage returns the adjoint of its input slice, and the outer function adds
these into the full input. How it adds them depends on how the slices overlap.
This cost links neighbouring points of a trajectory `z` with a window of two
values and stride one, and shares a weight `p` between all stages:

```python
N = 4

@sc.function
def link(zz: sc.Vector2d, p: sc.Vector1d) -> Annotated[sc.DenseTensor, "c"]:
    return p[0] * (zz[1] - zz[0].sin()) ** 2

@sc.function
def chain(z: Annotated[sc.VectorXd, N + 1], p: sc.Vector1d) -> Annotated[sc.DenseTensor, "cost"]:
    return sc.vmap(link, N)(sc.window(z, 0, 1), sc.broadcast(p)).ravel().sum()
```

The windows over `z` overlap:

```
z index     0     1     2     3     4
stage 0   [zz0   zz1]
stage 1         [zz0   zz1]
stage 2               [zz0   zz1]
stage 3                     [zz0   zz1]
```

Scaly splits the stages into groups whose windows do not overlap, here the
even stages and the odd stages, scatters each group into a vector the size of
`z`, and adds the groups. The outer function of `sc.gradient(chain, "cost",
"z")` shows this, with the stage adjoint function omitted:

```
  expr.func @chain_grad_cost_z(%z: tensor<5xfloat64 diff>, %p: tensor<1xfloat64 diff>) -> (%grad_cost_z: tensor<5xfloat64 diff>) {
    %0 = expr.const {lowering="auto", value=[0., 0., 0., 0., 0.]} : tensor<5xfloat64>
    %1 = expr.const {lowering="auto", value=[0, 1, 2, 3]} : tensor<4xint64>
    %2 = expr.input {lowering="auto", name="z"} : tensor<5xfloat64 diff>
    %3 = expr.input {lowering="auto", name="p"} : tensor<1xfloat64 diff>
    %4 = expr.const {lowering="auto", value=1.} : tensor<float64>
    %5 = expr.reshape(%4) {shape=[1]} : tensor<1xfloat64>
    %6 = expr.const {lowering="auto", value=[1., 1., 1., 1.]} : tensor<4xfloat64>
    %7 = expr.mul(%5, %6) : tensor<4xfloat64>
    %8 = expr.reshape(%7) {shape=[4]} : tensor<4xfloat64>
    %9 = expr.reshape(%8) {shape=[4]} : tensor<4xfloat64>
    %10 = expr.loop(%2, %3, %9) {callee="link_adj_8652465680", cond=None, index=False, length=4, n_carry=0, output=0, reverse=False, starts=[0, 0, 0], strides=[1, 0, 1]} : tensor<8xfloat64 diff>
    %11 = expr.const {lowering="auto", value=[0, 1, 4, 5]} : tensor<4xint64>
    %12 = expr.gather(%10, %11) {axis=None, fill_value=0.0, mode="promise_in_bounds"} : tensor<4xfloat64 diff>
    %13 = expr.scatter(%0, %1, %12) {axis=None, combine="add", mode="promise_in_bounds"} : tensor<5xfloat64 diff>
    %14 = expr.const {lowering="auto", value=[1, 2, 3, 4]} : tensor<4xint64>
    %15 = expr.const {lowering="auto", value=[2, 3, 6, 7]} : tensor<4xint64>
    %16 = expr.gather(%10, %15) {axis=None, fill_value=0.0, mode="promise_in_bounds"} : tensor<4xfloat64 diff>
    %17 = expr.scatter(%0, %14, %16) {axis=None, combine="add", mode="promise_in_bounds"} : tensor<5xfloat64 diff>
    %18 = expr.add(%13, %17) : tensor<5xfloat64 diff>
    expr.return %18
  }
```

`%12` holds the adjoints from stages 0 and 2, and `%16` those from stages 1 and 3.
For the shared weight, every stage reads the same slice, so the adjoint is the
sum over stages. The outer function of `sc.gradient(chain, "cost", "p")` writes
that sum as a product with a vector of ones:

```
  expr.func @chain_grad_cost_p(%z: tensor<5xfloat64 diff>, %p: tensor<1xfloat64 diff>) -> (%grad_cost_p: tensor<1xfloat64 diff>) {
    %0 = expr.const {lowering="auto", value=[1., 1., 1., 1.]} : tensor<4xfloat64>
    %1 = expr.input {lowering="auto", name="z"} : tensor<5xfloat64 diff>
    %2 = expr.const {lowering="auto", value=1.} : tensor<float64>
    %3 = expr.reshape(%2) {shape=[1]} : tensor<1xfloat64>
    %4 = expr.mul(%3, %0) : tensor<4xfloat64>
    %5 = expr.reshape(%4) {shape=[4]} : tensor<4xfloat64>
    %6 = expr.reshape(%5) {shape=[4]} : tensor<4xfloat64>
    %7 = expr.loop(%1, %6) {callee="link_adj_7027c40181", cond=None, index=False, length=4, n_carry=0, output=0, reverse=False, starts=[0, 0], strides=[1, 1]} : tensor<4xfloat64 diff>
    %8 = expr.const {lowering="auto", value=[0, 1, 2, 3]} : tensor<4xint64>
    %9 = expr.gather(%7, %8) {axis=None, fill_value=0.0, mode="promise_in_bounds"} : tensor<4xfloat64 diff>
    %10 = expr.reshape(%9) {shape=[4, 1]} : tensor<4x1xfloat64 diff>
    %11 = expr.matmul(%0, %10) : tensor<1xfloat64 diff>
    expr.return %11
  }
```

The three cases, for a slice of size \(n\) read with stride \(s\):

| Slices      | Stride            | Accumulation                                             |
| ----------- | ----------------- | -------------------------------------------------------- |
| Disjoint    | \(s \ge n\)       | One scatter                                              |
| Shared      | \(s = 0\)         | A sum over stages                                        |
| Overlapping | \(0 < s < n\)     | \(\lceil n/s\rceil\) groups of disjoint stages, added    |

An ordinary call is treated differently. Reverse mode differentiates the callee
and substitutes the result into the caller, so the adjoint of a call is inlined.
Only mapped calls get a separate stage adjoint function.

## Custom rules and their residuals

A function with [custom rules](../guide/derivatives.md#custom-derivative-rules) carries them in
place of its body's derivative. The `fwd` rule returns the outputs and the residuals, the values
a derivative rule needs from the primal computation, such as a factorization and the solution it
gave. Scaly makes the residuals extra results of the function, after its outputs. A call that
reads an output and a call that reads a residual, with the same arguments, are one invocation,
which computes both once. A program that reads no residual lowers the function with its outputs
only.

The reverse rule `bwd` and the forward rule `tangent` both read the residuals of that invocation.
For forward mode with several directions, Scaly builds one helper function per call. It takes the
residuals as arguments and maps the single-direction `tangent` rule over the directions, with the
residuals shared by every iteration. Here is the value and Jacobian of the cubic root from the
guide, whose residual is the solution, with the Newton steps and the rule omitted:

```python
@sc.function
def value_and_jacobian(p: sc.Vector3d) -> sc.Tup[
    Annotated[sc.Vector3d, "x"],
    Annotated[sc.Matrix33d, "dx"],
]:
    x = root(p)
    return sc.tup(x, sc.jacobian(x, p))

print(sc.render_expr_assembly(value_and_jacobian))
```

```
  expr.func @cubic_root_3_t772c30_fwd_ef49c06a3c(%res:res:0: tensor<3xfloat64 diff>) -> (%fwd:cubic_root:p: tensor<3x3xfloat64 diff>) {
    %0 = expr.input {lowering="auto", name="res:res:0"} : tensor<3xfloat64 diff>
    %1 = expr.const {lowering="auto", value=[1., 0., 0., ..., 0., 0., 1.]} : tensor<9xfloat64>
    %2 = expr.loop(%0, %1) {callee="cubic_root_tangent_3_3_t9e26d8", cond=None, index=False, length=3, n_carry=0, output=0, reverse=False, starts=[0, 0], strides=[0, 3]} : tensor<9xfloat64 diff>
    %3 = expr.reshape(%2) {shape=[3, 3]} : tensor<3x3xfloat64 diff>
    expr.return %3
  }
  expr.func @value_and_jacobian(%p: tensor<3xfloat64 diff>) -> (%x: tensor<3xfloat64 diff>, %dx: tensor<3x3xfloat64 diff>) {
    %0 = expr.input {lowering="auto", name="p"} : tensor<3xfloat64 diff>
    %1 = expr.call(%0) {callee="cubic_root_3_t772c30", output=0} : tensor<3xfloat64 diff>
    %2 = expr.call(%0) {callee="cubic_root_3_t772c30", output=1} : tensor<3xfloat64 diff>
    %3 = expr.call(%2) {callee="cubic_root_3_t772c30_fwd_ef49c06a3c", output=0} : tensor<3x3xfloat64 diff>
    %4 = expr.transpose(%3) {axes=[1, 0]} : tensor<3x3xfloat64 diff>
    expr.return %1, %4
  }
```

`%1` is the root and `%2` the residual of the same call, so the Newton steps run once. The helper
receives `%2` and maps the rule over the three directions in `%1` of the helper, reading the
residual with stride zero and each direction with stride three. A mapped call works the same way,
with the helper mapped over the stages and each stage reading its own residual.

The residuals are results of the function, so they keep their dependence on the inputs. A second
derivative differentiates the rule and the residuals it reads, through the body of `fwd`, as it
would differentiate any other result. Freezing them would give wrong Hessians.

## Non-smooth and unsupported derivatives

The guide records the [non-smooth conventions](../guide/derivatives.md#non-smooth-conventions),
including equal shares at extremum ties and zero slopes for rounding operations.
An active derivative through a solver call is refused, as described under
[current limitations](../guide/derivatives.md#current-limitations).

[^griewank]: Andreas Griewank and Andrea Walther, *Evaluating Derivatives:
    Principles and Techniques of Algorithmic Differentiation*, 2nd edition,
    SIAM, 2008. [doi:10.1137/1.9780898717761](https://doi.org/10.1137/1.9780898717761)

[^cpr]: A. R. Curtis, M. J. D. Powell and J. K. Reid, "On the estimation of
    sparse Jacobian matrices", *IMA Journal of Applied Mathematics* 13(1),
    117–119, 1974. [doi:10.1093/imamat/13.1.117](https://doi.org/10.1093/imamat/13.1.117)

[^color]: Assefaw Hadish Gebremedhin, Fredrik Manne and Alex Pothen, "What color
    is your Jacobian? Graph coloring for computing derivatives", *SIAM Review*
    47(4), 629–705, 2005.
    [doi:10.1137/S0036144504444711](https://doi.org/10.1137/S0036144504444711)

[^cm]: Thomas F. Coleman and Jorge J. Moré, "Estimation of sparse Hessian
    matrices and graph coloring problems", *Mathematical Programming* 28(3),
    243–270, 1984. [doi:10.1007/BF02612334](https://doi.org/10.1007/BF02612334)

[^casadi]: Joel A. E. Andersson, Joris Gillis, Greg Horn, James B. Rawlings and
    Moritz Diehl, "CasADi: a software framework for nonlinear optimization and
    optimal control", *Mathematical Programming Computation* 11(1), 1–36, 2019.
    [doi:10.1007/s12532-018-0139-4](https://doi.org/10.1007/s12532-018-0139-4)
