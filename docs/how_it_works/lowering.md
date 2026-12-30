# Lowering and optimization

Lowering turns a function's expressions into range stores and the stores into a
program, through the three dialects of the
[architecture overview](architecture.md#why-three-dialects). Most decisions are
taken on the range dialect, where a loop is still a value that can be moved,
merged or written out. This page follows functions through each step. Every
listing is real output. The listings trim the attributes of `prog.module` and
`prog.proc` lines, and trim more where they say so.

## The pipeline

`lower_function` in `src/scaly/passes/range/__init__.py` runs these steps on a
function and on the functions it calls:

| Step | What it does |
| --- | --- |
| Normalization | Simplifies the expressions and merges repeated ones |
| `rangeify` | Turns the expressions into range stores, and decides which values are stored and at which entries |
| `split_stores` | [Splits a store](#sums-of-scattered-pieces) where the rule that gives its entries changes |
| `inline_stores` | Puts a stored value back into its readers when recomputing it costs less than storing and reloading it |
| `stages` | [Lines up mapped loops](#loops-over-different-stages) that run over different stages of one horizon |
| `fuse` | [Moves work into the loop](#work-around-a-loop) whose stages it reads or feeds, then splits and inlines again |
| `scalarize` | Writes out small ranges and short fixed-length loops as scalar stores, and drops the stores of entries nobody reads |
| `schedule` | Chooses the ranges to vectorize and arranges the others for the C compiler |
| `run_when_needed` | Puts work that only some evaluations use [under a condition](#work-under-a-condition) |
| `bufferize` | Turns each store into a loop nest of the program dialect, and decides which values [share storage](#temporary-storage) |
| [C preparation](#c-preparation) | Program passes that pack temporaries and shape statements for C |

Lowering verifies the range graph between these steps, and the program before
and after C preparation. To watch a function go through the range passes, give
`lower_function` an `observe_range` callback, as the example of
[the range dialect](ir.md#the-range-dialect) does.

## From expressions to stores

`rangeify` walks back from the outputs. Each output asks for its expression at
one range per axis, and each operation asks its operands for the entries it
reads. A value that every reader asks for at the same place is computed inside
that reader, and nothing is stored for it. A transpose, a reshape, a slice or a
gather is never stored either. It only changes the place its reader asks the
source for. For this function

```python
from typing import Annotated

import scaly as sc

@sc.function
def f(x: Annotated[sc.VectorXd, 8], y: Annotated[sc.VectorXd, 8]) -> Annotated[sc.DenseTensor, "out"]:
    return (x.sin() + y) * y
```

the whole function is one store over one range:

```
range.func(%x: param<8xfloat64, input>, %y: param<8xfloat64, input>, %out: param<8xfloat64, output>) {
  %r0 = range.range dense<8> {axis=loop} : int64
  %0 = range.index %y[%r0] : float64
  %1 = range.store %out[%r0] = range.mul(range.add(range.sin(range.index %x[%r0]), %0), %0) over (%r0) : float64
}
```

None of the later range passes changes it, and `bufferize` turns it into one
loop:

```
prog.module {
  prog.proc @f(%x: memref<8xfloat64>, %y: memref<8xfloat64>, %out: memref<8xfloat64>) {
    prog.for %i = 0 to 8 step 1 {kind=global} {
      %v0 = prog.assign prog.load %y[%i] : float64 {declare=True}
      prog.store prog.mul(prog.add(prog.sin(prog.load %x[%i]), %v0), %v0), %out[%i] : float64
    }
  }
}
```

The last operation writes straight into the output buffer. The read of `y` is
used twice, so it has a name in both listings.

A value gets a buffer of its own in three cases. A call or a carried loop reads
it, since a procedure reads its arguments from memory. Two readers ask for
it at different places. Or a reader asks for it again and again under a range
its own place does not depend on. Storing it then trades memory traffic for
recomputation[^halide]. Broadcasting is the common case of the third. Here
three sines feed twelve products:

```python
@sc.function
def f(x: sc.Vector3d, y: Annotated[sc.MatrixXd, (4, 3)]) -> Annotated[sc.DenseTensor, "out"]:
    return x.sin() * y
```

```
prog.module {
  prog.proc @f(%x: memref<3xfloat64>, %y: memref<4x3xfloat64>, %out: memref<4x3xfloat64>) {
    %s0 = prog.buffer : memref<3xfloat64, private>
    prog.for %i = 0 to 3 step 1 {kind=global} {
      prog.store prog.sin(prog.load %x[%i]), %s0[%i] : float64
    }
    prog.for %i_2 = 0 to 4 step 1 {kind=global} {
      %v = prog.assign prog.mul(%i_2, 3) : int64 {declare=True}
      prog.for %i_3 = 0 to 3 step 1 {kind=global} {
        %v0 = prog.assign prog.add(%v, %i_3) : int64 {declare=True}
        prog.store prog.mul(prog.load %s0[%i_3], prog.load %y[%v0]), %out[%v0] : float64
      }
    }
  }
}
```

Evaluating the sine in the product's loops would call `sin` twelve times instead
of three, so it is stored. One cheap operation on inputs or constants, such as
an addition, is recomputed instead, because a load costs about as much.

`inline_stores` then looks at each stored value again with its readers known. A
value whose entries are each read once goes back into its reader and loses its
buffer. So does a value that is a few arithmetic operations, when computing it
again for every reader costs less than storing and loading it. A value that
holds a sum, a call, or a library function such as `sin`, `exp` or `pow` stays
stored when it is read more than once, so that work is never repeated.

A called function becomes its own procedure and a `prog.call`. `sc.vmap` becomes
a loop with the function's body inside it, and `sc.scan` a loop that carries
its state from one iteration to the next.
[Calls and loops after lowering](ir.md#calls-and-loops-after-lowering) shows a
call and a mapped loop.

A case that lowering does not support raises a `NotImplementedError`. A solver
call is not lowered at all. Its plugin renders the wrapper, and only the oracles
it calls go through this page's pipeline.

## Entries no reader uses

Because every value is asked for at the entries its readers use, the entries
nobody reads are never computed. A sparse derivative's recovery is the common
case, where a gather picks the nonzeros of a dense product and leaves the rest.
Here a gather keeps one column of a product:

```python
@sc.function
def column(
    a: Annotated[sc.MatrixXd, (4, 3)],
    b: Annotated[sc.MatrixXd, (3, 5)],
) -> Annotated[sc.DenseTensor, "out"]:
    return sc.gather(a @ b, [2, 7, 12, 17])
```

After `rangeify`:

```
range.func(%a: param<12xfloat64, input>, %b: param<15xfloat64, input>, %out: param<4xfloat64, output>) {
  %r0 = range.range dense<4> {axis=loop} : int64
  %r1 = range.range dense<3> {axis=reduce} : int64
  %0 = range.reduce add(0.0, range.mul(range.index %a[range.add(range.mul(%r0, 3), %r1)], range.index %b[range.add(range.mul(%r1, 5), 2)])) over (%r1) : float64
  %1 = range.store %out[%r0] = %0 over (%r0) : float64
}
```

The gather asks the product for four entries, and the product asks `a` for its
four rows and `b` for one column. No value of the product's shape exists. The
four dot products go straight into `out`, with 12 multiplications instead of
60. The same question runs back through transposes, slices, sums,
concatenations and scatters, so a gather at the end of a chain reaches back to
the values it needs.

The final program computes the four sums side by side:

```
prog.module {
  prog.proc @column(%a: memref<4x3xfloat64>, %b: memref<3x5xfloat64>, %out: memref<4xfloat64>) {
    %acc = prog.assign 0 : float64 {declare=True}
    %acc_2 = prog.assign 0 : float64 {declare=True}
    %acc_3 = prog.assign 0 : float64 {declare=True}
    %acc_4 = prog.assign 0 : float64 {declare=True}
    prog.for %r = 0 to 3 step 1 {kind=reduce} {
      %v = prog.assign prog.mul(%r, 5) : int64 {declare=True}
      %v_2 = prog.assign prog.add(%v, 2) : int64 {declare=True}
      %v_3 = prog.assign prog.load %b[%v_2] : float64 {declare=True}
      %acc = prog.assign prog.add(%acc, prog.mul(prog.load %a[%r], %v_3)) : float64 {ordered_reduction=True}
      %acc_2 = prog.assign prog.add(%acc_2, prog.mul(prog.load %a[prog.add(3, %r)], %v_3)) : float64 {ordered_reduction=True}
      %acc_3 = prog.assign prog.add(%acc_3, prog.mul(prog.load %a[prog.add(6, %r)], %v_3)) : float64 {ordered_reduction=True}
      %acc_4 = prog.assign prog.add(%acc_4, prog.mul(prog.load %a[prog.add(9, %r)], %v_3)) : float64 {ordered_reduction=True}
    }
    prog.store %acc, %out[0] : float64
    prog.store %acc_2, %out[1] : float64
    prog.store %acc_3, %out[2] : float64
    prog.store %acc_4, %out[3] : float64
  }
}
```

`schedule` groups the rows eight at a time, which lets the C compiler keep the
partial sums in vector registers. With more rows, a loop with a step of eight
would go around them. The body of a loop known to take a single step
is written without the loop, so the four rows here stand on their own. The four
sums read the same column of `b`, so each of its entries is loaded once for all
of them.

Outputs that lie next to each other run in vector lanes instead when each value
they read is either the same for all of them or moves to the next entry with the
output, as in a row of `a @ b`. With a single register, every addition would
wait for the one before it, so a group fills eight. With four lanes, that is
thirty-two columns of one row, eight columns of four rows, or four columns of
eight rows, and a 4x4 product is one loop over its terms.

In `a @ b.T` the columns of the result are not adjacent in `b`, so the lanes run
over the rows of the result and a group takes eight columns, with a register for
each. Such lanes read entries of `a` that are apart in memory. When at least 32
columns of the result use them, which is four groups, they are first copied next
to each other into a small array.

When a value read in part must still be stored, its buffer holds only what is
asked for. An elementwise value with several axes is stored over the smallest
box that holds the entries asked for, so its loops stay contiguous. Any other
value is stored at exactly those entries, through a constant index table when
arithmetic on the loop counter cannot reach them.

A gather that reads a sum of scatters into zeros, as a sparse Hessian's
assembly does, takes each scattered value straight from where it is computed.
No buffer of the sum's size is formed, and the values that land on no read
entry are not computed.

A known zero in a dense value is not skipped in a loop, so
`x * sc.const([1.0, 0.0])` still multiplies both entries when both are read.

## Loops or scalar code

A small stage function is usually faster as straight-line scalar code than as a
set of three-iteration loops. `scalarize` writes such a range out. It replaces
the store over the range by one store per entry, each with constant indices.
With the default `auto` policy, a small stage mapped over a horizon keeps the
horizon loop and loses its own:

```python
@sc.function
def stage(x: sc.Vector3d) -> Annotated[sc.DenseTensor, "y"]:
    return x.sin() * x

@sc.function
def horizon(xs: Annotated[sc.VectorXd, 15]) -> Annotated[sc.DenseTensor, "ys"]:
    return sc.vmap(stage, 5)(xs.reshape((5, 3))).ravel()
```

```
prog.module {
  prog.proc @horizon(%xs: memref<15xfloat64>, %ys: memref<15xfloat64>) {
    prog.for %it = 0 to 5 step 1 {kind=serial} {
      %v0 = prog.assign prog.mul(%it, 3) : int64 {declare=True}
      %v1 = prog.assign prog.load %xs[%v0] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v1), %v1), %ys[%v0] : float64
      %v2 = prog.assign prog.add(%v0, 1) : int64 {declare=True}
      %v3 = prog.assign prog.load %xs[%v2] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v3), %v3), %ys[%v2] : float64
      %v4 = prog.assign prog.add(%v0, 2) : int64 {declare=True}
      %v5 = prog.assign prog.load %xs[%v4] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v5), %v5), %ys[%v4] : float64
    }
  }
}
```

The horizon loop survives, and the stage body inside it is three scalar
stores. Ending the stage with `return (x.sin() * x).block()` keeps the
stage's own loop inside the horizon loop:

```
prog.module {
  prog.proc @horizon(%xs: memref<15xfloat64>, %ys: memref<15xfloat64>) {
    prog.for %it = 0 to 5 step 1 {kind=serial} {
      prog.for %i = 0 to 3 step 1 {kind=global} {
        %v0 = prog.assign prog.add(prog.mul(%it, 3), %i) : int64 {declare=True}
        %v1 = prog.assign prog.load %xs[%v0] : float64 {declare=True}
        prog.store prog.mul(prog.sin(%v1), %v1), %ys[%v0] : float64
      }
    }
  }
}
```

In both forms the stage reads `xs` and writes `ys` in place. A mapped function
is lowered inside its loop, so no call and no copy of its result stand between a
stage and the code around it.

Writing a range out runs it at compile time with symbolic values, folding
arithmetic as it goes, so a multiplication by a known zero disappears instead
of becoming a statement. This is partial evaluation[^pe] with every loop bound
known.

Scalarization also tracks entries known to be zero, including those with a
constant zero factor or a quotient whose numerator is zero. It writes zero to
those entries, including temporaries, without evaluating their arithmetic.
Under `.scalar()`, `sc.const([0, 1]) / sc.const([0, 0])` therefore gives
`[0, inf]`, while the loop form computes `0 / 0` and gives `[nan, inf]`. Under
`auto`, this behaviour depends on where the expression sits and whether its
function fits the size limits below.

The choice is driven by `Expr.lowering`, a field every expression node carries.
It is `"auto"` unless you set it with `.scalar()` or `.block()`, and it
propagates to the nodes built from the hinted one. The hints of a function's
nodes combine into the policy for that function:

| Hint | Effect on the function that holds it |
| --- | --- |
| none | `auto`: write out small ranges, except the entry point's own |
| `.scalar()` | Write out every range that can be, ignoring the size limits, including in the entry point |
| `.block()` | Keep loops and buffers |

A `block` hint anywhere in a function wins over `.scalar()`. Some work cannot
be written out even with the hint, such as a loop whose length is known only at
run time, or loops of more than 65,536 steps in one function. Scaly then keeps
the loop and
[warns](../guide/codegen.md#loops-or-scalar-code), naming the operation. When
Scaly writes out a scatter at run-time indices, it emits one write per update
in index order. Under `auto`, the size limits are fields of `ScheduleTarget` in
`passes/range/schedule.py`: 4096 scalar operations for the ranges one function
writes out, where a value that several entries share counts once, and 256 for a
fixed-length `sc.scan`, which is unrolled below that limit even in the entry
point. A scan that only accumulates sums, minima or maxima has the same limit
in called functions, but stays a loop in the entry point. When a caller writes
out a function that contains any other scan, that scan counts towards the 4096
operations of the caller instead. A solver call also keeps its caller in loop
form. A derivative built from a hinted function inherits the hint, so a scalar
stage model gets scalar derivative procedures too.

Calls follow the same policy. A small function that neither prints nor calls
external C is written out into its caller in place of the call, except in the
entry point, which keeps its calls.

A hint only chooses between loops and scalar code. Every other step still runs
on a `.block()` function.

A procedure reads each argument as adjacent elements in row-major order. A
contiguous slice or a reshape of a buffer already is that, so the call takes a
pointer into the caller's buffer and nothing is copied. A slice of `xs` that
starts at element 30 is passed as `xs + 30` in C. The caller still copies an
argument into a temporary before the call when it writes that buffer again
before the last call that reads the argument, or when the argument's elements
are not adjacent in that order, as in a strided or transposed slice or a sparse
value declared in another layout. A result that lands on such elements is
copied out the same way.

## Work shared across stages

A stage often reads a parameter that is the same at every stage, such as a
weight matrix. The stage function cannot know that, so on its own it would
recompute everything derived from the parameter at each stage:

```python
@sc.function
def stage(x: sc.Vector3d, weights: Annotated[sc.VectorXd, 9]) -> Annotated[sc.DenseTensor, "y"]:
    return (weights.reshape((3, 3)).exp() @ x).sin()

@sc.function
def horizon(
    xs: Annotated[sc.VectorXd, 15],
    weights: Annotated[sc.VectorXd, 9],
) -> Annotated[sc.DenseTensor, "ys"]:
    return sc.vmap(stage, 5)(xs.reshape((5, 3)), sc.broadcast(weights)).ravel()
```

`sc.broadcast(weights)` passes the same nine values to all five stages.
`rangeify` puts the part of the stage that reads only broadcast arguments in
front of the loop, where it runs once:

```
prog.module {
  prog.proc @horizon(%xs: memref<15xfloat64>, %weights: memref<9xfloat64>, %ys: memref<15xfloat64>) {
    %s0 = prog.buffer : memref<9xfloat64, private>
    prog.store prog.exp(prog.load %weights[0]), %s0[0] : float64
    prog.store prog.exp(prog.load %weights[1]), %s0[1] : float64
    prog.store prog.exp(prog.load %weights[2]), %s0[2] : float64
    prog.store prog.exp(prog.load %weights[3]), %s0[3] : float64
    prog.store prog.exp(prog.load %weights[4]), %s0[4] : float64
    prog.store prog.exp(prog.load %weights[5]), %s0[5] : float64
    prog.store prog.exp(prog.load %weights[6]), %s0[6] : float64
    prog.store prog.exp(prog.load %weights[7]), %s0[7] : float64
    prog.store prog.exp(prog.load %weights[8]), %s0[8] : float64
    prog.for %it = 0 to 5 step 1 {kind=serial} {
      %v0 = prog.assign prog.mul(%it, 3) : int64 {declare=True}
      %v1 = prog.assign prog.load %xs[%v0] : float64 {declare=True}
      %v2 = prog.assign prog.add(%v0, 1) : int64 {declare=True}
      %v3 = prog.assign prog.load %xs[%v2] : float64 {declare=True}
      %v4 = prog.assign prog.add(%v0, 2) : int64 {declare=True}
      %v5 = prog.assign prog.load %xs[%v4] : float64 {declare=True}
      prog.store prog.sin(prog.add(prog.add(prog.mul(prog.load %s0[0], %v1), prog.mul(prog.load %s0[1], %v3)), prog.mul(prog.load %s0[2], %v5))), %ys[%v0] : float64
      prog.store prog.sin(prog.add(prog.add(prog.mul(prog.load %s0[3], %v1), prog.mul(prog.load %s0[4], %v3)), prog.mul(prog.load %s0[5], %v5))), %ys[%v2] : float64
      prog.store prog.sin(prog.add(prog.add(prog.mul(prog.load %s0[6], %v1), prog.mul(prog.load %s0[7], %v3)), prog.mul(prog.load %s0[8], %v5))), %ys[%v4] : float64
    }
  }
}
```

The nine exponentials run once, into `%s0`, and each iteration does only the
matrix-vector product and the sine. Loop-invariant code motion is a standard
compiler optimization[^dragon]. What is particular here is where the invariance
comes from. The mapped call says which arguments are broadcast, so nothing has
to be proved about the loop.

## Mapped stages and their consumers

When the caller uses only part of a mapped result, only that part is asked of
the stage. Taking the first element of each stage output:

```python
@sc.function
def stage(x: sc.Vector3d) -> Annotated[sc.DenseTensor, "y"]:
    return x.sin() * x

@sc.function
def firsts(xs: Annotated[sc.VectorXd, 15]) -> Annotated[sc.DenseTensor, "first"]:
    return sc.vmap(stage, 5)(xs.reshape((5, 3))).ravel()[::3]
```

```
prog.module {
  prog.proc @firsts(%xs: memref<15xfloat64>, %first: memref<5xfloat64>) {
    prog.for %it = 0 to 5 step 1 {kind=serial} {
      %v0 = prog.assign prog.load %xs[prog.mul(%it, 3)] : float64 {declare=True}
      prog.store prog.mul(prog.sin(%v0), %v0), %first[%it] : float64
    }
  }
}
```

The 15-element intermediate result is gone, and so is the work for the two
outputs per stage that nothing reads. The loop writes straight into `first`,
and the procedure declares no buffer of its own.

## Work around a loop

A loop is rarely alone. Something prepares its inputs, and something uses its
results. Here the caller scales the stages before the loop, and adds the scaled
values to the results after it:

```python
@sc.function
def stage(x: sc.Vector3d) -> Annotated[sc.DenseTensor, "y"]:
    return x.sin().block()

@sc.function
def damped(xs: Annotated[sc.MatrixXd, (50, 3)]) -> Annotated[sc.DenseTensor, "ys"]:
    scaled = xs * 0.5
    return sc.vmap(stage, 50)(scaled) + scaled
```

As written, this takes three passes over the 150 values, with a buffer of 150
elements between each pass and the next. `fuse` moves both computations into
the body of the loop, because each stage uses three entries of `scaled` and the
sum uses three entries of each stage:

```
prog.module {
  prog.proc @damped(%xs: memref<50x3xfloat64>, %ys: memref<50x3xfloat64>) {
    %s0 = prog.buffer : memref<3xfloat64, private>
    prog.for %it = 0 to 50 step 1 {kind=serial} {
      prog.for %i = 0 to 3 step 1 {kind=global} {
        prog.store prog.sin(prog.mul(prog.load %xs[prog.add(prog.mul(%it, 3), %i)], 0.5)), %s0[%i] : float64
      }
      prog.for %i_2 = 0 to 3 step 1 {kind=global} {
        %v0 = prog.assign prog.add(prog.mul(%it, 3), %i_2) : int64 {declare=True}
        prog.store prog.add(prog.load %s0[%i_2], prog.mul(prog.load %xs[%v0], 0.5)), %ys[%v0] : float64
      }
    }
  }
}
```

One temporary of three elements is left. The values of a stage are used while
they are still in the processor's cache, which matters most on a long horizon.
The same happens around an `sc.scan`. A computation that reads the stages in
another order, such as a reversal of the horizon, stays outside the loop.

## Loops over different stages

The mapped functions of an optimal control problem rarely cover the same
stages. With a horizon of N steps, the cost may run over stages 0 to N, the
dynamics over 0 to N - 1 and the bounds over 1 to N, while their second
derivatives add up in the same entries of one Hessian.

The `stages` step cuts such loops where another one starts or ends, and joins
those that cover the same stages and fill the same entries, or read the same
parts of their inputs at each stage. The stages that all of them share become one loop, which computes every
term of a stage, adds them and writes the sum into the packed Hessian. The first
and the last stage are written beside it. These stages then need no temporary array that grows with the
horizon.

Scaly keeps a loop whole, with an array for all of its stages, when the stages
are read out of order. It also does so when a second mapped function reads the
results after they were scaled differently at different stages. This can happen
when the first stage has weights of its own in the cost.

## Work under a condition

`sc.where` with one condition for the whole array leaves a choice that is made
once. Everything that only one side uses can then be skipped:

```python
@sc.function
def select(x: Annotated[sc.VectorXd, 20], on: sc.Scalar64) -> Annotated[sc.DenseTensor, "y"]:
    weights = x.exp()
    return sc.where(on > 0, weights / weights.sum(), x)
```

```
prog.module {
  prog.proc @select(%x: memref<20xfloat64>, %on: memref<1xfloat64>, %y: memref<20xfloat64>) {
    %s0 = prog.buffer : memref<20xfloat64, private>
    prog.if prog.lt(0, prog.load %on[0]) {
      prog.for %i = 0 to 20 step 1 {kind=global} {
        prog.store prog.exp(prog.load %x[%i]), %s0[%i] : float64
      }
    } else {
    }
    %s1 = prog.buffer : memref<1xfloat64, private>
    prog.if prog.lt(0, prog.load %on[0]) {
      %acc = prog.assign 0 : float64 {declare=True}
      prog.for %r = 0 to 20 step 1 {kind=reduce} {
        %acc = prog.assign prog.add(%acc, prog.load %s0[%r]) : float64 {ordered_reduction=True}
      }
      prog.store %acc, %s1[0] : float64
    } else {
    }
    prog.if prog.lt(0, prog.load %on[0]) {
      %v = prog.assign prog.load %s1[0] : float64 {declare=True}
      prog.for %i_2 = 0 to 20 step 1 {kind=global} {
        prog.store prog.div(prog.load %s0[%i_2], %v), %y[%i_2] : float64
      }
    } else {
      prog.for %i_3 = 0 to 20 step 1 {kind=global} {
        prog.store prog.load %x[%i_3], %y[%i_3] : float64
      }
    }
  }
}
```

`run_when_needed` walks back from the results. The division reads the weights
and their sum only when `on` is positive, so both are computed under the same
test. The other case copies `x` and evaluates no exponential. A condition that
differs from entry to entry stays inside the loop as a choice between two
values, and both may then be computed. So does a condition inside a mapped
step that runs in vector lanes.

## Sums of scattered pieces

The gradient of a function of overlapping slices adds one zero-padded
contribution per slice. Each contribution alone would be a full-size temporary
filled with zeros, and then the temporaries would be summed:

```python
@sc.function
def cost(x: Annotated[sc.VectorXd, 24]) -> Annotated[sc.DenseTensor, "c"]:
    return (x[0:16].sin()).sum() + (x[8:24].cos()).sum()
```

`rangeify` instead asks each contribution only for the entries where it lands,
and `split_stores` splits the output's store where the set of contributions
changes. `sc.gradient(cost)` lowers to:

```
prog.module {
  prog.proc @cost_grad_c_x(%x: memref<24xfloat64>, %grad_c_x: memref<24xfloat64>) {
    %s0 = prog.buffer : memref<16xfloat64, private>
    prog.for %i = 0 to 16 step 1 {kind=global} {
      prog.store prog.neg(prog.sin(prog.load %x[prog.add(%i, 8)])), %s0[%i] : float64
    }
    %s1 = prog.buffer : memref<16xfloat64, private>
    prog.for %i_2 = 0 to 16 step 1 {kind=global} {
      prog.store prog.cos(prog.load %x[%i_2]), %s1[%i_2] : float64
    }
    prog.for %i_3 = 0 to 8 step 1 {kind=global} {
      prog.store prog.load %s1[%i_3], %grad_c_x[%i_3] : float64
    }
    prog.for %i_4 = 0 to 8 step 1 {kind=global} {
      prog.store prog.load %s0[prog.add(%i_4, 8)], %grad_c_x[prog.add(%i_4, 16)] : float64
    }
    prog.for %i_5 = 0 to 8 step 1 {kind=global} {
      %v0 = prog.assign prog.add(%i_5, 8) : int64 {declare=True}
      prog.store prog.add(prog.load %s0[%i_5], prog.load %s1[%v0]), %grad_c_x[%v0] : float64
    }
  }
}
```

The slices of `x` are read in place. Each derivative is stored once, in `%s0`
and `%s1`, because two pieces of the output read it. The first eight elements of
the gradient take the cosine alone, the last eight the negated sine alone, and
the eight between them their sum. The output is never zeroed, and the two
24-element temporaries never exist. A split has to pay for the loops it adds.
Pieces of only two or three elements stay in one loop, which picks their
entries through small constant tables.

## Repeated constant tables

A constant array that repeats one tile is stored as that tile and read modulo
its length:

```python
import numpy as np

@sc.function
def scaled(x: Annotated[sc.VectorXd, 12]) -> Annotated[sc.DenseTensor, "y"]:
    return x * sc.const(np.tile([1.0, 2.0, 3.0], 4))
```

After `rangeify`:

```
range.func(%x: param<12xfloat64, input>, %y: param<12xfloat64, output>) {
  %r0 = range.range dense<12> {axis=loop} : int64
  %k0 = range.const dense<[1., 2., 3.]> : float64
  %0 = range.store %y[%r0] = range.mul(range.index %x[%r0], range.index %k0[range.mod(%r0, 3)]) over (%r0) : float64
}
```

A remainder at every iteration is slow and stops the C compiler from
vectorizing the loop. `schedule` therefore splits the range in two, one over
the repeats and one over the tile, and the remainder disappears:

```
prog.module {
  prog.proc @scaled(%x: memref<12xfloat64>, %y: memref<12xfloat64>) {
    %k = prog.buffer : memref<3xfloat64, constant> = dense<[1.0, 2.0, 3.0]>
    prog.for %i = 0 to 4 step 1 {kind=global} {
      %v = prog.assign prog.mul(%i, 3) : int64 {declare=True}
      prog.for %i_2 = 0 to 3 step 1 {kind=global} {
        %v0 = prog.assign prog.add(%v, %i_2) : int64 {declare=True}
        prog.store prog.mul(prog.load %x[%v0], prog.load %k[%i_2]), %y[%v0] : float64
      }
    }
  }
}
```

Values are compared bit for bit, so `-0.0` and `0.0` are different values and a
table that mixes them in one position of the tile is not a repeat.

## Vectorization

With `vector_width` set to 2, 4, 8 or `"auto"`, `schedule` marks one range of
each store that qualifies as a `vector` range, and `bufferize` gives it a loop
that takes a group of iterations at a time. The C compiler maps a group onto
vector instructions. The
[code generation guide](../guide/codegen.md#cpu-targets-vector-width-and-math-libraries)
covers the options. For the fused function of the first section with ten
elements and `vector_width=4`, the range after `schedule` reads

```
%r0 = range.range dense<10> {axis=vector, vector_width=4} : int64
```

and `render_c_source(f, vector_width=4, dialect="c")` gives, trimmed to the
group helper and its caller:

```c
static inline void lanes_1(long long i, long long n, double* out, const double* x, const double* y) {
  for (long long k = 0; k < n; ++k) {
    double v0 = y[((i + k) < 9 ? (i + k) : 9)];
    out[((i + k) < 9 ? (i + k) : 9)] = ((sin(x[((i + k) < 9 ? (i + k) : 9)]) + v0) * v0);
  }
}
static inline void SCALY_KERNEL_f(const double* __restrict x, const double* __restrict y, double* __restrict out) {
  for (long long i_start = 0; i_start <= 10 - SCALY_WIDTH_4; i_start += SCALY_WIDTH_4) {
    lanes_1(i_start, SCALY_WIDTH_4, out, x, y);
  }
#if (10 % SCALY_WIDTH_4) != 0
  lanes_1(10 - 10 % SCALY_WIDTH_4, 10 % SCALY_WIDTH_4, out, x, y);
#endif
}
```

A lane is one position within a group. The full groups and the final partial
group call the same helper with the index of the group's first element and the
number of valid lanes. Every lane's index is clamped to the last element, 9, so
no lane reads past the end of an input. Only valid lanes are stored. The arrays
therefore need no padding, and their layout does not depend on the width.

`SCALY_WIDTH_4` is a preprocessor macro, so the width is fixed when the C is
compiled. It is the smaller of the module's vector width and a limit for this
loop, the smallest power of two not below its iteration count. In the default
`gnu` dialect the helper uses a vector type. It loads and stores whole groups
from the first element when all lanes are valid, and falls back to a per-lane
loop with the clamped indices for the partial group.

A range qualifies when it has at least as many iterations as the width, or at
least four for a row of sums computed together, when each iteration writes an
element no other iteration touches, and when the store's values all have one
floating-point type. A mapped loop is vectorized as a whole, with its stage
inside. A store stays scalar if it converts between floating-point types, takes
a maximum or a minimum over a range for each of its entries, or still holds a
call.

A long sum is vectorized too. It keeps one partial sum per lane and adds the
partial sums at the end, so it adds its terms in another order than the
`vector_width=1` loop does. When four such sums run side by side, as the
rows of a Cholesky factorization do, each one keeps its partial sums in
registers of its own.

## C preparation

`bufferize` leaves a complete program. The passes that follow do not change
what it computes. They run in the order of `PASS_PIPELINE` in
`src/scaly/passes/program/__init__.py`:

| Pass | What it does |
| --- | --- |
| `prune_procedures` | Removes procedures that nothing calls any more |
| `merge_procedures` | Keeps one definition of procedures that are equal up to their local names, such as the procedures of two argument supports or two copies of one branch, and sends every call to it |
| `hoist_reciprocals` | With `reciprocal=True`, turns a division by a value that a loop does not change into a multiplication |
| `mark_disjoint` | Records which pointers of a procedure can never overlap, which the C states with `restrict` |
| `pack_workspace` | Shares storage between temporaries whose lifetimes do not overlap |
| `prepare_scalar` | Bounds scalar expression depth in statements that still need scalar scheduling |
| `narrow_tables` | Stores each constant index table as `uint8_t` or `int32_t` when its entries fit, and converts every entry it reads back to `int64_t` |

Each pass returns a new program, and lowering verifies the result before
rendering C.

## Temporary storage

Two decisions keep temporaries few. `bufferize` first asks whether two values
can live in the same buffer, and `pack_workspace` then lets different buffers
share memory when their lifetimes do not overlap.

The first decision removes copies. A scan replaces its state at every step, and
the new state can be written over the old one if no later read of the step still
needs an old entry:

```python
@sc.function
def step(x: Annotated[sc.VectorXd, 20], u: Annotated[sc.VectorXd, 20]) -> Annotated[sc.DenseTensor, "xn"]:
    return (x + 0.1 * (u - x.sin())).block()

@sc.function
def rollout(x0: Annotated[sc.VectorXd, 20], us: Annotated[sc.MatrixXd, (50, 20)]) -> Annotated[sc.DenseTensor, "x"]:
    x, _ = sc.scan(step, x0, (us,), length=50)
    return x
```

```
prog.module {
  prog.proc @rollout(%x0: memref<20xfloat64>, %us: memref<50x20xfloat64>, %x: memref<20xfloat64>) {
    prog.for %i = 0 to 20 step 1 {kind=serial} {
      prog.store prog.load %x0[%i], %x[%i] : float64
    }
    prog.for %i_loop = 0 to 50 step 1 {kind=serial, carried} {
      prog.for %i_2 = 0 to 20 step 1 {kind=global} {
        %v0 = prog.assign prog.load %x[%i_2] : float64 {declare=True}
        prog.store prog.add(%v0, prog.mul(0.1, prog.sub(prog.load %us[prog.add(prog.mul(%i_loop, 20), %i_2)], prog.sin(%v0)))), %x[%i_2] : float64
      }
    }
  }
}
```

The old state, the new state and the output are one buffer. Each entry of the
new state reads only the same entry of the old one, which is still there when
it is needed. A step that computed `A @ x` instead would read every old entry
for each new one. The state would then alternate between the two halves of a
buffer twice its size, which still avoids a copy at every step. `bufferize`
compares the entries each statement reads and writes, in the order they run,
and keeps two values in one buffer only when no read can see the wrong one.

The second decision concerns values that stay apart. In this function each of
`P` and `Q` is read at two places by its own sum, so both are stored, and `P` is
dead before `Q` is computed:

```python
@sc.function
def f(A: Annotated[sc.MatrixXd, (40, 40)], B: Annotated[sc.MatrixXd, (40, 40)]) -> sc.Tup[
    Annotated[sc.DenseTensor, "p"],
    Annotated[sc.DenseTensor, "q"],
]:
    P = (A * B).tanh()
    Q = (A + B).tanh()
    return sc.tup((P * P.T).sum(), (Q * Q.T).sum())
```

| Temporary | Elements | Holds | Live from | Until | Slot |
| --- | --- | --- | --- | --- | --- |
| `t` | 1600 | `P` | first loop | first sum | `s0` |
| `t_2` | 1600 | `Q` | third loop | second sum | `s0` |

The two share slot `s0`. The pass walks the temporaries in the order they are
first written and gives each the first free slot of the same data type, a
greedy interval assignment like linear-scan register allocation[^linscan].

With the default frame budget, the slot stays a local array. With
`frame_budget=8192`, it moves to the caller's workspace. Each dtype has its own
array, and every spilled slot starts at a multiple of 64 bytes within that
array. For this example the header declares:

```c
typedef struct {
  SCALY_ALIGNAS(64) double f64[1600];
} f_workspace_t;
#define f_WORKSPACE_BYTES 12800
#define f_FRAME_BYTES 4096
```

The shared slot needs space for 1,600 doubles. With it in the workspace, the
frame estimate is the fixed allowance for scalar spills alone. For each dtype,
a procedure adds its own spills to the largest requirement among its callees.
Calls reuse the part of each array after the caller's own spills. See
[Working memory](../guide/codegen.md#working-memory) for sizing and allocation.

## Arithmetic semantics

Scaly simplifies expressions as algebra over real numbers, not as IEEE 754
floating-point arithmetic[^goldberg]. The two disagree at invalid and
exceptional inputs:

```python
import numpy as np

@sc.function
def f(x: sc.Vector4d) -> Annotated[sc.DenseTensor, "y"]:
    return 0 / x + x / x

print(f(np.array([0.0, np.nan, np.inf, 2.0])))  # [1. 1. 1. 1.]
```

| `x` | `0.0` | `nan` | `inf` | `2.0` |
| --- | --- | --- | --- | --- |
| NumPy, `0 / x + x / x` | `nan` | `nan` | `nan` | `1.0` |
| Scaly | `1.0` | `1.0` | `1.0` | `1.0` |

`0 / x` became zero and `x / x` became one before any C existed. In general,
simplification can change how NaN and infinity propagate, the sign of zero,
overflow, underflow and intermediate rounding. Do not use an invalid operation
in a model to detect invalid input.

The same holds for constants. The identities apply to a constant operand like
any other, and they can apply before the constants are evaluated. So
`sc.const(np.inf) * 0` becomes `0`, because `x * 0 = 0` applies first, and it
never reaches the NaN that IEEE 754 gives. This is intended: simplification
treats every operand as a real number. To put a NaN in a model, write
`sc.const(np.nan)`, which is kept as is.

The scalar, loop and vectorized forms of the same function are not promised to
give bit-identical results. Their expression trees differ, and the C compiler
rounds each one its own way. A [vectorized sum](#vectorization) also adds its
terms in another order. A maximum or minimum is split the same way, which
changes only which of two equal zeros, `0.0` or `-0.0`, it returns. The forms can differ at
invalid operations too, because
[scalarization skips known-zero entries](#loops-or-scalar-code). Neither the
JIT nor the recipe for exported code enables `-ffast-math`. Both pass
`-fno-math-errno`, and the lowering hints do not change these flags.

The sign of a zero result is not specified either. The sum of `[-0.0, -0.0]` is
`-0.0` under `.scalar()`, which adds the terms without the zero a sum starts
from, and `0.0` under `.block()` and in NumPy. Scaly does not spend an addition
in every scalar sum to make them agree.

`reciprocal=True` allows one further change. A division `x / y` whose divisor
does not change inside a loop becomes a multiplication by `1 / y` computed
before the loop. A division that the first step may skip, after the condition of
a `while_loop` or inside a branch, stays a division. For `x / s`, with `x` of four elements and `s` a scalar input,
the `reciprocal=True` render option gives, trimmed to the procedure body:

```
%v = prog.assign prog.load %s[0] : float64 {declare=True}
%inv = prog.assign prog.div(1, %v) : float64 {declare=True}
prog.for %i = 0 to 4 step 1 {kind=global} {
  prog.store prog.mul(prog.load %x[%i], %inv), %y[%i] : float64
}
```

This changes rounding and can overflow where the division does not:
`1e-310 / 1e-310` is `1.0`, but `1 / 1e-310` is already `inf`. Vector math
libraries can also round differently from scalar math calls. Neither option
enables any other fast-math behaviour.

[^pe]: Neil D. Jones, Carsten K. Gomard and Peter Sestoft, *Partial Evaluation
    and Automatic Program Generation*, Prentice Hall, 1993.
    [Online edition](https://raspi.itu.dk/people/sestoft/pebook/).
[^dragon]: Alfred V. Aho, Monica S. Lam, Ravi Sethi and Jeffrey D. Ullman,
    *Compilers: Principles, Techniques, and Tools*, 2nd edition,
    Addison-Wesley, 2006, chapter 9.
[^halide]: Jonathan Ragan-Kelley et al., "Halide: a language and compiler for
    optimizing parallelism, locality, and recomputation in image processing
    pipelines", PLDI 2013.
    [doi:10.1145/2491956.2462176](https://doi.org/10.1145/2491956.2462176).
[^linscan]: Massimiliano Poletto and Vivek Sarkar, "Linear scan register
    allocation", ACM Transactions on Programming Languages and Systems 21(5),
    1999. [doi:10.1145/330249.330250](https://doi.org/10.1145/330249.330250).
[^goldberg]: David Goldberg, "What every computer scientist should know about
    floating-point arithmetic", ACM Computing Surveys 23(1), 1991.
    [doi:10.1145/103162.103163](https://doi.org/10.1145/103162.103163).
