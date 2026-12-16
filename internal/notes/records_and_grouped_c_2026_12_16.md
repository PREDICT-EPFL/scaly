# Records in Python and grouped arguments in C

Design experiment, 2026-12-16. Treat the two interfaces independently. A Python
tuple already carries the order, nesting and tensor declarations needed to group
buffers in C. Python records add named access, constructors and nominal type checks.

## Grouped C entry

For the grouped part of [#534](https://github.com/PREDICT-EPFL/scaly/issues/534),
offer a header-only wrapper on request. Keep the existing flat entry and pointer-array
entry. A group owns one member of the existing buffer type per leaf. The wrapper
passes the addresses of those members to the flat entry, preserving their individual
types and alignment.

The sparse PIQP example in `examples/piqp_scaly/build.py` already declares the input
state and three outputs (status, solution and statistics). I compiled a C11 wrapper
for the test problem from `tests/integration/test_piqp_sparse.py` with seed 42.
It took five pointers including workspace. The flat entry took 58. Both produced
identical bytes for all 38 output buffers, including the 27 statistics.

Give the exporter explicit group boundaries and names. Inside a named group,
strip its prefix from the leaf names and use the header's identifier allocator.
Keep unrelated underscores intact. Collapse anonymous subgroups within that group.
`_nest` in the example splits long lists in eights for typing, and those
splits should not become fields. Preserve explicitly named nested groups.
A tuple alias alone does not supply this information. The annotation reader
expands aliases, and names on individual leaves must be unique on each side of
the function. Reusing a named tuple for two inputs needs a prefix per occurrence.

The experiment used the current void typed entry. It did not implement a status
return, optional arguments, cross-function reuse of struct types or production
name allocation. The optional update semantics in the same issue are independent.

## Same-file Python records

The following spelling worked in an isolated copy with ty 1.0.0 and 1.4.0.

```python
import scaly as sc
import scaly.fields as f

class State(sc.Struct):
    position: f.Vector3d
    velocity: f.Vector3d

@sc.function
def advance(s: sc.Sym[State], dt: sc.Scalar64) -> sc.Sym[State]:
    return State(s.position + dt * s.velocity, s.velocity)
```

The aliases in `scaly.fields` are descriptors only for the checker. At runtime
they resolve to the existing tensor declarations. This keeps descriptor methods
off `Expr`. Putting them on `Expr` also widens unrelated dataclass constructors
and causes false assignment errors for attributes such as `Expr | None`.

The checker reads `Numeric[R]` as the intersection of R with a marker and
`Sym[R]` as the intersection of R with its complement. Both the constructor
and function projections use these disjoint types. A bare R includes both,
so reading its fields safely gives a union. Use the explicit symbolic form
when passing a record through another symbolic function. A numerical helper
takes `sc.Numeric[State]`. Field types follow the enclosing mode through nesting.

Probes covered constructors, keyword arguments, composition, nested fields, tuple
returns, maps and derivatives. Removing the expected-error suppressions produced
diagnostics on all 22 marked lines, including both orders of mixed calls.
The runtime demo checked composition, a mapped call and a Jacobian.

Remaining limits include ty-specific intersection and negation, fixed dense
fields, and methods that need a mode on self. Exact-class tests can narrow a
marked value to Never. A final class has no numerical intersection. Replacing
one field via `dataclasses.replace` can bypass the constructor's mode check.
Keep the same-file approach experimental until these limits are acceptable.
