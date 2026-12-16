> Planned work, not a frozen record. One `#` section per refactoring; add new ones alongside
> rather than editing settled ones, and remove a section once it has landed.

# Open problems

These remaining limitations have follow-up issues in GitHub. The first two are now
designed in [the core compiler roadmap](core_compiler_roadmap.md#signatures-and-templates) ([#8],
[#13] and [#58]) and stay here as the record of why. Automatic differentiation is abbreviated AD
below.

## Zero-input `Function`s, and the flat call seam that survives because of them

Found while landing the typed call surface, by trying to ban zero-input `Function`s and watching
the suite break. Two independent producers, both legitimate:

- **Differentiation.** `_call_jvp_function`, `_call_jvp_many_function` and
  `_call_jvp_many_const_function` in `ad/calls.py` each keep only the callee inputs the
  derivative actually depends on. A constant derivative depends on none, so the synthesized callee
  has no inputs at all — `duplicate_fw_second_x`, `scale_add_fw_y_x`,
  `bicycle_stage_interstage_fw_eq_znext` among others.
- **Solvers.** The oracle and bounds functions of any problem declared without parameters:
  `standalone_qp_oracle`, `settings_qp_bounds`.

Both lower to real C procedures taking no arguments, so neither is a mistake to delete.

`fn()` evaluates numerically. Use `fn.symbolic_call()` for a symbolic call with no inputs.
The compiler could inline constant derivatives to eliminate some no-argument calls, but this
would change generated C. Parameterless solver oracles still need zero-input signatures.

## Call signatures through transforms

`vmap` preserves both declarations and adds a leading axis to each tensor at runtime.
Derivative wrappers use `Dual` for the symbolic and numerical argument types.
Forward and adjoint calls append a seed. Lagrangian Hessians append multipliers
with the structure of the original result.

The expression-level `jvp`, `jvp_many` and `vjp` still take flat expressions.
Preserving nested arguments and results for those operations is tracked in [#58].

Check runtime structure in `tests/function/test_signature.py` and static calls in
`tests/typing/`. Run `ty check --error-on-warning` so an unused suppression fails the check.

[#8]: https://github.com/PREDICT-EPFL/scaly/issues/8
[#13]: https://github.com/PREDICT-EPFL/scaly/issues/13
[#58]: https://github.com/PREDICT-EPFL/scaly/issues/58
