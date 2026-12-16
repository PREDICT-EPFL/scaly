# How far can we take generated function types?

Design study, 2026-12-13. The [previous experiment](compiling_function_types_2026_12_13.md)
showed how to derive two call signatures from one Python definition. This one asks
where that translation belongs and what would break if we relied on it. No migration
is proposed yet.

**Generate a view of each definition where it lives. Reserve public stubs for packages.**
The most important case is a local function inside an ordinary Python file. I would
first try to make that file work in an editor and a clean command-line check with
the same transformation. The price is real. Authors who want the compact syntax
need Scaly-aware tooling. Users of a built package should need only a Python checker.

## The authoring experience

Here is the interesting part of the hanging-chain model, slightly shortened. The names
are provisional. The scratch version imports a separate adapter.

```python
def chain_model(no_masses: int = 6) -> sc.Function:
  nx, nu = sizes(no_masses)

  @sc.function(name=f"paper_chain_M{no_masses}", output="xdot")
  def model(x: sc.Tensor[nx], u: sc.Tensor[nu]) -> sc.Expr:
    ...

  return model
```

The parameters supply the default external names. The optional names keep the
existing exported symbol and output name. The return leaves storage open. A
declared dense return would require a dense result at trace time. The dimensions
are ordinary expressions in the enclosing scope. The checker can check their
types without knowing the mass count.

For checking, replace the decorator in place with an application of one fixed
helper and check the body with symbolic parameters. A simplified version follows.

```python
class Fn[S, N, O, R]:
  def __call__[*Ts](
    self: Fn[tuple[*Ts], N, O, R], body: Callable[[*Ts], O], /
  ) -> sc.Function[tuple[*Ts], N, O, R]: ...

@Fn[tuple[sc.Expr, sc.Expr], tuple[np.ndarray, np.ndarray], sc.Expr, NumericalArray]()
def model(x: sc.Expr, u: sc.Expr) -> sc.Expr:
  ...
```

The actual chain probe passes the dimensions and names to a typed helper constructor
so they still get checked. Everything after the definition sees the existing
four-parameter `Function`. No project-wide list of overloads is required. The
helper is for checking only. Python still executes the authored source.

**The factory is a second boundary.** With the original broad `-> sc.Function`,
both ty versions accepted a one-argument call and a mixed call to the returned
model. Giving the factory its precise result in the generated view caught both.
Try this only for a single unambiguous returned binding, with a documented opt-in
or inference rule. Preserve explicit precise annotations. Multiple return paths,
wrappers and arbitrary factories need ordinary Python typing or an explicit type.
Do not infer a precise result from the last statement alone.

## Evidence and limits

- A syntax survey found 24 of 43 decorated functions or problems in examples and
  31 of 42 in benchmarks nested inside functions. All 85 have parameter and result
  annotations, including broad ones. There are 36 computed names, 15 declarations
  involving indirect specifications, and 8 other uses of the constructors in examples.
  Across tests only 528 of 1,586 decorated definitions have all annotations. This
  counts syntax and known import spellings. It does not resolve Python bindings.
- Replayed `tests/typing/test_arity.py` and `test_sparse.py` with 34 function and
  two problem decorators translated and every assertion and call site intact.
  ty 1.0.0 and 1.4.0 passed 217 type assertions and all expected errors targeting
  Python 3.12 and 3.14. With the ignores stripped both diagnosed exactly the 72
  marked lines at the default 3.12 target. This exercises the real call types,
  derivatives and seeds, concrete instances, sparse results, maps, control flow,
  problems, solver calls and statistics.
- That replay used the **old declarations as input**. Five generated function
  signatures retain `Any`. Some assertions exercise unchanged tree constructors
  and direct lambda calls. It proves the new representation can carry those types.
  Removing the old frontend still needs separate evidence. On the larger replay
  Pyright flagged 71 of 72 marked lines plus six others, mypy 68 plus eleven,
  counting locations at 3.12. Some differences involve the old API and mypy puts
  one diagnostic on the next line. Neither checker passed the original files cleanly.
- Separately, converted all six local declarations in a scratch copy of
  `examples/case_studies/fatrop_chain/scaly_impl.py` to signatures alone. With two
  and six masses the model and integration step had identical numerical values
  on the tested inputs, input and output names, and graph digests. At horizon
  four the base, gradient, Jacobian and bounds oracles had identical graph digests
  too. No solver run or Hessian comparison. The runtime adapter delegates to
  today's tree constructors. Both ty versions caught a string dimension and
  a mixed call inside the factory, plus the two external errors after refinement.
- **Correction to the earlier prototype.** Its emitter assigned `np.ndarray` to
  bare `sc.Expr`. A zero-input function returning `sc.pack` actually returned a
  SciPy `csc_array`. Default open results to `NumericalArray` at every depth,
  including tuples and record fields. Promise density only when the runtime enforces
  it. An inferred nested result can then be more precise than today's `Any`.
- With postponed string annotations, ordinary `get_type_hints` failed to find
  the factory's `nx`. The Python 3.14.6 experiment worked without that future
  import. With it, the chain adapter passed the defining frame's locals once at
  decoration. Stack inspection is fragile around wrappers and alternate interpreters.
  Test 3.12 through 3.14, shadowing and forward references before settling on it.
  Keep annotation evaluation out of the editor and build-time generator.

## Where Fable's alternative works and breaks

Fable proposed generating one decorator overload per distinct callable signature,
with handwritten generic records and a symbolic fallback. That keeps a normal
checker in charge of lexical scopes. In a small stand-in it handled local functions,
rejected mixed constructors and checked derivative names. An unseen signature lost
numerical precision. The stand-in imported a registry directly and added a fifth
type parameter to the function.

Consider two actual declarations with the same parameter name.

```python
Dense = Annotated[sc.Expr, 3]
Open = Annotated[sc.Expr, 3, "open"]

@function
def dense(x: Dense) -> Dense: return x

@function
def sparse(x: Open) -> Open: return x
```

The two protocols both ask for `(x: Expr) -> Expr`. With the dense overload first,
ty 1.0.0, ty 1.4.0 and Pyright inferred dense results for **both** using the real
`Function`. A change in storage can therefore match a stale overload successfully.
The same issue applies to external names. A registry needs a distinct key visible
to the checker, or conservative types for every collision. A generated decorator
per binding would supply that key at the cost of repeating a name in source.
The private view supplies it without user repetition.

## What we could gain

For `sc.gradient(cost, wrt="…")`, the checker view can give that string a local
expected type of `Literal["x", "p"]`. Both ty versions rejected a bad input and
a bad output name that ordinary checking accepted. Runtime rejected both and
also rejected omitting an ambiguous input. In ty 1.4.0 the language server offered
exactly `x` and `p` after the opening quote in the generated view, versus no
choices in the original. The probe inserted a typed identity around the argument
and supplied the known names. It did not implement general binding resolution.

Only do this for a known function with known external names. Preserve the existing
derivative overloads and dynamic string checks. Track flattened names separately
from Python types, including explicit overrides, relabeling, collisions and inferred
output numbering. Changing an input name can invalidate completions without changing
a single type. Selected seed types are a possible extension once that link is sound.

For [#578](https://github.com/PREDICT-EPFL/scaly/issues/578), a record needs one
mode across all dynamic fields and declared static fields in either mode. Keep a
single runtime class. Check field access, constructors and methods in the defining
file too. The previous record experiment replaced class bodies with imports, which
would hide methods. It handled selected mapped and loop calls by packing records
first. Direct transforms, branch and scan behavior, derivative seeds, changes to
static fields and record outputs with different structure still need runtime tests.
Generating types alone cannot supply those semantics.

## Placement and lifecycle

| Context | Proposed artifact | Owner |
| --- | --- | --- |
| Runtime import | Authored Python and resolved declarations only | Runtime decorator |
| Local command-line check | Private package tree with translated Python and a fixed helper | Scaly check command |
| Editor | Same saved tree plus versioned unsaved buffers and position maps in memory | Language server adapter |
| Wheel | Complete adjacent `.pyi` in the build staging area for opted-in modules, plus `py.typed` | Package build |

The command names and paths are suggestions. Put disposable saved views under an
ignored worktree-local `.scaly/typing/<configuration>/`, outside normal source
discovery, watcher inputs, packaging and runtime imports. Preserve package paths,
ordinary siblings, source roots, relative imports, checker configuration and the
selected environment. Start with an explicit package root. A resolver that silently
mixes the original and translated version of a module is a correctness bug.

Placement probes explain why this matters.

- A partial adjacent stub hid a real helper from importers in all tested checkers.
  For a directory check mypy also skipped a deliberate body error. With a separate
  stub root, ty and Pyright saw the stub while mypy saw source in this fixture.
  A search path alone cannot provide portable member-by-member augmentation.
- With ty 1.4.0 an unsaved edit changing the imported factory from two inputs to
  one moved the caller diagnostic from line 7 to 6. Closing the translated model
  over raw source made the error disappear. Reopening restored it. With a translated
  saved file underneath, the client alone saw the error and closing the edited model
  restored the saved two-input contract. This argues for a saved view even if only
  the importer is open.
- [mypy supports shadow files](https://mypy.readthedocs.io/en/stable/command_line.html#cmdoption-mypy-shadow-file).
  On the chain fixture the clean view passed and the bad view reported all four
  errors against the original path. Columns inside rewritten spans still need mapping.

Use one translation for command line and editor. Keep source spans for inserted
signatures, imports and reordered metadata. Map diagnostics, related locations,
completion edits, navigation, references and rename back to the authored text.
Reject edits into synthetic code. Record document version and dependency generation
with requests, discard obsolete replies, and handle Unicode offsets explicitly.
An incomplete body should keep its valid header. An invalid header must invalidate
its dependent claims. A last good view can aid navigation if marked stale.
Continuous integration must fail on invalid or unsupported required declarations.

For distribution follow the [Python typing distribution specification](https://typing.python.org/en/latest/spec/distributing.html).
Generate into a clean build tree and check the bodies separately. Start with a
dedicated export module. Require coverage of aliases, re-exports, helpers and
existing handwritten stubs before taking over a mixed module. Fail on a collision.
Test an installed wheel from a clean consumer with no Scaly tooling or source checkout.
Avoid writing to user modules, site-packages or a tracked registry on import.

## Caching without stale answers

Keep the typing cache separate from `function/digest.py` and the compiled library
cache. Reading a project must never trace a graph or import the user's model.

1. Hash the source bytes for the saved view and position map. Always forward changed
   bodies to the checker. Start with a fresh syntax scan on a cold run and in-memory
   reuse during editing. Keep the dry-run generator deterministic before adding a
   persistent database.
2. Resolve declarations by module and lexical binding. Store ordered parameters,
   nesting, record fields and roles, leaf storage, shape and dtype policies, layouts,
   names and dependencies. Use the same rules for runtime binding and syntax
   classification. Unknown storage stays conservative. Unknown structure needs
   a clear diagnostic or an explicit dynamic boundary.
3. Separate fingerprints for the runtime declaration, emitted Python interface and
   name table. A body change can affect inferred Python exports, so leave ordinary
   dependency checking to the checker. Recompute Scaly dependents of changed aliases,
   records or selectors only when the facts they consume change. Include resolution
   changes, removed modules, formerly missing imports and cycles. Group cycles when
   invalidating. Partition by schema and emitter version, target Python, configuration,
   roots and environment. Include checker version for checker-specific views.
4. Compare output bytes before writing. Stage and publish complete generations under
   a single writer per root, then notify the server. Keep a manifest of owned paths
   for deletion. Reject incomplete generations and regenerate missing or corrupted
   outputs. Keep unsaved content in the owning session. A clean build should agree
   byte for byte with an incremental one.

The scratch cache used two modules, one imported alias, a body-stripped syntax
key in memory, and content comparison on disk. Every successful update was compared
with an independent fresh emission. These counts concern exported stubs only.

| Change | Modules emitted on cache miss | Output files rewritten |
| --- | ---: | ---: |
| Cold | 2 | 2 |
| Unchanged or comment and body only | 0 | 0 |
| Imported dimension 3 to 4 | 1 | 0 |
| Imported dense to open | 1 | 1 |
| Rename exported function | 1 | 1 |
| Missing or corrupted output, including preserved size and timestamp | 0 | 1 |
| Emitter version change | 2 | 0 |

Deleting a module removed its one output. A syntax error stopped the run before
publication. This was a controlled substitution for one import, with per-file
atomic replacement. General resolution, concurrent publication, crash recovery
and timings remain untested.

## Related tools

- [Pylance's experimental Django support](https://marketplace.visualstudio.com/items?itemName=ms-python.vscode-pylance)
  overlays ordinary Python models. A [reported docstring bug](https://github.com/microsoft/pylance-release/issues/8298)
  shows the generated copy and why generated imports need syntactically safe placement.
- [xonsh-lsp](https://pypi.org/project/xonsh-lsp/0.2.2/) sends
  [translated buffers to a child server](https://github.com/FoamScience/xonsh-language-server/blob/28ac5abbfd8334e334d040b45fb46887f66ccc20/src/xonsh_lsp/lsp_proxy_backend.py#L369-L464)
  including ty or Pyright. [JupyterLab](https://jupyterlab.readthedocs.io/en/stable/api/classes/lsp.VirtualDocument-1.html)
  also maps virtual documents back to user coordinates.
- [Coconut's dependency mirror](https://github.com/evhub/coconut/blob/v3.3.1/coconut/lsp/overlay.py)
  and [checker integration](https://github.com/evhub/coconut/blob/v3.3.1/coconut/lsp/typecheck.py)
  cover imports across translated modules. Both Coconut and xonsh translate other languages.
- [Django Autotyping](https://viicos.github.io/django-autotyping/usage/dynamic_stubs/)
  generates project-specific overloads, including URL names, the closest analogue
  to derivative selectors. Its generation depends on a live project.
- [The mypy plugin for `returns.curry`](https://github.com/dry-python/returns/blob/master/returns/contrib/mypy/_features/curry.py#L28-L105)
  derives the decorated callable's overloads from the original function type.
  That is a close precedent for the decorator itself, within one checker.

## What would justify a migration

First require one real package to work from a cold checkout, across a saved and
unsaved imported record edit, close and reopen, and as an installed wheel. Include
a stale response arriving after the edit and a rename across a factory boundary.
In parallel test equivalent runtime and static declarations on sparse and nested
records, explicit layouts and names, inferred results and dynamic groups. Then
repeat the original negative checks **from signatures alone**, including a deliberate
wrong declaration that each layer must reject. Preserve an explicit construction
path for programmatic groups and unannotated lambdas until there is a proven
replacement. If maintaining the editor integration outweighs the syntax benefit,
keep the current typed interface available.

Local reproductions live under the ignored directory
`internal/scratch/function_typing_2026_12_13/depth/`. Run scripts from their own
directories with `uv run --no-sync`. The key probes are `survey.py`, `runtime.py`,
`parity/{project,compare,errors}.py`, `placement/probe.py`, `registry/client.py`
(checked against `hooks.pyi`), `chain/{project,verify,close,mirror}.py`,
`selectors/{probe,completion}.py` and `cache/check.py`. They are experiments tied
to this checkout. The cache test uses the prior emitter with the known unsound
bare-result example excluded.
