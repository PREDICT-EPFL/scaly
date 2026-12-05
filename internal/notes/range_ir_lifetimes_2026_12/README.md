# Range IR chunk storage

The neural model predictive control (MPC) Jacobian used zero caller workspace in all six cases.
These counts include only private double arrays defined in the root procedure. The last column
comes from the [previous lifetime study](../range_ir_2026_12_02/issue71_studies/issue71_nested_lifetimes_2026_12/README.md).

| Horizon | Requested lanes | Range IR before | Range IR after | Previous study after |
| ---: | :--- | ---: | ---: | ---: |
| 6 | Auto | 637 | 637 | 2,912 |
| 6 | 2 | 637 | 637 | 800 |
| 6 | 4 | 637 | 637 | 176 |
| 100 | Auto | 2,141 | 2,141 | 4,560 |
| 100 | 2 | 2,141 | 2,141 | 2,848 |
| 100 | 4 | 2,141 | 2,141 | 3,296 |

At horizon 6 and width 4, the previous pipeline left the stage in a separate scalar procedure.
The Range IR root has two 128-double slots outside the chunk storage and promotes one
16-double chunk buffer before packing. Five cases beat the previous counts. The horizon 6,
width 4 case exceeds its count by 461 doubles.

Run [measure.py](measure.py) from the repository root before and after applying the change.
It uses the previous study's problem builder and counting function, routing code generation
through Range IR. The raw outputs are [before.json](before.json) and [after.json](after.json).

```sh
PYTHONHASHSEED=0 PYTHONPATH=src:. uv run internal/notes/range_ir_lifetimes_2026_12/measure.py
```

## All procedures

The previous study counted the root only, and at horizon 6 and width 4 its pipeline kept the stage
in a separate procedure whose arrays the root count leaves out. Range IR inlines the stage. Counting
the private double arrays of every procedure in the generated C, on the branch after destination
passing (`all_procedures.py`, and the same script with `default` on the previous study's branch
`ted/issue-71-nested-lifetimes`):

| Horizon | Requested lanes | Range IR, all procedures | Previous study, all procedures |
| ---: | :--- | ---: | ---: |
| 6 | Auto | 652 | 2,926 |
| 6 | 2 | 652 | 814 |
| 6 | 4 | 652 | 738 |
| 100 | Auto | 2,156 | 4,574 |
| 100 | 2 | 2,156 | 2,862 |
| 100 | 4 | 2,156 | 3,310 |

Range IR beats every cell. Its counts do not depend on the width because its scheduler does not
yet vectorize this kernel's mapped stage, so the chunk packing below does not reach it; the
pipeline test in `tests/codegen/test_vectors.py` exercises that packing.

```sh
PYTHONHASHSEED=0 PYTHONPATH=src:. uv run internal/notes/range_ir_lifetimes_2026_12/all_procedures.py
```

## Packing and zero fills

Range bufferization records the owning vector helper on each promoted buffer. The shared
`lane_storage` attribute was the other possible marker. Both lowering pipelines emit it, and
using it alone would change the default pipeline and permit reuse inside an inner map that
still needs the outer chunk's values.

The packer assigns whole slots first, then places eligible smaller slots in their unused
tails. It includes the first write and last use in each buffer's lifetime and charges each
earlier guest against the space left in its host. A guest's views carry the offset in elements.
A buffer with aliases can host a guest. Moving the aliased buffer into a tail would also
require rewriting its alias offsets, so guest candidates exclude owners of aliases.

The Range bufferizer keeps an ordinary zero-store loop inside a vector map. Its lane builder
converts the stores to interleaved accesses, and both C dialects can render them using their
existing store paths. The other option was to teach the C renderer how to expand a tagged
zero fill. The regression schedules the outer map explicitly because the scheduler currently
keeps runtime scatters scalar. It uses runtime indices shared across lanes and compares both
dialects to NumPy.
