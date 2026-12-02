# Neural MPC Jacobian storage

The neural model predictive control (MPC) Jacobian uses zero caller-workspace
doubles in every case. Counts cover only private arrays declared in the root
procedure, using the same builder and counting rules as the [layer 4
study](../lowering_fusion_layer4_2026_11_19/README.md).

| Horizon | Requested lanes | Root doubles before | Root doubles after |
| ---: | :--- | ---: | ---: |
| 6 | Auto | 3,200 | 2,912 |
| 6 | 2 | 872 | 800 |
| 6 | 4 | 176 | 176 |
| 100 | Auto | 4,848 | 4,560 |
| 100 | 2 | 2,920 | 2,848 |
| 100 | 4 | 3,440 | 3,296 |

Both automatic builds keep two 768-double slots for the two hidden-layer
intermediates at eight-lane capacity. A 256-double slot and a 32-double slot
now fit in the unused ends of those two slots while they hold smaller
temporaries. A pinned output uses the 96-double array at horizon 6. At horizon
100, the horizon-sized arrays of 400 and 1,600 doubles keep their capacity.
The six-trip map with four requested lanes still calls the scalar callee, so
the root has no promoted hidden-layer arrays to pack.

Run the counting script from the repository root. It renders C and prints
the individual declaration sizes and totals.

```sh
PYTHONHASHSEED=0 PYTHONPATH=src:. uv run internal/notes/issue71_nested_lifetimes_2026_12/measure.py
```

To reproduce the starting counts, put the starting main revision's source
first on the import path and run the same script.

```sh
mkdir -p .venv/issue71-before
git archive c51a57cc src | tar -x -C .venv/issue71-before
PYTHONHASHSEED=0 PYTHONPATH=.venv/issue71-before/src:. uv run internal/notes/issue71_nested_lifetimes_2026_12/measure.py
```
