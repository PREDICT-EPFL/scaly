# Traversal work and generated C, before and after #598

Generation only, no timing: `study.sh counts` runs `measure.py --counts` once per case and revision,
instrumenting `toposort`, `walk_program`, `schedule_values` and `Spec.check`, and hashing the C it
writes. Before is the merge base 95cbe399; after is the source of the commit that adds this file.
`summarize_counts.py` makes the tables. Counts are deterministic, so one run per case suffices.
Visits count the nodes each call returns or yields.

| Case | toposort calls | toposort visits | walk_program visits | schedule_values calls | Range rule checks | Program rule checks | C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| chain M=9 | 240,948 → 222,244 | 17,817,549 → 1,454,360 | 3,424,159 → 2,526,639 | 6,537 → 1,459 | 138,539 → 138,219 | 114,707 → 114,709 | identical |
| multistage N=15 | 187,599 → 133,456 | 1,873,864 → 1,174,980 | 2,270,519 → 1,386,221 | 12,264 → 10,754 | 109,245 → 109,121 | 119,590 → 119,602 | differs: chain_mass_sparse_multistage_M2_N15_solve.c |
| multistage N=40 | 187,075 → 133,153 | 1,866,036 → 1,175,169 | 2,260,990 → 1,383,577 | 12,103 → 10,635 | 109,735 → 109,611 | 118,613 → 118,625 | differs: chain_mass_sparse_multistage_M2_N40_solve.c |
| CVXQP1_M | 80,173 → 50,460 | 1,092,293 → 972,640 | 1,795,581 → 1,042,106 | 10,113 → 9,256 | 108,631 → 106,798 | 96,453 → 96,464 | differs: piqp_sparse_CVXQP1_M_solve.c |
| first PIQP multistage solve | 271,590 → 214,003 | 2,381,777 → 1,727,221 | 3,671,945 → 2,326,803 | 18,517 → 16,599 | 142,295 → 142,109 | 183,116 → 183,128 | differs: solve.c |

Largest changes in node visits by caller, chain M=9:

| Caller | before | after |
| --- | ---: | ---: |
| `toposort scaly.passes.range.schedule.schedule.<locals>.place_invariants` | 4,721,238 | 222 |
| `toposort scaly.passes.range.bufferize._tree` | 2,371,523 | 878 |
| `toposort scaly.passes.range.bufferize._Sharing.__init__` | 2,424,278 | 61,124 |
| `toposort scaly.passes.range.schedule.schedule.<locals>.stage_reads` | 2,359,123 | 0 |
| `toposort scaly.passes.range.schedule._store_product` | 2,359,313 | 238 |
| `toposort scaly.passes.range.schedule._vectorize.<locals>.local` | 2,356,802 | 148 |
| `walk scaly.ir.program_spec.verify_program` | 458,824 | 0 |
| `toposort scaly.passes.range.bufferize._collect_program_buffers` | 0 | 170,726 |
| `walk scaly.passes.range.bufferize._touched` | 123,018 | 0 |
| `walk scaly.passes.program._common.name_scope` | 344,108 | 229,416 |
| `walk scaly.passes.program.name_products._assigned` | 57,580 | 0 |
| `walk scaly.passes.range.lower_function` | 114,712 | 57,358 |

## The C that differs

Chain M=9 is byte-identical, and so are the C snapshots in `tests/baseline/c/`. The four PIQP
solves differ at three sites each, the same three in every one. Each sits in a scalar loop that also
contains a vector loop. `name_products` skipped every such loop, and `bufferize` now names a
product used twice there, as `name_products` did in every other scalar loop. CVXQP1_M, with local
names numbered out (`v[0-9]+` → `V`):

```diff
2789c2789,2790
<     s7[V] = (V ? ((1e-08 < (10.0 * V)) ? 1e-08 : (10.0 * V)) : V);
---
>     double V = (10.0 * V);
>     s7[V] = (V ? ((1e-08 < V) ? 1e-08 : V) : V);
9074,9075c9075,9077
<     s147[0] = (0.0001 * acc_172);
<     s151[0] = (-(0.0001 * acc_172));
---
>     double V = (0.0001 * acc_172);
>     s147[0] = V;
>     s151[0] = (-V);
10178c10180,10181
<         s132[V] = (V ? ((1e-08 < (10.0 * V)) ? 1e-08 : (10.0 * V)) : V);
---
>         double V = (10.0 * V);
>         s132[V] = (V ? ((1e-08 < V) ? 1e-08 : V) : V);
```

The named value is the same IEEE product either way, and a comparison or a negation of it is
exact, so the results cannot change. Source size grows by 55 bytes per solve.
