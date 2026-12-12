# Traversal work and generated C, before and after #598

Generation only, no timing: `study.sh counts` runs `measure.py --counts` once per case and revision,
instrumenting `toposort`, `walk_program`, `schedule_values` and `Spec.check`, and hashing the C it
writes. Before is the merge base 95cbe399; after is 6fddfbaa. `summarize_counts.py` makes the
tables. Counts are deterministic, so one run per case suffices. Visits count the nodes each call
returns or yields.

| Case | toposort calls | toposort visits | walk_program visits | schedule_values calls | Range rule checks | Program rule checks | C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| chain M=9 | 240,948 → 226,163 | 17,817,549 → 1,506,101 | 3,424,159 → 2,641,348 | 6,537 → 1,459 | 138,539 → 75,779 | 114,707 → 114,709 | identical |
| multistage N=15 | 187,599 → 136,089 | 1,873,864 → 1,257,031 | 2,270,519 → 1,507,831 | 12,264 → 10,574 | 109,245 → 104,167 | 119,590 → 119,831 | same apart from value numbers |
| multistage N=40 | 186,986 → 135,587 | 1,865,938 → 1,256,069 | 2,260,990 → 1,504,129 | 12,103 → 10,490 | 109,735 → 104,657 | 118,613 → 118,832 | same apart from value numbers |
| CVXQP1_M | 80,173 → 55,975 | 1,092,293 → 1,049,914 | 1,795,581 → 1,140,610 | 10,113 → 9,235 | 108,631 → 105,141 | 96,453 → 96,689 | same apart from value numbers |
| first PIQP multistage solve | 271,590 → 216,878 | 2,381,777 → 1,839,524 | 3,671,945 → 2,513,103 | 18,517 → 15,950 | 142,295 → 136,042 | 183,116 → 183,384 | same apart from value numbers |

Largest changes in node visits by caller, chain M=9:

| Caller | before | after |
| --- | ---: | ---: |
| `toposort scaly.passes.range.schedule.schedule.<locals>.place_invariants` | 4,721,238 | 57,155 |
| `toposort scaly.passes.range.bufferize._tree` | 2,371,523 | 878 |
| `toposort scaly.passes.range.bufferize._Sharing.__init__` | 2,424,278 | 61,124 |
| `toposort scaly.passes.range.schedule.schedule.<locals>.stage_reads` | 2,359,123 | 0 |
| `toposort scaly.passes.range.schedule._store_product` | 2,359,313 | 238 |
| `toposort scaly.passes.range.schedule._vectorize.<locals>.local` | 2,356,802 | 148 |
| `walk scaly.ir.program_spec.verify_program` | 458,824 | 114,709 |
| `toposort scaly.passes.range.bufferize._collect_program_buffers` | 0 | 170,726 |
| `walk scaly.passes.range.bufferize._touched` | 123,018 | 0 |
| `walk scaly.passes.program._common.name_scope` | 344,108 | 229,416 |
| `toposort scaly.ir.range_spec.verify_range` | 138,511 | 75,751 |
| `walk scaly.passes.program.name_products._assigned` | 57,580 | 0 |

Largest changes in node visits by caller, multistage N=15:

| Caller | before | after |
| --- | ---: | ---: |
| `walk scaly.ir.program_spec.verify_program` | 481,100 | 119,831 |
| `toposort scaly.passes.range.schedule.schedule.<locals>.place_invariants` | 278,675 | 30,032 |
| `toposort scaly.passes.range.bufferize._tree` | 150,877 | 1,424 |
| `toposort scaly.passes.range.bufferize._Sharing.__init__` | 174,810 | 31,827 |
| `toposort scaly.passes.range.schedule._store_product` | 140,555 | 10,353 |
| `toposort scaly.passes.range.schedule._vectorize.<locals>.local` | 138,734 | 11,312 |
| `toposort scaly.passes.range.bufferize._collect_program_buffers` | 0 | 123,500 |
| `walk scaly.passes.program._common.name_scope` | 238,676 | 119,658 |
| `walk scaly.passes.range.bufferize._touched` | 102,473 | 1,201 |
| `walk scaly.passes.program.name_products._assigned` | 94,661 | 0 |
| `walk scaly.passes.range.lower_function` | 120,936 | 60,698 |
| `toposort scaly.passes.range.bufferize._Bufferize.contains_lanes` | 0 | 57,761 |

Largest callers left on multistage N=15, after (calls, visits): the work is spread over passes that
each walk the program a bounded number of times.

| Caller | calls | visits |
| --- | ---: | ---: |
| `toposort scaly.passes.range.symbolic._bottom_up` | 88,049 | 164,735 |
| `walk scaly.codegen.c._lane_defines` | 456 | 133,165 |
| `walk scaly.passes.program._common.buffer_refs` | 1,814 | 132,780 |
| `walk scaly.passes.range.bufferize._Bufferize.share.<locals>.flush` | 9,987 | 126,863 |
| `toposort scaly.passes.range.bufferize._collect_program_buffers` | 646 | 123,500 |
| `walk scaly.ir.program_spec.verify_program` | 2 | 119,831 |
| `walk scaly.codegen.c._includes` | 2 | 119,658 |
| `walk scaly.passes.program._common.name_scope` | 2 | 119,658 |

## The generated C

Chain M=9 is byte-identical, and so are the C snapshots in `tests/baseline/c/`. The multistage
N=15 and N=40, CVXQP1_M and first PIQP solves are identical once `normalize_c.py` blanks the
generated value numbers (`v123`): those numbers shift because names are allocated in a different
order. Compiled with the study's flags, the solve and setup objects of multistage N=15, N=40 and
CVXQP1_M have the same machine code as main's (`objdump -d` without addresses and headers).
