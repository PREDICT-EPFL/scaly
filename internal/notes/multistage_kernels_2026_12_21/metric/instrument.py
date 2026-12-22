"""Write a copy of a generated solve.c whose every procedure is timed: bench.c's PHASES build.

    python instrument.py solve.c out.c

Each ``static inline void <name>(...)`` that is a ``*_raw`` procedure or the ``SCALY_KERNEL_*``
entry becomes a noinline ``<name>_impl`` and a wrapper of the same name. The wrapper reads the
generic timer (cntvct_el0) on entry and exit and keeps, per procedure, its calls, its inclusive
time and the time of the procedures it calls, so that self time = inclusive - children and the
self times add up to the entry's inclusive time. The bodies are left alone; only the inlining at
the call sites changes, which the uninstrumented build measures.

Built with ``-DHOT``, the third call of ``factor_kkt`` and of ``kkt_solve`` in a solve first runs
the procedure 301 more times on the same arguments and keeps the median, ``hot_ns``: the time of
one call with its data in cache, to compare with kernels timed alone in a loop. The calls the
solve makes are still timed apart, but a procedure that updates an argument in place leaves the
solve wrong, so that build is only for this time.
"""

import re
import sys
from pathlib import Path

PATTERN = re.compile(r"^static inline void (\w+_raw|SCALY_KERNEL_\w+)\((.*?)\) \{$", re.M | re.S)


def main() -> None:
  src, out = Path(sys.argv[1]).read_text(), Path(sys.argv[2])
  names = [m.group(1) for m in PATTERN.finditer(src)]
  n = len(names)
  pre = [
    "#include <stdint.h>",
    f"const int phase_count = {n};",
    "const char* const phase_names[] = {" + ", ".join(f'"{x}"' for x in names) + "};",
    f"uint64_t phase_incl[{n}], phase_child[{n}], phase_calls[{n}];",
    "static int phase_depth, phase_stack[64];",
    f"double hot_ns[{n}];",
    "#ifdef HOT",
    "static int hot_cmp(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }",
    "#include <stdlib.h>",
    "#endif",
    'static inline uint64_t phase_tick(void) { uint64_t v; __asm__ volatile("isb; mrs %0, cntvct_el0; isb" : "=r"(v)::"memory"); return v; }',
    "static inline uint64_t phase_enter(int k) { phase_stack[phase_depth++] = k; return phase_tick(); }",
    "static inline void phase_exit(int k, uint64_t t0) {",
    "  uint64_t dt = phase_tick() - t0;",
    "  phase_incl[k] += dt; phase_calls[k] += 1;",
    "  if (--phase_depth > 0) phase_child[phase_stack[phase_depth - 1]] += dt;",
    "}",
  ]

  def wrap(m: re.Match) -> str:
    name, sig = m.group(1), m.group(2)
    k = names.index(name)
    args = ", ".join(p.strip().split()[-1].lstrip("*") for p in sig.split(","))
    hot = ""
    if name.startswith(("factor_kkt", "kkt_solve")):
      hot = (
        f"\n#ifdef HOT\n  if (phase_calls[{k}] == 2 && hot_ns[{k}] == 0) {{ static double ts[301];"
        f" for (int r = 0; r < 301; ++r) {{ uint64_t a = phase_tick(); {name}_impl({args}); ts[r] = (double)(phase_tick() - a); }}"
        f" qsort(ts, 301, sizeof(double), hot_cmp); hot_ns[{k}] = ts[150]; }}\n#endif\n"
      )
    return (
      f"static __attribute__((noinline)) void {name}_impl({sig});\n"
      f"static inline void {name}({sig}) {{{hot} uint64_t t0 = phase_enter({k}); {name}_impl({args}); phase_exit({k}, t0); }}\n"
      f"static __attribute__((noinline)) void {name}_impl({sig}) {{"
    )

  out.write_text("\n".join(pre) + "\n" + PATTERN.sub(wrap, src))


if __name__ == "__main__":
  main()
