"""Insert the study's timers into a PIQP v0.7.0 source tree: python3 patch_piqp.py PIQP_SOURCE.

The kinds each LatScope records are listed in lat_timer.h, which this copies into the tree.
Adapted from the IPM linear-algebra study of 2026-12-15 (its timing/patch_piqp.py).
"""
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
inc = root / "include" / "piqp"


def patch(path, edits):
  text = path.read_text()
  for old, new in edits:
    assert text.count(old) == 1, (path, old, text.count(old))
    text = text.replace(old, new)
  path.write_text(text)


patch(inc / "timer.hpp", [("#define PIQP_TIMER_HPP\n", "#define PIQP_TIMER_HPP\n#include \"lat_timer.h\"\n")])
patch(inc / "solver.tpp", [("    Status status = solve_impl();\n", "    Status status;\n    { LatScope lat_(0); status = solve_impl(); }\n")])
patch(inc / "kkt_system.tpp", [])
patch(inc / "sparse" / "kkt.tpp", [
  ('    PIQP_TRACY_ZoneScopedN("piqp::KKT::update_scalings_and_factor");\n', '    PIQP_TRACY_ZoneScopedN("piqp::KKT::update_scalings_and_factor");\n    LatScope lat_(1);\n'),
  ("    isize n = ldlt.factorize_numeric_upper_triangular(PKPt);\n", "    isize n;\n    { LatScope lat2_(2); n = ldlt.factorize_numeric_upper_triangular(PKPt); }\n"),
  ('    PIQP_TRACY_ZoneScopedN("piqp::KKT::solve");\n', '    PIQP_TRACY_ZoneScopedN("piqp::KKT::solve");\n    LatScope lat_(3);\n'),
  ("    solve_ldlt_in_place(rhs_perm);\n", "    { LatScope lat2_(4); solve_ldlt_in_place(rhs_perm); }\n"),
])
patch(inc / "sparse" / "multistage_kkt.tpp", [
  ("bool MultistageKKT<T, I>::update_scalings_and_factor(const Data<T, I>&, const T& delta, const Vec<T>& x_reg, const Vec<T>& z_reg)\n{\n",
   "bool MultistageKKT<T, I>::update_scalings_and_factor(const Data<T, I>&, const T& delta, const Vec<T>& x_reg, const Vec<T>& z_reg)\n{\n    LatScope lat_(1);\n"),
  ('    PIQP_TRACY_ZoneScopedN("piqp::MultistageKKT::factor_kkt");\n', '    PIQP_TRACY_ZoneScopedN("piqp::MultistageKKT::factor_kkt");\n    LatScope lat_(2);\n'),
  ('    PIQP_TRACY_ZoneScopedN("piqp::MultistageKKT::solve");\n', '    PIQP_TRACY_ZoneScopedN("piqp::MultistageKKT::solve");\n    LatScope lat_(3);\n'),
  ('    PIQP_TRACY_ZoneScopedN("piqp::MultistageKKT::solve_llt_in_place");\n', '    PIQP_TRACY_ZoneScopedN("piqp::MultistageKKT::solve_llt_in_place");\n    LatScope lat_(4);\n'),
])
# the outer KKTSystem::solve (with iterative refinement)
kts = inc / "kkt_system.tpp"
text = kts.read_text()
i = text.index("::solve(")
j = text.index("{\n", i) + 2
kts.write_text(text[:j] + "    LatScope lat_(5);\n" + text[j:])
# one definition of the log, dumped at exit to $LAT_OUT
c = root / "interfaces" / "c" / "src" / "piqp.cpp"
c.write_text(
  "#define LAT_TIMER_IMPL\n#include \"lat_timer.h\"\n#include <cstdlib>\n"
  "namespace { struct LatDumper { ~LatDumper() { const char* p = std::getenv(\"LAT_OUT\"); if (p) lat_dump(p); } } lat_dumper_; }\n"
  + c.read_text()
)
# every patched header must see the timer, and so must the C interface
for rel in ("kkt_system.tpp", "solver.tpp", "sparse/kkt.tpp", "sparse/multistage_kkt.tpp"):
  f = inc / rel
  text = f.read_text()
  i = text.index("#include")
  f.write_text(text[:i] + '#include "piqp/lat_timer.h"\n' + text[i:])
for dest in (inc, root / "interfaces" / "c" / "src"):
  shutil.copy(Path(__file__).resolve().parent / "lat_timer.h", dest)
print("patched")
