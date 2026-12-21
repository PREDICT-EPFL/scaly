"""Insert decision logging into copies of the two frozen Pi kernels."""

from collections import defaultdict
from pathlib import Path

from artifacts import sha256

SOURCE_HASHES = {
  "tiny": "09318d678cd4799c80bb868decffb7b080e9837eeb5dd4d0cf086af770c0934d",
  "piqp": "c6cdee65d0f85b867083dbc1e13d0c14450f2c963e3a6b6202f9be75b680f704",
}
TINY_LENGTHS = (80, 38, 80, 38)


def rewrite(case: str, source: Path, destination: Path) -> None:
  if sha256(source) != SOURCE_HASHES[case]:
    raise ValueError(f"{source}: source differs from the frozen pilot")
  lines = source.read_text().splitlines()
  before, after = defaultdict(list), defaultdict(list)

  def insert(number: int, anchor: str, code: str, *, following: bool = True, prefix: bool = False) -> None:
    matches = [i for i, line in enumerate(lines, 1) if (line.strip().startswith(anchor) if prefix else line.strip() == anchor)]
    if matches != [number]:
      raise ValueError(f"{source}: expected unique anchor {anchor!r} at {number}, found {matches}")
    (after if following else before)[number].append(code)

  if case == "tiny":
    insert(404, "double acc_2 = ((double)(-INFINITY));", "int first[4] = {-1, -1, -1, -1};", following=False)
    for index, (line, value, flat) in enumerate(((413, "v30", "v_13 + r_3"), (422, "v32", "v31"), (431, "v34", "v33"), (440, "v36", "v35"))):
      acc = f"acc_{index + 2}"
      test_value = value if index < 2 else f"100.0 * {value}"
      insert(
        line,
        f"{acc} = ((({acc} != {acc}) || ({value} < {acc})) ? {acc} : {value});",
        f"if (first[{index}] < 0 && !(({test_value}) < 0.01)) first[{index}] = (int)({flat});",
      )
    insert(
      443,
      "s3[0] = ((((acc_2 < 0.01) && (acc_3 < 0.01)) && ((100.0 * acc_4) < 0.01)) && ((100.0 * acc_5) < 0.01));",
      r'fprintf(stderr, "tiny %lld %d %d %d %d %d%d%d%d %d\n", i_loop, first[0], first[1], first[2], first[3],'
      " acc_2 < 0.01, acc_3 < 0.01, 100.0 * acc_4 < 0.01, 100.0 * acc_5 < 0.01, s3[0]);",
    )
  else:
    for number, flag, label, iteration in (
      (7105, "s28", "factor_initial", "i_loop"),
      (6203, "s8", "factor_step", "i_loop_4"),
      (1758, "s7", "refine_visit", "i_loop_2"),
      (7357, "s5", "outer_visit", "i_loop_3"),
    ):
      insert(number, f"if ((!{flag}[0])) break;", rf'fprintf(stderr, "{label} %lld\n", {iteration});')
    insert(
      7416,
      "s22[0] = (((((((0.94999999999999996 * info_prev_primal_res[0]) <= info_primal_res[0])",
      "int primal_stall = (0.94999999999999996 * info_prev_primal_res[0]) <= info_primal_res[0];",
      prefix=True,
    )
    insert(
      7455,
      "uint8_t v455 = (((((((((0.94999999999999996 * info_prev_dual_res[0]) <= v452)",
      "int dual_stall = (0.94999999999999996 * info_prev_dual_res[0]) <= v452;",
      prefix=True,
    )
    insert(
      7457,
      "uint8_t v456 = ((((info_primal_res[0] < 1e-08)",
      r"""
int pabs = info_primal_res[0] < 1e-08, prel = info_primal_res_rel[0] < 1.0000000000000001e-09;
int dabs = v452 < 1e-08, drel = info_dual_res_rel[0] < 1.0000000000000001e-09;
int gabs = info_duality_gap[0] < 1e-08, grel = info_duality_gap_rel[0] < 1.0000000000000001e-09;
int p = pabs || prel, d = dabs || drel, g = gabs || grel;
fprintf(stderr, "stop %d %d%d %d%d %d%d %d%d%d %d\n", info_iter[0], pabs, prel, dabs, drel, gabs, grel, p, d, g, !p ? 1 : !d ? 2 : !g ? 3 : 0);
""",
      prefix=True,
    )
    insert(
      7461,
      "s8[0] = v459;",
      r"""
int eligible = (!v456 && 0 < info_iter[0]);
fprintf(stderr, "cert %d %d %d %d %d %d %d %d %d %d\n", eligible, primal_stall, dual_stall,
        v453, v455, v459 == -2, v459 == -3, !(eligible && primal_stall), !(eligible && dual_stall),
        !(eligible && dual_stall && !v453));
""",
    )
    insert(7595, "info_iter[i_422] = s144[i_422];", r'fprintf(stderr, "step_end %d\n", info_iter[0]);')
    for number, anchor in (
      (1759, "kkt_solve_23_raw(t_531_2,"),
      (2443, "kkt_solve_23_raw(t_335_2,"),
      (2445, "solve_check_finite_4_raw(t_372_2,"),
      (2447, "solve_refine_4_raw(t_372_2,"),
      (
        4373,
        "kkt_solve_23_raw(t_2050_2, t_2051_2, t_2052_2, t_2053_2, t_2054_2, t_2071_2, t_2072_2, t_2073_2, t_2074_2, t_2075_2, t_2076_2, t_2077_2, t_2078_2, t_2079_2, t_2080_2, t_2081_2, t_1998_2, t_1999_2, s11,",
      ),
      (4375, "solve_check_finite_4_raw(s12,"),
      (4377, "solve_refine_4_raw(s12,"),
      (
        4509,
        "kkt_solve_23_raw(t_2050_2, t_2051_2, t_2052_2, t_2053_2, t_2054_2, t_2071_2, t_2072_2, t_2073_2, t_2074_2, t_2075_2, t_2076_2, t_2077_2, t_2078_2, t_2079_2, t_2080_2, t_2081_2, t_1998_2, t_1999_2, s7,",
      ),
      (4511, "solve_check_finite_4_raw(t_2008_2,"),
      (4513, "solve_refine_4_raw(t_2008_2,"),
    ):
      insert(number, anchor, rf'fprintf(stderr, "solve_site {number}\n");', following=False, prefix=True)
  destination.write_text(
    "#include <stdio.h>\n" + "\n".join(piece for number, line in enumerate(lines, 1) for piece in (*before[number], line, *after[number])) + "\n"
  )


def tiny_counts(first: list[int]) -> tuple[int, int, int]:
  counts = [length if index < 0 else index + 1 for length, index in zip(TINY_LENGTHS, first, strict=True)]
  early = 0
  for index, count in zip(first, counts, strict=True):
    early += count
    if index >= 0:
      break
  prefix = 0
  for index, count in zip(first, counts, strict=True):
    prefix += min(count, 2)
    if 0 <= index < 2:
      return sum(TINY_LENGTHS), early, prefix
  for index, count in zip(first, counts, strict=True):
    prefix += count - 2
    if index >= 0:
      break
  return sum(TINY_LENGTHS), early, prefix
