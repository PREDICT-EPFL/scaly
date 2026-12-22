"""Tabulate the KKT regions on rpi0: Scaly, hand-written C, BLASFEO and QOCOGEN, for each number of masses.

    python table.py RESULTS        # RESULTS = benchmarks/results/multistage_kernels_2026_12_21/regions

Scaly's time per call of a region is its share of the solve's cycles (categories.py over
profile.py's samples) times the solve time, over the calls per solve (factor_kkt and kkt_solve).
Hand-written C and BLASFEO are kernels.c's medians, one call timed in a loop (board_dot_M*.txt).
QOCOGEN's are its functions' shares of perf samples times its solve time, over their calls: one
ldl and two kkt_solve per iteration, each kkt_solve two tri_solve and one KKT_perm_product (the
refinement), which compute_kkt_residual also calls once per iteration and once more at the end.
"""

import json
import re
import sys
from pathlib import Path

R = Path(sys.argv[1])
SCALY = {
  "assemble": ["factor: assemble the KKT blocks"],
  "stage factor": ["factor: stage Cholesky loop"],
  "last factor": ["factor: last stage"],
  "rhs": ["kkt_solve: right-hand side"],
  "forward + last": ["kkt_solve: forward and last-stage substitutions"],
  "backward": ["kkt_solve: backward substitution"],
  "recover": ["kkt_solve: recover y and z, and the rest"],
}
KERNEL = {  # region: (dense hand-written, structured hand-written, BLASFEO)
  "assemble": (["ref assemble"], ["st assemble"], ["bf assemble"]),
  "stage factor": (["ref stage factor"], ["ref stage factor"], ["bf stage factor"]),
  "last factor": (["ref factor last"], ["ref factor last"], ["bf factor last"]),
  "rhs": (["ref rhs"], ["st rhs"], ["bf rhs"]),
  "forward + last": (["ref forward", "ref last"], ["ref forward", "ref last"], ["bf forward", "bf last"]),
  "backward": (["ref backward"], ["ref backward"], ["bf backward"]),
  "recover": (["ref recover"], ["st recover"], ["bf recover"]),
}
FACTOR = ("assemble", "stage factor", "last factor")


def kernels(m: int) -> dict[str, float]:
  text = (R / "kernels" / f"board_dot_M{m}.txt").read_text()
  return {k: float(v) / 1e3 for k, v in re.findall(r"time=(.+?) ns=([\d.]+)", text)}


def qocogen(m: int) -> dict:
  text = (R / "qocogen" / f"board_M{m}.txt").read_text()
  row = next(line.split(",") for line in text.splitlines() if line.startswith("qocogen,"))
  qoco = next(line.split(",") for line in text.splitlines() if line.startswith("qoco,"))
  share = {name: float(p) / 100 for p, name in re.findall(r"([\d.]+)%\s+\[\.\]\s+(\S+)", text)}
  iters, t = int(row[4]), float(row[7])
  perm_calls = 2 * iters + iters + 1
  solve = share["tri_solve"] + share["kkt_solve"] + share.get("qoco_custom_axpy", 0) + share.get("qoco_custom_copy_arrayf", 0)
  solve += share["KKT_perm_product"] * 2 * iters / perm_calls
  return {
    "iters": iters,
    "solve_us": t,
    "qoco_us": float(qoco[7]),
    "obj": row[5],
    "factor": share["ldl"] * t / iters,
    "kkt_solve": solve * t / (2 * iters),
    "factor_total": share["ldl"] * t,
    "solve_total": solve * t,
  }


def main() -> None:
  for m in (2, 4):
    met = json.loads((R / "scaly" / f"M{m}" / "metrics.json").read_text())
    cat = json.loads((R / "scaly" / f"M{m}" / "categories.json").read_text())
    nf = next(v["calls"] for k, v in met["phases"].items() if k.startswith("factor_kkt"))
    ns = next(v["calls"] for k, v in met["phases"].items() if k.startswith("kkt_solve"))
    t = met["solve_us"]
    k = kernels(m)
    q = qocogen(m)
    print(f"\n## M = {m}: one call of each region, µs\n")
    print("| Region | Scaly | Hand-written, dense | Hand-written, structured | BLASFEO |")
    print("|---|--:|--:|--:|--:|")
    tot = {"s": [0, 0], "d": [0, 0], "st": [0, 0], "bf": [0, 0]}
    for region, names in SCALY.items():
      scaly = sum(cat.get(n, 0) for n in names) * t / (nf if region in FACTOR else ns)
      d, st, bf = (sum(k[n] for n in group) for group in KERNEL[region])
      j = 0 if region in FACTOR else 1
      for key, v in (("s", scaly), ("d", d), ("st", st), ("bf", bf)):
        tot[key][j] += v
      print(f"| {region} | {scaly:.1f} | {d:.1f} | {st:.1f} | {bf:.1f} |")
    for j, label in ((0, "**factor_kkt**"), (1, "**kkt_solve**")):
      print(f"| {label} | **{tot['s'][j]:.1f}** | **{tot['d'][j]:.1f}** | **{tot['st'][j]:.1f}** | **{tot['bf'][j]:.1f}** |")
    hot = {kk.split("_")[0]: v for kk, v in met["hot_us"].items()}
    print(f"\nScaly measured directly: factor_kkt {hot['factor']:.1f} µs hot, kkt_solve {hot['kkt']:.1f} µs hot.")
    print(f"\n## M = {m}: whole solve\n")
    print("| | Scaly (PIQP) | QOCOGEN | QOCO library |")
    print("|---|--:|--:|--:|")
    print(f"| solve | {t:.0f} µs | {q['solve_us']:.0f} µs | {q['qoco_us']:.0f} µs |")
    print(f"| iterations | {met['iters']:.0f} | {q['iters']} | {q['iters']} |")
    print(f"| per iteration | {t / met['iters']:.0f} µs | {q['solve_us'] / q['iters']:.0f} µs | {q['qoco_us'] / q['iters']:.0f} µs |")
    print(f"| factorizations | {nf:.0f} × {tot['s'][0]:.1f} µs | {q['iters']} × {q['factor']:.1f} µs | |")
    print(f"| KKT solves | {ns:.0f} × {tot['s'][1]:.1f} µs | {2 * q['iters']} × {q['kkt_solve']:.1f} µs | |")
    kkt_s = nf * tot["s"][0] + ns * tot["s"][1]
    kkt_q = q["factor_total"] + q["solve_total"]
    print(f"| KKT total | {kkt_s:.0f} µs ({kkt_s / t:.0%}) | {kkt_q:.0f} µs ({kkt_q / q['solve_us']:.0%}) | |")
    print(f"| rest of the IPM | {t - kkt_s:.0f} µs | {q['solve_us'] - kkt_q:.0f} µs | |")
    print(f"| workspace | {met['workspace_bytes']} B | | |")


if __name__ == "__main__":
  main()
