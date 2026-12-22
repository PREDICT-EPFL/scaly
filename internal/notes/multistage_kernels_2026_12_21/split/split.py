"""Tables of the multistage study's phase split on rpi0: Scaly (after and before changes 1 and 2), PIQP C++ and QOCOGEN.

    uv run split.py  ->  RESULTS/split.md and RESULTS/split.json

Phases, in µs per solve:
- assembly: the KKT values from the new scalings (Scaly: factor_kkt before its stage loop; PIQP:
  update_scalings_and_factor minus factor_kkt; QOCOGEN: compute_WtW, as ldl reads WᵀW in place);
- factor: the block Cholesky (Scaly: the stage loop and last stage; PIQP: factor_kkt) or QOCOGEN's ldl;
- substitutions: forward and backward, those of refinement included (Scaly: the two loops of kkt_solve;
  PIQP: solve_llt_in_place; QOCOGEN: tri_solve);
- rest of the KKT solves: right-hand side, recovery of y and z, refinement residuals (Scaly: the rest of
  kkt_solve; PIQP: MultistageKKT::solve minus solve_llt_in_place; QOCOGEN: kkt_solve and KKT_perm_product);
- rest of the IPM: everything else.
Scaly and QOCOGEN are split by perf samples (shares of the solve's cycles times the median solve time);
PIQP by timers in its source (lat_timer.h), whose total is within 1% of the build without them.
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RESULTS = Path(os.environ.get("RESULTS", ROOT / "benchmarks" / "results" / "multistage_split_2026_12_22"))
HERE = RESULTS
CASES = [(m, t) for m in (2, 4) for t in (10, 20, 76, 116)]
PH = ["assembly", "factor", "substitutions", "rest of KKT solves", "rest of IPM"]
SCALY = {
  "factor: assemble the KKT blocks": "assembly",
  "factor: stage Cholesky loop": "factor",
  "factor: last stage": "factor",
  "kkt_solve: forward and last-stage substitutions": "substitutions",
  "kkt_solve: backward substitution": "substitutions",
  "kkt_solve: right-hand side": "rest of KKT solves",
  "kkt_solve: recover y and z, and the rest": "rest of KKT solves",
}
QOCO = {"compute_WtW": "assembly", "ldl": "factor", "tri_solve": "substitutions", "kkt_solve": "rest of KKT solves", "KKT_perm_product": "rest of KKT solves"}
QOCO_SKIP = {"load_data", "set_default_settings", "main"}


def scaly(tree, m, t):
  v = HERE / "scaly" / tree / f"M{m}_T{t}"
  if not (v / "categories.json").exists():
    return None
  met = json.loads((v / "metrics.json").read_text())
  cat = json.loads((v / "categories.json").read_text())
  total = met["solve_us"]
  ph = dict.fromkeys(PH, 0.0)
  for k, share in cat.items():
    ph[SCALY.get(k, "rest of IPM")] += share * total
  calls = lambda pre: next((x["calls"] for k, x in met["phases"].items() if k.startswith(pre)), 0)  # noqa: E731
  return dict(total=total, iters=int(met["iters"]), phases=ph, factor_calls=calls("factor_kkt"), solve_calls=calls("kkt_solve"),
              gen_s=met["gen_s"], compile_s=met["compile_s"]["solve"] + met["compile_s"]["setup"], solve_c_kb=met["solve_c_bytes"] / 1e3,
              text_kb=(met["sections"]["solve"]["text"] + met["sections"]["setup"]["text"]) / 1e3, workspace_kb=met["workspace_bytes"] / 1e3)


def piqp(m, t):
  f = HERE / "piqpc" / "board" / f"piqpms_M{m}_T{t}.txt"
  if not f.exists():
    return None
  txt = f.read_text()
  timed, plain = (float(x) / 1e3 for x in re.findall(r"solve_ns_median=(\d+)", txt))
  iters = int(re.search(r"iters=(\d+)", txt).group(1))
  lat = {int(k): (float(ns) / 1e3, int(c)) for k, ns, c in re.findall(r"lat=(\d) ns=(\d+) calls=(\d+)", txt)}
  ph = {"assembly": lat[1][0] - lat[2][0], "factor": lat[2][0], "substitutions": lat[4][0], "rest of KKT solves": lat[3][0] - lat[4][0]}
  ph["rest of IPM"] = lat[0][0] - lat[1][0] - lat[3][0]
  return dict(total=plain, timed_total=timed, iters=iters, phases=ph, factor_calls=lat[1][1], solve_calls=lat[3][1], outer_solve_calls=lat[5][1])


def qocogen(m, t, e):
  f = HERE / "qocogen" / "board" / f"qocogen_M{m}_T{t}.txt"
  if not f.exists():
    return None
  txt = f.read_text()
  part = txt.split(f"tol=e{e}")[1].split("tol=e")[0]
  total = float(re.search(r"solve_ns_median=(\d+)", part).group(1)) / 1e3
  iters = int(re.search(r"iters=(\d+)", part).group(1))
  shares = {}
  for pct, kind, sym in re.findall(rf"^perf_e{e}\s+([\d.]+)%\s+\[(.)\]\s+(.+)$", txt, re.M):
    if kind == "." and sym.strip() not in QOCO_SKIP:
      shares[sym.strip()] = shares.get(sym.strip(), 0) + float(pct)
  s = sum(shares.values())
  ph = dict.fromkeys(PH, 0.0)
  for sym, pct in shares.items():
    ph[QOCO.get(sym, "rest of IPM")] += pct / s * total
  gen = json.loads((HERE / "qocogen" / "generated" / f"qocogen_M{m}_T{t}.json").read_text())
  ct = HERE / "qocogen" / "build" / f"qocogen_M{m}_T{t}" / "compile_times.txt"
  comp = {l.split()[0]: float(l.split()[1]) for l in ct.read_text().splitlines()} if ct.exists() else {}
  src = HERE / "qocogen" / "generated" / f"qocogen_M{m}_T{t}"
  kb = sum(p.stat().st_size for p in src.iterdir() if p.suffix in (".c", ".h") and p.name != "runtest.c") / 1e3
  # one ldl per iteration plus the initial one; two KKT solves per iteration plus the initial one
  return dict(total=total, iters=iters, phases=ph, factor_calls=iters + 1, solve_calls=2 * iters + 1, gen_s=gen["gen_s"],
              compile_s=sum(comp.values()) if comp else None, compile_max_s=max(comp.values()) if comp else None, src_kb=kb)


def main():
  out, md = {}, []
  for m, t in CASES:
    row = {"after": scaly("after", m, t), "before": scaly("before", m, t), "piqp": piqp(m, t), "qocogen_e7": qocogen(m, t, 7), "qocogen_e6": qocogen(m, t, 6)}
    out[f"M{m}_T{t}"] = row
  (HERE / "split.json").write_text(json.dumps(out, indent=1))

  md.append("## Whole solve, rpi0, µs (iterations)\n")
  md.append("| M | T | Scaly before 1+2 | Scaly now | change | PIQP C++ | QOCOGEN 1e-7 | QOCOGEN 1e-6 |")
  md.append("|--:|--:|--:|--:|--:|--:|--:|--:|")
  for m, t in CASES:
    r = out[f"M{m}_T{t}"]
    f = lambda x: f"{x['total']:,.0f} ({x['iters']})" if x else "–"  # noqa: E731
    ch = f"{100 * (r['after']['total'] / r['before']['total'] - 1):+.1f}%" if r["after"] and r["before"] else "–"
    md.append(f"| {m} | {t} | {f(r['before'])} | {f(r['after'])} | {ch} | {f(r['piqp'])} | {f(r['qocogen_e7'])} | {f(r['qocogen_e6'])} |")

  md.append("\n## Phases, µs per iteration (per solve divided by iterations)\n")
  md.append("| M | T | Solver | Assembly | Factor | Substitutions | Rest of KKT solves | Rest of IPM | Total |")
  md.append("|--:|--:|---|--:|--:|--:|--:|--:|--:|")
  for m, t in CASES:
    r = out[f"M{m}_T{t}"]
    for key, label in (("before", "Scaly before 1+2"), ("after", "Scaly now"), ("piqp", "PIQP C++"), ("qocogen_e7", "QOCOGEN 1e-7")):
      x = r[key]
      if not x:
        continue
      it = x["iters"]
      md.append(f"| {m} | {t} | {label} | " + " | ".join(f"{x['phases'][p] / it:,.1f}" for p in PH) + f" | {x['total'] / it:,.1f} |")

  md.append("\n## Phases, µs per call\n")
  md.append("| M | T | Solver | Factorizations | Assembly + factor per call | KKT solves | Substitutions per solve | Rest per KKT solve |")
  md.append("|--:|--:|---|--:|--:|--:|--:|--:|")
  for m, t in CASES:
    r = out[f"M{m}_T{t}"]
    for key, label in (("before", "Scaly before 1+2"), ("after", "Scaly now"), ("piqp", "PIQP C++"), ("qocogen_e7", "QOCOGEN 1e-7")):
      x = r[key]
      if not x:
        continue
      p = x["phases"]
      md.append(f"| {m} | {t} | {label} | {x['factor_calls']} | {(p['assembly'] + p['factor']) / x['factor_calls']:,.1f} | {x['solve_calls']} | "
                f"{p['substitutions'] / x['solve_calls']:,.1f} | {p['rest of KKT solves'] / x['solve_calls']:,.1f} |")

  md.append("\n## Generated code\n")
  md.append("| M | T | Scaly now: gen (s) | compile (s) | solve.c (kB) | text (kB) | workspace (kB) | before 1+2: solve.c (kB) | text (kB) | QOCOGEN: gen (s) | compile (s) | source (kB) |")
  md.append("|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
  for m, t in CASES:
    r = out[f"M{m}_T{t}"]
    a, b, q = r["after"], r["before"], r["qocogen_e7"]
    sa = f"{a['gen_s']:.0f} | {a['compile_s']:.1f} | {a['solve_c_kb']:.0f} | {a['text_kb']:.0f} | {a['workspace_kb']:,.0f}" if a else "– | – | – | – | –"
    sb = f"{b['solve_c_kb']:.0f} | {b['text_kb']:.0f}" if b else "– | –"
    sq = f"{q['gen_s']:.0f} | {q['compile_s']:,.0f} | {q['src_kb']:,.0f}" if q and q["compile_s"] else "– | – | –"
    md.append(f"| {m} | {t} | {sa} | {sb} | {sq} |")
  (HERE / "split.md").write_text("\n".join(md) + "\n")
  print("\n".join(md))


if __name__ == "__main__":
  main()
