"""Generate, check and time one set of cells for several compiler checkouts ("arms"), on this Mac and on the Radxa.

  bench.py gen ARM CHECKOUT [CELL|SET ...] [--env K=V ...] [--jobs N] [--force]
  bench.py time mac|radxa REF ARM [ARM ...] [--cells CELL|SET ...] [--rounds N] [--out NAME] [--cpu a55|a53]
  bench.py table REF ARM [ARM ...] [--cells ...]        sizes, stack, generation time (no timing needed)
  bench.py report NAME                                   ratios of a timing run

Every arm uses this worktree's Python environment with the checkout's src first on the path. Inputs are frozen by the first
arm that generates a cell and shared by all. Each arm's output is checked against the case's own reference and compared
with the outputs of the arm "main" bit by bit. Held-out cells need --unlock.
"""
import argparse, fcntl, json, math, os, random, shlex, shutil, statistics, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRATCH = Path(os.environ.get("REBUILD_BENCH", HERE))  # where arms, inputs and runs go
SETS = {
  "quick": ["tinympc_safety_filter/solve/scaly:20", "tinympc_random/solve/scaly:6,10", "oscillating_masses/solve/scaly_multistage:10",
            "quadcopter_tracking/solve/scaly_multistage:10", "shot_nipm/solve/scaly:20", "cholesky/factor/scaly:16", "race_cars/hess/scaly:10",
            "npmpc/hess/scaly:6", "chain/hess/scaly:5", "micro_tile/product/scaly:32", "micro_triple/scalar/scaly:12", "micro_gram/product/scaly:24", "unbumpercars/hess/scaly:3"],
  "full": ["tinympc_safety_filter/solve/scaly:10,20,30", "tinympc_random/solve/scaly:6,10", "oscillating_masses/solve:3,10,20",
           "quadcopter_tracking/solve/scaly_multistage:10", "shot_nipm/solve/scaly:20", "cholesky/factor/scaly:4,16,32",
           "race_cars/hess/scaly:10", "race_cars/jac/scaly:10", "npmpc/hess/scaly:6,12", "npmpc/jac/scaly:6,12", "npmpc_decoder/hess/scaly:64",
           "npmpc_decoder/jac/scaly:64", "chain/hess/scaly:5", "chain/jac/scaly:5", "unbumpercars/hess/scaly:3", "micro_tile:32", "micro_panel:8", "micro_triple:12",
           "micro_outer:5", "micro_gram:24"],
  "dense": ["dense_*/product/scaly"],
  "stages": ["stages_distances/*/scaly:20", "stages_ellipsoids/*/scaly:20", "product/*/scaly:1,2,3"],
  "rest": ["tinympc_safety_filter/solve/scaly:10,30", "oscillating_masses/solve/scaly_dense:3,10,20", "oscillating_masses/solve/scaly_sparse:3,10,20",
           "oscillating_masses/solve/scaly_multistage:3,20", "cholesky/factor/scaly:4,32", "race_cars/jac/scaly:10", "npmpc/hess/scaly:12", "npmpc/jac/scaly:6,12",
           "npmpc_decoder/hess/scaly:64", "npmpc_decoder/jac/scaly:64", "chain/jac/scaly:5", "unbumpercars/hess/scaly:3", "micro_panel:8", "micro_triple/product/scaly:12",
           "micro_outer:5"],  # full without quick
  "heldout": ["piqp_random_mpc/solve/scaly_multistage:4", "tinympc_random/solve/scaly:15", "unbumpercars/hess/scaly:2,4", "chain/hess/scaly:3,9",
              "chain/jac/scaly:3,9", "race_cars/hess/scaly:5,25", "race_cars/jac/scaly:5,25", "shot_nipm/solve/scaly:21"],
}
MODULES = ["micro", "stages", "dense", "shot_nipm", "oscillating_masses", "piqp_random_mpc", "quadcopter_tracking", "tinympc_random", "tinympc_safety_filter", "cholesky",
           "chain", "race_cars", "npmpc", "unbumpercars"]
ZIG = ["zig", "cc", "-target", "aarch64-linux-musl"]
TARGETS = {
  "gcc": (["gcc", "-DNDEBUG", "-march=native"], []),
  "clang": (["clang", "-DNDEBUG", "-march=native", *(["-mno-gather"] if os.uname().machine == "x86_64" else [])], []),
}
SSH, REMOTE = [], ""


def expand(selectors):
  out = []
  for s in selectors:
    for item in SETS.get(s, [s]):
      name, _, sizes = item.partition(":")
      if "scaly" not in name.split("/")[-1]: name += "/*"
      for size in (sizes.split(",") if sizes else ["*"]): out.append((name, size))
  return list(dict.fromkeys(out))


def cells_in(arm, selectors):
  from fnmatch import fnmatchcase
  root = SCRATCH / "arms" / arm
  found = sorted(p.parent for p in root.rglob("meta.json"))
  wanted = expand(selectors)
  return [str(p.relative_to(root)) for p in found if any(fnmatchcase(str(p.relative_to(root).parent), n) and s in ("*", p.name) for n, s in wanted)]


def load_cases():
  import importlib, benchmarks.problems
  benchmarks.problems.__path__ = [str(HERE / "problems"), *benchmarks.problems.__path__]
  cases = {}
  for m in MODULES:
    for case in importlib.import_module(f"benchmarks.problems.{m}").CASES: cases[case.name] = case
  return cases


def list_cells(selectors):
  from fnmatch import fnmatchcase
  cases, out = load_cases(), []
  for name, size in expand(selectors):
    hits = [c for c in cases if fnmatchcase(c, name) and c.split("/")[-1].startswith("scaly")]
    if not hits: raise SystemExit(f"no case matches {name}")
    for hit in hits: out += [f"{hit}/{s}" for s in (cases[hit].sizes if size == "*" else [size])]
  return list(dict.fromkeys(out))


def one(arm, cell, targets):
  """Runs in the checkout's own process: build, render, freeze inputs, compile, run natively, check."""
  import numpy as np, resource
  sys.path.insert(0, str(HERE))
  import study_artifacts as sa
  from scaly.codegen.abi import c_ident
  from scaly.codegen.aot import render_c_module
  from scaly.function.model import as_concrete
  name, size = cell.rsplit("/", 1); size = int(size)
  case = load_cases()[name]
  out = SCRATCH / "arms" / arm / cell; shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
  t0 = time.process_time(); fun = as_concrete(case.build(size)); t1 = time.process_time()
  import scaly.codegen.jit as jit
  from scaly.codegen import toolchain as tc
  def native(t):
    """The C and the flags our JIT would use with this compiler on this machine, at -O3."""
    os.environ["CC"] = t  # the vector width depends on whether this compiler gets AVX-512 right
    recipe = jit._host_recipe((t,)); more = [f for g in (tc.no_gather_flags, tc.no_slp_flags, tc.no_if_convert_flags) for f in g((t,))]
    return jit._render_native(fun, (t,)), [t, *jit.compile_flags(recipe), *more, *tc.vector_libm_flags((t,), recipe.vector_libm), "-O3", "-DNDEBUG"], list(recipe.link_flags)
  mod, _, _ = native(targets[0]); t2 = time.process_time()
  (out / mod.source_name).write_text(mod.source); (out / mod.header_name).write_text(mod.header)
  inputs, outputs = sa.benchmark_signature(fun)
  frozen = SCRATCH / "inputs" / cell; frozen.mkdir(parents=True, exist_ok=True)
  sample = case.sample(size, fun)
  leaves = [dict(name=n, **sa.leaf(t)) for n, t, _ in inputs]
  with open(frozen / "lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not (frozen / "samples.json").exists():
      from benchmarks.harness.cell import write_inputs
      paths, digests = write_inputs(frozen, inputs, sample.inputs)
      sa.write_json(frozen / "samples.json", dict(leaves=leaves, samples=[dict(files=[p.name for p in f], sha256=d) for f, d in zip(paths, digests)]))
  shared = sa.read_json(frozen / "samples.json")
  if shared["leaves"] != leaves: raise SystemExit(f"{cell}: input leaves differ from the frozen ones")
  meta = dict(cell=cell, symbol=c_ident(fun.name), source=mod.source_name, header=mod.header_name, inputs=leaves, outputs=[sa.leaf(t) for t, _ in outputs],
              samples=shared["samples"], workspace=mod.workspace_size, frame=mod.frame_bytes, source_bytes=len(mod.source), source_lines=mod.source.count("\n"),
              build_s=t1 - t0, render_s=t2 - t1, rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
  shutil.copy2(HERE / "harness.c", out); (out / "cell.h").write_text(sa.harness_header(meta))
  for t in targets:
    here, flags, link = native(t); (out / here.source_name).write_text(here.source); (out / here.header_name).write_text(here.header); meta[f"flags_{t}"] = flags
    spent = lambda: sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]); t0 = spent()  # CPU time; zig caches objects, so only the Mac's is a measurement
    subprocess.run([*flags, "-w", "-c", mod.source_name, "-o", f"kernel-{t}.o"], cwd=out, check=True)
    meta[f"cc_{t}_s"] = spent() - t0
    harness(out, t, link)
    if False: meta[f"elf_{t}"] = sa.elf(out / f"kernel-{t}.o", executable=False, names={f"{meta['symbol']}_abi"})["sections"]
  from benchmarks.harness.cell import read_outputs
  from types import SimpleNamespace
  meta["stack"], meta["same_bytes"], meta["check"] = [], [], []
  for i in range(len(meta["samples"])):
    for t in targets:
      r = subprocess.run([str(out / f"run-{t}"), str(i), "0", "0", str(out / f"out-{t}-{i}.bin")], cwd=frozen, capture_output=True, text=True, timeout=120)
      if r.returncode: meta["check"].append(f"{t} run failed: {r.returncode} {r.stderr[-300:]}"); continue
      meta["stack"].append(json.loads(r.stdout)["stack_bytes"])
      try: sample.check(i, read_outputs(out / f"out-{t}-{i}.bin", SimpleNamespace(outputs=outputs))); meta["check"].append("ok")
      except Exception as e: meta["check"].append(f"{t} {type(e).__name__}: {str(e)[:400]}")
  sa.write_json(out / "meta.json", meta)


def harness(out, t, link):
  cc, _ = TARGETS[t]
  subprocess.run([*cc, "-O3", "-fno-math-errno", "-std=gnu11", "-w", "-pthread", "-c", "harness.c", "-o", f"harness-{t}.o"], cwd=out, check=True)
  subprocess.run([*cc, *link, f"kernel-{t}.o", f"harness-{t}.o", "-pthread", "-lm", "-o", f"run-{t}"], cwd=out, check=True)
  (out / f"harness-{t}.o").unlink()


def relink(args):
  """Rebuild the harness of existing arms after harness.c changed."""
  def work(d): shutil.copy2(HERE / "harness.c", d); [harness(d, t) for t in TARGETS if (d / f"kernel-{t}.o").exists()]
  dirs = [p.parent for a in args.arms for p in (SCRATCH / "arms" / a).rglob("meta.json")]
  with ThreadPoolExecutor(args.jobs) as pool: list(pool.map(work, dirs))
  print(f"relinked {len(dirs)} cells")


def gen(args):
  checkout = Path(args.checkout).resolve()
  env = os.environ | {"PYTHONPATH": f"{checkout / 'src'}:{checkout}", "PYTHONDONTWRITEBYTECODE": "1"} | dict(e.split("=", 1) for e in args.env)
  run = lambda *a, **k: subprocess.run([sys.executable, __file__, *a], cwd=checkout, env=env, capture_output=True, text=True, **k)
  listed = run("_list", *(args.cells or ["quick"]))
  if listed.returncode: raise SystemExit(listed.stderr)
  cells = json.loads(listed.stdout.splitlines()[-1])
  if not args.force: cells = [c for c in cells if not (SCRATCH / "arms" / args.arm / c / "meta.json").exists()]
  head = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=checkout, capture_output=True, text=True).stdout.strip()
  failed = 0
  def work(cell):
    r = run("_one", args.arm, cell, ",".join(args.targets), timeout=3600)
    p = SCRATCH / "arms" / args.arm / cell / "meta.json"
    if r.returncode or not p.exists(): return cell, False, "FAILED " + (r.stderr.strip().splitlines() or ["?"])[-1][:300]
    m = json.loads(p.read_text()); bad = [c for c in m["check"] if c != "ok"]
    return cell, not bad, (("WRONG " + bad[0][:300]) if bad else "ok") + f"  gen {m['build_s'] + m['render_s']:.1f}s  same bytes {sum(m['same_bytes'])}/{len(m['same_bytes'])}"
  with ThreadPoolExecutor(args.jobs) as pool:
    for cell, ok, text in pool.map(work, cells): failed += not ok; print(f"{args.arm} {cell}: {text}", flush=True)
  (SCRATCH / "arms" / args.arm / "arm.json").write_text(json.dumps(dict(checkout=str(checkout), revision=head, env=args.env)))
  sys.exit(bool(failed))


def timing(args):
  arms = [args.ref, *args.arms]; selectors = args.cells or ["quick"]
  cells = [c for c in cells_in(args.ref, selectors) if all((SCRATCH / "arms" / a / c / "meta.json").exists() for a in arms)]
  machine, target = args.machine, args.cpu
  if args.changed:
    text = lambda a, c: (lambda d: (d / json.loads((d / "meta.json").read_text())["source"]).read_text())(SCRATCH / "arms" / a / c)
    cells = [c for c in cells if any(text(a, c) != text(args.changed, c) for a in arms if a not in (args.ref, "again"))]
  name = args.out or f"{machine}-{'-'.join(arms)}-{time.strftime('%m%d-%H%M%S')}"
  rows, rng = [], random.Random(1)
  for cell in cells:
    for s in range(len(json.loads((SCRATCH / "arms" / args.ref / cell / "meta.json").read_text())["samples"])): rows.append((cell, s))
  schedule = []
  for r in range(args.rounds):
    rng.shuffle(rows)
    for cell, s in rows:
      order = arms[:]; rng.shuffle(order); schedule += [(cell, s, a, r) for a in order]
  runs = SCRATCH / "runs"; runs.mkdir(exist_ok=True); log = runs / f"{name}.jsonl"
  lock = open(f"/tmp/scaly-rebuild-timing-{args.machine}.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX)
  print(f"{len(schedule)} blocks over {len(cells)} cells -> {log}", flush=True)
  if machine == "mac":
    with log.open("w") as f:
      for cell, s, a, r in schedule:
        p = subprocess.run([str(SCRATCH / "arms" / a / cell / f"run-{target}"), str(s), str(args.warm or 40), str(args.calls or 200)], cwd=SCRATCH / "inputs" / cell, capture_output=True, text=True, env=os.environ | {"ROSETTA_ADVERTISE_AVX": "1"})
        rec = json.loads(p.stdout) if p.returncode == 0 else dict(error=p.stderr); ns = [t / rec["repeat"] for t in rec.pop("ns", [])] or [0]
        f.write(json.dumps(rec | dict(cell=cell, sample=s, arm=a, round=r, median=statistics.median(ns), min=min(ns))) + "\n")
  else:
    with tempfile.TemporaryDirectory() as tmp:
      stage = Path(tmp) / name; stage.mkdir()
      for cell in cells:
        d = stage / cell; d.mkdir(parents=True)
        for f in (SCRATCH / "inputs" / cell).glob("*.bin"): os.link(f, d / f.name) if os.stat(f).st_dev == os.stat(d).st_dev else shutil.copy2(f, d)
        for a in arms: shutil.copy2(SCRATCH / "arms" / a / cell / f"run-{target}", d / f"run-{a}")
      (stage / "schedule").write_text("".join(f"{c} {s} {a} {r} {args.warm or 100} {args.calls or 24}\n" for c, s, a, r in schedule))
      shutil.copy2(HERE / "board_run.sh", stage)
      tar = subprocess.Popen(["tar", "--no-xattrs", "-C", tmp, "-cf", "-", name], stdout=subprocess.PIPE, env=os.environ | {"COPYFILE_DISABLE": "1"})
      subprocess.run([*SSH, f"mkdir -p {REMOTE} && cd {REMOTE} && tar xmf - 2>/dev/null"], stdin=tar.stdout, check=True)
    subprocess.run([*SSH, f"cd {REMOTE}/{name} && setsid nohup sh board_run.sh > log 2>&1 < /dev/null & sleep 1; echo started"], check=True)
    while True:
      time.sleep(2)
      p = subprocess.run([*SSH, f"cd {REMOTE}/{name} && cat done 2>/dev/null; wc -l < out.txt; tail -1 temps"], capture_output=True, text=True)
      if p.returncode == 0 and p.stdout.startswith("finished"): print(p.stdout, flush=True); break
    text = subprocess.run([*SSH, f"cat {REMOTE}/{name}/out.txt"], capture_output=True, text=True, check=True).stdout
    with log.open("w") as f:
      for (cell, s, a, r), line in zip(schedule, text.splitlines(), strict=True):
        try: rec = json.loads(line)
        except ValueError: rec = dict(error=line)
        ns = [t / rec["repeat"] for t in rec.pop("ns", [])] or [0]
        f.write(json.dumps(rec | dict(cell=cell, sample=s, arm=a, round=r, median=statistics.median(ns), min=min(ns))) + "\n")
    subprocess.run([*SSH, f"cd {REMOTE} && find {name} -name 'run-*' -delete"], check=False)
  report(argparse.Namespace(name=name, ref=args.ref, by_sample=False))


def gmean(x): return math.exp(sum(map(math.log, x)) / len(x))


def report(args):
  recs = [json.loads(l) for l in (SCRATCH / "runs" / f"{args.name}.jsonl").read_text().splitlines()]
  errors = [r for r in recs if "error" in r]
  for e in errors[:5]: print("ERROR", e["cell"], e["arm"], e["error"][:200])
  arms = list(dict.fromkeys(r["arm"] for r in recs)); ref = args.ref or min(arms, key=lambda a: a != "main"); arms = [ref] + [a for a in arms if a != ref]
  data = {}
  for r in recs:
    if "error" not in r: data.setdefault((r["cell"], r["sample"]), {}).setdefault(r["arm"], []).append(r)
  cells = list(dict.fromkeys(sorted(c for c, _ in data)))
  board = any(sum(r.get("events", [0])) for r in recs)
  print(f"{'time relative to ' + ref + ' (below 1 is faster)':52s} {ref + ' us':>12s} " + " ".join(f"{a[:16]:>16s} {'spread':>6s}" + (f" {'instr':>6s} {'L1miss':>6s}" if board else "") + " same" for a in arms[1:]))
  fam = {}
  for cell in cells:
    samples = [s for c, s in data if c == cell and len(data[c, s]) == len(arms)]
    if not samples: continue
    med = lambda s, a: statistics.median(r["median"] for r in data[cell, s][a])
    line = f"{cell:52s} {gmean([med(s, ref) for s in samples]) / 1000:12.3f} "
    for a in arms[1:]:
      ratios = [med(s, a) / med(s, ref) for s in samples]; g = gmean(ratios); fam.setdefault(a, {}).setdefault(cell.split("/")[0], []).append(g)
      spread = max(statistics.pstdev([r["median"] for r in data[cell, s][a]]) / med(s, a) for s in samples)
      same = all({r["hash"] for r in data[cell, s][a]} == {r["hash"] for r in data[cell, s][ref]} for s in samples)
      line += f"{g:16.3f} {100 * spread:5.1f}%"
      if board:
        ev = lambda i: gmean([(data[cell, s][a][0]["events"][i] + 1) / (data[cell, s][ref][0]["events"][i] + 1) for s in samples])
        line += f" {ev(0):6.3f} {ev(2):6.2f}"
      line += f" {'yes' if same else 'NO':>4s} "
    print(line)
  for a in arms[1:]:
    f = {k: gmean(v) for k, v in fam[a].items()}
    print(f"\n{a}: families, each weighted once: {gmean(list(f.values())):.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in f.items()))


def table(args):
  arms = [args.ref, *args.arms]; cells = cells_in(args.ref, args.cells or ["quick"])
  keys = [("gen s", lambda m: m["build_s"] + m["render_s"]), ("cc s", lambda m: m["cc_mac_s"]), ("C bytes", lambda m: m["source_bytes"]), ("text", lambda m: 0),
          ("stack", lambda m: max(m["stack"] or [0])), ("workspace", lambda m: m["workspace"]), ("stack+ws", lambda m: max(m["stack"] or [0]) + m["workspace"])]
  print(f"{'cell':52s} arm              " + " ".join(f"{k:>10s}" for k, _ in keys) + "  same check")
  total = {a: [[] for _ in keys] for a in arms}
  for cell in cells:
    for a in arms:
      p = SCRATCH / "arms" / a / cell / "meta.json"
      if not p.exists(): print(f"{cell:52s} {a:16s} missing"); continue
      m = json.loads(p.read_text()); v = [f(m) for _, f in keys]; ref = json.loads((SCRATCH / "arms" / arms[0] / cell / "meta.json").read_text())
      for i, (_, f) in enumerate(keys): total[a][i].append((v[i] + 1e-3) / (f(ref) + 1e-3)) if f(ref) else None
      print(f"{cell:52s} {a:16s} " + " ".join(f"{x:10.2f}" if isinstance(x, float) else f"{x:10d}" for x in v) + f"  {sum(m['same_bytes'])}/{len(m['same_bytes'])} " + ("ok" if all(c == 'ok' for c in m['check']) else "WRONG"))
  for a in arms: print(f"{'geometric mean against ' + arms[0]:52s} {a:16s} " + " ".join(f"{gmean(x):10.3f}" if x else f"{'-':>10s}" for x in total[a]))


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = p.add_subparsers(dest="cmd", required=True)
  g = sub.add_parser("gen"); g.add_argument("arm"); g.add_argument("checkout"); g.add_argument("cells", nargs="*"); g.add_argument("--env", action="append", default=[]); g.add_argument("--jobs", type=int, default=6)
  g.add_argument("--force", action="store_true"); g.add_argument("--targets", type=lambda s: s.split(","), default=["gcc", "clang"]); g.add_argument("--unlock", action="store_true")
  t = sub.add_parser("time"); t.add_argument("machine", choices=("mac", "radxa")); t.add_argument("ref"); t.add_argument("arms", nargs="+"); t.add_argument("--cells", nargs="+"); t.add_argument("--rounds", type=int, default=3)
  t.add_argument("--out"); t.add_argument("--cpu", default="a55"); t.add_argument("--warm", type=int); t.add_argument("--calls", type=int); t.add_argument("--unlock", action="store_true"); t.add_argument("--changed")
  b = sub.add_parser("table"); b.add_argument("ref"); b.add_argument("arms", nargs="*"); b.add_argument("--cells", nargs="+"); b.add_argument("--unlock", action="store_true")
  l = sub.add_parser("relink"); l.add_argument("arms", nargs="+"); l.add_argument("--jobs", type=int, default=8)
  r = sub.add_parser("report"); r.add_argument("name"); r.add_argument("--ref")
  if len(sys.argv) > 1 and sys.argv[1] == "_list": print(json.dumps(list_cells(sys.argv[2:]))); return
  if len(sys.argv) > 1 and sys.argv[1] == "_one": one(sys.argv[2], sys.argv[3], sys.argv[4].split(",")); return
  args = p.parse_args()
  if "heldout" in (getattr(args, "cells", None) or []) and not args.unlock: raise SystemExit("the held-out cells are locked until the end")
  {"gen": gen, "relink": relink, "time": timing, "table": table, "report": report}[args.cmd](args)


if __name__ == "__main__": main()
