"""Compare every output file of a local batch across its two variants for each sample; print the native time ratio and the harness's stack bytes. usage: native_equal.py BATCH..."""
import json, pathlib, statistics, sys
from hashlib import sha256
S = pathlib.Path(__file__).resolve().parents[2]
for b in sys.argv[1:]:
  p = S / "batches" / b / "payload"; role = {l.split("\t")[0]: l.split("\t")[2] for l in (p / "manifest.tsv").read_text().splitlines()}; h, t, k = {}, {}, {}
  for r in sorted((p / "results").iterdir()):
    j = json.loads((r / "result.json").read_text()); s = j["sample"]; a = j["stack_bytes"]; v = role[r.name]
    h.setdefault(s, set()).add(sha256((r / "output.bin").read_bytes()).hexdigest()[:12]); t.setdefault((v, s), []).append(statistics.median(j["ns"])); k[v] = max(k.get(v, 0), a)
  c, o = "candidate", "baseline"
  print(f"{b:26s} equal {all(len(x) == 1 for x in h.values())} native ratio {statistics.mean(min(t[c, s]) / min(t[o, s]) for s in h):.3f} stack {k[o]} -> {k[c]}")
