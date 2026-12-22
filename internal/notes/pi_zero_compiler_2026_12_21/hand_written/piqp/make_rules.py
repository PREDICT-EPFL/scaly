"""Apply only the two mechanical rewrites (non-overlapping parameters, one test for loop-invariant selects) to the compiler's own output, to price them as compiler rules.
usage: python3 make_rules.py NAME CELL(quad|masses|tiny) PARENT UNSWITCH(0/1) RESTRICT(0/1)"""
import hashlib, json, shutil, sys
from make import STUDY, restrict, unswitch
name, cell, parent, un, re_ = sys.argv[1:]
d = next(p for p in (STUDY / "generated" / parent).rglob("meta.json") if {"quad": "quadcopter", "masses": "oscillating", "tiny": "tiny"}[cell] in str(p)).parent
out = STUDY / "generated" / name / d.relative_to(STUDY / "generated" / parent)
if out.exists(): shutil.rmtree(out)
out.parent.mkdir(parents=True, exist_ok=True); shutil.copytree(d, out); m = json.loads((out / "meta.json").read_text()); f = out / m["source"]; t = f.read_text()
if int(un): t = unswitch(t)
if int(re_): t = restrict(t)
f.write_text(t); m["source_sha256"] = hashlib.sha256(t.encode()).hexdigest(); m["source_bytes"] = len(t.encode()); m["source_lines"] = len(t.splitlines()); (out / "meta.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
