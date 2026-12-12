"""Summarize the worker timelines recorded by worker_timing.py: python summarize.py runs/*"""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

for argument in sys.argv[1:]:
  root = Path(argument)
  workers = {path.name.split(".")[0]: [json.loads(line) for line in gzip.open(path, "rt")] for path in sorted(root.glob("*.jsonl.gz"))}
  events = [event for rows in workers.values() for event in rows]
  origin = min(event["time"] for event in events if event["event"] == "session-start")
  end = max(event["time"] for event in events if event["event"] == "session-end")
  tests = [(worker, row) for worker, rows in workers.items() for row in rows if row["event"] == "test"]
  workers = {worker: rows for worker, rows in workers.items() if any(row["event"] in ("test", "compile") for row in rows)}
  busy = sum(row["time"] - row["start"] for _, row in tests)
  executed = Counter(row["nodeid"] for _, row in tests)
  print(f"\n{root.name}: {end - origin:.1f} s, {len(tests)} tests, {busy:.0f} s inside tests, {busy / (len(workers) * (end - origin)):.0%} of worker time busy")
  print(f"  executed node IDs {sha256(json.dumps(sorted(executed.items())).encode()).hexdigest()[:12]}")
  for worker, rows in workers.items():
    own = [row for row in rows if row["event"] == "test"]
    print(f"  {worker}: {len(own)} tests, {sum(row['time'] - row['start'] for row in own):.0f} s in tests, idle for the last {end - own[-1]['time']:.0f} s")
  for worker, rows in workers.items():
    for row in rows:
      if row["event"] == "compile":
        print(f"  {worker} banded compile {row['elapsed']:.1f} s wall, {row['child_cpu']:.1f} s CPU, {row['command'].split(' -fPIC')[0]}")
  active, previous, histogram = 0, min(row["start"] for _, row in tests), Counter()
  changes = Counter()
  for _, row in tests:
    changes[row["start"]] += 1
    changes[row["time"]] -= 1
  for at, change in sorted(changes.items()):
    histogram[active] += at - previous
    previous, active = at, active + change
  print("  wall time with n workers inside a test: " + ", ".join(f"{n}: {histogram[n]:.0f} s" for n in sorted(histogram)))
