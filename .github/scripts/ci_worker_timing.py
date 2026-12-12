"""Temporary worker and compiler timings for the Linux scheduling experiment."""

from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import pytest

if sys.platform == "linux":
  import resource


def _record(event: str, **fields: object) -> None:
  worker = os.environ.get("PYTEST_XDIST_WORKER", "serial")
  path = Path(os.environ["SCALY_CI_TIMING"]) / f"{worker}.jsonl"
  with path.open("a") as file:
    file.write(json.dumps({"event": event, "time": time.monotonic(), **fields}) + "\n")


def _child_cpu() -> float:
  if sys.platform == "linux":
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime
  return 0.0


def _timed_run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
  if "-shared" not in command or not (sources := [Path(arg) for arg in command if arg.endswith(".c") and Path(arg).is_absolute()]):
    return _run(command, **kwargs)
  start, cpu = time.monotonic(), _child_cpu()
  result = _run(command, **kwargs)
  elapsed, child_cpu = time.monotonic() - start, _child_cpu() - cpu
  source = sources[0].read_bytes()
  digest = sha256(source).hexdigest()
  Path(os.environ["SCALY_CI_TIMING"], digest + ".c").write_bytes(source)
  _record("compile", elapsed=elapsed, child_cpu=child_cpu, source=digest, bytes=len(source), command=shlex.join(command))
  return result


_run = subprocess.run


def pytest_sessionstart() -> None:
  _record("session-start")


def pytest_sessionfinish() -> None:
  _record("session-end")


def pytest_collection_finish(session: pytest.Session) -> None:
  ids = sorted(item.nodeid for item in session.items)
  _record("collection", count=len(ids), digest=sha256("\n".join(ids).encode()).hexdigest())


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item):
  start, cpu, child_cpu = time.monotonic(), time.process_time(), _child_cpu()
  with pytest.MonkeyPatch.context() as patch:
    if "test_factors_and_solves_match_scipy[banded-" in item.nodeid:
      patch.setattr(subprocess, "run", _timed_run)
    result = yield
  _record("test", nodeid=item.nodeid, start=start, cpu=time.process_time() - cpu, child_cpu=_child_cpu() - child_cpu)
  return result


def _summarize(root: Path) -> None:
  workers = {path.stem: [json.loads(line) for line in path.read_text().splitlines()] for path in sorted(root.glob("*.jsonl"))}
  origin = min(event["time"] for events in workers.values() for event in events if event["event"] == "session-start")
  end = max(event["time"] for events in workers.values() for event in events if event["event"] == "session-end")
  tests = sorted(
    [(row["time"], worker, row) for worker, events in workers.items() for row in events if row["event"] == "test"],
    key=lambda item: item[0],
  )
  tail = tests[int(0.95 * len(tests)) - 1][0] if tests else end
  print(f"Session {end - origin:.2f}s, {len(tests)} tests, final 5% after {tail - origin:.2f}s")
  for worker, events in workers.items():
    worker_tests = [row for row in events if row["event"] == "test"]
    if not worker_tests:
      continue
    last = worker_tests[-1]["time"]
    busy = sum(row["time"] - row["start"] for row in worker_tests)
    tail_busy = sum(max(0, row["time"] - max(row["start"], tail)) for row in worker_tests)
    print(
      f"{worker}: {len(worker_tests)} tests, {busy:.2f}s running, finished at {last - origin:.2f}s, "
      f"{end - last:.2f}s after last test, {tail_busy:.2f}/{end - tail:.2f}s busy in final 5%"
    )
    for row in events:
      if row["event"] == "collection":
        print(f"  collected {row['count']} ({row['digest']})")
      if row["event"] == "compile":
        print(f"  compile wall={row['elapsed']:.2f}s cpu={row['child_cpu']:.2f}s bytes={row['bytes']} {row['command']}")
  slowest = sorted(tests, key=lambda entry: entry[0] - entry[2]["start"], reverse=True)[:25]
  selected = defaultdict(int)
  for _, _, row in tests:
    selected[row["nodeid"]] += 1
  print(f"Executed node IDs SHA-256 {sha256(json.dumps(sorted(selected.items())).encode()).hexdigest()}")
  for stop, worker, row in slowest:
    print(
      f"{worker} {row['start'] - origin:8.2f}–{stop - origin:8.2f}s "
      f"wall={stop - row['start']:7.2f}s cpu={row['cpu']:7.2f}s child_cpu={row['child_cpu']:7.2f}s {row['nodeid']}"
    )


if __name__ == "__main__":
  _summarize(Path(sys.argv[1]))
