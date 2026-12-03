"""Collect timings, spread and generated C from a complete scheduling study."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean, median, stdev


def load(path):
  return json.loads(path.read_text())


def save(path, value):
  path.write_text(json.dumps(value, indent=2) + "\n")


def copy_sources(cell, destination):
  destination.mkdir(parents=True, exist_ok=True)
  for pattern in ("*.c", "*.h"):
    for path in cell.glob(pattern):
      shutil.copyfile(path, destination / path.name)


def timing_row(revision, case, compiler, lanes, schedule, times):
  assert len(times) == 5, (revision, case, compiler, lanes, times)
  return {
    "revision": revision,
    "case": case,
    "compiler": compiler,
    "lanes": lanes,
    "schedule": schedule,
    "median_ns": median(times),
    "min_ns": min(times),
    "max_ns": max(times),
    "cv_percent": 100 * stdev(times) / mean(times),
  }


def collect(run, out):
  raw = out / "raw"
  raw.mkdir(parents=True, exist_ok=True)
  rows = []
  fatrop, products = {}, {}
  for revision in ("main", "branch"):
    source = run / revision
    generated = out / "c" / revision
    cell = source / "fatrop"
    results = {name: load(cell / f"{name}.json") for name in ("build", "correctness", "program-counts", "lanes")}
    results["processes"] = [load(path) for path in sorted(cell.glob("[1-5].json"))]
    fatrop[revision] = results
    copy_sources(cell, generated / "fatrop")
    rows.append(
      timing_row(revision, "fatrop", "gcc-13", results["lanes"]["lanes"], "", [process["upper_median_ns"] for process in results["processes"]])
    )
    products[revision] = {}
    for group in ("matvec", "gram"):
      for schedule_path in sorted((source / group).glob("*/*/schedule.json")):
        cell = schedule_path.parent
        compiler, case = cell.parent.name, cell.name
        schedule = load(schedule_path)
        processes = []
        for path in sorted(cell.glob("[1-5]-benchmark.json")):
          gate, result = path.read_text().split("{", 1)
          assert "correctness ok" in gate, path
          processes.append(json.loads("{" + result))
        products[revision][str(cell.relative_to(source))] = {
          "schedule": schedule,
          "provenance": load(cell / "run.provenance.json"),
          "processes": processes,
        }
        source_copy = generated / group / case
        if compiler == "clang-20":
          copy_sources(cell, source_copy)
        else:
          for path in cell.glob("*.c"):
            assert (source_copy / path.name).read_bytes() == path.read_bytes(), path
        times = [p["benchmarks"][0]["cpu_time"] for p in processes]
        transpose = schedule.get("transpose", "")
        lanes = f"{case} ({schedule['lanes']})" if group == "gram" else schedule["lanes"]
        rows.append(timing_row(revision, "gram" if group == "gram" else case, compiler, lanes, transpose, times))

    sweep = source / "sweep" / "unbumpercars"
    csv_path = sweep / "unbumpercars.csv"
    with csv_path.open() as stream:
      cells = list(csv.DictReader(stream))
    assert all(row["compile_status"] == row["runtime_status"] == "ok" for row in cells)
    rows.append(timing_row(revision, "unbumpercars", "clang-20", 4, "", [float(row["runtime_ns"]) for row in cells]))
    for path in sweep.glob("unbumpercars.*"):
      (raw / f"{revision}-{path.name}").write_text(path.read_text())
    copy_sources(sweep / "repeat_1/unbumpercars/scaly_C8", generated / "unbumpercars")

  assert len(rows) == 24, len(rows)
  save(raw / "fatrop.json", fatrop)
  save(raw / "products.json", products)
  with (out / "summary.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run", type=Path)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  collect(args.run, args.out)
