import json
from pathlib import Path
import statistics as stats

root = Path(__file__).resolve().parent / "study"
metrics = ("generation_s", "compile_s", "solve_ns", "source_bytes", "shared_bytes")
for shape in ("mpc_arrow", "banded_no_equalities"):
    print(shape)
    for revision in ("baseline", "patch"):
        records = [json.loads(p.read_text()) for p in sorted((root / shape / revision).glob("run-*/result.json"))]
        print(revision, len(records), [r["iterations"] for r in records])
        if not records:
            continue
        for key in metrics:
            values = [r[key] for r in records]
            cv = 100 * stats.stdev(values) / stats.mean(values) if len(values) > 1 else 0
            print(f"  {key}: median {stats.median(values):.3f}, range {min(values):.3f}–{max(values):.3f}, CV {cv:.2f}%")
        error = max(max(r["max_abs_delta"].values()) for r in records)
        print(f"  maximum absolute solution delta: {error:.3g}")
