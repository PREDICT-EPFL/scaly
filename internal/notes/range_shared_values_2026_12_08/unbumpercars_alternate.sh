# The alternating unbumpercars check run on la015 after run.sh's final grid; it read the final grid's build
# directories, now outside the repository, and the build from raw/provisional (branch 56c1f43b).
set -euo pipefail
until (set -o noclobber; echo "range-shared-values-596 ub_alt pid:$$" > ~/.scaly-measuring) 2>/dev/null; do sleep 30; done
trap 'rm ~/.scaly-measuring' EXIT
until awk -v load="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN { exit !(load <= 1.5) }'; do sleep 20; done
python3 - <<'PY'
import json, subprocess, statistics
from pathlib import Path
for c in ("C2", "C8"):
  dirs = {"main-range": Path("/home/ted/.t3/worktrees/scaly/ted-range-scalarize-sha-64b1b552749821de/internal/notes/range_shared_values_2026_12_08/raw/final/main-range/repeat_1/unbumpercars/scaly_" + c), "provisional": Path("/tmp/claude-1000/-home-ted--t3-worktrees-scaly-ted-range-scalarize-sha-64b1b552749821de/72cb4105-0b1a-4d53-b039-6582f0a1ff9e/scratchpad/raw_builds/range/repeat_1/unbumpercars/scaly_" + c), "final": Path("/home/ted/.t3/worktrees/scaly/ted-range-scalarize-sha-64b1b552749821de/internal/notes/range_shared_values_2026_12_08/raw/final/range/repeat_1/unbumpercars/scaly_" + c), "default": Path("/home/ted/.t3/worktrees/scaly/ted-range-scalarize-sha-64b1b552749821de/internal/notes/range_shared_values_2026_12_08/raw/final/default/repeat_1/unbumpercars/scaly_" + c)}
  times = {k: [] for k in dirs}
  for _ in range(7):
    for k, dd in dirs.items():
      r = subprocess.run(["taskset", "-c", "3", str(dd / "benchmark"), "--benchmark_min_time=0.3s", "--benchmark_format=json"], capture_output=True, text=True, check=True, cwd=dd)
      times[k].append(json.loads(r.stdout[r.stdout.index("{"):])["benchmarks"][0]["real_time"])
  print(c, {k: round(statistics.median(t) / 1000, 1) for k, t in times.items()}, "final/main", round(statistics.median(times["final"]) / statistics.median(times["main-range"]), 3), "max/min", {k: round(max(t) / min(t), 3) for k, t in times.items()})
PY
cat /proc/loadavg
