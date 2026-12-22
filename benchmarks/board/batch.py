"""Plan, stage, run and collect finite paired batches."""

from pathlib import Path
import random
import re
import shutil
import subprocess
import tarfile
import tempfile

from artifacts import HERE, RESULTS, capture, read_json, sha256, write_json

HOST = "ubuntu@10.55.0.2"
SSH_OPTIONS = [
  "-i",
  "/Users/tudoroancea/dev/scaly-boards/keys/boards_ed25519",
  "-o",
  "IdentitiesOnly=yes",
  "-o",
  "IdentityAgent=none",
  "-o",
  "BatchMode=yes",
  "-o",
  "StrictHostKeyChecking=yes",
  "-o",
  f"UserKnownHostsFile={RESULTS / 'known_hosts'}",
  "-o",
  "ConnectTimeout=5",
  "-o",
  "ServerAliveInterval=10",
  "-o",
  "ServerAliveCountMax=2",
]


def directory(name: str) -> Path:
  return RESULTS / "batches" / name


def verified_copy(source: Path, destination: Path, digest: str) -> None:
  shutil.copy2(source, destination)
  if sha256(destination) != digest:
    raise ValueError(f"{source}: changed since the executable was built")


def plan(name: str, baseline: str, candidate: str, pairs: int, seed: int, warmup: int, calls: int, limit: int) -> None:
  rng = random.Random(seed)
  builds = RESULTS / "builds"
  paths = [{p.relative_to(builds / arm): p for p in (builds / arm).rglob("build.json")} for arm in (baseline, candidate)]
  if not paths[0] or paths[0].keys() != paths[1].keys():
    raise ValueError("the two builds must cover the same cells")
  if calls == 0 and (warmup or any(read_json(path)["target"] != "native" for arm in paths for path in arm.values())):
    raise ValueError("validation-only batches require native builds and --warmup-ms=0")
  payload = directory(name) / "payload"
  payload.mkdir(parents=True)
  runner = payload / "run.sh"
  shutil.copy2(HERE / "run.sh", runner)
  cells, blocks = {}, []
  targets = set()
  for index, key in enumerate(sorted(paths[0])):
    baseline_path, candidate_path = (entries[key].parent for entries in paths)
    cell = f"{index:04d}"
    out = payload / "cells" / cell
    out.mkdir(parents=True)
    bmeta, cmeta = (read_json(path / "meta.json") for path in (baseline_path, candidate_path))
    for field in ("selector", "inputs", "outputs", "samples"):
      if bmeta[field] != cmeta[field]:
        raise ValueError(f"{key}: the two builds disagree on {field}")
    provenance, descriptors = {}, {}
    files = [file for sample in bmeta["samples"] for file in sample["files"]]
    for arm, path in (("baseline", baseline_path), ("candidate", candidate_path)):
      build = read_json(path / "build.json")
      descriptors[arm] = build
      targets.add(build["target"])
      verified_copy(path / "run", out / arm, build["files"]["run"])
      for file in files:
        if sha256(path / file) != build["files"][file]:
          raise ValueError(f"{path / file}: changed since build")
      provenance[arm] = dict(path=str(path.relative_to(RESULTS)), build=build)
    for file in files:
      digest = descriptors["baseline"]["files"][file]
      if digest != descriptors["candidate"]["files"][file]:
        raise ValueError(f"{key}: different contents for {file}")
      verified_copy(baseline_path / file, out / file, digest)
    cells[cell] = dict(meta=bmeta, builds=provenance)
    for sample in range(len(bmeta["samples"])):
      # The difference between AB and BA counts is at most one even for odd pair counts.
      first = rng.choice(("baseline", "candidate"))
      second = "candidate" if first == "baseline" else "baseline"
      orders = [(first, second)] * ((pairs + 1) // 2) + [(second, first)] * (pairs // 2)
      rng.shuffle(orders)
      for pair, order in enumerate(orders):
        for arm in order:
          blocks.append(dict(block=f"{len(blocks):06d}", cell=cell, sample=sample, pair=pair, arm=arm))
  if len(targets) != 1:
    raise ValueError("all batch builds must target the same machine")
  tsv = payload / "manifest.tsv"
  with tsv.open("w") as stream:
    for block in blocks:
      stream.write("\t".join(map(str, (block["block"], block["cell"], block["arm"], block["sample"], warmup, calls, limit))) + "\n")
  write_json(
    payload / "manifest.json",
    dict(
      target=targets.pop(),
      baseline=baseline,
      candidate=candidate,
      pairs=pairs,
      seed=seed,
      warmup_ms=warmup,
      calls=calls,
      timeout_seconds=limit,
      runner_sha256=sha256(runner),
      schedule_sha256=sha256(tsv),
      cells=cells,
      blocks=blocks,
    ),
  )
  print(f"{len(blocks)} blocks -> {payload}")


def remote(command: str) -> str:
  return capture(["ssh", *SSH_OPTIONS, HOST, command])


def remote_path(name: str) -> str:
  return f"scaly-bench/{name}"


def push(name: str) -> None:
  payload = directory(name) / "payload"
  if read_json(payload / "manifest.json")["target"] != "aarch64-linux-musl":
    raise ValueError("only AArch64 Linux batches can be pushed")
  dest = remote_path(name)
  digest = sha256(payload / "manifest.json")
  same = f'[ "$(sha256sum {dest}/manifest.json | cut -d " " -f 1)" = {digest} ]'
  stage = remote(f"set -eu; mkdir -p scaly-bench; if [ -d {dest} ]; then {same}; else mktemp -d scaly-bench/.upload-{name}.XXXXXX; fi").strip()
  if not stage:
    print("batch already staged")
    return
  if not re.fullmatch(r"scaly-bench/\.upload-[A-Za-z0-9._-]+", stage):
    raise ValueError(f"unexpected staging path: {stage!r}")
  subprocess.run(["scp", *SSH_OPTIONS, "-r", str(payload), f"{HOST}:{stage}"], check=True)
  print(
    remote(
      f'set -eu; [ "$(sha256sum {stage}/payload/manifest.json | cut -d " " -f 1)" = {digest} ]; '
      f"mv -T {stage}/payload {dest}; rmdir {stage}; "
      'if command -v rsync >/dev/null; then printf "rsync available\\n"; else printf "rsync unavailable\\n"; fi'
    ).strip()
  )


def operate(name: str, command: str, local: bool = False) -> None:
  if local:
    payload = directory(name) / "payload"
    if read_json(payload / "manifest.json")["target"] != "native":
      raise ValueError("local execution requires a native batch")
    subprocess.run(["sh", "./run.sh", command], cwd=payload, check=True)
  else:
    print(remote(f"cd {remote_path(name)} && sh ./run.sh {command}").strip())


def pull(name: str) -> None:
  batch = directory(name)
  dest = remote_path(name)
  local_manifest = batch / "payload/manifest.json"
  remote_manifest = remote(f"sha256sum {dest}/manifest.json").split()[0]
  if remote_manifest != sha256(local_manifest):
    raise ValueError("remote manifest differs from the local plan")
  collected = batch / "collected"
  collected.mkdir(exist_ok=True)
  paths = remote(
    f"cd {dest} || exit; "
    'if [ -f inventory.tsv ]; then printf "%s\\n" inventory.tsv; fi; '
    'for path in results/*; do if [ -d "$path" ]; then printf "%s\\n" "$path"; fi; done; '
    'for path in failures/*/exit_status; do if [ -f "$path" ]; then printf "%s\\n" "${path%/*}"; fi; done'
  ).splitlines()
  if any(not re.fullmatch(r"inventory\.tsv|results/\d+|failures/\d+\.[A-Za-z0-9]+", path) for path in paths):
    raise ValueError("unexpected path in remote batch")
  pending = [path for path in paths if not (collected / path).exists()]
  if pending:
    with tempfile.TemporaryDirectory(dir=batch) as temp:
      scratch = Path(temp)
      archive = scratch / "bundle.tar"
      with archive.open("wb") as stream:
        subprocess.run(["ssh", *SSH_OPTIONS, HOST, f"cd {dest} && tar -cf - -- {' '.join(pending)}"], stdout=stream, check=True)
      with tarfile.open(archive) as tar:
        tar.extractall(scratch, filter="data")
      for relative in pending:
        path = collected / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        (scratch / relative).rename(path)
  print(f"pulled {len(pending)} new paths -> {collected}")
