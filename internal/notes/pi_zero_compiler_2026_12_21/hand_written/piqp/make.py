"""Generate the hand-optimised quadcopter PIQP variants from the frozen C. usage: python3 make.py NAME [FLAG=0/1 ...] or make.py --all"""
import hashlib, pathlib, re, shutil, sys
from cfun import body, span
HERE = pathlib.Path(__file__).resolve().parent; STUDY = HERE.parents[1]
CELL = "quadcopter_tracking/solve/scaly_multistage/10"; SRC = "quadcopter_piqp_solve.c"
SHA = {"quad-base": "b7e35fb58d3c566aed2a9cc8e9f5340dcf59da28d20dc72e3528fc10fcc0bfed", "quad-final": "77c7c8b25a4e6827f8ffd44d32987f367e5275dfd929e20eba3de09847cb0724"}
FLAGS = dict(FACTOR=1, EVALP=1, EVALA=1, KKT=1, TILE=1, TRI=1, REGACC=1, KEEPFILL=0, AHEAD=1, UNSWITCH=1, RESTRICT=1, POISON=0, RECIP=0)


def swap(src, name, new):
  a, b = span(src, name); return src[:a] + new + src[b:]


def unswitch(src):
  """Loops that select element by element on a condition that does not change inside the loop: test it once, and drop the copy of an array onto itself."""
  n = [0, 0, 0]
  def own(m):
    ind, i, N, dst, cond, a = m["ind"], m["i"], m["N"], m["dst"], m["cond"], m["a"]; assert not re.search(rf"\b{i}\b", cond), cond; n[0] += 1
    return f"{ind}if ({cond}) for (long long {i} = 0; {i} < {N}; ++{i}) {dst}[{i}] = {a}[{i}];\n"
  src = re.sub(r"(?:#pragma clang loop[^\n]*\n)?(?P<ind> *)for \(long long (?P<i>i_\d+) = 0; (?P=i) < (?P<N>\d+); \+\+(?P=i)\) \{\n *(?P<dst>\w+)\[(?P=i)\] = \((?P<cond>[^?\n]*) \? (?P<a>\w+)\[(?P=i)\] : (?P=dst)\[(?P=i)\]\);\n *\}\n", own, src)
  def step(m):
    ind, i, N, v, old, new, cond, flag, a, d = (m[k] for k in ("ind", "i", "N", "v", "old", "new", "cond", "flag", "a", "d")); assert not re.search(rf"\b{i}\b", cond); n[1] += 1
    return f"{ind}if ({cond} && {flag}) for (long long {i} = 0; {i} < {N}; ++{i}) {new} = ({a}[{i}] / {d});\n{ind}else for (long long {i} = 0; {i} < {N}; ++{i}) {new} = {old};\n"
  src = re.sub(r"(?:#pragma clang loop[^\n]*\n)?(?P<ind> *)for \(long long (?P<i>i_\d+) = 0; (?P=i) < (?P<N>\d+); \+\+(?P=i)\) \{\n *double (?P<v>v\d+) = (?P<old>[^;\n]*);\n *(?P<new>[^=\n]*) = \((?P<cond>[^?\n]*) \? \((?P<flag>\w+\[0\]) \? \((?P<a>\w+)\[(?P=i)\] / (?P<d>\w+(?:\[0\])?)\) : (?P=v)\) : (?P=v)\);\n *\}\n", step, src)
  def lanes(m):
    name = m["f"]; a, b = span(src0, name); f = src0[a:b]
    k = re.search(r"ks\[k\] = -\(int64_t\)\((?P<c>.*) != 0\);", f); st = re.search(r"_vec_st\(&(\w+)\[\((v\d+)\[0\]\) \+ 0\], \(\(\w+\)\(\(\(\w+\)l & ks\) \| \(\(\w+\)l_2 & ~ks\)\)\), n\);", f)
    if not (k and st): return m[0]
    dst, v = st[1], st[2]; one = re.search(rf"l = \*\(const \w+\*\)\(&(\w+)\[{v}\[0\]\]\)", f); two = re.search(rf"l_2 = \*\(const \w+\*\)\(&(\w+)\[{v}\[0\]\]\)", f)
    if not (one and two and two[1] == dst): return m[0]
    formals = [x.split()[-1].lstrip("*") for x in f[f.index("(", f.index(name)) + 1:f.index(") {")].split(",")][2:]; assert formals == [x.strip() for x in m["args"].split(",")], name
    n[2] += 1; N = m["N"]; return f"{m['ind']}if ({k['c']}) for (long long i = 0; i < {N}; ++i) {dst}[i] = {one[1]}[i];\n"
  src0 = src
  src = re.sub(r"(?:#pragma clang loop[^\n]*\n)?(?P<ind> *)for \(long long (?P<i>i_\d+_start) = 0; (?P=i) <= (?P<N>\d+) - (?P<w>\w+); (?P=i) \+= (?P=w)\) \{\n *(?P<f>lanes_\d+)\((?P=i), (?P=w), (?P<args>[^()\n]*)\);\n *\}\n(?:#if.*\n.*\n#endif\n)?", lanes, src)
  print("unswitched", n); return src


def restrict(src):
  """Declare the pointer parameters of the large generated functions as non-overlapping, after checking every call: a written argument must be a different buffer from all the others."""
  n = 0
  for name in dict.fromkeys(re.findall(r"^static inline void (\w+_raw)\(", src, re.M)):
    a, b = span(src, name); head = src[a:b].split("{", 1)[0]; formals = [x.strip() for x in head[head.index("(") + 1:head.rindex(")")].split(",")]
    for m in re.finditer(rf"^ +{name}\((.*)\);", src, re.M):
      actuals = split_args(m[1]); assert len(actuals) == len(formals), name
      for f, x in zip(formals, actuals):
        if "*" in f and not f.startswith("const") and sum(root(x) == root(y) for y in actuals) > 1: print("possible overlap", name, f, x, [y for y in actuals if root(x) == root(y)]); break
      else: continue
      break
    else:
      new = ", ".join(re.sub(r"\*\s*(?=\w+$)", "* restrict ", f) for f in formals); src = src[:a] + src[a:b].replace(head, head[:head.index("(") + 1] + new + head[head.rindex(")"):], 1) + src[b:]; n += 1
  print("restrict on", n, "functions"); return src


def root(x):
  """The buffer an argument points into; workspace slices carry their offset, which the generated code keeps disjoint."""
  return x if x.startswith("(SCALY_W") else re.search(r"[A-Za-z_]\w*", x)[0] if re.search(r"[A-Za-z_]", x) else x


def split_args(s):
  out, depth, cur = [], 0, ""
  for c in s:
    depth += (c in "([") - (c in ")]")
    if c == "," and depth == 0: out.append(cur.strip()); cur = ""
    else: cur += c
  return out + [cur.strip()]


def generate(base, **flags):
  f = {**FLAGS, **flags}; src = (STUDY / "generated" / base / CELL / SRC).read_text()
  assert hashlib.sha256(src.encode()).hexdigest() == SHA[base], base
  pre = "".join(f"#define NSQ_{k} {v}\n" for k, v in f.items())
  if f["FACTOR"]:
    k = (HERE / "kernels_factor.c").read_text(); split = k.index("/* Division of a pair")
    prelude, k = k[:split], k[split:]
    src = swap(src, "factor_kkt_30_raw", k + (HERE / "factor_body.c").read_text())
  else:
    k = (HERE / "kernels_factor.c").read_text(); prelude = k[:k.index("/* Division of a pair")]
  prelude += (HERE / "kernels_solve.c").read_text()
  if f["EVALP"]:
    masked = body(src, "eval_P_x_33_raw").replace("static inline void eval_P_x_33_raw", "static __attribute__((noinline, cold)) void eval_P_x_33_masked")
    src = swap(src, "eval_P_x_33_raw", masked + (HERE / "evalP_body.c").read_text())
  if f["EVALA"]: src = swap(src, "eval_A_xn_and_AT_xt_34_raw", (HERE / "evalA_body.c").read_text())
  if f["KKT"]: src = swap(src, "kkt_solve_32_raw", (HERE / "kkt_body.c").read_text())
  if f["UNSWITCH"]: src = unswitch(src)
  if f["RESTRICT"]: src = restrict(src)
  first = src.index("static inline void solve_check_finite_4_raw")
  return src[:first] + pre + prelude + src[first:]


def write(name, text, parent="quad-base"):
  out = STUDY / "generated" / name / CELL; out.parent.mkdir(parents=True, exist_ok=True)
  if out.exists(): shutil.rmtree(out)
  shutil.copytree(STUDY / "generated" / parent / CELL, out); (out / SRC).write_text(text)
  import json; m = json.loads((out / "meta.json").read_text()); m["source_sha256"] = hashlib.sha256(text.encode()).hexdigest(); m["source_bytes"] = len(text.encode()); m["source_lines"] = len(text.splitlines())
  (out / "meta.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n"); print(out)


VARIANTS = {
  "nsq-exact": {},
  "nsq-no-tile": dict(TILE=0), "nsq-no-tri": dict(TRI=0), "nsq-no-regacc": dict(REGACC=0), "nsq-no-ahead": dict(AHEAD=0), "nsq-no-restrict": dict(RESTRICT=0),
  "nsq-no-unswitch": dict(UNSWITCH=0), "nsq-no-split": dict(EVALP=0), "nsq-no-fuse": dict(EVALA=0), "nsq-no-kkt": dict(KKT=0), "nsq-keep-fill": dict(KEEPFILL=1), "nsq-no-rules": dict(base="quad-base"),
}

if __name__ == "__main__":
  name, *kv = sys.argv[1:]
  for name, kw in (VARIANTS.items() if name == "--all" else [(name, {k: v if k == "base" else int(v) for k, v in (x.split("=") for x in kv)})]):
    kw = dict(kw); write(name, generate(kw.pop("base", "quad-final"), **kw))
