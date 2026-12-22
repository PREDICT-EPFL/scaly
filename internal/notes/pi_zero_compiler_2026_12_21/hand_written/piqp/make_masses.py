"""Generate the oscillating-masses PIQP variants on top of ns-piqp2. usage: python3 make_masses.py NAME [FLAG=0/1 ...] or --all"""
import hashlib, json, pathlib, shutil, sys
import make
from make import STUDY, restrict, unswitch, swap
CELL = "oscillating_masses/solve/scaly_multistage/10"; SRC = "piqp_sparse_multistage_solve.c"
FLAGS = dict(GRAM=1, RHS=1, UNSWITCH=1, RESTRICT=1)


def cut(src, start, end, new):
  a = src.index(start); assert src.count(start) == 1, start
  b = src.index(end, a); return src[:a] + new + src[b:]


def gram(src):
  src = cut(src, "  /* 2. Lower-triangle block assembly for block 0", "  /* 4. Block Cholesky", """  nsm_gram6(in_GT_D0, s1, in_P_D0, in_AtA_D0, v_3, in_x_reg, s3);
  for (long long blk = 0; blk < 8; ++blk) nsm_gram6(in_GT_D1 + blk * 36, s1 + blk * 6 + 6, in_P_D1 + blk * 36, in_AtA_D1 + blk * 36, v_3, in_x_reg + (blk + 1) * 6, s3 + (blk + 1) * 36);

""")
  a = src.index("  /* 5. Terminal 10x10 lower-triangle block assembly"); b = src.index("  for (long long i_loop_2 = 0; i_loop_2 < 1; ++i_loop_2) {", a)
  return src[:a] + """  {
    double sc[6]; for (long i = 0; i < 6; ++i) sc[i] = s1[54 + i];
    nsm_gram10(in_GT_D2, sc, in_P_D2, in_AtA_D2, v_3, in_x_reg + 54, s1);
    s1[0] = s1[0] - sch00; s1[10] = s1[10] - sch10; s1[11] = s1[11] - sch11; s1[20] = s1[20] - sch20; s1[21] = s1[21] - sch21; s1[22] = s1[22] - sch22;
    s1[30] = s1[30] - sch30; s1[31] = s1[31] - sch31; s1[32] = s1[32] - sch32; s1[33] = s1[33] - sch33;
  }
""" + src[b:].replace("double* s2 = (SCALY_W_f64 + 328);", "double* s2 = (SCALY_W_f64 + 328);", 1)


def rhs(src):
  return cut(src, "  /* 2. s1[0..31] = AT_B1 * rhs_y (8 blocks of 4x4) */", "  /* 4. Forward block triangular solve", """  {
    double g[6], t[6], e[4], h[10];
    nsm_dots(6, 6, in_GT_D0, out3, g); nsm_dots(6, 8, in_AT_D0, in_rhs_y, t);
    for (long i = 0; i < 6; ++i) s0[i] = (in_rhs_x[i] + g[i]) + (v_6 * t[i]);
    nsm_dots(4, 8, in_AT_B0, in_rhs_y, e);
    for (long blk = 0; blk < 8; ++blk) {
      const double *x = in_rhs_x + blk * 6 + 6, *ry = in_rhs_y + blk * 4 + 8; double* o = s0 + blk * 6 + 6;
      nsm_dots(6, 6, in_GT_D1 + blk * 36, out3 + blk * 6 + 6, g); nsm_dots(6, 4, in_AT_D1 + blk * 24, ry, t);
      for (long i = 0; i < 4; ++i) o[i] = (x[i] + g[i]) + (v_6 * (t[i] + e[i]));
      for (long i = 4; i < 6; ++i) o[i] = (x[i] + g[i]) + (v_6 * (t[i] + 0.0));
      nsm_dots(4, 4, in_AT_B1 + blk * 16, ry, e);
    }
    nsm_dots(6, 6, in_GT_D2, out3 + 54, h); nsm_dots(4, 6, in_GT_D2 + 36, out3 + 54, h + 6);
    nsm_dots(6, 4, in_AT_D2, in_rhs_y + 40, t);
    for (long i = 0; i < 6; ++i) s0[54 + i] = (in_rhs_x[54 + i] + h[i]) + (v_6 * (t[i] + (i < 4 ? e[i] : 0.0)));
    nsm_dots(4, 4, in_AT_D2 + 24, in_rhs_y + 40, t);
    for (long i = 0; i < 4; ++i) s0[60 + i] = (in_rhs_x[60 + i] + h[6 + i]) + (v_6 * (t[i] + 0.0));
  }

""")


def generate(base="ns-piqp2", **flags):
  f = {**FLAGS, **flags}; src = (STUDY / "generated" / base / CELL / SRC).read_text()
  if f["GRAM"]: src = gram(src)
  if f["RHS"]: src = rhs(src)
  if f["GRAM"] or f["RHS"]:
    at = src.index("/* Bit-exact step-length minimum"); src = src[:at] + (pathlib.Path(__file__).parent / "kernels_masses.c").read_text() + src[at:]
  if f["UNSWITCH"]: src = unswitch(src)
  if f["RESTRICT"]: src = restrict(src)
  return src


def write(name, text, parent="ns-piqp2"):
  out = STUDY / "generated" / name / CELL; out.parent.mkdir(parents=True, exist_ok=True)
  if out.exists(): shutil.rmtree(out)
  shutil.copytree(STUDY / "generated" / parent / CELL, out); (out / SRC).write_text(text)
  m = json.loads((out / "meta.json").read_text()); m["source_sha256"] = hashlib.sha256(text.encode()).hexdigest(); m["source_bytes"] = len(text.encode()); m["source_lines"] = len(text.splitlines())
  (out / "meta.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n"); print(out.parts[-5])


if __name__ == "__main__":
  name, *kv = sys.argv[1:]; kw = {k: v if k == "base" else int(v) for k, v in (x.split("=") for x in kv)}; write(name, generate(**kw))
