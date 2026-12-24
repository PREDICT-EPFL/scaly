"""The problem functions and their derivatives alone (no solver), and their index tables, for nmpc/ipm.c."""
from pathlib import Path
import numpy as np, nmpc_scaly as M
from scaly.codegen import write_module
from scaly.function.model import as_concrete
d = as_concrete(M.solver().function).descriptor
out = Path("nmpc/oracles")
for name in ("base", "grad", "jac", "hess", "bounds"):
  m = write_module(getattr(d, name), out, vector_width=2); print(name, m.header_name)
t = lambda n, v: f"static const short {n}[{len(v)}] = {{{', '.join(map(str, v))}}};\n"
(out / "tables.h").write_text(f"enum {{ NNZJ = {d.jac_sparsity.nnz}, NNZH = {d.hess_sparsity.nnz} }};\n" + t("JR", d.jac_sparsity.rows) + t("JC", d.jac_sparsity.cols) + t("HR", d.hess_sparsity.rows) + t("HC", d.hess_sparsity.cols))
