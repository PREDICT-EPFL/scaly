"""Find a C function definition by name in generated C (column-0 'static inline ...' to column-0 '}')."""
import re


def span(src: str, name: str) -> tuple[int, int]:
  m = re.search(rf"^static inline (?:__attribute__\(\(\w+\)\) )?\w+\*? {re.escape(name)}\([^\n]*\{{\n", src, re.M)
  if not m: raise KeyError(name)
  return m.start(), src.index("\n}\n", m.start()) + 3


def body(src: str, name: str) -> str:
  a, b = span(src, name); return src[a:b]
