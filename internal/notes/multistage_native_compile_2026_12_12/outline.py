"""Diagnostic: move one branch of the generated kernel into a noinline function (text rewrite)."""
import re
import sys

DECL = re.compile(r"^\s*(?:static const |const )?(double|int64_t|int32_t|uint8_t|long long|_Bool|bool)\s*(\*)?\s*(\w+)\s*(\[[^\]]*\])?\s*(=|;)")
PARAM = re.compile(r"(const )?(double|int64_t|int32_t|uint8_t|void|long long)\s*(\*?)\s*(?:const\s*)?(\*?)\s*(\w+)$")
IDENT = re.compile(r"\b[A-Za-z_]\w*\b")


def outline(text: str, header: str | int, name: str = "scaly_outlined_0", qualifier: str = "static __attribute__((noinline))") -> str:
  start = text.index("static inline void SCALY_KERNEL")
  sig_end = text.index("{\n", start)
  params = [p.strip() for p in text[text.index("(", start) + 1 : text.rindex(")", start, sig_end)].split(",")]
  lines = text[sig_end + 2 :].split("\n")
  begin = header if isinstance(header, int) else next(i for i, line in enumerate(lines) if line == header)
  header = lines[begin]
  indent = len(header) - len(header.lstrip())
  end = next(i for i in range(begin + 1, len(lines)) if lines[i] in (" " * indent + "}", " " * indent + "} else {"))
  region = lines[begin + 1 : end]
  body = "\n".join(region)
  outer: dict[str, tuple[str, bool, bool, bool]] = {}  # name -> (type, pointer, array, const)
  for p in params:
    m = PARAM.match(p)
    if m:
      outer[m[5]] = (m[2], bool(m[3] or m[4]), False, bool(m[1]))
  for line in lines[:begin]:
    m = DECL.match(line)
    if m:
      outer[m[3]] = (m[1], bool(m[2]), bool(m[4]), "const" in line.split(m[1])[0])
    for m in re.finditer(r"for \((?:long long )?(\w+) =", line):
      outer.setdefault(m[1], ("long long", False, False, False))
  inner = {m[3] for line in region if (m := DECL.match(line))}
  used = [n for n in dict.fromkeys(IDENT.findall(body)) if n in outer and n not in inner]
  written = {n for n in used if not outer[n][1] and not outer[n][2] and re.search(rf"(\b{n}\s*([-+*/]?=)(?!=)|\+\+{n}\b|\b{n}\+\+)", body)}
  formals, actuals, defines = [], [], []
  for n in used:
    ctype, pointer, array, const = outer[n]
    if pointer or array:
      formals.append(f"{'const ' if const else ''}{ctype}* {n}")
      actuals.append(n)
    elif n in written:
      formals.append(f"{ctype}* {n}_ref")
      actuals.append(f"&{n}")
      defines.append(n)
    else:
      formals.append(f"{ctype} {n}")
      actuals.append(n)
  function = [
    f"{qualifier} void {name}({', '.join(formals)}) {{",
    *(f"#define {n} (*{n}_ref)" for n in defines),
    *(line[indent:] if line.startswith(" " * indent) else line for line in region),
    *(f"#undef {n}" for n in defines),
    "}",
    "",
  ]
  lines[begin + 1 : end] = [f"{' ' * (indent + 2)}{name}({', '.join(actuals)});"]
  out = text[:start] + "\n".join(function) + text[start : sig_end + 2] + "\n".join(lines)
  print(f"outlined {len(region)} lines, {len(used)} captures, written scalars {sorted(written)}", file=sys.stderr)
  return out


def branches(text: str, threshold: int) -> list[tuple[int, int]]:
  start = text.index("static inline void SCALY_KERNEL")
  lines = text[text.index("{\n", start) + 2 :].split("\n")
  found, stack = [], []
  for i, line in enumerate(lines):
    s = line.rstrip()
    ind = len(s) - len(s.lstrip())
    if re.match(r"\s*(if \(.*\) \{|\} else \{)$", s):
      if s.strip().startswith("}"):
        b, kind, _ = stack.pop()
        found.append((b, i - b))
      stack.append((i, "if", ind))
    elif re.match(r"\s*for \(.*\) \{$", s):
      stack.append((i, "for", ind))
    elif s == " " * ind + "}" and stack and stack[-1][2] == ind:
      b, kind, _ = stack.pop()
      if kind == "if":
        found.append((b, i - b))
    if s == "}" and ind == 0:
      break
  return [(b, n) for b, n in found if n > threshold]


def outline_all(text: str, threshold: int, qualifier: str = "static __attribute__((noinline))") -> str:
  count = 0
  while candidates := branches(text, threshold):
    begin, _ = max(candidates)
    text = outline(text, begin, f"scaly_outlined_{count}", qualifier)
    count += 1
  return text
