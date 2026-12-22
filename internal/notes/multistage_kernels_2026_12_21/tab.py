import re,subprocess,collections
fs="factor_kkt_21_raw gen_assemble gen_stage_factor gen_assemble_last gen_factor_last ref_stage_factor ref_factor_last ref_assemble kkt_solve_23_raw gen_rhs gen_forward gen_last gen_backward gen_recover ref_rhs ref_rhs_diag ref_recover ref_forward ref_last ref_backward bf_assemble bf_stage_factor bf_factor_last bf_rhs bf_forward bf_last bf_backward bf_recover".split()
def calls(cg,f):
  t=open(cg).read(); ids=dict(re.findall(r'fn=\((\d+)\) (\S+)',t)); ids.update(dict(re.findall(r'cfn=\((\d+)\) (\S+)',t)))
  i={v:k for k,v in ids.items()}.get(f); n=0; cur=None
  for l in t.splitlines():
    m=re.match(r'cfn=\((\d+)\)',l)
    if m: cur=m[1]
    elif l.startswith('calls=') and cur==i: n+=int(l[6:].split()[0])
  return n
def asm(o,f):
  t=subprocess.run(['objdump','-d','--no-show-raw-insn',f'--disassemble={f}',o],capture_output=True,text=True).stdout
  s=v=d=0
  for l in t.splitlines():
    m=re.search(r'\t(v(?:add|sub|mul|div|sqrt|fn?m\w*?)([ps])d)\b',l)
    if m: 
      if m[2]=='p': v+=1
      else: s+=1
      d+=('div' in m[1] or 'sqrt' in m[1])
  return s,v,d
print(f"{'':20s}   O2 instr  scalar/packed FP (static)    O3 instr  scalar/packed FP (static)")
for f in fs:
  r=f"{f:20s}"
  for o in('O2','O3'):
    m=re.search(r'^\s*([\d,]+) \([^)]*\)\s+\S*:'+f+r'( |$)',open(f'cga_{o}.txt').read(),re.M); n=calls(f'cg_{o}',f)
    ir=int(m[1].replace(',',''))/max(n,1) if m else float('nan'); s,v,d=asm(f'c_{o}',f); r+=f"  {ir:8.0f} (x{n})  {s:4d}/{v:<4d} div+sqrt {d:3d}"
  print(r)
