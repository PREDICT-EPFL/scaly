# llvm-mca on the innermost stage loop of each kernel (the longest basic block that is a loop body)
import re,subprocess,collections
t=open('a53.s').read()
for f in ['gen_stage_factor','ref_stage_factor','gen_forward','ref_forward','gen_backward','ref_backward','gen_factor_last','ref_factor_last','gen_last','ref_last']:
  b=t[t.index(f'\n{f}:'):]; b=b[:b.index('\t.size')].split('\n')[2:]
  blocks=[];cur=[]
  for l in b:
    if re.match(r'\.L\w+:',l): blocks.append(cur);cur=[];continue
    if l.startswith('\t.') or not l.startswith('\t'): continue
    cur.append(l)
    if re.match(r'\t(b|b\.\w+|cbn?z|tbn?z|ret)\b',l): blocks.append(cur);cur=[]
  blocks.append(cur); m=[l for q in blocks if len(q)>=12 and (f in('gen_stage_factor',) or q is max(blocks,key=len)) for l in q]
  body=[l for l in m if not re.match(r'\t(b|b\.\w+|cbn?z|tbn?z|ret|bl)\b',l)]
  r=subprocess.run(['llvm-mca','-march=aarch64','-mcpu=cortex-a53','-iterations=100','-bottleneck-analysis'],input='\n'.join(body),capture_output=True,text=True)
  c=re.search(r'Total Cycles:\s+(\d+)',r.stdout); n=len(body); k=collections.Counter()
  for l in body:
    o=l.split()[0]
    if o in('fdiv','fsqrt'): k['div/sqrt']+=1
    elif o in('fmadd','fmsub','fnmsub','fmla','fmls','fmul','fadd','fsub','fnmadd','fnmul'): k['packed FP' if '.2d' in l else 'scalar FP']+=1
    elif o in('ldr','ldp','ldur','str','stp','stur','ld1','st1','ld1r'): k['mem']+=1
  cy=int(c[1])/100 if c else float('nan')
  print(f"{f:18s} block {n:4d} instr  {cy:7.0f} cycles  {cy/n:4.2f} cyc/instr  {dict(k)}", '' if c else r.stderr[:200])
