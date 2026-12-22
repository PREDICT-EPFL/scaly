import subprocess,sys,re,collections
def fn(obj,name,od):
  t=subprocess.run([od,'-d','--no-show-raw-insn',f'--disassemble={name}',obj],capture_output=True,text=True).stdout
  return [l.split('\t',1)[1] for l in t.splitlines() if re.match(r'\s+[0-9a-f]+:\t',l)]
for o in ['x86_O2','x86_O3','x86_clang','a53_O2','a53_O3']:
  od='objdump' if o[0]=='x' else 'aarch64-linux-gnu-objdump'
  for f in ['factor_kkt_21_raw','kkt_solve_23_raw']:
    L=fn(o+'.o',f,od); c=collections.Counter()
    for l in L:
      m=l.split()[0]
      if o[0]=='x':
        if not re.match(r'v?(add|sub|mul|div|sqrt|fn?m(add|sub)\d*)[ps]d',m): continue
        k='div' if 'div' in m else 'sqrt' if 'sqrt' in m else 'fma' if 'fm' in m or 'fnm' in m else 'addsubmul'
        w='s' if m.endswith('sd') else ('y' if '%ymm' in l else 'x')
      else:
        if not re.match(r'f(add|sub|mul|div|sqrt|madd|msub|nmadd|nmsub|mla|mls|nmul)\b',m): continue
        k='div' if 'div' in m else 'sqrt' if 'sqrt' in m else 'fma' if m in('fmadd','fmsub','fnmadd','fnmsub','fmla','fmls') else 'addsubmul'
        w='v' if '.2d' in l else 's'
      c[k+'.'+w]+=1
    print(o,f,len(L),'static insns',dict(sorted(c.items())))
