# cut the two generated functions into regions, loop bodies untouched
import re
L=open('solve.c').read().split('\n')
def body(name):
  i=next(k for k,l in enumerate(L) if f' {name}(' in l and l.endswith('{')); j=next(k for k in range(i,len(L)) if L[k]=='}')
  return L[i][L[i].index(name)+len(name)+1:L[i].rindex(')')], L[i+1:j]
def at(b,p,start=0): return next(k for k in range(start,len(b)) if b[k].startswith(p))
out=['#include "solve.c"']
fp,f=body('factor_kkt_21_raw')
a0=at(f,'  s0[0] = (1.0 /'); b0=at(f,'  for (long long i_20 = 0'); c0=at(f,'  for (long long i_27 = 0'); d0=at(f,'  for (long long i_loop_2 = 0'); e0=at(f,'  out1[0] =')
decl=[l for l in f[:a0] if 'static const' in l]
w=['  double* s1 = (SCALY_W_f64 + 616);','  double* s2 = (SCALY_W_f64 + 328);','  double* s3 = SCALY_W_f64;']
NI='__attribute__((noinline,noclone)) void'
def fun(name,params,lines): out.append(f'{NI} {name}({params}) {{'); out.extend(lines); out.append('}')
fun('gen_assemble',fp+', double* restrict s0',decl+w+f[a0:b0])
fun('gen_stage_factor',fp+', double* restrict s0',w+['  double s4[36];']+f[b0:c0])
fun('gen_assemble_last',fp+', double* restrict s0, double v_3',decl+w+f[c0:d0])
fun('gen_factor_last',fp,w+f[d0:e0])
kp,k=body('kkt_solve_23_raw')
r0=at(k,'  for (long long i_start'); f0=at(k,'  for (long long i_5 = 0'); t0=at(k,'  for (long long i_6 = 0'); v51=at(k,'  double v51 ='); b1=at(k,'  for (long long i_loop_2 = 0'); v124=at(k,'  double v124 ='); r1=at(k,'  for (long long i_9 = 0')
kd=[l for l in k[:r0] if 'static const' in l]+['  double* s0 = SCALY_W_f64;']
loc=', double* restrict s1, double* restrict s2, double* restrict s3, double* restrict s4'
fun('gen_rhs',kp+loc,kd+k[r0:f0])
fun('gen_forward',kp+loc,kd+k[f0:t0])
# the last stage's solve appears twice in the source and once in the assembly of the whole function: one copy here
fun('gen_last',kp+loc,kd+k[t0:v51]+k[v124:r1]+['  for (int i=0;i<6;++i) s4[i] = s3[i] = i<4 ? s0[i] : 0.0;'])
fun('gen_backward',kp+loc,kd+k[b1:v124])
v6=['  double v_6 = 1.0 / in_m_delta[0];']
fun('gen_recover',kp+loc,kd+v6+k[r1:])
open('regions.c','w').write('\n'.join(out)+'\n')
