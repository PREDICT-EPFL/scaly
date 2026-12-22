#define _GNU_SOURCE
#include SRC
#include "data.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
enum { N = 64, P = 44, M = 60 };
static double delta[1]={1e-4},xreg[N],zreg[M],zri[M],o1[1],rx[N],ry[P],rz[M],x[N],y[P],z[M],wz[M]; static double __attribute__((aligned(64))) L[324],Ln[100],C[216],W[8192]; static uint8_t ok;
static double rnd(void){static unsigned long long s=12345;s=s*6364136223846793005ULL+1442695040888963407ULL;return(s>>11)*(1.0/9007199254740992.0);}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e9+t.tv_nsec;}
static int cmp(const void*a,const void*b){double u=*(double*)a,v=*(double*)b;return(u>v)-(u<v);}
__attribute__((noinline)) void fac(void){ FAC(P_D0,P_D1,P_D2,AT_D0,AT_D1,AT_D2,AT_B0,AT_B1,GT_D0,GT_D1,GT_D2,AtA_D0,AtA_D1,AtA_D2,AtA_B0,AtA_B1,delta,xreg,zreg,&ok,o1,zri,L,Ln,C,W); }
__attribute__((noinline)) void sol(void){ SOL(delta,zri,L,Ln,C,P_D0,P_D1,P_D2,AT_D0,AT_D1,AT_D2,AT_B0,AT_B1,GT_D0,GT_D1,GT_D2,rx,ry,rz,x,y,z,wz,W); }
#define TIME(l,f) do{double t_[301];for(int w=0;w<300;w++)f();for(int b=0;b<301;b++){double t=now();for(int r=0;r<200;r++)f();t_[b]=(now()-t)/200;}qsort(t_,301,8,cmp);printf("%s %.0f ns  ",l,t_[150]);}while(0)
int main(int c,char**v){ for(int i=0;i<N;i++){xreg[i]=1e-6;rx[i]=rnd()-.5;} for(int i=0;i<M;i++){zreg[i]=__builtin_exp(6*rnd()-3);rz[i]=rnd()-.5;} for(int i=0;i<P;i++)ry[i]=rnd()-.5;
 fac(); sol(); if(c>1) return 0; double s=0; for(int i=0;i<N;i++) s+=x[i]*(i+1); TIME("factor_kkt",fac); TIME("kkt_solve",sol); printf("check %.15g ok %d\n",s,ok); }
