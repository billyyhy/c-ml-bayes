#include "quant_tearsheet.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int fails=0;
#define CHECK(name,cond) do{printf("%-52s %s\n",name,(cond)?"PASS":"FAIL"); if(!(cond))fails++;}while(0)
static int count_sub(const char *s,const char *sub){
  int n=0; const char *p=s;
  while((p=strstr(p,sub))){ n++; p+=strlen(sub); }
  return n;
}
int main(void){
  int n=300,na=2;
  double *eq=malloc((size_t)n*sizeof(double));
  double *w=malloc((size_t)n*na*sizeof(double));
  double e=100000;
  unsigned s=42;
  for(int i=0;i<n;i++){
    s=s*1103515245+12345; double u=((s>>16)&0x7fff)/32768.0-0.5;
    e*=1+0.0008+u*0.015; eq[i]=e;
    w[i*na]=0.7; w[i*na+1]=-0.2;
  }
  const char *path="/tmp/libquant_tearsheet_test.svg";
  int rc=quant_tearsheet_svg(path,eq,n,w,na,NULL,NULL,252,63,21,
                             "Tearsheet test");
  CHECK("tearsheet writes",rc==0);
  FILE *f=fopen(path,"rb");
  CHECK("svg file exists",f!=NULL);
  if(f){
    fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
    char *buf=malloc((size_t)sz+1);
    size_t rd=fread(buf,1,(size_t)sz,f); buf[rd]=0; fclose(f);
    printf("svg bytes=%ld panels~%d paths=%d rects=%d\n",sz,
      count_sub(buf,"Equity"),count_sub(buf,"<path"),count_sub(buf,"<rect"));
    CHECK("svg root + close",strstr(buf,"<svg")&&strstr(buf,"</svg>"));
    CHECK("panel titles present",
      strstr(buf,"Drawdown")&&strstr(buf,"Rolling Sharpe")&&
      strstr(buf,"Monthly returns")&&strstr(buf,"Exposure"));
    CHECK("heatmap cells + lines drawn",
      count_sub(buf,"<rect")>20&&count_sub(buf,"<path")>=5);
    CHECK("gross/net labels",strstr(buf,"gross")&&strstr(buf,"net"));
    free(buf);
  }
  CHECK("invalid rejected",
    quant_tearsheet_svg(NULL,eq,n,w,na,NULL,NULL,252,63,21,NULL)==-1);
  free(eq); free(w);
  printf(fails?"FAILURES: %d\n":"ALL PASS\n",fails);
  return fails?1:0;
}
