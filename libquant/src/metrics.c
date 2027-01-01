#include "quant.h"
#include <math.h>
#include <stdlib.h>
static double mean(const double*x,int n){double s=0;for(int i=0;i<n;i++)s+=x[i];return s/n;}
static double sd(const double*x,int n){double m=mean(x,n),s=0;for(int i=0;i<n;i++)s+=(x[i]-m)*(x[i]-m);return sqrt(s/(n-1));}
double quant_annualized_return(const double*ret,int n,int ppy){
  double g=1; for(int i=0;i<n;i++) g*=1+ret[i];
  return pow(g,(double)ppy/n)-1;
}
double quant_annualized_vol(const double*ret,int n,int ppy){ return sd(ret,n)*sqrt(ppy); }
double quant_sharpe(const double*ret,int n,double rf,int ppy){
  double ex[1]; (void)ex; double m=mean(ret,n)-rf/ppy, s=sd(ret,n);
  return s>0? m/s*sqrt(ppy):0;
}
double quant_sortino(const double*ret,int n,double rf,int ppy){
  double mar=rf/ppy, m=mean(ret,n)-mar, dd=0;
  for(int i=0;i<n;i++){ double d=ret[i]-mar; if(d<0) dd+=d*d; }
  dd=sqrt(dd/n);
  return dd>0? m/dd*sqrt(ppy):0;
}
double quant_max_drawdown(const double*eq,int n,int*dur){
  double peak=eq[0], mdd=0; int peak_i=0, best_dur=0;
  for(int i=0;i<n;i++){
    if(eq[i]>peak){peak=eq[i];peak_i=i;}
    double dd=(peak-eq[i])/peak;
    if(dd>mdd){mdd=dd;best_dur=i-peak_i;}
  }
  if(dur)*dur=best_dur;
  return mdd;
}
double quant_calmar(const double*ret,int n,int ppy){
  double *eq=malloc(n*sizeof(double)), v=1;
  for(int i=0;i<n;i++){v*=1+ret[i];eq[i]=v;}
  double mdd=quant_max_drawdown(eq,n,NULL); free(eq);
  return mdd>0? quant_annualized_return(ret,n,ppy)/mdd:0;
}
double quant_hit_rate(const double*pnl,int n){
  int w=0; for(int i=0;i<n;i++) if(pnl[i]>0)w++;
  return n? (double)w/n:0;
}
double quant_turnover(const double*notional,int n,double avg_eq){
  double s=0; for(int i=0;i<n;i++)s+=notional[i];
  return avg_eq>0? s/avg_eq:0;
}
