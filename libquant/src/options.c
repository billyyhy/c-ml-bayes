#include "quant.h"
#include <math.h>
static double ncdf(double x){ return 0.5*erfc(-x/M_SQRT2); }
static double npdf(double x){ return exp(-0.5*x*x)/sqrt(2*M_PI); }
static void d1d2(double S,double K,double T,double r,double q,double s,double*d1,double*d2){
  *d1=(log(S/K)+(r-q+0.5*s*s)*T)/(s*sqrt(T)); *d2=*d1-s*sqrt(T);
}
double quant_bs_call(double S,double K,double T,double r,double q,double s){
  if(T<=0) return fmax(S-K,0);
  double d1,d2; d1d2(S,K,T,r,q,s,&d1,&d2);
  return S*exp(-q*T)*ncdf(d1)-K*exp(-r*T)*ncdf(d2);
}
double quant_bs_put(double S,double K,double T,double r,double q,double s){
  if(T<=0) return fmax(K-S,0);
  double d1,d2; d1d2(S,K,T,r,q,s,&d1,&d2);
  return K*exp(-r*T)*ncdf(-d2)-S*exp(-q*T)*ncdf(-d1);
}
void quant_bs_greeks(double S,double K,double T,double r,double q,double s,int is_call,QuantGreeks*g){
  double d1,d2; d1d2(S,K,T,r,q,s,&d1,&d2);
  double eq=exp(-q*T), er=exp(-r*T), sqT=sqrt(T);
  g->gamma=eq*npdf(d1)/(S*s*sqT);
  g->vega=S*eq*npdf(d1)*sqT;               /* per 1.00 vol */
  if(is_call){
    g->delta=eq*ncdf(d1);
    g->theta=-(S*eq*npdf(d1)*s)/(2*sqT)+q*S*eq*ncdf(d1)-r*K*er*ncdf(d2);
    g->rho=K*T*er*ncdf(d2);
  }else{
    g->delta=-eq*ncdf(-d1);
    g->theta=-(S*eq*npdf(d1)*s)/(2*sqT)-q*S*eq*ncdf(-d1)+r*K*er*ncdf(-d2);
    g->rho=-K*T*er*ncdf(-d2);
  } /* theta per year, rho per 1.00 rate */
}
int quant_implied_vol(double price,double S,double K,double T,double r,double q,int is_call,double*out){
  if(T<=0||price<0) return -1;
  double lo_bound, hi_bound;
  if(is_call){ lo_bound=fmax(S*exp(-q*T)-K*exp(-r*T),0); hi_bound=S*exp(-q*T); }
  else { lo_bound=fmax(K*exp(-r*T)-S*exp(-q*T),0); hi_bound=K*exp(-r*T); }
  if(price<=lo_bound||price>=hi_bound) return -1;
  double lo=1e-6, hi=5.0, sig=0.3;
  for(int it=0;it<100;it++){
    double p=is_call?quant_bs_call(S,K,T,r,q,sig):quant_bs_put(S,K,T,r,q,sig);
    double diff=p-price;
    if(fabs(diff)<1e-10){ *out=sig; return 0; }
    if(diff>0) hi=sig; else lo=sig;
    QuantGreeks g; quant_bs_greeks(S,K,T,r,q,sig,is_call,&g);
    double next=(g.vega>1e-12)? sig-diff/g.vega : 0.5*(lo+hi);
    if(next<=lo||next>=hi) next=0.5*(lo+hi);   /* bisection fallback */
    sig=next;
  }
  *out=sig; return 0;
}
