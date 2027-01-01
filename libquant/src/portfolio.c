#include "quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
void quant_covariance(const double*X,int n,int p,double*cov,double*mean_out){
  double *m=calloc(p,sizeof(double));
  for(int i=0;i<n;i++)for(int j=0;j<p;j++)m[j]+=X[i*p+j]/n;
  for(int a=0;a<p;a++)for(int b=0;b<p;b++){
    double s=0; for(int i=0;i<n;i++)s+=(X[i*p+a]-m[a])*(X[i*p+b]-m[b]);
    cov[a*p+b]=s/(n-1);
  }
  if(mean_out)memcpy(mean_out,m,p*sizeof(double));
  free(m);
}
void quant_shrink_covariance(const double*cov,int p,double alpha,double*out){
  for(int a=0;a<p;a++)for(int b=0;b<p;b++)
    out[a*p+b]=(a==b)?cov[a*p+b]:(1-alpha)*cov[a*p+b];
}
/* solve A x = b via Gaussian elimination with partial pivoting; A,b modified */
static int solve(double*A,double*b,int p,double*x){
  for(int c=0;c<p;c++){
    int piv=c; double best=fabs(A[c*p+c]);
    for(int r=c+1;r<p;r++)if(fabs(A[r*p+c])>best){best=fabs(A[r*p+c]);piv=r;}
    if(best<1e-14)return -1;
    if(piv!=c){for(int k=0;k<p;k++){double t=A[c*p+k];A[c*p+k]=A[piv*p+k];A[piv*p+k]=t;}
               double t=b[c];b[c]=b[piv];b[piv]=t;}
    for(int r=c+1;r<p;r++){double f=A[r*p+c]/A[c*p+c];
      for(int k=c;k<p;k++)A[r*p+k]-=f*A[c*p+k];
      b[r]-=f*b[c];}
  }
  for(int r=p-1;r>=0;r--){double s=b[r];
    for(int k=r+1;k<p;k++)s-=A[r*p+k]*x[k];
    x[r]=s/A[r*p+r];}
  return 0;
}
int quant_mean_variance(const double*mu,const double*cov,int p,double lambda,double*w){
  /* KKT: [lambda*Sigma  1; 1' 0][w;nu]=[mu;1] */
  int m=p+1; double *A=calloc(m*m,sizeof(double)),*b=calloc(m,sizeof(double)),*x=malloc(m*sizeof(double));
  for(int a=0;a<p;a++){for(int bb=0;bb<p;bb++)A[a*m+bb]=lambda*cov[a*p+bb];
    A[a*m+p]=1; A[p*m+a]=1; b[a]=mu[a];}
  b[p]=1;
  int rc=solve(A,b,m,x);
  if(rc==0)memcpy(w,x,p*sizeof(double));
  free(A);free(b);free(x); return rc;
}
int quant_risk_parity(const double*cov,int p,double*w){
  for(int i=0;i<p;i++)w[i]=1.0/p;
  for(int it=0;it<10000;it++){
    double *Sw=calloc(p,sizeof(double)), var=0;
    for(int a=0;a<p;a++){for(int b=0;b<p;b++)Sw[a]+=cov[a*p+b]*w[b]; var+=w[a]*Sw[a];}
    double maxerr=0;
    for(int a=0;a<p;a++){
      double rc=w[a]*Sw[a]/var;             /* risk contribution share */
      double err=fabs(rc-1.0/p); if(err>maxerr)maxerr=err;
      w[a]*=sqrt((1.0/p)/fmax(rc,1e-12));   /* multiplicative update */
    }
    double s=0; for(int a=0;a<p;a++)s+=w[a];
    for(int a=0;a<p;a++)w[a]/=s;
    free(Sw);
    if(maxerr<1e-10)return 0;
  }
  return 0;
}
