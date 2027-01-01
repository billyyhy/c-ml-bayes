#include "bayes.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

void bayes_gauss_approx_free(BayesGaussApprox *a){
    if(!a) return; free(a->mean); free(a->sd); free(a->cov);
    a->mean=a->sd=a->cov=NULL;
}
static int alloc_approx(BayesGaussApprox *out,int dim){
    out->mean=calloc(dim,sizeof(double)); out->sd=calloc(dim,sizeof(double));
    out->cov=calloc((size_t)dim*dim,sizeof(double)); out->dim=dim; out->elbo=0; out->iters=0;
    return (out->mean&&out->sd&&out->cov)?0:-1;
}

/* ADVI with Adam on variational params.
 * mean-field: phi=[m, log_s]; full-rank: phi=[m, L entries (diag as log)].
 * ELBO grad via reparameterization: theta=m+L eps (or m+s*eps). */
int bayes_advi(BayesLogPost lp, void *ctx, int dim, int full_rank,
               int iters, int samples_per_iter, double lr,
               unsigned long long seed, BayesGaussApprox *out){
    int nL = full_rank ? dim*(dim+1)/2 : dim;
    int np = dim + nL;
    double *phi=calloc(np,sizeof(double)), *g=calloc(np,sizeof(double));
    double *mt=calloc(np,sizeof(double)), *vt=calloc(np,sizeof(double));
    double *theta=malloc(dim*sizeof(double)), *eps=malloc(dim*sizeof(double));
    double *grad=malloc(dim*sizeof(double)), *L=calloc((size_t)dim*dim,sizeof(double));
    if(!phi||!g||!mt||!vt||!theta||!eps||!grad||!L) return -1;
    for(int i=0;i<dim;i++) phi[dim+(full_rank? i*(i+1)/2+i : i)] = -0.5; /* s~0.6 */
    BayesRng rng; bayes_rng_seed(&rng,seed);
    double elbo=0;
    for(int it=1; it<=iters; it++){
        memset(g,0,np*sizeof(double)); elbo=0;
        /* build L */
        memset(L,0,(size_t)dim*dim*sizeof(double));
        if(full_rank){ int idx=0;
            for(int i=0;i<dim;i++) for(int j=0;j<=i;j++,idx++)
                L[i*dim+j] = (i==j)? exp(phi[dim+idx]) : phi[dim+idx];
        } else for(int i=0;i<dim;i++) L[i*dim+i]=exp(phi[dim+i]);
        double logdet=0; for(int i=0;i<dim;i++) logdet+=log(L[i*dim+i]);
        for(int s=0;s<samples_per_iter;s++){
            for(int i=0;i<dim;i++) eps[i]=bayes_rng_normal(&rng);
            for(int i=0;i<dim;i++){ double v=phi[i];
                for(int j=0;j<=i;j++) v+=L[i*dim+j]*eps[j]; theta[i]=v; }
            double val=lp(theta,grad,ctx);
            elbo += (val + logdet + 0.5*dim*log(2*M_PI) )/samples_per_iter;
            /* dELBO/dm = grad; dELBO/dL = grad eps' + L^-T */
            for(int i=0;i<dim;i++) g[i]+=grad[i]/samples_per_iter;
            if(full_rank){ int idx=0;
                /* L^-T via solving L^T Y=I columns */
                double *Y=calloc((size_t)dim*dim,sizeof(double));
                for(int col=0;col<dim;col++)
                    for(int i=dim-1;i>=0;i--){ double v=(i==col);
                        for(int k=i+1;k<dim;k++) v-=L[k*dim+i]*Y[k*dim+col];
                        Y[i*dim+col]=v/L[i*dim+i]; }
                for(int i=0;i<dim;i++) for(int j=0;j<=i;j++,idx++){
                    double d = grad[i]*eps[j] + Y[i*dim+j];
                    if(i==j) d *= L[i*dim+i]; /* log-diag chain rule */
                    g[dim+idx]+=d/samples_per_iter;
                }
                free(Y);
            } else for(int i=0;i<dim;i++)
                g[dim+i] += (grad[i]*eps[i]*L[i*dim+i] + 1.0)/samples_per_iter;
        }
        double b1=0.9,b2=0.999;
        for(int i=0;i<np;i++){
            mt[i]=b1*mt[i]+(1-b1)*g[i]; vt[i]=b2*vt[i]+(1-b2)*g[i]*g[i];
            double mh=mt[i]/(1-pow(b1,it)), vh=vt[i]/(1-pow(b2,it));
            phi[i]+=lr*mh/(sqrt(vh)+1e-8);
        }
    }
    if(alloc_approx(out,dim)!=0) return -1;
    memset(L,0,(size_t)dim*dim*sizeof(double));
    if(full_rank){ int idx=0;
        for(int i=0;i<dim;i++) for(int j=0;j<=i;j++,idx++)
            L[i*dim+j]=(i==j)?exp(phi[dim+idx]):phi[dim+idx];
    } else for(int i=0;i<dim;i++) L[i*dim+i]=exp(phi[dim+i]);
    for(int i=0;i<dim;i++){ out->mean[i]=phi[i];
        for(int j=0;j<dim;j++){ double v=0;
            for(int k=0;k<dim;k++) v+=L[i*dim+k]*L[j*dim+k];
            out->cov[i*dim+j]=v; }
        out->sd[i]=sqrt(out->cov[i*dim+i]); }
    out->elbo=elbo; out->iters=iters;
    free(phi);free(g);free(mt);free(vt);free(theta);free(eps);free(grad);free(L);
    return 0;
}

/* L-BFGS maximization of lp. Returns final point; optionally records
 * path points (max_path x dim) and values. */
static int lbfgs_max(BayesLogPost lp,void*ctx,int dim,double*x,
                     double*path,double*path_val,int max_path,int*n_path){
    const int m=10, maxit=500;
    double *g=malloc(dim*sizeof(double)), *d=malloc(dim*sizeof(double));
    double *S=malloc((size_t)m*dim*sizeof(double)), *Y=malloc((size_t)m*dim*sizeof(double));
    double *rho=malloc(m*sizeof(double)), *alpha=malloc(m*sizeof(double));
    double *xn=malloc(dim*sizeof(double)), *gn=malloc(dim*sizeof(double)), *q=malloc(dim*sizeof(double));
    double f=lp(x,g,ctx); int cnt=0, npth=0;
    if(path&&max_path>0){ memcpy(path,x,dim*sizeof(double)); path_val[0]=f; npth=1; }
    for(int it=0;it<maxit;it++){
        double gnorm=0; for(int i=0;i<dim;i++) gnorm+=g[i]*g[i];
        if(sqrt(gnorm)<1e-8) break;
        memcpy(q,g,dim*sizeof(double));
        int k = cnt<m?cnt:m;
        for(int i=k-1;i>=0;i--){ int idx=(cnt-1-i)%m; if(idx<0)idx+=m;
            double a=0; for(int j=0;j<dim;j++) a+=S[idx*dim+j]*q[j];
            alpha[i]=rho[idx]*a;
            for(int j=0;j<dim;j++) q[j]-=alpha[i]*Y[idx*dim+j]; }
        double gamma=1.0;
        if(cnt>0){ int idx=(cnt-1)%m; double sy=0,yy=0;
            for(int j=0;j<dim;j++){ sy+=S[idx*dim+j]*Y[idx*dim+j]; yy+=Y[idx*dim+j]*Y[idx*dim+j]; }
            if(yy>0) gamma=sy/yy; }
        for(int j=0;j<dim;j++) d[j]=gamma*q[j];
        for(int i=0;i<k;i++){ int idx=(cnt-k+i)%m; if(idx<0)idx+=m;
            double b=0; for(int j=0;j<dim;j++) b+=Y[idx*dim+j]*d[j];
            double coef=alpha[k-1-i]-rho[idx]*b;
            for(int j=0;j<dim;j++) d[j]+=coef*S[idx*dim+j]; }
        /* d should be ascent direction for maximization: q started as g,
         * L-BFGS two-loop gives H*g with H~inverse Hessian of -f if
         * Y = -(g_new-g_old). We store Y that way below. */
        double gd=0; for(int i=0;i<dim;i++) gd+=g[i]*d[i];
        if(!(gd>0)){ memcpy(d,g,dim*sizeof(double)); gd=gnorm; cnt=0; }
        double step=1.0, fn=f; int ok=0;
        for(int ls=0;ls<50;ls++){
            for(int i=0;i<dim;i++) xn[i]=x[i]+step*d[i];
            fn=lp(xn,gn,ctx);
            if(isfinite(fn)&&fn>=f+1e-4*step*gd){ ok=1; break; }
            step*=0.5;
        }
        if(!ok) break;
        int idx=cnt%m; double sy=0;
        for(int i=0;i<dim;i++){ S[idx*dim+i]=xn[i]-x[i]; Y[idx*dim+i]=-(gn[i]-g[i]);
            sy+=S[idx*dim+i]*Y[idx*dim+i]; }
        if(sy>1e-12){ rho[idx]=1.0/sy; cnt++; } else cnt=0;
        memcpy(x,xn,dim*sizeof(double)); memcpy(g,gn,dim*sizeof(double)); f=fn;
        if(path&&npth<max_path){ memcpy(path+npth*dim,x,dim*sizeof(double));
            path_val[npth]=f; npth++; }
    }
    if(n_path) *n_path=npth;
    free(g);free(d);free(S);free(Y);free(rho);free(alpha);free(xn);free(gn);free(q);
    return 0;
}

/* cov = inv(-H), H numeric from gradient differences. */
static int cov_from_hessian(BayesLogPost lp,void*ctx,int dim,const double*x,double*cov){
    double *H=malloc((size_t)dim*dim*sizeof(double));
    double *xp=malloc(dim*sizeof(double)), *gp=malloc(dim*sizeof(double)), *gm=malloc(dim*sizeof(double));
    for(int j=0;j<dim;j++){
        double h=1e-5*(1+fabs(x[j]));
        memcpy(xp,x,dim*sizeof(double)); xp[j]+=h; lp(xp,gp,ctx);
        memcpy(xp,x,dim*sizeof(double)); xp[j]-=h; lp(xp,gm,ctx);
        for(int i=0;i<dim;i++) H[i*dim+j]=(gp[i]-gm[i])/(2*h);
    }
    { double *Hs=malloc((size_t)dim*dim*sizeof(double));
      for(int i=0;i<dim;i++) for(int j=0;j<dim;j++)
          Hs[i*dim+j]=-0.5*(H[i*dim+j]+H[j*dim+i]);
      memcpy(H,Hs,(size_t)dim*dim*sizeof(double)); free(Hs); }
    /* invert via Cholesky with jitter escalation */
    double *L=malloc((size_t)dim*dim*sizeof(double));
    double jit=0; int ok=-1;
    for(int t=0;t<8;t++){
        double *A=malloc((size_t)dim*dim*sizeof(double));
        memcpy(A,H,(size_t)dim*dim*sizeof(double));
        for(int i=0;i<dim;i++) A[i*dim+i]+=jit;
        ok=bayes_cholesky(A,dim,L); free(A);
        if(ok==0) break; jit = jit? jit*10 : 1e-8;
    }
    if(ok!=0){ free(H);free(xp);free(gp);free(gm);free(L); return -1; }
    for(int col=0;col<dim;col++){
        double *e=calloc(dim,sizeof(double)), *z=malloc(dim*sizeof(double)), *sol=malloc(dim*sizeof(double));
        e[col]=1; bayes_solve_lower(L,dim,e,z);
        /* solve L^T sol = z */
        for(int i=dim-1;i>=0;i--){ double s=z[i];
            for(int k=i+1;k<dim;k++) s-=L[k*dim+i]*sol[k]; sol[i]=s/L[i*dim+i]; }
        for(int i=0;i<dim;i++) cov[i*dim+col]=sol[i];
        free(e);free(z);free(sol);
    }
    free(H);free(xp);free(gp);free(gm);free(L);
    return 0;
}

int bayes_laplace(BayesLogPost lp, void *ctx, int dim, const double *init,
                  BayesGaussApprox *out){
    double *x=calloc(dim,sizeof(double));
    if(init) memcpy(x,init,dim*sizeof(double));
    lbfgs_max(lp,ctx,dim,x,NULL,NULL,0,NULL);
    if(alloc_approx(out,dim)!=0){ free(x); return -1; }
    memcpy(out->mean,x,dim*sizeof(double));
    int rc=cov_from_hessian(lp,ctx,dim,x,out->cov);
    for(int i=0;i<dim;i++) out->sd[i]=sqrt(fmax(out->cov[i*dim+i],0));
    double *g=malloc(dim*sizeof(double)); out->elbo=lp(x,g,ctx); free(g);
    free(x); return rc;
}

int bayes_pathfinder(BayesLogPost lp, void *ctx, int dim, const double *init,
                     BayesGaussApprox *out){
    /* Simplified Pathfinder: L-BFGS path; at each path point build a
     * diagonal Laplace approx and score by ELBO estimate
     * lp(mu)+0.5*sum(log(2pi e var_i)); pick best. Full Pathfinder
     * uses full inverse-Hessian estimates along the path and
     * importance resampling - not implemented, hence "simplified". */
    int max_path=200;
    double *x=calloc(dim,sizeof(double));
    if(init) memcpy(x,init,dim*sizeof(double));
    double *path=malloc((size_t)max_path*dim*sizeof(double));
    double *pval=malloc(max_path*sizeof(double)); int npth=0;
    lbfgs_max(lp,ctx,dim,x,path,pval,max_path,&npth);
    if(alloc_approx(out,dim)!=0){ free(x);free(path);free(pval); return -1; }
    double best=-1e300; int besti=npth-1;
    double *cov=malloc((size_t)dim*dim*sizeof(double));
    for(int p=0;p<npth;p++){
        if(cov_from_hessian(lp,ctx,dim,path+p*dim,cov)!=0) continue;
        double elbo=pval[p];
        for(int i=0;i<dim;i++) elbo+=0.5*log(2*M_PI*M_E*fmax(cov[i*dim+i],1e-12));
        if(elbo>best){ best=elbo; besti=p;
            memcpy(out->cov,cov,(size_t)dim*dim*sizeof(double)); }
    }
    memcpy(out->mean,path+besti*dim,dim*sizeof(double));
    for(int i=0;i<dim;i++) out->sd[i]=sqrt(fmax(out->cov[i*dim+i],0));
    out->elbo=best; out->iters=npth;
    free(x);free(path);free(pval);free(cov);
    return 0;
}
