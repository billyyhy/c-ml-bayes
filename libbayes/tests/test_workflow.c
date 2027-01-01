/* Workflow layer tests: template gradients (finite diff), diagnostics
 * against known answers (iid / AR(1) / shifted chains), autotune
 * rules, template parameter recovery, and the centered vs
 * non-centered funnel benchmark (ESS/s). */
#include "bayes.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static int fails=0;
#define CHECK(name,cond) do{ if(cond) printf("PASS %s\n",name); \
    else { printf("FAIL %s\n",name); fails++; } }while(0)

static double grad_err(BayesLogPost lp,void *ctx,const double *th,int dim){
    double *g=malloc(dim*sizeof(double)), *x=malloc(dim*sizeof(double));
    lp(th,g,ctx);
    double mx=0;
    for(int j=0;j<dim;j++){
        double h=1e-6*(1+fabs(th[j]));
        memcpy(x,th,dim*sizeof(double)); x[j]+=h;
        double fp=lp(x,g,ctx); /* g overwritten, recompute below */
        memcpy(x,th,dim*sizeof(double)); x[j]-=h;
        double fm=lp(x,g,ctx);
        lp(th,g,ctx);
        double fd=(fp-fm)/(2*h);
        double e=fabs(fd-g[j])/(1+fabs(g[j]));
        if(e>mx) mx=e;
    }
    free(g); free(x);
    return mx;
}

static void test_gradients(void){
    /* small hierarchical dataset */
    enum { G=4, P=2, N=40 };
    double y[N], X[N*P]; int t_idx[N];
    BayesRng rng; bayes_rng_seed(&rng,11);
    for(int i=0;i<N;i++){
        t_idx[i]=i%G;
        X[i*P]=bayes_rng_normal(&rng); X[i*P+1]=bayes_rng_normal(&rng);
        y[i]=0.3*t_idx[i]+0.5*X[i*P]-0.2*X[i*P+1]+0.7*bayes_rng_normal(&rng);
    }
    BayesHierModel hm={y,X,t_idx,N,G,P,0};
    double th_h[3+G+P]={0.2,-0.4,-0.3, 0.1,-0.2,0.3,0.0, 0.4,-0.1};
    double e1=grad_err(bayes_hier_normal_centered_logpost,&hm,th_h,3+G+P);
    double e2=grad_err(bayes_hier_normal_noncentered_logpost,&hm,th_h,3+G+P);
    hm.nu=5;
    double e3=grad_err(bayes_hier_student_t_centered_logpost,&hm,th_h,3+G+P);
    double e4=grad_err(bayes_hier_student_t_noncentered_logpost,&hm,th_h,3+G+P);
    BayesHierLogistic hl={y,t_idx,X,N,G,P};
    double ybin[N]; for(int i=0;i<N;i++) ybin[i]=(y[i]>0.5);
    hl.y=ybin;
    double th_l[2+G+P]={0.1,-0.5, 0.2,-0.1,0.0,0.3, 0.5,-0.3};
    double e5=grad_err(bayes_hier_logistic_centered_logpost,&hl,th_l,2+G+P);
    BayesStudentT st={y,X,N,P,0,0};           /* nu estimated */
    double th_s[P+2]={0.4,-0.2,-0.3,1.1};
    double e6=grad_err(bayes_student_t_logpost,&st,th_s,P+2);
    st.nu=4;
    double e7=grad_err(bayes_student_t_logpost,&st,th_s,P+1);
    double r[N]; for(int i=0;i<N;i++) r[i]=0.01+0.03*bayes_rng_normal(&rng);
    BayesRobustAlpha ra={r,N,0.02};
    double th_a[3]={0.008,-3.6,1.2};
    double e8=grad_err(bayes_robust_alpha_logpost,&ra,th_a,3);
    printf("  grad errs: hierN-c %.2e hierN-nc %.2e hierT-c %.2e hierT-nc %.2e "
           "hierLog-c %.2e studT-est %.2e studT-fix %.2e alpha %.2e\n",
           e1,e2,e3,e4,e5,e6,e7,e8);
    CHECK("template gradients vs finite diff",
          e1<1e-6&&e2<1e-6&&e3<1e-6&&e4<1e-6&&e5<1e-6&&e6<1e-6&&e7<1e-6&&e8<1e-6);
}

static void test_diagnostics(void){
    enum { C=4, N=1000, D=2 };
    double *d=malloc((size_t)C*N*D*sizeof(double));
    BayesRng rng; bayes_rng_seed(&rng,42);
    for(int c=0;c<C;c++) for(int i=0;i<N;i++){
        d[((size_t)c*N+i)*D+0]=bayes_rng_normal(&rng);
        d[((size_t)c*N+i)*D+1]=2+0.5*bayes_rng_normal(&rng);
    }
    BayesDiagnostics dg;
    int rc=bayes_diagnostics(d,C,N,D,NULL,NULL,&dg);
    printf("  iid: max_rhat=%.4f min_ess_bulk=%.0f min_ess_tail=%.0f "
           "mcse=%.4f warn=%d\n",dg.max_rhat,dg.min_ess_bulk,dg.min_ess_tail,
           dg.mcse_mean[0],dg.warnings);
    CHECK("diagnostics iid: rhat~1, ESS~S",
          rc==0&&dg.max_rhat<1.01&&dg.min_ess_bulk>0.7*C*N&&
          dg.min_ess_tail>0.5*C*N&&dg.warnings==0);
    bayes_diagnostics_free(&dg);
    /* AR(1) phi=0.9: ESS/S ~ (1-phi)/(1+phi) = 0.053 */
    for(int c=0;c<C;c++){
        double x=0;
        for(int i=0;i<N;i++){
            x=0.9*x+sqrt(1-0.81)*bayes_rng_normal(&rng);
            d[((size_t)c*N+i)*D+0]=x;
            d[((size_t)c*N+i)*D+1]=x;
        }
    }
    bayes_diagnostics(d,C,N,D,NULL,NULL,&dg);
    printf("  AR(1) phi=0.9: ess_bulk=%.0f (theory ~%.0f) rhat=%.4f\n",
           dg.ess_bulk[0],C*N*(0.1/1.9),dg.rhat[0]);
    CHECK("diagnostics AR(1) ESS near theory",
          dg.ess_bulk[0]>0.5*C*N*(0.1/1.9)&&dg.ess_bulk[0]<2.0*C*N*(0.1/1.9));
    bayes_diagnostics_free(&dg);
    /* shifted chains: R-hat must flag */
    for(int c=0;c<C;c++) for(int i=0;i<N;i++){
        d[((size_t)c*N+i)*D+0]=c*1.5+0.3*bayes_rng_normal(&rng);
        d[((size_t)c*N+i)*D+1]=bayes_rng_normal(&rng);
    }
    bayes_diagnostics(d,C,N,D,NULL,NULL,&dg);
    printf("  shifted: rhat[0]=%.3f rhat[1]=%.4f warn=%d\n",
           dg.rhat[0],dg.rhat[1],dg.warnings);
    CHECK("diagnostics shifted chains flagged",
          dg.rhat[0]>1.1&&(dg.warnings&BAYES_DIAG_WARN_RHAT)&&dg.n_bad_rhat>=1);
    bayes_diagnostics_free(&dg);
    free(d);
}

static void test_autotune(void){
    BayesDiagnostics dg; memset(&dg,0,sizeof dg);
    dg.chains=4; dg.n_draws=1000; dg.dim=10;
    dg.max_rhat=1.005; dg.min_ess_bulk=900; dg.min_ess_tail=800;
    dg.total_divergences=0; dg.treedepth_frac=0.0;
    BayesNutsConfig cur=bayes_default_nuts_config(10,1,7);
    BayesTuneAdvice adv;
    bayes_autotune(&dg,NULL,0,0,10,&cur,&adv);
    printf("  clean pilot: warmup %d->%d reasons=%d\n",
           cur.warmup,adv.cfg.warmup,adv.reasons);
    CHECK("autotune clean pilot shortens warmup",
          adv.cfg.warmup==500&&(adv.reasons&BAYES_TUNE_SHORTER_WARMUP));
    dg.total_divergences=40; dg.treedepth_frac=0.05; dg.max_rhat=1.05;
    dg.min_ess_bulk=80;
    bayes_autotune(&dg,NULL,0,0,10,&cur,&adv);
    printf("  bad pilot: accept %.2f->%.2f treedepth %d->%d warmup %d->%d\n",
           cur.target_accept,adv.cfg.target_accept,cur.max_treedepth,
           adv.cfg.max_treedepth,cur.warmup,adv.cfg.warmup);
    CHECK("autotune bad pilot raises accept/treedepth/warmup",
          adv.cfg.target_accept>cur.target_accept&&
          adv.cfg.max_treedepth>cur.max_treedepth&&
          adv.cfg.warmup>cur.warmup);
    /* correlated pilot draws -> dense mass */
    enum { C=4,N=500,D=3 };
    double *d=malloc((size_t)C*N*D*sizeof(double));
    BayesRng rng; bayes_rng_seed(&rng,3);
    for(int c=0;c<C;c++) for(int i=0;i<N;i++){
        double z=bayes_rng_normal(&rng);
        d[((size_t)c*N+i)*D+0]=z;
        d[((size_t)c*N+i)*D+1]=0.95*z+0.31*bayes_rng_normal(&rng);
        d[((size_t)c*N+i)*D+2]=bayes_rng_normal(&rng);
    }
    memset(&dg,0,sizeof dg);
    dg.chains=C; dg.n_draws=N; dg.dim=D; dg.max_rhat=1.0;
    dg.min_ess_bulk=1500; dg.total_divergences=0; dg.treedepth_frac=0;
    BayesNutsConfig cur2=bayes_default_nuts_config(D,0,7);
    cur2.dense_mass=0;
    bayes_autotune(&dg,d,C,N,D,&cur2,&adv);
    printf("  correlated pilot: max|corr|=%.3f dense=%d\n",
           adv.max_abs_corr,adv.cfg.dense_mass);
    CHECK("autotune correlated pilot -> dense mass",
          adv.max_abs_corr>0.8&&adv.cfg.dense_mass==1);
    free(d);
}

static void test_templates_recovery(void){
    /* robust alpha: true alpha=0.01, sigma=0.03, heavy tails via t4-ish
     * mixture; skeptical prior sd 0.02 */
    enum { N=240 };
    double r[N];
    BayesRng rng; bayes_rng_seed(&rng,99);
    for(int i=0;i<N;i++){
        double z=bayes_rng_normal(&rng);
        if(i%20==0) z*=4;                     /* outliers */
        r[i]=0.01+0.03*z;
    }
    BayesNutsConfig cfg=bayes_default_nuts_config(3,0,5);
    cfg.warmup=500; cfg.draws=1000; cfg.n_threads=1;
    BayesNutsResult res;
    int rc=bayes_nuts_sample_template(BAYES_TEMPLATE_ROBUST_ALPHA,
                                      r,NULL,NULL,N,0,0,0,0.02,&cfg,NULL,&res);
    BayesDiagnostics dg;
    bayes_diagnostics(res.draws,res.chains,res.n_draws,res.dim,&res,NULL,&dg);
    printf("  robust alpha: mean=%.4f (true 0.01) sd=%.4f nu~%.1f "
           "rhat=%.4f ess=%.0f div=%d\n",dg.mean[0],dg.sd[0],
           2+exp(dg.mean[2]),dg.max_rhat,dg.min_ess_bulk,dg.total_divergences);
    CHECK("robust alpha recovery",
          rc==0&&fabs(dg.mean[0]-0.01)<0.01&&dg.max_rhat<1.05);
    bayes_diagnostics_free(&dg);
    bayes_nuts_result_free(&res);
    /* student-t regression, nu estimated */
    enum { M=300, P=2 };
    double y[M], X[M*P];
    for(int i=0;i<M;i++){
        X[i*P]=1; X[i*P+1]=bayes_rng_normal(&rng);
        double z=bayes_rng_normal(&rng); if(i%25==0) z*=5;
        y[i]=1.0+2.0*X[i*P+1]+0.5*z;
    }
    cfg=bayes_default_nuts_config(P+2,0,6);
    cfg.warmup=500; cfg.draws=1000; cfg.n_threads=1;
    rc=bayes_nuts_sample_template(BAYES_TEMPLATE_STUDENT_T,
                                  y,X,NULL,M,P,0,0,0,&cfg,NULL,&res);
    bayes_diagnostics(res.draws,res.chains,res.n_draws,res.dim,&res,NULL,&dg);
    printf("  student-t: beta=(%.3f,%.3f) true (1,2) sigma=%.3f nu~%.1f\n",
           dg.mean[0],dg.mean[1],exp(dg.mean[2]),2+exp(dg.mean[3]));
    CHECK("student-t regression recovery",
          rc==0&&fabs(dg.mean[0]-1)<0.2&&fabs(dg.mean[1]-2)<0.2);
    bayes_diagnostics_free(&dg);
    bayes_nuts_result_free(&res);
}

/* Funnel benchmark: hierarchical normal, weak group data (few obs per
 * group, small true tau) -- the geometry where centered dies. */
static void bench_funnel(void){
    enum { G=11, PER=3, N=G*PER };
    double y[N]; int t_idx[N];
    BayesRng rng; bayes_rng_seed(&rng,2027);
    double a_true[G];
    for(int j=0;j<G;j++) a_true[j]=0.1*bayes_rng_normal(&rng); /* tau=0.1 */
    for(int i=0;i<N;i++){
        t_idx[i]=i/PER;
        y[i]=a_true[t_idx[i]]+1.0*bayes_rng_normal(&rng);
    }
    const char *names[2]={"centered","non-centered"};
    BayesTemplate tmpl[2]={BAYES_TEMPLATE_HIER_NORMAL_CENTERED,
                           BAYES_TEMPLATE_HIER_NORMAL_NONCENTERED};
    double ess_s[2]={0,0}; int divs[2]={0,0};
    for(int k=0;k<2;k++){
        BayesNutsConfig cfg=bayes_default_nuts_config(3+G,1,123);
        cfg.warmup=1000; cfg.draws=1000; cfg.n_threads=1;
        cfg.dense_mass=0;   /* isolate parameterisation effect */
        BayesNutsResult res;
        clock_t t0=clock();
        int rc=bayes_nuts_sample_template(tmpl[k],y,NULL,t_idx,N,0,G,
                                          0,0,&cfg,NULL,&res);
        double secs=(double)(clock()-t0)/CLOCKS_PER_SEC;
        BayesDiagnostics dg;
        bayes_diagnostics(res.draws,res.chains,res.n_draws,res.dim,&res,NULL,&dg);
        ess_s[k]=dg.min_ess_bulk/secs; divs[k]=dg.total_divergences;
        printf("  funnel %-12s %.2fs minESS=%.0f ESS/s=%.0f div=%d "
               "maxRhat=%.4f tau_mean=%.3f\n",names[k],secs,dg.min_ess_bulk,
               ess_s[k],divs[k],dg.max_rhat,exp(dg.mean[1]));
        CHECK(k==0?"funnel centered runs":"funnel non-centered runs",rc==0);
        bayes_diagnostics_free(&dg);
        bayes_nuts_result_free(&res);
    }
    printf("  funnel ESS/s ratio non-centered/centered = %.2fx\n",
           ess_s[1]/(ess_s[0]>0?ess_s[0]:1e-9));
    CHECK("funnel non-centered ESS/s beats centered",
          ess_s[1]>ess_s[0]);
}

int main(void){
    test_gradients();
    test_diagnostics();
    test_autotune();
    test_templates_recovery();
    bench_funnel();
    printf(fails?"test_workflow: %d FAIL\n":"test_workflow: ALL PASS\n",fails);
    return fails?1:0;
}
