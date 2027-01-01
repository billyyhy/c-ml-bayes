#include "quant_tearsheet.h"
#include "plot.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

int quant_tearsheet_svg(const char *path,const double *equity,int n_bars,
                        const double *weights,int n_assets,
                        const double *gross,const double *net,
                        int ppy,int rolling,int bars_per_month,
                        const char *title){
  if(!path||!equity||n_bars<2) return -1;
  if(ppy<=0) ppy=252;
  if(rolling<2) rolling=63;
  if(bars_per_month<1) bars_per_month=21;
  double *x=malloc((size_t)n_bars*sizeof(double));
  double *dd=malloc((size_t)n_bars*sizeof(double));
  double *rs=malloc((size_t)n_bars*sizeof(double));
  double *gr=malloc((size_t)n_bars*sizeof(double));
  double *nt=malloc((size_t)n_bars*sizeof(double));
  if(!x||!dd||!rs||!gr||!nt){ free(x);free(dd);free(rs);free(gr);free(nt); return -1; }
  double peak=equity[0];
  for(int i=0;i<n_bars;i++){
    x[i]=i;
    if(equity[i]>peak) peak=equity[i];
    dd[i]=peak>0?-(peak-equity[i])/peak*100.0:0;
    if(gross&&net){ gr[i]=gross[i]; nt[i]=net[i]; }
    else if(weights&&n_assets>0){
      double g=0,nn=0;
      for(int j=0;j<n_assets;j++){ double w=weights[(size_t)i*n_assets+j];
        g+=fabs(w); nn+=w; }
      gr[i]=g; nt[i]=nn;
    } else { gr[i]=0; nt[i]=0; }
    /* rolling Sharpe of equity returns, annualised */
    int start=i-rolling+1; if(start<1) start=1;
    int m=0; double mean=0;
    for(int t=start;t<=i;t++) if(equity[t-1]>0){ mean+=equity[t]/equity[t-1]-1; m++; }
    if(m>=10){
      mean/=m; double var=0;
      for(int t=start;t<=i;t++) if(equity[t-1]>0){
        double r=equity[t]/equity[t-1]-1-mean; var+=r*r;
      }
      double sd=sqrt(var/(m-1));
      rs[i]=sd>0?mean/sd*sqrt((double)ppy):0;
    } else rs[i]=0;
  }
  /* monthly (chunk) returns heatmap: rows of 12 chunks */
  int n_chunks=(n_bars-1)/bars_per_month;
  if(n_chunks<1) n_chunks=1;
  int rows=(n_chunks+11)/12;
  double *heat=calloc((size_t)rows*12,sizeof(double));
  char (*rowlab)[16]=malloc((size_t)rows*sizeof(*rowlab));
  const char **rowptrs=malloc((size_t)rows*sizeof(char*));
  static const char *collab[12]={"M1","M2","M3","M4","M5","M6",
                                 "M7","M8","M9","M10","M11","M12"};
  if(!heat||!rowlab||!rowptrs){
    free(x);free(dd);free(rs);free(gr);free(nt);
    free(heat);free(rowlab);free(rowptrs); return -1;
  }
  for(int c=0;c<n_chunks;c++){
    int a=c*bars_per_month, b=a+bars_per_month;
    if(b>=n_bars) b=n_bars-1;
    heat[c]=equity[a]>0?(equity[b]/equity[a]-1)*100.0:0;
  }
  for(int r=0;r<rows;r++){ snprintf(rowlab[r],16,"Y%d",r+1); rowptrs[r]=rowlab[r]; }

  Plot *p=plot_create(1100,900,title?title:"Backtest tearsheet");
  if(!p){ free(x);free(dd);free(rs);free(gr);free(nt);
          free(heat);free(rowlab);free(rowptrs); return -1; }
  plot_set_panel_header(p,1);
  PlotPanel *p1=plot_add_panel(p,0,0,3,2,"Equity");
  plot_set_ylabel(p1,"equity"); plot_set_xlabel(p1,"bar");
  plot_line(p1,x,equity,n_bars,"equity",0);
  PlotPanel *p2=plot_add_panel(p,0,1,3,2,"Drawdown %");
  plot_set_ylabel(p2,"%"); plot_set_xlabel(p2,"bar");
  plot_line(p2,x,dd,n_bars,"drawdown",1);
  PlotPanel *p3=plot_add_panel(p,1,0,3,2,"Rolling Sharpe");
  plot_set_ylabel(p3,"Sharpe"); plot_set_xlabel(p3,"bar");
  plot_line(p3,x,rs,n_bars,"rolling Sharpe",0);
  PlotPanel *p4=plot_add_panel(p,1,1,3,2,"Monthly returns %");
  plot_heatmap_diverging(p4,heat,rows,12,rowptrs,collab,0);
  PlotPanel *p5=plot_add_panel(p,2,0,3,2,"Exposure (gross / net)");
  plot_set_ylabel(p5,"x equity"); plot_set_xlabel(p5,"bar");
  plot_line(p5,x,gr,n_bars,"gross",0);
  plot_line(p5,x,nt,n_bars,"net",2);
  PlotPanel *p6=plot_add_panel(p,2,1,3,2,"Equity (log)");
  plot_set_ylabel(p6,"equity"); plot_set_xlabel(p6,"bar");
  plot_set_ylog(p6,1);
  plot_line(p6,x,equity,n_bars,"equity",0);
  int rc=plot_save(p,path);
  plot_free(p);
  free(x);free(dd);free(rs);free(gr);free(nt);
  free(heat);free(rowlab);free(rowptrs);
  return rc==0?0:-2;
}
