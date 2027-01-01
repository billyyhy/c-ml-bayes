import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import numpy as np
import quant as q

fails = 0
def check(name, cond):
    global fails
    print(f"{name:<45} {'PASS' if cond else 'FAIL'}")
    if not cond: fails += 1

check("Hull call 4.7594", abs(q.bs_call(42,40,0.5,0.20,r=0.10)-4.7594) < 1e-3)
check("Hull put 0.8086", abs(q.bs_put(42,40,0.5,0.20,r=0.10)-0.8086) < 1e-3)
check("IV recovery", abs(q.implied_vol(q.bs_call(100,100,1,0.37,r=0.05),100,100,1,r=0.05)-0.37) < 1e-6)
try:
    q.implied_vol(200,100,100,1,r=0.05); check("IV no solution raises", False)
except ValueError:
    check("IV no solution raises", True)
mdd, dur = q.max_drawdown(np.array([100.,120,60,90,130]))
check("max drawdown 0.5", abs(mdd-0.5) < 1e-12)
cov, mean = q.covariance(np.array([[1.,2],[2,4],[3,6],[4,8]]))
check("covariance vs numpy", np.allclose(cov, np.cov(np.array([[1.,2],[2,4],[3,6],[4,8]]).T)))
w = q.mean_variance(np.array([0.10,0.05]), np.diag([0.04,0.01]), 2.0)
check("mean-variance weights sum 1", abs(w.sum()-1) < 1e-9)
rp = q.risk_parity(np.diag([0.04,0.01]))
check("risk parity inverse vol", np.allclose(rp, [1/3,2/3], atol=1e-6))
bars = np.array([[100,101,99,100,1000],[100,102,99,101,1000],[101,103,100,102,1000]], dtype=float)
res = q.backtest(bars, lambda i,h,c,p: 10.0 if i==0 else p, initial_cash=10000)
check("single backtest equity len", len(res["equity"])==3)
mbars = np.array([[[100,100,100,100,1],[50,50,50,50,1]],
                  [[100,100,100,100,1],[50,50,50,50,1]],
                  [[110,110,110,110,1],[50,50,50,50,1]]], dtype=float)
mres = q.backtest_multi(mbars, lambda i,h,c,p,e: np.array([0.5,0.5]), initial_cash=10000, cost_bps=10)
check("multi backtest runs", len(mres["equity"])==3 and mres["equity"][-1] > 10000)

# --- v2: dividend+split, borrow, constraints, partial fill, WF, tearsheet
bars = np.array([100.,100,98,49]).reshape(-1,1)
r = q.backtest_multi2(bars, lambda i,h,c,p,e: [1.0], initial_cash=10000,
    rebalance_every=10, record_weights=True,
    corp_actions=[{"bar":2,"asset":0,"dividend":2.0},
                  {"bar":3,"asset":0,"split_ratio":2.0}])
check("py dividend+split equity flat", abs(r["equity"][-1]-10000)<1e-9 and abs(r["total_dividends"]-200)<1e-9 and abs(r["final_positions"][0]-200)<1e-9)
r = q.backtest_multi2(np.full((3,1),100.), lambda i,h,c,p,e: [-1.0],
    initial_cash=10000, rebalance_every=10, borrow_rate_annual=0.252)
check("py borrow cost 20", abs(r["total_borrow_cost"]-20)<1e-9)
r = q.backtest_multi2(np.full((2,2),100.), lambda i,h,c,p,e: [2,-1],
    initial_cash=10000, rebalance_every=10, max_weight_per_asset=0.6, max_gross=1.0)
check("py constraints", np.allclose(r["final_positions"],[50,-50]))
vol_bars = np.tile(np.array([100.,100,100,100,100.]),(4,1,1))
r = q.backtest_multi2(vol_bars, lambda i,h,c,p,e: [1.0], initial_cash=10000,
    rebalance_every=10, participation_cap=0.1)
check("py partial fill 30sh", abs(r["final_positions"][0]-30)<1e-9)
rng = np.random.default_rng(7)
n=400
p0=100*np.cumprod(1+np.where(np.arange(n)<200,0.0015,-0.0005)+rng.normal(0,0.005,n))
p1=100*np.cumprod(1+np.where(np.arange(n)<200,-0.0005,0.0015)+rng.normal(0,0.005,n))
mb=np.column_stack([p0,p1])
def mom_factory(lb):
    def strat(i,h,c,p,e):
        if i==0: return [1.0,0.0]
        j=int(np.argmax(h[-1,:,0]/h[max(0,i-lb),:,0]))
        w=[0.0,0.0]; w[j]=1.0; return w
    return strat
rows=q.param_sweep(mb,mom_factory,[5,20,60],initial_cash=100000,rebalance_every=5,cost_bps=5)
check("py sweep 3 rows", len(rows)==3 and all(np.isfinite(x["sharpe"]) for x in rows))
wf=q.walk_forward(mb,mom_factory,[5,20,60],150,50,initial_cash=100000,rebalance_every=5,cost_bps=5)
check("py walk-forward folds/oos", len(wf["best_param"])==5 and len(wf["oos_equity"])==250)
check("py DSR in [0,1]", 0<=wf["deflated_sharpe"]<=1)
check("py deflated_sharpe trials", q.deflated_sharpe(np.tile([0.006,-0.003],126),1) > q.deflated_sharpe(np.tile([0.006,-0.003],126),1000))
r = q.backtest_multi2(mb, mom_factory(20), initial_cash=100000, rebalance_every=5, record_weights=True)
try:
    out=q.tearsheet(r,"/tmp/libquant_tearsheet_py.svg")
    svg=open(out).read()
    check("py tearsheet svg", "<svg" in svg and "Monthly returns" in svg and "Exposure" in svg)
except RuntimeError as exc:
    print("tearsheet skipped:",exc)

# Fourier pricing
bs_m = q.fourier_model("bs", sigma=0.2)
check("py cos bs", abs(q.cos_price(bs_m,100,100,1,r=0.03,q=0.01)-q.bs_call(100,100,1,sigma=0.2,r=0.03,q=0.01))<1e-9)
h_m = q.fourier_model("heston", v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7)
check("py heston cos vs lewis", abs(q.cos_price(h_m,100,100,1,r=0.03,q=0.01)-q.lewis_price(h_m,100,100,1,r=0.03,q=0.01))<1e-8)
check("py cf anchors", abs(q.cf_log_return(h_m,1,0,r=0.03,q=0.01)-1)<1e-12 and abs(q.cf_log_return(h_m,1,-1j,r=0.03,q=0.01)-np.exp(0.02))<1e-10)
g = q.cos_greeks(h_m,100,100,1,r=0.03,q=0.01)
check("py cos greeks sane", 0<g["delta"]<1 and g["gamma"]>0)
strikes, calls = q.carr_madan_curve(h_m,100,1,r=0.03,q=0.01,n=4096)
check("py carr-madan curve", len(strikes)==4096 and np.all(np.diff(strikes)>0))
check("py carr-madan price", abs(q.carr_madan_price(bs_m,100,100,1,r=0.03,q=0.01)-q.bs_call(100,100,1,sigma=0.2,r=0.03,q=0.01))<1e-4)
vg_m = q.fourier_model("vg", sigma=0.2, nu=0.2, theta=-0.1)
check("py vg cos vs lewis", abs(q.cos_price(vg_m,100,100,1,r=0.03)-q.lewis_price(vg_m,100,100,1,r=0.03))<1e-8)

print("ALL PYTHON PASS" if fails==0 else f"{fails} FAILURES")
sys.exit(1 if fails else 0)
