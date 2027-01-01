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
print("ALL PYTHON PASS" if fails==0 else f"{fails} FAILURES")
sys.exit(1 if fails else 0)
