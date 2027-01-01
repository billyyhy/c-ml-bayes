import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import numpy as np
import libts as ts

fails = 0
def check(name, cond):
    global fails
    print(f"{name:<48} {'PASS' if cond else 'FAIL'}")
    if not cond: fails += 1

# --- utilities / hand values ---
# Acklam guess alone errs ~1.8e-4 at p=0.975; Halley refinement
# against erfc must bring it under 1e-9 (measured <1e-12).
# Reference values: statistics.NormalDist().inv_cdf (high precision).
_qref = {0.975: 1.959963984540054, 0.025: -1.959963984540054,
         0.9: 1.2815515655446004, 0.75: 0.6744897501960817,
         0.001: -3.090232306167813, 0.995: 2.5758293035489004,
         1e-6: -4.753424308822899, 1 - 1e-6: 4.753424308817089,
         1e-10: -6.361340902404056, 0.5: 0.0}
_qerr = max(abs(ts.norm_quantile(p) - v) for p, v in _qref.items())
print(f"  norm_quantile max err vs reference {_qerr:.2e}")
check("norm_quantile Halley-refined <1e-9", _qerr < 1e-9)
check("mean/var hand", ts.mean([1, 2, 3, 4]) == 2.5 and abs(ts.var([1, 2, 3, 4]) - 5 / 3) < 1e-12)
r1, r2 = ts.Rng(42), ts.Rng(42)
check("rng deterministic", np.array_equal(r1.normal(100), r2.normal(100)))
check("rng uniform in [0,1)", np.all((ts.Rng(1).uniform(1000) >= 0) & (ts.Rng(1).uniform(1000) < 1)))

# ACF hand: y=1..4, c0=1.25, c1=0.3125 -> r1=0.25; pacf[1]=r1
a, cov = ts.acf([1., 2, 3, 4], 2, acvf=True)
check("acf hand r1=0.25", a[0] == 1.0 and abs(a[1] - 0.25) < 1e-12 and abs(cov[0] - 1.25) < 1e-12)
check("pacf hand pacf1=r1", abs(ts.pacf([1., 2, 3, 4], 2)[1] - 0.25) < 1e-12)

# OLS exact: y = 1 + 2x
x = np.arange(10.)
fit = ts.ols(np.column_stack([np.ones(10), x]), 1 + 2 * x)
check("ols exact beta/sigma2", np.allclose(fit["beta"], [1, 2], atol=1e-9) and fit["sigma2"] < 1e-20)

# --- AR(2) recovery (C test settings: phi=(0.5,0.3), mu=2, n=5000) ---
rng = np.random.default_rng(2027)
n = 5000
e = rng.normal(size=n + 200)
y = np.zeros(n + 200)
for t in range(2, n + 200):
    y[t] = 2 * (1 - 0.5 - 0.3) + 0.5 * y[t - 1] + 0.3 * y[t - 2] + e[t]
y = y[200:]
yw, ols_ar = ts.ar_yule_walker(y, 2), ts.ar_ols(y, 2)
print(f"  AR(2) YW phi={yw['phi']} OLS phi={ols_ar['phi']} mu={ols_ar['mean']:.3f} sigma2={ols_ar['sigma2']:.3f}")
check("AR(2) YW recovery", np.all(np.abs(yw["phi"] - [0.5, 0.3]) < 0.05))
check("AR(2) OLS recovery", np.all(np.abs(ols_ar["phi"] - [0.5, 0.3]) < 0.05)
      and abs(ols_ar["mean"] - 2.0) < 0.2 and abs(ols_ar["sigma2"] - 1.0) < 0.08)

# ACF/PACF vs theory on the same AR(2): r1 = phi1/(1-phi2) = 0.714
check("AR(2) acf1/pacf vs theory", abs(ts.acf(y, 3)[1] - 0.714) < 0.04
      and abs(ts.pacf(y, 3)[2] - 0.30) < 0.04 and abs(ts.pacf(y, 3)[3]) < 0.04)

# --- ARMA(1,1) CSS recovery (phi=0.6, theta=0.4, mu=1, n=5000) ---
e = rng.normal(size=n + 200)
y = np.zeros(n + 200)
for t in range(1, n + 200):
    y[t] = 1 * (1 - 0.6) + 0.6 * y[t - 1] + e[t] + 0.4 * e[t - 1]
y = y[200:]
m = ts.arma_css(y, 1, 1)
print(f"  ARMA(1,1) phi={m['phi'][0]:.3f} theta={m['theta'][0]:.3f} mu={m['mean']:.3f} sigma2={m['sigma2']:.3f}")
check("ARMA(1,1) CSS recovery", abs(m["phi"][0] - 0.6) < 0.08
      and abs(m["theta"][0] - 0.4) < 0.08 and abs(m["sigma2"] - 1.0) < 0.08)
check("arma_css_value at fit == css", abs(ts.arma_css_value(y, m) - m["css"]) < 1e-6 * m["css"])
mean_fc, var_fc = ts.arma_forecast(y, m, 5)
check("ARMA forecast shapes/var grows", mean_fc.shape == (5,) and var_fc[-1] > var_fc[0] > 0)

# AR(1) forecast hand values (C test): phi=0.7, y_T=3, mean 0, sigma2 1
mean_fc, var_fc = ts.arma_forecast(np.full(5, 3.0),
    {"p": 1, "q": 0, "mean": 0.0, "phi": [0.7], "theta": [], "sigma2": 1.0}, 20)
check("AR(1) fc h1 mean 2.1 var 1", abs(mean_fc[0] - 2.1) < 1e-9 and abs(var_fc[0] - 1.0) < 1e-9)
check("AR(1) fc var -> 1/(1-0.49)", abs(var_fc[19] - 1 / (1 - 0.49)) < 0.01 and abs(mean_fc[19]) < 0.01)
lo, hi = ts.forecast_interval([0.0], [1.0], 0.95)
check("forecast interval 95% hand", abs(lo[0] + 1.959964) < 5e-4 and abs(hi[0] - 1.959964) < 5e-4)

# --- GARCH(1,1) recovery (omega=0.05, alpha=0.10, beta=0.85, n=8000) ---
n = 8000
z = rng.normal(size=n + 500)
y = np.zeros(n + 500)
s2 = 0.05 / (1 - 0.10 - 0.85)
for t in range(n + 500):
    y[t] = np.sqrt(s2) * z[t]
    s2 = 0.05 + 0.10 * y[t] ** 2 + 0.85 * s2
y = y[500:]
g = ts.garch_fit(y)
ll_true = ts.garch_loglik(y, 0.0, 0.05, 0.10, 0.85)
print(f"  GARCH omega={g['omega']:.4f} alpha={g['alpha']:.3f} beta={g['beta']:.3f} ll={g['loglik']:.1f} (true {ll_true:.1f})")
check("GARCH alpha/beta/omega recovery", abs(g["alpha"] - 0.10) < 0.05
      and abs(g["beta"] - 0.85) < 0.07 and abs(g["omega"] - 0.05) < 0.04)
check("GARCH constraints + ll >= true-1", g["alpha"] + g["beta"] < 1 and g["omega"] > 0
      and g["loglik"] >= ll_true - 1.0)
ll, s2_filt = ts.garch_loglik(y, g["mean"], g["omega"], g["alpha"], g["beta"], return_sigma2=True)
vf = ts.garch_forecast_var(g, s2_filt[-1], y[-1] - g["mean"], 50)
uncond = g["omega"] / (1 - g["alpha"] - g["beta"])
check("GARCH var forecast mean-reverts", abs(vf[49] - uncond) < 0.05 * uncond + 0.01)

# --- Kalman local level (sigma_eps2=1, sigma_eta2=0.09, n=3000) ---
n = 3000
mu = np.cumsum(rng.normal(scale=0.3, size=n))
y = mu + rng.normal(size=n)
km = ts.kalman_fit(y, trend=False)
print(f"  Kalman LL eps2={km['sigma_eps2']:.3f} eta2={km['sigma_eta2']:.3f}")
check("Kalman LL variance recovery", abs(km["sigma_eps2"] - 1.0) < 0.25
      and 0.04 < km["sigma_eta2"] < 0.18)
filt = ts.kalman_filter(y, km)
sm = ts.kalman_smooth(y, km)
mse = lambda v: float(np.mean((v - mu) ** 2))
print(f"  level MSE obs={mse(y):.3f} filt={mse(filt['a_filt'][:,0]):.3f} smooth={mse(sm['a_smooth'][:,0]):.3f}")
check("Kalman smoother beats filter beats obs",
      mse(sm["a_smooth"][:, 0]) < mse(filt["a_filt"][:, 0]) < mse(y))
check("Kalman filter shapes/loglik", filt["a_filt"].shape == (n, 1)
      and abs(filt["loglik"] - km["loglik"]) < 1e-6)
mean_fc, var_fc = ts.kalman_forecast(y, km, h=5)
check("Kalman forecast var grows", var_fc[-1] > var_fc[0] > 0)
# local linear trend fit runs, 2-state filter
llt = ts.kalman_fit(np.cumsum(0.2 + rng.normal(scale=0.5, size=1000)), trend=True)
check("Kalman LLT fit + 2-state filter",
      ts.kalman_filter(y, llt)["a_filt"].shape == (n, 2) and llt["sigma_eps2"] > 0)

# --- ADF: stationary rejects, crit values near MacKinnon ---
y_stat = np.zeros(500)
e = rng.normal(size=500)
for t in range(1, 500):
    y_stat[t] = 0.7 * y_stat[t - 1] + e[t]
a = ts.adf(y_stat)
print(f"  ADF stat={a['stat']:.2f} crit5={a['crit'][1]:.2f} lags={a['lags']}")
check("ADF rejects unit root (AR phi=0.7)", a["stat"] < a["crit"][1])
check("ADF const crit5 ~ -2.86", abs(a["crit"][1] - (-2.86)) < 0.03)
rw = np.cumsum(rng.normal(size=1000))
check("ADF trend crit5 ~ -3.41", abs(ts.adf(rw, trend="trend")["crit"][1] - (-3.41)) < 0.03)
check("ADF none/const/trend run", all(
    np.isfinite(ts.adf(rw, lags=2, trend=t)["stat"]) for t in ("none", "const", "trend")))

# --- block bootstrap ---
y_iid = rng.normal(1.0, 2.0, size=2000)
b = ts.block_bootstrap_mean(y_iid, block_len=1, reps=2000, seed=7, n_threads=1)
theory = 2.0 / np.sqrt(2000)
print(f"  iid bootstrap se={b['se']:.4f} theory={theory:.4f} CI=[{b['ci_lo']:.3f},{b['ci_hi']:.3f}]")
check("iid bootstrap SE ~ theory", abs(b["se"] / theory - 1) < 0.15)
check("bootstrap CI covers mean", b["ci_lo"] < y_iid.mean() < b["ci_hi"])
b4 = ts.block_bootstrap_mean(y_iid, block_len=1, reps=2000, seed=7, n_threads=4)
check("bootstrap bitwise thread-invariant",
      np.array_equal(b["reps"], b4["reps"]) and b["se"] == b4["se"])
y_ar = np.zeros(2000)
e = rng.normal(size=2000)
for t in range(1, 2000):
    y_ar[t] = 0.8 * y_ar[t - 1] + e[t]
se_iid = ts.block_bootstrap_mean(y_ar, 1, reps=2000, seed=7, n_threads=1)["se"]
se_blk = ts.block_bootstrap_mean(y_ar, 20, reps=2000, seed=7, n_threads=1)["se"]
print(f"  AR(1) phi=0.8 iid SE={se_iid:.4f} block(20) SE={se_blk:.4f} ratio={se_blk/se_iid:.2f}")
check("block SE >> iid SE under autocorrelation", 1.8 < se_blk / se_iid < 4.5)

# --- error paths ---
try:
    ts.ols(np.ones((3, 2)), [1.0, 2.0]); check("ols shape mismatch raises", False)
except ValueError:
    check("ols shape mismatch raises", True)
try:
    ts.block_bootstrap_mean(y_iid, block_len=0); check("block_len=0 raises", False)
except ValueError:
    check("block_len=0 raises", True)

print(f"\n{'ALL PASS' if fails == 0 else str(fails) + ' FAILURES'}")
sys.exit(1 if fails else 0)
