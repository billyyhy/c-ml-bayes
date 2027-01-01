import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import numpy as np
import libstats as ls

fails = 0
def check(name, cond):
    global fails
    print(f"{name:<48} {'PASS' if cond else 'FAIL'}")
    if not cond: fails += 1

# --- special functions (hand values from C test) ---
check("chi2_sf df=1 95th pct", abs(ls.chi2_sf(3.841458820694124, 1) - 0.05) < 1e-9)
check("gammainc P+Q=1", abs(ls.gammainc_p(2.5, 3.1) + ls.gammainc_q(2.5, 3.1) - 1) < 1e-12)
check("norm quantile/cdf round trip", abs(ls.norm_quantile(0.975) - 1.959963984540054) < 1e-9
      and abs(ls.norm_cdf(ls.norm_quantile(0.83)) - 0.83) < 1e-12)

# --- Kaplan-Meier hand example (C test): S = 5/6, 2/3, 4/9, 0 ---
km = ls.km_fit([1, 2, 2, 3, 4, 5], [1, 1, 0, 1, 0, 1])
check("KM survival hand", np.allclose(km.survival, [5/6, 2/3, 4/9, 0], atol=1e-12)
      and np.allclose(km.time, [1, 2, 3, 5]))
check("KM Greenwood var/se hand", abs(km.variance[1] - 0.037037037037037) < 1e-12
      and abs(km.std_err[2] - np.sqrt(0.049382716049383)) < 1e-12)
check("KM log-log CI hand", abs(km.ci_lower[1] - 0.194616636806235) < 1e-9
      and abs(km.ci_upper[1] - 0.904434164322516) < 1e-9
      and abs(km.ci_lower[2] - 0.066186753146412) < 1e-9)
check("KM risk/event/censored counts", km.n_risk[1] == 5 and km.n_event[1] == 1
      and km.n_censored[1] == 1)
check("KM survival_at step + array", km.survival_at(0.5) == 1.0
      and abs(km.survival_at(2.5) - 2/3) < 1e-12
      and np.allclose(km.survival_at([0.5, 2.5, 99]), [1, 2/3, 0]))
check("KM restricted mean tau=4 hand", abs(km.restricted_mean(4.0) - 2.944444444444445) < 1e-12)
check("KM median hand", km.median() == 3.0)
km.close()
try:
    km.median(); check("closed KmResult raises", False)
except ValueError:
    check("closed KmResult raises", True)
check("KM arrays survive close", np.allclose(km.survival, [5/6, 2/3, 4/9, 0]))

# --- log-rank hand example: O1=3, E1=1.15, V=0.6775, chi2=5.05166 ---
r = ls.logrank_test([1, 2, 3, 4, 5, 6], [1]*6, [1, 1, 1, 0, 0, 0])
print(f"  logrank chi2={r['chi2']:.5f} p={r['p_value']:.5f}")
check("log-rank hand O/E/V/chi2/p", r["observed1"] == 3.0
      and abs(r["expected1"] - 1.15) < 1e-12 and abs(r["variance"] - 0.6775) < 1e-12
      and abs(r["chi2"] - 5.051660516605167) < 1e-9
      and abs(r["p_value"] - 0.024602349953642) < 1e-9)
r = ls.logrank_test([1, 2, 3, 1, 2, 3], [1]*6, [1, 1, 1, 0, 0, 0])
check("log-rank identical groups chi2=0 p=1", abs(r["chi2"]) < 1e-12 and r["p_value"] == 1.0)

# --- parametric known values ---
check("weibull R/h/mean/median k=2 lam=100",
      abs(ls.weibull_reliability(100, 2, 100) - np.exp(-1)) < 1e-12
      and abs(ls.weibull_hazard(100, 2, 100) - 0.02) < 1e-12
      and abs(ls.weibull_mean(2, 100) - 88.6226925452758) < 1e-9
      and abs(ls.weibull_median(2, 100) - 83.2554611157608) < 1e-9)
check("weibull reliability array t",
      np.allclose(ls.weibull_reliability([0, 100], 2, 100), [1, np.exp(-1)]))
check("lognormal R/h/mean/median mu=0 sigma=1",
      abs(ls.lognormal_reliability(1, 0, 1) - 0.5) < 1e-12
      and abs(ls.lognormal_hazard(1, 0, 1) - 0.797884560802865) < 1e-12
      and abs(ls.lognormal_mean(0, 1) - 1.648721270700128) < 1e-12
      and ls.lognormal_median(0, 1) == 1.0)

rng = np.random.default_rng(2027)

# --- Weibull recovery (k=1.5, lambda=100, censor U(0,300), n=2000) ---
n = 2000
t_event = 100 * (-np.log(rng.uniform(size=n))) ** (1 / 1.5)
t_cens = 300 * rng.uniform(size=n)
e = (t_event <= t_cens).astype(int)
t = np.minimum(t_event, t_cens)
w = ls.weibull_fit(t, e)
print(f"  Weibull k={w['shape']:.3f} (se {w['se_shape']:.3f}) lambda={w['scale']:.1f} (se {w['se_scale']:.1f}) censored {(e==0).sum()}/{n}")
check("weibull recovery", abs(w["shape"] - 1.5) < 0.18 and abs(w["scale"] - 100) < 12
      and abs(w["shape"] - 1.5) < 3.5 * w["se_shape"]
      and abs(w["scale"] - 100) < 3.5 * w["se_scale"] and w["converged"])
check("weibull MTBF close", abs(ls.weibull_mean(w["shape"], w["scale"])
                                - ls.weibull_mean(1.5, 100)) < 12)

# --- lognormal recovery (mu=4, sigma=0.5, censor U(0,200), n=2000) ---
t_event = np.exp(4.0 + 0.5 * rng.normal(size=n))
t_cens = 200 * rng.uniform(size=n)
e = (t_event <= t_cens).astype(int)
t = np.minimum(t_event, t_cens)
ln = ls.lognormal_fit(t, e)
print(f"  lognormal mu={ln['mu']:.3f} sigma={ln['sigma']:.3f} censored {(e==0).sum()}/{n}")
check("lognormal recovery", abs(ln["mu"] - 4.0) < 0.09 and abs(ln["sigma"] - 0.5) < 0.07
      and abs(ln["mu"] - 4.0) < 3.5 * ln["se_mu"])

# --- Cox recovery (beta=(log2,-0.5) HR1=2, baseline rate 0.02, n=1200) ---
n = 1200
x1 = (rng.uniform(size=n) < 0.5).astype(float)
x2 = rng.normal(size=n)
X = np.column_stack([x1, x2])
rate = 0.02 * np.exp(np.log(2) * x1 - 0.5 * x2)
t_event = rng.exponential(1.0 / rate)
t_cens = 90 * rng.uniform(size=n)
e = (t_event <= t_cens).astype(int)
t = np.minimum(t_event, t_cens)
cx = ls.cox_fit(t, e, X)
print(f"  Cox beta={cx.beta} HR={cx.hazard_ratio} p={cx.p_value} censored {(e==0).sum()}/{n}")
check("cox beta/HR recovery", abs(cx.beta[0] - np.log(2)) < 0.22
      and abs(cx.beta[1] + 0.5) < 0.22 and 1.55 < cx.hazard_ratio[0] < 2.6
      and cx.converged)
check("cox SE/p sane", np.all((cx.std_err > 0.02) & (cx.std_err < 0.25))
      and np.all(cx.p_value < 0.001)
      and abs(cx.beta[0] - np.log(2)) < 3.5 * cx.std_err[0])
h0_50 = cx.baseline_cum_hazard[cx.baseline_time <= 50][-1]
print(f"  Breslow H0(50)={h0_50:.3f} (true 1.000)")
check("cox Breslow H0(50) near 1 + monotone", abs(h0_50 - 1.0) < 0.35
      and np.all(np.diff(cx.baseline_cum_hazard) >= 0)
      and np.all(np.diff(cx.baseline_survival) <= 0))
s_ref, s_trt = cx.predict_survival([0, 0], 50.0), cx.predict_survival([1, 0], 50.0)
print(f"  S(50|x1=0)={s_ref:.3f} (true {np.exp(-1):.3f}) S(50|x1=1)={s_trt:.3f} (true {np.exp(-2):.3f})")
check("cox predict survival", s_trt < s_ref and abs(s_ref - np.exp(-1)) < 0.15
      and np.allclose(cx.predict_survival([0, 0], [0.0, 50.0]), [1.0, s_ref]))
cx.close()
# tied (integer) times: Efron path still recovers
cx_tied = ls.cox_fit(np.maximum(np.ceil(t), 1.0), e, X)
print(f"  Cox tied beta={cx_tied.beta} HR={cx_tied.hazard_ratio}")
check("cox tied (Efron) recovery", abs(cx_tied.beta[0] - np.log(2)) < 0.25
      and abs(cx_tied.beta[1] + 0.5) < 0.25)
cx_tied.close()
# 1-D X accepted
cx1 = ls.cox_fit(t, e, x1)
check("cox 1-D X", cx1.p == 1 and cx1.hazard_ratio[0] > 1.3)
cx1.close()

# --- bootstrap ---
b = ls.bootstrap_km_rmst(t, e, tau=50.0, reps=500, seed=7, n_threads=1)
with ls.km_fit(t, e) as km2:
    rmst = km2.restricted_mean(50.0)
print(f"  KM RMST={rmst:.3f} boot se={b['se']:.3f} CI=[{b['ci_lo']:.3f},{b['ci_hi']:.3f}] failed={b['n_failed']}")
check("bootstrap KM RMST sane", b["status"] == ls.LS_OK and b["n_failed"] == 0
      and b["se"] > 0 and b["ci_lo"] < rmst < b["ci_hi"])
b4 = ls.bootstrap_km_rmst(t, e, tau=50.0, reps=500, seed=7, n_threads=4)
check("bootstrap KM bitwise thread-invariant",
      np.array_equal(b["reps"], b4["reps"]) and b["se"] == b4["se"])
bc = ls.bootstrap_cox_coef(t, e, X, reps=200, seed=7, n_threads=1)
print(f"  Cox boot se={bc['se']} failed={bc['n_failed']}")
check("bootstrap Cox SE sane", bc["status"] == ls.LS_OK and bc["n_failed"] == 0
      and np.all((bc["se"] > 0.02) & (bc["se"] < 0.3))
      and np.all(bc["ci_lo"] < bc["ci_hi"]))
# sparse data: 1 event in 20 -> many failed reps, NaN rows counted
t_sparse = np.arange(1.0, 21.0)
e_sparse = np.zeros(20, dtype=int); e_sparse[0] = 1
bs = ls.bootstrap_km_rmst(t_sparse, e_sparse, tau=10.0, reps=200, seed=7, n_threads=1)
print(f"  sparse bootstrap failed={bs['n_failed']}/200 se={bs['se']:.3f}")
check("bootstrap sparse failures counted as NaN",
      bs["n_failed"] > 0 and int(np.isnan(bs["reps"]).sum()) == bs["n_failed"]
      and np.isfinite(bs["se"]))

# --- error paths ---
for name, fn in [
    ("km all censored raises", lambda: ls.km_fit([1, 2, 3], [0, 0, 0])),
    ("weibull t=0 raises", lambda: ls.weibull_fit([1, 0, 3], [1, 1, 1])),
    ("cox constant covariate raises",
     lambda: ls.cox_fit(t, e, np.ones(n))),
    ("logrank bad group raises",
     lambda: ls.logrank_test([1, 2, 3, 4, 5, 6], [1]*6, [1, 1, 1, 0, 0, 2])),
]:
    try:
        fn(); check(name, False)
    except ValueError:
        check(name, True)

print(f"\n{'ALL PASS' if fails == 0 else str(fails) + ' FAILURES'}")
sys.exit(1 if fails else 0)
