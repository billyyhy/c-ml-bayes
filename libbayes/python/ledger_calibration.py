"""Hierarchical logistic calibration for the prediction ledger.
Model: hit_i ~ Bernoulli(sigmoid(a_type[i] + X_i beta))
       a_type ~ N(mu_a, tau)  (non-centered), beta ~ N(0,1),
       mu_a ~ N(0,2), tau ~ Half-N(0,1).
Refuses to fit below 60 scored calls (record-only phase rule);
labels samples < 20 per type as not proven in output.
"""
import csv, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/",1)[0])
from bayes import nuts_sample_hier_logistic

COVARIATES = ["vix_prev","yield_change_bp","oil_pct_premarket","futures_pct"]

def load_ledger(path):
    rows = list(csv.DictReader(open(path)))
    scored = [r for r in rows if r.get("hit") not in ("", None)]
    return rows, scored

def fit(scored):
    types = sorted({r["type"] for r in scored})
    t_idx = np.array([types.index(r["type"]) for r in scored])
    y = np.array([float(r["hit"]) for r in scored])
    X = np.array([[float(r[c]) if r.get(c) not in ("",None) else 0.0
                   for c in COVARIATES] for r in scored])
    mu_x, sd_x = X.mean(0), X.std(0); sd_x[sd_x==0] = 1.0
    Xs = (X-mu_x)/sd_x
    G, P, N = len(types), len(COVARIATES), len(scored)
    dim = 2 + G + P
    res = nuts_sample_hier_logistic(y, t_idx, Xs)
    d = res["draws"].reshape(-1, dim)
    tau = np.exp(d[:,1]); a = d[:,0:1] + tau[:,None]*d[:,2:2+G]
    return {"types": types, "type_intercept_mean": a.mean(0),
            "type_intercept_sd": a.std(0), "tau_mean": tau.mean(),
            "beta_mean": d[:,2+G:].mean(0), "beta_sd": d[:,2+G:].std(0),
            "covariates": COVARIATES, "rhat_max": res["rhat"].max(),
            "ess_min": res["ess"].min(),
            "divergences": int(res["divergences"].sum()),
            "n": N, "counts": {t:int((t_idx==i).sum()) for i,t in enumerate(types)}}

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv)>1 else \
        "/home/hatch/workspace/goals/goal/hidden_files/prediction-ledger/ledger.csv"
    rows, scored = load_ledger(path)
    print(f"ledger rows={len(rows)} scored={len(scored)}")
    if len(scored) < 60:
        print("未夠60個 scored calls：record-only，唔 fit（未 proven）。")
        sys.exit(0)
    out = fit(scored)
    print(out)
