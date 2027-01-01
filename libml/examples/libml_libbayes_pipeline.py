"""End-to-end: libml random forest confidence -> libbayes calibration.

Scenario (synthetic, sector-call-like): 3 groups ("types"), each with
its own base hit-rate. A random forest predicts hit/miss from features;
its predicted probability (confidence) plus group identity feed a
hierarchical logistic model in libbayes (NUTS), which estimates how
much the RF confidence actually means per group (calibration slope)
with full posterior uncertainty - the part a point estimate can't give.

Run: python3 examples/libml_libbayes_pipeline.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "..", "libbayes", "python"))
import libml
from bayes import nuts_sample_hier_logistic

def main(seed=7):
    rng = np.random.default_rng(seed)
    n, G = 600, 3
    group = rng.integers(0, G, n)
    # group base rates differ; feature signal strength same
    base = np.array([-0.4, 0.0, 0.5])[group]
    X = rng.normal(size=(n, 4))
    eta = base + 1.2*X[:, 0] - 0.8*X[:, 1] + 0.3*X[:, 2]
    y = (rng.random(n) < 1/(1+np.exp(-eta))).astype(int)

    # out-of-fold RF confidence (no leakage into calibration stage)
    conf = np.zeros(n)
    for tr, te in libml.kfold_indices(n, k=5, seed=seed, y=y):
        rf = libml.RandomForestClassifier(n_estimators=200, seed=seed)
        rf.fit(X[tr], y[tr]); conf[te] = rf.predict_proba(X[te])[:, 1]
        rf.close()
    auc = libml.roc_auc_score(y, conf)
    print(f"libml RF out-of-fold AUC = {auc:.3f}")

    # libbayes hierarchical logistic: hit ~ a_group + b*logit(conf)
    logit_conf = np.log(np.clip(conf, 1e-4, 1-1e-4) /
                        (1-np.clip(conf, 1e-4, 1-1e-4)))
    Xs = ((logit_conf - logit_conf.mean())/logit_conf.std()).reshape(-1, 1)
    res = nuts_sample_hier_logistic(y.astype(float), group.astype(np.int32),
                                    Xs, chains=4, warmup=1000, draws=500)
    d = res["draws"].reshape(-1, res["draws"].shape[2])
    tau = np.exp(d[:, 1]); a = d[:, 0:1] + tau[:, None]*d[:, 2:2+G]
    beta = d[:, 2+G]
    print(f"libbayes NUTS: divergences={int(res['divergences'].sum())} "
          f"rhat_max={res['rhat'].max():.3f} ess_min={res['ess'].min():.0f}")
    print("group intercepts (post mean +- sd):",
          [f"{a[:,g].mean():.2f}+-{a[:,g].std():.2f}" for g in range(G)],
          " true base:", [-0.4, 0.0, 0.5])
    print(f"calibration slope on RF logit-confidence: "
          f"{beta.mean():.2f} +- {beta.std():.2f} "
          f"(>0 means RF confidence carries real signal)")
    print(f"tau (group spread): {tau.mean():.2f}")
    if res["rhat"].max() > 1.05:
        print("WARNING: rhat>1.05 / ESS low - hierarchical funnel with "
              "only 3 groups mixes poorly; treat posterior as indicative, "
              "run longer chains for decisions.")
    return {"auc": auc, "beta_mean": float(beta.mean()),
            "beta_sd": float(beta.std()), "a_mean": a.mean(0),
            "rhat_max": float(res["rhat"].max())}

if __name__ == "__main__":
    main()
