import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import libml

fails = []
def check(name, cond):
    print(f"{name:48s} {'PASS' if cond else 'FAIL'}")
    if not cond: fails.append(name)

rng = np.random.default_rng(0)

# linear / ridge recovery
X = rng.normal(size=(200, 3)); y = X @ [2, -3, 0.5] + 1.5 + rng.normal(scale=0.01, size=200)
m = libml.LinearRegression().fit(X, y)
check("LinearRegression coef recovery", np.allclose(m.coef_, [2, -3, 0.5], atol=0.05)
      and abs(m.intercept_ - 1.5) < 0.05 and m.score(X, y) > 0.999)
r = libml.Ridge(alpha=1000).fit(X, y)
check("Ridge shrinkage", np.abs(r.coef_).max() < np.abs(m.coef_).max() * 0.5)

# scaler + split + logistic
Xc = rng.normal(size=(400, 4)); yc = (Xc[:, 0] + Xc[:, 1] > 0).astype(int)
Xtr, Xte, ytr, yte = libml.train_test_split(Xc, yc, test_size=0.25, seed=1)
sc = libml.StandardScaler(); Xtr_s = sc.fit_transform(Xtr); Xte_s = sc.transform(Xte)
check("StandardScaler mean~0", abs(Xtr_s.mean(0)).max() < 1e-9)
lr = libml.LogisticRegression().fit(Xtr_s, ytr)
check("LogisticRegression acc>0.95", lr.score(Xte_s, yte) > 0.95)

# nonlinear: circles, RF/GBM/tree/MLP vs logistic
n = 600; X2 = rng.normal(size=(n, 4))
rad = np.sqrt(X2[:, 0]**2 + X2[:, 1]**2); y2 = (rad > 1.2).astype(int)
Xtr, Xte, ytr, yte = libml.train_test_split(X2, y2, test_size=0.3, seed=2)
rf = libml.RandomForestClassifier(n_estimators=200, seed=2).fit(Xtr, ytr)
check("RandomForest circles acc>0.9", rf.score(Xte, yte) > 0.9)
check("RandomForest OOB close to test", abs(rf.oob_score_ - rf.score(Xte, yte)) < 0.08)
check("RF AUC>0.95", libml.roc_auc_score(yte, rf.predict_proba(Xte)[:, 1]) > 0.95)
gbm = libml.GradientBoostingClassifier(n_estimators=150, seed=2).fit(Xtr, ytr)
check("GBM classifier acc>0.9", gbm.score(Xte, yte) > 0.9)
tree = libml.DecisionTreeClassifier(max_depth=6).fit(Xtr, ytr)
check("DecisionTree acc>0.85", tree.score(Xte, yte) > 0.85)
mlp = libml.MLPClassifier(hidden_layer_sizes=(32,), epochs=600, lr=0.02, seed=2).fit(Xtr, ytr)
check("MLPClassifier circles acc>0.9", mlp.score(Xte, yte) > 0.9)
for est in (rf, gbm, tree, mlp): est.close()

# regression: RF / GBM / MLP / tree regressor
Xr = rng.normal(size=(500, 3)); yr = np.sin(Xr[:, 0]) + Xr[:, 1]**2 + rng.normal(scale=0.1, size=500)
Xtr, Xte, ytr, yte = libml.train_test_split(Xr, yr, test_size=0.3, seed=3)
for name, est in [("RandomForestRegressor", libml.RandomForestRegressor(n_estimators=200, seed=3)),
                  ("GradientBoostingRegressor", libml.GradientBoostingRegressor(n_estimators=200, seed=3)),
                  ("DecisionTreeRegressor", libml.DecisionTreeRegressor(max_depth=8)),
                  ("MLPRegressor", libml.MLPRegressor(hidden_layer_sizes=(32,), epochs=800, lr=0.02, seed=3))]:
    est.fit(Xtr, ytr); s = est.score(Xte, yte)
    print(f"  {name} R2={s:.3f}")
    check(f"{name} R2>0.8", s > 0.8); est.close()

# kmeans + PCA
centers = np.array([[0, 0], [5, 5], [-5, 5]], float)
Xk = np.vstack([c + rng.normal(scale=0.5, size=(100, 2)) for c in centers])
km = libml.KMeans(n_clusters=3, seed=4).fit(Xk)
purity = np.mean([np.bincount(km.labels_[i*100:(i+1)*100]).max() for i in range(3)]) / 100
check("KMeans purity>0.95", purity > 0.95)
Xp = rng.normal(size=(300, 1)) @ np.array([[1.0, 1.0]]) + rng.normal(scale=0.05, size=(300, 2))
pca = libml.PCA(n_components=1).fit(Xp)
check("PCA explained>0.98", pca.explained_variance_ratio_[0] > 0.98)
check("PCA transform shape", pca.transform(Xp).shape == (300, 1))

# metrics hand-checks
check("roc_auc hand example 0.75",
      abs(libml.roc_auc_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) - 0.75) < 1e-12)
check("precision/recall/f1",
      libml.precision_score([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5
      and libml.recall_score([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5
      and libml.f1_score([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5)
check("confusion matrix", libml.confusion_matrix([0, 1, 1], [0, 1, 0]).tolist() == [[1, 0], [1, 1]])
check("log_loss perfect~0", libml.log_loss([0, 1], [1e-9, 1-1e-9]) < 1e-6)

# CV
scores = libml.cross_val_score(
    lambda: libml.RandomForestClassifier(n_estimators=100, seed=5),
    X2, y2, cv=5, seed=5, stratified=True)
print("  RF CV scores:", np.round(scores, 3))
check("cross_val_score mean>0.9", scores.mean() > 0.9)


# classical round 2 + hist GBM
rng2 = np.random.default_rng(7)
Xc = rng2.normal(size=(300, 2)); yc = (Xc[:, 0]**2 + Xc[:, 1]**2 > 1.5).astype(int)
check("SVC rbf circles acc>0.9", libml.SVC().fit(Xc, yc).score(Xc, yc) > 0.9)
xg = np.linspace(0, 6, 60).reshape(-1, 1); yg = np.sin(xg[:, 0])
gp = libml.GaussianProcessRegressor().fit(xg, yg)
mu, sd = gp.predict(xg, return_std=True)
check("GP rmse<0.3", np.sqrt(np.mean((mu-yg)**2)) < 0.3 and np.all(sd >= 0))
Xb = np.vstack([rng2.normal(-2, 0.5, (100, 2)), rng2.normal(2, 0.5, (100, 2))])
gmm = libml.GaussianMixture(n_components=2, seed=3).fit(Xb)
check("GMM means recovered", np.abs(np.sort(gmm.means_[:, 0]) - [-2, 2]).max() < 0.3)
yb = np.array([0]*100 + [1]*100)
check("GaussianNB acc>0.9", libml.GaussianNB().fit(Xb, yb).score(Xb, yb) > 0.9)
check("LDA acc>0.9", libml.LinearDiscriminantAnalysis().fit(Xb, yb).score(Xb, yb) > 0.9)
check("QDA acc>0.9", libml.QuadraticDiscriminantAnalysis().fit(Xb, yb).score(Xb, yb) > 0.9)
db = libml.DBSCAN(eps=0.6, min_samples=5).fit(Xb)
check("DBSCAN 2 clusters", db.n_clusters_ == 2)
Xn = Xc.copy(); Xn[::7, 0] = np.nan
hgb = libml.HistGradientBoostingClassifier(n_estimators=100).fit(Xn, yc)
check("HistGBM NaN acc>0.85", hgb.score(Xn, yc) > 0.85)
check("HistGBM importance sums to 1",
      abs(hgb.feature_importances_.sum() - 1) < 1e-9)

# HistGBM extended params (reg/gamma/leaf-wise/dart/monotone/ordered cat)
rng3 = np.random.default_rng(11)
Xh = rng3.normal(size=(800, 4))
yh = np.sin(2*Xh[:, 0]) + Xh[:, 1]**2 - Xh[:, 2] + rng3.normal(scale=0.1, size=800)

leaf = libml.HistGradientBoostingRegressor(
    n_estimators=30, growth_policy="leaf", num_leaves=7, max_depth=6).fit(Xh, yh)
check("HistGBM leaf-wise leaves<=num_leaves",
      leaf.n_trees_ == 30 and leaf.tree_leaves_.max() <= 7
      and leaf.tree_leaves(0) <= 7 and np.array_equal(leaf.tree_leaves(), leaf.tree_leaves_))
check("HistGBM n_splits_>0", leaf.n_splits_ > 0)
leaf_int = libml.HistGradientBoostingRegressor(
    n_estimators=5, growth_policy=1, num_leaves=7).fit(Xh, yh)
check("HistGBM growth_policy int enum", leaf_int.tree_leaves_.max() <= 7)
try:
    libml.HistGradientBoostingRegressor(growth_policy="bogus"); _bad = False
except ValueError:
    _bad = True
check("HistGBM bad growth_policy raises", _bad)

lam_lo = libml.HistGradientBoostingRegressor(n_estimators=50, reg_lambda=0.0).fit(Xh, yh)
lam_hi = libml.HistGradientBoostingRegressor(n_estimators=50, reg_lambda=10000.0).fit(Xh, yh)
check("HistGBM large reg_lambda shrinks amplitude",
      lam_hi.predict(Xh).std() < 0.5 * lam_lo.predict(Xh).std())

gam_lo = libml.HistGradientBoostingRegressor(n_estimators=30, gamma=0.0).fit(Xh, yh)
gam_hi = libml.HistGradientBoostingRegressor(n_estimators=30, gamma=1e9).fit(Xh, yh)
check("HistGBM large gamma reduces splits",
      gam_hi.n_splits_ < gam_lo.n_splits_ and gam_hi.n_splits_ == 0)

# monotone: +1 constraint must hold even when the data trend is decreasing
Xm = rng3.normal(size=(600, 2)); ym = -2*Xm[:, 0] + rng3.normal(scale=0.1, size=600)
mono = libml.HistGradientBoostingRegressor(
    n_estimators=100, monotone_constraints=[1, 0]).fit(Xm, ym)
grid = np.column_stack([np.linspace(-3, 3, 61), np.zeros(61)])
check("HistGBM monotone +1 predictions non-decreasing",
      np.all(np.diff(mono.predict(grid)) >= -1e-9))
try:
    libml.HistGradientBoostingRegressor(monotone_constraints=[1]).fit(Xm, ym)
    _bad = False
except ValueError:
    _bad = True
check("HistGBM monotone wrong length raises", _bad)

# ordered categorical encoding: code determines the class
codes = rng3.integers(0, 10, size=1000)
Xcat = np.column_stack([codes, rng3.normal(size=1000)])
ycat = (codes >= 5).astype(int)
ocat = libml.HistGradientBoostingClassifier(
    n_estimators=100, categorical=[0], categorical_encoding="ordered").fit(Xcat, ycat)
check("HistGBM ordered categorical acc>0.9", ocat.score(Xcat, ycat) > 0.9)

# ordered_target_encode must not use a row's own target: the y=1000 row
# shares its code with a y=0 row and the prior mean is 10, so its encoding
# is 10 (visited first) or 5 (visited second) - never anywhere near 1000
# (a leaky full-mean encoding would give ~337-500).
codes2 = np.array([0, 0] + [1]*98); y2e = np.array([0.0, 1000.0] + [0.0]*98)
enc = libml.ordered_target_encode(codes2, y2e, prior_weight=1.0, seed=3)
check("ordered_target_encode no self-leak", enc[1] <= 10.0 + 1e-9)
check("ordered_target_encode seed reproducible",
      np.array_equal(enc, libml.ordered_target_encode(codes2, y2e, seed=3))
      and libml.ordered_target_encode(codes2, y2e).shape == (100,))

Xd = rng3.normal(size=(600, 4)); yd = (Xd[:, 0]**2 + Xd[:, 1]**2 > 1.5).astype(int)
dart = libml.HistGradientBoostingClassifier(
    n_estimators=80, dart=True, dart_rate=0.1, seed=3).fit(Xd, yd)
check("HistGBM DART acc>0.85", dart.score(Xd, yd) > 0.85 and dart.n_trees_ == 160)

kw = dict(n_estimators=50, subsample=0.7, colsample_bytree=0.6,
          colsample_bylevel=0.8, seed=42, n_threads=2)
pa = libml.HistGradientBoostingRegressor(**kw).fit(Xh, yh).predict(Xh)
pb = libml.HistGradientBoostingRegressor(**kw).fit(Xh, yh).predict(Xh)
check("HistGBM colsample/subsample seed reproducible", np.array_equal(pa, pb))

ob = libml.HistGradientBoostingRegressor(
    n_estimators=50, oblivious=True, reg_alpha=0.1,
    min_child_weight=5.0, max_delta_step=1.0).fit(Xh, yh)
check("HistGBM oblivious/reg_alpha/min_child_weight/max_delta_step R2>0.7",
      ob.score(Xh, yh) > 0.7)

# ---- GOSS / EFB / ONNX ----
import os, tempfile
grad = rng3.normal(size=1000)
idx_g, w_g = libml.goss_sample(grad, top_rate=0.2, other_rate=0.1, seed=5)
check("goss_sample count/weights", len(idx_g) == 300
      and np.all(w_g[:200] == 1.0) and np.allclose(w_g[200:], 8.0))
check("goss_sample keeps largest |grad|",
      np.min(np.abs(grad[idx_g[:200]])) >=
      np.max(np.abs(np.delete(grad, idx_g))))
try:
    libml.HistGradientBoostingRegressor(goss=True, subsample=0.5)
    check("goss+subsample raises", False)
except ValueError:
    check("goss+subsample raises", True)
goss_m = libml.HistGradientBoostingRegressor(
    n_estimators=100, goss=True, seed=3).fit(Xh, yh)
check("HistGBM GOSS R2>0.8", goss_m.score(Xh, yh) > 0.8)

# one-hot groups + dense: EFB 26 -> 5
rng_e = np.random.default_rng(9)
n_e = 4000
Xe = np.zeros((n_e, 26)); ye = np.zeros(n_e)
eff = rng_e.uniform(-2, 2, 24)
off = 0
for gsz in (10, 8, 6):
    c = rng_e.integers(0, gsz, n_e)
    Xe[np.arange(n_e), off + c] = 1.0
    ye += eff[off + c]
    off += gsz
Xe[:, 24] = rng_e.normal(size=n_e); Xe[:, 25] = rng_e.normal(size=n_e)
ye += 1.5 * Xe[:, 24] - Xe[:, 25]**2 + 0.3 * rng_e.normal(size=n_e)
efb_t = libml.ExclusiveFeatureBundling().fit(Xe)
check("EFB transformer 26->5", efb_t.n_bundles_ == 5
      and efb_t.transform(Xe).shape == (n_e, 5))
efb_m = libml.HistGradientBoostingRegressor(
    n_estimators=200, efb=True, seed=3).fit(Xe, ye)
check("HistGBM EFB bundled + R2>0.85",
      efb_m.n_bundled_features_ == 5 and efb_m.score(Xe, ye) > 0.85)
check("HistGBM EFB importances length d",
      len(efb_m.feature_importances_) == 26
      and abs(efb_m.feature_importances_.sum() - 1) < 1e-9)

with tempfile.TemporaryDirectory() as td:
    p1 = os.path.join(td, "gbm.onnx")
    goss_m.export_onnx(p1)
    data = open(p1, "rb").read()
    check("GBM export_onnx TreeEnsembleRegressor bytes",
          b"TreeEnsembleRegressor" in data and b"ai.onnx.ml" in data
          and len(data) > 1000)
    try:
        efb_m.export_onnx(os.path.join(td, "efb.onnx"))
        check("EFB export_onnx raises", False)
    except ValueError:
        check("EFB export_onnx raises", True)
    mlp_m = libml.MLPClassifier(hidden_layer_sizes=(8,), epochs=200,
                                seed=3).fit(Xd, yd)
    p2 = os.path.join(td, "mlp.onnx")
    mlp_m.export_onnx(p2)
    data2 = open(p2, "rb").read()
    check("MLP export_onnx Gemm/Tanh/Softmax bytes",
          b"Gemm" in data2 and b"Tanh" in data2 and b"Softmax" in data2)


# ---- sequence models: delayed-memory regression + classifier ----
# x[:,0,0] = a in {-1,+1} with cue channel x[:,0,1]=1, remaining
# steps are noise; y = [a, a/2]. Solving it needs carrying (or
# attending back to) the first token across T-1 noise steps.
def _delayed_memory(n, T=10, seed=0):
    r = np.random.default_rng(seed)
    a = r.choice([-1.0, 1.0], size=n)
    Xs = np.zeros((n, T, 2))
    Xs[:, :, 0] = r.normal(scale=0.5, size=(n, T))
    Xs[:, 0, 0] = a; Xs[:, 0, 1] = 1.0
    return Xs, np.column_stack([a, 0.5*a]), a

Xs, ys, _ = _delayed_memory(192, seed=1)
Xs_te, ys_te, a_te = _delayed_memory(256, seed=2)
seq_models = {}
for name, cls, kw in [
        ("RNNRegressor", libml.RNNRegressor, {}),
        ("LSTMRegressor", libml.LSTMRegressor, {}),
        ("GRURegressor", libml.GRURegressor,
         {"dropout": 0.1, "l2": 1e-4}),
        ("TransformerRegressor", libml.TransformerRegressor,
         {"n_heads": 4, "n_blocks": 1})]:
    m = cls(hidden_dim=16, epochs=40, lr=0.01, batch_size=32,
            seed=3, **kw).fit(Xs, ys)
    seq_models[name] = m
    pred = m.predict(Xs_te)
    sign_acc = np.mean((pred[:, 0] > 0) == (a_te > 0))
    print(f"  {name} loss {m.initial_loss_:.4f}->{m.loss_:.4f} "
          f"test_mse={np.mean((pred-ys_te)**2):.4f} "
          f"sign_acc={sign_acc:.3f} n_params={m.n_params_}")
    check(f"{name} delayed-memory learns (loss<0.1x, acc>0.9)",
          pred.shape == (256, 2) and m.loss_ < 0.1*m.initial_loss_
          and sign_acc > 0.9 and np.mean((pred-ys_te)**2) < 0.25)

# classifier head (softmax CE) on the same task, sign of a
clf = libml.LSTMClassifier(hidden_dim=16, epochs=30, lr=0.01,
                           batch_size=32, seed=3).fit(
                               Xs, (ys[:, 0] > 0).astype(int))
proba = clf.predict_proba(Xs_te)
print(f"  LSTMClassifier loss {clf.initial_loss_:.4f}->"
      f"{clf.loss_:.4f} acc={clf.score(Xs_te, (a_te > 0).astype(int)):.3f}")
check("LSTMClassifier delayed-memory acc>0.9, proba rows sum to 1",
      clf.score(Xs_te, (a_te > 0).astype(int)) > 0.9
      and proba.shape == (256, 2)
      and np.allclose(proba.sum(1), 1.0))
clf.close()

# unified kind= API, seed reproducibility, 2D univariate shorthand
r1 = libml.SequenceRegressor(kind="rnn", hidden_dim=8, epochs=5,
                             seed=9).fit(Xs[:, :, 0], ys[:, 0])
r2 = libml.SequenceRegressor(kind="rnn", hidden_dim=8, epochs=5,
                             seed=9).fit(Xs[:, :, 0], ys[:, 0])
check("SequenceRegressor kind= + 2D X + seed reproducible",
      r1.predict(Xs_te[:, :, 0]).shape == (256, 1)
      and np.array_equal(r1.predict(Xs_te[:, :, 0]),
                         r2.predict(Xs_te[:, :, 0])))
r1.close(); r2.close()
try:
    libml.SequenceRegressor(kind="bogus"); _bad = False
except ValueError:
    _bad = True
check("SequenceRegressor bad kind raises", _bad)
try:
    libml.LSTMRegressor().predict(Xs_te); _bad = False
except ValueError:
    _bad = True
check("SequenceRegressor predict before fit raises", _bad)

# save/load params round-trip (architecture supplied by caller)
with tempfile.TemporaryDirectory() as td:
    p_seq = os.path.join(td, "lstm_params.bin")
    seq_models["LSTMRegressor"].save_params(p_seq)
    loaded = libml.LSTMRegressor.from_params(
        p_seq, input_dim=2, output_dim=2, hidden_dim=16)
    check("LSTMRegressor save/load params predictions identical",
          np.array_equal(loaded.predict(Xs_te),
                         seq_models["LSTMRegressor"].predict(Xs_te)))
    loaded.close()
    try:
        libml.LSTMRegressor.from_params(p_seq, input_dim=2,
                                        output_dim=2, hidden_dim=8)
        _bad = False
    except ValueError:
        _bad = True
    check("LSTMRegressor load_params arch mismatch raises", _bad)
for m in seq_models.values(): m.close()

# integration pipeline libml + libbayes
from libml_libbayes_pipeline import main as pipeline
out = pipeline()
check("pipeline RF AUC>0.65", out["auc"] > 0.65)
check("pipeline calibration slope>0.5", out["beta_mean"] > 0.5)
check("pipeline group ordering recovered",
      out["a_mean"][0] < out["a_mean"][1] < out["a_mean"][2])

print("\nALL PYTHON TESTS PASS" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
