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

# integration pipeline libml + libbayes
from libml_libbayes_pipeline import main as pipeline
out = pipeline()
check("pipeline RF AUC>0.65", out["auc"] > 0.65)
check("pipeline calibration slope>0.5", out["beta_mean"] > 0.5)
check("pipeline group ordering recovered",
      out["a_mean"][0] < out["a_mean"][1] < out["a_mean"][2])

print("\nALL PYTHON TESTS PASS" if not fails else f"\n{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
