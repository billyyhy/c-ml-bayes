"""ctypes binding for libml (Phase D) - sklearn-style API.

Covers classical ML, trees/forests/boosting, metrics, CV helpers, an
MLP and sequence models (RNN/LSTM/GRU/Transformer regressors and
classifiers, X shape (n, T, input_dim), predict (n, output_dim)).
MLP/sequence training runs in C-side helpers (one fit call each).
The tensor/autodiff graph and the remaining deep layers
(conv/attention/embedding as standalone ops) are NOT bound: driving
the graph op-by-op across ctypes would be slow and error-prone; use
them from C. Memory: model handles are freed via __del__/close();
numpy arrays are copied to contiguous float64/int32 at the boundary.
"""
import ctypes, os
import numpy as np


def _load_shared_lib(name, env_var):
    """Find and load lib<name> shared library (.dll/.so/.dylib).

    Search order: $<env_var> override, then the library root (where
    `make` puts it), then CMake build dirs (build/, build/Release,
    and the top-level ../../build/<lib>/ equivalents). On Windows
    the DLL's directory is registered with os.add_dll_directory so
    a libgomp-1.dll copied next to it resolves; if libgomp-1.dll
    lives in the MSYS2 mingw64 bin dir instead, put that dir on
    PATH or call os.add_dll_directory on it before importing.
    """
    import sys
    from pathlib import Path
    override = os.environ.get(env_var)
    root = Path(__file__).resolve().parent.parent
    if sys.platform.startswith("win"):
        exts = [".dll", ".so", ".dylib"]
    elif sys.platform == "darwin":
        exts = [".dylib", ".so", ".dll"]
    else:
        exts = [".so", ".dylib", ".dll"]
    dirs = [root, root / "build", root / "build" / "Release",
            root / "build" / "Debug",
            root.parent / "build" / root.name,
            root.parent / "build" / root.name / "Release",
            root.parent / "build" / root.name / "Debug"]
    candidates = ([Path(override)] if override else
                  [d / f"lib{name}{e}" for d in dirs for e in exts])
    for cand in candidates:
        if cand.is_file():
            if sys.platform.startswith("win") and \
                    hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(cand.resolve().parent))
            return ctypes.CDLL(str(cand)), str(cand)
    raise OSError(
        f"lib{name} shared library not found; build it first "
        f"(make -C {root.name} / cmake --build build) or set "
        f"{env_var}. Searched: " +
        ", ".join(str(c) for c in candidates))

_lib, _lib_path = _load_shared_lib("ml", "LIBML_SO")
DP = ctypes.POINTER(ctypes.c_double)
IP = ctypes.POINTER(ctypes.c_int)
VP = ctypes.c_void_p

class _Rng(ctypes.Structure):
    _fields_ = [("s", ctypes.c_ulonglong), ("spare", ctypes.c_double),
                ("has_spare", ctypes.c_int)]

class _Scaler(ctypes.Structure):
    _fields_ = [("mean", DP), ("scale", DP), ("d", ctypes.c_int)]

class _TreeConfig(ctypes.Structure):
    _fields_ = [("max_depth", ctypes.c_int), ("min_samples_leaf", ctypes.c_int),
                ("max_features", ctypes.c_int), ("criterion", ctypes.c_int)]

class _ForestConfig(ctypes.Structure):
    _fields_ = [("n_estimators", ctypes.c_int), ("max_depth", ctypes.c_int),
                ("min_samples_leaf", ctypes.c_int), ("max_features", ctypes.c_int),
                ("bootstrap", ctypes.c_int), ("n_threads", ctypes.c_int)]

class _GbmConfig(ctypes.Structure):
    _fields_ = [("n_estimators", ctypes.c_int), ("learning_rate", ctypes.c_double),
                ("max_depth", ctypes.c_int), ("min_samples_leaf", ctypes.c_int),
                ("subsample", ctypes.c_double)]

class _MlpConfig(ctypes.Structure):
    _fields_ = [("hidden", IP), ("n_hidden", ctypes.c_int),
                ("lr", ctypes.c_double), ("epochs", ctypes.c_int),
                ("l2", ctypes.c_double), ("seed", ctypes.c_ulonglong)]

def _rng(seed):
    r = _Rng(); _lib.ml_rng_seed(ctypes.byref(r), seed); return r

def _X(X):
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim != 2: raise ValueError("X must be 2D")
    return X

def _dp(a): return a.ctypes.data_as(DP)
def _ip(a): return a.ctypes.data_as(IP)

# ---------------- preprocessing / splitting ----------------
class StandardScaler:
    def fit(self, X):
        X = _X(X); self._s = _Scaler()
        _lib.ml_scaler_fit(ctypes.byref(self._s), _dp(X), X.shape[0], X.shape[1])
        self.mean_ = np.ctypeslib.as_array(self._s.mean, shape=(X.shape[1],)).copy()
        self.scale_ = np.ctypeslib.as_array(self._s.scale, shape=(X.shape[1],)).copy()
        return self
    def transform(self, X):
        X = _X(X).copy()
        _lib.ml_scaler_transform(ctypes.byref(self._s), _dp(X), X.shape[0])
        return X
    def fit_transform(self, X): return self.fit(X).transform(X)
    def __del__(self):
        if hasattr(self, "_s"): _lib.ml_scaler_free(ctypes.byref(self._s))

def train_test_split(X, y, test_size=0.25, seed=2027):
    X, y = _X(X), np.asarray(y); n = X.shape[0]
    tr, te = np.empty(n, np.int32), np.empty(n, np.int32)
    ntr, nte = ctypes.c_int(), ctypes.c_int(); rng = _rng(seed)
    _lib.ml_train_test_split(n, test_size, ctypes.byref(rng),
                             _ip(tr), ctypes.byref(ntr), _ip(te), ctypes.byref(nte))
    tr, te = tr[:ntr.value], te[:nte.value]
    return X[tr], X[te], y[tr], y[te]

# ---------------- linear models ----------------
class LinearRegression:
    def __init__(self, alpha=0.0): self.alpha = alpha  # alpha>0 -> Ridge
    def fit(self, X, y):
        X, y = _X(X), np.ascontiguousarray(y, dtype=np.float64)
        self.coef_ = np.empty(X.shape[1]); inter = ctypes.c_double()
        rc = _lib.ml_linear_regression_fit(_dp(X), _dp(y), X.shape[0], X.shape[1],
                                           self.alpha, _dp(self.coef_), ctypes.byref(inter))
        if rc != 0: raise np.linalg.LinAlgError("singular design matrix")
        self.intercept_ = inter.value; return self
    def predict(self, X):
        X = _X(X); out = np.empty(X.shape[0])
        _lib.ml_linear_predict(_dp(X), X.shape[0], X.shape[1],
                               _dp(self.coef_), self.intercept_, _dp(out))
        return out
    def score(self, X, y): return r2_score(y, self.predict(X))

class Ridge(LinearRegression):
    def __init__(self, alpha=1.0): super().__init__(alpha)

class LogisticRegression:
    def __init__(self, lr=0.1, max_iter=1000, l2=1e-4):
        self.lr, self.max_iter, self.l2 = lr, max_iter, l2
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self.coef_ = np.empty(X.shape[1]); inter = ctypes.c_double()
        _lib.ml_logistic_regression_fit(_dp(X), _ip(y), X.shape[0], X.shape[1],
                                        self.lr, self.max_iter, self.l2,
                                        _dp(self.coef_), ctypes.byref(inter))
        self.intercept_ = inter.value; return self
    def predict_proba(self, X):
        X = _X(X); p = np.empty(X.shape[0])
        _lib.ml_logistic_predict_proba(_dp(X), X.shape[0], X.shape[1],
                                       _dp(self.coef_), self.intercept_, _dp(p))
        return np.column_stack([1-p, p])
    def predict(self, X): return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
    def score(self, X, y): return accuracy_score(y, self.predict(X))

# ---------------- clustering / PCA ----------------
class KMeans:
    def __init__(self, n_clusters=8, max_iter=300, seed=2027):
        self.k, self.max_iter, self.seed = n_clusters, max_iter, seed
    def fit(self, X):
        X = _X(X); n, d = X.shape
        self.cluster_centers_ = np.empty((self.k, d))
        self.labels_ = np.empty(n, np.int32); inertia = ctypes.c_double()
        rng = _rng(self.seed)
        _lib.ml_kmeans(_dp(X), n, d, self.k, self.max_iter, ctypes.byref(rng),
                       _dp(self.cluster_centers_), _ip(self.labels_),
                       ctypes.byref(inertia))
        self.inertia_ = inertia.value; return self
    def predict(self, X):
        X = _X(X)
        d2 = ((X[:, None, :] - self.cluster_centers_[None])**2).sum(-1)
        return d2.argmin(1)

class PCA:
    def __init__(self, n_components=None): self.k = n_components
    def fit(self, X):
        X = _X(X); n, d = X.shape; k = self.k or d
        comp = np.empty((d, d)); ratio = np.empty(d); mean = np.empty(d)
        _lib.ml_pca(_dp(X), n, d, _dp(comp), _dp(ratio), _dp(mean))
        self.components_ = comp[:k]; self.explained_variance_ratio_ = ratio[:k]
        self.mean_ = mean; self._comp_full, self.k = comp, k; return self
    def transform(self, X):
        X = _X(X); out = np.empty((X.shape[0], self.k))
        _lib.ml_pca_transform(_dp(X), X.shape[0], X.shape[1], _dp(self.mean_),
                              _dp(self._comp_full), self.k, _dp(out))
        return out
    def fit_transform(self, X): return self.fit(X).transform(X)

# ---------------- trees / forest / boosting ----------------
class _HandleModel:
    _free = None
    def close(self):
        if getattr(self, "_h", None):
            getattr(_lib, self._free)(self._h); self._h = None
    def __del__(self): self.close()

class DecisionTreeClassifier(_HandleModel):
    _free = "ml_tree_free"
    def __init__(self, max_depth=-1, min_samples_leaf=1, max_features=0,
                 criterion="gini", seed=2027):
        self.cfg = _TreeConfig(max_depth, min_samples_leaf, max_features,
                               {"gini": 0, "entropy": 1}[criterion]); self.seed = seed
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self.classes_ = np.unique(y); self._ncls = int(y.max())+1; rng = _rng(self.seed)
        self._h = _lib.ml_tree_classifier_fit(_dp(X), _ip(y), X.shape[0], X.shape[1],
                                              self._ncls, ctypes.byref(self.cfg),
                                              ctypes.byref(rng))
        return self
    def predict_proba(self, X):
        X = _X(X); out = np.empty((X.shape[0], self._ncls))
        _lib.ml_tree_predict_proba(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def predict(self, X): return self.predict_proba(X).argmax(1)
    def score(self, X, y): return accuracy_score(y, self.predict(X))

class DecisionTreeRegressor(_HandleModel):
    _free = "ml_tree_free"
    def __init__(self, max_depth=-1, min_samples_leaf=1, max_features=0, seed=2027):
        self.cfg = _TreeConfig(max_depth, min_samples_leaf, max_features, 2)
        self.seed = seed
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.float64); rng = _rng(self.seed)
        self._h = _lib.ml_tree_regressor_fit(_dp(X), _dp(y), X.shape[0], X.shape[1],
                                             ctypes.byref(self.cfg), ctypes.byref(rng))
        return self
    def predict(self, X):
        X = _X(X); out = np.empty(X.shape[0])
        _lib.ml_tree_predict(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def score(self, X, y): return r2_score(y, self.predict(X))

class RandomForestClassifier(_HandleModel):
    _free = "ml_forest_free"
    def __init__(self, n_estimators=100, max_depth=-1, min_samples_leaf=1,
                 max_features=0, bootstrap=True, seed=2027, n_threads=0):
        # n_threads: 0 = all cores (default), 1 = single-threaded.
        # Results are bitwise identical for any thread count (per-tree
        # seed splitting in C); note the same seed gives a different
        # forest than older single-stream versions.
        self.cfg = _ForestConfig(n_estimators, max_depth, min_samples_leaf,
                                 max_features, 1 if bootstrap else 0,
                                 n_threads); self.seed = seed
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self._ncls = int(y.max())+1; rng = _rng(self.seed)
        self._h = _lib.ml_forest_classifier_fit(_dp(X), _ip(y), X.shape[0], X.shape[1],
                                                self._ncls, ctypes.byref(self.cfg),
                                                ctypes.byref(rng))
        self.oob_score_ = _lib.ml_forest_oob_score(self._h); return self
    def predict_proba(self, X):
        X = _X(X); out = np.empty((X.shape[0], self._ncls))
        _lib.ml_forest_predict_proba(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def predict(self, X): return self.predict_proba(X).argmax(1)
    def score(self, X, y): return accuracy_score(y, self.predict(X))

class RandomForestRegressor(_HandleModel):
    _free = "ml_forest_free"
    def __init__(self, n_estimators=100, max_depth=-1, min_samples_leaf=1,
                 max_features=0, bootstrap=True, seed=2027, n_threads=0):
        # n_threads: 0 = all cores (default), 1 = single-threaded;
        # results bitwise identical for any thread count (see
        # RandomForestClassifier note on seed splitting).
        self.cfg = _ForestConfig(n_estimators, max_depth, min_samples_leaf,
                                 max_features, 1 if bootstrap else 0,
                                 n_threads); self.seed = seed
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.float64); rng = _rng(self.seed)
        self._h = _lib.ml_forest_regressor_fit(_dp(X), _dp(y), X.shape[0], X.shape[1],
                                               ctypes.byref(self.cfg), ctypes.byref(rng))
        return self
    def predict(self, X):
        X = _X(X); out = np.empty(X.shape[0])
        _lib.ml_forest_predict(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def score(self, X, y): return r2_score(y, self.predict(X))

class GradientBoostingClassifier(_HandleModel):
    _free = "ml_gbm_free"
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=1, subsample=1.0, seed=2027):
        self.cfg = _GbmConfig(n_estimators, learning_rate, max_depth,
                              min_samples_leaf, subsample); self.seed = seed
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32); rng = _rng(self.seed)
        self._h = _lib.ml_gbm_classifier_fit(_dp(X), _ip(y), X.shape[0], X.shape[1],
                                             ctypes.byref(self.cfg), ctypes.byref(rng))
        return self
    def predict_proba(self, X):
        X = _X(X); p = np.empty(X.shape[0])
        _lib.ml_gbm_predict_proba(self._h, _dp(X), X.shape[0], _dp(p))
        return np.column_stack([1-p, p])
    def predict(self, X): return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
    def score(self, X, y): return accuracy_score(y, self.predict(X))

class GradientBoostingRegressor(_HandleModel):
    _free = "ml_gbm_free"
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=1, subsample=1.0, seed=2027):
        self.cfg = _GbmConfig(n_estimators, learning_rate, max_depth,
                              min_samples_leaf, subsample); self.seed = seed
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.float64); rng = _rng(self.seed)
        self._h = _lib.ml_gbm_regressor_fit(_dp(X), _dp(y), X.shape[0], X.shape[1],
                                            ctypes.byref(self.cfg), ctypes.byref(rng))
        return self
    def predict(self, X):
        X = _X(X); out = np.empty(X.shape[0])
        _lib.ml_gbm_predict(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def score(self, X, y): return r2_score(y, self.predict(X))

# ---------------- MLP (C helper) ----------------
class _MlpExport:
    def export_onnx(self, path):
        """Export to ONNX (Gemm/Tanh[/Softmax], float32)."""
        rc = _lib.ml_mlp_export_onnx(self._h, str(path).encode())
        if rc != 0: raise ValueError("ONNX export failed")
        return path

class MLPClassifier(_MlpExport, _HandleModel):
    _free = "ml_mlp_free"
    def __init__(self, hidden_layer_sizes=(32,), lr=0.01, epochs=500, l2=0.0,
                 seed=2027):
        self.hidden = np.array(hidden_layer_sizes, dtype=np.int32)
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed
    def _cfg(self):
        return _MlpConfig(_ip(self.hidden), len(self.hidden), self.lr,
                          self.epochs, self.l2, self.seed)
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self._ncls = int(y.max())+1; cfg = self._cfg()
        self._h = _lib.ml_mlp_classifier_fit(_dp(X), _ip(y), X.shape[0], X.shape[1],
                                             self._ncls, ctypes.byref(cfg))
        self.loss_ = _lib.ml_mlp_final_loss(self._h); return self
    def predict_proba(self, X):
        X = _X(X); out = np.empty((X.shape[0], self._ncls))
        _lib.ml_mlp_predict_proba(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def predict(self, X): return self.predict_proba(X).argmax(1)
    def score(self, X, y): return accuracy_score(y, self.predict(X))

class MLPRegressor(_MlpExport, _HandleModel):
    _free = "ml_mlp_free"
    def __init__(self, hidden_layer_sizes=(32,), lr=0.01, epochs=500, l2=0.0,
                 seed=2027):
        self.hidden = np.array(hidden_layer_sizes, dtype=np.int32)
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.float64)
        cfg = _MlpConfig(_ip(self.hidden), len(self.hidden), self.lr,
                         self.epochs, self.l2, self.seed)
        self._h = _lib.ml_mlp_regressor_fit(_dp(X), _dp(y), X.shape[0], X.shape[1],
                                            ctypes.byref(cfg))
        self.loss_ = _lib.ml_mlp_final_loss(self._h); return self
    def predict(self, X):
        X = _X(X); out = np.empty(X.shape[0])
        _lib.ml_mlp_predict(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def score(self, X, y): return r2_score(y, self.predict(X))

# ---------------- sequence models (C helper) ----------------
class _SeqConfig(ctypes.Structure):
    # Field order/types must match MlSeqConfig in include/libml.h.
    _fields_ = [("kind", ctypes.c_int), ("hidden_dim", ctypes.c_int),
                ("n_heads", ctypes.c_int), ("n_blocks", ctypes.c_int),
                ("ffn_dim", ctypes.c_int), ("dropout", ctypes.c_double),
                ("lr", ctypes.c_double), ("epochs", ctypes.c_int),
                ("batch_size", ctypes.c_int), ("l2", ctypes.c_double),
                ("seed", ctypes.c_ulonglong)]

_SEQ_KINDS = {"rnn": 0, "lstm": 1, "gru": 2, "transformer": 3}

def _X_seq(X):
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim == 2:            # (n, T) univariate shorthand
        X = np.ascontiguousarray(X[:, :, None])
    if X.ndim != 3:
        raise ValueError("X must be 3D (n, T, input_dim) "
                         "(or 2D (n, T) for univariate sequences)")
    if X.shape[0] == 0 or X.shape[1] == 0 or X.shape[2] == 0:
        raise ValueError("X must be non-empty in every dimension")
    return X

class _SequenceBase(_HandleModel):
    """Many-to-one sequence model; training is one C-side fit call.

    kind: 'rnn' | 'lstm' | 'gru' | 'transformer'. Recurrent kinds
    read the last hidden state h_T; the transformer projects each
    token to hidden_dim, adds sinusoidal positional encoding, runs
    n_blocks pre-norm encoder blocks + final LayerNorm and reads
    the last token. hidden_dim must be divisible by n_heads for
    the transformer. ffn_dim=None -> 2*hidden_dim (transformer
    only). dropout applies during training only (on h_T for
    recurrent kinds, inside the blocks for the transformer).
    Adam with mini-batches shuffled per epoch; a fixed seed
    reproduces training exactly. initial_loss_/loss_ are the
    full-training-set loss (dropout off) before/after training.
    save_params/load_params use the C LML1 parameter format;
    architecture/hyperparameters are not stored in the file, so
    loading needs a model built with the same dims (see
    from_params)."""
    _free = "ml_seq_model_free"
    _kind = None               # fixed by subclasses; None = argument
    _is_classifier = False
    def __init__(self, kind=None, hidden_dim=32, n_heads=4, n_blocks=1,
                 ffn_dim=None, dropout=0.0, lr=0.01, epochs=100,
                 batch_size=32, l2=0.0, seed=2027, classes=None):
        kind = self._kind if kind is None else kind
        if kind is None:
            raise ValueError("kind is required: one of "
                             f"{sorted(_SEQ_KINDS)}")
        if isinstance(kind, str):
            if kind.lower() not in _SEQ_KINDS:
                raise ValueError(f"kind must be one of "
                                 f"{sorted(_SEQ_KINDS)}, got {kind!r}")
            self.kind = kind.lower()
        elif isinstance(kind, (int, np.integer)) \
                and not isinstance(kind, bool) \
                and int(kind) in _SEQ_KINDS.values():
            self.kind = [k for k, v in _SEQ_KINDS.items()
                         if v == int(kind)][0]
        else:
            raise ValueError(f"kind must be one of "
                             f"{sorted(_SEQ_KINDS)}, got {kind!r}")
        if self._kind is not None and self.kind != self._kind:
            raise ValueError(f"{type(self).__name__} has fixed "
                             f"kind={self._kind!r}")
        self.hidden_dim, self.n_heads, self.n_blocks = \
            hidden_dim, n_heads, n_blocks
        self.ffn_dim, self.dropout = ffn_dim, dropout
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.l2, self.seed, self.classes = l2, seed, classes
        self._h = None
    def _cfg(self):
        return _SeqConfig(_SEQ_KINDS[self.kind], self.hidden_dim,
                          self.n_heads, self.n_blocks,
                          0 if self.ffn_dim is None else self.ffn_dim,
                          self.dropout, self.lr, self.epochs,
                          self.batch_size, self.l2, self.seed)
    def _check_fitted(self, X):
        if not getattr(self, "_h", None):
            raise ValueError(f"{type(self).__name__} is not fitted yet")
        if X.shape[2] != self.input_dim_:
            raise ValueError(f"X input_dim {X.shape[2]} != fitted "
                             f"input_dim {self.input_dim_}")
    def _finish_fit(self, X, output_dim):
        self.input_dim_ = X.shape[2]
        self.output_dim_ = output_dim
        self.initial_loss_ = _lib.ml_seq_model_initial_loss(self._h)
        self.loss_ = _lib.ml_seq_model_final_loss(self._h)
        self.n_params_ = int(_lib.ml_seq_model_n_params(self._h))
        return self
    def _raw_predict(self, X):
        X = _X_seq(X); self._check_fitted(X)
        out = np.empty((X.shape[0], self.output_dim_))
        _lib.ml_seq_model_predict(self._h, _dp(X), X.shape[0],
                                  X.shape[1], _dp(out))
        return out
    def save_params(self, path):
        if not getattr(self, "_h", None):
            raise ValueError(f"{type(self).__name__} is not fitted yet")
        rc = _lib.ml_seq_model_save_params(self._h, str(path).encode())
        if rc != 0: raise ValueError("save_params failed")
        return path
    def load_params(self, path):
        """Load parameters into this (fitted or from_params-created)
        model; dims must match the saved model exactly."""
        if not getattr(self, "_h", None):
            raise ValueError("load_params needs a fitted model or "
                             "from_params(); architecture is not "
                             "stored in the parameter file")
        rc = _lib.ml_seq_model_load_params(self._h, str(path).encode())
        if rc != 0:
            raise ValueError("load_params failed (missing file or "
                             "architecture mismatch)")
        return self
    @classmethod
    def from_params(cls, path, input_dim, output_dim=None, **kwargs):
        """Create an untrained model with the given dims and load
        saved parameters into it. output_dim is the regression
        width (default 1) or, for classifiers, the class count
        (required there, or pass classes=...). kwargs are the
        constructor hyperparameters that affect architecture
        (hidden_dim, n_heads, n_blocks, ffn_dim, kind)."""
        model = cls(**kwargs)
        if model._is_classifier:
            n_out = output_dim or model.classes
            if not n_out:
                raise ValueError("classifier from_params needs "
                                 "output_dim/classes")
        else:
            n_out = output_dim or 1
        cfg = model._cfg()
        model._h = _lib.ml_seq_model_new(
            _SEQ_KINDS[model.kind], int(input_dim), int(n_out),
            1 if model._is_classifier else 0, ctypes.byref(cfg))
        if not model._h:
            raise ValueError("could not create sequence model "
                             "(check hidden_dim % n_heads)")
        model.input_dim_, model.output_dim_ = int(input_dim), int(n_out)
        if model._is_classifier: model._ncls = int(n_out)
        model.initial_loss_ = model.loss_ = float("nan")
        model.n_params_ = int(_lib.ml_seq_model_n_params(model._h))
        return model.load_params(path)

class SequenceRegressor(_SequenceBase):
    """Sequence regressor, MSE loss. y: (n,) or (n, output_dim);
    predict returns (n, output_dim). See _SequenceBase for params."""
    def fit(self, X, y):
        X = _X_seq(X)
        y = np.ascontiguousarray(y, dtype=np.float64)
        if y.ndim == 1: y = np.ascontiguousarray(y[:, None])
        if y.ndim != 2 or y.shape[0] != X.shape[0] or y.shape[1] == 0:
            raise ValueError("y must be (n,) or (n, output_dim) "
                             "matching X")
        self.close()
        cfg = self._cfg()
        self._h = _lib.ml_seq_regressor_fit(
            _dp(X), _dp(y), X.shape[0], X.shape[1], X.shape[2],
            y.shape[1], ctypes.byref(cfg))
        if not self._h:
            raise ValueError("sequence regressor fit failed "
                             "(check hidden_dim % n_heads)")
        return self._finish_fit(X, y.shape[1])
    def predict(self, X): return self._raw_predict(X)
    def score(self, X, y):
        y = np.asarray(y, dtype=np.float64)
        return r2_score(y.ravel(), self.predict(X).ravel())

class SequenceClassifier(_SequenceBase):
    """Sequence classifier, softmax cross-entropy. y: (n,) labels
    in 0..classes-1 (classes inferred as max(y)+1 unless given)."""
    _is_classifier = True
    def fit(self, X, y):
        X = _X_seq(X)
        y = np.ascontiguousarray(y, dtype=np.int32)
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y must be 1D with len == n")
        self._ncls = int(self.classes) if self.classes \
            else int(y.max()) + 1
        if self._ncls < 2 or y.min() < 0 or y.max() >= self._ncls:
            raise ValueError("labels must be in 0..classes-1, "
                             "classes >= 2")
        self.close()
        cfg = self._cfg()
        self._h = _lib.ml_seq_classifier_fit(
            _dp(X), _ip(y), X.shape[0], X.shape[1], X.shape[2],
            self._ncls, ctypes.byref(cfg))
        if not self._h:
            raise ValueError("sequence classifier fit failed "
                             "(check hidden_dim % n_heads)")
        return self._finish_fit(X, self._ncls)
    def predict_proba(self, X):
        X = _X_seq(X); self._check_fitted(X)
        out = np.empty((X.shape[0], self._ncls))
        _lib.ml_seq_model_predict_proba(self._h, _dp(X), X.shape[0],
                                        X.shape[1], _dp(out))
        return out
    def predict(self, X):
        X = _X_seq(X); self._check_fitted(X)
        out = np.empty(X.shape[0], np.int32)
        _lib.ml_seq_model_predict_class(self._h, _dp(X), X.shape[0],
                                        X.shape[1], _ip(out))
        return out
    def score(self, X, y): return accuracy_score(y, self.predict(X))

class RNNRegressor(SequenceRegressor): _kind = "rnn"
class LSTMRegressor(SequenceRegressor): _kind = "lstm"
class GRURegressor(SequenceRegressor): _kind = "gru"
class TransformerRegressor(SequenceRegressor): _kind = "transformer"
class RNNClassifier(SequenceClassifier): _kind = "rnn"
class LSTMClassifier(SequenceClassifier): _kind = "lstm"
class GRUClassifier(SequenceClassifier): _kind = "gru"
class TransformerClassifier(SequenceClassifier): _kind = "transformer"

# argtypes/restype for every sequence-model entry point. Pointer
# arguments must be declared VP/DP/IP: without argtypes ctypes
# truncates heap handles to 32-bit ints (see _ARG note below).
for _f in ("ml_seq_model_new", "ml_seq_regressor_fit",
           "ml_seq_classifier_fit"):
    getattr(_lib, _f).restype = VP
for _f in ("ml_seq_model_initial_loss", "ml_seq_model_final_loss"):
    getattr(_lib, _f).restype = ctypes.c_double
for _f in ("ml_seq_model_kind", "ml_seq_model_input_dim",
           "ml_seq_model_output_dim", "ml_seq_model_is_classifier",
           "ml_seq_model_n_params", "ml_seq_model_save_params",
           "ml_seq_model_load_params"):
    getattr(_lib, _f).restype = ctypes.c_int
_lib.ml_seq_model_free.restype = None
_lib.ml_seq_model_predict.restype = None
_lib.ml_seq_model_predict_proba.restype = None
_lib.ml_seq_model_predict_class.restype = None
_I2 = ctypes.c_int
_lib.ml_seq_model_new.argtypes = [_I2, _I2, _I2, _I2, VP]
_lib.ml_seq_regressor_fit.argtypes = [DP, DP, _I2, _I2, _I2, _I2, VP]
_lib.ml_seq_classifier_fit.argtypes = [DP, IP, _I2, _I2, _I2, _I2, VP]
_lib.ml_seq_model_predict.argtypes = [VP, DP, _I2, _I2, DP]
_lib.ml_seq_model_predict_proba.argtypes = [VP, DP, _I2, _I2, DP]
_lib.ml_seq_model_predict_class.argtypes = [VP, DP, _I2, _I2, IP]
_lib.ml_seq_model_initial_loss.argtypes = [VP]
_lib.ml_seq_model_final_loss.argtypes = [VP]
_lib.ml_seq_model_kind.argtypes = [VP]
_lib.ml_seq_model_input_dim.argtypes = [VP]
_lib.ml_seq_model_output_dim.argtypes = [VP]
_lib.ml_seq_model_is_classifier.argtypes = [VP]
_lib.ml_seq_model_n_params.argtypes = [VP]
_lib.ml_seq_model_save_params.argtypes = [VP, ctypes.c_char_p]
_lib.ml_seq_model_load_params.argtypes = [VP, ctypes.c_char_p]
_lib.ml_seq_model_free.argtypes = [VP]

# ---------------- metrics ----------------
def accuracy_score(y_true, y_pred):
    a = np.ascontiguousarray(y_true, dtype=np.int32)
    b = np.ascontiguousarray(y_pred, dtype=np.int32)
    return _lib.ml_accuracy(_ip(a), _ip(b), len(a))
def mean_squared_error(y_true, y_pred):
    a = np.ascontiguousarray(y_true, dtype=np.float64)
    b = np.ascontiguousarray(y_pred, dtype=np.float64)
    return _lib.ml_mse(_dp(a), _dp(b), len(a))
def r2_score(y_true, y_pred):
    a = np.ascontiguousarray(y_true, dtype=np.float64)
    b = np.ascontiguousarray(y_pred, dtype=np.float64)
    return _lib.ml_r2(_dp(a), _dp(b), len(a))
def confusion_matrix(y_true, y_pred, classes=None):
    a = np.ascontiguousarray(y_true, dtype=np.int32)
    b = np.ascontiguousarray(y_pred, dtype=np.int32)
    c = classes or int(max(a.max(), b.max()))+1
    out = np.empty((c, c), np.int32)
    _lib.ml_confusion_matrix(_ip(a), _ip(b), len(a), c, _ip(out)); return out
def precision_score(y_true, y_pred, pos_label=1):
    a = np.ascontiguousarray(y_true, dtype=np.int32)
    b = np.ascontiguousarray(y_pred, dtype=np.int32)
    return _lib.ml_precision(_ip(a), _ip(b), len(a), pos_label)
def recall_score(y_true, y_pred, pos_label=1):
    a = np.ascontiguousarray(y_true, dtype=np.int32)
    b = np.ascontiguousarray(y_pred, dtype=np.int32)
    return _lib.ml_recall(_ip(a), _ip(b), len(a), pos_label)
def f1_score(y_true, y_pred, pos_label=1):
    a = np.ascontiguousarray(y_true, dtype=np.int32)
    b = np.ascontiguousarray(y_pred, dtype=np.int32)
    return _lib.ml_f1(_ip(a), _ip(b), len(a), pos_label)
def roc_auc_score(y_true, y_score):
    a = np.ascontiguousarray(y_true, dtype=np.int32)
    s = np.ascontiguousarray(y_score, dtype=np.float64)
    return _lib.ml_roc_auc(_ip(a), _dp(s), len(a))
def log_loss(y_true, y_proba):
    a = np.ascontiguousarray(y_true, dtype=np.int32)
    p = np.ascontiguousarray(y_proba, dtype=np.float64)
    if p.ndim == 2: p = np.ascontiguousarray(p[:, 1])
    return _lib.ml_log_loss(_ip(a), _dp(p), len(a))

# ---------------- cross-validation ----------------
def kfold_indices(n, k=5, shuffle=True, seed=2027, y=None):
    """Returns list of (train_idx, test_idx). y given -> stratified."""
    fold = np.empty(n, np.int32); rng = _rng(seed)
    if y is not None:
        ya = np.ascontiguousarray(y, dtype=np.int32)
        _lib.ml_stratified_kfold(_ip(ya), n, k, ctypes.byref(rng), _ip(fold))
    else:
        _lib.ml_kfold(n, k, 1 if shuffle else 0, ctypes.byref(rng), _ip(fold))
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(k)]

def cross_val_score(make_estimator, X, y, cv=5, seed=2027, stratified=False):
    """make_estimator: callable returning a fresh estimator with fit/score.

    Deliberately sequential: estimators are arbitrary Python objects
    and are not assumed thread-safe, so folds are NOT parallelised
    here. (The C ml_cross_val_score_mt parallelises over folds for
    thread-safe C score functions; a parallel forest inside each fold
    -- RandomForest*(n_threads=0) -- is the safe way to use cores
    from Python.)
    """
    X, y = _X(X), np.asarray(y)
    folds = kfold_indices(len(y), cv, seed=seed, y=y if stratified else None)
    scores = []
    for tr, te in folds:
        est = make_estimator(); est.fit(X[tr], y[tr])
        scores.append(est.score(X[te], y[te])); est.close() if hasattr(est, "close") else None
    return np.array(scores)

# restype fixes (ctypes defaults to int)
for _f in ("ml_accuracy", "ml_mse", "ml_r2", "ml_precision", "ml_recall",
           "ml_f1", "ml_roc_auc", "ml_log_loss", "ml_forest_oob_score",
           "ml_mlp_final_loss"):
    getattr(_lib, _f).restype = ctypes.c_double
for _f in ("ml_tree_classifier_fit", "ml_tree_regressor_fit",
           "ml_forest_classifier_fit", "ml_forest_regressor_fit",
           "ml_gbm_classifier_fit", "ml_gbm_regressor_fit",
           "ml_mlp_classifier_fit", "ml_mlp_regressor_fit"):
    getattr(_lib, _f).restype = VP

# argtypes for functions taking double scalars (ctypes needs these)
_I, _D = ctypes.c_int, ctypes.c_double
_lib.ml_linear_regression_fit.argtypes = [DP, DP, _I, _I, _D, DP, DP]
_lib.ml_linear_predict.argtypes = [DP, _I, _I, DP, _D, DP]
_lib.ml_logistic_regression_fit.argtypes = [DP, IP, _I, _I, _D, _I, _D, DP, DP]
_lib.ml_logistic_predict_proba.argtypes = [DP, _I, _I, DP, _D, DP]
_lib.ml_train_test_split.argtypes = [_I, _D, VP, IP, IP, IP, IP]

# ---------------- classical round 2 + hist GBM ----------------
class SVC(_HandleModel):
    """Binary SVM (simplified Platt SMO). kernel: 'rbf' or 'linear'."""
    _free = "ml_svm_free"
    def __init__(self, C=1.0, gamma=0.0, kernel="rbf", max_iter=200):
        self.C, self.gamma, self.kernel, self.max_iter = C, gamma, kernel, max_iter
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self._h = _lib.ml_svm_fit(_dp(X), _ip(y), X.shape[0], X.shape[1],
                                  self.C, self.gamma,
                                  {"linear": 0, "rbf": 1}[self.kernel], self.max_iter)
        if not self._h: raise ValueError("SVM fit failed")
        return self
    def decision_function(self, X):
        X = _X(X); out = np.empty(X.shape[0])
        _lib.ml_svm_decision(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def predict(self, X):
        X = _X(X); out = np.empty(X.shape[0], np.int32)
        _lib.ml_svm_predict_class(self._h, _dp(X), X.shape[0], _ip(out)); return out
    def score(self, X, y): return accuracy_score(y, self.predict(X))

class GaussianProcessRegressor(_HandleModel):
    _free = "ml_gp_free"
    def __init__(self, lengthscale=1.0, signal_var=0.0, noise_var=1e-6,
                 optimize=True):
        self.lengthscale, self.signal_var = lengthscale, signal_var
        self.noise_var, self.optimize = noise_var, optimize
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.float64)
        self._h = _lib.ml_gp_fit(_dp(X), _dp(y), X.shape[0], X.shape[1],
                                 self.lengthscale, self.signal_var,
                                 self.noise_var, 1 if self.optimize else 0)
        if not self._h: raise ValueError("GP fit failed")
        self.log_marginal_likelihood_ = _lib.ml_gp_log_marginal_likelihood(self._h)
        return self
    def predict(self, X, return_std=False):
        X = _X(X); mean = np.empty(X.shape[0]); var = np.empty(X.shape[0])
        _lib.ml_gp_predict(self._h, _dp(X), X.shape[0], _dp(mean), _dp(var))
        return (mean, np.sqrt(np.maximum(var, 0))) if return_std else mean
    def score(self, X, y): return r2_score(y, self.predict(X))

class GaussianMixture(_HandleModel):
    _free = "ml_gmm_free"
    def __init__(self, n_components=2, max_iter=300, reg=1e-6, seed=2027):
        self.k, self.max_iter, self.reg, self.seed = n_components, max_iter, reg, seed
    def fit(self, X):
        X = _X(X); rng = _rng(self.seed)
        self._h = _lib.ml_gmm_fit(_dp(X), X.shape[0], X.shape[1], self.k,
                                  self.max_iter, self.reg, ctypes.byref(rng))
        if not self._h: raise ValueError("GMM fit failed")
        self.means_ = np.ctypeslib.as_array(
            ctypes.cast(_lib.ml_gmm_means(self._h), DP),
            shape=(self.k, X.shape[1])).copy()
        self.weights_ = np.ctypeslib.as_array(
            ctypes.cast(_lib.ml_gmm_weights(self._h), DP),
            shape=(self.k,)).copy()
        self.loglikelihood_ = _lib.ml_gmm_loglikelihood(self._h)
        return self
    def predict_proba(self, X):
        X = _X(X); out = np.empty((X.shape[0], self.k))
        _lib.ml_gmm_predict_proba(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def predict(self, X):
        X = _X(X); out = np.empty(X.shape[0], np.int32)
        _lib.ml_gmm_predict(self._h, _dp(X), X.shape[0], _ip(out)); return out

class _NbBase(_HandleModel):
    _free = "ml_nb_free"
    def predict_proba(self, X):
        X = _X(X); out = np.empty((X.shape[0], self._ncls))
        _lib.ml_nb_predict_proba(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def predict(self, X): return self.predict_proba(X).argmax(1)
    def score(self, X, y): return accuracy_score(y, self.predict(X))

class GaussianNB(_NbBase):
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self._ncls = int(y.max())+1
        self._h = _lib.ml_nb_gaussian_fit(_dp(X), _ip(y), X.shape[0],
                                          X.shape[1], self._ncls)
        return self

class MultinomialNB(_NbBase):
    def __init__(self, alpha=1.0): self.alpha = alpha
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self._ncls = int(y.max())+1
        self._h = _lib.ml_nb_multinomial_fit(_dp(X), _ip(y), X.shape[0],
                                             X.shape[1], self._ncls, self.alpha)
        return self

class _Discriminant(_HandleModel):
    def predict_proba(self, X):
        X = _X(X); out = np.empty((X.shape[0], self._ncls))
        getattr(_lib, self._proba)(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def predict(self, X): return self.predict_proba(X).argmax(1)
    def score(self, X, y): return accuracy_score(y, self.predict(X))

class LinearDiscriminantAnalysis(_Discriminant):
    _free = "ml_lda_free"; _proba = "ml_lda_predict_proba"
    def __init__(self, shrinkage=0.0): self.shrinkage = shrinkage
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self._ncls = int(y.max())+1
        self._h = _lib.ml_lda_fit(_dp(X), _ip(y), X.shape[0], X.shape[1],
                                  self._ncls, self.shrinkage)
        return self

class QuadraticDiscriminantAnalysis(_Discriminant):
    _free = "ml_qda_free"; _proba = "ml_qda_predict_proba"
    def __init__(self, reg=1e-6): self.reg = reg
    def fit(self, X, y):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self._ncls = int(y.max())+1
        self._h = _lib.ml_qda_fit(_dp(X), _ip(y), X.shape[0], X.shape[1],
                                  self._ncls, self.reg)
        return self

class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps, self.min_samples = eps, min_samples
    def fit(self, X):
        X = _X(X); self.labels_ = np.empty(X.shape[0], np.int32)
        rc = _lib.ml_dbscan(_dp(X), X.shape[0], X.shape[1], self.eps,
                            self.min_samples, _ip(self.labels_))
        if rc < 0: raise ValueError("DBSCAN failed")
        self.n_clusters_ = rc; return self
    def fit_predict(self, X): return self.fit(X).labels_

class IsolationForest(_HandleModel):
    _free = "ml_iforest_free"
    def __init__(self, n_estimators=100, subsample=256, seed=2027):
        self.n_estimators, self.subsample, self.seed = n_estimators, subsample, seed
    def fit(self, X):
        X = _X(X); rng = _rng(self.seed)
        self._h = _lib.ml_iforest_fit(_dp(X), X.shape[0], X.shape[1],
                                      self.n_estimators, self.subsample,
                                      ctypes.byref(rng))
        return self
    def score_samples(self, X):
        """Higher = more anomalous (note: sklearn uses opposite sign)."""
        X = _X(X); out = np.empty(X.shape[0])
        _lib.ml_iforest_score(self._h, _dp(X), X.shape[0], _dp(out)); return out

class _HistGbmConfig(ctypes.Structure):
    # Field order/types must match MlHistGbmConfig in include/libml.h.
    _fields_ = [("n_estimators", _I), ("learning_rate", _D), ("max_depth", _I),
                ("min_samples_leaf", _I), ("subsample", _D), ("max_bins", _I),
                ("early_stopping_rounds", _I), ("categorical", IP),
                ("reg_lambda", _D), ("reg_alpha", _D), ("gamma", _D),
                ("min_child_weight", _D), ("max_delta_step", _D),
                ("colsample_bytree", _D), ("colsample_bylevel", _D),
                ("growth_policy", _I), ("num_leaves", _I), ("n_threads", _I),
                ("dart", _I), ("dart_rate", _D), ("oblivious", _I),
                ("monotone_constraints", IP), ("categorical_encoding", _I),
                ("cat_prior_weight", _D), ("goss", _I),
                ("goss_top_rate", _D), ("goss_other_rate", _D),
                ("efb", _I), ("efb_max_conflict_rate", _D)]

def _enum_value(value, mapping, name):
    """Accept a string key or its int code; reject anything else."""
    if isinstance(value, str):
        if value in mapping: return mapping[value]
    elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if int(value) in mapping.values(): return int(value)
    raise ValueError(f"{name} must be one of {sorted(mapping)} or "
                     f"{sorted(mapping.values())}, got {value!r}")

class _HistGbmBase(_HandleModel):
    _free = "ml_hist_gbm_free"
    def __init__(self, n_estimators=200, learning_rate=0.1, max_depth=6,
                 min_samples_leaf=1, subsample=1.0, max_bins=255,
                 early_stopping_rounds=0, categorical=None, seed=2027,
                 reg_lambda=1.0, reg_alpha=0.0, gamma=0.0,
                 min_child_weight=0.0, max_delta_step=0.0,
                 colsample_bytree=1.0, colsample_bylevel=1.0,
                 growth_policy="level", num_leaves=31, n_threads=0,
                 dart=False, dart_rate=0.1, oblivious=False,
                 monotone_constraints=None, categorical_encoding="native",
                 cat_prior_weight=1.0, goss=False, goss_top_rate=0.2,
                 goss_other_rate=0.1, efb=False,
                 efb_max_conflict_rate=0.0):
        """categorical: iterable of feature indices treated as integer codes.
        growth_policy: 'level' (0) or 'leaf' (1, leaf-wise, num_leaves cap).
        categorical_encoding: 'native' (0, one-vs-rest splits) or
        'ordered' (1, ordered target encoding; regressor/binary only).
        monotone_constraints: per-feature -1/0/+1 list, length == d,
        validated at fit time. n_threads=0 -> all cores (OpenMP builds).
        goss: LightGBM gradient-based one-side sampling; mutually
        exclusive with subsample<1 (raises ValueError here; the C API
        ignores subsample when goss is on). efb: exclusive feature
        bundling of sparse mutually-exclusive features; see
        n_bundled_features_ after fit. EFB/ordered-encoding models
        cannot be exported to ONNX (preprocessing not in graph)."""
        if goss and subsample < 1.0:
            raise ValueError("goss and subsample<1 are mutually exclusive")
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf
        self.subsample, self.max_bins = subsample, max_bins
        self.early_stopping_rounds = early_stopping_rounds
        self.categorical, self.seed = categorical, seed
        self.reg_lambda, self.reg_alpha, self.gamma = reg_lambda, reg_alpha, gamma
        self.min_child_weight, self.max_delta_step = min_child_weight, max_delta_step
        self.colsample_bytree = colsample_bytree
        self.colsample_bylevel = colsample_bylevel
        self.growth_policy = growth_policy
        self._growth_policy = _enum_value(
            growth_policy, {"level": 0, "leaf": 1}, "growth_policy")
        self.num_leaves, self.n_threads = num_leaves, n_threads
        self.dart, self.dart_rate = dart, dart_rate
        self.oblivious = oblivious
        self.monotone_constraints = monotone_constraints
        self.categorical_encoding = categorical_encoding
        self._categorical_encoding = _enum_value(
            categorical_encoding, {"native": 0, "ordered": 1},
            "categorical_encoding")
        self.cat_prior_weight = cat_prior_weight
        self.goss, self.goss_top_rate = goss, goss_top_rate
        self.goss_other_rate = goss_other_rate
        self.efb, self.efb_max_conflict_rate = efb, efb_max_conflict_rate
    def _make_cfg(self, d):
        cat = None
        if self.categorical is not None:
            cat_arr = np.zeros(d, np.int32)
            cat_arr[list(self.categorical)] = 1
            self._cat_arr = np.ascontiguousarray(cat_arr)
            cat = _ip(self._cat_arr)
        mono = None
        if self.monotone_constraints is not None:
            mono_arr = np.asarray(self.monotone_constraints)
            if mono_arr.shape != (d,):
                raise ValueError(
                    f"monotone_constraints must have length d={d}, "
                    f"got shape {mono_arr.shape}")
            if not np.all(np.isin(mono_arr, (-1, 0, 1))):
                raise ValueError("monotone_constraints entries must be -1, 0 or 1")
            self._mono_arr = np.ascontiguousarray(mono_arr, dtype=np.int32)
            mono = _ip(self._mono_arr)
        return _HistGbmConfig(
            self.n_estimators, self.learning_rate, self.max_depth,
            self.min_samples_leaf, self.subsample, self.max_bins,
            self.early_stopping_rounds, cat,
            self.reg_lambda, self.reg_alpha, self.gamma,
            self.min_child_weight, self.max_delta_step,
            self.colsample_bytree, self.colsample_bylevel,
            self._growth_policy, self.num_leaves, self.n_threads,
            1 if self.dart else 0, self.dart_rate,
            1 if self.oblivious else 0, mono,
            self._categorical_encoding, self.cat_prior_weight,
            1 if self.goss else 0, self.goss_top_rate,
            self.goss_other_rate, 1 if self.efb else 0,
            self.efb_max_conflict_rate)
    def _finish(self, d):
        self.best_iteration_ = _lib.ml_hist_gbm_best_iteration(self._h)
        self.n_trees_ = _lib.ml_hist_gbm_n_trees(self._h)
        self.n_splits_ = _lib.ml_hist_gbm_n_splits(self._h)
        self.tree_leaves_ = np.array(
            [_lib.ml_hist_gbm_tree_leaves(self._h, t)
             for t in range(self.n_trees_)], dtype=int)
        self.feature_importances_ = np.empty(d)
        _lib.ml_hist_gbm_feature_importance(self._h, _dp(self.feature_importances_))
        self.n_bundled_features_ = int(
            _lib.ml_hist_gbm_n_bundled_features(self._h))
        return self
    def export_onnx(self, path):
        """Export to ONNX (ai.onnx.ml TreeEnsemble). Raises ValueError
        for EFB / ordered-encoding models (preprocessing not in graph)."""
        rc = _lib.ml_hist_gbm_export_onnx(self._h, str(path).encode())
        if rc != 0:
            raise ValueError("ONNX export failed (EFB/ordered-encoding "
                             "models are not exportable)")
        return path
    def tree_leaves(self, t=None):
        """Leaf count of tree t, or an array over all trees if t is None."""
        if t is not None:
            return int(_lib.ml_hist_gbm_tree_leaves(self._h, int(t)))
        return np.array([_lib.ml_hist_gbm_tree_leaves(self._h, i)
                         for i in range(_lib.ml_hist_gbm_n_trees(self._h))],
                        dtype=int)

class HistGradientBoostingClassifier(_HistGbmBase):
    """Histogram GBM, multiclass softmax, NaN-aware, categorical support.
    See _HistGbmBase.__init__ for parameters."""
    def fit(self, X, y, X_val=None, y_val=None):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.int32)
        self._ncls = int(y.max())+1; cfg = self._make_cfg(X.shape[1])
        rng = _rng(self.seed)
        if X_val is not None:
            Xv = _X(X_val); yv = np.ascontiguousarray(y_val, dtype=np.int32)
            args = (_dp(Xv), _ip(yv), Xv.shape[0])
        else:
            args = (None, None, 0)
        self._h = _lib.ml_hist_gbm_classifier_fit(
            _dp(X), _ip(y), X.shape[0], X.shape[1], self._ncls,
            ctypes.byref(cfg), args[0], args[1], args[2], ctypes.byref(rng))
        if not self._h: raise ValueError("HistGBM fit failed")
        return self._finish(X.shape[1])
    def predict_proba(self, X):
        X = _X(X); out = np.empty((X.shape[0], self._ncls))
        _lib.ml_hist_gbm_predict_proba(self._h, _dp(X), X.shape[0], _dp(out))
        return out
    def predict(self, X): return self.predict_proba(X).argmax(1)
    def score(self, X, y): return accuracy_score(y, self.predict(X))

class HistGradientBoostingRegressor(_HistGbmBase):
    """Histogram GBM regressor. See _HistGbmBase.__init__ for parameters."""
    def fit(self, X, y, X_val=None, y_val=None):
        X = _X(X); y = np.ascontiguousarray(y, dtype=np.float64)
        cfg = self._make_cfg(X.shape[1]); rng = _rng(self.seed)
        if X_val is not None:
            Xv = _X(X_val); yv = np.ascontiguousarray(y_val, dtype=np.float64)
            args = (_dp(Xv), _dp(yv), Xv.shape[0])
        else:
            args = (None, None, 0)
        self._h = _lib.ml_hist_gbm_regressor_fit(
            _dp(X), _dp(y), X.shape[0], X.shape[1], ctypes.byref(cfg),
            args[0], args[1], args[2], ctypes.byref(rng))
        if not self._h: raise ValueError("HistGBM fit failed")
        return self._finish(X.shape[1])
    def predict(self, X):
        X = _X(X); out = np.empty(X.shape[0])
        _lib.ml_hist_gbm_predict(self._h, _dp(X), X.shape[0], _dp(out)); return out
    def score(self, X, y): return r2_score(y, self.predict(X))

class ExclusiveFeatureBundling(_HandleModel):
    """LightGBM EFB transformer: bundle sparse mutually-exclusive
    features (0 = absent) into shared offset-encoded features."""
    _free = "ml_efb_free"
    def __init__(self, max_conflict_rate=0.0):
        self.max_conflict_rate = max_conflict_rate
    def fit(self, X):
        X = _X(X)
        self._h = _lib.ml_efb_fit(_dp(X), X.shape[0], X.shape[1],
                                  self.max_conflict_rate)
        if not self._h: raise ValueError("EFB fit failed")
        self.n_bundles_ = int(_lib.ml_efb_n_bundles(self._h))
        self.bundle_of_ = np.array(
            [_lib.ml_efb_bundle_of(self._h, j) for j in range(X.shape[1])])
        return self
    def transform(self, X):
        X = _X(X); out = np.empty((X.shape[0], self.n_bundles_))
        _lib.ml_efb_transform(self._h, _dp(X), X.shape[0], _dp(out))
        return out
    def fit_transform(self, X):
        return self.fit(X).transform(X)

def goss_sample(grad, top_rate=0.2, other_rate=0.1, seed=None):
    """GOSS row selection: returns (indices, weights). Largest
    |grad| rows kept with weight 1, sampled rest amplified by
    (1-top_rate)/other_rate."""
    grad = np.ascontiguousarray(grad, dtype=np.float64)
    idx = np.empty(len(grad), np.int32); w = np.empty(len(grad))
    if seed is None:
        cnt = _lib.ml_goss_sample(_dp(grad), len(grad), top_rate,
                                  other_rate, None, _ip(idx), _dp(w))
    else:
        rng = _rng(seed)
        cnt = _lib.ml_goss_sample(_dp(grad), len(grad), top_rate,
                                  other_rate, ctypes.byref(rng),
                                  _ip(idx), _dp(w))
    if cnt < 0: raise ValueError("goss_sample failed")
    return idx[:cnt], w[:cnt]

def ordered_target_encode(codes, y, prior_weight=1.0, seed=None):
    """CatBoost-style ordered target encoding of one categorical column.

    Rows are visited in a random permutation; each row's encoding is
    (sum of earlier same-code targets + prior_weight*mean(y)) /
    (count of earlier same-code rows + prior_weight), so a row's own
    target never leaks into its encoding. seed=None passes a NULL rng
    (C-side fixed internal seed); an int seed is reproducible."""
    codes = np.ascontiguousarray(codes, dtype=np.int32)
    y = np.ascontiguousarray(y, dtype=np.float64)
    if codes.ndim != 1 or y.ndim != 1 or len(codes) != len(y):
        raise ValueError("codes and y must be 1D arrays of equal length")
    out = np.empty(len(codes))
    if seed is None:
        rc = _lib.ml_ordered_target_encode(_ip(codes), _dp(y), len(codes),
                                           prior_weight, None, _dp(out))
    else:
        rng = _rng(seed)
        rc = _lib.ml_ordered_target_encode(_ip(codes), _dp(y), len(codes),
                                           prior_weight, ctypes.byref(rng),
                                           _dp(out))
    if rc != 0: raise ValueError("ordered_target_encode failed")
    return out

def hist_gbm_max_threads():
    """Max threads the C library was built to use (1 without OpenMP)."""
    return int(_lib.ml_hist_gbm_max_threads())

for _f in ("ml_svm_fit", "ml_gp_fit", "ml_gmm_fit", "ml_nb_gaussian_fit",
           "ml_nb_multinomial_fit", "ml_lda_fit", "ml_qda_fit",
           "ml_iforest_fit", "ml_hist_gbm_classifier_fit",
           "ml_hist_gbm_regressor_fit", "ml_gmm_means", "ml_gmm_weights"):
    getattr(_lib, _f).restype = VP
for _f in ("ml_gp_log_marginal_likelihood", "ml_gmm_loglikelihood"):
    getattr(_lib, _f).restype = ctypes.c_double
_lib.ml_svm_fit.argtypes = [DP, IP, _I, _I, _D, _D, _I, _I]
_lib.ml_gp_fit.argtypes = [DP, DP, _I, _I, _D, _D, _D, _I]
_lib.ml_gmm_fit.argtypes = [DP, _I, _I, _I, _I, _D, VP]
_lib.ml_nb_multinomial_fit.argtypes = [DP, IP, _I, _I, _I, _D]
_lib.ml_lda_fit.argtypes = [DP, IP, _I, _I, _I, _D]
_lib.ml_qda_fit.argtypes = [DP, IP, _I, _I, _I, _D]
_lib.ml_dbscan.argtypes = [DP, _I, _I, _D, _I, IP]
for _f in ("ml_hist_gbm_best_iteration", "ml_hist_gbm_n_trees",
           "ml_hist_gbm_tree_leaves", "ml_hist_gbm_n_splits",
           "ml_hist_gbm_max_threads", "ml_ordered_target_encode",
           "ml_hist_gbm_n_bundled_features", "ml_hist_gbm_export_onnx",
           "ml_mlp_export_onnx", "ml_goss_sample", "ml_efb_n_bundles",
           "ml_efb_bundle_of"):
    getattr(_lib, _f).restype = _I
_lib.ml_hist_gbm_n_trees.argtypes = [VP]
_lib.ml_hist_gbm_tree_leaves.argtypes = [VP, _I]
_lib.ml_hist_gbm_n_splits.argtypes = [VP]
_lib.ml_hist_gbm_max_threads.argtypes = []
_lib.ml_ordered_target_encode.argtypes = [IP, DP, _I, _D, VP, DP]
_lib.ml_efb_fit.restype = VP
_lib.ml_efb_fit.argtypes = [DP, _I, _I, _D]
_lib.ml_efb_transform.argtypes = [VP, DP, _I, DP]
_lib.ml_goss_sample.argtypes = [DP, _I, _D, _D, VP, IP, DP]
_lib.ml_hist_gbm_export_onnx.argtypes = [VP, ctypes.c_char_p]
_lib.ml_mlp_export_onnx.argtypes = [VP, ctypes.c_char_p]
_lib.ml_hist_gbm_n_bundled_features.argtypes = [VP]

# argtypes for every remaining entry point.  WITHOUT argtypes ctypes
# converts a Python int argument to a 32-bit C int, truncating heap
# handles (self._h) on machines whose heap sits above 4 GB -- it
# segfaulted on CI runners while passing on a VM with a low heap.
# Pointer arguments must therefore always be declared VP/DP/IP.
_ARG = {
 "ml_rng_seed": [VP, ctypes.c_ulonglong],
 "ml_scaler_fit": [VP, DP, _I, _I],
 "ml_scaler_transform": [VP, DP, _I],
 "ml_scaler_free": [VP],
 "ml_kmeans": [DP, _I, _I, _I, _I, VP, DP, IP, DP],
 "ml_pca": [DP, _I, _I, DP, DP, DP],
 "ml_pca_transform": [DP, _I, _I, DP, DP, _I, DP],
 "ml_accuracy": [IP, IP, _I],
 "ml_mse": [DP, DP, _I],
 "ml_r2": [DP, DP, _I],
 "ml_confusion_matrix": [IP, IP, _I, _I, IP],
 "ml_precision": [IP, IP, _I, _I],
 "ml_recall": [IP, IP, _I, _I],
 "ml_f1": [IP, IP, _I, _I],
 "ml_roc_auc": [IP, DP, _I],
 "ml_log_loss": [IP, DP, _I],
 "ml_kfold": [_I, _I, _I, VP, IP],
 "ml_stratified_kfold": [IP, _I, _I, VP, IP],
 "ml_tree_classifier_fit": [DP, IP, _I, _I, _I, VP, VP],
 "ml_tree_regressor_fit": [DP, DP, _I, _I, VP, VP],
 "ml_tree_predict": [VP, DP, _I, DP],
 "ml_tree_predict_proba": [VP, DP, _I, DP],
 "ml_tree_free": [VP],
 "ml_forest_classifier_fit": [DP, IP, _I, _I, _I, VP, VP],
 "ml_forest_regressor_fit": [DP, DP, _I, _I, VP, VP],
 "ml_forest_predict": [VP, DP, _I, DP],
 "ml_forest_predict_proba": [VP, DP, _I, DP],
 "ml_forest_oob_score": [VP],
 "ml_forest_free": [VP],
 "ml_gbm_classifier_fit": [DP, IP, _I, _I, VP, VP],
 "ml_gbm_regressor_fit": [DP, DP, _I, _I, VP, VP],
 "ml_gbm_predict": [VP, DP, _I, DP],
 "ml_gbm_predict_proba": [VP, DP, _I, DP],
 "ml_gbm_free": [VP],
 "ml_mlp_classifier_fit": [DP, IP, _I, _I, _I, VP],
 "ml_mlp_regressor_fit": [DP, DP, _I, _I, VP],
 "ml_mlp_predict": [VP, DP, _I, DP],
 "ml_mlp_predict_proba": [VP, DP, _I, DP],
 "ml_mlp_final_loss": [VP],
 "ml_mlp_free": [VP],
 "ml_svm_decision": [VP, DP, _I, DP],
 "ml_svm_predict_class": [VP, DP, _I, IP],
 "ml_svm_free": [VP],
 "ml_gp_predict": [VP, DP, _I, DP, DP],
 "ml_gp_log_marginal_likelihood": [VP],
 "ml_gp_free": [VP],
 "ml_gmm_predict": [VP, DP, _I, IP],
 "ml_gmm_predict_proba": [VP, DP, _I, DP],
 "ml_gmm_means": [VP],
 "ml_gmm_weights": [VP],
 "ml_gmm_loglikelihood": [VP],
 "ml_gmm_free": [VP],
 "ml_nb_gaussian_fit": [DP, IP, _I, _I, _I],
 "ml_nb_predict_proba": [VP, DP, _I, DP],
 "ml_nb_free": [VP],
 "ml_lda_predict_proba": [VP, DP, _I, DP],
 "ml_lda_free": [VP],
 "ml_qda_predict_proba": [VP, DP, _I, DP],
 "ml_qda_free": [VP],
 "ml_iforest_fit": [DP, _I, _I, _I, _I, VP],
 "ml_iforest_score": [VP, DP, _I, DP],
 "ml_iforest_free": [VP],
 "ml_hist_gbm_classifier_fit": [DP, IP, _I, _I, _I, VP, DP, IP, _I, VP],
 "ml_hist_gbm_regressor_fit": [DP, DP, _I, _I, VP, DP, DP, _I, VP],
 "ml_hist_gbm_predict": [VP, DP, _I, DP],
 "ml_hist_gbm_predict_proba": [VP, DP, _I, DP],
 "ml_hist_gbm_feature_importance": [VP, DP],
 "ml_hist_gbm_best_iteration": [VP],
 "ml_hist_gbm_free": [VP],
 "ml_efb_n_bundles": [VP],
 "ml_efb_bundle_of": [VP, _I],
 "ml_efb_free": [VP],
}
for _f, _a in _ARG.items():
    getattr(_lib, _f).argtypes = _a
