"""ctypes binding for libbayes (Phase 5).
NUTS sampling with a Python log-posterior callback:
    logpost(theta: np.ndarray) -> (float, grad: np.ndarray)
Callback overhead is per leapfrog step; fine for ledger-scale models
(dim < ~50, thousands of draws). For heavy models write the logpost in C.
"""
import ctypes, os
import numpy as np

_lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "..", "libbayes.so"))

_LOGPOST = ctypes.CFUNCTYPE(ctypes.c_double,
                            ctypes.POINTER(ctypes.c_double),
                            ctypes.POINTER(ctypes.c_double),
                            ctypes.c_void_p)

class _NutsConfig(ctypes.Structure):
    _fields_ = [("dim", ctypes.c_int), ("chains", ctypes.c_int),
                ("warmup", ctypes.c_int), ("draws", ctypes.c_int),
                ("max_treedepth", ctypes.c_int),
                ("target_accept", ctypes.c_double),
                ("seed", ctypes.c_ulonglong), ("dense_mass", ctypes.c_int)]

class _NutsResult(ctypes.Structure):
    _fields_ = [("draws", ctypes.POINTER(ctypes.c_double)),
                ("accept_rate", ctypes.POINTER(ctypes.c_double)),
                ("step_size", ctypes.POINTER(ctypes.c_double)),
                ("divergences", ctypes.POINTER(ctypes.c_int)),
                ("treedepth_hits", ctypes.POINTER(ctypes.c_int)),
                ("chains", ctypes.c_int), ("n_draws", ctypes.c_int),
                ("dim", ctypes.c_int)]

_lib.bayes_nuts_sample.restype = ctypes.c_int
_lib.bayes_rhat.argtypes = [ctypes.POINTER(ctypes.c_double)] + [ctypes.c_int]*3 + [ctypes.POINTER(ctypes.c_double)]
_lib.bayes_ess.argtypes = _lib.bayes_rhat.argtypes

def nuts_sample(logpost, dim, chains=4, warmup=1000, draws=1000,
                target_accept=0.8, seed=2027, dense_mass=False, init=None):
    """Returns dict: draws (chains,draws,dim), accept_rate, step_size,
    divergences, treedepth_hits, rhat (dim,), ess (dim,)."""
    def _cb(theta_p, grad_p, _ctx):
        theta = np.ctypeslib.as_array(theta_p, shape=(dim,)).copy()
        lp, grad = logpost(theta)
        np.ctypeslib.as_array(grad_p, shape=(dim,))[:] = grad
        return float(lp)
    cb = _LOGPOST(_cb)
    cfg = _NutsConfig(dim, chains, warmup, draws, 10, target_accept,
                      seed, 1 if dense_mass else 0)
    res = _NutsResult()
    init_p = None
    if init is not None:
        init_arr = np.ascontiguousarray(init, dtype=np.float64)
        init_p = init_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    rc = _lib.bayes_nuts_sample(cb, None, ctypes.byref(cfg), init_p, ctypes.byref(res))
    if rc != 0:
        raise RuntimeError(f"bayes_nuts_sample failed rc={rc}")
    draws_arr = np.ctypeslib.as_array(res.draws, shape=(chains, draws, dim)).copy()
    out = {
        "draws": draws_arr,
        "accept_rate": np.ctypeslib.as_array(res.accept_rate, shape=(chains,)).copy(),
        "step_size": np.ctypeslib.as_array(res.step_size, shape=(chains,)).copy(),
        "divergences": np.ctypeslib.as_array(res.divergences, shape=(chains,)).copy(),
        "treedepth_hits": np.ctypeslib.as_array(res.treedepth_hits, shape=(chains,)).copy(),
    }
    _lib.bayes_nuts_result_free(ctypes.byref(res))
    flat = np.ascontiguousarray(draws_arr)
    for name in ("rhat", "ess"):
        buf = np.empty(dim)
        getattr(_lib, f"bayes_{name}")(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            chains, draws, dim,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        out[name] = buf
    return out

class _HierLogistic(ctypes.Structure):
    _fields_ = [("y", ctypes.POINTER(ctypes.c_double)),
                ("t_idx", ctypes.POINTER(ctypes.c_int)),
                ("X", ctypes.POINTER(ctypes.c_double)),
                ("n", ctypes.c_int), ("G", ctypes.c_int), ("P", ctypes.c_int)]

def nuts_sample_hier_logistic(y, t_idx, X, chains=4, warmup=1000, draws=500,
                              target_accept=0.9, seed=2027):
    """Built-in C logpost (no Python callback): ~100x faster than callback."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    t_idx = np.ascontiguousarray(t_idx, dtype=np.int32)
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, P = X.shape; G = int(t_idx.max())+1; dim = 2+G+P
    ctx = _HierLogistic(y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        t_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                        X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        n, G, P)
    cfg = _NutsConfig(dim, chains, warmup, draws, 10, target_accept, seed, 1)
    res = _NutsResult()
    rc = _lib.bayes_nuts_sample(_lib.bayes_hier_logistic_logpost,
                                ctypes.byref(ctx), ctypes.byref(cfg), None,
                                ctypes.byref(res))
    if rc != 0:
        raise RuntimeError(f"bayes_nuts_sample failed rc={rc}")
    draws_arr = np.ctypeslib.as_array(res.draws, shape=(chains, draws, dim)).copy()
    out = {"draws": draws_arr,
           "accept_rate": np.ctypeslib.as_array(res.accept_rate, shape=(chains,)).copy(),
           "divergences": np.ctypeslib.as_array(res.divergences, shape=(chains,)).copy()}
    _lib.bayes_nuts_result_free(ctypes.byref(res))
    flat = np.ascontiguousarray(draws_arr)
    for name in ("rhat", "ess"):
        buf = np.empty(dim)
        getattr(_lib, f"bayes_{name}")(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            chains, draws, dim, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        out[name] = buf
    return out
