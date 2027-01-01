"""ctypes binding for libbayes (Phase 5).
NUTS sampling with a Python log-posterior callback:
    logpost(theta: np.ndarray) -> (float, grad: np.ndarray)
Callback overhead is per leapfrog step; fine for ledger-scale models
(dim < ~50, thousands of draws). For heavy models write the logpost in C.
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

_lib, _lib_path = _load_shared_lib("bayes", "LIBBAYES_SO")

_LOGPOST = ctypes.CFUNCTYPE(ctypes.c_double,
                            ctypes.POINTER(ctypes.c_double),
                            ctypes.POINTER(ctypes.c_double),
                            ctypes.c_void_p)

class _NutsConfig(ctypes.Structure):
    _fields_ = [("dim", ctypes.c_int), ("chains", ctypes.c_int),
                ("warmup", ctypes.c_int), ("draws", ctypes.c_int),
                ("max_treedepth", ctypes.c_int),
                ("target_accept", ctypes.c_double),
                ("seed", ctypes.c_ulonglong), ("dense_mass", ctypes.c_int),
                ("n_threads", ctypes.c_int)]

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
                target_accept=0.8, seed=2027, dense_mass=False, init=None,
                n_threads=1):
    """Returns dict: draws (chains,draws,dim), accept_rate, step_size,
    divergences, treedepth_hits, rhat (dim,), ess (dim,).

    n_threads must be 1: the logpost is a Python callback and cannot be
    called concurrently from several C threads. For parallel chains use
    nuts_sample_model / nuts_sample_hier_logistic (logpost in C)."""
    if n_threads > 1:
        raise ValueError(
            "n_threads>1 is not supported for a Python logpost callback "
            "(not thread-safe); use nuts_sample_model or "
            "nuts_sample_hier_logistic for parallel chains")
    def _cb(theta_p, grad_p, _ctx):
        theta = np.ctypeslib.as_array(theta_p, shape=(dim,)).copy()
        lp, grad = logpost(theta)
        np.ctypeslib.as_array(grad_p, shape=(dim,))[:] = grad
        return float(lp)
    cb = _LOGPOST(_cb)
    cfg = _NutsConfig(dim, chains, warmup, draws, 10, target_accept,
                      seed, 1 if dense_mass else 0, 1)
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
                              target_accept=0.9, seed=2027, n_threads=0):
    """Built-in C logpost (no Python callback): ~100x faster than callback.

    n_threads: 0 (default) = all cores, 1 = sequential, >1 = that many
    chains in parallel. The C logpost only reads the data arrays, so
    parallel chains are safe; draws are identical for any thread count
    (per-chain seed splitting). In an OPENMP=0 build it is ignored."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    t_idx = np.ascontiguousarray(t_idx, dtype=np.int32)
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, P = X.shape; G = int(t_idx.max())+1; dim = 2+G+P
    ctx = _HierLogistic(y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        t_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                        X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        n, G, P)
    # Generic C entry point treats n_threads<=0 as sequential (opt-in),
    # so translate the Python-level 0 = all cores here.
    nt = n_threads if n_threads > 0 else (os.cpu_count() or 1)
    cfg = _NutsConfig(dim, chains, warmup, draws, 10, target_accept, seed, 1, nt)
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

# ---- Phase 6 bindings ----
class _GaussApprox(ctypes.Structure):
    _fields_ = [("mean", ctypes.POINTER(ctypes.c_double)),
                ("sd", ctypes.POINTER(ctypes.c_double)),
                ("cov", ctypes.POINTER(ctypes.c_double)),
                ("elbo", ctypes.c_double), ("dim", ctypes.c_int),
                ("iters", ctypes.c_int)]

class _McmcResult(ctypes.Structure):
    _fields_ = [("draws", ctypes.POINTER(ctypes.c_double)),
                ("accept_rate", ctypes.c_double),
                ("n_draws", ctypes.c_int), ("dim", ctypes.c_int)]

def _make_cb(logpost, dim):
    def _cb(theta_p, grad_p, _ctx):
        theta = np.ctypeslib.as_array(theta_p, shape=(dim,)).copy()
        lp, grad = logpost(theta)
        np.ctypeslib.as_array(grad_p, shape=(dim,))[:] = grad
        return float(lp)
    return _LOGPOST(_cb)

def _approx_out(res, dim):
    out = {"mean": np.ctypeslib.as_array(res.mean, shape=(dim,)).copy(),
           "sd": np.ctypeslib.as_array(res.sd, shape=(dim,)).copy(),
           "cov": np.ctypeslib.as_array(res.cov, shape=(dim, dim)).copy(),
           "elbo": res.elbo}
    _lib.bayes_gauss_approx_free(ctypes.byref(res))
    return out

def advi(logpost, dim, full_rank=False, iters=3000, samples_per_iter=8,
         lr=0.05, seed=42):
    cb = _make_cb(logpost, dim); res = _GaussApprox()
    rc = _lib.bayes_advi(cb, None, dim, 1 if full_rank else 0, iters,
                         samples_per_iter, ctypes.c_double(lr), seed, ctypes.byref(res))
    if rc != 0: raise RuntimeError(f"bayes_advi rc={rc}")
    return _approx_out(res, dim)

def laplace(logpost, dim, init=None):
    cb = _make_cb(logpost, dim); res = _GaussApprox()
    init_p = None
    if init is not None:
        a = np.ascontiguousarray(init, dtype=np.float64)
        init_p = a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    rc = _lib.bayes_laplace(cb, None, dim, init_p, ctypes.byref(res))
    if rc != 0: raise RuntimeError(f"bayes_laplace rc={rc}")
    return _approx_out(res, dim)

def pathfinder(logpost, dim, init=None):
    cb = _make_cb(logpost, dim); res = _GaussApprox()
    init_p = None
    if init is not None:
        a = np.ascontiguousarray(init, dtype=np.float64)
        init_p = a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    rc = _lib.bayes_pathfinder(cb, None, dim, init_p, ctypes.byref(res))
    if rc != 0: raise RuntimeError(f"bayes_pathfinder rc={rc}")
    return _approx_out(res, dim)

def mh_sample(logpost, dim, warmup=2000, draws=10000, seed=7):
    cb = _make_cb(logpost, dim); res = _McmcResult()
    rc = _lib.bayes_mh_sample(cb, None, dim, warmup, draws, seed, ctypes.byref(res))
    if rc != 0: raise RuntimeError(f"bayes_mh_sample rc={rc}")
    out = {"draws": np.ctypeslib.as_array(res.draws, shape=(draws, dim)).copy(),
           "accept_rate": res.accept_rate}
    _lib.bayes_mcmc_result_free(ctypes.byref(res))
    return out

def slice_sample(logpost, dim, width=1.0, warmup=500, draws=10000, seed=8):
    cb = _make_cb(logpost, dim); res = _McmcResult()
    rc = _lib.bayes_slice_sample(cb, None, dim, ctypes.c_double(width), warmup, draws, seed,
                                 ctypes.byref(res))
    if rc != 0: raise RuntimeError(f"bayes_slice_sample rc={rc}")
    out = {"draws": np.ctypeslib.as_array(res.draws, shape=(draws, dim)).copy()}
    _lib.bayes_mcmc_result_free(ctypes.byref(res))
    return out

class _Loo(ctypes.Structure):
    _fields_ = [("elpd_loo", ctypes.c_double), ("p_loo", ctypes.c_double),
                ("se_elpd", ctypes.c_double), ("max_k", ctypes.c_double),
                ("n_bad_k", ctypes.c_int)]
class _Waic(ctypes.Structure):
    _fields_ = [("elpd_waic", ctypes.c_double), ("p_waic", ctypes.c_double)]

def loo_psis(loglik):
    """loglik: (S, n) pointwise log likelihood."""
    ll = np.ascontiguousarray(loglik, dtype=np.float64)
    S, n = ll.shape
    res = _Loo(); k = np.empty(n)
    rc = _lib.bayes_loo_psis(ll.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                             S, n, ctypes.byref(res),
                             k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if rc != 0: raise RuntimeError(f"bayes_loo_psis rc={rc}")
    return {"elpd_loo": res.elpd_loo, "p_loo": res.p_loo, "se": res.se_elpd,
            "max_k": res.max_k, "n_bad_k": res.n_bad_k, "k": k}

def waic(loglik):
    ll = np.ascontiguousarray(loglik, dtype=np.float64)
    S, n = ll.shape; res = _Waic()
    _lib.bayes_waic(ll.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    S, n, ctypes.byref(res))
    return {"elpd_waic": res.elpd_waic, "p_waic": res.p_waic}

# ---- Batch models: full-C logpost, data handed over once ----
# Fixes the callback-bound path above (benchmark logistic n=2000,P=11:
# NUTS via Python callback 89.1s ESS/s=10 vs numpy HMC 7.75s ESS/s=35).
# theta layouts: logistic/poisson beta[P] (include your own intercept
# column in X); linear/negbin/robust_t [beta(P), log_sigma/log_phi];
# hier_logistic [mu_a, log_tau, z[G], beta[P]].
# Priors: beta ~ N(0, prior_sd^2) for logistic/poisson/linear (default
# 2.5, var 6.25 as in models2.c); linear log_sigma ~ N(0, 2^2).
# negbin/robust_t/hier_logistic dispatch to the existing C logposts and
# keep their priors (negbin beta sd 2.5, robust_t beta sd 5, hier beta
# sd 1); negbin/robust_t gradients are finite-difference. Passing a
# non-default prior_sd for those families raises instead of being
# silently ignored.
_BATCH_FAMILIES = {"logistic": 0, "poisson": 1, "linear": 2,
                   "negbin": 3, "robust_t": 4, "hier_logistic": 5}
_BATCH_DISPATCH = {"negbin", "robust_t", "hier_logistic"}

_lib.bayes_batch_model_new.restype = ctypes.c_void_p
_lib.bayes_batch_model_new.argtypes = [ctypes.c_int,
                                       ctypes.POINTER(ctypes.c_double),
                                       ctypes.POINTER(ctypes.c_double),
                                       ctypes.POINTER(ctypes.c_int),
                                       ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_double]
_lib.bayes_batch_model_dim.restype = ctypes.c_int
_lib.bayes_batch_model_dim.argtypes = [ctypes.c_void_p]
_lib.bayes_batch_model_free.argtypes = [ctypes.c_void_p]
_lib.bayes_nuts_sample_batch.restype = ctypes.c_int
_lib.bayes_nuts_sample_batch.argtypes = [ctypes.c_void_p,
                                         ctypes.POINTER(_NutsConfig),
                                         ctypes.POINTER(ctypes.c_double),
                                         ctypes.POINTER(_NutsResult)]

def _collect_nuts(res, chains, draws, dim):
    """Copy a _NutsResult into the standard dict and free it."""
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

def nuts_sample_model(family, y, X, groups=None, prior_sd=2.5, chains=4,
                      warmup=1000, draws=1000, target_accept=0.8, seed=2027,
                      dense_mass=False, init=None, n_threads=0):
    """NUTS with the logpost entirely in C (no per-step Python callback).

    family: 'logistic' | 'poisson' | 'linear' | 'negbin' | 'robust_t' |
            'hier_logistic'. y: (n,), X: (n,P) (include intercept column).
    groups: (n,) int group index, hier_logistic only (required there).
    n_threads: 0 (default) = all cores, 1 = sequential, >1 = that many
    chains in parallel (each chain gets its own model clone in C;
    draws are identical for any thread count). Ignored in OPENMP=0
    builds. Returns the same dict as nuts_sample: draws (chains,draws,dim),
    accept_rate, step_size, divergences, treedepth_hits, rhat, ess.
    """
    if family not in _BATCH_FAMILIES:
        raise ValueError(f"unknown family {family!r}; "
                         f"expected one of {sorted(_BATCH_FAMILIES)}")
    if family in _BATCH_DISPATCH and prior_sd != 2.5:
        raise ValueError(f"prior_sd is not supported for {family!r} "
                         "(dispatches to the existing logpost with its "
                         "built-in prior); leave it at 2.5")
    y = np.ascontiguousarray(y, dtype=np.float64).ravel()
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"X shape {X.shape} incompatible with y shape {y.shape}")
    n, P = X.shape
    groups_p, G = None, 0
    if family == "hier_logistic":
        if groups is None:
            raise ValueError("hier_logistic requires groups=(n,) group indices")
        groups = np.ascontiguousarray(groups, dtype=np.int32).ravel()
        if groups.shape[0] != n or groups.min() < 0:
            raise ValueError("groups must be (n,) with values >= 0")
        G = int(groups.max()) + 1
        groups_p = groups.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    elif groups is not None:
        raise ValueError("groups is only used by hier_logistic")
    model = _lib.bayes_batch_model_new(
        _BATCH_FAMILIES[family],
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        groups_p, n, P, G, ctypes.c_double(prior_sd))
    if not model:
        raise RuntimeError("bayes_batch_model_new failed (bad input?)")
    try:
        dim = _lib.bayes_batch_model_dim(model)
        init_p = None
        if init is not None:
            init_arr = np.ascontiguousarray(init, dtype=np.float64)
            if init_arr.shape != (chains, dim):
                raise ValueError(f"init shape {init_arr.shape} != {(chains, dim)}")
            init_p = init_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        # dim field is ignored/overwritten by bayes_nuts_sample_batch.
        cfg = _NutsConfig(0, chains, warmup, draws, 10, target_accept,
                          seed, 1 if dense_mass else 0, n_threads)
        res = _NutsResult()
        rc = _lib.bayes_nuts_sample_batch(model, ctypes.byref(cfg), init_p,
                                          ctypes.byref(res))
        if rc != 0:
            raise RuntimeError(f"bayes_nuts_sample_batch failed rc={rc}")
        return _collect_nuts(res, chains, draws, dim)
    finally:
        _lib.bayes_batch_model_free(model)

# ---- Workflow: diagnostics + autotuning + templates ----
class _Diagnostics(ctypes.Structure):
    _fields_ = [("mean", ctypes.POINTER(ctypes.c_double)),
                ("sd", ctypes.POINTER(ctypes.c_double)),
                ("mcse_mean", ctypes.POINTER(ctypes.c_double)),
                ("rhat", ctypes.POINTER(ctypes.c_double)),
                ("ess_bulk", ctypes.POINTER(ctypes.c_double)),
                ("ess_tail", ctypes.POINTER(ctypes.c_double)),
                ("max_rhat", ctypes.c_double),
                ("min_ess_bulk", ctypes.c_double),
                ("min_ess_tail", ctypes.c_double),
                ("treedepth_frac", ctypes.c_double),
                ("min_ebfmi", ctypes.c_double),
                ("min_accept", ctypes.c_double),
                ("total_divergences", ctypes.c_int),
                ("total_treedepth_hits", ctypes.c_int),
                ("n_bad_rhat", ctypes.c_int),
                ("warnings", ctypes.c_int),
                ("chains", ctypes.c_int), ("n_draws", ctypes.c_int),
                ("dim", ctypes.c_int)]

_lib.bayes_diagnostics.restype = ctypes.c_int
_lib.bayes_diagnostics.argtypes = [ctypes.POINTER(ctypes.c_double),
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(_NutsResult), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(_Diagnostics)]
_lib.bayes_diagnostics_free.argtypes = [ctypes.POINTER(_Diagnostics)]

_WARN_NAMES = {1: "rhat>1.01", 2: "ess_bulk<400", 4: "ess_tail<400",
               8: "divergences", 16: "treedepth>1%", 32: "e-bfmi<0.3"}

def diagnostics(draws, divergences=None, treedepth_hits=None,
                accept_rate=None, energy=None):
    """One-call Vehtari-style diagnostics for draws (chains,n,dim).

    Returns dict with per-parameter arrays (mean, sd, mcse_mean, rhat
    [rank-normalized split], ess_bulk, ess_tail) and summaries
    (max_rhat, min_ess_bulk/tail, total_divergences,
    treedepth_frac, min_ebfmi, warnings list). Pass the divergences /
    treedepth_hits / accept_rate arrays from a nuts_sample* result to
    include sampler health; energy (chains,n) enables E-BFMI (the C
    NUTS result does not retain per-draw energy, so this is normally
    unavailable -> min_ebfmi is nan)."""
    d = np.ascontiguousarray(draws, dtype=np.float64)
    if d.ndim != 3:
        raise ValueError("draws must be (chains, n, dim)")
    chains, n, dim = d.shape
    nuts = None
    if divergences is not None or treedepth_hits is not None:
        div = np.ascontiguousarray(
            divergences if divergences is not None
            else np.zeros(chains, dtype=np.int32), dtype=np.int32)
        td = np.ascontiguousarray(
            treedepth_hits if treedepth_hits is not None
            else np.zeros(chains, dtype=np.int32), dtype=np.int32)
        acc = np.ascontiguousarray(
            accept_rate if accept_rate is not None
            else np.ones(chains), dtype=np.float64)
        nuts = _NutsResult(None, acc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                           None,
                           div.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                           td.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                           chains, n, dim)
    energy_p = None
    if energy is not None:
        e = np.ascontiguousarray(energy, dtype=np.float64)
        if e.shape != (chains, n):
            raise ValueError(f"energy shape {e.shape} != {(chains, n)}")
        energy_p = e.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    res = _Diagnostics()
    rc = _lib.bayes_diagnostics(
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), chains, n, dim,
        ctypes.byref(nuts) if nuts is not None else None, energy_p,
        ctypes.byref(res))
    if rc != 0:
        raise RuntimeError(f"bayes_diagnostics rc={rc}")
    out = {k: np.ctypeslib.as_array(getattr(res, k), shape=(dim,)).copy()
           for k in ("mean", "sd", "mcse_mean", "rhat", "ess_bulk", "ess_tail")}
    out.update({
        "max_rhat": res.max_rhat, "min_ess_bulk": res.min_ess_bulk,
        "min_ess_tail": res.min_ess_tail,
        "total_divergences": res.total_divergences,
        "total_treedepth_hits": res.total_treedepth_hits,
        "treedepth_frac": res.treedepth_frac,
        "min_ebfmi": res.min_ebfmi, "min_accept": res.min_accept,
        "n_bad_rhat": res.n_bad_rhat,
        "warnings": [v for k, v in _WARN_NAMES.items() if res.warnings & k],
    })
    _lib.bayes_diagnostics_free(ctypes.byref(res))
    return out

class _TuneAdvice(ctypes.Structure):
    _fields_ = [("cfg", _NutsConfig), ("max_abs_corr", ctypes.c_double),
                ("reasons", ctypes.c_int)]

_lib.bayes_autotune.restype = ctypes.c_int
_lib.bayes_autotune.argtypes = [ctypes.POINTER(_Diagnostics),
    ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.POINTER(_NutsConfig), ctypes.POINTER(_TuneAdvice)]
_lib.bayes_default_nuts_config.restype = _NutsConfig
_lib.bayes_default_nuts_config.argtypes = [ctypes.c_int, ctypes.c_int,
                                           ctypes.c_ulonglong]

_REASON_NAMES = {1: "raise target_accept (divergences)",
                 2: "raise max_treedepth (saturation)",
                 4: "dense mass (correlated pilot)",
                 8: "diagonal mass (dim too large for dense)",
                 16: "longer warmup (pilot not converged)",
                 32: "shorter warmup (clean pilot; rerun only)",
                 64: "more draws (converged but ESS low)"}

def default_config(dim, hierarchical=False, seed=2027):
    """Recommended starting NUTS config as a dict (see C header)."""
    c = _lib.bayes_default_nuts_config(dim, 1 if hierarchical else 0, seed)
    return {"chains": c.chains, "warmup": c.warmup, "draws": c.draws,
            "max_treedepth": c.max_treedepth,
            "target_accept": c.target_accept, "seed": c.seed,
            "dense_mass": bool(c.dense_mass), "n_threads": c.n_threads}

def autotune(draws, divergences=None, treedepth_hits=None, accept_rate=None,
             current=None):
    """Recommend the next config from a pilot run. Returns
    (config_dict, reasons_list, max_abs_corr). Heuristics, not
    guarantees; shorter warmup is only for rerunning the same
    model+data after a clean pilot."""
    d = np.ascontiguousarray(draws, dtype=np.float64)
    chains, n, dim = d.shape
    diag = diagnostics(d, divergences, treedepth_hits, accept_rate)
    # Rebuild the C diagnostics struct for the autotune call.
    res = _Diagnostics()
    div = np.ascontiguousarray(divergences if divergences is not None
                               else np.zeros(chains, dtype=np.int32),
                               dtype=np.int32)
    td = np.ascontiguousarray(treedepth_hits if treedepth_hits is not None
                              else np.zeros(chains, dtype=np.int32),
                              dtype=np.int32)
    acc = np.ascontiguousarray(accept_rate if accept_rate is not None
                               else np.ones(chains), dtype=np.float64)
    nuts = _NutsResult(None, acc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                       None, div.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                       td.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                       chains, n, dim)
    rc = _lib.bayes_diagnostics(
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), chains, n, dim,
        ctypes.byref(nuts), None, ctypes.byref(res))
    if rc != 0:
        raise RuntimeError(f"bayes_diagnostics rc={rc}")
    cur = current or default_config(dim)
    cfg = _NutsConfig(dim, cur["chains"], cur["warmup"], cur["draws"],
                      cur["max_treedepth"], cur["target_accept"],
                      cur["seed"], 1 if cur["dense_mass"] else 0,
                      cur.get("n_threads", 0))
    adv = _TuneAdvice()
    rc = _lib.bayes_autotune(ctypes.byref(res),
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), chains, n, dim,
        ctypes.byref(cfg), ctypes.byref(adv))
    _lib.bayes_diagnostics_free(ctypes.byref(res))
    if rc != 0:
        raise RuntimeError(f"bayes_autotune rc={rc}")
    c = adv.cfg
    out = {"chains": c.chains, "warmup": c.warmup, "draws": c.draws,
           "max_treedepth": c.max_treedepth,
           "target_accept": c.target_accept, "seed": c.seed,
           "dense_mass": bool(c.dense_mass), "n_threads": c.n_threads}
    reasons = [v for k, v in _REASON_NAMES.items() if adv.reasons & k]
    return out, reasons, adv.max_abs_corr

# ---- Model templates: full-C logpost, parallel chains ----
_TEMPLATES = {"hier_normal_centered": 0, "hier_normal_noncentered": 1,
              "hier_logistic_centered": 2, "hier_logistic_noncentered": 3,
              "hier_student_t_centered": 4, "hier_student_t_noncentered": 5,
              "student_t": 6, "robust_alpha": 7}
_lib.bayes_template_dim.restype = ctypes.c_int
_lib.bayes_template_dim.argtypes = [ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_double]
_lib.bayes_nuts_sample_template.restype = ctypes.c_int
_lib.bayes_nuts_sample_template.argtypes = [
    ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.POINTER(_NutsConfig),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(_NutsResult)]

def nuts_sample_template(template, y, X=None, groups=None, nu=0.0,
                         prior_sd=0.0, chains=4, warmup=1000, draws=1000,
                         target_accept=None, seed=2027, dense_mass=None,
                         max_treedepth=10, n_threads=0):
    """NUTS on a built-in template (logpost entirely in C).

    template: hier_normal_centered/noncentered,
    hier_logistic_centered/noncentered, hier_student_t_centered/
    noncentered (nu>0 required), student_t (nu<=0 estimates nu;
    prior_sd = beta prior, default 5), robust_alpha (y = excess
    returns; prior_sd = alpha prior in per-period units, default
    0.02 skeptical). Hierarchical templates default target_accept=0.9
    and dense mass for dim<=64. Non-centered is the right first try
    for weak group data (funnel); centered can win with strong groups.
    Returns the standard dict plus 'diagnostics' (one-call report)."""
    if template not in _TEMPLATES:
        raise ValueError(f"unknown template {template!r}; "
                         f"expected one of {sorted(_TEMPLATES)}")
    y = np.ascontiguousarray(y, dtype=np.float64).ravel()
    n = y.shape[0]
    X_p, P = None, 0
    if X is not None:
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.shape[0] != n:
            raise ValueError(f"X shape {X.shape} incompatible with y ({n},)")
        P = X.shape[1]
        X_p = X.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    groups_p, G = None, 0
    if groups is not None:
        groups = np.ascontiguousarray(groups, dtype=np.int32).ravel()
        if groups.shape[0] != n or groups.min() < 0:
            raise ValueError("groups must be (n,) with values >= 0")
        G = int(groups.max()) + 1
        groups_p = groups.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    dim = _lib.bayes_template_dim(_TEMPLATES[template], P, G,
                                  ctypes.c_double(nu))
    if dim <= 0:
        raise ValueError(f"bad template arguments for {template!r} "
                         f"(P={P}, G={G}, nu={nu})")
    hier = template.startswith("hier_")
    if target_accept is None:
        target_accept = 0.9 if hier else 0.8
    if dense_mass is None:
        dense_mass = dim <= 64
    cfg = _NutsConfig(0, chains, warmup, draws, max_treedepth,
                      target_accept, seed, 1 if dense_mass else 0, n_threads)
    res = _NutsResult()
    rc = _lib.bayes_nuts_sample_template(
        _TEMPLATES[template],
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), X_p, groups_p,
        n, P, G, ctypes.c_double(nu), ctypes.c_double(prior_sd),
        ctypes.byref(cfg), None, ctypes.byref(res))
    if rc != 0:
        raise RuntimeError(f"bayes_nuts_sample_template rc={rc}")
    out = _collect_nuts(res, chains, draws, dim)
    out["diagnostics"] = diagnostics(out["draws"], out["divergences"],
                                     out["treedepth_hits"],
                                     out["accept_rate"])
    return out
