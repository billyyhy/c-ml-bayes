"""Python binding for libstats (ctypes): survival / reliability.

Covers the full public API in include/libstats.h: Kaplan-Meier
(Greenwood variance, log-log CI, median, restricted mean), two-group
log-rank test, Cox proportional hazards (Efron ties, Breslow
baseline, predicted survival), Weibull / lognormal MLE under right
censoring, reliability R(t) / hazard h(t) / mean life, and the
nonparametric bootstrap (KM restricted mean, Cox coefficients).
Requires numpy.  Right censoring only: events[i] = 1 observed,
0 censored.

km_fit / cox_fit return result objects holding the C struct (heap
arrays are copied to numpy attributes); call .close() or use them as
context managers to free the C side deterministically (__del__ is
the backstop).  Other fits return plain dicts.

Library loading: searches the parent directory of this file for
libstats.dll / libstats.so / libstats.dylib (platform-preferred
extension first, then the others); override with the LIBSTATS_SO
environment variable.  On Windows the library's directory is
registered with os.add_dll_directory so dependent DLLs resolve.

Every C function is declared with argtypes/restype below, and heap
pointers inside result structs are c_void_p -- an undeclared ctypes
function defaults to an int return, which truncates 64-bit
pointers/handles and segfaults (the libml lesson; not repeated).

Quick start:
    import libstats
    km = libstats.km_fit(times, events)     # km.survival, km.median()
    cx = libstats.cox_fit(times, events, X) # cx.hazard_ratio, cx.p_value
    w = libstats.weibull_fit(times, events) # dict(shape, scale, ...)
    libstats.weibull_mean(w["shape"], w["scale"])   # MTTF
"""
import ctypes
import os
import sys
from pathlib import Path

import numpy as np


def _load_lib(name, env_var):
    """Load <name>.dll/.so/.dylib from this file's parent directory.

    Platform-preferred extension first, then the remaining two, so a
    library built on another OS in the same tree is still found.
    env_var overrides with an explicit path."""
    override = os.environ.get(env_var)
    here = Path(__file__).resolve().parent.parent
    if override:
        candidates = [Path(override)]
    else:
        if sys.platform == "win32":
            order = [".dll", ".so", ".dylib"]
        elif sys.platform == "darwin":
            order = [".dylib", ".so", ".dll"]
        else:
            order = [".so", ".dylib", ".dll"]
        candidates = [here / (name + ext) for ext in order]
    for path in candidates:
        if path.exists():
            if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                # Keep the handle alive for the process lifetime.
                _load_lib._dll_dir = os.add_dll_directory(str(path.parent))
            return ctypes.CDLL(str(path)), str(path)
    raise OSError(
        f"{name} shared library not found; looked for "
        + ", ".join(str(c) for c in candidates)
        + f" (build it with `make` in {here}, or set {env_var})")


_lib, _lib_path = _load_lib("libstats", "LIBSTATS_SO")

_d = ctypes.c_double
_i = ctypes.c_int
_u64 = ctypes.c_uint64
_dp = ctypes.POINTER(_d)
_ip = ctypes.POINTER(_i)
_vp = ctypes.c_void_p  # heap-array handles inside result structs

# ls_status codes (libstats.h)
LS_OK = 0
LS_ERR_INVALID = 1
LS_ERR_NOMEM = 2
LS_ERR_SINGULAR = 3
LS_ERR_NO_CONVERGE = 4
LS_ERR_NO_EVENTS = 5


class _KmResult(ctypes.Structure):
    _fields_ = [("n", _i), ("n_events", _i), ("n_times", _i),
                ("conf_level", _d),
                ("time", _vp), ("survival", _vp), ("variance", _vp),
                ("std_err", _vp), ("ci_lower", _vp), ("ci_upper", _vp),
                ("n_risk", _vp), ("n_event", _vp), ("n_censored", _vp)]


class _LogrankResult(ctypes.Structure):
    _fields_ = [(n, _d) for n in ("observed1", "expected1", "variance",
                                  "chi2", "p_value")]


class _CoxResult(ctypes.Structure):
    _fields_ = [("n", _i), ("p", _i), ("n_events", _i),
                ("iterations", _i), ("converged", _i), ("loglik", _d),
                ("beta", _vp), ("std_err", _vp), ("hazard_ratio", _vp),
                ("z", _vp), ("p_value", _vp), ("n_baseline", _i),
                ("baseline_time", _vp), ("baseline_cum_hazard", _vp),
                ("baseline_survival", _vp)]


class _WeibullResult(ctypes.Structure):
    _fields_ = [("shape", _d), ("scale", _d), ("se_shape", _d),
                ("se_scale", _d), ("loglik", _d), ("aic", _d),
                ("n", _i), ("n_events", _i), ("iterations", _i),
                ("converged", _i)]


class _LognormalResult(ctypes.Structure):
    _fields_ = [("mu", _d), ("sigma", _d), ("se_mu", _d),
                ("se_sigma", _d), ("loglik", _d), ("aic", _d),
                ("n", _i), ("n_events", _i), ("iterations", _i),
                ("converged", _i)]


# Every public function in libstats.h, declared.  Do not call any
# _lib function that is not in this table.
_SIGNATURES = {
    "ls_strerror": ([_i], ctypes.c_char_p),
    "ls_gammainc_p": ([_d, _d], _d),
    "ls_gammainc_q": ([_d, _d], _d),
    "ls_chi2_sf": ([_d, _d], _d),
    "ls_norm_cdf": ([_d], _d),
    "ls_norm_quantile": ([_d], _d),
    "km_fit": ([_dp, _ip, _i, _d, ctypes.POINTER(_KmResult)], _i),
    "km_free": ([ctypes.POINTER(_KmResult)], None),
    "km_survival_at": ([ctypes.POINTER(_KmResult), _d], _d),
    "km_restricted_mean": ([ctypes.POINTER(_KmResult), _d], _d),
    "km_median": ([ctypes.POINTER(_KmResult)], _d),
    "logrank_test": ([_dp, _ip, _ip, _i,
                      ctypes.POINTER(_LogrankResult)], _i),
    "cox_fit": ([_dp, _ip, _dp, _i, _i,
                 ctypes.POINTER(_CoxResult)], _i),
    "cox_free": ([ctypes.POINTER(_CoxResult)], None),
    "cox_predict_survival": ([ctypes.POINTER(_CoxResult), _dp, _d], _d),
    "weibull_fit": ([_dp, _ip, _i, ctypes.POINTER(_WeibullResult)], _i),
    "lognormal_fit": ([_dp, _ip, _i,
                       ctypes.POINTER(_LognormalResult)], _i),
    "weibull_reliability": ([_d, _d, _d], _d),
    "weibull_hazard": ([_d, _d, _d], _d),
    "weibull_mean": ([_d, _d], _d),
    "weibull_median": ([_d, _d], _d),
    "lognormal_reliability": ([_d, _d, _d], _d),
    "lognormal_hazard": ([_d, _d, _d], _d),
    "lognormal_mean": ([_d, _d], _d),
    "lognormal_median": ([_d, _d], _d),
    "ls_bootstrap_km_rmst": ([_dp, _ip, _i, _d, _i, _u64, _i,
                              _dp, _dp, _dp, _dp, _d, _ip], _i),
    "ls_bootstrap_cox_coef": ([_dp, _ip, _dp, _i, _i, _i, _u64, _i,
                               _dp, _dp, _dp, _dp, _d, _ip], _i),
}
for _name, (_argtypes, _restype) in _SIGNATURES.items():
    _fn = getattr(_lib, _name)  # AttributeError here = stale library
    _fn.argtypes = _argtypes
    _fn.restype = _restype


def _times_events(times, events):
    t = np.ascontiguousarray(np.asarray(times, dtype=np.float64).ravel())
    e = np.ascontiguousarray(np.asarray(events, dtype=np.int32).ravel())
    if t.size == 0:
        raise ValueError("times is empty")
    if e.size != t.size:
        raise ValueError(f"len(events)={e.size} != len(times)={t.size}")
    return t, e


def _dp_of(a):
    return a.ctypes.data_as(_dp)


def _ip_of(a):
    return a.ctypes.data_as(_ip)


def _copy(ptr, ctype, n):
    """Copy a C heap array (c_void_p handle) into a numpy array."""
    if not ptr or n <= 0:
        dtype = np.float64 if ctype is _d else np.int32
        return np.empty(0, dtype=dtype)
    return np.ctypeslib.as_array((ctype * n).from_address(ptr)).copy()


def _check(status, what):
    if status != LS_OK:
        msg = _lib.ls_strerror(status)
        msg = msg.decode() if msg else f"status {status}"
        raise ValueError(f"{what} failed: {msg} (ls_status={status})")


def strerror(status):
    """Human-readable ls_status message."""
    msg = _lib.ls_strerror(int(status))
    return msg.decode() if msg else ""


# ---------------- special functions ----------------
def gammainc_p(a, x):
    """Regularised lower incomplete gamma P(a,x)."""
    return _lib.ls_gammainc_p(float(a), float(x))


def gammainc_q(a, x):
    """Regularised upper incomplete gamma Q(a,x) = 1 - P(a,x)."""
    return _lib.ls_gammainc_q(float(a), float(x))


def chi2_sf(x, df):
    """Chi-square survival function P(X > x)."""
    return _lib.ls_chi2_sf(float(x), float(df))


def norm_cdf(z):
    return _lib.ls_norm_cdf(float(z))


def norm_quantile(p):
    return _lib.ls_norm_quantile(float(p))


# ---------------- Kaplan-Meier ----------------
class KmResult:
    """Kaplan-Meier fit.  Arrays (length n_times, distinct event
    times ascending): time, survival, variance (Greenwood), std_err,
    ci_lower/ci_upper (log-log), n_risk, n_event, n_censored.
    Holds the C struct for survival_at / restricted_mean / median;
    close() frees it (attributes stay valid -- they are copies)."""

    def __init__(self, struct):
        self._s = struct
        self.n = struct.n
        self.n_events = struct.n_events
        self.n_times = struct.n_times
        self.conf_level = struct.conf_level
        for name in ("time", "survival", "variance", "std_err",
                     "ci_lower", "ci_upper"):
            setattr(self, name, _copy(getattr(struct, name), _d,
                                      struct.n_times))
        for name in ("n_risk", "n_event", "n_censored"):
            setattr(self, name, _copy(getattr(struct, name), _i,
                                      struct.n_times))

    def _live(self):
        if self._s is None:
            raise ValueError("KmResult is closed")
        return self._s

    def survival_at(self, t):
        """S(t), right-continuous step (after events at t); 1 before
        the first event time.  Scalar or array t."""
        s = self._live()
        if np.ndim(t) == 0:
            return _lib.km_survival_at(ctypes.byref(s), float(t))
        return np.array([_lib.km_survival_at(ctypes.byref(s), float(v))
                         for v in np.asarray(t, dtype=np.float64).ravel()])

    def restricted_mean(self, tau):
        """Integral of S from 0 to tau (S held flat past the last
        event time -- prefer tau within the observed range)."""
        return _lib.km_restricted_mean(ctypes.byref(self._live()),
                                       float(tau))

    def median(self):
        """Smallest event time with S(t) <= 0.5 (NaN if never)."""
        return _lib.km_median(ctypes.byref(self._live()))

    def close(self):
        if getattr(self, "_s", None) is not None:
            _lib.km_free(ctypes.byref(self._s))
            self._s = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def km_fit(times, events, conf_level=0.95):
    """Kaplan-Meier estimator.  Returns KmResult."""
    t, e = _times_events(times, events)
    s = _KmResult()
    _check(_lib.km_fit(_dp_of(t), _ip_of(e), t.size, float(conf_level),
                       ctypes.byref(s)), "km_fit")
    return KmResult(s)


# ---------------- log-rank ----------------
def logrank_test(times, events, groups):
    """Two-group log-rank test (groups 0/1).  Returns dict(observed1,
    expected1, variance, chi2, p_value)."""
    t, e = _times_events(times, events)
    g = np.ascontiguousarray(np.asarray(groups, dtype=np.int32).ravel())
    if g.size != t.size:
        raise ValueError(f"len(groups)={g.size} != len(times)={t.size}")
    r = _LogrankResult()
    _check(_lib.logrank_test(_dp_of(t), _ip_of(e), _ip_of(g), t.size,
                             ctypes.byref(r)), "logrank_test")
    return {n: getattr(r, n) for n in
            ("observed1", "expected1", "variance", "chi2", "p_value")}


# ---------------- Cox PH ----------------
class CoxResult:
    """Cox PH fit.  Arrays (length p): beta, std_err, hazard_ratio,
    z, p_value.  Baseline (length n_baseline): baseline_time,
    baseline_cum_hazard (Breslow H0), baseline_survival.
    Holds the C struct for predict_survival; close() frees it."""

    def __init__(self, struct):
        self._s = struct
        self.n = struct.n
        self.p = struct.p
        self.n_events = struct.n_events
        self.iterations = struct.iterations
        self.converged = bool(struct.converged)
        self.loglik = struct.loglik
        self.n_baseline = struct.n_baseline
        for name in ("beta", "std_err", "hazard_ratio", "z", "p_value"):
            setattr(self, name, _copy(getattr(struct, name), _d,
                                      struct.p))
        for name in ("baseline_time", "baseline_cum_hazard",
                     "baseline_survival"):
            setattr(self, name, _copy(getattr(struct, name), _d,
                                      struct.n_baseline))

    def predict_survival(self, x, t):
        """S(t | x) = exp(-H0(t) * exp(x'beta)); x length p.
        Scalar t, or array t -> ndarray."""
        if self._s is None:
            raise ValueError("CoxResult is closed")
        xv = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
        if xv.size != self.p:
            raise ValueError(f"x has length {xv.size}, expected {self.p}")
        if np.ndim(t) == 0:
            return _lib.cox_predict_survival(ctypes.byref(self._s),
                                             _dp_of(xv), float(t))
        return np.array([
            _lib.cox_predict_survival(ctypes.byref(self._s), _dp_of(xv),
                                      float(v))
            for v in np.asarray(t, dtype=np.float64).ravel()])

    def close(self):
        if getattr(self, "_s", None) is not None:
            _lib.cox_free(ctypes.byref(self._s))
            self._s = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _design(X, n):
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2 or X.shape[0] != n:
        raise ValueError(f"X must be (n, p) with n={n}, got {X.shape}")
    return np.ascontiguousarray(X)


def cox_fit(times, events, X):
    """Cox proportional hazards (Efron ties, Newton-Raphson; no
    intercept -- absorbed into the baseline).  X is (n, p) or (n,).
    Returns CoxResult.  Separated data raises (LS_ERR_NO_CONVERGE)
    rather than returning a diverging beta."""
    t, e = _times_events(times, events)
    X = _design(X, t.size)
    s = _CoxResult()
    _check(_lib.cox_fit(_dp_of(t), _ip_of(e), _dp_of(X), t.size,
                        X.shape[1], ctypes.byref(s)), "cox_fit")
    return CoxResult(s)


# ---------------- parametric MLE ----------------
def weibull_fit(times, events):
    """Weibull MLE under right censoring (times > 0).  k<1 infant
    mortality, k=1 exponential, k>1 wear-out.  Returns dict(shape,
    scale, se_shape, se_scale, loglik, aic, n, n_events, iterations,
    converged)."""
    t, e = _times_events(times, events)
    r = _WeibullResult()
    _check(_lib.weibull_fit(_dp_of(t), _ip_of(e), t.size,
                            ctypes.byref(r)), "weibull_fit")
    return {"shape": r.shape, "scale": r.scale, "se_shape": r.se_shape,
            "se_scale": r.se_scale, "loglik": r.loglik, "aic": r.aic,
            "n": r.n, "n_events": r.n_events,
            "iterations": r.iterations,
            "converged": bool(r.converged)}


def lognormal_fit(times, events):
    """Lognormal MLE under right censoring (times > 0; log T ~
    N(mu, sigma^2)).  Returns dict(mu, sigma, se_mu, se_sigma,
    loglik, aic, n, n_events, iterations, converged)."""
    t, e = _times_events(times, events)
    r = _LognormalResult()
    _check(_lib.lognormal_fit(_dp_of(t), _ip_of(e), t.size,
                              ctypes.byref(r)), "lognormal_fit")
    return {"mu": r.mu, "sigma": r.sigma, "se_mu": r.se_mu,
            "se_sigma": r.se_sigma, "loglik": r.loglik, "aic": r.aic,
            "n": r.n, "n_events": r.n_events,
            "iterations": r.iterations,
            "converged": bool(r.converged)}


def _maybe_array(fn, t, a, b):
    if np.ndim(t) == 0:
        return fn(float(t), float(a), float(b))
    return np.array([fn(float(v), float(a), float(b))
                     for v in np.asarray(t, dtype=np.float64).ravel()])


def weibull_reliability(t, shape, scale):
    """R(t) = exp(-(t/scale)^shape); scalar or array t."""
    return _maybe_array(_lib.weibull_reliability, t, shape, scale)


def weibull_hazard(t, shape, scale):
    """h(t) = (k/lambda)(t/lambda)^(k-1); scalar or array t."""
    return _maybe_array(_lib.weibull_hazard, t, shape, scale)


def weibull_mean(shape, scale):
    """Mean life scale * Gamma(1 + 1/shape) (MTTF; MTBF only under a
    renewal / as-good-as-new repair assumption)."""
    return _lib.weibull_mean(float(shape), float(scale))


def weibull_median(shape, scale):
    return _lib.weibull_median(float(shape), float(scale))


def lognormal_reliability(t, mu, sigma):
    """R(t) for log T ~ N(mu, sigma^2); scalar or array t."""
    return _maybe_array(_lib.lognormal_reliability, t, mu, sigma)


def lognormal_hazard(t, mu, sigma):
    return _maybe_array(_lib.lognormal_hazard, t, mu, sigma)


def lognormal_mean(mu, sigma):
    """exp(mu + sigma^2/2)."""
    return _lib.lognormal_mean(float(mu), float(sigma))


def lognormal_median(mu, sigma):
    """exp(mu)."""
    return _lib.lognormal_median(float(mu), float(sigma))


# ---------------- bootstrap ----------------
def bootstrap_km_rmst(times, events, tau, reps=2000, seed=1,
                      n_threads=0, level=0.95):
    """Nonparametric bootstrap of the KM restricted mean to tau:
    dict(reps, se, ci_lo, ci_hi, n_failed, status).  Percentile CI
    (not BCa).  Failed replications (e.g. resample with no events)
    are NaN in reps, counted in n_failed, excluded from se/CI --
    report n_failed alongside the SE.  If fewer than 2 replications
    succeed, se/CI are NaN and status is LS_ERR_NO_CONVERGE (the
    dict is still returned); other errors raise.  Results are
    bitwise identical for any n_threads."""
    t, e = _times_events(times, events)
    reps = int(reps)
    reps_out = np.empty(reps)
    se, lo, hi = _d(), _d(), _d()
    n_failed = _i()
    status = _lib.ls_bootstrap_km_rmst(
        _dp_of(t), _ip_of(e), t.size, float(tau), reps,
        int(seed) & (2**64 - 1), int(n_threads), _dp_of(reps_out),
        ctypes.byref(se), ctypes.byref(lo), ctypes.byref(hi),
        float(level), ctypes.byref(n_failed))
    if status not in (LS_OK, LS_ERR_NO_CONVERGE):
        _check(status, "ls_bootstrap_km_rmst")
    return {"reps": reps_out, "se": se.value, "ci_lo": lo.value,
            "ci_hi": hi.value, "n_failed": n_failed.value,
            "status": status}


def bootstrap_cox_coef(times, events, X, reps=400, seed=1,
                       n_threads=0, level=0.95):
    """Nonparametric bootstrap of Cox coefficients: dict(reps
    (reps, p), se (p,), ci_lo, ci_hi, n_failed, status).  Failed
    replications are NaN rows, counted and excluded (see
    bootstrap_km_rmst).  Bitwise identical for any n_threads."""
    t, e = _times_events(times, events)
    X = _design(X, t.size)
    reps, p = int(reps), X.shape[1]
    reps_out = np.empty((reps, p))
    se, lo, hi = np.empty(p), np.empty(p), np.empty(p)
    n_failed = _i()
    status = _lib.ls_bootstrap_cox_coef(
        _dp_of(t), _ip_of(e), _dp_of(X), t.size, p, reps,
        int(seed) & (2**64 - 1), int(n_threads), _dp_of(reps_out),
        _dp_of(se), _dp_of(lo), _dp_of(hi), float(level),
        ctypes.byref(n_failed))
    if status not in (LS_OK, LS_ERR_NO_CONVERGE):
        _check(status, "ls_bootstrap_cox_coef")
    return {"reps": reps_out, "se": se, "ci_lo": lo, "ci_hi": hi,
            "n_failed": n_failed.value, "status": status}
