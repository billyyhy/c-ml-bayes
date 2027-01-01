"""Python binding for libts (ctypes): univariate time series.

Covers the full public API in include/ts.h: ACF/PACF, AR(p)
(Yule-Walker / OLS), ARMA(p,q) by conditional least squares,
GARCH(1,1) Gaussian MLE, Kalman local-level / local-linear-trend
(filter, RTS smoother, variance MLE, forecast), ADF unit-root test,
forecast intervals, the circular moving block bootstrap, and
Gaussian / Student-t hidden Markov models (forward-backward,
Viterbi, Baum-Welch EM), and the robust (Student-t observation)
Kalman filter/smoother/ECM fit with per-observation outlier weights,
and a differentiable Kalman (exact gradient, seasonal, robust t)
fit by Adam.
Requires numpy.  Models are plain dicts (the C structs are fixed-size,
nothing to free); a fitted dict can be passed back to the forecast
functions, and a hand-built dict works too, e.g.
    libts.arma_forecast(y, {"p": 1, "q": 0, "mean": 0.0,
                            "phi": [0.7], "theta": [], "sigma2": 1.0}, 20)

Library loading: searches the parent directory of this file for
libts.dll / libts.so / libts.dylib (platform-preferred extension
first, then the others); override with the LIBTS_SO environment
variable (full path, any extension).  On Windows the library's
directory is registered with os.add_dll_directory so dependent DLLs
(e.g. libgomp) resolve.

Every C function is declared with argtypes/restype below -- no
exceptions.  (An undeclared ctypes function defaults to an int
return, which truncates 64-bit pointers/handles and segfaults;
that bug bit libml once and is not repeated here.)

Quick start:
    import libts
    m = libts.arma_css(y, 1, 1)          # dict(phi, theta, mean, ...)
    mean, var = libts.arma_forecast(y, m, 5)
    lo, hi = libts.forecast_interval(mean, var, 0.95)
    g = libts.garch_fit(returns)         # dict(omega, alpha, beta, ...)
    a = libts.adf(y)                     # dict(stat, crit, ...)
    rk = libts.kalman_robust_fit(y, nu=5.0)  # dict + outlier weights
    h = libts.hmm_fit(returns, 2)        # states sorted by variance
    ll, filt, smooth = libts.hmm_loglik(returns, h, filtered=True,
                                        smoothed=True)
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


_lib, _lib_path = _load_lib("libts", "LIBTS_SO")

_d = ctypes.c_double
_i = ctypes.c_int
_u64 = ctypes.c_uint64
_dp = ctypes.POINTER(_d)
_vp = ctypes.c_void_p

MAX_ORDER = 32  # TS_MAX_ORDER


class _Rng(ctypes.Structure):
    _fields_ = [("state", _u64), ("spare", _d), ("has_spare", _i)]


class _ArModel(ctypes.Structure):
    _fields_ = [("p", _i), ("mean", _d), ("intercept", _d),
                ("phi", _d * MAX_ORDER), ("sigma2", _d),
                ("aic", _d), ("bic", _d), ("nobs", _i)]


class _ArmaModel(ctypes.Structure):
    _fields_ = [("p", _i), ("q", _i), ("mean", _d),
                ("phi", _d * MAX_ORDER), ("theta", _d * MAX_ORDER),
                ("sigma2", _d), ("css", _d), ("aic", _d), ("bic", _d),
                ("nobs", _i)]


class _GarchModel(ctypes.Structure):
    _fields_ = [("mean", _d), ("omega", _d), ("alpha", _d),
                ("beta", _d), ("loglik", _d), ("nobs", _i)]


class _KalmanModel(ctypes.Structure):
    _fields_ = [("trend", _i), ("sigma_eps2", _d), ("sigma_eta2", _d),
                ("sigma_zeta2", _d), ("loglik", _d)]


class _KalmanRobustModel(ctypes.Structure):
    _fields_ = [("trend", _i), ("sigma_eps2", _d), ("sigma_eta2", _d),
                ("sigma_zeta2", _d), ("nu", _d), ("loglik", _d),
                ("iterations", _i), ("converged", _i)]


class _KalmanDiffModel(ctypes.Structure):
    _fields_ = [("trend", _i), ("period", _i), ("sigma_eps2", _d),
                ("sigma_eta2", _d), ("sigma_zeta2", _d),
                ("sigma_omega2", _d), ("nu", _d), ("loglik", _d),
                ("iterations", _i), ("converged", _i),
                ("grad_norm", _d)]


class _Adam(ctypes.Structure):
    _fields_ = [("dim", _i), ("t", _i), ("horizon", _i),
                ("lr", _d), ("beta1", _d), ("beta2", _d), ("eps", _d),
                ("m", _d * 16), ("v", _d * 16)]


class _AdfResult(ctypes.Structure):
    _fields_ = [("stat", _d), ("gamma", _d), ("crit", _d * 3),
                ("pvalue_approx", _d), ("lags", _i), ("nobs", _i),
                ("trend_type", _i)]


HMM_MAX_STATES = 8  # TS_HMM_MAX_STATES
HMM_GAUSSIAN = 0
HMM_STUDENT_T = 1


class _HmmModel(ctypes.Structure):
    _fields_ = [("k", _i), ("emission", _i), ("nu", _d),
                ("pi", _d * HMM_MAX_STATES),
                ("trans", _d * (HMM_MAX_STATES * HMM_MAX_STATES)),
                ("mean", _d * HMM_MAX_STATES),
                ("var", _d * HMM_MAX_STATES),
                ("loglik", _d), ("nobs", _i), ("iterations", _i),
                ("converged", _i)]


# Every public function in ts.h, declared.  Do not call any _lib
# function that is not in this table.
_SIGNATURES = {
    "ts_rng_seed": ([ctypes.POINTER(_Rng), _u64], None),
    "ts_rng_uniform": ([ctypes.POINTER(_Rng)], _d),
    "ts_rng_normal": ([ctypes.POINTER(_Rng)], _d),
    "ts_norm_quantile": ([_d], _d),
    "ts_mean": ([_dp, _i], _d),
    "ts_var": ([_dp, _i], _d),
    "ts_acf": ([_dp, _i, _i, _dp, _dp], _i),
    "ts_pacf": ([_dp, _i, _i, _dp], _i),
    "ts_ols": ([_dp, _dp, _i, _i, _dp, _dp, _dp, _dp], _i),
    "ts_ar_yule_walker": ([_dp, _i, _i, ctypes.POINTER(_ArModel)], _i),
    "ts_ar_ols": ([_dp, _i, _i, ctypes.POINTER(_ArModel)], _i),
    "ts_arma_css": ([_dp, _i, _i, _i, ctypes.POINTER(_ArmaModel)], _i),
    "ts_arma_css_value": ([_dp, _i, ctypes.POINTER(_ArmaModel)], _d),
    "ts_arma_forecast": ([_dp, _i, ctypes.POINTER(_ArmaModel), _i,
                          _dp, _dp], _i),
    "ts_ar_forecast": ([_dp, _i, ctypes.POINTER(_ArModel), _i,
                        _dp, _dp], _i),
    "ts_garch_fit": ([_dp, _i, _i, ctypes.POINTER(_GarchModel)], _i),
    "ts_garch_loglik": ([_dp, _i, _d, _d, _d, _d, _dp], _d),
    "ts_garch_forecast_var": ([ctypes.POINTER(_GarchModel), _d, _d, _i,
                               _dp], _i),
    "ts_kalman_filter": ([_dp, _i, ctypes.POINTER(_KalmanModel),
                          _dp, _dp, _dp, _dp, _dp], _i),
    "ts_kalman_smooth": ([_dp, _i, ctypes.POINTER(_KalmanModel),
                          _dp, _dp], _i),
    "ts_kalman_fit": ([_dp, _i, _i, ctypes.POINTER(_KalmanModel)], _i),
    "ts_kalman_forecast": ([_dp, _i, ctypes.POINTER(_KalmanModel), _i,
                            _dp, _dp], _i),
    "ts_kalman_robust_filter": ([_dp, _i,
                                 ctypes.POINTER(_KalmanRobustModel),
                                 _dp, _dp, _dp, _dp], _i),
    "ts_kalman_robust_smooth": ([_dp, _i,
                                 ctypes.POINTER(_KalmanRobustModel),
                                 _i, _d, _dp, _dp, _dp,
                                 ctypes.POINTER(_i),
                                 ctypes.POINTER(_i)], _i),
    "ts_kalman_robust_fit": ([_dp, _i, _i, _d, _i, _i, _d,
                              ctypes.POINTER(_KalmanRobustModel),
                              _dp], _i),
    "ts_kalman_diff_theta_dim": ([_i, _i, _i], _i),
    "ts_kalman_diff_loglik": ([_dp, _i, _i, _i, _d, _i, _dp, _i, _dp], _d),
    "ts_adam_init": ([ctypes.POINTER(_Adam), _i, _d, _i], _i),
    "ts_adam_step": ([ctypes.POINTER(_Adam), _dp, _dp], _i),
    "ts_kalman_adam_fit": ([_dp, _i, _i, _i, _d, _i, _i, _d,
                            ctypes.POINTER(_KalmanDiffModel), _dp], _i),
    "ts_adf": ([_dp, _i, _i, _i, ctypes.POINTER(_AdfResult)], _i),
    "ts_forecast_interval": ([_dp, _dp, _i, _d, _dp, _dp], _i),
    "ts_hmm_loglik": ([_dp, _i, ctypes.POINTER(_HmmModel),
                       _dp, _dp], _d),
    "ts_hmm_viterbi": ([_dp, _i, ctypes.POINTER(_HmmModel),
                        ctypes.POINTER(_i), _dp], _i),
    "ts_hmm_fit": ([_dp, _i, _i, _i, _d, _i, _d, _i, _u64,
                    ctypes.POINTER(_HmmModel), _dp, _i,
                    ctypes.POINTER(_i)], _i),
    "ts_block_bootstrap_mean": ([_dp, _i, _i, _i, _u64, _i,
                                 _dp, _dp, _dp, _dp, _d], _i),
}
for _name, (_argtypes, _restype) in _SIGNATURES.items():
    _fn = getattr(_lib, _name)  # AttributeError here = stale library
    _fn.argtypes = _argtypes
    _fn.restype = _restype


def _arr(x, name="y"):
    """Contiguous float64 1-D numpy array (copy if needed)."""
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    return a


def _ptr(a):
    return a.ctypes.data_as(_dp)


def _check(rc, what):
    if rc != 0:
        raise ValueError(f"{what} failed (rc={rc}: bad input or "
                         "estimation failure; see ts.h)")


# ---------------- RNG / utilities ----------------
class Rng:
    """splitmix64 + Box-Muller simulation RNG (deterministic per seed;
    for simulation/tests, not cryptography or production Monte Carlo)."""

    def __init__(self, seed=1):
        self._r = _Rng()
        _lib.ts_rng_seed(ctypes.byref(self._r), int(seed) & (2**64 - 1))

    def uniform(self, size=None):
        """Uniform [0,1) draw(s): scalar, or ndarray if size given."""
        if size is None:
            return _lib.ts_rng_uniform(ctypes.byref(self._r))
        return np.array([_lib.ts_rng_uniform(ctypes.byref(self._r))
                         for _ in range(int(size))])

    def normal(self, size=None):
        """Standard-normal draw(s): scalar, or ndarray if size given."""
        if size is None:
            return _lib.ts_rng_normal(ctypes.byref(self._r))
        return np.array([_lib.ts_rng_normal(ctypes.byref(self._r))
                         for _ in range(int(size))])


def norm_quantile(p):
    """Inverse standard-normal CDF (Acklam guess + Halley refinement,
    |error| < 1e-11), p in (0,1)."""
    return _lib.ts_norm_quantile(float(p))


def mean(y):
    a = _arr(y)
    return _lib.ts_mean(_ptr(a), a.size)


def var(y):
    """Sample variance (divisor n-1)."""
    a = _arr(y)
    return _lib.ts_var(_ptr(a), a.size)


# ---------------- ACF / PACF / OLS ----------------
def acf(y, max_lag, acvf=False):
    """Sample ACF r_0..r_max_lag (biased divisor n; r_0 = 1).
    With acvf=True returns (acf, acvf) autocovariances too."""
    a = _arr(y)
    max_lag = int(max_lag)
    out = np.empty(max_lag + 1)
    cov = np.empty(max_lag + 1) if acvf else None
    _check(_lib.ts_acf(_ptr(a), a.size, max_lag, _ptr(out),
                       _ptr(cov) if acvf else None), "ts_acf")
    return (out, cov) if acvf else out


def pacf(y, max_lag):
    """Sample PACF via Durbin-Levinson; pacf[0] = 1, pacf[k] = phi_{k,k}."""
    a = _arr(y)
    out = np.empty(int(max_lag) + 1)
    _check(_lib.ts_pacf(_ptr(a), a.size, int(max_lag), _ptr(out)),
           "ts_pacf")
    return out


def ols(X, y):
    """OLS of y on X (n x k, row-major; include your own intercept
    column).  Returns dict(beta, se, resid, sigma2=RSS/(n-k)).
    Normal equations: fine for small well-conditioned designs."""
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if X.ndim != 2:
        raise ValueError("X must be 2-D (n x k)")
    a = _arr(y)
    n, k = X.shape
    if a.size != n:
        raise ValueError(f"len(y)={a.size} != X rows {n}")
    beta, se, resid = np.empty(k), np.empty(k), np.empty(n)
    sigma2 = _d()
    _check(_lib.ts_ols(_ptr(X), _ptr(a), n, k, _ptr(beta), _ptr(se),
                       _ptr(resid), ctypes.byref(sigma2)), "ts_ols")
    return {"beta": beta, "se": se, "resid": resid,
            "sigma2": sigma2.value}


# ---------------- AR / ARMA ----------------
def _ar_dict(m):
    return {"p": m.p, "mean": m.mean, "intercept": m.intercept,
            "phi": np.array(m.phi[:m.p]), "sigma2": m.sigma2,
            "aic": m.aic, "bic": m.bic, "nobs": m.nobs}


def _ar_struct(model):
    m = _ArModel()
    phi = np.asarray(model["phi"], dtype=np.float64).ravel()
    m.p = int(model.get("p", phi.size))
    m.mean = float(model.get("mean", 0.0))
    m.intercept = float(model.get(
        "intercept", m.mean * (1.0 - phi[:m.p].sum())))
    for j in range(m.p):
        m.phi[j] = phi[j]
    m.sigma2 = float(model.get("sigma2", 1.0))
    m.aic = float(model.get("aic", 0.0))
    m.bic = float(model.get("bic", 0.0))
    m.nobs = int(model.get("nobs", 0))
    return m


def ar_yule_walker(y, p):
    """AR(p) by Yule-Walker (stationary by construction).
    Returns dict(p, mean, intercept, phi, sigma2, aic, bic, nobs)."""
    a = _arr(y)
    m = _ArModel()
    _check(_lib.ts_ar_yule_walker(_ptr(a), a.size, int(p),
                                  ctypes.byref(m)), "ts_ar_yule_walker")
    return _ar_dict(m)


def ar_ols(y, p):
    """AR(p) by OLS / conditional LS (approx. Gaussian MLE; does not
    enforce stationarity).  Same dict as ar_yule_walker."""
    a = _arr(y)
    m = _ArModel()
    _check(_lib.ts_ar_ols(_ptr(a), a.size, int(p), ctypes.byref(m)),
           "ts_ar_ols")
    return _ar_dict(m)


def _arma_dict(m):
    return {"p": m.p, "q": m.q, "mean": m.mean,
            "phi": np.array(m.phi[:m.p]),
            "theta": np.array(m.theta[:m.q]),
            "sigma2": m.sigma2, "css": m.css, "aic": m.aic,
            "bic": m.bic, "nobs": m.nobs}


def _arma_struct(model):
    m = _ArmaModel()
    phi = np.asarray(model.get("phi", []), dtype=np.float64).ravel()
    theta = np.asarray(model.get("theta", []), dtype=np.float64).ravel()
    m.p = int(model.get("p", phi.size))
    m.q = int(model.get("q", theta.size))
    m.mean = float(model.get("mean", 0.0))
    for j in range(m.p):
        m.phi[j] = phi[j]
    for j in range(m.q):
        m.theta[j] = theta[j]
    m.sigma2 = float(model.get("sigma2", 1.0))
    m.css = float(model.get("css", 0.0))
    m.aic = float(model.get("aic", 0.0))
    m.bic = float(model.get("bic", 0.0))
    m.nobs = int(model.get("nobs", 0))
    return m


def arma_css(y, p, q):
    """ARMA(p,q) by conditional least squares (Nelder-Mead, multi-start;
    stationarity/invertibility enforced by root-modulus penalty).
    MA sign is "+" as in R.  CSS is not exact MLE; treat p+q > ~6
    with suspicion.  Returns dict(p, q, mean, phi, theta, sigma2,
    css, aic, bic, nobs)."""
    a = _arr(y)
    m = _ArmaModel()
    _check(_lib.ts_arma_css(_ptr(a), a.size, int(p), int(q),
                            ctypes.byref(m)), "ts_arma_css")
    return _arma_dict(m)


def arma_css_value(y, model):
    """CSS of a given parameter set (large penalty if non-stationary /
    non-invertible)."""
    a = _arr(y)
    m = _arma_struct(model)
    return _lib.ts_arma_css_value(_ptr(a), a.size, ctypes.byref(m))


def arma_forecast(y, model, h):
    """h-step ARMA forecast: (mean, var) ndarrays.  Forecast-error
    variance ignores parameter uncertainty (intervals slightly narrow
    in short samples)."""
    a = _arr(y)
    m = _arma_struct(model)
    mean_out, var_out = np.empty(int(h)), np.empty(int(h))
    _check(_lib.ts_arma_forecast(_ptr(a), a.size, ctypes.byref(m),
                                 int(h), _ptr(mean_out), _ptr(var_out)),
           "ts_arma_forecast")
    return mean_out, var_out


def ar_forecast(y, model, h):
    """h-step AR forecast: (mean, var) ndarrays (see arma_forecast)."""
    a = _arr(y)
    m = _ar_struct(model)
    mean_out, var_out = np.empty(int(h)), np.empty(int(h))
    _check(_lib.ts_ar_forecast(_ptr(a), a.size, ctypes.byref(m), int(h),
                               _ptr(mean_out), _ptr(var_out)),
           "ts_ar_forecast")
    return mean_out, var_out


# ---------------- GARCH(1,1) ----------------
def _garch_dict(m):
    return {"mean": m.mean, "omega": m.omega, "alpha": m.alpha,
            "beta": m.beta, "loglik": m.loglik, "nobs": m.nobs}


def _garch_struct(model):
    m = _GarchModel()
    m.mean = float(model.get("mean", 0.0))
    m.omega = float(model["omega"])
    m.alpha = float(model["alpha"])
    m.beta = float(model["beta"])
    m.loglik = float(model.get("loglik", 0.0))
    m.nobs = int(model.get("nobs", 0))
    return m


def garch_fit(y, estimate_mean=True):
    """GARCH(1,1) Gaussian (Q)MLE.  omega>0, alpha,beta>0 and
    alpha+beta<1 by construction (IGARCH / exact zeros are outside
    the parameter space).  estimate_mean=False fixes mu at the sample
    mean.  Returns dict(mean, omega, alpha, beta, loglik, nobs)."""
    a = _arr(y)
    m = _GarchModel()
    _check(_lib.ts_garch_fit(_ptr(a), a.size, int(bool(estimate_mean)),
                             ctypes.byref(m)), "ts_garch_fit")
    return _garch_dict(m)


def garch_loglik(y, mean, omega, alpha, beta, return_sigma2=False):
    """Gaussian log-likelihood at given parameters; with
    return_sigma2=True returns (loglik, filtered sigma_t^2 array)."""
    a = _arr(y)
    s2 = np.empty(a.size) if return_sigma2 else None
    ll = _lib.ts_garch_loglik(_ptr(a), a.size, float(mean),
                              float(omega), float(alpha), float(beta),
                              _ptr(s2) if return_sigma2 else None)
    return (ll, s2) if return_sigma2 else ll


def garch_forecast_var(model, last_sigma2, last_resid, h):
    """h-step conditional-variance forecast (mean-reverts to
    omega/(1-alpha-beta)).  last_resid = y_T - mu."""
    m = _garch_struct(model)
    out = np.empty(int(h))
    _check(_lib.ts_garch_forecast_var(ctypes.byref(m),
                                      float(last_sigma2),
                                      float(last_resid), int(h),
                                      _ptr(out)),
           "ts_garch_forecast_var")
    return out


# ---------------- Kalman ----------------
def _kalman_dict(m):
    return {"trend": m.trend, "sigma_eps2": m.sigma_eps2,
            "sigma_eta2": m.sigma_eta2, "sigma_zeta2": m.sigma_zeta2,
            "loglik": m.loglik}


def _kalman_struct(model=None, trend=False, sigma_eps2=None,
                   sigma_eta2=None, sigma_zeta2=None):
    m = _KalmanModel()
    src = model or {}
    m.trend = int(src.get("trend", 1 if trend else 0))
    m.sigma_eps2 = float(sigma_eps2 if sigma_eps2 is not None
                         else src["sigma_eps2"])
    m.sigma_eta2 = float(sigma_eta2 if sigma_eta2 is not None
                         else src["sigma_eta2"])
    m.sigma_zeta2 = float(sigma_zeta2 if sigma_zeta2 is not None
                          else src.get("sigma_zeta2", 0.0))
    m.loglik = float(src.get("loglik", 0.0))
    return m


def kalman_fit(y, trend=False):
    """MLE of the variance parameters (Nelder-Mead over log-variances).
    trend=False: local level; True: local linear trend.  Weak
    identification: mainly q = sigma_eta2/sigma_eps2 is pinned down;
    sigma_eta2 can pile up near 0 for small true q.
    Returns dict(trend, sigma_eps2, sigma_eta2, sigma_zeta2, loglik)."""
    a = _arr(y)
    m = _KalmanModel()
    _check(_lib.ts_kalman_fit(_ptr(a), a.size, int(bool(trend)),
                              ctypes.byref(m)), "ts_kalman_fit")
    return _kalman_dict(m)


def kalman_filter(y, model=None, trend=False, sigma_eps2=None,
                  sigma_eta2=None, sigma_zeta2=None):
    """Kalman filter at given variances (model dict from kalman_fit,
    or sigma_*2 kwargs).  Diffuse-style init a_0=(y_0,0), P_0=1e7 I.
    Returns dict(a_filt (n,m), p_filt (n,m) diagonal variances,
    innov, innov_var, loglik); m = 1 (level) or 2 (level+slope)."""
    a = _arr(y)
    m = _kalman_struct(model, trend, sigma_eps2, sigma_eta2,
                       sigma_zeta2)
    n, dim = a.size, 2 if m.trend else 1
    a_filt = np.empty((n, dim))
    p_filt = np.empty((n, dim))
    innov, innov_var = np.empty(n), np.empty(n)
    loglik = _d()
    _check(_lib.ts_kalman_filter(
        _ptr(a), n, ctypes.byref(m), _ptr(a_filt), _ptr(p_filt),
        _ptr(innov), _ptr(innov_var), ctypes.byref(loglik)),
        "ts_kalman_filter")
    return {"a_filt": a_filt, "p_filt": p_filt, "innov": innov,
            "innov_var": innov_var, "loglik": loglik.value}


def kalman_smooth(y, model=None, trend=False, sigma_eps2=None,
                  sigma_eta2=None, sigma_zeta2=None):
    """Rauch-Tung-Striebel smoother: dict(a_smooth (n,m),
    p_smooth (n,m) diagonal variances)."""
    a = _arr(y)
    m = _kalman_struct(model, trend, sigma_eps2, sigma_eta2,
                       sigma_zeta2)
    n, dim = a.size, 2 if m.trend else 1
    a_smooth = np.empty((n, dim))
    p_smooth = np.empty((n, dim))
    _check(_lib.ts_kalman_smooth(_ptr(a), n, ctypes.byref(m),
                                 _ptr(a_smooth), _ptr(p_smooth)),
           "ts_kalman_smooth")
    return {"a_smooth": a_smooth, "p_smooth": p_smooth}


def kalman_forecast(y, model=None, h=1, trend=False, sigma_eps2=None,
                    sigma_eta2=None, sigma_zeta2=None):
    """h-step forecast from the end of the sample: (mean, var);
    var includes observation noise, ignores parameter uncertainty."""
    a = _arr(y)
    m = _kalman_struct(model, trend, sigma_eps2, sigma_eta2,
                       sigma_zeta2)
    mean_out, var_out = np.empty(int(h)), np.empty(int(h))
    _check(_lib.ts_kalman_forecast(_ptr(a), a.size, ctypes.byref(m),
                                   int(h), _ptr(mean_out),
                                   _ptr(var_out)),
           "ts_kalman_forecast")
    return mean_out, var_out


# ---------------- robust Kalman (Student-t observation) ----------------
def _kalman_robust_dict(m):
    return {"trend": m.trend, "sigma_eps2": m.sigma_eps2,
            "sigma_eta2": m.sigma_eta2, "sigma_zeta2": m.sigma_zeta2,
            "nu": m.nu, "loglik": m.loglik,
            "iterations": m.iterations, "converged": bool(m.converged)}


def _kalman_robust_struct(model=None, trend=False, sigma_eps2=None,
                          sigma_eta2=None, sigma_zeta2=None, nu=None):
    m = _KalmanRobustModel()
    src = model or {}
    m.trend = int(src.get("trend", 1 if trend else 0))
    m.sigma_eps2 = float(sigma_eps2 if sigma_eps2 is not None
                         else src["sigma_eps2"])
    m.sigma_eta2 = float(sigma_eta2 if sigma_eta2 is not None
                         else src["sigma_eta2"])
    m.sigma_zeta2 = float(sigma_zeta2 if sigma_zeta2 is not None
                          else src.get("sigma_zeta2", 0.0))
    m.nu = float(nu if nu is not None else src.get("nu", 5.0))
    m.loglik = float(src.get("loglik", 0.0))
    m.iterations = int(src.get("iterations", 0))
    m.converged = int(src.get("converged", 0))
    return m


def kalman_robust_fit(y, trend=False, nu=5.0, estimate_nu=False,
                      max_iter=0, tol=0.0):
    """ECM estimation for the Student-t-observation local level /
    local linear trend model (variational scale-mixture
    approximation, not the exact posterior -- see ts.h).
    sigma_eps2 is the t scale^2 (Var = sigma_eps2*nu/(nu-2)).
    nu is caller-fixed unless estimate_nu=True (then nu is the
    start; estimated nu is weakly identified, treat as indicative).
    Returns model dict plus "weights": per-observation outlier
    weights in (0, ~1], small = downweighted."""
    a = _arr(y)
    m = _KalmanRobustModel()
    w = np.empty(a.size)
    _check(_lib.ts_kalman_robust_fit(
        _ptr(a), a.size, int(bool(trend)), float(nu),
        int(bool(estimate_nu)), int(max_iter), float(tol),
        ctypes.byref(m), _ptr(w)), "ts_kalman_robust_fit")
    d = _kalman_robust_dict(m)
    d["weights"] = w
    return d


def kalman_robust_filter(y, model=None, trend=False, sigma_eps2=None,
                         sigma_eta2=None, sigma_zeta2=None, nu=None):
    """Causal robust filter (weight fixed-point per t, no
    lookahead).  Returns dict(a_filt (n,m), p_filt (n,m), weights,
    innov).  Outliers get weights << 1 and barely move the state."""
    a = _arr(y)
    m = _kalman_robust_struct(model, trend, sigma_eps2, sigma_eta2,
                              sigma_zeta2, nu)
    n, dim = a.size, 2 if m.trend else 1
    a_filt = np.empty((n, dim))
    p_filt = np.empty((n, dim))
    w, innov = np.empty(n), np.empty(n)
    _check(_lib.ts_kalman_robust_filter(
        _ptr(a), n, ctypes.byref(m), _ptr(a_filt), _ptr(p_filt),
        _ptr(w), _ptr(innov)), "ts_kalman_robust_filter")
    return {"a_filt": a_filt, "p_filt": p_filt, "weights": w,
            "innov": innov}


def kalman_robust_smooth(y, model=None, trend=False, sigma_eps2=None,
                         sigma_eta2=None, sigma_zeta2=None, nu=None,
                         max_iter=0, tol=0.0):
    """Batch variational robust smoother (uses future data -- not a
    real-time signal).  Returns dict(a_smooth (n,m), p_smooth (n,m),
    weights, iterations, converged).  State variances are
    Gaussian-conditional at the final weights and understate true
    posterior uncertainty somewhat."""
    a = _arr(y)
    m = _kalman_robust_struct(model, trend, sigma_eps2, sigma_eta2,
                              sigma_zeta2, nu)
    n, dim = a.size, 2 if m.trend else 1
    a_smooth = np.empty((n, dim))
    p_smooth = np.empty((n, dim))
    w = np.empty(n)
    iters, conv = _i(), _i()
    _check(_lib.ts_kalman_robust_smooth(
        _ptr(a), n, ctypes.byref(m), int(max_iter), float(tol),
        _ptr(a_smooth), _ptr(p_smooth), _ptr(w),
        ctypes.byref(iters), ctypes.byref(conv)),
        "ts_kalman_robust_smooth")
    return {"a_smooth": a_smooth, "p_smooth": p_smooth, "weights": w,
            "iterations": iters.value, "converged": bool(conv.value)}


# ---------------- differentiable Kalman + Adam ----------------
def kalman_diff_loglik(y, theta, trend=False, period=0, nu=0.0,
                       estimate_nu=False):
    """Differentiable Kalman objective + exact gradient.

    theta = log-variances [eps2, eta2, (zeta2), (omega2), (log nu)]
    (see ts.h for layout). nu <= 0: Gaussian exact loglik.
    nu > 0: robust Student-t predictive t-score (approximate,
    not an exact marginal likelihood; differs from the ECM fit's
    reported score -- see ts.h). period >= 2 adds dummy seasonal.
    Returns (loglik, grad ndarray)."""
    a = _arr(y)
    th = _arr(theta, "theta")
    dim = _lib.ts_kalman_diff_theta_dim(int(bool(trend)), int(period),
                                        int(bool(estimate_nu)))
    if dim < 0 or th.size != dim:
        raise ValueError(f"theta length {th.size} != expected {dim}")
    grad = np.empty(dim)
    ll = _lib.ts_kalman_diff_loglik(
        _ptr(a), a.size, int(bool(trend)), int(period), float(nu),
        int(bool(estimate_nu)), _ptr(th), dim, _ptr(grad))
    if not np.isfinite(ll):
        raise ValueError("ts_kalman_diff_loglik failed (bad input)")
    return ll, grad


def kalman_adam_fit(y, trend=False, period=0, nu=0.0,
                    estimate_nu=False, max_iter=0, lr=0.0):
    """Fit structural Kalman variances by Adam on the exact
    gradient (multi-start piloted; see ts.h caveats).
    nu > 0 selects the robust Student-t objective.
    Returns model dict plus "weights" (causal outlier weights,
    all 1 for Gaussian)."""
    a = _arr(y)
    m = _KalmanDiffModel()
    w = np.empty(a.size)
    _check(_lib.ts_kalman_adam_fit(
        _ptr(a), a.size, int(bool(trend)), int(period), float(nu),
        int(bool(estimate_nu)), int(max_iter), float(lr),
        ctypes.byref(m), _ptr(w)), "ts_kalman_adam_fit")
    return {"trend": m.trend, "period": m.period,
            "sigma_eps2": m.sigma_eps2, "sigma_eta2": m.sigma_eta2,
            "sigma_zeta2": m.sigma_zeta2,
            "sigma_omega2": m.sigma_omega2, "nu": m.nu,
            "loglik": m.loglik, "iterations": m.iterations,
            "converged": bool(m.converged), "grad_norm": m.grad_norm,
            "weights": w}


# ---------------- ADF / intervals / bootstrap ----------------
_ADF_TRENDS = {"none": 0, "const": 1, "trend": 2}


def adf(y, lags=-1, trend="const"):
    """Augmented Dickey-Fuller test.  trend: "none" | "const" | "trend"
    (or 0/1/2).  lags < 0 selects by AIC up to Schwert's rule.
    Reject the unit-root null when stat < crit.  Critical values are
    MacKinnon-style approximations (+/-0.02, not exact tables) and
    pvalue_approx is a crude interpolation -- decide on stat vs crit.
    Returns dict(stat, gamma, crit=array([1%,5%,10%]),
    pvalue_approx, lags, nobs, trend_type)."""
    a = _arr(y)
    trend_type = _ADF_TRENDS[trend] if isinstance(trend, str) \
        else int(trend)
    r = _AdfResult()
    _check(_lib.ts_adf(_ptr(a), a.size, int(lags), trend_type,
                       ctypes.byref(r)), "ts_adf")
    return {"stat": r.stat, "gamma": r.gamma,
            "crit": np.array(r.crit[:]), "pvalue_approx":
            r.pvalue_approx, "lags": r.lags, "nobs": r.nobs,
            "trend_type": r.trend_type}


def forecast_interval(mean, var, level=0.95):
    """Symmetric Gaussian interval at `level` from forecast
    means/variances: (lo, hi) ndarrays."""
    m = _arr(mean, "mean")
    v = _arr(var, "var")
    if m.size != v.size:
        raise ValueError("mean and var must have the same length")
    lo, hi = np.empty(m.size), np.empty(m.size)
    _check(_lib.ts_forecast_interval(_ptr(m), _ptr(v), m.size,
                                     float(level), _ptr(lo), _ptr(hi)),
           "ts_forecast_interval")
    return lo, hi


def block_bootstrap_mean(y, block_len, reps=2000, seed=1, n_threads=0,
                         level=0.95):
    """Circular moving block bootstrap for the sample mean
    (block_len=1 is exactly the iid bootstrap, which understates the
    SE under positive autocorrelation).  Percentile CI (not BCa).
    n_threads <= 0 = all cores, 1 = sequential; results are bitwise
    identical for any thread count.  Returns dict(reps, se, ci_lo,
    ci_hi, mean)."""
    a = _arr(y)
    reps = int(reps)
    reps_out = np.empty(reps)
    se, lo, hi = _d(), _d(), _d()
    _check(_lib.ts_block_bootstrap_mean(
        _ptr(a), a.size, int(block_len), reps,
        int(seed) & (2**64 - 1), int(n_threads), _ptr(reps_out),
        ctypes.byref(se), ctypes.byref(lo), ctypes.byref(hi),
        float(level)), "ts_block_bootstrap_mean")
    return {"reps": reps_out, "se": se.value, "ci_lo": lo.value,
            "ci_hi": hi.value, "mean": float(a.mean())}


# ---------------- hidden Markov model ----------------
def _hmm_dict(m, trace=None):
    k = m.k
    d = {"k": k,
         "emission": "student_t" if m.emission == HMM_STUDENT_T
                     else "gaussian",
         "nu": m.nu, "pi": np.array(m.pi[:k]),
         "trans": np.array(m.trans[:]).reshape(HMM_MAX_STATES,
                                               HMM_MAX_STATES)[:k, :k],
         "mean": np.array(m.mean[:k]), "var": np.array(m.var[:k]),
         "loglik": m.loglik, "nobs": m.nobs,
         "iterations": m.iterations, "converged": bool(m.converged)}
    if trace is not None:
        d["trace"] = trace
    return d


def _hmm_struct(model):
    m = _HmmModel()
    mean = np.asarray(model["mean"], dtype=np.float64).ravel()
    var = np.asarray(model["var"], dtype=np.float64).ravel()
    k = int(model.get("k", mean.size))
    if not (1 <= k <= HMM_MAX_STATES) or mean.size < k or var.size < k:
        raise ValueError("bad HMM model dict (k / mean / var)")
    m.k = k
    em = model.get("emission", "gaussian")
    m.emission = HMM_STUDENT_T if em in ("student_t", "t", 1) \
        else HMM_GAUSSIAN
    m.nu = float(model.get("nu", 0.0))
    pi = np.asarray(model.get("pi", np.full(k, 1.0 / k)),
                    dtype=np.float64).ravel()
    trans = np.asarray(model.get("trans", np.eye(k) * 0.9
                                  + 0.1 / max(k - 1, 1) * (1 - np.eye(k))),
                       dtype=np.float64)
    if pi.size < k or trans.shape != (k, k):
        raise ValueError("bad HMM pi/trans shapes")
    for j in range(k):
        m.pi[j] = pi[j]
        m.mean[j] = mean[j]
        m.var[j] = var[j]
        for jj in range(k):
            m.trans[j * HMM_MAX_STATES + jj] = trans[j, jj]
    m.loglik = float(model.get("loglik", 0.0))
    m.nobs = int(model.get("nobs", 0))
    m.iterations = int(model.get("iterations", 0))
    m.converged = int(model.get("converged", 0))
    return m


def hmm_fit(y, k=2, emission="gaussian", nu=4.0, max_iter=500,
            tol=1e-9, n_restarts=8, seed=1):
    """Baum-Welch EM fit of a k-state HMM.  emission: "gaussian" or
    "student_t" (nu fixed, not estimated; var is then the t scale^2).
    Restart 0 is a deterministic quantile start, the rest seeded
    perturbations; best loglik wins, deterministic given seed.
    States are sorted by emission variance ascending, so state k-1
    is the high-volatility state (labels by variance, not mean --
    align before comparing refits).  EM finds local optima;
    multi-restart mitigates, does not eliminate.
    Returns dict(k, emission, nu, pi, trans (k,k), mean, var,
    loglik, nobs, iterations, converged, trace) where trace is the
    winning run's loglik path (non-decreasing)."""
    a = _arr(y)
    em = HMM_STUDENT_T if emission in ("student_t", "t", 1) \
        else HMM_GAUSSIAN
    if emission not in ("gaussian", "student_t", "t", 0, 1):
        raise ValueError(f"unknown emission {emission!r}")
    m = _HmmModel()
    trace = np.empty(int(max_iter) + 1)
    tl = _i()
    _check(_lib.ts_hmm_fit(_ptr(a), a.size, int(k), em, float(nu),
                           int(max_iter), float(tol), int(n_restarts),
                           int(seed) & (2**64 - 1), ctypes.byref(m),
                           _ptr(trace), trace.size, ctypes.byref(tl)),
           "ts_hmm_fit")
    return _hmm_dict(m, trace=trace[:tl.value].copy())


def hmm_loglik(y, model, filtered=False, smoothed=False):
    """Log-likelihood at a model dict (from hmm_fit or hand-built).
    Returns ll, or (ll, filtered), (ll, smoothed),
    (ll, filtered, smoothed) per flags; probabilities are (n,k).
    Filtered P(s_t|y_1..t) uses no future data; smoothed
    P(s_t|y_1..n) does -- never trade on smoothed probabilities."""
    a = _arr(y)
    m = _hmm_struct(model)
    filt = np.empty((a.size, m.k)) if filtered else None
    smooth = np.empty((a.size, m.k)) if smoothed else None
    ll = _lib.ts_hmm_loglik(_ptr(a), a.size, ctypes.byref(m),
                            _ptr(filt) if filtered else None,
                            _ptr(smooth) if smoothed else None)
    if not np.isfinite(ll):
        raise ValueError("ts_hmm_loglik failed (bad model or data)")
    out = [ll]
    if filtered:
        out.append(filt)
    if smoothed:
        out.append(smooth)
    return out[0] if len(out) == 1 else tuple(out)


def hmm_viterbi(y, model):
    """Most likely state path: (path int array, joint logprob).
    Full-sample (smoothed) object, not a real-time signal."""
    a = _arr(y)
    m = _hmm_struct(model)
    path = np.empty(a.size, dtype=np.int32)
    lp = _d()
    _check(_lib.ts_hmm_viterbi(
        _ptr(a), a.size, ctypes.byref(m),
        path.ctypes.data_as(ctypes.POINTER(_i)), ctypes.byref(lp)),
        "ts_hmm_viterbi")
    return path, lp.value
