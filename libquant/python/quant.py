"""Python binding for libquant (ctypes).

Requires numpy (assumed available).  Loads the libquant shared library (.dll/.so/.dylib)
from the library root or a CMake build dir; override with the
LIBQUANT_SO environment variable.  Research only:
paper/backtest use, no broker connection, no orders.

Quick start:
    import quant
    quant.bs_call(42, 40, 0.5, sigma=0.20, r=0.10)      # ~4.76
    quant.sharpe(daily_returns)                          # rf=0, 252/yr
    res = quant.backtest(bars, lambda i, hist, cash, pos: 10.0)
    res = quant.backtest_multi(bars3d, lambda i, hist, cash, pos, eq: [0.5, 0.5])
    prices = quant.bs_call_batch(strikes, 100, 1.0, sigma=0.2, r=0.03)
    res = quant.backtest_multi_weights(closes, weights, rebalance_every=21)
    res = quant.backtest_multi_builtin(closes, "momentum", lookback=63, top_k=3)
"""
import ctypes
import os
from pathlib import Path

import numpy as np


def _load_shared_lib(name, env_var, extra_dirs=()):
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
    dirs = [Path(d) for d in extra_dirs] + [root, root / "build", root / "build" / "Release",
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

_lib, _lib_path = _load_shared_lib("quant", "LIBQUANT_SO")

_d = ctypes.c_double
_i = ctypes.c_int
_dp = ctypes.POINTER(_d)


class _Bar(ctypes.Structure):
    _fields_ = [("open", _d), ("high", _d), ("low", _d),
                ("close", _d), ("volume", _d)]


class _Greeks(ctypes.Structure):
    _fields_ = [(n, _d) for n in ("delta", "gamma", "vega", "theta", "rho")]


class _Trade(ctypes.Structure):
    _fields_ = [("bar", _i), ("price", _d), ("qty", _d), ("cost", _d)]


class _BacktestResult(ctypes.Structure):
    _fields_ = [("equity", _dp), ("trades", ctypes.POINTER(_Trade)),
                ("n_trades", _i), ("final_cash", _d),
                ("final_position", _d), ("total_costs", _d)]


class _MultiConfig(ctypes.Structure):
    _fields_ = [("initial_cash", _d), ("cost_bps", _d), ("slippage_bps", _d),
                ("rebalance_every", _i), ("record_weights", _i)]


class _MultiTrade(ctypes.Structure):
    _fields_ = [("bar", _i), ("asset", _i), ("price", _d),
                ("qty", _d), ("cost", _d)]


class _MultiResult(ctypes.Structure):
    _fields_ = [("n_bars", _i), ("n_assets", _i),
                ("equity", _dp), ("cash_hist", _dp),
                ("weights_hist", _dp), ("positions_hist", _dp),
                ("trades", ctypes.POINTER(_MultiTrade)),
                ("n_trades", _i), ("n_rebalances", _i),
                ("total_costs", _d), ("total_traded_notional", _d),
                ("total_turnover", _d), ("avg_turnover", _d),
                ("final_cash", _d), ("final_positions", _dp)]


_Strategy = ctypes.CFUNCTYPE(_d, ctypes.POINTER(_Bar), _i, _d, _d,
                             ctypes.c_void_p)
_MultiStrategy = ctypes.CFUNCTYPE(None, ctypes.POINTER(_Bar), _i, _i, _d,
                                  _dp, _d, ctypes.c_void_p, _dp)

_lib.quant_bs_call.argtypes = [_d] * 6
_lib.quant_bs_call.restype = _d
_lib.quant_bs_put.argtypes = [_d] * 6
_lib.quant_bs_put.restype = _d
_lib.quant_bs_greeks.argtypes = [_d] * 6 + [_i, ctypes.POINTER(_Greeks)]
_lib.quant_bs_greeks.restype = None
_lib.quant_implied_vol.argtypes = [_d] * 6 + [_i, _dp]
_lib.quant_implied_vol.restype = _i
for _name in ("quant_annualized_return", "quant_annualized_vol"):
    getattr(_lib, _name).argtypes = [_dp, _i, _i]
    getattr(_lib, _name).restype = _d
for _name in ("quant_sharpe", "quant_sortino"):
    getattr(_lib, _name).argtypes = [_dp, _i, _d, _i]
    getattr(_lib, _name).restype = _d
_lib.quant_max_drawdown.argtypes = [_dp, _i, ctypes.POINTER(_i)]
_lib.quant_max_drawdown.restype = _d
_lib.quant_calmar.argtypes = [_dp, _i, _i]
_lib.quant_calmar.restype = _d
_lib.quant_hit_rate.argtypes = [_dp, _i]
_lib.quant_hit_rate.restype = _d
_lib.quant_covariance.argtypes = [_dp, _i, _i, _dp, _dp]
_lib.quant_covariance.restype = None
_lib.quant_shrink_covariance.argtypes = [_dp, _i, _d, _dp]
_lib.quant_shrink_covariance.restype = None
_lib.quant_mean_variance.argtypes = [_dp, _dp, _i, _d, _dp]
_lib.quant_mean_variance.restype = _i
_lib.quant_risk_parity.argtypes = [_dp, _i, _dp]
_lib.quant_risk_parity.restype = _i
_lib.quant_backtest.argtypes = [ctypes.POINTER(_Bar), _i, _d, _d, _d,
                                _Strategy, ctypes.c_void_p,
                                ctypes.POINTER(_BacktestResult)]
_lib.quant_backtest.restype = _i
_lib.quant_backtest_free.argtypes = [ctypes.POINTER(_BacktestResult)]
_lib.quant_backtest_free.restype = None

_HAS_MULTI = hasattr(_lib, "quant_backtest_multi")
if _HAS_MULTI:
    _lib.quant_backtest_multi.argtypes = [
        ctypes.POINTER(_Bar), _i, _i, ctypes.POINTER(_MultiConfig),
        _MultiStrategy, ctypes.c_void_p, ctypes.POINTER(_MultiResult)]
    _lib.quant_backtest_multi.restype = _i
    _lib.quant_backtest_multi_free.argtypes = [ctypes.POINTER(_MultiResult)]
    _lib.quant_backtest_multi_free.restype = None

_HAS_BATCH = hasattr(_lib, "quant_bs_batch_strikes") and hasattr(
    _lib, "quant_backtest_multi_weights")
if _HAS_BATCH:
    _lib.quant_bs_batch_strikes.argtypes = [_dp, _i] + [_d] * 5 + [_i, _dp]
    _lib.quant_bs_batch_strikes.restype = None
    _lib.quant_bs_batch_arrays.argtypes = [_dp] * 6 + [
        ctypes.POINTER(_i), _dp, _i]
    _lib.quant_bs_batch_arrays.restype = None
    if hasattr(_lib, "quant_bs_batch_strikes_mt"):
        _lib.quant_bs_batch_strikes_mt.argtypes = (
            [_dp, _i] + [_d] * 5 + [_i, _dp, _i])
        _lib.quant_bs_batch_strikes_mt.restype = None
    _lib.quant_backtest_multi_weights.argtypes = [
        ctypes.POINTER(_Bar), _i, _i, ctypes.POINTER(_MultiConfig), _dp,
        ctypes.POINTER(_MultiResult)]
    _lib.quant_backtest_multi_weights.restype = _i
    _lib.quant_backtest_multi_weights_closes.argtypes = [
        _dp, _i, _i, ctypes.POINTER(_MultiConfig), _dp,
        ctypes.POINTER(_MultiResult)]
    _lib.quant_backtest_multi_weights_closes.restype = _i
    _lib.quant_backtest_multi_builtin_closes.argtypes = [
        _dp, _i, _i, ctypes.POINTER(_MultiConfig), _i, _i, _i,
        ctypes.POINTER(_MultiResult)]
    _lib.quant_backtest_multi_builtin_closes.restype = _i


def _arr(x):
    """Contiguous float64 1-D numpy array (copy if needed)."""
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
    if a.size == 0:
        raise ValueError("empty input")
    return a


def _ptr(a):
    return a.ctypes.data_as(_dp)


# ---------------- options ----------------
def bs_call(S, K, T, sigma, r=0.0, q=0.0):
    """Black-Scholes call. T in years, r/q continuously compounded."""
    return _lib.quant_bs_call(S, K, T, r, q, sigma)


def bs_put(S, K, T, sigma, r=0.0, q=0.0):
    return _lib.quant_bs_put(S, K, T, r, q, sigma)


def bs_call_batch(K, S, T, sigma, r=0.0, q=0.0, is_call=True,
                  n_threads=0):
    """Black-Scholes prices for an array of strikes K (scalar S, T, sigma,
    r, q) in one C call; returns a float64 ndarray shaped like K.
    Vectorized fast-math loop: agrees with bs_call/bs_put to ~1e-13
    (not bit-exact); T<=0 intrinsic, sigma<=0 discounted intrinsic.
    NaN/Inf inputs are unspecified -- validate first.
    n_threads: 0 (default) = all cores, 1 = single-threaded; results
    are bitwise identical for any thread count.  Batches under 32768
    strikes run single-threaded regardless (thread wake-up would not
    pay).  Pure C computation, no Python callback, so this is safe to
    parallelise -- unlike param_sweep/walk_forward below."""
    if not _HAS_BATCH:
        raise RuntimeError("libquant library lacks batch API; rebuild libquant")
    k = np.ascontiguousarray(np.asarray(K, dtype=np.float64))
    out = np.empty(k.shape, dtype=np.float64)
    if k.size:
        if hasattr(_lib, "quant_bs_batch_strikes_mt"):
            _lib.quant_bs_batch_strikes_mt(
                _ptr(k.ravel()), k.size, float(S), float(T), float(r),
                float(q), float(sigma), int(is_call), _ptr(out.ravel()),
                int(n_threads))
        elif int(n_threads) in (0, 1):
            _lib.quant_bs_batch_strikes(
                _ptr(k.ravel()), k.size, float(S), float(T), float(r),
                float(q), float(sigma), int(is_call), _ptr(out.ravel()))
        else:
            raise RuntimeError(
                "libquant library lacks quant_bs_batch_strikes_mt; rebuild")
    return out


def bs_greeks(S, K, T, sigma, r=0.0, q=0.0, is_call=True):
    """dict(delta, gamma, vega per 1.00 vol, theta per year, rho per 1.00)."""
    g = _Greeks()
    _lib.quant_bs_greeks(S, K, T, r, q, sigma, int(is_call), ctypes.byref(g))
    return {n: getattr(g, n) for n in ("delta", "gamma", "vega", "theta", "rho")}


def implied_vol(price, S, K, T, r=0.0, q=0.0, is_call=True):
    """Implied vol; raises ValueError if price is outside arbitrage bounds."""
    out = _d()
    rc = _lib.quant_implied_vol(price, S, K, T, r, q, int(is_call),
                                ctypes.byref(out))
    if rc != 0:
        raise ValueError("no implied-vol solution (price outside bounds)")
    return out.value


# ---------------- metrics ----------------
def annualized_return(returns, periods_per_year=252):
    a = _arr(returns)
    return _lib.quant_annualized_return(_ptr(a), a.size, periods_per_year)


def annualized_vol(returns, periods_per_year=252):
    a = _arr(returns)
    return _lib.quant_annualized_vol(_ptr(a), a.size, periods_per_year)


def sharpe(returns, rf_annual=0.0, periods_per_year=252):
    a = _arr(returns)
    return _lib.quant_sharpe(_ptr(a), a.size, rf_annual, periods_per_year)


def sortino(returns, rf_annual=0.0, periods_per_year=252):
    a = _arr(returns)
    return _lib.quant_sortino(_ptr(a), a.size, rf_annual, periods_per_year)


def max_drawdown(equity):
    """(max drawdown as positive fraction, duration in bars)."""
    a = _arr(equity)
    dur = _i()
    mdd = _lib.quant_max_drawdown(_ptr(a), a.size, ctypes.byref(dur))
    return mdd, dur.value


def calmar(returns, periods_per_year=252):
    a = _arr(returns)
    return _lib.quant_calmar(_ptr(a), a.size, periods_per_year)


def hit_rate(trade_pnl):
    a = _arr(trade_pnl)
    return _lib.quant_hit_rate(_ptr(a), a.size)


# ---------------- portfolio ----------------
def covariance(X):
    """Sample covariance (unbiased) of X (n_obs x p). Returns (cov, mean)."""
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("X must be 2-D with >=2 rows")
    n, p = X.shape
    cov = np.empty((p, p))
    mean = np.empty(p)
    _lib.quant_covariance(_ptr(X), n, p, _ptr(cov), _ptr(mean))
    return cov, mean


def shrink_covariance(cov, alpha):
    """(1-alpha)*cov + alpha*diag(cov), alpha in [0,1]."""
    cov = np.ascontiguousarray(np.asarray(cov, dtype=np.float64))
    p = cov.shape[0]
    out = np.empty_like(cov)
    _lib.quant_shrink_covariance(_ptr(cov), p, alpha, _ptr(out))
    return out


def mean_variance(mu, cov, lambda_=2.0):
    """max w'mu - (lambda/2) w'Sigma w s.t. sum w = 1 (may short)."""
    mu = _arr(mu)
    cov = np.ascontiguousarray(np.asarray(cov, dtype=np.float64))
    w = np.empty(mu.size)
    rc = _lib.quant_mean_variance(_ptr(mu), _ptr(cov), mu.size, lambda_,
                                  _ptr(w))
    if rc != 0:
        raise ValueError("singular covariance matrix")
    return w


def risk_parity(cov):
    """Equal-risk-contribution long-only weights, sum = 1."""
    cov = np.ascontiguousarray(np.asarray(cov, dtype=np.float64))
    p = cov.shape[0]
    w = np.empty(p)
    rc = _lib.quant_risk_parity(_ptr(cov), p, _ptr(w))
    if rc != 0:
        raise ValueError("risk parity failed to converge / invalid cov")
    return w


# ---------------- backtests ----------------
def _to_bars(bars):
    """(n,) closes or (n,4) OHLC or (n,5) OHLCV -> contiguous (n,5)."""
    a = np.asarray(bars, dtype=np.float64)
    if a.ndim == 1:
        a = np.column_stack([a, a, a, a, np.zeros_like(a)])
    elif a.ndim == 2 and a.shape[1] == 4:
        a = np.column_stack([a, np.zeros(len(a))])
    elif not (a.ndim == 2 and a.shape[1] == 5):
        raise ValueError("bars must be (n,), (n,4) OHLC or (n,5) OHLCV")
    return np.ascontiguousarray(a)


def backtest(bars, strategy, initial_cash=100_000.0, cost_bps=0.0,
             slippage_bps=0.0):
    """Single-asset backtest. strategy(i, history, cash, position) -> target
    shares (signed), called at close of bar i with history = bars[:i+1]
    (a copy; future bars are not visible).  Executes at next bar open.
    Returns dict(equity ndarray, trades list[dict], final_cash,
    final_position, total_costs)."""
    a = _to_bars(bars)
    n = len(a)
    errors = []

    def _cb(_bars_ptr, i, cash, pos, _ctx):
        try:
            return float(strategy(i, a[:i + 1].copy(), cash, pos))
        except Exception as exc:  # re-raised after C returns
            errors.append(exc)
            return pos

    cb = _Strategy(_cb)  # keep alive for the call
    res = _BacktestResult()
    rc = _lib.quant_backtest(a.ctypes.data_as(ctypes.POINTER(_Bar)), n,
                             initial_cash, cost_bps, slippage_bps, cb, None,
                             ctypes.byref(res))
    if errors:
        if rc == 0:
            _lib.quant_backtest_free(ctypes.byref(res))
        raise errors[0]
    if rc != 0:
        raise ValueError(f"quant_backtest failed (rc={rc})")
    try:
        equity = np.ctypeslib.as_array(res.equity, shape=(n,)).copy()
        trades = [{"bar": res.trades[t].bar, "price": res.trades[t].price,
                   "qty": res.trades[t].qty, "cost": res.trades[t].cost}
                  for t in range(res.n_trades)]
        return {"equity": equity, "trades": trades,
                "final_cash": res.final_cash,
                "final_position": res.final_position,
                "total_costs": res.total_costs}
    finally:
        _lib.quant_backtest_free(ctypes.byref(res))


def backtest_multi(bars, strategy, initial_cash=100_000.0, cost_bps=0.0,
                   slippage_bps=0.0, rebalance_every=1, record_weights=False):
    """Multi-asset backtest. bars: (n_bars, n_assets, 5) OHLCV, or
    (n_bars, n_assets) closes (open=high=low=close).
    strategy(i, history, cash, positions, equity) -> target weights
    (len n_assets; sum<1 leaves cash, negative = short, no borrow cost),
    called at close of bars 0, k, 2k, ... with history = bars[:i+1] only;
    executes at next bar open.  Turnover is gross traded notional / equity.
    Returns dict(equity, cash, weights/positions (or None), trades,
    n_rebalances, total_costs, total_traded_notional, total_turnover,
    avg_turnover, final_cash, final_positions)."""
    if not _HAS_MULTI:
        raise RuntimeError("libquant library lacks quant_backtest_multi; "
                           "rebuild including src/backtest_multi.c")
    a = np.asarray(bars, dtype=np.float64)
    if a.ndim == 2:  # closes only
        a = np.stack([a, a, a, a, np.zeros_like(a)], axis=-1)
    if a.ndim != 3 or a.shape[2] != 5:
        raise ValueError("bars must be (n_bars,n_assets) or (n_bars,n_assets,5)")
    a = np.ascontiguousarray(a)
    n_bars, n_assets = a.shape[0], a.shape[1]
    errors = []

    def _cb(_bars_ptr, i, na, cash, pos_ptr, equity, _ctx, w_out):
        try:
            pos = np.ctypeslib.as_array(pos_ptr, shape=(na,)).copy()
            w = np.asarray(strategy(i, a[:i + 1].copy(), cash, pos, equity),
                           dtype=np.float64).ravel()
            if w.size != na:
                raise ValueError(f"strategy returned {w.size} weights, "
                                 f"expected {na}")
            for j in range(na):
                w_out[j] = w[j]
        except Exception as exc:
            errors.append(exc)
            for j in range(na):
                w_out[j] = 0.0

    cb = _MultiStrategy(_cb)
    cfg = _MultiConfig(initial_cash, cost_bps, slippage_bps,
                       int(rebalance_every), int(bool(record_weights)))
    res = _MultiResult()
    rc = _lib.quant_backtest_multi(
        a.ctypes.data_as(ctypes.POINTER(_Bar)), n_bars, n_assets,
        ctypes.byref(cfg), cb, None, ctypes.byref(res))
    if errors:
        if rc == 0:
            _lib.quant_backtest_multi_free(ctypes.byref(res))
        raise errors[0]
    if rc != 0:
        raise ValueError(f"quant_backtest_multi failed (rc={rc}: "
                         "-1 invalid, -2 alloc, -3 non-finite weights)")
    try:
        return _multi_result_dict(res, n_bars, n_assets)
    finally:
        _lib.quant_backtest_multi_free(ctypes.byref(res))


# Structured view of QuantMultiTrade for bulk conversion: per-field
# ctypes access (5 per trade) otherwise dominates batch backtests.
_TRADE_DTYPE = np.dtype([("bar", "<i4"), ("asset", "<i4"),
                         ("price", "<f8"), ("qty", "<f8"), ("cost", "<f8")])
_TRADE_DTYPE_OK = (
    _TRADE_DTYPE.itemsize == ctypes.sizeof(_MultiTrade) and all(
        _TRADE_DTYPE.fields[f][1] == getattr(_MultiTrade, f).offset
        for f in _TRADE_DTYPE.names))


def _trades_list(res):
    n = res.n_trades
    if n == 0:
        return []
    if not _TRADE_DTYPE_OK:  # exotic platform layout: slow but correct
        return [{"bar": res.trades[t].bar, "asset": res.trades[t].asset,
                 "price": res.trades[t].price, "qty": res.trades[t].qty,
                 "cost": res.trades[t].cost} for t in range(n)]
    addr = ctypes.cast(res.trades, ctypes.c_void_p).value
    buf = (ctypes.c_char * (n * _TRADE_DTYPE.itemsize)).from_address(addr)
    arr = np.frombuffer(buf, dtype=_TRADE_DTYPE)
    cols = [arr[f].tolist() for f in _TRADE_DTYPE.names]
    return [{"bar": b, "asset": a, "price": p, "qty": qq, "cost": c}
            for b, a, p, qq, c in zip(*cols)]


def _multi_result_dict(res, n_bars, n_assets):
    def _copy(ptr, shape):
        return None if not ptr else np.ctypeslib.as_array(
            ptr, shape=shape).copy()
    return {
        "equity": _copy(res.equity, (n_bars,)),
        "cash": _copy(res.cash_hist, (n_bars,)),
        "weights": _copy(res.weights_hist, (n_bars, n_assets)),
        "positions": _copy(res.positions_hist, (n_bars, n_assets)),
        "trades": _trades_list(res),
        "n_rebalances": res.n_rebalances,
        "total_costs": res.total_costs,
        "total_traded_notional": res.total_traded_notional,
        "total_turnover": res.total_turnover,
        "avg_turnover": res.avg_turnover,
        "final_cash": res.final_cash,
        "final_positions": _copy(res.final_positions, (n_assets,)),
    }


def _check_batch():
    if not _HAS_BATCH:
        raise RuntimeError("libquant library lacks batch API; rebuild libquant")


def backtest_multi_weights(bars_or_closes, weights, initial_cash=100_000.0,
                           cost_bps=0.0, slippage_bps=0.0,
                           rebalance_every=1, record_weights=False):
    """Batch multi-asset backtest from a precomputed weights matrix --
    no per-bar Python callback.  bars_or_closes: (n_bars, n_assets)
    closes (open=high=low=close, built in C) or (n_bars, n_assets, 5)
    OHLCV bars.  weights: (n_bars, n_assets) target weights; row i is
    decided at close i, executes at open i+1.
    rebalance_every=k>0 uses only rows 0, k, 2k, ... (other rows ignored,
    may be NaN); rebalance_every<=0 uses every all-finite row and skips
    rows containing NaN/Inf (sparse-signal convention).
    Returns the same dict as backtest_multi."""
    _check_batch()
    a = np.asarray(bars_or_closes, dtype=np.float64)
    w = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] != 5):
        raise ValueError("bars_or_closes must be (n_bars,n_assets) closes "
                         "or (n_bars,n_assets,5) bars")
    n_bars, n_assets = a.shape[0], a.shape[1]
    if w.shape != (n_bars, n_assets):
        raise ValueError(f"weights shape {w.shape} != "
                         f"({n_bars}, {n_assets})")
    a = np.ascontiguousarray(a)
    cfg = _MultiConfig(initial_cash, cost_bps, slippage_bps,
                       int(rebalance_every), int(bool(record_weights)))
    res = _MultiResult()
    if a.ndim == 2:
        rc = _lib.quant_backtest_multi_weights_closes(
            _ptr(a), n_bars, n_assets, ctypes.byref(cfg), _ptr(w),
            ctypes.byref(res))
    else:
        rc = _lib.quant_backtest_multi_weights(
            a.ctypes.data_as(ctypes.POINTER(_Bar)), n_bars, n_assets,
            ctypes.byref(cfg), _ptr(w), ctypes.byref(res))
    if rc != 0:
        raise ValueError(f"quant_backtest_multi_weights failed (rc={rc}: "
                         "-1 invalid, -2 alloc, -3 non-finite weights)")
    try:
        return _multi_result_dict(res, n_bars, n_assets)
    finally:
        _lib.quant_backtest_multi_free(ctypes.byref(res))


_BUILTIN_KINDS = {"equal": 0, "momentum": 1, "mean_reversion": 2}


def backtest_multi_builtin(closes, strategy="equal", lookback=63, top_k=0,
                           initial_cash=100_000.0, cost_bps=0.0,
                           slippage_bps=0.0, rebalance_every=1,
                           record_weights=False):
    """Batch multi-asset backtest with a C built-in strategy on closes
    (n_bars, n_assets); no Python callback, no lookahead (decision at
    close i uses closes[:i+1], executes at i+1).
    strategy: 'equal' (1/n each), 'momentum' (lookback-bar return,
    highest first) or 'mean_reversion' (z-score within last lookback
    closes, lowest first).  top_k>0: top min(top_k,n) equal-weighted,
    fully invested; top_k<=0: all passing the sign filter (momentum
    return>0 / mean-reversion z<0) equal-weighted, none passing = cash.
    Decisions without enough history (momentum i<lookback,
    mean_reversion i<lookback-1) are skipped.  rebalance_every<=0
    decides every bar.  Returns the same dict as backtest_multi."""
    _check_batch()
    if strategy not in _BUILTIN_KINDS:
        raise ValueError(f"strategy must be one of {sorted(_BUILTIN_KINDS)}")
    a = np.ascontiguousarray(np.asarray(closes, dtype=np.float64))
    if a.ndim != 2:
        raise ValueError("closes must be (n_bars, n_assets)")
    n_bars, n_assets = a.shape
    cfg = _MultiConfig(initial_cash, cost_bps, slippage_bps,
                       int(rebalance_every), int(bool(record_weights)))
    res = _MultiResult()
    rc = _lib.quant_backtest_multi_builtin_closes(
        _ptr(a), n_bars, n_assets, ctypes.byref(cfg),
        _BUILTIN_KINDS[strategy], int(lookback), int(top_k),
        ctypes.byref(res))
    if rc != 0:
        raise ValueError(f"quant_backtest_multi_builtin_closes failed "
                         f"(rc={rc}: -1 invalid, -2 alloc)")
    try:
        return _multi_result_dict(res, n_bars, n_assets)
    finally:
        _lib.quant_backtest_multi_free(ctypes.byref(res))


# ---------------- multi-asset v2 / walk-forward / tearsheet ----------------
class _CorpAction(ctypes.Structure):
    _fields_ = [("bar", _i), ("asset", _i), ("split_ratio", _d),
                ("dividend", _d), ("delist", _i)]


class _MultiConfig2(ctypes.Structure):
    _fields_ = [("initial_cash", _d), ("cost_bps", _d), ("slippage_bps", _d),
                ("rebalance_every", _i), ("record_weights", _i),
                ("periods_per_year", _i),
                ("corp_actions", ctypes.POINTER(_CorpAction)),
                ("n_corp_actions", _i),
                ("borrow_rates", _dp), ("borrow_rate_annual", _d),
                ("margin_rate_annual", _d), ("cash_rate_annual", _d),
                ("max_weight_per_asset", _d), ("max_gross", _d),
                ("max_net", _d), ("max_leverage", _d),
                ("max_turnover", _d), ("drawdown_stop", _d),
                ("vol_target_annual", _d), ("vol_lookback", _i),
                ("vol_max_scale", _d), ("participation_cap", _d),
                ("spread_bps", _dp), ("exec_delay_bars", _i)]


class _MultiResult2(ctypes.Structure):
    _fields_ = [("n_bars", _i), ("n_assets", _i),
                ("equity", _dp), ("cash_hist", _dp),
                ("weights_hist", _dp), ("positions_hist", _dp),
                ("gross_hist", _dp), ("net_hist", _dp),
                ("trades", ctypes.POINTER(_MultiTrade)),
                ("n_trades", _i), ("n_rebalances", _i),
                ("total_costs", _d), ("total_spread_cost", _d),
                ("total_slippage_cost", _d), ("total_dividends", _d),
                ("total_borrow_cost", _d), ("total_margin_interest", _d),
                ("total_cash_interest", _d), ("total_traded_notional", _d),
                ("total_turnover", _d), ("avg_turnover", _d),
                ("n_liquidations", _i), ("halted_bar", _i),
                ("final_cash", _d), ("final_positions", _dp)]


class _SweepRow(ctypes.Structure):
    _fields_ = [("sharpe", _d), ("ann_return", _d),
                ("max_drawdown", _d), ("final_equity", _d)]


class _WalkForwardResult(ctypes.Structure):
    _fields_ = [("n_folds", _i), ("best_param", ctypes.POINTER(_i)),
                ("train_sharpe", _dp), ("test_sharpe", _dp),
                ("oos_equity", _dp), ("oos_len", _i),
                ("oos_sharpe", _d), ("oos_ann_return", _d),
                ("oos_max_drawdown", _d), ("mean_train_test_gap", _d),
                ("deflated_sharpe", _d)]


_HAS_MULTI2 = hasattr(_lib, "quant_backtest_multi2")
if _HAS_MULTI2:
    _lib.quant_backtest_multi2.argtypes = [
        ctypes.POINTER(_Bar), _i, _i, ctypes.POINTER(_MultiConfig2),
        _MultiStrategy, ctypes.c_void_p, ctypes.POINTER(_MultiResult2)]
    _lib.quant_backtest_multi2.restype = _i
    _lib.quant_backtest_multi2_free.argtypes = [ctypes.POINTER(_MultiResult2)]
    _lib.quant_backtest_multi2_free.restype = None
    _lib.quant_param_sweep.argtypes = [
        ctypes.POINTER(_Bar), _i, _i, ctypes.POINTER(_MultiConfig2),
        _MultiStrategy, ctypes.POINTER(ctypes.c_void_p), _i,
        ctypes.POINTER(_SweepRow)]
    _lib.quant_param_sweep.restype = _i
    _lib.quant_walk_forward.argtypes = [
        ctypes.POINTER(_Bar), _i, _i, ctypes.POINTER(_MultiConfig2),
        _MultiStrategy, ctypes.POINTER(ctypes.c_void_p), _i, _i, _i, _i,
        ctypes.POINTER(_WalkForwardResult)]
    _lib.quant_walk_forward.restype = _i
    _lib.quant_walk_forward_free.argtypes = [
        ctypes.POINTER(_WalkForwardResult)]
    _lib.quant_walk_forward_free.restype = None
    _lib.quant_deflated_sharpe.argtypes = [_dp, _i, _i, _d]
    _lib.quant_deflated_sharpe.restype = _d


def _bars3d(bars):
    a = np.asarray(bars, dtype=np.float64)
    if a.ndim == 2:
        a = np.stack([a, a, a, a, np.zeros_like(a)], axis=-1)
    if a.ndim != 3 or a.shape[2] != 5:
        raise ValueError("bars must be (n_bars,n_assets) or (n_bars,n_assets,5)")
    return np.ascontiguousarray(a)


def _cfg2(n_assets, initial_cash=100_000.0, cost_bps=0.0, slippage_bps=0.0,
          rebalance_every=1, record_weights=False, periods_per_year=252,
          corp_actions=None, borrow_rates=None, borrow_rate_annual=0.0,
          margin_rate_annual=0.0, cash_rate_annual=0.0,
          max_weight_per_asset=0.0, max_gross=0.0, max_net=0.0,
          max_leverage=0.0, max_turnover=0.0, drawdown_stop=0.0,
          vol_target_annual=0.0, vol_lookback=63, vol_max_scale=3.0,
          participation_cap=0.0, spread_bps=None, exec_delay_bars=0):
    """Build (config, keepalive list). corp_actions: list of dicts with
    bar, asset, split_ratio=0, dividend=0, delist=False. borrow_rates /
    spread_bps: per-asset array-like or None. All limits 0 = off."""
    keep = []
    acts = None
    if corp_actions:
        acts = (_CorpAction * len(corp_actions))()
        for k, a in enumerate(corp_actions):
            acts[k] = _CorpAction(int(a["bar"]), int(a["asset"]),
                                  float(a.get("split_ratio", 0.0)),
                                  float(a.get("dividend", 0.0)),
                                  int(bool(a.get("delist", False))))
        keep.append(acts)
    def _per_asset(x):
        if x is None:
            return None
        arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
        if arr.size != n_assets:
            raise ValueError(f"per-asset array must have {n_assets} entries")
        keep.append(arr)
        return _ptr(arr)
    cfg = _MultiConfig2(
        initial_cash, cost_bps, slippage_bps, int(rebalance_every),
        int(bool(record_weights)), int(periods_per_year),
        acts, len(corp_actions) if corp_actions else 0,
        _per_asset(borrow_rates), borrow_rate_annual, margin_rate_annual,
        cash_rate_annual, max_weight_per_asset, max_gross, max_net,
        max_leverage, max_turnover, drawdown_stop, vol_target_annual,
        int(vol_lookback), vol_max_scale, participation_cap,
        _per_asset(spread_bps), int(exec_delay_bars))
    return cfg, keep


def _multi_cb(a, strategy, errors):
    def _cb(_bars_ptr, i, na, cash, pos_ptr, equity, _ctx, w_out):
        try:
            pos = np.ctypeslib.as_array(pos_ptr, shape=(na,)).copy()
            w = np.asarray(strategy(i, a[:i + 1].copy(), cash, pos, equity),
                           dtype=np.float64).ravel()
            if w.size != na:
                raise ValueError(f"strategy returned {w.size} weights, "
                                 f"expected {na}")
            for j in range(na):
                w_out[j] = w[j]
        except Exception as exc:
            errors.append(exc)
            for j in range(na):
                w_out[j] = 0.0
    return _MultiStrategy(_cb)


def backtest_multi2(bars, strategy, **kwargs):
    """Multi-asset backtest v2: corporate actions (split/dividend/delist),
    short borrow cost, margin/cash interest, weight/gross/net/leverage/
    turnover caps, drawdown stop, vol targeting, partial fills
    (participation_cap of bar volume, remainder carries), per-asset
    bid-ask spread_bps (half-spread adverse), exec_delay_bars.
    strategy(i, history, cash, positions, equity) -> target weights,
    history truncated at bar i; executes next open (+delay).
    See _cfg2 for kwargs. Returns dict incl. equity, cash, gross, net,
    weights/positions (or None), trades, cost breakdown
    (total_costs/spread/slippage/dividends/borrow/margin/cash interest),
    turnover, n_liquidations, halted_bar, final positions."""
    if not _HAS_MULTI2:
        raise RuntimeError("libquant library lacks quant_backtest_multi2; rebuild")
    a = _bars3d(bars)
    n_bars, n_assets = a.shape[0], a.shape[1]
    cfg, _keep = _cfg2(n_assets, **kwargs)
    errors = []
    cb = _multi_cb(a, strategy, errors)
    res = _MultiResult2()
    rc = _lib.quant_backtest_multi2(
        a.ctypes.data_as(ctypes.POINTER(_Bar)), n_bars, n_assets,
        ctypes.byref(cfg), cb, None, ctypes.byref(res))
    if errors:
        if rc == 0:
            _lib.quant_backtest_multi2_free(ctypes.byref(res))
        raise errors[0]
    if rc != 0:
        raise ValueError(f"quant_backtest_multi2 failed (rc={rc})")
    try:
        def _copy(ptr, shape):
            return None if not ptr else np.ctypeslib.as_array(
                ptr, shape=shape).copy()
        out = {
            "equity": _copy(res.equity, (n_bars,)),
            "cash": _copy(res.cash_hist, (n_bars,)),
            "gross": _copy(res.gross_hist, (n_bars,)),
            "net": _copy(res.net_hist, (n_bars,)),
            "weights": _copy(res.weights_hist, (n_bars, n_assets)),
            "positions": _copy(res.positions_hist, (n_bars, n_assets)),
            "trades": [{"bar": res.trades[t].bar, "asset": res.trades[t].asset,
                        "price": res.trades[t].price, "qty": res.trades[t].qty,
                        "cost": res.trades[t].cost}
                       for t in range(res.n_trades)],
            "n_rebalances": res.n_rebalances,
            "n_liquidations": res.n_liquidations,
            "halted_bar": res.halted_bar,
            "final_cash": res.final_cash,
            "final_positions": _copy(res.final_positions, (n_assets,)),
        }
        for f in ("total_costs", "total_spread_cost", "total_slippage_cost",
                  "total_dividends", "total_borrow_cost",
                  "total_margin_interest", "total_cash_interest",
                  "total_traded_notional", "total_turnover", "avg_turnover"):
            out[f] = getattr(res, f)
        return out
    finally:
        _lib.quant_backtest_multi2_free(ctypes.byref(res))


def _check_py_n_threads(n_threads, fname):
    # Python strategy callbacks run under the GIL via ctypes and the
    # strategy objects are not guaranteed thread-safe, so the Python
    # sweep/walk-forward paths stay single-threaded.  The C library
    # has quant_param_sweep_mt / quant_walk_forward_mt for C callbacks
    # that are thread-safe; they are deliberately not used here.
    if int(n_threads) != 1:
        raise ValueError(
            f"{fname}: n_threads={n_threads} not supported from Python: "
            "strategy callbacks are Python callables (GIL, not "
            "guaranteed thread-safe), so this path is single-threaded. "
            "The C quant_param_sweep_mt/quant_walk_forward_mt exist for "
            "thread-safe C callbacks only.")


def param_sweep(bars, strategy_factory, params, n_threads=1, **kwargs):
    """Run backtest_multi2 per parameter; strategy_factory(param) returns
    a strategy callable. Returns list of dicts (param, sharpe, ann_return,
    max_drawdown, final_equity). Full-sample: overfitting risk, see
    walk_forward / deflated_sharpe.
    Single-threaded: Python strategy callbacks are not thread-safe
    (see _check_py_n_threads); n_threads must be 1."""
    _check_py_n_threads(n_threads, "param_sweep")
    if not _HAS_MULTI2:
        raise RuntimeError("libquant library lacks quant_param_sweep; rebuild")
    # Implemented via repeated backtest_multi2 for callback simplicity;
    # the C quant_param_sweep is used by walk_forward internally.
    ppy = kwargs.get("periods_per_year", 252)
    rows = []
    for p in params:
        r = backtest_multi2(bars, strategy_factory(p), **kwargs)
        eq = r["equity"]
        ret = np.diff(eq) / eq[:-1]
        mdd, _ = max_drawdown(eq)
        rows.append({"param": p, "sharpe": sharpe(ret, periods_per_year=ppy),
                     "ann_return": annualized_return(ret, ppy),
                     "max_drawdown": mdd, "final_equity": eq[-1]})
    return rows


def walk_forward(bars, strategy_factory, params, train_len, test_len,
                 step=None, n_threads=1, **kwargs):
    """Walk-forward: per fold pick best train-Sharpe param (selection on
    train window only), evaluate on the following test window, stitch
    OOS equity. strategy_factory(param) -> strategy; NOTE the strategy
    sees history truncated within each window (indices restart).
    Returns dict(best_param, train_sharpe, test_sharpe, oos_equity,
    oos_sharpe, oos_ann_return, oos_max_drawdown, mean_train_test_gap,
    deflated_sharpe).
    Single-threaded: Python strategy callbacks are not thread-safe
    (see _check_py_n_threads); n_threads must be 1."""
    _check_py_n_threads(n_threads, "walk_forward")
    if not _HAS_MULTI2:
        raise RuntimeError("libquant library lacks quant_walk_forward; rebuild")
    a = _bars3d(bars)
    n_bars, n_assets = a.shape[0], a.shape[1]
    cfg, _keep = _cfg2(n_assets, **kwargs)
    # One C callback dispatching on ctx = param index. The C engine calls
    # with bars pointer into the full array offset by window start; we
    # cannot recover the window offset from the pointer reliably, so the
    # strategy receives history reconstructed from the pointer offset
    # relative to the array base.
    base = a.ctypes.data
    bar_bytes = 5 * 8
    strategies = [strategy_factory(p) for p in params]
    errors = []

    def _cb(bars_ptr, i, na, cash, pos_ptr, equity, ctx, w_out):
        try:
            idx = ctx if ctx is not None else 0
            offset = (ctypes.cast(bars_ptr, ctypes.c_void_p).value - base) \
                // (bar_bytes * na)
            pos = np.ctypeslib.as_array(pos_ptr, shape=(na,)).copy()
            hist = a[offset:offset + i + 1].copy()
            w = np.asarray(strategies[idx](i, hist, cash, pos, equity),
                           dtype=np.float64).ravel()
            for j in range(na):
                w_out[j] = w[j]
        except Exception as exc:
            errors.append(exc)
            for j in range(na):
                w_out[j] = 0.0

    cb = _MultiStrategy(_cb)
    ctxs = (ctypes.c_void_p * len(params))(*range(len(params)))
    res = _WalkForwardResult()
    rc = _lib.quant_walk_forward(
        a.ctypes.data_as(ctypes.POINTER(_Bar)), n_bars, n_assets,
        ctypes.byref(cfg), cb, ctxs, len(params), int(train_len),
        int(test_len), int(step or 0), ctypes.byref(res))
    if errors:
        if rc == 0:
            _lib.quant_walk_forward_free(ctypes.byref(res))
        raise errors[0]
    if rc != 0:
        raise ValueError(f"quant_walk_forward failed (rc={rc})")
    try:
        nf = res.n_folds
        return {
            "best_param": [params[res.best_param[k]] for k in range(nf)],
            "train_sharpe": np.ctypeslib.as_array(
                res.train_sharpe, shape=(nf,)).copy(),
            "test_sharpe": np.ctypeslib.as_array(
                res.test_sharpe, shape=(nf,)).copy(),
            "oos_equity": np.ctypeslib.as_array(
                res.oos_equity, shape=(res.oos_len,)).copy(),
            "oos_sharpe": res.oos_sharpe,
            "oos_ann_return": res.oos_ann_return,
            "oos_max_drawdown": res.oos_max_drawdown,
            "mean_train_test_gap": res.mean_train_test_gap,
            "deflated_sharpe": res.deflated_sharpe,
        }
    finally:
        _lib.quant_walk_forward_free(ctypes.byref(res))


def deflated_sharpe(returns, n_trials=1, sharpe_var=0.0):
    """Simplified deflated Sharpe probability (Bailey & Lopez de Prado):
    P(true Sharpe > expected max under null across n_trials)."""
    a = _arr(returns)
    return _lib.quant_deflated_sharpe(_ptr(a), a.size, int(n_trials),
                                      sharpe_var)


def tearsheet(result, path, periods_per_year=252, rolling_window=63,
              bars_per_month=21, title="Backtest tearsheet"):
    """Render SVG tearsheet (equity, drawdown, rolling Sharpe, monthly
    returns diverging heatmap, exposure, log equity) via libplot.
    result: dict from backtest_multi2 (needs equity; weights/gross/net
    used for exposure). Requires the libquant_tearsheet shared library
    (built when sibling libplot present; override path with
    LIBQUANT_TEARSHEET_SO). Returns path."""
    try:
        lib, so = _load_shared_lib(
            "quant_tearsheet", "LIBQUANT_TEARSHEET_SO",
            extra_dirs=[Path(_lib_path).resolve().parent])
    except OSError as exc:
        raise RuntimeError(
            "tearsheet module not built; build with sibling libplot "
            "present: make libquant_tearsheet.<dll|so|dylib>") from exc
    lib.quant_tearsheet_svg.argtypes = [
        ctypes.c_char_p, _dp, _i, _dp, _i, _dp, _dp, _i, _i, _i,
        ctypes.c_char_p]
    lib.quant_tearsheet_svg.restype = _i
    eq = _arr(result["equity"])
    w = result.get("weights")
    n_assets = 0
    wptr = None
    if w is not None:
        w = np.ascontiguousarray(np.asarray(w, dtype=np.float64))
        n_assets = w.shape[1]
        wptr = _ptr(w)
    def _opt(x):
        if x is None:
            return None, None
        arr = _arr(x)
        return arr, _ptr(arr)
    g, gptr = _opt(result.get("gross"))
    n_, nptr = _opt(result.get("net"))
    rc = lib.quant_tearsheet_svg(
        str(path).encode(), _ptr(eq), eq.size, wptr, n_assets, gptr, nptr,
        int(periods_per_year), int(rolling_window), int(bars_per_month),
        title.encode() if title else None)
    if rc != 0:
        raise ValueError(f"tearsheet failed (rc={rc})")
    return str(path)


# ---------- Fourier pricing (COS / Carr-Madan / Lewis) ----------
class _FourierModel(ctypes.Structure):
    _fields_ = [("type", _i)] + [(n, _d) for n in (
        "sigma", "v0", "kappa", "theta", "xi", "rho",
        "lambda_", "mu_j", "sigma_j", "vg_nu", "vg_theta")]


class _FourierGreeks(ctypes.Structure):
    _fields_ = [(n, _d) for n in ("price", "delta", "gamma")]


_HAS_FOURIER = hasattr(_lib, "quant_cos_price")
if _HAS_FOURIER:
    _lib.quant_cf_log_return.argtypes = [
        ctypes.POINTER(_FourierModel), _d, _d, _d, _d, _d, _dp, _dp]
    _lib.quant_cf_log_return.restype = _i
    _lib.quant_cos_price.argtypes = [
        ctypes.POINTER(_FourierModel), _d, _d, _d, _d, _d, _i, _i, _d]
    _lib.quant_cos_price.restype = _d
    _lib.quant_cos_greeks.argtypes = [
        ctypes.POINTER(_FourierModel), _d, _d, _d, _d, _d, _i, _i, _d,
        ctypes.POINTER(_FourierGreeks)]
    _lib.quant_cos_greeks.restype = _i
    _lib.quant_carr_madan_call_curve.argtypes = [
        ctypes.POINTER(_FourierModel), _d, _d, _d, _d, _d, _i, _d, _dp, _dp]
    _lib.quant_carr_madan_call_curve.restype = _i
    _lib.quant_carr_madan_price.argtypes = [
        ctypes.POINTER(_FourierModel), _d, _d, _d, _d, _d, _i, _d, _i, _d]
    _lib.quant_carr_madan_price.restype = _d
    _lib.quant_lewis_price.argtypes = [
        ctypes.POINTER(_FourierModel), _d, _d, _d, _d, _d, _i, _d]
    _lib.quant_lewis_price.restype = _d


def fourier_model(kind, **params):
    """Build a Fourier model dict for cos_price/carr_madan/lewis.

    kind: "bs" (sigma), "heston" (v0,kappa,theta,xi,rho),
    "merton" (sigma,lambda_,mu_j,sigma_j), "vg" (sigma,nu,theta).
    """
    kinds = {"bs": 0, "heston": 1, "merton": 2, "vg": 3}
    if kind not in kinds:
        raise ValueError(f"unknown model {kind!r}")
    m = _FourierModel()
    m.type = kinds[kind]
    aliases = {"lambda": "lambda_", "nu": "vg_nu"}
    if kind == "vg" and "theta" in params:
        params = dict(params)
        params["vg_theta"] = params.pop("theta")
    for k, v in params.items():
        setattr(m, aliases.get(k, k), float(v))
    return m


def _check_fourier():
    if not _HAS_FOURIER:
        raise RuntimeError("libquant library built without Fourier module; rebuild")


def cf_log_return(model, T, u, r=0.0, q=0.0):
    """Characteristic function E[exp(i u ln(S_T/S))], u may be complex."""
    _check_fourier()
    re, im = _d(), _d()
    rc = _lib.quant_cf_log_return(ctypes.byref(model), T, r, q,
                                  complex(u).real, complex(u).imag,
                                  ctypes.byref(re), ctypes.byref(im))
    if rc != 0:
        raise ValueError("invalid model/inputs for CF")
    return complex(re.value, im.value)


def cos_price(model, S, K, T, r=0.0, q=0.0, is_call=True, n_terms=256, L=10.0):
    """COS method (Fang-Oosterlee) European price; recommended default."""
    _check_fourier()
    return _lib.quant_cos_price(ctypes.byref(model), S, K, T, r, q,
                                int(is_call), int(n_terms), float(L))


def cos_greeks(model, S, K, T, r=0.0, q=0.0, is_call=True, n_terms=256, L=10.0):
    """COS price/delta/gamma as a dict."""
    _check_fourier()
    g = _FourierGreeks()
    rc = _lib.quant_cos_greeks(ctypes.byref(model), S, K, T, r, q,
                               int(is_call), int(n_terms), float(L),
                               ctypes.byref(g))
    if rc != 0:
        raise ValueError("invalid model/inputs for COS greeks")
    return {"price": g.price, "delta": g.delta, "gamma": g.gamma}


def carr_madan_curve(model, S, T, r=0.0, q=0.0, alpha=1.5, n=16384, eta=0.25):
    """Whole call curve in one FFT: returns (strikes, calls) arrays."""
    _check_fourier()
    strikes = np.empty(n, dtype=np.float64)
    calls = np.empty(n, dtype=np.float64)
    rc = _lib.quant_carr_madan_call_curve(
        ctypes.byref(model), S, T, r, q, float(alpha), int(n), float(eta),
        _ptr(strikes), _ptr(calls))
    if rc != 0:
        raise ValueError("Carr-Madan curve failed (n must be power of two)")
    return strikes, calls


def carr_madan_price(model, S, K, T, r=0.0, q=0.0, is_call=True,
                     alpha=0.0, n=0, eta=0.0):
    """Single-strike Carr-Madan price (cubic interp on the FFT curve)."""
    _check_fourier()
    return _lib.quant_carr_madan_price(ctypes.byref(model), S, K, T, r, q,
                                       int(is_call), float(alpha), int(n),
                                       float(eta))


def lewis_price(model, S, K, T, r=0.0, q=0.0, is_call=True, u_max=0.0):
    """Lewis integral price (adaptive quadrature; the referee)."""
    _check_fourier()
    return _lib.quant_lewis_price(ctypes.byref(model), S, K, T, r, q,
                                  int(is_call), float(u_max))
