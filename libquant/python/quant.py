"""Python binding for libquant (ctypes).

Requires numpy (assumed available).  Loads ../libquant.so relative to this
file; override with the LIBQUANT_SO environment variable.  Research only:
paper/backtest use, no broker connection, no orders.

Quick start:
    import quant
    quant.bs_call(42, 40, 0.5, sigma=0.20, r=0.10)      # ~4.76
    quant.sharpe(daily_returns)                          # rf=0, 252/yr
    res = quant.backtest(bars, lambda i, hist, cash, pos: 10.0)
    res = quant.backtest_multi(bars3d, lambda i, hist, cash, pos, eq: [0.5, 0.5])
"""
import ctypes
import os
from pathlib import Path

import numpy as np

_lib_path = os.environ.get(
    "LIBQUANT_SO", str(Path(__file__).resolve().parent.parent / "libquant.so"))
_lib = ctypes.CDLL(_lib_path)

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
        raise RuntimeError("libquant.so lacks quant_backtest_multi; "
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
        def _copy(ptr, shape):
            return None if not ptr else np.ctypeslib.as_array(
                ptr, shape=shape).copy()
        return {
            "equity": _copy(res.equity, (n_bars,)),
            "cash": _copy(res.cash_hist, (n_bars,)),
            "weights": _copy(res.weights_hist, (n_bars, n_assets)),
            "positions": _copy(res.positions_hist, (n_bars, n_assets)),
            "trades": [{"bar": res.trades[t].bar, "asset": res.trades[t].asset,
                        "price": res.trades[t].price, "qty": res.trades[t].qty,
                        "cost": res.trades[t].cost}
                       for t in range(res.n_trades)],
            "n_rebalances": res.n_rebalances,
            "total_costs": res.total_costs,
            "total_traded_notional": res.total_traded_notional,
            "total_turnover": res.total_turnover,
            "avg_turnover": res.avg_turnover,
            "final_cash": res.final_cash,
            "final_positions": _copy(res.final_positions, (n_assets,)),
        }
    finally:
        _lib.quant_backtest_multi_free(ctypes.byref(res))
