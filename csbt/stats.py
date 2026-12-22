import numpy as np


def newey_west_t(x, lags=7):
    x = np.asarray(x, float)
    e = x - x.mean()
    n = len(x)
    var = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(var / n)) if var > 0 else float("nan")


def sharpe(x):
    s = np.std(x, ddof=1)
    return float(np.mean(x) / s * np.sqrt(365)) if s > 0 else float("nan")


def max_drawdown(x):
    curve = np.r_[0.0, np.cumsum(x)]
    return float((np.maximum.accumulate(curve) - curve).max())
