import numpy as np
from scipy.stats import rankdata

from .funding import funding_factor
from .market import lag, ratio


def rank_score(x):
    """逐日截面排序，映射到 [-1, 1]。"""
    out = np.full(x.shape, np.nan)
    for row, dest in zip(x, out):
        ok = np.isfinite(row)
        if ok.sum() >= 2:
            dest[ok] = 2 * (rankdata(row[ok]) - 1) / (ok.sum() - 1) - 1
    return out


def reversal(m):
    """短期反转。"""
    return -m.ret


def momentum(m):
    """动量，跳过最近一天。"""
    return ratio(lag(m.close_pre, 1), lag(m.close_pre, 29)) - 1


def low_vol(m):
    """低波动。"""
    return -m.hourly_vol_30d


def carry(m):
    """资金费。"""
    return -np.round(funding_factor(m), 10)  # 去掉浮点末位误差，让相同的费率并列


def composite(m, factors=(reversal, momentum, carry, low_vol)):
    """池内排序后等权合成。"""
    scores = np.stack([rank_score(np.where(m.in_pool, f(m), np.nan)) for f in factors])
    count = np.isfinite(scores).sum(axis=0)
    mean = np.divide(np.nansum(scores, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)
    return rank_score(mean)
