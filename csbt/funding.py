import numpy as np

from .config import DAY

SIGNAL_DAYS = 7


def funding_factor(m):
    """逐币计算 [D-7天, D) 内每次实际结算费率的算术平均，无记录为 NaN。"""
    days = np.asarray(m.days, dtype=np.int64)
    result = np.full((len(days), len(m.symbols)), np.nan)
    columns = {name: j for j, name in enumerate(m.symbols)}
    # Market.window 保留预热期的事件。按原始毫秒查找，零点结算不进入当日信号。
    for group in m.funding.partition_by("symbol"):
        j = columns.get(group["symbol"][0])
        if j is None:
            continue
        events = group.sort("time_ms")
        time = events["time_ms"].to_numpy()
        rate = events["rate"].to_numpy()
        valid = np.isfinite(time) & np.isfinite(rate)
        time, rate = time[valid], rate[valid]
        left = np.searchsorted(time, days - SIGNAL_DAYS * DAY)
        right = np.searchsorted(time, days)
        total = np.r_[0.0, np.cumsum(rate, dtype=float)]
        np.divide(total[right] - total[left], right - left, out=result[:, j], where=right > left)
    return result


def settlement_pnl(weight, rates):
    """Settlement cash flow on fixed target notionals, including reset days."""
    if not np.isfinite(rates).all():
        raise ValueError("持仓期间存在非有限资金费")
    return -weight * rates
