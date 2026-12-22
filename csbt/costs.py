import numpy as np

from .config import CAPITAL


def impact(trade, sigma, adv):
    """平方根冲击成本，占本金的比例。trade 是成交额占本金的比例，adv 是日成交额（USDT）。"""
    share = np.divide(CAPITAL * trade, adv, out=np.zeros_like(trade), where=adv > 0)
    return np.nan_to_num(sigma) * trade * np.sqrt(share)
