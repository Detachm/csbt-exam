"""基线：四因子等权，每日调仓。"""
import numpy as np

from csbt.config import START
from csbt.factors import composite
from csbt.portfolio import neutral_weights


def targets(m):
    """返回 (天 × 币) 目标权重。"""
    score = composite(m)
    score = np.where(m.in_pool & (m.adv > 0) & np.isfinite(m.sigma), score, np.nan)
    out = np.zeros(score.shape)
    for i in np.flatnonzero(m.days >= START):
        out[i] = neutral_weights(score[i], m.beta[i])
    return out
