import warnings

import numpy as np

from .costs import impact
from .funding import settlement_pnl


def simulate(m, targets, *, reset_prices=None):
    """按固定本金逐日调仓。第 t 行记录 t 日交易及随后至 t+1 的持有损益。

    返回 weight、trade、price、funding、impact 五个 (天 × 币) 矩阵，
    单位均为占本金的比例。末日只平仓，手续费和冲击系数留给 run.summarize。
    """
    targets = np.asarray(targets, float)
    if targets.ndim != 2 or targets.shape != m.mark.shape or not np.isfinite(targets).all():
        raise ValueError("目标权重必须是与 mark 同形状的有限数矩阵")
    if reset_prices is not None and reset_prices.shape != targets.shape:
        raise ValueError("重置成交矩阵维度错误")
    mid = np.zeros_like(targets)
    weight, trade, price, funding = (np.zeros_like(targets) for _ in range(4))
    days, symbols = targets.shape
    before = np.zeros(symbols)
    forced = 0
    for t in range(days):
        final = t == days - 1
        # 临时无法成交时保留原合约数量。已离池且无成交价的旧仓视为
        # 停止交易，按可用 mark 近似结算，避免旧仓跨越退市及重新上市。
        can_trade = m.can_trade[t]
        settle = ~can_trade & (before != 0) & (~m.in_pool[t] | final)
        forced += np.count_nonzero(settle)
        after = weight[t]
        if not final:
            after[:] = np.where(can_trade, targets[t], before)
            after[settle] = 0.0
        trade[t] = np.abs(after - before)
        if final:
            break

        held = after != 0
        p0, p1 = m.mark[t, held], m.mark[t + 1, held]
        if not (np.all(np.isfinite(p0) & (p0 > 0)) and np.all(np.isfinite(p1) & (p1 > 0))):
            raise ValueError(f"第 {t} 行的持仓缺少有效估值")
        price[t, held] = after[held] * (p1 / p0 - 1.0)
        funding[t, held] = settlement_pnl(after[held], m.hold_funding[t, held])
        # 期间合约数量不变，次日调仓前名义价值随价格漂移。
        before = after + price[t]
        if reset_prices is not None and np.isfinite(reset_prices[t]).any():
            px = reset_prices[t, held]
            if not np.array_equal(after, targets[t]) or not (np.isfinite(px) & (px > 0)).all():
                raise ValueError("重置必须覆盖实际持有的整篮仓位")
            # Restore the same target notional at px. The next trade starts from
            # the restored quantity, not from the sum of both periods' PnL.
            mid[t, held] = abs(after[held] * (px / p0 - 1))
            price[t, held] = after[held] * (px / p0 - 1) + after[held] * (p1 / px - 1)
            before[held] = after[held] * (p1 / px)

    if not np.isfinite(funding).all():
        raise ValueError("持仓期间存在非有限资金费")
    # costs.impact 对缺失输入默认返回零，不能让真实交易因此免收冲击成本。
    invalid_cost = (
        ~np.isfinite(m.cost_adv)
        | (m.cost_adv <= 0)
        | ~np.isfinite(m.cost_sigma)
        | (m.cost_sigma < 0)
    )
    if np.any(((trade + mid) > 0) & invalid_cost):
        raise ValueError("有成交的币种缺少有效成交额或波动率")
    if forced:
        warnings.warn(
            f"{forced} 笔离池或末日持仓无成交价，按 mark 估算平仓并计入成本",
            RuntimeWarning,
            stacklevel=2,
        )
    return dict(
        weight=weight,
        trade=trade + mid,
        price=price,
        funding=funding,
        impact=impact(trade, m.cost_sigma, m.cost_adv) + impact(mid, m.cost_sigma, m.cost_adv),
    )
