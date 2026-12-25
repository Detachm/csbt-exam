from dataclasses import dataclass

import numpy as np
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    least_squares,
    linprog,
    milp,
    minimize,
)

from csbt.config import CAPITAL, DAY, FEE, START, STOP
from csbt.factors import carry, composite, low_vol, momentum, reversal
from csbt.market import ratio

from .config import CAP
from .factors import rank_score


def _capped_weights(raw, beta, cap, unit=1.0):
    """在可行组合中最小化对原始权重的绝对偏差之和，允许个别币更换方向。"""
    raw, cap = raw * unit, cap * unit
    n = len(raw)
    # 变量依次为多头金额 L、空头金额 S、方向 z 和偏差 d。
    # z 为二元变量，避免同一币同时占用多空额度而虚增总敞口。
    eye = np.eye(n)
    zero = np.zeros_like(eye)
    limits = np.block(
        [
            [eye, zero, -cap * eye, zero],  # L <= cap*z
            [zero, eye, cap * eye, zero],  # S <= cap*(1-z)
            [eye, -eye, zero, -eye],  # L-S-raw <= d
            [-eye, eye, zero, -eye],  # raw-L+S <= d
        ]
    )
    exposure = np.zeros((3, 4 * n))
    exposure[0, :n] = 1
    exposure[1, n : 2 * n] = 1
    exposure[2, : 2 * n] = np.r_[beta, -beta]
    rhs = [0.5 * unit, 0.5 * unit, 0.0]
    solution = milp(
        c=np.repeat([0.0, 0.0, 0.0, 1.0], n),
        integrality=np.repeat([0, 0, 1, 0], n),
        bounds=Bounds(0.0, np.repeat([cap, cap, 1.0, np.inf], n)),
        constraints=[
            LinearConstraint(exposure, rhs, rhs),
            LinearConstraint(limits, -np.inf, np.r_[np.zeros(n), np.full(n, cap), raw, -raw]),
        ],
    )
    if not solution.success:
        raise ValueError(f"无法构建满足敞口约束的组合: {solution.message}")
    return (solution.x[:n] - solution.x[n : 2 * n]) / unit


def _fixed_sign_weights(raw, beta, cap):
    """固定中性化后的方向，用线性规划最小化权重绝对偏差。不可行时返回 None。"""
    n = len(raw)
    side = np.where(raw >= 0, 1.0, -1.0)
    # 变量为持仓绝对值及其相对原始持仓绝对值的偏差上界。
    eq = np.zeros((3, 2 * n))
    eq[:, :n] = np.vstack((side > 0, side < 0, beta * side))
    eye = np.eye(n)
    result = linprog(
        np.repeat([0.0, 1.0], n),
        A_ub=np.block([[eye, -eye], [-eye, -eye]]),
        b_ub=np.r_[abs(raw), -abs(raw)],
        A_eq=eq,
        b_eq=[0.5, 0.5, 0.0],
        bounds=[(0.0, cap)] * n + [(0.0, None)] * n,
        options={"primal_feasibility_tolerance": 1e-9},
    )
    if result.status == 2:
        return None
    if not result.success:
        raise ArithmeticError(result.message)
    return side * result.x[:n]


def neutral_weights(score, beta, cap=CAP, *, prefer_fixed_sign=False):
    """去除截面得分的截距和 BTC β 暴露，再按总敞口归一化并处理权重上限。"""
    score, beta = np.asarray(score, float), np.asarray(beta, float)
    if score.ndim != 1 or beta.shape != score.shape or not np.isfinite(cap) or cap <= 0:
        raise ValueError("score 和 beta 必须是等长向量，cap 必须为正有限数")
    valid = np.isfinite(score) & np.isfinite(beta)
    if (valid.sum() // 2) * cap < 0.5 - 1e-12:
        raise ValueError("有效币种不足，无法在单币上限内构建多空各 50% 的组合")

    x = score[valid]
    b = beta[valid] - beta[valid].mean()
    residual = x - x.mean()
    # 所有 β 相同时，美元中性已保证 β 中性。
    if np.ptp(b) > 0:
        b /= np.max(np.abs(b))
        residual -= b * ((b @ residual) / (b @ b))
    else:
        b.fill(0.0)
    gross = np.abs(residual).sum()
    if gross <= 1e-12 * max(1.0, np.abs(x).sum()):
        raise ValueError("中性化后没有可用于分配仓位的截面信号")
    w = residual / gross

    def feasible(x):
        return (
            np.isfinite(x).all()
            and abs(x.sum()) <= 1e-8
            and abs(x @ beta[valid]) <= 1e-8
            and abs(np.abs(x).sum() - 1) <= 1e-8
            and np.max(np.abs(x)) <= cap + 1e-8
        )

    if np.max(np.abs(w)) > cap:
        raw = w
        w = _fixed_sign_weights(raw, b, cap) if prefer_fixed_sign else None
        if w is None or not feasible(w):
            w = _capped_weights(raw, b, cap)
        if not feasible(w):
            # 求解器绝对容差可能大于敞口容差。改用基点为单位求解相同问题。
            w = _capped_weights(raw, b, cap, unit=10000.0)
    if not feasible(w):
        raise ArithmeticError("组合未通过敞口检查")
    result = np.zeros_like(score)
    result[valid] = w
    return result


@dataclass(frozen=True)
class Policy:
    signal: str = "slow"
    entry: int = 50
    exit: int = 50
    risk: float = 3.0
    impact: float = 0.5
    fee: float = FEE
    lookback: int = 365
    horizon: int = 1
    tracking: bool = False
    vol_power: float = 0.0
    vol_cap: float = 0.0
    short_only: bool = False
    lock_sides: bool = False
    flip_penalty: float = 0.0
    correlation_power: float = 0.0


FACTORS = {
    "slow": (momentum, carry, low_vol),
    "four": (reversal, momentum, carry, low_vol),
    "momentum": (momentum,),
}


def universe(m):
    # Rank all members before filtering on risk data. Columns already sorted by symbol.
    adv = np.where(m.in_pool & np.isfinite(m.adv) & (m.adv > 0), m.adv, -np.inf)
    order = np.argsort(-adv, kind="stable", axis=1)
    ranks = np.argsort(order, axis=1) + 1
    ranks[~np.isfinite(adv)] = 10000
    return ranks


def candidates(rank, valid, held, p):
    # Incumbents survive to exit rank. Fill vacancies only up to entry rank.
    keep = valid & held & (rank <= p.exit)
    new = valid & ~keep & (rank <= p.entry)
    idx = np.flatnonzero(keep | new)
    return idx[np.argsort(rank[idx] + 1000 * new[idx])[:50]]


def residual(x, beta):
    b = beta - beta.mean()
    return x - x.mean() - b * ((b @ x) / max(b @ b, 1e-18))


def calibrate(m, rank, signal, *, tracking=False):
    """Daily cross-sectional slopes conditional on intercept and BTC beta."""
    score = composite(m, factors=FACTORS[signal])
    valid = np.isfinite(score) & np.isfinite(m.beta) & np.isfinite(m.sigma) & (m.close_pre > 0)
    if tracking:
        return score, valid, None
    forward = ratio(m.mark[1:], m.mark[:-1]) - 1 - m.hold_funding[:-1]
    slopes = np.full(len(m.days), np.nan)
    for t, ret in enumerate(forward):
        j = valid[t] & (rank[t] <= 50) & np.isfinite(ret)
        if j.sum() >= 34:
            x = residual(score[t, j], m.beta[t, j])
            if x @ x > 1e-10:
                slopes[t] = (x @ ret[j]) / (x @ x)
    return score, valid, slopes


def forecast(slopes, t, window):
    # D-1 return ends D 01:00, not known yet. Most recent completed label is D-2.
    past = slopes[max(0, t - 1 - window) : max(0, t - 1)]
    known = past[np.isfinite(past)]
    return max(0.0, known.mean()) if len(known) >= 20 else 0.0


def directions(priority, beta, before=None, lock=False):
    """Assign each coin to one side. Check overlap of achievable side betas."""
    order = np.argsort(priority, kind="stable")
    side = np.ones(len(order))
    side[order[: len(order) // 2]] = -1.0
    if lock and before is not None:
        held = np.abs(before) > 1e-10
        locked = np.sign(before[held]).astype(float)
        side[held] = locked
        nshort = len(side) // 2 - np.count_nonzero(side[held] < 0)
        free = np.flatnonzero(~held)
        free = free[np.argsort(priority[free], kind="stable")]
        side[free] = 1.0
        side[free[: max(nshort, 0)]] = -1.0

    def bounds(b):
        b = np.sort(b)
        amounts = np.clip(0.5 - CAP * np.arange(len(b)), 0, CAP)
        return amounts @ b, amounts @ b[::-1]

    a, b = bounds(beta[side > 0])
    c, d = bounds(beta[side < 0])
    if max(a, c) > min(b, d) + 1e-12:
        # Interleave nearby betas, giving the higher score of each pair the long side.
        pairs = np.argsort(beta, kind="stable")[: len(side) // 2 * 2].reshape(-1, 2)
        side[:] = 1.0
        side[pairs[np.arange(len(pairs)), np.argmin(priority[pairs], axis=1)]] = -1.0
        return side, True
    return side, False


def risk_limits(beta, sigma, side, p, budget=None):
    """Tighten caps using ex ante daily volatility. Relax only for feasibility."""
    if not p.vol_cap:
        return CAP
    cap_budget = p.vol_cap if budget is None else budget
    cap = np.minimum(CAP, cap_budget / sigma)
    if p.short_only:
        cap = np.where(side < 0, cap, CAP)
    for step in (0.0, 0.25, 0.5, 0.75):
        limits = cap + step * (CAP - cap)
        lower, upper = [], []
        for sign in (1, -1):
            j = np.flatnonzero(side == sign)
            if limits[j].sum() < 0.500001:
                break
            order = j[np.argsort(beta[j])]
            for idx, bound in [(order, lower), (order[::-1], upper)]:
                room = limits[idx]
                amount = np.clip(0.5 - np.r_[0.0, np.cumsum(room)[:-1]], 0.0, room)
                bound.append(amount @ beta[idx])
        if len(lower) == 2 and max(lower) + 1e-7 < min(upper):
            return limits
    return CAP


def solve(alpha, beta, sigma, adv, before, priority, p, budget=None):
    """Exact separable convex sizing conditional on a heuristic side assignment.

    Solve the three-dimensional dual. For a signed position magnitude x, prior
    magnitude h and d=x-h, stationarity outside the no-trade band gives
    2*r*|d| + 1.5*c*sqrt(|d|) = |adjusted alpha - 2*r*h| - fee.
    """
    if len(alpha) < 34 or p.risk <= 0 or np.any(sigma <= 0):
        raise ValueError("Insufficient names or non-positive diagonal risk")
    side, repaired = directions(priority, beta, before, p.lock_sides)
    limits = risk_limits(beta, sigma, side, p, budget)
    b = (beta - beta.mean()) / max(beta.std(), 1e-8)
    A = np.vstack((side > 0, side < 0, b * side))
    rhs = np.array([0.5, 0.5, 0.0])
    h = before * side
    # Express the objective in bp for numerical conditioning.
    a = 1e4 * p.horizon * alpha * side
    r = 1e4 * p.horizon * p.risk * sigma**2
    c = 1e4 * p.impact * sigma * np.sqrt(CAPITAL / adv)
    f = 1e4 * p.fee

    def allocation(y):
        v = a - y @ A - 2 * r * h
        u = np.maximum(abs(v) - f, 0.0)
        den = 1.5 * c + np.sqrt((1.5 * c) ** 2 + 8 * r * u)
        z = 2 * u / np.maximum(den, 1e-30)
        return np.clip(h + np.sign(v) * z**2, 0.0, limits)

    def dual(y):
        x = allocation(y)
        q = abs(x - h)
        gap = rhs - A @ x
        return (a - r * x) @ x - (f + c * np.sqrt(q)) @ q + y @ gap, gap

    result = minimize(dual, np.zeros(3), jac=True, method="BFGS", options={"gtol": 1e-10})
    y = result.x
    if np.max(abs(dual(y)[1])) > 1e-10:
        refined = least_squares(lambda v: dual(v)[1], y, gtol=1e-14, ftol=1e-14, xtol=1e-14)
        y = refined.x
    w = allocation(y) * side
    if not (
        abs(w.sum()) <= 1e-8
        and abs(w @ beta) <= 1e-8
        and abs(abs(w).sum() - 1) <= 1e-8
        and np.max(abs(w)) <= CAP + 1e-10
    ):
        raise ArithmeticError(f"Failed exposure check: {dual(y)[1]}")
    return w, repaired


def build(m, rank, features, p, stop=STOP, previous_fill=None):
    score, valid, slopes = features[:3]
    risk_sigma = features[3] if len(features) > 3 else m.sigma
    risk_budget = features[4] if len(features) > 4 else None
    out = np.zeros_like(score)
    audit = []
    for t in np.flatnonzero((m.days >= START) & (m.days < min(stop, STOP) - DAY)):
        old = out[t - 1]
        j = candidates(rank[t], valid[t], abs(old) > 1e-10, p)
        beta, sigma, adv = m.beta[t, j], risk_sigma[t, j], m.adv[t, j]
        budget = risk_budget[t, j] if risk_budget is not None else None
        # Midnight valuation of yesterday's filled quantity. Never use today's VWAP here.
        before = np.zeros(len(j))
        held = old[j] != 0
        k = j[held]
        last = m.mark[t - 1] if previous_fill is None or not t else previous_fill(t - 1, old)
        before[held] = old[k] * m.close_pre[t, k] / last[k]
        slope = None if p.tracking else forecast(slopes, t, p.lookback)
        signal = residual(score[t, j], beta)
        if p.tracking:
            # Expanding -risk * sum(sigma**2 * (w-reference)**2) yields the
            # same quadratic term and this linear coefficient, up to a constant.
            tilt = signal / (sigma**p.vol_power) if p.vol_power else signal
            ref = tilt / max(np.sum(abs(tilt)), 1e-12)
            alpha = 2 * p.risk * sigma**2 * ref
            priority = signal - p.flip_penalty * np.sign(before)
        else:
            alpha = slope * signal
            # Direction heuristic: marginal cost of closing an existing position.
            drag = p.fee + 1.5 * p.impact * sigma * np.sqrt(CAPITAL * abs(before) / adv)
            priority = p.horizon * alpha + np.sign(before) * drag + 1e-12 * signal
        try:
            w, repaired = solve(alpha, beta, sigma, adv, before, priority, p, budget)
        except (ArithmeticError, ValueError) as e:
            raise ArithmeticError(f"{p} day {m.days[t]}: {e}") from e
        out[t, j] = w
        audit.append((m.days[t], slope, len(j), int((abs(w) > 1e-10).sum()), repaired))
    return out, audit


def weighted(scores, weights):
    w = np.asarray(weights, float)[:, None, None]
    denom = (w * np.isfinite(scores)).sum(0)
    avg = np.divide(
        np.nansum(scores * w, axis=0), denom, out=np.full_like(scores[0], np.nan), where=denom > 0
    )
    return rank_score(avg)


def crowd_risk(m, power=0.5, window=60):
    out = np.array(m.sigma, copy=True)
    for t in range(window, len(m.days)):
        j = np.flatnonzero(m.in_pool[t] & np.isfinite(m.sigma[t]) & (m.sigma[t] > 0))
        if len(j) < 34:
            continue
        x = np.nan_to_num(m.ret[t - window : t, j])
        c = np.nan_to_num(np.corrcoef(x, rowvar=False))
        pos = np.maximum(c - np.eye(len(j)), 0)
        avg = pos.sum(1) / np.maximum((pos > 0).sum(1), 1)
        out[t, j] = m.sigma[t, j] * (1 + power * avg)
    return out


def optimized_weights(m, previous_fill=None, power=0.5):
    """Daily 42/55 selection with turnover costs and a short risk budget."""
    scores = np.stack([rank_score(np.where(m.in_pool, f(m), np.nan)) for f in FACTORS["four"]])
    score = weighted(scores, (1, 42, 24, 33))
    valid = m.in_pool & np.isfinite(score + m.beta + m.sigma) & (m.close_pre > 0)
    policy = Policy(entry=42, exit=55, risk=80.0, tracking=True, vol_cap=0.003, short_only=True)
    risk = crowd_risk(m, power) if power else m.sigma
    return build(m, universe(m), (score, valid, None, risk), policy, previous_fill=previous_fill)[0]
