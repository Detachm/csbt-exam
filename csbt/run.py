"""回测入口：python -m csbt.run --data data --strategy baseline --out out/baseline"""

import argparse
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from .config import FEE, IMPACT, START, STOP
from .ledger import simulate
from .market import load
from .stats import max_drawdown, newey_west_t, sharpe


def targets_of(name, m):
    w = np.asarray(importlib.import_module(f"strategies.{name}").targets(m), float)
    if w.shape != (len(m.days), len(m.symbols)) or not np.isfinite(w).all():
        raise ValueError("targets 必须返回 (天 × 币) 的有限数矩阵")
    return w


def summarize(day, book, y):
    total = {k: v.sum(axis=1) for k, v in book.items()}
    fee, impact = total["trade"] * FEE, total["impact"] * y
    net = total["price"] + total["funding"] - fee - impact
    year = np.array([datetime.fromtimestamp(t / 1000, timezone.utc).year for t in day])
    pct = lambda x: float(np.mean(x) * 36500)
    row = dict(
        sharpe=sharpe(net),
        nw_t=newey_west_t(net),
        annual=pct(net),
        vol=float(np.std(net, ddof=1) * np.sqrt(365) * 100),
        max_drawdown=max_drawdown(net) * 100,
        gross=pct(total["price"] + total["funding"]),
        price=pct(total["price"]),
        funding=pct(total["funding"]),
        fee=pct(fee),
        impact=pct(impact),
        turnover=float(total["trade"].mean() * 50),
    )
    row["sharpe_by_year"] = {int(k): sharpe(net[year == k]) for k in np.unique(year)}
    daily = pl.DataFrame(
        dict(
            day_ms=day,
            price=total["price"],
            funding=total["funding"],
            fee=fee,
            impact=impact,
            net=net,
        )
    )
    return row, daily


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--strategy", default="baseline")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = load(a.data)
    if m.days[-1] != STOP - 86400000:
        raise ValueError("数据终点与题面不符，请重新构建")
    resets = None
    if a.strategy == "final_optimized":
        from strategies.final_optimized import plan

        w, resets, events = plan(m, a.data)
        events.write_csv(a.out / "resets.csv")
    else:
        w = targets_of(a.strategy, m)
    keep = (m.days >= START) & (m.days < STOP)
    m = m.window(START, STOP)
    book = simulate(m, w[keep], reset_prices=resets)
    result = {}
    for name, y in IMPACT.items():
        result[name], daily = summarize(m.days, book, y)
        daily.write_csv(a.out / f"daily_{name}.csv")
        r = result[name]
        print(
            f"[{name}] 净夏普 {r['sharpe']:.2f}  t {r['nw_t']:.2f}  年化 {r['annual']:.1f}%  波动 {r['vol']:.1f}%  "
            f"回撤 {r['max_drawdown']:.1f}%  扣费前 {r['gross']:.1f}%  手续费 {r['fee']:.1f}%  冲击 {r['impact']:.1f}%  "
            f"日单边换手 {r['turnover']:.1f}%"
        )
        print("   分年夏普", {k: round(v, 2) for k, v in r["sharpe_by_year"].items()})
    i, j = np.nonzero(book["weight"])
    pl.DataFrame(
        dict(day_ms=m.days[i], symbol=m.symbols[j], weight=book["weight"][i, j])
    ).write_parquet(a.out / "weights.parquet")
    (a.out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
