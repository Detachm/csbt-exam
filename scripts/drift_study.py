"""同一底仓规则下的再平衡对照。"""

import polars as pl

from csbt.config import IMPACT, START, STOP
from csbt.ledger import simulate
from csbt.market import load
from csbt.portfolio import optimized_weights
from csbt.run import summarize
from strategies.final_optimized import plan


def main():
    full = load("data")
    m = full.window(START, STOP)
    keep = (full.days >= START) & (full.days < STOP)
    rows = []
    for rule, threshold, hour in [
        ("daily", None, None),
        ("noon", 0.03, 12),
        ("5%", 0.05, None),
        ("3%", 0.03, None),
    ]:
        if threshold is None:
            w, resets, events = optimized_weights(full), None, []
        else:
            w, resets, events = plan(full, "data", threshold, hour)
        book = simulate(m, w[keep], reset_prices=resets)
        row, _ = summarize(m.days, book, IMPACT["normal"])
        rows.append(
            dict(
                rule=rule,
                count=len(events),
                **{k: row[k] for k in ["annual", "max_drawdown", "turnover", "sharpe"]}
            )
        )
        print(rows[-1], flush=True)
    from pathlib import Path

    Path("out").mkdir(exist_ok=True)
    pl.DataFrame(rows).write_csv("out/drift.csv")


if __name__ == "__main__":
    main()
