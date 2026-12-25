# 主策略与日内再平衡

合入数据、实现和进阶代码后，解压 Release 至项目根目录，确保 `data/` 下同时有 `panel.parquet`、`funding.parquet` 和 `drift.npz`。若从源构建，先按 DATA.md 运行 `python -m scripts.build_data`，保留月档缓存，再运行 `python -m scripts.build_drift`。

```bash
python -m scripts.validate_data
python -m csbt.run --data data --strategy baseline --out out/baseline
python -m csbt.run --data data --strategy final_optimized --out out/final
python -m scripts.drift_study
python -m unittest discover -s tests -v
```

`csbt.run` 保留原来的日频入口，并为主策略额外传入盘中成交价。`csbt.portfolio.optimized_weights` 按反转、动量、资金费、低波动分别给 1%、42%、24%、33%。先保留排名不低于第 55 名的有效旧仓，再用前 42 名补足，最多 50 币。成本跟踪系数为 80，相关性惩罚系数为 0.5，空头风险预算为 0.003。

`strategies.final_optimized.plan` 读取按日期、整点和流动性排名排列的日内数据。`close` 与 `volume` 是整点前一根完整五分钟线的收盘价和 USDT 成交额，`vwap` 是整点后第 5 至 10 分钟的成交均价。02 至 23 点按 UTC 检查，全篮有成交且名义偏离绝对值之和首次达到固定本金 3% 时重置，每日最多一次。若成交价不全则整篮取消。阈值作用于全篮，单币 3% 上限独立执行。额外反转交易只作为报告中的对照。

`csbt.ledger.simulate` 按重置前后合约数量分段计算价格损益，两笔交易分别计算冲击，手续费按成交总额收取。资金费沿用固定目标名义近似，由 `csbt.funding` 处理。次日零点按重置后的合约数量估算调仓前仓位。末日只平仓。

`out/final/resets.csv` 记录触发时刻、观察偏离和实际成交比例。`out/drift.csv` 比较相同底仓规则下的日频、正午、5% 与 3% 方案，年化、最大回撤、换手均以百分数表示。所有对照使用同一研究区间。
