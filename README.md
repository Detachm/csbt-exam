# 币安永续截面策略

用币安公开数据做一个日频截面多空策略。仓库里有一个简单的回测框架和一个基线策略，其中三个函数没有写。

## 任务

1. **数据**：从 <https://data.binance.vision> 获取 U 本位永续的 K 线和资金费，整理成下面的格式。
2. **实现**：补全 `csbt/funding.py`、`csbt/portfolio.py`、`csbt/ledger.py`，跑通基线。
3. **研究**：分析基线，做出你的改进，写一份 3 到 5 页的报告。

**进阶（选做）**：在日频组合上加入日内交易，择时或做 T 选一个。

## 约定

- 回测区间 2023-01-01 到 2026-04-30，不使用之后的数据。
- 每天 UTC 00:00 决策，按 00:05 到 01:00 的均价成交。
- 币池：上市满 30 天的加密币，按过去 30 天日成交额中位数取前 150，每天更新。
- 组合：美元中性、BTC β 中性，总敞口为 1，单币不超过 3%。

## 数据格式

`data/panel.parquet`，每天每个币一行：

| 列 | 含义 |
|---|---|
| `day_ms` | 决策日零点，UTC 毫秒 |
| `symbol` | 合约代码 |
| `close_pre` | 零点前的最后价格 |
| `quote_volume` | 前一天的 USDT 成交额 |
| `hourly_vol_30d` | 过去 30 天小时收益的标准差 |
| `exec_price` | 当天 00:05 到 01:00 的成交均价 |
| `in_pool` | 当天是否在币池里 |

`data/funding.parquet`，每次结算一行：`symbol`、`time_ms`、`rate`、`interval_hours`。

```bash
pip install -r requirements.txt
python -m csbt.run --data data --strategy baseline --out out
```

框架可以改，改了什么、为什么改，写在 PR 里。

## 提交

**截止时间：2026-12-25 24:00（北京时间）**

- Fork 后开发，数据、实现、研究各提一个 PR 到 `main`，进阶部分单独一个。
- 数据文件不进 git，放在你 fork 的 Release 里。
- 有问题开 Issue。
- 可以用 AI，但每一处都要能讲清楚。请独立完成，不要参考别人的 PR。
