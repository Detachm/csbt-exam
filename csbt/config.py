from datetime import datetime, timezone

HOUR = 3_600_000
DAY = 24 * HOUR


def ms(date):
    return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp() * 1000)


START = ms("2023-01-01")
STOP = ms("2026-05-01")  # 不含

CAPITAL = 1_000_000  # 固定本金，不复利
FEE = 5e-4  # 单边手续费
IMPACT = {"normal": 0.5, "conservative": 1.0}  # 冲击系数
CAP = 0.03  # 单币权重上限
BENCH = "BTCUSDT"
