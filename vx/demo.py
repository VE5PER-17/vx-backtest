"""合成数据（示例与测试用）：几何布朗运动 + 波动状态切换，固定种子，与真实市场无关。

生成的文件格式与真实数据源相同（见 templates/sources_demo.yaml）：
  BTC / ETH / SOL / XRP：1H 与 4H（列 ts,o,h,l,c,vol,confirm；最后一根 confirm=0，用来测“丢掉未走完的 K 线”）+ 资金费（每 8 小时）
  BTC21 / ETH21：1m（列 ts_ms,o,h,l,c,vol），2024-05-01 → 2024-08-31，跨过 dev / val 边界；成本按 BTC / ETH 计
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_H = 3_600_000
_MIN = 60_000

# 币：(种子, 起始价, 年化波动基数, 1H 数据起点)
COINS = {
    "BTC": (11, 7_000.0, 0.45, "2019-12-16"),
    "ETH": (12, 130.0, 0.55, "2019-12-16"),
    "SOL": (13, 1.5, 0.75, "2020-09-01"),
    "XRP": (14, 0.2, 0.65, "2019-12-16"),
}
ALIASES = {"BTC21": ("BTC", 21, 60_000.0), "ETH21": ("ETH", 22, 3_000.0)}
END_1H = "2026-12-01"
M1_START, M1_END = "2024-05-01", "2024-09-01"


def _ms(day: str) -> int:
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def _path(rng, n_steps: int, p0: float, vol_year: float, steps_per_year: float) -> np.ndarray:
    """对数价格路径：波动率在 0.6×/1×/1.6× 三个状态之间按马尔可夫链切换（平均每 ~2 周换一次）。"""
    regimes = np.array([0.6, 1.0, 1.6])
    switch_p = 1.0 / (14 * 24 * 60)        # 按分钟步长计
    switches = rng.random(n_steps) < switch_p * (525_600 / steps_per_year)
    state = np.cumsum(switches) % 3
    sig = vol_year * regimes[rng.permutation(3)][state] / np.sqrt(steps_per_year)
    ret = rng.standard_normal(n_steps) * sig - 0.5 * sig ** 2
    return p0 * np.exp(np.cumsum(ret))


def _bars(rng, start_ms: int, end_ms: int, bar_ms: int, sub: int, p0: float, vol_year: float):
    """先生成细粒度路径，再聚合成 bar_ms 的 OHLC（每根 sub 个子步）。"""
    n = (end_ms - start_ms) // bar_ms
    steps_per_year = 365 * 24 * 3_600_000 / (bar_ms / sub)
    px = _path(rng, n * sub, p0, vol_year, steps_per_year).reshape(n, sub)
    o = np.concatenate([[p0], px[:-1, -1]])
    h = np.maximum(px.max(axis=1), o)
    lo = np.minimum(px.min(axis=1), o)
    c = px[:, -1]
    vol = np.round(rng.lognormal(10, 0.6, n) * (1 + np.abs(np.log(c / o)) * 50), 2)
    ts = start_ms + np.arange(n, dtype=np.int64) * bar_ms
    return ts, o, h, lo, c, vol


def _resample(ts, o, h, lo, c, vol, k: int):
    n = (len(ts) // k) * k
    sl = slice(0, n)
    r = lambda a: a[sl].reshape(-1, k)      # noqa: E731
    return (ts[sl][::k], r(o)[:, 0], r(h).max(axis=1), r(lo).min(axis=1), r(c)[:, -1], r(vol).sum(axis=1))


def _write_ohlc(path: Path, ts, o, h, lo, c, vol, *, ts_col: str, confirm: bool) -> None:
    import pandas as pd

    df = pd.DataFrame({ts_col: ts, "o": o, "h": h, "l": lo, "c": c, "vol": vol})
    for k in ("o", "h", "l", "c"):
        df[k] = df[k].round(6)
    if confirm:
        df["confirm"] = 1
        df.loc[df.index[-1], "confirm"] = 0          # 最后一根未走完
    df.to_csv(path, index=False, compression="gzip" if path.suffix == ".gz" else None)


def make_demo_data(dest) -> dict:
    """在 dest 下写出全部合成数据，返回 {文件名: 行数}。同样的参数永远生成同样的文件。"""
    import pandas as pd

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for sym, (seed, p0, vol, start) in COINS.items():
        rng = np.random.default_rng(seed)
        ts, o, h, lo, c, v = _bars(rng, _ms(start), _ms(END_1H), _H, 60, p0, vol)
        _write_ohlc(dest / f"{sym}_1H.csv", ts, o, h, lo, c, v, ts_col="ts", confirm=True)
        h4 = _resample(ts, o, h, lo, c, v, 4)
        _write_ohlc(dest / f"{sym}_4H.csv", *h4, ts_col="ts", confirm=True)
        f_ts = np.arange(_ms(start), _ms(END_1H), 8 * _H, dtype=np.int64)
        rate = np.round(0.0001 + 0.00015 * np.sin(np.arange(len(f_ts)) / 90.0)
                        + rng.normal(0, 0.00005, len(f_ts)), 8)
        pd.DataFrame({"ts": f_ts, "rate": rate, "source": "synthetic"}).to_csv(dest / f"{sym}_funding.csv",
                                                                               index=False)
        out[f"{sym}_1H.csv"] = len(ts)
    for alias, (_base, seed, p0) in ALIASES.items():
        rng = np.random.default_rng(seed)
        bars = _bars(rng, _ms(M1_START), _ms(M1_END), _MIN, 6, p0, 0.7)
        _write_ohlc(dest / f"{alias}_1m.csv.gz", *bars, ts_col="ts_ms", confirm=False)
        out[f"{alias}_1m.csv.gz"] = len(bars[0])
    return out
