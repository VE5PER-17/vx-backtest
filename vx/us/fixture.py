"""合成美股数据（测试与示例用）。只写到调用方给的目录，绝不写真实数据目录。

按 docs/US_DATA.md 的 clean/ 格式生成：calendar、bars_1m_rth/{SYM}.parquet（含 filled 补格）、
daily/{SYM}.parquet、universe_monthly.parquet、costs/spread_monthly.parquet。

覆盖的边界情况（每一项都对应测试）：
  AAA  流动性最好（rank 1），偶有陈旧分钟（filled）
  BBB  2020-08-31 做 2:1 拆股（raw_factor = 2 → 1）
  CCC  2019-06-28 退市（最后交易日后无数据，股票池也停止）
  DDD  2018-03-01 才上市；约 25% 分钟无成交（filled），rank 800
  EEE  2021-03-15 上午 10:00–10:30 停牌（30 分钟全部 filled），10:30 跳空 +3%；2024-05 价差缺失（测回退）
  FFF  rank 2000（超过 1500，永不进入股票池，测门控）
  夏令时（America/New_York 本地构造时间，UTC 自动正确）、半日市（13:00 收盘，210 分钟）、节假日。
价格为确定性随机游走（numpy default_rng(seed)），与真实市场无关，只为结构正确。
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

NY = ZoneInfo("America/New_York")
UTC = dt.timezone.utc
START = dt.date(2016, 1, 4)
END = dt.date(2026, 12, 31)
DEFAULT_SEED = 7

SYMBOLS = {
    # sym: (list_date, delist_date or None, rank_by_year_fn, base_price, p_filled, spread_bp)
    "AAA": dict(first=START, last=None, rank=1, price=100.0, p_filled=0.02, spread=1.0, vol=0.0008, div_yield=0.01),
    "BBB": dict(first=START, last=None, rank=40, price=60.0, p_filled=0.05, spread=2.0, vol=0.0010, split=dt.date(2020, 8, 31)),
    "CCC": dict(first=START, last=dt.date(2019, 6, 28), rank=300, price=25.0, p_filled=0.08, spread=3.0, vol=0.0012),
    "DDD": dict(first=dt.date(2018, 3, 1), last=None, rank=800, price=12.0, p_filled=0.25, spread=8.0, vol=0.0015),
    "EEE": dict(first=START, last=None, rank=1200, price=40.0, p_filled=0.05, spread=15.0, vol=0.0012,
                halt=(dt.date(2021, 3, 15), 30, 60), spread_missing_month=(2024, 5)),
    "FFF": dict(first=dt.date(2025, 1, 2), last=None, rank=2000, price=8.0, p_filled=0.10, spread=30.0, vol=0.0018),
}


def _holidays(y: int) -> set:
    """近似 NYSE 节假日（合成日历用；不追求逐年精确，已在报告中注明）。"""
    out = set()

    def nth_weekday(month, weekday, n):
        d = dt.date(y, month, 1)
        while d.weekday() != weekday:
            d += dt.timedelta(days=1)
        return d + dt.timedelta(days=7 * (n - 1))

    def last_weekday(month, weekday):
        d = dt.date(y, month + 1, 1) - dt.timedelta(days=1) if month < 12 else dt.date(y, 12, 31)
        while d.weekday() != weekday:
            d -= dt.timedelta(days=1)
        return d

    def observed(d):
        if d.weekday() == 5:
            return d - dt.timedelta(days=1)
        if d.weekday() == 6:
            return d + dt.timedelta(days=1)
        return d

    out.add(observed(dt.date(y, 1, 1)))
    out.add(nth_weekday(1, 0, 3))   # MLK
    out.add(nth_weekday(2, 0, 3))   # Presidents
    out.add(last_weekday(5, 0))     # Memorial
    if y >= 2022:
        out.add(observed(dt.date(y, 6, 19)))
    out.add(observed(dt.date(y, 7, 4)))
    out.add(nth_weekday(9, 0, 1))   # Labor
    out.add(nth_weekday(11, 3, 4))  # Thanksgiving
    out.add(observed(dt.date(y, 12, 25)))
    return out


def trading_calendar(start=START, end=END):
    """返回 [(date, open_utc_ms, close_utc_ms, n_rth, half_day)]。"""
    rows = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            hol = _holidays(d.year)
            if d not in hol:
                half = (d.month == 7 and d.day == 3) or \
                       (d.month == 11 and d.weekday() == 4 and 22 <= d.day <= 28) or \
                       (d.month == 12 and d.day == 24)
                close_h = 13 if half else 16
                o = dt.datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY).astimezone(UTC)
                c = dt.datetime(d.year, d.month, d.day, close_h, 0, tzinfo=NY).astimezone(UTC)
                n = int((c - o).total_seconds() // 60)
                rows.append((d, int(o.timestamp() * 1000), int(c.timestamp() * 1000), n, half))
        d += dt.timedelta(days=1)
    return rows


def _ym(d: dt.date) -> int:
    return d.year * 100 + d.month


def extra_specs(n: int, seed: int = DEFAULT_SEED) -> dict:
    """额外的合成股票（只生成日线 / 股票池 / 价差，不写 1 分钟文件），用于截面（组合）研究。"""
    rng = np.random.default_rng(seed + 1)
    out = {}
    for i in range(n):
        out[f"D{i:02d}"] = dict(first=START, last=None, rank=int(rng.integers(50, 1400)),
                                price=float(rng.uniform(10, 150)), p_filled=0.02,
                                spread=float(rng.uniform(2, 20)), vol=0.001, daily_only=True)
    return out


def make_fixture(root, *, seed: int = DEFAULT_SEED, symbols=None, start=START, end=END,
                 extra_daily: int = 0) -> dict:
    """写入合成数据到 root/clean/。返回统计字典（行数、文件路径）。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    clean = root / "clean"
    (clean / "bars_1m_rth").mkdir(parents=True, exist_ok=True)
    (clean / "daily").mkdir(parents=True, exist_ok=True)
    (clean / "costs").mkdir(parents=True, exist_ok=True)
    cal = trading_calendar(start, end)
    specs = dict(SYMBOLS)
    specs.update(extra_specs(extra_daily, seed) if extra_daily else {})
    syms = list(symbols) if symbols is not None else list(SYMBOLS)
    if extra_daily:
        syms = syms + list(extra_specs(extra_daily, seed))
    rng = np.random.default_rng(seed)

    td_all = np.array([int(d.strftime("%Y%m%d")) for d, *_ in cal], dtype=np.int32)
    seg = []
    for d, *_ in cal:
        if d <= dt.date(2023, 12, 29):
            seg.append("discovery")
        elif d <= dt.date(2025, 11, 28):
            seg.append("validation")
        elif d <= dt.date(2026, 11, 30):
            seg.append("holdout")
        else:
            seg.append("forward")
    pq.write_table(pa.table({
        "td": pa.array(td_all, type=pa.int32()),
        "open_utc": pa.array([o * 1_000_000 for _, o, *_ in cal], type=pa.timestamp("ns", tz="UTC")),
        "close_utc": pa.array([c * 1_000_000 for _, _, c, *_ in cal], type=pa.timestamp("ns", tz="UTC")),
        "n_rth": pa.array([n for *_, n, _h in cal], type=pa.int64()),
        "half_day": pa.array([h for *_, h in cal], type=pa.bool_()),
        "segment": pa.array(seg),
    }), clean / "calendar.parquet")

    stats = {"calendar_days": len(cal), "minute_rows": 0, "symbols": {}}
    uni_rows = {"month": [], "symbol": [], "rank": [], "adv20_usd": [], "price": []}
    spr_rows = {"symbol": [], "month": [], "half_spread_bp_med": [], "n_snap": []}
    daily_info = {}
    for sym in syms:
        spec = specs[sym]
        sel = [i for i, (d, *_r) in enumerate(cal) if d >= spec["first"] and (spec["last"] is None or d <= spec["last"])]
        if not sel:
            continue
        r_list = []
        real_list = []
        ts_list, td_list, n_list, sess_idx = [], [], [], []
        halt = spec.get("halt")
        split = spec.get("split")
        for i in sel:
            d, o_ms, _c_ms, n, half = cal[i]
            # 每日的开盘跳空（相对前收）
            gap = rng.normal(0.0, spec["vol"] * 4)
            r = rng.normal(0.0, spec["vol"], n)
            r[0] += gap
            real = rng.random(n) >= spec["p_filled"]
            if halt is not None and d == halt[0]:
                lo, hi = halt[1], halt[2]
                real[lo:hi] = False
                r[hi] += 0.03  # 停牌结束后跳空 +3%
                real[hi] = True
            r = np.where(real, r, 0.0)
            ts_list.append(o_ms + np.arange(n, dtype=np.int64) * 60_000)
            td_list.append(np.full(n, int(d.strftime("%Y%m%d")), dtype=np.int32))
            r_list.append(r)
            real_list.append(real)
            n_list.append(n)
        ts = np.concatenate(ts_list)
        td = np.concatenate(td_list)
        r = np.concatenate(r_list)
        real = np.concatenate(real_list)
        # 对数价格：真实分钟累加收益；陈旧分钟保持不变（filled 补格）
        logp = np.log(spec["price"]) + np.cumsum(r)
        c_adj = np.exp(logp)
        c_prev = np.empty_like(c_adj)
        c_prev[0] = spec["price"]
        c_prev[1:] = c_adj[:-1]
        o = c_prev.copy()  # 每根开盘价 = 上一根收盘（陈旧分钟 o=h=l=c=上一根 c）
        noise_h = np.abs(rng.normal(0.0, spec["vol"] * 0.7, ts.shape[0]))
        noise_l = np.abs(rng.normal(0.0, spec["vol"] * 0.7, ts.shape[0]))
        hi_ = np.maximum(o, c_adj) * (1.0 + noise_h * real)
        lo_ = np.minimum(o, c_adj) * (1.0 - noise_l * real)
        hi_ = np.where(real, hi_, c_adj)
        lo_ = np.where(real, lo_, c_adj)
        v = np.where(real, np.floor(rng.lognormal(10.0, 0.8, ts.shape[0])), 0.0)
        n_tr = np.where(real, np.maximum(1, (v / 100).astype(np.int64)), 0)
        vw = np.where(real, (o + c_adj) / 2.0, c_prev)
        filled = (~real).astype(np.int8)
        raw_factor = np.ones(ts.shape[0])
        if split is not None:
            pre = ts < int(dt.datetime(split.year, split.month, split.day, 9, 30, tzinfo=NY).astimezone(UTC).timestamp() * 1000)
            raw_factor[pre] = 2.0
            v = np.where(pre, v * 2.0, v)  # 调整后股数：拆股前乘 2
        if not spec.get("daily_only"):
            pq.write_table(pa.table({
                "ts": pa.array(ts * 1_000_000, type=pa.timestamp("ns", tz="UTC")),
                "td": pa.array(td, type=pa.int32()),
                "o": o, "h": hi_, "l": lo_, "c": c_adj, "vw": vw, "v": v,
                "n": pa.array(n_tr.astype(np.int32), type=pa.int32()),
                "filled": pa.array(filled, type=pa.int8()),
                "raw_factor": raw_factor,
            }), clean / "bars_1m_rth" / f"{sym}.parquet")
        stats["minute_rows"] += int(ts.shape[0])
        # 日线
        day_rows = {"td": [], "o": [], "h": [], "l": [], "c": [], "v": [], "dividend": [], "split_ratio": [],
                    "tr_factor": [], "raw_factor": []}
        off = 0
        tr_run = 1.0
        prev_c = None
        first_of_month_seen = set()
        for k, i in enumerate(sel):
            n = n_list[k]
            d_k = cal[i][0]
            ex_day = False
            yld = spec.get("div_yield")
            if yld and d_k.month in (1, 4, 7, 10) and (d_k.year, d_k.month) not in first_of_month_seen:
                first_of_month_seen.add((d_k.year, d_k.month))
                ex_day = True
            sl = slice(off, off + n)
            off += n
            day_rows["td"].append(int(td_list[k][0]))
            day_rows["o"].append(float(o[sl][0]))
            day_rows["h"].append(float(hi_[sl].max()))
            day_rows["l"].append(float(lo_[sl].min()))
            day_rows["c"].append(float(c_adj[sl][-1]))
            day_rows["v"].append(float(v[sl].sum()))
            c_today = float(c_adj[sl][-1])
            div_ps = (yld * prev_c) if (ex_day and prev_c is not None) else 0.0
            if ex_day and prev_c is not None:
                tr_run *= (1.0 + yld)
            day_rows["dividend"].append(float(div_ps))
            is_split = split is not None and cal[i][0] == split
            day_rows["split_ratio"].append(2.0 if is_split else 1.0)
            day_rows["tr_factor"].append(float(tr_run))
            prev_c = c_today
            day_rows["raw_factor"].append(float(raw_factor[sl][-1]))
        pq.write_table(pa.table({k2: pa.array(v2) for k2, v2 in day_rows.items()}), clean / "daily" / f"{sym}.parquet")
        stats["symbols"][sym] = {"rows": int(ts.shape[0]), "filled": int((~real).sum()),
                                 "days": len(sel)}
        # 股票池与价差（按月）
        months = sorted({_ym(cal[i][0]) for i in sel})
        for ym in months:
            y, m = divmod(ym, 100)
            uni_rows["month"].append(dt.date(y, m, 1))
            uni_rows["symbol"].append(sym)
            uni_rows["rank"].append(int(spec["rank"]))
            uni_rows["adv20_usd"].append(float(1e9 / spec["rank"]))
            uni_rows["price"].append(float(spec["price"]))
            if spec.get("spread_missing_month") == (y, m):
                continue
            spr_rows["symbol"].append(sym)
            spr_rows["month"].append(dt.date(y, m, 1))
            spr_rows["half_spread_bp_med"].append(float(spec["spread"] * (1.0 + 0.05 * rng.standard_normal())))
            spr_rows["n_snap"].append(int(20))
    pq.write_table(pa.table({
        "month": pa.array(uni_rows["month"], type=pa.date32()),
        "symbol": uni_rows["symbol"], "rank": pa.array(uni_rows["rank"], type=pa.int32()),
        "adv20_usd": uni_rows["adv20_usd"], "price": uni_rows["price"]}), clean / "universe_monthly.parquet")
    pq.write_table(pa.table({
        "symbol": spr_rows["symbol"], "month": pa.array(spr_rows["month"], type=pa.date32()),
        "half_spread_bp_med": spr_rows["half_spread_bp_med"], "n_snap": pa.array(spr_rows["n_snap"], type=pa.int32())}),
        clean / "costs" / "spread_monthly.parquet")
    stats["root"] = str(root)
    return stats


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("用法：python -m vx.us.fixture <输出目录>")
    out = Path(sys.argv[1]).resolve()
    s = make_fixture(out)
    print(s)
