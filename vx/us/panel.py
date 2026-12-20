"""时点截面面板（PIT panel）：组合研究与截面特征用。

Panel 的每个字段都是 date(UTC 收盘时刻) × symbol 的 DataFrame：
  o, h, l, c       拆股调整后的价格（不分红调整）
  raw_o, raw_c     原始价格（= 调整价格 × raw_factor）；成交与股数用这两个
  v, dv            调整后成交量；美元成交额 dv = c × v（拆股与 raw_factor 相消）
  ctr              收益率用的总回报价格 = c × tr_factor（只用相邻差分）
  tr               总回报累积因子（日线表；分红在除权日体现）
  rf               raw_factor
  real             是否含真实成交（False = 陈旧 K 线 / 日线缺失）
  active           该币在这一行有记录（上市后、退市前）
  rank             时点股票池排名（上月末数据，按月）；无记录为 NaN
  member           该行是否在股票池内（rank ≤ N）

日线面板（tf = "1D"）直接读 clean/daily（每个交易日一行，real 恒为 True）；
日内面板读 1 分钟网格并会话对齐（vx.us.data.load_bars）。
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd

from vx.us import config as ucfg
from vx.us import data as udata
from vx.us import guard as ugd
from vx.us import prep

PANEL_TFS = ("1D", "1H", "30m", "15m", "5m")
FIELDS = ("o", "h", "l", "c", "raw_o", "raw_c", "v", "dv", "ctr", "tr", "rf", "real", "active", "rank", "member")


class PanelError(ValueError):
    """面板构造或使用不合法（中文，说明怎么改）。"""


@dataclass
class Panel:
    tf: str
    close_ts: np.ndarray            # int64 ms，行 = K 线收盘时刻（UTC）
    open_ts: np.ndarray             # int64 ms，行的开盘时刻
    td: np.ndarray                  # int32 yyyymmdd，行所属交易日
    frames: dict = field(default_factory=dict)   # 字段名 -> DataFrame(date × symbol)

    @property
    def symbols(self) -> list:
        return list(next(iter(self.frames.values())).columns)

    @property
    def index(self):
        return next(iter(self.frames.values())).index

    @property
    def n(self) -> int:
        return int(self.close_ts.shape[0])

    def __getitem__(self, name: str) -> pd.DataFrame:
        if name not in self.frames:
            raise KeyError(f"面板没有字段 {name!r}。可用字段：{sorted(self.frames)}")
        return self.frames[name]

    def arr(self, name: str) -> np.ndarray:
        return self.frames[name].to_numpy(dtype=np.float64 if name not in ("real", "active", "member") else bool)

    def truncate(self, cut_ms: int) -> "Panel":
        """只保留收盘时刻 <= cut_ms 的行（PIT 截断，用于前视审计）。"""
        k = int(np.searchsorted(self.close_ts, int(cut_ms), side="right"))
        frames = {nm: df.iloc[:k] for nm, df in self.frames.items()}
        return Panel(self.tf, self.close_ts[:k], self.open_ts[:k], self.td[:k], frames)

    def position_of(self, ts_ms: int) -> int:
        return int(np.searchsorted(self.close_ts, int(ts_ms), side="left"))


def _mk_frame(mat: np.ndarray, index, cols) -> pd.DataFrame:
    return pd.DataFrame(mat, index=index, columns=cols)


def build_panel(root, symbols, tf: str, phase: str = "dev", *, grant=None, universe_n: int = 1500) -> Panel:
    """构造 [phase] 段的面板。非 dev 段必须传入 grant（由调用方先过阶段锁）。"""
    tf = ucfg.norm_tf(tf)
    if tf not in PANEL_TFS:
        raise PanelError(f"面板周期 {tf!r} 不支持。可选：{PANEL_TFS}。")
    p = ugd.resolve_phase(phase)
    if p != "dev" and grant is None:
        from vx.guard import PhaseLocked
        raise PhaseLocked(f"面板读取 {p} 段前必须先过阶段锁（check_access）。")
    root = ucfg.data_root(root)
    start, _end = ugd.phase_td_bounds(p)
    cal = udata.load_calendar(root)
    uni = udata.load_universe(root)
    per = {}
    for sym in symbols:
        if sym not in uni and tf != "1D":
            continue
        d = udata.load_daily(sym, p, root)
        tr_map = dict(zip(d["td"].tolist(), d["tr_factor"].tolist())) if "tr_factor" in d else {}
        if tf == "1D":
            td = d["td"].astype(np.int64)
            keep = np.ones(td.shape[0], dtype=bool) if start is None else td >= start
            ci = np.searchsorted(cal["td"], td)
            ok = (ci < cal["td"].shape[0]) & (cal["td"][np.minimum(ci, cal["td"].shape[0] - 1)] == td)
            keep &= ok
            ci = np.minimum(ci, cal["td"].shape[0] - 1)
            close_ts = cal["close_utc"][ci]
            open_ts = cal["open_utc"][ci]
            rf = d["raw_factor"]
            ob = SimpleNamespace(sym=sym, td=td.astype(np.int32), n=td.shape[0])
            rank = prep.member_rank(ob, uni).astype(np.float64)
            rank[rank >= prep.NO_RANK] = np.nan
            row = dict(close_ts=close_ts[keep], open_ts=open_ts[keep], td=td[keep].astype(np.int32),
                       o=d["o"][keep], h=d["h"][keep], l=d["l"][keep], c=d["c"][keep], v=d["v"][keep],
                       rf=rf[keep], tr=d["tr_factor"][keep] if "tr_factor" in d else np.ones(keep.sum()),
                       real=np.ones(int(keep.sum()), dtype=bool), rank=rank[keep])
        else:
            if not uni or sym not in uni:
                continue
            b = udata.load_bars(sym, tf, p, root=root, grant=grant)
            if b.n == 0:
                continue
            td = np.asarray(b.td, dtype=np.int64)
            keep = np.ones(b.n, dtype=bool) if start is None else td >= start
            rank = prep.member_rank(b, uni).astype(np.float64)
            rank[rank >= prep.NO_RANK] = np.nan
            tr_arr = np.array([tr_map.get(int(x), np.nan) for x in td], dtype=np.float64)
            row = dict(close_ts=np.asarray(b.close_ts, dtype=np.int64)[keep],
                       open_ts=np.asarray(b.ts, dtype=np.int64)[keep],
                       td=td[keep].astype(np.int32),
                       o=np.asarray(b.o)[keep], h=np.asarray(b.h)[keep], l=np.asarray(b.l)[keep],
                       c=np.asarray(b.c)[keep], v=np.asarray(b.vol)[keep],
                       rf=np.asarray(b.x["raw_factor"])[keep], tr=tr_arr[keep],
                       real=np.asarray(b.real, dtype=bool)[keep], rank=rank[keep])
        if row["close_ts"].shape[0]:
            per[sym] = row
    if not per:
        raise PanelError(f"阶段 {p} 内没有任何币可用于 {tf} 面板。检查数据目录与切分。")
    union = np.unique(np.concatenate([r["close_ts"] for r in per.values()]))
    syms = sorted(per)
    T, S = union.shape[0], len(syms)
    mats = {nm: np.full((T, S), np.nan) for nm in ("o", "h", "l", "c", "v", "rf", "tr", "rank")}
    real = np.zeros((T, S), dtype=bool)
    active = np.zeros((T, S), dtype=bool)
    for j, sym in enumerate(syms):
        r = per[sym]
        pos = np.searchsorted(union, r["close_ts"])
        for nm in ("o", "h", "l", "c", "v", "rf", "tr", "rank"):
            mats[nm][pos, j] = np.asarray(r[nm], dtype=np.float64)
        real[pos, j] = r["real"]
        active[pos, j] = True
    raw_o = mats["o"] * mats["rf"]
    raw_c = mats["c"] * mats["rf"]
    dv = mats["c"] * mats["v"]
    ctr = mats["c"] * mats["tr"]
    member = active & (mats["rank"] <= universe_n)
    index = pd.DatetimeIndex(pd.to_datetime(union, unit="ms", utc=True))
    frames = {
        "o": _mk_frame(mats["o"], index, syms), "h": _mk_frame(mats["h"], index, syms),
        "l": _mk_frame(mats["l"], index, syms), "c": _mk_frame(mats["c"], index, syms),
        "raw_o": _mk_frame(raw_o, index, syms), "raw_c": _mk_frame(raw_c, index, syms),
        "v": _mk_frame(mats["v"], index, syms), "dv": _mk_frame(dv, index, syms),
        "ctr": _mk_frame(ctr, index, syms), "tr": _mk_frame(mats["tr"], index, syms),
        "rf": _mk_frame(mats["rf"], index, syms), "real": _mk_frame(real, index, syms),
        "active": _mk_frame(active, index, syms), "rank": _mk_frame(mats["rank"], index, syms),
        "member": _mk_frame(member, index, syms),
    }
    # 与日历对齐的交易日（行所属 td）：取各行 td 的众数即可（同一行时刻只属于一个交易日）
    td_row = np.zeros(T, dtype=np.int32)
    for j, sym in enumerate(syms):
        r = per[sym]
        td_row[np.searchsorted(union, r["close_ts"])] = r["td"]
    open_row = np.zeros(T, dtype=np.int64)
    for j, sym in enumerate(syms):
        r = per[sym]
        open_row[np.searchsorted(union, r["close_ts"])] = r["open_ts"]
    return Panel(tf, union, open_row, td_row, frames)


# ---------------------------------------------------------------- 调仓时刻与成交时刻
def rebalance_mask(panel: Panel, rule: str) -> np.ndarray:
    """调仓规则 -> bool[T]（True = 该行收盘做决策）。

    "1D close"     每个交易日最后一行
    "W-FRI close"  每周（周一至周五）最后一个交易日的最后一行（假日周五顺延到当周最后交易日）
    "bar" / "every_bar" / 与面板周期相同的字符串（"1H" "30m" ...）  每一行
    """
    r = rule.strip()
    T = panel.n
    td = panel.td.astype(np.int64)
    last_of_session = np.ones(T, dtype=bool)
    if T > 1:
        last_of_session[:-1] = td[1:] != td[:-1]
    if r == "1D close":
        return last_of_session.copy()
    if r == "W-FRI close":
        days = np.unique(td)
        mon = {}
        for d in days.tolist():
            y, m, dd = d // 10000, (d // 100) % 100, d % 100
            date = dt.date(y, m, dd)
            mon[d] = (date - dt.timedelta(days=date.weekday())).toordinal()
        wk = np.array([mon[int(x)] for x in td], dtype=np.int64)
        last_week = np.ones(T, dtype=bool)
        if T > 1:
            last_week[:-1] = wk[1:] != wk[:-1]
        return last_of_session & last_week
    if r in ("bar", "every_bar", panel.tf):
        return np.ones(T, dtype=bool)
    raise PanelError(f"调仓规则 {rule!r} 不支持。可选：'1D close'、'W-FRI close'，或与面板周期相同的 {panel.tf!r}（每根）。")


FILL_MODES = ("next_open", "next_bar_close", "same_close_plus_k_bars")


def fill_offset(mode: str, k: int = 1) -> int:
    if mode == "next_open" or mode == "next_bar_close":
        return 1
    if mode == "same_close_plus_k_bars":
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise PanelError("same_close_plus_k_bars 的 fill_k 必须是 >= 1 的整数（决策后第 k 根收盘成交）。")
        return int(k)
    raise PanelError(f"成交方式 {mode!r} 不支持。可选：{FILL_MODES}。")
