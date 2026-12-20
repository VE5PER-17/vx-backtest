"""美股数据层：读取 docs/US_DATA.md 规定的 clean/ 产物、按阶段在读取时过滤、会话对齐的重采样。

约定（与 docs/US_DATA.md 一致）：
- ts 为 K 线开始时刻（UTC 毫秒）；td 为美东交易日（yyyymmdd）。
- 1 分钟网格只含常规时段（RTH），未成交分钟已补齐，filled=1。
- 重采样桶以当日 RTH 开盘（9:30 ET）为锚，永不跨交易日；当日最后一个桶可以短（如 15:30–16:00，半日 13:00 收盘），
  这是完整的会话桶（到收盘为止），保留，不丢弃。
- 桶内全部分钟都 filled（没有真实成交）的桶 real=False：撮合内核不在它上面成交（见 SEMANTICS US 节）；
  指标仍可以看到这根（价格是陈旧价，文档注明）。
- 日线 = RTH 交易日。
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np

from vx.data import Bars, DataError, _ro
from vx.us import config as ucfg
from vx.us import guard as ugd

_MIN_MS = 60_000
_DAY_MS = 86_400_000


# ---------------------------------------------------------------- 底层：parquet 读取
def _pq():
    import pyarrow.parquet as pq
    return pq


def _ts_ms(arr) -> np.ndarray:
    """pyarrow 时间戳列 → int64 毫秒（按列的 unit 换算，向下取整）。"""
    import pyarrow as pa
    ints = np.asarray(arr.cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64)
    t = arr.type
    if pa.types.is_timestamp(t):
        if t.unit == "s":
            return ints * 1000
        if t.unit == "ms":
            return ints
        if t.unit == "us":
            return ints // 1000
        return ints // 1_000_000          # ns
    return ints


def _col(table, name, dtype=np.float64, path=None):
    if name not in table.column_names:
        raise DataError(f"{path} 缺少列 {name}（实际列：{table.column_names}）。修复：对照 docs/US_DATA.md 检查清洗产物。")
    arr = table.column(name)
    if arr.null_count:
        raise DataError(f"{path} 列 {name} 含空值（{arr.null_count} 个）。修复：清洗阶段补齐或删除。")
    return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=dtype)


# ---------------------------------------------------------------- 日历 / 股票池 / 价差 / 日线
_CAL_CACHE: dict = {}


def load_calendar(root=None) -> dict:
    """clean/calendar.parquet → dict：td(int32, 升序), open_utc, close_utc (int64 ms), n_rth, half_day, segment。"""
    root = ucfg.data_root(root)
    key = str(root)
    if key in _CAL_CACHE:
        return _CAL_CACHE[key]
    p = root / "clean" / "calendar.parquet"
    if not p.exists():
        raise DataError(f"找不到日历 {p}。修复：先运行数据清洗，或用 vx.us.fixture 生成合成数据。")
    t = _pq().read_table(p)
    td = _col(t, "td", np.int32, p)
    order = np.argsort(td, kind="stable")
    out = {
        "td": td[order],
        "open_utc": _ts_ms(t.column("open_utc"))[order],
        "close_utc": _ts_ms(t.column("close_utc"))[order],
        "n_rth": _col(t, "n_rth", np.int64, p)[order],
        "half_day": np.asarray(t.column("half_day").to_numpy(zero_copy_only=False), dtype=bool)[order],
    }
    if "segment" in t.column_names:
        out["segment"] = np.asarray(t.column("segment").to_numpy(zero_copy_only=False))[order]
    _CAL_CACHE[key] = out
    return out


def load_universe(root=None) -> dict:
    """clean/universe_monthly.parquet → {sym: (months int32 yyyymm 升序, rank int32)}。"""
    root = ucfg.data_root(root)
    p = root / "clean" / "universe_monthly.parquet"
    if not p.exists():
        raise DataError(f"找不到股票池 {p}。修复：先运行数据清洗（universe_monthly）。")
    t = _pq().read_table(p)
    months = _month_int(t.column("month"))
    syms = np.asarray(t.column("symbol").to_numpy(zero_copy_only=False)).astype(str)
    rank = _col(t, "rank", np.int32, p)
    out: dict = {}
    for s in np.unique(syms):
        m = syms == s
        o = np.argsort(months[m], kind="stable")
        out[str(s)] = (months[m][o], rank[m][o])
    return out


def _month_int(arr) -> np.ndarray:
    """month 列（date / timestamp / 字符串）→ yyyymm int32。"""
    vals = arr.to_pylist()
    out = np.empty(len(vals), dtype=np.int32)
    for i, v in enumerate(vals):
        if isinstance(v, str):
            d = _dt.datetime.strptime(v[:10], "%Y-%m-%d").date()
        elif isinstance(v, _dt.datetime):
            d = v.date()
        else:
            d = v
        out[i] = d.year * 100 + d.month
    return out


def load_spread(root=None) -> dict:
    """clean/costs/spread_monthly.parquet → {sym: (months yyyymm, half_spread_bp)}。缺文件时返回空表（调用方回退并标注）。"""
    root = ucfg.data_root(root)
    p = root / "clean" / "costs" / "spread_monthly.parquet"
    if not p.exists():
        return {}
    t = _pq().read_table(p)
    months = _month_int(t.column("month"))
    syms = np.asarray(t.column("symbol").to_numpy(zero_copy_only=False)).astype(str)
    bp = _col(t, "half_spread_bp_med", np.float64, p)
    out: dict = {}
    for s in np.unique(syms):
        m = syms == s
        o = np.argsort(months[m], kind="stable")
        out[str(s)] = (months[m][o], bp[m][o])
    return out


def load_daily(sym, phase="dev", root=None) -> dict:
    """clean/daily/{SYM}.parquet（阶段过滤在读取时进行）。返回 td, o, h, l, c, v, tr_factor, raw_factor 等。"""
    root = ucfg.data_root(root)
    p = root / "clean" / "daily" / f"{sym}.parquet"
    if not p.exists():
        raise DataError(f"找不到日线 {p}。")
    end = ugd.visible_end_td(phase)
    filt = None if end is None else [("td", "<=", int(end))]
    t = _pq().read_table(p, filters=filt)
    out = {"td": _col(t, "td", np.int32, p)}
    for k in ("o", "h", "l", "c", "v", "tr_factor", "raw_factor"):
        if k in t.column_names:
            out[k] = _col(t, k, np.float64, p)
    return out


# ---------------------------------------------------------------- 1 分钟网格
def load_minutes(sym, phase="dev", root=None) -> dict:
    """clean/bars_1m_rth/{SYM}.parquet，只读取该阶段可见的交易日（td ≤ 阶段终点，predicate pushdown）。

    返回 dict：ts(int64 ms,UTC), td(int32), o,h,l,c,vw,v(float64), n(int64), filled(int8), raw_factor(float64)。
    """
    root = ucfg.data_root(root)
    p = root / "clean" / "bars_1m_rth" / f"{sym}.parquet"
    if not p.exists():
        raise DataError(f"找不到 {sym} 的 1 分钟数据 {p}。修复：先运行数据清洗，或用 vx.us.fixture 生成合成数据。")
    end = ugd.visible_end_td(phase)
    filt = None if end is None else [("td", "<=", int(end))]
    t = _pq().read_table(p, filters=filt)
    ts = _ts_ms(t.column("ts"))
    if ts.shape[0] > 1 and not np.all(np.diff(ts) > 0):
        raise DataError(f"{p} 的 ts 不是严格递增（有重复或乱序）。修复：清洗阶段排序去重。")
    out = {
        "ts": ts,
        "td": _col(t, "td", np.int32, p),
        "o": _col(t, "o", np.float64, p), "h": _col(t, "h", np.float64, p),
        "l": _col(t, "l", np.float64, p), "c": _col(t, "c", np.float64, p),
        "vw": _col(t, "vw", np.float64, p), "v": _col(t, "v", np.float64, p),
        "n": _col(t, "n", np.int64, p),
        "filled": _col(t, "filled", np.int8, p),
        "raw_factor": _col(t, "raw_factor", np.float64, p),
    }
    if np.any(out["filled"] == 1) and np.any((out["v"] > 0) & (out["filled"] == 1)):
        raise DataError(f"{p} 有 filled=1 但成交量 > 0 的分钟。修复：补齐分钟行时 v 必须为 0。")
    return out


# ---------------------------------------------------------------- 会话对齐的重采样
class USBars(Bars):
    """美股 K 线：继承 vx.data.Bars（指标、窗口截取、审计接口通用），额外携带会话信息。

    额外数组（与 ts 等长，见 EXTRA）：
      close_ts  本桶实际收盘时刻（UTC ms；短桶不是 ts+tf）
      td        交易日（yyyymmdd）
      sess      交易日序号（日历内连续，用于判断是否跨日）
      real      bool，桶内至少有一个真实成交分钟（False = 全部是补出来的，撮合不在其上成交）
      n_real    桶内真实分钟数
      n_min     桶内分钟数（最后一桶可能较少）
      raw_factor 原始价格 = 调整价 × raw_factor（取桶第一分钟的值）
      mod       桶起点相对当日开盘的分钟数（9:30 为 0）
      day_open  bool，是否为当日第一根
      vw        桶内成交量加权均价（无成交的桶取收盘价）
      sess_close 该交易日的日程收盘时刻（UTC ms，来自日历；与加载了多少数据无关，半日市正确）
    """

    EXTRA = ("close_ts", "td", "sess", "real", "n_real", "n_min", "raw_factor", "mod", "day_open", "vw",
             "sess_close")

    def __init__(self, sym, tf, minutes, arrs, *, phase, qc):
        self.sym = sym
        self.tf = tf
        self.tf_ms = int(minutes) * _MIN_MS if minutes is not None else _DAY_MS
        self.minutes = minutes
        self.ts = _ro(np.asarray(arrs["ts"], dtype=np.int64))
        self.o = _ro(np.asarray(arrs["o"], dtype=np.float64))
        self.h = _ro(np.asarray(arrs["h"], dtype=np.float64))
        self.l = _ro(np.asarray(arrs["l"], dtype=np.float64))
        self.c = _ro(np.asarray(arrs["c"], dtype=np.float64))
        self.vol = _ro(np.asarray(arrs["v"], dtype=np.float64))
        self.n = int(self.ts.shape[0])
        self.phase = phase
        self.visible_end_ms = None          # 加载时已按 td 过滤，这里不再截断
        self.qc = dict(qc)
        self.x = {k: _ro(np.asarray(arrs[k])) for k in self.EXTRA}
        self.xs_src = None   # 截面特征来源（vx.us.xs.XSource），由 USStudy 注入

    def __getattr__(self, name):
        # 额外数组按名字访问：bars.real、bars.sess 等
        if name in USBars.EXTRA:
            return self.__dict__["x"][name]
        raise AttributeError(name)

    def __repr__(self):
        return f"USBars({self.sym} {self.tf} phase={self.phase} n={self.n})"

    def window(self, start_ms=None, end_ms=None) -> "USBars":
        i0 = 0 if start_ms is None else int(np.searchsorted(self.ts, start_ms, "left"))
        i1 = self.n if end_ms is None else int(np.searchsorted(self.ts, end_ms, "left"))
        i1 = max(i0, i1)
        sl = slice(i0, i1)
        arrs = {"ts": self.ts[sl], "o": self.o[sl], "h": self.h[sl], "l": self.l[sl], "c": self.c[sl],
                "v": self.vol[sl]}
        for k in self.EXTRA:
            arrs[k] = self.x[k][sl]
        qc = dict(self.qc)
        qc.update(n=int(arrs["ts"].shape[0]))
        out = USBars(self.sym, self.tf, self.minutes, arrs, phase=self.phase, qc=qc)
        if self.xs_src is not None:
            # 截面特征随窗口截断：只保留窗口最后一根 K 线开盘之前已收盘的面板行，并在截断后的面板上重算
            cut = int(self.ts[i1 - 1]) if i1 > i0 else -1
            out.xs_src = self.xs_src.truncated(cut)
        return out

    def as_dict(self) -> dict:
        return {"ts": self.ts, "o": self.o, "h": self.h, "l": self.l, "c": self.c, "vol": self.vol}


def _group_starts(key: np.ndarray) -> np.ndarray:
    if key.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    head = np.empty(key.shape[0], dtype=bool)
    head[0] = True
    head[1:] = key[1:] != key[:-1]
    return np.flatnonzero(head)


def resample_minutes(m: dict, tf: str, cal: dict | None = None, sym: str = "?", phase: str = "dev",
                     root=None) -> USBars:
    """1 分钟网格 → 会话对齐的 tf 周期。tf 为 1m/2m/3m/5m/15m/30m/1H/2H/4H/1D。

    分桶：桶编号 = floor(相对当日开盘的分钟数 / tf分钟)；永不跨交易日；收盘时刻 = min(桶理论结束, 当日收盘)。
    """
    tf = ucfg.norm_tf(tf)
    if m["ts"].shape[0] == 0:
        # 阶段内没有该币的数据（上市晚于阶段 / 已退市）：返回零长度 K 线，调用方据 bars.n == 0 跳过
        z = lambda dt_: np.zeros(0, dtype=dt_)  # noqa: E731
        arrs0 = {"ts": z(np.int64), "o": z(np.float64), "h": z(np.float64), "l": z(np.float64),
                 "c": z(np.float64), "v": z(np.float64), "vw": z(np.float64), "close_ts": z(np.int64),
                 "td": z(np.int32), "sess": z(np.int64), "real": z(np.bool_), "n_real": z(np.int64),
                 "n_min": z(np.int64), "raw_factor": z(np.float64), "mod": z(np.int64), "day_open": z(np.bool_),
                 "sess_close": z(np.int64)}
        return USBars(sym, tf, ucfg.tf_minutes(tf), arrs0, phase=phase,
                      qc={"source": f"resample_1m:{tf}", "n_minutes": 0, "n": 0, "stale_bars": 0,
                          "vw_extra": True, "phase": phase})
    cal = load_calendar(root) if cal is None else cal
    td = m["td"].astype(np.int64)
    ci = np.searchsorted(cal["td"], td)
    if np.any(ci >= cal["td"].shape[0]) or np.any(cal["td"][np.minimum(ci, cal["td"].shape[0] - 1)] != td):
        bad = td[(ci >= cal["td"].shape[0]) | (cal["td"][np.minimum(ci, cal["td"].shape[0] - 1)] != td)]  # noqa
        raise DataError(f"{sym} 有 {bad.size} 行的交易日不在日历内（例：{int(bad[0])}）。修复：核对日历与分钟数据。")
    open_row = cal["open_utc"][ci]
    close_row = cal["close_utc"][ci]
    ts = m["ts"]
    if np.any(ts < open_row) or np.any(ts >= close_row):
        raise DataError(f"{sym} 有分钟行落在当日常规时段之外。修复：确认 bars_1m_rth 只含 RTH。")
    mod = (ts - open_row) // _MIN_MS
    real = (m["filled"] == 0).astype(np.int64)

    if tf == "1D":
        key = ci.astype(np.int64)
        b_start = open_row
        b_close = close_row
        b_mod = np.zeros_like(mod)
    else:
        tmin = ucfg.tf_minutes(tf)
        bucket = mod // tmin
        key = ci.astype(np.int64) * 100_000 + bucket
        b_start = open_row + bucket * tmin * _MIN_MS
        b_close = np.minimum(b_start + tmin * _MIN_MS, close_row)
        b_mod = bucket * tmin

    st = _group_starts(key)
    en = np.append(st[1:], key.shape[0])
    sumv = np.add.reduceat(m["v"], st)
    vwv = np.add.reduceat(m["vw"] * m["v"], st)
    c_last = m["c"][en - 1]
    vw = np.where(sumv > 0, vwv / np.where(sumv > 0, sumv, 1.0), c_last)
    n_real = np.add.reduceat(real, st)
    arrs = {
        "ts": b_start[st],
        "o": m["o"][st],
        "h": np.maximum.reduceat(m["h"], st),
        "l": np.minimum.reduceat(m["l"], st),
        "c": c_last,
        "v": sumv,
        "close_ts": b_close[st],
        "td": td[st].astype(np.int32),
        "sess": ci[st].astype(np.int64),
        "real": n_real > 0,
        "n_real": n_real.astype(np.int64),
        "n_min": (en - st).astype(np.int64),
        "raw_factor": m["raw_factor"][st],
        "mod": b_mod[st].astype(np.int64),
        "day_open": np.empty(st.shape[0], dtype=bool),
        "sess_close": close_row[st],
    }
    sess = arrs["sess"]
    arrs["day_open"][:] = True
    arrs["day_open"][1:] = sess[1:] != sess[:-1]
    arrs["vw"] = vw            # 成交量加权均价（桶内），供策略读取；撮合不使用
    qc = {"source": f"resample_1m:{tf}", "n_minutes": int(m["ts"].shape[0]), "n": int(st.shape[0]),
          "stale_bars": int((~arrs["real"]).sum()), "vw_extra": True, "phase": phase}
    b = USBars(sym, tf, ucfg.tf_minutes(tf), arrs, phase=phase, qc=qc)
    if not np.all(b.close_ts > b.ts):
        raise DataError(f"{sym} {tf}：桶收盘时刻不晚于开盘时刻（内部错误）。")
    return b


def load_bars(sym, tf, phase="dev", *, root=None, study_dir=None, unlock_note=None, force=False, grant=None):
    """加载某个美股的会话对齐 K 线。先过阶段锁（grant 规则同加密货币：阶段相同时复用令牌）。"""
    p = ugd.resolve_phase(phase)
    if grant is None or getattr(grant, "phase", None) != p:
        grant = ugd.check_access(p, study_dir=study_dir, unlock_note=unlock_note, force=force)
    m = load_minutes(sym, p, root)
    return resample_minutes(m, tf, sym=sym, phase=p, root=root)
