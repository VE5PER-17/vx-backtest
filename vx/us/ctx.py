"""美股策略上下文 USCtx：在 vx.ctx.Ctx 之上增加会话辅助量与会话对齐的高周期视图（USHTF）。

全部辅助量都是因果的：第 t 根的值只用 0..t 的数据（上一交易日的汇总只用已经结束的交易日）。
指标（ema / rsi / atr …）照常连续计算，跨交易日不断开（像 TradingView 的 RTH 图）。
"""
from __future__ import annotations

import numpy as np

from vx import ind
from vx.ctx import Ctx, HTF
from vx.us import config as ucfg
from vx.us.data import USBars, _group_starts, _ro


class USHTF(HTF):
    """会话对齐的高周期视图。可见规则：高周期桶的实际收盘时刻 <= 本周期 K 的收盘时刻。"""

    def __init__(self, ctx: "USCtx", tf: str):
        self.ctx = ctx
        self.tf = tf
        self.source = "resample"
        base = ctx.bars
        self.ltf_ms = base.tf_ms
        self.tf_ms = ucfg.TF_MIN[tf] * 60_000 if ucfg.TF_MIN[tf] is not None else 390 * 60_000
        self.ratio = max(1, int(np.ceil(self.tf_ms / self.ltf_ms)))
        raw = _resample_bars(base, tf)
        self._raw = raw
        self._cache: dict = {}
        if raw.n and ctx.n:
            idx = np.searchsorted(raw.close_ts, base.close_ts, side="right") - 1
        else:
            idx = np.full(ctx.n, -1, dtype=np.int64)
        self.index = _ro(idx.astype(np.int64))
        self._valid = np.asarray(self.index >= 0)
        self._jj = np.where(self._valid, self.index, 0)

    @property
    def raw(self):
        return self._raw


def _resample_bars(b: USBars, tf: str) -> USBars:
    """把会话 K 线（已是 1m..30m 等）聚合到更大的会话周期 tf。桶锚定在开盘，永不跨日。"""
    htf_min = ucfg.TF_MIN[tf]
    if htf_min is not None and (htf_min * 60_000) <= b.tf_ms:
        raise ValueError(f"htf 周期 {tf} 必须大于本周期 {b.tf}。")
    if htf_min is None:
        key = b.sess.astype(np.int64)
        bstart_mod = np.zeros(b.n, dtype=np.int64)
    else:
        bucket = b.mod // htf_min
        key = b.sess.astype(np.int64) * 100_000 + bucket
        bstart_mod = bucket * htf_min
    st = _group_starts(key) if b.n else np.zeros(0, dtype=np.int64)
    en = np.append(st[1:], b.n) if b.n else np.zeros(0, dtype=np.int64)
    if b.n == 0:
        arrs = {k: np.zeros(0) for k in ("ts", "o", "h", "l", "c", "v")}
        arrs.update({k: np.zeros(0, dtype=np.int64) for k in ("close_ts", "td", "sess", "n_real", "n_min", "mod")})
        arrs.update({"real": np.zeros(0, dtype=bool), "raw_factor": np.zeros(0), "day_open": np.zeros(0, dtype=bool),
                     "vw": np.zeros(0), "sess_close": np.zeros(0, dtype=np.int64)})
        return USBars(b.sym, tf, htf_min, arrs, phase=b.phase, qc={"source": f"htf:{b.tf}"})
    sumv = np.add.reduceat(b.vol, st)
    vwv = np.add.reduceat(b.x["vw"] * b.vol, st)
    c_last = b.c[en - 1]
    vw = np.where(sumv > 0, vwv / np.where(sumv > 0, sumv, 1.0), c_last)
    # 桶起点：当日开盘 + bstart_mod。收盘 = min(桶理论结束, 当日日程收盘)。
    # 只用日程（日历）时刻，不用已加载的最后一根：否则截断数据时未收盘的桶会提前显得已收盘（前视）。
    day_open_ts = b.ts[st] - b.mod[st] * 60_000
    start = day_open_ts + bstart_mod[st] * 60_000
    sess_close = b.x["sess_close"][st]
    if htf_min is None:
        close = sess_close.copy()
    else:
        close = np.minimum(start + htf_min * 60_000, sess_close)
    n_real = np.add.reduceat(b.x["n_real"], st)
    arrs = {
        "ts": start, "o": b.o[st], "h": np.maximum.reduceat(b.h, st), "l": np.minimum.reduceat(b.l, st),
        "c": c_last, "v": sumv, "close_ts": close, "td": b.x["td"][st], "sess": b.sess[st],
        "real": n_real > 0, "n_real": n_real, "n_min": np.add.reduceat(b.x["n_min"], st),
        "raw_factor": b.x["raw_factor"][st], "mod": bstart_mod[st], "day_open": b.x["day_open"][st], "vw": vw,
        "sess_close": sess_close,
    }
    return USBars(b.sym, tf, htf_min, arrs, phase=b.phase, qc={"source": f"htf:{b.tf}"})


class USCtx(Ctx):
    """美股上下文。策略函数签名与加密货币完全相同：signals(ctx, p)。"""

    def __init__(self, bars: USBars):
        if not isinstance(bars, USBars):
            raise TypeError(f"USCtx 需要 USBars，收到 {type(bars).__name__}。请用 vx.us.load_bars 加载。")
        super().__init__(bars)
        self._sess_cache: dict = {}

    # ---- 会话信息（全部因果）
    def xs(self, name: str) -> np.ndarray:
        """本币的截面特征序列（float64[n]）。特征在 USStudy(features={...}) 中注册，按可见规则对齐（见 vx/us/xs.py）。"""
        src = getattr(self.bars, "xs_src", None)
        if src is None:
            raise ValueError("ctx.xs 需要在研究里注册截面特征：USStudy(..., features={name: feat(panel, p)})。")
        key = ("xs", name, getattr(self, "_p", None))
        if key not in self._sess_cache:
            self._sess_cache[key] = src.values(name, getattr(self, "_p", None), self.bars)
        return self._sess_cache[key]

    @property
    def day_open(self) -> np.ndarray:
        """bool[n]：是否为当日第一根（桶）。"""
        return self.bars.x["day_open"]

    @property
    def real(self) -> np.ndarray:
        """bool[n]：本根是否含真实成交（False = 补出来的陈旧价；撮合不在其上成交）。指标仍会看到它。"""
        return self.bars.x["real"]

    @property
    def session(self) -> np.ndarray:
        """int64[n]：交易日序号（日历内连续）。"""
        return self.bars.sess

    @property
    def mod(self) -> np.ndarray:
        """int64[n]：本根开始时刻相对当日 9:30 ET 的分钟数（开盘 = 0）。"""
        return self.bars.x["mod"]

    @property
    def td(self) -> np.ndarray:
        """int32[n]：交易日（yyyymmdd）。"""
        return self.bars.x["td"]

    def bars_since_open(self) -> np.ndarray:
        """int64[n]：本根在当日的序号（当日第一根 = 0）。"""
        if "bso" not in self._sess_cache:
            d = self.day_open.astype(np.int64)
            cs = np.cumsum(d)
            first = np.maximum.accumulate(np.where(self.day_open, np.arange(self.n), 0))
            out = np.arange(self.n) - first
            self._sess_cache["bso"] = _ro(out.astype(np.int64))
            del cs
        return self._sess_cache["bso"]

    def session_open(self) -> np.ndarray:
        """float64[n]：当日开盘价（当日第一根的 o），每根都能看到。"""
        if "sopen" not in self._sess_cache:
            first = np.maximum.accumulate(np.where(self.day_open, np.arange(self.n), 0))
            self._sess_cache["sopen"] = _ro(self.o[first].astype(np.float64))
        return self._sess_cache["sopen"]

    def session_vwap(self) -> np.ndarray:
        """float64[n]：自当日开盘起的累计 VWAP（用桶的 vw 与 v 加权，只用到本根为止）。无成交量时为 NaN。"""
        if "svwap" not in self._sess_cache:
            pv = self.bars.x["vw"] * self.vol
            cpv = np.cumsum(pv)
            cv = np.cumsum(self.vol)
            first = np.maximum.accumulate(np.where(self.day_open, np.arange(self.n), 0))
            base_pv = np.where(first > 0, cpv[np.maximum(first - 1, 0)], 0.0)
            base_v = np.where(first > 0, cv[np.maximum(first - 1, 0)], 0.0)
            num = cpv - base_pv
            den = cv - base_v
            with np.errstate(invalid="ignore", divide="ignore"):
                out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
            self._sess_cache["svwap"] = _ro(out)
        return self._sess_cache["svwap"]

    def _prev_session_agg(self, name: str) -> np.ndarray:
        """上一个交易日的 high / low / close 广播到当日每一根（上一交易日已结束，因果）。"""
        key = f"prev_{name}"
        if key not in self._sess_cache:
            n = self.n
            out = np.full(n, np.nan)
            if n:
                st = _group_starts(self.session)
                en = np.append(st[1:], n)
                if name == "high":
                    agg = np.maximum.reduceat(self.h, st)
                elif name == "low":
                    agg = np.minimum.reduceat(self.l, st)
                else:
                    agg = self.c[en - 1]
                # 第 g 组（会话）的上一组值 agg[g-1] 广播到该组每一根
                prev = np.full(st.shape[0], np.nan)
                prev[1:] = agg[:-1]
                gid = np.repeat(np.arange(st.shape[0]), en - st)
                out = prev[gid]
            self._sess_cache[key] = _ro(out)
        return self._sess_cache[key]

    def prev_session_high(self) -> np.ndarray:
        return self._prev_session_agg("high")

    def prev_session_low(self) -> np.ndarray:
        return self._prev_session_agg("low")

    def prev_session_close(self) -> np.ndarray:
        return self._prev_session_agg("close")

    # ---- 高周期（会话对齐）
    def htf(self, tf, source: str = "resample") -> USHTF:
        tf = ucfg.norm_tf(tf)
        if source != "resample":
            raise ValueError("美股 htf 只支持 source='resample'（没有 exchange 原始 K 线）。")
        key = (tf, source)
        if key not in self._htf:
            tm = ucfg.TF_MIN[tf]
            if tm is not None and tm * 60_000 <= self.bars.tf_ms:
                raise ValueError(f"htf 周期 {tf} 必须大于本周期 {self.tf}。")
            self._htf[key] = USHTF(self, tf)
        return self._htf[key]


USBars.ctx_class = USCtx
USBars.session_starts = property(lambda self: self.x["day_open"])
