"""策略上下文：带缓存的指标、预热记账、高周期视图 HTF（只用已收盘的高周期 K 线，不偷看）。

- 所有返回数组 setflags(write=False)；同一参数第二次调用返回同一个对象。
- 预热记账：ema(n)→5n，rma/atr/rsi(n)→10n，sma/rolling_*(n)→n，prev_*(n)→n+1，pivot(l,r)→l+r+1，shift(k)→k。
  ctx.warm = 所有登记值的最大值。链式嵌套时只是下限，上层另有实测检查。
- HTF 的预热登记为 (ind 倍数 * n + 1) * (高周期 ms // 本周期 ms)，单位为本周期 bar。
"""
from __future__ import annotations

import numpy as np

from vx import config as cfg
from vx import data as _data
from vx import ind
from vx.data import Bars, htf_index, resample

_SRC_BARS = ("o", "h", "l", "c", "vol")


def _ro(a):
    if isinstance(a, np.ndarray):
        a.setflags(write=False)
    elif isinstance(a, tuple):
        for x in a:
            _ro(x)
    return a


class Ctx:
    def __init__(self, bars: Bars):
        if not isinstance(bars, Bars):
            raise TypeError(f"Ctx 需要 data.Bars，收到 {type(bars).__name__}。请先用 data.load_bars 加载。")
        self.bars = bars
        self.sym = bars.sym
        self.tf = bars.tf
        self.phase = bars.phase
        self.n = bars.n
        self.ts = bars.ts
        self.o = bars.o
        self.h = bars.h
        self.l = bars.l
        self.c = bars.c
        self.vol = bars.vol
        self._cache: dict = {}
        self._keep: dict = {}          # id(数组) -> 原对象，防止 id 被复用
        self._derived: dict = {}       # hl2 / hlc3
        self._need: dict = {}          # (n_bars, why) -> None
        self._htf: dict = {}

    # ------------------------------------------------------------ 预热记账
    def need(self, n_bars, why: str = "") -> None:
        """策略手工声明额外预热（单位：本周期 bar）。"""
        if isinstance(n_bars, bool) or not isinstance(n_bars, (int, np.integer)) or n_bars < 0:
            raise ValueError(f"need 的 n_bars 必须是 >= 0 的整数，收到 {n_bars!r}。")
        self._need[(int(n_bars), str(why))] = None

    @property
    def warm(self) -> int:
        return max((k[0] for k in self._need), default=0)

    @property
    def warm_reasons(self) -> list:
        return sorted(self._need, key=lambda x: (-x[0], x[1]))

    # ------------------------------------------------------------ 源解析与缓存
    def _src(self, src):
        """返回 (缓存键, 数组)。src 可以是 o/h/l/c/vol/hl2/hlc3 或长度为 n 的数组。"""
        if isinstance(src, str):
            if src in _SRC_BARS:
                return src, getattr(self, src)
            if src in ("hl2", "hlc3"):
                if src not in self._derived:
                    if src == "hl2":
                        arr = (self.h + self.l) / 2.0
                    else:
                        arr = (self.h + self.l + self.c) / 3.0
                    self._derived[src] = _ro(arr)
                return src, self._derived[src]
            raise ValueError(f"未知 src {src!r}。可用：o/h/l/c/vol/hl2/hlc3，或长度为 n 的数组。")
        arr = np.asarray(src, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self.n:
            raise ValueError(f"src 数组长度必须等于 n={self.n}，收到 shape={arr.shape}。")
        self._keep[id(src)] = src
        return ("arr", id(src)), arr

    def _memo(self, key, fn):
        if key not in self._cache:
            self._cache[key] = _ro(fn())
        return self._cache[key]

    # ------------------------------------------------------------ 指标
    def atr(self, n: int = 14):
        n = ind._check_n(n)
        self.need(ind.WARM["rma"] * n, f"atr({n})")
        return self._memo(("atr", n), lambda: ind.atr(self.h, self.l, self.c, n))

    def ema(self, src, n: int):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(ind.WARM["ema"] * n, f"ema({n}) src={k if isinstance(k, str) else 'array'}")
        return self._memo(("ema", k, n), lambda: ind.ema(arr, n))

    def sma(self, src, n: int):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(ind.WARM["sma"] * n, f"sma({n}) src={k if isinstance(k, str) else 'array'}")
        return self._memo(("sma", k, n), lambda: ind.sma(arr, n))

    def rma(self, src, n: int):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(ind.WARM["rma"] * n, f"rma({n}) src={k if isinstance(k, str) else 'array'}")
        return self._memo(("rma", k, n), lambda: ind.rma(arr, n))

    def rsi(self, n: int = 14, src="c"):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(ind.WARM["rma"] * n, f"rsi({n}) src={k if isinstance(k, str) else 'array'}")
        return self._memo(("rsi", k, n), lambda: ind.rsi(arr, n))

    def rolling_max(self, src, n: int):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(ind.WARM["rolling"] * n, f"rolling_max({n})")
        return self._memo(("rmax", k, n), lambda: ind.rolling_max(arr, n))

    def rolling_min(self, src, n: int):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(ind.WARM["rolling"] * n, f"rolling_min({n})")
        return self._memo(("rmin", k, n), lambda: ind.rolling_min(arr, n))

    def prev_max(self, src, n: int):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(n + 1, f"prev_max({n})")
        return self._memo(("pmax", k, n), lambda: ind.prev_max(arr, n))

    def prev_min(self, src, n: int):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(n + 1, f"prev_min({n})")
        return self._memo(("pmin", k, n), lambda: ind.prev_min(arr, n))

    def rolling_mean(self, src, n: int):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(ind.WARM["rolling"] * n, f"rolling_mean({n})")
        return self._memo(("rmean", k, n), lambda: ind.rolling_mean(arr, n))

    def rolling_std(self, src, n: int):
        n = ind._check_n(n)
        k, arr = self._src(src)
        self.need(ind.WARM["rolling"] * n, f"rolling_std({n})")
        return self._memo(("rstd", k, n), lambda: ind.rolling_std(arr, n))

    def macd(self, fast: int = 12, slow: int = 26, signal: int = 9, src="c"):
        """(line, signal, hist)。预热 = ema 倍数 × (slow + signal)。"""
        k, arr = self._src(src)
        self.need(ind.WARM["ema"] * (ind._check_n(slow) + ind._check_n(signal)), f"macd({fast},{slow},{signal})")
        return self._memo(("macd", k, fast, slow, signal), lambda: ind.macd(arr, fast, slow, signal))

    def bbands(self, n: int = 20, k: float = 2.0, src="c"):
        """(mid, upper, lower)，总体标准差。预热 n。"""
        key, arr = self._src(src)
        self.need(ind._check_n(n), f"bbands({n},{k})")
        return self._memo(("bb", key, n, float(k)), lambda: ind.bbands(arr, n, k))

    def kama(self, n: int = 10, fast: int = 2, slow: int = 30, src="c"):
        """Kaufman 自适应均线。预热 = 10 × slow（递推收敛的经验量级）。行情长期横盘（ER → 0）时递推收敛很慢，
        预热审计可能报不一致；这时用 ctx.need(更长, "kama") 加长预热。"""
        key, arr = self._src(src)
        self.need(max(ind._check_n(n) + 1, 10 * ind._check_n(slow)), f"kama({n},{fast},{slow})")
        return self._memo(("kama", key, n, fast, slow), lambda: ind.kama(arr, n, fast, slow))

    def adx(self, n: int = 14):
        """(adx, plus_di, minus_di)。预热 = 2 × rma 倍数 × n（两层 Wilder 平滑）。"""
        n = ind._check_n(n)
        self.need(2 * ind.WARM["rma"] * n, f"adx({n})")
        return self._memo(("adx", n), lambda: ind.adx(self.h, self.l, self.c, n))

    def supertrend(self, n: int = 10, mult: float = 3.0):
        """(line, trend)。预热 = rma 倍数 × n（ATR）+ 递推收敛余量 n。上下轨棘轮有路径依赖，不保证在预热内收敛；
        预热审计报不一致时用 ctx.need(更长, "supertrend") 加长预热。"""
        n = ind._check_n(n)
        self.need(ind.WARM["rma"] * n + n, f"supertrend({n},{mult})")
        return self._memo(("st", n, float(mult)), lambda: ind.supertrend(self.h, self.l, self.c, n, mult))

    def vwap(self, n: int):
        """滚动 VWAP（n 根，含当根）。预热 n。"""
        n = ind._check_n(n)
        self.need(n, f"vwap({n})")
        return self._memo(("vwap", n), lambda: ind.rolling_vwap(self.h, self.l, self.c, self.vol, n))

    def pivot_high(self, left: int, right: int):
        """(price, idx)，对齐到确认时刻 i+right。预热 left+right+1。"""
        l_, r_ = ind._check_lr(left, right)
        self.need(l_ + r_ + 1, f"pivot_high({l_},{r_})")
        return self._memo(("phigh", l_, r_), lambda: ind.pivot_high(self.h, l_, r_))

    def pivot_low(self, left: int, right: int):
        """(price, idx)，对齐到确认时刻 i+right。预热 left+right+1。"""
        l_, r_ = ind._check_lr(left, right)
        self.need(l_ + r_ + 1, f"pivot_low({l_},{r_})")
        return self._memo(("plow", l_, r_), lambda: ind.pivot_low(self.l, l_, r_))

    def shift(self, x, k: int):
        """向后错位 k 根（k<0 报错）。x 可以是 src 字符串或数组（bool 数组保持 bool）。"""
        if isinstance(x, str):
            key, arr = self._src(x)
        else:
            arr = np.asarray(x)
            if arr.ndim != 1 or arr.shape[0] != self.n:
                raise ValueError(f"shift 的数组长度必须等于 n={self.n}，收到 shape={arr.shape}。")
            self._keep[id(x)] = x
            key = ("arr", id(x))
        out = self._memo(("shift", key, int(k)), lambda: ind.shift(arr, k))
        self.need(int(k), f"shift({int(k)})")
        return out

    # ------------------------------------------------------------ 高周期
    def htf(self, tf, source: str = "resample") -> "HTF":
        """高周期视图。source='resample'：由本周期重采样；'exchange'：读仓库里该币该周期的交易所 K 线（对账用）。"""
        tf = cfg.norm_tf(tf)
        if source not in ("resample", "exchange"):
            raise ValueError(f"htf 的 source 只能是 'resample' 或 'exchange'，收到 {source!r}。")
        key = (tf, source)
        if key not in self._htf:
            if cfg.TF_MS[tf] <= self.bars.tf_ms:
                raise ValueError(f"htf 周期 {tf} 必须大于本周期 {self.tf}。")
            if cfg.TF_MS[tf] % self.bars.tf_ms != 0:
                raise ValueError(f"htf 周期 {tf} 必须是本周期 {self.tf} 的整数倍。")
            self._htf[key] = HTF(self, tf, source)
        return self._htf[key]


class HTF:
    """高周期 K 线在本周期时间轴上的视图。对齐规则：只取收盘时间 <= 本周期收盘时间的最后一根高周期 K。"""

    def __init__(self, ctx: Ctx, tf: str, source: str):
        self.ctx = ctx
        self.tf = tf
        self.source = source
        self.tf_ms = cfg.TF_MS[tf]
        self.ltf_ms = ctx.bars.tf_ms
        self.ratio = self.tf_ms // self.ltf_ms
        if source == "resample":
            raw = resample(ctx.bars, tf)
        else:
            raw = self._exchange(ctx, tf)
        self._raw = raw
        self.index = _ro(htf_index(ctx.ts, self.ltf_ms, raw.ts, self.tf_ms))
        self._valid = np.asarray(self.index >= 0)
        self._jj = np.where(self._valid, self.index, 0)
        self._cache: dict = {}

    @staticmethod
    def _exchange(ctx: Ctx, tf: str) -> Bars:
        b = ctx.bars
        # 父 Bars 已经通过阶段锁，这里直接读可见区间，不再重复检查（否则 val 会被自己的记录锁住）
        raw = _data._load_visible(b.sym, tf, b.phase, b.visible_end_ms)
        if ctx.n == 0 or raw.n == 0:
            return raw
        last_close = int(ctx.ts[-1]) + ctx.bars.tf_ms
        # 只保留收盘时间 <= 本周期最后一根收盘时间 的高周期 K：ts + tf_ms <= last_close
        return raw.window(None, last_close - raw.tf_ms + 1)

    # ------------------------------------------------------------ 原始与对齐
    @property
    def raw(self) -> Bars:
        return self._raw

    def align(self, arr_htf) -> np.ndarray:
        """把在高周期上算出的数组对齐到本周期（只取已收盘的那根；无则 NaN / False）。"""
        a = np.asarray(arr_htf)
        if a.shape[0] != self._raw.n:
            raise ValueError(f"align 的数组长度必须等于高周期 K 线数 {self._raw.n}，收到 {a.shape[0]}。")
        m = self.ctx.n
        if a.dtype == bool:
            out = np.zeros(m, dtype=bool)
        else:
            a = a.astype(np.float64)
            out = np.full(m, np.nan)
        if self._raw.n and self._valid.any():
            out[self._valid] = a[self._jj[self._valid]]
        return _ro(out)

    def _aligned(self, name: str):
        key = ("bar", name)
        if key not in self._cache:
            self._cache[key] = self.align(getattr(self._raw, name))
        return self._cache[key]

    @property
    def o(self):
        return self._aligned("o")

    @property
    def h(self):
        return self._aligned("h")

    @property
    def l(self):
        return self._aligned("l")

    @property
    def c(self):
        return self._aligned("c")

    @property
    def vol(self):
        return self._aligned("vol")

    # ------------------------------------------------------------ 指标（在高周期上算，再对齐）
    def _raw_src(self, src):
        if isinstance(src, str):
            if src in _SRC_BARS:
                return getattr(self._raw, src)
            if src == "hl2":
                return (self._raw.h + self._raw.l) / 2.0
            if src == "hlc3":
                return (self._raw.h + self._raw.l + self._raw.c) / 3.0
        raise ValueError(f"HTF 的 src 只能是 o/h/l/c/vol/hl2/hlc3 字符串，收到 {src!r}。")

    def _reg(self, mult: int, n: int, why: str) -> None:
        self.ctx.need((mult * n + 1) * self.ratio, f"htf {self.tf} {why}")

    def _ind(self, name: str, mult: int, n: int, src, fn, why: str):
        n = ind._check_n(n)
        self._reg(mult, n, f"{why}({n}) src={src}")
        key = (name, n, src)
        if key not in self._cache:
            self._cache[key] = self.align(fn(n, src))
        return self._cache[key]

    def ema(self, n: int, src: str = "c"):
        return self._ind("ema", ind.WARM["ema"], n, src, lambda k, s: ind.ema(self._raw_src(s), k), "ema")

    def sma(self, n: int, src: str = "c"):
        return self._ind("sma", ind.WARM["sma"], n, src, lambda k, s: ind.sma(self._raw_src(s), k), "sma")

    def rma(self, n: int, src: str = "c"):
        return self._ind("rma", ind.WARM["rma"], n, src, lambda k, s: ind.rma(self._raw_src(s), k), "rma")

    def atr(self, n: int = 14):
        return self._ind("atr", ind.WARM["rma"], n, "hlc",
                         lambda k, s: ind.atr(self._raw.h, self._raw.l, self._raw.c, k), "atr")

    def rsi(self, n: int = 14, src: str = "c"):
        return self._ind("rsi", ind.WARM["rma"], n, src, lambda k, s: ind.rsi(self._raw_src(s), k), "rsi")

    def rolling_max(self, n: int, src: str = "h"):
        return self._ind("rmax", ind.WARM["rolling"], n, src,
                         lambda k, s: ind.rolling_max(self._raw_src(s), k), "rolling_max")

    def rolling_min(self, n: int, src: str = "l"):
        return self._ind("rmin", ind.WARM["rolling"], n, src,
                         lambda k, s: ind.rolling_min(self._raw_src(s), k), "rolling_min")

    def prev_max(self, n: int, src: str = "h"):
        return self._ind("pmax", 1, n, src, lambda k, s: ind.prev_max(self._raw_src(s), k), "prev_max")

    def prev_min(self, n: int, src: str = "l"):
        return self._ind("pmin", 1, n, src, lambda k, s: ind.prev_min(self._raw_src(s), k), "prev_min")
