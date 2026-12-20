"""截面特征（features）：在面板上计算、按可见时刻对齐到每个币的 K 线。

feat(panel, p) -> DataFrame(date × symbol)，index 为面板行（收盘时刻）。
可见规则（因果）：面板行 r 的值只对「开盘时刻 >= r 的收盘时刻」的 K 线可见。
  例：日线特征在 D 日 16:00 收盘后产生，只从 D+1 开盘起可见；1H 面板特征在 10:30 收盘后，10:30 开始的 K 线可见。

前视审计：USBars.window() 会把 XSource 截断到窗口最后一根 K 线的开盘时刻，并在截断后的面板上重新计算特征，
因此面板层面的泄漏（例如用到未来行的全期均值做标准化）会让截断后的值改变而被审计发现。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vx.intent import Params


class FeatureError(ValueError):
    """截面特征注册或输出不合法（中文，说明怎么改）。"""


class XSource:
    def __init__(self, panel, feats: dict, *, cut_ms: int | None = None):
        self.panel = panel
        self.feats = dict(feats)
        self.cut_ms = cut_ms
        self._frames: dict = {}

    @property
    def names(self) -> list:
        return sorted(self.feats)

    def frame(self, name: str, p) -> pd.DataFrame:
        if name not in self.feats:
            raise KeyError(f"没有注册截面特征 {name!r}。已注册：{self.names}")
        key = (name, p)
        if key not in self._frames:
            out = self.feats[name](self.panel, p if p is not None else Params())
            if not isinstance(out, pd.DataFrame):
                raise FeatureError(f"特征 {name!r} 必须返回 DataFrame（date × symbol），收到 {type(out).__name__}。")
            if out.index.shape[0] and not out.index.equals(self.panel.index):
                out = out.reindex(index=self.panel.index)
            self._frames[key] = out.reindex(columns=self.panel.symbols)
        return self._frames[key]

    def values(self, name: str, p, bars) -> np.ndarray:
        """对齐到 bars（一个币的 USBars）：每根 K 线取「开盘 >= 面板行收盘」的最新行的值。"""
        df = self.frame(name, p)
        n = bars.n
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if bars.sym not in df.columns or self.panel.close_ts.shape[0] == 0:
            return np.full(n, np.nan)
        arr = df[bars.sym].to_numpy(dtype=np.float64)
        idx = np.searchsorted(self.panel.close_ts, np.asarray(bars.ts, dtype=np.int64), side="right") - 1
        out = np.full(n, np.nan)
        ok = idx >= 0
        out[ok] = arr[idx[ok]]
        return out

    def truncated(self, cut_ms: int) -> "XSource":
        return XSource(self.panel.truncate(int(cut_ms)), self.feats, cut_ms=int(cut_ms))
