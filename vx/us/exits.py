"""美股出场网格 Exits：在 vx.run.Exits 之上增加日内规则。

flat_at_close（默认 True）：每个交易日最后一根真实 K 线的收盘平仓（不留过夜仓）。
no_entry_last_min（默认 None）：距收盘不足 N 分钟的 K 线（按开始时刻）不进场。
其余参数（sl_mult / tp_R / be_R / be_off / trail / time_stop / partial）与加密货币 Exits 完全相同。
"""
from __future__ import annotations

from vx import run as _run


class Exits(_run.Exits):
    def __init__(self, sl_mult=1.0, tp_R=None, be_R=None, be_off=0.0, trail=None, time_stop=None, partial=None,
                 *, flat_at_close=True, no_entry_last_min=None):
        super().__init__(sl_mult=sl_mult, tp_R=tp_R, be_R=be_R, be_off=be_off, trail=trail,
                         time_stop=time_stop, partial=partial)
        if not isinstance(flat_at_close, bool):
            raise ValueError(f"flat_at_close 必须是 True / False，收到 {flat_at_close!r}。")
        if no_entry_last_min is not None:
            if isinstance(no_entry_last_min, bool) or not isinstance(no_entry_last_min, int) or no_entry_last_min < 0:
                raise ValueError(f"no_entry_last_min 必须是 >= 0 的整数（分钟）或 None，收到 {no_entry_last_min!r}。")
        self.flat_at_close = flat_at_close
        self.no_entry_last_min = no_entry_last_min

    def __repr__(self) -> str:
        return (f"Exits(共 {len(self)} 组出场配置，flat_at_close={self.flat_at_close}, "
                f"no_entry_last_min={self.no_entry_last_min})")
