"""pyref 的手工小场景测试。期望值的算式全部手写在测试里（不调用被测代码）。

运行（仓库根目录）：python3 -m pytest tests/test_pyref_micro.py -q
"""
import math
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_VX = os.path.abspath(os.path.join(_HERE, os.pardir))
for _p in (_HERE, _VX):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vx._layout import (  # noqa: E402
    C_BE_OFF, C_BE_R, C_NCFG, C_PT_FRAC, C_PT_R, C_SL_MULT, C_TIME_MINR, C_TIME_N, C_TP_R,
    C_TRAIL_MULT, C_TRAIL_START,
    E_CLOSE, E_LIMIT, E_NEXT_OPEN, E_STOP,
    INFO_NAMES, I_NINFO, I_ORD_PLACED, T_NCOL,
    R_BE, R_END, R_SIG, R_SL, R_TIME, R_TP, R_TRAIL,
    T_DIST, T_ENTRY_BAR, T_ENTRY_FILL, T_ENTRY_REF, T_EXIT_BAR, T_EXIT_FILL, T_FEE, T_FUNDING,
    T_GAP, T_GROSS_MID, T_MAKER, T_NET, T_PARTIAL, T_R, T_REASON, T_RET_BP, T_SIDE, T_SIG_BAR,
    T_SL0, T_SLIP, T_STOP_AT_EXIT, T_TP0,
    TP_ABS, TP_DIST, TP_NONE, TP_R,
)
from pyref import run_one_py  # noqa: E402
from fuzz_inputs import make_case, describe  # noqa: E402

NAN = float("nan")
INF = float("inf")
_CFG_NAMES = {
    "sl_mult": C_SL_MULT, "tp_r": C_TP_R, "be_r": C_BE_R, "be_off": C_BE_OFF,
    "trail_start": C_TRAIL_START, "trail_mult": C_TRAIL_MULT, "time_n": C_TIME_N,
    "time_minr": C_TIME_MINR, "pt_frac": C_PT_FRAC, "pt_r": C_PT_R,
}


def _cfg(**kw):
    c = np.full(C_NCFG, NAN, dtype=np.float64)
    c[C_SL_MULT] = 1.0  # 默认 1R = sl[s] = 1.0
    for k, v in kw.items():
        c[_CFG_NAMES[k]] = v
    return c


def _sparse(n, d, fill, dtype):
    a = np.full(n, fill, dtype=dtype)
    for k, v in d.items():
        a[k] = v
    return a


def _bars(rows):
    arr = np.array(rows, dtype=np.float64)
    return arr[:, 0].copy(), arr[:, 1].copy(), arr[:, 2].copy(), arr[:, 3].copy()


def _run(rows, **kw):
    """rows: [(o,h,l,c), ...]。kw 中 sig/px/tp/sl/atr/rate/xl/xs 可以是 {bar: value} 字典。"""
    O, H, L, C = _bars(rows)
    n = len(O)
    spec = {
        "sig": (0, np.int8), "px": (NAN, np.float64), "tp": (NAN, np.float64),
        "sl": (1.0, np.float64), "atr": (1.0, np.float64), "rate": (0.0, np.float64),
        "xl": (False, bool), "xs": (False, bool),
    }
    args = dict(
        ts=np.arange(n, dtype=np.int64) * 3_600_000, O=O, H=H, L=L, C=C,
        px=np.full(n, NAN), sl=np.ones(n), tp=np.full(n, NAN), atr=np.ones(n),
        sig=np.zeros(n, dtype=np.int8), xl=np.zeros(n, dtype=bool), xs=np.zeros(n, dtype=bool),
        rate=np.zeros(n), entry_mode=E_CLOSE, ttl=1, sl_abs=False, tp_mode=TP_NONE, use_x=False,
        fee_taker=0.0, fee_maker=0.0, slip=0.0, slip_limit=0.0, warm=0, end_flat=False,
        legacy_funding=True, cfg=_cfg(),
    )
    for key, val in kw.items():
        if key in spec and isinstance(val, dict):
            fill, dt = spec[key]
            args[key] = _sparse(n, val, fill, dt)
        else:
            args[key] = val
    trades, info = run_one_py(**args)
    return trades, dict(zip(INFO_NAMES, info.tolist()))


def _row(trades, i=0):
    assert trades.shape[0] > i, "没有成交记录"
    return trades[i]


def _approx(x):
    return pytest.approx(x, rel=1e-12, abs=1e-12)


FLAT = (100.0, 100.0, 100.0, 100.0)


# ============================================================ 进场与出场基础
def test_close_entry_tp_dist_exit_at_tp():
    rows = [(100, 100, 100, 100), (100, 100.5, 99.5, 100), (100, 101, 99.8, 100.5), (101, 102.5, 100.5, 102)]
    tr, info = _run(rows, sig={1: 1}, tp_mode=TP_DIST, tp={1: 2.0})
    assert tr.shape == (1, T_NCOL)
    r = _row(tr)
    # 成交 ref=100，无滑点 fill=100；dist=1*1=1；sl0=100-1=99；tp0=100+2=102
    assert r[T_SIDE] == 1 and r[T_SIG_BAR] == 1 and r[T_ENTRY_BAR] == 1 and r[T_EXIT_BAR] == 3
    assert r[T_ENTRY_FILL] == _approx(100.0) and r[T_DIST] == _approx(1.0)
    assert r[T_SL0] == _approx(99.0) and r[T_TP0] == _approx(102.0)
    # t3: 高 102.5 >= 102 触发止盈，mid=max(o=101, 102)=102，无跳空
    assert r[T_EXIT_FILL] == _approx(102.0) and r[T_REASON] == R_TP and r[T_GAP] == 0
    # gross = 1*(102-100) = 2
    assert r[T_NET] == _approx(2.0) and r[T_R] == _approx(2.0) and r[T_RET_BP] == _approx(200.0)
    assert r[T_STOP_AT_EXIT] == _approx(99.0)
    assert info["entries"] == 1 and info["gap_fills"] == 0 and info["sig_exits"] == 0


def test_close_tp_r_mode_uses_cfg_tp_r():
    rows = [(100, 100, 100, 100), (100, 100.5, 99.5, 100), (100, 101, 99.8, 100.5), (101, 102.5, 100.5, 102)]
    tr, _ = _run(rows, sig={1: 1}, tp_mode=TP_R, cfg=_cfg(tp_r=2.0))
    r = _row(tr)
    # TP_R: tp0 = fill + 1 * 2.0 * dist = 100 + 2 = 102
    assert r[T_TP0] == _approx(102.0) and r[T_REASON] == R_TP
    assert r[T_NET] == _approx(2.0)


def test_close_sl_gap_down_long():
    rows = [FLAT, FLAT, (97, 97.5, 96, 96.5)]
    tr, info = _run(rows, sig={1: 1})
    r = _row(tr)
    # 止损 99，开盘 97 已跌破：mid=min(97, 99)=97，跳空
    assert r[T_REASON] == R_SL and r[T_EXIT_FILL] == _approx(97.0)
    assert r[T_GAP] == 1 and r[T_EXIT_BAR] == 2
    # gross = 1*(97-100) = -3
    assert r[T_R] == _approx(-3.0) and r[T_NET] == _approx(-3.0)
    assert info["gap_fills"] == 1


def test_short_tp_dist_side_mirror():
    rows = [FLAT, FLAT, (99, 99.5, 97.5, 98.2)]
    tr, info = _run(rows, sig={1: -1}, tp_mode=TP_DIST, tp={1: 2.0})
    r = _row(tr)
    # 空头：sl0=100+1=101；tp0=100-2=98
    assert r[T_SIDE] == -1 and r[T_SL0] == _approx(101.0) and r[T_TP0] == _approx(98.0)
    # t2: 低 97.5 <= 98 触发止盈，mid=min(99, 98)=98；gross=-1*(98-100)=2
    assert r[T_REASON] == R_TP and r[T_EXIT_FILL] == _approx(98.0) and r[T_NET] == _approx(2.0)
    assert info["gap_fills"] == 0


# ============================================================ LIMIT / STOP / NEXT_OPEN 成交规则
def test_limit_must_cross_not_just_touch():
    rows = [FLAT, FLAT,
            (100, 100.5, 99.0, 100),     # 低 99 == 委托价 99：碰到不算
            (99.8, 100, 98.8, 99.2),     # 低 98.8 < 99：穿过，成交
            (99.2, 101, 99.0, 100.5)]    # 末根，段末强平于 100.5
    tr, info = _run(rows, entry_mode=E_LIMIT, ttl=3, sig={1: 1}, px={1: 99.0}, end_flat=True)
    r = _row(tr)
    # 成交价 ref=99（限价），maker；止损 98；t3 不触及止损
    assert r[T_ENTRY_BAR] == 3 and r[T_SIG_BAR] == 1 and r[T_ENTRY_REF] == _approx(99.0)
    assert r[T_ENTRY_FILL] == _approx(99.0) and r[T_MAKER] == 1
    assert r[T_REASON] == R_END and r[T_EXIT_BAR] == 4 and r[T_EXIT_FILL] == _approx(100.5)
    assert r[T_R] == _approx(1.5)
    assert info["orders_placed"] == 1 and info["orders_filled"] == 1 and info["orders_expired"] == 0


def test_limit_fill_on_expiry_boundary_bar_is_allowed():
    # 信号 t=1，ttl=2，有效到 t=3（含）。t=3 穿过 99 → 仍可成交
    rows = [FLAT, FLAT, FLAT, (100, 100, 98.5, 99.5)]
    tr, info = _run(rows, entry_mode=E_LIMIT, ttl=2, sig={1: 1}, px={1: 99.0}, end_flat=False)
    assert tr.shape[0] == 0  # 未平仓，不记成交
    assert info["orders_filled"] == 1 and info["orders_expired"] == 0
    assert info["entries"] == 1 and info["open_at_end"] == 1


def test_limit_expired_before_touch():
    # ttl=1：有效到 t=2。t=3 才穿过，但已过期
    rows = [FLAT, FLAT, FLAT, (100, 100, 98, 99)]
    tr, info = _run(rows, entry_mode=E_LIMIT, ttl=1, sig={1: 1}, px={1: 99.0}, end_flat=False)
    assert tr.shape[0] == 0
    assert info["orders_expired"] == 1 and info["orders_filled"] == 0 and info["entries"] == 0


def test_limit_fill_bar_checks_only_stop_not_tp():
    # 成交当根（t=2）最高价 100 已超过止盈 99.5，但 LIMIT 成交当根不查止盈
    rows = [FLAT, FLAT, (100, 100, 98.5, 99.5), (99.5, 100, 99, 99.8)]
    tr, info = _run(rows, entry_mode=E_LIMIT, ttl=3, sig={1: 1}, px={1: 99.0},
                    tp_mode=TP_DIST, tp={1: 0.5})
    r = _row(tr)
    # 成交 t=2，ref=99，sl0=98，tp0=99.5；t=2 的低 98.5 > 98，不止损
    assert r[T_ENTRY_BAR] == 2 and r[T_TP0] == _approx(99.5)
    # t=3：高 100 >= 99.5 触发止盈，mid=max(99.5, 99.5)=99.5，gross=0.5
    assert r[T_EXIT_BAR] == 3 and r[T_REASON] == R_TP and r[T_EXIT_FILL] == _approx(99.5)
    assert r[T_R] == _approx(0.5)
    assert info["both_stop_first"] == 0


def test_limit_fill_bar_stop_hit_is_at_stop_price():
    # 成交当根（t=2）低 97.5 <= 止损 98：按止损价 98 平掉，原因 SL
    rows = [FLAT, FLAT, (100, 100, 97.5, 98)]
    tr, info = _run(rows, entry_mode=E_LIMIT, ttl=3, sig={1: 1}, px={1: 99.0},
                    tp_mode=TP_DIST, tp={1: 0.5})
    r = _row(tr)
    assert r[T_ENTRY_BAR] == 2 and r[T_EXIT_BAR] == 2 and r[T_REASON] == R_SL
    assert r[T_EXIT_FILL] == _approx(98.0)
    # gross = 98 - 99 = -1
    assert r[T_R] == _approx(-1.0)
    assert info["both_stop_first"] == 0  # LIMIT 成交当根不查止盈，所以不计同根冲突


def test_limit_short_side():
    rows = [FLAT, (100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100.2),
            (100.5, 101.2, 100.2, 101), (101, 101.5, 100, 100.5)]
    tr, _ = _run(rows, entry_mode=E_LIMIT, ttl=3, sig={1: -1}, px={1: 101.0}, end_flat=True)
    r = _row(tr)
    # 空头限价在收盘之上：t=2 最高 100.5 未超过 101；t=3 最高 101.2 > 101 成交
    assert r[T_SIDE] == -1 and r[T_ENTRY_BAR] == 3 and r[T_ENTRY_FILL] == _approx(101.0)
    assert r[T_SL0] == _approx(102.0) and r[T_MAKER] == 1
    # 段末 mid=100.5，gross=-1*(100.5-101)=0.5
    assert r[T_REASON] == R_END and r[T_R] == _approx(0.5)


def test_limit_illegal_px_not_placed():
    rows = [(100, 100.5, 99.5, 100)] * 5
    tr, info = _run(rows, entry_mode=E_LIMIT, ttl=2, sig={1: 1, 3: 1}, px={1: 101.0, 3: NAN})
    # t=1：多头限价 101 不在收盘 100 下方 → 非法；t=3：NaN → 非法
    assert info["bad_orders"] == 2 and info["orders_placed"] == 0
    assert info["entries"] == 0 and tr.shape[0] == 0


def test_illegal_order_keeps_old_order():
    rows = [FLAT, FLAT, (100, 100.5, 99.5, 100), (100, 100, 98.8, 99.2), (99.2, 100.5, 99.0, 100.5)]
    tr, info = _run(rows, entry_mode=E_LIMIT, ttl=5, sig={1: 1, 2: 1}, px={1: 99.0, 2: NAN},
                    end_flat=True)
    # t=2 的新信号非法：不替换，旧委托 px=99 保留，t=3 成交
    assert info["bad_orders"] == 1 and info["orders_replaced"] == 0 and info["orders_placed"] == 1
    r = _row(tr)
    assert r[T_SIG_BAR] == 1 and r[T_ENTRY_BAR] == 3 and r[T_ENTRY_REF] == _approx(99.0)
    assert r[T_REASON] == R_END and r[T_R] == _approx(1.5)


def test_expire_then_new_signal_same_bar():
    rows = [FLAT,
            FLAT,                                   # t=1 信号（px 99）
            (100, 100.5, 100, 100),                 # t=2 有效但未穿过
            (100, 100, 99.5, 100),                  # t=3 旧委托过期；同根新信号（px 98）
            (99.5, 99.8, 97.5, 98.2),               # t=4 穿过 98 成交
            (98.2, 98.5, 97.8, 98.4)]               # t=5 末根，段末强平
    tr, info = _run(rows, entry_mode=E_LIMIT, ttl=1, sig={1: 1, 3: 1}, px={1: 99.0, 3: 98.0},
                    end_flat=True)
    assert info["orders_expired"] == 1 and info["orders_placed"] == 2 and info["orders_filled"] == 1
    r = _row(tr)
    assert r[T_SIG_BAR] == 3 and r[T_ENTRY_BAR] == 4 and r[T_ENTRY_REF] == _approx(98.0)
    assert r[T_SL0] == _approx(97.0)
    assert r[T_REASON] == R_END and r[T_R] == _approx(0.4)


def test_stop_entry_gap_up_fills_at_open():
    rows = [FLAT, FLAT, (102, 103, 101.5, 102.5), (102.5, 102.8, 100.5, 101)]
    tr, info = _run(rows, entry_mode=E_STOP, ttl=5, sig={1: 1}, px={1: 101.0})
    r = _row(tr)
    # 突破触发 101，开盘已 102：成交价 max(102, 101)=102，止损 101
    assert r[T_ENTRY_BAR] == 2 and r[T_ENTRY_REF] == _approx(102.0) and r[T_SL0] == _approx(101.0)
    # t=3：低 100.5 <= 101，mid=min(102.5, 101)=101，不跳空
    assert r[T_REASON] == R_SL and r[T_EXIT_FILL] == _approx(101.0) and r[T_GAP] == 0
    assert r[T_R] == _approx(-1.0)
    assert info["gap_fills"] == 0 and info["orders_filled"] == 1


def test_stop_short_gap_down_fills_at_open():
    rows = [FLAT, FLAT, (98.5, 98.8, 98, 98.2), (98.2, 98.4, 97.9, 98)]
    tr, _ = _run(rows, entry_mode=E_STOP, ttl=3, sig={1: -1}, px={1: 99.0}, end_flat=True)
    r = _row(tr)
    # 空头突破：低 98 <= 99 触发，成交 min(98.5, 99)=98.5
    assert r[T_SIDE] == -1 and r[T_ENTRY_REF] == _approx(98.5) and r[T_SL0] == _approx(99.5)
    # 段末 mid=98，gross=-1*(98-98.5)=0.5
    assert r[T_REASON] == R_END and r[T_R] == _approx(0.5)


def test_stop_fill_bar_direct_stop_check():
    # 成交当根 t=2 同时满足：触发 STOP 成交，且 低 99 <= 止损 100 → 同根止损，mid=止损价
    rows = [FLAT, FLAT, (101, 102, 99, 101.5)]
    tr, info = _run(rows, entry_mode=E_STOP, ttl=3, sig={1: 1}, px={1: 101.0})
    r = _row(tr)
    assert r[T_ENTRY_BAR] == 2 and r[T_ENTRY_REF] == _approx(101.0) and r[T_SL0] == _approx(100.0)
    assert r[T_EXIT_BAR] == 2 and r[T_REASON] == R_SL and r[T_EXIT_FILL] == _approx(100.0)
    assert r[T_R] == _approx(-1.0) and r[T_GAP] == 0
    assert info["both_stop_first"] == 0


def test_next_open_fill_bar_same_bar_sl_and_tp_stop_wins():
    rows = [FLAT, FLAT, (100.5, 102, 99.5, 101)]
    tr, info = _run(rows, entry_mode=E_NEXT_OPEN, sig={1: 1}, tp_mode=TP_DIST, tp={1: 1.0})
    r = _row(tr)
    # 下一根开盘 100.5 成交；sl0=99.5，tp0=101.5；同根 低 99.5<=99.5 且 高 102>=101.5 → 按止损
    assert r[T_ENTRY_BAR] == 2 and r[T_ENTRY_REF] == _approx(100.5)
    assert r[T_SL0] == _approx(99.5) and r[T_TP0] == _approx(101.5)
    assert r[T_REASON] == R_SL and r[T_EXIT_FILL] == _approx(99.5) and r[T_R] == _approx(-1.0)
    assert info["both_stop_first"] == 1 and info["orders_filled"] == 1


def test_replacement_then_fill_uses_new_order():
    rows = [FLAT,
            FLAT,                                   # t=1：挂 px=101
            (100, 100.8, 99.8, 100.5),              # t=2：未触发旧委托；新信号 px=102 替换
            (100.5, 101.5, 100.5, 101.2),           # t=3：未到 102
            (101, 102.5, 101.6, 102.2),             # t=4：触发 102 成交
            (102.2, 103.5, 102, 103)]               # t=5 末根
    tr, info = _run(rows, entry_mode=E_STOP, ttl=5, sig={1: 1, 2: 1}, px={1: 101.0, 2: 102.0},
                    end_flat=True)
    assert info["orders_replaced"] == 1 and info["orders_placed"] == 2 and info["orders_filled"] == 1
    r = _row(tr)
    assert r[T_SIG_BAR] == 2 and r[T_ENTRY_BAR] == 4 and r[T_ENTRY_REF] == _approx(102.0)
    assert r[T_SL0] == _approx(101.0)
    assert r[T_REASON] == R_END and r[T_R] == _approx(1.0)


# ============================================================ 第 2 节合法性
def test_sl_abs_long_valid_and_stops_at_abs_price():
    rows = [FLAT, FLAT, (100, 100.5, 98.5, 99)]
    tr, _ = _run(rows, sig={1: 1}, sl_abs=True, sl=np.full(3, 99.0))
    r = _row(tr)
    # 绝对价止损 99：dist=1*(100-99)=1；t=2 低 98.5 <= 99，mid=min(100, 99)=99
    assert r[T_SL0] == _approx(99.0) and r[T_DIST] == _approx(1.0)
    assert r[T_REASON] == R_SL and r[T_EXIT_FILL] == _approx(99.0) and r[T_R] == _approx(-1.0)


def test_sl_abs_wrong_side_and_nan_are_bad_orders():
    rows = [(100, 100.5, 99.5, 100)] * 5
    sl = np.array([99.0, 99.0, 99.0, NAN, 99.0])  # 空头 t=1 止损在下方（错误一侧）；t=3 NaN
    tr, info = _run(rows, sig={1: -1, 3: -1}, sl_abs=True, sl=sl)
    assert info["bad_orders"] == 2 and info["entries"] == 0 and tr.shape[0] == 0


def test_distance_mode_bad_sl_counted():
    rows = [(100, 100.5, 99.5, 100)] * 5
    sl = np.array([1.0, NAN, 1.0, 0.0, 1.0])  # t=1 距离 NaN；t=3 距离 0
    tr, info = _run(rows, sig={1: 1, 3: -1}, sl=sl)
    assert info["bad_orders"] == 2 and info["entries"] == 0 and tr.shape[0] == 0


def test_tp_abs_wrong_side_is_bad_and_nan_means_no_tp():
    rows = [FLAT, (100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100),
            (101, 104, 101, 104)]
    tr, info = _run(rows, sig={1: 1, 3: 1}, tp_mode=TP_ABS, tp={1: 99.0}, end_flat=True)
    # t=1：多头止盈 99 < 成交价 100 → 非法；t=3：tp NaN → 合法，无止盈
    assert info["bad_orders"] == 1 and info["entries"] == 1
    r = _row(tr)
    assert r[T_ENTRY_BAR] == 3 and math.isnan(r[T_TP0])
    assert r[T_REASON] == R_END and r[T_R] == _approx(4.0)


def test_tp_dist_nonpositive_is_bad():
    rows = [FLAT, (100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100)]
    tr, info = _run(rows, sig={1: 1}, tp_mode=TP_DIST, tp={1: 0.0})
    assert info["bad_orders"] == 1 and info["entries"] == 0 and tr.shape[0] == 0


# ============================================================ 保本 / 移动止损 / 时间止损
def test_breakeven_moves_stop_then_exits_at_be_level():
    rows = [FLAT, FLAT, (100, 101.2, 100, 101), (100.5, 100.8, 100, 100.5)]
    tr, info = _run(rows, sig={1: 1}, cfg=_cfg(be_r=1.0, be_off=0.001))
    r = _row(tr)
    # t=2 高 101.2 >= thr=100+1*1=101 → 止损移到 100*(1+0.001)=100.1
    # t=3 低 100 <= 100.1：mid=min(100.5, 100.1)=100.1
    assert r[T_REASON] == R_BE and r[T_STOP_AT_EXIT] == _approx(100 * (1 + 0.001))
    assert r[T_EXIT_FILL] == _approx(100 * (1 + 0.001))
    assert r[T_R] == _approx(100 * (1 + 0.001) - 100.0)
    assert info["be_moves"] == 1 and r[T_GAP] == 0


def test_trail_moves_and_never_loosens():
    rows = [FLAT, FLAT,
            (100, 102, 100.5, 101.5),        # t=2：hh=102 >= 100+1 → cand=102-2*0.5=101 上移
            (101.5, 101.5, 101.2, 101.4),    # t=3：hh 仍 102，cand=101 不 > 101，不移
            (101.4, 101.6, 100.8, 101)]      # t=4：低 100.8 <= 101 → 移动止损出场
    tr, info = _run(rows, sig={1: 1}, atr=np.full(5, 0.5), cfg=_cfg(trail_start=1.0, trail_mult=2.0))
    r = _row(tr)
    assert r[T_REASON] == R_TRAIL and r[T_STOP_AT_EXIT] == _approx(101.0)
    assert r[T_EXIT_FILL] == _approx(101.0) and r[T_R] == _approx(1.0)
    assert info["trail_moves"] == 1


def _time_rows():
    return [FLAT,
            FLAT,                               # t=1 信号，成交于 100
            (100, 100.5, 99.6, 100.2),
            (100.2, 100.6, 99.8, 100.3),
            (100.3, 100.9, 100.1, 100.4),       # t=4：持仓 3 根，浮动 0.4
            (100.4, 100.6, 100.2, 100.3)]       # t=5


def test_time_stop_unconditional():
    rows = _time_rows()[:5]
    tr, info = _run(rows, sig={1: 1}, cfg=_cfg(time_n=3, time_minr=INF))
    r = _row(tr)
    assert r[T_REASON] == R_TIME and r[T_EXIT_BAR] == 4
    assert r[T_EXIT_FILL] == _approx(100.4) and r[T_R] == _approx(0.4)
    assert info["time_exits"] == 1


def test_time_stop_conditional_threshold():
    # 浮动 0.4 < minR 0.5 → 平
    tr, info = _run(_time_rows(), sig={1: 1}, cfg=_cfg(time_n=3, time_minr=0.5), end_flat=True)
    r = _row(tr)
    assert r[T_REASON] == R_TIME and r[T_EXIT_BAR] == 4 and info["time_exits"] == 1
    # minR=0：浮动 0.4、0.3 都 >= 0，不触发；段末强平于 100.3
    tr, info = _run(_time_rows(), sig={1: 1}, cfg=_cfg(time_n=3, time_minr=0.0), end_flat=True)
    r = _row(tr)
    assert r[T_REASON] == R_END and r[T_EXIT_BAR] == 5
    assert r[T_EXIT_FILL] == _approx(100.3) and r[T_R] == _approx(0.3)
    assert info["time_exits"] == 0 and info["end_closed"] == 1


# ============================================================ 分批止盈 / 同根冲突
def test_partial_then_signal_exit_sums_segments():
    rows = [FLAT, FLAT, (100, 101.5, 100, 101), (101, 102.5, 100.5, 102)]
    tr, info = _run(rows, sig={1: 1}, cfg=_cfg(pt_frac=0.5, pt_r=1.0), use_x=True, xl={3: True})
    r = _row(tr)
    # t=2 高 101.5 >= pt 101：mid=101，q=0.5，gross+=0.5*1
    # t=3 信号平仓剩余 0.5 于 c=102：gross+=0.5*2
    assert r[T_REASON] == R_SIG and r[T_PARTIAL] == 1
    assert r[T_GROSS_MID] == _approx(0.5 * 1 + 0.5 * 2) and r[T_R] == _approx(1.5)
    assert r[T_EXIT_FILL] == _approx(102.0) and r[T_EXIT_BAR] == 3
    assert info["partial_taken"] == 1 and info["sig_exits"] == 1


def test_partial_and_tp_same_bar_partial_first_then_tp():
    rows = [FLAT, FLAT, (100, 102.5, 100, 102)]
    tr, info = _run(rows, sig={1: 1}, cfg=_cfg(pt_frac=0.5, pt_r=1.0), tp_mode=TP_DIST, tp={1: 2.0})
    r = _row(tr)
    # 分批 0.5 @ max(100,101)=101；剩余 0.5 止盈 @ max(100,102)=102
    assert r[T_REASON] == R_TP and r[T_PARTIAL] == 1 and r[T_EXIT_BAR] == 2
    assert r[T_R] == _approx(0.5 * 1 + 0.5 * 2)
    assert info["both_stop_first"] == 0 and info["partial_taken"] == 1


def test_sl_and_pt_same_bar_sl_wins_full_close():
    rows = [FLAT, FLAT, (100, 101.5, 98.5, 100)]
    tr, info = _run(rows, sig={1: 1}, cfg=_cfg(pt_frac=0.5, pt_r=1.0))
    r = _row(tr)
    # 同根止损和分批都碰到：按止损，全部平于 min(100, 99)=99，不分批
    assert r[T_REASON] == R_SL and r[T_EXIT_FILL] == _approx(99.0) and r[T_R] == _approx(-1.0)
    assert r[T_PARTIAL] == 0
    assert info["both_stop_first"] == 1 and info["partial_taken"] == 0


def test_gap_tp_long_fills_at_open():
    rows = [FLAT, FLAT, (102, 103, 101.5, 102.5)]
    tr, info = _run(rows, sig={1: 1}, tp_mode=TP_DIST, tp={1: 1.0})
    r = _row(tr)
    # 止盈 101，开盘 102：mid=max(102, 101)=102，跳空
    assert r[T_REASON] == R_TP and r[T_EXIT_FILL] == _approx(102.0) and r[T_GAP] == 1
    assert r[T_R] == _approx(2.0) and info["gap_fills"] == 1


def test_gap_sl_short_fills_at_open():
    rows = [FLAT, FLAT, (102, 103, 101.8, 102.5)]
    tr, info = _run(rows, sig={1: -1})
    r = _row(tr)
    # 空头止损 101，开盘 102 已高于止损：mid=max(102, 101)=102，跳空
    assert r[T_REASON] == R_SL and r[T_EXIT_FILL] == _approx(102.0) and r[T_GAP] == 1
    assert r[T_R] == _approx(-2.0) and info["gap_fills"] == 1


# ============================================================ 信号 / 预热 / 持仓 / 段末 拦截
def test_signal_exit_bar_blocks_new_entry_same_bar():
    rows = [FLAT, (100, 100.5, 99.5, 100), (100, 100.5, 99.5, 100.5), (100.5, 100.5, 100.5, 100.5)]
    tr, info = _run(rows, sig={1: 1, 2: 1}, use_x=True, xl={2: True})
    # t=2 信号平仓于 100.5，同根的新多头信号被 exit_bar 拦下
    assert tr.shape[0] == 1 and _row(tr)[T_R] == _approx(0.5) and _row(tr)[T_REASON] == R_SIG
    assert info["blocked_exit_bar"] == 1 and info["entries"] == 1 and info["sig_exits"] == 1


def test_warm_blocks_entry_decisions():
    rows = [(100, 100.5, 99.5, 100)] * 4 + [(100, 100.5, 99.5, 101)]
    tr, info = _run(rows, sig={1: 1, 2: 1, 3: 1}, warm=3, end_flat=True)
    assert info["blocked_warmup"] == 2 and info["entries"] == 1
    r = _row(tr)
    assert r[T_SIG_BAR] == 3 and r[T_ENTRY_BAR] == 3 and r[T_R] == _approx(1.0)


def test_in_position_blocks_signal():
    rows = [(100, 100.5, 99.5, 100)] * 4 + [(100, 100.5, 99.5, 100.5)]
    tr, info = _run(rows, sig={1: 1, 3: 1}, end_flat=True)
    assert info["blocked_in_position"] == 1 and info["entries"] == 1 and tr.shape[0] == 1
    assert _row(tr)[T_R] == _approx(0.5) and _row(tr)[T_SIG_BAR] == 1


def test_end_flat_blocks_last_bar_entry_in_close_mode():
    rows = [(100, 100.5, 99.5, 100)] * 4
    tr, info = _run(rows, sig={3: 1}, end_flat=True)
    assert info["blocked_last_bar"] == 1 and info["entries"] == 0 and tr.shape[0] == 0


def test_end_flat_false_open_at_end_vs_true_closes():
    rows = [FLAT, (100, 100.5, 99.5, 100), FLAT, (100, 100.5, 99.5, 101)]
    tr, info = _run(rows, sig={1: 1}, end_flat=False)
    assert tr.shape[0] == 0 and info["entries"] == 1 and info["open_at_end"] == 1
    assert info["end_closed"] == 0
    tr, info = _run(rows, sig={1: 1}, end_flat=True)
    r = _row(tr)
    assert r[T_REASON] == R_END and r[T_EXIT_BAR] == 3 and r[T_EXIT_FILL] == _approx(101.0)
    assert r[T_R] == _approx(1.0)
    assert info["end_closed"] == 1 and info["open_at_end"] == 0


# ============================================================ 资金费
def _funding_rows():
    return [FLAT,
            (100, 100.5, 99.5, 100),             # t=1 信号，成交于 100
            (100, 100.5, 99.5, 100),             # t=2 结算点
            (100, 101.5, 100.5, 101)]            # t=3 信号平仓于 101


def test_funding_close_legacy_true_charges_settle_bar_after_entry():
    rows = _funding_rows()
    tr, info = _run(rows, sig={1: 1}, rate={1: 0.002, 2: 0.001}, use_x=True, xl={3: True},
                    legacy_funding=True)
    r = _row(tr)
    # t=1 的费率不收（仓位那时尚未持有）；t=2 收 side*rate*qty*o = 1*0.001*1*100 = 0.1
    assert r[T_FUNDING] == _approx(0.001 * 100.0)
    assert r[T_R] == _approx((101 - 100) - 0.001 * 100.0)
    assert info["funding_charges"] == 1


def test_funding_close_legacy_false_skips_settle_bar_right_after_entry():
    rows = _funding_rows()
    tr, info = _run(rows, sig={1: 1}, rate={1: 0.002, 2: 0.001}, use_x=True, xl={3: True},
                    legacy_funding=False)
    r = _row(tr)
    # 进场后下一根是结算点：不收
    assert r[T_FUNDING] == _approx(0.0) and r[T_R] == _approx(1.0)
    assert info["funding_charges"] == 0


def test_funding_next_open_sign_and_fill_bar_not_charged():
    rows = [FLAT,
            FLAT,                                # t=1 信号；t=2 以开盘 100 成交
            (100, 100.5, 99.5, 100),             # t=2 成交当根，费率 0.01 不收
            (101, 101.5, 100.5, 101),            # t=3 费率 -0.001：多头收到，cost=-0.101
            (101, 102.5, 100.8, 102)]            # t=4 信号平仓于 102
    tr, info = _run(rows, entry_mode=E_NEXT_OPEN, sig={1: 1}, rate={2: 0.01, 3: -0.001},
                    use_x=True, xl={4: True})
    r = _row(tr)
    assert r[T_ENTRY_BAR] == 2 and r[T_ENTRY_REF] == _approx(100.0)
    assert r[T_FUNDING] == _approx(-0.001 * 101.0)
    assert r[T_R] == _approx((102 - 100) - (-0.001 * 101.0))
    assert info["funding_charges"] == 1


# ============================================================ 成本
def test_fees_and_slippage_hand_computed():
    rows = [FLAT, FLAT, (101.5, 102.5, 101, 102)]
    tr, info = _run(rows, sig={1: 1}, slip=0.001, fee_taker=0.0005,
                    tp_mode=TP_DIST, tp={1: 2.0})
    r = _row(tr)
    fill_in = 100 * (1 + 1 * 0.001)            # 100.1
    dist = 1.0
    tp0 = fill_in + 1 * 2.0                    # 102.1
    fill_x = tp0 * (1 - 1 * 0.001)             # 止盈段的成交价（吃单滑点）
    gross = 1 * 1.0 * (fill_x - fill_in)
    gross_mid = 1 * 1.0 * (tp0 - 100)
    fee = 0.0005 * fill_in + 0.0005 * 1.0 * fill_x
    net = gross - fee
    assert r[T_ENTRY_FILL] == _approx(fill_in)
    assert r[T_EXIT_FILL] == _approx(fill_x)
    assert r[T_TP0] == _approx(tp0) and r[T_DIST] == _approx(dist)
    assert r[T_GROSS_MID] == _approx(gross_mid)
    assert r[T_SLIP] == _approx(gross_mid - gross)            # 入场滑点 + 出场滑点
    assert r[T_SLIP] == _approx(0.1 + 0.1021)
    assert r[T_FEE] == _approx(fee)
    assert r[T_NET] == _approx(net)
    assert r[T_R] == _approx(net / dist)
    assert r[T_RET_BP] == _approx(net / fill_in * 1e4)
    assert r[T_MAKER] == 0


def test_maker_limit_uses_slip_limit_and_fee_maker():
    rows = [FLAT, FLAT, (100, 100, 98.9, 99.5), (99.5, 100, 99, 100)]
    tr, info = _run(rows, entry_mode=E_LIMIT, ttl=3, sig={1: 1}, px={1: 99.0},
                    slip=0.001, slip_limit=0.0002, fee_maker=0.0001, fee_taker=0.0005,
                    end_flat=True)
    r = _row(tr)
    fill_in = 99 * (1 + 1 * 0.0002)
    sl0 = fill_in - 1.0
    assert r[T_MAKER] == 1 and r[T_ENTRY_REF] == _approx(99.0)
    assert r[T_ENTRY_FILL] == _approx(fill_in) and r[T_SL0] == _approx(sl0)
    fill_x = 100 * (1 - 1 * 0.001)             # 段末 mid=100，吃单滑点
    gross = 1 * 1.0 * (fill_x - fill_in)
    gross_mid = 1 * 1.0 * (100 - 99)
    fee = 0.0001 * fill_in + 0.0005 * 1.0 * fill_x
    net = gross - fee
    assert r[T_REASON] == R_END and r[T_EXIT_FILL] == _approx(fill_x)
    assert r[T_SLIP] == _approx(gross_mid - gross) and r[T_SLIP] == _approx(0.0198 + 0.1)
    assert r[T_FEE] == _approx(fee) and r[T_NET] == _approx(net)
    assert r[T_R] == _approx(net)


# ============================================================ 随机场景：冒烟与不变式
def _check_trade_invariants(seed, case, tr, info):
    n = len(case["O"])
    desc = describe(case)
    I = dict(zip(INFO_NAMES, info.tolist()))
    assert tr.dtype == np.float64 and tr.ndim == 2 and tr.shape[1] == T_NCOL, desc
    assert info.dtype == np.int64 and info.shape == (I_NINFO,), desc
    # 计数：入场笔数 = 成交笔数 + 期末未平笔数
    assert I["entries"] == tr.shape[0] + I["open_at_end"], (seed, desc)
    assert I["open_at_end"] in (0, 1), (seed, desc)
    if case["end_flat"]:
        assert I["open_at_end"] == 0, (seed, desc)
    entry_mode = case["entry_mode"]
    for i in range(tr.shape[0]):
        r = tr[i]
        gross_mid, slip, fee = r[T_GROSS_MID], r[T_SLIP], r[T_FEE]
        fund, net, dist, fill = r[T_FUNDING], r[T_NET], r[T_DIST], r[T_ENTRY_FILL]
        # 净盈亏 = gross_mid - slip - fee - funding（相对 1e-12，尺度取成交价）
        assert abs(net - (gross_mid - slip - fee - fund)) <= 1e-12 * max(1.0, abs(fill)), (seed, i, desc)
        # R == NET / DIST
        assert r[T_R] == pytest.approx(net / dist, rel=1e-12, abs=0.0), (seed, i, desc)
        assert r[T_RET_BP] == pytest.approx(net / fill * 1e4, rel=1e-12, abs=0.0), (seed, i, desc)
        assert dist > 0 and math.isfinite(dist), (seed, i, desc)
        assert slip >= -1e-12 * max(1.0, abs(fill)), (seed, i, desc)
        assert r[T_SIDE] in (1.0, -1.0), (seed, i, desc)
        assert r[T_SIG_BAR] <= r[T_ENTRY_BAR] <= r[T_EXIT_BAR] < n, (seed, i, desc)
        if entry_mode == E_CLOSE:
            assert r[T_ENTRY_BAR] == r[T_SIG_BAR], (seed, i, desc)
        else:
            assert r[T_ENTRY_BAR] > r[T_SIG_BAR], (seed, i, desc)
        assert r[T_REASON] in (0, 1, 2, 3, 4, 5, 6), (seed, i, desc)
        if r[T_REASON] == R_END:
            assert r[T_EXIT_BAR] == n - 1 and case["end_flat"], (seed, i, desc)
        assert r[T_GAP] in (0.0, 1.0) and r[T_PARTIAL] in (0.0, 1.0), (seed, i, desc)
        assert r[T_MAKER] == (1.0 if entry_mode == E_LIMIT else 0.0), (seed, i, desc)
        assert math.isfinite(r[T_EXIT_FILL]) and math.isfinite(r[T_STOP_AT_EXIT]), (seed, i, desc)
        if i + 1 < tr.shape[0]:
            nxt = tr[i + 1]
            if entry_mode == E_CLOSE:
                assert nxt[T_ENTRY_BAR] > r[T_EXIT_BAR], (seed, i, desc)
            else:
                assert nxt[T_ENTRY_BAR] >= r[T_EXIT_BAR], (seed, i, desc)


def test_fuzz_smoke_seeds_0_299():
    total = 0
    for seed in range(300):
        case = make_case(seed)
        tr, info = run_one_py(**case)
        _check_trade_invariants(seed, case, tr, info)
        total += tr.shape[0]
    assert total > 0


def test_make_case_deterministic_dtypes_and_keys():
    keys = {"ts", "O", "H", "L", "C", "sig", "px", "sl", "tp", "atr", "xl", "xs", "rate",
            "entry_mode", "ttl", "sl_abs", "tp_mode", "use_x", "fee_taker", "fee_maker", "slip",
            "slip_limit", "warm", "end_flat", "legacy_funding", "cfg"}
    for seed in range(10):
        a = make_case(seed)
        b = make_case(seed)
        assert set(a.keys()) == keys
        for k in keys:
            if isinstance(a[k], np.ndarray):
                assert np.array_equal(a[k], b[k], equal_nan=(a[k].dtype.kind == "f")), (seed, k)
            else:
                assert a[k] == b[k], (seed, k)
        assert a["ts"].dtype == np.int64 and a["sig"].dtype == np.int8
        assert a["xl"].dtype == bool and a["xs"].dtype == bool
        for k in ("O", "H", "L", "C", "px", "sl", "tp", "atr", "rate", "cfg"):
            assert a[k].dtype == np.float64 and a[k].flags["C_CONTIGUOUS"], (seed, k)
        for k in ("entry_mode", "ttl", "tp_mode", "warm"):
            assert type(a[k]) is int, (seed, k)
        for k in ("sl_abs", "use_x", "end_flat", "legacy_funding"):
            assert type(a[k]) is bool, (seed, k)
        for k in ("fee_taker", "fee_maker", "slip", "slip_limit"):
            assert type(a[k]) is float, (seed, k)
        assert len(a["cfg"]) == C_NCFG
        assert "entry=" in describe(a)
