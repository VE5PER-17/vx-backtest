"""vx 内核的手工场景测试：几根到十几根 K 线，期望值在测试里按 SEMANTICS.md 手工算出（不调用内核生成期望）。

约定：fee_taker=0.001，fee_maker=0.0005，slip=0.001，slip_limit=0，sl_mult=1（距离 = sl[s]）。
"""
import math
import os
import sys

import numpy as np
import pytest

VX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if VX not in sys.path:
    sys.path.insert(0, VX)

from vx import _layout as L  # noqa: E402
from vx import kernel as K  # noqa: E402

FEE, FEE_M, SLIP = 0.001, 0.0005, 0.001
NAN = float("nan")
TOL = 1e-9


def ts_of(n):
    return np.arange(n, dtype=np.int64) * 3_600_000


def run(O, H, L_, C, sig, sl, *, cfg=None, **kw):
    """调用 simulate 的统一入口（默认 end_flat=False，避免期末强平干扰只关心单笔的测试）。"""
    n = len(C)
    args = dict(fee_taker=FEE, fee_maker=FEE_M, slip=SLIP, slip_limit=0.0, end_flat=False,
                legacy_funding=False, warm=0)
    args.update(kw)
    tr, info = K.simulate(ts_of(n), np.asarray(O, float), np.asarray(H, float), np.asarray(L_, float),
                          np.asarray(C, float), np.asarray(sig, np.int8), sl=np.asarray(sl, float),
                          cfg=cfg if cfg is not None else K.make_cfg(), **args)
    return K.trades_to_dict(tr), K.info_to_dict(info)


def exp_trade(side, ref, fill, fee_in, dist, segs, fund=0.0):
    """按文档第 2、3 节手工展开的期望值。segs = [(数量 q, 参考价 mid), ...]，全部为吃单平仓。"""
    gross = 0.0
    gross_mid = 0.0
    fee_out = 0.0
    for q, mid in segs:
        fx = mid * (1.0 - side * SLIP)
        gross += side * q * (fx - fill)
        gross_mid += side * q * (mid - ref)
        fee_out += FEE * q * fx
    net = gross - fee_in - fee_out - fund
    return {"R": net / dist, "net": net, "gross_mid": gross_mid, "slip": gross_mid - gross,
            "fee": fee_in + fee_out, "fund": fund}


def long_fill(ref):
    return ref * (1.0 + SLIP)


def short_fill(ref):
    return ref * (1.0 - SLIP)


def only(d):
    """断言恰好一笔成交，返回该笔的各列值（标量）。"""
    assert len(d["side"]) == 1, f"期望 1 笔成交，实际 {len(d['side'])} 笔"
    return {k: v[0] for k, v in d.items()}


def check_trade(row, exp, *, exit_bar, reason, gap=0, partial=0, stop=None):
    assert row["exit_bar"] == exit_bar
    assert row["reason"] == reason
    assert row["gap"] == gap
    assert row["partial"] == partial
    assert row["R"] == pytest.approx(exp["R"], abs=TOL)
    assert row["net"] == pytest.approx(exp["net"], abs=TOL)
    assert row["slip"] == pytest.approx(exp["slip"], abs=TOL)
    assert row["fee"] == pytest.approx(exp["fee"], abs=TOL)
    assert row["funding"] == pytest.approx(exp["fund"], abs=TOL)
    assert row["gross_mid"] == pytest.approx(exp["gross_mid"], abs=TOL)
    if stop is not None:
        assert row["stop_at_exit"] == pytest.approx(stop, abs=TOL)


# 公共基础 K 线：t0 收盘 100，之后都在 [99.5, 100.5] 之间（不触发任何止损止盈，除非测试特意构造）
BASE = (100.0, 100.5, 99.5, 100.0)


def flat_rows(k):
    return [BASE] * k


def cols(rows):
    O = [r[0] for r in rows]
    H = [r[1] for r in rows]
    L_ = [r[2] for r in rows]
    C = [r[3] for r in rows]
    return O, H, L_, C


# ====================================================================== 1-3 基本 CLOSE 进场、止损、止盈、跳空、空头
def test_close_entry_stop_loss():
    rows = [BASE, (100.0, 100.5, 98.0, 99.0), BASE, BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4)
    assert info["entries"] == 1
    row = only(d)
    assert row["entry_bar"] == 0 and row["sig_bar"] == 0 and row["side"] == 1
    assert row["entry_ref"] == 100.0
    assert row["entry_fill"] == pytest.approx(100.0 * (1 + 0.001), abs=1e-12)     # 100.1
    assert row["dist"] == pytest.approx(2.0, abs=1e-12)
    assert row["sl0"] == pytest.approx(100.1 - 2.0, abs=1e-12)                     # 98.1
    exit_fill = 98.1 * (1 - 0.001)
    assert row["exit_fill"] == pytest.approx(exit_fill, abs=1e-12)
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 98.1)])
    check_trade(row, exp, exit_bar=1, reason=L.R_SL, stop=98.1)
    assert row["R"] == pytest.approx(-1.14810095, abs=1e-8)
    assert row["ret_bp"] == pytest.approx(row["net"] / row["entry_fill"] * 1e4, abs=1e-9)
    assert info["both_stop_first"] == 0 and info["gap_fills"] == 0


def test_close_entry_take_profit():
    # tp_R=2 -> tp0 = 100.1 + 2*2 = 104.1；bar1 高点 105 触发，开盘 100 < 104.1，按 max(100,104.1)=104.1 成交
    rows = [BASE, (100.0, 105.0, 99.5, 102.0), BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, cfg=K.make_cfg(tp_R=2.0))
    row = only(d)
    assert row["tp0"] == pytest.approx(104.1, abs=1e-12)
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 104.1)])
    check_trade(row, exp, exit_bar=1, reason=L.R_TP, stop=98.1)
    assert row["R"] == pytest.approx(1.84590205, abs=1e-8)


def test_close_same_bar_stop_and_tp_counts_stop():
    rows = [BASE, (100.0, 105.0, 98.0, 100.0), BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, cfg=K.make_cfg(tp_R=2.0))
    row = only(d)
    assert row["reason"] == L.R_SL
    assert info["both_stop_first"] == 1
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 98.1)])
    check_trade(row, exp, exit_bar=1, reason=L.R_SL)


def test_gap_through_stop_fills_at_open():
    # 开盘 97 已低于止损 98.1：按开盘价 97 成交，gap=1
    rows = [BASE, (97.0, 97.5, 96.5, 97.0), BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3)
    row = only(d)
    assert row["gap"] == 1
    assert info["gap_fills"] == 1
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 97.0)])
    check_trade(row, exp, exit_bar=1, reason=L.R_SL, gap=1)


def test_gap_through_tp_fills_at_open():
    # 开盘 106 已高于止盈 104.1：按开盘价 106 成交，gap=1
    rows = [BASE, (106.0, 107.0, 105.5, 106.5), BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, cfg=K.make_cfg(tp_R=2.0))
    row = only(d)
    assert row["gap"] == 1 and row["reason"] == L.R_TP
    assert info["gap_fills"] == 1
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 106.0)])
    check_trade(row, exp, exit_bar=1, reason=L.R_TP, gap=1)


def test_short_mirror_stop_tp_gaps():
    # 空头 CLOSE：fill = 100*(1-0.001)=99.9，sl0 = 99.9 + 2 = 101.9
    fill = short_fill(100.0)
    rows = [BASE, (100.0, 102.0, 99.0, 101.0), BASE]
    O, H, L_, C = cols(rows)
    d, _ = run(O, H, L_, C, [-1, 0, 0], [2.0] * 3)
    row = only(d)
    assert row["side"] == -1 and row["entry_fill"] == pytest.approx(fill, abs=1e-12)
    assert row["sl0"] == pytest.approx(101.9, abs=1e-12)
    exp = exp_trade(-1, 100.0, fill, FEE * fill, 2.0, [(1.0, 101.9)])
    check_trade(row, exp, exit_bar=1, reason=L.R_SL, stop=101.9)

    # 空头止盈：tp0 = 99.9 - 2*2 = 95.9，bar1 低点 95 触发
    rows = [BASE, (100.0, 100.5, 95.0, 96.0), BASE]
    O, H, L_, C = cols(rows)
    d, _ = run(O, H, L_, C, [-1, 0, 0], [2.0] * 3, cfg=K.make_cfg(tp_R=2.0))
    row = only(d)
    assert row["tp0"] == pytest.approx(95.9, abs=1e-12)
    exp = exp_trade(-1, 100.0, fill, FEE * fill, 2.0, [(1.0, 95.9)])
    check_trade(row, exp, exit_bar=1, reason=L.R_TP)

    # 空头跳空越过止损：开盘 103 > 101.9，按 max(103, 101.9)=103 成交，gap=1
    rows = [BASE, (103.0, 104.0, 102.5, 103.5), BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [-1, 0, 0], [2.0] * 3)
    row = only(d)
    assert row["gap"] == 1 and info["gap_fills"] == 1
    exp = exp_trade(-1, 100.0, fill, FEE * fill, 2.0, [(1.0, 103.0)])
    check_trade(row, exp, exit_bar=1, reason=L.R_SL, gap=1)

    # 空头跳空越过止盈：开盘 94 < 95.9，按 min(94, 95.9)=94 成交，gap=1
    rows = [BASE, (94.0, 95.0, 93.0, 94.0), BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [-1, 0, 0], [2.0] * 3, cfg=K.make_cfg(tp_R=2.0))
    row = only(d)
    assert row["gap"] == 1 and row["reason"] == L.R_TP
    exp = exp_trade(-1, 100.0, fill, FEE * fill, 2.0, [(1.0, 94.0)])
    check_trade(row, exp, exit_bar=1, reason=L.R_TP, gap=1)


# ====================================================================== 4-5 保本、移动止损
def test_break_even_moves_next_bar_only():
    # be_R=1 -> thr = 100.1 + 2 = 102.1；be_off=0.002 -> lvl = 100.1*1.002 = 100.3002
    rows = [BASE, (100.5, 102.5, 100.2, 101.0), (100.5, 101.0, 100.2, 100.6), BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, cfg=K.make_cfg(be_R=1.0, be_off=0.002))
    assert info["be_moves"] == 1
    row = only(d)
    # bar1 触发保本，但 bar1 自身不生效（L=100.2 高于原止损 98.1 也没触发）；bar2 低点 100.2 < 100.3002 才打到保本止损
    assert row["exit_bar"] == 2
    assert row["reason"] == L.R_BE
    lvl = 100.1 * (1 + 0.002)
    assert row["stop_at_exit"] == pytest.approx(lvl, abs=1e-12)
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, lvl)])
    check_trade(row, exp, exit_bar=2, reason=L.R_BE, stop=lvl)


def test_break_even_does_not_move_stop_back():
    # 先由移动止损把止损抬到 102.0，再到 104 -> 保本位 100.3 不优于现有止损：不移动，但保本标记仍置位
    rows = [BASE,
            (100.5, 103.0, 100.5, 102.5),   # hh=103 >= 101.1 -> 移动止损 cand = 103-1 = 102
            (102.5, 105.0, 102.5, 104.5),   # h=105 >= 104.1 触发保本，但 lvl 低于现有止损，不动；移动止损 cand=104
            (104.5, 105.0, 103.5, 104.0)]   # 低点 103.5 < 104 -> 移动止损出场
    O, H, L_, C = cols(rows)
    cfg = K.make_cfg(be_R=2.0, be_off=0.002, trail_start=0.5, trail_mult=1.0)
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, cfg=cfg, atr=np.ones(4))
    assert info["be_moves"] == 0
    assert info["trail_moves"] == 2
    row = only(d)
    assert row["reason"] == L.R_TRAIL
    assert row["stop_at_exit"] == pytest.approx(104.0, abs=1e-12)
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 104.0)])
    check_trade(row, exp, exit_bar=3, reason=L.R_TRAIL, stop=104.0)


def test_trailing_stop_start_tighten_only_and_next_bar():
    # 启动：hh >= 100.1 + 0.5*2 = 101.1；移动止损 = hh - 1.0*ATR(=1)
    rows = [BASE,
            (100.2, 101.0, 100.0, 100.5),   # hh=101.0 < 101.1，未启动
            (100.5, 101.5, 100.4, 101.0),   # hh=101.5 启动，cand=100.5，本根不生效（下一根才生效）
            (101.0, 101.0, 100.6, 100.8),   # 低点 100.6 > 100.5，未出场；cand=100.5 不高于现值，不移动
            (102.5, 103.0, 102.2, 102.8),   # hh=103 -> cand=102.0，上移
            (102.5, 102.6, 101.9, 102.0)]   # 低点 101.9 < 102.0 -> 移动止损出场，按 min(102.5,102.0)=102.0
    O, H, L_, C = cols(rows)
    cfg = K.make_cfg(trail_start=0.5, trail_mult=1.0)
    d, info = run(O, H, L_, C, [1, 0, 0, 0, 0, 0], [2.0] * 6, cfg=cfg, atr=np.ones(6))
    assert info["trail_moves"] == 2
    row = only(d)
    assert row["exit_bar"] == 5 and row["reason"] == L.R_TRAIL
    assert row["stop_at_exit"] == pytest.approx(102.0, abs=1e-12)
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 102.0)])
    check_trade(row, exp, exit_bar=5, reason=L.R_TRAIL, stop=102.0)


# ====================================================================== 6 时间止损
def test_time_stop_unconditional():
    rows = [BASE, (100.0, 100.5, 99.5, 100.2), (100.2, 100.6, 99.8, 100.5), (100.5, 100.6, 99.8, 100.6)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, cfg=K.make_cfg(time_n=2))
    row = only(d)
    assert info["time_exits"] == 1
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 100.5)])
    check_trade(row, exp, exit_bar=2, reason=L.R_TIME)


def test_time_stop_conditional_on_unrealised_r():
    # time_n=2, minR=0.5。bar2 收盘 102.1：浮动 R=(102.1-100.1)/2=1.0 >= 0.5，不平；
    # bar3 收盘 99.0：浮动 R=(99-100.1)/2=-0.55 < 0.5，平仓
    rows = [BASE, (100.0, 100.5, 99.5, 101.0), (101.5, 102.5, 101.2, 102.1), (102.0, 102.5, 101.5, 99.0)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, cfg=K.make_cfg(time_n=2, time_minR=0.5))
    row = only(d)
    assert info["time_exits"] == 1
    assert row["exit_bar"] == 3 and row["reason"] == L.R_TIME
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 99.0)])
    check_trade(row, exp, exit_bar=3, reason=L.R_TIME)


# ====================================================================== 7 分批止盈
def test_partial_then_stop():
    # pt = 100.1 + 1*2 = 102.1；bar1 摸到 pt -> 平 0.5，剩余 0.5 在 bar2 被止损（按 min(100, 98.1)=98.1）
    rows = [BASE, (100.0, 102.5, 99.5, 102.0), (100.0, 100.5, 98.0, 99.0)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, cfg=K.make_cfg(pt_frac=0.5, pt_R=1.0))
    assert info["partial_taken"] == 1
    row = only(d)
    assert row["partial"] == 1 and row["reason"] == L.R_SL and row["exit_bar"] == 2
    segs = [(0.5, 102.1), (0.5, 98.1)]
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, segs)
    check_trade(row, exp, exit_bar=2, reason=L.R_SL, partial=1)


def test_partial_and_tp_same_bar_partial_first():
    # tp_R=2 -> tp0=104.1；pt=102.1。同一根先分批（0.5 @102.1），再止盈（剩余 0.5 @104.1）
    rows = [BASE, (101.0, 105.0, 100.5, 104.0)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0], [2.0] * 2, cfg=K.make_cfg(tp_R=2.0, pt_frac=0.5, pt_R=1.0))
    assert info["partial_taken"] == 1 and info["both_stop_first"] == 0
    row = only(d)
    assert row["reason"] == L.R_TP and row["exit_bar"] == 1 and row["partial"] == 1
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(0.5, 102.1), (0.5, 104.1)])
    check_trade(row, exp, exit_bar=1, reason=L.R_TP, partial=1)


def test_stop_and_partial_same_bar_stop_only():
    # 同一根既打止损又打分批：只算止损，全部剩余按 98.1 平，不计分批
    rows = [BASE, (100.0, 103.0, 98.0, 100.0)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0], [2.0] * 2, cfg=K.make_cfg(pt_frac=0.5, pt_R=1.0))
    assert info["both_stop_first"] == 1
    assert info["partial_taken"] == 0
    row = only(d)
    assert row["reason"] == L.R_SL and row["partial"] == 0
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 98.1)])
    check_trade(row, exp, exit_bar=1, reason=L.R_SL)


# ====================================================================== 8 信号平仓
def test_signal_exit_long_and_short_only_by_own_side():
    rows = [BASE, (100.0, 101.0, 99.5, 100.5), (100.5, 101.5, 100.2, 101.0), (101.0, 102.0, 100.5, 101.5)]
    O, H, L_, C = cols(rows)
    xl = [False, False, True, False]
    xs = [False, False, False, False]
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, xl=xl, xs=xs)
    assert info["sig_exits"] == 1
    row = only(d)
    assert row["reason"] == L.R_SIG and row["exit_bar"] == 2
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 101.0)])
    check_trade(row, exp, exit_bar=2, reason=L.R_SIG)

    # 空头只被 xs 平：xl[1] 为真不影响空单，xs[2] 才平
    rows = [BASE, (100.0, 100.5, 99.5, 100.2), (100.2, 100.5, 99.8, 100.4)]
    O, H, L_, C = cols(rows)
    xl = [False, True, False]
    xs = [False, False, True]
    d, info = run(O, H, L_, C, [-1, 0, 0], [2.0] * 3, xl=xl, xs=xs)
    row = only(d)
    assert row["side"] == -1 and row["exit_bar"] == 2 and row["reason"] == L.R_SIG
    exp = exp_trade(-1, 100.0, short_fill(100.0), FEE * short_fill(100.0), 2.0, [(1.0, 100.4)])
    check_trade(row, exp, exit_bar=2, reason=L.R_SIG)


# ====================================================================== 9 NEXT_OPEN
def test_next_open_fill_bar_stop():
    # 信号 bar0 收盘，成交在 bar1 开盘 101：fill=101*1.001=101.101，sl0=99.101；bar1 低点 98.5 当根打止损
    rows = [BASE, (101.0, 101.5, 98.5, 100.0)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0], [2.0] * 2, entry_mode="next_open")
    assert info["orders_placed"] == 1 and info["orders_filled"] == 1 and info["entries"] == 1
    row = only(d)
    fill = 101.0 * (1 + SLIP)
    assert row["entry_bar"] == 1 and row["sig_bar"] == 0 and row["entry_ref"] == 101.0
    assert row["entry_fill"] == pytest.approx(fill, abs=1e-12)
    exp = exp_trade(1, 101.0, fill, FEE * fill, 2.0, [(1.0, fill - 2.0)])
    check_trade(row, exp, exit_bar=1, reason=L.R_SL)


def test_next_open_fill_bar_tp():
    # tp_R=1 -> tp0 = 101.101 + 2 = 103.101；bar1 高点 104 当根止盈（按 max(101, 103.101)=103.101，无跳空）
    rows = [BASE, (101.0, 104.0, 99.5, 103.0)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0], [2.0] * 2, entry_mode="next_open", cfg=K.make_cfg(tp_R=1.0))
    row = only(d)
    fill = 101.0 * (1 + SLIP)
    assert row["exit_bar"] == 1 and row["reason"] == L.R_TP and row["gap"] == 0
    exp = exp_trade(1, 101.0, fill, FEE * fill, 2.0, [(1.0, fill + 2.0)])
    check_trade(row, exp, exit_bar=1, reason=L.R_TP)


# ====================================================================== 10 LIMIT
def test_limit_touch_does_not_fill_and_stop_after_fill():
    # 限价 99：bar1 低点恰好 99.0 只是碰到，不成交；bar2 低点 98.9 穿过才成交（maker，fill=99）；bar3 打止损 97
    rows = [BASE, (100.0, 100.5, 99.0, 100.0), (99.5, 100.0, 98.9, 99.2), (100.0, 100.5, 96.5, 97.0)]
    O, H, L_, C = cols(rows)
    px = [99.0, NAN, NAN, NAN]
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, entry_mode="limit", px=px, ttl=2)
    assert info["orders_placed"] == 1 and info["orders_filled"] == 1 and info["orders_expired"] == 0
    row = only(d)
    assert row["maker"] == 1 and row["entry_bar"] == 2 and row["sig_bar"] == 0
    assert row["entry_fill"] == pytest.approx(99.0, abs=1e-12)
    assert row["sl0"] == pytest.approx(97.0, abs=1e-12)
    fee_in = FEE_M * 99.0
    exp = exp_trade(1, 99.0, 99.0, fee_in, 2.0, [(1.0, 97.0)])
    check_trade(row, exp, exit_bar=3, reason=L.R_SL, stop=97.0)


def test_limit_order_expires():
    # ttl=1：挂在 bar0，有效到 bar1；bar2 才会检查成交，但此时已过期撤单
    rows = [BASE, (100.0, 100.5, 99.0, 100.0), (99.5, 100.0, 98.0, 99.0)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, entry_mode="limit", px=[99.0, NAN, NAN], ttl=1)
    assert info["orders_expired"] == 1
    assert info["entries"] == 0
    assert len(d["side"]) == 0


def test_limit_fill_bar_stop_uses_stop_price_no_tp_check():
    # bar2 低点 96 既穿过限价 99 又打到止损 97：当根以 97 平仓；tp 不在成交当根检查
    rows = [BASE, (100.0, 100.5, 99.5, 100.0), (99.5, 100.0, 96.0, 99.0)]
    O, H, L_, C = cols(rows)
    d, _ = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, entry_mode="limit", px=[99.0, NAN, NAN], ttl=2,
               cfg=K.make_cfg(tp_R=1.0))
    row = only(d)
    assert row["entry_bar"] == 2 and row["exit_bar"] == 2 and row["reason"] == L.R_SL
    exp = exp_trade(1, 99.0, 99.0, FEE_M * 99.0, 2.0, [(1.0, 97.0)])
    check_trade(row, exp, exit_bar=2, reason=L.R_SL)


def test_limit_fill_bar_tp_not_closed_then_tp_later():
    # tp_R=1 -> tp0 = 99 + 2 = 101。bar2 成交当根高点 102 >= 101：不平（不检查止盈）；bar3 高点 101.5 才止盈，按 max(100,101)=101
    rows = [BASE, (100.0, 100.5, 99.5, 100.0), (99.5, 102.0, 98.9, 101.5), (100.0, 101.5, 99.5, 100.5)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, entry_mode="limit", px=[99.0, NAN, NAN, NAN], ttl=2,
                  cfg=K.make_cfg(tp_R=1.0))
    row = only(d)
    assert row["entry_bar"] == 2 and row["exit_bar"] == 3 and row["reason"] == L.R_TP
    exp = exp_trade(1, 99.0, 99.0, FEE_M * 99.0, 2.0, [(1.0, 101.0)])
    check_trade(row, exp, exit_bar=3, reason=L.R_TP)


def test_limit_wrong_side_is_bad_order():
    # 多头限价必须低于市价：px=101 > c=100，非法，不挂单
    rows = [BASE, BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0], [2.0] * 2, entry_mode="limit", px=[101.0, NAN], ttl=2)
    assert info["bad_orders"] == 1 and info["orders_placed"] == 0 and len(d["side"]) == 0


def test_limit_replacement_by_new_signal():
    # bar0 挂 99；bar1 新信号替换为 98.5（bar1 不触发旧单：低点 99.5）；bar2 低点 98.4 穿过 98.5 成交
    rows = [BASE, (100.0, 100.5, 99.5, 100.0), (99.5, 100.0, 98.4, 99.0), (99.0, 99.5, 96.0, 97.0)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 1, 0, 0], [2.0] * 4, entry_mode="limit", px=[99.0, 98.5, NAN, NAN], ttl=2)
    assert info["orders_replaced"] == 1 and info["orders_placed"] == 2 and info["entries"] == 1
    row = only(d)
    assert row["sig_bar"] == 1 and row["entry_bar"] == 2
    assert row["entry_fill"] == pytest.approx(98.5, abs=1e-12)
    exp = exp_trade(1, 98.5, 98.5, FEE_M * 98.5, 2.0, [(1.0, 96.5)])
    check_trade(row, exp, exit_bar=3, reason=L.R_SL)


# ====================================================================== 10b STOP
def test_stop_breakout_fill_and_stop():
    # 突破价 101：bar2 高点 101.5 >= 101 成交，ref=max(100.5,101)=101，fill=101.101（不是限价，按 slip 计）
    rows = [BASE, (100.0, 100.5, 99.5, 100.2), (100.5, 101.5, 100.4, 101.2), (101.0, 102.0, 98.9, 101.5)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, entry_mode="stop", px=[101.0, NAN, NAN, NAN], ttl=2)
    row = only(d)
    fill = 101.0 * (1 + SLIP)
    assert row["entry_bar"] == 2 and row["sig_bar"] == 0 and row["maker"] == 0
    assert row["entry_ref"] == 101.0 and row["entry_fill"] == pytest.approx(fill, abs=1e-12)
    exp = exp_trade(1, 101.0, fill, FEE * fill, 2.0, [(1.0, 99.101)])
    check_trade(row, exp, exit_bar=3, reason=L.R_SL)


def test_stop_gap_up_fill_uses_open():
    # bar2 开盘 102 已高于突破价 101：ref=max(102,101)=102
    rows = [BASE, (100.0, 100.5, 99.5, 100.2), (102.0, 102.5, 101.8, 102.2)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, entry_mode="stop", px=[101.0, NAN, NAN], ttl=2)
    row = only(d) if len(d["side"]) else None
    assert row is None  # end_flat=False 且未平仓：没有成交记录
    assert info["open_at_end"] == 1
    # 用同样的数据 end_flat=True 看开仓价：期末强平给出入场参考价
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, entry_mode="stop", px=[101.0, NAN, NAN], ttl=2, end_flat=True)
    row = only(d)
    assert row["entry_ref"] == 102.0
    assert row["entry_fill"] == pytest.approx(102.0 * (1 + SLIP), abs=1e-12)


def test_stop_fill_bar_stop_no_gap_mid_is_trigger():
    # 成交当根（bar2）低点 99.0 <= 止损 99.101：按止损价 99.101 平仓（触发价），gap=0
    rows = [BASE, (100.0, 100.5, 99.5, 100.2), (100.5, 101.5, 99.0, 100.0)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, entry_mode="stop", px=[101.0, NAN, NAN], ttl=2)
    row = only(d)
    fill = 101.0 * (1 + SLIP)
    assert row["exit_bar"] == 2 and row["gap"] == 0 and row["reason"] == L.R_SL
    assert row["exit_fill"] == pytest.approx((fill - 2.0) * (1 - SLIP), abs=1e-12)


def test_stop_wrong_side_is_bad_order():
    rows = [BASE, BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0], [2.0] * 2, entry_mode="stop", px=[99.0, NAN], ttl=2)
    assert info["bad_orders"] == 1 and info["orders_placed"] == 0


# ====================================================================== 12 绝对价止损、TP_ABS、TP_DIST
def test_sl_abs_and_bad_order():
    rows = [BASE, (100.0, 100.5, 97.9, 98.5)]
    O, H, L_, C = cols(rows)
    # sl 是绝对价 98.0：dist = 100.1 - 98.0 = 2.1
    d, info = run(O, H, L_, C, [1, 0], [98.0, 0.0], sl_abs=True)
    row = only(d)
    assert row["dist"] == pytest.approx(2.1, abs=1e-12)
    assert row["sl0"] == pytest.approx(98.0, abs=1e-12)
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.1, [(1.0, 98.0)])
    check_trade(row, exp, exit_bar=1, reason=L.R_SL)
    # 止损在错误一侧（101 > fill）：非法，不开仓
    d, info = run(O, H, L_, C, [1, 0], [101.0, 0.0], sl_abs=True)
    assert info["bad_orders"] == 1 and len(d["side"]) == 0


def test_tp_abs_and_bad_order():
    rows = [BASE, (100.0, 105.5, 99.5, 105.0)]
    O, H, L_, C = cols(rows)
    d, _ = run(O, H, L_, C, [1, 0], [2.0] * 2, tp=[105.0, 0.0], tp_mode="abs")
    row = only(d)
    assert row["tp0"] == pytest.approx(105.0, abs=1e-12)
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 105.0)])
    check_trade(row, exp, exit_bar=1, reason=L.R_TP)
    # 止盈在错误一侧（99 < fill）：非法
    d, info = run(O, H, L_, C, [1, 0], [2.0] * 2, tp=[99.0, 0.0], tp_mode="abs")
    assert info["bad_orders"] == 1 and len(d["side"]) == 0


def test_tp_dist_and_bad_order():
    rows = [BASE, (100.0, 104.0, 99.5, 103.5)]
    O, H, L_, C = cols(rows)
    d, _ = run(O, H, L_, C, [1, 0], [2.0] * 2, tp=[3.0, 0.0], tp_mode="dist")
    row = only(d)
    assert row["tp0"] == pytest.approx(100.1 + 3.0, abs=1e-12)
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 103.1)])
    check_trade(row, exp, exit_bar=1, reason=L.R_TP)
    d, info = run(O, H, L_, C, [1, 0], [2.0] * 2, tp=[-1.0, 0.0], tp_mode="dist")
    assert info["bad_orders"] == 1 and len(d["side"]) == 0


# ====================================================================== 13 资金费
def test_funding_entry_bar_never_charged_and_legacy_switch():
    # rate[0]=0.0005 在进场 bar：永不收；rate[1]=0.0001 是进场后紧接着的结算点：legacy=False 不收，True 收
    # rate[2]=-0.0002（负费率）：多头收到钱。O[1]=O[2]=100
    rows = [BASE, BASE, BASE, (100.0, 100.5, 99.5, 101.0)]
    O, H, L_, C = cols(rows)
    rate = [0.0005, 0.0001, -0.0002, 0.0]
    # legacy=False：只有 bar2 收费
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, rate=rate, end_flat=True, legacy_funding=False)
    row = only(d)
    assert info["funding_charges"] == 1
    assert row["funding"] == pytest.approx(-0.02, abs=1e-12)
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 101.0)], fund=-0.02)
    check_trade(row, exp, exit_bar=3, reason=L.R_END)
    # legacy=True：bar1 与 bar2 都收
    d, info = run(O, H, L_, C, [1, 0, 0, 0], [2.0] * 4, rate=rate, end_flat=True, legacy_funding=True)
    row = only(d)
    assert info["funding_charges"] == 2
    assert row["funding"] == pytest.approx(0.0001 * 100.0 - 0.0002 * 100.0, abs=1e-12)  # -0.01


def test_funding_short_sign():
    # 空头在正费率时收钱：cost = -1 * 0.0001 * 100 = -0.01
    rows = [BASE, BASE, BASE, (100.0, 100.5, 99.5, 99.0)]
    O, H, L_, C = cols(rows)
    rate = [0.0, 0.0001, 0.0, 0.0]
    d, info = run(O, H, L_, C, [-1, 0, 0, 0], [2.0] * 4, rate=rate, end_flat=True, legacy_funding=True)
    row = only(d)
    assert row["funding"] == pytest.approx(-0.01, abs=1e-12)
    exp = exp_trade(-1, 100.0, short_fill(100.0), FEE * short_fill(100.0), 2.0, [(1.0, 99.0)], fund=-0.01)
    check_trade(row, exp, exit_bar=3, reason=L.R_END)


# ====================================================================== 14 预热、持仓中、平仓 bar、最后一根、期末
def test_warmup_block():
    rows = [BASE] * 4
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 1, 1, 0], [2.0] * 4, warm=2, end_flat=True)
    assert info["blocked_warmup"] == 2
    row = only(d)
    assert row["sig_bar"] == 2 and row["entry_bar"] == 2


def test_in_position_signal_ignored():
    rows = [BASE] * 5
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 1, 0, 0], [2.0] * 5, end_flat=True)
    assert info["blocked_in_position"] == 1 and info["entries"] == 1
    row = only(d)
    assert row["sig_bar"] == 0 and row["reason"] == L.R_END and row["exit_bar"] == 4


def test_no_new_position_on_exit_bar():
    # bar1 低点 98.0 打止损平仓；bar1 上的 sig=+1 被忽略（平仓 bar 不开新仓）
    rows = [BASE, (100.0, 100.5, 98.0, 99.0), BASE, BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 1, 0, 0], [2.0] * 4)
    assert info["blocked_exit_bar"] == 1 and info["entries"] == 1
    assert len(d["side"]) == 1


def test_last_bar_block_and_open_at_end():
    rows = [BASE] * 4
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [0, 0, 0, 1], [2.0] * 4, end_flat=True)
    assert info["blocked_last_bar"] == 1 and info["entries"] == 0 and len(d["side"]) == 0
    d, info = run(O, H, L_, C, [0, 0, 0, 1], [2.0] * 4, end_flat=False)
    assert info["blocked_last_bar"] == 0 and info["entries"] == 1
    assert info["open_at_end"] == 1 and len(d["side"]) == 0


def test_end_flat_closes_at_last_close():
    rows = [BASE, BASE, (100.0, 100.5, 99.5, 101.5)]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [1, 0, 0], [2.0] * 3, end_flat=True)
    row = only(d)
    assert info["end_closed"] == 1 and info["open_at_end"] == 0
    assert row["reason"] == L.R_END and row["exit_bar"] == 2
    exp = exp_trade(1, 100.0, long_fill(100.0), FEE * long_fill(100.0), 2.0, [(1.0, 101.5)])
    check_trade(row, exp, exit_bar=2, reason=L.R_END)


def test_next_open_order_pending_at_end_is_dropped():
    # 信号在最后一根 bar 上：委托挂出，但没有下一根可以成交，期末直接丢弃（end_flat=False 才能挂出）
    rows = [BASE, BASE]
    O, H, L_, C = cols(rows)
    d, info = run(O, H, L_, C, [0, 1], [2.0] * 2, entry_mode="next_open", end_flat=False)
    assert info["orders_placed"] == 1 and info["orders_filled"] == 0
    assert len(d["side"]) == 0 and info["open_at_end"] == 0


# ====================================================================== 15 随机场景的记账恒等式与不变量
def test_random_invariants():
    rng = np.random.default_rng(20241201)
    n_trades = 0
    for case in range(300):
        n = int(rng.integers(30, 120))
        base = 100.0 + np.cumsum(rng.normal(0, 0.6, n))
        O = base + rng.normal(0, 0.2, n)
        H = np.maximum(O, base) + np.abs(rng.normal(0, 0.8, n))
        L_ = np.minimum(O, base) - np.abs(rng.normal(0, 0.8, n))
        C = base
        atr = np.abs(rng.normal(1.0, 0.2, n)) + 0.2
        mode = ["close", "next_open", "limit", "stop"][case % 4]
        sig = np.zeros(n, dtype=np.int8)
        for t in np.flatnonzero(rng.random(n) < 0.12):
            sig[t] = 1 if rng.random() < 0.5 else -1
        # 限价挂在被动侧，突破价挂在突破侧（非法的留给 bad_orders 去计）
        px = np.full(n, np.nan)
        for t in range(n):
            s = 1 if sig[t] > 0 else -1
            if mode == "limit":
                px[t] = C[t] * (1 - 0.004 * s)
            elif mode == "stop":
                px[t] = C[t] * (1 + 0.004 * s)
        cfg = {"sl_mult": float(rng.choice([1.0, 1.5]))}
        if rng.random() < 0.6:
            cfg["tp_R"] = float(rng.uniform(1.0, 3.0))
        if rng.random() < 0.4:
            cfg["be_R"] = float(rng.uniform(0.5, 2.0))
            cfg["be_off"] = float(rng.uniform(0.0, 0.002))
        trail = rng.random() < 0.4
        if trail:
            cfg["trail_start"] = float(rng.uniform(0.5, 2.0))
            cfg["trail_mult"] = float(rng.uniform(1.0, 3.0))
        if rng.random() < 0.4:
            cfg["time_n"] = int(rng.integers(3, 20))
            cfg["time_minR"] = float(rng.choice([0.0, 0.5, np.inf]))
        if rng.random() < 0.4:
            cfg["pt_frac"] = float(rng.uniform(0.3, 0.7))
            cfg["pt_R"] = float(rng.uniform(0.5, 2.0))
        use_x = rng.random() < 0.3
        xl = rng.random(n) < 0.05 if use_x else None
        xs = rng.random(n) < 0.05 if use_x else None
        rate = rng.normal(0, 0.0003, n) * (rng.random(n) < 0.3)
        sl_abs = False
        tp_mode = "R"
        d, info = run(O, H, L_, C, sig, atr, cfg=K.make_cfg(**cfg), atr=atr, px=px, entry_mode=mode,
                      ttl=int(rng.integers(1, 4)), xl=xl, xs=xs, rate=rate, end_flat=bool(case % 2),
                      legacy_funding=bool(case % 3 == 0), warm=int(rng.integers(0, 5)),
                      tp_mode=tp_mode, sl_abs=sl_abs)
        m = len(d["side"])
        n_trades += m
        for i in range(m):
            net = d["net"][i]
            gross_mid = d["gross_mid"][i]
            assert net == pytest.approx(gross_mid - d["slip"][i] - d["fee"][i] - d["funding"][i],
                                        rel=1e-12, abs=1e-12)
            assert d["R"][i] == pytest.approx(net / d["dist"][i], rel=1e-12, abs=1e-12)
            assert d["slip"][i] >= -1e-12
            assert d["fee"][i] > 0
            assert d["exit_bar"][i] >= d["entry_bar"][i]
            assert d["entry_bar"][i] >= d["sig_bar"][i]
            if d["side"][i] > 0:
                assert d["stop_at_exit"][i] >= d["sl0"][i] - 1e-12   # 止损只收紧
            else:
                assert d["stop_at_exit"][i] <= d["sl0"][i] + 1e-12
            if mode == "close" and i + 1 < m:
                assert d["entry_bar"][i + 1] > d["exit_bar"][i]     # 成交不重叠
    assert n_trades > 200  # 确认随机场景确实跑出了足够多的成交


# ====================================================================== 16 包装层的输入校验
def test_validation_errors():
    n = 4
    ts = ts_of(n)
    a = np.zeros(n)
    sig = np.zeros(n, dtype=np.int8)
    with pytest.raises(ValueError, match="dtype"):
        K.simulate(ts, a, a, a, a, sig.astype(np.int64), sl=a + 2.0)
    with pytest.raises(ValueError, match="-1 / 0 / 1"):
        K.simulate(ts, a, a, a, a, np.array([2, 0, 0, 0], np.int8), sl=a + 2.0)
    with pytest.raises(ValueError, match="px"):
        K.simulate(ts, a, a, a, a, sig, sl=a + 2.0, entry_mode="limit")
    with pytest.raises(ValueError, match="tp"):
        K.simulate(ts, a, a, a, a, sig, sl=a + 2.0, tp_mode="dist")
    with pytest.raises(ValueError, match="atr"):
        K.simulate(ts, a, a, a, a, sig, sl=a + 2.0, cfg=K.make_cfg(trail_start=1.0, trail_mult=2.0))
    with pytest.raises(ValueError, match="未知键"):
        K.make_cfg(foo=1.0)
    with pytest.raises(ValueError, match="长度"):
        K.simulate(ts, a, a, a, a, sig, sl=a + 2.0, cfg=np.zeros(3))
    with pytest.raises(ValueError, match="长度"):
        K.simulate(ts, a[:3], a, a, a, sig, sl=a + 2.0)
    with pytest.raises(ValueError, match="pt_frac"):
        K.simulate(ts, a, a, a, a, sig, sl=a + 2.0, cfg=K.make_cfg(pt_frac=1.0, pt_R=1.0))


def test_make_cfg_defaults():
    c = K.make_cfg()
    assert c[L.C_SL_MULT] == 1.0 and c[L.C_BE_OFF] == 0.0 and c[L.C_TIME_MINR] == np.inf
    assert math.isnan(c[L.C_TP_R]) and math.isnan(c[L.C_TIME_N]) and math.isnan(c[L.C_PT_FRAC])
    c2 = K.make_cfg(tp_R=2.5, time_n=None)
    assert c2[L.C_TP_R] == 2.5 and math.isnan(c2[L.C_TIME_N])


# ====================================================================== 17 trade_stats / month_sums
def test_trade_stats_and_month_sums_by_hand():
    # 两笔手工成交：笔1 多头止盈（R>0，entry_bar=0，exit_bar=1）；笔2 空头止损（R<0，entry_bar=2，exit_bar=4）
    rows = [BASE, (100.0, 105.0, 99.5, 102.0), BASE, BASE, (100.0, 101.9, 99.5, 101.0)]
    O, H, L_, C = cols(rows)
    sig = [1, 0, -1, 0, 0]
    d_raw, info = K.simulate(ts_of(5), np.array(O), np.array(H), np.array(L_), np.array(C),
                             np.array(sig, np.int8), sl=np.full(5, 2.0), cfg=K.make_cfg(tp_R=2.0),
                             fee_taker=FEE, fee_maker=FEE_M, slip=SLIP, end_flat=False)
    tr = d_raw
    assert tr.shape[0] == 2
    stats = np.zeros(L.S_NSTAT)
    K.trade_stats(tr, tr.shape[0], stats)
    d = K.trades_to_dict(tr)
    R0, R1 = d["R"][0], d["R"][1]
    assert R0 > 0 and R1 < 0
    assert stats[L.S_N] == 2 and stats[L.S_N_LONG] == 1 and stats[L.S_N_SHORT] == 1
    assert stats[L.S_WINS] == 1
    assert stats[L.S_SUM_R] == pytest.approx(R0 + R1, abs=1e-12)
    assert stats[L.S_SUM_R2] == pytest.approx(R0 * R0 + R1 * R1, abs=1e-12)
    assert stats[L.S_SUM_POS_R] == pytest.approx(R0, abs=1e-12)
    assert stats[L.S_SUM_NEG_R] == pytest.approx(R1, abs=1e-12)
    assert stats[L.S_N_TP] == 1 and stats[L.S_N_SL] == 1
    assert stats[L.S_SUM_BARS] == pytest.approx((1 - 0) + (4 - 2), abs=1e-12)
    assert stats[L.S_MAX_CONSEC_LOSS] == 1
    assert stats[L.S_MAKER] == 0
    # bp 类：净收益 / entry_fill * 1e4
    assert stats[L.S_SUM_RET_BP] == pytest.approx(
        d["net"][0] / d["entry_fill"][0] * 1e4 + d["net"][1] / d["entry_fill"][1] * 1e4, abs=1e-9)
    # 月份：两笔的进场 bar 都在 0 月或 1 月
    month = np.array([0, 0, 1, 1, 1], dtype=np.int32)
    out_r = np.zeros(2)
    out_n = np.zeros(2)
    K.month_sums(tr, tr.shape[0], month, out_r, out_n)
    assert out_n.tolist() == [1.0, 1.0]
    assert out_r[0] == pytest.approx(R0, abs=1e-12)
    assert out_r[1] == pytest.approx(R1, abs=1e-12)


def test_trade_stats_max_consecutive_losses():
    # 连亏计数：R<=0 算亏，按成交顺序；这里构造 3 笔亏 + 1 笔赢 + 2 笔亏 -> 最长连亏 3
    tr = np.zeros((6, L.T_NCOL))
    rs = [-1.0, -0.5, 0.0, 2.0, -1.0, -1.0]
    for i, r in enumerate(rs):
        tr[i, L.T_SIDE] = 1
        tr[i, L.T_ENTRY_FILL] = 100.0
        tr[i, L.T_R] = r
        tr[i, L.T_NET] = r
        tr[i, L.T_DIST] = 1.0
        tr[i, L.T_REASON] = L.R_SL
        tr[i, L.T_ENTRY_BAR] = i
        tr[i, L.T_EXIT_BAR] = i
    stats = np.zeros(L.S_NSTAT)
    K.trade_stats(tr, 6, stats)
    assert stats[L.S_MAX_CONSEC_LOSS] == 3
    assert stats[L.S_WINS] == 1
    assert stats[L.S_SUM_NEG_R] == pytest.approx(-1.0 - 0.5 + 0.0 - 1.0 - 1.0, abs=1e-12)
