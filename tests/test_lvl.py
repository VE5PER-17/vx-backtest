"""结构位止损（Intent 的 lvl_*）测试：语义（SEMANTICS §4.F3 / §4.L / §7.2）、校验、三份实现一致、审计覆盖。

数据：手工小序列与随机合成序列；端到端只用 dev 段（ETH 1H）与美股合成 fixture。不读 holdout。
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import vx                                    # noqa: E402
from vx import _layout as LY                 # noqa: E402
from vx import guard                         # noqa: E402
from vx import kernel as K                   # noqa: E402
from vx import sweep as SW                   # noqa: E402
from vx.checks import LookaheadError, audit_lookahead, audit_warmup   # noqa: E402
from vx.ctx import Ctx                       # noqa: E402
from vx.intent import Intent, IntentError, Params, normalize   # noqa: E402
from vx.us import fixture                    # noqa: E402
from vx.us import sweep as USW               # noqa: E402
from vx.us.exits import Exits as UExits      # noqa: E402
from vx.us.kernel import run_one_us_lvl, simulate_us, trade_stats_us   # noqa: E402
from vx.us.layout import I_NINFO_US, S_NSTAT_US   # noqa: E402
import fuzz_inputs                           # noqa: E402
import pyref                                 # noqa: E402
from test_lookahead_traps import make_bars   # noqa: E402

NAN = float("nan")
R_LVL = LY.R_LVL


def ts_of(n):
    return np.arange(n, dtype=np.int64) * 3_600_000


def bars4(rows):
    a = np.asarray(rows, dtype=float)
    return a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy(), a[:, 3].copy()


def sim(rows, sig, *, sl=10.0, cfg=None, fee=0.0, slip=0.0, lvl_long=None, lvl_short=None,
        since_long=None, since_short=None, lvl_check=None, lvl_mode=None, **kw):
    O, H, L_, C = bars4(rows)
    n = len(C)
    s = np.zeros(n, np.int8)
    for t, d in sig.items():
        s[t] = d
    if lvl_long is not None and since_long is None:
        since_long = np.arange(n, dtype=np.int64)
    if lvl_short is not None and since_short is None:
        since_short = np.arange(n, dtype=np.int64)
    tr, info = K.simulate(ts_of(n), O, H, L_, C, s, sl=np.full(n, float(sl)),
                          cfg=cfg if cfg is not None else K.make_cfg(), fee_taker=fee, fee_maker=0.0, slip=slip,
                          slip_limit=0.0, end_flat=True, lvl_long=lvl_long, lvl_short=lvl_short,
                          lvl_since_long=since_long, lvl_since_short=since_short, lvl_check=lvl_check,
                          lvl_mode=lvl_mode, **kw)
    return K.trades_to_dict(tr), K.info_to_dict(info)


def lv(n, **at):
    a = np.full(n, NAN)
    for k, v in at.items():
        a[int(k[1:])] = v
    return a


# 多头基准行情：第 0 根收盘 100 进场，止损距离 10（初始止损 90）
LONG_ROWS = [
    (100, 100.5, 99.5, 100),   # 0 进场
    (100, 101, 99, 100),       # 1
    (100, 102, 99, 101),       # 2  ← 结构位 98 在此确认
    (101, 101, 97.5, 99),      # 3  盘中触及 98
    (99, 100, 98.5, 99.5),     # 4
    (99.5, 100, 99, 99.5),     # 5
]


# ====================================================================== 校验
def test_intent_validation_errors():
    class C_:
        n = 5
        ts = ts_of(5)
    ctx = C_()
    base = dict(long=np.array([True, False, False, False, False]), stop_dist=np.ones(5))
    lvl = np.array([NAN, NAN, 98.0, NAN, NAN])
    with pytest.raises(IntentError, match="lvl_mode"):
        normalize(Intent(**base, lvl_long=lvl, lvl_since=np.arange(5)), ctx)
    with pytest.raises(IntentError, match="没有给结构位"):
        normalize(Intent(**base, lvl_mode="touch"), ctx)
    with pytest.raises(IntentError, match="确认根下标"):
        normalize(Intent(**base, lvl_long=lvl, lvl_mode="touch"), ctx)
    with pytest.raises(IntentError, match="不能晚于当根"):
        normalize(Intent(**base, lvl_long=lvl, lvl_since=np.array([0, 0, 3, 0, 0]), lvl_mode="touch"), ctx)
    with pytest.raises(IntentError, match="inf"):
        normalize(Intent(**base, lvl_long=np.array([NAN, np.inf, NAN, NAN, NAN]), lvl_since=np.arange(5),
                         lvl_mode="close"), ctx)
    with pytest.raises(IntentError, match="二选一"):
        normalize(Intent(**base, lvl_long=lvl, lvl_since=np.arange(5), lvl_since_long=np.arange(5),
                         lvl_mode="touch"), ctx)
    with pytest.raises(IntentError, match="整数下标"):
        normalize(Intent(**base, lvl_long=lvl, lvl_since=np.array([0, 0, 1.5, 0, 0]), lvl_mode="touch"), ctx)
    # 浮点 since：没有位的根可为 NaN；归一化后没有位的根统一为 -1
    nm = normalize(Intent(**base, lvl_long=lvl, lvl_since=np.array([NAN, NAN, 1.0, NAN, 7.0]),
                          lvl_mode="close", lvl_check=np.ones(5, bool)), ctx)
    assert nm.lsn_l.tolist() == [-1, -1, 1, -1, -1]
    assert nm.lvl_mode == LY.LVL_CLOSE and np.isnan(nm.lvl_s).all()
    # 不给结构位：NormIntent 与旧版完全一致（lvl_mode 关闭，fields 不多出字段）
    nm0 = normalize(Intent(**base), ctx)
    assert nm0.lvl_mode == LY.LVL_OFF and set(nm0.fields()) == {"sig", "sl"}


# ====================================================================== 单笔语义（加密内核）
def test_long_touch_raises_stop_from_next_bar_and_exits_at_level():
    n = len(LONG_ROWS)
    d, info = sim(LONG_ROWS, {0: 1}, lvl_long=lv(n, t2=98.0), lvl_mode="touch")
    assert d["reason"].tolist() == [R_LVL]
    assert d["exit_bar"][0] == 3 and d["exit_fill"][0] == 98.0 and d["stop_at_exit"][0] == 98.0
    assert d["gap"][0] == 0


def test_touch_level_set_on_bar_before_hit_only_applies_next_bar():
    # 位在第 3 根确认（第 3 根盘中已跌破 98）：第 3 根不触发，第 4 根起生效（第 4 根 l=98.5 不触发）
    n = len(LONG_ROWS)
    d, _ = sim(LONG_ROWS, {0: 1}, lvl_long=lv(n, t3=98.0), lvl_mode="touch")
    assert d["reason"].tolist() == [LY.R_END]
    assert d["stop_at_exit"][0] == 98.0


def test_since_filter_excludes_pre_entry_levels():
    # 向前填充的摆动低点：确认根 = 0（= 成交根）→ 不算数；确认根 = 2 的新位才算
    n = len(LONG_ROWS)
    lvl = np.full(n, 98.0)
    since = np.zeros(n, np.int64)
    d, _ = sim(LONG_ROWS, {0: 1}, lvl_long=lvl, since_long=since, lvl_mode="touch")
    assert d["reason"].tolist() == [LY.R_END] and d["stop_at_exit"][0] == 90.0
    since2 = np.array([0, 0, 2, 2, 2, 2])
    d2, _ = sim(LONG_ROWS, {0: 1}, lvl_long=lvl, since_long=since2, lvl_mode="touch")
    assert d2["reason"].tolist() == [R_LVL] and d2["exit_bar"][0] == 3
    # close 模式同样只认成交之后确认的位
    d3, _ = sim(LONG_ROWS, {0: 1}, lvl_long=np.full(n, 99.8), since_long=since, lvl_mode="close")
    assert d3["reason"].tolist() == [LY.R_END]


def test_touch_is_tighten_only():
    rows = [list(r) for r in LONG_ROWS]
    rows[3] = [101, 101, 99.2, 100]       # 第 3 根不碰 98
    rows[4] = [100, 100, 97.0, 97.5]      # 第 4 根 l=97：碰 98，但没碰 95
    n = len(rows)
    d, _ = sim(rows, {0: 1}, lvl_long=lv(n, t2=98.0, t3=95.0), lvl_mode="touch")
    assert d["reason"].tolist() == [R_LVL] and d["exit_bar"][0] == 4 and d["exit_fill"][0] == 98.0


def test_touch_gap_through_level_fills_at_open():
    rows = [list(r) for r in LONG_ROWS]
    rows[3] = [96, 97, 95.5, 96.5]
    n = len(rows)
    d, info = sim(rows, {0: 1}, lvl_long=lv(n, t2=98.0), lvl_mode="touch")
    assert d["reason"].tolist() == [R_LVL] and d["exit_fill"][0] == 96.0 and d["gap"][0] == 1
    assert info["gap_fills"] == 1


def test_short_touch_mirror():
    rows = [(100, 100.5, 99.5, 100), (100, 101, 99, 100), (100, 101, 98, 99), (99, 102.5, 99, 101),
            (101, 101, 100, 100.5)]
    n = len(rows)
    d, _ = sim(rows, {0: -1}, lvl_short=lv(n, t2=102.0), lvl_mode="touch")
    assert d["side"][0] == -1 and d["reason"].tolist() == [R_LVL]
    assert d["exit_bar"][0] == 3 and d["exit_fill"][0] == 102.0
    # 空头不读 lvl_long
    d2, _ = sim(rows, {0: -1}, lvl_long=lv(n, t2=102.0), lvl_mode="touch")
    assert d2["reason"].tolist() == [LY.R_END]


def test_long_close_mode_exits_only_on_close_and_costs_like_taker_close_exit():
    rows = [list(r) for r in LONG_ROWS]
    rows[3] = [101, 101, 97.0, 98.5]      # 盘中跌破 98，收盘 98.5 不离场
    rows[4] = [98.5, 99, 97.5, 97.9]      # 收盘 97.9 < 98 → 收盘离场
    n = len(rows)
    fee, slip = 0.001, 0.0005
    d, _ = sim(rows, {0: 1}, lvl_long=lv(n, t2=98.0, t3=96.0), lvl_mode="close", fee=fee, slip=slip)
    assert d["reason"].tolist() == [R_LVL] and d["exit_bar"][0] == 4
    fx = 97.9 * (1 - slip)
    fill = 100 * (1 + slip)
    assert d["exit_fill"][0] == fx
    assert d["fee"][0] == fee * fill + fee * fx
    # 同一笔交易用时间止损在同一根收盘离场：成本与 R 完全相同（同一套吃单收盘口径）
    d_t, _ = sim(rows, {0: 1}, cfg=K.make_cfg(time_n=4), fee=fee, slip=slip)
    assert d_t["reason"].tolist() == [LY.R_TIME] and d_t["R"][0] == d["R"][0]


def test_short_close_mode():
    rows = [(100, 100.5, 99.5, 100), (100, 101, 99, 100), (100, 101, 98, 99), (99, 102.5, 99, 101.5),
            (101, 103, 100, 102.2), (102, 102, 101, 101.5)]
    n = len(rows)
    d, _ = sim(rows, {0: -1}, lvl_short=lv(n, t2=102.0), lvl_mode="close")
    assert d["reason"].tolist() == [R_LVL] and d["exit_bar"][0] == 4 and d["exit_fill"][0] == 102.2


def test_close_mode_lvl_check_gates_check_but_accumulates_every_bar():
    rows = [list(r) for r in LONG_ROWS]
    rows[3] = [101, 101, 98, 99.0]
    rows[4] = [99, 99.5, 98, 98.2]        # 收盘 98.2 < 98.5，但第 4 根不检查
    rows[5] = [98.2, 98.6, 98.0, 98.3]    # 第 5 根检查：98.3 < 98.5（98.5 来自不检查的第 3 根）
    n = len(rows)
    chk = np.array([False, False, False, False, False, True])
    d, _ = sim(rows, {0: 1}, lvl_long=lv(n, t3=98.5), lvl_mode="close", lvl_check=chk)
    assert d["reason"].tolist() == [R_LVL] and d["exit_bar"][0] == 5
    # 不给 lvl_check：第 4 根就离场
    d2, _ = sim(rows, {0: 1}, lvl_long=lv(n, t3=98.5), lvl_mode="close")
    assert d2["exit_bar"][0] == 4
    # touch 模式忽略 lvl_check
    d3, _ = sim(rows, {0: 1}, lvl_long=lv(n, t3=98.5), lvl_mode="touch", lvl_check=chk)
    d4, _ = sim(rows, {0: 1}, lvl_long=lv(n, t3=98.5), lvl_mode="touch")
    assert d3["exit_bar"].tolist() == d4["exit_bar"].tolist() == [4]


def test_close_mode_keeps_intrabar_initial_stop():
    rows = [list(r) for r in LONG_ROWS]
    rows[3] = [101, 101, 89.0, 99.5]      # 盘中打到初始止损 90
    n = len(rows)
    d, _ = sim(rows, {0: 1}, lvl_long=lv(n, t2=98.0), lvl_mode="close")
    assert d["reason"].tolist() == [LY.R_SL] and d["exit_fill"][0] == 90.0


def test_touch_with_be_r():
    # be_R = 0.1（阈值 101），be_off = 0：第 1 根 h=101 触发保本（第 2 根起止损 100）
    cfg = K.make_cfg(be_R=0.1)
    rows = [list(r) for r in LONG_ROWS]
    rows[2] = [100, 102, 100.1, 101]      # 不碰 100
    rows[3] = [101, 101, 99.9, 100.5]     # 碰 100
    n = len(rows)
    # 结构位 98 低于保本位 → 不移动，原因 BE
    d, info = sim(rows, {0: 1}, cfg=cfg, lvl_long=lv(n, t2=98.0), lvl_mode="touch")
    assert d["reason"].tolist() == [LY.R_BE] and d["exit_fill"][0] == 100.0 and info["be_moves"] == 1
    # 结构位 100.3 高于保本位 → 同一根先保本、再被结构位收紧，原因 LVL
    d2, _ = sim(rows, {0: 1}, cfg=cfg, lvl_long=lv(n, t2=100.3), lvl_mode="touch")
    assert d2["reason"].tolist() == [R_LVL] and d2["exit_fill"][0] == 100.3


def test_touch_and_tp_same_bar_stop_first():
    cfg = K.make_cfg(tp_R=0.3)            # 止盈 103
    rows = [list(r) for r in LONG_ROWS]
    rows[3] = [101, 104, 97.0, 100]
    n = len(rows)
    d, info = sim(rows, {0: 1}, cfg=cfg, lvl_long=lv(n, t2=98.0), lvl_mode="touch")
    assert d["reason"].tolist() == [R_LVL] and info["both_stop_first"] == 1
    # close 模式：盘中止盈先于收盘检查
    d2, _ = sim(rows, {0: 1}, cfg=cfg, lvl_long=lv(n, t2=99.5), lvl_mode="close")
    assert d2["reason"].tolist() == [LY.R_TP]


def test_simulate_rejects_bad_lvl_inputs():
    n = len(LONG_ROWS)
    with pytest.raises(ValueError, match="lvl_mode"):
        sim(LONG_ROWS, {0: 1}, lvl_long=lv(n, t2=98.0))
    with pytest.raises(ValueError, match="确认根"):
        sim(LONG_ROWS, {0: 1}, lvl_long=lv(n, t2=98.0), since_long=np.full(n, 5), lvl_mode="touch")


def test_all_nan_levels_identical_to_off():
    case = fuzz_inputs.make_case(11)
    n = len(case["C"])
    base = dict(sl=case["sl"], cfg=case["cfg"], atr=case["atr"], rate=case["rate"], fee_taker=0.0005,
                slip=0.0002, end_flat=True)
    sig = case["sig"]
    tr0, i0 = K.simulate(case["ts"], case["O"], case["H"], case["L"], case["C"], sig, **base)
    for mode in ("touch", "close"):
        tr1, i1 = K.simulate(case["ts"], case["O"], case["H"], case["L"], case["C"], sig, **base,
                             lvl_long=np.full(n, NAN), lvl_short=np.full(n, NAN),
                             lvl_since_long=np.zeros(n, np.int64), lvl_since_short=np.zeros(n, np.int64),
                             lvl_mode=mode)
        assert np.array_equal(tr0, tr1, equal_nan=True) and np.array_equal(i0, i1)


# ====================================================================== 三份实现一致
def _add_lvl(case, seed):
    """在模糊测试场景上随机加结构位：多头位在收盘下方、空头位在上方，确认根可早于成交根（检验过滤）。"""
    rng = np.random.default_rng(seed + 991)
    C = case["C"]
    n = len(C)
    rngw = float(np.mean(case["H"] - case["L"]))
    out = {}
    for key, sign in (("l", -1.0), ("s", 1.0)):
        has = rng.random(n) < rng.uniform(0.05, 0.5)
        lvl = np.where(has, C + sign * rng.uniform(-0.5, 3.0, n) * rngw, NAN)
        since = np.arange(n, dtype=np.int64) - rng.integers(0, 15, n)
        out["lvl_" + key] = lvl
        out["lsn_" + key] = since
    mode = int(rng.integers(1, 3))
    out["lvl_mode"] = mode
    if mode == LY.LVL_CLOSE:
        out["lchk"] = np.ones(n, bool) if rng.random() < 0.4 else (rng.random(n) < 0.3)
    else:
        out["lchk"] = np.zeros(1, bool)
    return out


def _kernel_lvl(case, lv_):
    cap = int(np.count_nonzero(case["sig"])) + 2
    trades = np.zeros((cap, LY.T_NCOL))
    info = np.zeros(LY.I_NINFO, dtype=np.int64)
    nt = K.run_one_lvl(case["ts"], case["O"], case["H"], case["L"], case["C"], case["sig"], case["px"],
                       case["sl"], case["tp"], case["atr"], case["xl"], case["xs"], case["rate"],
                       case["entry_mode"], case["ttl"], case["sl_abs"], case["tp_mode"], case["use_x"],
                       case["fee_taker"], case["fee_maker"], case["slip"], case["slip_limit"],
                       case["warm"], case["end_flat"], case["legacy_funding"], case["cfg"],
                       lv_["lvl_l"], lv_["lvl_s"], lv_["lsn_l"], lv_["lsn_s"], lv_["lchk"], lv_["lvl_mode"],
                       trades, info)
    return trades[:nt].copy(), info


def test_kernel_equals_pyref_with_levels_fuzz():
    INT = [LY.T_SIDE, LY.T_SIG_BAR, LY.T_ENTRY_BAR, LY.T_EXIT_BAR, LY.T_REASON, LY.T_GAP, LY.T_PARTIAL, LY.T_MAKER]
    n_lvl = {LY.LVL_TOUCH: 0, LY.LVL_CLOSE: 0}
    total = 0
    for seed in range(600):
        case = fuzz_inputs.make_case(seed)
        lv_ = _add_lvl(case, seed)
        tr_nb, info_nb = _kernel_lvl(case, lv_)
        tr_py, info_py = pyref.run_one_py(**case, **lv_)
        assert tr_py.shape == tr_nb.shape, f"seed={seed}"
        assert np.array_equal(info_py, info_nb), f"seed={seed}"
        if not len(tr_py):
            continue
        assert np.array_equal(tr_py[:, INT], tr_nb[:, INT]), f"seed={seed}"
        flt = [c for c in range(LY.T_NCOL) if c not in INT]
        a, b = tr_py[:, flt], tr_nb[:, flt]
        assert np.array_equal(np.isnan(a), np.isnan(b))
        ok = ~np.isnan(a)
        assert np.all(np.abs(a[ok] - b[ok]) <= np.maximum(1e-9 * np.abs(a[ok]), 1e-12)), f"seed={seed}"
        total += len(tr_py)
        n_lvl[lv_["lvl_mode"]] += int((tr_py[:, LY.T_REASON] == R_LVL).sum())
    assert total > 3000
    assert n_lvl[LY.LVL_TOUCH] > 200 and n_lvl[LY.LVL_CLOSE] > 200, n_lvl


@pytest.mark.parametrize("entry", ["close", "next_open", "limit"])
def test_sweep_equals_run_one_with_levels(entry):
    rng = np.random.default_rng(5)
    n = 1500
    c = 100 + np.cumsum(rng.normal(0, 0.4, n))
    o = np.concatenate(([c[0]], c[:-1])) + rng.normal(0, 0.05, n)
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.25, n))
    l_ = np.minimum(o, c) - np.abs(rng.normal(0, 0.25, n))
    ts = ts_of(n)
    G = 3
    sig2d = np.zeros((G, n), np.int8)
    sig2d[0, 5::23] = 1
    sig2d[1, 9::31] = -1
    sig2d[2, 3::17] = np.where(rng.random(len(range(3, n, 17))) < 0.5, 1, -1)
    atr = np.full(n, 0.6)
    sl = np.full(n, 1.2)
    px = np.where(np.arange(n) % 2 == 0, c - 0.3, c + 0.3) if entry == "limit" else np.zeros(1)
    if entry == "limit":
        px = np.where(sig2d.sum(0) >= 0, c - 0.3, c + 0.3)
    exits = vx.Exits(sl_mult=[1.0, 2.5], tp_R=[None, 2.0], be_R=[None, 0.8], trail=[None, (1.0, 1.5)])
    cfgs = np.ascontiguousarray(exits.cfgs())
    E = cfgs.shape[0]
    mob = (np.arange(n) // 300).astype(np.int32)
    M = int(mob.max()) + 1
    cand_ptr, cand_idx = SW.build_candidates(sig2d)
    for mode in (LY.LVL_TOUCH, LY.LVL_CLOSE):
        lvl_l = np.where(rng.random(n) < 0.2, l_ - 0.1, NAN)
        lvl_s = np.where(rng.random(n) < 0.2, h + 0.1, NAN)
        lsn = np.arange(n, dtype=np.int64) - rng.integers(0, 6, n)
        lchk = (np.arange(n) % 3 == 2) if mode == LY.LVL_CLOSE else np.zeros(1, bool)
        stats = np.zeros((G, E, LY.S_NSTAT))
        mR = np.zeros((G, E, M))
        mN = np.zeros((G, E, M))
        SW.sweep_block_lvl(ts, o, h, l_, c, sig2d, cand_ptr, cand_idx, px, sl, np.zeros(1), atr,
                           np.zeros(1, bool), np.zeros(1, bool), np.zeros(n), mob, LY.ENTRY_MODES[entry], 3, False,
                           LY.TP_R, False, 0.0005, 0.0002, 0.0002, 0.0, 10, True, False, cfgs,
                           lvl_l, lvl_s, lsn, lsn, lchk, mode, 0, E, stats, mR, mN)
        n_lvl = 0
        for g in range(G):
            for e in range(E):
                trades = np.zeros((int(np.count_nonzero(sig2d[g])) + 1, LY.T_NCOL))
                info = np.zeros(LY.I_NINFO, np.int64)
                nt = K.run_one_lvl(ts, o, h, l_, c, sig2d[g], px, sl, np.zeros(1), atr, np.zeros(1, bool),
                                   np.zeros(1, bool), np.zeros(n), LY.ENTRY_MODES[entry], 3, False, LY.TP_R, False,
                                   0.0005, 0.0002, 0.0002, 0.0, 10, True, False, cfgs[e],
                                   lvl_l, lvl_s, lsn, lsn, lchk, mode, trades, info)
                ref = np.zeros(LY.S_NSTAT)
                K.trade_stats(trades, nt, ref)
                r_ = np.zeros(M)
                n_ = np.zeros(M)
                K.month_sums(trades, nt, mob, r_, n_)
                assert np.array_equal(ref, stats[g, e]), (entry, mode, g, e)
                assert np.array_equal(r_, mR[g, e]) and np.array_equal(n_, mN[g, e])
                n_lvl += int((trades[:nt, LY.T_REASON] == R_LVL).sum())
        assert n_lvl > 20, (entry, mode, n_lvl)


# ====================================================================== 美股内核
def _us_seq(n):
    return dict(O=np.full(n, 100.0), H=np.full(n, 100.2), L=np.full(n, 99.8), C=np.full(n, 100.0),
                real=np.ones(n, bool), sess=np.zeros(n, np.int64), slip_bar=np.zeros(n))


def test_us_touch_level_confirmed_on_stale_bar_applies_from_next_real_bar():
    b = _us_seq(8)
    b["real"][2] = False                  # 位在陈旧的第 2 根确认
    b["L"][3] = 99.0                      # 第 3 根（真实）碰 99.5
    sig = np.zeros(8, np.int8)
    sig[0] = 1
    tr, info = simulate_us(b, sig, sl=np.full(8, 5.0), cfg=dict(), end_flat=True,
                           lvl_long=lv(8, t2=99.5), lvl_since_long=np.arange(8), lvl_mode="touch")
    assert int(tr[0, LY.T_REASON]) == R_LVL and int(tr[0, LY.T_EXIT_BAR]) == 3 and tr[0, LY.T_EXIT_FILL] == 99.5


def test_us_close_check_on_stale_bar_deferred_to_next_real_bar():
    b = _us_seq(8)
    b["real"][3] = False
    b["C"][3] = 99.0                      # 陈旧收盘跌破 99.5：不在陈旧根上离场
    b["C"][4] = 99.4                      # 下一根真实收盘仍在下方 → 顺延的检查在这里离场
    sig = np.zeros(8, np.int8)
    sig[0] = 1
    chk = np.zeros(8, bool)
    chk[3] = True                         # 只有陈旧的第 3 根是检查根
    tr, _ = simulate_us(b, sig, sl=np.full(8, 5.0), cfg=dict(), end_flat=True, lvl_long=lv(8, t2=99.5),
                        lvl_since_long=np.arange(8), lvl_mode="close", lvl_check=chk)
    assert int(tr[0, LY.T_REASON]) == R_LVL and int(tr[0, LY.T_EXIT_BAR]) == 4 and tr[0, LY.T_EXIT_FILL] == 99.4


def test_us_close_exit_before_eod():
    b = _us_seq(6)
    b["C"][5] = 99.0
    sig = np.zeros(6, np.int8)
    sig[0] = 1
    tr, _ = simulate_us(b, sig, sl=np.full(6, 5.0), cfg=dict(), end_flat=True, flat_at_close=True,
                        lvl_long=lv(6, t2=99.5), lvl_since_long=np.arange(6), lvl_mode="close")
    assert int(tr[0, LY.T_REASON]) == R_LVL and int(tr[0, LY.T_EXIT_BAR]) == 5


@pytest.mark.parametrize("entry", ["close", "next_open", "limit"])
def test_us_sweep_equals_run_one_with_levels(entry):
    from vx._layout import ENTRY_MODES
    rng = np.random.default_rng(7)
    n = 600
    c = 100 + np.cumsum(rng.normal(0, 0.3, n))
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.2, n))
    l_ = np.minimum(o, c) - np.abs(rng.normal(0, 0.2, n))
    real = rng.random(n) > 0.15
    sess = (np.arange(n) // 60).astype(np.int64)
    rcount = np.cumsum(real).astype(np.int64)
    eod = np.zeros(n, bool)
    idx = np.flatnonzero(real)
    last = np.append(sess[idx][1:] != sess[idx][:-1], True)
    eod[idx[last]] = True
    noentry = eod.copy()
    slip = np.full(n, 0.0002)
    sig = np.zeros((2, n), np.int8)
    sig[0, ::7] = 1
    sig[1, 3::9] = -1
    sig[:, ~real] = 0
    lastreal = int(idx[-1])
    noentry[lastreal] = True
    sig[:, noentry] = 0                   # 与 USStudy 一致：执行掩码先把禁入根的信号置 0（prep.mask_signals）
    nextr = np.full(n, -1, np.int64)
    nextr[idx[:-1]] = idx[1:]
    px = np.where(sig.sum(0) >= 0, c - 0.2, c + 0.2) if entry == "limit" else np.zeros(1)
    ex = UExits(sl_mult=[1.0, 2.0], tp_R=[2.0, None], be_R=[None, 0.7], trail=[None, (1.0, 1.0)])
    cfgs = np.ascontiguousarray(ex.cfgs())
    E = cfgs.shape[0]
    cand_ptr, cand_idx = SW.build_candidates(sig)
    atr = np.full(n, 0.5)
    sl = np.full(n, 1.0)
    mob = np.zeros(n, np.int32)
    for mode in (LY.LVL_TOUCH, LY.LVL_CLOSE):
        lvl_l = np.where(rng.random(n) < 0.25, l_ - 0.05, NAN)
        lvl_s = np.where(rng.random(n) < 0.25, h + 0.05, NAN)
        lsn = np.arange(n, dtype=np.int64) - rng.integers(0, 5, n)
        lchk = (np.arange(n) % 3 == 0) if mode == LY.LVL_CLOSE else np.zeros(1, bool)
        stats = np.zeros((2, E, S_NSTAT_US))
        mR = np.zeros((2, E, 1))
        mN = np.zeros((2, E, 1))
        USW.sweep_block_us_lvl(o, h, l_, c, sig, cand_ptr, cand_idx, px, sl, np.zeros(1), atr,
                               np.zeros(1, bool), np.zeros(1, bool), real, sess, rcount, eod, noentry, slip, 0.0001,
                               nextr, np.int64(lastreal), np.zeros(n), mob, ENTRY_MODES[entry], np.int64(3),
                               False, np.int64(LY.TP_R), False, 0.0, np.int64(0), True, cfgs,
                               lvl_l, lvl_s, lsn, lsn, lchk, np.int64(mode), 0, E, stats, mR, mN)
        n_lvl = 0
        for g in range(2):
            for e in range(E):
                trades = np.zeros((int(np.count_nonzero(sig[g])) + 1, LY.T_NCOL))
                info = np.zeros(I_NINFO_US, np.int64)
                nt = run_one_us_lvl(o, h, l_, c, sig[g], px, sl, np.zeros(1), atr, np.zeros(1, bool),
                                    np.zeros(1, bool), real, sess, rcount, eod, noentry, slip, 0.0001, lastreal,
                                    np.int64(ENTRY_MODES[entry]), np.int64(3), False, np.int64(LY.TP_R), False,
                                    0.0, np.int64(0), True, cfgs[e], lvl_l, lvl_s, lsn, lsn, lchk,
                                    np.int64(mode), trades, info)
                ref = np.zeros(S_NSTAT_US)
                trade_stats_us(trades, int(nt), ref)
                assert np.array_equal(ref, stats[g, e]), (entry, mode, g, e)
                n_lvl += int((trades[:nt, LY.T_REASON] == R_LVL).sum())
        assert n_lvl > 10, (entry, mode, n_lvl)


# ====================================================================== 审计
def _swing_lvl(ctx, right=3, leak=False):
    """入场后的摆动低点 − 0.05·ATR，向前填充，确认根 = 摆动点被确认的那根。
    leak=True：把摆动低点放回摆动点本身那根（右边 right 根还没走完就用了）→ 前视。"""
    p, _ = ctx.pivot_low(3, right)
    atr = ctx.atr(14)
    n = ctx.n
    conf = np.flatnonzero(~np.isnan(p))
    val = p - 0.05 * atr
    pos = conf - right if leak else conf
    at = np.full(n, NAN)
    at[pos] = val[conf]
    mark = np.full(n, -1, dtype=np.int64)
    mark[pos] = pos
    since = np.maximum.accumulate(mark)
    lvl = np.where(since >= 0, at[np.maximum(since, 0)], NAN)
    return lvl, since


def _donchian_lvl(ctx, p):
    atr = ctx.atr(14)
    lvl, since = _swing_lvl(ctx, leak=getattr(p, "leak", False))
    return Intent(long=ctx.c > ctx.prev_max("h", 20), stop_dist=atr, lvl_long=lvl, lvl_since=since,
                  lvl_mode=getattr(p, "mode", "touch"))


def test_honest_level_passes_lookahead_and_warmup_audit():
    bars = make_bars(3, 6000)
    r = audit_lookahead(_donchian_lvl, bars, Params(mode="close"), n_sig_cuts=16)
    assert r["status"] == "pass", r["detail"]
    assert "lvl_long" in r["fields"] and "lvl_age_long" in r["fields"]
    w = audit_warmup(_donchian_lvl, bars, Params(mode="touch"), warm=200)
    assert w["status"] == "pass", w["detail"]


def test_leaky_level_fails_lookahead_audit():
    bars = make_bars(3, 6000)
    r = audit_lookahead(_donchian_lvl, bars, Params(mode="touch", leak=True), n_sig_cuts=16)
    assert r["status"] == "fail"
    assert r["fields"]["lvl_long"]["n_bad"] > 0


@pytest.fixture
def _tmp_access_log(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "ACCESS_LOG", tmp_path / "access_log.jsonl")
    monkeypatch.delenv("VX_ALLOW_REF", raising=False)


HYP = "测试用：Donchian 突破后用入场后确认的摆动低点作结构位止损，只验证引擎流程，不代表任何结论。"


def test_crypto_study_with_levels_end_to_end(tmp_path, _tmp_access_log):
    st = vx.Study(name="lvl_e2e", signals=_donchian_lvl, hypothesis=HYP, tf="1H", symbols=["ETH"],
                  grid=dict(mode=["touch", "close"]), base=dict(mode="touch"),
                  exits=vx.Exits(sl_mult=[2.0], tp_R=[None, 3.0], be_R=[None, 1.0]), entry="close", dir=tmp_path)
    res = st.run("dev", audit="strict")
    tr = res.trades("ETH")
    reasons = {t["reason"] for t in tr}
    assert "LVL" in reasons
    n_lvl = sum(1 for t in tr if t["reason"] == "LVL")
    text = res.report_path.read_text(encoding="utf-8")
    assert "基线平仓原因" in text and res.report["exit_reasons"]["ETH"]["LVL"] == n_lvl
    # 泄露版本在 strict 模式被拦下
    st2 = vx.Study(name="lvl_e2e_leak", signals=_donchian_lvl, hypothesis=HYP, tf="1H", symbols=["ETH"],
                   grid=dict(leak=[True]), base=dict(leak=True), exits=vx.Exits(sl_mult=[2.0]), entry="close",
                   dir=tmp_path)
    with pytest.raises(LookaheadError):
        st2.run("dev", audit="strict")


@pytest.fixture(scope="module")
def us_root(tmp_path_factory):
    d = tmp_path_factory.mktemp("us_lvl_fixture")
    fixture.make_fixture(d, symbols=["AAA", "BBB"])
    return d


def _us_lvl(ctx, p):
    c = ctx.c
    atr = ctx.atr(14)
    lvl, since = _swing_lvl(ctx, leak=getattr(p, "leak", False))
    long_ = (c > ctx.prev_max("h", 12)) & ctx.real
    chk = ctx.bars_since_open() % 3 == 2           # 只在「15m 收盘」那根检查（5m 上每 3 根）
    return vx.Intent(long=long_, stop_dist=np.where(np.isfinite(atr), 2 * atr, 1.0), lvl_long=lvl,
                     lvl_since=since, lvl_mode="close", lvl_check=chk)


def test_us_study_with_levels_end_to_end(us_root, tmp_path):
    st = vx.Study(market="us", name="lvl_us", signals=_us_lvl, hypothesis=HYP, timeframe="5m", universe=1500,
                  symbols=["AAA", "BBB"], grid=dict(k=[1]), base=dict(k=1),
                  exits=UExits(sl_mult=[1.0], tp_R=[None, 3.0], flat_at_close=True), entry="close", min_trades=3,
                  root=us_root, dir=tmp_path)
    res = st.run("dev", audit="strict", write=True)
    er = res.report["exit_reasons"]
    assert er.get("LVL", 0) > 0, er
    text = res.report_path.read_text(encoding="utf-8")
    assert "### 平仓原因（基线" in text and f"| {er['LVL']} |" in text
    st2 = vx.Study(market="us", name="lvl_us_leak", signals=_us_lvl, hypothesis=HYP, timeframe="5m",
                   universe=1500, symbols=["AAA"], grid=dict(leak=[True]), base=dict(leak=True),
                   exits=UExits(sl_mult=[1.0], flat_at_close=True), entry="close", min_trades=3, root=us_root,
                   dir=tmp_path)
    with pytest.raises(LookaheadError):
        st2.run("dev", audit="strict", write=True)
