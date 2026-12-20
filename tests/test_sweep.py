"""vx.sweep 对账测试：sweep_block 的 stats / month_R / month_n 必须与「run_one + trade_stats + month_sums」逐位相同。

真实行情上的逐位对账（含与旧引擎的对照）在私有测试里，这里只用随机生成的输入。
"""
import itertools
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vx.ind import atr as wilder_atr                                       # noqa: E402

from vx._layout import (                                                   # noqa: E402
    T_NCOL, I_NINFO, S_NSTAT, C_NCFG,
    C_SL_MULT, C_TP_R, C_BE_R, C_BE_OFF, C_TRAIL_START, C_TRAIL_MULT, C_TIME_N, C_TIME_MINR,
    C_PT_FRAC, C_PT_R,
    E_CLOSE, E_NEXT_OPEN, E_LIMIT, E_STOP,
    TP_NONE, TP_R, TP_DIST, TP_ABS,
)
from vx.kernel import run_one, trade_stats, month_sums                    # noqa: E402
from vx.sweep import build_candidates, sweep_block, month_index, warmup   # noqa: E402

H1_MS = 3_600_000
EIGHT_H_MS = 8 * H1_MS
CUTOFF_MS = 1_719_792_000_000          # 2024-07-01 00:00 UTC（不含）
SENTINEL = 7.25                        # 预填到输出数组里，用来检查「别的切片不被改动」
N_FUZZ = 320
ALL_MODES = (E_CLOSE, E_NEXT_OPEN, E_LIMIT, E_STOP)
MODE_NAMES = {E_CLOSE: "close", E_NEXT_OPEN: "next_open", E_LIMIT: "limit", E_STOP: "stop"}

assert CUTOFF_MS == int(pd.Timestamp("2024-07-01", tz="UTC").timestamp() * 1000)


# ====================================================================== 参考实现（逐个 run_one）
def ref_block(ts, O, H, L, C, sig2d, px, sl, tp, atr, xl, xs, rate, month_of_bar, M,
              entry_mode, ttl, sl_abs, tp_mode, use_x, fee_taker, fee_maker, slip, slip_limit,
              warm, end_flat, legacy_funding, cfgs):
    G = sig2d.shape[0]
    E = cfgs.shape[0]
    stats = np.zeros((G, E, S_NSTAT))
    mR = np.zeros((G, E, M))
    mn = np.zeros((G, E, M))
    for g in range(G):
        cap = int(np.count_nonzero(sig2d[g])) + 1
        for e in range(E):
            trades = np.zeros((cap, T_NCOL), np.float64)
            info = np.zeros(I_NINFO, np.int64)
            nt = run_one(ts, O, H, L, C, sig2d[g], px, sl, tp, atr, xl, xs, rate, entry_mode, ttl,
                         sl_abs, tp_mode, use_x, fee_taker, fee_maker, slip, slip_limit, warm,
                         end_flat, legacy_funding, cfgs[e], trades, info)
            trade_stats(trades, nt, stats[g, e])
            month_sums(trades, nt, month_of_bar, mR[g, e], mn[g, e])
    return stats, mR, mn


# ====================================================================== 合成场景
def gen_scenario(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(200, 3001))
    base = (1_700_000_000_000 // EIGHT_H_MS) * EIGHT_H_MS + int(rng.integers(0, 8)) * H1_MS
    ts = base + np.arange(n, dtype=np.int64) * H1_MS

    # 随机游走 + 跳空
    ret = rng.normal(0.0, 0.006, n)
    jump = rng.random(n) < 0.02
    ret[jump] += rng.normal(0.0, 0.02, int(jump.sum()))
    c = 100.0 * np.exp(np.cumsum(ret))
    gap = rng.normal(0.0, 0.001, n)
    big = rng.random(n) < 0.04
    gap[big] += rng.normal(0.0, 0.012, int(big.sum()))
    o = np.empty(n)
    o[0] = c[0]
    o[1:] = c[:-1] * np.exp(gap[1:])
    h = np.maximum(o, c) * (1.0 + rng.random(n) * 0.004)
    lo = np.minimum(o, c) * (1.0 - rng.random(n) * 0.004)
    O, H, L, C = (np.ascontiguousarray(x, dtype=np.float64) for x in (o, h, lo, c))

    # 止损距离基数 / 绝对价止损 / 止盈 / 委托价（部分故意非法）
    atr = wilder_atr(H, L, C, 14) if rng.random() < 0.7 else rng.uniform(0.05, 1.5, n) * C * 0.01
    if rng.random() < 0.05:
        atr = np.where(rng.random(n) < 0.05, np.nan, atr)
    sl_dist = atr.copy() if rng.random() < 0.8 else rng.uniform(0.2, 2.0, n) * C * 0.01
    sl_sign = 1.0 if rng.random() < 0.5 else -1.0
    sl_px = C * (1.0 - sl_sign * rng.uniform(0.003, 0.05, n))
    flip = rng.random(n) < 0.1
    sl_px[flip] = C[flip] * (1.0 + sl_sign * rng.uniform(0.003, 0.05, int(flip.sum())))
    sl_px[rng.random(n) < 0.05] = np.nan
    tp_abs = C * (1.0 + rng.choice([-1.0, 1.0], n) * rng.uniform(0.003, 0.06, n))
    tp_abs[rng.random(n) < 0.1] = np.nan
    tp_dist = rng.uniform(0.3, 6.0, n) * C * 0.01
    neg = rng.random(n) < 0.03
    tp_dist[neg] = -tp_dist[neg]
    tp_dist[rng.random(n) < 0.08] = np.nan
    px_all = C * (1.0 + rng.choice([-1.0, 1.0], n) * rng.uniform(0.001, 0.01, n))
    px_all[rng.random(n) < 0.05] = np.nan

    # 资金费：只在 8h 对齐的 bar 上结算，含负值
    rate = np.zeros(n)
    settle = (ts % EIGHT_H_MS) == 0
    pay = settle & (rng.random(n) < 0.8)
    rate[pay] = rng.uniform(-0.0015, 0.0015, int(pay.sum()))
    if rng.random() < 0.25:                # 约四分之一的场景完全没有资金费
        rate[:] = 0.0

    # 进场信号：G 组，有的很稀疏、有的很密，最后一根也可能有信号
    G = int(rng.integers(1, 13))
    sig2d = np.zeros((G, n), np.int8)
    for g in range(G):
        r = rng.random()
        dens = 0.6 if r < 0.1 else rng.uniform(0.01, 0.2)
        mask = rng.random(n) < dens
        sig2d[g, mask] = rng.choice([-1, 1], int(mask.sum()))
        if rng.random() < 0.5:
            sig2d[g, n - 1] = rng.choice([-1, 1])

    # 标量参数
    entry_mode = int(rng.choice(ALL_MODES))
    ttl = int(rng.integers(1, 6))
    sl_abs = bool(rng.random() < 0.4)
    tp_mode = int(rng.choice([TP_NONE, TP_R, TP_DIST, TP_ABS]))
    use_x = bool(rng.random() < 0.4)
    fee_taker = float(rng.uniform(0.0, 0.001))
    fee_maker = float(rng.uniform(0.0, 0.001))
    slip = float(rng.uniform(0.0, 0.002))
    slip_limit = float(rng.uniform(0.0, 0.002)) if rng.random() < 0.7 else 0.0
    warm = int(rng.integers(0, max(1, n // 4))) if rng.random() < 0.5 else 0
    end_flat = bool(rng.random() < 0.5)
    legacy_funding = bool(rng.random() < 0.5)

    # 出场配置 E 组（每项独立随机开关）
    E = int(rng.integers(1, 9))
    cfgs = np.full((E, C_NCFG), np.nan)
    for e in range(E):
        cfg = cfgs[e]
        cfg[C_SL_MULT] = rng.uniform(0.3, 4.0)
        if rng.random() < 0.7:
            cfg[C_TP_R] = rng.uniform(0.5, 5.0)
        if rng.random() < 0.4:
            cfg[C_BE_R] = rng.uniform(0.2, 2.5)
            cfg[C_BE_OFF] = rng.uniform(0.0, 0.002) if rng.random() < 0.5 else 0.0
        if rng.random() < 0.4:
            cfg[C_TRAIL_START] = rng.uniform(0.2, 2.5)
            cfg[C_TRAIL_MULT] = rng.uniform(0.5, 4.0)
        if rng.random() < 0.4:
            cfg[C_TIME_N] = float(rng.integers(1, 81))
            cfg[C_TIME_MINR] = rng.uniform(-1.0, 1.0) if rng.random() < 0.5 else np.inf
        if rng.random() < 0.4:
            cfg[C_PT_FRAC] = rng.uniform(0.1, 0.9)
            cfg[C_PT_R] = rng.uniform(0.3, 3.0)

    # 占位数组：对应功能全关时用长度 1 的占位，检验内核不去读它
    atr_arr = atr if np.any(np.isfinite(cfgs[:, C_TRAIL_START])) else np.zeros(1)
    tp_arr = tp_abs if tp_mode == TP_ABS else (tp_dist if tp_mode == TP_DIST else np.zeros(1))
    if use_x:
        xl = rng.random(n) < 0.02
        xs = rng.random(n) < 0.02
    else:
        xl = np.zeros(1, np.bool_)
        xs = np.zeros(1, np.bool_)
    px = px_all if entry_mode in (E_LIMIT, E_STOP) else np.zeros(1)
    if sl_abs:
        sl_arr = np.ascontiguousarray(sl_px, dtype=np.float64)
    else:
        sl_arr = np.ascontiguousarray(sl_dist, dtype=np.float64)

    return dict(
        seed=seed, n=n, ts=ts, O=O, H=H, L=L, C=C, sig2d=np.ascontiguousarray(sig2d),
        px=np.ascontiguousarray(px, dtype=np.float64), sl=sl_arr,
        tp=np.ascontiguousarray(tp_arr, dtype=np.float64), atr=np.ascontiguousarray(atr_arr, dtype=np.float64),
        xl=np.ascontiguousarray(xl, dtype=np.bool_), xs=np.ascontiguousarray(xs, dtype=np.bool_),
        rate=rate, entry_mode=entry_mode, ttl=ttl, sl_abs=sl_abs, tp_mode=tp_mode, use_x=use_x,
        fee_taker=fee_taker, fee_maker=fee_maker, slip=slip, slip_limit=slip_limit, warm=warm,
        end_flat=end_flat, legacy_funding=legacy_funding, cfgs=np.ascontiguousarray(cfgs),
        E=E, G=G,
    )


def _sweep_args(sc, cand_ptr, cand_idx, mob):
    return (sc["ts"], sc["O"], sc["H"], sc["L"], sc["C"], sc["sig2d"], cand_ptr, cand_idx, sc["px"],
            sc["sl"], sc["tp"], sc["atr"], sc["xl"], sc["xs"], sc["rate"], mob,
            sc["entry_mode"], sc["ttl"], sc["sl_abs"], sc["tp_mode"], sc["use_x"], sc["fee_taker"],
            sc["fee_maker"], sc["slip"], sc["slip_limit"], sc["warm"], sc["end_flat"],
            sc["legacy_funding"], sc["cfgs"])


def _ref_args(sc, mob, M):
    return (sc["ts"], sc["O"], sc["H"], sc["L"], sc["C"], sc["sig2d"], sc["px"], sc["sl"], sc["tp"],
            sc["atr"], sc["xl"], sc["xs"], sc["rate"], mob, M,
            sc["entry_mode"], sc["ttl"], sc["sl_abs"], sc["tp_mode"], sc["use_x"], sc["fee_taker"],
            sc["fee_maker"], sc["slip"], sc["slip_limit"], sc["warm"], sc["end_flat"],
            sc["legacy_funding"], sc["cfgs"])


# ====================================================================== 测试
def test_warmup_compiles():
    secs = warmup()
    print(f"\n[warmup] 编译耗时 {secs:.2f} s")
    assert secs >= 0.0


def test_build_candidates_matches_flatnonzero():
    rng = np.random.default_rng(7)
    sig2d = np.zeros((5, 400), np.int8)
    for g in range(5):
        m = rng.random(400) < rng.uniform(0.0, 0.5)
        sig2d[g, m] = rng.choice([-1, 1], int(m.sum()))
    cand_ptr, cand_idx = build_candidates(sig2d)
    assert cand_ptr.dtype == np.int64 and cand_ptr.shape == (6,)
    for g in range(5):
        want = np.flatnonzero(sig2d[g])
        got = cand_idx[cand_ptr[g]:cand_ptr[g + 1]]
        assert np.array_equal(got, want), f"第 {g} 组候选下标不对"


def test_month_index_contiguous():
    stamps = ["2021-01-31 23:00", "2021-02-01 00:00", "2021-03-15 12:00", "2021-05-01 00:00"]
    ts = np.array([int(pd.Timestamp(x, tz="UTC").value // 1_000_000) for x in stamps], dtype=np.int64)
    mob, labels = month_index(ts)
    assert labels == ["2021-01", "2021-02", "2021-03", "2021-04", "2021-05"]
    assert mob.dtype == np.int32
    assert mob.tolist() == [0, 1, 2, 4]


def test_bad_inputs_raise_chinese_value_error():
    sc = gen_scenario(12345)
    mob, labels = month_index(sc["ts"])
    cand_ptr, cand_idx = build_candidates(sc["sig2d"])
    G, E, M = sc["G"], sc["E"], len(labels)
    stats = np.zeros((G, E, S_NSTAT))
    mR = np.zeros((G, E, M))
    mn = np.zeros((G, E, M))
    with pytest.raises(ValueError):
        sweep_block(*_sweep_args(sc, cand_ptr, cand_idx, mob), 2, 1, stats, mR, mn)


def test_fuzz_bitwise_equal_to_run_one():
    total_combos = 0
    total_trades = 0
    mode_hits = {m: 0 for m in ALL_MODES}
    sentinel_checked = 0
    for seed in range(N_FUZZ):
        sc = gen_scenario(seed)
        mob, labels = month_index(sc["ts"])
        M = len(labels)
        cand_ptr, cand_idx = build_candidates(sc["sig2d"])
        G, E = sc["G"], sc["E"]

        rng = np.random.default_rng(10_000 + seed)
        if rng.random() < 0.5:
            e_lo, e_hi = 0, E
        else:
            e_lo = int(rng.integers(0, E))
            e_hi = int(rng.integers(e_lo + 1, E + 1))

        stats = np.full((G, E, S_NSTAT), SENTINEL)
        mR = np.full((G, E, M), SENTINEL)
        mn = np.full((G, E, M), SENTINEL)
        sweep_block(*_sweep_args(sc, cand_ptr, cand_idx, mob), e_lo, e_hi, stats, mR, mn)

        ref_stats, ref_mR, ref_mn = ref_block(*_ref_args(sc, mob, M))

        ctx = f"seed={seed} mode={MODE_NAMES[sc['entry_mode']]} n={sc['n']} G={G} E={E} [{e_lo},{e_hi})"
        assert np.array_equal(stats[:, e_lo:e_hi], ref_stats[:, e_lo:e_hi]), f"stats 不一致：{ctx}"
        assert np.array_equal(mR[:, e_lo:e_hi], ref_mR[:, e_lo:e_hi]), f"month_R 不一致：{ctx}"
        assert np.array_equal(mn[:, e_lo:e_hi], ref_mn[:, e_lo:e_hi]), f"month_n 不一致：{ctx}"
        # 区间外的切片不得被改动
        outside = np.ones(E, bool)
        outside[e_lo:e_hi] = False
        if outside.any():
            sentinel_checked += 1
            assert np.all(stats[:, outside] == SENTINEL), f"区间外 stats 被改写：{ctx}"
            assert np.all(mR[:, outside] == SENTINEL), f"区间外 month_R 被改写：{ctx}"
            assert np.all(mn[:, outside] == SENTINEL), f"区间外 month_n 被改写：{ctx}"

        total_combos += G * (e_hi - e_lo)
        total_trades += int(ref_stats[:, e_lo:e_hi, 0].sum())
        mode_hits[sc["entry_mode"]] += 1

    print(f"\n[fuzz] 场景数 {N_FUZZ}，(g,e) 组合数 {total_combos}，成交笔数 {total_trades}，"
          f"区间外检查场景 {sentinel_checked}")
    print("[fuzz] 进场方式分布 " + ", ".join(f"{MODE_NAMES[m]}={mode_hits[m]}" for m in ALL_MODES))
    assert total_trades > 0


def test_upper_after_matches_searchsorted():
    """SW._upper_after（线性前进 + 二分）与 searchsorted(side='right') 逐个相同，覆盖短跳、长跳、越界。"""
    import vx.sweep as SW
    rng = np.random.default_rng(3)
    for trial in range(400):
        m = int(rng.integers(1, 300))
        arr = np.sort(rng.choice(np.arange(0, 4 * m), size=m, replace=False)).astype(np.int32)
        k = int(rng.integers(0, m))
        hi = int(rng.integers(k + 1, m + 1))
        x = float(rng.integers(arr[k], arr[k] + 200))           # 满足 arr[k] <= x
        want = k + 1 + int(np.searchsorted(arr[k + 1:hi], x, side="right"))
        got = SW._upper_after(arr, k, hi, x)
        assert got == want, f"trial={trial} k={k} hi={hi} x={x}: got {got} want {want}"
