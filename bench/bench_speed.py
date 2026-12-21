"""速度基准：同一份数据、同一组信号，跑 1,000 个回测（10 组信号参数 × 100 组止损 / 止盈），
比较 vx 的网格扫描、vectorbt 的 from_signals，以及按同一份撮合语义写的纯 Python 参考实现。

任务（三个引擎相同）：
- 数据：合成 1 小时 K 线，5 年（43,800 根），单个品种。
- 信号：Donchian 突破，回看 10, 20, …, 100 根（10 组）；收盘突破前 N 根最高价做多、跌破最低价做空。
- 出场：止损 = 价格的 0.5%–5%（10 档），止盈 = 止损的 1–5.5 倍（10 档）；下一根开盘进场。
- 成本：手续费 0.06%/边，滑点 0.02%/边。
- 输出：每个配置的成交笔数和平均每笔收益（只算汇总，不导出逐笔）。

计时只算引擎本身（信号已经算好、传入），每个引擎先预热一次（numba 编译），再取 5 次的中位数。
纯 Python 参考实现太慢，只跑 20 个配置，再按比例换算到 1,000 个（结果里标注「换算」）。

两边撮合语义不完全相同（vx 在开盘成交的那根就检查止损 / 止盈，vectorbt 从下一根开始；见 docs/XCHECK.md），
所以成交笔数会有少量差别，脚本会打印出来供核对。

vx 的网格扫描会复用相同（信号根、方向、出场配置）的交易结果。Donchian 各回看期共享大量信号根，
复用得多；--signals random 换成 10 组互不相关的随机信号（每组信号数与 Donchian 相同），作为不利于 vx 的对照。

运行：pip install -e ".[xcheck]"，然后 python bench/bench_speed.py [--signals donchian|random] [--threads 8] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from vx import sweep  # noqa: E402
from vx._layout import (C_BE_OFF, C_NCFG, C_SL_MULT, C_TIME_MINR, C_TP_R, E_NEXT_OPEN, LVL_OFF, S_N, S_NSTAT,  # noqa: E402
                        S_SUM_RET_BP, TP_R)

N_BARS = 5 * 8760
LOOKBACKS = list(range(10, 101, 10))
SL_PCT = np.round(np.linspace(0.005, 0.05, 10), 6)
TP_R_GRID = np.round(np.linspace(1.0, 5.5, 10), 6)
FEE, SLIP = 0.0006, 0.0002
BASE_FRAC = 0.01                       # vx：止损距离 = 1% × 收盘价 × sl_mult


def make_bars(n=N_BARS, seed=7):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, n)))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    ts = np.arange(n, dtype=np.int64) * 3_600_000
    return ts, o, h, lo, c


def donchian_signals(h, lo, c):
    """sig[g, t] ∈ {-1, 0, 1}；前 N 根（不含当根）的最高 / 最低价。"""
    from numpy.lib.stride_tricks import sliding_window_view as sw
    n = c.shape[0]
    out = np.zeros((len(LOOKBACKS), n), np.int8)
    for g, k in enumerate(LOOKBACKS):
        hi = np.full(n, np.nan)
        lw = np.full(n, np.nan)
        hi[k:] = sw(h, k).max(axis=1)[:-1]
        lw[k:] = sw(lo, k).min(axis=1)[:-1]
        out[g] = np.where(c > hi, 1, np.where(c < lw, -1, 0))
    out[:, -2:] = 0
    return out


def random_signals(like, seed=11):
    """与 like 每组信号数相同、位置和方向独立随机的 10 组信号（组间几乎不共享信号根，记忆化帮不上忙）。"""
    rng = np.random.default_rng(seed)
    G, n = like.shape
    out = np.zeros_like(like)
    for g in range(G):
        k = int((like[g] != 0).sum())
        idx = rng.choice(np.arange(200, n - 2), size=k, replace=False)
        out[g, idx] = rng.choice(np.array([1, -1], np.int8), size=k)
    return out


def exit_grid():
    sl_mult = SL_PCT / BASE_FRAC
    cfgs = np.full((len(SL_PCT) * len(TP_R_GRID), C_NCFG), np.nan)
    cfgs[:, C_TIME_MINR] = np.inf
    cfgs[:, C_SL_MULT] = np.repeat(sl_mult, len(TP_R_GRID))
    cfgs[:, C_TP_R] = np.tile(TP_R_GRID, len(SL_PCT))
    cfgs[:, C_BE_OFF] = 0.0                                   # 与 Exits.cfgs 相同
    return cfgs


# ---------------------------------------------------------------- vx
def vx_args(ts, o, h, lo, c, sig2d):
    n = c.shape[0]
    cand_ptr, cand_idx = sweep.build_candidates(sig2d)
    sl = BASE_FRAC * c
    z1, b1 = np.zeros(1), np.zeros(1, np.bool_)
    return (ts, o, h, lo, c, sig2d, cand_ptr, cand_idx, z1, sl, z1, z1, b1, b1, np.zeros(n),
            np.zeros(n, np.int32), E_NEXT_OPEN, 1, False, TP_R, False, FEE, FEE, SLIP, 0.0, 0, True, False)


def run_vx(args, cfgs, threads):
    G, E = args[5].shape[0], cfgs.shape[0]
    st, mR, mN = np.zeros((G, E, S_NSTAT)), np.zeros((G, E, 1)), np.zeros((G, E, 1))
    lvl = (np.zeros(1), np.zeros(1), np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.bool_), LVL_OFF)
    if threads <= 1:
        sweep.sweep_block_lvl(*args, cfgs, *lvl, 0, E, st, mR, mN)
    else:
        chunk = max(1, E // (4 * threads))
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda lo_: sweep.sweep_block_lvl(*args, cfgs, *lvl, lo_, min(lo_ + chunk, E), st, mR, mN),
                        range(0, E, chunk)))
    n = st[:, :, S_N].reshape(-1)
    return n, st[:, :, S_SUM_RET_BP].reshape(-1) / np.maximum(n, 1) / 1e4


# ---------------------------------------------------------------- vectorbt
def run_vbt(o, h, lo, c, sig2d, stats=True):
    import vectorbt as vbt
    G, E = sig2d.shape[0], len(SL_PCT) * len(TP_R_GRID)
    le = np.repeat((sig2d > 0).T, E, axis=1)           # 列顺序：信号 g 外层、出场 e 内层（与 vx 相同）
    se = np.repeat((sig2d < 0).T, E, axis=1)
    sl = np.tile(np.repeat(SL_PCT, len(TP_R_GRID)), G)
    tp = sl * np.tile(np.tile(TP_R_GRID, len(SL_PCT)), G)
    # 信号在收盘出现、下一根开盘成交：把信号后移一根，用开盘价成交
    le = np.vstack([np.zeros((1, le.shape[1]), bool), le[:-1]])
    se = np.vstack([np.zeros((1, se.shape[1]), bool), se[:-1]])
    pf = vbt.Portfolio.from_signals(
        close=c[:, None], open=o[:, None], high=h[:, None], low=lo[:, None], entries=le, short_entries=se,
        price=o[:, None], size=1.0, size_type="amount",
        fees=FEE, slippage=SLIP, sl_stop=sl[None, :], tp_stop=tp[None, :], init_cash=1e12, stop_entry_price="fillprice",
        stop_exit_price="stopmarket", upon_opposite_entry="ignore", accumulate=False, freq="1h")
    if not stats:
        return pf
    tr = pf.trades
    return tr.count().to_numpy(), tr.returns.mean().to_numpy()


# ---------------------------------------------------------------- 纯 Python 参考实现
def run_py(ts, o, h, lo, c, sig2d, cfgs, n_cfg):
    from pyref import run_one_py
    n = c.shape[0]
    sl = BASE_FRAC * c
    nan = np.full(n, np.nan)
    zb = np.zeros(n, bool)
    for k in range(n_cfg):
        g, e = divmod(k, cfgs.shape[0])
        run_one_py(ts, o, h, lo, c, sig2d[g], nan, sl, nan, nan, zb, zb, np.zeros(n), E_NEXT_OPEN, 1, False, TP_R,
                   False, FEE, FEE, SLIP, 0.0, 0, True, False, cfgs[e])


def _cpu():
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def timed(fn, reps):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--py-configs", type=int, default=20)
    ap.add_argument("--json", default=None)
    ap.add_argument("--signals", choices=["donchian", "random"], default="donchian",
                    help="donchian：10 组回看期（组间大量共享信号根）；random：10 组独立随机信号（几乎不共享）")
    a = ap.parse_args()

    ts, o, h, lo, c = make_bars()
    sig2d = donchian_signals(h, lo, c)
    if a.signals == "random":
        sig2d = random_signals(sig2d)
    cfgs = exit_grid()
    n_bt = sig2d.shape[0] * cfgs.shape[0]
    args = vx_args(ts, o, h, lo, c, sig2d)

    t0 = time.perf_counter()
    run_vx(args, cfgs, 1)
    vx_first = time.perf_counter() - t0
    res = {"signals": a.signals, "n_backtests": n_bt, "n_bars": int(c.shape[0]), "threads": a.threads,
           "cpu": _cpu(), "python": platform.python_version(), "numba": __import__("numba").__version__}
    res["vx_1thread_s"] = timed(lambda: run_vx(args, cfgs, 1), a.reps)
    res["vx_threads_s"] = timed(lambda: run_vx(args, cfgs, a.threads), a.reps)
    res["vx_first_call_s"] = vx_first
    n_vx, r_vx = run_vx(args, cfgs, 1)

    try:
        import vectorbt
        t0 = time.perf_counter()
        run_vbt(o, h, lo, c, sig2d)
        res["vbt_first_call_s"] = time.perf_counter() - t0
        res["vbt_s"] = timed(lambda: run_vbt(o, h, lo, c, sig2d), a.reps)
        res["vbt_sim_only_s"] = timed(lambda: run_vbt(o, h, lo, c, sig2d, stats=False), a.reps)
        res["vbt_version"] = vectorbt.__version__
        n_vb, r_vb = run_vbt(o, h, lo, c, sig2d)
        rel = np.abs(n_vx - n_vb) / np.maximum(n_vb, 1)
        res["trade_count_diff_median_pct"] = float(np.median(rel) * 100)
        res["trade_count_diff_max_pct"] = float(rel.max() * 100)
        res["mean_ret_absdiff_bp_median"] = float(np.median(np.abs(r_vx - r_vb)) * 1e4)
        res["trades_total_vx"], res["trades_total_vbt"] = int(n_vx.sum()), int(n_vb.sum())
    except ImportError:
        res["vbt_s"] = None

    k = a.py_configs
    t_py = timed(lambda: run_py(ts, o, h, lo, c, sig2d, cfgs, k), 1)
    res["py_s_extrapolated"] = t_py / k * n_bt
    res["py_configs_timed"] = k

    if res.get("vbt_s"):
        res["speedup_vs_vbt_1thread"] = res["vbt_s"] / res["vx_1thread_s"]
        res["speedup_vs_vbt_threads"] = res["vbt_s"] / res["vx_threads_s"]
        res["speedup_vs_vbt_sim_only_1thread"] = res["vbt_sim_only_s"] / res["vx_1thread_s"]
    res["speedup_vs_py_1thread"] = res["py_s_extrapolated"] / res["vx_1thread_s"]
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
