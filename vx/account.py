"""账户层（事后计算，不改撮合内核）：MAE / MFE、最大安全杠杆、多币共享资金的组合模拟。

输入都是内核产出的逐笔成交矩阵（列见 _layout.TRADE_COLS）和对应的 K 线。

MAE / MFE 的口径（SEMANTICS 之外的事后量，偏保守）：
- 价格范围：收盘进场（close）从成交后一根开始；其他进场（next_open / limit / stop）含成交那根；到平仓那根为止。
- 用整根 K 线的高低点。盘中平仓（止损 / 止盈）那根的高低点可能有一部分发生在平仓之后，所以 MAE 可能偏大（偏保守），
  MFE 也可能偏大。收盘类平仓（时间止损、信号平仓、段末）那根是完整持有的，没有这个问题。
- 单位：每 1 个币的价格距离（>= 0）。除以 entry_fill 得比例，除以 dist 得 R。
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from vx._layout import T_DIST, T_ENTRY_BAR, T_ENTRY_FILL, T_EXIT_BAR, T_R, T_SIDE

DEFAULT_MMR = 0.005          # 维持保证金率（逐仓）；交易所不同，按需传入


def excursions(trades, H, L, entry: str = "close") -> tuple[np.ndarray, np.ndarray]:
    """每笔的 (MAE, MFE)，价格单位，>= 0。entry 为该研究的进场方式（close / next_open / limit / stop）。"""
    tr = np.asarray(trades, dtype=float)
    n = tr.shape[0]
    mae = np.zeros(n)
    mfe = np.zeros(n)
    if n == 0:
        return mae, mfe
    H = np.asarray(H, dtype=float)
    L = np.asarray(L, dtype=float)
    off = 1 if entry == "close" else 0
    for i in range(n):
        a = int(tr[i, T_ENTRY_BAR]) + off
        b = int(tr[i, T_EXIT_BAR])
        if a > b:
            continue
        hi = float(H[a:b + 1].max())
        lo = float(L[a:b + 1].min())
        px = tr[i, T_ENTRY_FILL]
        if tr[i, T_SIDE] > 0:
            mae[i], mfe[i] = max(0.0, px - lo), max(0.0, hi - px)
        else:
            mae[i], mfe[i] = max(0.0, hi - px), max(0.0, px - lo)
    return mae, mfe


def max_safe_leverage(trades, mae, mmr: float = DEFAULT_MMR) -> float:
    """逐仓强平的边界杠杆 = 1 / (最大 MAE 比例 + 维持保证金率)：实际杠杆必须严格低于它（等于时最差那笔恰好触及强平，
    simulate_portfolio 按 >= 判为强平）。没有成交 → NaN。"""
    tr = np.asarray(trades, dtype=float)
    if tr.shape[0] == 0:
        return float("nan")
    worst = float((np.asarray(mae) / tr[:, T_ENTRY_FILL]).max())
    return 1.0 / (worst + mmr)


def simulate_portfolio(legs, *, init: float = 100.0, risk: float = 0.01, max_pos: int | None = None,
                       leverage: float | None = None, mmr: float = DEFAULT_MMR) -> dict:
    """多币共享一个账户的事后模拟（按已实现盈亏记权益）。

    legs：[{"sym", "trades", "entry_ms"[n], "exit_ms"[n], "mae"[n]}]，entry_ms / exit_ms 为每笔的进出场时刻。
    规则：
    - 每笔风险金额 = 当前权益 × risk；名义 = 风险金额 / (dist / entry_fill)；盈亏 = R × 风险金额（R 已含全部成本）。
    - 同时持仓数达到 max_pos → 跳过这笔；总名义超过 leverage × 权益 → 跳过这笔（都计数）。
    - 给了 leverage 时按逐仓检查强平：保证金 = 名义 / leverage；MAE 比例 >= 1/leverage − mmr → 视为强平，亏掉保证金。
    - 同一时刻：先平掉所有出场时刻 <= 该时刻的仓位，再按（进场时刻、币序）开新仓。
    返回 dict(final, ret, mdd, n_taken, n_skip_maxpos, n_skip_lev, n_liq, curve_ms, curve_eq, per_symbol)。
    """
    if risk <= 0 or init <= 0:
        raise ValueError("risk 与 init 必须为正数。")
    if leverage is not None and leverage <= 0:
        raise ValueError("leverage 必须为正数。")
    events = []
    for k, leg in enumerate(legs):
        tr = np.asarray(leg["trades"], dtype=float)
        for i in range(tr.shape[0]):
            events.append((int(leg["entry_ms"][i]), k, i))
    events.sort()
    eq = float(init)
    open_heap: list = []          # (exit_ms, seq, pnl, notional, sym_k)
    open_notional = 0.0
    curve_ms, curve_eq = [], []
    peak, mdd = eq, 0.0
    cnt = {"n_taken": 0, "n_skip_maxpos": 0, "n_skip_lev": 0, "n_liq": 0}
    per = {leg["sym"]: {"n": 0, "pnl": 0.0, "n_liq": 0} for leg in legs}
    seq = 0

    def close_until(t):
        nonlocal eq, open_notional, peak, mdd
        while open_heap and open_heap[0][0] <= t:
            x_ms, _, pnl, notional, k = heapq.heappop(open_heap)
            eq += pnl
            open_notional -= notional
            per[legs[k]["sym"]]["pnl"] += pnl
            curve_ms.append(x_ms)
            curve_eq.append(eq)
            peak = max(peak, eq)
            if peak > 0:
                mdd = max(mdd, 1.0 - eq / peak)

    for t, k, i in events:
        close_until(t)
        if eq <= 0:
            break
        leg = legs[k]
        tr = leg["trades"]
        if max_pos is not None and len(open_heap) >= max_pos:
            cnt["n_skip_maxpos"] += 1
            continue
        r_amt = eq * risk
        notional = r_amt / (tr[i, T_DIST] / tr[i, T_ENTRY_FILL])
        if leverage is not None and open_notional + notional > leverage * eq:
            cnt["n_skip_lev"] += 1
            continue
        pnl = float(tr[i, T_R]) * r_amt
        if leverage is not None:
            margin = notional / leverage
            if float(leg["mae"][i]) / tr[i, T_ENTRY_FILL] >= 1.0 / leverage - mmr:
                pnl = -margin
                cnt["n_liq"] += 1
                per[leg["sym"]]["n_liq"] += 1
        cnt["n_taken"] += 1
        per[leg["sym"]]["n"] += 1
        open_notional += notional
        heapq.heappush(open_heap, (int(leg["exit_ms"][i]), seq, pnl, notional, k))
        seq += 1
    close_until(math.inf)
    return {"init": float(init), "final": eq, "ret": eq / init - 1.0, "mdd": mdd, **cnt,
            "risk": risk, "max_pos": max_pos, "leverage": leverage, "mmr": mmr,
            "curve_ms": curve_ms, "curve_eq": curve_eq, "per_symbol": per}


def trade_times(trades, ts, tf_ms: int, entry: str = "close") -> tuple[np.ndarray, np.ndarray]:
    """每笔的 (进场时刻, 出场时刻)，毫秒 UTC。收盘进场 = 成交根收盘；其他进场 = 成交根开盘（保守取最早）；
    出场 = 平仓根收盘（资金占用到这一根结束）。"""
    tr = np.asarray(trades, dtype=float)
    ts = np.asarray(ts, dtype=np.int64)
    if tr.shape[0] == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    e = ts[tr[:, T_ENTRY_BAR].astype(np.int64)] + (tf_ms if entry == "close" else 0)
    x = ts[tr[:, T_EXIT_BAR].astype(np.int64)] + tf_ms
    return e, x
