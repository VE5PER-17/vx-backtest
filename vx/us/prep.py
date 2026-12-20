"""每个币的执行数组：时点股票池、逐月价差、日终 / 禁入时段、陈旧 K 线屏蔽。

全部是「执行层」的掩码：策略的 Intent 不变；这里只决定哪些信号真的能撮合（以及撮合所用的价差与时段）。
- 陈旧 K 线（real=False）：信号不成交、不作为进场根（撮合内核也会跳过它）。
- 股票池：只有当月 rank ≤ N 的币才能在该交易日开仓（只拦截进场，已持仓不受影响）。
- 禁入时段：距离当日收盘不足 no_entry_last_min 分钟的根不进场（以根的开始时刻计）。
- 日终平仓 flat_at_close：当日最后一根真实 K 线收盘平仓（陈旧的尾部分钟不算）。
价差：逐币逐月（spread_monthly）；缺失时按「同月同流动性分档的中位数」回退，并计数。
"""
from __future__ import annotations

import numpy as np

from vx.us.data import _group_starts
from vx.us import config as ucfg

NO_RANK = 10 ** 9


def member_rank(bars, universe: dict):
    """每根 K 线所属交易日的股票池排名（按月）。无记录 → NO_RANK。返回 int64[n]。"""
    sym = bars.sym
    n = bars.n
    out = np.full(n, NO_RANK, dtype=np.int64)
    if sym not in universe or n == 0:
        return out
    months, ranks = universe[sym]
    mo = (bars.td // 100).astype(np.int64)
    idx = np.searchsorted(months, mo, side="left")
    ok = (idx < months.shape[0])
    idxc = np.minimum(idx, max(months.shape[0] - 1, 0))
    ok &= months[idxc] == mo
    out[ok] = ranks[idxc[ok]]
    return out


def tier_of_rank(rank: np.ndarray) -> np.ndarray:
    """流动性分档：0 = 1–100，1 = 101–500，2 = 501–1500，3 = 其他（> 1500 或无排名）。"""
    r = np.asarray(rank, dtype=np.int64)
    t = np.full(r.shape, 3, dtype=np.int8)
    t[(r >= 1) & (r <= 100)] = 0
    t[(r >= 101) & (r <= 500)] = 1
    t[(r >= 501) & (r <= 1500)] = 2
    return t


TIER_LABELS = ("1-100", "101-500", "501-1500", "其他")


class SpreadTable:
    """逐币逐月半价差（bp）。缺失时的回退顺序：同月同分档中位数 → 同月全体中位数。计数并标注。"""

    def __init__(self, spread: dict, universe: dict):
        self.spread = spread
        self.n_exact = 0
        self.n_tier = 0
        self.n_global = 0
        # 同月同分档中位数（用当月的股票池排名确定分档）
        vals: dict = {}
        for s, (months, bp) in spread.items():
            r = _rank_by_month(universe, s, months)
            for m, b, rk in zip(months, bp, r):
                if not np.isfinite(b):
                    continue
                vals.setdefault((int(m), int(tier_of_rank(np.array([rk]))[0])), []).append(float(b))
                vals.setdefault((int(m), -1), []).append(float(b))
        self.tier_med = {k: float(np.median(v)) for k, v in vals.items()}

    def fallback(self, month: int, tier: int) -> float:
        v = self.tier_med.get((month, tier))
        if v is None:
            v = self.tier_med.get((month, -1))
        if v is None:
            raise ValueError(f"价差回退失败：{month} 月没有任何币的价差数据。修复：补齐 spread_monthly。")
        return v

    def per_bar_slip(self, bars, rank: np.ndarray) -> np.ndarray:
        """每根 K 线的吃单每边滑点（比例）= 半价差（bp）/ 1e4。"""
        mo = (bars.td // 100).astype(np.int64)
        out = np.empty(bars.n, dtype=np.float64)
        tier = tier_of_rank(rank)
        ent = self.spread.get(bars.sym)
        for m in np.unique(mo):
            sel = mo == m
            val = None
            if ent is not None:
                months, bp = ent
                j = np.searchsorted(months, m)
                if j < months.shape[0] and months[j] == m and np.isfinite(bp[j]):
                    val = float(bp[j])
                    self.n_exact += int(sel.sum())
            if val is None:
                # 回退：按该月该币的分档（取分档中位数）
                tt = int(tier[sel][0]) if sel.any() else 3
                val = self.fallback(int(m), tt)
                self.n_tier += int(sel.sum())
            out[sel] = val / 1e4
        return out


def _rank_by_month(universe, sym, months):
    if sym not in universe:
        return np.full(len(months), NO_RANK, dtype=np.int64)
    um, ur = universe[sym]
    idx = np.searchsorted(um, months)
    idxc = np.minimum(idx, max(um.shape[0] - 1, 0))
    ok = (idx < um.shape[0]) & (um[idxc] == months)
    out = np.full(len(months), NO_RANK, dtype=np.int64)
    out[ok] = ur[idxc[ok]]
    return out


def execution_arrays(bars, *, flat_at_close: bool, no_entry_last_min, end_flat: bool, slip_frac: np.ndarray,
                     borrow_daily: float, next_open: bool) -> dict:
    """撮合所需的逐根数组（不含信号）。返回 dict：real, sess, rcount, eod, noentry, slip_bar, nextr, lastreal, borrow。"""
    n = bars.n
    real = np.asarray(bars.real, dtype=np.bool_)
    sess = np.asarray(bars.sess, dtype=np.int64)
    rcount = np.cumsum(real).astype(np.int64)
    idx_real = np.flatnonzero(real)
    lastreal = int(idx_real[-1]) if idx_real.size else -1

    eod = np.zeros(n, dtype=np.bool_)
    if flat_at_close and idx_real.size:
        s = sess[idx_real]
        last = np.append(s[1:] != s[:-1], True)
        eod[idx_real[last]] = True

    # 每根所属交易日的收盘时刻（UTC ms）：会话内收盘时刻的最大值
    noentry = np.zeros(n, dtype=np.bool_)
    if n:
        st = _group_starts(sess)
        en = np.append(st[1:], n)
        close_day = np.maximum.reduceat(bars.close_ts, st)
        gid = np.repeat(np.arange(st.shape[0]), en - st)
        close_bar = close_day[gid]
        if no_entry_last_min:
            noentry |= (close_bar - bars.ts) <= int(no_entry_last_min) * 60_000
    noentry |= eod
    if end_flat and lastreal >= 0:
        noentry[lastreal] = True

    # 次开盘成交根 = 信号根之后的第一根真实 K 线（可以是下一交易日的第一根；与内核的挂单生效规则一致）
    nextr = np.full(n, -1, dtype=np.int64)
    if next_open and idx_real.size > 1:
        nextr[idx_real[:-1]] = idx_real[1:]

    return {"real": real, "sess": sess, "rcount": rcount, "eod": eod, "noentry": noentry,
            "slip_bar": np.ascontiguousarray(slip_frac, dtype=np.float64), "nextr": nextr,
            "lastreal": lastreal, "borrow": float(borrow_daily)}


def mask_signals(sig: np.ndarray, real: np.ndarray, member: np.ndarray, noentry: np.ndarray,
                 ph_start_idx: int) -> np.ndarray:
    """执行层屏蔽：陈旧 K 线、非股票池、禁入时段、阶段起点之前的信号一律置 0。返回新数组（int8）。"""
    s = np.asarray(sig, dtype=np.int8).copy()
    bad = (~real) | (~member) | noentry
    if ph_start_idx > 0:
        bad[:ph_start_idx] = True
    s[bad] = 0
    return s
