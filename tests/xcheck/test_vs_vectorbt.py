"""与 vectorbt 的逐笔对账（第三方独立实现）。需要 vectorbt；没装则整个文件跳过。

对齐的子集：下一根开盘进场（next_open）、按成交价百分比的止损 / 止盈、手续费、滑点、跳空；无资金费、无分批、
无移动止损。做法：用 vx 内核真实开出的进场根作为 vectorbt 的进场信号，比较每笔的出场根、出场价、扣费后收益。
两边进场拦截规则的差异（平仓那根能否再进场等）不在这里比较，见 docs/XCHECK.md。

已知且有意的差异（docs/XCHECK.md）：开盘进场后，vx 在成交那根就检查止损 / 止盈（SEMANTICS §4.C），
vectorbt 从下一根才开始检查。所以 vx 在成交当根就出场的那些笔，两边出场不同；vectorbt 还持仓期间，
vx 的下一次进场在 vectorbt 里会被忽略。测试要求：除了这两类，其余每一笔的出场根、出场价、扣费后收益完全相同。
"""
import numpy as np
import pytest

vbt = pytest.importorskip("vectorbt")

from vx import kernel                                              # noqa: E402
from vx._layout import (T_ENTRY_BAR, T_ENTRY_FILL, T_EXIT_BAR, T_EXIT_FILL, T_REASON, T_RET_BP, T_SIDE,  # noqa: E402
                        R_END)


def _bars(n, seed, gap_prob=0.0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[100.0, c[:-1]]
    gap = rng.random(n) < gap_prob
    o = np.where(gap, o * np.exp(rng.normal(0, 0.03, n)), o)
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.006, n)))
    ts = np.arange(n, dtype=np.int64) * 3_600_000
    return ts, o, h, lo, c


def _run_pair(seed, *, sl_frac, tp_mult, fee, slip, gap_prob, short_share):
    n = 4000
    ts, o, h, lo, c = _bars(n, seed, gap_prob)
    rng = np.random.default_rng(seed + 1)
    sig = np.zeros(n, np.int8)
    on = rng.random(n) < 0.03
    sig[on] = np.where(rng.random(on.sum()) < short_share, -1, 1)
    sig[-2:] = 0
    # 止损距离 = sl_frac × 成交价（成交价 = 下一根开盘 × (1 ± 滑点)），这样两边的百分比止损完全一致
    o_next = np.r_[o[1:], np.nan]
    fill = o_next * (1 + sig * slip)
    sl = np.where(sig != 0, sl_frac * fill, np.nan)
    tr, _ = kernel.simulate(ts, o, h, lo, c, sig, sl=sl, cfg=dict(sl_mult=1.0, tp_R=tp_mult), entry_mode="next_open",
                            tp_mode="R", fee_taker=fee, fee_maker=fee, slip=slip, end_flat=False)
    tr = tr[tr[:, T_REASON] != R_END]
    e = tr[:, T_ENTRY_BAR].astype(int)
    le = np.zeros(n, bool)
    se = np.zeros(n, bool)
    le[e[tr[:, T_SIDE] > 0]] = True
    se[e[tr[:, T_SIDE] < 0]] = True
    pf = vbt.Portfolio.from_signals(
        close=c, open=o, high=h, low=lo, entries=le, short_entries=se, price=o, size=1.0, size_type="amount",
        fees=fee, slippage=slip, sl_stop=sl_frac, tp_stop=sl_frac * tp_mult, init_cash=1e12,
        stop_entry_price="fillprice", stop_exit_price="stopmarket", upon_opposite_entry="ignore", accumulate=False, freq="1h")
    rec = pf.trades.records_readable
    rec = rec[rec["Status"] == "Closed"].reset_index(drop=True)
    return tr, rec


@pytest.mark.parametrize("seed,gap,short", [(1, 0.0, 0.0), (2, 0.0, 0.5), (3, 0.05, 0.5), (4, 0.2, 0.3)])
@pytest.mark.parametrize("fee,slip", [(0.0, 0.0), (0.0006, 0.0002)])
def test_exits_and_returns_match_vectorbt(seed, gap, short, fee, slip):
    tr, rec = _run_pair(seed, sl_frac=0.02, tp_mult=2.0, fee=fee, slip=slip, gap_prob=gap, short_share=short)
    v_entry = np.asarray(rec["Entry Timestamp"], dtype=int)
    v_exit = np.asarray(rec["Exit Timestamp"], dtype=int)
    row = {e: k for k, e in enumerate(v_entry)}
    e = tr[:, T_ENTRY_BAR].astype(int)
    x = tr[:, T_EXIT_BAR].astype(int)
    same_bar = x == e                                  # vx 在成交当根就出场（vectorbt 不查这一根）
    matched = []
    held_until = -1                                    # vectorbt 因上一笔差异仍持仓到哪一根
    for i in range(len(tr)):
        if e[i] not in row:
            assert e[i] <= held_until, f"第 {i} 笔（进场根 {e[i]}）在 vectorbt 里缺失，且不是因为上一笔仍持仓"
            continue
        k = row[e[i]]
        if same_bar[i]:
            held_until = max(held_until, v_exit[k])
            continue
        matched.append((i, k))
    assert len(matched) >= 0.8 * len(tr), (len(matched), len(tr))
    i_idx = np.array([i for i, _ in matched])
    k_idx = np.array([k for _, k in matched])
    assert np.array_equal(v_exit[k_idx], x[i_idx]), "出场根不同"
    np.testing.assert_allclose(rec["Avg Entry Price"].to_numpy()[k_idx], tr[i_idx, T_ENTRY_FILL], rtol=1e-10)
    np.testing.assert_allclose(rec["Avg Exit Price"].to_numpy()[k_idx], tr[i_idx, T_EXIT_FILL], rtol=1e-10)
    np.testing.assert_allclose(rec["Return"].to_numpy()[k_idx], tr[i_idx, T_RET_BP] / 1e4, rtol=1e-8, atol=1e-12)
