"""策略上下文测试：缓存、只读、预热记账、HTF 与旧引擎逐位对照、HTF 对齐不偷看。只使用 dev 段数据。"""
import sys

import numpy as np
import pytest

from vx import config as cfg
from vx import ind
from vx.ctx import Ctx
from vx.data import Bars, load_bars

CUT = 1719792000000


@pytest.fixture(scope="module")
def eth1h():
    return load_bars("ETH", "1H", "dev")


def test_cache_returns_same_object_and_readonly(eth1h):
    ctx = Ctx(eth1h)
    a = ctx.ema("c", 20)
    assert a is ctx.ema("c", 20)
    assert not a.flags.writeable
    assert ctx.atr(14) is ctx.atr(14)
    assert ctx.rsi(14, src="c") is ctx.rsi(14)
    p1 = ctx.pivot_high(3, 2)
    assert p1 is ctx.pivot_high(3, 2)
    assert not p1[0].flags.writeable


def test_src_names_and_arrays(eth1h):
    ctx = Ctx(eth1h)
    hl2 = (np.asarray(eth1h.h) + np.asarray(eth1h.l)) / 2
    assert np.array_equal(ctx.ema("hl2", 10), ind.ema(hl2, 10), equal_nan=True)
    arr = np.asarray(eth1h.c) * 2
    assert ctx.ema(arr, 10) is ctx.ema(arr, 10)
    with pytest.raises(ValueError):
        ctx.ema("xyz", 10)
    with pytest.raises(ValueError):
        ctx.ema(arr[:-1], 10)


def test_warm_accounting(eth1h):
    ctx = Ctx(eth1h)
    assert ctx.warm == 0
    ctx.ema("c", 20)            # 5n = 100
    assert ctx.warm == 100
    ctx.atr(14)                 # 10n = 140
    assert ctx.warm == 140
    ctx.rolling_max("h", 20)    # n = 20
    ctx.prev_min("l", 30)       # n+1 = 31
    ctx.pivot_low(3, 5)         # 9
    ctx.shift(ctx.c, 5)         # 5
    ctx.need(500, "手工声明：研究假设")
    assert ctx.warm == 500
    reasons = ctx.warm_reasons
    assert reasons[0] == (500, "手工声明：研究假设")
    assert [r[0] for r in reasons] == sorted([r[0] for r in reasons], reverse=True)
    assert (140, "atr(14)") in reasons


def test_shift_rejects_negative(eth1h):
    ctx = Ctx(eth1h)
    with pytest.raises(ValueError):
        ctx.shift(ctx.c, -1)


def test_htf_must_be_larger(eth1h):
    ctx = Ctx(eth1h)
    with pytest.raises(ValueError):
        ctx.htf("1H")
    with pytest.raises(ValueError):
        ctx.htf("30m")


def test_htf_is_cached_per_tf(eth1h):
    ctx = Ctx(eth1h)
    assert ctx.htf("4H") is ctx.htf("4h")


def test_htf_resample_close_matches_exchange_close_on_dev(eth1h):
    """ETH 的 4H 收盘（重采样）与交易所 4H 收盘一致（相对误差 <1e-6 的比例）。"""
    ctx = Ctx(eth1h)
    r = ctx.htf("4H").c
    e = ctx.htf("4H", source="exchange").c
    ok = np.isnan(r) == np.isnan(e)
    both = ~np.isnan(r) & ~np.isnan(e)
    assert ok.all()
    rel = np.abs(r[both] - e[both]) / np.abs(e[both])
    assert float(np.mean(rel > 1e-6)) < 0.01


def test_htf_alignment_does_not_peek(eth1h):
    """用截断后的数据新建 Ctx：高周期对齐后的前 cut 根与完整数据完全一致。"""
    full = Ctx(eth1h)
    full_c = full.htf("4H").c
    full_ema = full.htf("4H").ema(50)
    full_ind = full.htf("4H").index
    for cut in (4000, 12345, 30001):
        cut_ts = int(eth1h.ts[cut])
        part_bars = eth1h.window(None, cut_ts)            # 前 cut 根
        assert part_bars.n == cut
        part = Ctx(part_bars)
        assert np.array_equal(part.htf("4H").c, full_c[:cut], equal_nan=True), f"cut={cut} 偷看了未来 4H 收盘"
        assert np.array_equal(part.htf("4H").ema(50), full_ema[:cut], equal_nan=True), f"cut={cut} EMA 偷看"
        assert np.array_equal(part.htf("4H").index, full_ind[:cut])


def test_htf_align_bool_and_length_check(eth1h):
    ctx = Ctx(eth1h)
    h = ctx.htf("4H")
    flags = np.zeros(h.raw.n, dtype=bool)
    flags[0] = True
    out = h.align(flags)
    assert out.dtype == bool and out.shape[0] == ctx.n
    assert not out[: int(np.flatnonzero(h.index >= 0)[0])].any()
    with pytest.raises(ValueError):
        h.align(np.zeros(3))


def test_htf_exchange_only_closed_bars(eth1h):
    ctx = Ctx(eth1h)
    raw = ctx.htf("4H", source="exchange").raw
    last_close = int(eth1h.ts[-1]) + eth1h.tf_ms
    assert int((raw.ts + raw.tf_ms).max()) <= last_close


def test_htf_indicators_on_higher_tf_then_aligned(eth1h):
    ctx = Ctx(eth1h)
    h = ctx.htf("4H")
    raw = h.raw
    rsi_raw = ind.rsi(np.asarray(raw.c), 14)
    assert np.array_equal(h.rsi(14), h.align(rsi_raw), equal_nan=True)
    atr_raw = ind.atr(np.asarray(raw.h), np.asarray(raw.l), np.asarray(raw.c), 14)
    assert np.array_equal(h.atr(14), h.align(atr_raw), equal_nan=True)
    pm = ind.prev_max(np.asarray(raw.h), 10)
    assert np.array_equal(h.prev_max(10), h.align(pm), equal_nan=True)


def test_htf_warm_registration(eth1h):
    ctx = Ctx(eth1h)
    ctx.htf("4H").ema(200)
    assert ctx.warm == (5 * 200 + 1) * 4
    assert any("htf 4H" in why for _, why in ctx.warm_reasons)


def test_ctx_requires_bars():
    with pytest.raises(TypeError):
        Ctx(np.arange(10))


def test_small_synthetic_bars_resample_in_ctx():
    base = 1_672_531_200_000
    H = 3_600_000
    n = 16
    ts = base + np.arange(n) * H
    p = 100 + np.arange(n, dtype=float)
    b = Bars("TST", "1H", ts, p, p + 1, p - 1, p + 0.5, np.ones(n), phase="dev", visible_end_ms=None, qc={})
    ctx = Ctx(b)
    c4 = ctx.htf("4H").raw.c
    assert c4.shape[0] == 4
    assert np.allclose(c4, p[3::4] + 0.5)
