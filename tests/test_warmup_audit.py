"""预热审计测试（起点平移法）。只使用 dev 段数据与内存中的合成数据，不写任何文件。"""
import numpy as np
import pytest

from vx.checks import audit_warmup
from vx.ctx import Ctx
from vx.data import Bars, load_bars
from vx.intent import Intent, Params

START_MS = 1577836800000        # 2020-01-01 00:00 UTC


def make_bars(seed: int, n: int) -> Bars:
    """合成随机游走：零漂移，偶尔跳空，1H，起点对齐到 UTC 日线。"""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 0.01, n)
    gap = np.where(rng.random(n) < 0.01, rng.normal(0.0, 0.03, n), 0.0)
    lc = np.log(100.0) + np.cumsum(gap + r)
    lc_prev = np.concatenate(([np.log(100.0)], lc[:-1]))
    o = np.exp(lc_prev + gap)
    c = np.exp(lc)
    hi = np.maximum(o, c) * np.exp(np.abs(rng.normal(0.0, 0.003, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0.0, 0.003, n)))
    ts = START_MS + np.arange(n, dtype=np.int64) * 3_600_000
    vol = rng.uniform(1.0, 10.0, n)
    return Bars("SYN", "1H", ts, o, hi, lo, c, vol, phase="dev", visible_end_ms=None, qc={})


def naive_long_ema(ctx, p):
    """自己用 numpy 写的长记忆 EMA（alpha = 2/(2000+1)，从第 0 根的价格起算），没有调用 ctx.need。"""
    c = ctx.c
    a = 2.0 / (2000 + 1)
    e = np.empty_like(c)
    e[0] = c[0]
    for i in range(1, c.shape[0]):
        e[i] = e[i - 1] + a * (c[i] - e[i - 1])
    return Intent(long=c > e, stop_dist=np.abs(c - e) + c * 0.001)


def ctx_long_ema(ctx, p):
    """同样的长记忆 EMA，但用 ctx.ema，让 ctx 自动登记预热。"""
    c = ctx.c
    e = ctx.ema("c", 2000)
    return Intent(long=c > e, stop_dist=np.abs(c - e) + c * 0.001)


def honest_htf(ctx, p):
    """用了高周期（ctx.htf('4H')）的诚实策略：Donchian 突破 + 4H EMA 方向过滤 + ATR 止损。"""
    c = ctx.c
    hi = ctx.prev_max("h", 20)
    lo = ctx.prev_min("l", 20)
    e4 = ctx.htf("4H").ema(20, "c")
    valid = ~np.isnan(e4)
    up = c > e4
    return Intent(long=(c > hi) & up & valid, short=(c < lo) & ~up & valid, stop_dist=ctx.atr(14))


def _declared_warm(strategy, bars) -> int:
    ctx = Ctx(bars)
    strategy(ctx, Params())
    return ctx.warm


def test_naive_long_memory_ema_fails_with_thousands_of_bars_needed():
    bars = make_bars(0, 20000)
    assert Ctx(bars).warm == 0
    res = audit_warmup(naive_long_ema, bars, Params(), 0)
    assert res["status"] == "fail", res["detail"]
    assert res["warm_declared"] == 0
    assert res["warm_needed"] is not None
    assert 1000 <= res["warm_needed"] <= 15000, res["warm_needed"]   # 千级
    assert "预热不足" in res["hint"]
    assert f"ctx.need({res['warm_needed']}" in res["hint"]
    assert res["sig_mismatch"] > 0


def test_ctx_ema_declares_warm_and_passes():
    bars = make_bars(0, 60000)
    warm = _declared_warm(ctx_long_ema, bars)
    assert warm >= 5 * 2000                      # ctx.ema 登记 5n，2000 -> 10000 根
    res = audit_warmup(ctx_long_ema, bars, Params(), warm)
    assert res["status"] == "pass", res["detail"]
    assert res["warm_declared"] == warm
    assert res["sig_mismatch_frac"] <= 1e-3
    assert res["rel_err_q99"] <= 1e-3


def test_short_data_is_skipped():
    bars = make_bars(0, 600)
    res = audit_warmup(honest_htf, bars, Params(), 0)
    assert res["status"] == "skipped"
    assert "太短" in res["detail"]
    assert res["warm_needed"] is None


def test_honest_htf_strategy_passes_on_synthetic():
    bars = make_bars(1, 20000)
    warm = _declared_warm(honest_htf, bars)
    assert warm >= (5 * 20 + 1) * 4              # 4H 的 EMA(20) 登记在 1H 的 bar 数上
    res = audit_warmup(honest_htf, bars, Params(), warm)
    assert res["status"] == "pass", res["detail"]


def test_honest_htf_strategy_passes_on_real_eth():
    bars = load_bars("ETH", "1H", "dev")
    warm = _declared_warm(honest_htf, bars)
    res = audit_warmup(honest_htf, bars, Params(), warm)
    assert res["status"] == "pass", res["detail"]
    assert res["shift"] == min(max(warm, 200), bars.n // 5)
