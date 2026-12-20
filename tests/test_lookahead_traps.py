"""前视审计的陷阱测试：故意偷看未来的策略必须被抓出来；诚实策略不许误报。

数据：合成随机游走（零漂移、带跳空，1H，起点对齐到 UTC 日线）与真实 ETH 1H（只用 dev 段）。
只读 dev 段；合成数据完全在内存里生成，不写任何文件。
"""
import time

import numpy as np
import pytest

from vx import _layout as L
from vx import ind, kernel
from vx.checks import CutRunError, LookaheadError, audit_lookahead
from vx.ctx import Ctx
from vx.data import Bars, load_bars
from vx.intent import Intent, Params, normalize

START_MS = 1577836800000        # 2020-01-01 00:00 UTC（UTC 日线整点）
N_SYN = 20000


def make_bars(seed: int, n: int = N_SYN) -> Bars:
    """合成随机游走：零漂移，偶尔有跳空（开盘价与上一根收盘价不同）。"""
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


@pytest.fixture(scope="module")
def eth():
    return load_bars("ETH", "1H", "dev")


@pytest.fixture(scope="module")
def syn():
    return make_bars(0)


# ---------------------------------------------------------------- 诚实的基础策略
def donchian_long(ctx, p):
    """Donchian 突破做多（只用上一根为止的 20 根区间），ATR 止损距离。"""
    c = ctx.c
    return Intent(long=c > ctx.prev_max("h", 20), stop_dist=ctx.atr(14))


# ---------------------------------------------------------------- 陷阱（每个都偷看了未来）
def trap_next_close(ctx, p):
    """陷阱 1：用下一根收盘价决定本根信号（np.roll 负向）。"""
    c = ctx.c
    return Intent(long=np.roll(c, -1) > c, stop_dist=ctx.atr(14))


def trap_full_quantile(ctx, p):
    """陷阱 2：全样本分位数（用了整段数据的 90% 分位）。"""
    c = ctx.c
    return Intent(long=c > np.quantile(c, 0.9), stop_dist=ctx.atr(14))


def trap_full_zscore(ctx, p):
    """陷阱 3：全样本标准化（整段的均值与标准差）。"""
    c = ctx.c
    z = (c - c.mean()) / c.std()
    return Intent(long=z < -1, stop_dist=ctx.atr(14))


def trap_centered_mean(ctx, p):
    """陷阱 4：居中滚动均值（窗口 11，用了前后各 5 根）。自己用 numpy 实现。"""
    c = ctx.c
    n = ctx.n
    w, hw = 11, 5
    ma = np.full(n, np.nan)
    cs = np.concatenate(([0.0], np.cumsum(c)))
    for t in range(hw, n - hw):
        ma[t] = (cs[t + hw + 1] - cs[t - hw]) / w
    return Intent(long=c > ma, stop_dist=ctx.atr(14))


def trap_partial_4h(ctx, p):
    """陷阱 5：自己把每 4 根聚合成「4H」，用该组最后一根的收盘价当作组内每一根的 4H 收盘。

    组没走完时（截断点落在组中间），最后一根还不存在，于是用到的 4H 收盘与全量不同。
    信号用 Donchian（诚实），4H 收盘作为止损距离。
    """
    c = ctx.c
    n = ctx.n
    g = np.arange(n) // 4
    h4c = c[np.minimum((g + 1) * 4 - 1, n - 1)]
    return Intent(long=c > ctx.prev_max("h", 20), stop_dist=h4c)


def trap_pivot_at_pivot(ctx, p):
    """陷阱 6：摆动高点用左右各 3 根判定，却把标记放在摆动点那一根上（而不是确认那一根）。"""
    h = ctx.h
    n = ctx.n
    w3 = np.lib.stride_tricks.sliding_window_view(h, 3).max(axis=1)   # w3[j] = max(h[j:j+3])
    i = np.arange(3, n - 3)
    cond = (h[i] > w3[i - 3]) & (h[i] > w3[i + 1])                    # 左边 3 根、右边 3 根
    is_ph = np.zeros(n, dtype=bool)
    is_ph[i[cond]] = True
    return Intent(short=is_ph, stop_dist=ctx.atr(14))


def trap_future_stop(ctx, p):
    """陷阱 7：止损用未来 5 根的最低价（进场信号本身是诚实的）。"""
    l = ctx.l
    n = ctx.n
    fut = np.full(n, np.nan)
    fut[: n - 5] = np.lib.stride_tricks.sliding_window_view(l[1:], 5).min(axis=1)  # fut[t] = min(l[t+1..t+5])
    return Intent(long=ctx.c > ctx.prev_max("h", 20), stop=fut)


def trap_future_exit(ctx, p):
    """陷阱 8：信号平仓偷看下一根（exit_long = 下一根收盘低于本根收盘）。进场诚实。"""
    c = ctx.c
    return Intent(long=c > ctx.prev_max("h", 20), exit_long=np.roll(c, -1) < c, stop_dist=ctx.atr(14))


TRAPS = [
    # (名字, 策略, 期望 kind, hint 关键字)
    ("next_close", trap_next_close, "future_bars", "未来"),
    ("full_quantile", trap_full_quantile, "full_sample", "全样本"),
    ("full_zscore", trap_full_zscore, "full_sample", "全样本"),
    ("centered_mean", trap_centered_mean, "future_bars", "未来"),
    ("partial_4h", trap_partial_4h, "htf_partial", "未收盘"),
    ("pivot_at_pivot", trap_pivot_at_pivot, "future_bars", "未来"),
]


def _assert_fail(res, kind, hint_kw):
    assert res["status"] == "fail", res["detail"]
    assert res["kind"] == kind, (res["kind"], res["detail"])
    assert hint_kw in res["hint"], res["hint"]


@pytest.mark.parametrize("name,strategy,kind,hint_kw", TRAPS, ids=[t[0] for t in TRAPS])
def test_trap_detected_on_synthetic(syn, name, strategy, kind, hint_kw):
    res = audit_lookahead(strategy, syn, Params(), seed=0)
    _assert_fail(res, kind, hint_kw)


@pytest.mark.parametrize("name,strategy,kind,hint_kw", TRAPS, ids=[t[0] for t in TRAPS])
def test_trap_detected_on_real_eth(eth, name, strategy, kind, hint_kw):
    res = audit_lookahead(strategy, eth, Params(), seed=0)
    _assert_fail(res, kind, hint_kw)


def test_trap_next_close_diagnostics_are_sensible(syn):
    res = audit_lookahead(trap_next_close, syn, Params(), seed=0)
    f = res["fields"]["sig"]
    assert f["n_bad"] >= 1
    assert f["max_lag"] <= 1                  # 只影响截断点那一根
    assert f["first_bad_utc"] is not None and f["first_bad_utc"].endswith("UTC")
    assert res["fields"]["sl"]["n_bad"] == 0
    assert res["n_cuts"] == len(res["cuts"])


def test_trap_partial_4h_uses_htf_hint_and_lag(syn):
    res = audit_lookahead(trap_partial_4h, syn, Params(), seed=0)
    assert res["kind"] == "htf_partial"
    assert "ctx.htf" in res["hint"]
    assert res["fields"]["sl"]["max_lag"] >= 1


def test_trap_pivot_diagnostics_lag_is_within_confirm_window(syn):
    res = audit_lookahead(trap_pivot_at_pivot, syn, Params(), seed=0)
    assert res["fields"]["sig"]["n_bad"] >= 1
    assert res["fields"]["sig"]["max_lag"] <= 3   # 右边只看了 3 根


def test_trap_future_stop_only_sl_field_is_bad(syn):
    res = audit_lookahead(trap_future_stop, syn, Params(), seed=0)
    _assert_fail(res, "future_bars", "未来")
    assert res["fields"]["sl"]["n_bad"] > 0
    assert res["fields"]["sig"]["n_bad"] == 0
    assert res["fields"]["sl"]["max_lag"] <= 5


def test_trap_future_exit_only_xl_field_is_bad(syn):
    res = audit_lookahead(trap_future_exit, syn, Params(), seed=0)
    _assert_fail(res, "future_bars", "未来")
    assert res["fields"]["xl"]["n_bad"] > 0
    assert res["fields"]["sig"]["n_bad"] == 0
    assert res["fields"]["sl"]["n_bad"] == 0


# ---------------------------------------------------------------- 诚实策略：零误报
def honest_htf_filter(ctx, p):
    """Donchian 突破 + ctx.htf('4H') 的 EMA 方向过滤 + ATR 止损（双向）。"""
    c = ctx.c
    hi = ctx.prev_max("h", 20)
    lo = ctx.prev_min("l", 20)
    e4 = ctx.htf("4H").ema(20, "c")
    valid = ~np.isnan(e4)
    up = c > e4
    return Intent(long=(c > hi) & up & valid, short=(c < lo) & ~up & valid, stop_dist=ctx.atr(14))


def honest_rsi(ctx, p):
    """RSI 上穿 30 做多、下穿 70 做空，ATR 止损。"""
    r = ctx.rsi(14)
    return Intent(long=ind.crossover(r, 30), short=ind.crossunder(r, 70), stop_dist=ctx.atr(14))


def honest_pivot(ctx, p):
    """用 ctx.pivot_high/low（确认后对齐）的最近摆动点做突破。"""
    n = ctx.n
    c = ctx.c
    ph, _ = ctx.pivot_high(3, 3)
    pl, _ = ctx.pivot_low(3, 3)

    def last_known(x):
        idx = np.where(np.isnan(x), -1, np.arange(n))
        last = np.maximum.accumulate(idx)
        out = np.full(n, np.nan)
        m = last >= 0
        out[m] = x[last[m]]
        return out

    lh = last_known(ph)
    ll = last_known(pl)
    return Intent(long=ind.crossover(c, lh), short=ind.crossunder(c, ll), stop_dist=ctx.atr(14))


def honest_zscore(ctx, p):
    """滚动 z-score（只用 50 根窗口）均值回归。"""
    c = ctx.c
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (c - ctx.rolling_mean("c", 50)) / ctx.rolling_std("c", 50)
    return Intent(long=z < -2, short=z > 2, stop_dist=ctx.atr(14))


def honest_htf_exchange(ctx, p):
    """同上，但 4H 来自交易所 K 线（source='exchange'）。只在真实 ETH 上使用。"""
    c = ctx.c
    hi = ctx.prev_max("h", 20)
    lo = ctx.prev_min("l", 20)
    e4 = ctx.htf("4H", source="exchange").ema(20, "c")
    valid = ~np.isnan(e4)
    up = c > e4
    return Intent(long=(c > hi) & up & valid, short=(c < lo) & ~up & valid, stop_dist=ctx.atr(14))


# ---------------------------------------------------------------- 稀疏泄露：只在信号根上偷看一根未来
def trap_breakout_next_close(ctx, p):
    """陷阱 A：诚实突破信号 & 下一根收盘更高。只有突破根上才偷看了一根未来。"""
    c = ctx.c
    return Intent(long=(c > ctx.prev_max("h", 20)) & (np.roll(c, -1) > c), stop_dist=ctx.atr(14))


def trap_breakout_future_high(ctx, p):
    """陷阱 B：诚实突破信号 & 未来 5 根最高价 > 收盘价 * 1.002（numpy 自写未来滚动最大）。"""
    c = ctx.c
    h = ctx.h
    n = ctx.n
    fut_max = np.full(n, np.nan)
    fut_max[: n - 5] = np.lib.stride_tricks.sliding_window_view(h[1:], 5).max(axis=1)[: n - 5]  # h[t+1..t+5]
    return Intent(long=(c > ctx.prev_max("h", 20)) & (fut_max > c * 1.002), stop_dist=ctx.atr(14))


def trap_exit_next_close(ctx, p):
    """陷阱 C：诚实出场条件（跌破 10 根低点）& 下一根收盘更低。出场信号偷看了一根未来。"""
    c = ctx.c
    honest_exit = c < ctx.prev_min("l", 10)
    return Intent(long=c > ctx.prev_max("h", 20), exit_long=honest_exit & (np.roll(c, -1) < c),
                  stop_dist=ctx.atr(14))


def honest_long_warm(ctx, p):
    """长预热诚实策略：ctx.ema(c, 1000) 交叉（warm 约 5000 根），不应误报。"""
    c = ctx.c
    e = ctx.ema("c", 1000)
    return Intent(long=ind.crossover(c, e), short=ind.crossunder(c, e), stop_dist=ctx.atr(14))


SPARSE_TRAPS = [
    ("A_breakout_next_close", trap_breakout_next_close),
    ("B_future_high", trap_breakout_future_high),
    ("C_exit_next_close", trap_exit_next_close),
]


HONEST = [honest_htf_filter, honest_rsi, honest_pivot, honest_zscore, honest_long_warm]


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("strategy", HONEST, ids=[s.__name__ for s in HONEST])
def test_honest_strategies_pass_on_synthetic(seed, strategy):
    res = audit_lookahead(strategy, make_bars(seed), Params(), seed=seed)
    assert res["status"] == "pass", res["detail"]
    assert res["max_rel_err"] <= 1e-9


@pytest.mark.parametrize("strategy", HONEST + [honest_htf_exchange, donchian_long],
                         ids=[s.__name__ for s in HONEST + [honest_htf_exchange, donchian_long]])
def test_honest_strategies_pass_on_real_eth(eth, strategy):
    res = audit_lookahead(strategy, eth, Params(), seed=0)
    assert res["status"] == "pass", res["detail"]


# ---------------------------------------------------------------- 演示：不审计会得到漂亮的假结果
def _t_stat(R):
    R = np.asarray(R, dtype=float)
    return float(R.mean() / (R.std(ddof=1) / np.sqrt(R.size)))


def _simulate_R(bars, norm):
    """用内核按 SEMANTICS 的成本假设跑：进场 close，止损距离 = ATR，止盈 1R，taker 0.0006，滑点 0.0002。"""
    trades, _info = kernel.simulate(
        bars.ts, bars.o, bars.h, bars.l, bars.c, norm.sig,
        sl=norm.sl, tp_mode="R", cfg={"tp_R": 1.0, "sl_mult": 1.0},
        fee_taker=0.0006, slip=0.0002, entry_mode="close",
    )
    return trades[:, L.T_R]


def test_cheating_strategy_looks_great_without_audit_and_audit_catches_it(syn):
    cheat_ctx = Ctx(syn)
    cheat = normalize(trap_next_close(cheat_ctx, Params()), cheat_ctx)
    R_cheat = _simulate_R(syn, cheat)
    t_cheat = _t_stat(R_cheat)
    assert R_cheat.size > 100
    assert t_cheat > 10, t_cheat

    honest_ctx = Ctx(syn)
    honest = normalize(donchian_long(honest_ctx, Params()), honest_ctx)
    R_honest = _simulate_R(syn, honest)
    t_honest = _t_stat(R_honest)
    assert R_honest.size > 100
    assert abs(t_honest) < 4, t_honest

    res = audit_lookahead(trap_next_close, syn, Params(), seed=0)
    assert res["status"] == "fail"
    assert res["kind"] == "future_bars"


# ---------------------------------------------------------------- 其它
def test_shift_negative_raises_chinese_error_in_ctx(syn):
    ctx = Ctx(syn)
    with pytest.raises(ValueError, match="未来"):
        ctx.shift("c", -1)
    with pytest.raises(ValueError, match="未来"):
        ind.shift(syn.c, -1)


def test_crash_in_truncated_run_is_wrapped_with_cut_message(syn):
    n_full = syn.n

    def crashes_on_truncated(ctx, p):
        c = ctx.c
        last = c[n_full - 1]          # 全量时正常；截断后越界
        return Intent(long=c > last, stop_dist=ctx.atr(14))

    with pytest.raises(CutRunError, match="截断") as ei:
        audit_lookahead(crashes_on_truncated, syn, Params(), seed=0)
    assert isinstance(ei.value, LookaheadError)
    assert isinstance(ei.value.__cause__, IndexError)


# ---------------------------------------------------------------- 信号根加密截断：稀疏泄露的检出
@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("name,strategy", SPARSE_TRAPS, ids=[t[0] for t in SPARSE_TRAPS])
def test_sparse_trap_detected_on_20_seeds(name, strategy, seed):
    res = audit_lookahead(strategy, make_bars(seed), Params(), seed=seed)
    assert res["status"] == "fail", res["detail"]
    assert res["kind"] == "future_bars", res["detail"]
    assert "未来" in res["hint"]
    assert res["sig_cut_bad"] >= 1               # 由信号根加密截断抓到，而不是靠 8 个前缀
    assert res["n_sig_cuts"] >= 8


@pytest.mark.parametrize("name,strategy", SPARSE_TRAPS, ids=[t[0] for t in SPARSE_TRAPS])
def test_sparse_trap_detected_on_real_eth(eth, name, strategy):
    res = audit_lookahead(strategy, eth, Params(), seed=0)
    assert res["status"] == "fail", res["detail"]
    assert res["kind"] == "future_bars"
    assert res["sig_cut_bad"] >= 1


@pytest.mark.parametrize("seed", range(50))
def test_pure_next_close_detected_on_50_seeds(seed):
    res = audit_lookahead(trap_next_close, make_bars(seed), Params(), seed=seed)
    assert res["status"] == "fail", res["detail"]
    assert res["kind"] == "future_bars"
    assert "未来" in res["hint"]


def test_no_signal_skips_dense_check_with_note(syn):
    def no_sig(ctx, p):
        return Intent(long=np.zeros(ctx.n, dtype=bool), stop_dist=ctx.atr(14))

    res = audit_lookahead(no_sig, syn, Params(), seed=0)
    assert res["status"] == "pass"
    assert res["n_sig_cuts"] == 0 and res["sig_cut_bad"] == 0 and res["sig_cuts"] == []
    assert "没有信号" in res["detail"]


def test_dense_knobs_are_accepted_and_keep_honest_pass(syn):
    res = audit_lookahead(donchian_long, syn, Params(), seed=3, n_cuts=4, n_sig_cuts=20, window=500, future=50)
    assert res["status"] == "pass", res["detail"]
    assert res["n_sig_cuts"] >= 1
    assert res["cuts"] and len(res["cuts"]) == 6        # 4 个随机点 + n-2 + 非边界点


def test_bad_knob_types_are_rejected(syn):
    with pytest.raises(ValueError, match="n_sig_cuts"):
        audit_lookahead(donchian_long, syn, Params(), n_sig_cuts=-1)
    with pytest.raises(ValueError, match="future"):
        audit_lookahead(donchian_long, syn, Params(), future=2.5)


@pytest.mark.parametrize("name,strategy", SPARSE_TRAPS, ids=[t[0] for t in SPARSE_TRAPS])
def test_sparse_trap_is_missed_by_prefix_cuts_alone_on_some_seed(name, strategy):
    """对照：只用 8 个全前缀截断时，这类稀疏泄露会漏检（说明加密截断是必要的）。"""
    misses = [s for s in range(20)
              if audit_lookahead(strategy, make_bars(s), Params(), seed=s, n_sig_cuts=0)["status"] == "pass"]
    assert misses, "前缀截断在 20 个种子上都抓到了，对照失去意义"


def test_audit_timing_per_call(eth):
    """单次审计耗时（合成 n=20000 与真实 ETH 1H 各一次），目标 < 0.5 s。先预热一次以排除 numba 编译。"""
    syn_b = make_bars(0)
    timings = {}
    for label, bars, strat in [("syn honest", syn_b, donchian_long), ("syn trap A", syn_b, trap_breakout_next_close),
                               ("ETH honest", eth, donchian_long), ("ETH trap A", eth, trap_breakout_next_close)]:
        audit_lookahead(strat, bars, Params(), seed=0)
        t0 = time.perf_counter()
        audit_lookahead(strat, bars, Params(), seed=0)
        timings[label] = time.perf_counter() - t0
    print("audit timings (s):", {k: round(v, 3) for k, v in timings.items()})
    for label, dt in timings.items():
        assert dt < 0.5, (label, dt)
