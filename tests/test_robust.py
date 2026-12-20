"""稳健性与账户层：随机进场对照、DSR、dev 段滚动前推、MAE/MFE、组合模拟、HTML 报告。"""
import math
from statistics import NormalDist

import numpy as np
import pytest

from vx import account, control, stats
from vx._layout import (E_CLOSE, E_LIMIT, T_DIST, T_ENTRY_BAR, T_ENTRY_FILL, T_EXIT_BAR, T_NCOL, T_R, T_SIDE,
                        TP_ABS, TP_R)


# ---------------------------------------------------------------- DSR
def test_dsr_single_trial_equals_psr_against_zero():
    rng = np.random.default_rng(0)
    mR = rng.normal(0.5, 3.0, 60)
    mN = np.full(60, 5.0)
    out = stats.deflated_sharpe(mR, mN, mR[None, :], mN[None, :], n_trials=1)
    x = 0.01 * mR
    sr = x.mean() / x.std(ddof=1)
    z = (x - x.mean()) / x.std(ddof=0)
    g3, g4 = (z ** 3).mean(), (z ** 4).mean()
    psr = NormalDist().cdf(sr * math.sqrt(59) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr))
    assert out["sr0"] == 0.0
    assert out["dsr"] == pytest.approx(psr, rel=1e-12)


def test_dsr_falls_as_trials_grow():
    rng = np.random.default_rng(1)
    trials = rng.normal(0.3, 3.0, (40, 72))
    mN = np.ones((40, 72))
    best = trials[np.argmax(trials.mean(axis=1))]
    d = [stats.deflated_sharpe(best, mN[0], trials, mN, n_trials=n)["dsr"] for n in (1, 10, 100, 1000)]
    assert all(a > b for a, b in zip(d, d[1:]))


def test_dsr_undefined_is_nan_not_error():
    out = stats.deflated_sharpe(np.zeros(2), np.zeros(2), np.zeros((1, 2)), np.zeros((1, 2)), n_trials=5)
    assert math.isnan(out["dsr"])


# ---------------------------------------------------------------- 滚动前推
def test_walk_forward_picks_train_best_and_reports_next_window():
    C, M = 3, 12
    r = np.zeros((C, M))
    n = np.ones((C, M)) * 10
    r[0, :6], r[0, 6:] = 5.0, -5.0       # 前半段最好，后半段最差
    r[1, :6], r[1, 6:] = 1.0, 1.0
    r[2, :] = -1.0
    w = stats.walk_forward(r, n, np.array([True, True, True]), train=6, test=3, min_trades=10)
    assert [x["config"] for x in w["windows"]] == [0, 1]
    assert w["windows"][0]["test_mean_R"] == pytest.approx(-0.5)
    assert w["oos_n"] == 60
    assert w["is_best"] == 1                 # 全段最优是稳定的那个


def test_walk_forward_respects_qualified_and_min_trades():
    r = np.array([[9.0] * 10, [1.0] * 10])
    n = np.array([[1.0] * 10, [10.0] * 10])
    w = stats.walk_forward(r, n, np.array([True, True]), train=4, test=2, min_trades=20)
    assert {x["config"] for x in w["windows"]} == {1}          # 配置 0 训练窗只有 4 笔
    # qualified 按全段判定（含测试窗信息），只影响全段最优 is_best，不参与各窗口的选择
    w2 = stats.walk_forward(r, n * 10, np.array([False, True]), train=4, test=2, min_trades=1)
    assert {x["config"] for x in w2["windows"]} == {0} and w2["is_best"] == 1


def test_dsr_ignores_empty_months_outside_trading_span():
    rng = np.random.default_rng(1)
    mR = rng.normal(0.5, 3.0, 40)
    mN = np.full(40, 5.0)
    pad = lambda a: np.concatenate([np.zeros(12), a, np.zeros(6)])   # 预热期与最后一笔之后的空月
    a = stats.deflated_sharpe(mR, mN, mR[None, :], mN[None, :], n_trials=1)
    b = stats.deflated_sharpe(pad(mR), pad(mN), pad(mR)[None, :], pad(mN)[None, :], n_trials=1)
    assert b["T"] == 40 and b["dsr"] == pytest.approx(a["dsr"], rel=1e-12)
    assert b["sr_annual"] == pytest.approx(stats.monthly_sharpe(pad(mR), pad(mN)), rel=1e-12)


def test_walk_forward_too_short_has_no_windows():
    w = stats.walk_forward(np.ones((2, 5)), np.ones((2, 5)), np.array([True, True]), 24, 6, 1)
    assert w["windows"] == [] and math.isnan(w["oos_mean_R"])


# ---------------------------------------------------------------- MAE / MFE / 杠杆 / 组合
def _trade(side, entry_bar, exit_bar, fill, dist, R):
    t = np.zeros(T_NCOL)
    t[T_SIDE], t[T_ENTRY_BAR], t[T_EXIT_BAR], t[T_ENTRY_FILL], t[T_DIST], t[T_R] = side, entry_bar, exit_bar, fill, dist, R
    return t


def test_excursions_close_entry_skips_entry_bar():
    H = np.array([200.0, 105, 110, 103])
    L = np.array([1.0, 97, 99, 95])
    tr = np.array([_trade(1, 0, 3, 100.0, 5.0, 0.0), _trade(-1, 0, 2, 100.0, 5.0, 0.0)])
    mae, mfe = account.excursions(tr, H, L, "close")
    assert mae.tolist() == [5.0, 10.0] and mfe.tolist() == [10.0, 3.0]
    mae2, _ = account.excursions(tr, H, L, "next_open")             # 含成交根
    assert mae2[0] == 99.0


def test_max_safe_leverage():
    tr = np.array([_trade(1, 0, 1, 100.0, 5.0, 0.0)])
    assert account.max_safe_leverage(tr, np.array([9.5]), mmr=0.005) == pytest.approx(10.0)


def _legs(entries):
    tr = np.array([_trade(1, 0, 1, 100.0, 1.0, R) for _, _, R, _ in entries])
    return [{"sym": "X", "trades": tr, "entry_ms": np.array([e for e, _, _, _ in entries]),
             "exit_ms": np.array([x for _, x, _, _ in entries]), "mae": np.array([m for *_, m in entries])}]


def test_portfolio_compounds_and_respects_max_pos():
    legs = _legs([(0, 10, 1.0, 0.0), (20, 30, 1.0, 0.0)])
    pf = account.simulate_portfolio(legs, init=100, risk=0.01)
    assert pf["final"] == pytest.approx(100 * 1.01 * 1.01)
    legs = _legs([(0, 10, 1.0, 0.0), (5, 30, 1.0, 0.0)])
    pf = account.simulate_portfolio(legs, init=100, risk=0.01, max_pos=1)
    assert pf["n_taken"] == 1 and pf["n_skip_maxpos"] == 1


def test_portfolio_leverage_cap_and_liquidation():
    # 止损 1%：风险 1% 的名义 = 1 倍权益
    legs = _legs([(0, 10, -1.0, 0.0), (5, 30, 1.0, 0.0)])
    pf = account.simulate_portfolio(legs, init=100, risk=0.01, leverage=1.5)
    assert pf["n_skip_lev"] == 1
    legs = _legs([(0, 10, -1.0, 30.0)])                              # MAE 30% → 5 倍杠杆下强平
    pf = account.simulate_portfolio(legs, init=100, risk=0.01, leverage=5, mmr=0.005)
    assert pf["n_liq"] == 1 and pf["final"] == pytest.approx(100 - 100 / 5)


# ---------------------------------------------------------------- 随机进场对照
class _NM:
    def __init__(self, sig, sl, sl_abs=False, px=None, tp=None, tp_mode=TP_R):
        self.sig, self.sl, self.sl_abs, self.px, self.tp, self.tp_mode = sig, sl, sl_abs, px, tp, tp_mode


def test_random_signals_keep_monthly_counts_and_valid_bars():
    n = 3000
    rng = np.random.default_rng(3)
    sig = np.zeros(n, np.int8)
    sig[rng.choice(np.arange(100, n), 300, replace=False)] = rng.choice([1, 1, 1, -1], 300)
    sl = np.where(rng.random(n) < 0.2, np.nan, 1.0)
    mob = (np.arange(n) // 500).astype(np.int32)
    out = control.random_signals(_NM(sig, sl), np.full(n, 100.0), mob, 100, E_CLOSE, 2.0, np.random.default_rng(0))
    src = np.flatnonzero(sig != 0)
    assert np.array_equal(np.bincount(mob[np.flatnonzero(out)], minlength=6), np.bincount(mob[src], minlength=6))
    assert np.isfinite(sl[out != 0]).all() and (np.flatnonzero(out) >= 100).all()
    again = control.random_signals(_NM(sig, sl), np.full(n, 100.0), mob, 100, E_CLOSE, 2.0, np.random.default_rng(0))
    assert np.array_equal(out, again)


def test_random_signals_skip_when_prices_only_on_signal_bars():
    n = 500
    sig = np.zeros(n, np.int8)
    sig[100::50] = 1
    sl_px = np.full(n, np.nan)
    sl_px[sig != 0] = 90.0                                           # 止损价只在信号根有定义
    nm = _NM(sig, sl_px, sl_abs=True)
    assert control.random_signals(nm, np.full(n, 100.0), np.zeros(n, np.int32), 0, E_CLOSE, 1.0,
                                  np.random.default_rng(0)) is None


def test_random_signals_need_tp_when_baseline_sets_tp_only_on_signal_bars():
    n = 2000
    sig = np.zeros(n, np.int8)
    sig[100::40] = 1
    tp = np.full(n, np.nan)
    tp[sig != 0] = 110.0                                            # 止盈只在信号根有值：随机根配不上同样的出场
    nm = _NM(sig, np.ones(n), tp=tp, tp_mode=TP_ABS)
    assert control.random_signals(nm, np.full(n, 100.0), np.zeros(n, np.int32), 0, E_CLOSE, 1.0,
                                  np.random.default_rng(0)) is None
    tp_all = np.full(n, 110.0)                                       # 每根都有止盈：可以构造，且随机根都有有效止盈
    out = control.random_signals(_NM(sig, np.ones(n), tp=tp_all, tp_mode=TP_ABS), np.full(n, 100.0),
                                 np.zeros(n, np.int32), 0, E_CLOSE, 1.0, np.random.default_rng(0))
    assert out is not None and np.isfinite(tp_all[out != 0]).all()


def test_candidates_limit_price_side():
    c = np.full(10, 100.0)
    px = np.array([99.0, 101.0] * 5)
    nm = _NM(np.zeros(10, np.int8), np.ones(10), px=px)
    ok_long = control.candidates(nm, c, 0, 1, E_LIMIT, 1.0)
    assert ok_long[:9].tolist() == [True, False] * 4 + [True] and not ok_long[9]


# ---------------------------------------------------------------- 端到端：报告里有这些小节，HTML 写出
def test_study_writes_robust_sections_and_html(tmp_path):
    import vx

    def signals(ctx, p):
        atr = ctx.atr(14)
        return vx.Intent(long=ctx.c > ctx.prev_max("h", p.n), short=ctx.c < ctx.prev_min("l", p.n),
                         stop_dist=atr, atr=atr)

    st = vx.Study(name="robust_e2e", signals=signals, hypothesis="突破之后顺势，只用来测试报告的各个小节。",
                  tf="4H", symbols=["BTC", "ETH"], grid=dict(n=[10, 20]), base=dict(n=20),
                  exits=vx.Exits(sl_mult=2.0, tp_R=[1.0, 2.0]), control=20, wf=dict(train=12, test=6),
                  portfolio=dict(risk=0.01, max_pos=2, leverage=3), dir=tmp_path)
    res = st.run("dev", write=True)
    txt = res.report_path.read_text(encoding="utf-8")
    for head in ("## 随机进场对照", "## DSR", "## dev 段滚动前推", "## 风险：MAE / MFE 与杠杆", "## 组合"):
        assert head in txt, head
    assert res.report_path.with_suffix(".html").exists()
    assert set(res.extras) >= {"control", "dsr", "wf", "risk", "portfolio"}
    assert res.extras["control"]["n_draws"] == 20
    pf = res.portfolio(risk=0.01, max_pos=2, leverage=3)
    assert pf["n_taken"] == res.extras["portfolio"]["n_taken"]


def test_control_zero_and_wf_false_switch_off(tmp_path):
    import vx

    def signals(ctx, p):
        atr = ctx.atr(14)
        return vx.Intent(long=ctx.c > ctx.prev_max("h", 20), stop_dist=atr)

    st = vx.Study(name="robust_off", signals=signals, hypothesis="突破之后顺势，只用来测试开关。", tf="4H",
                  symbols=["BTC"], exits=vx.Exits(sl_mult=2.0, tp_R=[1.0, 2.0]), control=0, wf=False,
                  html=False, dir=tmp_path)
    res = st.run("dev", write=True)
    assert "control" not in res.extras and "wf" not in res.extras
    assert not res.report_path.with_suffix(".html").exists()
    with pytest.raises(ValueError):
        vx.Study(name="bad", signals=signals, hypothesis="只用来测试参数校验的假设文字。", tf="4H", symbols=["BTC"],
                 portfolio=dict(risk=0.01, foo=1))
