"""vx.stats 的测试：全部使用合成数据，不联网，不读任何真实行情。

scipy / pandas 只在测试里用作对照。
"""

import math
import warnings

import numpy as np
import pytest
from scipy import stats as sps

from vx import stats as st
from vx._layout import (
    S_MAKER,
    S_MAX_CONSEC_LOSS,
    S_N,
    S_N_BE,
    S_N_END,
    S_N_LONG,
    S_N_SHORT,
    S_N_SIG,
    S_N_SL,
    S_N_TIME,
    S_N_TP,
    S_N_TRAIL,
    S_NSTAT,
    S_SUM_BARS,
    S_SUM_FEE_BP,
    S_SUM_FUND_BP,
    S_SUM_GROSS_BP,
    S_SUM_NEG_R,
    S_SUM_POS_R,
    S_SUM_R,
    S_SUM_R2,
    S_SUM_RET_BP,
    S_SUM_SLIP_BP,
    S_WINS,
)


# ---------------------------------------------------------------- 合成数据辅助

def make_trades(rng, n, mean=0.05):
    """合成一组成交记录（只用于测试）。net bp 与 gross/cost 满足 ret = gross - cost。"""
    R = rng.normal(mean, 1.0, n)
    side = rng.choice([-1, 1], n)
    reason = rng.integers(0, 7, n)
    maker = rng.integers(0, 2, n)
    slip = np.abs(rng.normal(2.0, 0.5, n))
    fee = np.abs(rng.normal(6.0, 1.0, n))
    fund = rng.normal(0.0, 1.0, n)
    ret = rng.normal(0.0, 30.0, n)
    gross = ret + slip + fee + fund
    bars = rng.integers(1, 50, n)
    return dict(R=R, side=side, reason=reason, maker=maker, slip=slip, fee=fee,
                fund=fund, ret=ret, gross=gross, bars=bars)


def max_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def build_stats(tr):
    """按 SEMANTICS 的定义，从成交记录手工构造 stats 向量。"""
    s = np.zeros(S_NSTAT)
    R = tr["R"]
    s[S_N] = len(R)
    s[S_N_LONG] = np.sum(tr["side"] > 0)
    s[S_N_SHORT] = np.sum(tr["side"] < 0)
    s[S_WINS] = np.sum(R > 0)
    s[S_SUM_R] = R.sum()
    s[S_SUM_R2] = (R ** 2).sum()
    s[S_SUM_POS_R] = R[R > 0].sum()
    s[S_SUM_NEG_R] = R[R < 0].sum()
    s[S_SUM_RET_BP] = tr["ret"].sum()
    s[S_SUM_GROSS_BP] = tr["gross"].sum()
    s[S_SUM_SLIP_BP] = tr["slip"].sum()
    s[S_SUM_FEE_BP] = tr["fee"].sum()
    s[S_SUM_FUND_BP] = tr["fund"].sum()
    s[S_SUM_BARS] = tr["bars"].sum()
    for code, idx in zip(range(7), (S_N_SL, S_N_BE, S_N_TRAIL, S_N_TP, S_N_TIME, S_N_SIG, S_N_END)):
        s[idx] = np.sum(tr["reason"] == code)
    s[S_MAX_CONSEC_LOSS] = max_run(R <= 0)
    s[S_MAKER] = tr["maker"].sum()
    return s


# ---------------------------------------------------------------- derive

def test_derive_matches_numpy_and_scipy():
    rng = np.random.default_rng(1)
    tr = make_trades(rng, 300)
    d = st.derive(build_stats(tr))
    R = tr["R"]
    assert d["n"] == 300
    assert d["n_long"] + d["n_short"] == 300
    assert d["mean_R"] == pytest.approx(R.mean(), rel=1e-12)
    assert d["std_R"] == pytest.approx(R.std(ddof=1), rel=1e-10)
    assert d["t_R"] == pytest.approx(R.mean() / (R.std(ddof=1) / np.sqrt(300)), rel=1e-10)
    assert d["t_R"] == pytest.approx(sps.ttest_1samp(R, 0.0).statistic, rel=1e-10)
    assert d["sum_R"] == pytest.approx(R.sum())
    assert d["win_rate"] == pytest.approx((R > 0).mean())
    assert d["pf"] == pytest.approx(R[R > 0].sum() / -R[R < 0].sum(), rel=1e-12)
    assert d["mean_ret_bp"] == pytest.approx(tr["ret"].mean(), rel=1e-12)
    assert d["gross_bp"] == pytest.approx(tr["gross"].mean(), rel=1e-12)
    assert d["slip_bp"] == pytest.approx(tr["slip"].mean(), rel=1e-12)
    assert d["fee_bp"] == pytest.approx(tr["fee"].mean(), rel=1e-12)
    assert d["fund_bp"] == pytest.approx(tr["fund"].mean(), rel=1e-12)
    assert d["cost_bp"] == pytest.approx((tr["slip"] + tr["fee"] + tr["fund"]).mean(), rel=1e-12)
    # 恒等式
    assert d["mean_ret_bp"] == pytest.approx(d["gross_bp"] - d["cost_bp"], abs=1e-9)
    assert d["max_consec_loss"] == max_run(R <= 0)
    assert d["avg_bars"] == pytest.approx(tr["bars"].mean())
    assert d["maker_frac"] == pytest.approx(tr["maker"].mean())
    assert d["frac_sl"] == pytest.approx((tr["reason"] == 0).mean())
    assert d["frac_be"] == pytest.approx((tr["reason"] == 1).mean())
    assert d["frac_trail"] == pytest.approx((tr["reason"] == 2).mean())
    assert d["frac_tp"] == pytest.approx((tr["reason"] == 3).mean())
    assert d["frac_time"] == pytest.approx((tr["reason"] == 4).mean())
    assert d["frac_sig"] == pytest.approx((tr["reason"] == 5).mean())
    assert d["frac_end"] == pytest.approx((tr["reason"] == 6).mean())


def test_derive_batch_shape():
    rng = np.random.default_rng(2)
    stats = np.stack([[build_stats(make_trades(rng, 50 + 10 * j)) for j in range(3)] for _ in range(2)])
    assert stats.shape == (2, 3, S_NSTAT)
    d = st.derive(stats)
    assert d["mean_R"].shape == (2, 3)
    assert d["t_R"].shape == (2, 3)
    one = st.derive(stats[1, 2])
    assert one["mean_R"] == pytest.approx(d["mean_R"][1, 2])


def test_derive_n0_is_nan_without_warning():
    s = np.zeros(S_NSTAT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = st.derive(s)
    for k in ("win_rate", "mean_R", "std_R", "t_R", "pf", "mean_ret_bp", "gross_bp", "cost_bp",
              "avg_bars", "maker_frac", "frac_sl", "frac_end"):
        assert math.isnan(float(d[k])), k
    assert d["n"] == 0


def test_derive_n1_std_t_nan():
    rng = np.random.default_rng(3)
    tr = make_trades(rng, 1)
    d = st.derive(build_stats(tr))
    assert d["mean_R"] == pytest.approx(tr["R"][0])
    assert math.isnan(float(d["std_R"]))
    assert math.isnan(float(d["t_R"]))


def test_derive_no_loss_pf_inf():
    s = np.zeros(S_NSTAT)
    s[S_N] = 3
    s[S_N_LONG] = 3
    s[S_SUM_R] = 3.0
    s[S_SUM_R2] = 3.0
    s[S_SUM_POS_R] = 3.0
    s[S_WINS] = 3
    d = st.derive(s)
    assert math.isinf(float(d["pf"])) and float(d["pf"]) > 0


def test_derive_wrong_width_raises():
    with pytest.raises(ValueError):
        st.derive(np.zeros(S_NSTAT - 1))


# ---------------------------------------------------------------- cluster_t

def naive_cluster_t(R, n):
    pairs = [(r, k) for r, k in zip(R, n) if k > 0]
    mk = len(pairs)
    if mk < 2:
        return math.nan
    big_n = sum(k for _, k in pairs)
    big_s = sum(r for r, _ in pairs)
    mean = big_s / big_n
    ss = sum((r - k * mean) ** 2 for r, k in pairs)
    se = math.sqrt(mk / (mk - 1) * ss) / big_n
    if se == 0:
        return math.nan
    return mean / se


def test_cluster_t_matches_naive_formula():
    rng = np.random.default_rng(4)
    for _ in range(20):
        M = 24
        n = rng.integers(0, 8, M).astype(float)
        R = rng.normal(0.2, 1.0, M) * (n > 0)
        t, mk = st.cluster_t(R, n)
        assert t == pytest.approx(naive_cluster_t(R, n), rel=1e-10)
        assert mk == int((n > 0).sum())


def test_cluster_t_vectorised_over_leading_dims():
    rng = np.random.default_rng(5)
    n = rng.integers(0, 5, (2, 4, 12)).astype(float)
    R = rng.normal(0.1, 1.0, (2, 4, 12))
    t, mk = st.cluster_t(R, n)
    assert t.shape == (2, 4)
    assert mk.shape == (2, 4)
    for i in range(2):
        for j in range(4):
            assert t[i, j] == pytest.approx(naive_cluster_t(R[i, j], n[i, j]), rel=1e-10, nan_ok=True)


def test_cluster_t_edge_cases_nan():
    # Mk < 2
    t, mk = st.cluster_t([1.0, 0.0, 0.0], [3, 0, 0])
    assert math.isnan(float(t)) and mk == 1
    # 全部为 0 的 n
    t, mk = st.cluster_t([0.0, 0.0], [0, 0])
    assert math.isnan(float(t)) and mk == 0
    # se == 0：每月 mean 恰好相同
    t, _ = st.cluster_t([2.0, 2.0, 2.0], [2, 2, 2])
    assert math.isnan(float(t))


# ---------------------------------------------------------------- t_pvalue

@pytest.mark.parametrize("df", [1, 2, 3, 7, 30, 250, 5000])
def test_t_pvalue_matches_scipy(df):
    ts = np.concatenate([np.linspace(0.0, 6.0, 61), [-0.5, -3.2, 12.0, 40.0]])
    p = st.t_pvalue(ts, df)
    ref = 2.0 * sps.t.sf(np.abs(ts), df)
    np.testing.assert_allclose(p, ref, rtol=0, atol=1e-8)


def test_t_pvalue_special_values():
    assert math.isnan(float(st.t_pvalue(math.nan, 10)))
    assert math.isnan(float(st.t_pvalue(1.0, 0)))
    assert float(st.t_pvalue(0.0, 10)) == pytest.approx(1.0)
    assert float(st.t_pvalue(math.inf, 10)) == 0.0
    assert float(st.t_pvalue(1.96, math.inf)) == pytest.approx(2 * sps.norm.sf(1.96), abs=1e-10)


# ---------------------------------------------------------------- block bootstrap

def test_block_bootstrap_matches_manual_resampling():
    rng = np.random.default_rng(6)
    R = rng.normal(0.1, 1.0, 14) * 4
    n = rng.integers(0, 6, 14).astype(float)
    n[3] = 0
    lo, hi = st.block_bootstrap_ci(R, n, n_boot=500, seed=7, alpha=0.1)
    keep = n > 0
    Rk, nk = R[keep], n[keep]
    mk = Rk.size
    rng2 = np.random.default_rng(7)
    idx = rng2.integers(0, mk, size=(500, mk))
    stat = Rk[idx].sum(axis=1) / nk[idx].sum(axis=1)
    ref_lo, ref_hi = np.quantile(stat, [0.05, 0.95])
    assert lo == pytest.approx(ref_lo, rel=1e-12)
    assert hi == pytest.approx(ref_hi, rel=1e-12)
    assert lo < hi


def test_block_bootstrap_deterministic_and_nan_when_few_months():
    R = np.array([1.0, -0.5, 0.7, 0.2])
    n = np.array([2.0, 1.0, 3.0, 1.0])
    a = st.block_bootstrap_ci(R, n, seed=0)
    b = st.block_bootstrap_ci(R, n, seed=0)
    assert a == b
    lo, hi = st.block_bootstrap_ci([1.0, 0.0], [0, 0])
    assert math.isnan(lo) and math.isnan(hi)
    lo, hi = st.block_bootstrap_ci([1.0, 2.0], [1, 0])
    assert math.isnan(lo) and math.isnan(hi)


# ---------------------------------------------------------------- monthly_sharpe

def test_monthly_sharpe_manual_with_gap_months():
    R = np.array([0.0, 0.5, -0.2, 0.0, 0.3, 0.1, 0.0])
    n = np.array([0, 3, 2, 0, 4, 1, 0])
    # 第一笔成交在下标 1，最后一笔在下标 5；中间第 3 个月无成交记 0
    seg = np.array([0.5, -0.2, 0.0, 0.3, 0.1]) * 0.01
    seg[2] = 0.0
    ref = seg.mean() / seg.std(ddof=1) * math.sqrt(12)
    assert st.monthly_sharpe(R, n) == pytest.approx(ref, rel=1e-12)


def test_monthly_sharpe_nan_cases():
    assert math.isnan(st.monthly_sharpe([1.0, 2.0], [1, 1]))          # 不足 3 个月
    assert math.isnan(st.monthly_sharpe([0.0, 0.0, 0.0], [0, 0, 0]))  # 没有成交
    assert math.isnan(st.monthly_sharpe([1.0, 1.0, 1.0], [1, 1, 1]))  # 标准差为 0


# ---------------------------------------------------------------- pool / equal / equity / by_year

def test_pool_trades_sums_and_max():
    rng = np.random.default_rng(8)
    a = make_trades(rng, 40)
    b = make_trades(rng, 60)
    sa, sb = build_stats(a), build_stats(b)
    stacked = np.stack([sa, sb])
    pooled = st.pool_trades(stacked, axis=0)
    assert pooled.shape == (S_NSTAT,)
    summed = [i for i in range(S_NSTAT) if i != S_MAX_CONSEC_LOSS]
    np.testing.assert_allclose(pooled[summed], (sa + sb)[summed])
    assert pooled[S_MAX_CONSEC_LOSS] == max(sa[S_MAX_CONSEC_LOSS], sb[S_MAX_CONSEC_LOSS])
    d = st.derive(pooled)
    assert d["n"] == 100
    assert d["mean_R"] == pytest.approx(np.concatenate([a["R"], b["R"]]).mean())


def test_pool_trades_rejects_stat_axis():
    with pytest.raises(ValueError):
        st.pool_trades(np.zeros(S_NSTAT), axis=0)


def test_equal_weight_filters_min_trades():
    mean = np.array([1.0, 2.0, 3.0])
    n = np.array([10.0, 50.0, 100.0])
    m, used = st.equal_weight(mean, n, 30, axis=0)
    assert m == pytest.approx(2.5)
    assert used == 2


def test_equal_weight_no_eligible_and_2d_axis():
    m, used = st.equal_weight([1.0, 2.0], [1.0, 2.0], 30, axis=0)
    assert math.isnan(float(m)) and used == 0
    mean = np.array([[1.0, -1.0], [3.0, 5.0], [0.0, 2.0]])
    n = np.array([[40.0, 40.0], [40.0, 10.0], [40.0, 40.0]])
    m, used = st.equal_weight(mean, n, 30, axis=0)
    # 第 1 列：三个币都够笔数，均值 (1+3+0)/3；第 2 列：只有第 0、2 行够笔数，(-1+2)/2
    np.testing.assert_allclose(m, [(1.0 + 3.0 + 0.0) / 3, (-1.0 + 2.0) / 2])
    np.testing.assert_array_equal(used, [3, 2])


def test_equity_curve_manual_and_drawdown():
    R = np.array([1.0, -1.0, 2.0, -3.0])
    eq, mdd = st.equity_curve(R, risk=0.01)
    ref = [1.0]
    for r in R:
        ref.append(ref[-1] * (1 + 0.01 * r))
    np.testing.assert_allclose(eq, ref, rtol=1e-12)
    peak = np.maximum.accumulate(eq)
    assert mdd == pytest.approx(float(np.max(1 - eq / peak)), rel=1e-12)
    assert mdd > 0


def test_equity_curve_eff_risk_caps_and_empty():
    R = np.array([1.0, 1.0, 1.0])
    eff = np.array([0.005, 0.02, np.nan])
    eq, _ = st.equity_curve(R, risk=0.01, eff_risk=eff)
    expect = [1.0, 1.0 * (1 + 0.005), 1.005 * (1 + 0.01), 1.005 * 1.01 * 1.01]
    np.testing.assert_allclose(eq, expect, rtol=1e-12)
    eq0, dd0 = st.equity_curve([])
    np.testing.assert_array_equal(eq0, [1.0])
    assert dd0 == 0.0


def test_by_year_groups_and_nan_for_empty_year():
    labels = ["2021-01", "2021-02", "2022-01", "2022-02"]
    n = [0, 0, 5, 3]
    R = [0.0, 0.0, 2.0, 0.4]
    out = st.by_year(R, n, labels)
    assert set(out) == {2021, 2022}
    assert out[2021]["n"] == 0 and math.isnan(out[2021]["mean_R"])
    assert out[2022]["n"] == 8
    assert out[2022]["sum_R"] == pytest.approx(2.4)
    assert out[2022]["mean_R"] == pytest.approx(0.3)


# ---------------------------------------------------------------- plateau / grid_neighbours

def test_grid_neighbours_2d():
    nb = st.grid_neighbours((2, 3))
    assert len(nb) == 6
    assert sorted(nb[0]) == [1, 3]          # (0,0) -> (0,1) 与 (1,0)
    assert sorted(nb[4]) == [1, 3, 5]       # (1,1) -> (0,1)、(1,0)、(1,2)
    assert sorted(nb[5]) == [2, 4]          # (1,2) -> (0,2)、(1,1)


def test_grid_neighbours_1d_and_scalar():
    assert st.grid_neighbours((3,)) == [[1], [0, 2], [1]]
    assert st.grid_neighbours(()) == [[]]


def test_plateau_median_and_nan_handling():
    values = np.array([1.0, 5.0, np.nan, 3.0])
    nb = st.grid_neighbours((4,))
    out = st.plateau(values, nb)
    # 下标 0：自己 1，邻居 5 -> median 3
    assert out[0] == pytest.approx(3.0)
    # 下标 2：自己 NaN，邻居 5、3 -> median 4
    assert out[2] == pytest.approx(4.0)
    # 全 NaN 的邻域
    out2 = st.plateau(np.array([np.nan, np.nan]), st.grid_neighbours((2,)))
    assert np.all(np.isnan(out2))


def test_plateau_keeps_shape():
    values = np.arange(6, dtype=float).reshape(2, 3)
    out = st.plateau(values, st.grid_neighbours((2, 3)))
    assert out.shape == (2, 3)


# ---------------------------------------------------------------- make_flags

def mf(syms, n, mean, t=None, gross=None, cost=None, ret=None, **kw):
    n = np.asarray(n, dtype=float)
    mean = np.asarray(mean, dtype=float)
    if t is None:
        t = np.sign(mean) * 2.5
    if gross is None:
        gross = np.full(len(syms), 20.0)
    if cost is None:
        cost = np.full(len(syms), 10.0)
    gross = np.asarray(gross, dtype=float)
    cost = np.asarray(cost, dtype=float)
    if ret is None:
        ret = gross - cost
    return st.make_flags(syms, n, mean, np.asarray(t, float), gross,
                         cost, np.asarray(ret, float), **kw)


def codes(flags):
    return [f.code for f in flags]


def by_code(flags, code):
    return [f for f in flags if f.code == code]


SYMS3 = ["BTC", "ETH", "SOL"]


def test_sign_split_trigger_and_no_trigger():
    fl = mf(SYMS3, [100, 100, 100], [0.2, 0.1, -0.05])
    hit = by_code(fl, "SIGN_SPLIT")
    assert len(hit) == 1 and hit[0].level == "警报"
    assert "SOL" in hit[0].text and "1/3" in hit[0].text
    assert "SIGN_SPLIT" not in codes(mf(SYMS3, [100, 100, 100], [0.2, 0.1, 0.05]))


def test_sign_split_note_when_pooled_negative_but_some_positive():
    fl = mf(SYMS3, [100, 100, 100], [-0.2, -0.1, 0.05])
    hit = by_code(fl, "SIGN_SPLIT")
    assert len(hit) == 1 and hit[0].level == "注意"
    assert "SOL" in hit[0].text


def test_pool_vs_equal_trigger_and_no_trigger():
    # 合并（按笔数加权）为正，等权为负
    fl = mf(SYMS3, [10, 10, 1000], [-0.5, -0.5, 0.02], min_trades=5)
    hit = by_code(fl, "POOL_VS_EQUAL")
    assert len(hit) == 1 and hit[0].level == "警报"
    assert "符号相反" in hit[0].text
    fl2 = mf(SYMS3, [10, 10, 1000], [0.5, 0.5, 0.02], min_trades=5)
    assert "POOL_VS_EQUAL" not in codes(fl2)


def test_one_coin_trigger_and_no_trigger():
    fl = mf(SYMS3, [100, 100, 100], [-0.1, -0.1, 1.0])
    hit = by_code(fl, "ONE_COIN")
    assert len(hit) == 1 and hit[0].level == "警报"
    assert "去掉 SOL" in hit[0].text
    assert "去掉 BTC" not in hit[0].text
    assert "ONE_COIN" not in codes(mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1]))


def test_btc_eth_trigger_and_no_trigger():
    fl = mf(SYMS3, [100, 100, 100], [-0.1, -0.05, 1.0])
    hit = by_code(fl, "BTC_ETH")
    assert len(hit) == 1 and hit[0].level == "警报"
    assert "BTC" in hit[0].text and "ETH" in hit[0].text
    assert "BTC_ETH" not in codes(mf(SYMS3, [100, 100, 100], [0.1, -0.05, 1.0]))
    # 没有 BTC、ETH 时不触发
    assert "BTC_ETH" not in codes(mf(["SOL", "DOGE"], [100, 100], [-0.1, 1.0]))


def test_low_n_trigger_and_no_trigger():
    fl = mf(SYMS3, [100, 10, 40], [0.1, 0.1, 0.1], min_trades=30)
    hit = by_code(fl, "LOW_N")
    assert len(hit) == 1 and hit[0].level == "注意"
    assert "ETH 10 笔" in hit[0].text and "SOL" not in hit[0].text
    assert "LOW_N" not in codes(mf(SYMS3, [100, 40, 40], [0.1, 0.1, 0.1], min_trades=30))


def test_t_weak_per_trade_trigger_and_no_trigger():
    rng = np.random.default_rng(9)
    # 弱：两币均值 0.03，std ≈ 1，合并 t 远小于 2
    btc = rng.normal(0, 1, 100)
    btc = btc - btc.mean() + 0.03
    eth = rng.normal(0, 1, 100)
    eth = eth - eth.mean() + 0.03
    syms = ["BTC", "ETH"]
    n = np.array([btc.size, eth.size], float)
    mean = np.array([btc.mean(), eth.mean()])
    t = np.array([sps.ttest_1samp(btc, 0).statistic, sps.ttest_1samp(eth, 0).statistic])
    fl = st.make_flags(syms, n, mean, t, np.full(2, 20.0), np.full(2, 10.0), np.full(2, 10.0))
    hit = by_code(fl, "T_WEAK")
    assert len(hit) == 1 and hit[0].level == "注意"
    # 强：均值 0.5、std 0.5
    btc2 = rng.normal(0, 0.5, 300) + 0.5
    eth2 = rng.normal(0, 0.5, 300) + 0.5
    n2 = np.array([300.0, 300.0])
    m2 = np.array([btc2.mean(), eth2.mean()])
    t2 = np.array([sps.ttest_1samp(btc2, 0).statistic, sps.ttest_1samp(eth2, 0).statistic])
    fl2 = st.make_flags(syms, n2, m2, t2, np.full(2, 20.0), np.full(2, 10.0), np.full(2, 10.0))
    assert "T_WEAK" not in codes(fl2)


def test_pooled_t_pertrade_is_exact():
    rng = np.random.default_rng(10)
    samples = [rng.normal(0.1, 1.0, 40), rng.normal(-0.05, 2.0, 70), rng.normal(0.3, 0.5, 15)]
    n = np.array([s.size for s in samples], float)
    m = np.array([s.mean() for s in samples])
    t = np.array([sps.ttest_1samp(s, 0).statistic for s in samples])
    pooled = np.concatenate(samples)
    ref = pooled.mean() / (pooled.std(ddof=1) / math.sqrt(pooled.size))
    got, approx = st._pooled_t_pertrade(m, n, t, [0, 1, 2])
    assert not approx
    assert got == pytest.approx(ref, rel=1e-10)


def test_pooled_t_pertrade_n1_and_zero_std():
    # n=1 的币与 std=0 的币（t_R 为 NaN）仍能精确还原
    samples = [np.array([0.4]), np.array([0.2, 0.2, 0.2]), np.array([0.1, -0.3, 0.5, 0.2])]
    n = np.array([s.size for s in samples], float)
    m = np.array([s.mean() for s in samples])
    t = np.array([math.nan, math.nan, sps.ttest_1samp(samples[2], 0).statistic])
    pooled = np.concatenate(samples)
    ref = pooled.mean() / (pooled.std(ddof=1) / math.sqrt(pooled.size))
    got, approx = st._pooled_t_pertrade(m, n, t, [0, 1, 2])
    assert not approx
    assert got == pytest.approx(ref, rel=1e-10)


def test_gross_lt_cost_trigger_and_no_trigger():
    fl = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], gross=[5.0, 20.0, 30.0], cost=[10.0, 10.0, 10.0])
    hit = by_code(fl, "GROSS_LT_COST")
    assert len(hit) == 1 and hit[0].level == "警报"
    assert "BTC" in hit[0].text and "10.0bp" in hit[0].text
    assert "GROSS_LT_COST" not in codes(
        mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], gross=[15.0, 20.0, 30.0], cost=[10.0, 10.0, 10.0]))


def test_too_good_trigger_and_no_trigger():
    rng = np.random.default_rng(11)
    # 每月几乎恒定的正收益 -> Sharpe 极高
    mR = np.vstack([np.full(24, 0.5) + rng.normal(0, 0.001, 24) for _ in range(3)])
    mN = np.full((3, 24), 5.0)
    fl = mf(SYMS3, [120, 120, 120], [0.1, 0.1, 0.1], month_R=mR, month_n=mN)
    hit = by_code(fl, "TOO_GOOD")
    assert len(hit) == 1 and hit[0].level == "警报"
    assert "> 3" in hit[0].text and "bug" in hit[0].text
    # 零均值噪声
    mR2 = rng.normal(0, 1, (3, 24))
    fl2 = mf(SYMS3, [120, 120, 120], [0.1, 0.1, 0.1], month_R=mR2, month_n=mN)
    assert "TOO_GOOD" not in codes(fl2)


def test_t_weak_uses_month_data_when_given():
    rng = np.random.default_rng(12)
    mR = rng.normal(0.01, 1.0, (2, 30))
    mN = np.full((2, 30), 4.0)
    n = np.array([120.0, 120.0])
    mean = np.array([0.02, 0.02])
    fl = mf(["BTC", "ETH"], n, mean, month_R=mR, month_n=mN)
    hit = by_code(fl, "T_WEAK")
    assert len(hit) == 1 and "按月聚类" in hit[0].text


def test_funding_default_trigger_and_no_trigger():
    funding = {
        "BTC": {"events": 100, "real": 96, "real_frac": 0.96, "default_rate": 0.0001},
        "ETH": {"events": 100, "real": 100, "real_frac": 1.0, "default_rate": 0.0001},
        "SOL": {"events": 100, "real": 100, "real_frac": 1.0, "default_rate": 0.0001},
    }
    fl = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], funding=funding)
    hit = by_code(fl, "FUNDING_DEFAULT")
    assert len(hit) == 1 and hit[0].level == "注意"
    assert "BTC 96.0%" in hit[0].text and "ETH" not in hit[0].text
    assert "+0.0100%/8h" in hit[0].text
    full = {k: dict(v, real_frac=1.0) for k, v in funding.items()}
    assert "FUNDING_DEFAULT" not in codes(mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], funding=full))


def test_cost_placeholder_trigger_and_no_trigger():
    fl = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], costs={"status": "placeholder_unverified", "profile": "taker"})
    hit = by_code(fl, "COST_PLACEHOLDER")
    assert len(hit) == 1 and "成本为占位值，未核实" in hit[0].text
    assert "COST_PLACEHOLDER" not in codes(
        mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], costs={"status": "verified"}))


def test_bad_orders_trigger_and_no_trigger():
    info = {"BTC": {"bad_orders": 2}, "ETH": {"bad_orders": 0}}
    fl = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], info=info)
    hit = by_code(fl, "BAD_ORDERS")
    assert len(hit) == 1 and hit[0].level == "警报"
    assert "BTC 2 笔" in hit[0].text and "先查策略代码" in hit[0].text
    zero = {s: {"bad_orders": 0} for s in SYMS3}
    assert "BAD_ORDERS" not in codes(mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], info=zero))


def test_end_closed_trigger_and_no_trigger():
    fl = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], info={"BTC": {"end_closed": 1, "open_at_end": 0}})
    assert "END_CLOSED" in codes(fl)
    fl2 = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], info={"ETH": {"open_at_end": 1}})
    assert "END_CLOSED" in codes(fl2)
    zero = {s: {"end_closed": 0, "open_at_end": 0} for s in SYMS3}
    assert "END_CLOSED" not in codes(mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], info=zero))


def test_lookahead_trigger_and_no_trigger():
    fl = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1],
            audit={"lookahead": {"status": "失败", "detail": "BTC 第 12 根用到了未来数据"}})
    hit = by_code(fl, "LOOKAHEAD")
    assert len(hit) == 1 and hit[0].level == "警报"
    ok = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1],
            audit={"lookahead": {"status": "通过"}, "warmup": {"status": "通过"}})
    assert "LOOKAHEAD" not in codes(ok)
    assert "AUDIT_SKIPPED" not in codes(ok)


def test_audit_skipped_trigger_and_no_trigger():
    fl_none = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], audit=None)
    hit = by_code(fl_none, "AUDIT_SKIPPED")
    assert len(hit) == 1 and hit[0].level == "注意"
    fl_nr = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], audit={"lookahead": {"status": "未运行"}})
    assert "AUDIT_SKIPPED" in codes(fl_nr)
    fl_ok = mf(SYMS3, [100, 100, 100], [0.1, 0.1, 0.1], audit={"lookahead": {"status": "通过"}})
    assert "AUDIT_SKIPPED" not in codes(fl_ok)


def test_self_check_sign_mismatch_raises():
    with pytest.raises(AssertionError):
        st.make_flags(["BTC", "ETH"], np.array([100.0, 100.0]), np.array([0.1, 0.1]),
                      np.array([-2.0, 2.0]), np.array([20.0, 20.0]), np.array([10.0, 10.0]),
                      np.array([10.0, 10.0]))


def test_self_check_identity_raises():
    with pytest.raises(AssertionError):
        st.make_flags(["BTC"], np.array([100.0]), np.array([0.1]), np.array([2.0]),
                      np.array([20.0]), np.array([10.0]), np.array([99.0]))


def test_nan_safe_and_sorted_alerts_first():
    fl = mf(["BTC", "ETH", "SOL"], [0, 100, 100], [np.nan, -0.1, 1.0],
            t=[np.nan, -2.0, 2.5], gross=[np.nan, 5.0, 30.0], cost=[np.nan, 10.0, 10.0],
            ret=[np.nan, -5.0, 20.0], costs={"status": "placeholder_unverified"},
            audit=None, info={"ETH": {"bad_orders": 1}})
    levels = [f.level for f in fl]
    assert levels == sorted(levels, key=lambda x: 0 if x == "警报" else 1)
    assert "警报" in levels and "注意" in levels
    for f in fl:
        # 「止损为 NaN」是规格规定的措辞；数字部分不许出现 nan
        assert "nanR" not in f.text and "nanbp" not in f.text and "+nan" not in f.text


def test_flag_is_dataclass_with_fields():
    fl = mf(SYMS3, [100, 100, 100], [0.2, 0.1, -0.05])
    f = fl[0]
    assert isinstance(f, st.Flag)
    assert set(vars(f)) == {"level", "code", "text"}
