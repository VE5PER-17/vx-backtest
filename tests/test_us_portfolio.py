"""美股组合（截面）研究 PortfolioStudy 的测试：校验、前视审计、会计恒等式、事件（分红/拆股/退市/融券）、成交规则、成本、holdout 锁。"""
import pandas as pd
import pytest

from vx.guard import PhaseLocked
from vx.checks import LookaheadError
from vx.us import fixture
from vx.us.portfolio import PortfolioError, PortfolioStudy

START = __import__("datetime").date(2017, 1, 2)
END = __import__("datetime").date(2021, 6, 30)
SYMS = ["AAA", "BBB", "CCC", "DDD", "EEE"]


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp("us_portfolio_fixture")
    fixture.make_fixture(d, symbols=SYMS, start=START, end=END)
    return d


def _const(weights):
    """每个时刻都给同一组权重（全部行）。"""
    def f(panel, p):
        W = pd.DataFrame(0.0, index=panel.index, columns=panel.symbols)
        for s, w in weights.items():
            W[s] = w
        return W
    return f


def _mom(panel, p):
    """20 日动量（只用当前及之前的数据）：每个时刻算出多头前 1/5、空头后 1/5（这里只返回多头，测试里 long_short=False）。
    调仓由 rebalance 规则决定（测试用 W-FRI close），非调仓时刻的返回值会被忽略。"""
    c = panel["c"]
    ret = c / c.shift(20) - 1.0
    W = pd.DataFrame(0.0, index=c.index, columns=c.columns)
    for i in range(20, len(c.index)):
        r = ret.iloc[i].dropna()
        if len(r) < 4:
            continue
        r = r.sort_values()
        k = max(1, len(r) // 5)
        W.iloc[i, [c.columns.get_loc(s) for s in r.index[-k:]]] = 1.0 / k
    return W


def _leaky(panel, p):
    """前视：用面板最后一行（即未来）的价格决定每个时刻持有哪只。截断面板后结果会变。"""
    c = panel["c"]
    W = pd.DataFrame(0.0, index=c.index, columns=c.columns)
    for i in range(len(c.index)):
        r = (c.iloc[-1] / c.iloc[i] - 1.0).dropna()
        if len(r):
            W.iloc[i, c.columns.get_loc(r.idxmax())] = 1.0
    return W


HYP = "测试用假设：组合权重研究的烟雾测试，确认引擎各路径可运行"


def _study(root, tmp_path, weights, **kw):
    base = dict(name="pf_test", hypothesis=HYP, weights=weights, panel_tf="1D", rebalance="W-FRI close",
                fill="next_open", universe=1500, sizing_grid={"equity": [100_000.0]}, root=root,
                dir=tmp_path, audit_cuts=3)
    base.update(kw)
    return PortfolioStudy(**base)


# ---------------------------------------------------------------- 声明与校验
def test_declaration_validation(root, tmp_path):
    with pytest.raises(PortfolioError, match="hypothesis"):
        _study(root, tmp_path, _mom, hypothesis="短")
    with pytest.raises(PortfolioError, match="name"):
        _study(root, tmp_path, _mom, name="Bad Name")
    with pytest.raises(PortfolioError, match="panel_tf"):
        _study(root, tmp_path, _mom, panel_tf="7m")
    with pytest.raises(PortfolioError, match="fill"):
        _study(root, tmp_path, _mom, fill="mid")
    with pytest.raises(PortfolioError, match="weights"):
        _study(root, tmp_path, 3.0)
    with pytest.raises(PortfolioError, match="market"):
        PortfolioStudy(market="crypto", name="x_y", hypothesis=HYP, weights=_mom)
    with pytest.raises(PortfolioError, match="不认识"):
        _study(root, tmp_path, _mom, bogus=1)


def test_grid_base_is_recorded(root, tmp_path):
    def w(panel, p):
        return _const({"AAA": 1.0 if p.lb == 20 else 0.5})(panel, p)
    st = _study(root, tmp_path, w, grid={"lb": [10, 20]}, base={"lb": 20}, rebalance="W-FRI close")
    assert len(st.params) == 2 and st.base_idx == 1
    res = st.run("dev", audit=False, write=False)
    rows = res.report["rows"]
    assert [r["role"] for r in rows] == ["网格", "基线"]


def test_rejects_negative_weights_when_long_only(root, tmp_path):
    st = _study(root, tmp_path, _const({"AAA": -0.5}), long_short=False)
    with pytest.raises(PortfolioError, match="负权重"):
        st.run("dev", audit=False, write=False)


def test_unknown_symbol_column_rejected(root, tmp_path):
    def w(panel, p):
        W = pd.DataFrame(0.0, index=panel.index, columns=["ZZZ"])
        return W
    with pytest.raises(PortfolioError, match="不存在的代码"):
        _study(root, tmp_path, w).run("dev", audit=False, write=False)


def test_missing_rebalance_rows_rejected(root, tmp_path):
    def w(panel, p):
        # 只返回一部分时刻，其余调仓时刻缺失
        return _const({"AAA": 1.0})(panel, p).iloc[::7]
    with pytest.raises(PortfolioError, match="缺少再平衡"):
        _study(root, tmp_path, w).run("dev", audit=False, write=False)


def test_out_of_universe_weight_is_zeroed_and_counted(root, tmp_path):
    # universe=500：DDD(800) 不在面板里，权重被置零并计数；不报错（它在数据里是已知代码）
    res = _study(root, tmp_path, _const({"AAA": 0.5, "DDD": 0.5}), universe=500).run("dev", audit=False, write=False)
    row = res.report["rows"][0]
    assert row["validation"]["out_of_universe"] > 0
    assert row["events"]["fills"] > 0


def test_unknown_code_still_rejected_even_outside_universe(root, tmp_path):
    with pytest.raises(PortfolioError, match="不存在的代码"):
        _study(root, tmp_path, _const({"NOPE": 1.0}), universe=500).run("dev", audit=False, write=False)


def test_gross_cap_scales_and_counts(root, tmp_path):
    res = _study(root, tmp_path, _const({"AAA": 1.0, "BBB": 1.0}), gross_cap=1.0).run("dev", audit=False, write=False)
    assert res.report["rows"][0]["validation"]["gross_scaled"] > 0


# ---------------------------------------------------------------- 前视审计
def test_causal_weights_pass_strict_audit(root, tmp_path):
    res = _study(root, tmp_path, _mom).run("dev", audit=True, write=False)
    assert res.report["audit"]["status"] == "通过"


def test_leaky_weights_fail_strict_audit(root, tmp_path):
    with pytest.raises(LookaheadError, match="前视审计"):
        _study(root, tmp_path, _leaky).run("dev", audit=True, write=False)


def test_leaky_weights_reported_under_warn(root, tmp_path):
    res = _study(root, tmp_path, _leaky).run("dev", audit="warn", write=False)
    assert res.report["audit"]["status"] == "失败"


# ---------------------------------------------------------------- 会计恒等式与事件
def test_identity_and_events_dividend_split_delist(root, tmp_path):
    # AAA 有季度分红（tr_factor），BBB 在 2020-08-31 拆股（raw_factor），CCC 在 2019-06-28 退市
    w = _const({"AAA": 0.4, "BBB": 0.3, "CCC": 0.3})
    res = _study(root, tmp_path, w, universe=1500).run("dev", audit=False, write=False)
    row = res.report["rows"][0]
    assert abs(row["recon_err_usd"]) < 1e-6 * 100_000
    assert row["events"]["dividend_events"] > 0
    assert row["events"]["split_adjust"] > 0
    assert row["events"]["delist_closes"] > 0
    assert row["dividend_usd"] > 0


def test_short_leg_charges_borrow(root, tmp_path):
    w = _const({"AAA": 0.5, "DDD": -0.5})
    res = _study(root, tmp_path, w, long_short=True).run("dev", audit=False, write=False)
    row = res.report["rows"][0]
    assert row["borrow_usd"] > 0
    assert row["events"]["borrow_charges"] > 0
    assert row["short_leg_R"] != 0
    assert abs(row["recon_err_usd"]) < 1e-6 * 100_000


@pytest.mark.parametrize("fill,k", [("next_open", 1), ("next_bar_close", 1), ("same_close_plus_k_bars", 2)])
def test_fill_modes_run_and_reconcile(root, tmp_path, fill, k):
    res = _study(root, tmp_path, _const({"AAA": 0.5, "BBB": 0.5}), fill=fill, fill_k=k,
                 rebalance="1D close").run("dev", audit=False, write=False)
    row = res.report["rows"][0]
    assert row["events"]["fills"] > 0
    assert abs(row["recon_err_usd"]) < 1e-6 * 100_000


def test_min_ticket_makes_small_account_relatively_costlier(root, tmp_path):
    small = _study(root, tmp_path, _mom, sizing_grid={"equity": [2_000.0, 100_000.0]}).run("dev", audit=False, write=False)
    rows = {r["equity"]: r for r in small.report["rows"]}
    ratio_small = rows[2_000.0]["comm_usd"] / 2_000.0
    ratio_big = rows[100_000.0]["comm_usd"] / 100_000.0
    assert ratio_small > ratio_big


# ---------------------------------------------------------------- 锁与输出
def test_holdout_refused_before_reading(root, tmp_path, monkeypatch):
    monkeypatch.delenv("VX_ALLOW_REF", raising=False)
    st = _study(root, tmp_path, _mom)
    with pytest.raises(PhaseLocked):
        st.run("ref", audit=False, write=False)
    with pytest.raises(PhaseLocked):
        st.run("fwd", audit=False, write=False)


def test_write_outputs_report_results_and_log(root, tmp_path):
    res = _study(root, tmp_path, _mom).run("dev", audit=True, write=True)
    assert res.paths["report"].exists()
    assert res.paths["results"].exists()
    import json
    rec = json.loads((tmp_path / "experiments.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["kind"] == "portfolio" and rec["n_configs"] == 1
    assert "组合" in res.paths["report"].read_text(encoding="utf-8") or "美股组合" in res.paths["report"].read_text(encoding="utf-8")


@pytest.mark.parametrize("tf,rb", [("1H", "1D close"), ("30m", "1D close")])
def test_intraday_panel_runs_audits_and_reconciles(root, tmp_path, tf, rb):
    res = _study(root, tmp_path, _const({"AAA": 0.5, "BBB": 0.5}), panel_tf=tf, rebalance=rb,
                 fill="next_bar_close", sizing_grid={"equity": [50_000.0]}).run("dev", audit=True, write=False)
    row = res.report["rows"][0]
    assert res.report["audit"]["status"] == "通过"
    assert row["events"]["fills"] > 0
    assert abs(row["recon_err_usd"]) < 1e-6 * 50_000
