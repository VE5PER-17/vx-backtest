"""美股 USStudy 端到端测试（合成数据）。"""
import json

import numpy as np
import pytest

import vx
from vx import checks as _checks
from vx.checks import LookaheadError
from vx.us import fixture
from vx.us.exits import Exits
from vx.us.study import USStudyError


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp("us_study_fixture")
    fixture.make_fixture(d, symbols=["AAA", "BBB", "DDD", "EEE"])
    return d


def _orb(ctx, p):
    bso = ctx.bars_since_open()
    h, lo_ = ctx.h, ctx.l
    or_hi = np.full(ctx.n, np.nan)
    or_lo = np.full(ctx.n, np.nan)
    starts = np.flatnonzero(ctx.day_open)
    ends = np.append(starts[1:], ctx.n)
    for s0, e0 in zip(starts, ends):
        if e0 - s0 > p.k:
            or_hi[s0:e0] = h[s0:s0 + p.k].max()
            or_lo[s0:e0] = lo_[s0:s0 + p.k].min()
    ready = (bso >= p.k) & np.isfinite(or_hi)
    dist = np.where(ready, or_hi - or_lo, np.nan)
    ok = ready & np.isfinite(dist) & (dist > 0)
    return vx.Intent(long=ok & (ctx.c > or_hi), short=ok & (ctx.c < or_lo),
                     stop_dist=np.where(ok, dist, 1.0))


def _study(root, tmp_path, signals=_orb, **kw):
    args = dict(market="us", name="orb_test", signals=signals,
                hypothesis="测试用开盘区间突破：验证端到端流程与输出文件，不代表任何结论。",
                timeframe="5m", universe=1500, symbols=["AAA", "BBB", "DDD"], grid=dict(k=[3, 6]),
                base=dict(k=6), exits=Exits(sl_mult=[1.0], tp_R=[2.0, None], flat_at_close=True,
                                            no_entry_last_min=15),
                entry="close", min_trades=3, root=root, dir=tmp_path)
    args.update(kw)
    return vx.Study(**args)


def test_end_to_end_writes_report_results_and_log(root, tmp_path):
    st = _study(root, tmp_path)
    res = st.run("dev", audit="warn", write=True)
    assert res.report_path.exists()
    text = res.report_path.read_text(encoding="utf-8")
    for key in ("## 假设", "## 审计", "## 结果", "按月聚类", "分方向", "分年", "参数网格", "仓位模拟"):
        assert key in text
    assert res.results_path.exists() and res.results_path.with_suffix(".json").exists()
    csvs = list((tmp_path / "results").glob("*_per_symbol.csv"))
    assert len(csvs) == 1 and "symbol" in csvs[0].read_text(encoding="utf-8").splitlines()[0]
    lines = (tmp_path / "experiments.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["market"] == "us" and rec["status"] == "ok" and rec["phase"] == "dev"
    assert rec["n_configs"] == 2 * 2 and rec["n_runs"] == 3 * 4
    # 第二次运行只追加，不改写
    st.run("dev", audit="warn", write=True)
    assert len((tmp_path / "experiments.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_leaky_strategy_blocked_in_strict_mode(root, tmp_path):
    def leaky(ctx, p):
        c = ctx.c
        nxt = np.append(c[1:], c[-1])
        return vx.Intent(long=nxt > c, stop_dist=np.ones(ctx.n))

    st = _study(root, tmp_path, signals=leaky, grid=None, base=None, name="leaky_test",
                symbols=["AAA"])
    with pytest.raises(LookaheadError):
        st.run("dev", audit="strict", write=True)
    rec = json.loads((tmp_path / "experiments.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["status"] == "blocked_lookahead"
    assert not (tmp_path / "reports").exists() or not list((tmp_path / "reports").glob("*.md"))


def test_parallel_scan_matches_serial(root, tmp_path):
    st = _study(root, tmp_path)
    a = st.run("dev", audit=False, workers=None, write=False)
    b = st.run("dev", audit=False, workers=2, write=False)
    assert a.report["pooled"]["n"] == b.report["pooled"]["n"]
    assert a.report["pooled"]["mean_R"] == pytest.approx(b.report["pooled"]["mean_R"], rel=0, abs=0)
    assert a.report["sizing"][0]["n_taken"] == b.report["sizing"][0]["n_taken"]


def test_base_trades_agree_with_per_symbol_count(root, tmp_path):
    st = _study(root, tmp_path, symbols=["AAA"])
    res = st.run("dev", audit=False, write=False)
    trades = res.trades("AAA")
    assert len(trades) == res.report["per_symbol"]["AAA"]["n"]
    assert all(t["reason"] in ("SL", "BE", "TRAIL", "TP", "TIME", "SIG", "END", "EOD") for t in trades)
    # 每笔的出场时刻不早于进场时刻
    assert all(t["exit_utc"] >= t["entry_utc"] for t in trades)


def test_signal_error_names_symbol_and_params(root, tmp_path):
    def bad(ctx, p):
        return vx.Intent(long=np.zeros(ctx.n + 1, bool), stop_dist=np.ones(ctx.n))

    st = _study(root, tmp_path, signals=bad, symbols=["AAA"], name="bad_len")
    with pytest.raises(vx.IntentError) as ei:
        st.run("dev", audit=False, write=False)
    assert "AAA" in str(ei.value)


def test_universe_and_hypothesis_validation(root, tmp_path):
    with pytest.raises(USStudyError):
        _study(root, tmp_path, hypothesis="短")
    with pytest.raises(USStudyError):
        _study(root, tmp_path, universe=0)
    with pytest.raises(USStudyError):
        _study(root, tmp_path, exits=vx.Exits(sl_mult=[1.0]))  # 加密货币的 Exits 不适用于美股
    with pytest.raises(USStudyError):
        _study(root, tmp_path, name="Bad Name")


SMALL_SIZING = dict(equity=[10_000.0, 30_000.0], risk=[0.005], max_pos=[5], pdt=[True])


def test_sizing_topk_covers_full_grid_for_each_selected_config(root, tmp_path):
    from vx.us.sizing import expand_sizing_grid
    st = _study(root, tmp_path, sizing_grid=SMALL_SIZING, sizing_topk=2, sizing_on="topk")
    res = st.run("dev", audit=False, write=False)
    cfgs = res.report["configs"]
    assert cfgs[0]["role"] == "基线"
    assert 1 <= len(cfgs) - 1 <= 2
    n_grid = len(expand_sizing_grid(SMALL_SIZING))
    assert len(res.report["sizing"]) == len(cfgs) * n_grid
    # 配置之间不重复
    keys = [tuple(c["key"]) for c in cfgs]
    assert len(set(keys)) == len(keys)
    # 每一行：入选 + 跳过 = 该配置的合并笔数（第二遍生成的逐笔与扫描统计一致）
    for row in res.report["sizing"]:
        assert row["n_taken"] + sum(row["skipped"].values()) == row["n_pooled"], row["config"]
        assert row["n_in"] == row["n_pooled"], row["config"]


def test_sizing_base_only_when_requested(root, tmp_path):
    st = _study(root, tmp_path, sizing_grid=SMALL_SIZING, sizing_on="base")
    res = st.run("dev", audit=False, write=False)
    assert len(res.report["configs"]) == 1 and res.report["configs"][0]["role"] == "基线"
    assert len(res.report["sizing"]) == len(expand_grid_len(SMALL_SIZING))


def expand_grid_len(spec):
    from vx.us.sizing import expand_sizing_grid
    return expand_sizing_grid(spec)


def test_default_sizing_grid_size_and_pdt_collapse():
    from vx.us.study import SIZING_DEFAULT
    from vx.us.sizing import expand_sizing_grid
    g = expand_sizing_grid(SIZING_DEFAULT)
    assert len(g) == 4 * 4 * 3                       # 权益 4 × 风险 4 × 并发 3，PDT 只开
    assert all(c["mode"] == "risk" for c in g)
    # 权益 >= 25k：PDT 维度折叠，不因 pdt=[True,False] 重复展开
    g2 = expand_sizing_grid(dict(equity=[30_000.0], risk=[0.01], max_pos=[5], pdt=[True, False]))
    assert len(g2) == 1 and "不适用" in g2[0]["label"]
    g3 = expand_sizing_grid(dict(equity=[10_000.0], risk=[0.01], max_pos=[5], pdt=[True, False]))
    assert len(g3) == 2


def test_pdt_irrelevant_at_or_above_25k():
    # 同一组 5 笔日内交易：权益 3 万不受 PDT 限制；权益 1 万只接受 3 笔
    from vx.us.sizing import run_sizing
    from vx.us import sizing as usz
    cost_t = (0.005, 1.0, 0.005, 0.003, 0.01, 0.0000206, 0.000195, 9.79, 0.000003)
    arrs = {"ent_ts": np.arange(5, dtype=np.int64) * 1000, "ext_ts": np.arange(5, dtype=np.int64) * 1000 + 1,
            "ent_day": np.zeros(5, np.int64), "ext_day": np.zeros(5, np.int64), "is_short": np.zeros(5, bool),
            "entry_raw": np.full(5, 10.0), "exit_raw": np.full(5, 10.1), "dist_raw": np.full(5, 0.5),
            "gm_ps": np.zeros(5), "slip_ps": np.zeros(5), "fund_ps": np.zeros(5),
            "overnight": np.zeros(5, bool), "rank": np.ones(5, np.int64)}
    big = run_sizing(arrs, cost_t, dict(equity=30_000.0, mode="risk", frac=0.005, max_pos=10, pdt=True, label="x"),
                     (4.0, 2.0, 2.0))
    small = run_sizing(arrs, cost_t, dict(equity=10_000.0, mode="risk", frac=0.005, max_pos=10, pdt=True, label="y"),
                       (4.0, 2.0, 2.0))
    assert big["skipped"]["PDT限制"] == 0
    assert small["skipped"]["PDT限制"] == 2


# ---------------------------------------------------------------- 高周期（htf）可见性：不得依赖加载了多少数据
def _htf_sig(ctx, p):
    d1 = ctx.htf("1D").c               # 昨日（或更早已收盘）日线收盘价；日初 K 线读取
    d4 = ctx.htf("4H").c
    ok1 = ctx.day_open & np.isfinite(d1)
    ok4 = np.isfinite(d4)
    return vx.Intent(long=(ok1 & (ctx.c > d1)) | (ok4 & (ctx.c > d4)),
                     short=(ok1 & (ctx.c < d1)) | (ok4 & (ctx.c < d4)),
                     stop_dist=np.where(ok1 | ok4, ctx.c * 0.01, 1.0))


def test_htf_1d_and_4h_read_passes_strict_audit(root, tmp_path):
    # 回归：截断数据时未收盘的日线/4H 桶不能提前可见（曾报 future 1 bar, distance 0）
    st = vx.Study(market="us", name="htf_vis_test", signals=_htf_sig,
                  hypothesis="测试用高周期读取：验证 htf 的前视审计，不代表任何结论。",
                  timeframe="5m", universe=1500, symbols=["AAA", "BBB"],
                  exits=Exits(sl_mult=[1.0], tp_R=[2.0], flat_at_close=True, no_entry_last_min=15),
                  entry="close", min_trades=1, root=root, dir=tmp_path)
    res = st.run("dev", audit="strict", write=False)
    assert res.report["audit"]["lookahead"]["status"] == "通过"


def test_htf_visibility_same_on_truncated_window(root):
    from vx.us import data as udata
    from vx.us.ctx import USCtx
    full = udata.load_bars("AAA", "5m", "dev", root=root)
    # 取一根日内中段（约 12:00 ET）的 K 线作为截断点
    mid = np.flatnonzero(full.mod == 150)
    i = int(mid[len(mid) // 2])
    tr = full.window(end_ms=int(full.ts[i]) + 1)
    assert tr.n == i + 1
    cf, ct = USCtx(full), USCtx(tr)
    for tf in ("1D", "4H"):
        a = cf.htf(tf).index[: tr.n]
        b = ct.htf(tf).index[: tr.n]
        assert np.array_equal(a, b), f"htf({tf}) 的可见桶在截断后改变了"
        # 截断后最后一个（未收盘）桶的收盘时刻必须是日程收盘，晚于截断点
        raw = ct.htf(tf).raw
        last = int(raw.close_ts[-1])
        sc = int(full.x["sess_close"][i])
        assert last > tr.ts[-1]
        if tf == "1D":
            assert last == sc, "日线桶的收盘必须是日程收盘"
        else:
            assert last == min(int(raw.ts[-1]) + 4 * 3_600_000, sc), "4H 桶的收盘 = min(桶结束, 日程收盘)"


# ---------------------------------------------------------------- 日线研究：收盘后下单、次日开盘成交
def _daily_sig(ctx, p):
    c = ctx.c
    prev = np.concatenate(([np.nan], c[:-1]))
    ok = np.isfinite(prev)
    return vx.Intent(long=ok & (c > prev), short=ok & (c < prev), stop_dist=np.where(ok, c * 0.01, 1.0))


def test_1d_next_open_study_fills_next_session(root, tmp_path):
    st = vx.Study(market="us", name="d1_next_open", signals=_daily_sig,
                  hypothesis="日线烟雾测试：收盘后下单、次日开盘成交的挂单路径，不代表任何结论。",
                  timeframe="1D", universe=1500, symbols=["AAA"],
                  exits=Exits(sl_mult=[1.0], tp_R=[2.0], flat_at_close=False),
                  entry="next_open", min_trades=1, root=root, dir=tmp_path)
    res = st.run("dev", audit=False, write=False)
    info = res.report["info"]
    assert info["orders_placed"] > 0
    assert info["orders_filled"] > 0
    assert info["orders_expired_session"] == 0


def test_1d_flat_at_close_is_rejected(root, tmp_path):
    with pytest.raises(USStudyError, match="flat_at_close=False"):
        vx.Study(market="us", name="d1_flat", signals=_daily_sig,
                 hypothesis="日线烟雾测试：验证 1D 与 flat_at_close=True 的组合被拒绝。",
                 timeframe="1D", universe=1500, symbols=["AAA"],
                 exits=Exits(sl_mult=[1.0], tp_R=[2.0], flat_at_close=True),
                 entry="close", min_trades=1, root=root, dir=tmp_path)
