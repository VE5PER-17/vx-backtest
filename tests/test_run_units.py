"""vx.run 单元测试：全部使用合成数据（monkeypatch 加载函数），不读取任何真实行情。"""
import json
from pathlib import Path

import numpy as np
import pytest

import vx
from vx import config as cfg
from vx import data as D
from vx import guard
from vx import run as R
from vx._layout import (
    C_BE_OFF, C_BE_R, C_NCFG, C_PT_FRAC, C_PT_R, C_SL_MULT, C_TIME_MINR, C_TIME_N, C_TP_R,
    C_TRAIL_MULT, C_TRAIL_START,
)
from vx.ctx import Ctx
from vx.intent import normalize

HYP = "压缩后的突破会吸引追涨的市价单，被动买盘推动价格延续，预期向上（做多）。"
START = 1_704_067_200_000          # 2024-01-01 00:00 UTC（合成数据起点，仅用于测试）


@pytest.fixture(autouse=True)
def _tmp_access_log(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "ACCESS_LOG", tmp_path / "access_log.jsonl")
    monkeypatch.delenv("VX_ALLOW_REF", raising=False)


def make_bars(sym, n, *, start=START, tf="1H", seed=0, phase="dev"):
    rng = np.random.default_rng(seed)
    tf_ms = cfg.TF_MS[tf]
    ts = start + np.arange(n, dtype=np.int64) * tf_ms
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.003, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.003, n)))
    vol = rng.uniform(1, 10, n)
    return D.Bars(sym, tf, ts, o, h, lo, c, vol, phase=phase, visible_end_ms=None,
                  qc={"gaps": 0, "missing_bars": 0, "n": n})


def install_fake(monkeypatch, *, n=600, start=START, seed_base=0, log=None):
    """把 vx.data.load_bars / load_funding 换成合成数据。log 若给定则记录每次调用 (sym, phase)。"""
    def fake_bars(sym, tf, phase="dev", *, grant=None, **kw):
        if log is not None:
            log.append((sym, phase))
        seed = seed_base + sum(map(ord, sym))
        return make_bars(sym, n, start=start, tf=tf, seed=seed, phase=phase)

    def fake_funding(sym, phase="dev", *, grant=None, **kw):
        if log is not None:
            log.append((sym, "funding", phase))
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    monkeypatch.setattr(D, "load_bars", fake_bars)
    monkeypatch.setattr(D, "load_funding", fake_funding)


def sig_donchian(ctx, p):
    atr = ctx.atr(14)
    hi = ctx.prev_max("h", p.n)
    lo = ctx.prev_min("l", p.n)
    return vx.Intent(long=ctx.c > hi, short=ctx.c < lo, stop_dist=atr, atr=atr)


def sig_both_sides(ctx, p):
    atr = ctx.atr(14)
    m = ctx.c > ctx.prev_max("h", p.n)
    return vx.Intent(long=m, short=m, stop_dist=atr, atr=atr)


def mk_study(tmp_path, **kw):
    base = dict(name="unit_demo", signals=sig_donchian, hypothesis=HYP, tf="1H", symbols=["BTC", "ETH"],
                grid=dict(n=[10, 20]), base=dict(n=20), exits=vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, None]),
                entry="close", dir=tmp_path)
    base.update(kw)
    return vx.Study(**base)


# ============================================================ Exits
def test_exits_expansion_order_and_labels():
    e = vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, None], trail=[None, (2.0, 3.0)], time_stop=(24, 0),
                 partial=(0.5, 1.0))
    assert len(e) == 8
    labels = e.labels()
    assert labels[0] == "sl2 tp2 time(24,0) pt(0.5@1)"
    # itertools.product 顺序：trail 比 tp_R 变化快
    assert labels[1] == "sl2 tp2 trail(2,3) time(24,0) pt(0.5@1)"
    assert labels[2] == "sl2 time(24,0) pt(0.5@1)"          # tp_R=None 那一支
    assert labels[4] == "sl3 tp2 time(24,0) pt(0.5@1)"
    assert len(set(labels)) == 8


def test_exits_labels_without_tp_do_not_show_tp():
    e = vx.Exits(sl_mult=2.0, tp_R=None)
    assert e.labels() == ["sl2"]


def test_exits_cfgs_layout():
    e = vx.Exits(sl_mult=[2.0], tp_R=[None, 3.0], be_R=1.0, be_off=0.001, trail=(2.0, 3.0),
                 time_stop=[24, (48, 0.5)], partial=(0.5, 1.0))
    c = e.cfgs()
    assert c.shape == (len(e), C_NCFG)
    assert np.isnan(c[0, C_TP_R]) and np.isnan(c[1, C_TP_R]) and c[2, C_TP_R] == 3.0   # tp 外层、time 内层
    assert np.all(c[:, C_SL_MULT] == 2.0)
    assert np.all(c[:, C_BE_R] == 1.0) and np.all(c[:, C_BE_OFF] == 0.001)
    assert np.all(c[:, C_TRAIL_START] == 2.0) and np.all(c[:, C_TRAIL_MULT] == 3.0)
    assert c[0, C_TIME_N] == 24 and c[0, C_TIME_MINR] == np.inf       # 整数 = 无条件
    assert c[1, C_TIME_N] == 48 and c[1, C_TIME_MINR] == 0.5           # (n, min_R)
    assert np.all(c[:, C_PT_FRAC] == 0.5) and np.all(c[:, C_PT_R] == 1.0)


def test_exits_default_is_single_config_without_features():
    e = vx.Exits()
    assert len(e) == 1
    c = e.cfgs()[0]
    assert c[C_SL_MULT] == 1.0
    assert all(np.isnan(c[i]) for i in (C_TP_R, C_BE_R, C_TRAIL_START, C_TIME_N, C_PT_FRAC))
    assert not e.uses_trail and not e.uses_tp_R and not e.sl_mult_varies


@pytest.mark.parametrize("kw, key", [
    (dict(sl_mult=0), "sl_mult"),
    (dict(sl_mult=-1.0), "sl_mult"),
    (dict(sl_mult=True), "sl_mult"),
    (dict(sl_mult=[]), "sl_mult"),
    (dict(tp_R=[2.0, 2.0]), "tp_R"),
    (dict(tp_R=0.0), "tp_R"),
    (dict(trail=(2.0, 0.0)), "trail"),
    (dict(trail=[2.0, 3.0]), "trail"),
    (dict(time_stop=0), "time_stop"),
    (dict(time_stop=(0, 0.0)), "time_stop"),
    (dict(time_stop=(24, float("nan"))), "time_stop"),
    (dict(partial=(1.5, 1.0)), "partial"),
    (dict(partial=(0.5, 0.0)), "partial"),
    (dict(be_off=[0.1, 0.2]), "be_off"),
    (dict(be_off=-0.1), "be_off"),
])
def test_exits_invalid_values_raise_chinese(kw, key):
    with pytest.raises(ValueError) as ei:
        vx.Exits(**kw)
    msg = str(ei.value)
    assert key in msg
    assert any("一" <= ch <= "鿿" for ch in msg)


# ============================================================ Study 静态校验
@pytest.mark.parametrize("kw, must", [
    (dict(hypothesis=""), "先写假设再看数据"),
    (dict(hypothesis="太短"), "先写假设再看数据"),
    (dict(hypothesis="      "), "先写假设再看数据"),
    (dict(name="Bad-Name"), "研究名"),
    (dict(name="中文"), "研究名"),
    (dict(tf="7m"), "未知周期"),
    (dict(symbols=["FOO"]), "没有 1H 数据登记"),
    (dict(symbols=[]), "非空列表"),
    (dict(symbols=["BTC", "BTC"]), "重复"),
    (dict(base=dict(n=999)), "不是网格里的一个组合"),
    (dict(base=dict(m=1)), "不是网格里的一个组合"),
    (dict(grid=dict(n=[10, 10])), "重复"),
    (dict(grid=dict(n=[])), "非空列表"),
    (dict(grid=dict(**{"bad-key": [1]})), "参数名"),
    (dict(entry="market"), "entry"),
    (dict(ttl=0), "ttl"),
    (dict(costs="nope"), "profile"),
    (dict(warm=-1), "warm"),
    (dict(trade_start="2024/01/01"), "trade_start"),
    (dict(base_exit=99), "越界"),
    (dict(base_exit=dict(sl_mult=9.0)), "不在 Exits 的网格里"),
    (dict(base_exit=dict(sl_mult=3.0)), "匹配到 2 组"),
    (dict(base_exit=dict(stop=3.0)), "未知字段"),
    (dict(on_conflict="both"), "on_conflict"),
    (dict(min_trades=0), "min_trades"),
    (dict(exits="sl2"), "vx.Exits"),
])
def test_study_static_validation(tmp_path, kw, must):
    with pytest.raises(ValueError) as ei:
        mk_study(tmp_path, **kw)
    assert must in str(ei.value)


def test_study_default_dir_is_signal_file_dir():
    s = vx.Study(name="dir_default", signals=sig_donchian, hypothesis=HYP, tf="1H", symbols=["BTC"])
    assert s.dir == Path(__file__).resolve().parent


def test_study_base_defaults_to_first_combo(tmp_path):
    s = mk_study(tmp_path, base=None)
    assert s.params[s.base_idx].as_dict() == {"n": 10}
    s2 = mk_study(tmp_path, grid=None, base=dict(n=33))
    assert len(s2.params) == 1 and s2.params[0].as_dict() == {"n": 33}


def test_study_base_exit_by_dict(tmp_path):
    s = mk_study(tmp_path, base_exit=dict(sl_mult=3.0, tp_R=None, be_R=None, be_off=0.0, trail=None,
                                          time_stop=None, partial=None))
    assert s.base_exit == 3   # product 顺序：(sl2,tp2),(sl2,None),(sl3,tp2),(sl3,None)
    assert mk_study(tmp_path, base_exit=dict(sl_mult=3.0, tp_R=None)).base_exit == 3   # 只写能唯一确定的字段


# ============================================================ 内部辅助
def test_group_norms_split_only_by_rest_fields(tmp_path):
    bars = make_bars("BTC", 400)
    ctx = Ctx(bars)

    def sig_a(c, p):
        atr = c.atr(14)
        return vx.Intent(long=c.c > c.prev_max("h", 10), stop_dist=atr, atr=atr)

    def sig_b(c, p):
        atr = c.atr(14)
        return vx.Intent(short=c.c < c.prev_min("l", 10), stop_dist=atr, atr=atr)

    def sig_c(c, p):
        atr = c.atr(14)
        return vx.Intent(long=c.c > c.prev_max("h", 10), stop_dist=2 * atr, atr=atr)

    norms = [normalize(f(ctx, None), ctx, entry="close", uses_trail=True) for f in (sig_a, sig_b, sig_c)]
    groups = R._group_norms(norms)
    assert groups == [[0, 1], [2]]    # sl 不同（stop_dist 不同）才分组；sig 不同不分组


def test_group_norms_identical_objects_grouped():
    bars = make_bars("BTC", 300)
    ctx = Ctx(bars)
    nm = normalize(sig_donchian(ctx, vx.Params(n=10)), ctx, entry="close", uses_trail=True)
    assert R._group_norms([nm, nm]) == [[0, 1]]


def test_global_month_index_uses_earliest_and_latest_across_symbols(tmp_path):
    s = mk_study(tmp_path, symbols=["BTC", "ETH"])
    per = {
        "BTC": {"bars": make_bars("BTC", 24 * 40, start=1_704_067_200_000)},            # 2024-01-01 起
        "ETH": {"bars": make_bars("ETH", 24 * 10, start=1_709_251_200_000)},            # 2024-03-01 起
    }
    mob, M, labels = s._month_index(per)
    assert labels[0] == "2024-01" and labels[-1] == "2024-03"
    assert M == 3 == len(labels)
    assert mob["BTC"].dtype == np.int32 and mob["BTC"][0] == 0
    assert mob["ETH"][0] == 2                     # ETH 的第一根在 2024-03，全局编号 2


def test_prior_trials_counts_and_rejects_bad_line(tmp_path):
    p = tmp_path / "experiments.jsonl"
    assert R._prior_trials(p) == 0
    p.write_text(json.dumps({"n_configs": 4}) + "\n\n" + json.dumps({"n_configs": 6}) + "\n", encoding="utf-8")
    assert R._prior_trials(p) == 10
    p.write_text("{坏行\n", encoding="utf-8")
    with pytest.raises(RuntimeError) as ei:
        R._prior_trials(p)
    assert "第 1 行" in str(ei.value)


# ============================================================ 运行：输出、追加与不覆盖
def test_run_writes_outputs_and_appends_experiments(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=600)
    s = mk_study(tmp_path)
    res = s.run("dev")
    assert res.report_path is not None and Path(res.report_path).exists()
    assert Path(res.results_path).exists() and Path(res.results_path).with_suffix(".json").exists()
    exp = tmp_path / "experiments.jsonl"
    first = exp.read_bytes()
    rec = json.loads(first.decode("utf-8").splitlines()[0])
    for key in ("time_utc", "study", "phase", "hypothesis", "tf", "symbols", "entry", "costs", "n_sig", "n_exit",
                "n_configs", "n_runs", "n_trials_cum", "signals_sha1", "base", "flags", "audit", "report",
                "elapsed_s", "status"):
        assert key in rec, key
    assert rec["n_configs"] == 2 * 4 and rec["n_trials_cum"] == 8 and rec["status"] == "ok"
    assert set(rec["base"]) == {"BTC", "ETH"} and {"n", "mean_R", "t_R"} <= set(rec["base"]["BTC"])
    s.run("dev")
    second = exp.read_bytes()
    assert second.startswith(first)                         # 只追加：前一行逐字节不变
    recs = [json.loads(x) for x in second.decode("utf-8").splitlines()]
    assert len(recs) == 2 and recs[1]["n_trials_cum"] == 16  # 累计试验次数


def test_same_second_runs_do_not_overwrite_report(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=600)
    s = mk_study(tmp_path)
    r1 = s.run("dev")
    r2 = s.run("dev")
    assert r1.report_path != r2.report_path
    assert Path(r1.report_path).exists() and Path(r2.report_path).exists()
    assert r1.results_path != r2.results_path


def test_write_false_creates_no_files(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=600)
    s = mk_study(tmp_path)
    res = s.run("dev", write=False)
    assert res.report_path is None
    assert not (tmp_path / "reports").exists()
    assert not (tmp_path / "experiments.jsonl").exists()


def test_result_table_and_trades_shape(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=600)
    s = mk_study(tmp_path, symbols=["ETH", "BTC"], min_trades=1)   # 600 根数据笔数少，放宽合格条件以便排名
    res = s.run("dev", write=False)
    lines = res.table().splitlines()
    body = "\n".join(lines)
    i_btc = next(i for i, ln in enumerate(lines) if ln.startswith("BTC"))
    i_eth = next(i for i, ln in enumerate(lines) if ln.startswith("ETH"))
    assert i_btc < i_eth                                    # BTC、ETH 排最前
    assert "警报与注意" in body and "审计：" in body
    assert lines[-1].startswith("完整分币 / 分年 / 网格见报告")   # write=False：提示未写报告
    rows = res.trades("BTC")
    assert isinstance(rows, list)
    if rows:
        assert len(rows[0]["entry_utc"]) == 16            # "YYYY-MM-DD HH:MM"
        assert rows[0]["reason"] in ("SL", "BE", "TRAIL", "TP", "TIME", "SIG", "END")
    assert len(res.top(3)) == 3
    c = res.cell("ETH", params=vx.Params(n=10), exit=0)
    assert c["label"].startswith("n=10 / ") and "mean_R" in c and "cluster_t" in c


def test_strategy_exception_is_wrapped_with_context(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=300)

    def bad(ctx, p):
        raise KeyError("没有这个名字")

    s = mk_study(tmp_path, signals=bad)
    with pytest.raises(R.StrategyError) as ei:
        s.run("dev", write=False)
    msg = str(ei.value)
    assert "BTC" in msg and "n=10" in msg and "KeyError" in msg


def test_intent_conflict_raises_intent_error(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=300)
    s = mk_study(tmp_path, signals=sig_both_sides)
    with pytest.raises(vx.IntentError):
        s.run("dev", write=False)


def test_numpy_signal_length_mismatch_reported(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=300)

    def wrong_len(ctx, p):
        atr = ctx.atr(14)
        return vx.Intent(long=np.ones(5, dtype=bool), stop_dist=atr, atr=atr)

    s = mk_study(tmp_path, signals=wrong_len)
    with pytest.raises(vx.IntentError):
        s.run("dev", write=False)


def test_bad_audit_argument(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=300)
    with pytest.raises(ValueError):
        mk_study(tmp_path).run("dev", audit="maybe", write=False)


def test_unknown_phase_rejected(tmp_path):
    with pytest.raises(ValueError):
        mk_study(tmp_path).run("future", write=False)


# ============================================================ 排名合格条件与注意项
def test_top_only_contains_qualified_configs(tmp_path, monkeypatch):
    """合格：至少 max(1, ceil(币数/2)) 个币的 n >= min_trades。Top 与分布只含合格配置。"""
    install_fake(monkeypatch, n=600)
    s = mk_study(tmp_path, symbols=["ETH", "BTC", "SOL", "XRP"], min_trades=5)
    res = s.run("dev", write=False)
    need = max(1, -(-4 // 2))
    assert res.dist["n_need"] == need
    assert res.dist["n_qualified"] + res.dist["n_unqualified"] == res.report["grid"]["n_configs"]
    for e in res.top(10):
        n_ok = sum(1 for m in e["per_symbol"].values() if m["n"] >= 5)
        assert n_ok >= need
    ranks = [(-e["plateau"], -e["equal_mean_R"]) for e in res.top(10)]
    assert ranks == sorted(ranks)                           # 平台分降序，同分按等权 mean_R 降序


def test_no_exit_rule_flag(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=600)
    s = mk_study(tmp_path, exits=vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, None]), min_trades=1)
    res = s.run("dev", write=False)
    f = [x for x in res.flags if x.code == "NO_EXIT_RULE"]
    assert len(f) == 1 and "2 组出场配置只有止损" in f[0].text
    s2 = mk_study(tmp_path, exits=vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, 3.0]), min_trades=1)
    res2 = s2.run("dev", write=False)
    assert not [x for x in res2.flags if x.code == "NO_EXIT_RULE"]


def _sig_once(ctx, p):
    """只在第 200 根开一次多单，之后不平仓（出场由止损/段末决定）。"""
    atr = ctx.atr(14)
    m = np.zeros(len(ctx.c), dtype=bool)
    m[200] = True
    return vx.Intent(long=m, stop_dist=atr, atr=atr)


def test_end_heavy_flag_when_single_trade_is_end_close(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=600)
    s = mk_study(tmp_path, signals=_sig_once, symbols=["ETH", "BTC"], grid=dict(n=[10]), base=dict(n=10),
                 exits=vx.Exits(sl_mult=1000.0), min_trades=1)
    res = s.run("dev", audit=False, write=False)
    f = [x for x in res.flags if x.code == "END_HEAVY"]
    assert len(f) == 2 and all("段末强平" in x.text for x in f)   # 两个币各一条
    for sym in ("ETH", "BTC"):
        rows = res.trades(sym)
        assert len(rows) == 1 and rows[0]["reason"] == "END"


def test_audit_skipped_has_no_coverage(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=300)
    res = mk_study(tmp_path).run("dev", audit=False, write=False)
    assert res.audit["lookahead"]["status"] == "未运行"
    assert res.audit["lookahead"]["coverage"] == "未运行"


def test_engine_import_is_light():
    """import vx 不加载 pandas / pyarrow。注意：vx.ind 顶层 import numba，numba 0.68 自己会 import scipy，
    这是 numba 的依赖而非本层代码，因此这里不检查 scipy（见汇报）。"""
    import subprocess
    import sys
    code = ("import sys, vx; bad=[m for m in ('pandas','pyarrow') if m in sys.modules]; "
            "print(','.join(bad) or 'clean')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parents[1]))
    assert out.returncode == 0 and out.stdout.strip() == "clean", out.stderr
