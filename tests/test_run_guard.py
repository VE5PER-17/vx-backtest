"""vx.run 阶段锁 / 审计 / 授权令牌测试。

全部使用合成数据（monkeypatch 加载函数）。val / ref 相关测试从不读取真实行情；
ref 测试只断言「在加载任何数据之前就抛 PhaseLocked」（加载函数的调用计数为 0）。
"""
import json
from pathlib import Path

import numpy as np
import pytest

import vx
from vx import data as D
from vx import guard
from vx.guard import PhaseLocked
from vx.checks import LookaheadError

HYP = "压缩后的突破会吸引追涨的市价单，被动买盘推动价格延续，预期向上（做多）。"


def make_bars(sym, n, *, start, tf="1H", seed=0, phase="dev"):
    """合成 K 线（随机游走）。只用于测试，不对应任何真实行情。"""
    rng = np.random.default_rng(seed)
    tf_ms = D.cfg.TF_MS[tf]
    ts = start + np.arange(n, dtype=np.int64) * tf_ms
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.003, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.003, n)))
    vol = rng.uniform(1, 10, n)
    return D.Bars(sym, tf, ts, o, h, lo, c, vol, phase=phase, visible_end_ms=None,
                  qc={"gaps": 0, "missing_bars": 0, "n": n})

VAL_START_MS = 1_719_792_000_000      # 2024-07-01 00:00 UTC（与 splits.yaml 一致，测试用）
SYN_START_MS = 1_709_251_200_000      # 2024-03-01 00:00 UTC：合成数据从这里开始，跨过 val 起点


@pytest.fixture(autouse=True)
def _tmp_access_log(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "ACCESS_LOG", tmp_path / "access_log.jsonl")
    monkeypatch.delenv("VX_ALLOW_REF", raising=False)


def fake_loaders(monkeypatch, calls=None, n=3840, start=SYN_START_MS):
    def fake_bars(sym, tf, phase="dev", *, grant=None, **kw):
        if calls is not None:
            calls.append(("bars", sym, phase))
        return make_bars(sym, n, start=start, tf=tf, seed=7 + len(sym), phase=phase)

    def fake_funding(sym, phase="dev", *, grant=None, **kw):
        if calls is not None:
            calls.append(("funding", sym, phase))
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    monkeypatch.setattr(D, "load_bars", fake_bars)
    monkeypatch.setattr(D, "load_funding", fake_funding)


def sig_ok(ctx, p):
    atr = ctx.atr(14)
    hi = ctx.prev_max("h", p.n)
    lo = ctx.prev_min("l", p.n)
    return vx.Intent(long=ctx.c > hi, short=ctx.c < lo, stop_dist=atr, atr=atr)


def sig_peek(ctx, p):
    """偷看未来一根收盘价：必须被前视审计抓到。"""
    atr = ctx.atr(14)
    fut = np.roll(ctx.c, -1)
    return vx.Intent(long=fut > ctx.c, stop_dist=atr, atr=atr)


def mk(tmp_path, signals=sig_ok, **kw):
    base = dict(name="guard_demo", signals=signals, hypothesis=HYP, tf="1H", symbols=["BTC", "ETH"],
                grid=dict(n=[10, 20]), base=dict(n=10), exits=vx.Exits(sl_mult=2.0, tp_R=2.0),
                entry="close", dir=tmp_path)
    base.update(kw)
    return vx.Study(**base)


# ============================================================ 阶段锁
def test_ref_locked_without_env_never_loads(tmp_path, monkeypatch):
    calls = []
    fake_loaders(monkeypatch, calls)
    s = mk(tmp_path)
    with pytest.raises(PhaseLocked):
        s.run("ref", unlock_note="研究者说了运行 holdout")
    assert calls == []                                   # 在加载任何数据之前就抛出
    assert not (tmp_path / "experiments.jsonl").exists()  # 阶段锁不算实验记录
    assert not guard.ACCESS_LOG.exists()


def test_ref_locked_with_env_needs_note_and_study_dir(tmp_path, monkeypatch):
    calls = []
    fake_loaders(monkeypatch, calls)
    monkeypatch.setenv("VX_ALLOW_REF", "1")
    s = mk(tmp_path)
    with pytest.raises(PhaseLocked) as ei:
        s.run("ref", unlock_note="短")
    assert "unlock_note" in str(ei.value)
    assert calls == []


def test_fwd_alias_locked(tmp_path, monkeypatch):
    calls = []
    fake_loaders(monkeypatch, calls)
    with pytest.raises(PhaseLocked):
        mk(tmp_path).run("forward")
    assert calls == []


def test_val_once_per_study_multi_coin_one_record(tmp_path, monkeypatch):
    calls = []
    fake_loaders(monkeypatch, calls)
    s = mk(tmp_path)
    r1 = s.run("val")
    assert r1.phase == "val"
    flag = json.loads((tmp_path / ".vx" / "val_used.json").read_text(encoding="utf-8"))
    assert len(flag) == 1                                # 两个币，只记一条
    lines = guard.ACCESS_LOG.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    # 两个币都经过同一个授权令牌加载（val 段的加载记录）；审计在开发段数据上完成（dev 加载，不消耗授权）
    assert {c[1] for c in calls if c[0] == "bars" and c[2] == "val"} == {"BTC", "ETH"}
    assert {c[2] for c in calls if c[0] == "bars"} == {"dev", "val"}
    assert [c[2] for c in calls if c[0] == "bars"][0] == "dev"          # 先审计（dev），后消耗授权（val）
    with pytest.raises(PhaseLocked) as ei:
        s.run("val")
    assert "只跑一次" in str(ei.value)
    s.run("val", force=True)
    flag = json.loads((tmp_path / ".vx" / "val_used.json").read_text(encoding="utf-8"))
    assert len(flag) == 2 and flag[1]["forced"] is True
    assert len(guard.ACCESS_LOG.read_text(encoding="utf-8").splitlines()) == 2


def test_val_trades_inside_val_and_warmup_from_history(tmp_path, monkeypatch):
    fake_loaders(monkeypatch)
    s = mk(tmp_path)
    res = s.run("val", write=False)
    for sym in ("BTC", "ETH"):
        for row in res.trades(sym):
            assert row["entry_utc"] >= "2024-07-01 00:00"        # 进场都落在 val 段内
        info = res.base[sym]["info"]
        assert info["blocked_warmup"] > 0                         # 预热期（val 之前的历史）确实拦下了信号
        assert res.base[sym]["warm"] >= 2900                      # 预热起点 = val 起点的 bar 下标


def test_val_report_lists_val_phase(tmp_path, monkeypatch):
    fake_loaders(monkeypatch)
    res = mk(tmp_path).run("val")
    txt = Path(res.report_path).read_text(encoding="utf-8")
    assert "验证回测报告" in txt


def test_grant_skips_recheck_in_data_loaders(tmp_path, monkeypatch):
    """授权令牌：同一阶段的 Grant 传给 load_bars 时，不再重复 check_access（不会再写第二条记录）。"""
    from vx import data as Dmod

    def fake_visible(sym, tf, phase, end_ms):
        return make_bars(sym, 500, start=SYN_START_MS, tf=tf, phase=phase)

    monkeypatch.setattr(Dmod, "_load_visible", fake_visible)
    g = guard.check_access("val", study_dir=tmp_path)
    assert isinstance(g, guard.Grant) and g.phase == "val"
    Dmod.load_bars("BTC", "1H", "val", grant=g)
    Dmod.load_bars("ETH", "1H", "val", grant=g)
    assert len(guard.ACCESS_LOG.read_text(encoding="utf-8").splitlines()) == 1
    # 没有令牌时照旧检查：第二次 check_access 被拒
    with pytest.raises(PhaseLocked):
        Dmod.load_bars("BTC", "1H", "val", study_dir=tmp_path)
    # 自己构造的同值令牌不算数
    import dataclasses
    with pytest.raises(TypeError):
        Dmod.load_bars("BTC", "1H", "val", grant=dataclasses.replace(g))
    with pytest.raises(TypeError):
        Dmod.load_bars("BTC", "1H", "ref", grant=guard.Grant("ref", None, ""))


def test_grant_for_other_phase_falls_back_to_check(tmp_path, monkeypatch):
    from vx import data as Dmod
    monkeypatch.setattr(Dmod, "_load_visible", lambda sym, tf, phase, end: make_bars(sym, 300, start=SYN_START_MS, phase=phase))
    g_dev = guard.check_access("dev")
    assert g_dev.phase == "dev"
    # 令牌阶段与请求阶段不同：不跳过检查，val 照常记录
    Dmod.load_bars("BTC", "1H", "val", grant=g_dev, study_dir=tmp_path)
    assert len(guard.ACCESS_LOG.read_text(encoding="utf-8").splitlines()) == 1


def test_grant_type_checked():
    from vx import data as Dmod
    with pytest.raises(TypeError):
        Dmod.load_bars("BTC", "1H", "dev", grant="not-a-grant")


# ============================================================ 审计
def test_lookahead_strict_blocks_before_scan_and_logs(tmp_path, monkeypatch):
    fake_loaders(monkeypatch, n=600, start=SYN_START_MS)
    s = mk(tmp_path, signals=sig_peek)
    with pytest.raises(LookaheadError) as ei:
        s.run("dev")
    assert "前视审计未通过" in str(ei.value) and "warn" in str(ei.value)
    assert not (tmp_path / "reports").exists()               # 没有产生报告
    recs = [json.loads(x) for x in (tmp_path / "experiments.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 1 and recs[0]["status"] == "blocked_lookahead"
    # 被拦截的运行留痕，但没有产出结果：n_configs 计 0，不计入试验次数
    assert recs[0]["n_configs"] == 0 and recs[0]["n_trials_cum"] == 0
    assert recs[0]["planned_configs"] == 2


def test_lookahead_warn_continues_with_red_flag(tmp_path, monkeypatch):
    fake_loaders(monkeypatch, n=600, start=SYN_START_MS)
    res = mk(tmp_path, signals=sig_peek).run("dev", audit="warn")
    assert res.audit["lookahead"]["status"] == "失败"
    txt = Path(res.report_path).read_text(encoding="utf-8")
    assert "LOOKAHEAD" in txt and "**警报**（LOOKAHEAD）" in txt
    assert "失败" in txt


def test_audit_off_marks_skipped(tmp_path, monkeypatch):
    fake_loaders(monkeypatch, n=600, start=SYN_START_MS)
    res = mk(tmp_path).run("dev", audit=False)
    assert res.audit["lookahead"]["status"] == "未运行"
    txt = Path(res.report_path).read_text(encoding="utf-8")
    assert "AUDIT_SKIPPED" in txt


def test_audit_passes_on_honest_signal(tmp_path, monkeypatch):
    fake_loaders(monkeypatch, n=600, start=SYN_START_MS)
    res = mk(tmp_path).run("dev")
    assert res.audit["lookahead"]["status"] == "通过"
    assert res.audit["warmup"]["status"] in ("通过", "未运行")
    recs = [json.loads(x) for x in (tmp_path / "experiments.jsonl").read_text(encoding="utf-8").splitlines()]
    assert recs[-1]["audit"]["lookahead"] == "通过"


def test_truncated_4h_bucket_does_not_crash(tmp_path, monkeypatch):
    """数据停在 4H 桶没走完的位置（1H 根数不是 4 的倍数）：不崩溃，未完成的桶被丢弃。"""
    fake_loaders(monkeypatch, n=601, start=SYN_START_MS)

    def sig_htf(ctx, p):
        atr = ctx.atr(14)
        h4 = ctx.htf("4H")
        up = h4.c > h4.ema(20)
        return vx.Intent(long=up & (ctx.c > ctx.prev_max("h", p.n)), stop_dist=atr, atr=atr)

    res = mk(tmp_path, signals=sig_htf).run("dev", write=False)
    assert set(res.base) == {"BTC", "ETH"}


# ============================================================ 审计先于授权（val 的唯一一次机会不被审计失败浪费）
def test_val_audit_failure_does_not_spend_val(tmp_path, monkeypatch):
    """审计失败的 val 运行：在消耗授权之前就抛错，不产生 val_used.json，也不写访问日志。"""
    fake_loaders(monkeypatch, n=600, start=SYN_START_MS)
    s = mk(tmp_path, signals=sig_peek)
    with pytest.raises(LookaheadError):
        s.run("val")
    assert not (tmp_path / ".vx" / "val_used.json").exists()
    assert not guard.ACCESS_LOG.exists()
    recs = [json.loads(x) for x in (tmp_path / "experiments.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 1 and recs[0]["phase"] == "val" and recs[0]["status"] == "blocked_lookahead"
    assert recs[0]["n_trials_cum"] == 0
    # 授权仍然可用：修好之后（warn 继续）才消耗一次
    res = mk(tmp_path, signals=sig_ok).run("val", write=False)
    assert res.phase == "val"
    assert (tmp_path / ".vx" / "val_used.json").exists()


def test_val_audit_runs_on_dev_data_first(tmp_path, monkeypatch):
    calls = []
    fake_loaders(monkeypatch, calls)
    res = mk(tmp_path).run("val", write=False)
    assert res.audit["data_phase"] == "dev"
    assert res.audit["lookahead"]["coins"] == ["BTC", "ETH"]
    bars_phases = [c[2] for c in calls if c[0] == "bars"]
    assert bars_phases[:2] == ["dev", "dev"]                    # 审计的数据（每币一次）先加载


def test_val_report_says_audit_on_dev(tmp_path, monkeypatch):
    fake_loaders(monkeypatch)
    res = mk(tmp_path).run("val")
    txt = Path(res.report_path).read_text(encoding="utf-8")
    assert "审计在开发段数据上完成" in txt and "不再重复审计" in txt


def test_lookahead_coverage_lists_coins_and_params(tmp_path, monkeypatch):
    """4 个币：前视审计只覆盖前 3 个（BTC、ETH 优先）；每币 基线（32）+ 网格首尾（8）。报告写明覆盖与未覆盖。"""
    fake_loaders(monkeypatch, n=600, start=SYN_START_MS)
    s = mk(tmp_path, symbols=["ETH", "SOL", "BTC", "XRP"])
    res = s.run("dev")
    la = res.audit["lookahead"]
    assert la["coins"] == ["BTC", "ETH", "SOL"]
    assert la["unaudited"] == ["XRP"]
    assert "未覆盖：XRP" in la["coverage"]
    # 网格 n=[10,20]，基线 n=10：基线 1 组（32）+ 首尾另一组 1 组（8）；每币 2 行
    assert len(la["raw"]) == 3 * 2
    assert sorted({r["n_sig_cuts"] for r in la["raw"]}) == [8, 32]
    txt = Path(res.report_path).read_text(encoding="utf-8")
    assert "未覆盖：XRP" in txt and "n_sig_cuts=32" in txt
