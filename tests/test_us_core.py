"""美股引擎核心测试（合成数据，不读取真实数据、不读取 holdout）。

覆盖：日历（DST、半日市）、会话重采样（边界、短末桶、不跨日）、股票池门控、阶段锁（holdout / forward 拒绝）、
价差回退、券商佣金（项目 us_costs.yaml 的精确数值）、PDT 计数、买力上限、
同时点稳定排序、前视审计抓到泄漏策略、陈旧 K 线（filled）规则与停牌后跳空、日终平仓、隔夜融券、
美股内核在关闭新功能时与加密货币内核逐笔一致。
"""
import datetime as dt
import math
from pathlib import Path

import numpy as np
import pytest

import vx
from vx import checks as _checks
from vx import kernel as CK
from vx._layout import T_EXIT_BAR, T_REASON, T_FUNDING, T_NCOL, R_SL, T_ENTRY_BAR, T_ENTRY_FILL
from vx.guard import PhaseLocked
from vx.intent import Params
from vx.us import config as ucfg
from vx.us import data as udata
from vx.us import fixture
from vx.us import guard as ugd
from vx.us import prep
from vx.us import sizing as usz
from vx.us.costs import CostModel
from vx.us.ctx import USCtx
from vx.us.exits import Exits
from vx.us.kernel import simulate_us
from vx.us.layout import (I_BORROW_CHARGES, I_FILLED_DEFER, I_EOD_EXITS, I_NINFO_US, R_EOD, INFO_NAMES_US,
                          I_ORD_FILLED, I_ORD_EXPIRED_SESSION, I_BLK_NOENTRY, I_ORD_PLACED)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp("us_fixture")
    fixture.make_fixture(d)
    return d


@pytest.fixture(scope="module")
def cal(root):
    return udata.load_calendar(root)


def _et(ms):
    from zoneinfo import ZoneInfo
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).astimezone(ZoneInfo("America/New_York"))


# ---------------------------------------------------------------- 日历
def test_calendar_dst_offsets(cal):
    td = cal["td"]
    i_w = int(np.searchsorted(td, 20160104))  # 冬令时
    i_s = int(np.searchsorted(td, 20160701))  # 夏令时
    assert _et(int(cal["open_utc"][i_w])).strftime("%H:%M") == "09:30"
    assert _et(int(cal["open_utc"][i_s])).strftime("%H:%M") == "09:30"
    assert dt.datetime.fromtimestamp(int(cal["open_utc"][i_w]) / 1000, dt.timezone.utc).strftime("%H:%M") == "14:30"
    assert dt.datetime.fromtimestamp(int(cal["open_utc"][i_s]) / 1000, dt.timezone.utc).strftime("%H:%M") == "13:30"


def test_calendar_half_day_close_13(cal):
    i = int(np.searchsorted(cal["td"], 20161125))  # 感恩节次日
    assert bool(cal["half_day"][i])
    assert _et(int(cal["close_utc"][i])).strftime("%H:%M") == "13:00"
    assert int(cal["n_rth"][i]) == 210
    j = int(np.searchsorted(cal["td"], 20160104))
    assert int(cal["n_rth"][j]) == 390 and not bool(cal["half_day"][j])


def test_calendar_no_weekend_or_holiday(cal):
    for td in cal["td"][:400]:
        d = dt.date(int(td) // 10000, (int(td) // 100) % 100, int(td) % 100)
        assert d.weekday() < 5
    assert 20160101 not in set(int(x) for x in cal["td"])


# ---------------------------------------------------------------- 会话重采样
def _bars(root, tf, sym="AAA"):
    return udata.load_bars(sym, tf, "dev", root=root)


def test_resample_5m_session_anchored_78_per_day(root):
    b = _bars(root, "5m")
    td0 = 20160104
    mask = b.td == td0
    assert int(mask.sum()) == 78
    starts = _et(int(b.ts[mask][0])).strftime("%H:%M")
    assert starts == "09:30"
    last_close = _et(int(b.close_ts[mask][-1])).strftime("%H:%M")
    assert last_close == "16:00"


def test_resample_2H_short_last_bucket_kept(root):
    b = _bars(root, "2H")
    m = b.td == 20160104
    starts = [_et(int(x)).strftime("%H:%M") for x in b.ts[m]]
    assert starts == ["09:30", "11:30", "13:30", "15:30"]
    closes = [_et(int(x)).strftime("%H:%M") for x in b.close_ts[m]]
    assert closes[-1] == "16:00" and closes[0] == "11:30"


def test_resample_half_day_uses_real_close(root):
    b = _bars(root, "30m")
    m = b.td == 20161125
    assert int(m.sum()) == 7
    assert _et(int(b.close_ts[m][-1])).strftime("%H:%M") == "13:00"


def test_resample_no_cross_day_buckets(root):
    b = _bars(root, "1H")
    # 每个桶只属于一个交易日：ts 所在日与 td 一致
    days = np.array([int(_et(int(x)).strftime("%Y%m%d")) for x in b.ts[:400]])
    assert np.array_equal(days, b.td[:400].astype(np.int64))
    assert np.all(b.close_ts > b.ts)


# ---------------------------------------------------------------- 股票池门控（按月）
def test_universe_gating_by_month(root):
    uni = udata.load_universe(root)
    bars = _bars(root, "5m", "FFF")
    rank = prep.member_rank(bars, uni)
    assert np.all(rank == 2000)  # 排名 2000 > 1500，永不入池
    b2 = _bars(root, "5m", "CCC")
    r2 = prep.member_rank(b2, uni)
    assert int(r2[-1]) == 300
    assert b2.td.max() <= 20190628  # 退市后无数据


def test_universe_month_lookup_not_listed_returns_no_rank(root):
    uni = udata.load_universe(root)
    bars = _bars(root, "5m", "DDD")
    rank = prep.member_rank(bars, uni)
    # 2018-03 之前 DDD 无数据（上市前无 K 线）；上市后排名 800
    assert int(rank[0]) == 800
    assert prep.NO_RANK not in set(int(x) for x in rank[:10])


# ---------------------------------------------------------------- 阶段锁
def test_holdout_refused_without_grant(root, tmp_path):
    with pytest.raises(PhaseLocked):
        ugd.check_access("ref", study_dir=tmp_path)
    with pytest.raises(PhaseLocked):
        ugd.check_access("fwd", study_dir=tmp_path)


def test_holdout_refused_in_load_bars_before_reading(root, tmp_path, monkeypatch):
    monkeypatch.delenv("VX_ALLOW_REF", raising=False)
    with pytest.raises(PhaseLocked):
        udata.load_bars("AAA", "5m", "ref", root=root, study_dir=tmp_path)


def test_study_run_ref_refused(root, tmp_path, monkeypatch):
    monkeypatch.delenv("VX_ALLOW_REF", raising=False)
    def sig(ctx, p):
        return vx.Intent(long=np.zeros(ctx.n, bool), stop_dist=np.ones(ctx.n))

    st = vx.Study(market="us", name="lock_test", signals=sig, hypothesis="锁定测试：不应读取 ref 数据。",
                  timeframe="5m", universe=1500, symbols=["AAA"], exits=Exits(sl_mult=[1.0], tp_R=[2.0]),
                  root=root, dir=tmp_path)
    with pytest.raises(PhaseLocked):
        st.run("ref", audit=False, write=False)
    assert not (tmp_path / "experiments.jsonl").exists()


def test_phase_bounds_from_splits():
    assert ugd.phase_td_bounds("dev") == (20160104, 20231229)
    assert ugd.phase_td_bounds("ref") == (20251201, 20261130)
    assert ugd.phase_td_bounds("fwd") == (20261201, None)
    assert ugd.visible_end_td("dev") == 20231229
    assert ugd.visible_end_td("fwd") is None


# ---------------------------------------------------------------- 价差
def test_spread_exact_lookup_and_fallback(root, cal):
    import types
    uni = udata.load_universe(root)
    spr = udata.load_spread(root)
    tab = prep.SpreadTable(spr, uni)
    # 合成 K 线（只为价差查表）：EEE 2024 年 4 月与 5 月的交易日，每日 1 根
    tds = [int(x) for x in cal["td"] if 20240401 <= int(x) <= 20240531]
    td = np.array(tds, dtype=np.int32)
    b = types.SimpleNamespace(sym="EEE", td=td, n=td.shape[0])
    rank = np.full(b.n, 1200, dtype=np.int64)
    slip = tab.per_bar_slip(b, rank)
    m_eee_2024_05 = (b.td // 100) == 202405
    m_eee_2024_04 = (b.td // 100) == 202404
    assert np.all(slip[m_eee_2024_04] > 0)
    # 缺失月份回退到同月同分档（EEE 与 DDD 同为 501-1500 档）
    assert tab.n_tier > 0
    assert np.nanmedian(slip[m_eee_2024_05]) == pytest.approx(8e-4, rel=0.2)
    # 精确月份：EEE 2024-04 的价差约 15bp，换算为每侧比例
    assert np.nanmedian(slip[m_eee_2024_04]) == pytest.approx(15e-4, rel=0.2)


# ---------------------------------------------------------------- 佣金（costs_us.yaml 精确数值）
def test_costs_yaml_exact_numbers():
    cm = CostModel(None)
    assert cm.per_share == pytest.approx(0.0050)
    assert cm.min_per_order == pytest.approx(1.00)
    assert cm.max_pct_of_value == pytest.approx(0.005)
    assert cm.clearing_per_share == pytest.approx(0.0030)
    assert cm.clearing_min == pytest.approx(0.01)
    assert cm.sec_fee_rate == pytest.approx(0.0000206)
    assert cm.finra_taf_per_share == pytest.approx(0.000195)
    assert cm.finra_taf_max == pytest.approx(9.79)
    assert cm.cat_fee_per_share == pytest.approx(0.000003)


def test_commission_min_ticket_math():
    cm = CostModel(None)
    buy = cm.order_fee(100, 50.0, sell=False)
    assert buy["total"] == pytest.approx(1.30, abs=1e-9)           # 平台 1.00（最低）+ 清算 0.30
    sell = cm.order_fee(100, 50.0, sell=True)
    assert sell["total"] == pytest.approx(1.4228, abs=1e-9)        # +SEC 0.103 + TAF 0.0195 + CAT 0.0003
    one = cm.order_fee(1, 1.0, sell=False)
    assert one["total"] == pytest.approx(0.015, abs=1e-9)          # 平台费封顶 0.5% × 1 美元 = 0.005；清算最低 0.01
    rt = cm.trade_commission(100, 50.0, 50.0, is_short=False)
    assert rt == pytest.approx(1.30 + 1.4228, abs=1e-9)


# ---------------------------------------------------------------- 仓位：PDT / 买力 / 同时点排序
def _arr(n, entry_raw, exit_raw, dist, ent_day, ext_day, is_short=False, ent_ts=None, rank=None):
    ent_ts = np.arange(n, dtype=np.int64) * 1000 if ent_ts is None else np.asarray(ent_ts, dtype=np.int64)
    return {
        "ent_ts": ent_ts, "ext_ts": ent_ts + 500,
        "ent_day": np.full(n, ent_day, np.int64), "ext_day": np.full(n, ext_day, np.int64),
        "is_short": np.full(n, is_short), "entry_raw": np.full(n, entry_raw, float),
        "exit_raw": np.full(n, exit_raw, float), "dist_raw": np.full(n, dist, float),
        "gm_ps": np.zeros(n), "slip_ps": np.zeros(n), "fund_ps": np.zeros(n),
        "overnight": np.zeros(n, bool), "rank": np.full(n, 1 if rank is None else rank, np.int64),
    }


COST_T = (0.005, 1.0, 0.005, 0.003, 0.01, 0.0000206, 0.000195, 9.79, 0.000003)


def test_pdt_blocks_fourth_day_trade_under_25k():
    # 5 笔同日进出（日内），权益 10k < 25k：5 日滚动内最多 3 笔日内交易
    arrs = _arr(5, 10.0, 10.5, 0.5, ent_day=0, ext_day=0, ent_ts=np.arange(5) * 1000)
    arrs["ext_ts"] = arrs["ent_ts"] + 1
    cfg = dict(equity=10_000.0, mode="risk", frac=0.005, max_pos=10, pdt=True, label="t")
    out = usz.run_sizing(arrs, COST_T, cfg, (4.0, 2.0, 2.0))
    assert out["skipped"]["PDT限制"] == 2
    assert out["n_taken"] == 3


def test_buying_power_cap_skips_oversized_position():
    # 名义模式 frac=5（500% 权益）→ 股数 = 50000/10 = 5000 股，名义 50k > 4× 权益 40k → 买力不足
    arrs = _arr(1, 10.0, 10.0, 0.5, ent_day=0, ext_day=1)
    cfg = dict(equity=10_000.0, mode="notional", frac=5.0, max_pos=10, pdt=False, label="bp")
    out = usz.run_sizing(arrs, COST_T, cfg, (4.0, 2.0, 2.0))
    assert out["skipped"]["买力不足"] == 1
    assert out["n_taken"] == 0


def test_same_timestamp_tie_break_is_deterministic():
    # 同一进场时刻：按 rank 再按币序号排序（与 study._finish 使用的 lexsort 一致）
    from vx.us.study import _sizing_order
    ts = np.array([5, 5, 5], dtype=np.int64)
    rank = np.array([3, 1, 1], dtype=np.int64)
    sym = np.array([0, 2, 1], dtype=np.int64)
    o = _sizing_order(ts, rank, sym)
    assert o.tolist() == [2, 1, 0]


# ---------------------------------------------------------------- 前视审计
def test_lookahead_audit_catches_future_peek(root):
    bars = _bars(root, "5m", "AAA")

    def leaky(ctx, p):
        c = ctx.c
        nxt = np.append(c[1:], c[-1])          # 偷看下一根收盘
        return vx.Intent(long=nxt > c, stop_dist=np.ones(ctx.n))

    rep = _checks.audit_lookahead(leaky, bars, Params(k=1), norm_kwargs=dict(entry="close"), n_cuts=3,
                                  n_sig_cuts=8)
    assert rep["status"] == "fail"


def test_lookahead_audit_passes_causal_strategy(root):
    bars = _bars(root, "5m", "AAA")

    def causal(ctx, p):
        return vx.Intent(long=ctx.c > np.roll(ctx.c, 1), stop_dist=np.ones(ctx.n))

    rep = _checks.audit_lookahead(causal, bars, Params(k=1), norm_kwargs=dict(entry="close"), n_cuts=3,
                                  n_sig_cuts=8)
    assert rep["status"] == "pass"


# ---------------------------------------------------------------- 陈旧 K 线（filled）与停牌
def _seq(n_sess0, n_sess1, base=100.0):
    """两个交易日的 K 线：返回 dict 与 ts。每日 n 根，全部真实，价格平稳（测试中逐根改写）。"""
    n = n_sess0 + n_sess1
    sess = np.array([0] * n_sess0 + [1] * n_sess1, dtype=np.int64)
    real = np.ones(n, dtype=np.bool_)
    O = np.full(n, base)
    H = np.full(n, base + 0.2)
    L = np.full(n, base - 0.2)
    C = np.full(n, base)
    return dict(O=O, H=H, L=L, C=C, real=real, sess=sess, slip_bar=np.zeros(n))


def test_stale_bar_does_not_trigger_stop():
    # 多头 @100，止损 99。第 2 根陈旧（filled）且 l=98 只在陈旧价上穿过止损；第 3 根真实 l=99.5 不穿
    b = _seq(6, 0)
    b["real"][2] = False
    b["L"][2] = 98.0
    b["O"][2] = b["H"][2] = b["C"][2] = 100.0
    sig = np.zeros(6, np.int8)
    sig[0] = 1
    trades, info = simulate_us(b, sig, sl=np.full(6, 1.0), cfg=dict(), entry_mode="close", end_flat=True)
    assert trades.shape[0] == 1
    assert int(trades[0, T_REASON]) != R_SL
    assert info[INFO_NAMES_US[I_FILLED_DEFER]] >= 1


def test_halt_then_gap_stop_fills_at_next_real_open():
    # 多头 @100，止损 99。30 根陈旧停牌（价格保持 100），第 31 根真实开盘 97 → 跳空穿过止损，按开盘价 97 成交
    b = _seq(40, 0)
    b["real"][1:31] = False
    b["O"][1:31] = b["H"][1:31] = b["L"][1:31] = b["C"][1:31] = 100.0
    b["O"][31] = 97.0
    b["H"][31] = 97.5
    b["L"][31] = 96.5
    b["C"][31] = 97.2
    sig = np.zeros(40, np.int8)
    sig[0] = 1
    trades, info = simulate_us(b, sig, sl=np.full(40, 1.0), cfg=dict(), entry_mode="close", end_flat=True)
    assert trades.shape[0] == 1
    assert int(trades[0, T_REASON]) == R_SL
    assert int(trades[0, T_EXIT_BAR]) == 31
    assert trades[0, 6] == pytest.approx(97.0)  # T_EXIT_FILL
    assert info[INFO_NAMES_US[I_FILLED_DEFER]] == 30


def test_flat_at_close_exits_at_last_real_bar_not_filled_minute():
    # 第一天：第 5 根真实、其后 3 根陈旧 → 日终平仓应在第 5 根（真实）收盘，而不是陈旧分钟
    b = _seq(8, 4)
    b["real"][6:8] = False
    b["O"][6:8] = b["H"][6:8] = b["L"][6:8] = b["C"][6:8] = 100.0
    b["C"][5] = 100.6
    sig = np.zeros(12, np.int8)
    sig[0] = 1
    flat_eod = np.zeros(12, np.bool_)
    flat_eod[5] = True
    trades, info = simulate_us(b, sig, sl=np.full(12, 5.0), cfg=dict(), entry_mode="close", flat_at_close=True,
                               end_flat=True)
    assert trades.shape[0] == 1
    assert int(trades[0, T_REASON]) == R_EOD
    assert int(trades[0, T_EXIT_BAR]) == 5
    assert trades[0, 6] == pytest.approx(100.6)
    assert info[INFO_NAMES_US[I_EOD_EXITS]] == 1


def test_no_entry_last_min_masks_signal(root):
    bars = udata.load_bars("AAA", "1m", "dev", root=root)
    ex = prep.execution_arrays(bars, flat_at_close=True, no_entry_last_min=15, end_flat=True,
                               slip_frac=np.zeros(bars.n), borrow_daily=0.0, next_open=False)
    ne = ex["noentry"]
    # 每个交易日最后 15 分钟（含日终平仓那根）禁止进场
    m = bars.td == 20160104
    idx = np.flatnonzero(m)
    assert ne[idx[-15:]].all()
    assert not ne[idx[-30]]


def test_end_of_data_closes_at_last_real_bar(root):
    b = _seq(6, 0)
    b["real"][5] = False
    sig = np.zeros(6, np.int8)
    sig[0] = 1
    trades, _ = simulate_us(b, sig, sl=np.full(6, 5.0), cfg=dict(), entry_mode="close", end_flat=True)
    assert trades.shape[0] == 1
    assert int(trades[0, T_EXIT_BAR]) == 4  # 最后一根真实 K 线（第 5 根是陈旧的）


def test_overnight_short_borrow_charged_once_per_session():
    b = _seq(3, 3, base=100.0)
    b["O"][3] = 101.0
    sig = np.zeros(6, np.int8)
    sig[0] = -1
    trades, info = simulate_us(b, sig, sl=np.full(6, 5.0), cfg=dict(), entry_mode="close", borrow=0.001,
                               end_flat=True)
    assert trades.shape[0] == 1
    assert info[INFO_NAMES_US[I_BORROW_CHARGES]] == 1
    # 空头跨日融券费 = 0.001 × 数量 × 新一日开盘价（数量 1 单位）
    assert trades[0, T_FUNDING] == pytest.approx(0.001 * 101.0, rel=1e-9)


# ---------------------------------------------------------------- 内核等价（关闭新功能 → 与加密货币内核逐笔一致）
def test_us_kernel_equals_crypto_kernel_with_features_off():
    rng = np.random.default_rng(1)
    n = 400
    c = 100 + np.cumsum(rng.normal(0, 0.5, n))
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.3, n))
    l = np.minimum(o, c) - np.abs(rng.normal(0, 0.3, n))
    sig = np.zeros(n, np.int8)
    sig[::9] = 1
    sig[4::11] = -1
    sl = np.full(n, 1.0)
    atr = np.full(n, 0.8)
    cfg = CK.make_cfg(tp_R=2.0, be_R=1.0, trail_start=0.5, trail_mult=1.0, time_n=20, time_minR=0.0, pt_frac=0.5,
                      pt_R=1.0)
    ts = np.arange(n) * 300000
    tr0, i0 = CK.simulate(ts, o, h, l, c, sig, sl=sl, cfg=cfg, atr=atr, entry_mode="close", fee_taker=0,
                          fee_maker=0, slip=0.0002, slip_limit=0.0, end_flat=True)
    b = dict(O=o, H=h, L=l, C=c, real=np.ones(n, bool), sess=np.zeros(n, np.int64), slip_bar=np.full(n, 0.0002))
    tr1, i1 = simulate_us(b, sig, sl=sl, cfg=cfg, atr=atr, entry_mode="close", end_flat=True)
    assert tr0.shape == tr1.shape
    assert tr0.shape[1] == T_NCOL
    assert np.array_equal(tr0, tr1)


def test_sweep_memo_matches_per_config_runs(root):
    """美股记忆化扫描（sweep_block_us）与逐配置 run_one_us 的统计逐项相等。"""
    from vx.us import sweep as usw
    from vx.us.kernel import run_one_us, trade_stats_us
    from vx.us.layout import S_NSTAT_US
    from vx._layout import ENTRY_MODES
    from vx import sweep as CS
    from vx.us.exits import Exits as UE
    rng = np.random.default_rng(3)
    n = 300
    c = 100 + np.cumsum(rng.normal(0, 0.3, n))
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.2, n))
    l = np.minimum(o, c) - np.abs(rng.normal(0, 0.2, n))
    real = rng.random(n) > 0.1
    sess = (np.arange(n) // 60).astype(np.int64)
    rcount = np.cumsum(real).astype(np.int64)
    eod = np.zeros(n, bool)
    eod[59::60] = True
    eod &= real
    noentry = eod.copy()
    slip = np.full(n, 0.0002)
    borrow = 0.0
    sig = np.zeros((2, n), np.int8)
    sig[0, ::7] = 1
    sig[1, 3::9] = -1
    sig[:, ~real] = 0
    ex = UE(sl_mult=[1.0, 2.0], tp_R=[2.0, None])
    cfgs = np.ascontiguousarray(ex.cfgs(), dtype=np.float64)
    cand_ptr, cand_idx = CS.build_candidates(sig)
    E = cfgs.shape[0]
    stats = np.zeros((2, E, S_NSTAT_US))
    mR = np.zeros((2, E, 1))
    mN = np.zeros((2, E, 1))
    sl = np.full(n, 1.0)
    lastreal = int(np.flatnonzero(real)[-1])
    nextr = np.zeros(n, np.int64)
    month_of_bar = np.zeros(n, np.int32)
    usw.sweep_block_us(o, h, l, c, sig, cand_ptr, cand_idx, np.zeros(1), sl, np.zeros(1), np.zeros(1),
                       np.zeros(1, bool), np.zeros(1, bool), real, sess, rcount, eod, noentry, slip, borrow,
                       nextr, np.int64(lastreal), np.zeros(n), month_of_bar, ENTRY_MODES["close"], np.int64(1),
                       False, np.int64(0), False, 0.0, np.int64(0), True, cfgs, 0, E, stats, mR, mN)
    for g in range(2):
        for e in range(E):
            trades = np.zeros((int(np.count_nonzero(sig[g])) + 1, T_NCOL))
            info = np.zeros(I_NINFO_US, np.int64)
            nt = run_one_us(o, h, l, c, sig[g], np.zeros(1), sl, np.zeros(1), np.zeros(1), np.zeros(1, bool),
                            np.zeros(1, bool), real, sess, rcount, eod, noentry, slip, borrow, lastreal,
                            np.int64(ENTRY_MODES["close"]), np.int64(1), False, np.int64(0), False, 0.0,
                            np.int64(0), True, cfgs[e], trades, info)
            ref = np.zeros(S_NSTAT_US)
            trade_stats_us(trades, int(nt), ref)
            assert np.array_equal(ref, stats[g, e]), (g, e)


def test_htf_visibility_uses_actual_bucket_close(root):
    """高周期 K 线只有在其实际收盘时刻（9:30 锚定的 1H 桶 = 10:30 ET）之后才可见。"""
    b = udata.load_bars("AAA", "5m", "dev", root=root)
    ctx = USCtx(b)
    h = ctx.htf("1H")
    m = b.td == 20160104
    idx = np.flatnonzero(m)
    close_et = {int(i): _et(int(b.close_ts[i])).strftime("%H:%M") for i in idx}
    i1025 = next(i for i in idx if close_et[int(i)] == "10:25")
    i1030 = next(i for i in idx if close_et[int(i)] == "10:30")
    assert int(h.index[i1025]) == -1       # 第一天 10:25 之前没有可见的 1H 桶
    assert int(h.index[i1030]) >= 0
    raw_close = _et(int(h.raw.close_ts[int(h.index[i1030])])).strftime("%H:%M")
    assert raw_close == "10:30"


def test_split_raw_factor_and_raw_price(root):
    """BBB 于 2020-08-31 做 2:1 拆股：拆股前 raw_factor = 2，之后 = 1；原始价格 = 调整价格 × raw_factor。"""
    m = udata.load_minutes("BBB", "dev", root=root)
    pre = m["td"] < 20200831
    post = m["td"] >= 20200831
    assert np.all(m["raw_factor"][pre] == 2.0)
    assert np.all(m["raw_factor"][post] == 1.0)
    raw_close = m["c"] * m["raw_factor"]
    # 拆股当日开盘前的原始价格约为拆股后的 2 倍（连续的调整价格，原始价格在拆股日减半）
    last_pre = int(np.flatnonzero(pre)[-1])
    first_post = int(np.flatnonzero(post)[0])
    assert raw_close[last_pre] == pytest.approx(2 * m["c"][last_pre])
    assert raw_close[first_post] == pytest.approx(m["c"][first_post])


# ---------------------------------------------------------------- 挂单生效交易日（收盘后下的单从下一交易日开盘起生效）
def _sess_bars(n_per, n_sess, opens=None, base=100.0):
    """n_sess 个交易日，每日 n_per 根真实 K 线。opens（长度 n）可逐根指定开盘价；H/L 为开盘 ±0.2，C = O。"""
    n = n_per * n_sess
    sess = np.repeat(np.arange(n_sess, dtype=np.int64), n_per)
    O = np.full(n, base) if opens is None else np.asarray(opens, dtype=np.float64)
    return dict(O=O, H=O + 0.2, L=O - 0.2, C=O.copy(), real=np.ones(n, np.bool_), sess=sess,
                slip_bar=np.zeros(n))


def test_1d_next_open_fills_at_next_session_open():
    # 日线（每日 1 根）：第 0 日收盘下多单，第 1 日开盘成交（修复前：挂单在第 1 日即因跨日过期，0 笔）
    b = _sess_bars(1, 4, opens=[100.0, 101.0, 102.0, 103.0])
    sig = np.array([1, 0, 0, 0], np.int8)
    trades, info = simulate_us(b, sig, sl=np.full(4, 5.0), cfg=dict(), entry_mode="next_open", end_flat=True,
                               flat_at_close=False)
    assert trades.shape[0] == 1
    assert int(trades[0, T_ENTRY_BAR]) == 1
    assert trades[0, T_ENTRY_FILL] == pytest.approx(101.0)
    assert info[INFO_NAMES_US[I_ORD_FILLED]] == 1
    assert info[INFO_NAMES_US[I_ORD_EXPIRED_SESSION]] == 0


def test_1d_limit_fills_during_next_day_only():
    # 第 0 日收盘挂多单限价 99。第 1 日未触及、第 2 日触及：生效日是第 1 日，第 2 日因跨日过期，不成交
    b = _sess_bars(1, 4)
    b["L"][1] = 99.5
    b["L"][2] = 98.0
    sig = np.array([1, 0, 0, 0], np.int8)
    px = np.array([99.0, 0.0, 0.0, 0.0])
    trades, info = simulate_us(b, sig, sl=np.full(4, 5.0), px=px, cfg=dict(), entry_mode="limit", end_flat=True,
                               flat_at_close=False)
    assert trades.shape[0] == 0
    assert info[INFO_NAMES_US[I_ORD_FILLED]] == 0
    assert info[INFO_NAMES_US[I_ORD_EXPIRED_SESSION]] == 1
    # 同样的挂单：第 1 日触及则在第 1 日成交（价 = 限价 99）
    b["L"][1] = 98.0
    trades, info = simulate_us(b, sig, sl=np.full(4, 5.0), px=px, cfg=dict(), entry_mode="limit", end_flat=True,
                               flat_at_close=False)
    assert trades.shape[0] == 1
    assert int(trades[0, T_ENTRY_BAR]) == 1
    assert trades[0, T_ENTRY_FILL] == pytest.approx(99.0)


def test_intraday_last_bar_limit_carries_to_next_morning_then_expires_at_day_end():
    # 每日 4 根；第 0 日最后一根（第 3 根）挂多单限价 99，ttl 设大，只由「交易日」规则决定有效期
    px = np.zeros(12)
    px[3] = 99.0
    sig = np.zeros(12, np.int8)
    sig[3] = 1
    # A：第 1 日第一根（第 4 根）触及 → 次日早盘成交
    b = _sess_bars(4, 3)
    b["L"][4] = 98.0
    trades, info = simulate_us(b, sig, sl=np.full(12, 5.0), px=px, cfg=dict(), entry_mode="limit", ttl=1000,
                               end_flat=True, flat_at_close=False)
    assert trades.shape[0] == 1
    assert int(trades[0, T_ENTRY_BAR]) == 4
    assert info[INFO_NAMES_US[I_ORD_FILLED]] == 1
    # B：第 1 日不触及；第 2 日第一根（第 8 根）触及 → 第 2 日已过期，不成交
    b = _sess_bars(4, 3)
    b["L"][4:8] = 99.5
    b["L"][8] = 98.0
    trades, info = simulate_us(b, sig, sl=np.full(12, 5.0), px=px, cfg=dict(), entry_mode="limit", ttl=1000,
                               end_flat=True, flat_at_close=False)
    assert trades.shape[0] == 0
    assert info[INFO_NAMES_US[I_ORD_EXPIRED_SESSION]] == 1


def test_intraday_last_bar_next_open_fills_next_morning_open():
    b = _sess_bars(4, 2, opens=[100, 100, 100, 100, 101, 101, 101, 101])
    sig = np.zeros(8, np.int8)
    sig[3] = 1
    trades, _ = simulate_us(b, sig, sl=np.full(8, 5.0), cfg=dict(), entry_mode="next_open", end_flat=True,
                            flat_at_close=False)
    assert trades.shape[0] == 1
    assert int(trades[0, T_ENTRY_BAR]) == 4
    assert trades[0, T_ENTRY_FILL] == pytest.approx(101.0)


def test_next_open_skips_stale_bars_at_next_session_start():
    # 第 1 日第一根是陈旧 K 线：挂单在第 1 日第一根真实 K 线（第 5 根）成交，价为该根开盘
    b = _sess_bars(4, 2, opens=[100, 100, 100, 100, 101, 102, 102, 102])
    b["real"][4] = False
    sig = np.zeros(8, np.int8)
    sig[3] = 1
    trades, _ = simulate_us(b, sig, sl=np.full(8, 5.0), cfg=dict(), entry_mode="next_open", end_flat=True,
                            flat_at_close=False)
    assert trades.shape[0] == 1
    assert int(trades[0, T_ENTRY_BAR]) == 5
    assert trades[0, T_ENTRY_FILL] == pytest.approx(102.0)


def test_flat_at_close_last_bar_entry_still_blocked_and_intraday_unchanged():
    # flat_at_close=True：第 0 日最后一根的信号被日终规则拦下，挂单不产生（与修复前相同）
    b = _sess_bars(4, 2)
    b["L"][4] = 98.0
    px = np.zeros(8)
    px[3] = 99.0
    sig = np.zeros(8, np.int8)
    sig[3] = 1
    trades, info = simulate_us(b, sig, sl=np.full(8, 5.0), px=px, cfg=dict(), entry_mode="limit", ttl=1000,
                               end_flat=True, flat_at_close=True)
    assert trades.shape[0] == 0
    assert info[INFO_NAMES_US[I_ORD_PLACED]] == 0
    assert info[INFO_NAMES_US[I_BLK_NOENTRY]] == 1
    # 日内（非最后一根）的挂单：第 1 根信号，第 2 根成交（与修复前相同）
    sig = np.zeros(8, np.int8)
    sig[1] = 1
    px = np.zeros(8)
    px[1] = 99.0
    b["L"][2] = 98.0
    trades, info = simulate_us(b, sig, sl=np.full(8, 5.0), px=px, cfg=dict(), entry_mode="limit", ttl=1000,
                               end_flat=True, flat_at_close=True)
    assert trades.shape[0] == 1
    assert int(trades[0, T_ENTRY_BAR]) == 2


def test_sweep_memo_next_open_matches_kernel_across_sessions():
    """记忆化的次开盘路径（nextr 跨交易日）与逐配置内核逐项相等；含陈旧 K 线与日界。"""
    from types import SimpleNamespace
    from vx import sweep as CS
    from vx.us import sweep as usw
    from vx.us.kernel import run_one_us, trade_stats_us
    from vx.us.layout import S_NSTAT_US
    from vx._layout import ENTRY_MODES
    from vx.us.exits import Exits as UE
    rng = np.random.default_rng(11)
    n = 260
    sess = (np.arange(n) // 13).astype(np.int64)
    c = 100 + np.cumsum(rng.normal(0, 0.3, n))
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.2, n))
    l = np.minimum(o, c) - np.abs(rng.normal(0, 0.2, n))
    real = rng.random(n) > 0.1
    ts = np.arange(n, dtype=np.int64) * 300_000
    bars = SimpleNamespace(n=n, real=real, sess=sess, close_ts=ts + 300_000, ts=ts)
    ex_arr = prep.execution_arrays(bars, flat_at_close=False, no_entry_last_min=None, end_flat=True,
                                   slip_frac=np.full(n, 0.0002), borrow_daily=0.0, next_open=True)
    rcount, noentry, nextr = ex_arr["rcount"], ex_arr["noentry"], ex_arr["nextr"]
    lastreal = ex_arr["lastreal"]
    eod = ex_arr["eod"]
    slip = ex_arr["slip_bar"]
    sig = np.zeros((2, n), np.int8)
    sig[0, ::5] = 1
    sig[1, 2::7] = -1
    sig[:, ~real] = 0
    ex = UE(sl_mult=[1.0, 2.0], tp_R=[2.0, None], flat_at_close=False)
    cfgs = np.ascontiguousarray(ex.cfgs(), dtype=np.float64)
    cand_ptr, cand_idx = CS.build_candidates(sig)
    E = cfgs.shape[0]
    stats = np.zeros((2, E, S_NSTAT_US))
    mR = np.zeros((2, E, 1))
    mN = np.zeros((2, E, 1))
    sl = np.full(n, 1.0)
    month_of_bar = np.zeros(n, np.int32)
    usw.sweep_block_us(o, h, l, c, sig, cand_ptr, cand_idx, np.zeros(1), sl, np.zeros(1), np.zeros(1),
                       np.zeros(1, bool), np.zeros(1, bool), real, sess, rcount, eod, noentry, slip, 0.0,
                       nextr, np.int64(lastreal), np.zeros(n), month_of_bar, ENTRY_MODES["next_open"], np.int64(1),
                       False, np.int64(0), False, 0.0, np.int64(0), True, cfgs, 0, E, stats, mR, mN)
    assert stats[..., 0].sum() > 0
    for g in range(2):
        for e in range(E):
            trades = np.zeros((int(np.count_nonzero(sig[g])) + 1, T_NCOL))
            info = np.zeros(I_NINFO_US, np.int64)
            nt = run_one_us(o, h, l, c, sig[g], np.zeros(1), sl, np.zeros(1), np.zeros(1), np.zeros(1, bool),
                            np.zeros(1, bool), real, sess, rcount, eod, noentry, slip, 0.0, lastreal,
                            np.int64(ENTRY_MODES["next_open"]), np.int64(1), False, np.int64(0), False, 0.0,
                            np.int64(0), True, cfgs[e], trades, info)
            ref = np.zeros(S_NSTAT_US)
            trade_stats_us(trades, int(nt), ref)
            assert np.array_equal(ref, stats[g, e]), (g, e)


def test_safe_cagr_short_span_and_overflow():
    # 不足 0.25 年：年化没有意义 → NaN；极短区间 ratio**(1/years) 溢出 → inf（不抛异常）
    from vx.us.sizing import _safe_cagr
    assert math.isnan(_safe_cagr(1.5, 0.1))
    assert math.isnan(_safe_cagr(0.0, 2.0))
    assert _safe_cagr(2.0, 1.0) == pytest.approx(1.0)
    assert _safe_cagr(1e300, 0.25) == float("inf")   # 1e300 ** 4 超出浮点范围
