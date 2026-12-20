"""阶段锁与数据层测试。注意：本文件不加载 ref / fwd 数据；dev 段之后的价格不计算、不打印。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from vx import config as cfg
from vx import data as D
from vx import guard
from vx.data import Bars, DataError, funding_rate_array, htf_index, load_bars, load_funding, resample

CUT = 1719792000000          # 2024-07-01 00:00 UTC，dev 上界
H1 = 3_600_000
H4 = 4 * H1


# ---------------------------------------------------------------- 通用 fixture
@pytest.fixture
def tmp_log(tmp_path, monkeypatch):
    log = tmp_path / "access_log.jsonl"
    monkeypatch.setattr(guard, "ACCESS_LOG", log)
    monkeypatch.delenv("VX_ALLOW_REF", raising=False)
    return log


@pytest.fixture
def tmp_store(tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setattr(cfg, "STORE", store)
    return store


def _patch_sources(monkeypatch, entries: dict):
    """entries: {短名: {周期: {path, cols}}}，只替换测试用的临时源，不动真实登记。"""
    base = cfg.load_sources()
    merged = {k: dict(v) for k, v in base.items()}
    for s, d in entries.items():
        merged[s] = {**merged.get(s, {}), **d}
    monkeypatch.setattr(cfg, "load_sources", lambda: merged)


def _write_csv(path: Path, rows, header="ts,o,h,l,c,vol,confirm"):
    lines = [header] + [",".join(str(x) for x in r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _bar_rows(start_ms, n, tf_ms=H1, price=100.0, confirm=True):
    rows = []
    for i in range(n):
        t = start_ms + i * tf_ms
        p = price + 0.01 * i
        rows.append((t, p, p + 0.5, p - 0.5, p + 0.2, 10 + i, 1 if confirm else 1))
    return rows


def _mk(ts, price=100.0, tf="1H", sym="TST", phase="dev", end=None):
    ts = np.asarray(ts, dtype=np.int64)
    n = ts.shape[0]
    p = price + 0.01 * np.arange(n)
    return Bars(sym, tf, ts, p, p + 0.5, p - 0.5, p + 0.2, np.full(n, 10.0),
                phase=phase, visible_end_ms=end, qc={})


# ================================================================ guard
def test_dev_always_allowed(tmp_log):
    guard.check_access("dev")
    guard.check_access("discovery")
    assert guard.resolve_phase("holdout") == "ref"
    assert guard.resolve_phase("forward") == "fwd"
    assert guard.visible_end_ms("dev") == CUT


def test_unknown_phase_lists_valid_names():
    with pytest.raises(ValueError) as ei:
        guard.resolve_phase("train")
    assert "合法取值" in str(ei.value) and "dev" in str(ei.value)


def test_val_only_once_per_study(tmp_path, tmp_log):
    guard.check_access("val", study_dir=tmp_path)
    flag = tmp_path / ".vx" / "val_used.json"
    assert flag.exists()
    with pytest.raises(guard.PhaseLocked) as ei:
        guard.check_access("val", study_dir=tmp_path)
    assert "每个研究只跑一次" in str(ei.value) and "force=True" in str(ei.value)
    guard.check_access("val", study_dir=tmp_path, force=True)      # 允许，但会记入日志
    import json
    recs = json.loads(flag.read_text(encoding="utf-8"))
    assert len(recs) == 2 and recs[1]["forced"] is True
    assert len(tmp_log.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_val_requires_study_dir(tmp_log):
    with pytest.raises(guard.PhaseLocked):
        guard.check_access("val")


def test_ref_locked_without_env(tmp_path, tmp_log):
    with pytest.raises(guard.PhaseLocked) as ei:
        guard.check_access("ref", study_dir=tmp_path, unlock_note="研究者原话：运行 holdout")
    msg = str(ei.value)
    assert "VX_ALLOW_REF=1" in msg and "运行 holdout" in msg
    assert not (tmp_path / ".vx" / "ref_used.json").exists()


def test_ref_locked_with_short_note(tmp_path, tmp_log, monkeypatch):
    monkeypatch.setenv("VX_ALLOW_REF", "1")
    with pytest.raises(guard.PhaseLocked) as ei:
        guard.check_access("ref", study_dir=tmp_path, unlock_note="跑 REF")   # 5 字符
    assert "不足 8 个字符" in str(ei.value)


def test_ref_locked_without_study_dir(tmp_log, monkeypatch):
    monkeypatch.setenv("VX_ALLOW_REF", "1")
    with pytest.raises(guard.PhaseLocked):
        guard.check_access("ref", unlock_note="研究者说：运行 holdout")


def test_ref_unlock_records_then_blocks_second_run(tmp_path, tmp_log, monkeypatch):
    monkeypatch.setenv("VX_ALLOW_REF", "1")
    note = "研究者原话：运行 holdout"
    guard.check_access("ref", study_dir=tmp_path, unlock_note=note)
    assert (tmp_path / ".vx" / "ref_used.json").exists()
    with pytest.raises(guard.PhaseLocked):
        guard.check_access("holdout", study_dir=tmp_path, unlock_note=note)
    guard.check_access("ref", study_dir=tmp_path, unlock_note=note, force=True)


def test_fwd_has_same_lock(tmp_path, tmp_log):
    with pytest.raises(guard.PhaseLocked):
        guard.check_access("fwd", study_dir=tmp_path, unlock_note="研究者原话：运行 forward")


# ================================================================ config
def test_norm_helpers():
    assert cfg.norm_sym("BTC") == "BTC-USDT-SWAP"
    assert cfg.norm_sym("BTC-USDT-SWAP") == "BTC-USDT-SWAP"
    assert cfg.short_sym("ETH-USDT-SWAP") == "ETH"
    assert cfg.norm_tf("4h") == "4H" and cfg.norm_tf("1d") == "1D"
    with pytest.raises(ValueError):
        cfg.norm_tf("7m")


def test_cost_for_uses_short_name_and_default():
    assert cfg.cost_for("BTC-USDT-SWAP")["slip"] == pytest.approx(0.0002)
    assert cfg.cost_for("XRP")["slip"] == pytest.approx(0.0010)
    c = cfg.cost_for("ETH", profile="legacy_validation")
    assert c["fee_taker"] == pytest.approx(0.0005) and c["status"] == "legacy"
    assert cfg.cost_for("ETH")["status"] == "placeholder_unverified"


# ================================================================ data: 合成数据
def test_bars_are_read_only():
    b = _mk(np.arange(5) * H1)
    with pytest.raises(ValueError):
        b.c[0] = 1.0


def test_load_bars_slices_before_cut_on_synthetic_file(tmp_path, tmp_store, tmp_log, monkeypatch):
    """合成 CSV 跨过 2024-07-01：dev 只能读到切点之前。"""
    start = CUT - 20 * H1
    src = _write_csv(tmp_path / "tst_1h.csv", _bar_rows(start, 60))        # 跨过切点 40 根之后
    _patch_sources(monkeypatch, {"TSTX": {"1H": {"path": str(src),
                                                  "cols": {"ts": "ts", "o": "o", "h": "h", "l": "l",
                                                           "c": "c", "vol": "vol", "confirm": "confirm"}}}})
    b = load_bars("TSTX", "1H", "dev")
    assert b.n == 20
    assert int(b.ts.max()) < CUT
    assert b.qc["gaps"] == 0 and b.qc["rebuilt"] is True
    assert load_bars("TSTX", "1H", "dev").qc["rebuilt"] is False       # 第二次命中仓库
    # 源文件变化（size 改变）后自动重建
    _write_csv(src, _bar_rows(start, 60) + [(start + 60 * H1, 100, 100.5, 99.5, 100.2, 1, 1)])
    assert load_bars("TSTX", "1H", "dev").qc["rebuilt"] is True


def test_val_slice_on_synthetic_file_and_once_per_study(tmp_path, tmp_store, tmp_log, monkeypatch):
    """val 切片路径：用合成数据（时间跨过 2025-12-01），只切上界；同一研究第二次加载 val 被拒。"""
    end_val = 1764547200000                                   # 2025-12-01 00:00 UTC
    start = end_val - 5 * H1
    src = _write_csv(tmp_path / "synv.csv", _bar_rows(start, 9))   # 5 根在 val 内，4 根在 val 之后
    _patch_sources(monkeypatch, {"TSTV": {"1H": {"path": str(src),
                                                  "cols": {"ts": "ts", "o": "o", "h": "h", "l": "l",
                                                           "c": "c", "vol": "vol", "confirm": "confirm"}}}})
    study = tmp_path / "study"
    b = load_bars("TSTV", "1H", "val", study_dir=study)
    assert b.n == 5 and int(b.ts.max()) < end_val and b.phase == "val"
    assert (study / ".vx" / "val_used.json").exists()
    with pytest.raises(guard.PhaseLocked):
        load_bars("TSTV", "1H", "val", study_dir=study)


def test_unconfirmed_last_bar_dropped(tmp_path, tmp_store, monkeypatch):
    rows = _bar_rows(1_600_000_000_000 // H1 * H1, 5)
    t_last = rows[-1][0]
    rows[-1] = (t_last, 100, 100.5, 99.5, 100.2, 5, 0)                  # confirm=0：未走完
    src = _write_csv(tmp_path / "unc.csv", rows)
    _patch_sources(monkeypatch, {"TSTU": {"1H": {"path": str(src),
                                                  "cols": {"ts": "ts", "o": "o", "h": "h", "l": "l",
                                                           "c": "c", "vol": "vol", "confirm": "confirm"}}}})
    m = D.build_store("TSTU", "1H")
    assert m["rows"] == 4 and m["dropped_unconfirmed"] == 1 and m["src_rows"] == 5


def test_unsorted_and_duplicate_rows_are_fixed(tmp_path, tmp_store, monkeypatch):
    base = 1_600_000_000_000 // H1 * H1
    rows = _bar_rows(base, 6)
    shuffled = [rows[3], rows[0], rows[5], rows[1], rows[1], rows[4], rows[2]]   # 乱序 + 完全重复一行
    src = _write_csv(tmp_path / "unsorted.csv", shuffled)
    _patch_sources(monkeypatch, {"TSTS": {"1H": {"path": str(src),
                                                  "cols": {"ts": "ts", "o": "o", "h": "h", "l": "l",
                                                           "c": "c", "vol": "vol", "confirm": "confirm"}}}})
    m = D.build_store("TSTS", "1H")
    assert m["dedup"] == 1 and m["unsorted_inversions"] > 0 and m["rows"] == 6
    arrs = np.load(tmp_store / "TSTS" / "1H" / "ts.npy")
    assert np.all(np.diff(arrs) == H1)


def test_bad_ohlc_raises_with_line_number(tmp_path, tmp_store, monkeypatch):
    base = 1_600_000_000_000 // H1 * H1
    rows = _bar_rows(base, 4)
    t, o, h, l, c, v, k = rows[2]
    rows[2] = (t, o, o - 5, l, c, v, k)                                  # h < max(o,c)
    src = _write_csv(tmp_path / "bad.csv", rows)
    _patch_sources(monkeypatch, {"TSTB": {"1H": {"path": str(src),
                                                  "cols": {"ts": "ts", "o": "o", "h": "h", "l": "l",
                                                           "c": "c", "vol": "vol", "confirm": "confirm"}}}})
    with pytest.raises(DataError) as ei:
        D.build_store("TSTB", "1H", force=True)
    msg = str(ei.value)
    assert "第 4 行" in msg and "修复" in msg


def test_resample_drops_partial_buckets_without_error():
    base = 1_672_531_200_000                  # 2023-01-01 00:00 UTC，4H 对齐
    ts = base + np.arange(10) * H1           # 10 根 1H：2 根完整 4H + 2 根未走完的 4H
    b = _mk(ts)
    r = resample(b, "4H")
    assert r.n == 2 and int(r.ts[-1]) == base + H4
    assert r.qc["dropped_tail"] == 1
    assert r.tf == "4H" and r.phase == b.phase


def test_resample_drops_bucket_with_middle_gap():
    base = 1_672_531_200_000
    ts = np.delete(base + np.arange(12) * H1, 5)      # 3 个 4H 桶，第二个桶缺 1 根
    r = resample(_mk(ts), "4H")
    assert r.n == 2
    assert list(r.ts) == [base, base + 2 * H4]
    assert r.qc["dropped_mid"] == 1


def test_resample_rejects_non_multiple():
    base = 1_672_531_200_000
    with pytest.raises(DataError):
        resample(_mk(base + np.arange(10) * H4, tf="4H"), "6H")     # 6H 不是 4H 的整数倍


def test_htf_index_semantics():
    ts1 = np.arange(0, 24) * H1
    ts4 = np.arange(0, 6) * H4
    j = htf_index(ts1, H1, ts4, H4)
    for t in range(len(ts1)):
        close1 = ts1[t] + H1
        jj = j[t]
        if jj >= 0:
            assert ts4[jj] + H4 <= close1
        if jj + 1 < len(ts4):
            assert ts4[jj + 1] + H4 > close1
    assert j[0] == -1 and j[3] == 0 and j[4] == 0 and j[7] == 1


# ================================================================ 资金费
def _synthetic_bars(tf_ms, n, start=1_672_531_200_000):
    return _mk(start + np.arange(n) * tf_ms, tf=_tf_name(tf_ms))


def _tf_name(tf_ms):
    for k, v in cfg.TF_MS.items():
        if v == tf_ms:
            return k
    raise KeyError(tf_ms)


@pytest.mark.parametrize("tf_ms,n", [(60_000, 60 * 24 * 10), (H1, 24 * 10), (H4, 6 * 10), (24 * H1, 10)])
def test_funding_default_mode_events_once(tf_ms, n):
    b = _synthetic_bars(tf_ms, n)
    start, end = int(b.ts[0]), int(b.ts[-1])
    grid = [t for t in range(-(-start // (8 * H1)) * 8 * H1, end + 1, 8 * H1)]
    # 结算：真实值只覆盖一部分；另放一个非整点的真实结算
    real_ts = [grid[0], grid[3]] + [start + 5 * H1 + 17 * 60_000]
    fts = np.array(sorted(real_ts), dtype=np.int64)
    frate = np.array([0.0002 if t == grid[0] else 0.0003 for t in fts])
    rate, cov = funding_rate_array(b, fts, frate, default_rate=0.0001, missing="default")
    events = len(set(grid) | set(real_ts))
    assert cov["events"] == events
    assert cov["real"] == 3 and cov["default_used"] == events - 3
    # 每个结算时刻计入恰好一次：总费率 = 真实值之和 + 默认值 × 缺失次数
    assert float(rate.sum()) == pytest.approx(0.0002 + 0.0003 + 0.0003 + 0.0001 * (events - 3))
    if tf_ms < 4 * H1:
        # 1m / 1H：结算时刻与 bar 一一对应（off-grid 那次不与整点结算落在同一根 bar 上）
        assert int(np.sum(rate != 0)) == events
    # 真实值确实被用到（整点结算映射到 ts >= 结算时刻 的第一根 bar）
    assert rate[int(np.searchsorted(b.ts, grid[0], "left"))] >= 0.0002


@pytest.mark.parametrize("tf_ms,n", [(60_000, 60 * 24 * 10), (H1, 24 * 10), (H4, 6 * 10), (24 * H1, 10)])
def test_funding_on_grid_only_counted_once(tf_ms, n):
    """只有整点结算时：1m / 1H / 4H 每次结算恰好让一根 bar 的 rate 非零；1D 每根 bar 上 3 次结算，只检查总和。"""
    b = _synthetic_bars(tf_ms, n)
    start, end = int(b.ts[0]), int(b.ts[-1])
    grid = np.arange(start, end + 1, 8 * H1, dtype=np.int64)
    fts = grid[::2]                                  # 一半真实、一半默认
    frate = np.full(fts.shape[0], 0.0002)
    rate, cov = funding_rate_array(b, fts, frate, default_rate=0.0001, missing="default")
    assert cov["events"] == grid.shape[0] and cov["real"] == fts.shape[0]
    assert float(rate.sum()) == pytest.approx(0.0002 * fts.shape[0] + 0.0001 * (grid.shape[0] - fts.shape[0]))
    if tf_ms < 24 * H1:
        assert int(np.count_nonzero(rate)) == grid.shape[0]


def test_funding_missing_error_raises():
    b = _synthetic_bars(H1, 48)
    fts = np.array([], dtype=np.int64)
    with pytest.raises(DataError) as ei:
        funding_rate_array(b, fts, np.array([]), missing="error")
    assert "不得默认 0" in str(ei.value)


def test_load_funding_dev_respects_cut():
    ts, rate = load_funding("ETH", "dev")
    assert ts.shape[0] == rate.shape[0]
    assert ts.shape[0] == 0 or int(ts.max()) < CUT
