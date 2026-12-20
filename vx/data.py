"""数据层：CSV -> npy 仓库、按阶段切片加载、重采样、高周期对齐下标、资金费。

约定：
- 仓库在 STORE/<SYM>/<tf>/{ts,o,h,l,c,vol}.npy + meta.json。构建时会机械转换源文件的全部行（允许），
  但不打印任何数值；硬检查失败的报错只写行号和检查项，2024-07-01 之后的行连时间戳都不显示。
- load_bars 只对可见区间做 QC 统计，并且只切片、不读取可见区间之后的 OHLCV。
- ts 为 K 线开盘时间（毫秒，UTC）。
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vx import config as cfg
from vx import guard

ARRAYS = ("ts", "o", "h", "l", "c", "vol")
FMT_VERSION = 1


class DataError(RuntimeError):
    """数据错误：说明哪个文件、第几行、哪里不对、怎么修。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dev_end() -> int:
    return guard.visible_end_ms("dev")


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    a.setflags(write=False)
    return a


# ---------------------------------------------------------------- Bars
class Bars:
    """只读的 K 线视图。数组全部 setflags(write=False)。"""

    def __init__(self, sym, tf, ts, o, h, l, c, vol, *, phase, visible_end_ms, qc):
        self.sym = sym
        self.tf = tf
        self.tf_ms = cfg.TF_MS[tf]
        self.ts = _ro(np.asarray(ts, dtype=np.int64))
        self.o = _ro(np.asarray(o, dtype=np.float64))
        self.h = _ro(np.asarray(h, dtype=np.float64))
        self.l = _ro(np.asarray(l, dtype=np.float64))
        self.c = _ro(np.asarray(c, dtype=np.float64))
        self.vol = _ro(np.asarray(vol, dtype=np.float64))
        self.n = int(self.ts.shape[0])
        self.phase = phase
        self.visible_end_ms = visible_end_ms
        self.qc = dict(qc)

    def __repr__(self):
        return f"Bars({self.sym} {self.tf} phase={self.phase} n={self.n})"

    def window(self, start_ms=None, end_ms=None) -> "Bars":
        """取 [start_ms, end_ms) 子区间；end_ms 不会超过本对象的可见上界。"""
        if self.visible_end_ms is not None and (end_ms is None or end_ms > self.visible_end_ms):
            end_ms = self.visible_end_ms
        i0 = 0 if start_ms is None else int(np.searchsorted(self.ts, start_ms, "left"))
        i1 = self.n if end_ms is None else int(np.searchsorted(self.ts, end_ms, "left"))
        i1 = max(i0, i1)
        sl = slice(i0, i1)
        qc = dict(self.qc)
        qc.update(_qc_stats(self.ts[sl], self.tf_ms))
        return Bars(self.sym, self.tf, self.ts[sl], self.o[sl], self.h[sl], self.l[sl], self.c[sl],
                    self.vol[sl], phase=self.phase, visible_end_ms=self.visible_end_ms, qc=qc)

    def as_dict(self) -> dict:
        return {"ts": self.ts, "o": self.o, "h": self.h, "l": self.l, "c": self.c, "vol": self.vol}


def _qc_stats(ts, tf_ms: int) -> dict:
    n = int(ts.shape[0])
    if n == 0:
        return {"gaps": 0, "missing_bars": 0, "first_ts": None, "last_ts": None, "n": 0}
    d = np.diff(ts)
    big = d > tf_ms
    return {
        "gaps": int(big.sum()),
        "missing_bars": int(np.sum(d[big] // tf_ms - 1)),
        "first_ts": int(ts[0]),
        "last_ts": int(ts[-1]),
        "n": n,
    }


# ---------------------------------------------------------------- 仓库构建
def _store_dir(s: str, tf: str) -> Path:
    return cfg.store_dir() / s / tf


def _meta_fresh(meta: dict, src: Path, d: Path) -> bool:
    try:
        st = os.stat(src)
    except FileNotFoundError:
        return False
    if not all((d / f"{k}.npy").exists() for k in ARRAYS):
        return False
    return (meta.get("src_abs") == str(src) and meta.get("src_size") == st.st_size
            and meta.get("src_mtime_ns") == st.st_mtime_ns and meta.get("format") == FMT_VERSION)


def _row_msg(src: Path, line: int, check: str, ts_val, fix: str) -> str:
    """报错文本。ts 在 dev 上界之后时不显示，避免泄露留出段信息。"""
    if ts_val is not None and ts_val < _dev_end():
        where = f"（ts={ts_val}）"
    else:
        where = "（该行位于 dev 上界之后，时间与数值已隐藏）"
    return f"{src} 第 {line} 行{where}：{check}。修复：{fix}"


def _read_table(src: Path, cols: dict):
    import pyarrow as pa
    import pyarrow.csv as pacsv
    try:
        with pa.input_stream(str(src)) as f:      # 自动识别 .gz
            table = pacsv.read_csv(f)
    except Exception as e:  # noqa: BLE001
        raise DataError(f"读取 {src} 失败：{e}。请确认是带表头的 CSV（或 .gz 压缩的 CSV）。") from e
    header = table.column_names
    missing = [v for k, v in cols.items() if k in ("ts", "o", "h", "l", "c", "vol") and v not in header]
    if missing:
        raise DataError(f"{src} 缺少列 {missing}（实际表头：{header}）。"
                        f"修复：在 vx/config/sources.yaml 中修正该项的 cols 映射。")
    return table


def _num(table, name: str, src: Path, as_int: bool, label: str) -> np.ndarray:
    import pyarrow as pa
    col = table.column(name)
    if col.null_count:
        idx = int(np.flatnonzero(np.asarray(col.is_null()))[0])
        raise DataError(f"{src} 第 {idx + 2} 行的 {label}（列 {name}）为空值。修复：清理源数据或删掉该行。")
    if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
        raise DataError(f"{src} 列 {name}（{label}）含非数字内容。修复：检查源文件是否有错位的表头或脏数据。")
    try:
        if as_int:
            if pa.types.is_floating(col.type):
                arr = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)
                if not np.all(arr == np.floor(arr)):
                    raise DataError(f"{src} 列 {name}（{label}）含非整数值。修复：检查 ts 单位是否为毫秒。")
                return arr.astype(np.int64)
            return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.int64)
        return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)
    except DataError:
        raise
    except Exception as e:  # noqa: BLE001
        raise DataError(f"{src} 列 {name}（{label}）无法转换为数字：{e}") from e


def _read_source(s: str, tf: str, src: Path, entry: dict) -> tuple[dict, dict]:
    """读取源 CSV，做过滤 / 排序 / 去重 / 硬检查。返回 (arrays, meta)。不打印任何数值。"""
    cols = entry["cols"]
    tf_ms = cfg.TF_MS[tf]
    t_start = time.time()
    table = _read_table(src, cols)
    n_raw = table.num_rows
    line = np.arange(2, n_raw + 2)

    ts = _num(table, cols["ts"], src, True, "开盘时间 ts")
    o = _num(table, cols["o"], src, False, "开盘价 o")
    h = _num(table, cols["h"], src, False, "最高价 h")
    l = _num(table, cols["l"], src, False, "最低价 l")
    c = _num(table, cols["c"], src, False, "收盘价 c")
    vol = _num(table, cols["vol"], src, False, "成交量 vol")

    dropped_unconfirmed = 0
    if "confirm" in cols and cols["confirm"] in table.column_names:
        conf = _num(table, cols["confirm"], src, True, "confirm")
        keep = conf == 1
        dropped_unconfirmed = int((~keep).sum())
        ts, o, h, l, c, vol, line = ts[keep], o[keep], h[keep], l[keep], c[keep], vol[keep], line[keep]

    n_inv = int(np.sum(ts[1:] < ts[:-1])) if ts.shape[0] > 1 else 0
    if n_inv:
        order = np.argsort(ts, kind="stable")
        ts, o, h, l, c, vol, line = ts[order], o[order], h[order], l[order], c[order], vol[order], line[order]

    dup = np.zeros(ts.shape[0], dtype=bool)
    dup[1:] = ts[1:] == ts[:-1]
    n_dup = int(dup.sum())
    if n_dup:
        idx = np.flatnonzero(dup)
        prev = idx - 1
        same = ((o[idx] == o[prev]) & (h[idx] == h[prev]) & (l[idx] == l[prev])
                & (c[idx] == c[prev]) & (vol[idx] == vol[prev]))
        if not same.all():
            bad = int(idx[~same][0])
            raise DataError(_row_msg(src, int(line[bad]), "与上一行 ts 相同但 OHLCV 不同（冲突重复）",
                                     int(ts[bad]),
                                     "删掉重复行中的一行，或修正源数据后重跑（store 会因 mtime 变化自动重建）"))
        keep = ~dup
        ts, o, h, l, c, vol, line = ts[keep], o[keep], h[keep], l[keep], c[keep], vol[keep], line[keep]

    checks = [
        ("含 NaN", np.isnan(o) | np.isnan(h) | np.isnan(l) | np.isnan(c) | np.isnan(vol),
         "源数据出现 NaN，请清理该行"),
        ("ts 不是该周期的整数倍", ts % tf_ms != 0, f"ts 必须对齐 {tf} 的开盘时刻（毫秒，UTC）"),
        ("l <= 0（价格必须为正）", l <= 0, "价格必须 > 0，检查数据源"),
        ("h < max(o,c)（最高价低于开收盘）", h < np.maximum(o, c), "检查最高价列是否错位"),
        ("l > min(o,c)（最低价高于开收盘）", l > np.minimum(o, c), "检查最低价列是否错位"),
        ("vol < 0", vol < 0, "成交量不能为负"),
    ]
    for name, mask, fix in checks:
        if mask.any():
            bad = int(np.flatnonzero(mask)[0])
            n_bad = int(mask.sum())
            raise DataError(_row_msg(src, int(line[bad]), f"{name}（全文件共 {n_bad} 行违反）",
                                     int(ts[bad]), fix))

    arrays = {"ts": ts, "o": o, "h": h, "l": l, "c": c, "vol": vol}
    meta = {
        "format": FMT_VERSION,
        "sym": s,
        "tf": tf,
        "tf_ms": tf_ms,
        "src_abs": str(src),
        "src_size": os.stat(src).st_size,
        "src_mtime_ns": os.stat(src).st_mtime_ns,
        "src_rows": int(n_raw),
        "rows": int(ts.shape[0]),
        "dropped_unconfirmed": dropped_unconfirmed,
        "dedup": n_dup,
        "unsorted_inversions": n_inv,
        "cols": cols,
        "built_utc": _now(),
        "build_seconds": round(time.time() - t_start, 3),
    }
    return arrays, meta


def build_store(sym, tf, force: bool = False) -> dict:
    """把源 CSV 转成 npy 仓库并返回 meta。源文件 size/mtime 未变且 force=False 时直接复用。"""
    s = cfg.short_sym(sym)
    tf = cfg.norm_tf(tf)
    entry = cfg.source_entry(s, tf)
    if entry is None:
        raise DataError(f"{s} 的 {tf} 没有登记在 vx/config/sources.yaml。"
                        f"该币已登记周期：{cfg.registered_tfs(s)}。若要新增，请在 sources.yaml 里加 path 与 cols。")
    src = Path(entry["abs_path"])
    if not src.exists():
        raise DataError(f"{s} {tf} 的源文件不存在：{src}。修复：确认路径，或在 vx/config/sources.yaml 修正 path。")
    d = _store_dir(s, tf)
    meta_p = d / "meta.json"
    if not force and meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if _meta_fresh(meta, src, d):
            return meta

    arrays, meta = _read_source(s, tf, src, entry)
    d.mkdir(parents=True, exist_ok=True)
    for k in ARRAYS:
        tmp = d / f"{k}.tmp.npy"
        np.save(tmp, arrays[k])
        os.replace(tmp, d / f"{k}.npy")
    tmp_meta = d / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_p)
    return meta


def _store_arrays(s: str, tf: str):
    """返回 (mmap 数组字典, meta, rebuilt)。仓库缺失或源文件变化时自动重建。"""
    entry = cfg.source_entry(s, tf)
    src = Path(entry["abs_path"])
    d = _store_dir(s, tf)
    meta_p = d / "meta.json"
    rebuilt = False
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        fresh = _meta_fresh(meta, src, d)
    else:
        fresh = False
    if not fresh:
        meta = build_store(s, tf, force=True)
        rebuilt = True
    arrs = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ARRAYS}
    return arrs, meta, rebuilt


# ---------------------------------------------------------------- 加载
def _load_visible(sym, tf, phase: str, end_ms) -> Bars:
    """读取 [0, end_ms) 的数据（只切片上界，不做权限检查）。上层必须已经过 guard.check_access。"""
    s = cfg.short_sym(sym)
    tf = cfg.norm_tf(tf)
    if cfg.source_entry(s, tf) is None:
        return _from_lower_tf(s, tf, phase, end_ms)
    arrs, meta, rebuilt = _store_arrays(s, tf)
    ts_m = arrs["ts"]
    k = int(ts_m.shape[0]) if end_ms is None else int(np.searchsorted(ts_m, end_ms, "left"))
    sl = slice(0, k)
    ts = ts_m[sl]
    qc = _qc_stats(np.asarray(ts), cfg.TF_MS[tf])
    o_v, h_v, l_v, c_v = arrs["o"][sl], arrs["h"][sl], arrs["l"][sl], arrs["c"][sl]
    zero = np.asarray(arrs["vol"][sl]) == 0
    flat = zero & (o_v == h_v) & (h_v == l_v) & (l_v == c_v)
    qc.update({
        "source": meta["src_abs"],
        "store": str(_store_dir(s, tf)),
        "rebuilt": rebuilt,
        "dedup": meta["dedup"],
        "dropped_unconfirmed": meta["dropped_unconfirmed"],
        # 零成交量 K 线（尤其是 o=h=l=c 的平盘）多半是源数据的填充 K 线，报告时要标注
        "zero_vol_bars": int(zero.sum()),
        "flat_zero_vol_bars": int(flat.sum()),
    })
    return Bars(s, tf, ts, arrs["o"][sl], arrs["h"][sl], arrs["l"][sl], arrs["c"][sl], arrs["vol"][sl],
                phase=phase, visible_end_ms=end_ms, qc=qc)


def _from_lower_tf(s: str, tf: str, phase: str, end_ms) -> Bars:
    tf_ms = cfg.TF_MS[tf]
    cands = [t for t in cfg.registered_tfs(s) if cfg.TF_MS[t] < tf_ms and tf_ms % cfg.TF_MS[t] == 0]
    if not cands:
        raise DataError(f"{s} 没有登记 {tf}，也没有可整除 {tf} 的更低周期可重采样。"
                        f"该币已登记周期：{cfg.registered_tfs(s)}。修复：在 sources.yaml 补登记，或换一个周期。")
    low = max(cands, key=lambda t: cfg.TF_MS[t])
    base = _load_visible(s, low, phase, end_ms)
    return resample(base, tf)


def _granted(grant, p: str) -> bool:
    """grant 是 guard.Grant 且阶段相同 → True（调用方跳过 check_access）；None 或阶段不同 → False。"""
    if grant is None:
        return False
    if not isinstance(grant, guard.Grant):
        raise TypeError("grant 必须是 guard.check_access 返回的 Grant（不能自己构造）。")
    return grant.phase == p


def load_bars(sym, tf, phase="dev", *, study_dir=None, unlock_note=None, force=False, grant=None) -> Bars:
    """加载某币某周期的 K 线。先过阶段锁，再只读取可见区间 [0, visible_end)。

    grant：run 层已经 check_access 拿到的令牌；阶段相同时跳过重复检查。"""
    p = guard.resolve_phase(phase)
    if not _granted(grant, p):
        guard.check_access(p, study_dir=study_dir, unlock_note=unlock_note, force=force)
    return _load_visible(sym, tf, p, guard.visible_end_ms(p))


# ---------------------------------------------------------------- 重采样与对齐
def _empty_bars(sym, tf, phase, end_ms, qc=None) -> Bars:
    z = np.zeros(0)
    q = {"gaps": 0, "missing_bars": 0, "first_ts": None, "last_ts": None, "n": 0}
    q.update(qc or {})
    return Bars(sym, tf, np.zeros(0, np.int64), z, z, z, z, z, phase=phase, visible_end_ms=end_ms, qc=q)


def resample(bars: Bars, tf_to) -> Bars:
    """把低周期 Bars 聚合成高周期。只保留完整的桶（桶内 K 线数 == 比例、首根对齐桶起点），不完整的一律丢弃，不报错。
    结果保证每根高周期 K 的收盘时间 <= 原数据最后一根的收盘时间。
    """
    tf_to = cfg.norm_tf(tf_to)
    to_ms = cfg.TF_MS[tf_to]
    if to_ms % bars.tf_ms != 0:
        raise DataError(f"无法把 {bars.tf} 重采样到 {tf_to}：{tf_to} 不是 {bars.tf} 的整数倍。"
                        f"修复：改用 {bars.tf} 的整数倍周期。")
    ratio = to_ms // bars.tf_ms
    if bars.n == 0:
        return _empty_bars(bars.sym, tf_to, bars.phase, bars.visible_end_ms,
                           {"source": f"resample:{bars.tf}", "resampled_from": bars.tf})

    ts = bars.ts
    bucket = ts // to_ms
    head = np.empty(bars.n, dtype=bool)
    head[0] = True
    head[1:] = bucket[1:] != bucket[:-1]
    starts = np.flatnonzero(head)
    ends = np.append(starts[1:], bars.n)
    cnt = ends - starts
    bstart = bucket[starts] * to_ms
    complete = (cnt == ratio) & (ts[starts] == bstart)
    complete &= ts[ends - 1] == bstart + to_ms - bars.tf_ms
    complete &= (bstart + to_ms) <= (int(ts[-1]) + bars.tf_ms)

    n_groups = starts.shape[0]
    dropped = ~complete
    d_head = bool(dropped[0])
    d_tail = bool(dropped[-1]) if n_groups > 1 else False
    d_mid = int(dropped.sum()) - int(d_head) - int(d_tail)

    sel = np.flatnonzero(complete)
    o = bars.o[starts][sel]
    h = np.maximum.reduceat(bars.h, starts)[sel]
    l = np.minimum.reduceat(bars.l, starts)[sel]
    c = bars.c[ends - 1][sel]
    vol = np.add.reduceat(bars.vol, starts)[sel]
    ts_out = bstart[sel]

    qc = _qc_stats(ts_out, to_ms)
    qc.update({
        "source": f"resample:{bars.tf}",
        "resampled_from": bars.tf,
        "rebuilt": bars.qc.get("rebuilt"),
        "dropped_incomplete": int(dropped.sum()),
        "dropped_head": int(d_head),
        "dropped_tail": int(d_tail),
        "dropped_mid": d_mid,
    })
    return Bars(bars.sym, tf_to, ts_out, o, h, l, c, vol,
                phase=bars.phase, visible_end_ms=bars.visible_end_ms, qc=qc)


def htf_index(ts_ltf, ltf_ms: int, ts_htf, htf_ms: int) -> np.ndarray:
    """每根低周期 K 对应的「最后一根已收盘的高周期 K」下标（-1 = 还没有）。
    判据：高周期 K 的收盘时间 <= 低周期 K 的收盘时间。
    """
    ts_ltf = np.asarray(ts_ltf, dtype=np.int64)
    ts_htf = np.asarray(ts_htf, dtype=np.int64)
    return (np.searchsorted(ts_htf + htf_ms, ts_ltf + ltf_ms, side="right") - 1).astype(np.int64)


# ---------------------------------------------------------------- 资金费
def _read_funding(s: str, entry: dict, end_ms) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow as pa
    import pyarrow.csv as pacsv
    src = Path(entry["abs_path"])
    if not src.exists():
        raise DataError(f"资金费源文件不存在：{src}。修复：确认 sources.yaml 中 {s} funding 的 path。")
    cols = entry["cols"]
    try:
        with pa.input_stream(str(src)) as f:
            table = pacsv.read_csv(f)
    except Exception as e:  # noqa: BLE001
        raise DataError(f"读取资金费文件 {src} 失败：{e}") from e
    for k in ("ts", "rate"):
        if cols[k] not in table.column_names:
            raise DataError(f"{src} 缺少列 {cols[k]}（实际表头：{table.column_names}）。修复：修正 sources.yaml。")
    ts_all = _num(table, cols["ts"], src, True, "资金费结算时刻 ts")
    keep = np.ones(ts_all.shape[0], dtype=bool) if end_ms is None else (ts_all < end_ms)
    ts = ts_all[keep]
    rate = _num(table, cols["rate"], src, False, "资金费率 rate")[keep]
    order = np.argsort(ts, kind="stable")
    ts, rate = ts[order], rate[order]
    if ts.shape[0] > 1 and np.any(ts[1:] == ts[:-1]):
        raise DataError(f"{src} 有重复的结算时刻。修复：去掉重复行。")
    return _ro(ts), _ro(rate)


def load_funding(sym, phase="dev", *, study_dir=None, unlock_note=None, force=False, grant=None):
    """返回 (ts int64[], rate float64[])，只含该阶段可见区间内的结算记录。过阶段锁（grant 规则同 load_bars）。"""
    p = guard.resolve_phase(phase)
    if not _granted(grant, p):
        guard.check_access(p, study_dir=study_dir, unlock_note=unlock_note, force=force)
    s = cfg.short_sym(sym)
    entry = cfg.source_entry(s, "funding")
    if entry is None:
        raise DataError(f"{s} 没有登记资金费（sources.yaml 中缺少 funding 项）。")
    return _read_funding(s, entry, guard.visible_end_ms(p))


def funding_rate_array(bars, fund_ts, fund_rate, *, default_rate: float = 0.0001,
                       interval_ms: int = 8 * 3600 * 1000, missing: str = "default", legacy: bool = False):
    """把结算记录映射到与 bars 对齐的 rate 数组。rate[t] != 0 表示在 ts[t] 有一次结算（语义见 SEMANTICS.md 第 1 节）。

    默认模式：结算时刻 = 区间 [ts[0], ts[-1]] 内所有 interval_ms 整数倍时刻 ∪ 真实历史里的结算时刻（含非整点）。
      每个时刻的费率 = 真实值；缺失则按 missing：'default' 用 default_rate，'zero' 用 0，'error' 报错。
      每个时刻映射到 ts >= 该时刻 的第一根 bar；同一根 bar 上的多次结算费率相加。
      注意：missing='zero' 时费率为 0 的结算在 rate 中不可见（rate != 0 判据），计数以 coverage['events'] 为准。
    legacy=True：严格复现旧引擎 fast_engine.rate_array 的取值方式：只在 ts % interval_ms == 0 的 bar 上取
      真实值或 default_rate（忽略 missing），其余 bar 为 0。
    返回 (rate float64[n], coverage dict)。
    """
    ts = np.asarray(bars.ts if hasattr(bars, "ts") else bars, dtype=np.int64)
    fts = np.asarray(fund_ts, dtype=np.int64)
    frate = np.asarray(fund_rate, dtype=np.float64)
    order = np.argsort(fts, kind="stable")
    fts, frate = fts[order], frate[order]
    n = ts.shape[0]
    rate = np.zeros(n, dtype=np.float64)
    if n == 0:
        return rate, {"events": 0, "real": 0, "real_frac": 0.0, "default_rate": float(default_rate),
                      "missing": missing, "legacy": legacy}

    if legacy:
        on = np.flatnonzero(ts % interval_ms == 0)
        tsel = ts[on]
        if fts.shape[0]:
            pos = np.searchsorted(fts, tsel)
            pc = np.minimum(pos, fts.shape[0] - 1)
            exact = (pos < fts.shape[0]) & (fts[pc] == tsel)
            vals = np.where(exact, frate[pc], float(default_rate))
        else:
            exact = np.zeros(on.shape[0], dtype=bool)
            vals = np.full(on.shape[0], float(default_rate))
        rate[on] = vals
        ev = int(on.shape[0])
        real = int(exact.sum())
        return rate, {"events": ev, "real": real, "real_frac": (real / ev) if ev else 0.0,
                      "default_rate": float(default_rate), "missing": "default", "legacy": True}

    if missing not in ("default", "zero", "error"):
        raise ValueError(f"missing 只能是 'default' / 'zero' / 'error'，收到 {missing!r}。")
    t0, t1 = int(ts[0]), int(ts[-1])
    g0 = -(-t0 // interval_ms) * interval_ms
    grid = np.arange(g0, t1 + 1, interval_ms, dtype=np.int64)
    m = (fts >= t0) & (fts <= t1)
    rts, rr = fts[m], frate[m]
    all_t = np.union1d(grid, rts).astype(np.int64)

    if rts.shape[0]:
        pos = np.searchsorted(rts, all_t)
        pc = np.minimum(pos, rts.shape[0] - 1)
        exact = (pos < rts.shape[0]) & (rts[pc] == all_t)
        vals = np.where(exact, rr[pc], np.nan)
    else:
        exact = np.zeros(all_t.shape[0], dtype=bool)
        vals = np.full(all_t.shape[0], np.nan)

    miss = ~exact
    n_miss = int(miss.sum())
    if n_miss and missing == "error":
        first = int(all_t[miss][0])
        raise DataError(
            f"资金费有 {n_miss} 次结算缺少历史费率（第一次缺失的时刻 UTC ts={first}）。"
            "missing=error：缺 funding 数据报错，不得默认 0。修复：补齐该币 funding 数据，"
            "或显式传 missing='default' 使用占位费率（须在报告中标注）。")
    if n_miss:
        vals[miss] = float(default_rate) if missing == "default" else 0.0

    idx = np.searchsorted(ts, all_t, side="left")
    np.add.at(rate, idx, vals)
    ev = int(all_t.shape[0])
    real = int(exact.sum())
    return rate, {
        "events": ev,
        "real": real,
        "real_frac": (real / ev) if ev else 0.0,
        "default_rate": float(default_rate),
        "missing": missing,
        "default_used": n_miss if missing == "default" else 0,
        "zero_used": n_miss if missing == "zero" else 0,
        "interval_ms": int(interval_ms),
        "legacy": False,
    }
