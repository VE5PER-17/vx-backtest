"""策略的两类审计：前视审计（截断重算）与预热审计（起点平移）。

两个函数都不因「审计不通过」而抛异常，而是返回 dict（status 为 pass / fail / skipped），
由上层决定是否抛 LookaheadError / WarmupError。策略函数自身抛出的异常会被包装后继续抛出：
CutRunError（是 LookaheadError 的子类）说明是在「截断到第 k 根」的重算里出的错。
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

from vx import config as _cfg
from vx.ctx import Ctx
from vx.intent import normalize


class LookaheadError(RuntimeError):
    """前视审计不通过。"""


class WarmupError(RuntimeError):
    """预热审计不通过。"""


class CutRunError(LookaheadError):
    """策略在「截断到第 k 根」的重算里抛出异常（常见于越界访问未来位置）。"""


REL_TOL = 1e-9          # 前视审计：浮点相对误差阈值
LOCAL_LAG = 50          # 前视审计：不一致只出现在截断点前 <= 这么多根，算「局部」（future_bars）
MANY_BARS = 10          # 前视审计：单个截断点上不一致根数 >= 这个值，算「遍布」（full_sample）
SIG_FRAC_TOL = 1e-3     # 预热审计：信号类字段不一致比例阈值
REL_Q99_TOL = 1e-3      # 预热审计：浮点字段相对误差 99 分位阈值
MIN_SHIFT = 200         # 预热审计：平移量下限
PAD = 500               # 预热审计：平移后剩余长度的额外余量

_HINT_FUTURE = ("用了未来 {m} 根数据。常见原因：shift(-m)、np.roll 负向、居中的滚动窗口、"
                "摆动点在未确认时就使用。改法：用 ctx.shift(x, +m) 或 ctx.pivot_high/low（已对齐到确认时刻）")
_HINT_FULL = ("用了全样本统计量（整段的分位数/均值/标准差/最大最小值/归一化）。"
              "改法：用 ctx.rolling_* 或只用到当根为止的数据")
_HINT_HTF = "用了未收盘的高周期 K 线。改法：用 ctx.htf(tf)，它只暴露已收盘的高周期 K"
_HINT_OTHER = ("无法归入已知的前视类型。请对照 fields 里的 first_bad_utc 与 max_lag，逐段检查策略代码；"
               "必要时用 bars.window 手动截断复现。")


def _utc(ts_ms) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _htf_ms_list(tf_ms: int) -> list:
    """比本周期大、且是本周期整数倍的常见高周期（毫秒）。"""
    return sorted({v for v in _cfg.TF_MS.values() if v > tf_ms and v % tf_ms == 0})


def _on_htf_boundary(ts_ms: int, tf_ms: int) -> bool:
    """这根 K 线的收盘时间是否落在某个常见高周期的边界上（即高周期桶恰好走完）。"""
    close = int(ts_ms) + tf_ms
    return any(close % h == 0 for h in _htf_ms_list(tf_ms))


def _pick_cuts(bars, n_cuts: int, seed: int) -> list:
    """截断点：n_cuts 个随机点（后 80% 区间）+ 固定的 n-2 + 一个不落在高周期边界上的点。"""
    n = bars.n
    lo = int(math.ceil(0.2 * n))
    pool = np.arange(lo, n - 2)
    rng = np.random.default_rng(seed)
    if pool.size:
        rand = rng.choice(pool, size=min(n_cuts, pool.size), replace=False)
    else:
        rand = np.array([], dtype=np.int64)
    nb = None
    for k in rng.permutation(pool):
        if not _on_htf_boundary(bars.ts[k], bars.tf_ms):
            nb = int(k)
            break
    if nb is None:
        nb = max(0, n - 3)
    return sorted({int(k) for k in rand} | {n - 2, nb})


def _ctx_for(bars):
    """与 bars 同类的策略上下文：美股 K 线声明了 ctx_class（USCtx），加密货币仍用 Ctx。"""
    cls = getattr(bars, "ctx_class", None)
    return Ctx(bars) if cls is None else cls(bars)


def _cmp(a: np.ndarray, b: np.ndarray):
    """逐元素比较两个同形数组。

    返回 (不一致掩码 bool[m], 统计用误差 float[m])。
    规则：bool / 整数必须相等；浮点的 NaN 位置必须相同，其余相对误差 <= REL_TOL。
    一侧 NaN 或 inf 时统计用误差记为 inf。
    """
    if a.dtype == np.bool_ or a.dtype.kind in "iu":
        bad = a != b
        return bad, np.where(bad, np.inf, 0.0)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        eq = (a == b) | (np.isnan(a) & np.isnan(b))
        rel = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
    rel = np.where(eq, 0.0, rel)
    bad = ~(eq | (rel <= REL_TOL))
    stat = np.where(np.isnan(rel), np.inf, rel)
    return bad, stat


def _q99(vals: np.ndarray) -> float:
    """99 分位（取不插值的上分位，避免 inf 参与插值产生 NaN）。"""
    if vals.size == 0:
        return 0.0
    s = np.sort(vals)
    idx = min(s.size - 1, int(math.ceil(0.99 * s.size)) - 1)
    return float(s[idx])


# ---------------------------------------------------------------- 前视审计
def _htf_partial_ok(bars, bad_cuts: list) -> bool:
    """判断不一致是否符合「用了未收盘的高周期桶」。

    只看「至少 2 根不一致」的截断点（单根不一致，典型 shift(-1) 或单根摆动点偏差，不作证据）。
    对每个这样的截断点：存在一个未走完的高周期桶，其第一根恰好是最早的不一致根。
    要求有效截断点至少 1 个，且满足的占有效截断点的 3/4 以上。
    """
    ts = bars.ts
    hs = _htf_ms_list(bars.tf_ms)
    informative = [r for r in bad_cuts if r["count"] >= 2]
    if not informative:
        return False
    sat = 0
    for row in informative:
        k = row["k"]
        for h in hs:
            if (int(ts[k]) + bars.tf_ms) % h == 0:
                continue
            bstart = (int(ts[k]) // h) * h
            if int(ts[row["first"]]) == bstart:
                sat += 1
                break
    return sat >= 1 and sat * 4 >= 3 * len(informative)


def _classify(bars, bad_cuts: list, max_lag: int) -> str:
    if not bad_cuts:
        return "other"
    if _htf_partial_ok(bars, bad_cuts):
        return "htf_partial"
    if max_lag <= LOCAL_LAG:
        return "future_bars"
    many = sum(1 for r in bad_cuts if r["count"] >= MANY_BARS)
    if many * 2 >= len(bad_cuts):
        return "full_sample"
    return "other"


DAY_MS = 86_400_000
SIG_FIELDS = ("sig", "xl", "xs")       # 加密点有效性只看信号类字段
DENSE_MIN_VALID = 8                    # 有效加密点少于这个数，把窗口加倍重试一次
DENSE_EXIT_FRAC = 0.25                 # 加密点中出场信号根的比例（默认 48 中取 12）
DENSE_BASE_WARM = 2000                 # 加密窗口的回看下限（根）


def _check_int(name, v, lo):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < lo:
        raise ValueError(f"{name} 必须是 >= {lo} 的整数，收到 {v!r}。")
    return int(v)


def _dense_candidates(full, n_sig: int, seed: int) -> list:
    """加密截断点：从全量结果里抽取进场信号根（sig != 0）与出场信号根（xl/xs 为真），各自随机抽样。

    默认 n_sig=48：出场约 12 个、进场约 36 个；出场不足时由进场补足；可复现（由 seed 决定）。
    """
    entry = np.flatnonzero(full.sig != 0)
    exits = np.flatnonzero(full.xl | full.xs) if full.use_x else np.zeros(0, dtype=np.int64)
    if getattr(full, "lvl_mode", 0):
        # 结构位：新出现 / 变化的位所在的根也算「出场类」加密点（稀疏泄露常出现在这些根上）
        chg = np.zeros(full.sig.shape[0], dtype=bool)
        for a in (full.lvl_l, full.lvl_s):
            fin = ~np.isnan(a)
            prev = np.concatenate(([np.nan], a[:-1]))
            chg |= fin & ~(a == prev)
        exits = np.union1d(exits, np.flatnonzero(chg))
    exit_quota = min(int(round(n_sig * DENSE_EXIT_FRAC)), int(exits.size))
    entry_quota = n_sig - exit_quota
    rng = np.random.default_rng(seed + 7919)
    pick_e = entry if entry.size <= entry_quota else rng.choice(entry, entry_quota, replace=False)
    pick_x = exits if exits.size <= exit_quota else rng.choice(exits, exit_quota, replace=False)
    return sorted({int(k) for k in pick_e} | {int(k) for k in pick_x})


def _day_start(ts, s0: int, k: int, session_starts=None):
    """从 s0 起第一根日界的下标，且不晚于 k；没有则返回 None。
    日界：加密货币为 UTC 0 点（ts % 1D == 0）；美股等会话数据由 session_starts（bool 数组，True = 会话第一根）给出。"""
    if s0 > k:
        return None
    if session_starts is not None:
        idx = np.flatnonzero(np.asarray(session_starts[s0: k + 1]))
    else:
        idx = np.flatnonzero(np.asarray(ts[s0: k + 1]) % DAY_MS == 0)
    return None if idx.size == 0 else int(s0 + idx[0])


def _same_at(a, b) -> bool:
    fa, fb = float(a), float(b)
    return fa == fb or (math.isnan(fa) and math.isnan(fb))


def _dense_one(signals, bars, params, nk, ff, k: int, W: int, F: int):
    """单个加密点 k。短窗口 A=[s..k]（截到第 k 根）与 B=[s..k+F]（多给 F 根未来），左端 s 相同。

    A 与 B 左端相同，预热效应完全一样，二者在 [s..k] 上的任何差异都只能来自未来数据。
    有效性：B 在第 k 根复现了全量的信号字段（sig/xl/xs）。无效点返回 None，不计入。
    """
    s = _day_start(bars.ts, max(0, k - W), k, getattr(bars, "session_starts", None))
    if s is None:
        return None
    e = min(k + F, bars.n - 1)
    A = bars.window(int(bars.ts[s]), int(bars.ts[k]) + 1)
    B = bars.window(int(bars.ts[s]), int(bars.ts[e]) + 1)
    if A.n != k - s + 1 or B.n != e - s + 1:
        raise RuntimeError(f"内部错误：加密窗口长度不符（A={A.n}，B={B.n}）。")
    try:
        ca = _ctx_for(A)
        na = normalize(signals(ca, params), ca, **nk)
        cb = _ctx_for(B)
        nb = normalize(signals(cb, params), cb, **nk)
    except Exception as ex:  # noqa: BLE001 - 原样包装后继续抛出
        raise CutRunError(
            f"策略在「信号根加密检查」的截断窗口（第 {s} 至第 {k} 根，并多给未来 {e - k} 根）重算时抛出 "
            f"{type(ex).__name__}：{ex}。这通常说明策略在访问未来位置，请检查下标与 shift 用法。") from ex
    fa = na.fields()
    fb = nb.fields()
    kk = k - s
    for name in SIG_FIELDS:
        if name in ff and name in fb and not _same_at(ff[name][k], fb[name][kk]):
            return None                     # 短窗口没能复现全量在第 k 根的信号：无效，不计入
    if set(fa) != set(fb):
        return {"s": s, "schema": True}
    per = {}
    for name in fa:
        per[name] = _cmp(fa[name], fb[name][: kk + 1])
    return {"s": s, "schema": False, "per": per}


def _run_dense(signals, bars, params, nk, ff, cands, warm: int, window, F: int, scale: float):
    base = window if window is not None else max(3 * int(warm), DENSE_BASE_WARM)
    return [(k, _dense_one(signals, bars, params, nk, ff, int(k), min(int(k), int(base * scale)), F)) for k in cands]


def _count_valid(res) -> int:
    return sum(1 for _, r in res if r is not None)


def audit_lookahead(signals, bars, params, *, norm_kwargs=None, n_cuts=6, seed=0,
                    n_sig_cuts=48, window=None, future=200, full=None, full_warm=None) -> dict:
    """前视审计：全前缀截断 + 信号根加密截断。

    1. 全前缀截断（n_cuts 个随机点 + n-2 + 一个不落在高周期边界上的点）：截到第 k 根重算，比较 [0..k]。
       负责抓全样本统计量类的泄露（会让几乎所有前缀都不一致）。
    2. 信号根加密截断（n_sig_cuts 个）：从全量结果里抽取 sig != 0 的根与 xl/xs 为真的根，
       对每个点用两个短窗口比较（见 _dense_one）。负责抓「只在信号根上偷看一根未来」这类稀疏泄露。
       窗口左端对齐到 UTC 日界，回看 W = min(k, max(3×全量 warm, 2000))（有效点少于 8 个时加倍重试一次），
       右侧多给 future 根未来（到数据末尾为止）。
    任何一个有效点不一致即 fail。诊断沿用 future_bars / full_sample / htf_partial / other 的分类。
    full / full_warm：调用方已在同一份 bars 上算好的全量 NormIntent 与 ctx.warm（省一次全量重算）。
    full_warm 可以偏大（多个参数共用一个 Ctx 时是各参数的最大值），只会让加密窗口的回看更长。
    """
    nk = dict(norm_kwargs or {})
    n_cuts = _check_int("n_cuts", n_cuts, 1)
    n_sig_cuts = _check_int("n_sig_cuts", n_sig_cuts, 0)
    future = _check_int("future", future, 0)
    if window is not None:
        window = _check_int("window", window, 1)
    n = bars.n
    if n < 100:
        raise ValueError(f"前视审计至少需要 100 根 K 线，当前 {n} 根。修复：使用更长的数据区间。")

    if full is None:
        full_ctx = _ctx_for(bars)
        full = normalize(signals(full_ctx, params), full_ctx, **nk)
        full_warm = full_ctx.warm
    elif full_warm is None:
        raise ValueError("给了 full 就必须同时给 full_warm（全量计算时 ctx.warm 的值）。")
    ff = full.fields()
    names = list(ff)
    cuts = _pick_cuts(bars, n_cuts, int(seed))

    bad_union = {name: np.zeros(n, dtype=bool) for name in names}
    field_max_lag = {name: 0 for name in names}
    rows: list = []          # 每个有不一致的截断点：k、最早不一致下标、lag、不一致根数
    max_rel = 0.0

    def _extra(n_valid=0, n_bad=0, dense_k=()):
        return {"n_sig_cuts": int(n_valid), "sig_cut_bad": int(n_bad), "sig_cuts": list(dense_k)}

    # ---- 1. 全前缀截断
    def _prefix(k):
        sub = bars.window(None, int(bars.ts[k]) + 1)
        if sub.n != k + 1:
            raise RuntimeError(f"内部错误：截断到第 {k} 根时得到 {sub.n} 根，应为 {k + 1} 根。")
        try:
            cctx = _ctx_for(sub)
            return normalize(signals(cctx, params), cctx, **nk).fields()
        except Exception as e:  # noqa: BLE001 - 原样包装后继续抛出
            raise CutRunError(
                f"策略在「截断到第 {k} 根」（只给前 {k + 1} 根数据）重算时抛出 {type(e).__name__}：{e}。"
                f"这通常说明策略在访问未来位置（如越界的 c[t+1]、未来的下标），也可能是策略本身有 bug。"
                f"请检查策略里的下标与 shift 用法。") from e

    for k in cuts:
        cf = _prefix(k)
        if set(cf) != set(ff):
            return {
                "status": "fail", "kind": "other",
                "hint": "截断前后策略返回的字段集合不同（某个字段只在部分情况下出现）。"
                        "请让 Intent 的各字段在任何数据下都存在（不需要时给全 False / NaN 数组）。",
                "detail": f"截断到第 {k} 根时字段为 {sorted(cf)}，全量为 {sorted(ff)}。",
                "n_cuts": len(cuts), "cuts": cuts, "fields": {}, "max_rel_err": 0.0, **_extra(),
            }
        cut_bad = np.zeros(k + 1, dtype=bool)
        for name in names:
            bad, stat = _cmp(ff[name][: k + 1], cf[name])
            fin = stat[np.isfinite(stat)]
            if fin.size:
                max_rel = max(max_rel, float(fin.max()))
            if bad.any():
                idx = np.flatnonzero(bad)
                bad_union[name][idx] = True
                field_max_lag[name] = max(field_max_lag[name], k - int(idx[0]))
                cut_bad |= bad
        if cut_bad.any():
            first = int(np.flatnonzero(cut_bad)[0])
            rows.append({"k": k, "first": first, "lag": k - first, "count": int(cut_bad.sum())})

    # ---- 2. 信号根加密截断
    dense_k: list = []
    dense_note = ""
    n_valid = 0
    n_bad = 0
    schema_dense = False
    if n_sig_cuts > 0:
        dense_k = _dense_candidates(full, n_sig_cuts, int(seed))
        if not dense_k:
            dense_note = "没有信号（进场与出场信号全为空），无法做信号根加密检查。"
        else:
            dres = _run_dense(signals, bars, params, nk, ff, dense_k, full_warm, window, future, 1.0)
            nv = _count_valid(dres)
            if nv < DENSE_MIN_VALID:
                dres2 = _run_dense(signals, bars, params, nk, ff, dense_k, full_warm, window, future, 2.0)
                if _count_valid(dres2) > nv:
                    dres = dres2
            for k, r in dres:
                if r is None:
                    continue
                n_valid += 1
                if r["schema"]:
                    schema_dense = True
                    continue
                s = r["s"]
                row_bad = np.zeros(k - s + 1, dtype=bool)
                for name, (bad, stat) in r["per"].items():
                    fin = stat[np.isfinite(stat)]
                    if fin.size:
                        max_rel = max(max_rel, float(fin.max()))
                    if bad.any():
                        idx = np.flatnonzero(bad)
                        bad_union[name][s + idx] = True
                        field_max_lag[name] = max(field_max_lag[name], k - (s + int(idx[0])))
                        row_bad |= bad
                if row_bad.any():
                    n_bad += 1
                    first = s + int(np.flatnonzero(row_bad)[0])
                    rows.append({"k": k, "first": first, "lag": k - first, "count": int(row_bad.sum())})

    extra = _extra(n_valid, n_bad, dense_k)
    fields_out = {}
    for name in names:
        idx = np.flatnonzero(bad_union[name])
        fields_out[name] = {
            "n_bad": int(idx.size),
            "first_bad_utc": _utc(bars.ts[idx[0]]) if idx.size else None,
            "max_lag": int(field_max_lag[name]),
        }
    dense_text = (f"另对 {len(dense_k)} 个信号/出场根做加密检查（有效 {n_valid} 个，窗口左端对齐 UTC 日界，"
                  f"未来多给 {future} 根）。") if dense_k else dense_note

    if schema_dense:
        return {
            "status": "fail", "kind": "other",
            "hint": "信号根加密检查中，短窗口与全量的字段集合不同。请让 Intent 的字段结构与数据无关。",
            "detail": "加密截断点上策略返回的字段集合与全量不同。" + dense_text,
            "n_cuts": len(cuts), "cuts": cuts, "fields": fields_out, "max_rel_err": float(max_rel), **extra,
        }

    if not rows:
        return {
            "status": "pass", "kind": None, "hint": "",
            "detail": (f"检查了 {len(cuts)} 个全前缀截断点（k={cuts}），每个比较 {len(names)} 个字段"
                       f"（{', '.join(names)}），[0..k] 的输出全部与全量计算一致。" + dense_text +
                       f"最大相对误差 {max_rel:.2e}（阈值 {REL_TOL:g}）。"),
            "n_cuts": len(cuts), "cuts": cuts, "fields": fields_out, "max_rel_err": float(max_rel), **extra,
        }

    max_lag = max(r["lag"] for r in rows)
    kind = _classify(bars, rows, max_lag)
    hint = {
        "future_bars": _HINT_FUTURE.format(m=max(1, max_lag)),
        "full_sample": _HINT_FULL,
        "htf_partial": _HINT_HTF,
        "other": _HINT_OTHER,
    }[kind]
    all_bad = np.zeros(n, dtype=bool)
    for name in names:
        all_bad |= bad_union[name]
    first_all = int(np.flatnonzero(all_bad)[0])
    bad_fields = [nm for nm in names if fields_out[nm]["n_bad"]]
    detail = (f"在 {len(cuts)} 个全前缀截断点和 {len(dense_k)} 个加密点（有效 {n_valid}）上发现输出不一致，"
              f"涉及字段 {bad_fields}，不一致的 K 线共 {int(all_bad.sum())} 根（其中加密信号根不一致 {n_bad} 个）。"
              f"最早一处在 {_utc(bars.ts[first_all])}，离所在截断点最远 {max_lag} 根。判定为 {kind}。")
    return {
        "status": "fail", "kind": kind, "hint": hint, "detail": detail,
        "n_cuts": len(cuts), "cuts": cuts, "fields": fields_out, "max_rel_err": float(max_rel), **extra,
    }


# ---------------------------------------------------------------- 预热审计
def audit_warmup(signals, bars, params, warm, *, norm_kwargs=None, full=None) -> dict:
    """起点平移法的预热审计。

    从更晚的起点 m 重算：第 m + warm 根之后的输出应与原始计算一致。
    信号类字段（bool/int）不一致比例 <= 0.1% 且浮点字段相对误差 99 分位 <= 1e-3 -> pass。
    """
    nk = dict(norm_kwargs or {})
    if isinstance(warm, bool) or not isinstance(warm, (int, np.integer)) or warm < 0:
        raise ValueError(f"warm 必须是 >= 0 的整数，收到 {warm!r}。")
    warm = int(warm)
    n = bars.n
    m = min(max(warm, MIN_SHIFT), n // 5)
    if m < 1 or (n - m) <= 2 * warm + PAD:
        return {
            "status": "skipped",
            "detail": (f"数据太短，无法做起点平移审计：n={n}，平移量 m={m}，要求平移后剩余长度 "
                       f"> 2×warm+{PAD}={2 * warm + PAD}，实际剩余 {n - m}。"
                       f"修复：用更长的数据区间，或确认 warm 声明是否过大。"),
            "hint": "", "warm_declared": warm, "warm_needed": None,
            "sig_mismatch": 0, "sig_mismatch_frac": 0.0, "max_rel_err": 0.0, "shift": m,
        }

    if full is None:                       # 调用方可传入同一份 bars 上已算好的全量结果（结果相同，省一次重算）
        full_ctx = _ctx_for(bars)
        full = normalize(signals(full_ctx, params), full_ctx, **nk)
    sub = bars.window(int(bars.ts[m]), None)
    if sub.n != n - m:
        raise RuntimeError(f"内部错误：平移 {m} 根后得到 {sub.n} 根，应为 {n - m} 根。")
    try:
        sctx = _ctx_for(sub)
        sh = normalize(signals(sctx, params), sctx, **nk)
    except Exception as e:  # noqa: BLE001
        raise WarmupError(f"策略在「起点平移 {m} 根」的重算中抛出 {type(e).__name__}：{e}。"
                          f"请检查策略是否假设了从第 0 根开始的数据。") from e

    ff = full.fields()
    sf = sh.fields()
    if set(ff) != set(sf):
        return {
            "status": "fail", "detail": f"平移前后字段集合不同：{sorted(ff)} vs {sorted(sf)}。",
            "hint": "策略返回的字段应与起点无关；请让各字段在任何起点下都存在。",
            "warm_declared": warm, "warm_needed": None, "sig_mismatch": 0,
            "sig_mismatch_frac": 0.0, "max_rel_err": float("inf"), "shift": m,
        }

    start_full = m + warm
    start_sh = warm
    cmp_len = n - m - warm
    exceed = np.zeros(cmp_len, dtype=bool)     # 任一字段在该根超差
    sig_like_bad = np.zeros(cmp_len, dtype=bool)
    float_stats = []
    for name in ff:
        a = ff[name][start_full:]
        b = sf[name][start_sh:]
        bad, stat = _cmp(a, b)
        if a.dtype == np.bool_ or a.dtype.kind in "iu":
            sig_like_bad |= bad
            exceed |= bad
        else:
            float_stats.append(stat)
            exceed |= stat > REL_Q99_TOL

    sig_bad = int(sig_like_bad.sum())
    sig_frac = sig_bad / cmp_len
    pooled = np.concatenate(float_stats) if float_stats else np.zeros(0)
    q99 = _q99(pooled)
    max_rel = float(pooled.max()) if pooled.size else 0.0
    last = np.flatnonzero(exceed)
    warm_needed = int(warm + last[-1] + 1) if last.size else None

    passed = sig_frac <= SIG_FRAC_TOL and q99 <= REL_Q99_TOL
    stat_text = (f"信号类字段不一致 {sig_bad} 根（{sig_frac:.3%}，阈值 {SIG_FRAC_TOL:.1%}）；"
                 f"浮点字段相对误差 99 分位 {q99:.2e}、最大 {max_rel:.2e}（阈值 {REL_Q99_TOL:g}）。")
    if passed:
        return {
            "status": "pass",
            "detail": (f"平移 {m} 根起点重算（声明 warm={warm}），比较原始第 {start_full} 根起的 {cmp_len} 根："
                       f"{stat_text}预热足够。"),
            "hint": "", "warm_declared": warm, "warm_needed": warm_needed,
            "sig_mismatch": sig_bad, "sig_mismatch_frac": float(sig_frac),
            "max_rel_err": max_rel, "rel_err_q99": q99, "shift": m,
        }
    return {
        "status": "fail",
        "detail": (f"平移 {m} 根起点重算（声明 warm={warm}），比较原始第 {start_full} 根起的 {cmp_len} 根："
                   f"{stat_text}预热不足。"),
        "hint": (f"预热不足：当前 warm={warm}，但指标要到第 {warm_needed} 根才收敛。"
                 f"改法：用 ctx 的指标（会自动登记预热），或在策略里调用 ctx.need({warm_needed}, \"原因\")。"),
        "warm_declared": warm, "warm_needed": warm_needed,
        "sig_mismatch": sig_bad, "sig_mismatch_frac": float(sig_frac),
        "max_rel_err": max_rel, "rel_err_q99": q99, "shift": m,
    }
