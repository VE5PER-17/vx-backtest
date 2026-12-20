"""随机进场对照组：回答“这个策略比随机进场好吗”。

做法（每个币分别做，种子固定）：
1. 取基线 Intent 的信号根（>= warm），统计每个月的信号根数和全段的做多比例 p。
2. 每个月放同样多的随机信号，方向按 p 独立随机抽取，位置随机放在“该方向所需的数组都有效”的根上
   （止损距离 / 止损价在正确一侧、委托价在正确一侧；基线在该方向设了止盈时止盈也必须有效；且 >= warm、不是最后一根）。
3. 止损、止盈、委托价、信号平仓、结构位、出场配置、成本全部沿用基线，走同一个撮合内核。
重复 n 次，得到随机进场的 mean R 分布；报告基线在其中的百分位。

注意：方向不能按月保留。基线某个月多做多，往往是因为这个月价格后来涨了；把“这个月做多”挪到同月更早的根上
就等于提前知道了方向（前视）。所以只按月保留信号密度，方向只保留全段比例。

候选根不足（例如止损价 / 止盈 / 委托价只在信号根上有定义，包括用 (多, 空) 元组给出的字段——元组按信号方向合并，
非信号根为 NaN）时跳过并写明原因：这种策略无法这样构造对照。合并比较只用没跳过的币（基线也只合并这些币）。
随机组是对照，不是候选，不计入试验次数。
"""
from __future__ import annotations

import numpy as np

from vx._layout import E_LIMIT, E_STOP, TP_ABS, TP_DIST, T_GROSS_MID, T_ENTRY_FILL, T_R

MIN_CAND_RATIO = 3.0          # 候选根数至少是需要放置的信号数的 3 倍，否则视为无法随机化


def candidates(nm, c, warm: int, side: int, entry_mode: int, sl_mult: float, need_tp: bool = False) -> np.ndarray:
    """方向 side 上可以放随机信号的根（bool[n]）。need_tp：基线在该方向的信号根上设了止盈，
    则随机根也必须有有效止盈（否则对照的出场与基线不同）。"""
    n = c.shape[0]
    ok = np.zeros(n, dtype=bool)
    ok[warm:n - 1] = True
    with np.errstate(invalid="ignore"):
        if nm.sl_abs:
            ok &= np.isfinite(nm.sl) & (side * (c - nm.sl) > 0)
        else:
            d = sl_mult * nm.sl
            ok &= np.isfinite(d) & (d > 0)
        if entry_mode in (E_LIMIT, E_STOP):
            px = nm.px
            ok &= np.isfinite(px)
            ok &= (side * (c - px) > 0) if entry_mode == E_LIMIT else (side * (px - c) > 0)
        if nm.tp is not None and nm.tp_mode in (TP_ABS, TP_DIST):
            tp = nm.tp
            fin = np.isfinite(tp)
            good = (side * (tp - c) > 0) if nm.tp_mode == TP_ABS else (tp > 0)
            ok &= (fin & good) if need_tp else (~fin | good)   # 基线不设止盈的方向：NaN 允许
    return ok


def random_signals(nm, c, month_of_bar, warm: int, entry_mode: int, sl_mult: float, rng) -> np.ndarray | None:
    """一组随机信号（int8[n]）；候选不足返回 None。每月信号数 = 基线该月信号数；方向按全段做多比例独立抽。"""
    sig = np.asarray(nm.sig)
    n = sig.shape[0]
    out = np.zeros(n, dtype=np.int8)
    idx = np.flatnonzero(sig != 0)
    idx = idx[idx >= warm]
    if idx.size == 0:
        return out
    p_long = float((sig[idx] > 0).mean())
    has_tp = nm.tp is not None and nm.tp_mode in (TP_ABS, TP_DIST)
    need_tp = {side: bool(has_tp and np.isfinite(np.asarray(nm.tp)[idx[sig[idx] == side]]).any()) for side in (1, -1)}
    cand = {side: np.flatnonzero(candidates(nm, c, warm, side, entry_mode, sl_mult, need_tp[side])) for side in (1, -1)}
    need_side = {1: p_long * idx.size, -1: (1 - p_long) * idx.size}
    for side in (1, -1):
        if need_side[side] > 0 and cand[side].size < MIN_CAND_RATIO * need_side[side]:
            return None
    need = np.bincount(month_of_bar[idx], minlength=int(month_of_bar.max()) + 1)
    mo = {side: month_of_bar[cand[side]] for side in (1, -1)}
    for m in np.flatnonzero(need):
        sides = np.where(rng.random(int(need[m])) < p_long, 1, -1)
        for side in (1, -1):
            k = int((sides == side).sum())
            if k == 0:
                continue
            pool = cand[side][mo[side] == m]
            pool = pool[out[pool] == 0]
            if pool.size < k:                       # 这个月候选不够：用全段候选补齐（很少发生）
                pool = cand[side][out[cand[side]] == 0]
            out[rng.choice(pool, size=min(k, pool.size), replace=False)] = side
    return out


def run_control(sym_inputs, *, n_draws: int, entry_mode: int, sl_mult: float, seed: int = 0, workers: int = 4) -> dict:
    """sym_inputs：[{"sym", "nm", "c", "month_of_bar", "warm", "simulate": sig -> trades}]。

    返回 {"n_draws", "per_symbol": {sym: {"mean_R": [..], "gross_bp": [..], "n": [..]} 或 {"skipped": 原因}},
          "pooled_mean_R": [..]}（各次抽样的合并 mean R，只含没跳过的币）。"""
    from concurrent.futures import ThreadPoolExecutor

    per = {}
    pooled_sum = np.zeros(n_draws)
    pooled_n = np.zeros(n_draws)
    for k, d in enumerate(sym_inputs):
        rng = np.random.default_rng([seed, k])
        sigs = []
        for _ in range(n_draws):
            s = random_signals(d["nm"], d["c"], d["month_of_bar"], d["warm"], entry_mode, sl_mult, rng)
            if s is None:
                sigs = None
                break
            sigs.append(s)
        if sigs is None:
            per[d["sym"]] = {"skipped": "候选根不足（止损 / 委托价 / 止盈只在少数根上有效），无法构造随机进场对照"}
            continue
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            trades = list(ex.map(d["simulate"], sigs))
        mR, gbp, nn = [], [], []
        for j, tr in enumerate(trades):
            n = tr.shape[0]
            nn.append(n)
            mR.append(float(tr[:, T_R].mean()) if n else float("nan"))
            gbp.append(float((tr[:, T_GROSS_MID] / tr[:, T_ENTRY_FILL]).mean() * 1e4) if n else float("nan"))
            pooled_sum[j] += float(tr[:, T_R].sum())
            pooled_n[j] += n
        per[d["sym"]] = {"mean_R": mR, "gross_bp": gbp, "n": nn}
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = np.where(pooled_n > 0, pooled_sum / np.where(pooled_n > 0, pooled_n, 1), np.nan)
    return {"n_draws": int(n_draws), "per_symbol": per, "pooled_mean_R": pooled.tolist(),
            "any": any("skipped" not in v for v in per.values())}


def summarize(ctrl: dict, base_mean: dict, base_pooled: float, base_gross: dict) -> dict:
    """把抽样结果和基线放在一起：基线百分位（随机组 mean R <= 基线的比例）、随机组 p50 / p95。"""
    def pct(vals, x):
        v = np.asarray(vals, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0 or not np.isfinite(x):
            return None
        return {"base_pct": float((v <= x).mean()), "p50": float(np.percentile(v, 50)),
                "p95": float(np.percentile(v, 95)), "n_valid": int(v.size)}

    out = {"n_draws": ctrl["n_draws"], "per_symbol": {}, "pooled": None}
    for sym, d in ctrl["per_symbol"].items():
        if "skipped" in d:
            out["per_symbol"][sym] = {"skipped": d["skipped"]}
            continue
        row = pct(d["mean_R"], base_mean.get(sym, float("nan"))) or {}
        g = np.asarray(d["gross_bp"], dtype=float)
        row["gross_bp_p50"] = float(np.nanmedian(g)) if np.isfinite(g).any() else float("nan")
        row["base_gross_bp"] = base_gross.get(sym, float("nan"))
        row["n_med"] = float(np.median(d["n"]))
        out["per_symbol"][sym] = row
    if ctrl.get("any"):
        out["pooled"] = pct(ctrl["pooled_mean_R"], base_pooled)
    return out

