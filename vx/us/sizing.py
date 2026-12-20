"""仓位与组合模拟：在汇总的逐笔成交上（按时间顺序、允许同时持仓）计算权益、股数、买力、PDT 与佣金。

输入是 R 口径的逐笔成交（撮合已含价差与隔夜融券）；这里只做：
- 股数：整数股。风险法 qty = floor(权益 × 风险比例 / 止损距离(原始价))；名义法 qty = floor(权益 × 比例 / 进场原始价)。
- 并发上限 max_concurrent；买力上限：日内 4×（权益 ≥ 25k）否则 2×；隔夜 2×（按已占用名义金额）。
- PDT：权益 < 25k 时，滚动 5 个交易日内日内交易（开平同日）不超过 3 次；超过则跳过并计数。
- 佣金：按 costs_us.yaml（vx/us/costs.py），用原始价格 × 整数股数，逐单计算（进场一单 + 出场一单）。
- 能放入的交易才成交；放不下（股数为 0、并发满、买力不足、PDT）计入对应的跳过原因。
- 权益只在平仓时实现（不计未实现盈亏，报告注明）。

同一分钟的多个信号：调用方已按 (进场时刻, 流动性排名, 币序号) 排序，本模块按输入顺序处理，结果确定。
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from numba import njit

SKIP_NAMES = ("未跳过", "股数为0", "并发已满", "买力不足", "PDT限制")
SKIP_SIZE0, SKIP_SLOT, SKIP_BP, SKIP_PDT = 1, 2, 3, 4


@njit(cache=True, nogil=True)
def _fee(q, px, sell, per, minord, maxpct, clr, clrmin, sec, taf, tafmax, cat):
    value = q * px
    plat = min(max(per * q, minord), maxpct * value)
    clear = max(clr * q, clrmin)
    if sell:
        s_ = sec * value
        t_ = min(taf * q, tafmax)
        c_ = cat * q
    else:
        s_ = 0.0
        t_ = 0.0
        c_ = 0.0
    return plat + clear + s_ + t_ + c_


@njit(cache=True, nogil=True)
def size_trades(ent_ts, ext_ts, ent_day, ext_day, is_short, entry_raw, exit_raw, dist_raw, gm_ps, slip_ps,
                fund_ps, overnight, init_eq, mode, frac, max_pos, pdt_on, pdt_equity, pdt_limit, pdt_window,
                bp_hi, bp_lo, bp_over, cost):
    """cost = (per_share, min_per_order, max_pct, clear_ps, clear_min, sec_rate, taf_ps, taf_max, cat_ps)。
    返回 qty(int64)、net(USD，已扣佣金；未成交为 0)、comm、gm/sp/bo（毛盈亏、价差、融券，USD）、skip(int8)。"""
    N = ent_ts.shape[0]
    qty = np.zeros(N, np.int64)
    net = np.zeros(N)
    comm = np.zeros(N)
    gmu = np.zeros(N)
    spu = np.zeros(N)
    bou = np.zeros(N)
    skip = np.zeros(N, np.int8)
    notional = np.zeros(N)
    act = np.empty(max(max_pos, 1), np.int64)
    n_act = 0
    eq = init_eq
    open_not = 0.0
    dt_days = np.empty(N, np.int64)
    n_dt = 0
    per, minord, maxpct, clr, clrmin, sec, taf, tafmax, cat = cost[0], cost[1], cost[2], cost[3], cost[4], \
        cost[5], cost[6], cost[7], cost[8]

    for i in range(N):
        # 实现所有在本笔开仓之前（含同时刻）已平仓的交易，按平仓时刻排序
        while n_act > 0:
            best = -1
            bt = 0
            for k in range(n_act):
                j = act[k]
                if ext_ts[j] <= ent_ts[i]:
                    if best < 0 or ext_ts[j] < bt:
                        best = k
                        bt = ext_ts[j]
            if best < 0:
                break
            j = act[best]
            eq += net[j]
            open_not -= notional[j]
            act[best] = act[n_act - 1]
            n_act -= 1

        dist = dist_raw[i]
        px = entry_raw[i]
        if mode == 0:
            q = math.floor(eq * frac / dist) if dist > 0.0 else 0.0
        else:
            q = math.floor(eq * frac / px) if px > 0.0 else 0.0
        if not (q >= 1.0):
            skip[i] = SKIP_SIZE0
            continue
        if n_act >= max_pos:
            skip[i] = SKIP_SLOT
            continue
        nt_ = q * px
        if overnight[i]:
            bp = bp_over
        else:
            bp = bp_hi if eq >= 25000.0 else bp_lo
        if open_not + nt_ > bp * eq:
            skip[i] = SKIP_BP
            continue
        day_trade = ent_day[i] == ext_day[i]
        if pdt_on and eq < pdt_equity and day_trade:
            cnt = 0
            lo = ent_day[i] - pdt_window + 1
            for m in range(n_dt):
                if dt_days[m] >= lo:
                    cnt += 1
            if cnt >= pdt_limit:
                skip[i] = SKIP_PDT
                continue

        qi = np.int64(q)
        xpx = exit_raw[i]
        short = is_short[i]
        cm = _fee(q, px, short, per, minord, maxpct, clr, clrmin, sec, taf, tafmax, cat) + \
            _fee(q, xpx, not short, per, minord, maxpct, clr, clrmin, sec, taf, tafmax, cat)
        gm = q * gm_ps[i]
        sp = q * slip_ps[i]
        bo = q * fund_ps[i]
        qty[i] = qi
        comm[i] = cm
        gmu[i] = gm
        spu[i] = sp
        bou[i] = bo
        net[i] = gm - sp - bo - cm
        notional[i] = nt_
        act[n_act] = i
        n_act += 1
        open_not += nt_
        if day_trade:
            dt_days[n_dt] = ent_day[i]
            n_dt += 1
    # 期末：把剩余的平仓也实现（用于最终权益）
    for k in range(n_act):
        eq += net[act[k]]
    return qty, net, comm, gmu, spu, bou, skip, eq


def expand_sizing_grid(spec: dict | None) -> list:
    """sizing_grid 展开为配置列表。键：equity（初始权益列表）、risk（风险比例列表）、notional（名义比例列表）、
    max_pos（并发上限列表）、pdt（bool 列表，默认 [True]）、bp_overnight（默认 2.0）。
    risk 与 notional 二选一（或都给，分别展开）。"""
    if not spec:
        spec = {"equity": [10_000.0], "risk": [0.005], "max_pos": [10]}
    eqs = [float(x) for x in spec.get("equity", [10_000.0])]
    risks = [float(x) for x in spec.get("risk", [])]
    notionals = [float(x) for x in spec.get("notional", [])]
    if not risks and not notionals:
        raise ValueError("sizing_grid 需要 risk（风险比例列表）或 notional（名义比例列表）至少一个。")
    mpos = [int(x) for x in spec.get("max_pos", [10])]
    pdts = [bool(x) for x in spec.get("pdt", [True])]
    out = []
    for eq, mp in itertools.product(eqs, mpos):
        # PDT 维度只在初始权益 < 25k 时展开；>= 25k 时折叠为一个（标签注明不适用；运行中权益跌破 25k 仍按规则生效）
        pds = list(dict.fromkeys(pdts)) if eq < 25_000.0 else [True]
        for pd in pds:
            for r in risks:
                out.append({"equity": eq, "mode": "risk", "frac": r, "max_pos": mp, "pdt": pd})
            for f in notionals:
                out.append({"equity": eq, "mode": "notional", "frac": f, "max_pos": mp, "pdt": pd})
    for c in out:
        pdtxt = ("开" if c["pdt"] else "关") if c["equity"] < 25_000.0 else "不适用(权益≥25k)"
        c["label"] = (f"权益{c['equity']:,.0f} {'风险' if c['mode']=='risk' else '名义'}{c['frac']:.4g} "
                      f"并发≤{c['max_pos']} PDT={pdtxt}")
    return out


def _safe_cagr(ratio, years):
    """年化收益；不足 0.25 年或溢出时返回 NaN（短样本年化没有意义，且 ratio**(1/years) 会溢出）。"""
    if not (ratio > 0) or years < 0.25:
        return float("nan")
    try:
        return ratio ** (1.0 / years) - 1.0
    except OverflowError:
        return float("inf")


def run_sizing(arrs: dict, cost_params: tuple, cfg: dict, bp=(4.0, 2.0, 2.0), *, cal_td_index=None,
               n_days_span=None) -> dict:
    """对一组逐笔成交运行一个仓位配置，返回指标字典（中文键见 report）。"""
    mode = 0 if cfg["mode"] == "risk" else 1
    qty, net, comm, gmu, spu, bou, skip, eq_final = size_trades(
        arrs["ent_ts"], arrs["ext_ts"], arrs["ent_day"], arrs["ext_day"], arrs["is_short"], arrs["entry_raw"],
        arrs["exit_raw"], arrs["dist_raw"], arrs["gm_ps"], arrs["slip_ps"], arrs["fund_ps"], arrs["overnight"],
        float(cfg["equity"]), int(mode), float(cfg["frac"]), int(cfg["max_pos"]), bool(cfg["pdt"]),
        25_000.0, 3, 5, float(bp[0]), float(bp[1]), float(bp[2]), cost_params)
    acc = qty > 0
    n_acc = int(acc.sum())
    skip_counts = {SKIP_NAMES[k]: int((skip == k).sum()) for k in (SKIP_SIZE0, SKIP_SLOT, SKIP_BP, SKIP_PDT)}
    out = {"label": cfg.get("label", ""), "equity0": float(cfg["equity"]), "n_in": int(qty.shape[0]),
           "n_taken": n_acc, "skipped": skip_counts,
           "comm_usd": float(comm[acc].sum()), "spread_usd": float(spu[acc].sum()),
           "borrow_usd": float(bou[acc].sum()), "gross_mid_usd": float(gmu[acc].sum()),
           "net_usd": float(net[acc].sum())}
    if n_acc == 0:
        out.update({"final_equity": float(cfg["equity"]), "total_ret": 0.0, "cagr": float("nan"),
                    "mdd": 0.0, "sharpe_daily": float("nan"), "span_days": 0})
        return out
    e0 = float(cfg["equity"])
    d0 = int(arrs["ext_day"][acc].min())
    d1 = int(arrs["ext_day"][acc].max())
    span = d1 - d0 + 1
    pnl_day = np.bincount((arrs["ext_day"][acc] - d0).astype(np.int64), weights=net[acc], minlength=span)
    eq_curve = e0 + np.cumsum(pnl_day)
    prev = np.concatenate(([e0], eq_curve[:-1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(prev > 0, pnl_day / prev, 0.0)
    sd = float(np.std(r, ddof=1)) if span > 1 else float("nan")
    sharpe = float(np.mean(r) / sd * math.sqrt(252.0)) if (sd and sd > 0) else float("nan")
    peak = np.maximum.accumulate(np.concatenate(([e0], eq_curve)))
    dd = 1.0 - np.concatenate(([e0], eq_curve)) / peak
    t0 = int(arrs["ent_ts"][acc].min())
    t1 = int(arrs["ext_ts"][acc].max())
    years = max((t1 - t0) / (365.25 * 86_400_000.0), 1e-9)
    final = float(eq_curve[-1])
    out.update({"final_equity": final, "total_ret": final / e0 - 1.0,
                "cagr": _safe_cagr(final / e0, years),
                "mdd": float(dd.max()), "sharpe_daily": sharpe, "span_days": span,
                "daily_pnl": pnl_day, "day0": d0, "qty": qty, "acc": acc})
    return out
