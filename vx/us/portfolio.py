"""美股组合（截面）研究：PortfolioStudy。

策略只输出目标权重：weights(panel, p) -> DataFrame(调仓时刻 × 币)，有符号、占权益的比例。
引擎负责：校验（只允许当时在股票池内的币、毛敞口上限、多空开关）、按成交规则成交、
按月半价差与 costs_us.yaml 的佣金 / 监管费（整数股，按每个权益水平）计费、融券、分红（tr_factor）、
拆股（raw_factor）、退市（按最后真实收盘平仓并计数）、逐日权益与各项统计、前视审计（截断面板重算权重）。

与单币研究的区别：没有参数网格的信号扫描（每个 grid 点各跑一次组合模拟）；输出是逐日权益曲线。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vx import run as _run
from vx.checks import LookaheadError
from vx.intent import Params
from vx.us import config as ucfg
from vx.us import data as udata
from vx.us import guard as ugd
from vx.us import prep
from vx.us.costs import CostModel
from vx.us.panel import FILL_MODES, PANEL_TFS, Panel, build_panel, fill_offset, rebalance_mask

_NAME_RE = re.compile(r"[a-z0-9_]+")
SIZING_DEFAULT_PORT = {"equity": [10_000.0]}


class PortfolioError(ValueError):
    """组合研究声明或权重校验不合法（中文，说明怎么改）。"""


def _sha(fn) -> str:
    try:
        return hashlib.sha1(inspect.getsource(fn).encode("utf-8")).hexdigest()
    except (OSError, TypeError):
        return "unknown"


class PortfolioStudy:
    market = "us"

    def __init__(self, *, market="us", name, hypothesis, weights, grid=None, base=None, panel_tf="1D",
                 rebalance="W-FRI close", fill="next_open", fill_k=1, universe=1500, long_short=False,
                 gross_cap=1.0, sizing_grid=None, symbols=None, costs_path=None, dir=None, root=None,
                 audit_cuts=5, borrow_days=252, summary=None, **unknown):
        if market != "us":
            raise PortfolioError("PortfolioStudy 目前只支持 market='us'。")
        if unknown:
            raise PortfolioError(f"PortfolioStudy 不认识的参数：{sorted(unknown)}。")
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise PortfolioError(f"研究名 name={name!r} 不合法：只能用小写字母、数字和下划线。")
        self.name = name
        if not isinstance(hypothesis, str) or len("".join(hypothesis.split())) < 10:
            raise PortfolioError("先写假设再看数据：hypothesis 必填，去掉空白后至少 10 个字符。")
        self.hypothesis = hypothesis.strip()
        self.summary = summary.strip() if isinstance(summary, str) and summary.strip() else None
        if not callable(weights):
            raise PortfolioError("weights 必须是函数 weights(panel, p) -> DataFrame（调仓时刻 × 币）。")
        self.weights = weights
        if panel_tf not in PANEL_TFS:
            raise PortfolioError(f"panel_tf 必须是 {PANEL_TFS} 之一，收到 {panel_tf!r}。")
        self.panel_tf = panel_tf
        self.rebalance = rebalance
        if fill not in FILL_MODES:
            raise PortfolioError(f"fill 必须是 {FILL_MODES} 之一，收到 {fill!r}。")
        self.fill = fill
        self.fill_k = fill_k
        self.fill_off = fill_offset(fill, fill_k)
        if isinstance(universe, bool) or not isinstance(universe, (int, np.integer)) or universe < 1:
            raise PortfolioError("universe 必须是 >= 1 的整数（每月 rank ≤ N）。")
        self.universe_n = int(universe)
        if not isinstance(long_short, bool):
            raise PortfolioError("long_short 必须是 True / False。")
        self.long_short = long_short
        if not (0 < float(gross_cap) <= 10):
            raise PortfolioError("gross_cap 必须在 (0, 10] 之间（毛敞口占权益的比例）。")
        self.gross_cap = float(gross_cap)
        self.grid_names, self.grid_values, combos, self.base_idx = _run.Study._expand_grid(grid, base)
        self.params = []
        for c in combos:
            self.params.append(Params(**c))
        self._explicit_symbols = sorted({str(x).strip().upper() for x in symbols}) if symbols else None
        self.sizing_cfgs = self._expand_equity(sizing_grid)
        self.costs = CostModel(costs_path)
        self.borrow_daily = self.costs.short_borrow_annual / float(borrow_days)
        self.audit_cuts = int(audit_cuts)
        self.root = ucfg.data_root(root)
        if dir is None:
            try:
                dir = Path(inspect.getsourcefile(weights) or inspect.getfile(weights)).resolve().parent
            except (TypeError, OSError):
                dir = Path.cwd()
        self.dir = Path(dir)

    # ------------------------------------------------------------ 声明
    @staticmethod
    def _expand_equity(spec) -> list:
        spec = spec or SIZING_DEFAULT_PORT
        eqs = [float(x) for x in spec.get("equity", [10_000.0])]
        for e in eqs:
            if not e > 0:
                raise PortfolioError("sizing_grid 的 equity 必须全部为正数。")
        return [{"equity": e, "label": f"权益{e:,.0f}"} for e in eqs]

    def __repr__(self):
        return (f"PortfolioStudy({self.name!r}, panel={self.panel_tf}, rebalance={self.rebalance!r}, "
                f"fill={self.fill}, 参数组 {len(self.params)}, 权益 {len(self.sizing_cfgs)})")

    def _plabel(self, p: Params) -> str:
        d = p.as_dict()
        return "（无参数）" if not d else "|".join(f"{k}={v}" for k, v in d.items())

    # ------------------------------------------------------------ 股票与面板
    def _symbols_for(self, phase, uni) -> list:
        if self._explicit_symbols is not None:
            return list(self._explicit_symbols)
        start, end = ugd.phase_td_bounds(phase)
        out = []
        for s, (months, ranks) in uni.items():
            sel = ranks <= self.universe_n
            if start is not None:
                sel &= months >= start // 100
            if end is not None:
                sel &= months <= end // 100
            if sel.any():
                out.append(s)
        return sorted(out)

    def _panel(self, phase, grant):
        uni = udata.load_universe(self.root)
        syms = self._symbols_for(phase, uni)
        if not syms:
            raise PortfolioError(f"阶段 {phase} 内没有币满足 rank ≤ {self.universe_n}。")
        return build_panel(self.root, syms, self.panel_tf, phase, grant=grant, universe_n=self.universe_n)

    # ------------------------------------------------------------ 权重校验
    def _validate(self, panel: Panel, W: pd.DataFrame, dec_rows: np.ndarray, counters: dict,
                  known: set) -> np.ndarray:
        """返回 float[n_dec, S]：与 dec_rows（面板行号）对齐、已校验的目标权重。
        known = 股票数据目录里出现过的全部代码：不在面板里（排名超过 universe）的已知代码权重置零并计数；
        完全不认识的代码报错（防拼写错误）。"""
        cols = panel.symbols
        if not isinstance(W, pd.DataFrame):
            raise PortfolioError(f"weights 必须返回 DataFrame，收到 {type(W).__name__}。")
        unknown = [c for c in W.columns if c not in cols and c not in known]
        if unknown:
            raise PortfolioError(f"weights 返回了数据里不存在的代码：{unknown[:5]}。请检查拼写。")
        outside = [c for c in W.columns if c not in cols]
        if outside:
            counters["out_of_universe"] = int((W[outside].to_numpy() != 0).sum())
            W = W.drop(columns=outside)
        rows_t = panel.index[dec_rows]
        if not W.index.isin(panel.index).all():
            raise PortfolioError("weights 的行索引必须是面板的时刻（收盘时刻）。")
        W = W.reindex(index=rows_t)
        if W.isna().all(axis=1).any() or W.index.isna().any():
            miss = W.index[W.isna().all(axis=1)]
            raise PortfolioError(f"weights 缺少再平衡时刻 {list(miss[:3])}：没有目标的时刻请返回全 0 行，而不是省略。")
        W = W.reindex(columns=cols).astype(np.float64)
        counters["nan_to_zero"] = int(W.isna().sum().sum())
        W = W.fillna(0.0)
        if not np.isfinite(W.to_numpy()).all():
            raise PortfolioError("weights 含有 inf 值。")
        member = panel["member"].iloc[dec_rows].reindex(columns=cols).to_numpy(dtype=bool)
        active = panel["active"].iloc[dec_rows].reindex(columns=cols).to_numpy(dtype=bool)
        w = W.to_numpy()
        bad = ~member & (w != 0)
        counters["out_of_universe"] = counters.get("out_of_universe", 0) + int(bad.sum())
        w = np.where(member & active, w, 0.0)
        if not self.long_short and (w < 0).any():
            raise PortfolioError("long_short=False，但 weights 返回了负权重。做多-only 请只返回非负值，或设 long_short=True。")
        gross = np.abs(w).sum(axis=1)
        scale = np.where(gross > self.gross_cap, self.gross_cap / np.maximum(gross, 1e-300), 1.0)
        counters["gross_scaled"] = int((scale < 1.0).sum())
        w = w * scale[:, None]
        return w

    def _weights_for(self, panel: Panel, p: Params):
        try:
            W = self.weights(panel, p)
        except PortfolioError:
            raise
        except Exception as e:  # noqa: BLE001
            raise PortfolioError(f"weights 在参数 {self._plabel(p)} 上抛出异常：{type(e).__name__}: {e}") from e
        return W

    def _rebal_rows(self, panel: Panel) -> np.ndarray:
        mask = rebalance_mask(panel, self.rebalance)
        return np.flatnonzero(mask)

    # ------------------------------------------------------------ 模拟
    def _spread_fn(self, panel: Panel, spread_dict, uni, n_count: dict):
        tab = prep.SpreadTable(spread_dict, uni)
        names = panel.symbols
        td = panel.td.astype(np.int64)
        rank = panel["rank"].to_numpy(dtype=np.float64)

        def half(j, t):
            ym = int(td[t] // 100)
            ent = spread_dict.get(names[j])
            if ent is not None:
                months, bp = ent
                k = int(np.searchsorted(months, ym))
                if k < months.shape[0] and months[k] == ym and np.isfinite(bp[k]):
                    n_count["exact"] = n_count.get("exact", 0) + 1
                    return float(bp[k]) / 1e4
            r = rank[t, j]
            tier = int(prep.tier_of_rank(np.array([int(r)]))[0]) if np.isfinite(r) else 3
            n_count["fallback"] = n_count.get("fallback", 0) + 1
            return float(tab.fallback(ym, tier)) / 1e4

        return half

    def _simulate(self, panel: Panel, dec_rows: np.ndarray, W: np.ndarray, E0: float, spread_dict, uni) -> dict:
        T, S = panel.n, len(panel.symbols)
        A = {k: panel[k].to_numpy(dtype=np.float64) for k in ("raw_o", "raw_c", "rf", "tr", "rank")}
        real = panel["real"].to_numpy(dtype=bool)
        active = panel["active"].to_numpy(dtype=bool)
        td = panel.td.astype(np.int64)
        names = panel.symbols
        tier_of = np.where(np.isfinite(A["rank"]), prep.tier_of_rank(np.nan_to_num(A["rank"]).astype(np.int64)), 3)
        spread_cnt: dict = {}
        half = self._spread_fn(panel, spread_dict, uni, spread_cnt)
        cm = self.costs
        dec_map = np.full(T, -1, dtype=np.int64)
        dec_map[dec_rows] = np.arange(dec_rows.shape[0])
        fill_pre_open = (self.fill == "next_open")

        q = np.zeros(S)
        cash = float(E0)
        last_px = np.full(S, np.nan)
        pend_q = np.full(S, np.nan)
        pend_due = np.full(S, -1, dtype=np.int64)
        eq_bar = np.zeros(T)
        pnl_price = np.zeros(S)
        pnl_div = np.zeros(S)
        pnl_borrow = np.zeros(S)
        pnl_comm = np.zeros(S)
        pnl_spr = np.zeros(S)
        tier_pnl = {k: np.zeros(4) for k in ("price", "div", "borrow", "comm", "spr")}
        leg_pnl = np.zeros(2)            # [多头, 空头] 价格盈亏
        turnover = 0.0
        ev = {"fills": 0, "fill_defers": 0, "superseded": 0, "delist_closes": 0, "split_adjust": 0,
              "borrow_charges": 0, "dividend_events": 0, "rebalances": 0}
        prev_px = np.zeros(S)
        prev_raw_c = np.full(S, np.nan)
        prev_rf = A["rf"][0].copy() if T else np.zeros(S)
        prev_tr = A["tr"][0].copy() if T else np.zeros(S)
        prev_active = np.zeros(S, dtype=bool)
        for t in range(T):
            act = active[t]
            rc = A["raw_c"][t]
            ro = A["raw_o"][t]
            rf_t = A["rf"][t]
            tr_t = A["tr"][t]
            if t > 0 and td[t] != td[t - 1]:
                # 隔夜：分红（tr_factor 比值）与空头融券（按前一收盘价计）
                held = (q != 0) & act & prev_active
                ok = held & np.isfinite(tr_t) & np.isfinite(prev_tr) & np.isfinite(prev_raw_c)
                if ok.any():
                    ratio = np.where(ok, tr_t / np.where(prev_tr == 0, 1.0, prev_tr), 1.0)
                    div = np.where(ok, q * prev_raw_c * (ratio - 1.0), 0.0)
                    cash += float(div.sum())
                    pnl_div += div
                    ev["dividend_events"] += int(np.count_nonzero(np.abs(div) > 0))
                    tier_pnl["div"] += np.bincount(tier_of[t], weights=div, minlength=4)[:4]
                shorts = (q < 0) & act & prev_active & np.isfinite(prev_raw_c)
                if shorts.any():
                    fee = np.where(shorts, self.borrow_daily * np.abs(q) * prev_raw_c, 0.0)
                    cash -= float(fee.sum())
                    pnl_borrow += fee
                    ev["borrow_charges"] += int(shorts.sum())
                    tier_pnl["borrow"] += np.bincount(tier_of[t], weights=fee, minlength=4)[:4]
            # 上一收盘的持仓价值：必须在拆股调整股数之前计算（prev_px 仍是旧单位）
            value_prev = q * np.where(np.isfinite(prev_px), prev_px, 0.0)
            # 退市 / 数据结束：持仓按最后真实收盘平仓（盈亏已在 value_prev 与 last_px 之间体现）
            gone = (q != 0) & (~act)
            if gone.any():
                cash += float((q[gone] * last_px[gone]).sum())
                ev["delist_closes"] += int(gone.sum())
                q[gone] = 0.0
                pend_q[gone] = np.nan
            # 拆股：原始股数随 raw_factor 调整（价值守恒：q 乘 rf_prev/rf_t，价格同比例变化）
            if t > 0:
                chg = (q != 0) & act & np.isfinite(rf_t) & np.isfinite(prev_rf) & (rf_t != prev_rf)
                if chg.any():
                    q[chg] = q[chg] * (prev_rf[chg] / rf_t[chg])
                    ev["split_adjust"] += int(chg.sum())
            px_close = np.where(act & np.isfinite(rc), rc, last_px)
            p_fill = np.where(act & np.isfinite(ro), ro, px_close) if fill_pre_open else px_close
            p_fill = np.where(np.isfinite(p_fill), p_fill, last_px)
            # 盈亏 A：上一收盘 -> 成交价（持仓为成交前的股数）
            pnlA = np.where(q != 0, q * np.where(np.isfinite(p_fill), p_fill, 0.0) - value_prev, 0.0)
            pnl_price += pnlA
            tier_pnl["price"] += np.bincount(tier_of[t], weights=pnlA, minlength=4)[:4]
            leg_pnl[0] += float(pnlA[q > 0].sum())
            leg_pnl[1] += float(pnlA[q < 0].sum())
            # 成交：到期且本根为真实 K 线的挂单
            due = np.isfinite(pend_q) & (pend_due <= t) & act
            ready = due & real[t]
            deferred = due & ~real[t]
            ev["fill_defers"] += int(deferred.sum())
            if ready.any():
                for j in np.flatnonzero(ready):
                    px = p_fill[j]
                    if not (np.isfinite(px) and px > 0):
                        ev["fill_defers"] += 1
                        continue
                    dq = float(pend_q[j] - q[j])
                    pend_q[j] = np.nan
                    if dq == 0:
                        continue
                    sell = dq < 0
                    qty = int(abs(dq))
                    # p_fill 来自 raw_o/raw_c，已是原始价格（成交价、费用、股数口径一致）
                    hs = half(j, t)
                    eff = px * (1.0 + hs * (1.0 if dq > 0 else -1.0))
                    comm = cm.order_fee(qty, float(px), sell=sell)["total"] if qty > 0 else 0.0
                    spr = abs(dq) * px * hs
                    cash -= dq * eff + comm
                    q[j] += dq
                    turnover += abs(dq) * px
                    pnl_comm[j] += comm
                    pnl_spr[j] += spr
                    tier_pnl["comm"][tier_of[t, j]] += comm
                    tier_pnl["spr"][tier_of[t, j]] += spr
                    ev["fills"] += 1
            # 盈亏 B：成交价 -> 收盘（新股数）
            if fill_pre_open:
                pnlB = np.where(q != 0, q * (px_close - p_fill), 0.0)
                pnl_price += pnlB
                tier_pnl["price"] += np.bincount(tier_of[t], weights=pnlB, minlength=4)[:4]
                leg_pnl[0] += float(pnlB[q > 0].sum())
                leg_pnl[1] += float(pnlB[q < 0].sum())
            # 决策（收盘）：目标股数 = 符号 × floor(|权重 × 权益| / 收盘原始价)
            k = dec_map[t]
            if k >= 0:
                ev["rebalances"] += 1
                eq_dec = cash + float(np.where(q != 0, q * np.where(np.isfinite(rc), rc, last_px), 0.0).sum())
                wrow = W[k]
                tgt = np.zeros(S)
                for j in np.flatnonzero((wrow != 0) | (q != 0)):
                    rawc = rc[j]
                    if np.isfinite(rawc) and rawc > 0 and active[t, j]:
                        notional = wrow[j] * eq_dec
                        mag = math.floor(abs(notional) / rawc)
                        tgt[j] = mag if notional >= 0 else -mag
                    else:
                        tgt[j] = q[j]
                for j in np.flatnonzero(tgt != q):
                    if np.isfinite(pend_q[j]):
                        if pend_q[j] == tgt[j]:
                            continue          # 同一目标的挂单保留原到期时刻，不重新排队
                        ev["superseded"] += 1   # 目标变化：旧挂单作废
                    pend_q[j] = tgt[j]
                    pend_due[j] = t + self.fill_off
                for j in np.flatnonzero((tgt == q) & np.isfinite(pend_q)):
                    pend_q[j] = np.nan
            # 收盘估值
            mtm = px_close
            eq_bar[t] = cash + float(np.where(q != 0, q * np.where(np.isfinite(mtm), mtm, 0.0), 0.0).sum())
            last_px = np.where(act & np.isfinite(rc), rc, last_px)
            prev_px = np.where(np.isfinite(mtm), mtm, prev_px)
            prev_raw_c = np.where(act & np.isfinite(rc), rc, prev_raw_c)
            prev_rf = rf_t.copy()
            prev_tr = tr_t.copy()
            prev_active = act.copy()
        ev["fill_pending_end"] = int(np.isfinite(pend_q).sum())
        return dict(eq_bar=eq_bar, pnl_price=pnl_price, pnl_div=pnl_div, pnl_borrow=pnl_borrow,
                    pnl_comm=pnl_comm, pnl_spr=pnl_spr, tier=tier_pnl, leg=leg_pnl, turnover=turnover,
                    events=ev, spread_counts=spread_cnt, names=names, td=td, final_q=q.copy())

    def _daily(self, panel: Panel, sim: dict, E0: float) -> dict:
        td = sim["td"]
        T = td.shape[0]
        last = np.ones(T, dtype=bool)
        if T > 1:
            last[:-1] = td[1:] != td[:-1]
        idx = np.flatnonzero(last)
        dates = [dt.datetime.strptime(str(int(td[i])), "%Y%m%d").date() for i in idx]
        eq = sim["eq_bar"][idx]
        return {"dates": dates, "equity": eq, "E0": E0, "last_rows": idx}

    def _stats(self, daily: dict, sim: dict, E0: float, panel: Panel) -> dict:
        eq = np.concatenate(([E0], daily["equity"]))
        n = daily["equity"].shape[0]
        years = max(n / 252.0, 1e-9)
        r = eq[1:] / np.where(eq[:-1] > 0, eq[:-1], np.nan) - 1.0
        r = r[np.isfinite(r)]
        sd = float(np.std(r, ddof=1)) if r.shape[0] > 1 else float("nan")
        mu = float(np.mean(r)) if r.shape[0] else float("nan")
        peak = np.maximum.accumulate(eq)
        mdd = float(np.nanmax(1.0 - eq / peak)) if eq.shape[0] else 0.0
        cagr = (eq[-1] / E0) ** (1.0 / years) - 1.0 if eq[-1] > 0 else float("nan")
        ev = sim["events"]
        comm = float(sim["pnl_comm"].sum())
        spr = float(sim["pnl_spr"].sum())
        bor = float(sim["pnl_borrow"].sum())
        div = float(sim["pnl_div"].sum())
        price = float(sim["pnl_price"].sum())
        recon = (eq[-1] - E0) - (price + div - bor - comm - spr)
        # 逐年贡献：年末权益差 / E0
        years_lab = [d.year for d in daily["dates"]]
        contrib = {}
        prev_eq = E0
        for y in sorted(set(years_lab)):
            idx = [i for i, yy in enumerate(years_lab) if yy == y]
            end_eq = daily["equity"][idx[-1]]
            contrib[y] = (end_eq - prev_eq) / E0
            prev_eq = end_eq
        tiers = {}
        tl = ["1-100", "101-500", "501-1500", "其他"]
        for k, lab in enumerate(tl):
            tiers[lab] = (sim["tier"]["price"][k] + sim["tier"]["div"][k] - sim["tier"]["borrow"][k]
                          - sim["tier"]["comm"][k] - sim["tier"]["spr"][k]) / E0
        vals = {
            "final_equity": float(eq[-1]), "total_ret": float(eq[-1] / E0 - 1.0), "cagr": float(cagr),
            "vol": float(sd * math.sqrt(252.0)) if sd == sd else float("nan"),
            "sharpe": float(mu / sd * math.sqrt(252.0)) if sd and sd > 0 else float("nan"),
            "mdd": mdd, "turnover_per_year": float(sim["turnover"] / max(float(np.mean(daily["equity"])), 1e-9) / years),
            "days": int(n), "years": float(years),
            "comm_usd": comm, "spread_usd": spr, "borrow_usd": bor, "dividend_usd": div,
            "price_pnl_usd": price, "recon_err_usd": float(recon),
            "long_leg_R": float(sim["leg"][0] / E0), "short_leg_R": float(sim["leg"][1] / E0),
            "by_year": {int(k): float(v) for k, v in contrib.items()},
            "by_tier": {k: float(v) for k, v in tiers.items()},
            "events": {k: int(v) if isinstance(v, (int, np.integer)) else v for k, v in ev.items()},
            "spread_counts": dict(sim["spread_counts"]),
        }
        return vals

    # ------------------------------------------------------------ 审计
    def _audit_weights(self, panel: Panel, p: Params) -> dict:
        rows = self._rebal_rows(panel)
        if rows.shape[0] < 3:
            return {"status": "未运行", "detail": "再平衡次数不足 3，无法截断审计", "cuts": []}
        lo, hi = int(rows.shape[0] * 0.2), int(rows.shape[0] * 0.8)
        picks = sorted(set(np.linspace(lo, max(hi - 1, lo), num=max(1, self.audit_cuts)).astype(int).tolist()))
        W_full = self._weights_for(panel, p)
        W_full = W_full if isinstance(W_full, pd.DataFrame) else pd.DataFrame(W_full)
        out = []
        ok_all = True
        for kk in picks:
            cut_row = int(rows[kk])
            cut_ms = int(panel.close_ts[cut_row])
            sub = panel.truncate(cut_ms)
            W_cut = self._weights_for(sub, p)
            W_cut = W_cut if isinstance(W_cut, pd.DataFrame) else pd.DataFrame(W_cut)
            keep = W_full.index[W_full.index <= panel.index[cut_row]]
            a = W_full.reindex(index=keep).reindex(columns=panel.symbols).to_numpy(dtype=np.float64)
            b = W_cut.reindex(index=keep).reindex(columns=panel.symbols).to_numpy(dtype=np.float64)
            same = a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
            if not same:
                ok_all = False
            out.append({"cut": str(panel.index[cut_row].date()), "rows": int(keep.shape[0]), "same": bool(same)})
        status = "通过" if ok_all else "失败"
        detail = f"截断审计 {len(out)} 个切点（{', '.join(c['cut'] for c in out)}）；" + \
                 ("截断前的权重全部一致" if ok_all else "存在不一致：权重依赖了截断点之后的数据")
        return {"status": status, "detail": detail, "cuts": out}

    # ------------------------------------------------------------ 运行
    def run(self, phase="dev", *, audit=True, unlock_note=None, force=False, write=True):
        t_all = time.perf_counter()
        p_phase = ugd.resolve_phase(phase)
        mode = _run._audit_mode(audit)
        st_grant = ugd.check_access(p_phase, study_dir=self.dir, unlock_note=unlock_note, force=force)
        panel_dev = None
        audit_res = {"mode": mode, "data_phase": "dev", "status": "未运行", "detail": "audit=False", "cuts": []}
        if mode != "off":
            grant_dev = ugd.check_access("dev", study_dir=self.dir)
            panel_dev = self._panel("dev", grant_dev)
            audit_res = {"mode": mode, "data_phase": "dev"}
            audit_res.update(self._audit_weights(panel_dev, self.params[self.base_idx]))
            if audit_res["status"] == "失败" and mode == "strict":
                if write:
                    self._log(p_phase, audit_res, blocked=True)
                raise LookaheadError(f"组合权重前视审计未通过：{audit_res['detail']}。"
                                     "权重只能使用调仓时刻及之前的数据；修复后再跑，或用 audit='warn' 带警报继续。")
        panel = self._panel(p_phase, st_grant)
        uni = udata.load_universe(self.root)
        spread_dict = udata.load_spread(self.root)
        results = {}
        validation = {}
        for gi, p in enumerate(self.params):
            W_raw = self._weights_for(panel, p)
            cnt: dict = {}
            dec = self._rebal_rows(panel)
            Wv = self._validate(panel, W_raw if isinstance(W_raw, pd.DataFrame) else pd.DataFrame(W_raw), dec, cnt,
                                known=set(uni))
            validation[gi] = cnt
            for cfg in self.sizing_cfgs:
                sim = self._simulate(panel, dec, Wv, cfg["equity"], spread_dict, uni)
                daily = self._daily(panel, sim, cfg["equity"])
                st = self._stats(daily, sim, cfg["equity"], panel)
                results[(gi, cfg["equity"])] = {"sim_daily": daily, "stats": st, "W": Wv, "dec": dec,
                                                "counters": cnt}
        R = self._report_dict(p_phase, panel, results, audit_res, validation, t_all)
        paths = {}
        if write:
            from vx.us import report as _rep
            stamp = _run._stamp()
            rep_path = self.dir / "reports" / f"{self.name}_port_{p_phase}_{stamp}.md"
            _rep.write_portfolio(R, rep_path)
            paths["report"] = rep_path
            paths["results"] = self._write_results(p_phase, stamp, results, panel)
            self._log(p_phase, audit_res, blocked=False, R=R, paths=paths)
        return PortfolioResult(self, p_phase, R, results, panel, paths)

    def _report_dict(self, phase, panel, results, audit_res, validation, t_all) -> dict:
        rows = []
        for gi, p in enumerate(self.params):
            for cfg in self.sizing_cfgs:
                r = results[(gi, cfg["equity"])]
                s = dict(r["stats"])
                s.update({"params": self._plabel(p), "equity": cfg["equity"], "label": cfg["label"],
                          "role": "基线" if gi == self.base_idx else "网格",
                          "validation": r["counters"]})
                rows.append(s)
        base_rows = [x for x in rows if x["role"] == "基线"]
        return {
            "name": self.name, "hypothesis": self.hypothesis, "summary": self.summary, "phase": phase,
            "panel_tf": self.panel_tf, "rebalance": self.rebalance, "fill": self.fill, "fill_k": self.fill_k,
            "universe_n": self.universe_n, "long_short": self.long_short, "gross_cap": self.gross_cap,
            "symbols": list(panel.symbols), "n_rebal": int(next(iter(results.values()))["dec"].shape[0]),
            "rows": rows, "base_rows": base_rows, "audit": audit_res, "costs": {
                "status": self.costs.status, "borrow": self.costs.short_borrow_annual,
                "borrow_status": self.costs.borrow_status, "spread_source": self.costs.spread_source},
            "generated_utc": _run._now_iso(), "elapsed_s": round(time.perf_counter() - t_all, 3),
            "weights_sha1": _sha(self.weights), "grid_n": len(self.params), "equity_n": len(self.sizing_cfgs),
        }

    def _write_results(self, phase, stamp, results, panel) -> Path:
        rdir = self.dir / "results"
        rdir.mkdir(parents=True, exist_ok=True)
        path = _run._unique_path(rdir / f"{self.name}_port_{phase}_{stamp}.npz")
        arrs = {}
        for (gi, e), r in results.items():
            key = f"g{gi}_e{int(e)}"
            arrs[key] = r["sim_daily"]["equity"].astype(np.float64)
        dates = results[next(iter(results))]["sim_daily"]["dates"]
        np.savez(path, dates=np.array([d.isoformat() for d in dates]), **arrs)
        return path

    def _log(self, phase, audit_res, blocked: bool, R=None, paths=None):
        rec = {"time_utc": _run._now_iso(), "study": self.name, "phase": phase, "kind": "portfolio",
               "market": "us", "hypothesis": self.hypothesis, "panel_tf": self.panel_tf,
               "rebalance": self.rebalance, "fill": self.fill, "universe_n": self.universe_n,
               "long_short": self.long_short, "n_params": len(self.params), "n_equity": len(self.sizing_cfgs),
               "n_trials_cum": _run._prior_trials_all(self.dir) + len(self.params) * len(self.sizing_cfgs),
               "n_configs": len(self.params) * len(self.sizing_cfgs),
               "weights_sha1": _sha(self.weights), "status": "blocked_lookahead" if blocked else "ok",
               "audit": {"lookahead": audit_res.get("status"), "detail": audit_res.get("detail")},
               "report": str(paths["report"]) if paths else None,
               "results": str(paths["results"]) if paths else None}
        if R is not None and R.get("base_rows"):
            b = R["base_rows"][0]
            rec["base"] = {"params": b["params"], "cagr": b["cagr"], "sharpe": b["sharpe"], "mdd": b["mdd"]}
        _run._append_line(self.dir / "experiments.jsonl", rec)


class PortfolioResult:
    def __init__(self, study, phase, R, results, panel, paths):
        self._study = study
        self.phase = phase
        self.report = R
        self._results = results
        self.panel = panel
        self.paths = paths

    def daily_equity(self, params_idx: int = 0, equity: float | None = None) -> pd.Series:
        e = self._study.sizing_cfgs[0]["equity"] if equity is None else equity
        r = self._results[(params_idx, e)]["sim_daily"]
        return pd.Series(r["equity"], index=pd.to_datetime([d.isoformat() for d in r["dates"]]), name="equity")

    def table(self) -> str:
        lines = [f"【{self._study.name}】{self.phase}段 ｜ 面板 {self.report['panel_tf']} ｜ "
                 f"调仓 {self.report['rebalance']} ｜ 成交 {self.report['fill']} ｜ 再平衡 {self.report['n_rebal']} 次"]
        head = f"{'参数':<26}{'权益':>10}{'CAGR':>9}{'Sharpe':>8}{'MDD':>8}{'佣金$':>10}{'价差$':>10}{'融券$':>9}"
        lines.append(head)
        lines.append("-" * len(head))
        for r in self.report["rows"]:
            lines.append(f"{r['params'][:25]:<26}{r['equity']:>10,.0f}{_f(r['cagr'], '+.2%'):>9}"
                         f"{_f(r['sharpe'], '+.2f'):>8}{_f(r['mdd'], '.1%'):>8}{_f(r['comm_usd'], ',.0f'):>10}"
                         f"{_f(r['spread_usd'], ',.0f'):>10}{_f(r['borrow_usd'], ',.0f'):>9}")
        lines.append(f"审计：{self.report['audit'].get('status')}（{self.report['audit'].get('detail', '')}）")
        if self.paths.get("report"):
            lines.append(f"报告：{self.paths['report']}")
        return "\n".join(lines)


def _f(x, spec) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    return format(v, spec).replace("-", "−")
