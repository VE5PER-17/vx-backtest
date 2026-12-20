"""美股研究对象 USStudy：全市场（时点股票池）日内研究。用法见 docs/US.md。

运行流程（与加密货币 Study.run 对齐，差别见 docs/US.md）：
  阶段锁 → 股票池（按阶段内是否出现在 rank ≤ N 过滤）→ dev 段审计（前 audit_symbols 个币，前视 + 预热）
  → 逐币流式处理：加载（只读阶段内数据）→ 策略 signals（每个参数一次）→ 执行掩码（陈旧 K 线 / 股票池 / 禁入时段）
     → 参数网格扫描（美股记忆化扫描）→ 基线配置逐笔复算并与扫描核对 → 只保留小型汇总（统计、月度、逐笔的仓位输入）
  → 汇总：合并 / 分档 / 分年 / 分方向 / 逐币表 → 仓位网格（权益、股数、买力、PDT、佣金）→ 报告、结果、实验记录（只追加）。

内存：每个币处理完即丢弃 K 线数组；全市场只保留统计向量（币 × 参数 × 出场 × 24 列）与基线逐笔的仓位输入。
"""
from __future__ import annotations

import csv
import dataclasses
import gc
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vx import intent as _intent
from vx import stats as _stats
from vx import run as _run
from vx import sweep as _sweep
from vx import checks as _checks
from vx._layout import (ENTRY_MODES, S_NSTAT, T_ENTRY_BAR, T_EXIT_BAR, T_ENTRY_FILL, T_EXIT_FILL, T_DIST,
                        T_GROSS_MID, T_SLIP, T_FUNDING, T_REASON, T_SIDE, T_NCOL, T_R, R_TIME, R_SIG, R_END)
from vx.checks import LookaheadError, WarmupError
from vx.guard import PhaseLocked
from vx.intent import IntentError, Params
from vx.kernel import month_sums
from vx.run import EngineInternalError, StrategyError, _plain, _json_default, _append_line, _now_iso, _stamp, \
    _unique_path, _audit_mode, _prior_trials_all, _group_norms
from vx.us import config as ucfg
from vx.us import data as udata
from vx.us import guard as ugd
from vx.us import prep
from vx.us import sizing as usizing
from vx.us.costs import CostModel
from vx.us.ctx import USCtx
from vx.us.exits import Exits
from vx.us.kernel import run_one_us_lvl, trade_stats_us
from vx.us.layout import I_NINFO_US, INFO_NAMES_US, S_NSTAT_US, REASONS_US, REASONS_CN_US, R_EOD
from vx.us import sweep as usweep

_EXP_NAME = "experiments.jsonl"
_WORKER: dict = {}           # 并行扫描：父进程在 fork 前写入，子进程继承
DEFAULT_UNIVERSE_N = 1500
AUDIT_SYMBOLS = 3
AUDIT_NSIG = 32
SIZING_DEFAULT = {"equity": [2_000.0, 10_000.0, 30_000.0, 100_000.0], "risk": [0.0025, 0.005, 0.01, 0.02],
                   "max_pos": [1, 5, 20], "pdt": [True]}


class USStudyError(ValueError):
    """美股研究声明或运行条件不合法（中文，说明怎么改）。"""


@dataclass
class _RunState:
    p: str
    grant: object
    labels: list
    mo0: int
    M: int
    universe: dict
    spread: "prep.SpreadTable"
    cal_td: np.ndarray
    cal_open: np.ndarray
    ph_start_ts: int | None
    ph_start_td: int | None


def _mo_abs(yyyymm: np.ndarray) -> np.ndarray:
    y = yyyymm // 100
    m = yyyymm % 100
    return y * 12 + (m - 1)


class USStudy:
    """美股研究。参数同 vx.Study（加密货币），另有 timeframe（如 '5m'）、universe（股票池上限 N）、
    exits（vx.us.Exits，含 flat_at_close / no_entry_last_min）、sizing_grid（仓位网格）。
    """

    market = "us"

    def __init__(self, name, signals, *, hypothesis, timeframe=None, tf=None, universe=DEFAULT_UNIVERSE_N,
                 symbols=None, grid=None, base=None, exits=None, base_exit=None, entry="close", ttl=1,
                 costs_path=None, dir=None, root=None, warm=0, trade_start=None, end_flat=True,
                 on_conflict="raise", min_trades=30, summary=None, sizing_grid=None, audit_symbols=AUDIT_SYMBOLS,
                 bp=(4.0, 2.0, 2.0), borrow_days=252, sizing_on="topk", sizing_topk=5,
                 features=None, features_tf="1D", **unknown):
        if unknown:
            raise USStudyError(f"美股 Study 不认识的参数：{sorted(unknown)}。请对照 docs/US.md 的参数表。")
        import re
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name):
            raise USStudyError(f"研究名 name={name!r} 不合法：只能用小写字母、数字和下划线。")
        self.name = name
        if not isinstance(hypothesis, str) or len("".join(hypothesis.split())) < 10:
            raise USStudyError("先写假设再看数据：hypothesis 必填，去掉空白后至少 10 个字符（谁被迫交易、为什么、预期方向）。")
        self.hypothesis = hypothesis.strip()
        self.summary = summary.strip() if isinstance(summary, str) and summary.strip() else None
        if not callable(signals):
            raise USStudyError("signals 必须是函数 signals(ctx, p) -> vx.Intent。")
        self.signals = signals
        tf_val = timeframe if timeframe is not None else tf
        if tf_val is None:
            raise USStudyError("必须给 timeframe（例如 '5m'、'15m'、'1H'、'1D'）。")
        self.tf = ucfg.norm_tf(tf_val)
        # 股票池
        if isinstance(universe, dict):
            universe = universe.get("top", DEFAULT_UNIVERSE_N)
        if isinstance(universe, bool) or not isinstance(universe, (int, np.integer)) or universe < 1:
            raise USStudyError(f"universe 必须是 >= 1 的整数（股票池上限 N，按当月 rank 取前 N），收到 {universe!r}。")
        self.universe_n = int(universe)
        self._explicit_symbols = None
        if symbols is not None:
            if isinstance(symbols, str) or not symbols:
                raise USStudyError("symbols 必须是非空列表，例如 ['AAA', 'BBB']（不给则按时点股票池自动选）。")
            self._explicit_symbols = sorted({str(s).strip().upper() for s in symbols})
        # 参数网格
        self.grid_names, self.grid_values, combos, self.base_idx = _run.Study._expand_grid(grid, base)
        self.params = []
        for c in combos:
            try:
                self.params.append(Params(**c))
            except ValueError as e:
                raise USStudyError(f"参数名不合法：{e}") from None
        # 出场
        if exits is None:
            exits = Exits()
        if not isinstance(exits, Exits):
            raise USStudyError("美股的 exits 必须是 vx.us.Exits(...)（需要 flat_at_close 等选项）。加密货币的 vx.Exits 不适用。")
        self.exits = exits
        if self.tf == "1D" and exits.flat_at_close:
            # 日线上每根 K 线都是所在交易日的最后一根：日终平仓规则会封住每一个进场，结果恒为 0 笔。
            raise USStudyError("timeframe='1D' 时必须设 Exits(flat_at_close=False)：日线策略隔夜持仓；"
                               "flat_at_close=True 会阻止所有进场（每根都是当日最后一根），结果恒为 0 笔。")
        self.base_exit = self._resolve_base_exit(base_exit)
        if entry not in ENTRY_MODES:
            raise USStudyError(f"entry 必须是 {list(ENTRY_MODES)} 之一，收到 {entry!r}。")
        self.entry = entry
        if isinstance(ttl, bool) or not isinstance(ttl, (int, np.integer)) or ttl < 1:
            raise USStudyError(f"ttl 必须是 >= 1 的整数（挂单有效的真实 K 线根数），收到 {ttl!r}。")
        self.ttl = int(ttl)
        if warm < 0:
            raise USStudyError("warm 必须 >= 0。")
        self.warm = int(warm)
        self.trade_start = trade_start
        self._trade_start_td = None if trade_start is None else ugd._td(trade_start)
        if not isinstance(end_flat, bool):
            raise USStudyError("end_flat 必须是 True / False。")
        self.end_flat = end_flat
        if on_conflict not in ("raise", "flat", "long", "short"):
            raise USStudyError("on_conflict 必须是 'raise' / 'flat' / 'long' / 'short'。")
        self.on_conflict = on_conflict
        if isinstance(min_trades, bool) or not isinstance(min_trades, (int, np.integer)) or min_trades < 1:
            raise USStudyError("min_trades 必须是 >= 1 的整数。")
        self.min_trades = int(min_trades)
        self.root = ucfg.data_root(root)
        self.cost_path = costs_path
        self.costs = CostModel(costs_path)
        self.borrow_daily = self.costs.short_borrow_annual / float(borrow_days)
        self.sizing_spec = sizing_grid
        if sizing_on not in ("base", "topk"):
            raise USStudyError(f"sizing_on 只能是 'base' 或 'topk'，收到 {sizing_on!r}。")
        if isinstance(sizing_topk, bool) or not isinstance(sizing_topk, (int, np.integer)) or sizing_topk < 1:
            raise USStudyError("sizing_topk 必须是 >= 1 的整数。")
        self.sizing_on = sizing_on
        from vx.us.panel import PANEL_TFS
        if features is not None:
            if not isinstance(features, dict) or not all(callable(f) for f in features.values()):
                raise USStudyError("features 必须是 {名字: feat(panel, p) 函数} 的字典。")
        if features_tf not in PANEL_TFS:
            raise USStudyError(f"features_tf 必须是 {PANEL_TFS} 之一，收到 {features_tf!r}。")
        self.features = dict(features) if features else None
        self.features_tf = features_tf
        self._panel_cache: dict = {}
        self.sizing_topk = int(sizing_topk)
        from vx.us.sizing import expand_sizing_grid
        self.sizing_cfgs = expand_sizing_grid(sizing_grid if sizing_grid is not None else SIZING_DEFAULT)
        self.audit_symbols = int(audit_symbols)
        self.bp = tuple(float(x) for x in bp)
        if dir is None:
            try:
                src = inspect.getsourcefile(signals) or inspect.getfile(signals)
                dir = Path(src).resolve().parent
            except (TypeError, OSError):
                dir = Path.cwd()
        self.dir = Path(dir)
        self._ui = None
        self.market = "us"

    # ---------------------------------------------------------------- 小工具
    def __repr__(self):
        return (f"USStudy({self.name!r}, tf={self.tf}, universe≤{self.universe_n}, "
                f"组合 {len(self.params)} × 出场 {len(self.exits)}, 仓位 {len(self.sizing_cfgs)})")

    def _resolve_base_exit(self, base_exit) -> int:
        E = len(self.exits)
        if base_exit is None:
            return 0
        if isinstance(base_exit, dict):
            target = {k: _run._tupleize(v) for k, v in base_exit.items()}
            for i, d in enumerate(self.exits.dicts()):
                if d == target:
                    return i
            raise USStudyError(f"base_exit {base_exit!r} 不在 Exits 的网格里。")
        if isinstance(base_exit, bool) or not isinstance(base_exit, (int, np.integer)) or not 0 <= int(base_exit) < E:
            raise USStudyError(f"base_exit 下标越界（共 {E} 组）。")
        return int(base_exit)

    def _plabel(self, params) -> str:
        d = params.as_dict()
        return "（无参数）" if not d else "|".join(f"{k}={v}" for k, v in d.items())

    def _base_label(self) -> str:
        return f"{self._plabel(self.params[self.base_idx])} / {self.exits.labels()[self.base_exit]}"

    def _norm_kw(self) -> dict:
        return dict(entry=self.entry, uses_trail=self.exits.uses_trail, uses_tp_R=self.exits.uses_tp_R,
                    sl_mult_varies=self.exits.sl_mult_varies, on_conflict=self.on_conflict)

    def _signals_sha1(self) -> str:
        try:
            return hashlib.sha1(inspect.getsource(self.signals).encode("utf-8")).hexdigest()
        except (OSError, TypeError):
            code = getattr(self.signals, "__code__", None)
            raw = code.co_code if code is not None else repr(self.signals).encode("utf-8")
            return hashlib.sha1(raw).hexdigest()

    def _out_dir(self) -> Path:
        return self.dir

    def _exp_path(self) -> Path:
        return self.dir / _EXP_NAME

    # ---------------------------------------------------------------- 阶段与股票池
    def _calendar(self):
        return udata.load_calendar(self.root)

    def _phase_months(self, p):
        cal = self._calendar()
        start, end = ugd.phase_td_bounds(p)
        td = cal["td"]
        sel = np.ones(td.shape[0], dtype=bool)
        if start is not None:
            sel &= td >= start
        if end is not None:
            sel &= td <= end
        days = td[sel]
        if days.size == 0:
            raise USStudyError(f"阶段 {p} 在日历里没有交易日。请检查 splits.yaml 与 calendar.parquet。")
        mo = days // 100
        first, last = int(_mo_abs(np.array([mo.min()]))[0]), int(_mo_abs(np.array([mo.max()]))[0])
        labels = []
        for k in range(first, last + 1):
            y, m = divmod(k, 12)
            labels.append(f"{y:04d}-{m + 1:02d}")
        return labels, first

    def _resolve_symbols(self, p, uni) -> list:
        if self._explicit_symbols is not None:
            return list(self._explicit_symbols)
        start, end = ugd.phase_td_bounds(p)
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

    def _phase_start_index(self, bars, st: _RunState) -> int:
        idx = 0
        if st.ph_start_td is not None:
            # 阶段起点：第一根交易日 >= 起点的 K 线
            idx = int(np.searchsorted(bars.td, st.ph_start_td, side="left"))
        if self._trade_start_td is not None:
            idx = max(idx, int(np.searchsorted(bars.td, self._trade_start_td, side="left")))
        return idx

    # ---------------------------------------------------------------- 单个币
    def _sig(self, ctx, p):
        """策略函数的包装：把当前参数交给 ctx，供 ctx.xs() 取得与参数一致的截面特征。"""
        ctx._p = p
        return self.signals(ctx, p)

    def _load(self, sym, tf, phase, grant, st):
        bars = udata.load_bars(sym, tf, phase, root=self.root, grant=grant)
        if self.features and bars.n:
            bars.xs_src = self._xs_source(phase, grant, st)
        return bars

    def _xs_source(self, phase, grant, st):
        from vx.us.panel import build_panel
        from vx.us.xs import XSource
        key = (phase, self.features_tf)
        if key not in self._panel_cache:
            syms = self._resolve_symbols(phase, st.universe)
            panel = build_panel(self.root, syms, self.features_tf, phase, grant=grant, universe_n=self.universe_n)
            self._panel_cache[key] = XSource(panel, self.features)
        return self._panel_cache[key]

    def _signals_for(self, sym, ctx, norm_kw):
        out = []
        for params in self.params:
            try:
                it = self._sig(ctx, params)
            except IntentError as e:
                raise IntentError(f"币 {sym}、参数 {self._plabel(params)}：{e}") from e
            except Exception as e:  # noqa: BLE001
                raise StrategyError(
                    f"策略函数在币 {sym}、参数 {self._plabel(params)} 上抛出异常：{type(e).__name__}: {e}"
                ) from e
            try:
                out.append(_intent.normalize(it, ctx, **norm_kw))
            except IntentError as e:
                raise IntentError(f"币 {sym}、参数 {self._plabel(params)}：{e}") from e
        return out

    def _symbol_payload(self, sym: str, st: _RunState, *, want_trades: bool = True, keys=None):
        t0 = time.perf_counter()
        bars = self._load(sym, self.tf, st.p, st.grant, st)
        if bars.n == 0:
            return None
        ctx = USCtx(bars)
        norm_kw = self._norm_kw()
        raw = self._signals_for(sym, ctx, norm_kw)
        warm = max(self.warm, int(ctx.warm))
        rank = prep.member_rank(bars, st.universe)
        member = rank <= self.universe_n
        slip = st.spread.per_bar_slip(bars, rank)
        ex = prep.execution_arrays(bars, flat_at_close=self.exits.flat_at_close,
                                   no_entry_last_min=self.exits.no_entry_last_min, end_flat=self.end_flat,
                                   slip_frac=slip, borrow_daily=self.borrow_daily,
                                   next_open=(self.entry == "next_open"))
        ph_idx = self._phase_start_index(bars, st)
        norms = []
        n_sig_raw = []
        n_sig_mask = []
        for nm in raw:
            n_sig_raw.append(int((nm.sig != 0).sum()))
            sig_m = prep.mask_signals(nm.sig, ex["real"], member, ex["noentry"], ph_idx)
            n_sig_mask.append(int((sig_m != 0).sum()))
            norms.append(dataclasses.replace(nm, sig=sig_m))
        n = bars.n
        E = len(self.exits)
        G = len(norms)
        M = len(st.labels)
        month_of_bar = np.clip(_mo_abs((bars.td // 100).astype(np.int64)) - st.mo0, 0, M - 1).astype(np.int32)
        ts = _plain(bars.ts, np.int64)
        O, H, L, C = _plain(bars.o, np.float64), _plain(bars.h, np.float64), _plain(bars.l, np.float64), \
            _plain(bars.c, np.float64)
        cfgs = np.ascontiguousarray(self.exits.cfgs(), dtype=np.float64)
        if keys is not None:
            # 仓位第二遍：只为给定的 (信号组, 出场配置) 生成逐笔仓位输入，不再做扫描
            em = ENTRY_MODES[self.entry]
            extra = {}
            for (g, e) in keys:
                tr_k = _run_trades(norms[g], O, H, L, C, ex, cfgs[e], warm, em, self.ttl, self.end_flat)
                if tr_k.shape[0]:
                    eb = tr_k[:, T_ENTRY_BAR].astype(np.int64)
                    xb = tr_k[:, T_EXIT_BAR].astype(np.int64)
                    extra[(g, e)] = self._sizing_arrays(bars, tr_k, eb, xb, rank[eb], st)
                else:
                    extra[(g, e)] = None
            return {"sym": sym, "sizing_extra": extra}
        cost = self.costs
        stats = np.zeros((G, E, S_NSTAT_US), dtype=np.float64)
        mR = np.zeros((G, E, M), dtype=np.float64)
        mN = np.zeros((G, E, M), dtype=np.float64)
        entry_mode = ENTRY_MODES[self.entry]
        sl_abs_any = False
        for members in _group_norms(norms):
            gnorms = [norms[i] for i in members]
            rep = gnorms[0]
            sig2d = np.ascontiguousarray(np.stack([nm.sig for nm in gnorms]), dtype=np.int8)
            cand_ptr, cand_idx = _sweep.build_candidates(sig2d)
            px = _plain(rep.px, np.float64) if rep.px is not None else np.zeros(1, dtype=np.float64)
            tp = _plain(rep.tp, np.float64) if rep.tp is not None else np.zeros(1, dtype=np.float64)
            atr = _plain(rep.atr, np.float64) if rep.atr is not None else np.zeros(1, dtype=np.float64)
            if rep.use_x:
                xl, xs = _plain(rep.xl, np.bool_), _plain(rep.xs, np.bool_)
            else:
                xl, xs = np.zeros(1, dtype=np.bool_), np.zeros(1, dtype=np.bool_)
            sl = _plain(rep.sl, np.float64)
            gst = np.zeros((len(members), E, S_NSTAT_US))
            gR = np.zeros((len(members), E, M))
            gN = np.zeros((len(members), E, M))
            lv = rep.lvl_args()
            usweep.sweep_block_us_lvl(
                O, H, L, C, sig2d, cand_ptr, cand_idx, px, sl, tp, atr, xl, xs,
                ex["real"], ex["sess"], ex["rcount"], ex["eod"], ex["noentry"], ex["slip_bar"], ex["borrow"],
                ex["nextr"], np.int64(ex["lastreal"]), ts, month_of_bar, entry_mode, np.int64(self.ttl),
                bool(rep.sl_abs), np.int64(rep.tp_mode), bool(rep.use_x), 0.0, np.int64(warm),
                bool(self.end_flat), cfgs, lv[0], lv[1], lv[2], lv[3], lv[4], np.int64(lv[5]), 0, E, gst, gR, gN)
            stats[members] = gst
            mR[members] = gR
            mN[members] = gN
            sl_abs_any = sl_abs_any or bool(rep.sl_abs)

        # ---- 基线配置：逐笔复算并与扫描核对
        bi, be = self.base_idx, self.base_exit
        nb = norms[bi]
        cap = int(np.count_nonzero(nb.sig)) + 1
        trades = np.zeros((cap, T_NCOL), dtype=np.float64)
        info = np.zeros(I_NINFO_US, dtype=np.int64)
        tp_b = _plain(nb.tp, np.float64) if nb.tp is not None else np.zeros(1)
        atr_b = _plain(nb.atr, np.float64) if nb.atr is not None else np.zeros(1)
        if nb.use_x:
            xl_b, xs_b = _plain(nb.xl, np.bool_), _plain(nb.xs, np.bool_)
        else:
            xl_b, xs_b = np.zeros(1, dtype=np.bool_), np.zeros(1, dtype=np.bool_)
        px_b = _plain(nb.px, np.float64) if nb.px is not None else np.zeros(1)
        lv = nb.lvl_args()
        nt = run_one_us_lvl(O, H, L, C, _plain(nb.sig, np.int8), px_b, _plain(nb.sl, np.float64), tp_b, atr_b,
                            xl_b, xs_b, ex["real"], ex["sess"], ex["rcount"], ex["eod"], ex["noentry"],
                            ex["slip_bar"], ex["borrow"], np.int64(ex["lastreal"]), np.int64(entry_mode),
                            np.int64(self.ttl), bool(nb.sl_abs), np.int64(nb.tp_mode), bool(nb.use_x), 0.0,
                            np.int64(warm), bool(self.end_flat), cfgs[be], lv[0], lv[1], lv[2], lv[3], lv[4],
                            np.int64(lv[5]), trades, info)
        nt = int(nt)
        sref = np.zeros(S_NSTAT_US)
        trade_stats_us(trades, nt, sref)
        if not np.array_equal(sref, stats[bi, be]):
            raise EngineInternalError(
                f"引擎内部不一致：币 {sym} 的基线配置在扫描结果与参考撮合上的统计不相等（引擎 bug，不是策略的错）。")
        mr_ref = np.zeros(M)
        mn_ref = np.zeros(M)
        month_sums(trades[:nt], nt, month_of_bar, mr_ref, mn_ref)
        if not (np.array_equal(mr_ref, mR[bi, be]) and np.array_equal(mn_ref, mN[bi, be])):
            raise EngineInternalError(f"引擎内部不一致：币 {sym} 的月度 R / 笔数与参考撮合不符（引擎 bug）。")
        tr = trades[:nt]

        # ---- 分档 / 分方向（按基线逐笔的进场时流动性排名）
        tier_stats = np.zeros((4, S_NSTAT_US))
        tier_mR = np.zeros((4, M))
        tier_mN = np.zeros((4, M))
        side_stats = np.zeros((2, S_NSTAT_US))
        side_mR = np.zeros((2, M))
        side_mN = np.zeros((2, M))
        ent_bar = tr[:, T_ENTRY_BAR].astype(np.int64)
        ext_bar = tr[:, T_EXIT_BAR].astype(np.int64)
        rank_e = rank[ent_bar] if nt else np.zeros(0, dtype=np.int64)
        tiers = prep.tier_of_rank(rank_e) if nt else np.zeros(0, dtype=np.int8)
        for k in range(4):
            sel = tiers == k
            if sel.any():
                sub = np.ascontiguousarray(tr[sel])
                trade_stats_us(sub, sub.shape[0], tier_stats[k])
                month_sums(sub, sub.shape[0], month_of_bar, tier_mR[k], tier_mN[k])
        for si, sel in enumerate([tr[:, T_SIDE] > 0, tr[:, T_SIDE] < 0]) if nt else []:
            if sel.any():
                sub = np.ascontiguousarray(tr[sel])
                trade_stats_us(sub, sub.shape[0], side_stats[si])
                month_sums(sub, sub.shape[0], month_of_bar, side_mR[si], side_mN[si])

        # ---- 仓位输入（逐笔，原始价格；按 (进场时刻, 排名, 币) 排序由调用方完成）
        arrs = None
        if want_trades and nt:
            arrs = self._sizing_arrays(bars, tr, ent_bar, ext_bar, rank_e, st)
        sizing_d = {(bi, be): arrs} if arrs is not None else {}

        # ---- 信息
        info_d = {INFO_NAMES_US[i]: int(info[i]) for i in range(I_NINFO_US)}
        payload = {
            "sym": sym,
            "n_bars": int(n), "n_real": int(ex["real"].sum()), "n_stale": int((~ex["real"]).sum()),
            "first_ts": int(bars.ts[0]), "last_ts": int(bars.ts[-1]),
            "stats": stats, "mR": mR, "mN": mN,
            "tier_stats": tier_stats, "tier_mR": tier_mR, "tier_mN": tier_mN,
            "side_stats": side_stats, "side_mR": side_mR, "side_mN": side_mN,
            "base_mR": mR[bi, be].copy(), "base_mN": mN[bi, be].copy(),
            "info": info_d, "n_sig_raw_base": n_sig_raw[bi], "n_sig_mask_base": n_sig_mask[bi],
            "exit_reasons": {REASONS_US[k]: int((tr[:, T_REASON] == k).sum()) for k in range(len(REASONS_US))},
            "n_sig_raw": n_sig_raw, "n_sig_mask": n_sig_mask,
            "warm": warm, "ctx_warm": int(ctx.warm),
            "sizing": sizing_d, "secs": round(time.perf_counter() - t0, 3),
            "spread_exact": int(st.spread.n_exact), "spread_fallback": int(st.spread.n_tier),
        }
        return payload

    def _sizing_arrays(self, bars, tr, ent_bar, ext_bar, rank_e, st: _RunState) -> dict:
        reason = tr[:, T_REASON].astype(np.int64)
        rf_e = bars.x["raw_factor"][ent_bar]
        rf_x = bars.x["raw_factor"][ext_bar]
        if self.entry == "close":
            ent_t = bars.close_ts[ent_bar]
        else:
            ent_t = bars.ts[ent_bar]
        # 出场时刻取出场 K 线收盘（保守：占用仓位与买力的时间不短于实际）
        ext_t = bars.close_ts[ext_bar]
        cal = st.cal_td
        ent_day = np.searchsorted(cal, bars.td[ent_bar]).astype(np.int64)
        ext_day = np.searchsorted(cal, bars.td[ext_bar]).astype(np.int64)
        return {
            "ent_ts": ent_t.astype(np.int64), "ext_ts": ext_t.astype(np.int64),
            "ent_day": ent_day, "ext_day": ext_day,
            "is_short": tr[:, T_SIDE] < 0,
            "entry_raw": tr[:, T_ENTRY_FILL] * rf_e,
            "exit_raw": tr[:, T_EXIT_FILL] * rf_x,
            "dist_raw": tr[:, T_DIST] * rf_e,
            "gm_ps": tr[:, T_GROSS_MID] * rf_e,
            "slip_ps": tr[:, T_SLIP] * rf_e,
            "fund_ps": tr[:, T_FUNDING] * rf_e,
            "overnight": ent_day != ext_day,
            "R": tr[:, T_R].astype(np.float64),
            "rank": rank_e.astype(np.int64),
            "reason": reason.astype(np.int8),
        }

    # ---------------------------------------------------------------- 审计（dev 段）
    def _audit(self, st_dev: _RunState, mode: str):
        if mode == "off":
            skipped = {"status": "未运行", "detail": "audit=False：已跳过前视与预热审计", "raw": []}
            return {"mode": mode, "data_phase": "dev",
                    "lookahead": dict(skipped, coverage="未运行", coins=[], unaudited=[]),
                    "warmup": dict(skipped)}, None
        syms = self._resolve_symbols("dev", st_dev.universe)
        coins = syms[: max(1, self.audit_symbols)]
        la_rows, wu_rows = [], []
        first_err = None
        bi = self.base_idx
        for sym in coins:
            bars = self._load(sym, self.tf, "dev", st_dev.grant, st_dev)
            if bars.n < 100:
                continue
            # 审计用未屏蔽的 Intent（测的是策略本身，与执行层无关）
            r = _checks.audit_lookahead(self._sig, bars, self.params[bi], norm_kwargs=self._norm_kw(),
                                        n_sig_cuts=AUDIT_NSIG)
            la_rows.append({"sym": sym, "params": self._plabel(self.params[bi]), "status": r["status"], "raw": r})
            if r["status"] == "fail" and first_err is None:
                first_err = LookaheadError(
                    f"前视审计未通过：币 {sym}，参数 {self._plabel(self.params[bi])}。{r.get('hint') or ''}"
                    f"细节：{r.get('detail') or ''}。如确认无误可用 audit='warn' 继续，报告会带警报。")
            ctx0 = USCtx(bars)
            _ = self._signals_for(sym, ctx0, self._norm_kw())  # 确认能跑通
            w = _checks.audit_warmup(self._sig, bars, self.params[bi], warm=max(self.warm, int(ctx0.warm)),
                                     norm_kwargs=self._norm_kw())
            wu_rows.append({"sym": sym, "params": self._plabel(self.params[bi]), "status": w["status"], "raw": w})
            if w["status"] == "fail" and first_err is None:
                first_err = WarmupError(f"预热审计未通过：币 {sym}。{w.get('hint') or ''}细节：{w.get('detail') or ''}。")
        la_st, la_det = _run._audit_agg(la_rows) if la_rows else ("未运行", "没有可审计的币")
        wu_st, wu_det = _run._audit_agg(wu_rows) if wu_rows else ("未运行", "没有可审计的币")
        audit = {
            "mode": mode, "data_phase": "dev",
            "lookahead": {"status": la_st, "detail": la_det, "raw": la_rows,
                          "coverage": f"前视审计覆盖 {len(coins)} 个币（{'、'.join(coins)}），基线参数，"
                                      f"信号根加密截断 {AUDIT_NSIG} 个；全前缀截断随机 6 个 + 末尾点；"
                                      f"会话日界按美东交易日（见 vx/checks.py _day_start）。",
                          "coins": coins, "unaudited": [s for s in self._resolve_symbols("dev", st_dev.universe)
                                                        if s not in coins]},
            "warmup": {"status": wu_st, "detail": wu_det, "raw": wu_rows},
        }
        return audit, first_err

    # ---------------------------------------------------------------- 运行
    def run(self, phase="dev", *, audit=True, workers=None, unlock_note=None, force=False, write=True) -> "USResult":
        t_all = time.perf_counter()
        p = ugd.resolve_phase(phase)
        mode = _audit_mode(audit)
        tm: dict = {}
        uni = udata.load_universe(self.root)
        spread = prep.SpreadTable(udata.load_spread(self.root), uni)
        labels, mo0 = self._phase_months(p)
        start_td, _end_td = ugd.phase_td_bounds(p)
        cal = self._calendar()
        ph_start_ts = None
        ph_start_td = start_td
        if start_td is not None:
            i = int(np.searchsorted(cal["td"], start_td))
            ph_start_ts = int(cal["open_utc"][i]) if i < cal["td"].shape[0] else None
        st_dev = _RunState("dev", ugd.check_access("dev", study_dir=self.dir), labels, mo0, len(labels), uni, spread,
                           cal["td"], cal["open_utc"], None, None)
        t_a = time.perf_counter()
        if p != "dev":
            ugd.precheck(p, study_dir=self.dir, unlock_note=unlock_note, force=force)
        audit_res, err = self._audit(st_dev, mode)
        tm["audit"] = time.perf_counter() - t_a
        if err is not None and mode == "strict":
            if write:
                self._log_blocked(p, audit_res, err)
            raise err
        if p == "dev":
            grant = st_dev.grant
        else:
            grant = ugd.check_access(p, study_dir=self.dir, unlock_note=unlock_note, force=force)
        st = _RunState(p, grant, labels, mo0, len(labels), uni, spread, cal["td"], cal["open_utc"],
                       ph_start_ts, ph_start_td)
        syms = self._resolve_symbols(p, uni)
        if not syms:
            raise USStudyError(f"阶段 {p} 内没有任何币满足 rank ≤ {self.universe_n}。请检查股票池与切分。")
        t_s = time.perf_counter()
        payloads = self._scan(syms, st, workers)
        tm["scan"] = time.perf_counter() - t_s
        keys = self._select_keys(payloads)
        extra = [k for k in keys if k != (self.base_idx, self.base_exit)]
        if extra:
            # 仓位第二遍：一遍扫描同时生成所有入选配置的逐笔（不是每个配置各跑一遍）
            t_s2 = time.perf_counter()
            pass2 = self._scan(syms, st, workers, keys=extra)
            for pl, q in zip(payloads, pass2):
                if pl is not None and q is not None:
                    pl["sizing_extra"] = q["sizing_extra"]
            tm["sizing_pass"] = time.perf_counter() - t_s2
        t_f = time.perf_counter()
        result = self._finish(p, st, syms, payloads, audit_res, mode, write, tm, t_all, keys)
        tm["report"] = time.perf_counter() - t_f
        result.timings = {k: round(v, 3) for k, v in tm.items()}
        result.timings["total"] = round(time.perf_counter() - t_all, 3)
        result.elapsed_s = result.timings["total"]
        return result

    def _scan(self, syms, st: _RunState, workers, keys=None):
        out = []
        if workers and int(workers) > 1 and len(syms) > 1 and "fork" in mp.get_all_start_methods():
            _WORKER["study"] = self
            _WORKER["state"] = st
            _WORKER["keys"] = keys
            ctx = mp.get_context("fork")
            with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
                for pl in ex.map(_worker_call, syms, chunksize=max(1, len(syms) // (4 * int(workers)))):
                    out.append(pl)
            _WORKER.clear()
        else:
            for s in syms:
                out.append(self._symbol_payload(s, st, keys=keys))
                gc.collect()   # 同上：回收循环引用
        return out

    def _select_keys(self, payloads) -> list:
        """仓位入选配置：基线 + （sizing_on='topk' 时）合并口径下按平均 R 排名的前 K 个（去重，需笔数 >= min_trades）。"""
        bi, be = self.base_idx, self.base_exit
        done = [pl for pl in payloads if pl is not None]
        if self.sizing_on == "base" or not done:
            return [(bi, be)]
        E = len(self.exits)
        S_all = np.stack([pl["stats"] for pl in done])
        D = _stats.derive(_stats.pool_trades(S_all, axis=0)[..., :S_NSTAT])
        mean = np.asarray(D["mean_R"], dtype=np.float64).reshape(-1)
        n = np.asarray(D["n"], dtype=np.float64).reshape(-1)
        base_c = bi * E + be
        order = [c for c in range(mean.shape[0])
                 if c != base_c and n[c] >= self.min_trades and np.isfinite(mean[c])]
        order.sort(key=lambda c: (-mean[c], c))
        return [(bi, be)] + [divmod(c, E) for c in order[: self.sizing_topk]]

    def _config_label(self, key) -> str:
        g, e = key
        return f"{self._plabel(self.params[g])} / {self.exits.labels()[e]}"

    def _finish(self, p, st, syms, payloads, audit_res, mode, write, tm, t_all, keys=None) -> "USResult":
        from vx.us import report as _rep
        bi, be = self.base_idx, self.base_exit
        E = len(self.exits)
        G = len(self.params)
        M = len(st.labels)
        done = [(s, pl) for s, pl in zip(syms, payloads) if pl is not None]
        names = [s for s, _ in done]
        pls = [pl for _, pl in done]
        nsym = len(pls)
        if nsym == 0:
            raise USStudyError("所有币在该阶段都没有数据。")
        S_all = np.stack([pl["stats"] for pl in pls])                        # (nsym, G, E, 24)
        mR_all = np.stack([pl["mR"] for pl in pls])                           # (nsym, G, E, M)
        mN_all = np.stack([pl["mN"] for pl in pls])
        base_mR = np.stack([pl["base_mR"] for pl in pls])                     # (nsym, M)
        base_mN = np.stack([pl["base_mN"] for pl in pls])
        base_stat = S_all[:, bi, be, :]                                       # (nsym, 24)
        per_sym = {}
        for k, s in enumerate(names):
            d = _stats.derive(base_stat[k, :S_NSTAT])
            m = {kk: _f(v) for kk, v in d.items()}
            m["n"] = int(round(m["n"])) if np.isfinite(m["n"]) else 0
            m["cluster_t"] = _f(_stats.cluster_t(base_mR[k], base_mN[k])[0])
            per_sym[s] = m
        # 合并（基线）
        pooled_stat = _stats.pool_trades(S_all[:, bi, be, :], axis=0)
        pooled = {kk: _f(v) for kk, v in _stats.derive(pooled_stat[:S_NSTAT]).items()}
        pooled["n"] = int(round(pooled["n"]))
        pm_R = base_mR.sum(axis=0)
        pm_N = base_mN.sum(axis=0)
        pooled["cluster_t"] = _f(_stats.cluster_t(pm_R, pm_N)[0])
        pooled["ci_lo"], pooled["ci_hi"] = (_f(x) for x in _stats.block_bootstrap_ci(pm_R, pm_N))
        means = np.array([per_sym[s]["mean_R"] for s in names], dtype=np.float64)
        ns = np.array([per_sym[s]["n"] for s in names], dtype=np.float64)
        eq_mean, eq_used = _stats.equal_weight(means, ns, self.min_trades, axis=0)
        equal = {"mean_R": _f(eq_mean), "n_used": int(round(_f(eq_used)))}
        # 分档 / 分方向
        tier_stat = _stats.pool_trades(np.stack([pl["tier_stats"] for pl in pls]), axis=0)   # (4, 24)
        tier_mR = sum(pl["tier_mR"] for pl in pls)
        tier_mN = sum(pl["tier_mN"] for pl in pls)
        side_stat = _stats.pool_trades(np.stack([pl["side_stats"] for pl in pls]), axis=0)
        side_mR = sum(pl["side_mR"] for pl in pls)
        side_mN = sum(pl["side_mN"] for pl in pls)
        tiers = {}
        for k, lab in enumerate(prep.TIER_LABELS):
            d = {kk: _f(v) for kk, v in _stats.derive(tier_stat[k][:S_NSTAT]).items()}
            d["n"] = int(round(d["n"]))
            d["cluster_t"] = _f(_stats.cluster_t(tier_mR[k], tier_mN[k])[0])
            d["by_year"] = _stats.by_year(tier_mR[k], tier_mN[k], st.labels)
            tiers[lab] = d
        sides = {}
        for k, lab in enumerate(("多", "空")):
            d = {kk: _f(v) for kk, v in _stats.derive(side_stat[k][:S_NSTAT]).items()}
            d["n"] = int(round(d["n"]))
            d["cluster_t"] = _f(_stats.cluster_t(side_mR[k], side_mN[k])[0])
            sides[lab] = d
        by_year = _stats.by_year(pm_R, pm_N, st.labels)
        # 网格（合并口径）
        Dpool = _stats.derive(_stats.pool_trades(S_all, axis=0)[..., :S_NSTAT])
        grid_mean = np.asarray(Dpool["mean_R"], dtype=np.float64)
        grid_n = np.asarray(Dpool["n"], dtype=np.float64)
        qual = (grid_n >= self.min_trades) & np.isfinite(grid_mean)
        order = sorted([c for c in range(G * E) if qual.reshape(-1)[c]],
                       key=lambda c: (-grid_mean.reshape(-1)[c], c))
        top = []
        for c in order[:10]:
            i, e = divmod(c, E)
            top.append({"label": f"{self._plabel(self.params[i])} / {self.exits.labels()[e]}",
                        "mean_R": _f(grid_mean[i, e]), "n": int(round(grid_n[i, e])),
                        "t": _f(_stats.cluster_t(np.asarray(sum(pl["mR"][i, e] for pl in pls)),
                                                 np.asarray(sum(pl["mN"][i, e] for pl in pls)))[0]),
                        "is_base": (i == bi and e == be)})
        n_qual = int(qual.sum())
        # 警报（按分档）
        tier_labels = list(prep.TIER_LABELS[:3])
        tv = {k: np.array([tiers[l][k] for l in tier_labels], dtype=np.float64)
              for k in ("n", "mean_R", "t_R", "gross_bp", "cost_bp", "mean_ret_bp")}
        tmR = np.stack([np.asarray(tier_mR[k]) for k in range(3)])
        tmN = np.stack([np.asarray(tier_mN[k]) for k in range(3)])
        flags = _stats.make_flags(tier_labels, tv["n"], tv["mean_R"], tv["t_R"], tv["gross_bp"], tv["cost_bp"],
                                  tv["mean_ret_bp"], month_R=tmR, month_n=tmN, min_trades=self.min_trades,
                                  funding=None, costs=None, info=None,
                                  audit={"lookahead": {"status": audit_res["lookahead"]["status"],
                                                       "detail": audit_res["lookahead"]["detail"]},
                                         "warmup": {"status": audit_res["warmup"]["status"],
                                                    "detail": audit_res["warmup"]["detail"]}},
                                  tf=self.tf)
        info_tot = {k: sum(pl["info"][k] for pl in pls) for k in INFO_NAMES_US}
        exit_reasons = {k: int(sum(pl.get("exit_reasons", {}).get(k, 0) for pl in pls)) for k in REASONS_US}
        exit_reasons = {k: v for k, v in exit_reasons.items() if v}
        if "placeholder" in self.costs.borrow_status and info_tot.get("borrow_charges", 0) > 0:
            flags.append(_stats.Flag("注意", "BORROW_PLACEHOLDER",
                                     f"隔夜融券计费 {info_tot['borrow_charges']} 次，借券年化 "
                                     f"{self.costs.short_borrow_annual:.2%} 为占位值（{self.costs.borrow_status}）"))
        if info_tot.get("bad_orders", 0):
            flags.append(_stats.Flag("注意", "BAD_ORDERS",
                                     f"非法委托 {info_tot['bad_orders']} 个（止损无效或委托价在错误一侧），已作废"))
        flags.sort(key=lambda f: 0 if f.level == "警报" else 1)
        # 仓位：每个入选配置 × 完整仓位网格（权益 × 风险/名义 × 并发 × PDT）
        keys = list(keys) if keys else [(bi, be)]
        cost_t = (self.costs.per_share, self.costs.min_per_order, self.costs.max_pct_of_value,
                  self.costs.clearing_per_share, self.costs.clearing_min, self.costs.sec_fee_rate,
                  self.costs.finra_taf_per_share, self.costs.finra_taf_max, self.costs.cat_fee_per_share)
        sizing_results = []
        configs = []
        n_trades_base = 0
        for key in keys:
            arrs_list = []
            for k, pl in enumerate(pls):
                a = pl.get("sizing", {}).get(key)
                if a is None:
                    a = pl.get("sizing_extra", {}).get(key)
                if a is None or a["ent_ts"].shape[0] == 0:
                    continue
                a = dict(a)
                a["sym"] = np.full(a["ent_ts"].shape[0], k, dtype=np.int64)
                arrs_list.append(a)
            if arrs_list:
                cat = {kk: np.concatenate([a[kk] for a in arrs_list]) for kk in arrs_list[0]}
                order_idx = _sizing_order(cat["ent_ts"], cat["rank"], cat["sym"])
                arrs = {kk: np.ascontiguousarray(v[order_idx]) for kk, v in cat.items() if kk != "reason"}
            else:
                arrs = {kk: np.zeros(0, dtype=np.int64) for kk in
                        ("ent_ts", "ext_ts", "ent_day", "ext_day", "rank", "sym")}
                arrs.update({kk: np.zeros(0, dtype=np.float64) for kk in
                             ("entry_raw", "exit_raw", "dist_raw", "gm_ps", "slip_ps", "fund_ps")})
                arrs["is_short"] = np.zeros(0, dtype=bool)
                arrs["overnight"] = np.zeros(0, dtype=bool)
            nt_key = int(arrs["ent_ts"].shape[0])
            if key == (bi, be):
                n_trades_base = nt_key
            pooled_n = int(round(float(grid_n[key[0], key[1]])))
            cfg_label = self._config_label(key)
            configs.append({"label": cfg_label, "key": [int(key[0]), int(key[1])], "n_pooled": pooled_n,
                            "role": "基线" if key == (bi, be) else "入选"})
            for cfg in self.sizing_cfgs:
                row = usizing.run_sizing(arrs, cost_t, cfg, self.bp)
                row["config"] = cfg_label
                row["config_key"] = [int(key[0]), int(key[1])]
                row["sizing"] = cfg["label"]
                row["n_pooled"] = pooled_n
                sizing_results.append(row)
        n_sig_total = int(sum(pl["n_sig_raw_base"] for pl in pls))
        n_sig_mask = int(sum(pl["n_sig_mask_base"] for pl in pls))
        coverage = {
            "symbols": nsym, "universe_n": self.universe_n, "phase": p,
            "stale_bars": int(sum(pl["n_stale"] for pl in pls)), "bars": int(sum(pl["n_bars"] for pl in pls)),
            "spread_exact": int(sum(pl["spread_exact"] for pl in pls)) if pls else 0,
            "spread_fallback": int(sum(pl["spread_fallback"] for pl in pls)) if pls else 0,
            "signals_raw_base": n_sig_total, "signals_after_mask_base": n_sig_mask,
            "base_trades": n_trades_base,
        }
        grid_info = {"n_sig": G, "n_exit": E, "n_configs": G * E, "n_sizing": len(self.sizing_cfgs),
                     "n_sizing_configs": len(keys),
                     "n_runs": nsym * G * E, "min_trades": self.min_trades, "n_qualified": n_qual}
        R = {
            "name": self.name, "hypothesis": self.hypothesis, "summary": self.summary, "phase": p,
            "tf": self.tf, "entry": self.entry, "generated_utc": _now_iso(), "timeframe": self.tf,
            "universe_n": self.universe_n, "base_label": self._base_label(), "symbols": names,
            "costs": {"status": self.costs.status, "borrow": self.costs.short_borrow_annual,
                      "borrow_status": self.costs.borrow_status, "spread_source": self.costs.spread_source,
                      "spread_apply": self.costs.spread_apply},
            "exits": {"flat_at_close": self.exits.flat_at_close, "no_entry_last_min": self.exits.no_entry_last_min},
            "pooled": pooled, "equal": equal, "tiers": tiers, "sides": sides, "by_year": by_year,
            "per_symbol": per_sym, "top": top, "n_qualified": n_qual, "grid_info": grid_info,
            "flags": flags, "audit": {"lookahead": audit_res["lookahead"], "warmup": audit_res["warmup"],
                                      "data_phase": "dev", "phase": p},
            "coverage": coverage, "sizing": sizing_results, "info": info_tot, "exit_reasons": exit_reasons,
            "configs": configs, "sizing_on": self.sizing_on, "sizing_topk": self.sizing_topk,
        }
        # 基线：掩码后的实际成交情况；注意 bad_orders 等在 flags 中已体现
        report_path = results_path = None
        stamp = _stamp()
        if write:
            rdir = self._out_dir() / "reports"
            report_path = _rep.write(R, rdir / f"{self.name}_{p}_{stamp}.md")
            results_path = self._write_results(p, stamp, names, S_all, mR_all, mN_all, st.labels, per_sym, R)
        result = USResult(self, p, R, report_path, results_path, st, flags, audit_res)
        if write:
            rec = {
                "time_utc": _now_iso(), "study": self.name, "phase": p, "hypothesis": self.hypothesis,
                "market": "us", "tf": self.tf, "universe_n": self.universe_n, "symbols": nsym,
                "entry": self.entry, "costs": {"status": self.costs.status, "borrow_status": self.costs.borrow_status},
                "n_sig": G, "n_exit": E, "n_configs": G * E, "n_sizing": len(self.sizing_cfgs),
                "n_runs": nsym * G * E,
                "n_trials_cum": _prior_trials_all(self.dir) + G * E + len(self.sizing_cfgs),
                "signals_sha1": self._signals_sha1(), "status": "ok",
                "audit": {"lookahead": audit_res["lookahead"]["status"], "warmup": audit_res["warmup"]["status"],
                          "data_phase": "dev"},
                "base": {"label": self._base_label(), "n": pooled["n"], "mean_R": pooled["mean_R"],
                         "t_R": pooled.get("t_R")},
                "flags": [f.code for f in flags],
                "report": str(report_path), "results": None if results_path is None else str(results_path),
                "elapsed_s": round(time.perf_counter() - t_all, 3), "source": "cli",
            }
            _append_line(self._exp_path(), rec)
        return result

    def _write_results(self, p, stamp, names, S_all, mR_all, mN_all, labels, per_sym, R) -> Path:
        rdir = self.dir / "results"
        rdir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.name}_{p}_{stamp}"
        npz = _unique_path(rdir / f"{stem}.npz")
        np.savez(npz, stats=S_all.astype(np.float64), month_R=mR_all.astype(np.float64),
                 month_n=mN_all.astype(np.float64), symbols=np.array(names, dtype=str),
                 month_labels=np.array(labels, dtype=str))
        csv_path = _unique_path(rdir / f"{stem}_per_symbol.csv")
        cols = ["symbol", "n", "mean_R", "t_R", "cluster_t", "win_rate", "gross_bp", "cost_bp", "mean_ret_bp",
                "frac_sl", "frac_tp", "frac_eod", "frac_end"]
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for s in names:
                m = per_sym[s]
                w.writerow([s] + [m.get(c, "") if c != "symbol" else s for c in cols[1:]])
        meta = {"name": self.name, "phase": p, "tf": self.tf, "universe_n": self.universe_n,
                "base_label": self._base_label(), "generated_utc": _now_iso(), "per_symbol_csv": str(csv_path),
                "sizing": [{k: v for k, v in s.items() if k not in ("daily_pnl", "qty", "acc")}
                           for s in R["sizing"]],
                "tiers": {k: {kk: vv for kk, vv in v.items() if kk != "by_year"} for k, v in R["tiers"].items()},
                "flags": [{"level": f.level, "code": f.code, "text": f.text} for f in R["flags"]],
                "coverage": R["coverage"], "costs": R["costs"], "exits": R["exits"]}
        npz.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=_json_default),
                                            encoding="utf-8")
        return npz

    def _log_blocked(self, p, audit_res, err):
        rec = {"time_utc": _now_iso(), "study": self.name, "phase": p, "hypothesis": self.hypothesis,
               "market": "us", "tf": self.tf, "n_sig": 0, "n_exit": 0, "n_configs": 0,
               "planned_configs": len(self.params) * len(self.exits), "n_runs": 0,
               "n_trials_cum": _prior_trials_all(self.dir), "signals_sha1": self._signals_sha1(),
               "status": "blocked_lookahead" if isinstance(err, LookaheadError) else "blocked_warmup",
               "error": str(err), "audit": {"lookahead": audit_res["lookahead"]["status"],
                                            "warmup": audit_res["warmup"]["status"]}, "report": None}
        _append_line(self._exp_path(), rec)

    # ---------------------------------------------------------------- 其他入口（命令行用）
    def audit_only(self, workers=None) -> int:
        uni = udata.load_universe(self.root)
        labels, mo0 = self._phase_months("dev")
        cal = self._calendar()
        st_dev = _RunState("dev", ugd.check_access("dev", study_dir=self.dir), labels, mo0, len(labels), uni,
                           prep.SpreadTable(udata.load_spread(self.root), uni), cal["td"], cal["open_utc"],
                           None, None)
        audit_res, _ = self._audit(st_dev, "warn")
        print(f"【审计】{self.name}（dev，基线 {self._base_label()}）")
        print(f"  前视审计：{audit_res['lookahead']['status']}（{audit_res['lookahead']['detail']}）")
        print(f"    覆盖：{audit_res['lookahead'].get('coverage', '')}")
        print(f"  预热审计：{audit_res['warmup']['status']}（{audit_res['warmup']['detail']}）")
        bad = audit_res["lookahead"]["status"] == "失败" or audit_res["warmup"]["status"] == "失败"
        return 1 if bad else 0

    def trades_only(self, sym: str, workers=None):
        res = self.run("dev", audit="strict", workers=workers, write=False)
        return res.trades(sym)

    def base_trades(self, sym: str, phase="dev") -> list:
        """基线配置在某币上的逐笔（list[dict]，时间为 UTC 字符串）。只跑这一个币，不写任何文件。"""
        p = ugd.resolve_phase(phase)
        uni = udata.load_universe(self.root)
        labels, mo0 = self._phase_months(p)
        cal = self._calendar()
        grant = ugd.check_access(p, study_dir=self.dir) if p != "dev" else ugd.check_access("dev", study_dir=self.dir)
        st = _RunState(p, grant, labels, mo0, len(labels), uni, prep.SpreadTable(udata.load_spread(self.root), uni),
                       cal["td"], cal["open_utc"], None, None)
        pl = self._symbol_payload(str(sym).upper(), st)
        a = None if pl is None else pl["sizing"].get((self.base_idx, self.base_exit))
        if a is None:
            return []
        out = []
        for i in range(a["ent_ts"].shape[0]):
            out.append({"side": "空" if a["is_short"][i] else "多", "entry_utc": _utc(a["ent_ts"][i]),
                        "exit_utc": _utc(a["ext_ts"][i]), "reason": REASONS_US[int(a["reason"][i])],
                        "reason_cn": REASONS_CN_US[int(a["reason"][i])], "R": float(a["R"][i]),
                        "entry_raw": float(a["entry_raw"][i]), "exit_raw": float(a["exit_raw"][i]),
                        "rank": int(a["rank"][i])})
        return out


def _run_trades(nb, O, H, L, C, ex, cfg_row, warm, entry_mode, ttl, end_flat) -> np.ndarray:
    """单个 (信号组, 出场配置) 的逐笔成交（参考撮合 run_one_us），返回 trades[:nt] 拷贝。"""
    cap = int(np.count_nonzero(nb.sig)) + 1
    trades = np.zeros((cap, T_NCOL), dtype=np.float64)
    info = np.zeros(I_NINFO_US, dtype=np.int64)
    tp_b = _plain(nb.tp, np.float64) if nb.tp is not None else np.zeros(1)
    atr_b = _plain(nb.atr, np.float64) if nb.atr is not None else np.zeros(1)
    if nb.use_x:
        xl_b, xs_b = _plain(nb.xl, np.bool_), _plain(nb.xs, np.bool_)
    else:
        xl_b, xs_b = np.zeros(1, dtype=np.bool_), np.zeros(1, dtype=np.bool_)
    px_b = _plain(nb.px, np.float64) if nb.px is not None else np.zeros(1)
    lv = nb.lvl_args()
    nt = run_one_us_lvl(O, H, L, C, _plain(nb.sig, np.int8), px_b, _plain(nb.sl, np.float64), tp_b, atr_b,
                        xl_b, xs_b, ex["real"], ex["sess"], ex["rcount"], ex["eod"], ex["noentry"],
                        ex["slip_bar"], ex["borrow"], np.int64(ex["lastreal"]), np.int64(entry_mode),
                        np.int64(ttl), bool(nb.sl_abs), np.int64(nb.tp_mode), bool(nb.use_x), 0.0,
                        np.int64(warm), bool(end_flat), cfg_row, lv[0], lv[1], lv[2], lv[3], lv[4],
                        np.int64(lv[5]), trades, info)
    return trades[:int(nt)].copy()


def _sizing_order(ent_ts, rank, sym) -> np.ndarray:
    """逐笔排序：进场时刻 → 股票池排名 → 币序号（确定性，同时点不依赖内存顺序）。"""
    return np.lexsort((np.asarray(sym), np.asarray(rank), np.asarray(ent_ts)))


def _utc(ms) -> str:
    return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _worker_call(sym):
    out = _WORKER["study"]._symbol_payload(sym, _WORKER["state"], keys=_WORKER.get("keys"))
    gc.collect()   # 信号数组之间有循环引用：不手动回收的话，1m 数据每只股票残留约 1.3 GB（12-13 在真实数据上实测）
    return out


class USResult:
    """美股运行结果句柄（与 vx.run.Result 的常用接口对齐：table / trades / base_label / timings）。"""

    def __init__(self, study, phase, R, report_path, results_path, st, flags, audit):
        self._study = study
        self.name = study.name
        self.phase = phase
        self.tf = study.tf
        self.base_label = study._base_label()
        self.report = R
        self.report_path = report_path
        self.results_path = results_path
        self.flags = flags
        self.audit = audit
        self.timings = {}
        self.elapsed_s = 0.0
        self.sizing = R["sizing"]
        self.pooled = R["pooled"]
        self.tiers = R["tiers"]
        self.sides = R["sides"]

    def trades(self, sym) -> list:
        return self._study.base_trades(sym, self.phase)

    def table(self) -> str:
        R = self.report
        lines = [f"【{self.name}】{self.phase}段 ｜ 周期 {self.tf} ｜ 股票池 rank≤{R['universe_n']} ｜ 基线：{self.base_label}"]
        head = f"{'分档':<10}{'笔数':>10}{'平均R':>10}{'t':>8}{'胜率':>8}{'毛bp':>9}{'成本bp':>9}"
        lines.append(head)
        lines.append("-" * len(head))
        for lab, d in R["tiers"].items():
            lines.append(f"{lab:<10}{_fx(d.get('n'), '.0f'):>10}{_fx(d.get('mean_R'), '+.3f'):>10}"
                         f"{_fx(d.get('t_R'), '+.2f'):>8}{_fx(d.get('win_rate', float('nan')) * 100, '.1f'):>8}"
                         f"{_fx(d.get('gross_bp'), '+.1f'):>9}{_fx(d.get('cost_bp'), '.1f'):>9}")
        p = R["pooled"]
        lines.append(f"{'合并':<10}{_fx(p.get('n'), '.0f'):>10}{_fx(p.get('mean_R'), '+.3f'):>10}"
                     f"{_fx(p.get('t_R'), '+.2f'):>8}{_fx(p.get('win_rate', float('nan')) * 100, '.1f'):>8}"
                     f"{_fx(p.get('gross_bp'), '+.1f'):>9}{_fx(p.get('cost_bp'), '.1f'):>9}")
        lines.append("")
        lines.append("警报与注意：" + ("（无）" if not self.flags else ""))
        for f in self.flags:
            lines.append(f"  [{f.level}] {f.code}：{f.text}")
        if self.sizing:
            lines.append("")
            lines.append("仓位（前 5 行）：")
            for s in self.sizing[:5]:
                lines.append(f"  {s['config']} ｜ {s['sizing']}：入选 {s['n_taken']}，"
                             f"CAGR {_fx(s.get('cagr', float('nan')) * 100, '+.1f')}%，"
                             f"MDD {_fx(s.get('mdd', 0) * 100, '.1f')}%")
        lines.append("")
        lines.append(f"审计：前视 {self.audit['lookahead']['status']}；预热 {self.audit['warmup']['status']}")
        if self.report_path:
            lines.append(f"报告：{self.report_path}")
        return "\n".join(lines)


def _fx(x, spec) -> str:
    if x is None:
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    return format(v, spec).replace("-", "−")

