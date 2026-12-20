"""vx 集成层：Exits（出场网格）、Study（一次研究的声明与运行）、Result（结果句柄）、main（命令行）。

Study.run 的流程：
  阶段锁（guard.check_access 只调一次，拿 Grant）→ 加载各币 → 策略函数逐个参数组合求 Intent 并 normalize
  → 预热长度与资金费 → 前视 / 预热审计（不过则在撮合之前中止，并记入实验记录）
  → 按「信号组 × 出场配置」用 sweep 扫描 → 基线配置用参考内核逐笔复算并核对
  → 统计与警报 → 稳健性与账户层（随机进场对照、DSR、dev 段滚动前推、MAE/MFE 与杠杆、组合；都是事后计算）
  → 写报告（Markdown + HTML）/ 结果 / experiments.jsonl（只追加）。

撮合语义见 docs/SEMANTICS.md；本文件不实现任何撮合细节。所有用户可见的报错都是中文。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import io
import itertools
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vx import account as _account
from vx import checks as _checks
from vx import config as cfg
from vx import control as _control
from vx import data as _data
from vx import guard as _guard
from vx import intent as _intent
from vx import report as _report
from vx import stats as _stats
from vx._layout import (
    C_BE_OFF, C_BE_R, C_NCFG, C_PT_FRAC, C_PT_R, C_SL_MULT, C_TIME_MINR, C_TIME_N, C_TP_R,
    C_TRAIL_MULT, C_TRAIL_START, ENTRY_MODES, I_NINFO, INFO_NAMES, REASONS, REASONS_CN, S_NSTAT,
    R_END, TP_ABS, TP_DIST, TP_NONE, TP_R, T_DIST, T_ENTRY_BAR, T_ENTRY_FILL, T_R, T_REASON, T_NCOL, TRADE_COLS,
    LVL_OFF, LVL_CLOSE, LVL_MODES,
)
from vx.checks import LookaheadError, WarmupError
from vx.ctx import Ctx
from vx.guard import PhaseLocked
from vx.intent import IntentError, Params

__all__ = ["Exits", "Study", "Result", "main", "StrategyError", "EngineInternalError"]

_TP_NAME = {TP_NONE: "none", TP_R: "R", TP_DIST: "dist", TP_ABS: "abs"}
_ENTRY_NAME = {code: name for name, code in ENTRY_MODES.items()}
_LVL_NAME = {code: name for name, code in LVL_MODES.items()}


def exit_reason_counts(reason_col, names) -> dict:
    """逐笔平仓原因代码 → {原因名: 笔数}（只列出现过的原因，按代码顺序）。"""
    codes = np.asarray(reason_col).astype(np.int64)
    out = {}
    for k in range(len(names)):
        c = int((codes == k).sum())
        if c:
            out[names[k]] = c
    return out
_AUDIT_ZH = {"pass": "通过", "fail": "失败", "skipped": "未运行"}
_PHASE_CN = {"dev": "开发", "val": "验证", "ref": "参考", "fwd": "前向"}
_EXIT_FIELDS = ("sl_mult", "tp_R", "be_R", "trail", "time_stop", "partial")
_MS_HOUR = 3_600_000
_MS_DAY = 86_400_000
_TOP_IN_REPORT = 10
_TOP_KEPT = 50
_AUDIT_MAX_COINS = 3          # 前视审计最多覆盖的币数（优先 BTC、ETH，再按列表顺序）
_AUDIT_NSIG_BASE = 32         # 基线参数的信号根加密截断数（checks.audit_lookahead 的 n_sig_cuts）
_AUDIT_NSIG_EDGE = 8          # 网格首尾两组参数的信号根加密截断数
_AUDIT_THREADS = 8            # 审计线程数上限：每个币一个线程（各自构造 Ctx）。要求策略函数不依赖可变的全局状态
_PREP_THREADS = 8             # 准备阶段（加载 + 求 Intent）线程数上限：每个币一个线程
_END_HEAVY_SHARE = 0.20       # 段末强平那一笔 |R| 占该币 Σ|R| 的比例超过它就报 END_HEAVY
_WF_DEFAULT = {"train": 24, "test": 6}      # dev 段滚动前推的默认窗口（月）
_PORTFOLIO_KEYS = {"init", "risk", "max_pos", "leverage", "mmr"}
_CONTROL_PCT = 0.95           # 基线 mean R 低于随机对照的这个分位 → NOT_BEYOND_RANDOM
_DSR_MIN = 0.95               # DSR 低于它 → DSR_FAIL


class StrategyError(RuntimeError):
    """策略函数（signals）运行时抛出异常。报错包含币种、参数组合与原始异常。"""


class EngineInternalError(RuntimeError):
    """引擎内部不一致（扫描结果与参考内核不符）。这是引擎的 bug，不是策略的错。"""


# ====================================================================== 小工具
def _is_num(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _num_s(x) -> str:
    """数字的短写法：2.0 -> '2'，1.5 -> '1.5'，inf -> 'inf'（repr 保证互不相同）。"""
    x = float(x)
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if x.is_integer():
        return str(int(x))
    return repr(x)


def _utc_str(ms) -> str:
    return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def _utc_day(ms) -> str:
    return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"无法序列化的类型：{type(o).__name__}")


def _unique_path(p: Path) -> Path:
    """已存在则加 _2、_3 后缀；绝不覆盖。"""
    cand = p
    k = 2
    while cand.exists():
        cand = p.with_name(f"{p.stem}_{k}{p.suffix}")
        k += 1
    return cand


def _plain(a, dtype) -> np.ndarray:
    """拷贝成可写、C 连续的普通 ndarray（避免 memmap / 只读视图进入 numba）。"""
    return np.array(a, dtype=dtype, order="C", copy=True)


def _arr_eq(x, y) -> bool:
    x = np.asarray(x)
    y = np.asarray(y)
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.dtype.kind == "f":
        return bool(np.array_equal(x, y, equal_nan=True))
    return bool(np.array_equal(x, y))


def _same_rest(a, b) -> bool:
    """两个 NormIntent 除 sig 外是否完全相同（相同的才能放进同一组一起扫描）。"""
    if bool(a.sl_abs) != bool(b.sl_abs) or int(a.tp_mode) != int(b.tp_mode) or bool(a.use_x) != bool(b.use_x):
        return False
    if int(a.lvl_mode) != int(b.lvl_mode):
        return False
    for name in ("sl", "tp", "px", "atr", "xl", "xs", "lvl_l", "lvl_s", "lsn_l", "lsn_s", "lchk"):
        x, y = getattr(a, name), getattr(b, name)
        if x is y:
            continue
        if x is None or y is None:
            return False
        if not _arr_eq(x, y):
            return False
    return True


def _arr_sig(a, memo: dict):
    """数组的廉价指纹：dtype、形状、约 4096 个等距抽样元素的哈希。同一个数组对象只算一次。
    只用来分桶；桶内仍用 _same_rest 精确比较，所以指纹碰撞不影响结果。"""
    if a is None:
        return None
    k = id(a)
    if k not in memo:
        x = np.asarray(a).reshape(-1)
        step = max(1, x.shape[0] // 4096)
        h = hashlib.blake2b(np.ascontiguousarray(x[::step]).tobytes(), digest_size=12).digest()
        memo[k] = (str(x.dtype), x.shape[0], h, a)        # 保存 a 本身，防止 id 被复用
    return memo[k][:3]


def _norm_key(nm, memo: dict) -> tuple:
    """NormIntent 除 sig 外的分桶键。"""
    return (bool(nm.sl_abs), int(nm.tp_mode), bool(nm.use_x), int(nm.lvl_mode),
            tuple(_arr_sig(getattr(nm, name), memo)
                  for name in ("sl", "tp", "px", "atr", "xl", "xs", "lvl_l", "lvl_s", "lsn_l", "lsn_s", "lchk")))


def _group_norms(norms) -> list:
    """返回 [[组内的参数下标...], ...]：组内除 sig 外完全相同。先按抽样指纹分桶，再精确确认；
    组的顺序与成员顺序与逐个两两比较的结果相同（按第一次出现排序）。"""
    buckets: dict = {}
    memo: dict = {}
    reps: list = []
    groups: list = []
    for i, nm in enumerate(norms):
        cand = buckets.setdefault(_norm_key(nm, memo), [])
        for gi in cand:
            if _same_rest(reps[gi], nm):
                groups[gi].append(i)
                break
        else:
            cand.append(len(reps))
            reps.append(nm)
            groups.append([i])
    return groups


def _tupleize(v):
    if isinstance(v, list):
        return tuple(_tupleize(x) for x in v)
    return v


def _match_exit(dicts: list, spec: dict, what: str) -> int:
    """按 dict 找出场配置下标。只需写出能唯一确定配置的字段（没写的字段不限）；必须恰好匹配一组。"""
    fields = set(dicts[0]) if dicts else set()
    unknown = sorted(set(spec) - fields)
    if unknown:
        raise ValueError(f"{what} 里有未知字段 {unknown}；可用字段：{sorted(fields)}。")
    target = {k: _tupleize(v) for k, v in spec.items()}
    hits = [i for i, d in enumerate(dicts) if all(d[k] == v for k, v in target.items())]
    if not hits:
        raise ValueError(f"{what} {spec!r} 不在 Exits 的网格里（请从 exits 的组合中取）。")
    if len(hits) > 1:
        free = sorted(k for k in fields - set(spec) if len({repr(dicts[i][k]) for i in hits}) > 1)
        raise ValueError(f"{what} {spec!r} 匹配到 {len(hits)} 组出场配置，请补上字段 {free} 以唯一确定。")
    return hits[0]


def _prior_trials(path: Path) -> int:
    """读 experiments.jsonl 里此前所有记录的 n_configs 之和。坏行直接报错（少算试验次数是更严重的错）。"""
    if not path.exists():
        return 0
    total = 0
    with path.open(encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(
                    f"{path} 第 {ln} 行不是合法 JSON，无法统计累计试验次数（为免少算，停止运行）。"
                    "修复：检查该行（不要删除或改写已有记录，只能修复格式）。") from e
            total += int(rec.get("n_configs") or 0)
    return total


UI_SUBDIR = Path("results") / "ui"          # 界面（vx.ui）发起的运行：报告、结果、实验记录都放这里
UI_EXP_NAME = "experiments_ui.jsonl"


def _trial_files(study_dir) -> list:
    """累计试验次数要合计的全部实验记录：命令行的 experiments.jsonl + 界面的 results/ui/experiments_ui.jsonl。"""
    d = Path(study_dir)
    return [d / "experiments.jsonl", d / UI_SUBDIR / UI_EXP_NAME]


def _prior_trials_all(study_dir) -> int:
    return sum(_prior_trials(f) for f in _trial_files(study_dir))


def _append_line(path: Path, rec: dict) -> None:
    """只追加一行 JSON。绝不改写或删除已有行。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False, default=_json_default)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _audit_agg(rows: list) -> tuple:
    """把若干次审计的原始 status 聚合为中文状态与说明。"""
    sts = [r["status"] for r in rows]
    n_pass = sts.count("pass")
    n_fail = sts.count("fail")
    n_skip = sts.count("skipped")
    if n_fail:
        st = "失败"
    elif n_pass:
        st = "通过"
    else:
        st = "未运行"
    bad = [f"{r['sym']}（参数 {r['params']}）" for r in rows if r["status"] == "fail"]
    detail = f"{n_pass} 项通过、{n_fail} 项失败、{n_skip} 项未运行（共 {len(sts)} 项）"
    if bad:
        detail += "；失败：" + "、".join(bad)
    return st, detail


# ====================================================================== 出场配置
def _grid_list(name: str, x) -> list:
    if isinstance(x, list):
        if not x:
            raise ValueError(f"Exits 的 {name} 是空列表。至少给一个取值；不需要时写 None。")
        return list(x)
    return [x]


def _chk_pos(name: str, v, *, allow_none: bool):
    if v is None and allow_none:
        return None
    if not (_is_num(v) and math.isfinite(v) and v > 0):
        extra = "（None 表示关闭）" if allow_none else ""
        raise ValueError(f"Exits 的 {name} 取值必须是 > 0 的有限数{extra}，收到 {v!r}。")
    return float(v)


def _chk_trail(v):
    if v is None:
        return None
    if isinstance(v, tuple) and len(v) == 2:
        return (_chk_pos("trail 的 start_R", v[0], allow_none=False),
                _chk_pos("trail 的 atr_mult", v[1], allow_none=False))
    raise ValueError(
        "Exits 的 trail 取值是 None 或 (start_R, atr_mult) 二元组，例如 (2.0, 3.0)；"
        f"要扫多组请写成列表，例如 [None, (2.0, 3.0)]。收到 {v!r}。")


def _chk_time(v):
    if v is None:
        return None
    if isinstance(v, tuple) and len(v) == 2:
        n, mr = v
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"Exits 的 time_stop 元组第一个值必须是 >= 1 的整数（持仓 bar 数），收到 {n!r}。")
        if not _is_num(mr) or math.isnan(mr):
            raise ValueError(f"Exits 的 time_stop 元组第二个值必须是数字（浮动 R 门槛，+inf 表示无条件），收到 {mr!r}。")
        return (int(n), float(mr))
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
        raise ValueError(
            "Exits 的 time_stop 取值是 None、整数 n（>= 1，无条件时间止损）或 (n, min_R) 元组；"
            f"收到 {v!r}。")
    return int(v)


def _chk_partial(v):
    if v is None:
        return None
    if isinstance(v, tuple) and len(v) == 2:
        frac, at = v
        if not (_is_num(frac) and math.isfinite(frac) and 0 < frac < 1):
            raise ValueError(f"Exits 的 partial 比例 frac 必须在 (0, 1) 之间，收到 {frac!r}。")
        return (float(frac), _chk_pos("partial 的 at_R", at, allow_none=False))
    raise ValueError(f"Exits 的 partial 取值是 None 或 (frac, at_R) 二元组，例如 (0.5, 1.0)；收到 {v!r}。")


def _exit_label(combo, be_off: float) -> str:
    sl, tp, be, tr, tm, pt = combo
    parts = [f"sl{_num_s(sl)}"]
    if tp is not None:
        parts.append(f"tp{_num_s(tp)}")
    if be is not None:
        parts.append(f"be{_num_s(be)}" + (f"/off{_num_s(be_off)}" if be_off else ""))
    if tr is not None:
        parts.append(f"trail({_num_s(tr[0])},{_num_s(tr[1])})")
    if tm is not None:
        if isinstance(tm, tuple):
            parts.append(f"time({tm[0]},{_num_s(tm[1])})")
        else:
            parts.append(f"time({tm})")
    if pt is not None:
        parts.append(f"pt({_num_s(pt[0])}@{_num_s(pt[1])})")
    return " ".join(parts)


class Exits:
    """出场配置网格。每个参数可以是单值或 list（网格维度）；网格按 itertools.product 顺序展开。

    sl_mult：止损距离乘数（> 0）；tp_R：止盈 R 倍数；be_R：保本触发 R；be_off：保本偏移（单值，>= 0）；
    trail：None 或 (start_R, atr_mult)；time_stop：None、整数 n，或 (n, min_R)（整数 n = 无条件）；
    partial：None 或 (frac, at_R)，0 < frac < 1。
    """

    def __init__(self, sl_mult=1.0, tp_R=None, be_R=None, be_off=0.0, trail=None, time_stop=None, partial=None):
        raw = {
            "sl_mult": [_chk_pos("sl_mult", v, allow_none=False) for v in _grid_list("sl_mult", sl_mult)],
            "tp_R": [_chk_pos("tp_R", v, allow_none=True) for v in _grid_list("tp_R", tp_R)],
            "be_R": [_chk_pos("be_R", v, allow_none=True) for v in _grid_list("be_R", be_R)],
            "trail": [_chk_trail(v) for v in _grid_list("trail", trail)],
            "time_stop": [_chk_time(v) for v in _grid_list("time_stop", time_stop)],
            "partial": [_chk_partial(v) for v in _grid_list("partial", partial)],
        }
        for k, lst in raw.items():
            for i, v in enumerate(lst):
                if any(v == w for w in lst[:i]):
                    raise ValueError(f"Exits 的 {k} 里有重复取值 {v!r}，请去掉重复项。")
        if isinstance(be_off, list):
            raise ValueError("Exits 的 be_off 只能是单个数值（保本偏移不参与网格），不能是 list。")
        if not (_is_num(be_off) and math.isfinite(be_off) and be_off >= 0):
            raise ValueError(f"Exits 的 be_off 必须是 >= 0 的有限数，收到 {be_off!r}。")
        self._lists = raw
        self.be_off = float(be_off)
        self._combos = list(itertools.product(*[raw[k] for k in _EXIT_FIELDS]))
        self._labels = [_exit_label(c, self.be_off) for c in self._combos]
        if len(set(self._labels)) != len(self._labels):   # 理论上不会发生，保险起见
            raise ValueError("Exits 生成的配置标签重复，请检查取值。")

    def __len__(self) -> int:
        return len(self._combos)

    def __repr__(self) -> str:
        return f"Exits(共 {len(self)} 组出场配置)"

    @property
    def uses_trail(self) -> bool:
        return any(c[3] is not None for c in self._combos)

    @property
    def uses_tp_R(self) -> bool:
        return any(c[1] is not None for c in self._combos)

    @property
    def sl_mult_varies(self) -> bool:
        return len(self._lists["sl_mult"]) > 1

    def labels(self) -> list:
        return list(self._labels)

    def dicts(self) -> list:
        out = []
        for sl, tp, be, tr, tm, pt in self._combos:
            out.append({"sl_mult": sl, "tp_R": tp, "be_R": be, "be_off": self.be_off,
                        "trail": tr, "time_stop": tm, "partial": pt})
        return out

    def cfgs(self) -> np.ndarray:
        """float64[E, C_NCFG]，NaN = 该功能关闭（语义见 _layout.py）。"""
        out = np.full((len(self._combos), C_NCFG), np.nan, dtype=np.float64)
        out[:, C_BE_OFF] = self.be_off
        out[:, C_TIME_MINR] = np.inf
        for i, (sl, tp, be, tr, tm, pt) in enumerate(self._combos):
            out[i, C_SL_MULT] = sl
            if tp is not None:
                out[i, C_TP_R] = tp
            if be is not None:
                out[i, C_BE_R] = be
            if tr is not None:
                out[i, C_TRAIL_START], out[i, C_TRAIL_MULT] = tr
            if tm is not None:
                if isinstance(tm, tuple):
                    out[i, C_TIME_N], out[i, C_TIME_MINR] = tm[0], tm[1]
                else:
                    out[i, C_TIME_N], out[i, C_TIME_MINR] = tm, np.inf
            if pt is not None:
                out[i, C_PT_FRAC], out[i, C_PT_R] = pt
        return out


# ====================================================================== 研究
_NAME_RE = re.compile(r"[a-z0-9_]+")
_ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _parse_date_ms(s: str) -> int:
    try:
        dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError) as e:
        raise ValueError(f"trade_start 必须是 'YYYY-MM-DD'（UTC），收到 {s!r}。") from e
    return int(dt.timestamp() * 1000)


class Study:
    """一次研究的声明。构造时做全部静态校验；run() 才加载数据、扫描与写输出。"""

    def __new__(cls, *args, market="crypto", **kwargs):
        # market="us"：返回美股研究对象（vx/us/study.py 的 USStudy，参数与用法见 docs/US.md）；默认仍是加密货币
        if market == "us":
            from vx.us.study import USStudy
            return USStudy(*args, **kwargs)
        if market != "crypto":
            raise ValueError(f"market 只能是 'crypto'（默认）或 'us'，收到 {market!r}。")
        return super().__new__(cls)

    def __init__(self, name, signals, *, hypothesis, tf, symbols, grid=None, base=None, exits=None,
                 base_exit=None, entry="close", ttl=1, costs="default", dir=None, warm=0, trade_start=None,
                 end_flat=True, on_conflict="raise", min_trades=30, summary=None, market="crypto",
                 control=100, wf=None, portfolio=None, html=True):
        # ---- 名字与假设
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ValueError(f"研究名 name={name!r} 不合法：只能用小写字母、数字和下划线，例如 donchian_demo。")
        self.name = name
        if not isinstance(hypothesis, str) or len("".join(hypothesis.split())) < 10:
            raise ValueError("先写假设再看数据：谁被迫交易、为什么、预期方向。"
                             "hypothesis 必填，去掉空白后至少 10 个字符。")
        self.hypothesis = hypothesis.strip()
        if summary is not None and not isinstance(summary, str):
            raise ValueError("summary 必须是字符串（用大白话写：做什么、什么时候进、什么时候出），或不填。")
        self.summary = summary.strip() if isinstance(summary, str) and summary.strip() else None
        self._ui = None          # vx.ui 设置：{"overrides": {...}, "job": ...}；None = 命令行运行
        if not callable(signals):
            raise ValueError("signals 必须是函数 signals(ctx, p) -> vx.Intent。")
        self.signals = signals

        # ---- 周期与币种
        try:
            self.tf = cfg.norm_tf(tf)
        except ValueError as e:
            raise ValueError(str(e)) from None
        if isinstance(symbols, str) or not symbols:
            raise ValueError("symbols 必须是非空列表，例如 ['BTC', 'ETH']。")
        syms: list = []
        for s in symbols:
            short = cfg.short_sym(s)
            if short in syms:
                raise ValueError(f"symbols 里有重复的币：{short}。")
            self._check_source(short)
            syms.append(short)
        self.symbols = syms

        # ---- 信号网格与基线参数
        self.grid_names, self.grid_values, combos, self.base_idx = self._expand_grid(grid, base)
        self.params = []
        for c in combos:
            try:
                self.params.append(Params(**c))
            except ValueError as e:
                raise ValueError(f"参数名不合法：{e}") from None

        # ---- 出场网格与基线出场
        if exits is None:
            exits = Exits()
        if not isinstance(exits, Exits):
            raise ValueError("exits 必须是 vx.Exits(...) 实例。")
        self.exits = exits
        self.base_exit = self._resolve_base_exit(base_exit)

        # ---- 进场、成本与其他选项
        if not isinstance(entry, str) or entry not in ENTRY_MODES:
            raise ValueError(f"entry 必须是 {list(ENTRY_MODES)} 之一，收到 {entry!r}。")
        self.entry = entry
        if isinstance(ttl, bool) or not isinstance(ttl, (int, np.integer)) or ttl < 1:
            raise ValueError(f"ttl 必须是 >= 1 的整数（委托有效 bar 数），收到 {ttl!r}。")
        self.ttl = int(ttl)
        try:
            cfg.load_costs(costs)
        except KeyError as e:
            raise ValueError(str(e).strip("'\"")) from None
        self.costs = costs
        if isinstance(warm, bool) or not isinstance(warm, (int, np.integer)) or warm < 0:
            raise ValueError(f"warm 必须是 >= 0 的整数，收到 {warm!r}。")
        self.warm = int(warm)
        self.trade_start = trade_start
        self._trade_start_ms = None if trade_start is None else _parse_date_ms(trade_start)
        if not isinstance(end_flat, bool):
            raise ValueError(f"end_flat 必须是 True / False，收到 {end_flat!r}。")
        self.end_flat = end_flat
        if on_conflict not in ("raise", "flat", "long", "short"):
            raise ValueError(f"on_conflict 必须是 'raise' / 'flat' / 'long' / 'short' 之一，收到 {on_conflict!r}。")
        self.on_conflict = on_conflict
        if isinstance(min_trades, bool) or not isinstance(min_trades, (int, np.integer)) or min_trades < 1:
            raise ValueError(f"min_trades 必须是 >= 1 的整数，收到 {min_trades!r}。")
        self.min_trades = int(min_trades)

        # ---- 稳健性与账户层（事后计算，不改撮合结果）
        if isinstance(control, bool) or not isinstance(control, (int, np.integer)) or control < 0:
            raise ValueError(f"control 必须是 >= 0 的整数（随机进场对照的抽样次数，0 = 关闭），收到 {control!r}。")
        self.control = int(control)
        if wf is None or wf is False:
            self.wf = wf
        elif isinstance(wf, dict) and set(wf) <= {"train", "test"} and all(
                isinstance(wf.get(k, 1), (int, np.integer)) and not isinstance(wf.get(k, 1), bool)
                and wf.get(k, 1) >= 1 for k in ("train", "test")):
            self.wf = {"train": int(wf.get("train", _WF_DEFAULT["train"])), "test": int(wf.get("test", _WF_DEFAULT["test"]))}
        else:
            raise ValueError(f"wf 必须是 None（自动）、False（关闭）或 dict(train=月数, test=月数)，收到 {wf!r}。")
        if portfolio is not None:
            if not isinstance(portfolio, dict) or not set(portfolio) <= _PORTFOLIO_KEYS:
                raise ValueError(f"portfolio 必须是 dict，键只能是 {sorted(_PORTFOLIO_KEYS)}，收到 {portfolio!r}。")
            portfolio = dict(portfolio)
        self.portfolio = portfolio
        if not isinstance(html, bool):
            raise ValueError(f"html 必须是 True / False，收到 {html!r}。")
        self.html = html

        # ---- 输出目录：默认是定义 signals 的源文件所在目录
        if dir is None:
            try:
                src = inspect.getsourcefile(signals) or inspect.getfile(signals)
                dir = Path(src).resolve().parent
            except (TypeError, OSError):
                dir = Path.cwd()
        self.dir = Path(dir)

    # ---- 输出位置：命令行运行写在研究目录；界面运行写在 results/ui/（与命令行运行分开）
    def _out_dir(self) -> Path:
        return self.dir / UI_SUBDIR if self._ui is not None else self.dir

    def _exp_path(self) -> Path:
        return self.dir / UI_SUBDIR / UI_EXP_NAME if self._ui is not None else self.dir / "experiments.jsonl"

    def _ui_fields(self) -> dict:
        if self._ui is None:
            return {"source": "cli"}
        return {"source": "ui", "overrides": self._ui.get("overrides"), "job": self._ui.get("job")}

    def __repr__(self) -> str:
        return f"Study({self.name!r}, tf={self.tf}, symbols={self.symbols}, 组合 {len(self.params)} × 出场 {len(self.exits)})"

    # ------------------------------------------------------------ 静态校验辅助
    def _check_source(self, short: str) -> None:
        tf = self.tf
        if cfg.source_entry(short, tf) is None:
            lower = [t for t in cfg.registered_tfs(short)
                     if cfg.TF_MS[t] < cfg.TF_MS[tf] and cfg.TF_MS[tf] % cfg.TF_MS[t] == 0]
            if not lower:
                raise ValueError(f"币 {short} 没有 {tf} 数据登记（项目的 sources 登记文件，见 vx.yaml 的 sources）。"
                                 f"该币已登记周期：{cfg.registered_tfs(short)}。")
        if cfg.source_entry(short, "funding") is None:
            raise ValueError(f"币 {short} 没有资金费登记（sources.yaml 中缺 funding 项）。")

    @staticmethod
    def _expand_grid(grid, base):
        if grid is None:
            if base is None:
                return [], [], [{}], 0
            if not isinstance(base, dict):
                raise ValueError("base 必须是 dict，例如 dict(don=40, ema=200)。")
            return [], [], [dict(base)], 0
        if not isinstance(grid, dict) or not grid:
            raise ValueError("grid 必须是非空 dict：参数名 → 取值列表，例如 dict(don=[20, 40], ema=[100, 200])。")
        names = list(grid)
        values = []
        for k in names:
            if not isinstance(k, str) or not _ID_RE.fullmatch(k):
                raise ValueError(f"grid 的参数名 {k!r} 不合法：要求是普通标识符（字母、数字、下划线）。")
            vs = grid[k]
            if isinstance(vs, (str, dict)) or not isinstance(vs, (list, tuple)) or not vs:
                raise ValueError(f"grid 的 {k} 必须是非空列表，例如 [20, 40]；收到 {vs!r}。")
            values.append(list(vs))
        combos = [dict(zip(names, vals)) for vals in itertools.product(*values)]
        keys = [repr(sorted(c.items())) for c in combos]
        if len(set(keys)) != len(keys):
            raise ValueError("grid 里有重复取值，请去掉重复项。")
        if base is None:
            return names, values, combos, 0
        if not isinstance(base, dict):
            raise ValueError("base 必须是 dict，且是网格里的一个组合。")
        for i, c in enumerate(combos):
            if c == base:
                return names, values, combos, i
        raise ValueError(f"base {base!r} 不是网格里的一个组合（网格参数名 {names}）。"
                         "base 必须从 grid 的取值中取出。")

    def _resolve_base_exit(self, base_exit) -> int:
        E = len(self.exits)
        if base_exit is None:
            return 0
        if isinstance(base_exit, dict):
            return _match_exit(self.exits.dicts(), base_exit, "base_exit")
        if isinstance(base_exit, bool) or not isinstance(base_exit, (int, np.integer)):
            raise ValueError("base_exit 必须是整数下标或 Exits.dicts() 中的一项（dict）。")
        if not 0 <= int(base_exit) < E:
            raise ValueError(f"base_exit={base_exit} 越界：出场配置共 {E} 组，下标从 0 到 {E - 1}。")
        return int(base_exit)

    # ------------------------------------------------------------ 运行辅助
    def _plabel(self, params) -> str:
        d = params.as_dict()
        if not d:
            return "（无参数）"
        return "|".join(f"{k}={v}" for k, v in d.items())

    def _base_label(self) -> str:
        return f"{self._plabel(self.params[self.base_idx])} / {self.exits.labels()[self.base_exit]}"

    def _norm_kw(self) -> dict:
        return dict(entry=self.entry, uses_trail=self.exits.uses_trail, uses_tp_R=self.exits.uses_tp_R,
                    sl_mult_varies=self.exits.sl_mult_varies, on_conflict=self.on_conflict)

    def _signals_sha1(self) -> str:
        try:
            src = inspect.getsource(self.signals)
            return hashlib.sha1(src.encode("utf-8")).hexdigest()
        except (OSError, TypeError):
            code = getattr(self.signals, "__code__", None)
            raw = code.co_code if code is not None else repr(self.signals).encode("utf-8")
            return hashlib.sha1(raw).hexdigest()

    def _one_intent(self, sym, ctx, params, norm_kw):
        label = self._plabel(params)
        try:
            it = self.signals(ctx, params)
        except IntentError as e:
            raise IntentError(f"币 {sym}、参数 {label}：{e}") from e
        except Exception as e:  # noqa: BLE001 —— 包装成带上下文的中文错误
            raise StrategyError(
                f"策略函数在币 {sym}、参数 {label} 上抛出异常：{type(e).__name__}: {str(e).rstrip('。')}。"
                "请检查 signals 里的代码（常见：数组长度不一致、用了未定义的名字、布尔与数值混用）。"
            ) from e
        try:
            return _intent.normalize(it, ctx, **norm_kw)
        except IntentError as e:
            raise IntentError(f"币 {sym}、参数 {label}：{e}") from e

    # ------------------------------------------------------------ 第一步：加载与求意图
    def _prepare_one(self, sym, p, grant, start_ms, end_ms, norm_kw) -> tuple:
        """单个币：加载 K 线与资金费、逐个参数求 Intent、定预热。返回 (数据字典, 加载耗时, 信号耗时)。"""
        t0 = time.perf_counter()
        b = _data.load_bars(sym, self.tf, p, grant=grant)
        if end_ms is not None and b.n and int(b.ts[-1]) >= end_ms:
            b = b.window(None, end_ms)
        if b.n == 0:
            raise _data.DataError(f"币 {sym} 在 {self.tf} 上没有数据（阶段 {p}）。请检查源数据与阶段切分。")
        fts, frate = _data.load_funding(sym, p, grant=grant)
        cost = cfg.cost_for(sym, self.costs)
        fc = cost["funding"]
        rate, cov = _data.funding_rate_array(
            b, fts, frate,
            default_rate=float(fc["default_rate"]),
            interval_ms=int(round(float(fc["interval_hours"]) * _MS_HOUR)),
            missing=str(fc["missing"]))
        t_load = time.perf_counter() - t0

        t1 = time.perf_counter()
        ctx = Ctx(b)
        norms = [self._one_intent(sym, ctx, params, norm_kw) for params in self.params]
        t_sig = time.perf_counter() - t1

        ts_idx = 0 if self._trade_start_ms is None else int(np.searchsorted(b.ts, self._trade_start_ms, "left"))
        ph_idx = 0 if start_ms is None else int(np.searchsorted(b.ts, start_ms, "left"))
        ctx_txt = ("信号指标预热：" + ctx.warm_reasons[0][1]) if ctx.warm_reasons else "信号指标预热"
        options = [
            (int(self.warm), f"Study(warm={self.warm})"),
            (int(ctx.warm), ctx_txt),
            (ts_idx, f"trade_start={self.trade_start}"),
            (ph_idx, f"阶段起点 {p} = {_utc_day(start_ms)}" if start_ms is not None else "阶段起点（dev 无）"),
        ]
        warm_bars, warm_reason = options[0]
        for v, why in options[1:]:
            if v > warm_bars:
                warm_bars, warm_reason = v, why
        if warm_bars == 0:
            warm_reason = "无额外预热"
        d = {"bars": b, "norms": norms, "rate": rate, "cov": cov, "cost": cost,
             "warm": int(warm_bars), "warm_reason": warm_reason, "ctx_warm": int(ctx.warm),
             "ts_idx": ts_idx, "ph_idx": ph_idx,
             "signal_stats": [_intent.signal_stats(nm, ctx) for nm in norms]}
        return d, t_load, t_sig

    def _prepare(self, p: str, grant, tm: dict, on_ready=None) -> dict:
        """各币并行准备（每个币一个线程、各自的 Ctx；numpy 运算会释放 GIL）。结果按 symbols 顺序排列，
        与串行逐字节相同。on_ready 在每个币准备好时调用（流水线：该币的审计可以先开始）。"""
        start_ms, end_ms = _guard.phase_bounds_ms(p)
        norm_kw = self._norm_kw()
        tm.setdefault("load", 0.0)
        tm.setdefault("signals", 0.0)
        out: dict = {}
        n_thr = min(len(self.symbols), _PREP_THREADS)
        with ThreadPoolExecutor(max_workers=max(1, n_thr)) as ex:
            futs = {ex.submit(self._prepare_one, sym, p, grant, start_ms, end_ms, norm_kw): sym for sym in self.symbols}
            errs: dict = {}
            for fu in as_completed(futs):
                sym = futs[fu]
                try:
                    d, t_load, t_sig = fu.result()
                except Exception as e:      # 先收齐，再按币的顺序报第一个错误（与线程完成先后无关）
                    errs[sym] = e
                    continue
                tm["load"] += t_load
                tm["signals"] += t_sig
                out[sym] = d
                if on_ready is not None and not errs:
                    on_ready(sym, d)
        if errs:
            raise errs[next(s for s in self.symbols if s in errs)]
        return {sym: out[sym] for sym in self.symbols}

    # ------------------------------------------------------------ 第二步：审计
    def _audit_plan(self) -> dict:
        coins = self._audit_coins()
        return {"norm_kw": self._norm_kw(), "coins": coins, "coin_set": set(coins), "pars": self._audit_params()}

    def _audit_one(self, sym, d, plan) -> tuple:
        """单个币的审计：前视（仅覆盖的币，多个参数）+ 预热（基线）。互不依赖，可并行（numpy 计算释放 GIL）。"""
        la = []
        if sym in plan["coin_set"]:
            for i, nsig in plan["pars"]:
                r = _checks.audit_lookahead(self.signals, d["bars"], self.params[i], norm_kwargs=plan["norm_kw"],
                                            n_sig_cuts=nsig, full=d["norms"][i], full_warm=d["ctx_warm"])
                la.append((i, nsig, r))
        r = _checks.audit_warmup(self.signals, d["bars"], self.params[self.base_idx], warm=d["warm"],
                                 norm_kwargs=plan["norm_kw"], full=d["norms"][self.base_idx])
        return la, r

    def _audit_pipeline(self, mode: str):
        """返回 (pool, pre, on_ready)：on_ready 在每个币准备好时提交该币的审计任务；mode off 时全部为 None。"""
        if mode == "off":
            return None, None, None
        plan = self._audit_plan()
        pool = ThreadPoolExecutor(max_workers=max(1, min(len(self.symbols), _AUDIT_THREADS)))
        pre: dict = {}

        def on_ready(sym, d):
            pre[sym] = pool.submit(self._audit_one, sym, d, plan)
        return pool, pre, on_ready

    def _audit(self, per, mode: str, tm: dict, data_phase: str = "dev", pre=None, t0=None):
        """返回 (audit 字典, 第一个失败的异常对象或 None)。strict 模式下由调用方决定是否抛出。
        data_phase：审计所用数据的阶段（val / ref 时为 dev，审计不在被锁阶段的数据上做）。
        pre：流水线已提交的 {sym: Future}（由 _audit_pipeline 产生）；为 None 时在这里并行计算。"""
        t0 = time.perf_counter() if t0 is None else t0
        if mode == "off":
            skipped = {"status": "未运行", "detail": "audit=False：已跳过前视与预热审计（报告标注 AUDIT_SKIPPED）",
                       "raw": []}
            tm["audit"] = 0.0
            return {"mode": mode, "data_phase": data_phase,
                    "lookahead": dict(skipped, coverage="未运行", coins=[], unaudited=list(self.symbols)),
                    "warmup": dict(skipped)}, None

        la_rows: list = []
        wu_rows: list = []
        first_la = None
        first_wu = None
        # 前视审计：只在前 _AUDIT_MAX_COINS 个币上做（BTC、ETH 优先）；每币审基线（48 个信号根截断）+ 网格首尾两组（16 个）
        plan = self._audit_plan()
        coins = plan["coins"]
        pars = plan["pars"]
        if pre is None:
            with ThreadPoolExecutor(max_workers=min(len(self.symbols), _AUDIT_THREADS)) as ex:
                outs = dict(zip(self.symbols, ex.map(lambda s: self._audit_one(s, per[s], plan), self.symbols)))
        else:
            outs = {sym: pre[sym].result() for sym in self.symbols}
        # 前视：按 coins 顺序（BTC、ETH 优先）登记；预热：按 symbols 顺序
        for sym in coins:
            for i, nsig, r in outs[sym][0]:
                la_rows.append({"sym": sym, "params": self._plabel(self.params[i]), "n_sig_cuts": nsig,
                                "status": r["status"], "raw": r})
                if r["status"] == "fail" and first_la is None:
                    first_la = LookaheadError(
                        f"前视审计未通过：币 {sym}，参数 {self._plabel(self.params[i])}。"
                        f"{r.get('hint') or ''}细节：{r.get('detail') or ''}。"
                        "如确认无误可用 audit=\"warn\" 继续，但报告会带红色警报。")
        for sym in self.symbols:
            r = outs[sym][1]
            wu_rows.append({"sym": sym, "params": self._plabel(self.params[self.base_idx]),
                            "status": r["status"], "raw": r})
            if r["status"] == "fail" and first_wu is None:
                first_wu = WarmupError(
                    f"预热审计未通过：币 {sym}，参数 {self._plabel(self.params[self.base_idx])}，"
                    f"声明预热 {per[sym]['warm']} 根。{r.get('hint') or ''}细节：{r.get('detail') or ''}。"
                    "如确认无误可用 audit=\"warn\" 继续，但报告会带红色警报。")
        la_st, la_det = _audit_agg(la_rows)
        wu_st, wu_det = _audit_agg(wu_rows)
        unaud = [s for s in self.symbols if s not in coins]
        pdesc = "、".join(f"{self._plabel(self.params[i])}（n_sig_cuts={nsig}"
                         + ("，基线" if i == self.base_idx else "") + "）" for i, nsig in pars)
        coverage = (f"前视审计覆盖币 {'、'.join(coins)}（共 {len(coins)} 个，未覆盖：{'、'.join(unaud) or '无'}）；"
                    f"参数：{pdesc}。预热审计覆盖全部 {len(self.symbols)} 个币的基线参数。")
        audit = {
            "mode": mode,
            "data_phase": data_phase,
            "lookahead": {"status": la_st, "detail": la_det, "raw": la_rows, "coverage": coverage,
                          "coins": coins, "unaudited": unaud},
            "warmup": {"status": wu_st, "detail": wu_det, "raw": wu_rows},
        }
        tm["audit"] = time.perf_counter() - t0
        return audit, (first_la or first_wu)

    def _audit_coins(self) -> list:
        pri = [s for s in ("BTC", "ETH") if s in self.symbols]
        rest = [s for s in self.symbols if s not in pri]
        return (pri + rest)[:_AUDIT_MAX_COINS]

    def _audit_params(self) -> list:
        """[(参数下标, n_sig_cuts)]：基线 _AUDIT_NSIG_BASE；网格首尾两组（与基线不同的那几组）_AUDIT_NSIG_EDGE。"""
        out = [(self.base_idx, _AUDIT_NSIG_BASE)]
        for i in sorted({0, len(self.params) - 1}):
            if i != self.base_idx:
                out.append((i, _AUDIT_NSIG_EDGE))
        return out

    # ------------------------------------------------------------ 第三步：扫描
    def _scan_start(self, per: dict, mob: dict, M: int, workers, tm: dict) -> dict:
        from vx import sweep   # 延迟导入：numba 冷启动较慢，只在真正扫描时加载

        t0 = time.perf_counter()
        E = len(self.exits)
        n_sig = len(self.params)
        n_sym = len(self.symbols)
        stats = np.zeros((n_sym, n_sig, E, S_NSTAT), dtype=np.float64)
        mR = np.zeros((n_sym, n_sig, E, M), dtype=np.float64)
        mN = np.zeros((n_sym, n_sig, E, M), dtype=np.float64)
        cfgs = np.ascontiguousarray(self.exits.cfgs(), dtype=np.float64)
        n_w = int(workers) if workers else (os.cpu_count() or 1)
        chunk = max(1, E // (4 * n_w))
        slices = [(lo, min(lo + chunk, E)) for lo in range(0, E, chunk)]

        jobs = []
        for si, sym in enumerate(self.symbols):
            d = per[sym]
            b = d["bars"]
            c = d["cost"]
            ts = _plain(b.ts, np.int64)
            O, H, L, C = _plain(b.o, np.float64), _plain(b.h, np.float64), _plain(b.l, np.float64), _plain(b.c, np.float64)
            rate = _plain(d["rate"], np.float64)
            for members in _group_norms(d["norms"]):
                norms_g = [d["norms"][i] for i in members]
                rep = norms_g[0]
                sig2d = np.ascontiguousarray(np.stack([nm.sig for nm in norms_g]), dtype=np.int8)
                cand_ptr, cand_idx = sweep.build_candidates(sig2d)
                px = _plain(rep.px, np.float64) if rep.px is not None else np.zeros(1, dtype=np.float64)
                tp = _plain(rep.tp, np.float64) if rep.tp is not None else np.zeros(1, dtype=np.float64)
                atr = _plain(rep.atr, np.float64) if rep.atr is not None else np.zeros(1, dtype=np.float64)
                if rep.use_x:
                    xl, xs = _plain(rep.xl, np.bool_), _plain(rep.xs, np.bool_)
                else:
                    xl, xs = np.zeros(1, dtype=np.bool_), np.zeros(1, dtype=np.bool_)
                sl = _plain(rep.sl, np.float64)
                args = (ts, O, H, L, C, sig2d, cand_ptr, cand_idx, px, sl, tp, atr, xl, xs, rate,
                        mob[sym], ENTRY_MODES[self.entry], int(self.ttl), bool(rep.sl_abs), int(rep.tp_mode),
                        bool(rep.use_x), float(c["fee_taker"]), float(c["fee_maker"]), float(c["slip"]),
                        float(c["slip_limit"]), int(d["warm"]), bool(self.end_flat), False, cfgs,
                        *rep.lvl_args())
                jobs.append((si, np.asarray(members, dtype=np.int64), args, len(members),
                             np.zeros((len(members), E, S_NSTAT)), np.zeros((len(members), E, M)),
                             np.zeros((len(members), E, M))))

        # 扫描在后台线程池里跑（内核 nogil）；调用方可在此期间跑审计，然后 _scan_wait 收结果或 _scan_discard 丢弃
        ex = ThreadPoolExecutor(max_workers=n_w)
        futs = []
        for si, idx, args, G, st, mRg, mNg in jobs:
            for lo, hi in slices:
                futs.append(ex.submit(sweep.sweep_block_lvl, *args, lo, hi, st, mRg, mNg))
        return {"ex": ex, "futs": futs, "jobs": jobs, "stats": stats, "mR": mR, "mN": mN, "t0": t0, "tm": tm}

    def _scan_wait(self, h: dict):
        try:
            for fu in h["futs"]:
                fu.result()
        finally:
            h["ex"].shutdown(wait=True)
        for si, idx, args, G, st, mRg, mNg in h["jobs"]:
            h["stats"][si, idx] = st
            h["mR"][si, idx] = mRg
            h["mN"][si, idx] = mNg
        h["tm"]["scan"] = time.perf_counter() - h["t0"]   # 从启动到收完的墙钟时间（与审计并发，可能与 audit 重叠）
        return h["stats"], h["mR"], h["mN"]

    def _scan_discard(self, h: dict) -> None:
        """严格模式审计失败：取消还没开始的任务，等在跑的任务结束，丢弃全部结果。"""
        for fu in h["futs"]:
            fu.cancel()
        h["ex"].shutdown(wait=True)

    # ------------------------------------------------------------ 第四步：基线逐笔复算与核对
    def _sim_kwargs(self, d, nm, cfg_row) -> dict:
        """kernel.simulate 除 K 线与 sig 之外的全部参数（基线复算与随机对照共用）。"""
        c = d["cost"]
        lv = nm.lvl_args()
        lvk = {} if lv[5] == LVL_OFF else dict(
            lvl_long=lv[0], lvl_short=lv[1], lvl_since_long=lv[2], lvl_since_short=lv[3],
            lvl_check=(lv[4] if lv[5] == LVL_CLOSE else None), lvl_mode=_LVL_NAME[lv[5]])
        return dict(
            sl=nm.sl, cfg=cfg_row, px=nm.px, tp=nm.tp, atr=nm.atr,
            xl=(nm.xl if nm.use_x else None), xs=(nm.xs if nm.use_x else None),
            rate=d["rate"], entry_mode=_ENTRY_NAME[ENTRY_MODES[self.entry]], ttl=self.ttl,
            sl_abs=bool(nm.sl_abs), tp_mode=_TP_NAME[int(nm.tp_mode)],
            fee_taker=c["fee_taker"], fee_maker=c["fee_maker"], slip=c["slip"], slip_limit=c["slip_limit"],
            warm=int(d["warm"]), end_flat=bool(self.end_flat), legacy_funding=False, **lvk)

    def _baseline(self, per: dict, stats, mR, mN, mob: dict, M: int, tm: dict) -> dict:
        from vx import kernel

        t0 = time.perf_counter()
        cfgs = self.exits.cfgs()
        bi, be = self.base_idx, self.base_exit
        out: dict = {}
        for si, sym in enumerate(self.symbols):
            d = per[sym]
            b = d["bars"]
            nm = d["norms"][bi]
            trades, info_v = kernel.simulate(b.ts, b.o, b.h, b.l, b.c, nm.sig, **self._sim_kwargs(d, nm, cfgs[be]))
            nt = int(trades.shape[0])
            sref = np.zeros(S_NSTAT, dtype=np.float64)
            kernel.trade_stats(trades, nt, sref)
            if not np.array_equal(sref, stats[si, bi, be]):
                raise EngineInternalError(
                    f"引擎内部不一致：币 {sym} 的基线配置在扫描结果与参考内核上的统计不相等。"
                    "这是引擎 bug（不是策略的错），请把本次运行的 signals 与参数发给维护者。")
            mr_ref = np.zeros(M, dtype=np.float64)
            mn_ref = np.zeros(M, dtype=np.float64)
            kernel.month_sums(trades, nt, mob[sym], mr_ref, mn_ref)
            if not (np.array_equal(mr_ref, mR[si, bi, be]) and np.array_equal(mn_ref, mN[si, bi, be])):
                raise EngineInternalError(f"引擎内部不一致：币 {sym} 的月度 R / 笔数与参考内核不符（引擎 bug）。")
            out[sym] = {"trades": trades, "info": kernel.info_to_dict(info_v)}
        tm["baseline"] = time.perf_counter() - t0
        return out

    # ------------------------------------------------------------ 第五步：统计
    def _sym_metrics(self, stat_vec, mRv, mNv, Rarr) -> dict:
        d = _stats.derive(stat_vec)
        out = {k: _f(v) for k, v in d.items()}
        out["n"] = int(round(_f(d["n"])))
        out["n_long"] = int(round(_f(d["n_long"])))
        out["n_short"] = int(round(_f(d["n_short"])))
        out["max_consec_loss"] = int(round(_f(d["max_consec_loss"])))
        tcl, _mk = _stats.cluster_t(mRv, mNv)
        lo, hi = _stats.block_bootstrap_ci(mRv, mNv)
        out["cluster_t"] = _f(tcl)
        out["ci_lo"] = _f(lo)
        out["ci_hi"] = _f(hi)
        out["mdd_1pct"] = _f(_stats.equity_curve(Rarr, risk=0.01)[1]) if len(Rarr) else float("nan")
        return out

    def _stats_block(self, per, stats, mR, mN, base, labels, tm):
        t0 = time.perf_counter()
        bi, be = self.base_idx, self.base_exit
        syms = self.symbols
        per_sym, by_year, flags_in = {}, {}, {}
        for si, sym in enumerate(syms):
            tr = base[sym]["trades"]
            per_sym[sym] = self._sym_metrics(stats[si, bi, be], mR[si, bi, be], mN[si, bi, be], tr[:, T_R])
            by_year[sym] = _stats.by_year(mR[si, bi, be], mN[si, bi, be], labels)
        # 逐笔合并：各币 R 按进场时间排序后算权益（MDD）
        ent_ts, R_all = [], []
        for sym in syms:
            tr = base[sym]["trades"]
            if len(tr):
                ent_ts.append(per[sym]["bars"].ts[tr[:, T_ENTRY_BAR].astype(np.int64)])
                R_all.append(tr[:, T_R])
        if R_all:
            ts_c = np.concatenate(ent_ts)
            R_c = np.concatenate(R_all)
            R_sorted = R_c[np.argsort(ts_c, kind="stable")]
        else:
            R_sorted = np.zeros(0)
        pooled_stat = _stats.pool_trades(stats[:, bi, be, :], axis=0)
        mRp = mR[:, bi, be, :].sum(axis=0)
        mNp = mN[:, bi, be, :].sum(axis=0)
        pooled = self._sym_metrics(pooled_stat, mRp, mNp, R_sorted)
        means = np.array([per_sym[s]["mean_R"] for s in syms], dtype=np.float64)
        ns = np.array([per_sym[s]["n"] for s in syms], dtype=np.float64)
        eq_mean, eq_used = _stats.equal_weight(means, ns, self.min_trades, axis=0)
        equal = {"mean_R": _f(eq_mean), "n_used": int(round(_f(eq_used)))}

        # 全网格：每个配置（信号组 × 出场）的合并与等权 mean_R
        Dsym = _stats.derive(stats)
        Dpool = _stats.derive(_stats.pool_trades(stats, axis=0))
        eqg, _ = _stats.equal_weight(Dsym["mean_R"], Dsym["n"], self.min_trades, axis=0)
        n_sig, E = len(self.params), len(self.exits)
        sig_dims = [len(v) for v in self.grid_values]
        exit_dims = [len(self.exits._lists[k]) for k in _EXIT_FIELDS]
        shape = tuple(sig_dims) + tuple(exit_dims)
        assert int(np.prod(shape)) == n_sig * E
        nb = _stats.grid_neighbours(shape)
        pool_mean = np.asarray(Dpool["mean_R"], dtype=np.float64)

        # 合格配置：至少 max(1, ceil(币数/2)) 个币的 n >= min_trades（且等权 mean_R 有限）。
        # 不合格的配置不参与排名与分布统计，也不作为平台分的邻居。
        n_need = max(1, math.ceil(len(syms) / 2))
        n_ok = (np.asarray(Dsym["n"], dtype=np.float64) >= self.min_trades).sum(axis=0)
        eq_raw = np.asarray(eqg, dtype=np.float64).reshape(n_sig, E)
        qual = (n_ok >= n_need) & np.isfinite(eq_raw)
        eq_grid = np.where(qual, eq_raw, np.nan)
        plat = _stats.plateau(eq_grid.reshape(shape), nb).reshape(n_sig, E)
        n_qual = int(qual.sum())
        n_unqual = n_sig * E - n_qual

        # 排序键：平台分（自己 + 相邻配置的等权 mean_R 中位数，忽略不合格的邻居）；同分按等权 mean_R；再按网格顺序
        flat_pl = plat.reshape(-1)
        flat_eq = eq_grid.reshape(-1)
        qual_idx = [c for c in range(n_sig * E) if qual.reshape(-1)[c]]
        order = sorted(qual_idx, key=lambda c: (-flat_pl[c], -flat_eq[c], c))

        def summary(c):
            i, e = divmod(c, E)
            ps = {}
            n_pos = n_sym_valid = 0
            for si, sym in enumerate(syms):
                m = float(Dsym["mean_R"][si, i, e])
                nn = int(round(float(Dsym["n"][si, i, e])))
                ps[sym] = {"mean_R": _f(m), "n": nn}
                if math.isfinite(m):
                    n_sym_valid += 1
                    if m > 0:
                        n_pos += 1
            return {
                "label": f"{self._plabel(self.params[i])} / {self.exits.labels()[e]}",
                "pooled_mean_R": _f(pool_mean[i, e]),
                "equal_mean_R": _f(eq_grid[i, e]),
                "plateau": _f(plat[i, e]),
                "frac_end": _f(Dpool["frac_end"][i, e]),
                "n_pos": n_pos,
                "n_sym": n_sym_valid,
                "per_symbol": ps,
            }

        top_kept = [summary(c) for c in order[:_TOP_KEPT]]
        # 分布只算合格配置（不合格配置的 mean_R 被极端持仓主导，不代表策略）
        pool_q = pool_mean[qual]
        fin_pool = pool_q[np.isfinite(pool_q)]
        base_pool = _f(pool_mean[self.base_idx, self.base_exit]) if qual[self.base_idx, self.base_exit] else float("nan")
        dist = {
            "p10": _f(np.percentile(fin_pool, 10)) if fin_pool.size else float("nan"),
            "p50": _f(np.percentile(fin_pool, 50)) if fin_pool.size else float("nan"),
            "p90": _f(np.percentile(fin_pool, 90)) if fin_pool.size else float("nan"),
            "frac_positive": _f(np.mean(fin_pool > 0)) if fin_pool.size else float("nan"),
            "base_pct_rank": _f(np.mean(fin_pool <= base_pool)) if (fin_pool.size and math.isfinite(base_pool)) else float("nan"),
            "n_qualified": n_qual,
            "n_unqualified": n_unqual,
            "n_need": n_need,
        }
        tm["stats"] = time.perf_counter() - t0
        return {"per_symbol": per_sym, "pooled": pooled, "equal": equal, "by_year": by_year,
                "R_sorted": R_sorted, "top": top_kept, "dist": dist, "order": order,
                "summary": summary, "n_configs": n_sig * E, "n_sig": n_sig, "n_exit": E,
                "n_qualified": n_qual, "n_unqualified": n_unqual, "n_need": n_need,
                "Dsym": Dsym, "pool_mean": pool_mean, "eq_grid": eq_grid, "plat": plat}

    # ------------------------------------------------------------ 公开：运行
    def run(self, phase="dev", *, audit=True, workers=None, unlock_note=None, force=False, write=True) -> "Result":
        """运行一次研究。phase：dev / val / ref（别名 discovery / validation / holdout）。

        audit：True / 'strict' 严格（不过则中止）；'warn' 只报警继续；False / 'off' 跳过。
        write=False 时不写报告、结果和实验记录。
        """
        t_all = time.perf_counter()
        p = _guard.resolve_phase(phase)
        mode = _audit_mode(audit)
        tm: dict = {}
        if p == "dev":
            # dev 永远放行（不记录）。审计在每个币准备好后就开始（流水线）；扫描在后台进行；
            # 严格模式下审计失败 → 丢弃扫描结果、不产出统计、照旧抛错。
            t_a = time.perf_counter()
            pool, pre, on_ready = self._audit_pipeline(mode)
            try:
                per = self._prepare(p, _guard.check_access(p, study_dir=self.dir), tm, on_ready=on_ready)
                mob, M, labels = self._month_index(per)
                for sym in self.symbols:
                    per[sym]["mob"] = mob[sym]
                h = self._scan_start(per, mob, M, workers, tm)
                try:
                    audit_res, err = self._audit(per, mode, tm, data_phase="dev", pre=pre, t0=t_a)
                except BaseException:
                    self._scan_discard(h)
                    raise
                if err is not None and mode == "strict":
                    self._scan_discard(h)
                    if write:
                        self._log_blocked(p, audit_res, err)
                    raise err
                stats, mR, mN = self._scan_wait(h)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True)
        else:
            # 非 dev（val / ref / fwd）：先过阶段锁（不读任何数据）；再用开发段数据完成全部审计（流水线）；
            # 审计通过之后才消耗授权（val 的唯一一次机会、ref 的解锁）并加载本阶段数据。审计不在本阶段数据上重复做。
            _guard.precheck(p, study_dir=self.dir, unlock_note=unlock_note, force=force)
            t_a = time.perf_counter()
            pool, pre, on_ready = self._audit_pipeline(mode)
            try:
                if mode == "off":
                    audit_res, err = self._audit(None, mode, tm, data_phase="dev")
                else:
                    per_dev = self._prepare("dev", _guard.check_access("dev", study_dir=self.dir), tm,
                                            on_ready=on_ready)
                    audit_res, err = self._audit(per_dev, mode, tm, data_phase="dev", pre=pre, t0=t_a)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True)
            if err is not None and mode == "strict":
                if write:
                    self._log_blocked(p, audit_res, err)
                raise err
            grant = _guard.check_access(p, study_dir=self.dir, unlock_note=unlock_note, force=force)
            per = self._prepare(p, grant, tm)
            mob, M, labels = self._month_index(per)
            for sym in self.symbols:
                per[sym]["mob"] = mob[sym]
            stats, mR, mN = self._scan_wait(self._scan_start(per, mob, M, workers, tm))
        base = self._baseline(per, stats, mR, mN, mob, M, tm)
        blk = self._stats_block(per, stats, mR, mN, base, labels, tm)
        t_r = time.perf_counter()
        result = self._finish(p, per, stats, mR, mN, base, blk, labels, audit_res, mode, write, tm, t_all)
        tm["report"] = time.perf_counter() - t_r
        result.timings = {k: round(v, 3) for k, v in tm.items()}
        result.timings["total"] = round(time.perf_counter() - t_all, 3)
        result.elapsed_s = result.timings["total"]
        return result

    def _month_index(self, per):
        firsts, lasts, mo_by = [], [], {}
        for sym in self.symbols:
            ts = per[sym]["bars"].ts
            mo = ts.astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)
            mo_by[sym] = mo
            firsts.append(int(mo.min()))
            lasts.append(int(mo.max()))
        first, last = min(firsts), max(lasts)
        labels = [str(np.datetime64(first + k, "M")) for k in range(last - first + 1)]
        mob = {sym: (mo_by[sym] - first).astype(np.int32) for sym in self.symbols}
        return mob, len(labels), labels

    def audit_only(self, workers=None) -> int:
        """只跑 dev 段的前视 / 预热审计并打印结果（不扫描、不写文件）。返回 0 = 全部通过或未运行，1 = 有失败。"""
        tm: dict = {}
        grant = _guard.check_access("dev", study_dir=self.dir)
        per = self._prepare("dev", grant, tm)
        audit_res, _ = self._audit(per, "warn", tm)
        print(f"【审计】{self.name}（dev，基线 {self._base_label()}）")
        print(f"  前视审计（lookahead）：{audit_res['lookahead']['status']}（{audit_res['lookahead']['detail']}）")
        print(f"    覆盖：{audit_res['lookahead'].get('coverage', '未运行')}")
        for r in audit_res["lookahead"]["raw"]:
            print(f"    - {r['sym']} 参数 {r['params']}：{_AUDIT_ZH.get(r['status'], r['status'])}"
                  + (f"；{r['raw'].get('hint')}" if r["status"] == "fail" else ""))
        print(f"  预热审计（warmup）：{audit_res['warmup']['status']}（{audit_res['warmup']['detail']}）")
        for r in audit_res["warmup"]["raw"]:
            print(f"    - {r['sym']} 声明预热 {per[r['sym']]['warm']} 根：{_AUDIT_ZH.get(r['status'], r['status'])}"
                  + (f"；{r['raw'].get('hint')}" if r["status"] == "fail" else ""))
        print(f"  耗时：{tm.get('audit', 0.0):.2f} s")
        bad = audit_res["lookahead"]["status"] == "失败" or audit_res["warmup"]["status"] == "失败"
        return 1 if bad else 0

    def trades_only(self, sym: str, workers=None):
        """返回 dev 段基线配置在某币上的逐笔成交（list[dict]）。不写报告与实验记录。"""
        res = self.run("dev", audit="strict", workers=workers, write=False)
        return res.trades(sym)

    # ------------------------------------------------------------ 输出
    def _log_blocked(self, p, audit_res, err):
        rec = {
            "time_utc": _now_iso(),
            "study": self.name,
            "phase": p,
            "hypothesis": self.hypothesis,
            "tf": self.tf,
            "symbols": self.symbols,
            "entry": self.entry,
            "costs": self.costs,
            "n_sig": 0,
            "n_exit": 0,
            "n_configs": 0,                       # 被拦截的运行没有产出结果，不计入试验次数
            "planned_configs": len(self.params) * len(self.exits),
            "n_runs": 0,
            "n_trials_cum": _prior_trials_all(self.dir),
            "signals_sha1": self._signals_sha1(),
            "status": "blocked_lookahead" if isinstance(err, LookaheadError) else "blocked_warmup",
            "error": str(err),
            "audit": {"lookahead": audit_res["lookahead"]["status"], "warmup": audit_res["warmup"]["status"]},
            "report": None,
            **self._ui_fields(),
        }
        _append_line(self._exp_path(), rec)

    def _finish(self, p, per, stats, mR, mN, base, blk, labels, audit_res, mode, write, tm, t_all) -> "Result":
        syms = self.symbols
        bi, be = self.base_idx, self.base_exit
        E = len(self.exits)
        n_sig = len(self.params)
        pe = blk["per_symbol"]
        pooled = blk["pooled"]
        equal = blk["equal"]

        # ---- 数据与预热记录
        data = {}
        for sym in syms:
            d = per[sym]
            b = d["bars"]
            data[sym] = {
                "first_utc": _utc_str(b.ts[0]), "last_utc": _utc_str(b.ts[-1]), "n_bars": int(b.n),
                "gaps": int(b.qc.get("gaps") or 0), "warm_bars": int(d["warm"]),
                "warm_reason": d["warm_reason"],
                "trade_start_utc": self.trade_start or (
                    _utc_day(b.ts[d["ph_idx"]]) if 0 < d["ph_idx"] < b.n else "全段"),
            }
        funding = {}
        for sym in syms:
            cv = per[sym]["cov"]
            funding[sym] = {"events": int(cv["events"]), "real": int(cv["real"]), "real_frac": float(cv["real_frac"]),
                            "default_rate": float(cv["default_rate"])}
        c0 = per[syms[0]]["cost"]
        costs_d = {"profile": self.costs, "status": c0["status"], "note": c0["note"],
                   "fee_taker": c0["fee_taker"], "fee_maker": c0["fee_maker"], "slip_limit": c0["slip_limit"],
                   "slip": {s: per[s]["cost"]["slip"] for s in syms}}

        # ---- 警报
        per_arr = {k: np.array([pe[s][k] for s in syms], dtype=np.float64)
                   for k in ("n", "mean_R", "t_R", "gross_bp", "cost_bp", "mean_ret_bp")}
        month_R_b = np.array([mR[si, bi, be] for si in range(len(syms))])
        month_n_b = np.array([mN[si, bi, be] for si in range(len(syms))])
        info_d = {s: base[s]["info"] for s in syms}
        audit_flags = {
            "lookahead": {"status": audit_res["lookahead"]["status"], "detail": audit_res["lookahead"]["detail"]},
            "warmup": {"status": audit_res["warmup"]["status"], "detail": audit_res["warmup"]["detail"]},
        }
        flags = _stats.make_flags(
            syms, per_arr["n"], per_arr["mean_R"], per_arr["t_R"], per_arr["gross_bp"], per_arr["cost_bp"],
            per_arr["mean_ret_bp"], month_R=month_R_b, month_n=month_n_b, min_trades=self.min_trades,
            funding=funding, costs=costs_d, info=info_d, audit=audit_flags, tf=self.tf)
        if audit_res["warmup"]["status"] == "失败":
            flags.append(_stats.Flag("警报", "WARMUP", "预热审计失败：声明的预热长度与信号的实际依赖不一致（见检查项）"))
        # 出场网格里只有止损的配置：没有止盈、移动止损、分批止盈，也没有时间止损；策略也没给信号平仓
        strat_signal_exit = any(bool(nm.use_x) for d in per.values() for nm in d["norms"])
        if not strat_signal_exit:
            n_stop_only = sum(1 for dd in self.exits.dicts()
                              if dd["tp_R"] is None and dd["trail"] is None and dd["time_stop"] is None
                              and dd["partial"] is None)
            if n_stop_only:
                flags.append(_stats.Flag(
                    "注意", "NO_EXIT_RULE",
                    f"{n_stop_only} 组出场配置只有止损：持仓会一直拿到止损或段末，平均 R 会被少数超长持仓主导"
                    "（已验证：出场网格定义）"))
        # 段末强平的那一笔在基线里占比过大：结果被数据截断左右
        for sym in syms:
            tr = base[sym]["trades"]
            if not len(tr):
                continue
            absR = np.abs(tr[:, T_R])
            tot = float(absR.sum())
            endm = tr[:, T_REASON] == R_END
            if tot > 0 and endm.any():
                share = float(absR[endm].sum()) / tot
                if share > _END_HEAVY_SHARE:
                    flags.append(_stats.Flag(
                        "注意", "END_HEAVY",
                        f"币 {sym} 基线的段末强平那一笔 |R| 占该币 Σ|R| 的 {share:.1%}（超过 {_END_HEAVY_SHARE:.0%}），"
                        "这一笔由数据截断决定（已验证）"))
        n_trials_cum = _prior_trials_all(self.dir) + n_sig * E
        ex, viz = self._extras(p, per, base, mR, mN, blk, labels, n_trials_cum, tm)
        flags += self._extra_flags(ex)
        flags.sort(key=lambda f: 0 if f.level == "警报" else 1)

        grid_info = {"n_sig": n_sig, "n_exit": E, "n_configs": n_sig * E,
                     "n_runs": len(syms) * n_sig * E,
                     "n_trials_cum": n_trials_cum,
                     "n_qualified": blk["n_qualified"], "n_unqualified": blk["n_unqualified"],
                     "n_need": blk["n_need"], "min_trades": self.min_trades}
        base_label = self._base_label()
        R = {
            "name": self.name, "hypothesis": self.hypothesis, "summary": self.summary, "phase": p, "tf": self.tf,
            "entry": self.entry, "generated_utc": _now_iso(), "elapsed_s": round(time.perf_counter() - t_all, 3),
            "symbols": syms, "data": data, "costs": costs_d, "funding": funding,
            "grid": grid_info,
            "base": {"label": base_label, "per_symbol": pe, "pooled": pooled, "equal": equal,
                     "by_year": blk["by_year"]},
            "top": blk["top"][:_TOP_IN_REPORT], "dist": blk["dist"],
            "flags": flags,
            "audit": {"lookahead": {"status": audit_res["lookahead"]["status"],
                                    "detail": audit_res["lookahead"]["detail"],
                                    "coverage": audit_res["lookahead"].get("coverage", "未运行")},
                      "warmup": {"status": audit_res["warmup"]["status"],
                                 "detail": audit_res["warmup"]["detail"]},
                      "data_phase": audit_res.get("data_phase", "dev"),
                      "phase": p},
            "info": info_d,
            "exit_reasons": {s: exit_reason_counts(base[s]["trades"][:, T_REASON], REASONS) for s in syms},
            **ex,
        }

        report_path = None
        results_path = None
        stamp = _stamp()
        if write:
            rdir = self._out_dir() / "reports"
            report_path = _report.write(R, rdir / f"{self.name}_{p}_{stamp}.md")
            if self.html:
                from vx import html as _html
                viz["by_year"] = blk["by_year"]
                viz["heatmap"] = self._heatmap(blk)
                _html.write(R, viz, report_path.with_suffix(".html"))
            results_path = self._write_results(p, stamp, stats, mR, mN, labels, base, R=R)
        result = Result(self, p, per, stats, mR, mN, labels, base, blk, R, flags, audit_res,
                        report_path, results_path, base_label)
        result.extras = ex
        if write:
            self._log_experiment(p, R, grid_info, flags, audit_res, report_path, tm, t_all,
                                 results_path=results_path)
        return result

    # ------------------------------------------------------------ 第六步：稳健性与账户层（事后计算，不改撮合结果）
    def _cfg_label(self, c: int) -> str:
        i, e = divmod(int(c), len(self.exits))
        return f"{self._plabel(self.params[i])} / {self.exits.labels()[e]}"

    def _extras(self, p, per, base, mR, mN, blk, labels, n_trials, tm) -> tuple:
        """返回 (extras 字典 → 写进报告 R, viz 字典 → 只给 HTML 用的数组)。"""
        from vx import kernel

        t0 = time.perf_counter()
        syms = self.symbols
        bi, be = self.base_idx, self.base_exit
        cfgs = self.exits.cfgs()
        ex: dict = {}
        viz: dict = {"symbols": syms, "per_symbol": {}}

        # ---- MAE / MFE 与最大安全杠杆（基线逐笔）
        risk = {}
        legs = _legs(syms, per, {s: base[s]["trades"] for s in syms}, self.tf, self.entry)
        for leg in legs:
            sym, tr, mae, mfe, e_ms = leg["sym"], leg["trades"], leg["mae"], leg["mfe"], leg["entry_ms"]
            n = int(tr.shape[0])
            if n:
                maeR, mfeR = mae / tr[:, T_DIST], mfe / tr[:, T_DIST]
                risk[sym] = {"n": n, "mae_R_med": float(np.median(maeR)), "mae_R_p95": float(np.percentile(maeR, 95)),
                             "mfe_R_med": float(np.median(mfeR)), "mfe_R_p95": float(np.percentile(mfeR, 95)),
                             "max_mae_pct": float((mae / tr[:, T_ENTRY_FILL]).max()),
                             "safe_lev": _account.max_safe_leverage(tr, mae, _account.DEFAULT_MMR)}
            else:
                maeR = mfeR = np.zeros(0)
                risk[sym] = {"n": 0}
            viz["per_symbol"][sym] = {"entry_ms": e_ms, "R": tr[:, T_R].copy(), "maeR": maeR, "mfeR": mfeR}
        ex["risk"] = {"mmr": _account.DEFAULT_MMR, "per_symbol": risk}

        # ---- 随机进场对照
        if self.control > 0:
            inputs = []
            for sym in syms:
                d = per[sym]
                nm = d["norms"][bi]
                kw = self._sim_kwargs(d, nm, cfgs[be])
                b = d["bars"]
                inputs.append({"sym": sym, "nm": nm, "c": np.asarray(b.c), "month_of_bar": d["mob"],
                               "warm": int(d["warm"]),
                               "simulate": (lambda sig, kw=kw, b=b: kernel.simulate(b.ts, b.o, b.h, b.l, b.c, sig, **kw)[0])})
            raw = _control.run_control(inputs, n_draws=self.control, entry_mode=ENTRY_MODES[self.entry],
                                       sl_mult=float(cfgs[be][C_SL_MULT]), seed=0, workers=min(8, os.cpu_count() or 1))
            pe = blk["per_symbol"]
            kept = [s for s in syms if "skipped" not in raw["per_symbol"][s]]
            rs = [base[s]["trades"][:, T_R] for s in kept]
            nk = sum(len(r) for r in rs)
            base_pooled = float(sum(r.sum() for r in rs) / nk) if nk else float("nan")   # 与对照同一组币
            ex["control"] = _control.summarize(raw, {s: pe[s]["mean_R"] for s in syms}, base_pooled,
                                               {s: pe[s].get("gross_bp", float("nan")) for s in syms})
            ex["control"]["pooled_symbols"] = kept
            viz["control"] = {"pooled": raw["pooled_mean_R"], "base": base_pooled}

        # ---- DSR（合并的基线月度序列；V 取本次合格配置）
        qual = np.isfinite(np.asarray(blk["eq_grid"], dtype=float)).reshape(-1)
        C = len(self.params) * len(self.exits)
        P = mR.sum(axis=0).reshape(C, -1)
        Nn = mN.sum(axis=0).reshape(C, -1)
        ex["dsr"] = _stats.deflated_sharpe(P[bi * len(self.exits) + be], Nn[bi * len(self.exits) + be],
                                           P[qual], Nn[qual], n_trials)

        # ---- dev 段滚动前推
        if p == "dev" and self.wf is not False and C > 1:
            w = self.wf or _WF_DEFAULT
            res = _stats.walk_forward(P, Nn, qual, w["train"], w["test"], self.min_trades)
            for row in res["windows"]:
                s0 = row["start"]
                row["train_period"] = f"{labels[s0]}~{labels[s0 + w['train'] - 1]}"
                row["test_period"] = f"{labels[s0 + w['train']]}~{labels[s0 + w['train'] + w['test'] - 1]}"
                row["label"] = self._cfg_label(row["config"])
            res["is_best_label"] = None if res["is_best"] is None else self._cfg_label(res["is_best"])
            res.pop("oos_month_R", None)
            res.pop("oos_month_n", None)
            res["auto"] = self.wf is None
            ex["wf"] = res

        # ---- 组合（共享资金）
        if self.portfolio is not None:
            pf = _account.simulate_portfolio(legs, **self.portfolio)
            viz["portfolio"] = {"ms": pf.pop("curve_ms"), "eq": pf.pop("curve_eq")}
            ex["portfolio"] = pf
        tm["extras"] = time.perf_counter() - t0
        return ex, viz

    def _heatmap(self, blk):
        """两参数热力图（等权 mean R，只含合格配置）：取取值最多的两个维度，其余维度固定在基线。"""
        names = list(self.grid_names) + list(_EXIT_FIELDS)
        vals = [list(v) for v in self.grid_values] + [list(self.exits._lists[k]) for k in _EXIT_FIELDS]
        shape = tuple(len(v) for v in vals)
        z = np.asarray(blk["eq_grid"], dtype=float).reshape(shape)
        sig_shape = tuple(len(v) for v in self.grid_values) or (1,)
        bidx = tuple(np.unravel_index(self.base_idx, sig_shape))[:len(self.grid_values)] + \
            tuple(np.unravel_index(self.base_exit, shape[len(self.grid_values):]))
        dims = sorted([d for d in range(len(shape)) if shape[d] > 1], key=lambda d: -shape[d])[:2]
        if not dims:
            return None
        sl = [bidx[d] if d not in dims else slice(None) for d in range(len(shape))]
        m = z[tuple(sl)]
        if len(dims) == 1:
            m = m.reshape(1, -1)
            ydim, xdim = None, dims[0]
        else:
            ydim, xdim = sorted(dims)
        return {"x_name": names[xdim], "x_vals": [str(v) for v in vals[xdim]],
                "y_name": names[ydim] if ydim is not None else "", "y_vals": [str(v) for v in vals[ydim]] if ydim is not None else [""],
                "z": m.tolist(), "base": [bidx[ydim] if ydim is not None else 0, bidx[xdim]]}

    def _extra_flags(self, ex: dict) -> list:
        out = []
        ctl = (ex.get("control") or {}).get("pooled")
        if ctl and ctl.get("base_pct") is not None and ctl["base_pct"] < _CONTROL_PCT:
            out.append(_stats.Flag("注意", "NOT_BEYOND_RANDOM",
                                   f"基线合并 mean R 只超过 {ctl['base_pct']:.0%} 的随机进场对照（门槛 {_CONTROL_PCT:.0%}）："
                                   f"同样的出场、成本和信号密度下，随机进场也常能做到这么好（已验证）"))
        dsr = ex.get("dsr") or {}
        if math.isfinite(dsr.get("dsr", float("nan"))) and dsr["dsr"] < _DSR_MIN:
            out.append(_stats.Flag("注意", "DSR_FAIL",
                                   f"DSR = {dsr['dsr']:.2f} < {_DSR_MIN}：按累计 {dsr['n_trials']} 次试验打折后，"
                                   "基线的 Sharpe 不足以排除运气（已验证）"))
        wf = ex.get("wf") or {}
        if wf.get("windows") and math.isfinite(wf.get("oos_mean_R", float("nan"))) and wf["oos_mean_R"] <= 0:
            ib = wf.get("is_best_mean_R", float("nan"))
            tail = f"，而全段最优配置样本内为 {ib:+.3f}R" if math.isfinite(ib) else ""
            out.append(_stats.Flag("注意", "WF_OOS_NEG",
                                   f"dev 段滚动前推：每次用过去挑参数、拿到下一段，合并 mean R = {wf['oos_mean_R']:+.3f}R ≤ 0"
                                   f"{tail}（已验证）"))
        pf = ex.get("portfolio") or {}
        if pf.get("n_liq"):
            out.append(_stats.Flag("警报", "LIQUIDATION",
                                   f"组合模拟（杠杆 {pf.get('leverage')}×）里有 {pf['n_liq']} 笔按 MAE 判断会被强平（推断：MAE 偏保守）"))
        return out

    def _write_results(self, p, stamp, stats, mR, mN, labels, base, R=None) -> Path:
        rdir = self._out_dir() / "results" if self._ui is not None else self.dir / "results"
        rdir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.name}_{p}_{stamp}"
        npz = _unique_path(rdir / f"{stem}.npz")
        # 月度数组很大（币 × 信号 × 出场 × 月）：超过 16MB 时只存基线格子的月度序列，全量 stats 照存
        full_month = (mR.size * 8) <= 16 * 1024 * 1024
        if full_month:
            m_R, m_n = mR, mN
        else:
            m_R, m_n = mR[:, self.base_idx, self.base_exit, :], mN[:, self.base_idx, self.base_exit, :]
        arrs = {
            "stats": stats, "month_R": m_R, "month_n": m_n,
            "month_scope": np.array("full" if full_month else "base_only"),
            "month_labels": np.array(labels, dtype=str),
            "symbols": np.array(self.symbols, dtype=str),
            "param_labels": np.array([self._plabel(x) for x in self.params], dtype=str),
            "exit_labels": np.array(self.exits.labels(), dtype=str),
        }
        for sym in self.symbols:
            arrs[f"trades_{sym}"] = base[sym]["trades"]
        np.savez(npz, **arrs)
        meta = {"name": self.name, "phase": p, "tf": self.tf, "symbols": self.symbols, "entry": self.entry,
                "costs": self.costs, "base_label": self._base_label(),
                "base_param_index": self.base_idx, "base_exit_index": self.base_exit,
                "stat_names": list(_stats_names()), "generated_utc": _now_iso(),
                # 以下为界面（vx.ui）展示用的附加信息；只追加字段，不改上面已有字段的含义
                "summary": self.summary, "hypothesis": self.hypothesis, "ttl": self.ttl,
                "min_trades": self.min_trades, "trade_start": self.trade_start,
                "grid_names": list(self.grid_names), "grid_values": [list(v) for v in self.grid_values],
                "exit_dicts": self.exits.dicts(), "signals_sha1": self._signals_sha1(),
                **self._ui_fields()}
        if R is not None:
            meta.update({
                "flags": [{"level": f.level, "code": f.code, "text": f.text} for f in R["flags"]],
                "per_symbol": R["base"]["per_symbol"], "pooled": R["base"]["pooled"],
                "by_year": R["base"]["by_year"], "data": R["data"], "costs": R["costs"],
                "funding": R["funding"], "audit": R["audit"], "grid": R["grid"],
            })
        js = npz.with_suffix(".json")
        js.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
        return npz

    def _log_experiment(self, p, R, grid_info, flags, audit_res, report_path, tm, t_all, results_path=None):
        base_rec = {}
        for sym in self.symbols:
            m = R["base"]["per_symbol"][sym]
            base_rec[sym] = {"n": m["n"], "mean_R": m["mean_R"], "t_R": m["t_R"]}
        rec = {
            "time_utc": _now_iso(),
            "study": self.name,
            "phase": p,
            "hypothesis": self.hypothesis,
            "tf": self.tf,
            "symbols": self.symbols,
            "entry": self.entry,
            "costs": self.costs,
            "n_sig": grid_info["n_sig"],
            "n_exit": grid_info["n_exit"],
            "n_configs": grid_info["n_configs"],
            "n_runs": grid_info["n_runs"],
            "n_trials_cum": grid_info["n_trials_cum"],
            "signals_sha1": self._signals_sha1(),
            "base": base_rec,
            "flags": [f.code for f in flags],
            "audit": {"lookahead": audit_res["lookahead"]["status"], "warmup": audit_res["warmup"]["status"],
                      "data_phase": audit_res.get("data_phase", "dev"),
                      "lookahead_coins": audit_res["lookahead"].get("coins", [])},
            "n_qualified": grid_info.get("n_qualified"),
            "dsr": (R.get("dsr") or {}).get("dsr"),
            "control_pct": ((R.get("control") or {}).get("pooled") or {}).get("base_pct"),
            "wf_oos_mean_R": (R.get("wf") or {}).get("oos_mean_R"),
            "status": "ok",
            "report": str(report_path),
            "results": None if results_path is None else str(results_path),
            "elapsed_s": round(time.perf_counter() - t_all, 3),
            **self._ui_fields(),
        }
        _append_line(self._exp_path(), rec)


def _legs(symbols, per, trades_by_sym, tf, entry) -> list:
    """每币基线逐笔的 MAE / MFE 与进出场时刻（组合模拟与风险统计共用）。"""
    tf_ms = cfg.TF_MS[tf]
    out = []
    for sym in symbols:
        tr = trades_by_sym[sym]
        b = per[sym]["bars"]
        mae, mfe = _account.excursions(tr, b.h, b.l, entry)
        e_ms, x_ms = _account.trade_times(tr, b.ts, tf_ms, entry)
        out.append({"sym": sym, "trades": tr, "entry_ms": e_ms, "exit_ms": x_ms, "mae": mae, "mfe": mfe})
    return out


def _stats_names():
    from vx._layout import STAT_NAMES
    return STAT_NAMES


def _audit_mode(audit) -> str:
    if audit is True or (isinstance(audit, str) and audit == "strict"):
        return "strict"
    if audit is False or (isinstance(audit, str) and audit == "off"):
        return "off"
    if isinstance(audit, str) and audit == "warn":
        return "warn"
    raise ValueError(f"audit 只能是 True / 'strict'、'warn'、False / 'off' 之一，收到 {audit!r}。")


# ====================================================================== 结果
class Result:
    """一次运行的结果句柄。统计数组形状 stats[n_sym, n_sig, n_exit, S_NSTAT]。"""

    def __init__(self, study, phase, per, stats, mR, mN, labels, base, blk, R, flags, audit,
                 report_path, results_path, base_label):
        self.name = study.name
        self.phase = phase
        self.tf = study.tf
        self.entry = study.entry
        self.symbols = list(study.symbols)
        self.params = list(study.params)
        self.exits = [dict(d) for d in study.exits.dicts()]
        self.exit_labels = study.exits.labels()
        self.base_idx = study.base_idx
        self.base_exit = study.base_exit
        self.base_label = base_label
        self.stats = stats
        self.month_R = mR
        self.month_n = mN
        self.month_labels = list(labels)
        self.base = {}
        for sym in self.symbols:
            tr = base[sym]["trades"]
            self.base[sym] = {
                "metrics": blk["per_symbol"][sym],
                "trades": tr,
                "info": base[sym]["info"],
                "signal": per[sym]["signal_stats"][study.base_idx],
                "warm": per[sym]["warm"],
            }
        self.pooled = blk["pooled"]
        self.equal = blk["equal"]
        self.by_year = blk["by_year"]
        self.dist = blk["dist"]
        self.flags = list(flags)
        self.audit = audit
        self.report_path = report_path
        self.results_path = results_path
        self.report = R
        self.timings = {}
        self.elapsed_s = 0.0
        self._study = study
        self._blk = blk
        self._per = per
        self.extras = {}          # 稳健性与账户层（control / dsr / wf / risk / portfolio），由 Study._finish 填

    # ------------------------------------------------------------ 查询
    def _sym_index(self, sym) -> int:
        s = cfg.short_sym(sym)
        if s not in self.symbols:
            raise ValueError(f"币 {s} 不在本次研究里。研究的币：{self.symbols}。")
        return self.symbols.index(s)

    def trades(self, sym) -> list:
        """基线配置在某币上的逐笔成交（list[dict]，时间为 UTC 字符串）。"""
        s = cfg.short_sym(sym)
        si = self._sym_index(s)
        b = self._per[s]["bars"]
        tr = self.base[s]["trades"]
        rows = []
        if len(tr) == 0:
            return rows
        cols = {k: v for k, v in zip(TRADE_COLS, [tr[:, j] for j in range(T_NCOL)])}
        for i in range(len(tr)):
            sig_bar = int(cols["sig_bar"][i])
            eb = int(cols["entry_bar"][i])
            xb = int(cols["exit_bar"][i])
            ef = float(cols["entry_fill"][i])
            tp0 = float(cols["tp0"][i])
            rows.append({
                "side": "多" if cols["side"][i] > 0 else "空",
                "sig_utc": _utc_str(b.ts[sig_bar]),
                "entry_utc": _utc_str(b.ts[eb]),
                "exit_utc": _utc_str(b.ts[xb]),
                "bars_held": xb - eb,
                "entry_ref": float(cols["entry_ref"][i]),
                "entry_fill": ef,
                "exit_fill": float(cols["exit_fill"][i]),
                "sl0": float(cols["sl0"][i]),
                "tp0": None if math.isnan(tp0) else tp0,
                "stop_at_exit": float(cols["stop_at_exit"][i]),
                "reason": REASONS[int(cols["reason"][i])],
                "reason_cn": REASONS_CN[int(cols["reason"][i])],
                "gap": bool(cols["gap"][i]),
                "partial": bool(cols["partial"][i]),
                "maker": bool(cols["maker"][i]),
                "dist": float(cols["dist"][i]),
                "R": float(cols["R"][i]),
                "net_bp": float(cols["ret_bp"][i]),
                "gross_bp": float(cols["gross_mid"][i]) / ef * 1e4,
                "slip_bp": float(cols["slip"][i]) / ef * 1e4,
                "fee_bp": float(cols["fee"][i]) / ef * 1e4,
                "funding_bp": float(cols["funding"][i]) / ef * 1e4,
            })
        return rows

    def top(self, k: int = 10) -> list:
        """排名前 k 的配置（只含合格配置）：先按平台分（自己 + 相邻配置的等权 mean_R 中位数）降序，同分按等权 mean_R。"""
        if k > _TOP_KEPT:
            raise ValueError(f"top(k) 最多 {_TOP_KEPT}，收到 {k}。")
        return self._blk["top"][:k]

    def cell(self, sym, params=None, exit=None) -> dict:
        """任意格子的派生指标。params：None（基线）/ Params / dict；exit：None（基线）/ 下标 / dict。"""
        si = self._sym_index(sym)
        if params is None:
            pi = self.base_idx
        elif isinstance(params, Params):
            matches = [i for i, q in enumerate(self.params) if q == params]
            if not matches:
                raise ValueError(f"参数 {params!r} 不在网格里。")
            pi = matches[0]
        elif isinstance(params, dict):
            matches = [i for i, q in enumerate(self.params) if q.as_dict() == params]
            if not matches:
                raise ValueError(f"参数 {params!r} 不在网格里。")
            pi = matches[0]
        else:
            raise ValueError("params 必须是 None、Params 或 dict。")
        if exit is None:
            ei = self.base_exit
        elif isinstance(exit, dict):
            ei = _match_exit(self.exits, exit, "exit")
        else:
            if isinstance(exit, bool) or not isinstance(exit, (int, np.integer)) or not 0 <= int(exit) < len(self.exits):
                raise ValueError(f"exit 下标越界：共 {len(self.exits)} 组。")
            ei = int(exit)
        m = self._study_metrics(si, pi, ei)
        m["label"] = f"{self._plabel(self.params[pi])} / {self.exit_labels[ei]}"
        return m

    def portfolio(self, **kw) -> dict:
        """多币共享资金的组合模拟（基线逐笔，事后计算）。参数见 vx.account.simulate_portfolio：
        init、risk、max_pos、leverage、mmr。"""
        legs = _legs(self.symbols, self._per, {s: self.base[s]["trades"] for s in self.symbols}, self.tf, self.entry)
        return _account.simulate_portfolio(legs, **kw)

    def _plabel(self, p) -> str:
        d = p.as_dict()
        return "（无参数）" if not d else "|".join(f"{k}={v}" for k, v in d.items())

    def _study_metrics(self, si, pi, ei) -> dict:
        d = _stats.derive(self.stats[si, pi, ei])
        out = {k: _f(v) for k, v in d.items()}
        tcl, _ = _stats.cluster_t(self.month_R[si, pi, ei], self.month_n[si, pi, ei])
        lo, hi = _stats.block_bootstrap_ci(self.month_R[si, pi, ei], self.month_n[si, pi, ei])
        out["cluster_t"] = _f(tcl)
        out["ci_lo"], out["ci_hi"] = _f(lo), _f(hi)
        return out

    # ------------------------------------------------------------ 文本
    def table(self) -> str:
        lines = []
        lines.append(f"【{self.name}】{_PHASE_CN.get(self.phase, self.phase)}段 ｜ 周期 {self.tf} ｜ "
                     f"进场 {self.entry} ｜ 基线：{self.base_label}")
        head = f"{'币':<8}{'笔数':>6}{'胜率':>8}{'平均R':>10}{'t':>8}{'净bp':>9}{'毛bp':>9}{'成本bp':>9}"
        lines.append(head)
        lines.append("-" * len(head))
        ordered = [s for s in ("BTC", "ETH") if s in self.symbols] + [s for s in self.symbols if s not in ("BTC", "ETH")]
        for s in ordered:
            m = self.base[s]["metrics"]
            lines.append(self._row(s, m))
        lines.append(self._row("合并", self.pooled))
        lines.append(f"{'等权':<8}{'':>6}{'':>8}{_fx(self.equal['mean_R'], '+.3f', 'R'):>10}"
                     f"  （{self.equal['n_used']} 个币，n ≥ {self._study.min_trades}）")
        lines.append("")
        lines.append("警报与注意：")
        if not self.flags:
            lines.append("  （无）")
        for f in self.flags:
            lines.append(f"  [{f.level}] {f.code}：{f.text}")
        lines.append("")
        lines.append(f"审计：前视 {self.audit['lookahead']['status']}；预热 {self.audit['warmup']['status']}")
        if self.report_path:
            lines.append(f"报告：{self.report_path}")
        lines.append("完整分币 / 分年 / 网格见报告。" if self.report_path
                     else "完整分币 / 分年 / 网格见报告（本次 write=False，未写报告）。")
        return "\n".join(lines)

    @staticmethod
    def _row(name, m) -> str:
        wr = m.get("win_rate")
        wr_txt = _fx(float(wr) * 100, ".1f", "%") if _is_num(wr) else "—"
        return (f"{name:<8}{_fx(m.get('n'), '.0f', ''):>6}{wr_txt:>8}"
                f"{_fx(m.get('mean_R'), '+.3f', 'R'):>10}{_fx(m.get('t_R'), '+.2f', ''):>8}"
                f"{_fx(m.get('mean_ret_bp'), '+.1f', ''):>9}{_fx(m.get('gross_bp'), '+.1f', ''):>9}"
                f"{_fx(m.get('cost_bp'), '.1f', ''):>9}")


def _fx(x, spec, suffix) -> str:
    if not _is_num(x) or math.isnan(float(x)):
        return "—"
    if math.isinf(float(x)):
        return "∞" if float(x) > 0 else "−∞"
    s = format(float(x), spec)
    return s.replace("-", "−") + suffix


# ====================================================================== 命令行
_EXPECTED = (PhaseLocked, LookaheadError, WarmupError, IntentError, StrategyError,
             _data.DataError, EngineInternalError, ValueError)


def main(study, argv=None):
    """命令行入口。用法：
      python study.py            # dev 段完整运行（写报告）
      python study.py audit      # 只做 dev 段的前视 / 预热审计
      python study.py trades --sym ETH   # 基线逐笔写 CSV
      python study.py val        # 验证段（每个研究只跑一次）
      python study.py ref --note "研究者原话"   # 留出段（锁死，需环境变量 VX_ALLOW_REF=1）
    通用选项：--workers N、--audit strict|warn|off、--no-write、--force。
    """
    if not (isinstance(study, Study) or getattr(study, "market", None) == "us"):
        raise TypeError("main 的第一个参数必须是 vx.Study（或 vx.Study(market='us')）实例。")
    ap = argparse.ArgumentParser(description=f"vx 研究 {study.name}")
    ap.add_argument("cmd", nargs="?", default="dev", choices=["dev", "audit", "trades", "val", "ref"])
    ap.add_argument("--sym", default=None, help="trades 子命令用：币种（如 ETH）")
    ap.add_argument("--note", default=None, help="ref / val 解锁时的研究者原话")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--audit", choices=["strict", "warn", "off"], default="strict")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    audit_arg = {"strict": "strict", "warn": "warn", "off": False}[args.audit]
    try:
        if args.cmd == "audit":
            code = study.audit_only(workers=args.workers)
            if code:
                raise SystemExit(code)
            return None
        if args.cmd == "trades":
            if not args.sym:
                raise ValueError("trades 子命令需要 --sym，例如 --sym ETH。")
            res = study.run("dev", audit=audit_arg, workers=args.workers, write=not args.no_write)
            rows = res.trades(args.sym)
            print(f"【逐笔】{study.name} 基线 {res.base_label}，币 {cfg.short_sym(args.sym)}，共 {len(rows)} 笔")
            if rows:
                buf = io.StringIO()
                w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
                text = buf.getvalue()
                if not args.no_write:
                    rdir = study.dir / "results"
                    rdir.mkdir(parents=True, exist_ok=True)
                    path = _unique_path(rdir / f"{study.name}_trades_{cfg.short_sym(args.sym)}_{_stamp()}.csv")
                    path.write_text(text, encoding="utf-8")
                    print(f"已写入：{path}")
                print("\n".join(text.splitlines()[:21]))
            return None
        res = study.run(args.cmd, audit=audit_arg, workers=args.workers, unlock_note=args.note,
                        force=args.force, write=not args.no_write)
        print(res.table())
        t = res.timings
        print(f"\n耗时（s）：加载 {t.get('load', 0):.2f} ｜ 信号 {t.get('signals', 0):.2f} ｜ "
              f"审计 {t.get('audit', 0):.2f} ｜ 扫描 {t.get('scan', 0):.2f} ｜ 基线 {t.get('baseline', 0):.2f} ｜ "
              f"统计 {t.get('stats', 0):.2f} ｜ 报告 {t.get('report', 0):.2f} ｜ 合计 {t.get('total', 0):.2f}")
        return None
    except _EXPECTED as e:
        print(f"【中止】{e}", file=sys.stderr)
        raise SystemExit(2)
