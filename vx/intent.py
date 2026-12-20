"""策略的输出对象 Intent，以及把它校验、归一化成内核数组的 normalize。

策略函数必须返回 Intent(...)。normalize 逐条校验，任何违规都抛 IntentError，
报错用中文说明「哪个字段、哪里错、怎么改」，能给出第一个出错 K 线的 UTC 时间就给。
语义（进场、止损、止盈、出场）见 SEMANTICS.md；常量见 _layout.py。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from vx import _layout as _L

_ENTRY_NAMES = tuple(_L.ENTRY_MODES)            # ("close", "next_open", "limit", "stop")
_CONFLICT_POLICIES = ("raise", "flat", "long", "short")


class IntentError(ValueError):
    """策略输出不合法。报错文本为中文，说明字段、位置与修复办法。"""


class ParamError(AttributeError):
    """取了 Params 里不存在的参数名。报错会列出可用名字。"""


# ---------------------------------------------------------------- 参数容器
class Params:
    """网格参数的只读容器：p.don、p.ema 这样取值。

    Params(don=20, ema=200)；支持 as_dict()、repr、==、hash（按排序后的 items）。
    取不存在的名字报 ParamError（中文，列出可用名字）；不允许修改。
    """

    __slots__ = ("_d",)

    def __init__(self, **kw):
        for k in kw:
            if not k.isidentifier() or k.startswith("_") or k == "as_dict":
                raise ValueError(f"Params 参数名 {k!r} 不合法：要求是普通标识符，不能以下划线开头，也不能叫 as_dict。")
        object.__setattr__(self, "_d", dict(kw))

    def __getattr__(self, name):
        # 只有普通属性查找失败才会进到这里
        if name.startswith("__") or name == "_d":
            raise AttributeError(name)
        d = self._d
        if name in d:
            return d[name]
        raise ParamError(f"Params 没有参数 {name!r}。可用参数：{sorted(d)}。请检查拼写，或在网格里补上这个参数。")

    def __setattr__(self, name, value):
        raise AttributeError("Params 是只读的，不能修改参数。需要别的取值请新建一个 Params(...)。")

    def __delattr__(self, name):
        raise AttributeError("Params 是只读的，不能删除参数。")

    def as_dict(self) -> dict:
        return dict(self._d)

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v!r}" for k, v in sorted(self._d.items()))
        return f"Params({items})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Params) and self._d == other._d

    def __hash__(self) -> int:
        return hash(tuple(sorted(self._d.items())))


# ---------------------------------------------------------------- 策略输出
class Intent:
    """策略函数的返回值。全部参数都是关键字参数；数组长度必须等于 ctx.n。

    进场：long / short（bool 数组，可只给一个）或 sig（int 数组，取值 -1/0/1），二选一。
    止损：stop（绝对价，单数组或 (多头价, 空头价) 元组）或 stop_dist（正的距离），二选一。
    止盈：tp（绝对价，单数组或元组）或 tp_dist（距离），都不给则看 normalize 的 uses_tp_R。
    price：限价 / 突破委托价（entry='limit' / 'stop' 必给；单数组或元组）。
    exit_long / exit_short：信号平仓（bool 数组，可只给一个）。
    atr：移动止损用（uses_trail=True 时必给）。
    结构位（可选，默认关闭；语义见 SEMANTICS.md §4.F3 / §4.L）：
      lvl_long / lvl_short：float 数组，持多 / 持空时的候选止损位（NaN = 该根没有）。
      lvl_since（两侧共用）或 lvl_since_long / lvl_since_short：int 数组，该位「被确认」的 K 线下标
        （策略自己的下标，与信号同一套）。只有 lvl_since[t] > 本仓位成交根 的位才算数；必须 <= t。
      lvl_mode：'touch'（收紧盘中止损，下一根起生效）或 'close'（收盘越过才离场，按收盘价吃单）。
      lvl_check：bool 数组，仅 'close' 模式使用：只在为 True 的根做收盘检查（默认每根都查）。
    """

    def __init__(self, *, long=None, short=None, sig=None,
                 stop=None, stop_dist=None, tp=None, tp_dist=None,
                 price=None, exit_long=None, exit_short=None, atr=None,
                 lvl_long=None, lvl_short=None, lvl_since=None, lvl_since_long=None, lvl_since_short=None,
                 lvl_mode=None, lvl_check=None):
        self.long = long
        self.short = short
        self.sig = sig
        self.stop = stop
        self.stop_dist = stop_dist
        self.tp = tp
        self.tp_dist = tp_dist
        self.price = price
        self.exit_long = exit_long
        self.exit_short = exit_short
        self.atr = atr
        self.lvl_long = lvl_long
        self.lvl_short = lvl_short
        self.lvl_since = lvl_since
        self.lvl_since_long = lvl_since_long
        self.lvl_since_short = lvl_since_short
        self.lvl_mode = lvl_mode
        self.lvl_check = lvl_check


@dataclass(eq=False)
class NormIntent:
    """normalize 的结果。数组全部只读、C 连续、dtype 固定。"""
    sig: np.ndarray          # int8[n]：+1 多 / -1 空 / 0 无
    sl: np.ndarray           # float64[n]：sl_abs=True 为止损价，False 为止损距离
    sl_abs: bool
    tp: object               # float64[n] 或 None
    tp_mode: int             # _layout.TP_NONE / TP_R / TP_DIST / TP_ABS
    px: object               # float64[n] 或 None（限价/突破委托价）
    xl: object               # bool[n] 或 None（多头信号平仓）
    xs: object               # bool[n] 或 None（空头信号平仓）
    use_x: bool
    atr: object              # float64[n] 或 None（移动止损用）
    n_conflict: int          # 多空同根为真的根数（on_conflict 处理的对象；raise 时必为 0）
    # ---- 结构位（lvl_mode == LVL_OFF 时下面全部为 None）
    lvl_mode: int = _L.LVL_OFF
    lvl_l: object = None     # float64[n]：持多时的候选止损位（NaN = 无）
    lvl_s: object = None     # float64[n]：持空时的候选止损位
    lsn_l: object = None     # int64[n]：lvl_l 的确认根下标；没有位的根为 -1
    lsn_s: object = None     # int64[n]
    lchk: object = None      # bool[n] 或 None：close 模式的收盘检查根（None = 每根都查）

    def fields(self) -> dict:
        """只含非 None 数组的字典，给前视审计用。

        结构位的确认根下标以「年龄」t - lvl_since[t] 的形式给出（没有位的根为 -1）：
        审计会在截断 / 平移过起点的窗口上重算，绝对下标随窗口起点变化，年龄不变。"""
        out = {}
        for name in ("sig", "sl", "tp", "px", "xl", "xs", "atr"):
            v = getattr(self, name)
            if v is not None:
                out[name] = v
        if self.lvl_mode != _L.LVL_OFF:
            t = np.arange(self.lvl_l.shape[0], dtype=np.int64)
            out["lvl_long"] = self.lvl_l
            out["lvl_short"] = self.lvl_s
            out["lvl_age_long"] = np.where(self.lsn_l >= 0, t - self.lsn_l, -1)
            out["lvl_age_short"] = np.where(self.lsn_s >= 0, t - self.lsn_s, -1)
            if self.lchk is not None:
                out["lvl_check"] = self.lchk
        return out

    def lvl_args(self) -> tuple:
        """内核用的结构位参数 (lvl_l, lvl_s, lsn_l, lsn_s, lchk, lvl_mode)：可写、C 连续的普通数组；
        功能关闭时为长度 1 的占位数组（内核不读）。close 模式未给 lvl_check 时为全 True。"""
        if self.lvl_mode == _L.LVL_OFF:
            return (np.zeros(1, np.float64), np.zeros(1, np.float64), np.zeros(1, np.int64),
                    np.zeros(1, np.int64), np.zeros(1, np.bool_), _L.LVL_OFF)
        n = self.lvl_l.shape[0]
        if self.lvl_mode == _L.LVL_CLOSE:
            chk = np.ones(n, np.bool_) if self.lchk is None else np.array(self.lchk, dtype=np.bool_, order="C")
        else:
            chk = np.zeros(1, np.bool_)
        return (np.array(self.lvl_l, dtype=np.float64, order="C"), np.array(self.lvl_s, dtype=np.float64, order="C"),
                np.array(self.lsn_l, dtype=np.int64, order="C"), np.array(self.lsn_s, dtype=np.int64, order="C"),
                chk, int(self.lvl_mode))


# ---------------------------------------------------------------- 内部工具
def _utc(ts_ms) -> str:
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def _ro(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def _check_1d(name: str, a: np.ndarray, n: int) -> None:
    if a.ndim != 1:
        raise IntentError(f"{name} 必须是一维数组，实际 ndim={a.ndim}。修复：确认它是按 K 线逐根算出的一维数组。")
    if a.shape[0] != n:
        raise IntentError(f"{name} 长度为 {a.shape[0]}，必须等于 ctx.n={n}。"
                          f"修复：确认该数组是在 ctx 的全部 K 线上算出的（不要切片、截断或少算几根）。")


def _bool_arr(name: str, x, n: int):
    """bool 数组：必须是 bool dtype，长度 n。返回只读副本。"""
    if x is None:
        return None
    a = np.asarray(x)
    _check_1d(name, a, n)
    if a.dtype != np.bool_:
        extra = ""
        if a.dtype.kind == "f":
            extra = "（float 数组通常来自 np.where(..., 1.0, 0.0) 或含 NaN）"
        raise IntentError(f"{name} 必须是 bool 数组，实际 dtype={a.dtype}。{extra}"
                          f"修复：用比较运算得到布尔值，例如 {name} = c > hi，不要用 1.0/0.0 或 NaN。")
    return _ro(np.array(a, dtype=np.bool_, copy=True))


def _num_arr(name: str, x, n: int):
    """数值数组（float64）：允许 NaN（表示该根无效），dtype 必须是整数或浮点。返回只读副本。"""
    if x is None:
        return None
    a = np.asarray(x)
    if a.dtype == np.bool_ or a.dtype.kind not in "fiu":
        raise IntentError(f"{name} 必须是数值数组（float），实际 dtype={a.dtype}。"
                          f"修复：确认它是按 K 线算出的价格或距离数组，例如 atr 或 c + 1.0。")
    _check_1d(name, a, n)
    return _ro(np.array(a, dtype=np.float64, copy=True))


def _sig_arr(x, n: int, ts) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == np.bool_ or a.dtype.kind not in "iu":
        raise IntentError(f"sig 必须是整数数组（取值 -1/0/1），实际 dtype={a.dtype}。"
                          f"修复：若是布尔信号请改用 long= / short=；若是整数信号请确保 dtype 为整数。")
    _check_1d("sig", a, n)
    bad = ~np.isin(a, (-1, 0, 1))
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise IntentError(f"sig 只能取 -1 / 0 / 1，第一处越界的值 {int(a[i])} 出现在 {_utc(ts[i])}"
                          f"（共 {int(bad.sum())} 根越界）。修复：+1 做多、-1 做空、0 无信号。")
    return _ro(a.astype(np.int8))


def _by_side(name: str, value, sig: np.ndarray, n: int):
    """单数组原样（只读副本）；二元组 (多头值, 空头值) 则按信号方向取值，无信号的根取 NaN。"""
    if isinstance(value, tuple):
        if len(value) != 2:
            raise IntentError(f"{name} 用元组时必须正好两个元素 ({name}_long, {name}_short)，实际 {len(value)} 个。")
        lo = _num_arr(f"{name}_long", value[0], n)
        sh = _num_arr(f"{name}_short", value[1], n)
        out = np.full(n, np.nan)
        m_l = sig == 1
        m_s = sig == -1
        out[m_l] = lo[m_l]
        out[m_s] = sh[m_s]
        return _ro(out)
    return _num_arr(name, value, n)


def _single_only(name: str, value, n: int):
    if isinstance(value, tuple):
        raise IntentError(f"{name} 必须是单个数组，不能是元组。需要分方向请用 stop=(stop_long, stop_short) 的形式。")
    return _num_arr(name, value, n)


def _since_arr(name: str, x, lvl: np.ndarray, n: int, ts) -> np.ndarray:
    """确认根下标：整数数组，或浮点数组（有位的根必须是有限整数值；没有位的根可为 NaN）。
    有位的根要求 since <= t（因果）。返回 int64[n]，没有位的根统一为 -1。"""
    a = np.asarray(x)
    if a.dtype == np.bool_ or a.dtype.kind not in "fiu":
        raise IntentError(f"{name} 必须是整数数组（K 线下标），实际 dtype={a.dtype}。"
                          f"修复：给出该结构位被确认的那根 K 线的下标，例如摆动低点的确认根 t。")
    _check_1d(name, a, n)
    has = ~np.isnan(lvl)
    if a.dtype.kind == "f":
        v = a[has]
        bad = ~np.isfinite(v) | (v != np.floor(v))
        if bad.any():
            i = int(np.flatnonzero(has)[np.flatnonzero(bad)[0]])
            raise IntentError(f"{name} 在有结构位的根上必须是整数下标，{_utc(ts[i])} 处为 {a[i]!r}。"
                              f"修复：没有结构位的根把位设为 NaN 即可；有位的根给出确认根的整数下标。")
    out = np.full(n, -1, dtype=np.int64)
    out[has] = a[has].astype(np.int64)
    t = np.arange(n, dtype=np.int64)
    fut = has & (out > t)
    if fut.any():
        i = int(np.flatnonzero(fut)[0])
        raise IntentError(f"{name} 不能晚于当根：{_utc(ts[i])}（第 {i} 根）的确认根为第 {int(out[i])} 根，"
                          f"共 {int(fut.sum())} 根违规。结构位只能在确认之后使用（lvl_since[t] <= t）。"
                          f"修复：在确认之前把该根的位设为 NaN，或把确认根改成真正得知该位的那根。")
    return _ro(out)


def _lvl_norm(intent, n: int, ts) -> dict:
    """结构位字段的校验与归一化。返回给 NormIntent 的关键字参数（功能关闭时为空 dict）。"""
    g = lambda k: getattr(intent, k, None)   # noqa: E731
    lo_in, sh_in = g("lvl_long"), g("lvl_short")
    sn, sn_l, sn_s = g("lvl_since"), g("lvl_since_long"), g("lvl_since_short")
    mode, chk = g("lvl_mode"), g("lvl_check")
    if lo_in is None and sh_in is None:
        extra = [k for k, v in (("lvl_since", sn), ("lvl_since_long", sn_l), ("lvl_since_short", sn_s),
                                ("lvl_mode", mode), ("lvl_check", chk)) if v is not None]
        if extra:
            raise IntentError(f"给了 {extra} 但没有给结构位 lvl_long / lvl_short。"
                              f"修复：补上结构位数组，或去掉这些字段。")
        return {}
    if mode is None or not isinstance(mode, str) or mode not in _L.LVL_MODES:
        raise IntentError(f"给了结构位时必须给 lvl_mode，取值 {list(_L.LVL_MODES)}，实际 {mode!r}。"
                          f"'touch' = 收紧盘中止损（下一根起生效，盘中触及即离场）；"
                          f"'close' = 只在收盘越过时按收盘价离场。")
    if sn is not None and (sn_l is not None or sn_s is not None):
        raise IntentError("lvl_since（两侧共用）与 lvl_since_long / lvl_since_short 只能二选一。")
    nan = np.full(n, np.nan)
    out = {"lvl_mode": int(_L.LVL_MODES[mode])}
    for side, lv_in, sn_side, key_l, key_s in (("long", lo_in, sn_l, "lvl_l", "lsn_l"),
                                               ("short", sh_in, sn_s, "lvl_s", "lsn_s")):
        if lv_in is None:
            if sn_side is not None:
                raise IntentError(f"给了 lvl_since_{side} 但没有给 lvl_{side}。修复：补上 lvl_{side} 或去掉 lvl_since_{side}。")
            out[key_l] = _ro(nan.copy())
            out[key_s] = _ro(np.full(n, -1, dtype=np.int64))
            continue
        lv = _num_arr(f"lvl_{side}", lv_in, n)
        if np.isinf(lv).any():
            i = int(np.flatnonzero(np.isinf(lv))[0])
            raise IntentError(f"lvl_{side} 含 inf（{_utc(ts[i])}）。修复：没有结构位的根用 NaN，不要用 ±inf。")
        src = sn if sn is not None else sn_side
        if src is None:
            raise IntentError(f"给了 lvl_{side} 时必须给确认根下标 lvl_since 或 lvl_since_{side}"
                              f"（int 数组，该位被确认的 K 线下标）。只有确认根晚于成交根的位才会被使用。")
        nm = "lvl_since" if sn is not None else f"lvl_since_{side}"
        out[key_l] = lv
        out[key_s] = _since_arr(nm, src, lv, n, ts)
    if chk is not None and out["lvl_mode"] == _L.LVL_CLOSE:
        out["lchk"] = _bool_arr("lvl_check", chk, n)
    elif chk is not None:
        _bool_arr("lvl_check", chk, n)      # touch 模式忽略 lvl_check（仍检查形状与类型）
    return out


# ---------------------------------------------------------------- 归一化
def normalize(intent, ctx, *, entry="close", uses_trail=False, uses_tp_R=False,
              sl_mult_varies=False, on_conflict="raise") -> NormIntent:
    """把策略返回的 Intent 校验并转成内核需要的数组。

    entry：'close' | 'next_open' | 'limit' | 'stop'。
    uses_trail：策略用移动止损（必须给 atr）。uses_tp_R：止盈用 R 倍数（cfg 里的 tp_R）。
    sl_mult_varies：出场网格会改 sl_mult（此时不能用绝对价止损）。
    on_conflict：多空同根为真时 'raise'（默认，报错）/ 'flat'（该根不进场）/ 'long' / 'short'。
    """
    if not isinstance(intent, Intent):
        raise IntentError(
            f"策略函数必须返回 Intent 对象，实际返回 {type(intent).__name__}。"
            f"正确写法示例：return Intent(long=long_mask, stop_dist=atr14)；"
            f"进场至少给 long/short 或 sig 之一，止损给 stop 或 stop_dist 之一。")
    n = int(ctx.n)
    ts = ctx.ts

    if not isinstance(entry, str) or entry not in _ENTRY_NAMES:
        raise IntentError(f"entry 必须是 {list(_ENTRY_NAMES)} 之一，实际 {entry!r}。")
    if on_conflict not in _CONFLICT_POLICIES:
        raise IntentError(f"on_conflict 必须是 {list(_CONFLICT_POLICIES)} 之一，实际 {on_conflict!r}。")

    # ---- 进场信号
    if intent.sig is not None and (intent.long is not None or intent.short is not None):
        raise IntentError("sig 与 long/short 只能二选一：用 sig（-1/0/1）时不要再给 long/short。")
    n_conflict = 0
    if intent.sig is not None:
        sig = _sig_arr(intent.sig, n, ts)
    elif intent.long is None and intent.short is None:
        raise IntentError("进场信号缺失：long/short（bool 数组）与 sig（int 数组）必须给一个。"
                          "没有信号时请显式给全 False 的 long=np.zeros(ctx.n, bool)。")
    else:
        lo = _bool_arr("long", intent.long, n)
        sh = _bool_arr("short", intent.short, n)
        if lo is None:
            lo = np.zeros(n, dtype=np.bool_)
        if sh is None:
            sh = np.zeros(n, dtype=np.bool_)
        conflict = lo & sh
        n_conflict = int(conflict.sum())
        if n_conflict:
            if on_conflict == "raise":
                first = np.flatnonzero(conflict)[:3]
                times = "、".join(_utc(ts[i]) for i in first)
                raise IntentError(
                    f"多头 long 与空头 short 在同一根 K 线上同时为真，共 {n_conflict} 根；前 3 根：{times}。"
                    f"修复：把两个条件改成互斥（例如空头写成 short_cond & ~long_cond）；"
                    f"或传 on_conflict='flat'（该根不进场）/'long' / 'short' 明确指定。")
            if on_conflict == "flat":
                lo = lo & ~conflict
                sh = sh & ~conflict
            elif on_conflict == "long":
                sh = sh & ~conflict
            else:  # short
                lo = lo & ~conflict
        sig = _ro(np.where(lo, np.int8(1), np.where(sh, np.int8(-1), np.int8(0))).astype(np.int8))

    # ---- 止损
    if intent.stop is not None and intent.stop_dist is not None:
        raise IntentError("stop（绝对价）与 stop_dist（距离）只能二选一，不能同时给。")
    if intent.stop is None and intent.stop_dist is None:
        raise IntentError("止损缺失：必须给 stop（绝对价）或 stop_dist（正的距离）之一。"
                          "例如 stop_dist=ctx.atr(14) * 2。")
    if intent.stop is not None:
        if sl_mult_varies:
            raise IntentError("sl_mult_varies=True 时不能用绝对价 stop：出场网格会乘 sl_mult，绝对价会被错乘。"
                              "修复：改用 stop_dist（距离），由 sl_mult 缩放。")
        sl = _by_side("stop", intent.stop, sig, n)
        sl_abs = True
    else:
        sl = _single_only("stop_dist", intent.stop_dist, n)
        sl_abs = False

    # ---- 止盈
    if intent.tp is not None and intent.tp_dist is not None:
        raise IntentError("tp（绝对价）与 tp_dist（距离）只能二选一，不能同时给。")
    if (intent.tp is not None or intent.tp_dist is not None) and uses_tp_R:
        raise IntentError("uses_tp_R=True 表示止盈用 R 倍数（cfg 的 tp_R），与 tp / tp_dist 冲突，请只保留一种。")
    if intent.tp is not None:
        tp_mode = _L.TP_ABS
        tp = _by_side("tp", intent.tp, sig, n)
    elif intent.tp_dist is not None:
        tp_mode = _L.TP_DIST
        tp = _single_only("tp_dist", intent.tp_dist, n)
    elif uses_tp_R:
        tp_mode = _L.TP_R
        tp = None
    else:
        tp_mode = _L.TP_NONE
        tp = None

    # ---- 委托价
    if entry in ("limit", "stop"):
        if intent.price is None:
            raise IntentError(f"entry={entry!r} 时必须给 price（委托价数组，或 (多头价, 空头价) 元组）。"
                              f"例如 price=ctx.h_prev_max 这类按信号方向算出的价格。")
        px = _by_side("price", intent.price, sig, n)
    else:
        if intent.price is not None:
            raise IntentError(f"entry={entry!r} 不使用委托价，不能给 price。"
                              f"需要限价/突破进场请把 entry 改为 'limit' 或 'stop'。")
        px = None

    # ---- 信号平仓
    if intent.exit_long is None and intent.exit_short is None:
        xl = None
        xs = None
        use_x = False
    else:
        xl = _bool_arr("exit_long", intent.exit_long, n)
        xs = _bool_arr("exit_short", intent.exit_short, n)
        if xl is None:
            xl = _ro(np.zeros(n, dtype=np.bool_))
        if xs is None:
            xs = _ro(np.zeros(n, dtype=np.bool_))
        use_x = True

    # ---- 移动止损的 ATR
    if uses_trail and intent.atr is None:
        raise IntentError("uses_trail=True 时必须给 atr 数组，例如 atr=ctx.atr(14)。")
    atr = _num_arr("atr", intent.atr, n)

    # ---- 结构位
    lvl = _lvl_norm(intent, n, ts)

    return NormIntent(sig=sig, sl=sl, sl_abs=sl_abs, tp=tp, tp_mode=int(tp_mode), px=px,
                      xl=xl, xs=xs, use_x=use_x, atr=atr, n_conflict=n_conflict, **lvl)


def signal_stats(norm: NormIntent, ctx=None) -> dict:
    """信号统计：多头/空头信号数、信号 bar 上止损为 NaN 的个数、冲突根数。"""
    sig = norm.sig
    on = sig != 0
    return {
        "n_bars": int(sig.shape[0]),
        "n_long": int((sig == 1).sum()),
        "n_short": int((sig == -1).sum()),
        "sl_nan_on_signal": int(np.isnan(norm.sl[on]).sum()),
        "n_conflict": int(norm.n_conflict),
    }
