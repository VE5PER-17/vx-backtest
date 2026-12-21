"""随机测试场景生成器。make_case(seed) 返回 pyref.run_one_py 的关键字参数字典。

只用 np.random.default_rng(seed)，同一个 seed 永远得到同一个场景。全部是合成数据。
"""
import math
import os
import sys

import numpy as np

_VX_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
if _VX_DIR not in sys.path:
    sys.path.insert(0, _VX_DIR)

from vx._layout import (  # noqa: E402
    C_BE_OFF, C_BE_R, C_NCFG, C_PT_FRAC, C_PT_R, C_SL_MULT, C_TIME_MINR, C_TIME_N, C_TP_R,
    C_TRAIL_MULT, C_TRAIL_START,
    E_CLOSE, E_LIMIT, E_NEXT_OPEN, E_STOP,
    TP_ABS, TP_DIST, TP_NONE, TP_R,
)

_H8_MS = 8 * 3600 * 1000
_STEP_CHOICES_MS = (60_000, 900_000, 3_600_000, 14_400_000)
_NAN = float("nan")
_INF = float("inf")


def _wilder_atr(H, L, C, period):
    """真实的 Wilder ATR；开头 period-1 根为 NaN。TR 恒 > 0（h > l 已保证）。"""
    n = len(C)
    prev_c = np.concatenate(([C[0]], C[:-1]))
    tr = np.maximum(H - L, np.maximum(np.abs(H - prev_c), np.abs(L - prev_c)))
    atr = np.full(n, _NAN, dtype=np.float64)
    if n >= period:
        atr[period - 1] = tr[:period].mean()
        for i in range(period, n):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    return atr


def _gen_ohlc(rng, n):
    """随机游走 K 线。偶尔跳空（开盘相对前收 0.5%-3%），偶尔长影线。保证 h>=max(o,c)、l<=min(o,c)、l>0。"""
    vol = float(rng.uniform(0.002, 0.012))
    rets = rng.normal(0.0, vol, size=n)
    gap_flag = rng.random(n) < 0.03
    gap_sign = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    gap_size = rng.uniform(0.005, 0.03, size=n)
    hi_noise = np.abs(rng.normal(0.0, vol, size=n)) * 0.5 + 1e-4
    lo_noise = np.abs(rng.normal(0.0, vol, size=n)) * 0.5 + 1e-4
    wick_flag = rng.random(n) < 0.02
    wick_up = rng.random(n) < 0.5
    wick_size = rng.uniform(0.01, 0.04, size=n)

    O = np.empty(n, dtype=np.float64)
    H = np.empty(n, dtype=np.float64)
    L = np.empty(n, dtype=np.float64)
    C = np.empty(n, dtype=np.float64)
    prev_close = float(rng.uniform(5.0, 50000.0))
    for t in range(n):
        if t == 0 or not gap_flag[t]:
            open_ = prev_close
        else:
            open_ = prev_close * (1.0 + gap_sign[t] * gap_size[t])
        close = open_ * (1.0 + rets[t])
        body_hi = max(open_, close)
        body_lo = min(open_, close)
        hi = body_hi * (1.0 + hi_noise[t])
        lo = body_lo * (1.0 - lo_noise[t])
        if wick_flag[t]:
            if wick_up[t]:
                hi = body_hi * (1.0 + wick_size[t])
            else:
                lo = body_lo * (1.0 - wick_size[t])
        O[t] = open_
        H[t] = hi
        L[t] = lo
        C[t] = close
        prev_close = close
    return O, H, L, C


def _f64(x):
    return np.ascontiguousarray(x, dtype=np.float64)


def make_case(seed):
    rng = np.random.default_rng(seed)

    # ---- K 线与时间
    n = int(rng.integers(200, 3001))
    step = int(_STEP_CHOICES_MS[int(rng.integers(0, len(_STEP_CHOICES_MS)))])
    base_k = int(rng.integers(55_000, 65_000))  # 第 base_k 个 8h 整数倍，约 2024–2026
    ts = (base_k * _H8_MS + np.arange(n, dtype=np.int64) * step).astype(np.int64)
    O, H, L, C = _gen_ohlc(rng, n)

    # ---- ATR（平滑正数序列，开头 NaN）
    period = int(rng.integers(5, 21))
    atr = _wilder_atr(H, L, C, period)
    a_fb = np.where(np.isfinite(atr), atr, 0.002 * C)  # 生成价位时用的 ATR（开头 NaN 用兜底值）

    # ---- 信号：稀疏，多空都有
    density = float(rng.uniform(0.01, 0.15))
    hit = rng.random(n) < density
    sgn = np.where(rng.random(n) < 0.5, 1, -1)
    sig = np.zeros(n, dtype=np.int8)
    sig[hit] = sgn[hit]
    # 每根 bar 的"方向"：有信号用信号方向，否则随机
    side_t = np.where(sig != 0, sig, np.where(rng.random(n) < 0.5, 1, -1)).astype(np.float64)

    # ---- 进场方式与 ttl
    entry_mode = int(rng.integers(0, 4))
    ttl = int(rng.integers(1, 11))

    # ---- px：LIMIT/STOP 才读；大多数合法（离收盘 0.1-2 ATR 的被动/突破一侧），约 5% 非法
    if entry_mode in (E_LIMIT, E_STOP):
        k_px = rng.uniform(0.1, 2.0, size=n)
        s_px = side_t if entry_mode == E_STOP else -side_t  # px = C + s_px*k*a 才合法
        px = C + s_px * k_px * a_fb
        bad = rng.random(n) < 0.05
        nan_pick = rng.random(n) < 0.33
        px = np.where(bad & nan_pick, _NAN, px)
        px = np.where(bad & ~nan_pick, C - s_px * k_px * a_fb, px)  # 错误一侧
    else:
        if rng.random() < 0.5:
            px = np.full(1, _NAN)  # 占位，不读
        else:
            px = C * (1.0 + rng.uniform(-0.05, 0.05, size=n))  # 有值但不读

    # ---- 止损：距离模式 sl = atr（含开头 NaN）；绝对价模式 sl = C ∓ k*ATR，少数非法
    sl_abs = bool(rng.random() < 0.5)
    if not sl_abs:
        sl = atr.copy()
    else:
        k_sl = rng.uniform(0.5, 4.0, size=n)
        sl = C - side_t * k_sl * a_fb
        bad = rng.random(n) < 0.03
        nan_pick = rng.random(n) < 0.3
        sl = np.where(bad & nan_pick, _NAN, sl)
        sl = np.where(bad & ~nan_pick, C + side_t * k_sl * a_fb, sl)  # 错误一侧

    # ---- 止盈
    tp_mode = int(rng.integers(0, 4))
    if tp_mode == TP_DIST:
        tp = rng.uniform(0.5, 4.0, size=n) * a_fb
        tp = np.where(rng.random(n) < 0.2, _NAN, tp)  # 不设止盈
        illegal = rng.random(n) < 0.01
        tp = np.where(illegal, -0.5 * a_fb, tp)  # 非法（<= 0）
    elif tp_mode == TP_ABS:
        k_tp = rng.uniform(0.5, 4.0, size=n)
        tp = C + side_t * k_tp * a_fb
        tp = np.where(rng.random(n) < 0.2, _NAN, tp)
        illegal = rng.random(n) < 0.01
        tp = np.where(illegal, C - side_t * k_tp * a_fb, tp)  # 错误一侧
    else:
        if rng.random() < 0.5:
            tp = np.full(1, _NAN)  # 占位，不读
        else:
            tp = C * (1.0 + rng.uniform(-0.05, 0.05, size=n))

    # ---- 出场配置 cfg（NaN = 关闭；各功能独立开关）
    cfg = np.full(C_NCFG, _NAN, dtype=np.float64)
    cfg[C_SL_MULT] = float(rng.uniform(0.5, 4.0))
    cfg[C_TP_R] = float(rng.uniform(0.5, 3.0)) if rng.random() < 0.7 else _NAN

    if rng.random() < 0.5:
        cfg[C_BE_R] = float(rng.uniform(0.5, 2.0))
    cfg[C_BE_OFF] = 0.001 if rng.random() < 0.5 else 0.0

    trail_on = bool(rng.random() < 0.5)
    if trail_on:
        cfg[C_TRAIL_START] = float(rng.uniform(0.5, 3.0))
    cfg[C_TRAIL_MULT] = float(rng.uniform(1.0, 4.0))

    if rng.random() < 0.5:
        cfg[C_TIME_N] = float(rng.integers(3, 101))
    cfg[C_TIME_MINR] = [_INF, 0.0, 0.5][int(rng.integers(0, 3))]

    if rng.random() < 0.5:
        cfg[C_PT_FRAC] = float(rng.uniform(0.25, 0.75))
        cfg[C_PT_R] = float(rng.uniform(0.5, 2.0))

    # 若 trail 关闭且 sl 不是 atr，atr 可以给占位数组（不读）
    if (not trail_on) and sl_abs and rng.random() < 0.5:
        atr_arg = np.ones(1, dtype=np.float64)
    else:
        atr_arg = atr

    # ---- 出场信号 xl/xs
    use_x = bool(rng.random() < 0.5)
    if use_x:
        dens_x = float(rng.uniform(0.02, 0.1))
        xl = rng.random(n) < dens_x
        xs = rng.random(n) < dens_x
    else:
        if rng.random() < 0.5:
            xl = np.zeros(1, dtype=bool)
            xs = np.zeros(1, dtype=bool)
        else:
            xl = rng.random(n) < 0.05  # 不读
            xs = rng.random(n) < 0.05

    # ---- 资金费：一半场景全 0；另一半在 ts % 8h == 0 的 bar 上放随机费率
    rate = np.zeros(n, dtype=np.float64)
    if rng.random() < 0.5:
        settle = (ts % _H8_MS) == 0
        vals = rng.uniform(-0.0005, 0.001, size=n)
        rate = np.where(settle, vals, 0.0)

    # ---- 成本与其他标量
    fee_taker = float(rng.uniform(0.0002, 0.001))
    fee_maker = float(rng.uniform(0.0, 0.0005))
    slip = float(rng.uniform(0.0, 0.0005))
    slip_limit = 0.0 if rng.random() < 0.5 else float(rng.uniform(0.0, 0.0001))
    warm = int(rng.integers(0, 101))
    end_flat = bool(rng.random() < 0.5)
    legacy_funding = bool(rng.random() < 0.5)

    return {
        "ts": _f64_ts(ts),
        "O": _f64(O),
        "H": _f64(H),
        "L": _f64(L),
        "C": _f64(C),
        "sig": np.ascontiguousarray(sig, dtype=np.int8),
        "px": _f64(px),
        "sl": _f64(sl),
        "tp": _f64(tp),
        "atr": _f64(atr_arg),
        "xl": np.ascontiguousarray(xl, dtype=bool),
        "xs": np.ascontiguousarray(xs, dtype=bool),
        "rate": _f64(rate),
        "entry_mode": int(entry_mode),
        "ttl": int(ttl),
        "sl_abs": bool(sl_abs),
        "tp_mode": int(tp_mode),
        "use_x": bool(use_x),
        "fee_taker": float(fee_taker),
        "fee_maker": float(fee_maker),
        "slip": float(slip),
        "slip_limit": float(slip_limit),
        "warm": int(warm),
        "end_flat": bool(end_flat),
        "legacy_funding": bool(legacy_funding),
        "cfg": cfg,
    }


def _f64_ts(ts):
    return np.ascontiguousarray(ts, dtype=np.int64)


_ENTRY_NAMES = {E_CLOSE: "CLOSE", E_NEXT_OPEN: "NEXT_OPEN", E_LIMIT: "LIMIT", E_STOP: "STOP"}
_TP_NAMES = {TP_NONE: "none", TP_R: "R", TP_DIST: "DIST", TP_ABS: "ABS"}


def describe(case):
    """一行文字概括这个场景开了哪些功能。"""
    cfg = case["cfg"]

    def on(i):
        return math.isfinite(float(cfg[i]))

    n = len(case["O"])
    nsig = int(np.count_nonzero(case["sig"]))
    nrate = int(np.count_nonzero(case["rate"]))
    parts = [
        "n=%d" % n,
        "entry=%s" % _ENTRY_NAMES[case["entry_mode"]],
        "ttl=%d" % case["ttl"],
        "nsig=%d" % nsig,
        "sl=%s" % ("abs" if case["sl_abs"] else "dist"),
        "tp=%s" % _TP_NAMES[case["tp_mode"]],
        "be=%s" % ("on" if on(C_BE_R) else "off"),
        "trail=%s" % ("on" if on(C_TRAIL_START) else "off"),
        "time=%s" % (("on(minR=%s)" % cfg[C_TIME_MINR]) if on(C_TIME_N) else "off"),
        "pt=%s" % ("on" if on(C_PT_FRAC) else "off"),
        "use_x=%d" % int(case["use_x"]),
        "rate=%s" % ("%d_bars" % nrate if nrate else "0"),
        "end_flat=%d" % int(case["end_flat"]),
        "legacy=%d" % int(case["legacy_funding"]),
        "warm=%d" % case["warm"],
    ]
    return " ".join(parts)
