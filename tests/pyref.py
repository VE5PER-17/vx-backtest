"""纯 Python 撮合参考实现（只依据 vx/SEMANTICS.md 写成，与任何 numba 内核互相独立）。

写法：朴素的 for 循环逐根 K 线走 A→G，仓位是一个 dict，未成交委托也是一个 dict。
浮点表达式的运算顺序照 SEMANTICS.md 的写法。
"""
import math
import os
import sys

import numpy as np

_VX_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
if _VX_DIR not in sys.path:
    sys.path.insert(0, _VX_DIR)

from _layout import (  # noqa: E402
    C_BE_OFF, C_BE_R, C_NCFG, C_PT_FRAC, C_PT_R, C_SL_MULT, C_TIME_MINR, C_TIME_N, C_TP_R,
    C_TRAIL_MULT, C_TRAIL_START,
    E_CLOSE, E_LIMIT, E_NEXT_OPEN, E_STOP,
    I_BAD_ORDERS, I_BE_MOVES, I_BLK_EXIT_BAR, I_BLK_INPOS, I_BLK_LAST_BAR, I_BLK_WARM,
    I_BOTH_STOP_FIRST, I_END_CLOSED, I_ENTRIES, I_FUNDING_CHARGES, I_GAP_FILLS, I_NINFO,
    I_OPEN_AT_END, I_ORD_EXPIRED, I_ORD_FILLED, I_ORD_PLACED, I_ORD_REPLACED, I_PARTIAL,
    I_SIG_EXITS, I_TIME_EXITS, I_TRAIL_MOVES,
    R_BE, R_END, R_SIG, R_SL, R_TIME, R_TP, R_TRAIL, R_LVL,
    LVL_TOUCH, LVL_CLOSE,
    T_DIST, T_EXIT_BAR, T_EXIT_FILL, T_ENTRY_BAR, T_ENTRY_FILL, T_ENTRY_REF, T_FEE, T_FUNDING,
    T_GAP, T_GROSS_MID, T_MAKER, T_NCOL, T_NET, T_PARTIAL, T_R, T_REASON, T_RET_BP, T_SIDE,
    T_SIG_BAR, T_SL0, T_SLIP, T_STOP_AT_EXIT, T_TP0,
    TP_ABS, TP_DIST, TP_R,
)

_NAN = float("nan")
_INF = float("inf")


def _fin(x):
    return math.isfinite(x)


def run_one_py(ts, O, H, L, C, sig, px, sl, tp, atr, xl, xs, rate,
               entry_mode, ttl, sl_abs, tp_mode, use_x,
               fee_taker, fee_maker, slip, slip_limit,
               warm, end_flat, legacy_funding, cfg,
               lvl_l=None, lvl_s=None, lsn_l=None, lsn_s=None, lchk=None, lvl_mode=0):
    """返回 (trades, info)。

    结构位（SEMANTICS §4.F3 / §4.L）：lvl_mode 0 = 关闭，1 = touch，2 = close；lchk 只在 close 时读（None = 全 True）。

    trades: float64[nt, T_NCOL]，列定义见 _layout.py 的 T_*。
    info:   int64[I_NINFO]，计数器定义见 _layout.py 的 I_*。

    注：ts 不参与撮合逻辑。资金费的结算时点完全由 rate[t] != 0 表示。
    """
    n = len(O)
    cf = [float(v) for v in np.asarray(cfg, dtype=np.float64).tolist()]
    if len(cf) != C_NCFG:
        raise ValueError("cfg 长度必须是 C_NCFG")

    # 数组先 tolist。功能关闭时不读对应数组（它们可能是长度 1 的占位数组）。
    Ol = O.tolist()
    Hl = H.tolist()
    Ll = L.tolist()
    Cl = C.tolist()
    sgl = sig.tolist()
    rtl = rate.tolist()
    sll = sl.tolist()
    use_px = entry_mode in (E_LIMIT, E_STOP)
    pxl = px.tolist() if use_px else None
    use_tp = tp_mode in (TP_DIST, TP_ABS)
    tpl = tp.tolist() if use_tp else None
    trail_on = _fin(cf[C_TRAIL_START])
    atrl = atr.tolist() if trail_on else None
    xll = xl.tolist() if use_x else None
    xsl = xs.tolist() if use_x else None
    if lvl_mode:
        lvl_side = {1: (lvl_l.tolist(), lsn_l.tolist()), -1: (lvl_s.tolist(), lsn_s.tolist())}
        chkl = lchk.tolist() if (lvl_mode == LVL_CLOSE and lchk is not None) else None

    # 第 t 根对仓位 pos 有效的结构位：位有限、确认根 > 成交根、确认根 <= t；否则 None
    def lvl_valid(pos, t):
        vals, since = lvl_side[pos["side"]]
        v = vals[t]
        k = since[t]
        if math.isnan(v) or not (k > pos["entry_bar"]) or k > t:
            return None
        return v

    info = [0] * I_NINFO
    trades = []
    # st["pos"]：当前仓位 dict 或 None；st["order"]：未成交委托 dict 或 None；st["exit_bar"]：最近一次平仓的 bar
    st = {"pos": None, "order": None, "exit_bar": -1}

    # ------------------------------------------------------------------ 第 3 节：平掉一段
    def close_segment(pos, q, mid, gap):
        side = pos["side"]
        fill_x = mid * (1 - side * slip)  # 所有平仓都是吃单
        pos["gross"] += side * q * (fill_x - pos["entry_fill"])
        pos["gross_mid"] += side * q * (mid - pos["entry_ref"])
        pos["fee_out"] += fee_taker * q * fill_x
        pos["exit_fill"] = fill_x
        pos["gap"] = gap  # 记录的是最后一段是否跳空

    # 整笔结束：写一行成交记录，并清空仓位
    def finish_trade(pos, reason, bar):
        net = pos["gross"] - pos["fee_in"] - pos["fee_out"] - pos["fund"]
        slip_cost = pos["gross_mid"] - pos["gross"]
        fee = pos["fee_in"] + pos["fee_out"]
        R = net / pos["dist"]
        ret_bp = net / pos["entry_fill"] * 1e4
        row = [0.0] * T_NCOL
        row[T_SIDE] = float(pos["side"])
        row[T_SIG_BAR] = float(pos["sig_bar"])
        row[T_ENTRY_BAR] = float(pos["entry_bar"])
        row[T_EXIT_BAR] = float(bar)
        row[T_ENTRY_REF] = pos["entry_ref"]
        row[T_ENTRY_FILL] = pos["entry_fill"]
        row[T_EXIT_FILL] = pos["exit_fill"]
        row[T_DIST] = pos["dist"]
        row[T_SL0] = pos["sl0"]
        row[T_TP0] = pos["tp0"]
        row[T_STOP_AT_EXIT] = pos["cur_sl"]
        row[T_REASON] = float(reason)
        row[T_GAP] = 1.0 if pos["gap"] else 0.0
        row[T_PARTIAL] = 1.0 if pos["partial_done"] else 0.0
        row[T_MAKER] = 1.0 if pos["maker"] else 0.0
        row[T_GROSS_MID] = pos["gross_mid"]
        row[T_SLIP] = slip_cost
        row[T_FEE] = fee
        row[T_FUNDING] = pos["fund"]
        row[T_NET] = net
        row[T_R] = R
        row[T_RET_BP] = ret_bp
        trades.append(row)
        st["exit_bar"] = bar
        st["pos"] = None

    # 平掉全部剩余数量
    def close_all(pos, mid, reason, gap, bar):
        close_segment(pos, pos["qty"], mid, gap)
        finish_trade(pos, reason, bar)

    # ------------------------------------------------------------------ 第 2 节：开仓
    # 返回仓位 dict；合法性不过返回 None 并计 BAD_ORDERS
    def try_open(side, s, e, ref, maker):
        slip_e = slip_limit if maker else slip
        fee_e = fee_maker if maker else fee_taker
        fill = ref * (1 + side * slip_e)
        if sl_abs:
            sl0 = sll[s]
            dist = side * (fill - sl0)
        else:
            dist = cf[C_SL_MULT] * sll[s]
            sl0 = fill - side * dist
        tpx = tpl[s] if use_tp else _NAN

        ok = _fin(dist) and dist > 0
        if ok and tp_mode == TP_ABS and _fin(tpx) and not (side * (tpx - fill) > 0):
            ok = False
        if ok and tp_mode == TP_DIST and _fin(tpx) and not (tpx > 0):
            ok = False
        if not ok:
            info[I_BAD_ORDERS] += 1
            return None

        tp0 = _NAN
        if tp_mode == TP_R:
            if _fin(cf[C_TP_R]):
                tp0 = fill + side * cf[C_TP_R] * dist
        elif tp_mode == TP_DIST:
            if _fin(tpx):
                tp0 = fill + side * tpx
        elif tp_mode == TP_ABS:
            if _fin(tpx):
                tp0 = tpx

        pt = None
        if _fin(cf[C_PT_FRAC]):
            pt_try = fill + side * cf[C_PT_R] * dist
            if _fin(pt_try):
                pt = pt_try

        info[I_ENTRIES] += 1
        return {
            "side": side,
            "sig_bar": s,
            "entry_bar": e,
            "entry_ref": ref,
            "entry_fill": fill,
            "dist": dist,
            "sl0": sl0,
            "tp0": tp0,
            "maker": maker,
            "qty": 1.0,
            "fee_in": fee_e * fill,
            "fee_out": 0.0,
            "gross": 0.0,
            "gross_mid": 0.0,
            "fund": 0.0,
            "cur_sl": sl0,
            "cur_tp": tp0,
            "src": R_SL,
            "hh": -_INF,
            "ll": _INF,
            "be_on": False,
            "pt": pt,
            "partial_done": False,
            "exit_fill": _NAN,
            "gap": False,
            "lvl_eff": -side * _INF,
        }

    # ------------------------------------------------------------------ 第 4B 节：止损 / 分批 / 止盈
    # direct=False：已有仓位的普通 B 步（跳空按 min/max(o, ·) 成交）
    # direct=True ：成交当根的完整检查（STOP / NEXT_OPEN），mid 直接取触发价，不计跳空
    # 返回 True 表示整笔已平
    def check_stops(pos, o, h, l, direct, bar):
        side = pos["side"]
        up = side > 0
        cur_sl = pos["cur_sl"]
        cur_tp = pos["cur_tp"]
        pt = pos["pt"]
        hit_sl = (l <= cur_sl) if up else (h >= cur_sl)
        hit_tp = _fin(cur_tp) and ((h >= cur_tp) if up else (l <= cur_tp))
        hit_pt = (pt is not None) and ((h >= pt) if up else (l <= pt))

        if hit_sl:
            if hit_tp or hit_pt:
                info[I_BOTH_STOP_FIRST] += 1
            if direct:
                mid = cur_sl
                gap = False
            else:
                mid = min(o, cur_sl) if up else max(o, cur_sl)
                gap = mid != cur_sl
                if gap:
                    info[I_GAP_FILLS] += 1
            close_all(pos, mid, pos["src"], gap, bar)
            return True

        if hit_pt:
            q = pos["qty"] * cf[C_PT_FRAC]
            if direct:
                mid = pt
                gap = False
            else:
                mid = max(o, pt) if up else min(o, pt)
                gap = mid != pt
                if gap:
                    info[I_GAP_FILLS] += 1
            close_segment(pos, q, mid, gap)
            pos["qty"] -= q
            pos["pt"] = None
            pos["partial_done"] = True
            info[I_PARTIAL] += 1

        if hit_tp:
            if direct:
                mid = cur_tp
                gap = False
            else:
                mid = max(o, cur_tp) if up else min(o, cur_tp)
                gap = mid != cur_tp
                if gap:
                    info[I_GAP_FILLS] += 1
            close_all(pos, mid, R_TP, gap, bar)
            return True
        return False

    # 成交当根对 LIMIT 只查止损
    def limit_fill_sl_check(pos, h, l, bar):
        cur_sl = pos["cur_sl"]
        if (pos["side"] > 0 and l <= cur_sl) or (pos["side"] < 0 and h >= cur_sl):
            close_all(pos, cur_sl, R_SL, False, bar)

    # ------------------------------------------------------------------ 第 4F 节：收盘后更新止损
    def update_stops(pos, h, l, t):
        side = pos["side"]
        if side > 0:
            pos["hh"] = max(pos["hh"], h)
        else:
            pos["ll"] = min(pos["ll"], l)

        if _fin(cf[C_BE_R]) and not pos["be_on"]:
            thr = pos["entry_fill"] + side * cf[C_BE_R] * pos["dist"]
            if (side > 0 and h >= thr) or (side < 0 and l <= thr):
                pos["be_on"] = True
                lvl = pos["entry_fill"] * (1 + side * cf[C_BE_OFF])
                if (lvl - pos["cur_sl"]) * side > 0:
                    pos["cur_sl"] = lvl
                    pos["src"] = R_BE
                    info[I_BE_MOVES] += 1

        if _fin(cf[C_TRAIL_START]) and _fin(atrl[t]) and atrl[t] > 0:
            a = atrl[t]
            if side > 0:
                if pos["hh"] >= pos["entry_fill"] + cf[C_TRAIL_START] * pos["dist"]:
                    cand = pos["hh"] - cf[C_TRAIL_MULT] * a
                    if cand > pos["cur_sl"]:
                        pos["cur_sl"] = cand
                        pos["src"] = R_TRAIL
                        info[I_TRAIL_MOVES] += 1
            else:
                if pos["ll"] <= pos["entry_fill"] - cf[C_TRAIL_START] * pos["dist"]:
                    cand = pos["ll"] + cf[C_TRAIL_MULT] * a
                    if cand < pos["cur_sl"]:
                        pos["cur_sl"] = cand
                        pos["src"] = R_TRAIL
                        info[I_TRAIL_MOVES] += 1

        # F3. 结构位收紧止损（touch）：只收紧不放宽
        if lvl_mode == LVL_TOUCH:
            v = lvl_valid(pos, t)
            if v is not None and ((side > 0 and v > pos["cur_sl"]) or (side < 0 and v < pos["cur_sl"])):
                pos["cur_sl"] = v
                pos["src"] = R_LVL

    # ------------------------------------------------------------------ 主循环：每根 K 线走 A→G
    for t in range(n):
        o = Ol[t]
        h = Hl[t]
        l = Ll[t]
        c = Cl[t]

        # A. 资金费（只对之前就持有的仓位；本 bar 才成交的仓位不在这里收费）
        pos = st["pos"]
        if pos is not None and rtl[t] != 0:
            skip_settle = (entry_mode == E_CLOSE and (not legacy_funding)
                           and t == pos["entry_bar"] + 1)
            if not skip_settle:
                cost = pos["side"] * rtl[t] * pos["qty"] * o
                pos["fund"] += cost
                info[I_FUNDING_CHARGES] += 1

        # B. 已有仓位的盘中止损 / 分批 / 止盈
        pos = st["pos"]
        if pos is not None:
            check_stops(pos, o, h, l, False, t)

        # C. 未成交委托（空仓时才可能存在）
        od = st["order"]
        if od is not None:
            if t > od["expire"]:
                info[I_ORD_EXPIRED] += 1
                st["order"] = None
            else:
                P = od["px"]
                d = od["side"]
                filled = False
                ref = _NAN
                maker = False
                if entry_mode == E_NEXT_OPEN:
                    filled = True
                    ref = o
                    maker = False
                elif entry_mode == E_LIMIT:
                    if (d > 0 and l < P) or (d < 0 and h > P):
                        filled = True
                        ref = P
                        maker = True
                elif entry_mode == E_STOP:
                    if d > 0:
                        if h >= P:
                            filled = True
                            ref = max(o, P)
                    else:
                        if l <= P:
                            filled = True
                            ref = min(o, P)
                if filled:
                    info[I_ORD_FILLED] += 1
                    st["order"] = None
                    newpos = try_open(d, od["sig_bar"], t, ref, maker)
                    if newpos is not None:
                        st["pos"] = newpos
                        if entry_mode == E_LIMIT:
                            limit_fill_sl_check(newpos, h, l, t)
                        else:
                            check_stops(newpos, o, h, l, True, t)

        # D. 时间止损（收盘）
        pos = st["pos"]
        if pos is not None and _fin(cf[C_TIME_N]) and (t - pos["entry_bar"]) >= cf[C_TIME_N]:
            unreal = pos["side"] * (c - pos["entry_fill"]) / pos["dist"]
            if unreal < cf[C_TIME_MINR]:
                close_all(pos, c, R_TIME, False, t)
                info[I_TIME_EXITS] += 1

        # E. 信号平仓（收盘）
        pos = st["pos"]
        if pos is not None and use_x:
            if (pos["side"] > 0 and xll[t]) or (pos["side"] < 0 and xsl[t]):
                close_all(pos, c, R_SIG, False, t)
                info[I_SIG_EXITS] += 1

        # L. 结构位收盘离场（close）：lvl_eff 每根累计，lchk[t] 为真才检查
        pos = st["pos"]
        if pos is not None and lvl_mode == LVL_CLOSE:
            v = lvl_valid(pos, t)
            if v is not None:
                if pos["side"] > 0:
                    pos["lvl_eff"] = max(pos["lvl_eff"], v)
                else:
                    pos["lvl_eff"] = min(pos["lvl_eff"], v)
            if chkl is None or chkl[t]:
                if (pos["side"] > 0 and c < pos["lvl_eff"]) or (pos["side"] < 0 and c > pos["lvl_eff"]):
                    close_all(pos, c, R_LVL, False, t)

        # F. 用已收盘的第 t 根更新止损（下一根才生效；成交当根不更新）
        pos = st["pos"]
        if pos is not None and pos["entry_bar"] < t:
            update_stops(pos, h, l, t)

        # G. 进场决策（收盘）
        d = sgl[t]
        if d != 0:
            if t < warm:
                info[I_BLK_WARM] += 1
            elif st["pos"] is not None:
                info[I_BLK_INPOS] += 1
            elif st["exit_bar"] == t:
                info[I_BLK_EXIT_BAR] += 1
            elif end_flat and t == n - 1:
                info[I_BLK_LAST_BAR] += 1
            elif entry_mode == E_CLOSE:
                newpos = try_open(d, t, t, c, False)
                if newpos is not None:
                    st["pos"] = newpos
            else:
                legal = True
                p_t = pxl[t] if use_px else _NAN
                if use_px:
                    if not _fin(p_t):
                        legal = False
                    elif entry_mode == E_LIMIT:
                        legal = (p_t < c) if d > 0 else (p_t > c)
                    else:
                        legal = (p_t > c) if d > 0 else (p_t < c)
                if not legal:
                    info[I_BAD_ORDERS] += 1
                else:
                    if st["order"] is not None:
                        info[I_ORD_REPLACED] += 1
                    if entry_mode == E_NEXT_OPEN:
                        expire = t + 1
                    else:
                        expire = t + ttl
                    st["order"] = {"side": d, "px": p_t, "sig_bar": t, "expire": expire}
                    info[I_ORD_PLACED] += 1

    # ------------------------------------------------------------------ 第 5 节：数据结束
    pos = st["pos"]
    if pos is not None:
        if end_flat:
            close_all(pos, Cl[n - 1], R_END, False, n - 1)
            info[I_END_CLOSED] += 1
        else:
            info[I_OPEN_AT_END] = 1
    # 未成交委托直接丢弃

    if trades:
        out = np.array(trades, dtype=np.float64).reshape(len(trades), T_NCOL)
    else:
        out = np.zeros((0, T_NCOL), dtype=np.float64)
    return out, np.array(info, dtype=np.int64)
