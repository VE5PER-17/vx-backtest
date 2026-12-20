"""vx 撮合内核（numba 参考实现）。

语义逐条对应 SEMANTICS.md 第 2–5 节，每一步在注释里标出对应的小节字母（A–G）。
常量全部从 _layout.py 导入；这里只定义内部使用的「仓位状态下标 PS_*」（不对外）。

不用 fastmath；浮点表达式的运算顺序照文档写。
"""
import math
import time

import numpy as np
from numba import njit

from vx._layout import (
        T_SIDE, T_SIG_BAR, T_ENTRY_BAR, T_EXIT_BAR, T_ENTRY_REF, T_ENTRY_FILL, T_EXIT_FILL, T_DIST,
        T_SL0, T_TP0, T_STOP_AT_EXIT, T_REASON, T_GAP, T_PARTIAL, T_MAKER, T_GROSS_MID, T_SLIP, T_FEE,
        T_FUNDING, T_NET, T_R, T_RET_BP, T_NCOL, TRADE_COLS,
        R_SL, R_BE, R_TRAIL, R_TP, R_TIME, R_SIG, R_END, R_LVL,
        LVL_OFF, LVL_TOUCH, LVL_CLOSE, LVL_MODES,
        E_CLOSE, E_NEXT_OPEN, E_LIMIT, E_STOP, ENTRY_MODES,
        TP_NONE, TP_R, TP_DIST, TP_ABS,
        C_SL_MULT, C_TP_R, C_BE_R, C_BE_OFF, C_TRAIL_START, C_TRAIL_MULT, C_TIME_N, C_TIME_MINR,
        C_PT_FRAC, C_PT_R, C_NCFG, CFG_NAMES,
        I_ENTRIES, I_BOTH_STOP_FIRST, I_GAP_FILLS, I_PARTIAL, I_BE_MOVES, I_TRAIL_MOVES, I_TIME_EXITS,
        I_SIG_EXITS, I_END_CLOSED, I_OPEN_AT_END, I_BLK_WARM, I_BLK_INPOS, I_BLK_EXIT_BAR, I_BLK_LAST_BAR,
        I_BAD_ORDERS, I_ORD_PLACED, I_ORD_FILLED, I_ORD_EXPIRED, I_ORD_REPLACED, I_FUNDING_CHARGES,
        I_NINFO, INFO_NAMES,
        S_N, S_N_LONG, S_N_SHORT, S_WINS, S_SUM_R, S_SUM_R2, S_SUM_POS_R, S_SUM_NEG_R,
        S_SUM_RET_BP, S_SUM_GROSS_BP, S_SUM_SLIP_BP, S_SUM_FEE_BP, S_SUM_FUND_BP, S_SUM_BARS,
        S_N_SL, S_N_BE, S_N_TRAIL, S_N_TP, S_N_TIME, S_N_SIG, S_N_END, S_MAX_CONSEC_LOSS, S_MAKER,
        S_NSTAT,
    )

# ---------------------------------------------------------------- 仓位状态向量 ps 的下标（内核内部用）
# ps 是一个 float64 数组，相当于 SEMANTICS.md 第 2 节的「仓位状态」结构体。
PS_SIDE = 0          # side（+1 / -1）
PS_QTY = 1           # 当前剩余数量 qty
PS_ENTRY_REF = 2     # 进场参考价（未加滑点）
PS_ENTRY_FILL = 3    # 进场成交价（含滑点）
PS_DIST = 4          # 1R 的价格距离
PS_SL0 = 5           # 初始止损价
PS_TP0 = 6           # 初始止盈价（没有则 NaN）
PS_CUR_SL = 7        # 当前止损价 cur_sl
PS_CUR_TP = 8        # 当前止盈价 cur_tp
PS_SRC = 9           # 当前止损来源（R_SL / R_BE / R_TRAIL），存成 float
PS_HH = 10           # 入场后最高价（多）
PS_LL = 11           # 入场后最低价（空）
PS_BE_ON = 12        # 保本已触发
PS_PARTIAL_DONE = 13 # 发生过分批止盈
PS_PT = 14           # 分批止盈价位 pt
PS_PT_ON = 15        # 分批止盈是否仍开启
PS_FEE_IN = 16       # 进场手续费（每 1 单位币）
PS_FEE_OUT = 17      # 出场手续费合计
PS_GROSS = 18        # 毛盈亏（含滑点）
PS_GROSS_MID = 19    # 毛盈亏（参考价，不含滑点）
PS_FUND = 20         # 资金费合计（正 = 付出）
PS_ENTRY_BAR = 21    # 成交 bar 下标
PS_SIG_BAR = 22      # 信号 bar 下标
PS_MAKER = 23        # 1 = 限价进场
PS_EXIT_FILL = 24    # 最后一段平仓的成交价
PS_LVL_EFF = 25      # close 模式：入场后有效结构位的累计（多 = 最大值，空 = 最小值；初始 ∓inf）
PS_LVL_PEND = 26     # 美股 close 模式：陈旧 K 线上的收盘检查顺延到下一根真实 K 线（1 = 待查）
PS_NS = 27


# ====================================================================== 小函数
@njit(cache=True, nogil=True)
def _seg(ps, mid, q, fee_taker, slip):
    """§3 平掉一段：数量 q，参考价 mid（所有平仓都是吃单）。返回成交价 fill_x。"""
    side = ps[PS_SIDE]
    fill_x = mid * (1.0 - side * slip)
    ps[PS_GROSS] += side * q * (fill_x - ps[PS_ENTRY_FILL])
    ps[PS_GROSS_MID] += side * q * (mid - ps[PS_ENTRY_REF])
    ps[PS_FEE_OUT] += fee_taker * q * fill_x
    ps[PS_EXIT_FILL] = fill_x
    return fill_x


@njit(cache=True, nogil=True)
def _write_trade(trades, nt, ps, t, reason, gap):
    """§3 整笔结束时写一行成交记录。返回新的笔数 nt+1。"""
    if nt >= trades.shape[0]:
        raise ValueError("trades 容量不足：成交笔数超过 count_nonzero(sig)+1，请检查调用方分配")
    side = ps[PS_SIDE]
    dist = ps[PS_DIST]
    entry_fill = ps[PS_ENTRY_FILL]
    gross = ps[PS_GROSS]
    fee_in = ps[PS_FEE_IN]
    fee_out = ps[PS_FEE_OUT]
    fund = ps[PS_FUND]
    gross_mid = ps[PS_GROSS_MID]
    net = gross - fee_in - fee_out - fund
    trades[nt, T_SIDE] = side
    trades[nt, T_SIG_BAR] = ps[PS_SIG_BAR]
    trades[nt, T_ENTRY_BAR] = ps[PS_ENTRY_BAR]
    trades[nt, T_EXIT_BAR] = t
    trades[nt, T_ENTRY_REF] = ps[PS_ENTRY_REF]
    trades[nt, T_ENTRY_FILL] = entry_fill
    trades[nt, T_EXIT_FILL] = ps[PS_EXIT_FILL]
    trades[nt, T_DIST] = dist
    trades[nt, T_SL0] = ps[PS_SL0]
    trades[nt, T_TP0] = ps[PS_TP0]
    trades[nt, T_STOP_AT_EXIT] = ps[PS_CUR_SL]
    trades[nt, T_REASON] = reason
    trades[nt, T_GAP] = 1.0 if gap else 0.0
    trades[nt, T_PARTIAL] = ps[PS_PARTIAL_DONE]
    trades[nt, T_MAKER] = ps[PS_MAKER]
    trades[nt, T_GROSS_MID] = gross_mid
    trades[nt, T_SLIP] = gross_mid - gross
    trades[nt, T_FEE] = fee_in + fee_out
    trades[nt, T_FUNDING] = fund
    trades[nt, T_NET] = net
    trades[nt, T_R] = net / dist
    trades[nt, T_RET_BP] = net / entry_fill * 1e4
    return nt + 1


@njit(cache=True, nogil=True)
def _open_pos(ps, side, s, e, ref, maker, sl, tp, sl_abs, tp_mode, cfg, fee_taker, fee_maker, slip, slip_limit):
    """§2 开仓。成功返回 1 并写入 ps；合法性不过返回 0（ps 不被修改，调用方计 I_BAD_ORDERS 并作废委托）。
    s = 信号 bar，e = 成交 bar，ref = 参考价，maker = 是否限价成交。"""
    # ---- 成交价与止损
    slip_e = slip_limit if maker else slip
    fee_e = fee_maker if maker else fee_taker
    fill = ref * (1.0 + side * slip_e)
    if sl_abs:
        sl0 = sl[s]
        dist = side * (fill - sl0)
    else:
        dist = cfg[C_SL_MULT] * sl[s]
        sl0 = fill - side * dist
    # ---- 合法性检查
    if not (math.isfinite(dist) and dist > 0.0):
        return 0
    if tp_mode == TP_ABS:
        if math.isfinite(tp[s]) and not (side * (tp[s] - fill) > 0.0):
            return 0
    elif tp_mode == TP_DIST:
        if math.isfinite(tp[s]) and not (tp[s] > 0.0):
            return 0
    # ---- 止盈
    tp0 = np.nan
    if tp_mode == TP_R:
        if math.isfinite(cfg[C_TP_R]):
            tp0 = fill + side * cfg[C_TP_R] * dist
    elif tp_mode == TP_DIST:
        if math.isfinite(tp[s]):
            tp0 = fill + side * tp[s]
    elif tp_mode == TP_ABS:
        if math.isfinite(tp[s]):
            tp0 = tp[s]
    # ---- 分批止盈 pt（仅当 C_PT_FRAC 有限）
    pt_on = math.isfinite(cfg[C_PT_FRAC])
    pt = np.nan
    if pt_on:
        pt = fill + side * cfg[C_PT_R] * dist
    # ---- 写入仓位状态
    ps[PS_SIDE] = side
    ps[PS_QTY] = 1.0
    ps[PS_ENTRY_REF] = ref
    ps[PS_ENTRY_FILL] = fill
    ps[PS_DIST] = dist
    ps[PS_SL0] = sl0
    ps[PS_TP0] = tp0
    ps[PS_CUR_SL] = sl0
    ps[PS_CUR_TP] = tp0
    ps[PS_SRC] = R_SL
    ps[PS_HH] = -np.inf
    ps[PS_LL] = np.inf
    ps[PS_BE_ON] = 0.0
    ps[PS_PARTIAL_DONE] = 0.0
    ps[PS_PT] = pt
    ps[PS_PT_ON] = 1.0 if pt_on else 0.0
    ps[PS_FEE_IN] = fee_e * fill
    ps[PS_FEE_OUT] = 0.0
    ps[PS_GROSS] = 0.0
    ps[PS_GROSS_MID] = 0.0
    ps[PS_FUND] = 0.0
    ps[PS_ENTRY_BAR] = e
    ps[PS_SIG_BAR] = s
    ps[PS_MAKER] = 1.0 if maker else 0.0
    ps[PS_EXIT_FILL] = np.nan
    ps[PS_LVL_EFF] = -side * np.inf
    ps[PS_LVL_PEND] = 0.0
    return 1


@njit(cache=True, nogil=True)
def _lvl_at(ps, t, lvl_l, lvl_s, lsn_l, lsn_s):
    """第 t 根对当前仓位有效的结构位（SEMANTICS §4.F3 / §4.L）；无效返回 NaN。
    有效 = 位有限，且 确认根 > 成交根（严格晚于成交根），且 确认根 <= t。"""
    if ps[PS_SIDE] > 0:
        v = lvl_l[t]
        k = lsn_l[t]
    else:
        v = lvl_s[t]
        k = lsn_s[t]
    if math.isnan(v) or not (float(k) > ps[PS_ENTRY_BAR]) or k > t:
        return np.nan
    return v


@njit(cache=True, nogil=True)
def _lvl_tighten(ps, v):
    """§4.F3 touch 模式：用有效结构位 v 收紧止损（只收紧不放宽）。返回 1 = 移动了止损。"""
    if math.isnan(v):
        return 0
    if ps[PS_SIDE] > 0:
        if v > ps[PS_CUR_SL]:
            ps[PS_CUR_SL] = v
            ps[PS_SRC] = R_LVL
            return 1
    else:
        if v < ps[PS_CUR_SL]:
            ps[PS_CUR_SL] = v
            ps[PS_SRC] = R_LVL
            return 1
    return 0


@njit(cache=True, nogil=True)
def _lvl_accum(ps, v):
    """§4.L close 模式：把有效结构位 v 并入累计 lvl_eff（多取最大，空取最小）。"""
    if math.isnan(v):
        return
    if ps[PS_SIDE] > 0:
        if v > ps[PS_LVL_EFF]:
            ps[PS_LVL_EFF] = v
    else:
        if v < ps[PS_LVL_EFF]:
            ps[PS_LVL_EFF] = v


@njit(cache=True, nogil=True)
def _lvl_crossed(ps, c):
    """§4.L：收盘价是否越过 lvl_eff（多：c < lvl_eff；空：c > lvl_eff）。"""
    if ps[PS_SIDE] > 0:
        return c < ps[PS_LVL_EFF]
    return c > ps[PS_LVL_EFF]


@njit(cache=True, nogil=True)
def _stop_tp_check(ps, trades, nt, info, t, o, h, l, cfg, fee_taker, slip, fill_bar, sl_only):
    """§4 B 盘中止损 / 分批 / 止盈。

    fill_bar=True：用于 §4 C 的「成交当根检查」，mid 直接取触发价，不做 min/max(o,·) 跳空处理，gap=False。
    sl_only=True：只查止损（LIMIT 成交当根）。
    返回 (nt, exited)：exited=1 表示整笔已平掉（已写成交记录）。"""
    side = ps[PS_SIDE]
    cur_sl = ps[PS_CUR_SL]
    cur_tp = ps[PS_CUR_TP]
    pt = ps[PS_PT]
    pt_on = ps[PS_PT_ON] > 0.5
    if side > 0:
        hit_sl = l <= cur_sl
        hit_tp = (not sl_only) and math.isfinite(cur_tp) and h >= cur_tp
        hit_pt = (not sl_only) and pt_on and h >= pt
    else:
        hit_sl = h >= cur_sl
        hit_tp = (not sl_only) and math.isfinite(cur_tp) and l <= cur_tp
        hit_pt = (not sl_only) and pt_on and l <= pt

    if hit_sl:
        # 同时碰到止损与止盈/分批 → 算止损
        if hit_tp or hit_pt:
            info[I_BOTH_STOP_FIRST] += 1
        if fill_bar:
            mid = cur_sl
            gap = False
        else:
            if side > 0:
                mid = min(o, cur_sl)
            else:
                mid = max(o, cur_sl)
            gap = mid != cur_sl
        if gap:
            info[I_GAP_FILLS] += 1
        _seg(ps, mid, ps[PS_QTY], fee_taker, slip)
        nt = _write_trade(trades, nt, ps, t, int(ps[PS_SRC]), gap)
        return nt, 1

    # 分批止盈（先于止盈判断）
    if hit_pt:
        q = ps[PS_QTY] * cfg[C_PT_FRAC]
        if fill_bar:
            mid = pt
            gap = False
        else:
            if side > 0:
                mid = max(o, pt)
            else:
                mid = min(o, pt)
            gap = mid != pt
        if gap:
            info[I_GAP_FILLS] += 1
        _seg(ps, mid, q, fee_taker, slip)
        ps[PS_QTY] -= q
        ps[PS_PT_ON] = 0.0
        ps[PS_PARTIAL_DONE] = 1.0
        info[I_PARTIAL] += 1

    # 止盈：平掉剩余全部
    if hit_tp:
        if fill_bar:
            mid = cur_tp
            gap = False
        else:
            if side > 0:
                mid = max(o, cur_tp)
            else:
                mid = min(o, cur_tp)
            gap = mid != cur_tp
        if gap:
            info[I_GAP_FILLS] += 1
        _seg(ps, mid, ps[PS_QTY], fee_taker, slip)
        nt = _write_trade(trades, nt, ps, t, R_TP, gap)
        return nt, 1
    return nt, 0


# ====================================================================== 主循环
@njit(cache=True, nogil=True)
def run_one(ts, O, H, L, C, sig, px, sl, tp, atr, xl, xs, rate,
            entry_mode, ttl, sl_abs, tp_mode, use_x,
            fee_taker, fee_maker, slip, slip_limit,
            warm, end_flat, legacy_funding,
            cfg, trades, info):
    """不带结构位的旧接口（保持既有调用方不变）：等价于 run_one_lvl(..., lvl_mode=LVL_OFF)。"""
    return run_one_lvl(ts, O, H, L, C, sig, px, sl, tp, atr, xl, xs, rate,
                       entry_mode, ttl, sl_abs, tp_mode, use_x,
                       fee_taker, fee_maker, slip, slip_limit,
                       warm, end_flat, legacy_funding, cfg,
                       np.zeros(1, np.float64), np.zeros(1, np.float64), np.zeros(1, np.int64),
                       np.zeros(1, np.int64), np.zeros(1, np.bool_), LVL_OFF, trades, info)


@njit(cache=True, nogil=True)
def run_one_lvl(ts, O, H, L, C, sig, px, sl, tp, atr, xl, xs, rate,
                entry_mode, ttl, sl_abs, tp_mode, use_x,
                fee_taker, fee_maker, slip, slip_limit,
                warm, end_flat, legacy_funding,
                cfg, lvl_l, lvl_s, lsn_l, lsn_s, lchk, lvl_mode, trades, info):
    """按 SEMANTICS.md 跑一次。trades: float64[cap, T_NCOL]（调用方分配，cap >= count_nonzero(sig) + 1）；
    info: int64[I_NINFO]（调用方清零）。返回成交笔数 nt。
    结构位：lvl_mode = LVL_OFF / LVL_TOUCH / LVL_CLOSE；关闭时 lvl_l..lchk 可为长度 1 的占位数组（不读）；
    lchk 只在 LVL_CLOSE 时读取。"""
    n = ts.shape[0]
    ps = np.zeros(PS_NS)
    has_pos = False
    has_ord = False
    ord_side = 0
    ord_px = np.nan
    ord_sig = -1
    ord_expire = -1
    exit_bar = -1          # 最近一次平仓所在 bar（G 步用）
    nt = 0

    trail_on = math.isfinite(cfg[C_TRAIL_START])
    time_on = math.isfinite(cfg[C_TIME_N])
    be_on_cfg = math.isfinite(cfg[C_BE_R])

    for t in range(n):
        o = O[t]
        h = H[t]
        l = L[t]
        c = C[t]

        # 空仓且没有未成交委托时，本 bar 只可能触发 G 步；sig == 0 则什么都不会发生，直接跳过（唯一允许的提速）
        if (not has_pos) and (not has_ord) and sig[t] == 0:
            continue

        # ---------------- A. 资金费
        if has_pos and rate[t] != 0.0:
            skip_fund = (entry_mode == E_CLOSE) and (not legacy_funding) and (t == ps[PS_ENTRY_BAR] + 1)
            if not skip_fund:
                cost = ps[PS_SIDE] * rate[t] * ps[PS_QTY] * o
                ps[PS_FUND] += cost
                info[I_FUNDING_CHARGES] += 1

        # ---------------- B. 已有仓位的盘中止损 / 分批 / 止盈
        if has_pos:
            nt, ex = _stop_tp_check(ps, trades, nt, info, t, o, h, l, cfg, fee_taker, slip, False, False)
            if ex:
                has_pos = False
                exit_bar = t

        # ---------------- C. 未成交委托（只有空仓时才可能存在）
        if has_ord:
            if t > ord_expire:
                has_ord = False
                info[I_ORD_EXPIRED] += 1
            else:
                filled = False
                ref = 0.0
                maker = False
                if entry_mode == E_NEXT_OPEN:
                    filled = True
                    ref = o
                    maker = False
                elif entry_mode == E_LIMIT:
                    if ord_side > 0:
                        filled = l < ord_px
                    else:
                        filled = h > ord_px
                    ref = ord_px
                    maker = True
                else:  # E_STOP
                    if ord_side > 0:
                        filled = h >= ord_px
                        ref = max(o, ord_px)
                    else:
                        filled = l <= ord_px
                        ref = min(o, ord_px)
                    maker = False
                if filled:
                    has_ord = False
                    info[I_ORD_FILLED] += 1
                    ok = _open_pos(ps, ord_side, ord_sig, t, ref, maker, sl, tp, sl_abs, tp_mode, cfg,
                                   fee_taker, fee_maker, slip, slip_limit)
                    if ok == 0:
                        info[I_BAD_ORDERS] += 1
                    else:
                        info[I_ENTRIES] += 1
                        has_pos = True
                        # 成交当根检查
                        if entry_mode == E_LIMIT:
                            # LIMIT：只查止损（不知道止盈/分批发生在成交前还是后，保守处理）
                            nt, ex = _stop_tp_check(ps, trades, nt, info, t, o, h, l, cfg, fee_taker, slip,
                                                    True, True)
                        else:
                            # NEXT_OPEN / STOP：完整 B 步，mid 取触发价
                            nt, ex = _stop_tp_check(ps, trades, nt, info, t, o, h, l, cfg, fee_taker, slip,
                                                    True, False)
                        if ex:
                            has_pos = False
                            exit_bar = t

        # ---------------- D. 时间止损（收盘）
        if has_pos and time_on and (float(t) - ps[PS_ENTRY_BAR]) >= cfg[C_TIME_N]:
            unreal = ps[PS_SIDE] * (c - ps[PS_ENTRY_FILL]) / ps[PS_DIST]
            if unreal < cfg[C_TIME_MINR]:
                _seg(ps, c, ps[PS_QTY], fee_taker, slip)
                nt = _write_trade(trades, nt, ps, t, R_TIME, False)
                has_pos = False
                exit_bar = t
                info[I_TIME_EXITS] += 1

        # ---------------- E. 信号平仓（收盘）
        if has_pos and use_x:
            if (ps[PS_SIDE] > 0 and xl[t]) or (ps[PS_SIDE] < 0 and xs[t]):
                _seg(ps, c, ps[PS_QTY], fee_taker, slip)
                nt = _write_trade(trades, nt, ps, t, R_SIG, False)
                has_pos = False
                exit_bar = t
                info[I_SIG_EXITS] += 1

        # ---------------- L. 结构位收盘离场（close 模式；lvl_eff 每根都累计，lchk[t] 为真才检查）
        if has_pos and lvl_mode == LVL_CLOSE:
            _lvl_accum(ps, _lvl_at(ps, t, lvl_l, lvl_s, lsn_l, lsn_s))
            if lchk[t] and _lvl_crossed(ps, c):
                _seg(ps, c, ps[PS_QTY], fee_taker, slip)
                nt = _write_trade(trades, nt, ps, t, R_LVL, False)
                has_pos = False
                exit_bar = t

        # ---------------- F. 用已收盘的第 t 根更新止损（下一根才生效；成交当根不更新）
        if has_pos and ps[PS_ENTRY_BAR] < t:
            side = ps[PS_SIDE]
            ef = ps[PS_ENTRY_FILL]
            dist = ps[PS_DIST]
            if side > 0:
                ps[PS_HH] = max(ps[PS_HH], h)
            else:
                ps[PS_LL] = min(ps[PS_LL], l)
            # 保本
            if be_on_cfg and ps[PS_BE_ON] < 0.5:
                thr = ef + side * cfg[C_BE_R] * dist
                if (side > 0 and h >= thr) or (side < 0 and l <= thr):
                    ps[PS_BE_ON] = 1.0
                    lvl = ef * (1.0 + side * cfg[C_BE_OFF])
                    if (lvl - ps[PS_CUR_SL]) * side > 0.0:
                        ps[PS_CUR_SL] = lvl
                        ps[PS_SRC] = R_BE
                        info[I_BE_MOVES] += 1
            # 移动止损
            if trail_on:
                a = atr[t]
                if math.isfinite(a) and a > 0.0:
                    if side > 0:
                        if ps[PS_HH] >= ef + cfg[C_TRAIL_START] * dist:
                            cand = ps[PS_HH] - cfg[C_TRAIL_MULT] * a
                            if cand > ps[PS_CUR_SL]:
                                ps[PS_CUR_SL] = cand
                                ps[PS_SRC] = R_TRAIL
                                info[I_TRAIL_MOVES] += 1
                    else:
                        if ps[PS_LL] <= ef - cfg[C_TRAIL_START] * dist:
                            cand = ps[PS_LL] + cfg[C_TRAIL_MULT] * a
                            if cand < ps[PS_CUR_SL]:
                                ps[PS_CUR_SL] = cand
                                ps[PS_SRC] = R_TRAIL
                                info[I_TRAIL_MOVES] += 1
            # F3. 结构位收紧止损（touch 模式；放在保本、移动止损之后）
            if lvl_mode == LVL_TOUCH:
                _lvl_tighten(ps, _lvl_at(ps, t, lvl_l, lvl_s, lsn_l, lsn_s))

        # ---------------- G. 进场决策（收盘）
        s_sig = sig[t]
        if s_sig != 0:
            if t < warm:
                info[I_BLK_WARM] += 1
            elif has_pos:
                info[I_BLK_INPOS] += 1
            elif exit_bar == t:
                info[I_BLK_EXIT_BAR] += 1
            elif end_flat and t == n - 1:
                info[I_BLK_LAST_BAR] += 1
            else:
                d = int(s_sig)
                if entry_mode == E_CLOSE:
                    ok = _open_pos(ps, d, t, t, c, False, sl, tp, sl_abs, tp_mode, cfg,
                                   fee_taker, fee_maker, slip, slip_limit)
                    if ok == 0:
                        info[I_BAD_ORDERS] += 1
                    else:
                        info[I_ENTRIES] += 1
                        has_pos = True
                else:
                    valid = False
                    pxv = np.nan
                    if entry_mode == E_NEXT_OPEN:
                        valid = True
                    elif entry_mode == E_LIMIT:
                        # 限价必须在市价的被动一侧
                        pxv = px[t]
                        if math.isfinite(pxv):
                            if d > 0:
                                valid = pxv < c
                            else:
                                valid = pxv > c
                    else:  # E_STOP：必须在突破一侧
                        pxv = px[t]
                        if math.isfinite(pxv):
                            if d > 0:
                                valid = pxv > c
                            else:
                                valid = pxv < c
                    if not valid:
                        info[I_BAD_ORDERS] += 1
                    else:
                        if has_ord:
                            info[I_ORD_REPLACED] += 1
                        has_ord = True
                        ord_side = d
                        ord_px = pxv
                        ord_sig = t
                        if entry_mode == E_NEXT_OPEN:
                            ord_expire = t + 1
                        else:
                            ord_expire = t + ttl
                        info[I_ORD_PLACED] += 1

    # ---------------- §5 数据结束时
    if has_pos:
        if end_flat:
            _seg(ps, C[n - 1], ps[PS_QTY], fee_taker, slip)
            nt = _write_trade(trades, nt, ps, n - 1, R_END, False)
            info[I_END_CLOSED] += 1
            has_pos = False
        else:
            info[I_OPEN_AT_END] = 1
    # 未成交委托直接丢弃
    return nt


# ====================================================================== 统计（不属于撮合语义）
@njit(cache=True, nogil=True)
def trade_stats(trades, nt, stats):
    """把前 nt 笔成交汇总进 stats（float64[S_NSTAT]，调用方清零）。各列定义见 _layout.py 的 S_*。
    bp 类：某项 / entry_fill * 1e4 再求和。最长连亏：R <= 0 算亏，按成交顺序。"""
    cur_loss = 0
    for i in range(nt):
        side = trades[i, T_SIDE]
        R = trades[i, T_R]
        ef = trades[i, T_ENTRY_FILL]
        stats[S_N] += 1.0
        if side > 0:
            stats[S_N_LONG] += 1.0
        else:
            stats[S_N_SHORT] += 1.0
        if R > 0.0:
            stats[S_WINS] += 1.0
            stats[S_SUM_POS_R] += R
        else:
            stats[S_SUM_NEG_R] += R
        stats[S_SUM_R] += R
        stats[S_SUM_R2] += R * R
        stats[S_SUM_RET_BP] += trades[i, T_NET] / ef * 1e4
        stats[S_SUM_GROSS_BP] += trades[i, T_GROSS_MID] / ef * 1e4
        stats[S_SUM_SLIP_BP] += trades[i, T_SLIP] / ef * 1e4
        stats[S_SUM_FEE_BP] += trades[i, T_FEE] / ef * 1e4
        stats[S_SUM_FUND_BP] += trades[i, T_FUNDING] / ef * 1e4
        stats[S_SUM_BARS] += trades[i, T_EXIT_BAR] - trades[i, T_ENTRY_BAR]
        reason = int(trades[i, T_REASON])
        if reason == R_SL:
            stats[S_N_SL] += 1.0
        elif reason == R_BE:
            stats[S_N_BE] += 1.0
        elif reason == R_TRAIL:
            stats[S_N_TRAIL] += 1.0
        elif reason == R_TP:
            stats[S_N_TP] += 1.0
        elif reason == R_TIME:
            stats[S_N_TIME] += 1.0
        elif reason == R_SIG:
            stats[S_N_SIG] += 1.0
        elif reason == R_END:
            stats[S_N_END] += 1.0
        if R <= 0.0:
            cur_loss += 1
            if cur_loss > stats[S_MAX_CONSEC_LOSS]:
                stats[S_MAX_CONSEC_LOSS] = cur_loss
        else:
            cur_loss = 0
        stats[S_MAKER] += trades[i, T_MAKER]


@njit(cache=True, nogil=True)
def month_sums(trades, nt, month_of_bar, out_sum_R, out_n):
    """month_of_bar: int32[n]，每根 bar 所属的月份序号（0..M-1）。按进场 bar 所在月份累加 R 与笔数。
    out_sum_R: float64[M]，out_n: float64[M]（调用方清零）。"""
    for i in range(nt):
        m = month_of_bar[int(trades[i, T_ENTRY_BAR])]
        out_sum_R[m] += trades[i, T_R]
        out_n[m] += 1.0


# ====================================================================== Python 包装
_TP_MODE_CODES = {"none": TP_NONE, "R": TP_R, "dist": TP_DIST, "abs": TP_ABS}
_INT_TRADE_COLS = ("side", "sig_bar", "entry_bar", "exit_bar", "reason", "gap", "partial", "maker")


def make_cfg(**kw):
    """关键字参数 → 出场配置向量（float64[C_NCFG]）。

    没给的键为 NaN（功能关闭）；sl_mult 默认 1.0，be_off 默认 0.0，time_minR 默认 +inf。
    值为 None 也视为 NaN。未知的键 raise ValueError。"""
    unknown = [k for k in kw if k not in CFG_NAMES]
    if unknown:
        raise ValueError(f"make_cfg 收到未知键 {unknown}，合法键为 {list(CFG_NAMES)}")
    cfg = np.full(C_NCFG, np.nan, dtype=np.float64)
    cfg[C_SL_MULT] = 1.0
    cfg[C_BE_OFF] = 0.0
    cfg[C_TIME_MINR] = np.inf
    for k, v in kw.items():
        cfg[CFG_NAMES.index(k)] = np.nan if v is None else float(v)
    return cfg


def _check_1d(name, x, dtype, n):
    """检查一维数组的长度与 dtype。list 等序列先按 dtype 转换；已经是 ndarray 的则 dtype 必须严格一致。"""
    if not isinstance(x, np.ndarray):
        try:
            x = np.asarray(x, dtype=dtype)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{name} 无法转换为 {np.dtype(dtype).name} 数组：{e}") from e
    if x.ndim != 1:
        raise ValueError(f"{name} 必须是一维数组，实际 ndim={x.ndim}")
    if x.shape[0] != n:
        raise ValueError(f"{name} 长度为 {x.shape[0]}，与 ts 长度 {n} 不一致，请补齐或截断到同一长度")
    if x.dtype != dtype:
        raise ValueError(f"{name} 的 dtype 应为 {np.dtype(dtype).name}，实际 {x.dtype.name}；"
                         f"请改为 {name}.astype({np.dtype(dtype).name})")
    return np.ascontiguousarray(x)


def lvl_inputs(n, lvl_long=None, lvl_short=None, lvl_since_long=None, lvl_since_short=None,
               lvl_check=None, lvl_mode=None):
    """simulate / simulate_us 的结构位参数检查与占位。返回 (lvl_l, lvl_s, lsn_l, lsn_s, lchk, mode_code)。
    lvl_mode：None（关闭）/ 'touch' / 'close'；since 为 int 数组，没有位的根随意（不读）。"""
    if lvl_mode is None:
        if any(x is not None for x in (lvl_long, lvl_short, lvl_since_long, lvl_since_short, lvl_check)):
            raise ValueError("给了结构位数组但 lvl_mode=None；请给 lvl_mode='touch' 或 'close'")
        return (np.zeros(1, np.float64), np.zeros(1, np.float64), np.zeros(1, np.int64), np.zeros(1, np.int64),
                np.zeros(1, np.bool_), LVL_OFF)
    if lvl_mode not in LVL_MODES:
        raise ValueError(f"lvl_mode 必须是 {list(LVL_MODES)} 之一或 None，实际 {lvl_mode!r}")
    out = []
    for name, lv, sn in (("lvl_long", lvl_long, lvl_since_long), ("lvl_short", lvl_short, lvl_since_short)):
        if lv is None:
            out += [np.full(n, np.nan), np.full(n, -1, np.int64)]
            continue
        lv = _check_1d(name, lv, np.float64, n)
        if sn is None:
            raise ValueError(f"给了 {name} 时必须给 {name.replace('lvl_', 'lvl_since_')}（确认根下标，int64）")
        sn = _check_1d(name.replace("lvl_", "lvl_since_"), sn, np.int64, n)
        has = ~np.isnan(lv)
        if np.any(sn[has] > np.arange(n)[has]):
            raise ValueError(f"{name} 的确认根不能晚于当根（lvl_since[t] <= t）")
        out += [lv, sn]
    mode = LVL_MODES[lvl_mode]
    if mode == LVL_CLOSE:
        chk = np.ones(n, np.bool_) if lvl_check is None else _check_1d("lvl_check", np.asarray(lvl_check), np.bool_, n)
    else:
        chk = np.zeros(1, np.bool_)
    return out[0], out[2], out[1], out[3], chk, mode


def simulate(ts, O, H, L, C, sig, *, sl, cfg=None, px=None, tp=None, atr=None, xl=None, xs=None, rate=None,
             entry_mode="close", ttl=1, sl_abs=False, tp_mode="R", fee_taker=0.0005, fee_maker=0.0002,
             slip=0.0002, slip_limit=0.0, warm=0, end_flat=True, legacy_funding=False,
             lvl_long=None, lvl_short=None, lvl_since_long=None, lvl_since_short=None, lvl_check=None,
             lvl_mode=None):
    """普通 Python 包装：检查输入，补占位数组，分配 trades/info，调用 run_one_lvl。
    结构位参数见 lvl_inputs（lvl_mode=None 时关闭，与旧行为逐位相同）。

    返回 (trades[:nt] 的拷贝, info)。trades 形状 (nt, T_NCOL)，列见 _layout.TRADE_COLS；info 为 int64[I_NINFO]。
    cfg 可以是长度 C_NCFG 的数组，也可以是 dict（键见 _layout.CFG_NAMES，见 make_cfg）。
    输入不合法时 raise ValueError，中文说明哪里错、怎么改。"""
    ts = np.asarray(ts)
    n = int(ts.shape[0]) if ts.ndim == 1 else -1
    if n < 1:
        raise ValueError("ts 必须是非空一维数组")
    ts = _check_1d("ts", ts, np.int64, n)
    if n > 1 and not np.all(np.diff(ts) > 0):
        raise ValueError("ts 必须严格递增（同一根 bar 不能重复，时间不能倒流）")
    O = _check_1d("O", O, np.float64, n)
    H = _check_1d("H", H, np.float64, n)
    L = _check_1d("L", L, np.float64, n)
    C = _check_1d("C", C, np.float64, n)
    sig = _check_1d("sig", sig, np.int8, n)
    if not np.all((sig == -1) | (sig == 0) | (sig == 1)):
        raise ValueError("sig 只能包含 -1 / 0 / 1")

    # 进场方式
    if not isinstance(entry_mode, str) or entry_mode not in ENTRY_MODES:
        raise ValueError(f"entry_mode 必须是 {list(ENTRY_MODES)} 之一，实际 {entry_mode!r}")
    emode = ENTRY_MODES[entry_mode]
    if not isinstance(ttl, (int, np.integer)) or ttl < 1:
        raise ValueError(f"ttl 必须是 >= 1 的整数，实际 {ttl!r}")
    if tp_mode not in _TP_MODE_CODES:
        raise ValueError(f"tp_mode 必须是 {list(_TP_MODE_CODES)} 之一，实际 {tp_mode!r}")
    tmode = _TP_MODE_CODES[tp_mode]

    # 成交成本
    for name, v in (("fee_taker", fee_taker), ("fee_maker", fee_maker), ("slip", slip), ("slip_limit", slip_limit)):
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"{name} 必须是有限的非负数，实际 {v!r}")
    if not (isinstance(warm, (int, np.integer)) and warm >= 0):
        raise ValueError(f"warm 必须是 >= 0 的整数，实际 {warm!r}")

    # 止损
    # sl：sl_abs=False 时是距离基数，逐 bar 的合法性（NaN 的 bar 不进场）由内核判定
    sl = _check_1d("sl", sl, np.float64, n)
    # 配置
    if cfg is None:
        cfg_v = make_cfg()
    elif isinstance(cfg, dict):
        cfg_v = make_cfg(**cfg)
    else:
        cfg_v = np.ascontiguousarray(np.asarray(cfg, dtype=np.float64))
        if cfg_v.shape != (C_NCFG,):
            raise ValueError(f"cfg 长度应为 {C_NCFG}（见 _layout.CFG_NAMES），实际 shape={cfg_v.shape}")
    if not sl_abs and not (math.isfinite(cfg_v[C_SL_MULT]) and cfg_v[C_SL_MULT] > 0.0):
        raise ValueError("sl_abs=False 时 cfg['sl_mult'] 必须是 > 0 的有限数（止损距离 = sl_mult * sl[t]）")
    if math.isfinite(cfg_v[C_BE_R]) and not (math.isfinite(cfg_v[C_BE_OFF]) and cfg_v[C_BE_OFF] >= 0.0):
        raise ValueError("启用保本（be_R 有限）时 be_off 必须是 >= 0 的有限数")
    if math.isfinite(cfg_v[C_TIME_N]) and math.isnan(cfg_v[C_TIME_MINR]):
        raise ValueError("启用时间止损（time_n 有限）时 time_minR 不能是 NaN；无条件请给 +inf")
    if math.isfinite(cfg_v[C_PT_FRAC]):
        if not (0.0 < cfg_v[C_PT_FRAC] < 1.0):
            raise ValueError("分批止盈比例 pt_frac 必须在 (0, 1) 之间；全部平仓请用普通止盈")
        if not math.isfinite(cfg_v[C_PT_R]):
            raise ValueError("启用分批止盈（pt_frac 有限）时必须给 pt_R（分批价位的 R 倍数）")
    if math.isfinite(cfg_v[C_TRAIL_START]) and not math.isfinite(cfg_v[C_TRAIL_MULT]):
        raise ValueError("启用移动止损（trail_start 有限）时必须给有限的 trail_mult")

    # 止盈数组
    if tmode in (TP_DIST, TP_ABS):
        if tp is None:
            raise ValueError(f"tp_mode={tp_mode!r} 时必须给 tp 数组")
        tp = _check_1d("tp", tp, np.float64, n)
    else:
        tp = np.zeros(1, dtype=np.float64)

    # 限价 / 突破价数组
    if emode in (E_LIMIT, E_STOP):
        if px is None:
            raise ValueError(f"entry_mode={entry_mode!r} 时必须给 px 数组（委托价）")
        px = _check_1d("px", px, np.float64, n)
    else:
        px = np.zeros(1, dtype=np.float64)

    # 移动止损的 ATR
    if math.isfinite(cfg_v[C_TRAIL_START]):
        if atr is None:
            raise ValueError("cfg 里启用了移动止损（trail_start 有限）时必须给 atr 数组")
        atr = _check_1d("atr", atr, np.float64, n)
    else:
        atr = np.zeros(1, dtype=np.float64)

    # 信号平仓
    if (xl is None) != (xs is None):
        raise ValueError("xl 与 xs 必须同时给出（或同时不给）")
    if xl is not None:
        use_x = True
        xl = _check_1d("xl", np.asarray(xl), np.bool_, n)
        xs = _check_1d("xs", np.asarray(xs), np.bool_, n)
    else:
        use_x = False
        xl = np.zeros(1, dtype=np.bool_)
        xs = np.zeros(1, dtype=np.bool_)

    # 资金费率
    if rate is None:
        rate = np.zeros(n, dtype=np.float64)
    else:
        rate = _check_1d("rate", rate, np.float64, n)
        if not np.all(np.isfinite(rate)):
            raise ValueError("rate 中含有 NaN/inf；无资金费请用 0")

    lv_l, lv_s, ls_l, ls_s, lchk, lmode = lvl_inputs(n, lvl_long, lvl_short, lvl_since_long, lvl_since_short,
                                                     lvl_check, lvl_mode)

    cap = int(np.count_nonzero(sig)) + 1
    trades = np.zeros((cap, T_NCOL), dtype=np.float64)
    info = np.zeros(I_NINFO, dtype=np.int64)
    nt = run_one_lvl(ts, O, H, L, C, sig, px, sl, tp, atr, xl, xs, rate,
                     np.int64(emode), np.int64(ttl), bool(sl_abs), np.int64(tmode), bool(use_x),
                     float(fee_taker), float(fee_maker), float(slip), float(slip_limit),
                     np.int64(warm), bool(end_flat), bool(legacy_funding),
                     cfg_v, lv_l, lv_s, ls_l, ls_s, lchk, np.int64(lmode), trades, info)
    return trades[:nt].copy(), info


def trades_to_dict(trades):
    """成交矩阵 → 列名 → 一维数组。side / 各 bar 下标 / reason / gap / partial / maker 转成整数类型。"""
    trades = np.asarray(trades)
    if trades.ndim != 2 or trades.shape[1] != T_NCOL:
        raise ValueError(f"trades 应为 (nt, {T_NCOL}) 的二维数组，实际 shape={trades.shape}")
    out = {}
    for j, name in enumerate(TRADE_COLS):
        col = trades[:, j]
        out[name] = col.astype(np.int64) if name in _INT_TRADE_COLS else col.copy()
    return out


def info_to_dict(info):
    """计数器向量 → {计数器名: int}。"""
    info = np.asarray(info)
    if info.shape != (I_NINFO,):
        raise ValueError(f"info 长度应为 {I_NINFO}，实际 shape={info.shape}")
    return {INFO_NAMES[i]: int(info[i]) for i in range(I_NINFO)}


def warmup():
    """在很小的合成数据上把所有 njit 函数编译一遍，返回耗时（秒）。"""
    t0 = time.perf_counter()
    m = 12
    base = 100.0 + np.cumsum(np.where(np.arange(m) % 2 == 0, 0.3, -0.2))
    O = base.copy()
    H = base + 0.5
    L = base - 0.5
    C = base + 0.1
    ts = np.arange(m, dtype=np.int64) * 3_600_000
    sig = np.zeros(m, dtype=np.int8)
    sig[0] = 1
    sig[4] = -1
    sl = np.full(m, 1.0)
    px = base - 0.2
    tp = base + 2.0
    atr = np.full(m, 1.0)
    xl = np.zeros(m, dtype=np.bool_)
    xs = np.zeros(m, dtype=np.bool_)
    rate = np.zeros(m)
    cfg = make_cfg(tp_R=2.0, be_R=1.0, trail_start=0.5, trail_mult=1.0, time_n=5, time_minR=0.0,
                   pt_frac=0.5, pt_R=1.0)
    for mode in ("close", "next_open", "limit", "stop"):
        simulate(ts, O, H, L, C, sig, sl=sl, cfg=cfg, px=px, tp=tp, atr=atr, xl=xl, xs=xs, rate=rate,
                 entry_mode=mode, tp_mode="dist", end_flat=True)
    tr, _ = simulate(ts, O, H, L, C, sig, sl=sl, cfg=cfg, atr=atr, entry_mode="close")
    lsn = np.arange(m, dtype=np.int64)
    for lm in ("touch", "close"):
        simulate(ts, O, H, L, C, sig, sl=sl, cfg=cfg, atr=atr, entry_mode="close", lvl_long=base - 0.4,
                 lvl_short=base + 0.4, lvl_since_long=lsn, lvl_since_short=lsn, lvl_mode=lm)
    stats = np.zeros(S_NSTAT)
    trade_stats(tr, tr.shape[0], stats)
    out_r = np.zeros(1)
    out_n = np.zeros(1)
    month_sums(tr, tr.shape[0], np.zeros(m, dtype=np.int32), out_r, out_n)
    return time.perf_counter() - t0
