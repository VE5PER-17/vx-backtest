"""参数网格扫描内核：一次算完 G 组进场信号 × E 组出场配置的 stats / 月度 R / 月度笔数。

两条路径：
- E_CLOSE / E_NEXT_OPEN（记忆化路径）：一笔交易的结果只由 (信号 bar s, 方向 d, 出场配置 e) 决定，
  与它属于哪组信号、之前做过哪些交易无关。对每个 e、每个 (s, d) 只模拟一次，G 组信号沿各自的
  信号列表「跳着走」：取信号 -> 查/算这笔交易 -> 跳到平仓 bar 之后的第一个信号。
- E_LIMIT / E_STOP（直接路径）：未成交委托会被后续信号替换，不满足上面的性质，逐个调用 kernel.run_one。

语义见 docs/SEMANTICS.md；结果必须与「run_one + trade_stats + month_sums」逐位相同。
逐位相同的前提是：每个浮点表达式的运算顺序与 kernel.py 完全一致（只做了「循环外提取不变量」
与「把累加器放进局部变量」这类不改变运算顺序的改写），且不用 fastmath。

优化要点（都不改变任何一次浮点运算的结果）：
- 出场配置的开关与阈值（保本位、移动止损阈值、时间止损、分批）在单笔交易内是常量，提到循环外；
  止盈价在整笔内不变，tp_on 只算一次；hh / ll 只在移动止损开启时才维护。
- 多头、空头在 _sim_trade 里用同一个循环，方向判断只在触发判断那几行做，不调用返回元组的小函数。
- 每个 (g, e) 的统计量用局部标量累加（顺序与 trade_stats / _accumulate 相同），最后一次性写入 stats。
- 候选跳转：先线性前进（绝大多数笔只跨过个位数个候选），走远了再二分，结果与二分一致。

线程安全：sweep_block 只写自己负责的 e 切片，记忆化工作数组在每次调用内分配，
上层可用 Python 线程 + nogil 并发调用（各线程使用不相交的 e 区间）。
"""
import time

import numpy as np
from numba import njit

from vx._layout import (
    I_NINFO,
    S_NSTAT,
    C_NCFG,
    T_NCOL,
    R_SL,
    R_BE,
    R_TRAIL,
    R_TP,
    R_TIME,
    R_SIG,
    R_END,
    R_LVL,
    LVL_OFF,
    LVL_TOUCH,
    LVL_CLOSE,
    E_CLOSE,
    E_NEXT_OPEN,
    E_LIMIT,
    E_STOP,
    TP_R,
    TP_DIST,
    TP_ABS,
    C_SL_MULT,
    C_TP_R,
    C_BE_R,
    C_BE_OFF,
    C_TRAIL_START,
    C_TRAIL_MULT,
    C_TIME_N,
    C_TIME_MINR,
    C_PT_FRAC,
    C_PT_R,
    S_N,
    S_N_LONG,
    S_N_SHORT,
    S_WINS,
    S_SUM_R,
    S_SUM_R2,
    S_SUM_POS_R,
    S_SUM_NEG_R,
    S_SUM_RET_BP,
    S_SUM_GROSS_BP,
    S_SUM_SLIP_BP,
    S_SUM_FEE_BP,
    S_SUM_FUND_BP,
    S_SUM_BARS,
    S_N_SL,
    S_N_BE,
    S_N_TRAIL,
    S_N_TP,
    S_N_TIME,
    S_N_SIG,
    S_N_END,
    S_MAX_CONSEC_LOSS,
)
from vx.kernel import run_one_lvl, trade_stats, month_sums

# ---------------------------------------------------------------- 内部状态码
ST_OK = 0          # 正常成交，记录已写入 out
ST_ILLEGAL = 1     # 非法委托（没有开仓），之后的信号照常处理
ST_TERM = 2        # 没有记录，且之后不会再有交易（期末未平 / NEXT_OPEN 在最后一根挂单）

# memo 取值：>= 0 为记录行号
MEMO_UNSET = -1
MEMO_ILLEGAL = -2
MEMO_TERM = -3

# ---------------------------------------------------------------- 紧凑记录列（float64）
REC_EXIT = 0
REC_ENTRY = 1
REC_SIDE = 2
REC_REASON = 3
REC_R = 4
REC_RET = 5        # net / entry_fill * 1e4
REC_GROSS = 6      # gross_mid / entry_fill * 1e4
REC_SLIP = 7       # (gross_mid - gross) / entry_fill * 1e4
REC_FEE = 8        # fee_in + fee_out，/ entry_fill * 1e4
REC_FUND = 9       # fund / entry_fill * 1e4
NREC = 10


# ====================================================================== 记忆化路径：单笔交易
@njit(cache=True, nogil=True, inline='always')
def _open_pos(side, s, ref, sl, tp, cfg, sl_abs, tp_mode, slip):
    """SEMANTICS §2（吃单开仓）。返回 (ok, fill, dist, sl0, tp0, pt, pt_on)。
    只读取 sl[s]；tp[s] 仅在 TP_ABS / TP_DIST 时读取（其余模式 tp 可能是占位数组）。"""
    fill = ref * (1 + side * slip)
    if sl_abs:
        sl0 = sl[s]
        dist = side * (fill - sl0)
    else:
        dist = cfg[C_SL_MULT] * sl[s]
        sl0 = fill - side * dist
    if not (np.isfinite(dist) and dist > 0.0):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, False
    tp0 = np.nan
    if tp_mode == TP_ABS:
        tp_s = tp[s]
        if np.isfinite(tp_s):
            if not (side * (tp_s - fill) > 0.0):
                return False, 0.0, 0.0, 0.0, 0.0, 0.0, False
            tp0 = tp_s
    elif tp_mode == TP_DIST:
        tp_s = tp[s]
        if np.isfinite(tp_s):
            if not (tp_s > 0.0):
                return False, 0.0, 0.0, 0.0, 0.0, 0.0, False
            tp0 = fill + side * tp_s
    elif tp_mode == TP_R:
        if np.isfinite(cfg[C_TP_R]):
            tp0 = fill + side * cfg[C_TP_R] * dist
    # §5b.3：pt 开启 = C_PT_FRAC 与 C_PT_R 都有限
    pt_on = np.isfinite(cfg[C_PT_FRAC]) and np.isfinite(cfg[C_PT_R])
    pt = fill + side * cfg[C_PT_R] * dist
    return True, fill, dist, sl0, tp0, pt, pt_on


@njit(cache=True, nogil=True, inline='always')
def _close_seg(side, q, mid, slip, fee_taker, entry_fill, entry_ref, gross, gross_mid, fee_out):
    """SEMANTICS §3：平掉数量 q，参考价 mid（所有平仓都是吃单）。"""
    fill_x = mid * (1 - side * slip)
    gross += side * q * (fill_x - entry_fill)
    gross_mid += side * q * (mid - entry_ref)
    fee_out += fee_taker * q * fill_x
    return gross, gross_mid, fee_out


@njit(cache=True, nogil=True)
def _lvl_valid(la, lsa, t, entry_bar):
    """第 t 根对成交根为 entry_bar 的仓位有效的结构位（SEMANTICS §4.F3 / §4.L）；无效为 NaN。"""
    v = la[t]
    k = lsa[t]
    if np.isnan(v) or not (k > entry_bar) or k > t:
        return np.nan
    return v


@njit(cache=True, nogil=True, inline='always')
def _sim_trade(s, d, O, H, L, C, sl, tp, atr, xl, xs, rate, entry_mode, sl_abs, tp_mode, use_x,
               fee_taker, slip, end_flat, legacy_funding, cfg, lvl_l, lvl_s, lsn_l, lsn_s, lchk, lvl_mode, out):
    """模拟「第 s 根收盘时空仓、允许进场、信号方向 d」之后的这一笔交易，直到平仓。

    语义与 kernel.run_one 的 A/B/D/E/F 步（以及 E_NEXT_OPEN 成交当根的 B/D/E 步）逐条一致。
    E_CLOSE：在 s 收盘按 ref=C[s] 开仓，entry_bar=s，之后 t=s+1.. 做 A、B、D、E、F。
    E_NEXT_OPEN：在 s+1 按 ref=O[s+1] 成交（entry_bar=s+1），成交当根做 B（触发价成交、不做跳空），
                 然后 D、E；之后 t=s+2.. 做 A、B、D、E、F。
    成功时把记录写入 out（布局见 REC_*）并返回 ST_OK。
    """
    n = O.shape[0]
    side = 1.0 if d > 0 else -1.0
    if entry_mode == E_CLOSE:
        entry_bar = s
        ref = C[s]
    else:
        if s + 1 >= n:
            return ST_TERM
        entry_bar = s + 1
        ref = O[s + 1]

    ok, fill, dist, sl0, tp0, pt, pt_on = _open_pos(side, s, ref, sl, tp, cfg, sl_abs, tp_mode, slip)
    if not ok:
        return ST_ILLEGAL
    entry_fill = fill
    entry_ref = ref
    fee_in = fee_taker * fill

    # ---- 整笔内不变的量（循环外提取）
    tp_on = np.isfinite(tp0)                      # cur_tp 整笔不变，只在这里判断一次
    be_cfg = np.isfinite(cfg[C_BE_R])
    trail_cfg = np.isfinite(cfg[C_TRAIL_START])
    time_cfg = np.isfinite(cfg[C_TIME_N])
    tn = cfg[C_TIME_N]
    time_minr = cfg[C_TIME_MINR]
    pt_frac = cfg[C_PT_FRAC]
    fund_skip = (entry_mode == E_CLOSE) and (not legacy_funding)
    be_thr = entry_fill + side * cfg[C_BE_R] * dist
    be_lvl = entry_fill * (1.0 + side * cfg[C_BE_OFF])
    tr_mult = cfg[C_TRAIL_MULT]
    if side > 0.0:
        tr_thr = entry_fill + cfg[C_TRAIL_START] * dist
    else:
        tr_thr = entry_fill - cfg[C_TRAIL_START] * dist
    # 结构位：按方向取数组（关闭时是占位数组，不读）
    if side > 0.0:
        la = lvl_l
        lsa = lsn_l
    else:
        la = lvl_s
        lsa = lsn_s
    lvl_eff = -side * np.inf

    # ---- 可变状态
    qty = 1.0
    gross = 0.0
    gross_mid = 0.0
    fee_out = 0.0
    fund = 0.0
    cur_sl = sl0
    cur_tp = tp0
    src = R_SL
    hh = -np.inf
    ll = np.inf
    be_on = False
    pt_live = pt_on
    closed = False
    exit_bar = -1
    reason = R_END

    if entry_mode == E_NEXT_OPEN:
        t = entry_bar
    else:
        t = entry_bar + 1

    while t < n:
        o = O[t]
        h = H[t]
        lo = L[t]
        trig = t == entry_bar          # 只有 E_NEXT_OPEN 的成交当根为真

        # ---- A：资金费（成交当根不收）
        if t > entry_bar:
            r = rate[t]
            if r != 0.0:
                if not (fund_skip and t == entry_bar + 1):
                    fund += side * r * qty * o

        # ---- B：盘中止损 / 分批 / 止盈
        if side > 0.0:
            hit_sl = lo <= cur_sl
            hit_tp = tp_on and h >= cur_tp
            hit_pt = pt_live and h >= pt
        else:
            hit_sl = h >= cur_sl
            hit_tp = tp_on and lo <= cur_tp
            hit_pt = pt_live and lo <= pt

        if hit_sl:
            if trig:
                mid = cur_sl
            elif side > 0.0:
                mid = min(o, cur_sl)
            else:
                mid = max(o, cur_sl)
            gross, gross_mid, fee_out = _close_seg(side, qty, mid, slip, fee_taker, entry_fill,
                                                   entry_ref, gross, gross_mid, fee_out)
            reason = src
            exit_bar = t
            closed = True
            break

        if hit_pt:
            q = qty * pt_frac
            if trig:
                mid = pt
            elif side > 0.0:
                mid = max(o, pt)
            else:
                mid = min(o, pt)
            gross, gross_mid, fee_out = _close_seg(side, q, mid, slip, fee_taker, entry_fill,
                                                   entry_ref, gross, gross_mid, fee_out)
            qty -= q
            pt_live = False
        if hit_tp:
            if trig:
                mid = cur_tp
            elif side > 0.0:
                mid = max(o, cur_tp)
            else:
                mid = min(o, cur_tp)
            gross, gross_mid, fee_out = _close_seg(side, qty, mid, slip, fee_taker, entry_fill,
                                                   entry_ref, gross, gross_mid, fee_out)
            reason = R_TP
            exit_bar = t
            closed = True
            break

        # ---- D：时间止损（收盘）
        if time_cfg and (t - entry_bar) >= tn:
            unreal = side * (C[t] - entry_fill) / dist
            if unreal < time_minr:
                gross, gross_mid, fee_out = _close_seg(side, qty, C[t], slip, fee_taker, entry_fill,
                                                       entry_ref, gross, gross_mid, fee_out)
                reason = R_TIME
                exit_bar = t
                closed = True
                break

        # ---- E：信号平仓（收盘）
        if use_x:
            if (side > 0.0 and xl[t]) or (side < 0.0 and xs[t]):
                gross, gross_mid, fee_out = _close_seg(side, qty, C[t], slip, fee_taker, entry_fill,
                                                       entry_ref, gross, gross_mid, fee_out)
                reason = R_SIG
                exit_bar = t
                closed = True
                break

        # ---- L：结构位收盘离场（close 模式）
        if lvl_mode == LVL_CLOSE:
            v = _lvl_valid(la, lsa, t, entry_bar)
            if not np.isnan(v):
                if side > 0.0:
                    if v > lvl_eff:
                        lvl_eff = v
                else:
                    if v < lvl_eff:
                        lvl_eff = v
            if lchk[t]:
                c_t = C[t]
                if (side > 0.0 and c_t < lvl_eff) or (side < 0.0 and c_t > lvl_eff):
                    gross, gross_mid, fee_out = _close_seg(side, qty, c_t, slip, fee_taker, entry_fill,
                                                           entry_ref, gross, gross_mid, fee_out)
                    reason = R_LVL
                    exit_bar = t
                    closed = True
                    break

        # ---- F：用已收盘的第 t 根更新止损（成交当根不做）
        if t > entry_bar:
            if trail_cfg:
                if side > 0.0:
                    if h > hh:
                        hh = h
                else:
                    if lo < ll:
                        ll = lo
            if be_cfg and not be_on:
                if (side > 0.0 and h >= be_thr) or (side < 0.0 and lo <= be_thr):
                    be_on = True
                    if (be_lvl - cur_sl) * side > 0.0:
                        cur_sl = be_lvl
                        src = R_BE
            if trail_cfg:
                a = atr[t]
                if np.isfinite(a) and a > 0.0:
                    if side > 0.0:
                        if hh >= tr_thr:
                            cand = hh - tr_mult * a
                            if cand > cur_sl:
                                cur_sl = cand
                                src = R_TRAIL
                    else:
                        if ll <= tr_thr:
                            cand = ll + tr_mult * a
                            if cand < cur_sl:
                                cur_sl = cand
                                src = R_TRAIL
            # F3：结构位收紧止损（touch 模式）
            if lvl_mode == LVL_TOUCH:
                v = _lvl_valid(la, lsa, t, entry_bar)
                if not np.isnan(v):
                    if side > 0.0:
                        if v > cur_sl:
                            cur_sl = v
                            src = R_LVL
                    else:
                        if v < cur_sl:
                            cur_sl = v
                            src = R_LVL
        t += 1

    # ---- 数据结束仍持仓（SEMANTICS §5）
    if not closed:
        if not end_flat:
            return ST_TERM
        gross, gross_mid, fee_out = _close_seg(side, qty, C[n - 1], slip, fee_taker, entry_fill,
                                               entry_ref, gross, gross_mid, fee_out)
        reason = R_END
        exit_bar = n - 1

    net = gross - fee_in - fee_out - fund
    slip_v = gross_mid - gross
    fee_v = fee_in + fee_out
    out[REC_EXIT] = exit_bar
    out[REC_ENTRY] = entry_bar
    out[REC_SIDE] = side
    out[REC_REASON] = reason
    out[REC_R] = net / dist
    out[REC_RET] = net / entry_fill * 1e4
    out[REC_GROSS] = gross_mid / entry_fill * 1e4
    out[REC_SLIP] = slip_v / entry_fill * 1e4
    out[REC_FEE] = fee_v / entry_fill * 1e4
    out[REC_FUND] = fund / entry_fill * 1e4
    return ST_OK


# ====================================================================== 记忆化路径：链条辅助
@njit(cache=True, nogil=True, inline='always')
def _lower_bound(arr, lo, hi, val):
    """arr[lo:hi] 升序，返回第一个 arr[p] >= val 的位置（没有则 hi）。"""
    l = lo
    r = hi
    while l < r:
        m = (l + r) // 2
        if arr[m] < val:
            l = m + 1
        else:
            r = m
    return l


@njit(cache=True, nogil=True, inline='always')
def _upper_after(arr, k, hi, x):
    """arr[k] <= x 且 arr[k:hi] 升序，返回第一个 arr[p] > x 的位置（没有则 hi）。
    先线性前进最多 8 步（绝大多数笔只跨过几个候选），仍未找到再二分；结果与纯二分相同。"""
    lim = min(hi, k + 9)
    p = k + 1
    while p < lim:
        if arr[p] > x:
            return p
        p += 1
    if lim >= hi:
        return hi
    if arr[lim] > x:
        return lim
    l = lim + 1
    r = hi
    while l < r:
        m = (l + r) // 2
        if arr[m] <= x:
            l = m + 1
        else:
            r = m
    return l


# ====================================================================== 公开接口
@njit(cache=True, nogil=True)
def build_candidates(sig2d):
    """sig2d: int8[G, n]。返回 (cand_ptr int64[G+1], cand_idx int32[总数])：
    第 g 组非零信号 bar 的升序下标 = cand_idx[cand_ptr[g]:cand_ptr[g+1]]。"""
    G = sig2d.shape[0]
    n = sig2d.shape[1]
    cand_ptr = np.zeros(G + 1, np.int64)
    for g in range(G):
        c = 0
        for t in range(n):
            if sig2d[g, t] != 0:
                c += 1
        cand_ptr[g + 1] = cand_ptr[g] + c
    cand_idx = np.empty(cand_ptr[G], np.int32)
    for g in range(G):
        p = cand_ptr[g]
        for t in range(n):
            if sig2d[g, t] != 0:
                cand_idx[p] = t
                p += 1
    return cand_ptr, cand_idx


@njit(cache=True, nogil=True)
def sweep_block(ts, O, H, L, C, sig2d, cand_ptr, cand_idx, px, sl, tp, atr, xl, xs, rate, month_of_bar,
                entry_mode, ttl, sl_abs, tp_mode, use_x, fee_taker, fee_maker, slip, slip_limit,
                warm, end_flat, legacy_funding, cfgs, e_lo, e_hi, stats, month_R, month_n):
    """不带结构位的旧接口（保持既有调用方不变）：等价于 sweep_block_lvl(..., lvl_mode=LVL_OFF)。"""
    sweep_block_lvl(ts, O, H, L, C, sig2d, cand_ptr, cand_idx, px, sl, tp, atr, xl, xs, rate, month_of_bar,
                    entry_mode, ttl, sl_abs, tp_mode, use_x, fee_taker, fee_maker, slip, slip_limit,
                    warm, end_flat, legacy_funding, cfgs,
                    np.zeros(1, np.float64), np.zeros(1, np.float64), np.zeros(1, np.int64),
                    np.zeros(1, np.int64), np.zeros(1, np.bool_), LVL_OFF,
                    e_lo, e_hi, stats, month_R, month_n)


@njit(cache=True, nogil=True)
def sweep_block_lvl(ts, O, H, L, C, sig2d, cand_ptr, cand_idx, px, sl, tp, atr, xl, xs, rate, month_of_bar,
                    entry_mode, ttl, sl_abs, tp_mode, use_x, fee_taker, fee_maker, slip, slip_limit,
                    warm, end_flat, legacy_funding, cfgs, lvl_l, lvl_s, lsn_l, lsn_s, lchk, lvl_mode,
                    e_lo, e_hi, stats, month_R, month_n):
    """对出场配置 e in [e_lo, e_hi) 和全部 G 组信号，写入：
       stats[g, e, :]    float64[G, E, S_NSTAT]
       month_R[g, e, :]  float64[G, E, M]，month_n[g, e, :] float64[G, E, M]（M = month_R.shape[2]）
    只写自己负责的 e 切片：写之前把自己的切片清零，不碰别的切片，也不整体清零。
    px/tp/atr/xl/xs 在对应功能关闭时可能是长度 1 的占位数组，只在用到时才读取。
    结构位（lvl_l..lchk, lvl_mode）同 kernel.run_one_lvl；一笔交易的结果仍只由 (s, d, e) 决定
    （有效位的筛选以该笔的成交根为准），所以记忆化路径照样成立。"""
    G = sig2d.shape[0]
    n = sig2d.shape[1]
    E = cfgs.shape[0]
    M = month_R.shape[2]

    # ---- 输入检查（中文报错）
    if O.shape[0] != n:
        raise ValueError("O 的长度必须等于信号矩阵的列数 n")
    if month_of_bar.shape[0] != n:
        raise ValueError("month_of_bar 的长度必须等于 n")
    if cfgs.shape[1] != C_NCFG:
        raise ValueError("cfgs 的列数必须等于 C_NCFG")
    if cand_ptr.shape[0] != G + 1:
        raise ValueError("cand_ptr 的长度必须等于 G+1")
    if stats.shape[0] != G or stats.shape[1] != E or stats.shape[2] != S_NSTAT:
        raise ValueError("stats 形状必须为 (G, E, S_NSTAT)")
    if month_R.shape[0] != G or month_R.shape[1] != E:
        raise ValueError("month_R 前两维必须为 (G, E)")
    if month_n.shape[0] != G or month_n.shape[1] != E or month_n.shape[2] != M:
        raise ValueError("month_n 形状必须与 month_R 相同")
    if e_lo < 0 or e_hi > E or e_lo > e_hi:
        raise ValueError("e_lo / e_hi 越界")
    for t in range(n):
        if month_of_bar[t] < 0 or month_of_bar[t] >= M:
            raise ValueError("month_of_bar 越界（必须在 [0, M) 内）")

    # ---- 直接路径：E_LIMIT / E_STOP，逐个调用 run_one
    if entry_mode == E_LIMIT or entry_mode == E_STOP:
        for e in range(e_lo, e_hi):
            for g in range(G):
                stats[g, e, :] = 0.0
                month_R[g, e, :] = 0.0
                month_n[g, e, :] = 0.0
                cap = cand_ptr[g + 1] - cand_ptr[g] + 1
                trades = np.zeros((cap, T_NCOL), np.float64)
                info = np.zeros(I_NINFO, np.int64)
                nt = run_one_lvl(ts, O, H, L, C, sig2d[g], px, sl, tp, atr, xl, xs, rate, entry_mode, ttl,
                                 sl_abs, tp_mode, use_x, fee_taker, fee_maker, slip, slip_limit, warm,
                                 end_flat, legacy_funding, cfgs[e], lvl_l, lvl_s, lsn_l, lsn_s, lchk,
                                 lvl_mode, trades, info)
                trade_stats(trades, nt, stats[g, e])
                month_sums(trades, nt, month_of_bar, month_R[g, e], month_n[g, e])
        return

    # ---- 记忆化路径：E_CLOSE / E_NEXT_OPEN
    # 记录缓冲区容量 = 所有组里 >= warm 的不同 (bar, 方向) 个数
    seen = np.zeros(2 * n, np.bool_)
    cap = 0
    for g in range(G):
        for p in range(cand_ptr[g], cand_ptr[g + 1]):
            s = int(cand_idx[p])
            if s >= warm:
                key = 2 * s + (1 if sig2d[g, s] > 0 else 0)
                if not seen[key]:
                    seen[key] = True
                    cap += 1
    cap = max(cap, 1)

    memo = np.empty(2 * n, np.int64)
    memo[:] = MEMO_UNSET
    touched = np.empty(cap, np.int64)
    rec = np.empty((cap, NREC), np.float64)
    buf = np.empty(NREC, np.float64)

    for e in range(e_lo, e_hi):
        for g in range(G):
            stats[g, e, :] = 0.0
            month_R[g, e, :] = 0.0
            month_n[g, e, :] = 0.0
        cfg = cfgs[e]
        nrec = 0
        ntouch = 0
        for g in range(G):
            hi = cand_ptr[g + 1]
            k = _lower_bound(cand_idx, cand_ptr[g], hi, warm)
            mR = month_R[g, e]
            mn = month_n[g, e]
            # 局部累加器：加法顺序与 kernel.trade_stats / 旧 _accumulate 完全相同（成交时间顺序）
            cnt = 0.0
            n_long = 0.0
            n_short = 0.0
            wins = 0.0
            s_r = 0.0
            s_r2 = 0.0
            s_pos = 0.0
            s_neg = 0.0
            s_ret = 0.0
            s_gross = 0.0
            s_slip = 0.0
            s_fee = 0.0
            s_fund = 0.0
            s_bars = 0.0
            c_sl = 0.0
            c_be = 0.0
            c_tr = 0.0
            c_tp = 0.0
            c_tm = 0.0
            c_sig = 0.0
            c_end = 0.0
            cons = 0
            max_cons = 0
            while k < hi:
                s = int(cand_idx[k])
                if end_flat and s == n - 1:
                    break                       # §4.G-4：段末最后一根不开新仓
                d = sig2d[g, s]
                key = 2 * s + (1 if d > 0 else 0)
                code = memo[key]
                if code == MEMO_UNSET:
                    rc = _sim_trade(s, d, O, H, L, C, sl, tp, atr, xl, xs, rate, entry_mode, sl_abs,
                                    tp_mode, use_x, fee_taker, slip, end_flat, legacy_funding, cfg,
                                    lvl_l, lvl_s, lsn_l, lsn_s, lchk, lvl_mode, buf)
                    if rc == ST_OK:
                        if nrec >= cap:
                            raise ValueError("记录缓冲区溢出（内部错误：容量计算有误）")
                        code = nrec
                        rec[nrec, :] = buf
                        nrec += 1
                    elif rc == ST_ILLEGAL:
                        code = MEMO_ILLEGAL
                    else:
                        code = MEMO_TERM
                    memo[key] = code
                    touched[ntouch] = key
                    ntouch += 1
                if code == MEMO_ILLEGAL:
                    k += 1                      # 非法委托：下一个信号照常处理
                    continue
                if code == MEMO_TERM:
                    break

                r_ = rec[code, REC_R]
                cnt += 1.0
                if rec[code, REC_SIDE] > 0.0:
                    n_long += 1.0
                else:
                    n_short += 1.0
                if r_ > 0.0:
                    wins += 1.0
                    s_pos += r_
                if r_ <= 0.0:
                    s_neg += r_
                s_r += r_
                s_r2 += r_ * r_
                s_ret += rec[code, REC_RET]
                s_gross += rec[code, REC_GROSS]
                s_slip += rec[code, REC_SLIP]
                s_fee += rec[code, REC_FEE]
                s_fund += rec[code, REC_FUND]
                ent = int(rec[code, REC_ENTRY])
                ext = int(rec[code, REC_EXIT])
                s_bars += float(ext - ent)
                reason = int(rec[code, REC_REASON])
                if reason == R_SL:
                    c_sl += 1.0
                elif reason == R_BE:
                    c_be += 1.0
                elif reason == R_TRAIL:
                    c_tr += 1.0
                elif reason == R_TP:
                    c_tp += 1.0
                elif reason == R_TIME:
                    c_tm += 1.0
                elif reason == R_SIG:
                    c_sig += 1.0
                elif reason == R_END:
                    c_end += 1.0
                if r_ <= 0.0:
                    cons += 1
                    if cons > max_cons:
                        max_cons = cons
                else:
                    cons = 0
                m = int(month_of_bar[ent])
                mR[m] += r_
                mn[m] += 1.0

                if reason == R_END:
                    break
                k = _upper_after(cand_idx, k, hi, rec[code, REC_EXIT])

            # 一次性写回（S_MAKER 保持 0：记忆化路径只有 maker=False）
            stats[g, e, S_N] = cnt
            stats[g, e, S_N_LONG] = n_long
            stats[g, e, S_N_SHORT] = n_short
            stats[g, e, S_WINS] = wins
            stats[g, e, S_SUM_R] = s_r
            stats[g, e, S_SUM_R2] = s_r2
            stats[g, e, S_SUM_POS_R] = s_pos
            stats[g, e, S_SUM_NEG_R] = s_neg
            stats[g, e, S_SUM_RET_BP] = s_ret
            stats[g, e, S_SUM_GROSS_BP] = s_gross
            stats[g, e, S_SUM_SLIP_BP] = s_slip
            stats[g, e, S_SUM_FEE_BP] = s_fee
            stats[g, e, S_SUM_FUND_BP] = s_fund
            stats[g, e, S_SUM_BARS] = s_bars
            stats[g, e, S_N_SL] = c_sl
            stats[g, e, S_N_BE] = c_be
            stats[g, e, S_N_TRAIL] = c_tr
            stats[g, e, S_N_TP] = c_tp
            stats[g, e, S_N_TIME] = c_tm
            stats[g, e, S_N_SIG] = c_sig
            stats[g, e, S_N_END] = c_end
            stats[g, e, S_MAX_CONSEC_LOSS] = float(max_cons)
        # 只重置本 e 碰过的 memo 位置
        for i in range(ntouch):
            memo[touched[i]] = MEMO_UNSET


# ====================================================================== 普通 Python 辅助
def month_index(ts):
    """按 UTC 年月给每根 bar 编号。返回 (month_of_bar int32[n], labels list[str])。
    编号从第一根所在月开始连续，labels 形如 "2021-03"，覆盖第一根到最后一根之间的每个月。"""
    ts = np.asarray(ts, dtype=np.int64)
    if ts.size == 0:
        raise ValueError("ts 为空，无法编月份")
    months = ts.astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)
    first = int(months.min())
    last = int(months.max())
    month_of_bar = (months - first).astype(np.int32)
    labels = [str(np.datetime64(first + k, "M")) for k in range(last - first + 1)]
    return month_of_bar, labels


def warmup():
    """在小合成数据上把 njit 函数全部编译一遍（记忆化路径与直接路径），返回耗时（秒）。"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    n = 300
    c = 100.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + 0.3
    lo = np.minimum(o, c) - 0.3
    ts = np.arange(n, dtype=np.int64) * 3_600_000
    sig2d = np.zeros((2, n), np.int8)
    sig2d[0, ::7] = 1
    sig2d[1, 3::9] = -1
    cand_ptr, cand_idx = build_candidates(sig2d)
    atr = np.full(n, 1.0)
    sl = np.full(n, 1.0)
    tp = np.full(n, np.nan)
    px = np.full(n, np.nan)
    xl = np.zeros(n, np.bool_)
    xs = np.zeros(n, np.bool_)
    rate = np.zeros(n)
    month_of_bar = np.zeros(n, np.int32)
    M = 1
    cfgs = np.full((2, C_NCFG), np.nan)
    cfgs[:, C_SL_MULT] = 2.0
    cfgs[:, C_TP_R] = 2.0
    stats = np.zeros((2, 2, S_NSTAT))
    month_R = np.zeros((2, 2, M))
    month_n = np.zeros((2, 2, M))
    for mode in (E_CLOSE, E_NEXT_OPEN, E_LIMIT):
        sweep_block(ts, o, h, lo, c, sig2d, cand_ptr, cand_idx, px, sl, tp, atr, xl, xs, rate,
                    month_of_bar, mode, 2, False, TP_R, False, 0.0005, 0.0005, 0.0002, 0.0002,
                    0, False, True, cfgs, 0, 2, stats, month_R, month_n)
    return time.perf_counter() - t0
