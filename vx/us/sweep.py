"""美股参数网格扫描：与 vx/sweep.py 同一套「记忆化 + 直接路径」结构，语义按美股内核（vx/us/kernel.py）。

- E_CLOSE / E_NEXT_OPEN：记忆化路径。一笔交易只由 (信号根 s, 方向 d, 出场配置 e) 决定；NEXT_OPEN 的成交根
  是 s 之后的第一根真实 K 线（nextr[s]，可以是下一交易日的第一根，见 SEMANTICS §7.3），没有则该信号不成交。
- E_LIMIT / E_STOP：直接路径，逐组调用 run_one_us。
- 统计向量长度 S_NSTAT_US（= 24，第 23 列为日终平仓笔数）。
- 只读 vx/sweep.py 中的纯函数（_open_pos / _close_seg / _lower_bound / _upper_after / 记录常量）。
"""
import numpy as np
from numba import njit

from vx._layout import (C_BE_OFF, C_BE_R, C_PT_FRAC, C_PT_R, C_SL_MULT, C_TIME_MINR, C_TIME_N, C_TP_R,
                        C_TRAIL_MULT, C_TRAIL_START, E_CLOSE, E_LIMIT, E_NEXT_OPEN, E_STOP, R_BE, R_END,
                        R_SIG, R_SL, R_TIME, R_TP, R_TRAIL, I_NINFO, T_NCOL, S_N, S_N_LONG, S_N_SHORT, S_WINS,
                        S_SUM_R, S_SUM_R2, S_SUM_POS_R, S_SUM_NEG_R, S_SUM_RET_BP, S_SUM_GROSS_BP,
                        S_SUM_SLIP_BP, S_SUM_FEE_BP, S_SUM_FUND_BP, S_SUM_BARS, S_N_SL, S_N_BE, S_N_TRAIL,
                        S_N_TP, S_N_TIME, S_N_SIG, S_N_END, S_MAX_CONSEC_LOSS, TP_ABS, TP_DIST, R_LVL,
                        LVL_OFF, LVL_TOUCH, LVL_CLOSE)
from vx.sweep import (ST_ILLEGAL, ST_OK, ST_TERM, MEMO_UNSET, MEMO_ILLEGAL, MEMO_TERM, REC_EXIT, REC_ENTRY,
                      REC_SIDE, REC_REASON, REC_R, REC_RET, REC_GROSS, REC_SLIP, REC_FEE, REC_FUND, NREC,
                      _open_pos as _sw_open, _close_seg, _lower_bound, _upper_after, build_candidates,
                      _lvl_valid)
from vx.us.kernel import run_one_us_lvl, trade_stats_us
from vx.us.layout import R_EOD, S_N_EOD, S_NSTAT_US, I_NINFO_US
from vx.kernel import month_sums


@njit(cache=True, nogil=True, inline='always')
def _sim_trade_us(s, d, O, H, L, C, sl, tp, atr, xl, xs, real, sess, eod, slip_bar, borrow, nextr,
                  entry_mode, sl_abs, tp_mode, use_x, end_flat, lastreal, cfg, la, lsa, lchk, lvl_mode, out):
    """与 run_one_us 对同一笔交易逐步一致（见 kernel.py 的步骤注释）。成功写 out 并返回 ST_OK。
    la / lsa：本笔方向的结构位与确认根数组（调用方按 d 选好；参数总数须 <= 30，
    否则 CPython 把调用编译成 *args 形式，numba 无法内联）。"""
    n = O.shape[0]
    side = 1.0 if d > 0 else -1.0
    if entry_mode == E_CLOSE:
        entry_bar = s
        ref = C[s]
    else:
        entry_bar = nextr[s]
        if entry_bar < 0:
            return ST_ILLEGAL
        ref = O[entry_bar]

    ok, fill, dist, sl0, tp0, pt, pt_on = _sw_open(side, s, ref, sl, tp, cfg, sl_abs, tp_mode, slip_bar[entry_bar])
    if not ok:
        return ST_ILLEGAL
    entry_fill = fill
    entry_ref = ref

    tp_on = np.isfinite(tp0)
    be_cfg = np.isfinite(cfg[C_BE_R])
    trail_cfg = np.isfinite(cfg[C_TRAIL_START])
    time_cfg = np.isfinite(cfg[C_TIME_N])
    tn = cfg[C_TIME_N]
    time_minr = cfg[C_TIME_MINR]
    pt_frac = cfg[C_PT_FRAC]
    be_thr = entry_fill + side * cfg[C_BE_R] * dist
    be_lvl = entry_fill * (1.0 + side * cfg[C_BE_OFF])
    tr_mult = cfg[C_TRAIL_MULT]
    if side > 0.0:
        tr_thr = entry_fill + cfg[C_TRAIL_START] * dist
    else:
        tr_thr = entry_fill - cfg[C_TRAIL_START] * dist
    lvl_eff = -side * np.inf
    lvl_pend = False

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
    pos_sess = sess[entry_bar]

    if entry_mode == E_NEXT_OPEN:
        t = entry_bar
    else:
        t = entry_bar + 1

    while t < n:
        if not real[t]:
            # 陈旧 K 线：结构位照常登记（touch 收紧止损；close 累计并把检查顺延到下一根真实 K 线）
            if lvl_mode != LVL_OFF:
                v = _lvl_valid(la, lsa, t, entry_bar)
                if not np.isnan(v):
                    if lvl_mode == LVL_TOUCH:
                        if (side > 0.0 and v > cur_sl) or (side < 0.0 and v < cur_sl):
                            cur_sl = v
                            src = R_LVL
                    else:
                        if (side > 0.0 and v > lvl_eff) or (side < 0.0 and v < lvl_eff):
                            lvl_eff = v
                if lvl_mode == LVL_CLOSE and lchk[t]:
                    lvl_pend = True
            t += 1
            continue
        o = O[t]
        h = H[t]
        lo = L[t]
        trig = t == entry_bar
        sb = slip_bar[t]

        # ---- A：隔夜融券（只对空头，跨交易日计一次）
        if t > entry_bar:
            if sess[t] != pos_sess:
                if side < 0.0 and borrow > 0.0:
                    fund += borrow * qty * o
                pos_sess = sess[t]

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
            gross, gross_mid, fee_out = _close_seg(side, qty, mid, sb, 0.0, entry_fill, entry_ref, gross,
                                                   gross_mid, fee_out)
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
            gross, gross_mid, fee_out = _close_seg(side, q, mid, sb, 0.0, entry_fill, entry_ref, gross,
                                                   gross_mid, fee_out)
            qty -= q
            pt_live = False
        if hit_tp:
            if trig:
                mid = cur_tp
            elif side > 0.0:
                mid = max(o, cur_tp)
            else:
                mid = min(o, cur_tp)
            gross, gross_mid, fee_out = _close_seg(side, qty, mid, sb, 0.0, entry_fill, entry_ref, gross,
                                                   gross_mid, fee_out)
            reason = R_TP
            exit_bar = t
            closed = True
            break

        # ---- D：时间止损（收盘）
        if time_cfg and (t - entry_bar) >= tn:
            unreal = side * (C[t] - entry_fill) / dist
            if unreal < time_minr:
                gross, gross_mid, fee_out = _close_seg(side, qty, C[t], sb, 0.0, entry_fill, entry_ref, gross,
                                                       gross_mid, fee_out)
                reason = R_TIME
                exit_bar = t
                closed = True
                break

        # ---- E：信号平仓（收盘）
        if use_x:
            if (side > 0.0 and xl[t]) or (side < 0.0 and xs[t]):
                gross, gross_mid, fee_out = _close_seg(side, qty, C[t], sb, 0.0, entry_fill, entry_ref, gross,
                                                       gross_mid, fee_out)
                reason = R_SIG
                exit_bar = t
                closed = True
                break

        # ---- L：结构位收盘离场（close 模式；日终平仓之前）
        if lvl_mode == LVL_CLOSE:
            v = _lvl_valid(la, lsa, t, entry_bar)
            if not np.isnan(v):
                if (side > 0.0 and v > lvl_eff) or (side < 0.0 and v < lvl_eff):
                    lvl_eff = v
            do_chk = lchk[t] or lvl_pend
            lvl_pend = False
            if do_chk:
                c_t = C[t]
                if (side > 0.0 and c_t < lvl_eff) or (side < 0.0 and c_t > lvl_eff):
                    gross, gross_mid, fee_out = _close_seg(side, qty, c_t, sb, 0.0, entry_fill, entry_ref, gross,
                                                           gross_mid, fee_out)
                    reason = R_LVL
                    exit_bar = t
                    closed = True
                    break

        # ---- E2：日终平仓（收盘）
        if eod[t]:
            gross, gross_mid, fee_out = _close_seg(side, qty, C[t], sb, 0.0, entry_fill, entry_ref, gross,
                                                   gross_mid, fee_out)
            reason = R_EOD
            exit_bar = t
            closed = True
            break

        # ---- F：用已收盘的真实 K 线 t 更新止损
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
            if lvl_mode == LVL_TOUCH:
                v = _lvl_valid(la, lsa, t, entry_bar)
                if not np.isnan(v):
                    if (side > 0.0 and v > cur_sl) or (side < 0.0 and v < cur_sl):
                        cur_sl = v
                        src = R_LVL
        t += 1

    if not closed:
        if not end_flat:
            return ST_TERM
        gross, gross_mid, fee_out = _close_seg(side, qty, C[lastreal], slip_bar[lastreal], 0.0, entry_fill,
                                               entry_ref, gross, gross_mid, fee_out)
        reason = R_END
        exit_bar = lastreal

    net = gross - 0.0 - fee_out - fund
    slip_v = gross_mid - gross
    out[REC_EXIT] = exit_bar
    out[REC_ENTRY] = entry_bar
    out[REC_SIDE] = side
    out[REC_REASON] = reason
    out[REC_R] = net / dist
    out[REC_RET] = net / entry_fill * 1e4
    out[REC_GROSS] = gross_mid / entry_fill * 1e4
    out[REC_SLIP] = slip_v / entry_fill * 1e4
    out[REC_FEE] = fee_out / entry_fill * 1e4
    out[REC_FUND] = fund / entry_fill * 1e4
    return ST_OK


@njit(cache=True, nogil=True)
def sweep_block_us(O, H, L, C, sig2d, cand_ptr, cand_idx, px, sl, tp, atr, xl, xs, real, sess, rcount, eod,
                   noentry, slip_bar, borrow, nextr, lastreal, ts_dummy, month_of_bar, entry_mode, ttl, sl_abs,
                   tp_mode, use_x, slip_limit, warm, end_flat, cfgs, e_lo, e_hi, stats, month_R, month_n):
    """不带结构位的旧接口：等价于 sweep_block_us_lvl(..., lvl_mode=LVL_OFF)。"""
    sweep_block_us_lvl(O, H, L, C, sig2d, cand_ptr, cand_idx, px, sl, tp, atr, xl, xs, real, sess, rcount, eod,
                       noentry, slip_bar, borrow, nextr, lastreal, ts_dummy, month_of_bar, entry_mode, ttl, sl_abs,
                       tp_mode, use_x, slip_limit, warm, end_flat, cfgs,
                       np.zeros(1, np.float64), np.zeros(1, np.float64), np.zeros(1, np.int64),
                       np.zeros(1, np.int64), np.zeros(1, np.bool_), LVL_OFF,
                       e_lo, e_hi, stats, month_R, month_n)


@njit(cache=True, nogil=True)
def sweep_block_us_lvl(O, H, L, C, sig2d, cand_ptr, cand_idx, px, sl, tp, atr, xl, xs, real, sess, rcount, eod,
                       noentry, slip_bar, borrow, nextr, lastreal, ts_dummy, month_of_bar, entry_mode, ttl, sl_abs,
                       tp_mode, use_x, slip_limit, warm, end_flat, cfgs, lvl_l, lvl_s, lsn_l, lsn_s, lchk,
                       lvl_mode, e_lo, e_hi, stats, month_R, month_n):
    """对出场配置 e in [e_lo, e_hi) 与全部 G 组信号写入 stats[g, e, :]（长度 S_NSTAT_US）与月度 R / 笔数。
    只写自己负责的 e 切片。ts_dummy 占位（保持参数列表与 crypto sweep 相近）。"""
    G = sig2d.shape[0]
    n = sig2d.shape[1]
    E = cfgs.shape[0]
    M = month_R.shape[2]
    if e_lo < 0 or e_hi > E or e_lo > e_hi:
        raise ValueError("e_lo / e_hi 越界")

    # ---- 直接路径：LIMIT / STOP
    if entry_mode == E_LIMIT or entry_mode == E_STOP:
        for e in range(e_lo, e_hi):
            for g in range(G):
                stats[g, e, :] = 0.0
                month_R[g, e, :] = 0.0
                month_n[g, e, :] = 0.0
                cap = cand_ptr[g + 1] - cand_ptr[g] + 1
                trades = np.zeros((cap, T_NCOL), np.float64)
                info = np.zeros(I_NINFO_US, np.int64)
                nt = run_one_us_lvl(O, H, L, C, sig2d[g], px, sl, tp, atr, xl, xs, real, sess, rcount, eod,
                                    noentry, slip_bar, borrow, lastreal, entry_mode, ttl, sl_abs, tp_mode, use_x,
                                    slip_limit, warm, end_flat, cfgs[e], lvl_l, lvl_s, lsn_l, lsn_s, lchk,
                                    lvl_mode, trades, info)
                trade_stats_us(trades, nt, stats[g, e])
                month_sums(trades, nt, month_of_bar, month_R[g, e], month_n[g, e])
        return

    # ---- 记忆化路径：E_CLOSE / E_NEXT_OPEN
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
            c_eod = 0.0
            cons = 0
            max_cons = 0
            while k < hi:
                s = int(cand_idx[k])
                if end_flat and s == lastreal:
                    break
                d = sig2d[g, s]
                key = 2 * s + (1 if d > 0 else 0)
                code = memo[key]
                if code == MEMO_UNSET:
                    if d > 0:
                        la = lvl_l
                        lsa = lsn_l
                    else:
                        la = lvl_s
                        lsa = lsn_s
                    rc = _sim_trade_us(s, d, O, H, L, C, sl, tp, atr, xl, xs, real, sess, eod, slip_bar, borrow,
                                       nextr, entry_mode, sl_abs, tp_mode, use_x, end_flat, lastreal, cfg,
                                       la, lsa, lchk, lvl_mode, buf)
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
                    k += 1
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
                elif reason == R_EOD:
                    c_eod += 1.0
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
            stats[g, e, S_N_EOD] = c_eod
        for i in range(ntouch):
            memo[touched[i]] = MEMO_UNSET
