"""美股撮合内核（逐根）。语义见 docs/SEMANTICS.md 的「美股节」。

与加密货币内核的关系：
- 复用 vx.kernel 的纯函数（_open_pos / _seg / _stop_tp_check / _write_trade）：它们逐字执行 SEMANTICS §2–§3 的
  算术，滑点以「当根的 slip_bar[t]」传入，所以逐根价差不需要改动这些函数。
- 本文件的主循环是新写的，增加：陈旧 K 线跳过、挂单只在当日有效、隔夜融券、日终平仓、末尾强平取最后真实 K 线。
- vx/kernel.py 与 vx/sweep.py 一字未改。测试 tests/test_us_kernel_equiv.py 证明：关闭全部美股特性时，
  本内核与加密货币内核逐位相同。

输入中的逐根数组（长度 n）：
  real     bool：该根含真实成交（False = filled，陈旧价，不在其上做任何撮合动作）
  sess     int64：交易日序号
  rcount   int64：截至该根（含）的真实 K 线累计数（挂单有效期按真实 K 线计）
  eod      bool：日终平仓的那一根（flat_at_close；关闭时全 False）
  noentry  bool：禁止新开仓的根（最后 N 分钟、日终平仓根）
  slip_bar float64：该根的半价差（比例，吃单每边）
  lastreal int：最后一根真实 K 线的下标（末尾强平与最后一根进场规则用）
"""
import math

import numpy as np
from numba import njit

from vx._layout import C_BE_OFF, C_BE_R, C_TIME_MINR, C_TIME_N, C_TRAIL_MULT, C_TRAIL_START, TP_ABS, \
    TP_DIST, TP_NONE, TP_R, E_CLOSE, E_NEXT_OPEN, E_LIMIT, R_SL, R_BE, R_TRAIL, R_TP, R_TIME, R_SIG, R_END, \
    T_NCOL, S_NSTAT, C_NCFG, R_LVL, LVL_OFF, LVL_TOUCH, LVL_CLOSE
from vx.kernel import (PS_LVL_PEND, _lvl_at, _lvl_tighten, _lvl_accum, _lvl_crossed)
from vx.kernel import (PS_NS, PS_SIDE, PS_QTY, PS_ENTRY_REF, PS_ENTRY_FILL, PS_DIST, PS_SL0, PS_TP0, PS_CUR_SL,
                       PS_CUR_TP, PS_SRC, PS_HH, PS_LL, PS_BE_ON, PS_PARTIAL_DONE, PS_PT, PS_PT_ON, PS_FEE_IN,
                       PS_FEE_OUT, PS_GROSS, PS_GROSS_MID, PS_FUND, PS_ENTRY_BAR, PS_SIG_BAR, PS_MAKER,
                       PS_EXIT_FILL, _seg, _open_pos, _stop_tp_check, _write_trade)
from vx.kernel import trade_stats as _trade_stats_crypto
from vx.us.layout import (R_EOD, S_N_EOD, I_ENTRIES, I_BE_MOVES, I_TRAIL_MOVES, I_BAD_ORDERS, I_ORD_PLACED, I_ORD_FILLED, I_ORD_EXPIRED,
                          I_ORD_REPLACED, I_FUNDING_CHARGES, I_TIME_EXITS, I_SIG_EXITS, I_END_CLOSED,
                          I_OPEN_AT_END, I_BLK_WARM, I_BLK_INPOS, I_BLK_EXIT_BAR, I_BLK_LAST_BAR, I_BORROW_CHARGES,
                          I_EOD_EXITS, I_FILLED_DEFER, I_BLK_NOENTRY, I_ORD_EXPIRED_SESSION, I_NINFO_US,
                          INFO_NAMES_US)


@njit(cache=True, nogil=True)
def trade_stats_us(trades, nt, stats):
    """与 vx.kernel.trade_stats 相同，另把日终平仓计入 stats[S_N_EOD]。stats 长度 S_NSTAT_US。"""
    _trade_stats_crypto(trades, nt, stats)
    for i in range(nt):
        if int(trades[i, 11]) == R_EOD:       # 11 = T_REASON
            stats[S_N_EOD] += 1.0


@njit(cache=True, nogil=True)
def run_one_us(O, H, L, C, sig, px, sl, tp, atr, xl, xs, real, sess, rcount, eod, noentry, slip_bar,
               borrow, lastreal, entry_mode, ttl, sl_abs, tp_mode, use_x, slip_limit, warm, end_flat,
               cfg, trades, info):
    """不带结构位的旧接口：等价于 run_one_us_lvl(..., lvl_mode=LVL_OFF)。"""
    return run_one_us_lvl(O, H, L, C, sig, px, sl, tp, atr, xl, xs, real, sess, rcount, eod, noentry, slip_bar,
                          borrow, lastreal, entry_mode, ttl, sl_abs, tp_mode, use_x, slip_limit, warm, end_flat,
                          cfg, np.zeros(1, np.float64), np.zeros(1, np.float64), np.zeros(1, np.int64),
                          np.zeros(1, np.int64), np.zeros(1, np.bool_), LVL_OFF, trades, info)


@njit(cache=True, nogil=True)
def run_one_us_lvl(O, H, L, C, sig, px, sl, tp, atr, xl, xs, real, sess, rcount, eod, noentry, slip_bar,
                   borrow, lastreal, entry_mode, ttl, sl_abs, tp_mode, use_x, slip_limit, warm, end_flat,
                   cfg, lvl_l, lvl_s, lsn_l, lsn_s, lchk, lvl_mode, trades, info):
    """美股逐根撮合。返回成交笔数 nt。trades: float64[cap, T_NCOL]；info: int64[I_NINFO_US]（调用方清零）。
    结构位同 vx.kernel.run_one_lvl；陈旧 K 线上：touch 模式照常收紧止损（下一根真实 K 线起生效），
    close 模式照常累计 lvl_eff，若该根 lchk 为真则把收盘检查顺延到下一根真实 K 线（SEMANTICS §7.2）。"""
    n = O.shape[0]
    ps = np.zeros(PS_NS)
    has_pos = False
    has_ord = False
    ord_side = 0
    ord_px = np.nan
    ord_sig = -1
    ord_sess = -1
    ord_exp = -1               # 挂单最后有效的真实 K 线序号（rcount 口径）
    exit_bar = -1
    pos_sess = -1
    nt = 0

    trail_on = math.isfinite(cfg[C_TRAIL_START])
    time_on = math.isfinite(cfg[C_TIME_N])
    be_on_cfg = math.isfinite(cfg[C_BE_R])

    for t in range(n):
        # ---------------- 0. 陈旧 K 线：不做任何撮合动作（挂单与触发顺延到下一根真实 K 线）
        if not real[t]:
            if has_pos or has_ord:
                info[I_FILLED_DEFER] += 1
            if has_pos and lvl_mode != LVL_OFF:
                v = _lvl_at(ps, t, lvl_l, lvl_s, lsn_l, lsn_s)
                if lvl_mode == LVL_TOUCH:
                    _lvl_tighten(ps, v)
                else:
                    _lvl_accum(ps, v)
                    if lchk[t]:
                        ps[PS_LVL_PEND] = 1.0
            continue

        o = O[t]
        h = H[t]
        l = L[t]
        c = C[t]

        if (not has_pos) and (not has_ord) and sig[t] == 0:
            continue

        # ---------------- 0b. 挂单有效期：美股挂单只在「生效交易日」内有效；另受 ttl 约束（按真实 K 线计）。
        # 生效交易日 = 挂单之后第一根真实 K 线所在的交易日（ord_sess 在那时才确定，见步骤 G）。
        # 因此收盘后下的单（如 1D 信号、或盘中最后一根信号）从下一交易日的第一根真实 K 线起生效。
        if has_ord:
            if ord_sess < 0:
                ord_sess = sess[t]
            if sess[t] != ord_sess:
                has_ord = False
                info[I_ORD_EXPIRED] += 1
                info[I_ORD_EXPIRED_SESSION] += 1
            elif rcount[t] > ord_exp:
                has_ord = False
                info[I_ORD_EXPIRED] += 1

        # ---------------- A. 隔夜融券（只对空头；每跨过一个交易日计一次，按当日开盘价计）
        if has_pos:
            if sess[t] != pos_sess:
                if ps[PS_SIDE] < 0.0 and borrow > 0.0:
                    ps[PS_FUND] += borrow * ps[PS_QTY] * o
                    info[I_BORROW_CHARGES] += 1
                pos_sess = sess[t]

        # ---------------- B. 已有仓位的盘中止损 / 分批 / 止盈（吃单滑点用当根 slip_bar[t]）
        if has_pos:
            nt, ex = _stop_tp_check(ps, trades, nt, info, t, o, h, l, cfg, 0.0, slip_bar[t], False, False)
            if ex:
                has_pos = False
                exit_bar = t

        # ---------------- C. 挂单成交（只在真实 K 线上）
        if has_ord:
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
            else:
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
                               0.0, 0.0, slip_bar[t], slip_limit)
                if ok == 0:
                    info[I_BAD_ORDERS] += 1
                else:
                    info[I_ENTRIES] += 1
                    has_pos = True
                    pos_sess = sess[t]
                    if entry_mode == E_LIMIT:
                        nt, ex = _stop_tp_check(ps, trades, nt, info, t, o, h, l, cfg, 0.0, slip_bar[t], True, True)
                    else:
                        nt, ex = _stop_tp_check(ps, trades, nt, info, t, o, h, l, cfg, 0.0, slip_bar[t], True, False)
                    if ex:
                        has_pos = False
                        exit_bar = t

        # ---------------- D. 时间止损（收盘）
        if has_pos and time_on and (float(t) - ps[PS_ENTRY_BAR]) >= cfg[C_TIME_N]:
            unreal = ps[PS_SIDE] * (c - ps[PS_ENTRY_FILL]) / ps[PS_DIST]
            if unreal < cfg[C_TIME_MINR]:
                _seg(ps, c, ps[PS_QTY], 0.0, slip_bar[t])
                nt = _write_trade(trades, nt, ps, t, R_TIME, False)
                has_pos = False
                exit_bar = t
                info[I_TIME_EXITS] += 1

        # ---------------- E. 信号平仓（收盘）
        if has_pos and use_x:
            if (ps[PS_SIDE] > 0.0 and xl[t]) or (ps[PS_SIDE] < 0.0 and xs[t]):
                _seg(ps, c, ps[PS_QTY], 0.0, slip_bar[t])
                nt = _write_trade(trades, nt, ps, t, R_SIG, False)
                has_pos = False
                exit_bar = t
                info[I_SIG_EXITS] += 1

        # ---------------- L. 结构位收盘离场（close 模式；在日终平仓之前）
        if has_pos and lvl_mode == LVL_CLOSE:
            _lvl_accum(ps, _lvl_at(ps, t, lvl_l, lvl_s, lsn_l, lsn_s))
            do_chk = lchk[t] or ps[PS_LVL_PEND] > 0.5
            ps[PS_LVL_PEND] = 0.0
            if do_chk and _lvl_crossed(ps, c):
                _seg(ps, c, ps[PS_QTY], 0.0, slip_bar[t])
                nt = _write_trade(trades, nt, ps, t, R_LVL, False)
                has_pos = False
                exit_bar = t

        # ---------------- E2. 日终平仓（收盘，取当日最后一根真实 K 线的收盘价）
        if has_pos and eod[t]:
            _seg(ps, c, ps[PS_QTY], 0.0, slip_bar[t])
            nt = _write_trade(trades, nt, ps, t, R_EOD, False)
            has_pos = False
            exit_bar = t
            info[I_EOD_EXITS] += 1

        # ---------------- F. 用已收盘的真实 K 线 t 更新止损（下一根才生效；成交当根不更新）
        if has_pos and ps[PS_ENTRY_BAR] < t:
            side = ps[PS_SIDE]
            ef = ps[PS_ENTRY_FILL]
            dist = ps[PS_DIST]
            if side > 0.0:
                ps[PS_HH] = max(ps[PS_HH], h)
            else:
                ps[PS_LL] = min(ps[PS_LL], l)
            if be_on_cfg and ps[PS_BE_ON] < 0.5:
                thr = ef + side * cfg[C_BE_R] * dist
                if (side > 0.0 and h >= thr) or (side < 0.0 and l <= thr):
                    ps[PS_BE_ON] = 1.0
                    lvl = ef * (1.0 + side * cfg[C_BE_OFF])
                    if (lvl - ps[PS_CUR_SL]) * side > 0.0:
                        ps[PS_CUR_SL] = lvl
                        ps[PS_SRC] = R_BE
                        info[I_BE_MOVES] += 1
            if trail_on:
                a = atr[t]
                if math.isfinite(a) and a > 0.0:
                    if side > 0.0:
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
            elif noentry[t]:
                info[I_BLK_NOENTRY] += 1
            elif end_flat and t == lastreal:
                info[I_BLK_LAST_BAR] += 1
            else:
                d = int(s_sig)
                if entry_mode == E_CLOSE:
                    ok = _open_pos(ps, d, t, t, c, False, sl, tp, sl_abs, tp_mode, cfg,
                                   0.0, 0.0, slip_bar[t], slip_limit)
                    if ok == 0:
                        info[I_BAD_ORDERS] += 1
                    else:
                        info[I_ENTRIES] += 1
                        has_pos = True
                        pos_sess = sess[t]
                else:
                    valid = False
                    pxv = np.nan
                    if entry_mode == E_NEXT_OPEN:
                        valid = True
                    elif entry_mode == E_LIMIT:
                        pxv = px[t]
                        if math.isfinite(pxv):
                            if d > 0:
                                valid = pxv < c
                            else:
                                valid = pxv > c
                    else:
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
                        ord_sess = -1          # 在挂单之后的第一根真实 K 线（步骤 0b）时确定生效交易日
                        if entry_mode == E_NEXT_OPEN:
                            ord_exp = rcount[t] + 1
                        else:
                            ord_exp = rcount[t] + ttl
                        info[I_ORD_PLACED] += 1

    # ---------------- 末尾：仍持仓 → 在最后一根真实 K 线的收盘强平（end_flat）
    if has_pos:
        if end_flat:
            lr = lastreal
            _seg(ps, C[lr], ps[PS_QTY], 0.0, slip_bar[lr])
            nt = _write_trade(trades, nt, ps, lr, R_END, False)
            info[I_END_CLOSED] += 1
            has_pos = False
        else:
            info[I_OPEN_AT_END] = 1
    return nt


def simulate_us(bars_arrays, sig, *, sl, cfg, px=None, tp=None, atr=None, xl=None, xs=None,
                entry_mode="close", ttl=1, sl_abs=False, tp_mode="R", slip_limit=0.0, warm=0, end_flat=True,
                flat_at_close=False, noentry=None, borrow=0.0, lvl_long=None, lvl_short=None,
                lvl_since_long=None, lvl_since_short=None, lvl_check=None, lvl_mode=None):
    """普通 Python 包装（测试与参考用）。bars_arrays：dict，含 ts,O,H,L,C,real,sess,eod,slip_bar（rcount 与 lastreal
    在这里推导）。返回 (trades[:nt] 拷贝, info dict)。"""
    from vx.kernel import make_cfg, _check_1d, _TP_MODE_CODES, lvl_inputs
    from vx._layout import ENTRY_MODES
    from vx.us.layout import INFO_NAMES_US as _N
    O = np.asarray(bars_arrays["O"], dtype=np.float64)
    n = O.shape[0]
    H = np.asarray(bars_arrays["H"], dtype=np.float64)
    L = np.asarray(bars_arrays["L"], dtype=np.float64)
    C = np.asarray(bars_arrays["C"], dtype=np.float64)
    real = np.asarray(bars_arrays["real"], dtype=np.bool_)
    sess = np.asarray(bars_arrays["sess"], dtype=np.int64)
    slip_bar = np.asarray(bars_arrays["slip_bar"], dtype=np.float64)
    rcount = np.cumsum(real).astype(np.int64)
    idx = np.flatnonzero(real)
    lastreal = int(idx[-1]) if idx.size else -1
    eod = np.zeros(n, dtype=np.bool_)
    if flat_at_close and idx.size:
        # 每个交易日的最后一根真实 K 线
        s = sess[idx]
        last = np.append(s[1:] != s[:-1], True)
        eod[idx[last]] = True
    ne = np.zeros(n, dtype=np.bool_) if noentry is None else np.asarray(noentry, dtype=np.bool_)
    if eod.any():
        ne = ne | eod
    sig = np.ascontiguousarray(sig, dtype=np.int8)
    emode = ENTRY_MODES[entry_mode]
    tmode = _TP_MODE_CODES[tp_mode]
    sl = np.ascontiguousarray(sl, dtype=np.float64)
    cfg_v = cfg if isinstance(cfg, np.ndarray) else make_cfg(**cfg)
    cfg_v = np.ascontiguousarray(cfg_v, dtype=np.float64)
    tp = np.zeros(1) if tp is None else np.ascontiguousarray(tp, dtype=np.float64)
    px = np.zeros(1) if px is None else np.ascontiguousarray(px, dtype=np.float64)
    atr = np.zeros(1) if atr is None else np.ascontiguousarray(atr, dtype=np.float64)
    use_x = xl is not None
    xl_a = np.zeros(1, dtype=np.bool_) if xl is None else np.ascontiguousarray(xl, dtype=np.bool_)
    xs_a = np.zeros(1, dtype=np.bool_) if xs is None else np.ascontiguousarray(xs, dtype=np.bool_)
    lv = lvl_inputs(n, lvl_long, lvl_short, lvl_since_long, lvl_since_short, lvl_check, lvl_mode)
    trades = np.zeros((int(np.count_nonzero(sig)) + 1, T_NCOL), dtype=np.float64)
    info = np.zeros(I_NINFO_US, dtype=np.int64)
    nt = run_one_us_lvl(O, H, L, C, sig, px, sl, tp, atr, xl_a, xs_a, real, sess, rcount, eod, ne, slip_bar,
                        float(borrow), int(lastreal), np.int64(emode), np.int64(ttl), bool(sl_abs), np.int64(tmode),
                        bool(use_x), float(slip_limit), np.int64(warm), bool(end_flat), cfg_v,
                        lv[0], lv[1], lv[2], lv[3], lv[4], np.int64(lv[5]), trades, info)
    return trades[:nt].copy(), {_N[i]: int(info[i]) for i in range(I_NINFO_US)}

