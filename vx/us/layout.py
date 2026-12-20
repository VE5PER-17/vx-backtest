"""美股撮合的常量：在 vx._layout（加密货币）之上追加，绝不修改 vx._layout 本身。

新增（只追加，不改变已有下标的含义）：
- R_EOD：日终平仓（flat_at_close），原因代码 7。
- S_N_EOD：统计向量第 23 列（S_NSTAT 为 23，美股统计向量 S_NSTAT_US = 24）。
- I_*：美股计数器（追加在 20 个加密货币计数器之后）。
"""
from vx._layout import (  # noqa: F401  （re-export：撮合与统计共用的常量）
    T_NCOL, TRADE_COLS, T_SIDE, T_SIG_BAR, T_ENTRY_BAR, T_EXIT_BAR, T_ENTRY_REF, T_ENTRY_FILL, T_EXIT_FILL,
    T_DIST, T_SL0, T_TP0, T_STOP_AT_EXIT, T_REASON, T_GAP, T_PARTIAL, T_MAKER, T_GROSS_MID, T_SLIP, T_FEE,
    T_FUNDING, T_NET, T_R, T_RET_BP,
    R_SL, R_BE, R_TRAIL, R_TP, R_TIME, R_SIG, R_END, R_LVL,
    E_CLOSE, E_NEXT_OPEN, E_LIMIT, E_STOP, ENTRY_MODES,
    TP_NONE, TP_R, TP_DIST, TP_ABS,
    C_NCFG, CFG_NAMES,
    I_ENTRIES, I_BOTH_STOP_FIRST, I_GAP_FILLS, I_PARTIAL, I_BE_MOVES, I_TRAIL_MOVES, I_TIME_EXITS,
    I_SIG_EXITS, I_END_CLOSED, I_OPEN_AT_END, I_BLK_WARM, I_BLK_INPOS, I_BLK_EXIT_BAR, I_BLK_LAST_BAR,
    I_BAD_ORDERS, I_ORD_PLACED, I_ORD_FILLED, I_ORD_EXPIRED, I_ORD_REPLACED, I_FUNDING_CHARGES,
    S_N, S_N_LONG, S_N_SHORT, S_WINS, S_SUM_R, S_SUM_R2, S_SUM_POS_R, S_SUM_NEG_R,
    S_SUM_RET_BP, S_SUM_GROSS_BP, S_SUM_SLIP_BP, S_SUM_FEE_BP, S_SUM_FUND_BP, S_SUM_BARS,
    S_N_SL, S_N_BE, S_N_TRAIL, S_N_TP, S_N_TIME, S_N_SIG, S_N_END, S_MAX_CONSEC_LOSS, S_MAKER,
    S_NSTAT,
)

R_EOD = 7
REASONS_US = ("SL", "BE", "TRAIL", "TP", "TIME", "SIG", "END", "EOD", "LVL")       # 8 = R_LVL（结构位）
REASONS_CN_US = ("止损", "保本止损", "移动止损", "止盈", "时间止损", "信号平仓", "段末强平", "日终平仓", "结构位离场")

S_N_EOD = 23
S_NSTAT_US = 24

I_BORROW_CHARGES = 20      # 隔夜融券计费次数（空头跨交易日）
I_EOD_EXITS = 21           # 日终平仓笔数
I_FILLED_DEFER = 22        # 陈旧 K 线（filled）上被跳过的「挂单 / 持仓触发检查」次数
I_BLK_NOENTRY = 23         # 进场被时段规则拦下（最后 N 分钟、日终平仓那根）
I_ORD_EXPIRED_SESSION = 24  # 挂单因跨交易日过期（美股挂单只在当日有效）
I_NINFO_US = 25
INFO_NAMES_US = ("entries", "both_stop_first", "gap_fills", "partial_taken", "be_moves", "trail_moves",
                 "time_exits", "sig_exits", "end_closed", "open_at_end", "blocked_warmup", "blocked_in_position",
                 "blocked_exit_bar", "blocked_last_bar", "bad_orders", "orders_placed", "orders_filled",
                 "orders_expired", "orders_replaced", "funding_charges",
                 "borrow_charges", "eod_exits", "filled_defer", "blocked_noentry", "orders_expired_session")
assert len(INFO_NAMES_US) == I_NINFO_US
