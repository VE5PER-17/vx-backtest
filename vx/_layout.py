"""vx 内核与上层共用的常量：成交记录列、平仓原因、进场方式、出场配置向量、计数器、统计向量。

这里是唯一的定义处。kernel.py / pyref.py / stats.py / run.py 都从这里导入，不许各写一份。
语义见同目录 SEMANTICS.md。
"""

# ---------------------------------------------------------------- 成交记录矩阵（float64，每笔一行）
(T_SIDE,          # +1 多 / -1 空
 T_SIG_BAR,       # 产生信号的 bar 下标（决策在该 bar 收盘）
 T_ENTRY_BAR,     # 成交的 bar 下标（CLOSE 模式 = 信号 bar；其余模式 > 信号 bar）
 T_EXIT_BAR,      # 最后一段平仓所在 bar 下标
 T_ENTRY_REF,     # 进场参考价（未加滑点）
 T_ENTRY_FILL,    # 进场成交价（含滑点）
 T_EXIT_FILL,     # 最后一段平仓成交价（含滑点）
 T_DIST,          # 1R 的价格距离（> 0）
 T_SL0,           # 初始止损价
 T_TP0,           # 初始止盈价（没有则 NaN）
 T_STOP_AT_EXIT,  # 平仓时的止损价（可能已被保本/移动止损抬高）
 T_REASON,        # 平仓原因代码，见 R_*
 T_GAP,           # 1 = 该笔最后一段是跳空成交（按开盘价）
 T_PARTIAL,       # 1 = 发生过分批止盈
 T_MAKER,         # 1 = 限价单进场（maker 费率）
 T_GROSS_MID,     # 不含滑点、不含费用的毛盈亏（每 1 单位币）
 T_SLIP,          # 滑点成本（>= 0）
 T_FEE,           # 手续费合计（进 + 出）
 T_FUNDING,       # 资金费合计（正 = 付出）
 T_NET,           # 净盈亏 = GROSS_MID - SLIP - FEE - FUNDING
 T_R,             # NET / DIST
 T_RET_BP,        # NET / ENTRY_FILL * 1e4
 ) = range(22)
T_NCOL = 22
TRADE_COLS = ("side", "sig_bar", "entry_bar", "exit_bar", "entry_ref", "entry_fill", "exit_fill", "dist",
              "sl0", "tp0", "stop_at_exit", "reason", "gap", "partial", "maker", "gross_mid", "slip", "fee",
              "funding", "net", "R", "ret_bp")
assert len(TRADE_COLS) == T_NCOL

# ---------------------------------------------------------------- 平仓原因
R_SL, R_BE, R_TRAIL, R_TP, R_TIME, R_SIG, R_END = range(7)
# 7 = 美股日终平仓 R_EOD（定义在 vx/us/layout.py）；8 = 结构位止损 / 结构位收盘离场（Intent 的 lvl_*，见 SEMANTICS §4.F3 / §4.L）
R_LVL = 8
REASONS = ("SL", "BE", "TRAIL", "TP", "TIME", "SIG", "END", "EOD", "LVL")
REASONS_CN = ("止损", "保本止损", "移动止损", "止盈", "时间止损", "信号平仓", "段末强平", "日终平仓", "结构位离场")

# ---------------------------------------------------------------- 结构位模式（Intent 的 lvl_mode）
LVL_OFF, LVL_TOUCH, LVL_CLOSE = range(3)
LVL_MODES = {"touch": LVL_TOUCH, "close": LVL_CLOSE}

# ---------------------------------------------------------------- 进场方式
E_CLOSE, E_NEXT_OPEN, E_LIMIT, E_STOP = range(4)
ENTRY_MODES = {"close": E_CLOSE, "next_open": E_NEXT_OPEN, "limit": E_LIMIT, "stop": E_STOP}

# ---------------------------------------------------------------- 止盈方式（tp_mode）
TP_NONE, TP_R, TP_DIST, TP_ABS = range(4)

# ---------------------------------------------------------------- 出场配置向量 cfg（float64，NaN = 该功能关闭）
(C_SL_MULT,       # 止损距离乘数：dist = C_SL_MULT * sl[t]（仅 sl_abs=False 时使用；sl_abs=True 时忽略）
 C_TP_R,          # tp_mode=TP_R 时：止盈 = 成交价 ± C_TP_R * dist；NaN = 不设止盈
 C_BE_R,          # 浮盈触及 C_BE_R * dist 后，止损移到 成交价 * (1 ± C_BE_OFF)；NaN = 关闭
 C_BE_OFF,        # 保本偏移（占成交价的比例，>= 0）
 C_TRAIL_START,   # 入场后最高价（空头为最低价）达到 C_TRAIL_START * dist 后启动移动止损；NaN = 关闭
 C_TRAIL_MULT,    # 移动止损 = 入场后最高价 - C_TRAIL_MULT * atr[t]（空头镜像）
 C_TIME_N,        # 持仓 bar 数 >= C_TIME_N 时在收盘检查时间止损；NaN = 关闭
 C_TIME_MINR,     # 时间止损条件：浮动 R < C_TIME_MINR 才平；+inf = 无条件
 C_PT_FRAC,       # 分批止盈比例（0~1）；NaN = 关闭
 C_PT_R,          # 分批止盈价位 = 成交价 ± C_PT_R * dist
 ) = range(10)
C_NCFG = 10
CFG_NAMES = ("sl_mult", "tp_R", "be_R", "be_off", "trail_start", "trail_mult", "time_n", "time_minR",
             "pt_frac", "pt_R")
assert len(CFG_NAMES) == C_NCFG

# ---------------------------------------------------------------- 计数器 info（int64 向量）
(I_ENTRIES,           # 实际开仓笔数（含期末未平的那笔）
 I_BOTH_STOP_FIRST,   # 同一根 K 线同时碰到止损和止盈/分批 → 按止损算
 I_GAP_FILLS,         # 跳空成交次数（按开盘价）
 I_PARTIAL,           # 分批止盈次数
 I_BE_MOVES,          # 止损移到保本的次数
 I_TRAIL_MOVES,       # 移动止损上移次数
 I_TIME_EXITS,
 I_SIG_EXITS,
 I_END_CLOSED,        # 段末强平笔数（0 或 1）
 I_OPEN_AT_END,       # 期末仍持仓且未强平（end_flat=False 时可能为 1）；这笔不进成交记录
 I_BLK_WARM,          # 预热期内被拦下的信号数
 I_BLK_INPOS,         # 已有持仓被忽略的信号数
 I_BLK_EXIT_BAR,      # 平仓那根 K 线上被忽略的信号数
 I_BLK_LAST_BAR,      # 最后一根 K 线上被忽略的信号数（end_flat=True，所有进场方式）
 I_BAD_ORDERS,        # 非法委托数（止损无效/在错误一侧、限价单在市价错误一侧等）
 I_ORD_PLACED,        # 挂出的委托数（NEXT_OPEN / LIMIT / STOP）
 I_ORD_FILLED,
 I_ORD_EXPIRED,
 I_ORD_REPLACED,      # 被新信号替换的未成交委托数
 I_FUNDING_CHARGES,   # 资金费结算次数
 ) = range(20)
I_NINFO = 20
INFO_NAMES = ("entries", "both_stop_first", "gap_fills", "partial_taken", "be_moves", "trail_moves",
              "time_exits", "sig_exits", "end_closed", "open_at_end", "blocked_warmup", "blocked_in_position",
              "blocked_exit_bar", "blocked_last_bar", "bad_orders", "orders_placed", "orders_filled",
              "orders_expired", "orders_replaced", "funding_charges")
assert len(INFO_NAMES) == I_NINFO

# ---------------------------------------------------------------- 每次运行的统计向量 stats（float64）
(S_N, S_N_LONG, S_N_SHORT, S_WINS,            # WINS = R > 0 的笔数
 S_SUM_R, S_SUM_R2, S_SUM_POS_R, S_SUM_NEG_R,  # SUM_NEG_R <= 0
 S_SUM_RET_BP, S_SUM_GROSS_BP, S_SUM_SLIP_BP, S_SUM_FEE_BP, S_SUM_FUND_BP,   # 各项 / entry_fill * 1e4 的合计
 S_SUM_BARS,                                   # (exit_bar - entry_bar) 合计
 S_N_SL, S_N_BE, S_N_TRAIL, S_N_TP, S_N_TIME, S_N_SIG, S_N_END,
 S_MAX_CONSEC_LOSS,                            # 最长连亏笔数（R <= 0 算亏）
 S_MAKER,                                      # 限价进场笔数
 ) = range(23)
S_NSTAT = 23
STAT_NAMES = ("n", "n_long", "n_short", "wins", "sum_R", "sum_R2", "sum_pos_R", "sum_neg_R", "sum_ret_bp",
              "sum_gross_bp", "sum_slip_bp", "sum_fee_bp", "sum_fund_bp", "sum_bars", "n_sl", "n_be", "n_trail",
              "n_tp", "n_time", "n_sig", "n_end", "max_consec_loss", "n_maker")
assert len(STAT_NAMES) == S_NSTAT
