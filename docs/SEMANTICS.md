# vx 撮合语义（唯一权威定义）

`kernel.py`（numba）和 `tests/pyref.py`（独立的纯 Python 实现）都必须**逐条**按这份文档实现。两者输出不一致 = 至少一个有 bug。常量见 `_layout.py`。

## 0. 基本约定

- `ts[t]` = 第 t 根 K 线的**开盘时间**，毫秒，UTC。第 t 根覆盖 `[ts[t], ts[t]+tf)`。
- 所有决策在第 t 根**收盘时**做，只能用 `0..t` 的数据。这一点由上层的前视检测保证，内核不检查。
- 一次只持一笔仓位；空仓时最多一张未成交委托。
- 记账按 **1 个币** 的数量（`qty` 初始 = 1.0，分批止盈后变小）。仓位大小、复利权益都在事后由 R 序列推出，不进内核。所以成交序列与资金量无关。
- 多头 `side = +1`，空头 `side = -1`。

## 1. 输入

长度为 n 的数组（float64，除非另注）：

| 名称 | 含义 |
|---|---|
| `ts` int64, `O H L C` | K 线 |
| `sig` int8 | 第 t 根收盘时的进场意图：+1 / −1 / 0 |
| `px` | LIMIT / STOP 模式的委托价（第 t 根收盘时确定）；其他模式不读 |
| `sl` | `sl_abs=False`：止损**距离**的基数（> 0），实际距离 `dist = cfg[C_SL_MULT] * sl[t]`；`sl_abs=True`：止损**价格** |
| `tp` | `tp_mode=TP_DIST`：止盈距离；`TP_ABS`：止盈价格；其他模式不读 |
| `atr` | 只给移动止损用 |
| `xl`, `xs` bool | 第 t 根收盘时的平多 / 平空信号（`use_x=False` 时不读） |
| `rate` | 资金费率：`rate[t] != 0` 表示在 `ts[t]` 这一刻有一次结算，费率为该值 |
| `lvl_l`, `lvl_s` | 结构位（可选）：持多 / 持空时的候选止损位，NaN = 该根没有（`lvl_mode = LVL_OFF` 时不读） |
| `lsn_l`, `lsn_s` int64 | 结构位的确认根下标（策略自己的 K 线下标）；要求有位的根 `lsn[t] <= t` |
| `lchk` bool | 只在 `lvl_mode = LVL_CLOSE` 时读：第 t 根是否做收盘检查（策略未给 = 全 True） |

标量：`entry_mode`（E_*）、`ttl`（委托有效 bar 数，≥ 1）、`sl_abs`、`tp_mode`（TP_*）、`use_x`、`fee_taker`、`fee_maker`、`slip`（吃单每边滑点比例）、`slip_limit`（限价成交滑点比例，默认 0）、`warm`（第一根允许做进场决策的 bar 下标）、`end_flat`、`legacy_funding`，以及出场配置向量 `cfg`（长度 `C_NCFG`，NaN = 该功能关闭）、结构位模式 `lvl_mode`（`LVL_OFF` / `LVL_TOUCH` / `LVL_CLOSE`）。

## 2. 开仓（把一次成交变成仓位）

给定：方向 `side`、信号 bar `s`、成交 bar `e`、参考价 `ref`、是否限价成交 `maker`。

```
slip_e = slip_limit if maker else slip
fee_e  = fee_maker  if maker else fee_taker
fill   = ref * (1 + side * slip_e)
if sl_abs:  sl0 = sl[s];  dist = side * (fill - sl0)
else:       dist = cfg[C_SL_MULT] * sl[s];  sl0 = fill - side * dist
```

**合法性检查**（任一不满足 → 这张委托作废，`info[I_BAD_ORDERS] += 1`，不开仓）：
`dist` 有限且 > 0；`TP_ABS` 时 `tp[s]` 若有限则必须 `side * (tp[s] - fill) > 0`；`TP_DIST` 时 `tp[s]` 若有限则必须 > 0。

```
tp0 = NaN
TP_R    : 若 cfg[C_TP_R] 有限 → tp0 = fill + side * cfg[C_TP_R] * dist
TP_DIST : 若 tp[s] 有限      → tp0 = fill + side * tp[s]
TP_ABS  : 若 tp[s] 有限      → tp0 = tp[s]
pt = fill + side * cfg[C_PT_R] * dist      （仅当 cfg[C_PT_FRAC] 有限；否则 pt 关闭）
```

仓位状态：`qty=1.0`、`fee_in = fee_e * fill`、`fee_out=0`、`gross=0`、`gross_mid=0`、`fund=0`、`cur_sl=sl0`、`cur_tp=tp0`、`src=R_SL`、`hh=-inf`、`ll=+inf`、`be_on=False`、`partial_done=False`、`lvl_eff = -side * inf`（多 −inf，空 +inf）。`info[I_ENTRIES] += 1`。

## 3. 平掉一段（数量 q，参考价 mid）

```
fill_x     = mid * (1 - side * slip)             # 所有平仓都是吃单
gross     += side * q * (fill_x - entry_fill)
gross_mid += side * q * (mid    - entry_ref)
fee_out   += fee_taker * q * fill_x
```

整笔结束时写一行成交记录：
```
net  = gross - fee_in - fee_out - fund
SLIP = gross_mid - gross          FEE = fee_in + fee_out          FUNDING = fund
R    = net / dist                 RET_BP = net / entry_fill * 1e4
STOP_AT_EXIT = cur_sl             EXIT_FILL = 最后一段的 fill_x
```

## 4. 每根 K 线的处理顺序（t = 0 .. n−1）

记 `o,h,l,c = O[t],H[t],L[t],C[t]`。`exit_bar` 记录最近一次平仓所在 bar（初始 −1）。

### A. 资金费
若有持仓且 `rate[t] != 0`：
- 例外：`entry_mode == E_CLOSE` 且 `legacy_funding == False` 且 `t == entry_bar + 1` → **不收**（仓位是在 `ts[t]` 这一刻才开的，结算时并不持有）。
- 否则 `cost = side * rate[t] * qty * o`；`fund += cost`；`info[I_FUNDING_CHARGES] += 1`。

（多头在费率为正时付钱。A 步发生在本 bar 的任何成交之前，所以本 bar 内才成交的仓位不会在本 bar 被收费。）

### B. 已有仓位的盘中止损 / 分批 / 止盈
条件：有持仓（仓位一定是之前的 bar 开的）。

```
多头: hit_sl = l <= cur_sl;  hit_tp = cur_tp 有限 且 h >= cur_tp;  hit_pt = pt 开启 且 h >= pt
空头: hit_sl = h >= cur_sl;  hit_tp = cur_tp 有限 且 l <= cur_tp;  hit_pt = pt 开启 且 l <= pt
```
- `hit_sl`：若同时 `hit_tp or hit_pt` → `info[I_BOTH_STOP_FIRST] += 1`。`mid = min(o, cur_sl)`（多）/ `max(o, cur_sl)`（空）；`gap = (mid != cur_sl)`，gap 则 `info[I_GAP_FILLS] += 1`。平掉全部剩余数量，原因 = `src`。`exit_bar = t`。
- 否则：
  - `hit_pt`：`q = qty * cfg[C_PT_FRAC]`；`mid = max(o, pt)`（多）/ `min(o, pt)`（空）；`mid != pt` 则 `info[I_GAP_FILLS] += 1`；平掉 q；`qty -= q`；pt 关闭；`partial_done = True`；`info[I_PARTIAL] += 1`。
  - `hit_tp`：`mid = max(o, cur_tp)`（多）/ `min(o, cur_tp)`（空）；`gap = (mid != cur_tp)`，gap 则计数；平掉全部剩余，原因 `R_TP`。`exit_bar = t`。

### C. 未成交委托（只有空仓时才可能存在）
若有委托：
- `t > ord_expire` → 撤单，`info[I_ORD_EXPIRED] += 1`。
- 否则判断成交（`P = ord_px`，`d = ord_side`）：
  - `E_NEXT_OPEN`：必成交，`ref = o`，`maker=False`。
  - `E_LIMIT`：多 `l < P` / 空 `h > P`（**必须穿过**，碰到不算）→ `ref = P`，`maker=True`。
  - `E_STOP`：多 `h >= P` / 空 `l <= P` → `ref = max(o, P)`（多）/ `min(o, P)`（空），`maker=False`。
- 成交 → `info[I_ORD_FILLED] += 1`，委托消失，按第 2 节开仓（`e = t`，`s = ord_sig_bar`）。合法性不过则作废。开仓成功后做**成交当根检查**：
  - `E_LIMIT`：只查止损。多 `l <= cur_sl` / 空 `h >= cur_sl` → 在 `mid = cur_sl` 全部平掉（原因 `R_SL`，`gap=False`），`exit_bar = t`。理由：价格是先穿过限价再到止损的，这笔亏损是确定的。止盈和分批在成交当根**不检查**（不知道发生在成交之前还是之后，按保守处理）。
  - `E_STOP`、`E_NEXT_OPEN`：做一次完整的 B 步逻辑，但 `mid` 直接取触发价（不做 `min/max(o, ·)` 跳空处理，`gap=False`）。同时碰到止损和止盈/分批 → 算止损并计 `I_BOTH_STOP_FIRST`。

### D. 时间止损（收盘）
条件：有持仓、`cfg[C_TIME_N]` 有限、`t - entry_bar >= cfg[C_TIME_N]`。
`unreal = side * (c - entry_fill) / dist`；若 `unreal < cfg[C_TIME_MINR]` → 在 `mid = c` 全部平掉，原因 `R_TIME`，`info[I_TIME_EXITS] += 1`，`exit_bar = t`。

### E. 信号平仓（收盘）
条件：有持仓、`use_x`、（多头且 `xl[t]`）或（空头且 `xs[t]`）→ 在 `mid = c` 全部平掉，原因 `R_SIG`，`info[I_SIG_EXITS] += 1`，`exit_bar = t`。

### L. 结构位收盘离场（收盘；仅 `lvl_mode == LVL_CLOSE`）
条件：有持仓。先累计：`v = lvl_valid(t)`（见下）有限时，多 `lvl_eff = max(lvl_eff, v)`，空 `lvl_eff = min(lvl_eff, v)`（**每根都累计**，不管 `lchk[t]`）。
再检查：若 `lchk[t]` 且（多 `c < lvl_eff` / 空 `c > lvl_eff`）→ 在 `mid = c` 全部平掉（吃单，同 D/E 的成本口径），原因 `R_LVL`，`exit_bar = t`。不计数器。
盘中的初始止损 / 保本 / 移动止损（B 步）照常独立工作。

`lvl_valid(t)`（L 与 F3 共用）：多头取 `(v, k) = (lvl_l[t], lsn_l[t])`，空头取 `(lvl_s[t], lsn_s[t])`；
`v` 非 NaN **且** `k > entry_bar`（严格晚于成交根）**且** `k <= t` → 返回 `v`，否则无效。
因此成交当根及之前确认的位（包括向前填充、确认根在成交之前的位）永远不算数；成交当根 L 不可能触发。

### F. 用已收盘的第 t 根更新止损（下一根才生效）
条件：有持仓，且 `entry_bar < t`（**成交当根不更新**：当根的高低点有一部分发生在成交之前）。

```
多头: hh = max(hh, h)        空头: ll = min(ll, l)
保本: 若 cfg[C_BE_R] 有限 且 not be_on:
        thr = entry_fill + side * cfg[C_BE_R] * dist
        若 (多 且 h >= thr) 或 (空 且 l <= thr):
            be_on = True
            lvl = entry_fill * (1 + side * cfg[C_BE_OFF])
            若 (lvl - cur_sl) * side > 0:  cur_sl = lvl; src = R_BE; info[I_BE_MOVES] += 1
移动: 若 cfg[C_TRAIL_START] 有限 且 atr[t] 有限 且 atr[t] > 0:
        多: 若 hh >= entry_fill + cfg[C_TRAIL_START] * dist:
               cand = hh - cfg[C_TRAIL_MULT] * atr[t];  若 cand > cur_sl: cur_sl = cand; src = R_TRAIL; info[I_TRAIL_MOVES] += 1
        空: 若 ll <= entry_fill - cfg[C_TRAIL_START] * dist:
               cand = ll + cfg[C_TRAIL_MULT] * atr[t];  若 cand < cur_sl: cur_sl = cand; src = R_TRAIL; info[I_TRAIL_MOVES] += 1
```
F3. 结构位（仅 `lvl_mode == LVL_TOUCH`，在保本、移动止损之后）：
```
v = lvl_valid(t)
多: 若 v 有限 且 v > cur_sl:  cur_sl = v; src = R_LVL
空: 若 v 有限 且 v < cur_sl:  cur_sl = v; src = R_LVL
```
（不计数器。）之后按 B 步在下一根盘中检查：跳空穿过 → 开盘价成交，与普通止损同一套优先级、滑点、手续费；平仓原因取 `src`，所以被结构位收紧后又被移动止损抬得更高时原因是 `R_TRAIL`。位若在当前价格的另一侧（多头位高于下一根开盘），下一根按开盘价跳空离场。

止损只会收紧，不会放宽。

### G. 进场决策（收盘）
若 `sig[t] != 0`，按顺序判断，命中第一条就停：
1. `t < warm` → `info[I_BLK_WARM] += 1`
2. 有持仓 → `info[I_BLK_INPOS] += 1`
3. `exit_bar == t` → `info[I_BLK_EXIT_BAR] += 1`（平仓那根不开新仓、不挂新单）
4. `end_flat` 且 `t == n-1` → `info[I_BLK_LAST_BAR] += 1`
5. 否则 `d = sig[t]`：
   - `E_CLOSE`：先查 `sl[t]`（`sl_abs=False` 时要求 `cfg[C_SL_MULT]*sl[t]` 有限且 > 0），按第 2 节以 `ref = c`、`e = s = t`、`maker=False` 开仓。
   - 其他模式：委托价合法性 —— `E_LIMIT` 要求 `px[t]` 有限且在市价的被动一侧（多 `px[t] < c`，空 `px[t] > c`）；`E_STOP` 要求在突破一侧（多 `px[t] > c`，空 `px[t] < c`）；`E_NEXT_OPEN` 不需要价格。不合法 → `info[I_BAD_ORDERS] += 1`，不挂单（已有的旧委托保留）。合法 → 若已有委托则替换并 `info[I_ORD_REPLACED] += 1`；挂新委托：`ord_side = d`、`ord_px = px[t]`、`ord_sig_bar = t`、`ord_expire = t + ttl`（`E_NEXT_OPEN` 固定 `t + 1`）；`info[I_ORD_PLACED] += 1`。

注意：G 步用的 `exit_bar == t` 包含本 bar 内 B/C/D/E/L 任何一步造成的平仓。

每根的完整顺序：A → B → C → D → E → L → F（含 F3）→ G。

## 5. 数据结束时

- 仍有持仓：`end_flat=True` → 在 `mid = C[n-1]` 全部平掉，原因 `R_END`，`info[I_END_CLOSED] += 1`（`exit_bar = n-1`）；`end_flat=False` → 不记成交，`info[I_OPEN_AT_END] = 1`。
- 未成交委托直接丢弃。

## 5b. 澄清（独立实现时提出的歧义，统一按下面处理）

1. §4.G 第 4 条（`end_flat` 且最后一根）对**所有**进场方式都生效。
2. `tp_mode == TP_NONE`：`tp0 = NaN`，不做止盈合法性检查。
3. 「pt 开启」= `cfg[C_PT_FRAC]` 有限 **且** `cfg[C_PT_R]` 有限；分批成交后关闭。
4. 委托成交但 §2 合法性不过：`I_ORD_FILLED` 和 `I_BAD_ORDERS` 各 +1，不开仓。
5. `E_CLOSE` 进场时止损非法（§2 不过）：`I_BAD_ORDERS += 1`，不开仓。
6. D（时间止损）和 E（信号平仓）在成交当根同样适用；F 在成交当根不做。
7. 保本：只要触发条件满足就置 `be_on = True`，即使保本位不优于现有止损（此时不移动、不计数），之后不再检查。
8. 同一根分批 + 止盈：两个触发条件都在分批之前判断；先按当前 `qty` 分批，再对剩余数量止盈。成交当根（STOP / NEXT_OPEN）的分批：`mid = pt`，不计跳空，计 `I_PARTIAL`。
9. 分批不改 `exit_bar`；`T_GAP` 只反映最后一段。
10. `ts` 不参与撮合；资金费时点只由 `rate[t] != 0` 决定。
11. 结构位（Intent 的 `lvl_long / lvl_short / lvl_since(_long/_short) / lvl_mode / lvl_check`，`vx/intent.py`）：
    - `lvl_mode` 关闭时与旧行为逐位相同（基准研究的结果、逐笔成交、top.csv 逐字节相同）。
    - 平仓原因 `R_LVL = 8`（7 留给美股 `R_EOD`）。统计向量没有新增列：`R_LVL` 不计入任何 `S_N_*`，所以 `frac_*` 之和可能 < 1；
      报告里另有按基线逐笔成交统计的「平仓原因」表。
    - 高周期结构位：策略只在高周期收盘那根给出位（或向前填充并给出确认根），内核不需要特殊处理；
      「只在 15m 收盘才检查」用 `lvl_check`（close 模式），touch 模式忽略 `lvl_check`。
    - 审计：`NormIntent.fields()` 输出 `lvl_long / lvl_short`、`lvl_age_long / lvl_age_short`（= t − 确认根，无位为 −1；
      年龄与窗口起点无关，所以截断 / 平移重算可以直接比较）、`lvl_check`。前视审计的加密点还会抽取「结构位新出现 / 变化」的根。

## 6. （本节编号保留：原为与旧引擎的对应关系，已移出开源文档）

## 7. 美股（market="us"）语义

本节只写与第 0–6 节不同的部分；其余（开仓、平仓、止损/止盈/保本/移动止损的数学、资金费口径）沿用上文。
实现：`vx/us/kernel.py`（美股内核，独立于 `vx/kernel.py`；关闭美股新功能时与加密货币内核逐笔相等，见测试 `test_us_kernel_equals_crypto_kernel_with_features_off`）。

### 7.1 时间与会话
- 所有 `ts` 为 UTC 的 K 线开始时刻。交易日、开盘（9:30 ET）与收盘（16:00 ET，半日市 13:00）按 America/New_York 确定，自动处理夏令时。
- 分桶锚定当日 9:30 ET；桶永不跨交易日；最后一个桶可以短于周期，收盘时刻 = min(桶理论结束, 当日收盘)。
- `real`（真实 K 线）= 桶内至少有一根非陈旧分钟。陈旧桶（`real = False`）只用于指标，不用于撮合。

### 7.2 陈旧 K 线（filled = 1）
- 陈旧分钟的价格是补出来的（o = h = l = c = 上一根收盘，v = 0）。撮合在陈旧 K 线上不做任何动作：不进场、不触发止损、止盈、保本、移动止损、分批、时间止损，也不执行信号平仓。
- 挂单与触发顺延到下一根真实 K 线评估；若该真实 K 线的开盘已穿过止损，按开盘价成交（跳空）。
- 挂单有效期：美股挂单只在「生效交易日」内有效（会话变化即过期，计入 `I_ORD_EXPIRED_SESSION`），另受 `ttl` 约束（按真实 K 线计数）。生效交易日见 §7.3。
- 计数：陈旧 K 线上「有持仓或有挂单」的每次跳过计入 `I_FILLED_DEFER`。
- 结构位例外（§4.L / F3）：陈旧 K 线上若有持仓，仍登记该根的有效结构位——touch 模式照常收紧止损（下一根真实 K 线起生效）；
  close 模式照常累计 `lvl_eff`，若 `lchk[t]` 为真则把收盘检查顺延到下一根真实 K 线（在那一根按其收盘检查，不管那一根的 `lchk`）。
  理由：结构位是策略输出，可能恰好在停牌（陈旧）那根确认，丢掉会让位永久失效。
- 美股每根顺序：0（陈旧处理）→ 0b → A（融券）→ B → C → D → E → L（结构位收盘离场）→ E2（日终平仓）→ F（含 F3）→ G。
- 指标（`ctx.*`）可以看到陈旧 K 线（文档化的选择）；执行层的信号掩码在陈旧 K 线上把信号置 0。

### 7.3 日终与段末
- `flat_at_close=True`（默认）：每个交易日最后一根真实 K 线收盘平仓，原因码 `R_EOD`（7）；出场时刻为该真实 K 线的收盘，即使当日后面还有陈旧分钟。
- `no_entry_last_min = N`：收盘前 N 分钟（按真实分钟数）禁止进场；日终平仓那根也禁止进场。
- `end_flat=True`：数据末尾（阶段终点）在最后一根真实 K 线收盘平仓，原因码 `R_END`。
- 挂单的生效交易日（修复后）：挂单在信号根之后的第一根真实 K 线开始生效，该根所在交易日即挂单的生效交易日（`ord_sess` 在那一根确定，不是信号根的交易日）。之后会话变化或超过 `ttl` 即过期。因此收盘后下的单（日线信号；盘中最后一根信号且 `flat_at_close=False`）从下一交易日的第一根真实 K 线起生效。
  - 盘中非最后一根的信号：生效交易日 = 信号根的交易日，与修复前相同。
  - `E_NEXT_OPEN`：成交根 = 信号根之后的第一根真实 K 线（可以是下一交易日的第一根，以其开盘价成交）；陈旧 K 线顺延。
  - `flat_at_close=True`：每根都是所在交易日的日终，信号根若是当日最后一根真实 K 线则被日终规则拦下（`noentry`），因此盘中 flat 研究的行为不变。
  - `timeframe="1D"` 必须设 `flat_at_close=False`（否则所有进场都被日终规则拦下，研究对象构造时报错）。
  - 测试：`test_1d_next_open_fills_at_next_session_open`、`test_1d_limit_fills_during_next_day_only`、`test_intraday_last_bar_limit_carries_to_next_morning_then_expires_at_day_end`、`test_intraday_last_bar_next_open_fills_next_morning_open`、`test_next_open_skips_stale_bars_at_next_session_start`、`test_flat_at_close_last_bar_entry_still_blocked_and_intraday_unchanged`、`test_sweep_memo_next_open_matches_kernel_across_sessions`。

### 7.4 融券
- 空头跨交易日持有时，每个新交易日开盘计一次融券费：`fund += borrow_daily × 数量 × 当日开盘价`（价格单位，按 1 单位计）。`borrow_daily = 年化 / 252`。计数 `I_BORROW_CHARGES`。

### 7.5 成本（美股）
- 数值全部来自项目 vx.yaml 的 `us.costs`（只读）。
- 平台费 = `min(max(per_share × 股数, min_per_order), max_pct_of_value × 成交金额)`，每单，买卖两侧。
- 清算费 = `max(clearing_per_share × 股数, clearing_min)`，每单，买卖两侧。
- 监管费（仅卖出侧，空头进场也计作卖出）：SEC = `sec_fee_rate × 成交金额`；FINRA TAF = `min(taf_per_share × 股数, taf_max)`；CAT = `cat_fee_per_share × 股数`。
- 股数与金额都用原始（未调整）价格：原始价格 = 调整价格 × `raw_factor`。
- 价差：吃单（市价、止损、止盈）每边 `half_spread_bp / 1e4`；限价成交不付价差（maker）。查表：精确（币 × 月），否则同月同分档中位数，否则同月全体中位数（计数，见报告）。

### 7.6 股票池与分档
- 股票池按月：`rank ≤ N`（默认 1500）的币才能产生信号（执行掩码）；排名来自 `clean/universe_monthly.parquet`（按上月数据，已在数据层完成时点化）。
- 分档：`1-100`、`101-500`、`501-1500`、`其他`（rank > 1500，默认 N 时为空）。统计按进场 K 线所在的时点排名归档。

### 7.7 仓位模拟（只用于仓位层，不改变参数网格统计）
- 输入：逐笔成交（进场时刻 = 进场 K 线收盘（`E_CLOSE`）或开盘（其他进场），出场时刻 = 出场 K 线收盘）。
- 固定比例风险：股数 = floor(权益 × 比例 / 止损距离（原始价格））；固定名义：股数 = floor(权益 × 比例 / 进场价（原始））。
- 同一时刻的逐笔按（进场时刻，rank，币序号）排序；只有出场时刻不晚于当前进场的仓位释放占用。
- 买力：权益 ≥ 25k 时日内 4×、否则 2×；隔夜 2×（按已占用名义金额）。
- PDT（权益 < 25k）：滚动 5 个交易日内，日内交易（开平同一交易日）不超过 3 次，超过则跳过并计数。
- 权益按已实现盈亏计，不做逐日盯市。

### 7.8 高周期（htf）可见性（修复后）

- 高周期桶的收盘 = 日线：当日日程收盘（日历 `close_utc`）；盘中 htf：min(桶理论结束, 当日日程收盘)。桶收盘只由日历决定，不依赖已加载的 K 线（截断数据时未收盘的桶不可见）。
- 可见规则不变：高周期桶的收盘 ≤ 本周期 K 的收盘才可见。日线桶在当日最后一根 K 线（其收盘即日程收盘）起可见，盘中任何一根都看不到当日日线桶（一次性核对，未写入测试）。

## 8. 美股组合（截面）与截面特征

### 8.1 组合研究 `vx.PortfolioStudy`（`vx/us/portfolio.py`）

- 策略只输出目标权重 `weights(panel, p)`；只在调仓时刻（`rebalance` 规则）取值，其余行忽略。
- 调仓时刻的目标股数 = 符号 × floor(|权重 × 收盘权益| / 收盘原始价)。权益按收盘估值（已实现现金 + 持仓 × 收盘原始价）。
- 挂单：`next_open`（下一根开盘）、`next_bar_close`（下一根收盘）、`same_close_plus_k_bars`（第 k 根收盘）。挂单只在真实 K 线上成交；陈旧 K 线顺延（计数 `fill_defers`）。同一目标的挂单保留原到期时刻；目标改变则作废旧挂单（计数 `superseded`）。期末仍未成交的挂单计数 `fill_pending_end`。
- 价格：成交与股数用 `raw_o` / `raw_c`（= 调整价 × raw_factor）。分红：隔夜时按 tr_factor 比值 × 前收盘原始价 × 股数计入现金。拆股：隔夜时股数乘 rf_prev / rf_t（价值守恒）。
- 退市或数据结束：持仓按最后真实收盘平仓（计数 `delist_closes`）。
- 融券：空头在交易日切换时按前收盘原始价 × 股数 × 年化 / `borrow_days` 计费。
- 佣金：`CostModel.order_fee(|dq|, 成交原始价, sell=dq<0)["total"]`，整数股。价差：每笔成交 |dq| × 成交价 × 当月当币半价差（回退 = 分档中位数）。
- 会计恒等式：期末权益 − 初始权益 = Σ价格盈亏 + Σ分红 − Σ融券 − Σ佣金 − Σ价差（报告中的残差必须接近 0）。
- 校验：未知代码报错；数据里存在但当时不在股票池的代码权重置零并计数（`out_of_universe`）；NaN 置零（`nan_to_zero`）；毛敞口超过 `gross_cap` 时缩放（`gross_scaled`）；`long_short=False` 时负权重报错。
- 前视审计：在 `audit_cuts` 个调仓时刻截断面板，重新调用 `weights`，截断点之前的权重必须逐元素一致；不一致则 strict 模式报错、warn 模式报警。
- 锁：`run(phase)` 先经 `check_access`，非 dev 段无授权则在读数据前抛出 `PhaseLocked`。审计只在 dev 段的面板上运行。

### 8.2 截面特征 `ctx.xs(name)`（`vx/us/xs.py`，`vx/us/ctx.py`）

- 特征在 PIT 面板上计算：`feat(panel, p) -> DataFrame(时刻 × 币)`。
- 对齐规则：bar i 取「收盘时刻 ≤ bar 开盘时刻」的最新面板行。因此日线特征在 D 日收盘后，从 D+1 开盘起可见；盘中 K 线不会看到同日尚未收盘的面板行。
- 截断审计：`USBars.window()` 对特征源调用 `truncated(cut)`，在截断面板上重算特征，于是面板层面的前视可被捕获。

### 8.3 每币研究的仓位口径（`sizing_on`、`sizing_topk`）

- `"base"`：只对基线参数跑仓位网格。`"topk"`（默认）：基线 + 合并 mean R 最高的 `sizing_topk` 个（去重）信号×出场配置，每个入选配置跑完整仓位网格。
- 仓位网格默认：权益 × 风险 × 最大持仓 × PDT；权益 ≥ 25k 时 PDT 维度不适用（折叠为一个）。
