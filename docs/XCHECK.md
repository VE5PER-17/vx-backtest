# 与 vectorbt 的交叉对账

vx 有两份独立实现：numba 内核 `vx/kernel.py` 和纯 Python 参考实现 `tests/pyref.py`，两者按 [SEMANTICS.md](SEMANTICS.md)
逐条对账。但两份实现可能对同一条规则理解错得一样。所以另外拿第三方引擎 [vectorbt](https://github.com/polakowo/vectorbt)
做一次独立对照。

测试：`tests/xcheck/test_vs_vectorbt.py`（需要 vectorbt；没装则自动跳过，不进 CI）。

```bash
pip install vectorbt pytest
python -m pytest tests/xcheck -q
```

## 对齐的子集

| 项目 | vx | vectorbt 设置 |
|---|---|---|
| 进场 | `entry_mode="next_open"`：信号根收盘下单，下一根开盘成交 | 进场信号放在 vx 的成交根，`price=open` |
| 止损 / 止盈 | 止损距离 = 成交价 × 2%，止盈 = 2R | `sl_stop=0.02`、`tp_stop=0.04`、`stop_entry_price="fillprice"` |
| 止损成交方式 | 市价单：付滑点；跳空穿过时按开盘价 | `stop_exit_price="stopmarket"` |
| 手续费 / 滑点 | 每边 `fee_taker × 成交价`；成交价 × (1 ± slip) | `fees`、`slippage` 相同 |
| 不覆盖 | 资金费、分批止盈、移动止损、保本、限价 / 突破进场、结构位 | — |

测试用 vx 真实开出的进场根作为 vectorbt 的进场信号，然后逐笔比较出场根、进出场成交价、扣费后收益（相对误差 1e-8）。
测试矩阵：4 组随机行情（含 5% / 20% 的根带跳空、多空混合）× 2 组成本（无成本；吃单 0.06% + 滑点 2bp）。

## 结果（vectorbt 1.2.2，2026-12）

除下面两类已知差异外，**所有笔的出场根、成交价、扣费后收益完全一致**（8/8 组参数通过）。

## 已知且有意的差异

**1. 开盘进场那一根是否检查止损 / 止盈。**
vx 在开盘成交后，同一根 K 线里就检查止损和止盈（[SEMANTICS.md](SEMANTICS.md) §4.C：止损单随进场一起挂上，
这一根剩下的价格都发生在成交之后）。vectorbt 从下一根才开始检查。所以 vx 在成交当根就出场的那些笔，vectorbt 会多拿至少一根。
在测试行情里（1H、止损 2%），这类笔占 6%–18%。vectorbt 在这种情况下偏乐观。

连带效应：vectorbt 还在持仓的时候，vx 的下一次进场在 vectorbt 里会被忽略（测试里 8 组中有 2 组各出现 1 笔）。

**2. vectorbt 默认把止损当限价单。**
vectorbt 的默认值 `stop_exit_price="stoplimit"` 按止损价原价成交，不付滑点；vx 把止损当市价单，要付滑点。
对账时把 vectorbt 设成 `stopmarket` 后一致。用 vectorbt 做研究时要留意这个默认值：它会少算止损的滑点。

**3. 进场拦截规则（测试不比较）。**
vx 在平仓那一根不接受新信号（§4.G 第 3 条），也不在数据最后一根开新仓；vectorbt 没有这两条限制。
所以直接把同一组信号喂给两边时，笔数可能不同。这是规则选择，不是实现错误。

## 从 vectorbt 迁移

| vectorbt | vx |
|---|---|
| `Portfolio.from_signals(close, entries, exits, sl_stop=, tp_stop=)` | `signals(ctx, p)` 返回 `vx.Intent(long=, short=, exit_long=, stop_dist=)`，出场用 `vx.Exits(sl_mult=, tp_R=)` |
| `vbt.IndicatorFactory` + 参数广播 | `Study(grid=dict(...))`：信号参数网格；`Exits` 的每个参数给 list 就是出场网格 |
| `pf.stats()` | 报告（Markdown + HTML）：按币、按年、网格、随机对照、DSR、滚动前推、MAE/MFE |
| `price=close`（默认，信号当根收盘成交） | `entry="close"`（同样在信号根收盘成交）或 `entry="next_open"` |
| `sl_stop=0.02`（百分比） | `stop_dist=0.02 * ctx.c`（价格距离），或 `stop=` 给绝对价 |
| `sl_trail=True` | `Exits(trail=(start_R, atr_mult))`，需要给 `atr` |
| `cash_sharing=True` | `Result.portfolio(risk=, max_pos=, leverage=)` 或 `Study(portfolio=dict(...))` |
| 自己避免前视 | 引擎用截断重算审计前视，不通过就在撮合前中止 |
