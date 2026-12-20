# 美股模块

美股模块的研究写法和加密货币一样（`signals(ctx, p)` 返回 `vx.Intent`），但撮合、成本、股票池、仓位规则按美股处理：

- **时点股票池**：每月按上月流动性排名取前 N 只，用的是当时已经可得的数据，包含后来退市的股票。
- **交易日历**：按交易日撮合，处理半日市。可选日终强制平仓、收盘前若干分钟禁止进场。
- **陈旧 K 线**：没有成交的分钟由补格生成。指标可以看到它，但撮合不会在它上面成交。
- **成本**：按整数股计佣金（每股费、每单最低、上限）、监管费（SEC、FINRA TAF、CAT，只在卖出侧收）、实测半价差（只有吃单付）、隔夜空头借券费。
- **仓位网格**：权益 × 单笔风险 × 最大持仓 × PDT 规则，输出最终权益、CAGR、MDD 和各项成本金额。

数据格式见 [US_DATA.md](US_DATA.md)。

## 1. 先跑示例（合成数据）

```bash
python examples/us_orb_demo.py --no-write          # 每股研究：开盘区间突破，5 分钟
python examples/us_xs_momentum_demo.py --no-write  # 截面组合：周频 4 周动量
```

示例会在系统临时目录生成一份合成数据（`vx.us.fixture.make_fixture`），结构与真实清洗产物一致。合成数据有分红、拆股、退市和只有日线的股票，但价格是随机游走，跑出的数字没有意义。

## 2. 配置

在 `vx.yaml` 里加：

```yaml
us:
  splits: config/us_splits.yaml     # 切分，按美东交易日归属
  costs: config/us_costs.yaml       # 佣金、监管费、价差、借券
  data_root: data/us                # clean/ 的上级目录
```

也可以用环境变量 `VX_US_DATA=<clean 的上级目录>`，或在研究里传 `root=...`，来覆盖 `data_root`。模板见 `vx/templates/us_*.yaml`。

## 3. 写一个每股研究

1. 先写假设（`hypothesis`）：谁被迫交易、为什么、预期方向。写在看数据之前。
2. 选周期 `timeframe`（如 `"5m"`、`"15m"`、`"1H"`、`"1D"`）和股票池大小 `universe`（默认 1500，按月排名）。
3. 写 `signals(ctx, p)`。`ctx` 除了通用的 `o/h/l/c`、`atr` 等，还有：
   - `ctx.bars_since_open()`：当日第几根，开盘为 0。
   - `ctx.day_open`：每天第一根的布尔标记；`ctx.td`：所属交易日。
   - `ctx.session_open()`、`ctx.session_vwap()`。
   - `ctx.prev_session_high()` / `low()` / `close()`。
   - `ctx.htf("1H")`：高周期视图，只看已收盘的桶，桶收盘按交易日历计。
   - `ctx.real`：标出真实 K 线。
   - `ctx.xs(name)`：截面特征，见 §5。
4. 出场必须用 `vx.us.exits.Exits`，不能用加密货币的 `vx.Exits`。它多两个参数：`flat_at_close=True`（日终平仓）和 `no_entry_last_min=15`（收盘前 15 分钟不进场）。
5. 构造研究：

```python
import vx
from vx.us.exits import Exits

study = vx.Study(
    market="us", name="my_orb", signals=signals, hypothesis="……",
    timeframe="5m", universe=1500, symbols=None,          # symbols=None：按时点股票池自动选
    grid=dict(k=[3, 6]), base=dict(k=6),
    exits=Exits(sl_mult=1.0, tp_R=[2.0, None], flat_at_close=True, no_entry_last_min=15),
    entry="close",
)
```

6. `study.run("dev", audit="strict")`。审计先在前 `audit_symbols` 只股票上做前视和预热检查，通过后才逐股扫描。报告写到 `dir/reports/`，结果写到 `dir/results/`，实验记录追加到 `dir/experiments.jsonl`。
7. `val` 每个研究只跑一次；`ref` / `fwd` 锁死，规则与加密货币相同。

### 美股 Study 参数

| 参数 | 含义 | 默认 |
|---|---|---|
| `timeframe`（或 `tf`） | 周期 | 必填 |
| `universe` | 股票池：每月排名前 N | 1500 |
| `symbols` | 指定股票；`None` = 按股票池 | `None` |
| `grid` / `base` / `exits` / `base_exit` / `entry` / `ttl` | 同加密货币 | |
| `costs_path` / `root` | 覆盖成本文件 / 数据根目录 | 取 vx.yaml |
| `warm` / `trade_start` / `end_flat` / `on_conflict` / `min_trades` / `summary` | 同加密货币 | |
| `sizing_grid` | 仓位网格 `{"equity": [...], "risk": [...], "max_pos": [...], "pdt": [...]}` | 权益 2k/10k/30k/100k × 风险 0.25%/0.5%/1%/2% × 持仓 1/5/20 × PDT 开 |
| `sizing_on` / `sizing_topk` | 对哪些配置跑仓位：`"base"` 只跑基线；`"topk"` 跑基线加合并 mean R 最高的 k 个 | `"topk"`, 5 |
| `bp` | 买力倍数（隔夜、日内、PDT 账户） | `(4.0, 2.0, 2.0)` |
| `borrow_days` | 借券费按年化 / 该天数逐日计 | 252 |
| `audit_symbols` | 审计覆盖的股票数 | 见代码 |
| `features` / `features_tf` | 截面特征（§5） | 无 / `"1D"` |

权益 ≥ 25k 时 PDT 规则不适用，该维度会折叠成一项。

## 4. 截面组合研究：`vx.PortfolioStudy`

```python
study = vx.PortfolioStudy(
    name="xs_mom", hypothesis="……", weights=weights,
    grid=dict(lb=[4, 8]), base=dict(lb=4),
    panel_tf="1D", rebalance="W-FRI close", fill="next_open",
    universe=1500, long_short=True, gross_cap=2.0,
    sizing_grid={"equity": [10_000, 100_000]},
)
```

- `weights(panel, p)` 返回 DataFrame（时刻 × 股票，有符号，表示占权益的比例）。只有调仓时刻的行会被使用；缺少调仓时刻的行会直接报错。
- 校验规则：
  - 不在数据目录里的代码报错，防止拼写错误。
  - 当时不在股票池里的代码，权重置零并计数。
  - NaN 置零并计数。
  - `long_short=False` 时出现负权重报错。
  - 毛敞口超过 `gross_cap` 时按比例缩放并计数。
- 成交方式：`next_open`（下一根开盘）、`next_bar_close`（下一根收盘）、`same_close_plus_k_bars`（第 `fill_k` 根收盘）。挂单只在真实 K 线上成交。目标仓位变了，旧挂单作废，计入 `superseded`。
- 成本：
  - 佣金按每个权益水平分别计算，所以能看到小账户的最低佣金效应。
  - 价差按 月 × 股票 的半价差计。
  - 借券按前收盘市值计。
  - 分红经总回报因子计入，拆股经原始价因子调整股数。
  - 退市或数据结束时按最后一个真实收盘价平仓。
- 会计恒等式：期末权益 − 初始权益 = 价格盈亏 + 分红 − 借券 − 佣金 − 价差。残差写进报告。
- 前视审计：把面板截断到若干个调仓时刻，重新调用 `weights`，截断点之前的权重必须逐元素相同。

## 5. 截面特征 `ctx.xs(name)`

```python
study = vx.Study(market="us", ..., features={"mom20": lambda panel, p: panel["c"].pct_change(20)}, features_tf="1D")
# signals 里：m = ctx.xs("mom20")
```

可见规则：面板某一行的值，只对开盘时刻不早于该行收盘时刻的 K 线可见。日线特征在 D 日收盘后，从 D+1 开盘起可见。

前视审计会把特征源截断到窗口末端，然后在截断后的面板上重算特征，所以面板层面的前视也会被抓到，例如用整段均值做标准化。

## 6. 默认选择与没有把握的地方

1. 借券费率 0.25% 是占位值。隔夜空头按年化 / 252 逐个交易日计。
2. 监管费只计卖出侧（做空开仓也算卖出）。
3. 平台费：`min(max(每股费 × 股数, 每单最低), 上限比例 × 成交额)`，上限优先。
4. 佣金按原始价格（未拆股调整）× 整数股计算。价差只作用于吃单，限价成交不付价差。
5. 价差缺数据时：先用同月、同流动性分档的中位数，再退到同月全体的中位数。
6. 日终平仓发生在当日最后一根真实 K 线收盘。
7. 仓位模拟用已实现权益，不逐日盯市；PDT 在进场时判断。
8. 合成日历的节假日规则是近似的，只用于测试和示例。
9. 组合研究的 CAGR 按 交易日数 / 252 年化。
10. 未检查：全美股 × 全期日线面板的运行时间和内存。面板是 时刻 × 股票 的矩阵，请先在小范围试。
