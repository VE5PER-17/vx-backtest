# vx 教程

本文分五部分：15 分钟上手、核心概念、10 个配方、常见报错、从 vectorbt 迁移。

文中带 `# recipe:` 标记的代码块会被 `tests/test_tutorial.py` 在合成数据项目上逐个运行，所以文档和代码不会脱节。

---

## 1. 15 分钟上手

### 1.1 安装

```bash
git clone https://github.com/VE5PER-17/vx-backtest.git
cd vx-backtest
pip install -e .            # 依赖：numpy、numba、pandas、scipy、pyyaml
```

需要 Python 3.10 及以上。第一次运行时，numba 会编译撮合内核（约 10–20 秒），编译结果会缓存，之后每次启动不到 1 秒。

### 1.2 建一个带合成数据的项目

```bash
python -m vx init ~/vx_demo --demo
cd ~/vx_demo
```

生成的目录结构：

```
vx_demo/
  vx.yaml                 # 项目配置：数据源、切分、成本、仓库位置
  config/
    sources.yaml          # 币 × 周期 → 数据文件和列名
    splits.yaml           # 阶段切分：dev / val / ref / fwd
    costs.yaml            # 成本档
  data/                   # 合成行情（BTC/ETH/SOL/XRP 的 1H、4H、funding，以及 BTC21/ETH21 的 1m）
  studies/demo_donchian/study.py
```

合成数据是几何布朗运动加三段波动率状态，**没有任何可交易的规律**。在它上面跑出的任何结果都应当接近随机，这正好可以用来检查你的流程有没有前视。

### 1.3 跑第一个研究

```bash
python studies/demo_donchian/study.py
```

终端会打印各币的结果表和耗时。研究目录下会多出这些文件：

| 文件 | 内容 |
|---|---|
| `reports/demo_donchian_dev_*.md` | 文字报告：基线、网格、各币、分年、稳健性检查、标记 |
| `reports/demo_donchian_dev_*.html` | 同一份结果的图表版（资金曲线、热力图、随机对照分布、MAE/MFE 等），浏览器直接打开 |
| `results/*_top.csv`、`*.npz` | 全部格子的数值，用于自己做分析 |
| `experiments.jsonl` | 实验记录，只追加。每跑一次记一行，试验次数会累计进 DSR |

其他子命令：

```bash
python studies/demo_donchian/study.py audit            # 只做前视 / 预热审计
python studies/demo_donchian/study.py trades --sym ETH # 基线逐笔写 CSV
python studies/demo_donchian/study.py --no-write       # 不写任何文件
```

### 1.4 换成自己的数据

编辑 `config/sources.yaml`，为每个（币, 周期）登记文件和列名映射（CSV、CSV.gz、parquet 都可以）：

```yaml
sources:
  BTC:
    1H: {path: data/BTC-USDT-SWAP_1H.csv, cols: {ts: ts, o: o, h: h, l: l, c: c, vol: vol, confirm: confirm}}
    funding: {path: data/BTC-USDT-SWAP_funding.csv, cols: {ts: ts, rate: rate}}
```

- `ts` 是 UTC 毫秒时间戳，表示 **K 线开始时刻**。
- 有 `confirm` 列时，只保留 `confirm == 1` 的行（丢掉没走完的 K 线）。
- 没登记的周期由同币更低的周期重采样得到。例如只登记 1m，研究里写 `tf="1H"` 也能跑。
- funding 两列：`ts` 和 `rate`，`rate[t]` 是该次结算的费率。没有 funding 文件时按成本档的 `default_rate` 计，报告里会标注。

第一次加载时，vx 把源文件转成 npy 存进 `store` 目录，之后直接内存映射读取。源文件变了会自动重建。

---

## 2. 核心概念

### 2.1 一个研究 = 一个 `vx.Study`

```python
import vx

def signals(ctx, p):          # ctx：K 线与指标；p：当前这组网格参数
    ...
    return vx.Intent(long=..., short=..., stop_dist=..., atr=...)

study = vx.Study(name="my_study", signals=signals, hypothesis="……", tf="1H", symbols=["BTC", "ETH"],
                 grid=dict(n=[20, 40]), base=dict(n=40), exits=vx.Exits(sl_mult=2.0, tp_R=[2.0, 3.0]))
if __name__ == "__main__":
    vx.main(study)
```

策略函数只描述**每根 K 线收盘时想做什么**，撮合、成本、统计、审计、报告都由引擎负责。撮合的逐条语义见 [SEMANTICS.md](SEMANTICS.md)。

`Study` 的主要参数：

| 参数 | 含义 | 默认 |
|---|---|---|
| `name` | 研究名，小写字母、数字、下划线 | 必填 |
| `hypothesis` | 看数据**之前**写的假设：谁被迫交易、为什么、预期方向 | 必填，至少 10 个字 |
| `summary` | 一句大白话：做什么、什么时候进、什么时候出 | 无 |
| `tf` | 周期：`1m 3m 5m 15m 30m 1H 2H 4H 6H 8H 12H 1D` | 必填 |
| `symbols` | 币列表 | 必填 |
| `grid` / `base` | 信号参数网格 / 基线参数（必须在网格内） | 无 |
| `exits` / `base_exit` | 出场网格 `vx.Exits(...)` / 基线出场：下标，或只写能唯一确定一组配置的字段的 dict | 单一默认出场 |
| `entry` | `close`（收盘吃单）、`next_open`、`limit`、`stop` | `close` |
| `ttl` | 限价 / 突破委托的有效 K 线数 | 1 |
| `costs` | 成本档名字（`costs.yaml` 里的 profile） | `default` |
| `warm` | 额外的预热根数（指标需要的预热会自动登记） | 0 |
| `trade_start` | `"YYYY-MM-DD"`，此前只算指标不交易 | 无 |
| `on_conflict` | 同一根同时出多空信号时：`raise` / `flat` / `long` / `short` | `raise` |
| `min_trades` | 单币少于这个笔数时不参与排名 | 30 |
| `control` | 随机进场对照的抽样次数，0 关闭 | 100 |
| `wf` | dev 段滚动前推：`None` 自动 / `False` 关闭 / `dict(train=24, test=6)`（月） | 自动 |
| `portfolio` | 多币共享资金模拟：`dict(init, risk, max_pos, leverage, mmr)`；不给就不做（事后也能用 `Result.portfolio(...)`） | 不做 |
| `html` | 是否同时写 HTML 报告 | True |

### 2.2 Intent：策略的输出

| 字段 | 含义 |
|---|---|
| `long` / `short` | bool 数组：这根收盘想开多 / 开空。也可以用 `sig`（-1/0/1） |
| `stop_dist` 或 `stop` | 止损：正的距离，或绝对价格（单数组或 `(多头价, 空头价)` 元组） |
| `tp_dist` 或 `tp` | 止盈：距离或绝对价格。都不给时用 `Exits.tp_R`（R 倍数） |
| `price` | `entry="limit"` / `"stop"` 时的委托价 |
| `exit_long` / `exit_short` | 信号平仓 |
| `atr` | 移动止损需要 |
| `lvl_*` | 结构位止损（配方 5） |

所有数组长度必须等于 `ctx.n`。不合法时抛 `IntentError`，报错会写明哪个字段、第一个出错 K 线的 UTC 时间，以及怎么改。

R 的定义：1R = 进场时的止损距离 × `sl_mult`。报告里的 mean R 已扣除成本。

### 2.3 ctx：只能看到已收盘的数据

`ctx.o / h / l / c / vol`，指标 `atr ema sma rma rsi macd bbands kama adx supertrend vwap rolling_max/min/mean/std prev_max/min pivot_high/low shift`，高周期视图 `ctx.htf("4H")`（只暴露已收盘的高周期 K 线）。完整列表见 `vx/ctx.py`。

每个指标会自动登记自己需要的预热根数。预热期内的 K 线不会进场。`kama` 和 `supertrend` 是有路径依赖的递推，登记的预热不保证收敛：预热审计报不一致时，在 `signals` 里用 `ctx.need(更长的根数, "原因")` 加长。

`signals` 会在多个线程里同时对不同币调用，所以不要在函数里读写模块级的可变状态（例如按参数缓存的全局 dict）；需要缓存就用 `ctx` 自带的指标（每个币各自一份）。

### 2.4 阶段与锁

`splits.yaml` 把时间切成四段：

| 阶段 | 用途 | 规则 |
|---|---|---|
| `dev` | 开发：随便试，每次都记进实验记录 | 无限制 |
| `val` | 验证：参数冻结后跑 | **每个研究只能跑一次**，第二次会抛 `PhaseLocked` |
| `ref` | 留出 | 锁死，需要环境变量 `VX_ALLOW_REF=1` 和 `--note "解锁理由"`，解锁记录写进 access log |
| `fwd` | 前向（切分之后的新数据） | 同 `ref` |

加载数据时，每一段只读得到自己时间范围内的 K 线，这一点由数据层保证，不靠自觉。

### 2.5 审计（默认严格）

每次 `dev` 运行都会先做两项审计：

- **前视审计**：把数据截断到若干个时间点，在截断后的数据上重算信号，截断点之前的每个字段必须与全量计算逐位相同。用了未来数据（比如整段均值标准化、`shift(-1)`、居中滚动窗口）都会被抓到，并报出第一处不一致的字段和时间。
- **预热审计**：从不同起点开始计算，预热期之后的值必须一致。抓的是预热根数登记少了的情况。

只想快速看结果时可以 `--audit warn`，但报告会标注。

注意：审计只覆盖 `signals` 用 `ctx` 读到的数据。如果你在策略里自己读外部文件（另一份数据、事件表），它的因果性需要你自己保证。

### 2.6 报告里的标记

| 标记 | 意思 |
|---|---|
| `FEW_TRADES` | 笔数不足 `min_trades` |
| `NOT_BEYOND_RANDOM` | 基线不比随机进场对照的 95% 分位好 |
| `DSR_FAIL` | 按累计试验次数折算后的 Deflated Sharpe < 0.95 |
| `WF_OOS_NEG` | dev 段滚动前推的样本外均值 ≤ 0 |
| `LIQUIDATION` | 组合模拟中按给定杠杆出现爆仓 |

其他标记的说明在报告末尾。

---

## 3. 配方

每个配方都能直接放进 `studies/<名字>/study.py`，末尾加上 `if __name__ == "__main__": vx.main(study)` 即可运行。

### 配方 1：限价回调进场（RSI 超卖）

`entry="limit"`：信号根收盘后挂限价单，`ttl` 根内成交有效。限价成交按挂单费率计，不计滑点（滑点由成本档的 `slip_limit` 决定）。

```python
# recipe: limit_rsi
import vx

def signals(ctx, p):
    atr = ctx.atr(14)
    r = ctx.rsi(p.n)
    return vx.Intent(long=r < p.lo, short=r > 100 - p.lo,
                     price=(ctx.c - p.k * atr, ctx.c + p.k * atr),   # (多头挂单价, 空头挂单价)
                     stop_dist=atr)

study = vx.Study(
    name="recipe_limit_rsi", signals=signals,
    hypothesis="短线超卖后被迫止损的卖单耗尽，挂在下方的限价买单能拿到反弹；预期：限价成交后的毛收益为正。",
    tf="1H", symbols=["BTC", "ETH"],
    grid=dict(n=[7, 14], lo=[20, 30], k=[0.3, 0.6]), base=dict(n=14, lo=30, k=0.3),
    exits=vx.Exits(sl_mult=2.0, tp_R=[1.0, 2.0]),
    entry="limit", ttl=3,
)
```

### 配方 2：突破委托（stop 单）+ 布林带收缩

`entry="stop"`：在 `price` 处挂突破单，价格触及才成交（按吃单计）。跳空越过委托价时按开盘价成交，逐笔记录里 `gap=True`。

```python
# recipe: stop_squeeze
import vx

def signals(ctx, p):
    atr = ctx.atr(14)
    mid, up, lo = ctx.bbands(20, 2.0)
    width = (up - lo) / mid
    squeeze = width < p.k * ctx.rolling_mean(width, 100)
    hi_n = ctx.rolling_max("h", p.n)          # 含当根：下一根才挂单，所以不算前视
    lo_n = ctx.rolling_min("l", p.n)
    return vx.Intent(long=squeeze, short=squeeze, price=(hi_n, lo_n), stop_dist=atr)

study = vx.Study(
    name="recipe_stop_squeeze", signals=signals,
    hypothesis="波动收缩期累积的止损单集中在区间两端，突破时被迫成交推动价格继续走；预期：突破方向毛收益为正。",
    tf="1H", symbols=["BTC", "ETH"],
    grid=dict(n=[10, 20], k=[0.6, 0.8]), base=dict(n=20, k=0.8),
    exits=vx.Exits(sl_mult=[1.5, 2.5], tp_R=[2.0, 3.0]),
    entry="stop", ttl=2,
    on_conflict="flat",       # 同一根多空都想挂时，两边都挂会互相矛盾：这里选择不做
)
```

`on_conflict="flat"` 会让该根两边都不挂。如果想两边都挂、谁先触发算谁，需要拆成两个研究（多、空各一个）。

### 配方 3：信号平仓（均线交叉，不设止盈）

```python
# recipe: signal_exit
import vx

def signals(ctx, p):
    fast, slow = ctx.ema("c", p.f), ctx.ema("c", p.s)
    above = fast > slow
    prev = ctx.shift(above, 1)
    atr = ctx.atr(14)
    return vx.Intent(long=above & ~prev, short=~above & prev,
                     exit_long=~above, exit_short=above,      # 反向交叉时收盘平仓
                     stop_dist=atr)

study = vx.Study(
    name="recipe_signal_exit", signals=signals,
    hypothesis="趋势跟随资金在均线交叉后陆续进场，推动价格沿交叉方向运行；预期：顺交叉方向持有到反向交叉时收益为正。",
    tf="4H", symbols=["BTC", "ETH", "SOL"],
    grid=dict(f=[10, 20], s=[50, 100]), base=dict(f=20, s=100),
    exits=vx.Exits(sl_mult=[3.0, 5.0]),      # tp_R 不给 = 不设止盈
)
```

`ctx.shift(arr, 1)` 对 bool 数组保持 bool，开头补 False。

### 配方 4：出场网格（保本、移动止损、时间止损、分批）

`vx.Exits` 的每个参数都可以写成列表，网格按笛卡尔积展开。下面一共 2 × 2 × 2 × 2 × 2 = 32 组出场。

```python
# recipe: exit_grid
import vx

def signals(ctx, p):
    atr = ctx.atr(14)
    up = ctx.c > ctx.prev_max("h", p.don)
    dn = ctx.c < ctx.prev_min("l", p.don)
    return vx.Intent(long=up, short=dn, stop_dist=atr, atr=atr)   # 用到 trail 时必须给 atr

study = vx.Study(
    name="recipe_exit_grid", signals=signals,
    hypothesis="突破前高会触发空头止损与追涨买单，价格沿突破方向延续；预期：不同出场方式下毛收益都为正。",
    tf="1H", symbols=["BTC", "ETH"],
    grid=dict(don=[20, 50]), base=dict(don=50),
    exits=vx.Exits(
        sl_mult=2.0,
        tp_R=[2.0, None],              # None = 不设止盈
        be_R=[None, 1.0],              # 浮盈到 1R 后止损移到保本
        trail=[None, (1.5, 3.0)],      # 浮盈到 1.5R 后启动 3×ATR 移动止损
        time_stop=[None, (48, 0.5)],   # 持仓 48 根后浮盈不足 0.5R 就平仓；写整数 48 = 无条件
        partial=[None, (0.5, 1.0)],    # 1R 时先平一半
    ),
    base_exit=dict(sl_mult=2.0, tp_R=2.0, be_R=None, trail=None, time_stop=None, partial=None),
)
```

同一根 K 线内，止损、止盈、保本、移动止损的先后顺序是固定的（不利的先算），见 SEMANTICS.md §4。

### 配方 5：结构位止损（摆动低点跟踪）

`lvl_long` / `lvl_short` 给出候选止损位。`lvl_since` 是该位被确认的 K 线下标，只有在本仓位进场之后才确认的位才会生效。这样可以避免「进场前就已经存在的位」被错误地当成跟踪位。

```python
# recipe: structure_stop
import numpy as np
import vx

def signals(ctx, p):
    atr = ctx.atr(14)
    pl, _ = ctx.pivot_low(p.lr, p.lr)       # 对齐在确认时刻（摆动点之后 lr 根），不是前视
    ph, _ = ctx.pivot_high(p.lr, p.lr)
    since = np.arange(ctx.n)                 # 确认时刻 = 当根
    up = ctx.c > ctx.prev_max("h", 50)
    dn = ctx.c < ctx.prev_min("l", 50)
    return vx.Intent(long=up, short=dn, stop_dist=atr,
                     lvl_long=pl, lvl_short=ph, lvl_since=since, lvl_mode=p.mode)

study = vx.Study(
    name="recipe_structure_stop", signals=signals,
    hypothesis="突破后的回调低点代表新的买方防线，跌破说明突破失败；预期：按摆动低点跟踪止损比固定止损保留更多趋势利润。",
    tf="1H", symbols=["BTC", "ETH"],
    grid=dict(lr=[3, 5], mode=["touch", "close"]), base=dict(lr=3, mode="touch"),
    exits=vx.Exits(sl_mult=2.0),
)
```

`touch`：下一根起把盘中止损收紧到该位。`close`：收盘越过该位才离场，按收盘价吃单。

### 配方 6：高周期过滤与多指标组合

```python
# recipe: htf_filter
import vx

def signals(ctx, p):
    atr = ctx.atr(14)
    h4 = ctx.htf("4H")
    adx, pdi, mdi = ctx.adx(14)
    _, _, hist = ctx.macd(12, 26, 9)
    trend_up = h4.c > h4.ema(p.ema)
    trend_dn = h4.c < h4.ema(p.ema)
    strong = adx > p.adx
    prev_hist = ctx.shift(hist, 1)
    long = trend_up & strong & (hist > 0) & (prev_hist <= 0)
    short = trend_dn & strong & (hist < 0) & (prev_hist >= 0)
    return vx.Intent(long=long, short=short, stop_dist=atr)

study = vx.Study(
    name="recipe_htf_filter", signals=signals,
    hypothesis="高周期趋势里的短周期动量回正，是回调结束、趋势资金重新进场的时点；预期：顺 4H 趋势的 MACD 翻正后收益为正。",
    tf="1H", symbols=["BTC", "ETH"],
    grid=dict(ema=[50, 100], adx=[20, 25]), base=dict(ema=50, adx=20),
    exits=vx.Exits(sl_mult=2.0, tp_R=[2.0, 3.0]),
)
```

`ctx.htf("4H")` 上的指标在 4H 时间轴上计算，再对齐回 1H：每根 1H 只看到收盘时间不晚于它的最后一根 4H。没走完的 4H 永远看不到。

### 配方 7：调稳健性检查和账户层

```python
# recipe: robustness
import vx

def signals(ctx, p):
    atr = ctx.atr(14)
    return vx.Intent(long=ctx.c > ctx.prev_max("h", p.n), short=ctx.c < ctx.prev_min("l", p.n),
                     stop_dist=atr)

study = vx.Study(
    name="recipe_robustness", signals=signals,
    hypothesis="突破前 N 根高低点会吸引追单，价格沿突破方向延续；预期：突破方向的毛收益为正。",
    tf="1H", symbols=["BTC", "ETH"],
    grid=dict(n=[20, 40, 80]), base=dict(n=40),
    exits=vx.Exits(sl_mult=2.0, tp_R=2.0),
    control=200,                          # 随机进场对照抽 200 次（0 = 关闭）
    wf=dict(train=12, test=3),            # dev 段滚动前推：12 个月选参，接着 3 个月样本外
    portfolio=dict(init=1000, risk=0.01, max_pos=2, leverage=5),
)
```

这些检查都在撮合之后**事后**计算，不改变任何成交结果：

- **随机进场对照**：保留每个月的信号根数，方向按基线全段的做多比例随机抽，止损、止盈、出场完全相同。基线如果不比对照的 95% 分位好，说明收益可能只是「这段时间持仓」的收益。止损、止盈或委托价只在信号根上有值时（包括用 `(多, 空)` 元组给出——元组按信号方向合并，其他根是 NaN），无法给随机根配同样的出场，该币会跳过并写明原因；想要对照，就把这些字段写成每根都有值的数组。
- **DSR**：把实验记录里本研究累计的试验次数都算进去，估计在这么多次尝试里碰巧挑出这个 Sharpe 的概率。月度序列从第一笔成交所在月取到最后一笔所在月，与基线 Sharpe 同口径。
- **滚动前推**：每个窗口只用训练期的数据挑最好的配置（训练期笔数 ≥ `min_trades`），在随后的测试期看它的表现，所有测试期拼起来就是样本外结果。
- **MAE/MFE 与最大安全杠杆**：每笔持仓期间的最大不利 / 有利波动，以及按最大不利波动算出的强平边界杠杆（逐仓，维持保证金率 `mmr` 默认 0.5%；实际杠杆要严格低于它）。
- **组合模拟**：多币共享一个账户，按 `risk`（每笔风险占权益比例）定仓位，`max_pos` 限制同时持仓数，`leverage` 限制名义敞口。

### 配方 8：在 Python 里拿结果

```python
# recipe: result_api
import vx

def signals(ctx, p):
    atr = ctx.atr(14)
    return vx.Intent(long=ctx.c > ctx.prev_max("h", p.n), short=ctx.c < ctx.prev_min("l", p.n),
                     stop_dist=atr)

study = vx.Study(
    name="recipe_result_api", signals=signals,
    hypothesis="突破前 N 根高低点会吸引追单，价格沿突破方向延续；预期：突破方向的毛收益为正。",
    tf="1H", symbols=["BTC", "ETH"],
    grid=dict(n=[20, 40]), base=dict(n=40),
    exits=vx.Exits(sl_mult=2.0, tp_R=[2.0, 3.0]),
    control=0,
)

def use(res):                                      # res = study.run("dev", write=False)
    best = res.top(3)                              # 前 3 个配置：先按平台分（含相邻配置），同分按等权 mean R
    cell = res.cell("ETH", params=dict(n=20), exit=dict(sl_mult=2.0, tp_R=3.0))
    rows = res.trades("BTC")                       # 基线逐笔：时间、成交价、原因、R、净/毛 bp、成本拆分
    pf = res.portfolio(init=1000, risk=0.005, max_pos=2)
    return best, cell, rows, pf
```

`study.run(...)` 返回 `Result`：
- `res.report`：报告用的全部数值（dict）。
- `res.flags`：标记列表。
- `res.extras`：稳健性与账户层结果。
- `res.table()`：终端里打印的那张表。

### 配方 9：1 分钟数据和别名

同一个币可以登记多份数据。例如更长的 1m 历史，用 `cost_as` 指定成本按哪个币计：

```yaml
sources:
  BTC21:
    cost_as: BTC
    1m: {path: data/BTC_1m_2021.csv.gz, cols: {ts: ts_ms, o: o, h: h, l: l, c: c, vol: vol}}
```

```python
# recipe: minute_alias
import vx

def signals(ctx, p):
    atr = ctx.atr(60)
    h1 = ctx.htf("1H")
    up = (ctx.c > ctx.prev_max("h", p.n)) & (h1.c > h1.ema(24))
    dn = (ctx.c < ctx.prev_min("l", p.n)) & (h1.c < h1.ema(24))
    return vx.Intent(long=up, short=dn, stop_dist=atr)

study = vx.Study(
    name="recipe_minute_alias", signals=signals,
    hypothesis="小时趋势方向上的 15 分钟突破会吸引短线追单；预期：顺小时趋势的突破毛收益为正，但扣成本后可能为负。",
    tf="15m", symbols=["BTC21", "ETH21"],       # 15m 由登记的 1m 重采样
    grid=dict(n=[16, 32]), base=dict(n=32),
    exits=vx.Exits(sl_mult=1.5, tp_R=2.0),
    min_trades=10,
)
```

短周期上成本占 R 的比例很高。报告的成本拆分会列出手续费、滑点、funding 各占多少 bp。

### 配方 10：冻结参数后跑验证段

dev 段做完，先把 `grid` 缩到你要验证的那一组（或少数几组），把 `hypothesis` 和预期写清楚，然后：

```bash
python studies/my_study/study.py val --note "参数冻结：n=40, sl2 tp2；预期 mean R > 0"
```

- `val` 每个研究只能跑一次。再跑会抛 `PhaseLocked`，并告诉你上次运行的时间。确需重跑要加 `--force`，会记入 access log。
- 不要因为 `val` 结果不好就回去改参数、再开一个新名字的研究重跑：实验记录会累计试验次数，但"换名字重跑"这种做法引擎拦不住，只能靠自律。
- `ref`（留出段）需要 `VX_ALLOW_REF=1` 和 `--note`，用于最终确认。每次解锁都写进 access log。

---

## 4. 常见报错

| 报错（大意） | 原因 | 怎么改 |
|---|---|---|
| 找不到 vx.yaml / `ProjectError: … 不存在` | 当前目录及上级都没有项目配置 | `cd` 到项目目录，或设环境变量 `VX_PROJECT=<项目目录>`，或 `python -m vx init` 新建 |
| `币 XXX 没有 1H 数据登记` | sources 里没这个币，或只登记了更高的周期 | 在 sources 里登记该周期或更低的周期 |
| `IntentError: long 长度为 …，必须等于 ctx.n` | 数组长度不等于 `ctx.n` | 所有数组都基于 `ctx` 的数组计算 |
| `IntentError`：信号根上 stop_dist 不是正数 | 指标还在预热（NaN），或距离为 0 | 确认信号只在指标有效时为 True：`long &= np.isfinite(atr)` |
| `IntentError: 多头 long 与空头 short 在同一根 K 线上同时为真` | `on_conflict="raise"`（默认） | 修信号，或明确选 `on_conflict="flat"/"long"/"short"` |
| `LookaheadError: 字段 sig 在 … 不一致` | 信号用到了未来数据 | 看报错里的时间，检查 `shift(-k)`、居中窗口、整段统计量、自己读的外部数据 |
| `WarmupError` | 预热登记不够，例如自己写的递推 | 在 `signals` 里调用 `ctx.need(n, "原因")` |
| `PhaseLocked` | `val` 已跑过，或 `ref/fwd` 没解锁 | 这是设计行为。确认确实需要后，按 §2.4 的规则操作 |
| `ProjectError: … 缺少必填字段` | vx.yaml 缺 `sources/splits/costs/store` |
| `IntentError: uses_tp_R=True … 与 tp / tp_dist 冲突` | `Exits` 里给了 `tp_R`，信号里又给了 `tp/tp_dist` | 二选一 | 对照 `vx/templates/vx.yaml` 补上 |
| numba 首次运行很慢 | 在编译内核 | 只有第一次会慢，之后有缓存 |

---

## 5. 从 vectorbt 迁移

| vectorbt | vx |
|---|---|
| `vbt.Portfolio.from_signals(close, entries, exits, sl_stop=…, tp_stop=…)` | `vx.Intent(long=entries, exit_long=exits, stop_dist=…, tp_dist=…)` + `vx.Study(...)` |
| `sl_stop=0.02`（比例） | `stop_dist=0.02 * ctx.c` |
| `tp_stop=0.04` | `tp_dist=0.04 * ctx.c`，或用 `Exits(tp_R=2.0)` 按 R 倍数 |
| `sl_trail=True` | `Exits(trail=(start_R, k))` + `Intent(atr=…)`：浮盈达到 start_R（> 0）后启动 k×ATR 移动止损（vx 按 ATR 倍数，不按比例） |
| `price=close`（收盘成交） | `entry="close"` |
| 下一根开盘成交 | `entry="next_open"` |
| `fees=0.0006, slippage=0.0002` | 成本档 `fee_taker: 0.0006`、`slip: {default: 0.0002}`，在 `costs.yaml` 里设，研究里只按名字选 |
| `vbt.Param` 参数网格 | `grid=dict(...)` + `Exits(...)` 的列表 |
| `pf.stats()` | 报告 `.md` / `.html`，或 `Result.cell(...)` |
| `pf.trades.records_readable` | `Result.trades(sym)` |

两者撮合差异的逐项对照（以及怎么在 vectorbt 里设置才能得到与 vx 相同的结果）见 [XCHECK.md](XCHECK.md)。

vx 多出来的部分：阶段锁、前视 / 预热审计、实验记录和 DSR、随机对照、funding 成本、按 R 统计。vx 没有的部分：任意订单类型的通用模拟、逐 tick 撮合、交互式绘图对象。
