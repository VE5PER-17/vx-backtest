# vx-backtest

**快，而且不让你骗自己的回测引擎。** Fast, audited bar-level backtesting for crypto perpetuals and US equities.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/speed_dark.svg"><img src="docs/img/speed_light.svg" alt="Time for 1,000 backtests: vx 8 threads 20 ms, vx 1 thread 113 ms, vectorbt 4.5 s, pure Python 27.8 s" width="860"></picture></p>

[中文](#中文) | [English](#english)

---

## 中文

vx 是一个面向**系统化交易研究**的 Python 回测引擎，针对加密货币永续合约（也有美股模块）。它的设计目标不是「回测得快」本身，而是**让自己骗不了自己**：

- **阶段锁**：数据切成 dev / val / ref / fwd 四段。`val` 每个研究只能跑一次；`ref` / `fwd` 锁死，解锁需要显式授权并写入记录。数据层只返回当前阶段范围内的 K 线。
- **前视审计**：每次运行先把数据截断到若干时间点重算信号，截断前的每个字段必须逐位一致，用到未来数据就中止并报出第一处不一致。
- **预热审计**：指标自动登记所需预热，不同起点重算必须一致。
- **实验记录与 DSR**：每次运行追加一行到 `experiments.jsonl`，试验次数累计进 Deflated Sharpe Ratio。
- **随机进场对照**：保留每月信号数、随机方向和时点，止损出场完全相同。看策略是否好过「这段时间随便持仓」。
- **dev 段滚动前推**、**MAE/MFE 与最大安全杠杆**、**多币共享资金的组合模拟（含逐仓爆仓）**。
- **成本默认计入**：吃单 / 挂单费、按币滑点、历史 funding。成本档写在配置里，研究里只能按名字选，不能临时改。
- **两套独立实现**：numba 撮合内核与纯 Python 参考实现按同一份[语义文档](docs/SEMANTICS.md)编写，测试中逐笔对账；另与 [vectorbt 交叉核对](docs/XCHECK.md)。
- 报错、报告都是中文，报错会说明哪个字段、哪根 K 线（UTC 时间）、怎么改。

### 速度

同一份 5 年 1 小时 K 线、同一组信号，跑 1,000 个回测（10 组信号参数 × 100 组止损 / 止盈，计手续费和滑点，每个配置输出笔数和平均收益）：

| 引擎 | 1,000 个回测耗时 | vx 快多少倍 |
|---|---|---|
| **vx，8 线程** | **20 ms** | — |
| **vx，单线程** | **113 ms** | — |
| vectorbt 1.2.2（单线程） | 4.5 s | 单线程 40×，8 线程 226× |
| 纯 Python（同一套撮合规则） | 27.8 s（换算） | 单线程 246× |

把 10 组信号换成互不相关的随机信号（vx 能复用的交易最少，对 vx 最不利）：vx 单线程 296 ms、8 线程 44 ms，vectorbt 4.4 s，仍快 15× / 99×。

快在哪里：
- **复用交易结果**：一笔交易的结果只取决于（信号那根 K 线、方向、出场配置），和它属于哪组参数、之前做过哪些交易无关。所以同一笔只算一次，多组参数共享。
- **跳着走**：从信号直接模拟到平仓，再跳到平仓后的下一个信号，空仓的 K 线不逐根扫。
- **numba 内核不占 GIL**，出场配置按切片分给多个线程并行。
- 这些加速不改变任何一次浮点运算的结果：测试里网格扫描与逐笔撮合内核逐位相同；逐笔内核与纯 Python 参考实现逐笔对账（笔数、进出场根、原因完全相同，价格和收益的相对误差 ≤ 1e-9）。

完整的方法、两边成交笔数的差别（K 线内的处理规则不同造成，中位数约 3–7%）和复现命令见 [docs/BENCHMARK.md](docs/BENCHMARK.md)。端到端（含加载、前视与预热审计、100 次随机对照、报告）：演示项目 3 个币 × 4.5 年 × 48 组配置约 2 秒。

### 报告长什么样

每次运行写一份 Markdown 报告和一份自包含的 HTML 报告（纯 SVG，无外部依赖，跟随系统浅色 / 深色）。下面是演示项目的报告：数据是随机游走，所以策略亏钱，引擎该亮的警报都亮了——这正是它该做的。

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_top_dark.png"><img src="docs/img/report_top_light.png" alt="报告首页：警报、按币结果、权益曲线"></picture>

<table>
<tr><td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_control_dark.png"><img src="docs/img/report_control_light.png" alt="随机进场对照：基线在 100 组随机进场里的位置"></picture></td><td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_heatmap_dark.png"><img src="docs/img/report_heatmap_light.png" alt="参数热力图：等权平均 R，基线加框"></picture></td></tr>
<tr><td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_mae_dark.png"><img src="docs/img/report_mae_light.png" alt="MAE / MFE 散点与最大安全杠杆"></picture></td><td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_portfolio_dark.png"><img src="docs/img/report_portfolio_light.png" alt="多币共享资金的组合权益"></picture></td></tr>
</table>

### 安装与上手

```bash
git clone https://github.com/VE5PER-17/vx-backtest.git && cd vx-backtest
pip install -e .
python -m vx init ~/vx_demo --demo     # 生成一个带合成数据的项目
cd ~/vx_demo
python studies/demo_donchian/study.py  # 跑示例研究，报告写到 studies/demo_donchian/reports/（.md + .html）
```

一个研究长这样：

```python
import vx

def signals(ctx, p):
    atr = ctx.atr(14)
    h4 = ctx.htf("4H")                                   # 只暴露已收盘的 4H
    up = (ctx.c > ctx.prev_max("h", p.don)) & (h4.c > h4.ema(200))
    dn = (ctx.c < ctx.prev_min("l", p.don)) & (h4.c < h4.ema(200))
    return vx.Intent(long=up, short=dn, stop_dist=atr, atr=atr)

study = vx.Study(
    name="donchian", signals=signals, tf="1H", symbols=["BTC", "ETH"],
    hypothesis="突破前高会触发空头止损与追涨买单；预期：顺 4H 趋势的突破后续收益为正。",
    grid=dict(don=[20, 40, 80]), base=dict(don=40),
    exits=vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, 3.0], trail=[None, (2.0, 3.0)]),
)
if __name__ == "__main__":
    vx.main(study)
```

### 文档

- [教程](docs/TUTORIAL.md)：15 分钟上手、核心概念、10 个配方（都有测试）、常见报错、从 vectorbt 迁移
- [撮合语义](docs/SEMANTICS.md)：每根 K 线内的处理顺序、成交价、成本口径
- [vectorbt 交叉核对](docs/XCHECK.md) 与 [速度基准](docs/BENCHMARK.md)
- [美股模块](docs/US.md) 与 [美股数据格式](docs/US_DATA.md)
- 网页研究台：`python -m vx.ui`（本地 8790 端口，浏览研究、改参数重跑、看 K 线与逐笔）

### 适用范围与限制

- 单资产、K 线级别撮合（一根 K 线内的路径用固定的保守规则处理），按 R 计量；不是逐 tick 模拟器。
- 组合层（共享资金、杠杆、爆仓）是在逐笔结果上的**事后**模拟，不反过来影响信号。
- 内置成本档是**示例值**，请按自己的交易所和账户核对后再用。
- 本项目只做研究和回测，不包含任何下单功能。回测结果不构成投资建议。

### 测试

```bash
pip install -e ".[test]"
pytest -q                     # 在临时目录生成合成数据项目后运行，约 1 分钟
pip install -e ".[xcheck]"    # 可选：vectorbt 交叉核对
pytest -q tests/xcheck
```

许可证：[Apache-2.0](LICENSE)。第三方组件见 [NOTICE](NOTICE)。

---

## English

vx is a Python backtesting engine for **systematic trading research**, focused on crypto perpetual futures (with a separate US-equities module). Speed matters, but the main goal is to **make it hard to fool yourself**:

- **Phase locks.** Data is split into dev / val / ref / fwd. `val` runs once per study; `ref` / `fwd` stay locked until explicitly unlocked, and every unlock is logged. The data layer only returns bars inside the current phase.
- **Lookahead audit.** Before each run, signals are recomputed on data truncated at several cut points. Every field before the cut must match bit-for-bit, otherwise the run stops and reports the first mismatch.
- **Warm-up audit.** Indicators register the warm-up they need, and recomputing from different start points must agree.
- **Trial log and DSR.** Every run appends to `experiments.jsonl`. The cumulative trial count feeds the Deflated Sharpe Ratio.
- **Random-entry control.** Keeps the monthly signal count, randomizes direction and timing, and uses identical stops and exits. Is the strategy better than just being in the market?
- **Dev-segment walk-forward**, **MAE/MFE with a max-safe-leverage estimate**, and a **shared-capital multi-asset portfolio simulation** with isolated-margin liquidation.
- **Costs on by default.** Taker and maker fees, per-symbol slippage, historical funding. Cost profiles live in config, and studies select them by name only.
- **Two independent implementations.** A numba matching kernel and a pure-Python reference, both written against one [semantics spec](docs/SEMANTICS.md) and reconciled trade-by-trade in tests. Also [cross-checked against vectorbt](docs/XCHECK.md).
- Error messages and reports are in Chinese. Errors name the field and the bar (UTC), and say how to fix it.

### Speed

Same 5 years of hourly bars, same signals, 1,000 backtests (10 signal parameters × 100 stop/target pairs, fees and slippage on, per-config trade count and mean return):

| Engine | Time for 1,000 backtests | vx speed-up |
|---|---|---|
| **vx, 8 threads** | **20 ms** | — |
| **vx, 1 thread** | **113 ms** | — |
| vectorbt 1.2.2 (single-threaded) | 4.5 s | 40× (1 thread), 226× (8 threads) |
| Pure Python (same matching rules) | 27.8 s (extrapolated) | 246× (1 thread) |

With 10 unrelated random signal sets instead (fewest trades for vx to reuse, its worst case): vx 296 ms on 1 thread and 44 ms on 8, vectorbt 4.4 s, so 15× / 99×.

Where the speed comes from:
- **Trade reuse.** A trade's outcome depends only on (signal bar, direction, exit config), not on which parameter set produced it or what came before. Each trade is simulated once and shared across the grid.
- **Event jumping.** Simulate from a signal to its exit, then jump to the next signal after the exit. Flat periods are never scanned bar by bar.
- **A GIL-free numba kernel**, with exit configs split across threads.
- None of this changes a floating-point result. In the tests the grid sweep matches the per-trade kernel bit-for-bit, and the kernel matches the pure-Python reference trade-by-trade (same counts, bars and exit reasons; prices and returns within 1e-9 relative).

Full method, the trade-count gap between engines (median about 3–7%, from different intra-bar rules) and how to reproduce: [docs/BENCHMARK.md](docs/BENCHMARK.md). End to end (loading, both audits, 100 random-control draws, reports), the demo project with 3 symbols × 4.5 years × 48 configs takes about 2 s.

### What a report looks like

Every run writes a Markdown report and a self-contained HTML report (inline SVG, no external assets, follows light/dark mode). The demo data is a random walk, so the strategy loses money and the engine raises every flag it should. That is the point.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_top_dark.png"><img src="docs/img/report_top_light.png" alt="Report overview: flags, per-symbol results, equity curves"></picture>

<table>
<tr><td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_control_dark.png"><img src="docs/img/report_control_light.png" alt="Random-entry control: baseline vs 100 random-entry runs"></picture></td><td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_heatmap_dark.png"><img src="docs/img/report_heatmap_light.png" alt="Parameter heatmap: equal-weight mean R, baseline boxed"></picture></td></tr>
<tr><td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_mae_dark.png"><img src="docs/img/report_mae_light.png" alt="MAE / MFE scatter and max safe leverage"></picture></td><td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/report_portfolio_dark.png"><img src="docs/img/report_portfolio_light.png" alt="Shared-capital portfolio equity"></picture></td></tr>
</table>

### Quick start

```bash
git clone https://github.com/VE5PER-17/vx-backtest.git && cd vx-backtest
pip install -e .
python -m vx init ~/vx_demo --demo     # creates a project with synthetic data
cd ~/vx_demo
python studies/demo_donchian/study.py  # writes .md + .html reports to studies/demo_donchian/reports/
```

See the Chinese section above for a full study example. The code reads the same in either language.

### Docs (Chinese)

- [Tutorial](docs/TUTORIAL.md): quick start, concepts, 10 tested recipes, error FAQ, migrating from vectorbt
- [Matching semantics](docs/SEMANTICS.md)
- [vectorbt cross-check](docs/XCHECK.md) and [speed benchmark](docs/BENCHMARK.md)
- [US equities module](docs/US.md) and [US data format](docs/US_DATA.md)
- Web UI: `python -m vx.ui` (localhost:8790)

### Scope and limits

- Single-asset, bar-level matching. Intra-bar paths follow fixed conservative rules, and results are measured in R. It is not a tick simulator.
- The portfolio layer (shared capital, leverage, liquidation) is an **after-the-fact** simulation on per-trade results. It does not feed back into signals.
- The bundled cost profiles are **examples**. Check them against your own exchange and account before use.
- Research and backtesting only. There is no order execution. Nothing here is investment advice.

### Tests

```bash
pip install -e ".[test]"
pytest -q                     # builds a synthetic demo project in a temp dir, ~1 min
pip install -e ".[xcheck]"    # optional: vectorbt cross-check
pytest -q tests/xcheck
```

License: [Apache-2.0](LICENSE). Third-party notices: [NOTICE](NOTICE).
