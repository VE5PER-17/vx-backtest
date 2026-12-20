# 美股数据格式（clean/）

美股模块读取 `data_root/clean/` 下的清洗产物。下载和清洗由你自己完成（任何能给出分钟 K 线、日线、分红拆股、报价快照的数据源都可以），只要产物符合下面的格式。`vx.us.fixture.make_fixture(root)` 会按这份格式生成一套合成数据，可以作为参考。

时间规则：所有 `ts` 都是 **UTC** 的 `datetime64[ns, UTC]`，表示 **K 线开始时刻**。美东时间只用来划分交易日和交易时段（带夏令时）。

## clean/calendar.parquet

每个交易日一行。

| 列 | 含义 |
|---|---|
| `td` | 交易日（int32，yyyymmdd，美东） |
| `open_utc` / `close_utc` | 常规时段开盘、收盘时刻（UTC；正常是美东 9:30、16:00，半日市 13:00 收盘） |
| `n_rth` | 常规时段的分钟数（390；半日市 210） |
| `half_day` | bool |
| `segment` | discovery / validation / holdout / forward（按切分文件） |

## clean/bars_1m_rth/{SYM}.parquet：常规时段 1 分钟网格

- 只含常规时段。每个交易日按日历补成**完整网格**：没有成交的分钟补一根，`o=h=l=c=上一根的 c`，`v=0`，`n=0`，`vw=上一根的 c`，`filled=1`。当天开盘前还没有成交时，用前一交易日的收盘价（拆股调整后）补。
- 只保留上市期间的交易日：从第一笔真实成交那天起，到最后一笔真实成交那天止。

| 列 | 含义 |
|---|---|
| `ts` | UTC，K 线开始时刻 |
| `td` | 交易日（int32，yyyymmdd） |
| `o,h,l,c,vw` | **拆股调整后**的价格（float64）；分红不调整 |
| `v` | 拆股调整后的成交量（股数，float64） |
| `n` | 成交笔数（int32） |
| `filled` | int8，1 = 补出来的分钟 |
| `raw_factor` | float64，原始价格 = 调整后价格 × raw_factor（算每股佣金和最小价位时要用原始价格） |

## clean/bars_1m_ext/{SYM}.parquet：盘前盘后（可选）

格式同上，但**不补网格**，没有 `filled` 列，另加 `sess` 列（0 = 盘前 4:00–9:30，2 = 盘后 16:00–20:00）。

## clean/daily/{SYM}.parquet

每个交易日一行：

| 列 | 含义 |
|---|---|
| `td` | 交易日 |
| `o,h,l,c` | 常规时段价格，拆股调整后 |
| `v` | 成交量 |
| `dividend` | 除息日的每股分红，拆股调整后 |
| `split_ratio` | 拆股比例 |
| `tr_factor` | 含分红的总回报累积因子 |
| `raw_factor` | 同分钟数据 |

## clean/universe_monthly.parquet：时点股票池

| 列 | 含义 |
|---|---|
| `month` | 适用月份（该月第一天） |
| `symbol` | 股票代码 |
| `rank` | 按上月最后 20 个交易日的中位成交额（美元，原始价格 × 量）排名；只计收盘价 ≥ $3 的股票 |
| `adv20_usd`、`price` | 排名用的数值（截至上月最后一个交易日） |

排名只能用当时已经可得的数据。研究里的「股票池」就是当月 `rank ≤ universe` 的股票。退市股票要保留在历史月份里，否则会有幸存者偏差。

## clean/costs/spread_monthly.parquet：实测价差

| 列 | 含义 |
|---|---|
| `symbol`、`month` | |
| `half_spread_bp_med` | 常规时段报价快照的半价差中位数（bp，(ask − bid) / 2 / mid） |
| `n_snap` | 快照数量 |

可以每月抽几个交易日、每天取几个时点的报价快照来算。缺数据时，引擎用同月、同流动性分档的中位数补。
