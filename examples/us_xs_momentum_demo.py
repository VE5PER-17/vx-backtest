"""美股截面示例：周频 4 周动量，多头前五分之一、空头后五分之一（等权，多空各 100%）。只演示接口，用合成数据，不代表任何结论。

直接运行：python3 vx/examples/us_xs_momentum_demo.py [--no-write]
数据：默认生成到临时目录（vx.us.fixture：日线合成随机游走；额外的 daily-only 合成股票用于截面宽度）。
只跑 dev 段，不读 holdout。
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import vx  # noqa: E402
from vx.us import fixture  # noqa: E402

DEMO_DIR = Path(tempfile.gettempdir()) / "vx_us_xs_demo"
FIX_ROOT = Path(tempfile.gettempdir()) / "vx_us_xs_fixture"
LOOKBACK = 20          # 4 周（约 20 个交易日）


def weights(panel, p):
    """每个时刻只用当前及之前的收盘价算 20 日收益；排名前 1/5 做多、后 1/5 做空，等权。
    非调仓时刻（W-FRI close 之外）的行会被引擎忽略。"""
    c = panel["c"]
    ret = c / c.shift(LOOKBACK) - 1.0
    W = pd.DataFrame(0.0, index=c.index, columns=c.columns)
    for i in range(LOOKBACK, len(c.index)):
        r = ret.iloc[i].dropna().sort_values()
        n = len(r)
        if n < 10:
            continue
        k = max(1, n // 5)
        W.iloc[i, [c.columns.get_loc(s) for s in r.index[-k:]]] = 1.0 / k
        W.iloc[i, [c.columns.get_loc(s) for s in r.index[:k]]] = -1.0 / k
    return W


def make_study(root=None, dir=None):
    return vx.PortfolioStudy(
        name="us_xs_momentum_demo",
        hypothesis="近 4 周涨幅高的美股在之后一周仍相对较强（动量延续），弱者相对更弱；"
                   "预期：多空组合在扣除成本后有正的超额收益。",
        weights=weights,
        panel_tf="1D",
        rebalance="W-FRI close",
        fill="next_open",
        universe=1500,
        long_short=True,
        gross_cap=2.0,
        sizing_grid={"equity": [10_000.0, 100_000.0]},
        root=root,
        dir=dir or DEMO_DIR,
        audit_cuts=5,
    )


if __name__ == "__main__":
    write = "--no-write" not in sys.argv
    FIX_ROOT.mkdir(parents=True, exist_ok=True)
    if not (FIX_ROOT / "clean" / "calendar.parquet").exists():
        fixture.make_fixture(FIX_ROOT, symbols=["AAA", "BBB"], extra_daily=60)
    res = make_study(root=FIX_ROOT).run("dev", audit=True, write=write)
    print(res.table())
