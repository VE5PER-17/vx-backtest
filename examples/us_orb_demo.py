"""美股示例：开盘区间突破（ORB）。只演示接口，用合成数据跑通全流程，不代表任何结论。

直接运行：python3 vx/examples/us_orb_demo.py
数据：默认生成到临时目录（vx.us.fixture，合成随机游走，结构与 docs/US_DATA.md 一致）。
要跑真实数据时：设环境变量 VX_US_DATA=<clean 的上级目录>，并把 root=None 留着。
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import vx  # noqa: E402
from vx.us import fixture  # noqa: E402
from vx.us.exits import Exits  # noqa: E402

DEMO_DIR = Path(tempfile.gettempdir()) / "vx_us_demo"
FIX_ROOT = Path(tempfile.gettempdir()) / "vx_us_fixture"


def signals(ctx, p):
    """开盘区间（前 k 根）的高低点；区间完成后，收盘突破上沿做多、跌破下沿做空。
    因果性：bar i 只在 bars_since_open >= k 时使用区间；区间本身只用当日前 k 根（已收盘）。"""
    bso = ctx.bars_since_open()
    h, lo_ = ctx.h, ctx.l
    or_hi = np.full(ctx.n, np.nan)
    or_lo = np.full(ctx.n, np.nan)
    starts = np.flatnonzero(ctx.day_open)
    ends = np.append(starts[1:], ctx.n)
    for s0, e0 in zip(starts, ends):
        if e0 - s0 > p.k:
            or_hi[s0:e0] = h[s0:s0 + p.k].max()
            or_lo[s0:e0] = lo_[s0:s0 + p.k].min()
    ready = bso >= p.k
    dist = np.where(ready, or_hi - or_lo, np.nan)
    dist = np.where(np.isfinite(dist) & (dist > 0), dist, np.nan)
    long = ready & (ctx.c > or_hi)
    short = ready & (ctx.c < or_lo)
    ok = np.isfinite(dist)
    long &= ok
    short &= ok
    stop_dist = np.where(ok, dist, 1.0)
    return vx.Intent(long=long, short=short, stop_dist=stop_dist)


def make_study(root=None, dir=None):
    return vx.Study(
        market="us",
        name="us_orb_demo",
        signals=signals,
        hypothesis="开盘区间形成后，突破区间上沿的市价买单与止损单（日内机构再平衡与散户追涨）会推动价格延续；"
                   "预期：突破方向后续毛收益为正，且在流动性高的股票上更明显。",
        timeframe="5m",
        universe=1500,
        grid=dict(k=[3, 6]),
        base=dict(k=6),
        exits=Exits(sl_mult=[1.0], tp_R=[2.0, None], flat_at_close=True, no_entry_last_min=15),
        entry="close",
        min_trades=5,
        root=root,
        dir=dir or DEMO_DIR,
    )


if __name__ == "__main__":
    write = "--no-write" not in sys.argv
    FIX_ROOT.mkdir(parents=True, exist_ok=True)
    if not (FIX_ROOT / "clean" / "calendar.parquet").exists():
        fixture.make_fixture(FIX_ROOT)
    st = make_study(root=FIX_ROOT)
    res = st.run("dev", audit="warn", write=write)
    print(res.table())
