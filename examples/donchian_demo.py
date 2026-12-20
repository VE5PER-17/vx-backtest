"""示例：Donchian 突破 + 4H EMA 过滤（只演示接口，不代表任何结论）。

在项目目录（有 vx.yaml，例如 `python -m vx init --demo` 生成的）下运行：
  python3 <vx-backtest>/examples/donchian_demo.py [audit|trades --sym ETH|val|ref --note ...] [--no-write]
"""
import sys
import tempfile
from pathlib import Path

# 没有 pip install 时让 `import vx` 找到仓库根目录；不要把 vx/ 本身加进 sys.path（numba 缓存会串）。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import vx  # noqa: E402

# 报告 / 结果 / 实验记录写到系统临时目录，不往 vx/examples/ 里写文件
DEMO_DIR = Path(tempfile.gettempdir()) / "vx_demo"


def signals(ctx, p):
    atr = ctx.atr(14)
    hi = ctx.prev_max("h", p.don)          # 不含当根
    lo = ctx.prev_min("l", p.don)
    h4 = ctx.htf("4H")                      # 只暴露已收盘的 4H
    up = h4.c > h4.ema(p.ema)
    dn = h4.c < h4.ema(p.ema)
    return vx.Intent(long=(ctx.c > hi) & up, short=(ctx.c < lo) & dn, stop_dist=atr, atr=atr)


study = vx.Study(
    name="donchian_demo",
    signals=signals,
    hypothesis="突破前 N 根高点（低点）的价格会吸引追涨（杀跌）的市价单与止损单，形成被动买（卖）盘，"
               "推动价格沿突破方向继续走；预期：顺 4H 趋势方向的突破后续收益为正。",
    tf="1H",
    symbols=["BTC", "ETH", "SOL"],
    grid=dict(don=[20, 40, 80], ema=[100, 200]),
    base=dict(don=40, ema=200),
    # 每组出场都有止盈（tp_R）；移动止损（trail）只是其中一种组合。8 组 = 2 止损 × 2 止盈 × 2 移动止损
    exits=vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, 3.0], trail=[None, (2.0, 3.0)]),
    entry="close",
    dir=DEMO_DIR,
)

if __name__ == "__main__":
    vx.main(study)
