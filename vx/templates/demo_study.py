"""示例：Donchian 突破 + 4H EMA 过滤（合成数据，只演示接口，不代表任何结论）。

运行（在项目目录下）：
  python3 studies/demo_donchian/study.py            # dev 段，写报告到本目录 reports/
  python3 studies/demo_donchian/study.py audit      # 只做前视 / 预热审计
  python3 studies/demo_donchian/study.py trades --sym ETH
"""
import sys
from pathlib import Path

try:
    import vx
except ImportError:
    sys.exit("找不到 vx：请先 pip install vx-backtest（或把 vx 包所在目录加进 PYTHONPATH）。")


def signals(ctx, p):
    atr = ctx.atr(14)
    hi = ctx.prev_max("h", p.don)          # 不含当根
    lo = ctx.prev_min("l", p.don)
    h4 = ctx.htf("4H")                      # 只暴露已收盘的 4H
    up = h4.c > h4.ema(p.ema)
    dn = h4.c < h4.ema(p.ema)
    return vx.Intent(long=(ctx.c > hi) & up, short=(ctx.c < lo) & dn, stop_dist=atr, atr=atr)


study = vx.Study(
    name="demo_donchian",
    signals=signals,
    hypothesis="突破前 N 根高点（低点）会吸引追涨（杀跌）的市价单与止损单，推动价格沿突破方向继续走；"
               "预期：顺 4H 趋势方向的突破后续收益为正。（合成数据上应当接近随机。）",
    summary="1 小时线突破过去 N 根高低点、且 4H 收盘在 EMA 同侧时顺势进场；ATR 止损，固定 R 止盈。",
    tf="1H",
    symbols=["BTC", "ETH", "SOL"],
    grid=dict(don=[20, 40, 80], ema=[100, 200]),
    base=dict(don=40, ema=200),
    exits=vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, 3.0], trail=[None, (2.0, 3.0)]),
    entry="close",
    dir=Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    vx.main(study)
