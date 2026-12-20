"""vx：撮合内核之上的回测集成层。

用法（策略函数只描述信号，其余全部交给引擎）：

    import vx

    def signals(ctx, p):
        ...
        return vx.Intent(long=..., short=..., stop_dist=atr, atr=atr)

    study = vx.Study(name=..., signals=signals, hypothesis="...", tf="1H", symbols=["BTC", "ETH"], ...)
    if __name__ == "__main__":
        vx.main(study)

导入 vx 不会加载 pandas / scipy；数值内核在 run 时才加载。语义见 docs/SEMANTICS.md。
"""
from vx import ind
from vx.checks import LookaheadError, WarmupError
from vx.ctx import Ctx
from vx.data import load_bars
from vx.guard import PhaseLocked
from vx.intent import Intent, IntentError, Params
from vx.run import EngineInternalError, Exits, Result, StrategyError, Study, main

__version__ = "0.2.0"

__all__ = [
    "Study", "Exits", "Result", "main", "Intent", "Params", "IntentError",
    "LookaheadError", "WarmupError", "PhaseLocked", "StrategyError", "EngineInternalError",
    "Ctx", "ind", "load_bars", "PortfolioStudy", "__version__",
]


def __getattr__(name):
    # 组合研究（美股截面）按需导入，避免 import vx 时加载 pandas
    if name == "PortfolioStudy":
        from vx.us.portfolio import PortfolioStudy
        return PortfolioStudy
    raise AttributeError(f"module 'vx' has no attribute {name!r}")
