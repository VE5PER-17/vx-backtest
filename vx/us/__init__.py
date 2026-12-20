"""美股日内研究子包（market="us"）。加密货币的 vx 行为不受影响：入口 vx.Study(market="crypto") 默认不走这里。

公开接口：
  Study(market="us", ...)            -> USStudy（见 vx/us/study.py）
  Exits                              -> 美股出场（flat_at_close / no_entry_last_min）
  load_bars, Ctx                     -> 数据与上下文
"""
from vx.us.exits import Exits
from vx.us.data import load_bars
from vx.us.ctx import USCtx as Ctx
from vx.us.study import USStudy, USResult, USStudyError

__all__ = ["Exits", "load_bars", "Ctx", "USStudy", "USResult", "USStudyError"]
