"""美股配置：路径、周期表、切分与成本文件的读取。

路径来自项目 vx.yaml 的 us: 段（splits / costs / data_root）。只读，绝不写入。
数据根目录可用环境变量 VX_US_DATA 或 Study(root=...) 覆盖。
"""
from __future__ import annotations

import copy
import os
from functools import lru_cache
from pathlib import Path

import yaml

from vx import project as _project


def _us_path(key: str) -> Path:
    return _project.get().path(key, section="us")

# 交易时段：美东 9:30–16:00（半日市 13:00 收盘）。分钟数只用于说明；真正的开收盘时刻以 calendar 为准。
RTH_OPEN_MIN_ET = 9 * 60 + 30
TRADING_DAYS_PER_YEAR = 252

# 周期（分钟）。注意 1D 单独处理：整个 RTH 交易日为一根。
TF_MIN = {"1m": 1, "2m": 2, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
          "1H": 60, "2H": 120, "4H": 240, "1D": None}

# 流动性分档（按当月 rank）
TIERS = (("1-100", 1, 100), ("101-500", 101, 500), ("501-1500", 501, 1500))


def norm_tf(tf) -> str:
    s = str(tf).strip()
    alias = {"1h": "1H", "2h": "2H", "4h": "4H", "1d": "1D", "d": "1D", "h": "1H"}
    t = alias.get(s.lower(), s)
    if t not in TF_MIN:
        raise ValueError(f"美股未知周期 {tf!r}。合法取值：{', '.join(TF_MIN)}。")
    return t


def tf_minutes(tf) -> int | None:
    """分钟数；1D 返回 None（按交易日处理）。"""
    return TF_MIN[norm_tf(tf)]


def data_root(root=None) -> Path:
    if root is not None:
        return Path(root)
    env = os.environ.get("VX_US_DATA")
    return Path(env) if env else _us_path("data_root")


@lru_cache(maxsize=None)
def _yaml_cached(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"配置文件不存在：{p}。请确认研究目录 config/ 下有该文件。")
    with p.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件 {p} 顶层必须是 mapping。")
    return data


def load_splits(path=None) -> dict:
    """美股切分。返回深拷贝，调用方不得改动原始配置。"""
    return copy.deepcopy(_yaml_cached(str(path or _us_path("splits"))))


def load_costs(path=None) -> dict:
    """美股券商佣金 / 监管费 / 价差 / 借券配置（只读，深拷贝）。"""
    return copy.deepcopy(_yaml_cached(str(path or _us_path("costs"))))
