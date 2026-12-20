"""项目配置：定位 vx.yaml，把里面的相对路径解析成绝对路径。

vx 本身不带任何数据或切分。每个使用 vx 的项目在根目录放一个 vx.yaml（`python -m vx init` 生成），写明：

    sources: config/sources.yaml     # 数据源登记（币 × 周期 → 文件与列名）
    splits:  config/splits.yaml      # 阶段切分（dev / val / ref / fwd）
    costs:   config/costs.yaml       # 成本档
    store:   .vx_store               # 运行时生成的 npy 仓库（可删，会重建）
    access_log: config/access_log.jsonl   # val / ref 解锁记录（只追加）
    studies: studies                 # 研究目录（vx.ui 扫描 studies/*/study.py）
    splits_mirror: []                # 可选：要求日期与之一致的其他切分文件（防两份切分漂移）
    us: {splits: ..., costs: ..., data_root: ...}   # 可选：美股模块

路径都相对于 vx.yaml 所在目录。查找顺序：环境变量 VX_PROJECT（vx.yaml 文件或其所在目录）
→ 从当前目录向上找 → 从启动脚本（sys.argv[0]）所在目录向上找。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

ENV = "VX_PROJECT"
MARKER = "vx.yaml"
_REQUIRED = ("sources", "splits", "costs", "store")


class ProjectError(RuntimeError):
    """找不到或读不懂 vx.yaml。"""


@dataclass(frozen=True)
class Project:
    root: Path          # vx.yaml 所在目录
    file: Path          # vx.yaml 本身
    raw: dict

    def path(self, key: str, *, section: str | None = None, required: bool = True) -> Path | None:
        d = (self.raw.get(section) or {}) if section else self.raw
        v = d.get(key)
        if v in (None, ""):
            if required:
                where = f"{section}.{key}" if section else key
                raise ProjectError(f"{self.file} 缺少字段 {where}。")
            return None
        p = Path(os.path.expanduser(str(v)))
        return p if p.is_absolute() else (self.root / p)

    def paths(self, key: str) -> list[Path]:
        out = []
        for v in self.raw.get(key) or []:
            p = Path(os.path.expanduser(str(v)))
            out.append(p if p.is_absolute() else (self.root / p))
        return out

    def get(self, key: str, default=None):
        return self.raw.get(key, default)


def _up(start: Path) -> Path | None:
    d = start.resolve()
    if d.is_file():
        d = d.parent
    for p in (d, *d.parents):
        f = p / MARKER
        if f.is_file():
            return f
    return None


def find() -> Path | None:
    """返回 vx.yaml 的路径；找不到返回 None。"""
    env = os.environ.get(ENV)
    if env:
        p = Path(os.path.expanduser(env))
        f = p / MARKER if p.is_dir() else p
        if not f.is_file():
            raise ProjectError(f"环境变量 {ENV}={env!r} 指向的 vx.yaml 不存在。")
        return f
    for start in (Path.cwd(), Path(sys.argv[0]) if sys.argv and sys.argv[0] else None):
        if start is None:
            continue
        try:
            f = _up(start)
        except OSError:
            f = None
        if f is not None:
            return f
    return None


def _load(f: Path) -> Project:
    try:
        raw = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ProjectError(f"{f} 不是合法的 YAML：{e}") from None
    if not isinstance(raw, dict):
        raise ProjectError(f"{f} 顶层必须是 mapping（字典）。")
    miss = [k for k in _REQUIRED if not raw.get(k)]
    if miss:
        raise ProjectError(f"{f} 缺少必填字段：{', '.join(miss)}。可以运行 `python -m vx init` 生成模板对照。")
    return Project(root=f.parent.resolve(), file=f.resolve(), raw=raw)


_current: Project | None = None
_listeners: list = []


def on_change(fn) -> None:
    """登记一个回调：项目切换时调用（用来清空各模块的配置缓存）。"""
    _listeners.append(fn)


def get() -> Project:
    """当前项目（第一次调用时查找并缓存）。"""
    global _current
    if _current is None:
        f = find()
        if f is None:
            raise ProjectError(
                f"找不到 {MARKER}。vx 需要一个项目配置文件来知道数据在哪、怎么切分、成本是多少。\n"
                f"  - 新项目：在项目根目录运行 `python -m vx init`（加 --demo 会生成一份合成数据，示例可直接跑）；\n"
                f"  - 已有项目：在项目目录下运行，或设置环境变量 {ENV}=<vx.yaml 所在目录>。")
        _current = _load(f)
    return _current


def use(path) -> Project:
    """切换到指定项目（vx.yaml 文件或其目录），并清空配置缓存。测试和脚本用。"""
    global _current
    p = Path(path)
    f = p / MARKER if p.is_dir() else p
    if not f.is_file():
        raise ProjectError(f"{f} 不存在。")
    _current = _load(f)
    for fn in _listeners:
        fn()
    return _current


def reset() -> None:
    """忘掉当前项目（下次 get() 重新查找），并清空配置缓存。"""
    global _current
    _current = None
    for fn in _listeners:
        fn()
