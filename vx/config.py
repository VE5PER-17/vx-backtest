"""vx 配置：周期表、币名规范化、切分 / 成本 / 数据源登记（路径来自项目的 vx.yaml，yaml 读取带缓存）。

注意：load_* 返回的是缓存里的同一个 dict，调用方不要修改；需要改动请先 copy.deepcopy。
"""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

import yaml

from vx import project as _project

VX = Path(__file__).resolve().parent          # vx 包目录
SUFFIX = "-USDT-SWAP"

# 可被测试 monkeypatch 覆盖的路径；None = 取当前项目（vx.yaml）里的设置
STORE: Path | None = None


def project():
    """当前项目配置（vx/project.py）。"""
    return _project.get()


def project_root() -> Path:
    """vx.yaml 所在目录；sources.yaml 里的相对路径相对于它。"""
    return project().root


def store_dir() -> Path:
    """npy 仓库目录：测试设置的 STORE 优先，否则取 vx.yaml 的 store。"""
    return STORE if STORE is not None else project().path("store")


_MIN = 60_000
_H = 3_600_000
TF_MS = {
    "1m": _MIN, "3m": 3 * _MIN, "5m": 5 * _MIN, "15m": 15 * _MIN, "30m": 30 * _MIN,
    "1H": _H, "2H": 2 * _H, "4H": 4 * _H, "6H": 6 * _H, "8H": 8 * _H, "12H": 12 * _H,
    "1D": 24 * _H,
}


def norm_tf(tf) -> str:
    """把周期写法规范成 TF_MS 的键：1h/4h -> 1H/4H，1d -> 1D；不认识则报错并列出合法取值。"""
    s = str(tf).strip()
    t = s[:-1] + s[-1].upper() if s[-1:].lower() in ("h", "d") else s
    if t not in TF_MS:
        raise ValueError(f"未知周期 {tf!r}。合法取值：{', '.join(TF_MS)}")
    return t


def norm_sym(sym) -> str:
    """BTC -> BTC-USDT-SWAP；已是全名（以 -USDT-SWAP 结尾）则原样返回。"""
    s = str(sym).strip()
    if s.endswith(SUFFIX):
        return s
    return s.upper() + SUFFIX


def short_sym(sym) -> str:
    """BTC-USDT-SWAP -> BTC；短名原样（大写）。"""
    s = str(sym).strip()
    if s.endswith(SUFFIX):
        return s[: -len(SUFFIX)]
    return s.upper()


@lru_cache(maxsize=None)
def _yaml(name: str) -> dict:
    """name = vx.yaml 里的字段名（sources / splits / costs）。"""
    path = project().path(name)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在：{path}（vx.yaml 的 {name} 字段）。")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件 {path} 顶层必须是 mapping（字典）。")
    if name == "splits":
        _check_mirrors(data, project().paths("splits_mirror"))
    return data


_PHASE_ALIASES = (("discovery", "dev"), ("validation", "val"), ("holdout", "ref"), ("forward", "fwd"))


def _check_mirrors(splits: dict, mirrors: list) -> None:
    """vx.yaml 的 splits_mirror：每个文件的阶段起止日期必须与本项目切分相同（防两份切分漂移）。
    镜像文件可以用 discovery/validation/holdout/forward 作为顶层键，也可以与本文件同格式（phases:）。"""
    mine = splits["phases"]
    for mp in mirrors:
        if not mp.exists():
            raise FileNotFoundError(f"vx.yaml 的 splits_mirror 指向的文件不存在：{mp}")
        theirs = yaml.safe_load(mp.read_text(encoding="utf-8")) or {}
        theirs = theirs.get("phases", theirs)
        for t_name, v_name in _PHASE_ALIASES:
            t = theirs.get(t_name, theirs.get(v_name))
            if t is None:
                continue
            m = mine[v_name]
            for key in ("start", "end"):
                a = None if t.get(key) is None else str(t.get(key))
                b = None if m.get(key) is None else str(m.get(key))
                if a != b:
                    raise RuntimeError(
                        f"切分配置不一致：{mp} 的 {t_name}.{key}={a!r}，本项目 splits 的 phases.{v_name}.{key}={b!r}。"
                        "请把两份切分改成相同日期（不得为改善结果而改日期）。")


def _clear_caches() -> None:
    _yaml.cache_clear()


_project.on_change(_clear_caches)


def load_splits() -> dict:
    """阶段切分（phases + aliases）。不许为改善结果而改。"""
    return _yaml("splits")


def load_costs(profile: str = "default") -> dict:
    """返回整份 costs.yaml 的 profiles 中指定的一个 profile。"""
    profiles = _yaml("costs")["profiles"]
    if profile not in profiles:
        raise KeyError(f"成本 profile {profile!r} 不存在。可用：{', '.join(profiles)}")
    return profiles[profile]


_SOURCE_META_KEYS = ("funding", "cost_as")


def cost_symbol(sym) -> str:
    """成本按哪个币查。sources.yaml 里某个登记项写了 cost_as: ETH，表示它是 ETH 的另一份数据源
    （例如更长历史的 1m），成本与 ETH 相同；没有写则是它自己。"""
    s = short_sym(sym)
    return str(load_sources().get(s, {}).get("cost_as", s)).upper()


def cost_for(sym, profile: str = "default") -> dict:
    """某个币在某 profile 下的成本假设。slip 按短名查（BTC/ETH…），查不到用 default。

    返回 dict(fee_taker, fee_maker, slip, slip_limit, status, note, funding)。
    status 为 placeholder_unverified 时，报告必须标注「成本为占位值，未核实」。
    """
    p = load_costs(profile)
    short = cost_symbol(sym)
    slip = p["slip"].get(short, p["slip"]["default"])
    return {
        "fee_taker": float(p["fee_taker"]),
        "fee_maker": float(p["fee_maker"]),
        "slip": float(slip),
        "slip_limit": float(p["slip_limit"]),
        "status": p["status"],
        "note": p["note"],
        "funding": dict(p["funding"]),
    }


def load_sources() -> dict:
    """数据源登记：sources[短名][周期或 'funding'] = {path, cols}。"""
    return _yaml("sources")["sources"]


def source_entry(sym, tf) -> dict | None:
    """返回 (币, 周期) 的登记项，并把 path 解析为绝对路径（字段 abs_path）。没有登记返回 None。"""
    s = short_sym(sym)
    key = tf if tf == "funding" else norm_tf(tf)
    entry = load_sources().get(s, {}).get(key)
    if entry is None:
        return None
    out = dict(entry)
    out["abs_path"] = str(Path(entry["path"]) if Path(entry["path"]).is_absolute()
                          else project_root() / entry["path"])
    return out


def registered_tfs(sym) -> list[str]:
    """该币已登记的 K 线周期（不含 funding）。"""
    s = short_sym(sym)
    return [k for k in load_sources().get(s, {}) if k not in _SOURCE_META_KEYS]
