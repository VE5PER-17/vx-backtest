"""美股阶段锁。切分读项目 vx.yaml 的 us.splits（只读）。

阶段：discovery=dev（永远放行）、validation=val（每个研究一次）、holdout=ref（锁死）、forward=fwd（锁死）。
解锁机制与加密货币 guard 完全相同：环境变量 VX_ALLOW_REF=1、unlock_note 为研究者原话、
study_dir/.vx/ref_used.json 不存在（或 force=True）。这里直接复用 vx.guard 的解锁与记录函数。

切分日期是美东交易日（含端点）。数据在加载时就按 td（yyyymmdd）过滤，阶段外的行不进入内存。
"""
from __future__ import annotations

import datetime as _dt

from vx import guard as _g                      # 复用解锁条件与记录逻辑（与加密货币完全一致）
from vx.us import config as ucfg

PHASES = ("dev", "val", "ref", "fwd")
_ALIAS = {"discovery": "dev", "validation": "val", "holdout": "ref", "forward": "fwd"}
_SEG_OF = {"dev": "discovery", "val": "validation", "ref": "holdout", "fwd": "forward"}


def resolve_phase(name) -> str:
    key = str(name).strip()
    p = _ALIAS.get(key, key)
    if p not in PHASES:
        raise ValueError(f"未知阶段名 {name!r}。合法取值：dev / val / ref / fwd，或 discovery / validation / holdout / forward。")
    return p


def _td(d) -> int | None:
    if d is None:
        return None
    if isinstance(d, str):
        d = _dt.datetime.strptime(d, "%Y-%m-%d").date()
    return d.year * 10000 + d.month * 100 + d.day


def phase_td_bounds(phase) -> tuple[int | None, int | None]:
    """阶段的美东交易日范围 [start_td, end_td]（yyyymmdd，含端点）。dev 的 start 为 None，fwd 的 end 为 None。"""
    p = resolve_phase(phase)
    seg = ucfg.load_splits()["segments"][_SEG_OF[p]]
    return _td(seg.get("start")), _td(seg.get("end"))


def visible_end_td(phase) -> int | None:
    """加载上界（含）：该阶段的 end。历史 warm-up 数据可以来自更早的阶段（与加密货币一致）。"""
    return phase_td_bounds(phase)[1]


def precheck(phase, *, study_dir=None, unlock_note=None, force=False) -> None:
    p = resolve_phase(phase)
    if p == "dev":
        return
    _g._raise_if_locked(p, study_dir, unlock_note, force)


def check_access(phase, *, study_dir=None, unlock_note=None, force=False):
    """通过则记录一次解锁并返回 vx.guard.Grant；不通过抛 PhaseLocked。"""
    p = resolve_phase(phase)
    sd = None if study_dir is None else str(study_dir)
    if p == "dev":
        return _g._issue(_g.Grant("dev", sd, _g._now()))
    _g._raise_if_locked(p, study_dir, unlock_note, force)
    if p == "val":
        forced = bool(_g._flag_path(study_dir, "val").exists() and force)
        _g.record_access("val", study_dir, {"forced": forced, "unlock_note": unlock_note, "via": "us.check_access"})
        return _g._issue(_g.Grant("val", sd, _g._now(), unlock_note, forced))
    forced = bool(force and (__import__("pathlib").Path(study_dir) / ".vx" / "ref_used.json").exists())
    _g.record_access("ref", study_dir, {"forced": forced, "unlock_note": unlock_note,
                                        "via": "us.check_access", "phase": p})
    return _g._issue(_g.Grant(p, sd, _g._now(), unlock_note, forced))
