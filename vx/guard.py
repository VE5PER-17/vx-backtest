"""阶段锁：决定哪一段数据可以被加载，并把每次解锁记入日志。

- dev：永远放行。
- val：确认段，每个研究只能跑一次（<study_dir>/.vx/val_used.json 记录）。
- ref / fwd：留出段，锁死。必须同时满足：环境变量 VX_ALLOW_REF=1、unlock_note 为研究者原话（不少于 8 个字符）、
  给了 study_dir、且 <study_dir>/.vx/ref_used.json 不存在（或 force=True）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from vx import config as _cfg
from vx.config import load_splits

PHASES = ("dev", "val", "ref", "fwd")
ACCESS_LOG: Path | None = None    # None = vx.yaml 的 access_log（缺省为 vx.yaml 同目录的 vx_access_log.jsonl）；测试可 monkeypatch
UNLOCK_ENV = "VX_ALLOW_REF"
MIN_NOTE_LEN = 8


class PhaseLocked(RuntimeError):
    """阶段被锁定，拒绝访问。"""


@dataclass(frozen=True)
class Grant:
    """阶段访问授权令牌（check_access 的返回值）。只说明「这一次运行已过阶段锁」，不含任何数据。

    data.load_bars / load_funding 传入 grant= 且 grant.phase 与请求的阶段相同时，直接加载，
    不再重复 check_access（否则 val 会被自己刚写的记录锁住）。
    """
    phase: str
    study_dir: str | None
    time_utc: str
    unlock_note: str | None = None
    forced: bool = False


_ISSUED: dict = {}          # id -> Grant：只有 check_access 签发的令牌才算数（自己构造的同值对象不行）


def _issue(g: Grant) -> Grant:
    _ISSUED[id(g)] = g
    return g


def issued(g) -> bool:
    """g 是否是本进程里 check_access 签发的令牌。"""
    return isinstance(g, Grant) and _ISSUED.get(id(g)) is g


def _ms(date_str) -> int | None:
    if date_str is None:
        return None
    dt = datetime.strptime(str(date_str), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _aliases() -> dict:
    al = dict(load_splits().get("aliases", {}))
    return al


def resolve_phase(name) -> str:
    """接受 dev/val/ref/fwd 及别名（discovery/validation/holdout/forward）。未知名字报错并列出合法取值。"""
    key = str(name).strip()
    p = _aliases().get(key, key)
    if p not in PHASES:
        raise ValueError(
            f"未知阶段名 {name!r}。合法取值：dev / val / ref / fwd，"
            f"或别名 discovery / validation / holdout / forward。"
        )
    return p


def phase_bounds_ms(phase) -> tuple[int | None, int | None]:
    """阶段的 [start_ms, end_ms)（UTC，左闭右开）。dev 的 start 为 None，fwd 的 end 为 None。"""
    p = resolve_phase(phase)
    spec = load_splits()["phases"][p]
    return _ms(spec.get("start")), _ms(spec.get("end"))


def visible_end_ms(phase) -> int | None:
    """该阶段可见数据的右开上界（= 该阶段 end）。"""
    return phase_bounds_ms(phase)[1]


def _flag_kind(phase: str) -> str | None:
    """val -> val_used.json；ref 与 fwd 共用 ref_used.json；dev 不记录。"""
    if phase == "val":
        return "val"
    if phase in ("ref", "fwd"):
        return "ref"
    return None


def _flag_path(study_dir, kind: str) -> Path:
    return Path(study_dir) / ".vx" / f"{kind}_used.json"


def _first_time(flag: Path) -> str:
    try:
        recs = json.loads(flag.read_text(encoding="utf-8"))
        return recs[0].get("time_utc", "未知时间")
    except Exception:
        return "未知时间（flag 文件无法解析）"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def access_log_path() -> Path:
    if ACCESS_LOG is not None:
        return Path(ACCESS_LOG)
    prj = _cfg.project()
    return prj.path("access_log", required=False) or (prj.root / "vx_access_log.jsonl")


def record_access(phase, study_dir, info: dict) -> None:
    """记录一次解锁：写 <study_dir>/.vx/{val,ref}_used.json（追加一条），并向 ACCESS_LOG 追加一行。"""
    p = resolve_phase(phase)
    kind = _flag_kind(p)
    if kind is None:
        return
    info = dict(info or {})
    forced = bool(info.get("forced", False))
    rec = {
        "time_utc": _now(),
        "phase": p,
        "forced": forced,
        "unlock_note": info.get("unlock_note"),
        "info": {k: v for k, v in info.items() if k not in ("forced", "unlock_note")},
    }
    flag = _flag_path(study_dir, kind)
    flag.parent.mkdir(parents=True, exist_ok=True)
    recs = json.loads(flag.read_text(encoding="utf-8")) if flag.exists() else []
    recs.append(rec)
    flag.write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
    log = access_log_path()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"study_dir": str(study_dir), **rec}, ensure_ascii=False) + "\n")


_REF_LOCK_MSG = (
    "ref/holdout 已锁定。只有研究者在对话中明确说『运行 holdout』或『跑 REF』之后才能运行："
    "设置环境变量 VX_ALLOW_REF=1 并传 unlock_note='研究者原话'。"
    "研究者没说过就停下来问，不要自己解锁。"
)


def _raise_if_locked(p, study_dir, unlock_note, force) -> None:
    """阶段 p（非 dev）的锁定条件。不满足则抛 PhaseLocked；满足则什么也不做（不读数据、不记录）。"""
    if p == "val":
        if study_dir is None:
            raise PhaseLocked("val 确认段需要传 study_dir（用来记录『每个研究只跑一次』）。请传入研究目录。")
        flag = _flag_path(study_dir, "val")
        if flag.exists() and not force:
            raise PhaseLocked(
                f"val 确认段每个研究只跑一次，已于 {_first_time(flag)} 用过；"
                "确需重跑请传 force=True，会记入日志。"
            )
        return

    # ref / fwd
    problems = []
    if os.environ.get(UNLOCK_ENV) != "1":
        problems.append(f"未设置环境变量 {UNLOCK_ENV}=1")
    if not isinstance(unlock_note, str) or len(unlock_note.strip()) < MIN_NOTE_LEN:
        problems.append(f"unlock_note 为空或不足 {MIN_NOTE_LEN} 个字符（须填研究者在对话中的原话）")
    if study_dir is None:
        problems.append("未传 study_dir")
    else:
        flag = _flag_path(study_dir, "ref")
        if flag.exists() and not force:
            problems.append(f"ref_used.json 已存在（已于 {_first_time(flag)} 用过；确需重跑请传 force=True）")
    if problems:
        head = _REF_LOCK_MSG if p == "ref" else (
            "fwd 为前向检验专用段，同样锁定。只有研究者明确授权之后才能运行：设置环境变量 VX_ALLOW_REF=1 "
            "并传 unlock_note='研究者原话'。研究者没说过就停下来问，不要自己解锁。")
        raise PhaseLocked(head + "\n未满足的条件：" + "；".join(problems))


def precheck(phase, *, study_dir=None, unlock_note=None, force=False) -> None:
    """只检查阶段锁（val 只跑一次；ref / fwd 的解锁条件），不读任何数据、不记录、不消耗授权。

    与 check_access 的拒绝条件完全相同。dev 永远放行。调用方用它在读数据之前就拒绝被锁的阶段。
    """
    p = resolve_phase(phase)
    if p == "dev":
        return
    _raise_if_locked(p, study_dir, unlock_note, force)


def check_access(phase, *, study_dir=None, unlock_note=None, force=False) -> Grant:
    """检查能否访问 phase。不能则抛 PhaseLocked（说明哪里不满足）；能则记录一次解锁后返回 Grant。"""
    p = resolve_phase(phase)
    sd = None if study_dir is None else str(study_dir)
    if p == "dev":
        return _issue(Grant("dev", sd, _now()))

    _raise_if_locked(p, study_dir, unlock_note, force)
    if p == "val":
        forced = bool(_flag_path(study_dir, "val").exists() and force)
        record_access("val", study_dir, {"forced": forced, "unlock_note": unlock_note, "via": "check_access"})
        return _issue(Grant("val", sd, _now(), unlock_note, forced))

    forced = bool(force and (Path(study_dir) / '.vx' / 'ref_used.json').exists())
    record_access("ref", study_dir, {"forced": forced,
                                     "unlock_note": unlock_note, "via": "check_access", "phase": p})
    return _issue(Grant(p, sd, _now(), unlock_note, forced))
