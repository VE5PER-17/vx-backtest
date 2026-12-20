"""读研究目录：哪些研究用了 vx、每次运行的记录与结果文件。只读，不写任何研究文件。"""
import json
import math
from pathlib import Path

import numpy as np

from vx import stats as _stats
from vx._layout import T_DIST, T_ENTRY_FILL, T_REASON, T_RET_BP, R_SL
from vx.run import UI_EXP_NAME, UI_SUBDIR, _prior_trials_all
from vx.ui.worker import clean

from vx import project as _project


def project_root() -> Path:
    return _project.get().root


def studies_dir() -> Path:
    """vx.yaml 的 studies 字段（缺省为项目根目录下的 studies/）。"""
    prj = _project.get()
    return prj.path("studies", required=False) or (prj.root / "studies")

FLAG_TEXT = {
    "AUDIT_SKIPPED": "审计被跳过", "COST_PLACEHOLDER": "成本是占位值，未核实", "END_CLOSED": "有段末强平的仓位",
    "FUNDING_DEFAULT": "资金费按默认费率计（非真实历史）", "LOW_N": "笔数偏少", "SIGN_SPLIT": "各币结果正负号不一致",
    "T_WEAK": "t < 2，统计力度弱", "BAD_ORDERS": "有不合法委托", "BTC_ETH": "BTC / ETH 结果为负",
    "GROSS_LT_COST": "毛收益不够付成本", "LOOKAHEAD": "前视审计失败", "ONE_COIN": "收益集中在一个币",
    "POOL_VS_EQUAL": "逐笔合并与等权平均符号相反", "TOO_GOOD": "结果好得可疑（先查 bug）",
    "END_HEAVY": "段末强平那一笔占比过大", "NO_EXIT_RULE": "只有止损、没有其他出场", "WARMUP": "预热审计失败",
    "NOT_BEYOND_RANDOM": "没有明显好过随机进场", "DSR_FAIL": "按试验次数打折后不足以排除运气",
    "WF_OOS_NEG": "滚动前推样本外为负", "LIQUIDATION": "组合模拟里有强平",
}
_CELL_KEYS = ("n", "mean_ret_bp", "t_R", "mean_R", "win_rate", "gross_bp", "cost_bp", "pf", "frac_sl")


def is_vx_study(d: Path) -> bool:
    sp = d / "study.py"
    if not sp.is_file():
        return False
    try:
        txt = sp.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return "import vx" in txt and "vx.Study(" in txt


def discover() -> list:
    sd = studies_dir()
    if not sd.is_dir():
        return []
    return [d for d in sorted(sd.iterdir()) if d.is_dir() and is_vx_study(d)]


def _read_jsonl(p: Path) -> list:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"status": "bad_line"})
    return out


def _results_dir(d: Path, source: str) -> Path:
    return d / UI_SUBDIR / "results" if source == "ui" else d / "results"


def _reports_dir(d: Path, source: str) -> Path:
    return d / UI_SUBDIR / "reports" if source == "ui" else d / "reports"


def runs(d: Path) -> list:
    """全部运行记录（命令行 + 界面），按时间新 → 旧。路径一律按研究目录重新定位（记录里的绝对路径可能来自另一台机器）。"""
    out = []
    for source, p in (("cli", d / "experiments.jsonl"), ("ui", d / UI_SUBDIR / UI_EXP_NAME)):
        for i, rec in enumerate(_read_jsonl(p)):
            rep = rec.get("report")
            stem = Path(rep).stem if rep else None
            npz = _results_dir(d, source) / f"{stem}.npz" if stem else None
            rid = f"{source}:{stem}" if stem else f"{source}:#{i}"
            out.append({
                "id": rid, "source": source, "time_utc": rec.get("time_utc"), "phase": rec.get("phase"),
                "status": rec.get("status"), "n_configs": rec.get("n_configs"),
                "n_trials_cum": rec.get("n_trials_cum"), "base": rec.get("base"),
                "flags": rec.get("flags") or [], "overrides": rec.get("overrides"), "job": rec.get("job"),
                "signals_sha1": rec.get("signals_sha1"), "costs": rec.get("costs"), "symbols": rec.get("symbols"),
                "has_results": bool(npz and npz.is_file()), "error": rec.get("error"), "audit": rec.get("audit"),
                "_npz": str(npz) if npz else None, "_report": str(_reports_dir(d, source) / f"{stem}.md") if stem else None,
            })
    out.sort(key=lambda r: r.get("time_utc") or "", reverse=True)
    return out


def public(run: dict) -> dict:
    return {k: v for k, v in run.items() if not k.startswith("_")}


def total_trials(d: Path) -> int:
    try:
        return _prior_trials_all(d)
    except RuntimeError:
        return -1


def _parse_plabel(lbl: str) -> dict:
    if not lbl or lbl.startswith("（"):
        return {}
    out = {}
    for part in lbl.split("|"):
        k, _, v = part.partition("=")
        out[k] = v
    return out


def _unit_hint(trades: np.ndarray) -> dict:
    """无止损规则（虚设很远的止损）时 R 没有意义，只看 bp。"""
    if trades is None or not len(trades):
        return {"unit": "bp", "n_stop_exits": 0, "median_dist_frac": None}
    n_sl = int((trades[:, T_REASON] == R_SL).sum())
    rel = float(np.median(trades[:, T_DIST] / trades[:, T_ENTRY_FILL]))
    unit = "bp" if (n_sl == 0 and rel > 0.2) else "R"
    return {"unit": unit, "n_stop_exits": n_sl, "median_dist_frac": rel}


def load_run(run: dict) -> dict:
    npz_p = Path(run["_npz"])
    z = np.load(npz_p, allow_pickle=False)
    meta_p = npz_p.with_suffix(".json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    syms = [str(s) for s in z["symbols"]]
    d = _stats.derive(z["stats"])
    cells = {k: np.asarray(d[k], dtype=float) for k in _CELL_KEYS}
    plabels = [str(x) for x in z["param_labels"]]
    elabels = [str(x) for x in z["exit_labels"]]
    bi = int(meta.get("base_param_index", 0))
    be = int(meta.get("base_exit_index", 0))
    base_tr = {s: z[f"trades_{s}"] for s in syms if f"trades_{s}" in z.files}
    hint = _unit_hint(np.concatenate([t for t in base_tr.values() if len(t)]) if any(len(t) for t in base_tr.values()) else None)
    return {
        "z": z, "meta": meta, "symbols": syms, "cells": cells, "param_labels": plabels, "exit_labels": elabels,
        "base_idx": bi, "base_exit": be, "base_trades": base_tr, "unit_hint": hint,
    }


def run_detail(run: dict, L: dict) -> dict:
    meta = L["meta"]
    flags = meta.get("flags")
    if flags is None:      # 早于界面的结果文件没有存警报原文，用代码对照表
        flags = [{"level": "", "code": c, "text": FLAG_TEXT.get(c, c)} for c in run.get("flags") or []]
    per_symbol = {}
    bi, be = L["base_idx"], L["base_exit"]
    for si, s in enumerate(L["symbols"]):
        per_symbol[s] = {k: L["cells"][k][si, bi, be] for k in _CELL_KEYS}
    return clean({
        "run": public(run), "symbols": L["symbols"], "param_labels": L["param_labels"],
        "param_dicts": [_parse_plabel(x) for x in L["param_labels"]], "exit_labels": L["exit_labels"],
        "base_idx": bi, "base_exit": be, "cells": {k: v for k, v in L["cells"].items()},
        "per_symbol": per_symbol, "flags": flags, "unit_hint": L["unit_hint"],
        "meta": {k: meta.get(k) for k in ("summary", "hypothesis", "tf", "entry", "ttl", "costs", "data", "funding",
                                           "audit", "grid", "generated_utc", "overrides", "source", "min_trades",
                                           "signals_sha1", "by_year")},
        "costs_profile": meta.get("costs") if isinstance(meta.get("costs"), str) else (meta.get("costs") or {}).get("profile"),
    })


def sparkline(trades: np.ndarray, k: int = 120) -> list:
    if trades is None or not len(trades):
        return []
    cum = np.cumsum(trades[:, T_RET_BP])
    if len(cum) > k:
        idx = np.linspace(0, len(cum) - 1, k).round().astype(int)
        cum = cum[idx]
    return [float(x) for x in np.r_[0.0, cum]]


def card(d: Path, desc: dict | None) -> dict:
    rs = runs(d)
    latest = next((r for r in rs if r["status"] == "ok" and r["has_results"]), None)
    out = {"name": d.name, "summary": (desc or {}).get("summary"), "hypothesis": (desc or {}).get("hypothesis"),
           "tf": (desc or {}).get("tf"), "symbols": (desc or {}).get("symbols"), "entry": (desc or {}).get("entry"),
           "n_runs": len(rs), "n_trials": total_trials(d), "latest": None, "describe_error": None}
    if desc is None or desc.get("error"):
        out["describe_error"] = (desc or {}).get("error")
    if latest:
        try:
            L = load_run(latest)
        except Exception as e:  # noqa: BLE001
            out["latest"] = {"id": latest["id"], "error": f"读结果失败：{e}"}
            return clean(out)
        bi, be = L["base_idx"], L["base_exit"]
        per = {}
        for si, s in enumerate(L["symbols"]):
            per[s] = {k: L["cells"][k][si, bi, be] for k in ("n", "mean_ret_bp", "t_R", "win_rate")}
            per[s]["spark"] = sparkline(L["base_trades"].get(s))
        out["latest"] = {"id": latest["id"], "time_utc": latest["time_utc"], "source": latest["source"],
                         "flags": latest["flags"], "base_label": L["meta"].get("base_label"),
                         "per_symbol": per, "unit": L["unit_hint"]["unit"], "costs": latest.get("costs")}
    return clean(out)


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
