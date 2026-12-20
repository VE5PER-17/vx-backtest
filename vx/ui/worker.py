"""vx.ui 的计算子进程。服务进程用低优先级、限核数的子进程调用它，自己不跑回测。

用法（由 server 调用，一般不手动用）：
  python3 -m vx.ui.worker describe <study.py>
  python3 -m vx.ui.worker cell <spec.json>     # 复算某次运行里某一格的逐笔（不写任何文件、不计试验）
  python3 -m vx.ui.worker run  <spec.json>     # 界面发起的开发段运行（写 results/ui/，计入试验次数）

最后一行输出 "@@RESULT <json>"。阶段在这里写死为 dev：界面永远不能触发验证段或留出段。
"""
import importlib.util
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np

import vx
from vx import config as cfg
from vx._layout import T_DIST, T_ENTRY_BAR, T_ENTRY_FILL, T_EXIT_BAR, T_REASON, T_SIG_BAR, R_SL

PHASE = "dev"                      # 写死：界面只跑开发段
MAX_CONFIGS = 50_000               # 界面运行的配置数上限（信号组合 × 出场组合）
MAX_VALUES = 200                   # 每个参数最多取值个数
_EXIT_KEYS = ("sl_mult", "tp_R", "be_R", "trail", "time_stop", "partial")
_TUPLE_KEYS = ("trail", "time_stop", "partial")


class SpecError(ValueError):
    pass


# ------------------------------------------------------------------ 工具
def clean(o):
    """转成严格 JSON：NaN / inf → None，numpy → Python，tuple → list。"""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, Path):
        return str(o)
    return o


def emit(obj) -> None:
    sys.stdout.write("@@RESULT " + json.dumps(clean(obj), ensure_ascii=False) + "\n")
    sys.stdout.flush()


def load_study(study_py) -> "vx.Study":
    path = Path(study_py).resolve()
    if path.name != "study.py":
        raise SpecError(f"只接受研究目录里的 study.py，收到 {path}")
    sys.path.insert(0, str(path.parent))         # 研究目录（研究自己的辅助模块）；绝不加 vx 包目录本身
    spec = importlib.util.spec_from_file_location(f"vxui_study_{path.parent.name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    found = [v for v in vars(mod).values() if isinstance(v, vx.Study)]
    if not found:
        raise SpecError(f"{path} 里没有 vx.Study 实例。")
    st = getattr(mod, "study", None)
    return st if isinstance(st, vx.Study) else found[0]


def exits_lists(st) -> dict:
    out = {k: list(st.exits._lists[k]) for k in _EXIT_KEYS}
    out["be_off"] = st.exits.be_off
    return out


def _exit_value(key, v):
    if isinstance(v, list):
        if key not in _TUPLE_KEYS or len(v) != 2:
            raise SpecError(f"出场参数 {key} 的取值 {v!r} 不合法。")
        return tuple(v)
    return v


def _scalar(name, v):
    if isinstance(v, bool) or isinstance(v, (int, float, str)):
        if isinstance(v, float) and not math.isfinite(v):
            raise SpecError(f"参数 {name} 的取值必须是有限数，收到 {v!r}。")
        return v
    raise SpecError(f"参数 {name} 的取值只能是数字或字符串，收到 {v!r}。")


def build_study(st, ov=None, *, single=None):
    """按原研究的设置重建 Study；ov 为界面改动（只能改参数取值、基线、出场、币种、成本档）。
    single=(pi, ei)：只保留这一格（复算逐笔用）。"""
    ov = dict(ov or {})
    unknown = set(ov) - {"grid", "base", "exits", "base_exit", "symbols", "costs"}
    if unknown:
        raise SpecError(f"不能修改这些项：{sorted(unknown)}。界面只能改参数取值、基线、出场、币种和成本档。")
    names = list(st.grid_names)
    grid = dict(zip(names, [list(v) for v in st.grid_values])) if names else None
    base = st.params[st.base_idx].as_dict() if names or st.params[st.base_idx].as_dict() else None
    if "grid" in ov:
        g = ov["grid"]
        if not isinstance(g, dict) or set(g) != set(names):
            raise SpecError(f"参数名必须和原研究一致：{names}（策略代码按这些名字取参数）。")
        grid = {}
        for k in names:
            vs = g[k]
            if not isinstance(vs, list) or not vs or len(vs) > MAX_VALUES:
                raise SpecError(f"参数 {k} 要给 1–{MAX_VALUES} 个取值。")
            grid[k] = [_scalar(k, v) for v in vs]
    if "base" in ov:
        b = ov["base"]
        if not isinstance(b, dict) or set(b) != set(names):
            raise SpecError("基线必须给出每个参数的一个取值。")
        base = {k: _scalar(k, b[k]) for k in names}
    exits = st.exits
    base_exit = st.base_exit
    if "exits" in ov:
        e = ov["exits"]
        if not isinstance(e, dict):
            raise SpecError("exits 格式不对。")
        kw = {}
        for k in _EXIT_KEYS:
            vs = e.get(k, [None] if k != "sl_mult" else [1.0])
            if not isinstance(vs, list) or not vs or len(vs) > MAX_VALUES:
                raise SpecError(f"出场参数 {k} 要给 1–{MAX_VALUES} 个取值（不用时写 无）。")
            kw[k] = [_exit_value(k, v) for v in vs]
        kw["be_off"] = float(e.get("be_off", 0.0))
        exits = vx.Exits(**kw)
        base_exit = 0
    if "base_exit" in ov:
        base_exit = int(ov["base_exit"])
    symbols = list(st.symbols)
    if "symbols" in ov:
        s = ov["symbols"]
        if not isinstance(s, list) or not s or len(s) > 20 or not all(isinstance(x, str) for x in s):
            raise SpecError("币种要给 1–20 个。")
        symbols = s
    costs = st.costs
    if "costs" in ov:
        costs = str(ov["costs"])              # 是否登记由 vx.Study 校验
    if single is not None:
        pi, ei = single
        tmp = vx.Study(name=st.name, signals=st.signals, hypothesis=st.hypothesis, tf=st.tf, symbols=symbols,
                       grid=grid, base=base, exits=exits, base_exit=base_exit, entry=st.entry, ttl=st.ttl,
                       costs=costs, dir=st.dir, warm=st.warm, trade_start=st.trade_start, end_flat=st.end_flat,
                       on_conflict=st.on_conflict, min_trades=st.min_trades, summary=st.summary)
        p = tmp.params[pi].as_dict()
        d = tmp.exits.dicts()[ei]
        one = vx.Exits(**{k: d[k] for k in _EXIT_KEYS}, be_off=d["be_off"])
        out = vx.Study(name=st.name, signals=st.signals, hypothesis=st.hypothesis, tf=st.tf, symbols=symbols,
                       grid={k: [v] for k, v in p.items()} if p else None, base=p or None, exits=one, base_exit=0,
                       entry=st.entry, ttl=st.ttl, costs=costs, dir=st.dir, warm=st.warm,
                       trade_start=st.trade_start, end_flat=st.end_flat, on_conflict=st.on_conflict,
                       min_trades=1, summary=st.summary)
        return tmp, out
    new = vx.Study(name=st.name, signals=st.signals, hypothesis=st.hypothesis, tf=st.tf, symbols=symbols,
                   grid=grid, base=base, exits=exits, base_exit=base_exit, entry=st.entry, ttl=st.ttl,
                   costs=costs, dir=st.dir, warm=st.warm, trade_start=st.trade_start, end_flat=st.end_flat,
                   on_conflict=st.on_conflict, min_trades=st.min_trades, summary=st.summary)
    n_cfg = len(new.params) * len(new.exits)
    if n_cfg > MAX_CONFIGS:
        raise SpecError(f"配置数 {n_cfg} 超过界面上限 {MAX_CONFIGS}，请缩小网格。")
    return new


def describe(st, study_py) -> dict:
    return {
        "name": st.name, "summary": st.summary, "hypothesis": st.hypothesis, "tf": st.tf,
        "symbols": st.symbols, "entry": st.entry, "ttl": st.ttl, "costs": st.costs, "warm": st.warm,
        "trade_start": st.trade_start, "min_trades": st.min_trades,
        "grid_names": list(st.grid_names), "grid_values": [list(v) for v in st.grid_values],
        "base": st.params[st.base_idx].as_dict(), "base_idx": st.base_idx,
        "param_labels": [st._plabel(p) for p in st.params],
        "exits": exits_lists(st), "exit_labels": st.exits.labels(), "exit_dicts": st.exits.dicts(),
        "base_exit": st.base_exit, "signals_sha1": st._signals_sha1(), "study_py": str(Path(study_py).resolve()),
        "dir": str(st.dir), "n_configs": len(st.params) * len(st.exits),
    }


# ------------------------------------------------------------------ 命令
def cmd_cell(spec: dict) -> dict:
    st0 = load_study(spec["study_py"])
    full, one = build_study(st0, spec.get("overrides"), single=(int(spec["pi"]), int(spec["ei"])))
    pi, ei = int(spec["pi"]), int(spec["ei"])
    if spec.get("param_label") is not None and full._plabel(full.params[pi]) != spec["param_label"]:
        raise SpecError("这次运行的参数网格和当前 study.py 对不上（代码改过网格），无法复算这一格。")
    if spec.get("exit_label") is not None and full.exits.labels()[ei] != spec["exit_label"]:
        raise SpecError("这次运行的出场网格和当前 study.py 对不上，无法复算这一格。")
    res = one.run(PHASE, audit="off", write=False, workers=int(os.environ.get("VXUI_CORES", "4")))
    out = {"label": f"{full._plabel(full.params[pi])} / {full.exits.labels()[ei]}",
           "signals_sha1": one._signals_sha1(), "symbols": {}}
    for si, sym in enumerate(one.symbols):
        b = res._per[sym]["bars"]
        tr = res.base[sym]["trades"]
        rows = res.trades(sym)
        ts = np.asarray(b.ts)
        for i, r in enumerate(rows):
            r["sig_ts"] = int(ts[int(tr[i, T_SIG_BAR])])
            r["entry_ts"] = int(ts[int(tr[i, T_ENTRY_BAR])])
            r["exit_ts"] = int(ts[int(tr[i, T_EXIT_BAR])])
        if len(tr):
            n_sl = int((tr[:, T_REASON] == R_SL).sum())
            rel = float(np.median(tr[:, T_DIST] / tr[:, T_ENTRY_FILL]))
        else:
            n_sl, rel = 0, float("nan")
        # 同期买入持有：按 UTC 日取每天最后一根收盘（交易起点之后）
        c = np.asarray(b.c)
        w = int(res._per[sym]["warm"])
        day = ts // 86_400_000
        last = np.r_[day[1:] != day[:-1], True]
        last[:w] = False
        bnh = [[int(ts[k] // 1000), float(c[k])] for k in np.nonzero(last)[0]]
        m = res.cell(sym)
        out["symbols"][sym] = {
            "trades": rows, "bnh": bnh, "n_stop_exits": n_sl, "median_dist_frac": rel,
            "stats": {"n": m["n"], "mean_ret_bp": m["mean_ret_bp"], "mean_R": m["mean_R"]},
            "first_utc": str(np.datetime64(int(ts[w if w < len(ts) else 0]), "ms")),
            "last_utc": str(np.datetime64(int(ts[-1]), "ms")),
        }
    return out


def cmd_run(spec: dict) -> dict:
    st0 = load_study(spec["study_py"])
    st = build_study(st0, spec.get("overrides"))
    st._ui = {"overrides": spec.get("overrides") or {}, "job": spec.get("job")}
    print(f"开始：{st!r}，阶段 dev，配置数 {len(st.params) * len(st.exits)}", flush=True)
    res = st.run(PHASE, audit="strict", workers=int(os.environ.get("VXUI_CORES", "4")))
    print(res.table(), flush=True)
    return {"report": res.report_path, "results": res.results_path, "elapsed_s": res.elapsed_s}


def main(argv) -> int:
    if len(argv) != 2 or argv[0] not in ("describe", "cell", "run"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        if argv[0] == "describe":
            emit(describe(load_study(argv[1]), argv[1]))
        else:
            spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
            emit(cmd_cell(spec) if argv[0] == "cell" else cmd_run(spec))
        return 0
    except Exception as e:  # noqa: BLE001 —— 把错误交给界面显示
        traceback.print_exc()
        emit({"error": f"{type(e).__name__}: {e}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
