"""vx.ui 的 HTTP 服务（只用 Python 标准库）。

服务进程只读文件、读 K 线；回测一律交给低优先级、限核数的子进程（vx.ui.worker），同一时间只跑一个。
"""
import hashlib
import json
import mimetypes
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from vx import config as cfg
from vx import data as _data
from vx import guard as _guard
from vx import project as _project
from vx.ui import catalog
from vx.ui.worker import clean

PKG_PARENT = Path(__file__).resolve().parents[2]      # vx 包所在目录（子进程以它为工作目录导入 vx）
STATIC = Path(__file__).resolve().parent / "static"
CACHE = Path(os.environ.get("VXUI_CACHE", Path.home() / ".cache" / "vx_ui"))
MAX_CANDLES = 4000


class Ctx:
    cores = 4
    compute = threading.Lock()          # 同一时间只有一个计算子进程
    desc_cache: dict = {}
    desc_lock = threading.Lock()
    bars_cache: "OrderedDict" = OrderedDict()
    bars_lock = threading.Lock()
    jobs: "OrderedDict" = OrderedDict()
    jobs_lock = threading.Lock()
    q: "queue.Queue" = queue.Queue()


# ------------------------------------------------------------------ 子进程
def _env() -> dict:
    env = dict(os.environ)
    n = str(Ctx.cores)
    env["VX_PROJECT"] = str(_project.get().file)      # 子进程的工作目录是包目录，项目要显式传
    env.update({"NUMBA_NUM_THREADS": n, "OMP_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n, "MKL_NUM_THREADS": n,
                "VXUI_CORES": n, "PYTHONUNBUFFERED": "1"})
    return env


def _cmd(*args) -> list:
    base = [sys.executable, "-m", "vx.ui.worker", *args]
    return (["nice", "-n", "19"] + base) if os.name == "posix" else base


def _parse_result(text: str) -> dict:
    for line in reversed(text.splitlines()):
        if line.startswith("@@RESULT "):
            return json.loads(line[9:])
    return {"error": "计算子进程没有返回结果：\n" + text[-2000:]}


def run_worker(args: list, timeout: float, lock: bool = True) -> dict:
    def go():
        p = subprocess.run(_cmd(*args), cwd=PKG_PARENT, env=_env(), capture_output=True, text=True, timeout=timeout)
        res = _parse_result(p.stdout)
        if "error" in res and p.stderr:
            res["stderr"] = p.stderr[-3000:]
        return res
    if not lock:
        return go()
    with Ctx.compute:
        return go()


def describe(d: Path) -> dict:
    sp = d / "study.py"
    key = str(sp)
    mt = sp.stat().st_mtime_ns
    with Ctx.desc_lock:
        hit = Ctx.desc_cache.get(key)
        if hit and hit[0] == mt:
            return hit[1]
    try:
        res = run_worker(["describe", key], timeout=120, lock=False)
    except subprocess.TimeoutExpired:
        res = {"error": "读取 study.py 超时"}
    with Ctx.desc_lock:
        Ctx.desc_cache[key] = (mt, res)
    return res


# ------------------------------------------------------------------ 研究、运行
def find_study(name: str) -> Path:
    for d in catalog.discover():
        if d.name == name:
            return d
    raise KeyError(f"没有这个 vx 研究：{name}")


def find_run(d: Path, rid: str) -> dict:
    for r in catalog.runs(d):
        if r["id"] == rid:
            return r
    raise KeyError(f"没有这次运行：{rid}")


def api_studies(_q) -> dict:
    return {"studies": [catalog.card(d, describe(d)) for d in catalog.discover()],
            "project": str(catalog.project_root()), "host": os.uname().nodename if hasattr(os, "uname") else ""}


def api_study(q) -> dict:
    d = find_study(q["name"])
    return clean({"describe": describe(d), "runs": [catalog.public(r) for r in catalog.runs(d)],
                  "n_trials": catalog.total_trials(d)})


def api_run(q) -> dict:
    d = find_study(q["study"])
    r = find_run(d, q["run"])
    if not r["has_results"]:
        return {"run": catalog.public(r), "error": "这次运行没有结果文件（可能被审计拦截）"}
    return catalog.run_detail(r, catalog.load_run(r))


def api_cell(q) -> dict:
    d = find_study(q["study"])
    r = find_run(d, q["run"])
    L = catalog.load_run(r)
    pi, ei = int(q["pi"]), int(q["ei"])
    if not (0 <= pi < len(L["param_labels"]) and 0 <= ei < len(L["exit_labels"])):
        raise KeyError("格子越界")
    spec = {"study_py": str(d / "study.py"), "pi": pi, "ei": ei,
            "param_label": L["param_labels"][pi], "exit_label": L["exit_labels"][ei],
            "overrides": L["meta"].get("overrides") if L["meta"].get("source") == "ui" else None}
    sp = d / "study.py"
    key_src = json.dumps(spec, sort_keys=True, ensure_ascii=False) + f"|{sp.stat().st_mtime_ns}|{r['id']}"
    key = hashlib.sha1(key_src.encode("utf-8")).hexdigest()
    cp = CACHE / "cells" / f"{key}.json"
    if cp.is_file():
        out = json.loads(cp.read_text(encoding="utf-8"))
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(spec, fh, ensure_ascii=False)
            tmp = fh.name
        try:
            out = run_worker(["cell", tmp], timeout=600)
        finally:
            os.unlink(tmp)
        if "error" not in out:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    if "error" in out:
        return out
    # 复算核对：笔数与每笔净 bp 必须和这次运行存下的统计一致
    run_sha = L["meta"].get("signals_sha1") or r.get("signals_sha1")
    for si, s in enumerate(L["symbols"]):
        v = out["symbols"].get(s)
        if not v:
            continue
        n0 = float(L["cells"]["n"][si, pi, ei])
        b0 = float(L["cells"]["mean_ret_bp"][si, pi, ei])
        n1, b1 = float(v["stats"]["n"]), v["stats"]["mean_ret_bp"]
        same = n0 == n1 and (n0 == 0 or (b1 is not None and abs(b0 - b1) <= 1e-6 * max(1.0, abs(b0))))
        v["reproduced"] = bool(same)
        v["stored"] = {"n": n0, "mean_ret_bp": b0}
    out["code_changed"] = bool(run_sha and out.get("signals_sha1") and run_sha != out["signals_sha1"])
    out["pi"], out["ei"] = pi, ei
    return clean(out)


def _bars(sym: str, tf: str):
    key = (sym, tf)
    with Ctx.bars_lock:
        if key in Ctx.bars_cache:
            Ctx.bars_cache.move_to_end(key)
            return Ctx.bars_cache[key]
    b = _data.load_bars(sym, tf, "dev")          # 只读开发段（阶段锁在 vx.data 里）
    with Ctx.bars_lock:
        Ctx.bars_cache[key] = b
        while len(Ctx.bars_cache) > 12:
            Ctx.bars_cache.popitem(last=False)
    return b


def api_candles(q) -> dict:
    sym = cfg.short_sym(q["sym"])
    tf = cfg.norm_tf(q["tf"])
    if sym not in cfg.load_sources():
        raise KeyError(f"未登记的币：{sym}")
    t0, t1 = int(q["from"]), int(q["to"])
    dev_end = _guard.visible_end_ms("dev")
    if t1 >= dev_end:
        t1 = dev_end - 1
    b = _bars(sym, tf)
    ts = np.asarray(b.ts)
    i0 = int(np.searchsorted(ts, t0, "left"))
    i1 = int(np.searchsorted(ts, t1, "right"))
    if i1 - i0 > MAX_CANDLES:
        mid = (i0 + i1) // 2
        i0, i1 = mid - MAX_CANDLES // 2, mid + MAX_CANDLES // 2
    sl = slice(max(i0, 0), i1)
    return {"sym": sym, "tf": tf, "t": (ts[sl] // 1000).tolist(), "o": np.asarray(b.o[sl]).tolist(),
            "h": np.asarray(b.h[sl]).tolist(), "l": np.asarray(b.l[sl]).tolist(), "c": np.asarray(b.c[sl]).tolist()}


def api_report(q) -> dict:
    d = find_study(q["study"])
    r = find_run(d, q["run"])
    p = Path(r["_report"]) if r.get("_report") else None
    if not p or not p.is_file():
        return {"error": "找不到报告文件"}
    return {"name": p.name, "text": p.read_text(encoding="utf-8")}


def api_options(_q) -> dict:
    src = cfg.load_sources()
    profiles = cfg._yaml("costs")["profiles"]
    return {"symbols": {s: cfg.registered_tfs(s) for s in src},
            "costs": {k: {"status": v.get("status"), "note": v.get("note")} for k, v in profiles.items()},
            "cores": Ctx.cores, "dev_end": "2024-07-01"}


# ------------------------------------------------------------------ 任务队列（界面发起的开发段运行）
def _job_public(j: dict) -> dict:
    return {k: j[k] for k in ("id", "study", "status", "created", "started", "ended", "overrides", "result",
                              "error")} | {"log": j["log"][-80:]}


def api_jobs(_q) -> dict:
    with Ctx.jobs_lock:
        return {"jobs": [_job_public(j) for j in reversed(Ctx.jobs.values())]}


def submit_job(body: dict) -> dict:
    d = find_study(body["study"])
    ov = body.get("overrides") or {}
    if not isinstance(ov, dict):
        raise ValueError("overrides 必须是对象")
    jid = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    j = {"id": jid, "study": d.name, "status": "排队中", "created": time.time(), "started": None, "ended": None,
         "overrides": ov, "result": None, "error": None, "log": [], "study_py": str(d / "study.py")}
    with Ctx.jobs_lock:
        Ctx.jobs[jid] = j
        while len(Ctx.jobs) > 50:
            Ctx.jobs.popitem(last=False)
    Ctx.q.put(jid)
    return {"job": jid}


def _job_loop():
    while True:
        jid = Ctx.q.get()
        with Ctx.jobs_lock:
            j = Ctx.jobs.get(jid)
        if j is None:
            continue
        with Ctx.compute:
            j["status"], j["started"] = "运行中", time.time()
            spec = {"study_py": j["study_py"], "overrides": j["overrides"], "job": jid}
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
                json.dump(spec, fh, ensure_ascii=False)
                tmp = fh.name
            try:
                p = subprocess.Popen(_cmd("run", tmp), cwd=PKG_PARENT, env=_env(), stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)
                out = []
                for line in p.stdout:
                    out.append(line.rstrip("\n"))
                    if not line.startswith("@@RESULT "):
                        j["log"].append(line.rstrip("\n"))
                        del j["log"][:-400]
                p.wait()
                res = _parse_result("\n".join(out))
                if "error" in res:
                    j["status"], j["error"] = "失败", res["error"]
                else:
                    j["status"], j["result"] = "完成", res
            except Exception as e:  # noqa: BLE001
                j["status"], j["error"] = "失败", f"{type(e).__name__}: {e}"
            finally:
                os.unlink(tmp)
                j["ended"] = time.time()


# ------------------------------------------------------------------ HTTP
GET_ROUTES = {"/api/studies": api_studies, "/api/study": api_study, "/api/run": api_run, "/api/cell": api_cell,
              "/api/candles": api_candles, "/api/report": api_report, "/api/options": api_options,
              "/api/jobs": api_jobs}


class Handler(BaseHTTPRequestHandler):
    server_version = "vx-ui/0.1"

    def log_message(self, fmt, *args):
        if os.environ.get("VXUI_VERBOSE"):
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(clean(obj), ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in GET_ROUTES:
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                self._json(GET_ROUTES[u.path](q))
            except KeyError as e:
                self._json({"error": str(e).strip("'\"")}, 404)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            return
        rel = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
        if rel.startswith("static/"):
            rel = rel[len("static/"):]
        p = (STATIC / rel).resolve()
        if not str(p).startswith(str(STATIC.resolve())) or not p.is_file():
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._send(200, p.read_bytes(), ctype)

    def do_POST(self):
        u = urlparse(self.path)
        # 防跨站：浏览器跨域不能随便带自定义请求头，别的网页无法替你点「运行」
        if self.headers.get("X-VXUI") != "1" or "application/json" not in (self.headers.get("Content-Type") or ""):
            self._json({"error": "拒绝：缺少界面请求头"}, 403)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                raise ValueError("请求太大")
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            if u.path == "/api/submit":
                self._json(submit_job(body))
            else:
                self._json({"error": "没有这个接口"}, 404)
        except KeyError as e:
            self._json({"error": str(e).strip("'\"")}, 404)
        except Exception as e:  # noqa: BLE001
            self._json({"error": f"{type(e).__name__}: {e}"}, 400)


def serve(host: str, port: int, cores: int) -> None:
    Ctx.cores = max(1, int(cores))
    threading.Thread(target=_job_loop, daemon=True).start()
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    print(f"vx 界面：http://{host}:{port}  （研究目录 {catalog.studies_dir()}；计算限 {Ctx.cores} 核、低优先级；只能跑开发段）",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
