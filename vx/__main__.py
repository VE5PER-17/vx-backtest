"""命令行：
  python3 -m vx init [目录] [--demo]      生成项目配置 vx.yaml + config/*.yaml；--demo 额外生成合成数据和示例研究
  python3 -m vx new <name> [--dir 研究目录]  在 <项目>/studies/<name>/ 下生成 study.py 模板（目录已存在则拒绝）

模板里的中文注释说明：假设怎么写、Intent 各字段、Exits 的取值格式、常见前视错误的正确写法。
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

from vx import project as _project

TEMPLATES = Path(__file__).resolve().parent / "templates"

_NAME_RE = re.compile(r"[a-z0-9_]+")

_TEMPLATE = '''"""研究 __NAME__。

先填 hypothesis，再跑。默认只能跑 dev；val 每个研究只跑一次；ref 需要研究者在对话里明确说「运行 holdout」，否则一律锁死。

运行方式（在本目录下）：
  python3 study.py            # dev 段（开发段，可以随便跑；写报告到 reports/）
  python3 study.py audit      # 只做前视 / 预热审计，不扫描
  python3 study.py trades --sym BTC   # 基线配置的逐笔成交写成 CSV
  python3 study.py val        # 验证段：每个研究只跑一次，之后的 val 会被拒绝
  python3 study.py ref --note "研究者原话"   # 留出段：锁死，需要研究者明确说「运行 holdout」

写法要点（请先读完再写）：
  1. 假设 hypothesis 必须先写：谁被迫交易、为什么、预期方向。去掉空白后至少 10 个字。
  2. signals(ctx, p) 只能用「第 t 根收盘时已经知道」的数据：
     - 正确：ctx.prev_max("h", n)（不含当根）、ctx.htf("4H") 里只暴露已收盘的 4H K 线。
     - 错误：np.roll(c, -1)、shift(-k)、居中的滚动窗口、整段的分位数 / 均值 / 归一化（用了全样本）。
     引擎会用截断重算法审计前视，违规会在撮合之前中止。
  3. Intent 字段：
     - long / short：布尔数组（长度 = ctx.n），或用 sig=int 数组（+1 / -1 / 0）。同一根不能多空同时为真。
     - stop_dist：止损距离（正数，通常是 ATR）；或 stop 给绝对价。二选一。
     - tp / tp_dist：止盈；不给则由 Exits 的 tp_R 决定。
     - price：entry 为 limit / stop 时的委托价。
     - exit_long / exit_short：信号平仓。
     - atr：使用移动止损（Exits 里 trail 非 None）时必须给。
  4. Exits 每个参数可以是单值或 list（list = 网格维度）：
     vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, 3.0], trail=[None, (2.0, 3.0)], time_stop=None, partial=None)
     trail 是 (start_R, atr_mult)；time_stop 是整数 n（无条件）或 (n, min_R)；partial 是 (frac, at_R)。
     每一组出场都应当有止盈（tp_R）、移动止损（trail）或分批止盈（partial）之一；只有止损的组合会在报告里标 NO_EXIT_RULE。
  5. 成本只能用项目 costs.yaml 里的命名档（这里默认 costs="default"），不能在研究里临时改手续费或滑点。
"""
import sys
from pathlib import Path

try:
    import vx
except ImportError:                       # 没有 pip install 时：把 vx 包所在目录加进 sys.path（只加它的上级目录）
    sys.path.insert(0, __PKG_PARENT__)
    import vx


def signals(ctx, p):
    # 示例：突破过去 p.don 根的最高价，且 4H 收盘在 EMA 之上才做多（请替换成你的规则）。
    atr = ctx.atr(14)
    hi = ctx.prev_max("h", p.don)
    lo = ctx.prev_min("l", p.don)
    h4 = ctx.htf("4H")
    up = h4.c > h4.ema(p.ema)
    dn = h4.c < h4.ema(p.ema)
    return vx.Intent(long=(ctx.c > hi) & up, short=(ctx.c < lo) & dn, stop_dist=atr, atr=atr)


study = vx.Study(
    name="__NAME__",
    signals=signals,
    # 必填：先写假设再看数据。留空会在构造时报错，这是有意的。
    hypothesis="",
    tf="1H",
    symbols=["BTC", "ETH", "SOL"],
    grid=dict(don=[20, 40], ema=[100, 200]),
    base=dict(don=40, ema=200),
    exits=vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, 3.0], trail=[None, (2.0, 3.0)]),
    entry="close",
)

if __name__ == "__main__":
    vx.main(study)
'''


def make_template(name: str) -> str:
    pkg_parent = Path(__file__).resolve().parent.parent
    return _TEMPLATE.replace("__NAME__", name).replace("__PKG_PARENT__", repr(str(pkg_parent)))


def new_study(name: str, target: Path | None = None) -> Path:
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"研究名 {name!r} 不合法：只能用小写字母、数字和下划线。")
    if target is not None:
        d = Path(target)
    else:
        prj = _project.get()
        d = (prj.path("studies", required=False) or prj.root / "studies") / name
    if d.exists():
        raise FileExistsError(f"目录已存在：{d}。为免覆盖，拒绝生成。请换一个研究名，或删掉该目录后重试。")
    d.mkdir(parents=True)
    path = d / "study.py"
    path.write_text(make_template(name), encoding="utf-8")
    return path


def init_project(target, demo: bool = False) -> list:
    """在 target 下写出 vx.yaml 与 config/*.yaml（已存在的文件一律不覆盖）。demo=True 时生成合成数据与示例研究。"""
    d = Path(target)
    d.mkdir(parents=True, exist_ok=True)
    plan = [("vx.yaml", "vx.yaml"), ("splits.yaml", "config/splits.yaml"), ("costs.yaml", "config/costs.yaml"),
            ("sources_demo.yaml" if demo else "sources.yaml", "config/sources.yaml"),
            ("us_splits.yaml", "config/us_splits.yaml"), ("us_costs.yaml", "config/us_costs.yaml")]
    written = []
    for src, dst in plan:
        out = d / dst
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TEMPLATES / src, out)
        written.append(out)
    if demo:
        from vx.demo import make_demo_data
        make_demo_data(d / "data" / "demo")
        written.append(d / "data" / "demo")
        ex = d / "studies" / "demo_donchian" / "study.py"
        if not ex.exists():
            ex.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(TEMPLATES / "demo_study.py", ex)
            written.append(ex)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m vx", description="vx 命令行")
    sub = ap.add_subparsers(dest="cmd")
    p_init = sub.add_parser("init", help="生成项目配置 vx.yaml（--demo：附带合成数据和示例研究）")
    p_init.add_argument("dir", nargs="?", default=".", help="项目目录（默认当前目录）")
    p_init.add_argument("--demo", action="store_true", help="生成合成数据与示例研究")
    p_new = sub.add_parser("new", help="生成研究模板 study.py")
    p_new.add_argument("name", help="研究名（小写字母、数字、下划线）")
    p_new.add_argument("--dir", default=None, help="研究目录本身（默认 <项目>/studies/<name>）")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "init":
        for p in init_project(args.dir, demo=args.demo):
            print(f"已生成：{p}")
        print("下一步：python3 -m vx new <研究名>，或运行示例 python3 studies/demo_donchian/study.py" if args.demo
              else "下一步：在 config/sources.yaml 登记数据，然后 python3 -m vx new <研究名>")
        return 0
    if args.cmd != "new":
        ap.print_help()
        return 1
    try:
        path = new_study(args.name, Path(args.dir) if args.dir else None)
    except (ValueError, FileExistsError, _project.ProjectError) as e:
        print(f"【中止】{e}", file=sys.stderr)
        return 2
    print(f"已生成：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
