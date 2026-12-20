"""vx.run 端到端测试：真实开发段数据（BTC / ETH / SOL 1H，只读 dev 段）。

只使用 phase="dev"；所有输出写到 pytest 的 tmp_path，不在 PROJECT/studies 下留下任何文件。
"""
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import vx
from conftest import DEMO
from vx import config as cfg
from vx import data as D
from vx import guard
from vx import kernel
from vx._layout import S_NSTAT, T_SIG_BAR
from vx.ctx import Ctx
from vx.intent import normalize

VX_DIR = Path(__file__).resolve().parents[1]
DEMO = VX_DIR / "examples" / "donchian_demo.py"
HYP = "突破前 N 根高点（低点）的价格会吸引追涨（杀跌）的市价单与止损单，形成被动买（卖）盘，推动价格沿突破方向延续。"


@pytest.fixture(autouse=True)
def _tmp_access_log(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "ACCESS_LOG", tmp_path / "access_log.jsonl")
    monkeypatch.delenv("VX_ALLOW_REF", raising=False)


def donchian_signals(ctx, p):
    atr = ctx.atr(14)
    hi = ctx.prev_max("h", p.don)
    lo = ctx.prev_min("l", p.don)
    h4 = ctx.htf("4H")
    up = h4.c > h4.ema(p.ema)
    dn = h4.c < h4.ema(p.ema)
    return vx.Intent(long=(ctx.c > hi) & up, short=(ctx.c < lo) & dn, stop_dist=atr, atr=atr)


def make_study(tmp_path, **kw):
    base = dict(name="e2e_donchian", signals=donchian_signals, hypothesis=HYP, tf="1H",
                symbols=["BTC", "ETH", "SOL"], grid=dict(don=[20, 40], ema=[100, 200]), base=dict(don=40, ema=200),
                exits=vx.Exits(sl_mult=[2.0, 3.0], tp_R=[2.0, 3.0, None], trail=[None, (2.0, 3.0)]),
                entry="close", dir=tmp_path)
    base.update(kw)
    return vx.Study(**base)


@pytest.fixture(scope="module")
def dev_result(tmp_path_factory):
    d = tmp_path_factory.mktemp("e2e")
    s = make_study(d)
    res = s.run("dev")
    return s, res


def test_donchian_shapes_outputs_and_order(dev_result):
    s, res = dev_result
    assert res.stats.shape == (3, 4, 12, S_NSTAT)
    assert Path(res.report_path).exists()
    assert Path(res.results_path).exists()
    lines = res.table().splitlines()
    i = {sym: next(k for k, ln in enumerate(lines) if ln.startswith(sym)) for sym in ("BTC", "ETH", "SOL")}
    assert i["BTC"] < i["ETH"] < i["SOL"]
    assert res.timings["total"] > 0


def test_report_contents(dev_result):
    _, res = dev_result
    txt = Path(res.report_path).read_text(encoding="utf-8")
    for needle in ("资金费覆盖率", "成本为占位值，未核实", "吃单手续费", "BTC", "ETH", "SOL",
                   "前视审计（lookahead）", "预热审计（warmup）", "参数网格概览", "Top 配置"):
        assert needle in txt, needle
    assert "资金费" in txt
    codes = {f.code for f in res.flags}
    assert "COST_PLACEHOLDER" in codes
    if not DEMO:                          # 真实数据开发段没有真实资金费：必须标注为默认费率（合成数据带资金费）
        assert "FUNDING_DEFAULT" in txt and "默认" in txt and "FUNDING_DEFAULT" in codes
        assert all(res.report["funding"][sym]["real_frac"] == 0.0 for sym in ("BTC", "ETH", "SOL"))


def test_warmup_trades_and_blocked_counters(dev_result):
    _, res = dev_result
    for sym in ("BTC", "ETH", "SOL"):
        tr = res.base[sym]["trades"]
        if len(tr):
            assert tr[:, T_SIG_BAR].min() >= res.base[sym]["warm"]
        assert res.base[sym]["info"]["blocked_warmup"] > 0


def test_thirty_random_cells_match_independent_kernel(dev_result):
    """随机抽 30 个 (币, 参数, 出场) 格子，用 kernel.simulate 独立重算，统计必须逐位相同。"""
    s, res = dev_result
    rng = random.Random(0)
    cells = [(si, pi, ei) for si in range(3) for pi in range(4) for ei in range(12)]
    picked = rng.sample(cells, 30)
    cfgs = s.exits.cfgs()
    cache = {}
    for si, pi, ei in picked:
        sym = s.symbols[si]
        if sym not in cache:
            b = D.load_bars(sym, "1H", "dev")
            fts, frt = D.load_funding(sym, "dev")
            c = cfg.cost_for(sym, s.costs)
            rate, _ = D.funding_rate_array(b, fts, frt, default_rate=c["funding"]["default_rate"],
                                           interval_ms=int(c["funding"]["interval_hours"] * 3_600_000),
                                           missing=c["funding"]["missing"])
            ctx = Ctx(b)
            norms = [normalize(donchian_signals(ctx, p), ctx, entry="close", uses_trail=s.exits.uses_trail,
                               uses_tp_R=s.exits.uses_tp_R, sl_mult_varies=s.exits.sl_mult_varies)
                     for p in s.params]
            cache[sym] = (b, rate, norms, ctx.warm, c)
        b, rate, norms, warm, c = cache[sym]
        nm = norms[pi]
        trades, _info = kernel.simulate(
            b.ts, b.o, b.h, b.l, b.c, nm.sig, sl=nm.sl, cfg=cfgs[ei], px=nm.px, tp=nm.tp, atr=nm.atr,
            xl=(nm.xl if nm.use_x else None), xs=(nm.xs if nm.use_x else None), rate=rate,
            entry_mode="close", ttl=1, sl_abs=bool(nm.sl_abs),
            tp_mode={0: "none", 1: "R", 2: "dist", 3: "abs"}[int(nm.tp_mode)],
            fee_taker=c["fee_taker"], fee_maker=c["fee_maker"], slip=c["slip"], slip_limit=c["slip_limit"],
            warm=warm, end_flat=True, legacy_funding=False)
        st = np.zeros(S_NSTAT)
        kernel.trade_stats(trades, trades.shape[0], st)
        assert np.array_equal(st, res.stats[si, pi, ei]), (sym, pi, ei)


def test_run_twice_same_result_is_deterministic(tmp_path):
    s = make_study(tmp_path, grid=dict(don=[20], ema=[200]), base=None,
                   exits=vx.Exits(sl_mult=2.0, tp_R=2.0), symbols=["ETH"])
    a = s.run("dev", write=False)
    b = s.run("dev", write=False)
    assert np.array_equal(a.stats, b.stats)


def test_demo_script_exit_zero_no_write():
    before = set(VX_DIR.rglob("*.jsonl")) | set(VX_DIR.rglob("*.md"))
    out = subprocess.run([sys.executable, str(DEMO), "--no-write"], capture_output=True, text=True,
                         cwd=str(VX_DIR.parent), timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "基线" in out.stdout and "BTC" in out.stdout
    assert set(VX_DIR.rglob("*.jsonl")) | set(VX_DIR.rglob("*.md")) == before   # --no-write 不落盘


def test_cli_audit_subcommand_prints(tmp_path, capsys):
    s = make_study(tmp_path, symbols=["BTC"], grid=dict(don=[40], ema=[200]), base=None)
    res = vx.main(s, ["audit"])
    assert res is None
    out = capsys.readouterr().out
    assert "前视审计（lookahead）" in out and "预热审计（warmup）" in out
    assert not (tmp_path / "reports").exists()     # audit 子命令不写任何文件


def test_cli_ref_locked_exits_nonzero(tmp_path, capsys):
    s = make_study(tmp_path, symbols=["BTC"], grid=None, base=None)
    with pytest.raises(SystemExit) as ei:
        vx.main(s, ["ref", "--note", "研究者说了运行 holdout"])
    assert ei.value.code == 2
    assert "锁定" in capsys.readouterr().err


def test_cli_trades_writes_csv(tmp_path, capsys):
    s = make_study(tmp_path, symbols=["ETH"], grid=dict(don=[40], ema=[200]), base=None,
                   exits=vx.Exits(sl_mult=2.0, tp_R=2.0))
    vx.main(s, ["trades", "--sym", "ETH"])
    out = capsys.readouterr().out
    assert "逐笔" in out
    csvs = list((tmp_path / "results").glob("e2e_donchian_trades_ETH_*.csv"))
    assert len(csvs) == 1 and csvs[0].read_text(encoding="utf-8").startswith("side,")


def test_new_command_creates_template_and_refuses_overwrite(tmp_path):
    from vx.__main__ import main as cli
    target = tmp_path / "studies_x"
    assert cli(["new", "my_study", "--dir", str(target)]) == 0
    text = (target / "study.py").read_text(encoding="utf-8")
    assert 'name="my_study"' in text and 'hypothesis=""' in text
    compile(text, str(target / "study.py"), "exec")        # 模板语法正确
    assert cli(["new", "my_study", "--dir", str(target)]) == 2
    assert cli(["new", "Bad-Name", "--dir", str(tmp_path / "other")]) == 2


def _load_module(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_exit_grid_every_combo_has_tp_or_trail():
    """示例的出场网格：每组都有止盈或移动止损（否则会报 NO_EXIT_RULE）。"""
    demo = _load_module(DEMO, "donchian_demo_check")
    dicts = demo.study.exits.dicts()
    assert len(dicts) == 8
    assert all(d["tp_R"] is not None or d["trail"] is not None for d in dicts)
    assert demo.study.dir == demo.DEMO_DIR
    assert str(VX_DIR) not in str(demo.DEMO_DIR)            # 输出不写进 vx/examples/


def test_cli_template_has_run_rules_and_exit_rule():
    from vx.__main__ import make_template
    text = make_template("tpl_check")
    assert "先填 hypothesis，再跑" in text and "val 每个研究只跑一次" in text
    assert "tp_R=[2.0, 3.0]" in text and "trail=[None, (2.0, 3.0)]" in text
    compile(text, "study.py", "exec")


