"""界面（vx.ui）相关的引擎改动：summary 字段、界面运行的输出路由、两个实验记录文件合计试验次数。全部用合成数据。"""
import json
from pathlib import Path

import pytest

from vx import guard
from vx import run as R

from test_run_units import install_fake, mk_study


@pytest.fixture(autouse=True)
def _tmp_access_log(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "ACCESS_LOG", tmp_path / "access_log.jsonl")
    monkeypatch.delenv("VX_ALLOW_REF", raising=False)


def _lines(p: Path) -> list:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_summary_validation_and_storage(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        mk_study(tmp_path, summary=123)
    assert mk_study(tmp_path).summary is None
    assert mk_study(tmp_path, summary="   ").summary is None
    install_fake(monkeypatch, n=600)
    s = mk_study(tmp_path, summary="  突破唐奇安上轨做多。 ")
    res = s.run("dev")
    assert s.summary == "突破唐奇安上轨做多。"
    meta = json.loads(Path(res.results_path).with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["summary"] == "突破唐奇安上轨做多。" and meta["source"] == "cli"
    for k in ("hypothesis", "grid_names", "grid_values", "exit_dicts", "flags", "per_symbol", "data", "costs",
              "audit", "signals_sha1", "min_trades", "ttl"):
        assert k in meta, k
    assert meta["grid_names"] == ["n"] and meta["grid_values"] == [[10, 20]]
    assert all({"level", "code", "text"} <= set(f) for f in meta["flags"])
    assert "## 简介" in Path(res.report_path).read_text(encoding="utf-8")
    rec = _lines(tmp_path / "experiments.jsonl")[0]
    assert rec["source"] == "cli" and rec["results"] == str(res.results_path)


def test_ui_run_routes_outputs_and_counts_trials_across_files(tmp_path, monkeypatch):
    install_fake(monkeypatch, n=600)
    cli = mk_study(tmp_path)
    cli.run("dev")                                           # 命令行：8 个配置
    cli_exp = tmp_path / "experiments.jsonl"
    before = cli_exp.read_bytes()

    ui = mk_study(tmp_path)
    ui._ui = {"overrides": {"grid": {"n": [10, 20]}}, "job": "j1"}
    res = ui.run("dev")
    ui_dir = tmp_path / "results" / "ui"
    assert Path(res.report_path).parent == ui_dir / "reports"
    assert Path(res.results_path).parent == ui_dir / "results"
    assert cli_exp.read_bytes() == before                    # 命令行的记录文件一字节都不动
    ui_recs = _lines(ui_dir / "experiments_ui.jsonl")
    assert len(ui_recs) == 1 and ui_recs[0]["source"] == "ui" and ui_recs[0]["job"] == "j1"
    assert ui_recs[0]["overrides"] == {"grid": {"n": [10, 20]}}
    assert ui_recs[0]["n_trials_cum"] == 16                  # 8（命令行）+ 8（本次）
    meta = json.loads(Path(res.results_path).with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["source"] == "ui" and meta["overrides"] == {"grid": {"n": [10, 20]}}

    cli.run("dev")                                           # 命令行再跑：要把界面那 8 个也算上
    assert _lines(cli_exp)[-1]["n_trials_cum"] == 24
    assert R._prior_trials_all(tmp_path) == 24


def test_ui_worker_rejects_disallowed_overrides(tmp_path):
    from vx.ui.worker import SpecError, build_study
    s = mk_study(tmp_path)
    for bad in ({"phase": "ref"}, {"signals": "x"}, {"grid": {"m": [1]}}, {"grid": {"n": []}},
                {"base": {"n": 99}}):
        with pytest.raises((SpecError, ValueError)):
            build_study(s, bad)
    new = build_study(s, {"grid": {"n": [5, 10, 15]}, "base": {"n": 10}, "symbols": ["BTC"], "costs": "default"})
    assert len(new.params) == 3 and new.symbols == ["BTC"] and new.params[new.base_idx].as_dict() == {"n": 10}
    tmp, one = build_study(s, None, single=(1, 3))
    assert len(one.params) == 1 and len(one.exits) == 1
    assert one.exits.labels()[0] == s.exits.labels()[3] and one.params[0].as_dict() == s.params[1].as_dict()
