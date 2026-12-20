"""docs/TUTORIAL.md 里带 `# recipe:` 标记的代码块：逐个执行，构造 Study 并在 dev 段严格审计下跑通。

只在演示项目（合成数据）上跑：配方用到的币（BTC/ETH/SOL、BTC21/ETH21）在演示数据里都有。
"""
import re
from pathlib import Path

import pytest

from conftest import DEMO

DOC = Path(__file__).resolve().parents[1] / "docs" / "TUTORIAL.md"
_BLOCK = re.compile(r"```python\n# recipe: (\w+)\n(.*?)```", re.S)
RECIPES = dict(_BLOCK.findall(DOC.read_text(encoding="utf-8")))

pytestmark = pytest.mark.skipif(not DEMO, reason="配方只在合成数据的演示项目上跑")


def test_recipes_found():
    assert len(RECIPES) >= 9, sorted(RECIPES)


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_recipe_runs(name, tmp_path, monkeypatch):
    import vx
    monkeypatch.chdir(tmp_path)
    ns: dict = {}
    exec(compile(RECIPES[name], f"TUTORIAL.md#{name}", "exec"), ns)
    study = ns["study"]
    assert isinstance(study, vx.Study)
    study.dir = tmp_path
    if study.control > 50:
        study.control = 50                       # 测试只验证能跑通，抽样数不影响
    res = study.run("dev", audit="strict", write=False)
    assert res.audit["mode"] == "strict"          # strict 下审计不过会直接抛异常
    assert not list(tmp_path.iterdir()), "write=False 不应写任何文件"
    if "use" in ns:                               # 配方 8：结果 API
        best, cell, rows, pf = ns["use"](res)
        assert best and "label" in cell and isinstance(rows, list) and isinstance(pf, dict)
