# vx-backtest 开发约定

- 撮合语义以 `docs/SEMANTICS.md` 为准。改 `vx/kernel.py` / `vx/sweep.py` / `vx/us/kernel.py` 的撮合行为时，同步改 `tests/pyref.py`（纯 Python 参考实现）和 SEMANTICS.md，并让对账测试通过。
- 稳健性与账户层（`control.py`、`account.py`、`stats.py` 里的 DSR / walk-forward）是撮合之后的事后计算，不得改变任何成交结果。
- 用户可见的报错与报告用中文，写清楚字段、位置（UTC 时间）和怎么改。
- 不在包里写死任何路径或数据：项目相关的东西都从 `vx.yaml`（`vx/project.py`）读。
- 测试：`pytest -q`（默认在临时目录生成合成数据项目）；`docs/TUTORIAL.md` 里 `# recipe:` 代码块由 `tests/test_tutorial.py` 执行，改 API 时同步改文档。
- 可选：`pip install -e ".[xcheck]" && pytest -q tests/xcheck`（vectorbt 交叉核对）。
