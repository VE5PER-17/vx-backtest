"""pytest 配置。

- 以包名 vx.* 导入（numba 缓存按模块名登记，裸导入 kernel 会把缓存写坏）：只把仓库根目录加进 sys.path。
- 项目：设置了环境变量 VX_PROJECT 就用它（私有模式：真实数据 + 旧引擎对账）；否则在临时目录生成一个
  合成数据的演示项目（`python -m vx init --demo` 同款），整个测试会话共用。
- 依赖真实数据或旧引擎的对账测试不在这里（在使用方的私有测试里）；少数断言用 DEMO 区分两种模式。
"""
import atexit
import os
import shutil
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

DEMO = not os.environ.get("VX_PROJECT")
if DEMO:
    _cache = os.environ.get("VX_DEMO_CACHE")          # 可选：复用已生成的演示项目，省掉每次几秒的生成
    if _cache and os.path.isfile(os.path.join(_cache, "vx.yaml")):
        _dir = _cache
    else:
        _dir = tempfile.mkdtemp(prefix="vx_demo_project_")
        atexit.register(shutil.rmtree, _dir, True)
        from vx.__main__ import init_project
        init_project(_dir, demo=True)
    os.environ["VX_PROJECT"] = _dir                   # 子进程（示例脚本、UI worker）也能找到
# 子进程（示例脚本、import 检查）也要能 import vx
os.environ["PYTHONPATH"] = os.pathsep.join([_ROOT] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])

