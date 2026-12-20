"""numba 内核（kernel.run_one）与独立纯 Python 实现（pyref.run_one_py）逐笔对账。

两份实现由不同的人只依据 SEMANTICS.md 各自写成；任何不一致 = 至少一个有 bug。
整数类字段（方向、各 bar 下标、原因、gap、partial、maker）和全部计数器必须完全相同；
浮点字段相对误差 <= 1e-9（绝对值很小时用绝对误差 1e-12 × 成交价）。
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # 仓库根目录
sys.path.insert(0, HERE)

from vx import _layout as LY          # noqa: E402
from vx import kernel                 # noqa: E402
import fuzz_inputs                    # noqa: E402
import pyref                          # noqa: E402

N_CASES = int(os.environ.get("VX_FUZZ_CASES", "2000"))
INT_COLS = [LY.T_SIDE, LY.T_SIG_BAR, LY.T_ENTRY_BAR, LY.T_EXIT_BAR, LY.T_REASON, LY.T_GAP, LY.T_PARTIAL, LY.T_MAKER]
FLT_COLS = [c for c in range(LY.T_NCOL) if c not in INT_COLS]


def _run_kernel(case):
    n = len(case["C"])
    cap = int(np.count_nonzero(case["sig"])) + 2
    trades = np.zeros((cap, LY.T_NCOL))
    info = np.zeros(LY.I_NINFO, dtype=np.int64)
    nt = kernel.run_one(case["ts"], case["O"], case["H"], case["L"], case["C"], case["sig"], case["px"],
                        case["sl"], case["tp"], case["atr"], case["xl"], case["xs"], case["rate"],
                        case["entry_mode"], case["ttl"], case["sl_abs"], case["tp_mode"], case["use_x"],
                        case["fee_taker"], case["fee_maker"], case["slip"], case["slip_limit"],
                        case["warm"], case["end_flat"], case["legacy_funding"], case["cfg"], trades, info)
    assert n > 0
    return trades[:nt].copy(), info


def _compare(seed):
    case = fuzz_inputs.make_case(seed)
    tr_py, info_py = pyref.run_one_py(**case)
    tr_nb, info_nb = _run_kernel(case)
    tag = f"seed={seed} {fuzz_inputs.describe(case)}"
    assert len(tr_py) == len(tr_nb), f"{tag}: 成交笔数不同 py={len(tr_py)} nb={len(tr_nb)}"
    bad = np.flatnonzero(np.asarray(info_py) != np.asarray(info_nb))
    assert bad.size == 0, f"{tag}: 计数器不同 " + ", ".join(
        f"{LY.INFO_NAMES[i]} py={info_py[i]} nb={info_nb[i]}" for i in bad)
    if len(tr_py) == 0:
        return 0, 0.0
    for c in INT_COLS:
        d = np.flatnonzero(tr_py[:, c] != tr_nb[:, c])
        assert d.size == 0, f"{tag}: 第 {d[0]} 笔 {LY.TRADE_COLS[c]} 不同 py={tr_py[d[0], c]} nb={tr_nb[d[0], c]}"
    worst = 0.0
    scale = np.abs(tr_py[:, LY.T_ENTRY_FILL])
    for c in FLT_COLS:
        a, b = tr_py[:, c], tr_nb[:, c]
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        assert np.array_equal(nan_a, nan_b), f"{tag}: {LY.TRADE_COLS[c]} 的 NaN 位置不同"
        ok = ~nan_a
        diff = np.abs(a[ok] - b[ok])
        tol = np.maximum(1e-9 * np.abs(a[ok]), 1e-12 * scale[ok])
        over = np.flatnonzero(diff > tol)
        assert over.size == 0, (f"{tag}: 第 {np.flatnonzero(ok)[over[0]]} 笔 {LY.TRADE_COLS[c]} 不同 "
                                f"py={a[ok][over[0]]!r} nb={b[ok][over[0]]!r}")
        denom = np.maximum(np.abs(a[ok]), 1e-300)
        if diff.size:
            worst = max(worst, float(np.max(np.where(np.abs(a[ok]) > 1e-9 * scale[ok], diff / denom, 0.0))))
    return len(tr_py), worst


def test_kernel_equals_pyref_fuzz():
    total, worst, modes = 0, 0.0, {}
    for seed in range(N_CASES):
        n, w = _compare(seed)
        total += n
        worst = max(worst, w)
    print(f"\n对账场景 {N_CASES} 个，成交 {total} 笔，浮点字段最大相对误差 {worst:.3e}")
    assert total > 10000


@pytest.mark.parametrize("seed", [3, 17, 101])
def test_single_cases(seed):
    _compare(seed)
