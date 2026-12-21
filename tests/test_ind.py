"""指标库测试：与 pandas / 朴素实现对照、截断不变性（因果性）。只使用 dev 段数据。"""
import sys

import numpy as np
import pandas as pd
import pytest

from vx import config as cfg
from vx import ind
from vx.data import load_bars

CUT = 1719792000000


def _rand(n=400, seed=1, nan_at=(37, 150)):
    rng = np.random.default_rng(seed)
    x = 100 + np.cumsum(rng.normal(0, 1, n))
    for k in nan_at:
        if k < n:
            x[k] = np.nan
    return x


def _hlc(n=400, seed=2):
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, 1, n))
    h = c + np.abs(rng.normal(0, 0.8, n))
    l = c - np.abs(rng.normal(0, 0.8, n))
    o = c + rng.normal(0, 0.3, n)
    h = np.maximum(h, np.maximum(o, c))
    l = np.minimum(l, np.minimum(o, c))
    return h, l, c


# ---------------------------------------------------------------- 与旧引擎逐位相同（真实 dev 数据）


# ---------------------------------------------------------------- 与 pandas 对照
@pytest.mark.parametrize("n", [1, 2, 5, 20])
def test_rolling_max_min_vs_pandas(n):
    x = _rand()
    s = pd.Series(x)
    assert np.array_equal(ind.rolling_max(x, n), s.rolling(n, min_periods=n).max().to_numpy(), equal_nan=True)
    assert np.array_equal(ind.rolling_min(x, n), s.rolling(n, min_periods=n).min().to_numpy(), equal_nan=True)


@pytest.mark.parametrize("n", [2, 5, 20])
def test_rolling_mean_std_sma_vs_pandas(n):
    x = _rand()
    s = pd.Series(x)
    np.testing.assert_allclose(ind.rolling_mean(x, n), s.rolling(n, min_periods=n).mean().to_numpy(),
                               rtol=1e-10, atol=1e-12, equal_nan=True)
    # 标准差的参照用逐窗口精确计算：pandas 的滚动方差是累加算法，误差随版本变化（2.3 在 n=2 时可到 1e-9）
    from numpy.lib.stride_tricks import sliding_window_view
    exact = np.full(x.shape[0], np.nan)
    exact[n - 1:] = sliding_window_view(x, n).std(axis=1, ddof=1)
    np.testing.assert_allclose(ind.rolling_std(x, n), exact, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(ind.sma(x, n), s.rolling(n, min_periods=n).mean().to_numpy(),
                               rtol=1e-10, atol=1e-12, equal_nan=True)


def test_rolling_std_window_one_is_nan():
    assert np.all(np.isnan(ind.rolling_std(_rand(), 1)))


def test_prev_max_is_shifted_rolling_max():
    x = _rand()
    assert np.array_equal(ind.prev_max(x, 7), pd.Series(x).rolling(7, min_periods=7).max().shift(1).to_numpy(),
                          equal_nan=True)


def test_shift_matches_numpy_and_bool_fill():
    x = _rand(50)
    sh = ind.shift(x, 3)
    assert np.all(np.isnan(sh[:3])) and np.array_equal(sh[3:], x[:-3], equal_nan=True)
    bo = np.arange(10) % 2 == 0
    out = ind.shift(bo, 2)
    assert out.dtype == bool and not out[:2].any() and np.array_equal(out[2:], bo[:-2])


def test_shift_negative_raises():
    with pytest.raises(ValueError) as ei:
        ind.shift(_rand(), -1)
    assert "使用未来数据" in str(ei.value)


# ---------------------------------------------------------------- 朴素实现对照
def _naive_rsi(c, n):
    c = np.asarray(c, float)
    m = len(c)
    out = np.full(m, np.nan)
    up = np.full(m, np.nan)
    dn = np.full(m, np.nan)
    for i in range(1, m):
        d = c[i] - c[i - 1]
        up[i] = max(d, 0.0)
        dn[i] = max(-d, 0.0)
    if m <= n:
        return out
    ag = np.mean(up[1:n + 1])
    al = np.mean(dn[1:n + 1])
    out[n] = 100 - 100 / (1 + ag / al) if al else 100.0
    for i in range(n + 1, m):
        ag = (ag * (n - 1) + up[i]) / n
        al = (al * (n - 1) + dn[i]) / n
        out[i] = 100 - 100 / (1 + ag / al) if al else 100.0
    return out


def test_rsi_vs_naive_wilder():
    c = 100 + np.cumsum(np.random.default_rng(3).normal(0, 1, 300))
    np.testing.assert_allclose(ind.rsi(c, 14), _naive_rsi(c, 14), rtol=1e-10, atol=1e-10, equal_nan=True)


def _naive_pivot(x, left, right, is_high):
    x = np.asarray(x, float)
    m = len(x)
    price = np.full(m, np.nan)
    idx = np.full(m, -1)
    for i in range(left, m - right):
        v = x[i]
        if np.isnan(v):
            continue
        lf = x[i - left:i]
        rt = x[i + 1:i + right + 1]
        if is_high:
            ok = np.all(v > lf) and np.all(v >= rt)
        else:
            ok = np.all(v < lf) and np.all(v <= rt)
        if ok:
            price[i + right] = v
            idx[i + right] = i
    return price, idx


@pytest.mark.parametrize("left,right", [(1, 1), (3, 2), (5, 5)])
def test_pivot_vs_naive(left, right):
    h, l, _ = _hlc(500)
    p, i = ind.pivot_high(h, left, right)
    pn, inn = _naive_pivot(h, left, right, True)
    assert np.array_equal(p, pn, equal_nan=True) and np.array_equal(i, inn)
    p, i = ind.pivot_low(l, left, right)
    pn, inn = _naive_pivot(l, left, right, False)
    assert np.array_equal(p, pn, equal_nan=True) and np.array_equal(i, inn)


def test_pivot_confirmed_only_at_i_plus_right():
    h = np.array([1, 2, 5, 3, 2, 1, 1, 1], float)
    p, i = ind.pivot_high(h, 2, 2)
    t = np.flatnonzero(~np.isnan(p))
    assert list(t) == [4] and i[4] == 2 and p[4] == 5


def test_crossover_basic():
    a = np.array([1, 2, 3, 2, 4], float)
    assert list(ind.crossover(a, 2.5)) == [False, False, True, False, True]
    assert list(ind.crossunder(a, 2.5)) == [False, False, False, True, False]
    with pytest.raises(ValueError):
        ind.crossover(1.0, 2.0)


# ---------------------------------------------------------------- 截断不变性（因果性）
def _cases():
    x = _rand(300)
    h, l, c = _hlc(300)
    return {
        "ema": lambda a: ind.ema(a["x"], 20),
        "rma": lambda a: ind.rma(a["x"], 14),
        "sma": lambda a: ind.sma(a["x"], 5),
        "atr": lambda a: ind.atr(a["h"], a["l"], a["c"], 14),
        "rsi": lambda a: ind.rsi(a["c"], 14),
        "rmax": lambda a: ind.rolling_max(a["x"], 6),
        "rmin": lambda a: ind.rolling_min(a["x"], 6),
        "rmean": lambda a: ind.rolling_mean(a["x"], 6),
        "rstd": lambda a: ind.rolling_std(a["x"], 6),
        "prev_max": lambda a: ind.prev_max(a["x"], 6),
        "shift": lambda a: ind.shift(a["x"], 4),
        "pivot_high": lambda a: ind.pivot_high(a["h"], 3, 2)[0],
        "pivot_low": lambda a: ind.pivot_low(a["l"], 3, 2)[0],
        "pivot_idx": lambda a: ind.pivot_high(a["h"], 3, 2)[1].astype(float),
        "cross": lambda a: ind.crossover(a["x"], a["c"]).astype(float),
    }, {"x": x, "h": h, "l": l, "c": c}


@pytest.mark.parametrize("name", list(_cases()[0]))
def test_truncation_invariance(name):
    fns, arrs = _cases()
    f = fns[name]
    full = f(arrs)
    for cut in (1, 7, 50, 151, 299):
        part = f({k: v[:cut] for k, v in arrs.items()})
        assert np.array_equal(part, full[:cut], equal_nan=True), f"{name} 在 cut={cut} 处偷看了未来数据"


def test_truncation_invariance_real_dev_ema_atr():
    b = load_bars("ETH", "1H", "dev")
    cut = 5000
    full = ind.atr(np.asarray(b.h), np.asarray(b.l), np.asarray(b.c), 14)
    part = ind.atr(np.asarray(b.h)[:cut], np.asarray(b.l)[:cut], np.asarray(b.c)[:cut], 14)
    assert np.array_equal(part, full[:cut], equal_nan=True)
    assert np.array_equal(ind.ema(np.asarray(b.c)[:cut], 50), ind.ema(b.c, 50)[:cut], equal_nan=True)
