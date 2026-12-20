"""指标库（numba）。所有指标都是因果的：第 t 根的结果只用 0..t 的数据；开头不足窗口的部分为 NaN。

约定：
- 输入：一维数组（非 float64 自动转换）。输出：新数组。bool 输入的 shift 填 False，其余填 NaN。
- ema / rma 的起点：从第一个「连续 n 个有效值」的窗口末端开始，种子 = 该窗口的 SMA，之后递推。
  与旧引擎 indicators.ema_sma_seeded / wilder_atr 逐位相同（同样的运算顺序）。
- rolling_mean / rolling_std 用窗口内直接求和（O(n*w)），精度优先；rolling_max / rolling_min 为 O(n) 单调队列。
- 窗口内出现 NaN，则该窗口结果为 NaN。
- pivot_high / pivot_low：摆动点要等右边 right 根走完才能确认，所以结果对齐到确认时刻 t = i + right。
  判定（本库采用，等高处理需研究者确认）：
    pivot_high：h[i] 严格高于左边 left 根，且不低于右边 right 根（h[i] >= h[i+1..i+right]）。
    pivot_low ：l[i] 严格低于左边 left 根，且不高于右边 right 根（l[i] <= l[i+1..i+right]）。
  只能在 i+right 那根使用它；返回 (price, idx)，price[t] = h[i]，idx[t] = i，其余为 NaN / -1。
"""
from __future__ import annotations

import numba as nb
import numpy as np

# 预热倍数：指标需要的 bar 数 ≈ WARM[名字] * n（ema 的 5 倍是 alpha 收敛的经验量级，rma 用 10 倍）
WARM = {"ema": 5, "rma": 10, "sma": 1, "rolling": 1}


def _f64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _check_n(n) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"窗口长度 n 必须是整数，收到 {type(n).__name__}={n!r}。")
    n = int(n)
    if n < 1:
        raise ValueError(f"窗口长度 n 必须 >= 1，收到 {n}。")
    return n


# ---------------------------------------------------------------- 递推类（EMA / RMA / ATR）
@nb.njit(cache=True)
def _ewm_loop(x, out, start, alpha):
    for i in range(start, x.shape[0]):
        out[i] = out[i - 1] + alpha * (x[i] - out[i - 1])


def _seed_start(x: np.ndarray, n: int) -> int:
    """第一个连续 n 个有效值窗口的起点；没有返回 -1。"""
    m = x.shape[0]
    if m < n:
        return -1
    valid = (~np.isnan(x)).astype(np.int64)
    cs = np.concatenate(([0], np.cumsum(valid)))
    cnt = cs[n:] - cs[:-n]
    ok = np.flatnonzero(cnt == n)
    return int(ok[0]) if ok.size else -1


def _seeded(x, n: int, alpha: float) -> np.ndarray:
    x = _f64(x)
    m = x.shape[0]
    out = np.full(m, np.nan)
    s = _seed_start(x, n)
    if s < 0:
        return out
    e = s + n - 1
    out[e] = x[s:e + 1].mean()          # 与旧引擎 x[:n].mean() 同一种求和方式
    _ewm_loop(x, out, e + 1, alpha)
    return out


def ema(x, n: int) -> np.ndarray:
    """指数移动平均，alpha = 2/(n+1)，SMA 种子。"""
    n = _check_n(n)
    return _seeded(x, n, 2.0 / (n + 1))


def rma(x, n: int) -> np.ndarray:
    """Wilder 平滑，alpha = 1/n，SMA 种子。"""
    n = _check_n(n)
    return _seeded(x, n, 1.0 / n)


def true_range(h, l, c) -> np.ndarray:
    """真实波幅。tr[0] = h[0] - l[0]（与旧引擎一致）。"""
    h, l, c = _f64(h), _f64(l), _f64(c)
    m = h.shape[0]
    tr = np.empty(m, dtype=np.float64)
    if m == 0:
        return tr
    tr[0] = h[0] - l[0]
    prev_c = c[:-1]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - prev_c), np.abs(l[1:] - prev_c)))
    return tr


def atr(h, l, c, n: int = 14) -> np.ndarray:
    """Wilder ATR = rma(true_range)，与旧引擎 indicators.wilder_atr 逐位相同。"""
    return rma(true_range(h, l, c), n)


def rsi(c, n: int = 14) -> np.ndarray:
    """Wilder RSI。涨跌幅的 RMA 与 SMA 种子；al == 0 且 ag == 0 时取 50，al == 0 时为 100。"""
    n = _check_n(n)
    c = _f64(c)
    m = c.shape[0]
    d = np.full(m, np.nan)
    if m > 1:
        d[1:] = c[1:] - c[:-1]
    up = np.maximum(d, 0.0)            # np.maximum 会传播 NaN
    dn = np.maximum(-d, 0.0)
    ag = rma(up, n)
    al = rma(dn, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100.0 - 100.0 / (1.0 + ag / al)
    out = np.where((al == 0) & (ag == 0), 50.0, out)
    return out


# ---------------------------------------------------------------- 滚动窗口
@nb.njit(cache=True)
def _rolling_ext(x, n, is_max):
    m = x.shape[0]
    out = np.full(m, np.nan)
    dq = np.empty(m, dtype=np.int64)
    head = 0
    tail = 0
    nan_cnt = 0
    for i in range(m):
        v = x[i]
        if np.isnan(v):
            nan_cnt += 1
        else:
            if is_max:
                while tail > head and x[dq[tail - 1]] <= v:
                    tail -= 1
            else:
                while tail > head and x[dq[tail - 1]] >= v:
                    tail -= 1
            dq[tail] = i
            tail += 1
        j = i - n
        if j >= 0:
            vj = x[j]
            if np.isnan(vj):
                nan_cnt -= 1
            elif tail > head and dq[head] == j:
                head += 1
        if i >= n - 1 and nan_cnt == 0 and tail > head:
            out[i] = x[dq[head]]
    return out


def rolling_max(x, n: int) -> np.ndarray:
    """窗口最大值（含当前 bar）。窗口内有 NaN 则为 NaN。"""
    n = _check_n(n)
    return _rolling_ext(_f64(x), n, True)


def rolling_min(x, n: int) -> np.ndarray:
    """窗口最小值（含当前 bar）。窗口内有 NaN 则为 NaN。"""
    n = _check_n(n)
    return _rolling_ext(_f64(x), n, False)


@nb.njit(cache=True)
def _roll_mean_std(x, n, want_std):
    m = x.shape[0]
    out = np.full(m, np.nan)
    for i in range(n - 1, m):
        s = 0.0
        bad = False
        for k in range(i - n + 1, i + 1):
            v = x[k]
            if np.isnan(v):
                bad = True
                break
            s += v
        if bad:
            continue
        mu = s / n
        if want_std:
            if n < 2:
                continue
            ss = 0.0
            for k in range(i - n + 1, i + 1):
                d = x[k] - mu
                ss += d * d
            out[i] = np.sqrt(ss / (n - 1))
        else:
            out[i] = mu
    return out


def rolling_mean(x, n: int) -> np.ndarray:
    """窗口均值（含当前 bar）。"""
    n = _check_n(n)
    return _roll_mean_std(_f64(x), n, False)


def rolling_std(x, n: int) -> np.ndarray:
    """窗口样本标准差（ddof=1）。n < 2 时全部为 NaN。"""
    n = _check_n(n)
    return _roll_mean_std(_f64(x), n, True)


def sma(x, n: int) -> np.ndarray:
    """简单移动平均（同 rolling_mean）。"""
    return rolling_mean(x, n)


# ---------------------------------------------------------------- 移位 / 比较
def shift(x, k: int) -> np.ndarray:
    """向后错位 k 根（k >= 0）：前 k 根为 NaN（bool 数组为 False）。k < 0 直接报错。"""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"shift 的 k 必须是整数，收到 {k!r}。")
    k = int(k)
    if k < 0:
        raise ValueError(f"shift 负数 = 使用未来数据：收到 k={k}，已拒绝。请改用 k>=0（前 k 根为 NaN / False）。")
    a = np.asarray(x)
    m = a.shape[0]
    if a.dtype == bool:
        out = np.zeros(m, dtype=bool)
        if k < m:
            out[k:] = a[:m - k]
        return out
    a = _f64(a)
    out = np.full(m, np.nan)
    if k < m:
        out[k:] = a[:m - k]
    return out


def prev_max(x, n: int) -> np.ndarray:
    """上一根为止的 n 根最高值：shift(rolling_max(x, n), 1)。"""
    return shift(rolling_max(x, n), 1)


def prev_min(x, n: int) -> np.ndarray:
    """上一根为止的 n 根最低值：shift(rolling_min(x, n), 1)。"""
    return shift(rolling_min(x, n), 1)


def _pair(a, b):
    A = np.asarray(a, dtype=np.float64)
    B = np.asarray(b, dtype=np.float64)
    if A.ndim == 0 and B.ndim == 0:
        raise ValueError("crossover / crossunder 至少有一个参数必须是数组。")
    if A.ndim == 0:
        A = np.full(B.shape[0], float(A))
    elif B.ndim == 0:
        B = np.full(A.shape[0], float(B))
    elif A.shape != B.shape:
        raise ValueError(f"crossover 两个数组长度不一致：{A.shape} vs {B.shape}。")
    return A, B


def crossover(a, b) -> np.ndarray:
    """a 上穿 b：a[t] > b[t] 且 a[t-1] <= b[t-1]。第 0 根为 False；NaN 为 False。"""
    A, B = _pair(a, b)
    out = np.zeros(A.shape[0], dtype=bool)
    if A.shape[0] > 1:
        out[1:] = (A[1:] > B[1:]) & (A[:-1] <= B[:-1])
    return out


def crossunder(a, b) -> np.ndarray:
    """a 下穿 b：a[t] < b[t] 且 a[t-1] >= b[t-1]。第 0 根为 False；NaN 为 False。"""
    A, B = _pair(a, b)
    out = np.zeros(A.shape[0], dtype=bool)
    if A.shape[0] > 1:
        out[1:] = (A[1:] < B[1:]) & (A[:-1] >= B[:-1])
    return out


# ---------------------------------------------------------------- 摆动点
@nb.njit(cache=True)
def _pivot_loop(x, left, right, is_high):
    m = x.shape[0]
    price = np.full(m, np.nan)
    idx = np.full(m, -1, dtype=np.int64)
    for i in range(left, m - right):
        v = x[i]
        if np.isnan(v):
            continue
        ok = True
        for k in range(i - left, i):
            if is_high:
                if not (v > x[k]):
                    ok = False
                    break
            else:
                if not (v < x[k]):
                    ok = False
                    break
        if not ok:
            continue
        for k in range(i + 1, i + right + 1):
            if is_high:
                if not (v >= x[k]):
                    ok = False
                    break
            else:
                if not (v <= x[k]):
                    ok = False
                    break
        if ok:
            t = i + right
            price[t] = v
            idx[t] = i
    return price, idx


def _check_lr(left, right):
    for name, v in (("left", left), ("right", right)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
            raise ValueError(f"pivot 的 {name} 必须是 >= 0 的整数，收到 {v!r}。")
    return int(left), int(right)


def pivot_high(h, left: int, right: int):
    """摆动高点（见模块 docstring 的判定）。返回 (price, idx)，对齐到确认时刻 i+right。"""
    left, right = _check_lr(left, right)
    return _pivot_loop(_f64(h), left, right, True)


def pivot_low(l, left: int, right: int):
    """摆动低点（见模块 docstring 的判定）。返回 (price, idx)，对齐到确认时刻 i+right。"""
    left, right = _check_lr(left, right)
    return _pivot_loop(_f64(l), left, right, False)
