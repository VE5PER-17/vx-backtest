"""指标库（numba）。基础指标：ema / rma / sma / atr / rsi / 滚动窗口 / shift / 摆动点；
组合指标：macd / bbands / kama / adx / supertrend / rolling_vwap。所有指标都是因果的：第 t 根的结果只用 0..t 的数据；开头不足窗口的部分为 NaN。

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


# ---------------------------------------------------------------- 组合指标（都由上面的基础指标拼成，因果）
def macd(c, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD：line = ema(c, fast) − ema(c, slow)；signal = ema(line, signal)；hist = line − signal。
    ema 用本库约定（SMA 种子），与 TradingView 的种子方式不同，开头一段数值会有差异，收敛后一致。"""
    fast, slow, signal = _check_n(fast), _check_n(slow), _check_n(signal)
    if fast >= slow:
        raise ValueError(f"macd 要求 fast < slow，收到 fast={fast}, slow={slow}。")
    line = ema(c, fast) - ema(c, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


@nb.njit(cache=True)
def _roll_pstd(x, n):
    m = x.shape[0]
    out = np.full(m, np.nan)
    for i in range(n - 1, m):
        s = 0.0
        bad = False
        for k in range(i - n + 1, i + 1):
            if np.isnan(x[k]):
                bad = True
                break
            s += x[k]
        if bad:
            continue
        mu = s / n
        ss = 0.0
        for k in range(i - n + 1, i + 1):
            d = x[k] - mu
            ss += d * d
        out[i] = np.sqrt(ss / n)
    return out


def bbands(c, n: int = 20, k: float = 2.0):
    """布林带：mid = sma(c, n)，upper / lower = mid ± k × 总体标准差（ddof=0，与 TradingView 相同）。"""
    n = _check_n(n)
    c = _f64(c)
    mid = rolling_mean(c, n)
    sd = _roll_pstd(c, n)
    return mid, mid + k * sd, mid - k * sd


@nb.njit(cache=True)
def _kama_loop(c, n, fast_sc, slow_sc):
    m = c.shape[0]
    out = np.full(m, np.nan)
    run = 0                        # 连续有效值个数
    for t in range(m):
        if np.isnan(c[t]):
            run = 0
            continue
        run += 1
        if run < n + 1:
            continue
        if run == n + 1:
            out[t - 1] = c[t - 1]  # 种子：第一个完整窗口前一根的收盘
        vol = 0.0
        for k in range(t - n + 1, t + 1):
            vol += abs(c[k] - c[k - 1])
        er = abs(c[t] - c[t - n]) / vol if vol > 0 else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        out[t] = out[t - 1] + sc * (c[t] - out[t - 1])
    return out


def kama(c, n: int = 10, fast: int = 2, slow: int = 30) -> np.ndarray:
    """Kaufman 自适应均线：ER = |c[t] − c[t−n]| / Σ|Δc|（n 根）；sc = (ER·(2/(fast+1) − 2/(slow+1)) + 2/(slow+1))²。
    种子 = 第一个完整窗口前一根的收盘；输入出现 NaN 后重新种子。"""
    n, fast, slow = _check_n(n), _check_n(fast), _check_n(slow)
    return _kama_loop(_f64(c), n, 2.0 / (fast + 1), 2.0 / (slow + 1))


def adx(h, l, c, n: int = 14):
    """Wilder ADX。返回 (adx, plus_di, minus_di)。+DM / −DM / TR 用 rma（SMA 种子；比值与 Wilder 的求和种子相同）。"""
    n = _check_n(n)
    h, l, c = _f64(h), _f64(l), _f64(c)
    m = h.shape[0]
    up = np.full(m, np.nan)
    dn = np.full(m, np.nan)
    if m > 1:
        u = h[1:] - h[:-1]
        d = l[:-1] - l[1:]
        up[1:] = np.where((u > d) & (u > 0), u, 0.0)
        dn[1:] = np.where((d > u) & (d > 0), d, 0.0)
    tr = true_range(h, l, c)
    tr[0] = np.nan                       # 第 0 根没有 ±DM，TR 同样从第 1 根开始，三者对齐
    atr_ = rma(tr, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = 100.0 * rma(up, n) / atr_
        mdi = 100.0 * rma(dn, n) / atr_
        s = pdi + mdi
        dx = np.where(s > 0, 100.0 * np.abs(pdi - mdi) / np.where(s > 0, s, 1.0), 0.0)
    dx = np.where(np.isnan(pdi) | np.isnan(mdi), np.nan, dx)
    return rma(dx, n), pdi, mdi


@nb.njit(cache=True)
def _supertrend_loop(hl2, c, atr_, mult):
    m = c.shape[0]
    line = np.full(m, np.nan)
    trend = np.zeros(m, dtype=np.int8)
    up_p = np.nan
    dn_p = np.nan
    tr_p = 0
    for t in range(m):
        a = atr_[t]
        if np.isnan(a) or np.isnan(c[t]):
            up_p = np.nan
            dn_p = np.nan
            tr_p = 0
            continue
        up = hl2[t] - mult * a
        dn = hl2[t] + mult * a
        if tr_p != 0:
            if c[t - 1] > up_p:
                up = max(up, up_p)
            if c[t - 1] < dn_p:
                dn = min(dn, dn_p)
            if tr_p == -1 and c[t] > dn_p:
                tr = 1
            elif tr_p == 1 and c[t] < up_p:
                tr = -1
            else:
                tr = tr_p
        else:
            tr = 1
        line[t] = up if tr == 1 else dn
        trend[t] = tr
        up_p, dn_p, tr_p = up, dn, tr
    return line, trend


def supertrend(h, l, c, n: int = 10, mult: float = 3.0):
    """Supertrend（TradingView 同款递推）。返回 (line, trend)，trend = +1 多 / −1 空 / 0 无定义。
    ATR 用 Wilder ATR（本库 atr）。递推有路径依赖：起点不同，开头一段可能不同，之后收敛。"""
    n = _check_n(n)
    h, l, c = _f64(h), _f64(l), _f64(c)
    return _supertrend_loop((h + l) / 2.0, c, atr(h, l, c, n), float(mult))


@nb.njit(cache=True)
def _roll_vwap(tp, v, n):
    m = tp.shape[0]
    out = np.full(m, np.nan)
    for i in range(n - 1, m):
        sv = 0.0
        spv = 0.0
        bad = False
        for k in range(i - n + 1, i + 1):
            if np.isnan(tp[k]) or np.isnan(v[k]):
                bad = True
                break
            sv += v[k]
            spv += tp[k] * v[k]
        if not bad and sv > 0:
            out[i] = spv / sv
    return out


def rolling_vwap(h, l, c, vol, n: int) -> np.ndarray:
    """滚动 VWAP：n 根（含当根）典型价 (h+l+c)/3 按成交量加权。窗口成交量为 0 → NaN。"""
    n = _check_n(n)
    h, l, c, vol = _f64(h), _f64(l), _f64(c), _f64(vol)
    return _roll_vwap((h + l + c) / 3.0, vol, n)
