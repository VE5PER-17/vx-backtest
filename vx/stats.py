"""vx 统计模块。

从每次运行的统计向量（S_* 列，定义见 vx/_layout.py）推导各项指标，并提供：
按月聚类的 t 值、block bootstrap 置信区间、月度 Sharpe、权益曲线、按年汇总、
参数网格的平台分、DSR、dev 段滚动前推，以及「不利事实」标记 make_flags。

只依赖 numpy 与标准库（不 import pandas / scipy）。
约定：无定义的量一律返回 NaN，不报错、不出 warning。
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ._layout import (
    S_MAKER,
    S_MAX_CONSEC_LOSS,
    S_N,
    S_N_BE,
    S_N_END,
    S_N_LONG,
    S_N_SHORT,
    S_N_SIG,
    S_N_SL,
    S_N_TIME,
    S_N_TP,
    S_N_TRAIL,
    S_NSTAT,
    S_SUM_BARS,
    S_SUM_FEE_BP,
    S_SUM_FUND_BP,
    S_SUM_GROSS_BP,
    S_SUM_NEG_R,
    S_SUM_POS_R,
    S_SUM_R,
    S_SUM_R2,
    S_SUM_RET_BP,
    S_SUM_SLIP_BP,
    S_WINS,
)

_NAN = float("nan")


# ---------------------------------------------------------------- 内部工具

def _unwrap(x):
    """0 维数组转为标量；更高维原样返回。"""
    return np.asarray(x)[()]


def _div(a, b):
    """逐元素 a / b；b 为 0 或 NaN 时结果为 NaN（不报 warning）。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = b != 0
    return np.where(ok, a / np.where(ok, b, 1.0), np.nan)


def _as_1d(x, name):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} 必须是一维数组，实际形状 {a.shape}")
    return a


def _vec_k(x, k, name):
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.size != k:
        raise ValueError(f"{name} 长度 {a.size} 与 symbols 个数 {k} 不一致")
    return a


def _month_mats(month_R, month_n, k):
    mr = np.asarray(month_R, dtype=float)
    mn = np.asarray(month_n, dtype=float)
    if mr.ndim != 2 or mr.shape[0] != k or mn.shape != mr.shape:
        raise ValueError(
            f"month_R / month_n 必须是 [n_sym={k}, M] 形状，实际 {mr.shape} / {mn.shape}"
        )
    return mr, mn


# ---------------------------------------------------------------- 指标推导

def derive(stats) -> dict:
    """从统计向量推导指标。

    输入 stats 形状 [..., S_NSTAT]，每个输出值形状为 [...]。
    n=0 时比例与均值类全部为 NaN；n=1 时 std_R、t_R 为 NaN；std_R = 0 时 t_R 为 NaN。
    pf = 盈利之和 / 亏损之和绝对值；没有亏损 → inf；n=0 → NaN。
    恒等式：mean_ret_bp == gross_bp - cost_bp（浮点误差内）。
    """
    s = np.asarray(stats, dtype=float)
    if s.ndim < 1 or s.shape[-1] != S_NSTAT:
        raise ValueError(f"stats 最后一维必须是 S_NSTAT={S_NSTAT}，实际形状 {s.shape}")

    def col(k):
        return s[..., k]

    with np.errstate(all="ignore"):
        n = col(S_N)
        sum_R = col(S_SUM_R)
        mean_R = _div(sum_R, n)
        ss = col(S_SUM_R2) - _div(sum_R * sum_R, n)
        var = np.where(n >= 2, _div(ss, n - 1.0), np.nan)
        var = np.where(var < 0, 0.0, var)  # 浮点误差造成的负方差
        std_R = np.sqrt(var)
        t_R = _div(mean_R, _div(std_R, np.sqrt(n)))

        pos = col(S_SUM_POS_R)
        loss = -col(S_SUM_NEG_R)  # 亏损绝对值，>= 0
        pf = np.where(n > 0, np.where(loss > 0, _div(pos, loss), np.inf), np.nan)

        slip_bp = _div(col(S_SUM_SLIP_BP), n)
        fee_bp = _div(col(S_SUM_FEE_BP), n)
        fund_bp = _div(col(S_SUM_FUND_BP), n)
        gross_bp = _div(col(S_SUM_GROSS_BP), n)
        cost_bp = slip_bp + fee_bp + fund_bp

        out = {
            "n": n,
            "n_long": col(S_N_LONG),
            "n_short": col(S_N_SHORT),
            "win_rate": _div(col(S_WINS), n),
            "mean_R": mean_R,
            "std_R": std_R,
            "t_R": t_R,
            "sum_R": sum_R,
            "pf": pf,
            "mean_ret_bp": _div(col(S_SUM_RET_BP), n),
            "gross_bp": gross_bp,
            "slip_bp": slip_bp,
            "fee_bp": fee_bp,
            "fund_bp": fund_bp,
            "cost_bp": cost_bp,
            "avg_bars": _div(col(S_SUM_BARS), n),
            "max_consec_loss": col(S_MAX_CONSEC_LOSS),
            "maker_frac": _div(col(S_MAKER), n),
            "frac_sl": _div(col(S_N_SL), n),
            "frac_be": _div(col(S_N_BE), n),
            "frac_trail": _div(col(S_N_TRAIL), n),
            "frac_tp": _div(col(S_N_TP), n),
            "frac_time": _div(col(S_N_TIME), n),
            "frac_sig": _div(col(S_N_SIG), n),
            "frac_end": _div(col(S_N_END), n),
        }
    return {k: _unwrap(v) for k, v in out.items()}


# ---------------------------------------------------------------- 按月聚类 t

def cluster_t(month_R, month_n):
    """按月聚类的稳健 t 值（交易有聚集，逐笔 t 会高估显著性）。

    输入形状 [..., M]：每月的 R 合计与笔数。只用 month_n > 0 的月份（个数 Mk）。
    N = Σn，mean = ΣS/N，resid_m = S_m - n_m * mean，
    se = sqrt(Mk/(Mk-1) * Σ resid_m²) / N，t = mean / se。
    Mk < 2 或 se == 0 → NaN。返回 (t, Mk)。
    """
    r = np.asarray(month_R, dtype=float)
    nm = np.asarray(month_n, dtype=float)
    if r.shape != nm.shape:
        raise ValueError(f"month_R 与 month_n 形状不一致：{r.shape} vs {nm.shape}")
    if r.ndim < 1:
        raise ValueError("cluster_t 至少需要一维输入（[..., M]）")
    with np.errstate(all="ignore"):
        mask = nm > 0
        mk = mask.sum(axis=-1)
        big_n = np.where(mask, nm, 0.0).sum(axis=-1)
        big_s = np.where(mask, r, 0.0).sum(axis=-1)
        mean = _div(big_s, big_n)
        resid = np.where(mask, r - nm * mean[..., None], 0.0)
        ss = (resid * resid).sum(axis=-1)
        valid = mk >= 2
        fac = np.where(valid, mk / np.where(valid, mk - 1, 1), np.nan)
        se = _div(np.sqrt(fac * ss), big_n)
        t = _div(mean, se)
    return _unwrap(t), _unwrap(mk)


# ---------------------------------------------------------------- Student t 的双侧 p 值

def _betacf(a, b, x):
    """连分式（Lentz 方法），用于不完全 beta 函数。"""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 20000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def _betainc(a, b, x, xc):
    """正则化不完全 beta I_x(a, b)；xc = 1 - x 由调用方给出以保精度。"""
    if x <= 0.0:
        return 0.0
    if xc <= 0.0:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
           + a * math.log(x) + b * math.log(xc))
    front = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, xc) / b


def _t_pvalue_scalar(t, df):
    if math.isnan(t) or math.isnan(df) or df <= 0:
        return _NAN
    if math.isinf(t):
        return 0.0
    if math.isinf(df):
        return math.erfc(abs(t) / math.sqrt(2.0))
    t2 = t * t
    if t2 == 0.0:
        return 1.0
    # 双侧 p = I_{df/(df+t²)}(df/2, 1/2)
    x = df / (df + t2)
    xc = t2 / (df + t2)
    return _betainc(df / 2.0, 0.5, x, xc)


_t_pvalue_vec = np.vectorize(_t_pvalue_scalar, otypes=[float])


def t_pvalue(t, df):
    """Student t 的双侧 p 值（自实现，与 scipy.stats.t.sf 的 2 倍对照到 1e-8）。"""
    return _unwrap(_t_pvalue_vec(np.asarray(t, dtype=float), np.asarray(df, dtype=float)))


# ---------------------------------------------------------------- bootstrap / Sharpe

def block_bootstrap_ci(month_R, month_n, n_boot=2000, seed=0, alpha=0.05):
    """按月整块重抽样的分位数置信区间，统计量 = ΣS / Σn（即逐笔平均 R）。

    只用 month_n > 0 的月份；有放回抽 Mk 个月，共 n_boot 次。Mk < 2 → (NaN, NaN)。
    """
    r = _as_1d(month_R, "month_R")
    nm = _as_1d(month_n, "month_n")
    if r.shape != nm.shape:
        raise ValueError("month_R 与 month_n 长度不一致")
    keep = nm > 0
    r = r[keep]
    nm = nm[keep]
    mk = r.size
    if mk < 2:
        return (_NAN, _NAN)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, mk, size=(int(n_boot), mk))
    stat = _div(r[idx].sum(axis=1), nm[idx].sum(axis=1))
    stat = stat[np.isfinite(stat)]
    if stat.size == 0:
        return (_NAN, _NAN)
    lo, hi = np.quantile(stat, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def monthly_sharpe(month_R, month_n, risk=0.01) -> float:
    """月度 Sharpe（年化 sqrt(12)）。

    月收益近似 risk * S_m。取第一个有成交的月到最后一个有成交的月之间的所有月份
    （中间没成交的月记 0）。不足 3 个月或标准差为 0 → NaN。
    """
    r = _as_1d(month_R, "month_R")
    nm = _as_1d(month_n, "month_n")
    if r.shape != nm.shape:
        raise ValueError("month_R 与 month_n 长度不一致")
    traded = np.flatnonzero(nm > 0)
    if traded.size == 0:
        return _NAN
    seg = slice(int(traded[0]), int(traded[-1]) + 1)
    ret = np.where(nm[seg] > 0, risk * r[seg], 0.0)
    if ret.size < 3:
        return _NAN
    sd = ret.std(ddof=1)
    if not sd > 0:
        return _NAN
    return float(ret.mean() / sd * math.sqrt(12.0))


# ---------------------------------------------------------------- 合并 / 等权 / 权益

def pool_trades(stats, axis):
    """沿 axis 逐笔合并统计向量：各列求和；S_MAX_CONSEC_LOSS 取最大值。

    axis 必须是 stats 的前置维度（不能是统计列所在的最后一维）。
    """
    s = np.asarray(stats, dtype=float)
    if s.ndim < 2:
        raise ValueError("pool_trades 需要至少二维 stats（[..., S_NSTAT]，且有可合并的轴）")
    ax = axis + s.ndim if axis < 0 else axis
    if not 0 <= ax < s.ndim - 1:
        raise ValueError("axis 必须是 stats 的前置维度，不能是统计列所在的最后一维")
    out = s.sum(axis=ax)
    out[..., S_MAX_CONSEC_LOSS] = s[..., S_MAX_CONSEC_LOSS].max(axis=ax, initial=0.0)
    return out


def equal_weight(mean_R, n, min_trades, axis):
    """各币等权平均，只取 n >= min_trades 且 mean_R 有限的币。

    返回 (mean, n_used)；没有合格的币 → (NaN, 0)。
    """
    m = np.asarray(mean_R, dtype=float)
    nn = np.asarray(n, dtype=float)
    ok = (nn >= min_trades) & np.isfinite(m)
    cnt = ok.sum(axis=axis)
    tot = np.where(ok, m, 0.0).sum(axis=axis)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return _unwrap(mean), _unwrap(cnt)


def equity_curve(R, risk=0.01, eff_risk=None):
    """按固定风险比例复利的权益曲线。

    equity[0] = 1，equity[k+1] = equity[k] * (1 + r_k * R[k])，r_k = risk；
    给了 eff_risk 时 r_k = min(risk, eff_risk[k])（eff_risk[k] 为 NaN 时取 risk）。
    max_dd = max(1 - equity / 累计最高)（累计最高含初始值 1）。空输入 → ([1.0], 0.0)。
    """
    r_ret = np.asarray(R, dtype=float).reshape(-1)
    if r_ret.size == 0:
        return np.array([1.0]), 0.0
    if eff_risk is None:
        r_k = np.full(r_ret.shape, float(risk))
    else:
        e = np.asarray(eff_risk, dtype=float).reshape(-1)
        if e.shape != r_ret.shape:
            raise ValueError("eff_risk 长度必须与 R 一致")
        r_k = np.fmin(float(risk), e)
    equity = np.concatenate(([1.0], np.cumprod(1.0 + r_k * r_ret)))
    peak = np.maximum.accumulate(equity)
    dd = 1.0 - equity / peak
    return equity, float(dd.max())


# ---------------------------------------------------------------- 按年 / 平台分 / 网格邻居

def by_year(month_R, month_n, month_labels) -> dict:
    """按年汇总月度数据。month_labels 形如 "2021-03"。

    返回 {年(int): {"n": 笔数, "sum_R": 合计 R, "mean_R": 平均 R}}，
    无成交的年份 mean_R 为 NaN（年份仍保留）。
    """
    r = _as_1d(month_R, "month_R")
    nm = _as_1d(month_n, "month_n")
    labels = list(month_labels)
    if not (r.size == nm.size == len(labels)):
        raise ValueError("month_R、month_n、month_labels 长度不一致")
    acc: dict[int, list[float]] = {}
    for rv, nv, lab in zip(r, nm, labels):
        try:
            year = int(str(lab)[:4])
        except ValueError as exc:
            raise ValueError(f"月份标签格式应为 YYYY-MM：{lab!r}") from exc
        a = acc.setdefault(year, [0.0, 0.0])
        a[0] += float(nv)
        a[1] += float(rv)
    out = {}
    for year in sorted(acc):
        n_tot, s_tot = acc[year]
        out[year] = {
            "n": int(round(n_tot)),
            "sum_R": s_tot,
            "mean_R": s_tot / n_tot if n_tot > 0 else _NAN,
        }
    return out


def plateau(values, neighbours):
    """平台分：每个配置 = 自己 + 相邻配置的中位数（忽略 NaN；全 NaN → NaN）。

    values 任意形状（按 C 顺序展平）；neighbours[i] 是第 i 个（展平后）配置的邻居下标列表。
    """
    v = np.asarray(values, dtype=float)
    flat = v.reshape(-1)
    if len(neighbours) != flat.size:
        raise ValueError("neighbours 长度必须等于配置数")
    out = np.full(flat.size, _NAN)
    for i, nb in enumerate(neighbours):
        cand = [flat[i]] + [flat[j] for j in nb]
        cand = [x for x in cand if not math.isnan(x)]
        if cand:
            out[i] = float(np.median(cand))
    return out.reshape(v.shape)


def grid_neighbours(shape) -> list:
    """网格（C 顺序展平）中每个格点在每个维度 ±1 步的邻居下标。"""
    shape = tuple(int(x) for x in shape)
    if any(x < 0 for x in shape):
        raise ValueError("网格形状不能为负")
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    out = []
    for idx in itertools.product(*[range(x) for x in shape]):
        base = sum(i * st for i, st in zip(idx, strides))
        nb = []
        for d in range(len(shape)):
            for step in (-1, 1):
                j = idx[d] + step
                if 0 <= j < shape[d]:
                    nb.append(base + step * strides[d])
        out.append(nb)
    return out


# ---------------------------------------------------------------- DSR（按试验次数打折的 Sharpe）

_EULER = 0.5772156649015329


def _month_returns(month_R, month_n, risk):
    """一个配置的月收益序列 risk * R_m：与 monthly_sharpe 同口径，只取第一个到最后一个有成交的月
    （中间无成交的月记 0；预热期、上市前和最后一笔之后的空月不算）。"""
    r = np.asarray(month_R, dtype=float).reshape(-1)
    nm = np.asarray(month_n, dtype=float).reshape(-1)
    traded = np.flatnonzero(nm > 0)
    if traded.size == 0:
        return np.zeros(0)
    seg = slice(int(traded[0]), int(traded[-1]) + 1)
    return np.where(nm[seg] > 0, risk * r[seg], 0.0)


def _sr_moments(x):
    """非年化 Sharpe、偏度、峰度（非超额）。样本 < 3 或标准差为 0 → 全 NaN。"""
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return _NAN, _NAN, _NAN
    sd = x.std(ddof=1)
    if not sd > 0:
        return _NAN, _NAN, _NAN
    z = (x - x.mean()) / x.std(ddof=0)
    return float(x.mean() / sd), float((z ** 3).mean()), float((z ** 4).mean())


def deflated_sharpe(month_R, month_n, trial_month_R, trial_month_n, n_trials, risk=0.01) -> dict:
    """Bailey & López de Prado (2014) 的 Deflated Sharpe Ratio。

    观测 = 被评估配置的月收益（risk × 月 R 合计；第一个到最后一个有成交的月，中间无成交月记 0）；
    SR0 = 在 n_trials 次独立试验下、纯运气能达到的最大 Sharpe 的期望：
        SR0 = sqrt(V) * ((1-γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N e)))
    V = 本次各试验配置（trial_month_*，形状 [C, M]）的非年化 Sharpe 方差；少于 2 个有效配置时
    退回到单个 Sharpe 估计量的抽样方差 (1 - γ3·SR + (γ4-1)/4·SR²) / (T-1)。
    DSR = Φ((SR - SR0) · sqrt(T-1) / sqrt(1 - γ3·SR + (γ4-1)/4·SR²))。
    返回 dict(dsr, sr, sr0, sr_annual, n_trials, T, skew, kurt, var_source)；无定义时各项为 NaN。
    """
    from statistics import NormalDist

    nd = NormalDist()
    x = _month_returns(month_R, month_n, risk)
    sr, g3, g4 = _sr_moments(x)
    T = int(x.size)
    out = {"dsr": _NAN, "sr": sr, "sr0": _NAN, "sr_annual": sr * math.sqrt(12.0) if math.isfinite(sr) else _NAN,
           "n_trials": int(n_trials), "T": T, "skew": g3, "kurt": g4, "var_source": "无"}
    if not math.isfinite(sr) or T < 3:
        return out
    denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    if not denom > 0:
        return out
    tR = np.asarray(trial_month_R, dtype=float)
    tN = np.asarray(trial_month_n, dtype=float)
    tR, tN = tR.reshape(-1, tR.shape[-1]), tN.reshape(-1, tN.shape[-1])
    srs = np.array([_sr_moments(_month_returns(a, b, risk))[0] for a, b in zip(tR, tN)], dtype=float)
    srs = srs[np.isfinite(srs)]
    if srs.size >= 2 and srs.var(ddof=1) > 0:
        V, src = float(srs.var(ddof=1)), f"{srs.size} 个配置的 Sharpe 方差"
    else:
        V, src = denom / (T - 1), "单个 Sharpe 的抽样方差"
    N = max(1, int(n_trials))
    if N == 1:
        sr0 = 0.0
    else:
        sr0 = math.sqrt(V) * ((1 - _EULER) * nd.inv_cdf(1 - 1.0 / N) + _EULER * nd.inv_cdf(1 - 1.0 / (N * math.e)))
    out.update(sr0=sr0, var_source=src, dsr=nd.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(denom)))
    return out


# ---------------------------------------------------------------- 滚动前推（只用已算好的月度数组）

def walk_forward(month_R, month_n, qualified, train: int, test: int, min_trades: int) -> dict:
    """dev 段内的滚动前推：每个训练窗按「合并 mean R」选配置（只看训练窗：训练窗总笔数 >= min_trades），
    记录它在紧接着的测试窗里的结果；窗口每次前移 test 个月。

    month_R / month_n：[C, M]（各币已合并）；qualified：bool[C]，只用于全段最优（is_best，样本内对照）——
    它按全段笔数判定，含测试窗信息，所以不参与各窗口的选择。
    返回 dict(windows=[...], oos_mean_R, oos_n, oos_t, oos_month_R, oos_month_n, is_best, is_best_mean_R,
    frac_pos, n_distinct, top_share)；没有完整窗口时 windows 为空、其余为 NaN。
    """
    r = np.asarray(month_R, dtype=float)
    nm = np.asarray(month_n, dtype=float)
    q = np.asarray(qualified, dtype=bool).reshape(-1)
    C, M = r.shape
    out = {"windows": [], "oos_mean_R": _NAN, "oos_n": 0, "oos_t": _NAN, "is_best": None,
           "is_best_mean_R": _NAN, "frac_pos": _NAN, "n_distinct": 0, "top_share": _NAN,
           "train": int(train), "test": int(test)}
    # 只从第一笔成交所在的月开始滚动（预热期的空月不算训练数据）
    any_tr = np.flatnonzero(nm.sum(axis=0) > 0)
    if any_tr.size == 0 or not q.any():
        return out
    tot = _div(r.sum(axis=1), nm.sum(axis=1))
    cand = np.where(q & (nm.sum(axis=1) >= min_trades), tot, -np.inf)
    if np.isfinite(cand).any():
        out["is_best"] = int(np.argmax(cand))
        out["is_best_mean_R"] = float(tot[out["is_best"]])
    s0 = int(any_tr[0])
    oos_r = np.zeros(M)
    oos_n = np.zeros(M)
    s = s0
    while s + train + test <= M:
        tr_sl, te_sl = slice(s, s + train), slice(s + train, s + train + test)
        rn, nn = r[:, tr_sl].sum(axis=1), nm[:, tr_sl].sum(axis=1)
        score = np.where(nn >= min_trades, _div(rn, nn), -np.inf)
        score = np.where(np.isfinite(score), score, -np.inf)
        if np.isfinite(score).any():
            c = int(np.argmax(score))
            oos_r[te_sl] = r[c, te_sl]
            oos_n[te_sl] = nm[c, te_sl]
            te_n = float(nm[c, te_sl].sum())
            out["windows"].append({"start": s, "config": c, "train_mean_R": float(score[c]),
                                   "train_n": int(nn[c]), "test_n": int(te_n),
                                   "test_mean_R": float(_div(float(r[c, te_sl].sum()), te_n))})
        s += test
    w = out["windows"]
    if not w:
        return out
    N = float(oos_n.sum())
    out["oos_month_R"], out["oos_month_n"] = oos_r, oos_n
    out["oos_n"] = int(N)
    out["oos_mean_R"] = float(_div(float(oos_r.sum()), N))
    out["oos_t"] = float(cluster_t(oos_r, oos_n)[0])
    tm = [x["test_mean_R"] for x in w if math.isfinite(x["test_mean_R"])]
    out["frac_pos"] = float(np.mean([v > 0 for v in tm])) if tm else _NAN
    picks = [x["config"] for x in w]
    out["n_distinct"] = len(set(picks))
    out["top_share"] = max(picks.count(c) for c in set(picks)) / len(picks)
    return out


# ---------------------------------------------------------------- 不利事实标记

@dataclass
class Flag:
    """一条不利事实或注意项。level 为「警报」或「注意」；text 为中文一句话，带具体数字和币名。"""

    level: str
    code: str
    text: str


def _sg(x, spec):
    return format(float(x), spec).replace("-", "−")


def _fR(x):
    return _sg(x, "+.3f") + "R"


def _fbp(x):
    return _sg(x, "+.1f") + "bp"


def _info_val(info, sym, name):
    if not isinstance(info, dict):
        return None
    d = info.get(sym)
    if not isinstance(d, dict):
        return None
    v = d.get(name)
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _pooled_t_pertrade(m, nn, t, idx):
    """合并样本的逐笔 t，由各币的 mean_R、n、t_R 精确还原（不是近似）。

    每币 std = |mean| * sqrt(n) / |t|，sum_R2 = (n-1) std² + n mean²。
    n = 1 时 sum_R2 = mean²；t_R 为 NaN 且 n >= 2 时视为 std = 0（derive 的约定）。
    无法还原时（mean 与 t 同为 0）改用 Stouffer 近似：Σ√n_i t_i / √Σn_i。
    返回 (t_pool, approx)。
    """
    big_n = big_s = big_q = 0.0
    exact = True
    for i in idx:
        mi, ni, ti = float(m[i]), float(nn[i]), float(t[i])
        if ni == 1:
            q = mi * mi
        elif math.isnan(ti):
            q = ni * mi * mi
        elif ti != 0 and math.isfinite(ti):
            sd = abs(mi) * math.sqrt(ni) / abs(ti)
            q = (ni - 1) * sd * sd + ni * mi * mi
        else:
            exact = False
            break
        big_n += ni
        big_s += ni * mi
        big_q += q
    if exact:
        if big_n < 2:
            return _NAN, False
        var = (big_q - big_s * big_s / big_n) / (big_n - 1)
        if not var > 0:
            return _NAN, False
        return (big_s / big_n) / (math.sqrt(var) / math.sqrt(big_n)), False
    num = den = 0.0
    for i in idx:
        ti = float(t[i])
        if math.isfinite(ti):
            num += math.sqrt(float(nn[i])) * ti
            den += float(nn[i])
    if den <= 0:
        return _NAN, True
    return num / math.sqrt(den), True


def make_flags(symbols, n, mean_R, t_R, gross_bp, cost_bp, mean_ret_bp, *,
               month_R=None, month_n=None, min_trades=30, funding=None, costs=None,
               info=None, audit=None, tf=None) -> list:
    """对同一配置下各币的结果生成不利事实（警报）与注意项。

    输入的数组与 symbols 等长；month_R / month_n 形状为 [n_sym, M]。
    返回 Flag 列表，「警报」在前、「注意」在后。NaN 安全。
    tf 只保留给调用方，不参与判断。
    """
    syms = [str(x) for x in symbols]
    k = len(syms)
    n_a = _vec_k(n, k, "n")
    m_a = _vec_k(mean_R, k, "mean_R")
    t_a = _vec_k(t_R, k, "t_R")
    g_a = _vec_k(gross_bp, k, "gross_bp")
    c_a = _vec_k(cost_bp, k, "cost_bp")
    r_a = _vec_k(mean_ret_bp, k, "mean_ret_bp")

    # 统计代码自检：均值与 t 的符号必须一致；mean_ret_bp = gross_bp - cost_bp
    for i, sym in enumerate(syms):
        mi, ti = m_a[i], t_a[i]
        if math.isfinite(mi) and math.isfinite(ti) and mi != 0 and ti != 0 and (mi > 0) != (ti > 0):
            raise AssertionError(
                f"统计代码内部错误：{sym} 的 mean_R={mi:.6g} 与 t_R={ti:.6g} 符号不一致"
            )
        gi, ci, ri = g_a[i], c_a[i], r_a[i]
        if all(math.isfinite(x) for x in (gi, ci, ri)) and abs(ri - (gi - ci)) > 1e-6 * max(1.0, abs(gi)):
            raise AssertionError(
                f"统计代码内部错误：{sym} 的 mean_ret_bp={ri:.6g} 不等于 gross_bp - cost_bp"
            )

    has_month = month_R is not None or month_n is not None
    if has_month:
        if month_R is None or month_n is None:
            raise ValueError("month_R 与 month_n 必须同时给出")
        mr, mn = _month_mats(month_R, month_n, k)
        month_pool_R = mr.sum(axis=0)
        month_pool_n = mn.sum(axis=0)

    valid = (n_a > 0) & np.isfinite(m_a)
    idx_valid = [i for i in range(k) if valid[i]]
    nv = len(idx_valid)
    big_n = float(n_a[valid].sum())
    big_s = float((m_a[valid] * n_a[valid]).sum())
    pooled = big_s / big_n if big_n > 0 else _NAN

    flags: list[Flag] = []

    def add(level, code, text):
        flags.append(Flag(level, code, text))

    # SIGN_SPLIT：合并符号与个别币相反
    neg = [i for i in idx_valid if m_a[i] < 0]
    pos = [i for i in idx_valid if m_a[i] > 0]
    if math.isfinite(pooled):
        if pooled > 0 and neg:
            names = "、".join(f"{syms[i]} {_fR(m_a[i])}" for i in neg)
            add("警报", "SIGN_SPLIT",
                f"合并平均 {_fR(pooled)}，但 {len(neg)}/{nv} 个币为负：{names}")
        elif pooled < 0 and pos:
            names = "、".join(f"{syms[i]} {_fR(m_a[i])}" for i in pos)
            add("注意", "SIGN_SPLIT",
                f"合并平均 {_fR(pooled)}，但 {len(pos)}/{nv} 个币为正：{names}")

    # POOL_VS_EQUAL：逐笔合并与等权平均符号相反
    eq_mean, eq_used = equal_weight(m_a, n_a, min_trades, axis=0)
    if math.isfinite(pooled) and math.isfinite(eq_mean) and pooled * eq_mean < 0:
        add("警报", "POOL_VS_EQUAL",
            f"逐笔合并 {_fR(pooled)} 与各币等权 {_fR(eq_mean)} 符号相反"
            f"（等权只算 n ≥ {min_trades} 的 {int(eq_used)} 个币）")

    # ONE_COIN：去掉某一个币后合并均值变号
    if math.isfinite(pooled) and pooled > 0:
        flips = []
        for i in idx_valid:
            keep = valid.copy()
            keep[i] = False
            n_ex = float(n_a[keep].sum())
            if n_ex <= 0:
                continue
            m_ex = float((m_a[keep] * n_a[keep]).sum()) / n_ex
            if m_ex <= 0:
                flips.append(f"去掉 {syms[i]} 后合并为 {_fR(m_ex)}")
        if flips:
            add("警报", "ONE_COIN",
                f"合并平均 {_fR(pooled)} 依赖单个币：" + "；".join(flips))

    # BTC_ETH：主流币全部为负，正收益来自其他币
    present = [i for i, s in enumerate(syms) if s in ("BTC", "ETH")]
    present_valid = [i for i in present if valid[i]]
    if present and math.isfinite(pooled) and pooled > 0 and present_valid \
            and all(m_a[i] <= 0 for i in present_valid):
        names = "、".join(f"{syms[i]} {_fR(m_a[i])}" for i in present_valid)
        add("警报", "BTC_ETH",
            f"合并平均 {_fR(pooled)}，但在场的主流币均值全部 ≤ 0（{names}），正收益不来自 BTC / ETH")

    # LOW_N：笔数不足
    low = [i for i in range(k) if not n_a[i] >= min_trades]
    if low:
        names = "、".join(f"{syms[i]} {int(n_a[i])} 笔" for i in low)
        add("注意", "LOW_N", f"n < {min_trades} 的币：{names}，笔数过少，统计不可靠")

    # T_WEAK：合并均值为正但 t < 2
    if math.isfinite(pooled) and pooled > 0 and idx_valid:
        if has_month:
            t_pool, mk = cluster_t(month_pool_R, month_pool_n)
            t_pool = float(t_pool)
            t_lab = f"按月聚类 t（{int(mk)} 个月）"
        else:
            t_pool, approx = _pooled_t_pertrade(m_a, n_a, t_a, idx_valid)
            t_lab = "逐笔 t" + ("（由各币 t 合成的 Stouffer 近似）" if approx else "")
        if math.isfinite(t_pool) and t_pool < 2:
            add("注意", "T_WEAK",
                f"合并平均 {_fR(pooled)}，{t_lab} = {_sg(t_pool, '+.2f')} < 2，统计力度弱")

    # GROSS_LT_COST：毛优势不够付成本
    weak = [i for i in range(k)
            if math.isfinite(g_a[i]) and math.isfinite(c_a[i]) and g_a[i] > 0 and g_a[i] <= c_a[i]]
    if weak:
        names = "、".join(f"{syms[i]} 毛 {_fbp(g_a[i])} ≤ 成本 {c_a[i]:.1f}bp" for i in weak)
        add("警报", "GROSS_LT_COST", f"毛优势不够付成本：{names}")

    # TOO_GOOD：月度 Sharpe 过高
    if has_month:
        sh = monthly_sharpe(month_pool_R, month_pool_n)
        if math.isfinite(sh) and sh > 3:
            add("警报", "TOO_GOOD",
                f"年化 Sharpe {sh:.1f} > 3：按项目规则默认是 bug，先排查前视 / 数据泄露 / 成本漏算")

    # FUNDING_DEFAULT：资金费部分为默认值
    if isinstance(funding, dict):
        parts = []
        rates = []
        for s in syms:
            f = funding.get(s)
            if not isinstance(f, dict):
                continue
            rf = f.get("real_frac")
            if rf is None or not math.isfinite(float(rf)) or float(rf) >= 1:
                continue
            parts.append(f"{s} {float(rf) * 100:.1f}%")
            dr = f.get("default_rate")
            if dr is not None and math.isfinite(float(dr)):
                rates.append(f"{float(dr) * 100:+.4f}%/8h")
        if parts:
            rate_txt = "、".join(dict.fromkeys(rates)) if rates else "（默认费率未记录）"
            add("注意", "FUNDING_DEFAULT",
                f"资金费只有 {'、'.join(parts)} 是真实历史，其余按默认 {rate_txt} 计："
                "对空头是系统性加分，对多头是扣分")

    # COST_PLACEHOLDER：成本为占位值
    if isinstance(costs, dict) and costs.get("status") == "placeholder_unverified":
        profile = costs.get("profile")
        extra = f"（profile: {profile}）" if profile else ""
        add("注意", "COST_PLACEHOLDER", f"成本为占位值，未核实{extra}")

    # BAD_ORDERS：非法委托
    bad = []
    for s in syms:
        v = _info_val(info, s, "bad_orders")
        if v is not None and v > 0:
            bad.append(f"{s} {int(v)} 笔")
    if bad:
        add("警报", "BAD_ORDERS",
            "策略给出了非法委托（止损在错误一侧 / 限价在市价错误一侧 / 止损为 NaN）："
            + "、".join(bad) + "，先查策略代码")

    # END_CLOSED：段末强平 / 期末持仓
    ec_parts = []
    for s in syms:
        ec = _info_val(info, s, "end_closed") or 0.0
        op = _info_val(info, s, "open_at_end") or 0.0
        if ec > 0 or op > 0:
            ec_parts.append(f"{s} 段末强平 {int(ec)} 笔、期末仍持仓 {int(op)} 笔")
    if ec_parts:
        add("注意", "END_CLOSED",
            "有段末强平或期末持仓：" + "；".join(ec_parts)
            + "（段末强平笔已计入成交记录；期末未平仓不计入）")

    # LOOKAHEAD / AUDIT_SKIPPED：前视审计
    if audit is None:
        add("注意", "AUDIT_SKIPPED", "前视审计未运行（audit 缺失），前视结论未检查")
    else:
        la = audit.get("lookahead") if isinstance(audit, dict) else None
        status = la.get("status") if isinstance(la, dict) else None
        if status == "失败":
            add("警报", "LOOKAHEAD", f"前视审计失败：{la.get('detail', '')}")
        elif status in (None, "未运行"):
            add("注意", "AUDIT_SKIPPED", "前视审计未运行，前视结论未检查")

    flags.sort(key=lambda f: 0 if f.level == "警报" else 1)
    return flags
