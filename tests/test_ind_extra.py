"""组合指标（macd / bbands / kama / adx / supertrend / rolling_vwap）：与独立的朴素实现逐位对照、截断不变性（因果）、
ctx 预热登记、前视审计通过。"""
import math

import numpy as np
import pytest

from vx import ind


def _ohlcv(n=600, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    v = rng.lognormal(5, 0.5, n)
    return o, h, lo, c, v


# ---------------------------------------------------------------- 朴素参考实现（逐根循环，不复用 vx.ind）
def _ema_ref(x, n):
    out = [math.nan] * len(x)
    a = 2.0 / (n + 1)
    start = next((i for i in range(len(x) - n + 1) if all(not math.isnan(v) for v in x[i:i + n])), None)
    if start is None:
        return np.array(out)
    e = start + n - 1
    out[e] = float(np.mean(x[start:e + 1]))
    for i in range(e + 1, len(x)):
        out[i] = out[i - 1] + a * (x[i] - out[i - 1])
    return np.array(out)


def _rma_ref(x, n):
    out = [math.nan] * len(x)
    start = next((i for i in range(len(x) - n + 1) if all(not math.isnan(v) for v in x[i:i + n])), None)
    if start is None:
        return np.array(out)
    e = start + n - 1
    out[e] = float(np.mean(x[start:e + 1]))
    for i in range(e + 1, len(x)):
        out[i] = out[i - 1] + (x[i] - out[i - 1]) / n
    return np.array(out)


def _tr_ref(h, l, c):
    return np.array([h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))])


def test_macd_matches_reference():
    *_, c, _ = _ohlcv()
    line, sig, hist = ind.macd(c, 12, 26, 9)
    ref_line = _ema_ref(c, 12) - _ema_ref(c, 26)
    ref_sig = _ema_ref(ref_line, 9)
    np.testing.assert_allclose(line, ref_line, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(sig, ref_sig, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(hist, ref_line - ref_sig, rtol=1e-9, atol=1e-12, equal_nan=True)
    with pytest.raises(ValueError):
        ind.macd(c, 26, 12)


def test_bbands_population_std():
    *_, c, _ = _ohlcv()
    mid, up, lo = ind.bbands(c, 20, 2.0)
    for t in (19, 100, 599):
        w = c[t - 19:t + 1]
        assert mid[t] == pytest.approx(w.mean(), rel=1e-12)
        assert up[t] == pytest.approx(w.mean() + 2 * w.std(ddof=0), rel=1e-12)
        assert lo[t] == pytest.approx(w.mean() - 2 * w.std(ddof=0), rel=1e-12)
    assert np.isnan(mid[:19]).all()


def test_kama_matches_reference():
    *_, c, _ = _ohlcv()
    n, f, s = 10, 2, 30
    out = ind.kama(c, n, f, s)
    ref = [math.nan] * len(c)
    ref[n - 1] = c[n - 1]
    fsc, ssc = 2 / (f + 1), 2 / (s + 1)
    for t in range(n, len(c)):
        vol = sum(abs(c[k] - c[k - 1]) for k in range(t - n + 1, t + 1))
        er = abs(c[t] - c[t - n]) / vol if vol > 0 else 0.0
        sc = (er * (fsc - ssc) + ssc) ** 2
        ref[t] = ref[t - 1] + sc * (c[t] - ref[t - 1])
    np.testing.assert_allclose(out, ref, rtol=1e-12, equal_nan=True)


def test_adx_matches_reference():
    _, h, l, c, _ = _ohlcv()
    n = 14
    a, p, m = ind.adx(h, l, c, n)
    up = [math.nan] + [(h[i] - h[i - 1]) if (h[i] - h[i - 1] > l[i - 1] - l[i] and h[i] - h[i - 1] > 0) else 0.0 for i in range(1, len(c))]
    dn = [math.nan] + [(l[i - 1] - l[i]) if (l[i - 1] - l[i] > h[i] - h[i - 1] and l[i - 1] - l[i] > 0) else 0.0 for i in range(1, len(c))]
    tr = _tr_ref(h, l, c)
    tr[0] = math.nan
    atr_ = _rma_ref(tr, n)
    pdi = 100 * _rma_ref(np.array(up), n) / atr_
    mdi = 100 * _rma_ref(np.array(dn), n) / atr_
    dx = np.where(np.isnan(pdi), np.nan, 100 * np.abs(pdi - mdi) / (pdi + mdi))
    np.testing.assert_allclose(p, pdi, rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(m, mdi, rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(a, _rma_ref(dx, n), rtol=1e-10, equal_nan=True)


def test_supertrend_matches_reference():
    _, h, l, c, _ = _ohlcv()
    n, mult = 10, 3.0
    line, trend = ind.supertrend(h, l, c, n, mult)
    atr_ = _rma_ref(_tr_ref(h, l, c), n)
    ref_line = [math.nan] * len(c)
    ref_tr = [0] * len(c)
    up_p = dn_p = None
    tp = 0
    for t in range(len(c)):
        if math.isnan(atr_[t]):
            continue
        hl2 = (h[t] + l[t]) / 2
        up, dn = hl2 - mult * atr_[t], hl2 + mult * atr_[t]
        if tp:
            up = max(up, up_p) if c[t - 1] > up_p else up
            dn = min(dn, dn_p) if c[t - 1] < dn_p else dn
            tr = 1 if (tp == -1 and c[t] > dn_p) else (-1 if (tp == 1 and c[t] < up_p) else tp)
        else:
            tr = 1
        ref_line[t], ref_tr[t] = (up if tr == 1 else dn), tr
        up_p, dn_p, tp = up, dn, tr
    np.testing.assert_allclose(line, ref_line, rtol=1e-12, equal_nan=True)
    assert trend.tolist() == ref_tr
    assert set(np.unique(trend[n:])) <= {1, -1}


def test_rolling_vwap():
    _, h, l, c, v = _ohlcv()
    out = ind.rolling_vwap(h, l, c, v, 24)
    tp = (h + l + c) / 3
    for t in (23, 300, 599):
        assert out[t] == pytest.approx((tp[t - 23:t + 1] * v[t - 23:t + 1]).sum() / v[t - 23:t + 1].sum(), rel=1e-12)
    v0 = v.copy()
    v0[100:124] = 0
    assert np.isnan(ind.rolling_vwap(h, l, c, v0, 24)[123])


@pytest.mark.parametrize("fn", [
    lambda o, h, l, c, v: ind.macd(c)[2], lambda o, h, l, c, v: ind.bbands(c)[1], lambda o, h, l, c, v: ind.kama(c),
    lambda o, h, l, c, v: ind.adx(h, l, c)[0], lambda o, h, l, c, v: ind.supertrend(h, l, c)[0],
    lambda o, h, l, c, v: ind.rolling_vwap(h, l, c, v, 20)])
def test_truncation_invariant_causal(fn):
    o, h, l, c, v = _ohlcv(800, 5)
    full = fn(o, h, l, c, v)
    for cut in (150, 400, 799):
        part = fn(o[:cut], h[:cut], l[:cut], c[:cut], v[:cut])
        np.testing.assert_array_equal(part, full[:cut])


def test_ctx_registers_warmup_and_strategy_passes_audit(tmp_path):
    import vx

    def signals(ctx, p):
        line, sig, _ = ctx.macd()
        _, up, lo = ctx.bbands(20, 2.0)
        k = ctx.kama()
        a, pdi, mdi = ctx.adx(14)
        st, tr = ctx.supertrend(10, 3.0)
        vw = ctx.vwap(24)
        atr = ctx.atr(14)
        long = (line > sig) & (ctx.c > k) & (a > 20) & (pdi > mdi) & (tr == 1) & (ctx.c > vw) & (ctx.c < up)
        short = (line < sig) & (ctx.c < k) & (a > 20) & (mdi > pdi) & (tr == -1) & (ctx.c < vw) & (ctx.c > lo)
        return vx.Intent(long=long, short=short, stop_dist=atr)

    st = vx.Study(name="ind_extra_audit", signals=signals, hypothesis="多个指标同向时顺势，只用来测前视与预热审计。",
                  tf="4H", symbols=["BTC", "ETH"], exits=vx.Exits(sl_mult=2.0, tp_R=2.0), control=0, wf=False,
                  dir=tmp_path)
    res = st.run("dev", write=False)          # strict 审计：不通过会抛错
    assert res.audit["lookahead"]["status"] in ("通过", "pass")
    assert res.audit["warmup"]["status"] in ("通过", "pass")
    assert res.base["BTC"]["warm"] >= 2 * 10 * 14
