"""截面特征（ctx.xs）测试：可见规则、截断审计捕获面板层面的前视。"""
from types import SimpleNamespace

import numpy as np
import pytest

import vx
from vx.checks import LookaheadError
from vx.us import fixture
from vx.us.exits import Exits
from vx.us.panel import build_panel
from vx.us.xs import XSource


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    d = tmp_path_factory.mktemp("us_xs_fixture")
    fixture.make_fixture(d, symbols=["AAA", "BBB"])
    return d


def _daily_close(panel, p):
    return panel["c"]


def test_daily_feature_visible_only_from_next_session_open(root):
    panel = build_panel(root, ["AAA"], "1D", "dev")
    src = XSource(panel, {"dc": _daily_close})
    k = 40                                           # 第 k 个交易日
    close_k1, close_k = int(panel.close_ts[k - 1]), int(panel.close_ts[k])
    # 1 小时 K 线的开盘时刻：从第 k-1 日收盘后开始，跨越第 k 日全天与第 k+1 日开盘
    ts = np.arange(close_k1, close_k + 3 * 3_600_000, 3_600_000, dtype=np.int64)
    bars = SimpleNamespace(n=ts.shape[0], sym="AAA", ts=ts)
    v = src.values("dc", None, bars)
    c = panel["c"]["AAA"].to_numpy()
    during_day_k = (ts >= close_k1) & (ts < close_k)
    assert np.allclose(v[during_day_k], c[k - 1]), "第 k 日盘中只能看到第 k-1 日收盘"
    assert not np.any(np.isclose(v[during_day_k], c[k]) & ~np.isclose(c[k - 1], c[k]))
    after = ts >= close_k
    assert np.allclose(v[after], c[k]), "第 k 日收盘之后（即第 k+1 日开盘起）才看到第 k 日收盘"
    assert np.all(ts[np.isfinite(v)] >= panel.close_ts[0])


def test_no_bar_sees_a_row_that_closes_after_it_opens(root):
    panel = build_panel(root, ["AAA"], "1D", "dev")
    src = XSource(panel, {"dc": _daily_close})
    ts = np.arange(int(panel.close_ts[0]) - 86_400_000, int(panel.close_ts[30]), 3_600_000, dtype=np.int64)
    bars = SimpleNamespace(n=ts.shape[0], sym="AAA", ts=ts)
    v = src.values("dc", None, bars)
    c = panel["c"]["AAA"].to_numpy()
    cc = panel.close_ts
    # 每根 K 线的取值必须对应一个收盘不晚于其开盘的面板行
    ok = np.isfinite(v)
    row = np.searchsorted(cc, ts[ok], side="right") - 1
    assert np.all(cc[row] <= ts[ok])
    assert np.allclose(v[ok], c[row])


# ---------------------------------------------------------------- 端到端：截断审计
def _xs_sig(ctx, p):
    x = ctx.xs("sig")
    ok = np.isfinite(x)
    return vx.Intent(long=ok & (x > 0), short=ok & (x < 0), stop_dist=np.where(ok, ctx.c * 0.01, 1.0))


def _causal_feat(panel, p):
    c = panel["c"]
    return c / c.shift(5) - 1.0            # 只用过去 5 个交易日


def _leaky_feat(panel, p):
    c = panel["c"]
    return c / c.mean() - 1.0              # 用了整段面板的均值：截断后会变


def _study(root, tmp_path, feat, **kw):
    args = dict(market="us", name="xs_test", signals=_xs_sig, features={"sig": feat}, features_tf="1D",
                hypothesis="测试用截面特征：验证 ctx.xs 的审计，不代表任何结论。",
                timeframe="1H", universe=1500, symbols=["AAA", "BBB"],
                exits=Exits(sl_mult=[1.0], tp_R=[2.0], flat_at_close=True, no_entry_last_min=15),
                entry="close", min_trades=1, root=root, dir=tmp_path)
    args.update(kw)
    return vx.Study(**args)


def test_causal_feature_passes_strict_audit(root, tmp_path):
    res = _study(root, tmp_path, _causal_feat).run("dev", audit=True, write=False)
    assert res.report["audit"]["lookahead"]["status"] == "通过"


def test_leaky_feature_caught_by_truncation_audit(root, tmp_path):
    with pytest.raises(LookaheadError):
        _study(root, tmp_path, _leaky_feat).run("dev", audit=True, write=False)
