"""intent.py 的测试：Params、Intent、normalize 的每条规则（正例 + 每种违规的中文报错关键字）、
二元组形式、on_conflict 四种取值、输出数组只读与 dtype。不读任何真实数据，不写文件。
"""
import numpy as np
import pytest

from vx import _layout as L
from vx.ctx import Ctx
from vx.data import Bars
from vx.intent import (Intent, IntentError, NormIntent, ParamError, Params, normalize,
                       signal_stats)

START_MS = 1577836800000  # 2020-01-01 00:00 UTC
N = 12


def ctx_of(n: int = N) -> Ctx:
    ts = START_MS + np.arange(n, dtype=np.int64) * 3_600_000
    c = 100.0 + np.arange(n, dtype=np.float64)
    bars = Bars("T", "1H", ts, c, c + 1, c - 1, c, np.ones(n), phase="dev", visible_end_ms=None, qc={})
    return Ctx(bars)


def bool_arr(*idx, n=N):
    a = np.zeros(n, dtype=bool)
    a[list(idx)] = True
    return a


# ---------------------------------------------------------------- Params
def test_params_attribute_access_and_as_dict():
    p = Params(don=20, ema=200)
    assert p.don == 20 and p.ema == 200
    assert p.as_dict() == {"don": 20, "ema": 200}
    assert repr(p) == "Params(don=20, ema=200)"


def test_params_equality_and_hash_are_order_independent():
    a = Params(don=20, ema=200)
    b = Params(ema=200, don=20)
    assert a == b and hash(a) == hash(b)
    assert a != Params(don=21, ema=200)
    assert len({a, b, Params(don=20, ema=200)}) == 1


def test_params_unknown_name_is_chinese_error_listing_names():
    p = Params(don=20, ema=200)
    with pytest.raises(ParamError) as ei:
        _ = p.dom
    msg = str(ei.value)
    assert "dom" in msg and "可用参数" in msg and "don" in msg and "ema" in msg
    assert isinstance(ei.value, AttributeError)
    assert getattr(p, "missing", "dflt") == "dflt"   # 普通 getattr 默认值仍然可用


def test_params_is_read_only():
    p = Params(don=20)
    with pytest.raises(AttributeError, match="只读"):
        p.don = 30
    with pytest.raises(AttributeError):
        del p.don


def test_params_rejects_bad_names():
    with pytest.raises(ValueError):
        Params(**{"as_dict": 1})
    with pytest.raises(ValueError):
        Params(**{"_x": 1})


# ---------------------------------------------------------------- Intent 与非法返回值
@pytest.mark.parametrize("bad", [None, (1, 2), {"long": 1}, 3])
def test_non_intent_return_is_rejected_with_example(bad):
    with pytest.raises(IntentError, match="Intent") as ei:
        normalize(bad, ctx_of())
    assert "Intent(" in str(ei.value)


def test_intent_is_keyword_only():
    with pytest.raises(TypeError):
        Intent(bool_arr(1))  # noqa: positional 不允许


# ---------------------------------------------------------------- entry / on_conflict
def test_unknown_entry_mode_rejected():
    with pytest.raises(IntentError, match="entry"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N)), ctx_of(), entry="market")


def test_unknown_on_conflict_rejected():
    with pytest.raises(IntentError, match="on_conflict"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N)), ctx_of(), on_conflict="both")


# ---------------------------------------------------------------- 进场信号
def test_sig_and_long_together_rejected():
    with pytest.raises(IntentError, match="二选一"):
        normalize(Intent(sig=np.zeros(N, np.int8), long=bool_arr(1), stop_dist=np.ones(N)), ctx_of())


def test_no_entry_signal_rejected():
    with pytest.raises(IntentError, match="进场信号缺失"):
        normalize(Intent(stop_dist=np.ones(N)), ctx_of())


def test_long_must_be_bool_dtype_float_rejected():
    x = np.where(bool_arr(1), 1.0, 0.0)
    with pytest.raises(IntentError, match="bool") as ei:
        normalize(Intent(long=x, stop_dist=np.ones(N)), ctx_of())
    assert "比较" in str(ei.value)


def test_long_with_nan_rejected():
    x = np.full(N, np.nan)
    with pytest.raises(IntentError, match="bool"):
        normalize(Intent(short=x, stop_dist=np.ones(N)), ctx_of())


def test_long_wrong_length_rejected():
    with pytest.raises(IntentError, match="长度"):
        normalize(Intent(long=np.zeros(N - 1, bool), stop_dist=np.ones(N)), ctx_of())


def test_long_must_be_one_dimensional():
    with pytest.raises(IntentError, match="一维"):
        normalize(Intent(long=np.zeros((N, 2), bool), stop_dist=np.ones(N)), ctx_of())


def test_sig_out_of_range_rejected_with_time():
    sig = np.zeros(N, np.int64)
    sig[5] = 2
    with pytest.raises(IntentError, match="-1 / 0 / 1") as ei:
        normalize(Intent(sig=sig, stop_dist=np.ones(N)), ctx_of())
    assert "UTC" in str(ei.value)


def test_sig_float_dtype_rejected():
    with pytest.raises(IntentError, match="整数"):
        normalize(Intent(sig=np.zeros(N, np.float64), stop_dist=np.ones(N)), ctx_of())


def test_sig_bool_dtype_rejected_pointing_to_long():
    with pytest.raises(IntentError, match="long="):
        normalize(Intent(sig=bool_arr(1), stop_dist=np.ones(N)), ctx_of())


def test_sig_path_accepted_and_int8():
    sig = np.zeros(N, np.int64)
    sig[2] = 1
    sig[4] = -1
    r = normalize(Intent(sig=sig, stop_dist=np.ones(N)), ctx_of())
    assert r.sig.dtype == np.int8
    assert r.sig[2] == 1 and r.sig[4] == -1 and r.n_conflict == 0


def test_only_short_is_fine_and_long_filled_zero():
    r = normalize(Intent(short=bool_arr(3), stop_dist=np.ones(N)), ctx_of())
    assert list(r.sig) == [0, 0, 0, -1] + [0] * (N - 4)


def test_list_inputs_are_accepted():
    r = normalize(Intent(long=[True] + [False] * (N - 1), stop_dist=[1.0] * N), ctx_of())
    assert r.sig[0] == 1 and r.sl.dtype == np.float64


# ---------------------------------------------------------------- on_conflict
def _conflict_intent():
    lo = bool_arr(1, 2, 5, 7)
    sh = bool_arr(2, 3, 5, 9)          # 冲突根：2, 5
    return Intent(long=lo, short=sh, stop_dist=np.ones(N))


def test_conflict_raises_by_default_with_count_and_times():
    with pytest.raises(IntentError, match="同一根") as ei:
        normalize(_conflict_intent(), ctx_of())
    msg = str(ei.value)
    assert "共 2 根" in msg and msg.count("UTC") == 2
    assert "on_conflict" in msg


def test_conflict_flat_clears_both_sides_on_conflict_bars():
    r = normalize(_conflict_intent(), ctx_of(), on_conflict="flat")
    assert r.sig[2] == 0 and r.sig[5] == 0
    assert r.sig[1] == 1 and r.sig[3] == -1 and r.sig[7] == 1 and r.sig[9] == -1
    assert r.n_conflict == 2


def test_conflict_long_keeps_long_on_conflict_bars():
    r = normalize(_conflict_intent(), ctx_of(), on_conflict="long")
    assert r.sig[2] == 1 and r.sig[5] == 1
    assert r.sig[3] == -1 and r.n_conflict == 2


def test_conflict_short_keeps_short_on_conflict_bars():
    r = normalize(_conflict_intent(), ctx_of(), on_conflict="short")
    assert r.sig[2] == -1 and r.sig[5] == -1
    assert r.sig[1] == 1 and r.n_conflict == 2


def test_no_conflict_never_raises_for_any_policy():
    for pol in ("raise", "flat", "long", "short"):
        r = normalize(Intent(long=bool_arr(1), short=bool_arr(4), stop_dist=np.ones(N)), ctx_of(),
                      on_conflict=pol)
        assert r.n_conflict == 0 and r.sig[1] == 1 and r.sig[4] == -1


# ---------------------------------------------------------------- 止损
def test_stop_and_stop_dist_together_rejected():
    with pytest.raises(IntentError, match="二选一"):
        normalize(Intent(long=bool_arr(1), stop=np.ones(N), stop_dist=np.ones(N)), ctx_of())


def test_missing_stop_rejected():
    with pytest.raises(IntentError, match="止损缺失"):
        normalize(Intent(long=bool_arr(1)), ctx_of())


def test_stop_absolute_with_sl_mult_varies_rejected():
    with pytest.raises(IntentError, match="sl_mult_varies"):
        normalize(Intent(long=bool_arr(1), stop=np.ones(N)), ctx_of(), sl_mult_varies=True)


def test_stop_dist_with_sl_mult_varies_ok():
    r = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N)), ctx_of(), sl_mult_varies=True)
    assert r.sl_abs is False


def test_stop_single_array_is_absolute():
    s = np.arange(N, dtype=np.float64) + 50
    r = normalize(Intent(long=bool_arr(1), stop=s), ctx_of())
    assert r.sl_abs is True and np.array_equal(r.sl, s)


def test_stop_tuple_selects_by_signal_direction_and_nan_elsewhere():
    sl_long = np.full(N, 90.0)
    sl_short = np.full(N, 110.0)
    r = normalize(Intent(long=bool_arr(1), short=bool_arr(4), stop=(sl_long, sl_short)), ctx_of())
    assert r.sl_abs is True
    assert r.sl[1] == 90.0 and r.sl[4] == 110.0
    assert np.isnan(r.sl[0]) and np.isnan(r.sl[8])


def test_stop_tuple_wrong_size_rejected():
    with pytest.raises(IntentError, match="元组"):
        normalize(Intent(long=bool_arr(1), stop=(np.ones(N), np.ones(N), np.ones(N))), ctx_of())


def test_stop_dist_bool_dtype_rejected():
    with pytest.raises(IntentError, match="数值"):
        normalize(Intent(long=bool_arr(1), stop_dist=bool_arr(1)), ctx_of())


def test_stop_dist_wrong_length_rejected():
    with pytest.raises(IntentError, match="长度"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N + 1)), ctx_of())


def test_stop_dist_tuple_rejected():
    with pytest.raises(IntentError, match="单个数组"):
        normalize(Intent(long=bool_arr(1), stop_dist=(np.ones(N), np.ones(N))), ctx_of())


def test_nan_or_nonpositive_stop_is_not_checked_here():
    sd = np.ones(N)
    sd[1] = np.nan
    sd[2] = -1.0
    r = normalize(Intent(long=bool_arr(1, 2), stop_dist=sd), ctx_of())   # 不在这里报错，内核会计 bad_orders
    assert np.isnan(r.sl[1]) and r.sl[2] == -1.0


# ---------------------------------------------------------------- 止盈
def test_tp_and_tp_dist_together_rejected():
    with pytest.raises(IntentError, match="二选一"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), tp=np.ones(N) * 9, tp_dist=np.ones(N)),
                  ctx_of())


def test_tp_with_uses_tp_R_rejected():
    with pytest.raises(IntentError, match="uses_tp_R"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), tp_dist=np.ones(N)), ctx_of(), uses_tp_R=True)


def test_tp_modes():
    base = dict(long=bool_arr(1), stop_dist=np.ones(N))
    r_none = normalize(Intent(**base), ctx_of())
    assert r_none.tp_mode == L.TP_NONE and r_none.tp is None
    r_r = normalize(Intent(**base), ctx_of(), uses_tp_R=True)
    assert r_r.tp_mode == L.TP_R and r_r.tp is None
    r_d = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), tp_dist=np.full(N, 2.0)), ctx_of())
    assert r_d.tp_mode == L.TP_DIST and r_d.tp[0] == 2.0
    r_a = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), tp=np.full(N, 150.0)), ctx_of())
    assert r_a.tp_mode == L.TP_ABS and r_a.tp[0] == 150.0


def test_tp_abs_tuple_selected_by_direction():
    r = normalize(Intent(long=bool_arr(1), short=bool_arr(3),
                         stop_dist=np.ones(N), tp=(np.full(N, 120.0), np.full(N, 80.0))), ctx_of())
    assert r.tp_mode == L.TP_ABS and r.tp[1] == 120.0 and r.tp[3] == 80.0 and np.isnan(r.tp[0])


# ---------------------------------------------------------------- 委托价
def test_limit_requires_price():
    with pytest.raises(IntentError, match="price"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N)), ctx_of(), entry="limit")


def test_stop_entry_requires_price():
    with pytest.raises(IntentError, match="price"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N)), ctx_of(), entry="stop")


def test_close_entry_rejects_price():
    with pytest.raises(IntentError, match="不使用委托价"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), price=np.ones(N)), ctx_of(), entry="close")


def test_next_open_entry_rejects_price():
    with pytest.raises(IntentError, match="不使用委托价"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), price=np.ones(N)), ctx_of(), entry="next_open")


def test_limit_price_tuple_and_output_nan_on_no_signal():
    r = normalize(Intent(long=bool_arr(1), short=bool_arr(4), stop_dist=np.ones(N),
                         price=(np.full(N, 95.0), np.full(N, 105.0))), ctx_of(), entry="limit")
    assert r.px[1] == 95.0 and r.px[4] == 105.0 and np.isnan(r.px[0])


def test_stop_entry_price_single_array_kept():
    px = np.full(N, 101.5)
    r = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), price=px), ctx_of(), entry="stop")
    assert r.px[0] == 101.5


# ---------------------------------------------------------------- 信号平仓
def test_no_exit_arrays_means_use_x_false():
    r = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N)), ctx_of())
    assert r.use_x is False and r.xl is None and r.xs is None


def test_only_exit_long_fills_exit_short_false():
    r = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), exit_long=bool_arr(5)), ctx_of())
    assert r.use_x is True and r.xl[5] and not r.xs.any()


def test_exit_must_be_bool():
    with pytest.raises(IntentError, match="bool"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), exit_short=np.zeros(N)), ctx_of())


# ---------------------------------------------------------------- 移动止损的 ATR
def test_uses_trail_requires_atr():
    with pytest.raises(IntentError, match="atr"):
        normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N)), ctx_of(), uses_trail=True)


def test_atr_given_is_float_and_readonly():
    r = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), atr=np.arange(N)), ctx_of(), uses_trail=True)
    assert r.atr.dtype == np.float64 and not r.atr.flags.writeable


# ---------------------------------------------------------------- 输出形态
def test_outputs_are_readonly_c_contiguous_with_fixed_dtypes():
    lo = bool_arr(1)
    sd = np.ones(N)
    r = normalize(Intent(long=lo, stop_dist=sd, exit_long=bool_arr(3), tp_dist=np.full(N, 2.0)),
                  ctx_of(), uses_trail=False)
    for name in ("sig", "sl", "tp", "xl", "xs"):
        a = getattr(r, name)
        assert a is not None and not a.flags.writeable, name
        assert a.flags.c_contiguous, name
    assert r.sig.dtype == np.int8
    assert r.sl.dtype == np.float64 and r.tp.dtype == np.float64
    assert r.xl.dtype == np.bool_ and r.xs.dtype == np.bool_


def test_outputs_do_not_alias_user_arrays():
    lo = bool_arr(1)
    sd = np.ones(N)
    r = normalize(Intent(long=lo, stop_dist=sd), ctx_of())
    sd[1] = 999.0
    lo[1] = False
    assert r.sl[1] == 1.0 and r.sig[1] == 1


def test_fields_lists_only_non_none_arrays():
    r = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N)), ctx_of())
    assert set(r.fields()) == {"sig", "sl"}
    r2 = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N), price=np.ones(N), exit_short=bool_arr(2),
                          atr=np.ones(N)), ctx_of(), entry="limit", uses_trail=True)
    assert set(r2.fields()) == {"sig", "sl", "px", "xl", "xs", "atr"}   # 只给 exit_short 时 xl 补全 False


def test_returns_norm_intent_instance():
    r = normalize(Intent(long=bool_arr(1), stop_dist=np.ones(N)), ctx_of())
    assert isinstance(r, NormIntent)
    assert r.sl_abs is False and isinstance(r.use_x, bool)


def test_signal_stats_counts():
    sl = np.ones(N)
    sl[4] = np.nan
    r = normalize(Intent(long=bool_arr(1, 2), short=bool_arr(4, 6), stop_dist=sl), ctx_of())
    st = signal_stats(r, ctx_of())
    assert st["n_long"] == 2 and st["n_short"] == 2
    assert st["sl_nan_on_signal"] == 1
    assert st["n_bars"] == N and st["n_conflict"] == 0
