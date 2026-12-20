"""vx.report 的测试：全部使用合成数据。"""

import numpy as np

from vx import report as rp
from vx.stats import Flag


def full_R():
    """一份完整的合成结果（数字内部自洽，仅用于测试渲染）。"""
    per = {
        "BTC": dict(n=120, n_long=60, n_short=60, win_rate=0.42, mean_R=0.031, t_R=0.34, cluster_t=0.29,
                    ci_lo=-0.06, ci_hi=0.12, mean_ret_bp=5.0, gross_bp=14.0, fee_bp=6.0, slip_bp=2.0,
                    fund_bp=1.0, pf=1.12, max_consec_loss=7, mdd_1pct=0.083, avg_bars=22.5),
        "ETH": dict(n=110, n_long=55, n_short=55, win_rate=0.39, mean_R=-0.020, t_R=-0.21, cluster_t=-0.18,
                    ci_lo=-0.15, ci_hi=0.11, mean_ret_bp=-3.0, gross_bp=8.0, fee_bp=6.0, slip_bp=2.0,
                    fund_bp=3.0, pf=0.94, max_consec_loss=9, mdd_1pct=0.151, avg_bars=18.0),
        "SOL": dict(n=40, n_long=20, n_short=20, win_rate=0.45, mean_R=0.100, t_R=0.45, cluster_t=0.40,
                    ci_lo=-0.20, ci_hi=0.37, mean_ret_bp=12.0, gross_bp=28.0, fee_bp=7.0, slip_bp=10.0,
                    fund_bp=-1.0, pf=1.50, max_consec_loss=4, mdd_1pct=0.062, avg_bars=30.0),
    }
    pooled = dict(n=270, win_rate=0.41, mean_R=0.020, t_R=0.80, cluster_t=0.66, ci_lo=-0.02,
                  ci_hi=0.07, mean_ret_bp=2.7, gross_bp=13.6, fee_bp=6.2, slip_bp=3.2, fund_bp=1.5,
                  pf=1.10, max_consec_loss=9, mdd_1pct=0.120, avg_bars=22.0)
    by_year = {
        "BTC": {2021: {"n": 50, "mean_R": 0.10}, 2022: {"n": 0, "mean_R": float("nan")},
                2023: {"n": 70, "mean_R": -0.05}},
        "ETH": {2021: {"n": 60, "mean_R": -0.02}, 2023: {"n": 50, "mean_R": -0.02}},
        "SOL": {2023: {"n": 40, "mean_R": 0.10}},
    }
    top = [
        dict(label="ema=20|sl=1.5|tp=2", pooled_mean_R=0.05, equal_mean_R=0.03, plateau=0.04,
             n_pos=2, n_sym=3, per_symbol={"BTC": {"mean_R": 0.06, "n": 40},
                                             "ETH": {"mean_R": -0.01, "n": 40},
                                             "SOL": {"mean_R": 0.09, "n": 13}}),
        dict(label="ema=50|sl=2.0|tp=3", pooled_mean_R=0.02, equal_mean_R=-0.01, plateau=0.01,
             n_pos=1, n_sym=3, per_symbol={"BTC": {"mean_R": 0.04, "n": 30},
                                             "ETH": {"mean_R": -0.03, "n": 30},
                                             "SOL": {"mean_R": -0.02, "n": 10}}),
    ]
    flags = [
        Flag("警报", "SIGN_SPLIT", "合并平均 +0.020R，但 1/3 个币为负：ETH −0.020R"),
        Flag("警报", "GROSS_LT_COST", "毛优势不够付成本：ETH 毛 +8.0bp ≤ 成本 11.0bp"),
        Flag("注意", "LOW_N", "n < 50 的币：SOL 40 笔"),
        Flag("注意", "FUNDING_DEFAULT", "资金费只有 BTC 96.0%、SOL 66.7% 是真实历史"),
        Flag("注意", "COST_PLACEHOLDER", "成本为占位值，未核实"),
    ]
    return {
        "name": "测试策略-突破",
        "hypothesis": "压缩后的突破会被跟随者推动，直到流动性耗尽。",
        "phase": "dev",
        "tf": "15m",
        "entry": "next_open",
        "generated_utc": "2026-12-09 01:00:00",
        "elapsed_s": 12.34,
        "symbols": ["SOL", "ETH", "BTC"],
        "data": {
            "BTC": dict(first_utc="2021-01-01 00:00", last_utc="2023-12-31 23:45", n_bars=140000,
                        gaps=2, warm_bars=200, warm_reason="最长指标窗口 ×2", trade_start_utc="2021-01-03"),
            "ETH": dict(first_utc="2021-01-01 00:00", last_utc="2023-12-31 23:45", n_bars=140000,
                        gaps=0, warm_bars=200, warm_reason="最长指标窗口 ×2", trade_start_utc="2021-01-03"),
            "SOL": dict(first_utc="2021-06-01 00:00", last_utc="2023-12-31 23:45", n_bars=90000,
                        gaps=5, warm_bars=200, warm_reason="最长指标窗口 ×2", trade_start_utc="2021-06-03"),
        },
        "costs": {"profile": "taker_default", "status": "placeholder_unverified",
                  "note": "未经实测", "fee_taker": 0.0006, "fee_maker": 0.0002,
                  "slip": {"BTC": 0.0002, "ETH": 0.0002, "SOL": 0.001}, "slip_limit": 0.0},
        "funding": {
            "BTC": dict(events=3000, real=2880, real_frac=0.96, default_rate=0.0001),
            "ETH": dict(events=3000, real=3000, real_frac=1.0, default_rate=0.0001),
            "SOL": dict(events=1500, real=1000, real_frac=0.6667, default_rate=0.0001),
        },
        "grid": {"n_sig": 4, "n_exit": 12, "n_configs": 48, "n_runs": 144, "n_trials_cum": 512},
        "base": {
            "label": "ema=20|sl=1.5|tp=2",
            "per_symbol": per,
            "pooled": pooled,
            "equal": {"mean_R": 0.037, "n_used": 3},
            "by_year": by_year,
        },
        "top": top,
        "dist": {"p10": -0.05, "p50": 0.01, "p90": 0.06, "frac_positive": 0.55, "base_pct_rank": 0.8},
        "flags": flags,
        "audit": {"lookahead": {"status": "通过", "detail": "截断测试通过"},
                  "warmup": {"status": "通过", "detail": "预热期无成交"}},
        "info": {
            "BTC": {"entries": 120, "bad_orders": 0, "blocked_warmup": 3, "blocked_in_position": 40,
                    "blocked_exit_bar": 2, "blocked_last_bar": 0, "end_closed": 1, "open_at_end": 0,
                    "both_stop_first": 4, "gap_fills": 2, "funding_charges": 4000},
            "ETH": {"entries": 110, "bad_orders": 0, "blocked_warmup": 3, "blocked_in_position": 38,
                    "blocked_exit_bar": 1, "blocked_last_bar": 0, "end_closed": 0, "open_at_end": 1,
                    "both_stop_first": 2, "gap_fills": 1, "funding_charges": 4000},
            "SOL": {"entries": 40, "bad_orders": 2, "blocked_warmup": 0, "blocked_in_position": 10,
                    "blocked_exit_bar": 0, "blocked_last_bar": 0, "end_closed": 0, "open_at_end": 0,
                    "both_stop_first": 0, "gap_fills": 0, "funding_charges": 1500},
        },
    }


def test_full_report_contains_key_strings():
    txt = rp.render(full_R())
    assert "警报" in txt
    assert "成本为占位值，未核实" in txt
    assert "已验证" in txt
    assert "▲" in txt and "▼" in txt
    assert "逐笔合并" in txt and "各币等权" in txt
    assert "本报告只陈述事实，不构成结论；负面结果照实写。" in txt
    assert "# 测试策略-突破 — 开发回测报告" in txt
    assert "不利事实与警报" in txt
    assert "（推断）" in txt  # FUNDING_DEFAULT 的标注


def test_btc_eth_rows_come_first():
    txt = rp.render(full_R())
    i_btc = txt.index("| BTC |")
    i_eth = txt.index("| ETH |")
    i_sol = txt.index("| SOL |")
    i_pool = txt.index("| 逐笔合并 |")
    i_eq = txt.index("| 各币等权 |")
    assert i_btc < i_eth < i_sol < i_pool < i_eq


def test_alerts_come_before_notes_and_before_tables():
    txt = rp.render(full_R())
    i_warn = txt.index("**警报**（SIGN_SPLIT）")
    i_note = txt.index("注意（LOW_N）")
    i_table = txt.index("## 基线配置")
    assert i_warn < i_note < i_table


def test_negative_sign_and_direction_markers():
    txt = rp.render(full_R())
    assert "−0.020R ▼" in txt
    assert "+0.031R ▲" in txt


def test_no_flags_line():
    R = full_R()
    R["flags"] = []
    assert "没有触发任何警报（已验证：见下方各表）" in rp.render(R)


def test_hypothesis_missing_warning():
    R = full_R()
    R["hypothesis"] = ""
    assert "⚠ 没有填写假设。按研究规则，假设要在看数据之前写下来。" in rp.render(R)


def test_hypothesis_verbatim():
    R = full_R()
    assert "压缩后的突破会被跟随者推动，直到流动性耗尽。" in rp.render(R)


def test_minimal_report_does_not_crash_and_marks_unchecked():
    txt = rp.render({"name": "只有名字"})
    assert "只有名字" in txt
    assert "未检查" in txt
    assert "⚠ 没有填写假设" in txt
    assert "本报告只陈述事实，不构成结论；负面结果照实写。" in txt


def test_empty_dict_and_bad_types():
    assert "未命名" in rp.render({})
    try:
        rp.render(None)
    except TypeError:
        pass
    else:
        raise AssertionError("render(None) 应该抛 TypeError")


def test_nan_and_inf_do_not_crash():
    R = full_R()
    R["base"]["per_symbol"]["BTC"]["mean_R"] = float("nan")
    R["base"]["per_symbol"]["BTC"]["pf"] = float("inf")
    txt = rp.render(R)
    assert "∞" in txt
    assert "nan" not in txt.lower()


def test_many_flags_render_in_order_and_labels():
    R = full_R()
    R["flags"] = [
        {"level": "注意", "code": "END_CLOSED", "text": "有段末强平 1 笔"},
        Flag("警报", "LOOKAHEAD", "前视审计失败：BTC 第 12 根用到了未来数据"),
        Flag("注意", "AUDIT_SKIPPED", "前视审计未运行"),
        Flag("警报", "GROSS_LT_COST", "毛优势不够付成本：SOL 毛 +5.0bp ≤ 成本 10.0bp"),
        Flag("警报", "TOO_GOOD", "年化 Sharpe 4.2 > 3：按项目规则默认是 bug，先排查前视 / 数据泄露 / 成本漏算"),
        Flag("注意", "T_WEAK", "合并平均 +0.024R，逐笔 t = +1.20 < 2，统计力度弱"),
        {"level": "警报", "code": "UNKNOWN_CODE", "text": "未知项"},
    ]
    txt = rp.render(R)
    # 警报全部在注意之前
    flag_lines = [ln for ln in txt.splitlines() if ln.startswith("- ")]
    levels = ["警报" if "**警报**" in ln else "注意" for ln in flag_lines]
    first_note = levels.index("注意")
    assert all(lv == "警报" for lv in levels[:first_note])
    assert all(lv == "注意" for lv in levels[first_note:])
    assert "（已验证）" in txt
    assert "未知项（推断）" in txt
    assert "前视审计失败" in txt


def test_write_does_not_overwrite(tmp_path):
    R = full_R()
    p1 = rp.write(R, tmp_path / "report.md")
    assert p1 == tmp_path / "report.md"
    first = p1.read_text(encoding="utf-8")
    R2 = dict(R, name="第二份")
    p2 = rp.write(R2, tmp_path / "report.md")
    assert p2 == tmp_path / "report_2.md"
    p3 = rp.write(R2, tmp_path / "report.md")
    assert p3 == tmp_path / "report_3.md"
    assert p1.read_text(encoding="utf-8") == first
    assert "第二份" in p2.read_text(encoding="utf-8")


def test_write_creates_parent_dir(tmp_path):
    p = rp.write({"name": "x"}, tmp_path / "sub" / "dir" / "a.md")
    assert p.exists() and p.name == "a.md"


def test_year_table_and_nan_year():
    txt = rp.render(full_R())
    assert "| 2022 |" in txt
    # 2022 年 BTC 无成交 -> 0 / —
    line_2022 = [ln for ln in txt.splitlines() if ln.startswith("| 2022 |")][0]
    assert "0 / —" in line_2022


def test_costs_section_placeholder_and_ratio_bp():
    txt = rp.render(full_R())
    assert "吃单手续费（每边）" in txt
    assert "6.00bp" in txt  # 0.0006 -> 6 bp
    assert "**成本为占位值，未核实**" in txt


def test_funding_coverage_values():
    txt = rp.render(full_R())
    assert "96.0%" in txt
    assert "66.7%" in txt
    assert "+0.0100%/8h" in txt


def test_top_table_lists_k_of_n():
    txt = rp.render(full_R())
    assert "2/3 个币为正" in txt
    assert "排名按平台分" in txt or "排名按平台分（自己 + 相邻参数的中位数）" in txt


def test_checks_section_counters():
    txt = rp.render(full_R())
    assert "前视审计（lookahead）：通过" in txt
    assert "| SOL | 40 | 2 |" in txt


def test_render_is_deterministic_for_same_input():
    assert rp.render(full_R()) == rp.render(full_R())


def test_nothing_crashes_with_nan_array_values():
    R = full_R()
    R["base"]["pooled"]["mean_R"] = np.float64("nan")
    R["base"]["equal"]["mean_R"] = np.float64("nan")
    txt = rp.render(R)
    assert isinstance(txt, str)
    assert "逐笔合并" in txt
