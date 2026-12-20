"""vx 中文报告模块：把一次回测的结果字典 R 渲染为 Markdown。

只依赖标准库与 numpy。原则：默认计入成本；永远按币种拆开（BTC、ETH 排最前）；
不利事实与警报放最上面；只陈述事实，不下「通过 / 否定」的结论标签；
每条带数字的陈述后标注「已验证 / 推断 / 未检查」。缺失的键写「未检查」，不会崩溃。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

_MISS = "未检查"
_NA = "—"
PHASE_CN = {"dev": "开发", "val": "验证", "ref": "参考"}
PLACEHOLDER_STATUS = "placeholder_unverified"
PLACEHOLDER_TEXT = "成本为占位值，未核实"
NO_FLAG_LINE = "没有触发任何警报（已验证：见下方各表）"
NO_HYPO = "⚠ 没有填写假设。按研究规则，假设要在看数据之前写下来。"
END_LINE = "本报告只陈述事实，不构成结论；负面结果照实写。"
_LABELS = ("已验证", "推断", "未检查")

# 每个 flag 代码对应的标注：由本次运行数据直接算出的为「已验证」
LABEL_BY_CODE = {
    "SIGN_SPLIT": "已验证",
    "POOL_VS_EQUAL": "已验证",
    "ONE_COIN": "已验证",
    "BTC_ETH": "已验证",
    "LOW_N": "已验证",
    "T_WEAK": "已验证",
    "GROSS_LT_COST": "已验证",
    "TOO_GOOD": "已验证",
    "BAD_ORDERS": "已验证",
    "END_CLOSED": "已验证",
    "LOOKAHEAD": "已验证",
    "FUNDING_DEFAULT": "推断",
    "COST_PLACEHOLDER": "未检查",
    "AUDIT_SKIPPED": "未检查",
    "NOT_BEYOND_RANDOM": "已验证",
    "DSR_FAIL": "已验证",
    "WF_OOS_NEG": "已验证",
    "LIQUIDATION": "推断",
}


# ---------------------------------------------------------------- 格式化

def _isnum(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _sg(x, spec):
    return format(float(x), spec).replace("-", "−")


def _fmt(x, fn):
    """None → 未检查；NaN → —（无定义）；inf → ∞；非数字原样输出。"""
    if x is None:
        return _MISS
    if not _isnum(x):
        return str(x)
    v = float(x)
    if math.isnan(v):
        return _NA
    if math.isinf(v):
        return "∞" if v > 0 else "−∞"
    return fn(v)


def _R(x):
    return _fmt(x, lambda v: _sg(v, "+.3f") + "R")


def _Rarrow(x):
    def f(v):
        arrow = " ▲" if v > 0 else (" ▼" if v < 0 else "")
        return _sg(v, "+.3f") + "R" + arrow
    return _fmt(x, f)


def _bp(x):
    return _fmt(x, lambda v: _sg(v, "+.1f") + "bp")


def _ratio_bp(x):
    """比例（如 0.0006）换算为 bp（×1e4），无符号。"""
    return _fmt(x, lambda v: f"{v * 1e4:.2f}bp")


def _t(x):
    return _fmt(x, lambda v: _sg(v, "+.2f"))


def _pct(x):
    return _fmt(x, lambda v: f"{v * 100:.1f}%")


def _pf(x):
    return _fmt(x, lambda v: f"{v:.2f}")


def _int(x):
    return _fmt(x, lambda v: str(int(round(v))))


def _rate(x):
    return _fmt(x, lambda v: f"{v * 100:+.4f}%/8h")


def _esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def _table(headers, rows):
    out = ["| " + " | ".join(_esc(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_esc(c) for c in r) + " |")
    return out


# ---------------------------------------------------------------- 取值辅助

def _g(d, *keys):
    """安全取嵌套键；缺失返回 None。"""
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _as_dict(x):
    return x if isinstance(x, dict) else {}


def _order_syms(syms):
    head = [s for s in ("BTC", "ETH") if s in syms]
    return head + [s for s in syms if s not in head]


def _symbols(R):
    syms = R.get("symbols")
    if not isinstance(syms, (list, tuple)) or not syms:
        per = _g(R, "base", "per_symbol")
        data = R.get("data")
        if isinstance(per, dict) and per:
            syms = list(per.keys())
        elif isinstance(data, dict):
            syms = list(data.keys())
        else:
            syms = []
    out = []
    for s in syms:
        s = str(s)
        if s not in out:
            out.append(s)
    return _order_syms(out)


def _flag_fields(f):
    if isinstance(f, dict):
        return f.get("level"), f.get("code"), f.get("text")
    return getattr(f, "level", None), getattr(f, "code", None), getattr(f, "text", None)


def _flag_line(f):
    level, code, text = _flag_fields(f)
    is_warn = level == "警报"
    marker = "**警报**" if is_warn else "注意"
    text = "" if text is None else str(text)
    code = "" if code is None else str(code)
    if not any(lb in text for lb in _LABELS):
        text = f"{text}（{LABEL_BY_CODE.get(code, '推断')}）"
    return (0 if is_warn else 1), f"- {marker}（{code}）：{text}"


# ---------------------------------------------------------------- 各段

def _sec_header(R):
    name = R.get("name") or "未命名"
    phase = R.get("phase")
    phase_cn = PHASE_CN.get(phase, phase) if phase else _MISS
    tf = R.get("tf") or _MISS
    entry = R.get("entry") or _MISS
    gen = R.get("generated_utc") or _MISS
    el = _fmt(R.get("elapsed_s"), lambda v: f"{v:.1f} s")
    meta = f"周期 {tf} ｜ 进场方式 {entry} ｜ 生成时间 {gen} UTC ｜ 耗时 {el}"
    return [f"# {name} — {phase_cn}回测报告", "", meta, ""]


def _sec_flags(R):
    lines = ["## 不利事实与警报", ""]
    if R.get("flags") is None:
        return lines + [f"{_MISS}（R 中没有 flags）", ""]
    flags = R.get("flags") or []
    if not flags:
        return lines + [NO_FLAG_LINE, ""]
    items = sorted((_flag_line(f) for f in flags), key=lambda x: x[0])
    return lines + [line for _, line in items] + [""]


def _sec_hypothesis(R):
    h = R.get("hypothesis")
    lines = []
    if R.get("summary"):
        lines += ["## 简介", "", R["summary"], ""]
    lines += ["## 假设（原文照录）", ""]
    if h is None or not str(h).strip():
        lines.append(NO_HYPO)
    else:
        lines.append(str(h).rstrip())
    return lines + [""]


def _sec_costs(R, syms):
    costs = R.get("costs")
    lines = ["## 成本假设", ""]
    if not isinstance(costs, dict):
        return lines + [f"{_MISS}（R 中没有 costs）", ""]
    status = costs.get("status")
    placeholder = status == PLACEHOLDER_STATUS
    if placeholder:
        lines.append(f"**{PLACEHOLDER_TEXT}**：费率、滑点与资金费假设均未经实测（未检查）。")
    lines.append(f"状态：{status or _MISS}")
    lines.append("")
    slip = _as_dict(costs.get("slip"))
    rows = [
        ["成本档位（profile）", costs.get("profile") or _MISS],
        ["吃单手续费（每边）", _ratio_bp(costs.get("fee_taker"))],
        ["挂单手续费（每边）", _ratio_bp(costs.get("fee_maker"))],
        ["限价成交滑点", _ratio_bp(costs.get("slip_limit"))],
    ]
    for s in syms:
        rows.append([f"吃单滑点（每边）{s}", _ratio_bp(slip.get(s))])
    lines += _table(["项目", "取值"], rows)
    lines.append("")
    if placeholder:
        lines.append("（未检查：以上为占位值。比例已 ×1e4 换算为 bp；手续费与滑点在成本列中按正数计为付出。）")
    else:
        lines.append("（已验证：本次运行使用的成本值。比例已 ×1e4 换算为 bp；成本列按正数计为付出。）")
    lines.append("")

    # 资金费覆盖率
    fund = R.get("funding")
    lines += ["资金费覆盖率：", ""]
    if not isinstance(fund, dict):
        lines += [f"{_MISS}（R 中没有 funding）", ""]
        return lines
    rows = []
    any_default = False
    for s in syms:
        f = fund.get(s)
        if not isinstance(f, dict):
            rows.append([s, _MISS, _MISS, _MISS, _MISS])
            continue
        rf = f.get("real_frac")
        if _isnum(rf) and not math.isnan(float(rf)) and float(rf) < 1:
            any_default = True
        rows.append([s, _int(f.get("events")), _int(f.get("real")), _pct(rf), _rate(f.get("default_rate"))])
    lines += _table(["币", "资金费事件数", "真实历史", "真实占比", "默认费率"], rows)
    lines.append("")
    if any_default:
        lines.append("未用真实历史的那部分资金费按默认费率计：对空头是系统性加分，对多头是扣分"
                     "（推断；真实占比见上表，已验证）。")
    else:
        lines.append("全部资金费为真实历史（已验证）。")
    return lines + [""]


_BASE_HEADERS = ["币", "笔数", "胜率", "平均 R", "t（逐笔）", "t（按月聚类）", "95% CI（平均 R）",
                 "净 bp", "毛 bp", "手续费 bp", "滑点 bp", "资金费 bp", "PF", "最长连亏", "MDD(1% 风险)"]


def _metric_cells(d):
    if not isinstance(d, dict):
        return [_MISS] * 14
    n_txt = _int(d.get("n"))
    if "n_long" in d or "n_short" in d:
        n_txt += f"（多 {_int(d.get('n_long'))} / 空 {_int(d.get('n_short'))}）"
    lo, hi = d.get("ci_lo"), d.get("ci_hi")
    ci = _MISS if lo is None and hi is None else f"[{_R(lo)}, {_R(hi)}]"
    return [
        n_txt,
        _pct(d.get("win_rate")),
        _Rarrow(d.get("mean_R")),
        _t(d.get("t_R")),
        _t(d.get("cluster_t")),
        ci,
        _bp(d.get("mean_ret_bp")),
        _bp(d.get("gross_bp")),
        _bp(d.get("fee_bp")),
        _bp(d.get("slip_bp")),
        _bp(d.get("fund_bp")),
        _pf(d.get("pf")),
        _int(d.get("max_consec_loss")),
        _pct(d.get("mdd_1pct")),
    ]


def _equal_cells(eq):
    if not isinstance(eq, dict):
        return [_MISS, _NA, _Rarrow(None)] + [_NA] * 11
    n_txt = f"{_int(eq.get('n_used'))} 个币"
    return [n_txt, _NA, _Rarrow(eq.get("mean_R"))] + [_NA] * 11


def _sec_base(R, syms):
    base = R.get("base")
    lines = ["## 基线配置：按币种结果（BTC、ETH 排最前）", ""]
    if not isinstance(base, dict):
        return lines + [f"{_MISS}（R 中没有 base）", ""]
    lines += [f"基线配置：{base.get('label') or _MISS}", ""]
    per = _as_dict(base.get("per_symbol"))
    rows = [[s] + _metric_cells(per.get(s)) for s in syms]
    pooled = base.get("pooled")
    rows.append(["逐笔合并"] + _metric_cells(pooled if isinstance(pooled, dict) else None))
    eq = base.get("equal")
    rows.append(["各币等权"] + _equal_cells(eq if isinstance(eq, dict) else None))
    lines += _table(_BASE_HEADERS, rows)
    lines += [
        "",
        "（已验证：表中数字来自本次运行；平均 R 后的 ▲ / ▼ 标示方向。费用与资金费为正数表示付出。）",
        "（推断：95% CI 为按月整块 bootstrap 的抽样近似，区间不是严格保证；MDD 按 1% 风险复利计算。）",
        "",
    ]
    return lines


def _sec_years(R, syms):
    by = _g(R, "base", "by_year")
    lines = ["## 基线分年表（笔数 / 平均 R）", ""]
    if not isinstance(by, dict):
        return lines + [f"{_MISS}（base.by_year 缺失）", ""]
    years = set()
    for s in syms:
        dy = by.get(s)
        if isinstance(dy, dict):
            for y in dy:
                try:
                    years.add(int(y))
                except (TypeError, ValueError):
                    continue
    if not years:
        return lines + ["没有分年数据。", ""]
    rows = []
    for y in sorted(years):
        row = [str(y)]
        for s in syms:
            dy = by.get(s)
            if not isinstance(dy, dict):
                row.append(_MISS)
                continue
            ent = dy.get(y, dy.get(str(y)))
            if not isinstance(ent, dict):
                row.append(_NA)
                continue
            row.append(f"{_int(ent.get('n'))} / {_R(ent.get('mean_R'))}")
        rows.append(row)
    lines += _table(["年"] + syms, rows)
    lines += ["", "（已验证：数字来自本次运行；无成交的年份平均 R 为 —。）", ""]
    return lines


def _sec_grid(R, syms):
    grid = R.get("grid")
    dist = R.get("dist")
    top = R.get("top")
    lines = ["## 参数网格概览", ""]
    if isinstance(grid, dict):
        lines.append(
            f"本次 {_int(grid.get('n_configs'))} 组配置（信号 {_int(grid.get('n_sig'))} × "
            f"出场 {_int(grid.get('n_exit'))}），运行 {_int(grid.get('n_runs'))} 次；"
            f"累计试验次数 {_int(grid.get('n_trials_cum'))}（已验证：多重比较的分母）。"
        )
    else:
        lines.append(f"{_MISS}（R 中没有 grid）")
    lines.append("")
    if isinstance(grid, dict) and _isnum(grid.get("n_unqualified")):
        lines.append(
            f"合格条件：至少 {_int(grid.get('n_need'))} 个币的 n ≥ {_int(grid.get('min_trades'))}。"
            f"{_int(grid.get('n_unqualified'))} 组配置因笔数不足未参与排名与分布"
            f"（合格 {_int(grid.get('n_qualified'))} 组）。等权 mean_R 仍只对 n ≥ min_trades 的币取平均（已验证）。"
        )
        lines.append("")
    if isinstance(dist, dict):
        lines.append(
            f"合格配置的合并 mean_R 分布：p10 {_R(dist.get('p10'))}，p50 {_R(dist.get('p50'))}，"
            f"p90 {_R(dist.get('p90'))}；为正的比例 {_pct(dist.get('frac_positive'))}；"
            f"基线所处分位 {_pct(dist.get('base_pct_rank'))}（已验证）。"
        )
    else:
        lines.append(f"分布：{_MISS}（R 中没有 dist）")
    lines += ["", "Top 配置：排名按平台分（自己 + 相邻参数的中位数），单点最高值不可信。"
              "（已验证：排序来自本次运行）", ""]
    if not isinstance(top, list):
        return lines + [f"{_MISS}（R 中没有 top）", ""]
    if not top:
        return lines + ["没有可展示的配置。", ""]
    rows = []
    for i, e in enumerate(top[:10], 1):
        if not isinstance(e, dict):
            continue
        ps = _as_dict(e.get("per_symbol"))
        if _isnum(e.get("n_pos")) and _isnum(e.get("n_sym")):
            kn = f"{int(e['n_pos'])}/{int(e['n_sym'])} 个币为正"
        else:
            means = [ps[s].get("mean_R") for s in syms if isinstance(ps.get(s), dict)]
            means = [m for m in means if _isnum(m) and not math.isnan(float(m))]
            kn = f"{sum(1 for m in means if m > 0)}/{len(means)} 个币为正"
        per_txt = "；".join(
            f"{s} {_R(ps[s].get('mean_R'))}（n={_int(ps[s].get('n'))}）"
            for s in syms if isinstance(ps.get(s), dict)
        )
        rows.append([
            str(i),
            e.get("label") or _MISS,
            _R(e.get("plateau")),
            _R(e.get("pooled_mean_R")),
            _R(e.get("equal_mean_R")),
            kn,
            per_txt or _MISS,
        ])
    lines += _table(["排名", "配置", "平台分", "合并 R", "等权 R", "k/N 个币为正", "各币 R"], rows)
    return lines + [""]


def _audit_line(name, a):
    if not isinstance(a, dict):
        return f"- {name}：{_MISS}（audit 缺失）"
    st = a.get("status") or _MISS
    det = a.get("detail")
    lab = "已验证" if st in ("通过", "失败") else "未检查"
    tail = f"，{det}" if det else ""
    return f"- {name}：{st}{tail}（{lab}）"


def _sec_checks(R, syms):
    lines = ["## 检查项", ""]
    run_phase = _g(R, "audit", "phase")
    if isinstance(run_phase, str) and run_phase != "dev":
        lines.append(f"- 审计所用数据：开发段（dev）。审计在开发段数据上完成，本段（{run_phase}）不再重复审计。")
    else:
        lines.append("- 审计所用数据：开发段（dev）。")
    lines.append(_audit_line("前视审计（lookahead）", _g(R, "audit", "lookahead")))
    cov = _g(R, "audit", "lookahead", "coverage")
    lines.append(f"  - {cov}（已验证）" if isinstance(cov, str) and cov else f"  - 覆盖：{_MISS}")
    lines.append(_audit_line("预热审计（warmup）", _g(R, "audit", "warmup")))
    lines.append("")

    data = R.get("data")
    lines += ["数据范围与预热（每币）：", ""]
    if not isinstance(data, dict):
        lines += [f"{_MISS}（R 中没有 data）", ""]
    else:
        rows = []
        for s in syms:
            d = _as_dict(data.get(s))
            rows.append([
                s,
                d.get("first_utc") or _MISS,
                d.get("last_utc") or _MISS,
                _int(d.get("n_bars")),
                _int(d.get("gaps")),
                _int(d.get("warm_bars")),
                d.get("warm_reason") or _MISS,
                d.get("trade_start_utc") or _MISS,
            ])
        lines += _table(["币", "首根 K 线（UTC）", "末根 K 线（UTC）", "K 线数", "数据缺口",
                         "预热 bar 数", "预热由什么决定", "交易起点（UTC）"], rows)
        lines += ["", "（已验证：数据范围、缺口与预热长度来自本次加载记录。）", ""]

    info = R.get("info")
    lines += ["计数器（每币）：", ""]
    if not isinstance(info, dict):
        lines += [f"{_MISS}（R 中没有 info）", ""]
    else:
        rows = []
        for s in syms:
            d = info.get(s)
            def c(key, d=d):
                return _int(d.get(key)) if isinstance(d, dict) else _MISS
            rows.append([
                s,
                c("entries"),
                c("bad_orders"),
                c("blocked_warmup"),
                c("blocked_in_position"),
                c("blocked_exit_bar"),
                c("blocked_last_bar"),
                c("end_closed"),
                c("open_at_end"),
                c("both_stop_first"),
                c("gap_fills"),
                c("funding_charges"),
            ])
        lines += _table(["币", "开仓笔数", "非法委托", "拦截：预热期", "拦截：已有仓位",
                         "拦截：平仓当根", "拦截：最后一根", "段末强平", "期末仍持仓（不计入）",
                         "同根止损与止盈冲突", "跳空成交", "资金费结算次数"], rows)
        lines += ["", "（已验证：计数器来自本次运行。）", ""]

    er = R.get("exit_reasons")
    if isinstance(er, dict):
        names = []
        for s in syms:
            for k in _as_dict(er.get(s)):
                if k not in names:
                    names.append(k)
        lines += ["基线平仓原因（每币笔数；LVL = 结构位离场）：", ""]
        if not names:
            lines += ["（基线没有成交）", ""]
        else:
            rows = [[s] + [_int(_as_dict(er.get(s)).get(k, 0)) for k in names] for s in syms]
            lines += _table(["币"] + names, rows)
            lines += ["", "（已验证：按基线逐笔成交的平仓原因计数。）", ""]
    return lines


def _sec_robust(R, syms):
    """稳健性与账户层：随机进场对照、DSR、dev 段滚动前推、MAE/MFE 与杠杆、组合。没有的部分不写。"""
    lines = []
    ctl = R.get("control")
    if isinstance(ctl, dict):
        lines += ["## 随机进场对照", "",
                  f"{_int(ctl.get('n_draws'))} 组随机进场：每币按月保留信号根数，方向按基线全段的做多比例随机抽，位置随机放到有效的根上；"
                  "出场、成本、止损全部沿用基线，走同一个撮合内核。", ""]
        rows = []
        for s in syms:
            d = _as_dict(_as_dict(ctl.get("per_symbol")).get(s))
            if "skipped" in d:
                rows.append([s, _NA, _NA, _NA, _NA, d["skipped"]])
                continue
            rows.append([s, _pct(d.get("base_pct")), _R(d.get("p50")), _R(d.get("p95")),
                         f"{_bp(d.get('base_gross_bp'))} / {_bp(d.get('gross_bp_p50'))}", ""])
        pl = _as_dict(ctl.get("pooled"))
        if pl:
            kept = ctl.get("pooled_symbols") or []
            note = "" if len(kept) == len(syms) else f"只合并 {'、'.join(kept)}（与随机组同一组币）"
            rows.append(["合并", _pct(pl.get("base_pct")), _R(pl.get("p50")), _R(pl.get("p95")), _NA, note])
        lines += _table(["币", "基线超过随机组的比例", "随机 p50", "随机 p95", "毛 bp 基线 / 随机中位", "备注"], rows)
        lines += ["", "（已验证：随机组用同一内核逐笔撮合；不计入试验次数。）", ""]
    dsr = R.get("dsr")
    if isinstance(dsr, dict):
        lines += ["## DSR（按试验次数打折的 Sharpe）", "",
                  f"- 基线合并月度 Sharpe（年化）{_sg(dsr.get('sr_annual'), '+.2f')}，月数 {_int(dsr.get('T'))}，"
                  f"累计试验次数 {_int(dsr.get('n_trials'))}（{dsr.get('var_source') or _MISS}）",
                  f"- 纯运气可达的 Sharpe 门槛 SR0（月度）{_sg(dsr.get('sr0'), '+.3f')}；"
                  f"**DSR = {_sg(dsr.get('dsr'), '.2f')}**（≥ 0.95 才算排除运气）",
                  "", "（已验证：Bailey & López de Prado 2014 公式，按月收益 = 1% × 月 R 合计计算。）", ""]
    wf = R.get("wf")
    if isinstance(wf, dict):
        lines += ["## dev 段滚动前推", ""]
        if not wf.get("windows"):
            lines += [f"月数不足一个完整窗口（训练 {wf.get('train')} 个月 + 测试 {wf.get('test')} 个月），未计算。", ""]
        else:
            rows = [[w["train_period"], w["label"], _R(w["train_mean_R"]), w["test_period"], _int(w["test_n"]),
                     _R(w["test_mean_R"])] for w in wf["windows"]]
            lines += _table(["训练窗", "选中配置", "训练 mean R", "测试窗", "测试笔数", "测试 mean R"], rows)
            lines += ["",
                      f"- 拼接后的样本外：{_int(wf.get('oos_n'))} 笔，mean R {_R(wf.get('oos_mean_R'))}，"
                      f"按月聚类 t {_t(wf.get('oos_t'))}；测试窗为正的比例 {_pct(wf.get('frac_pos'))}",
                      f"- 全段最优配置（样本内）：{wf.get('is_best_label') or _NA}，mean R {_R(wf.get('is_best_mean_R'))}",
                      f"- 被选中的配置有 {_int(wf.get('n_distinct'))} 种，最常见的一种占 {_pct(wf.get('top_share'))}",
                      "", "（已验证：只用 dev 段已算好的月度结果，每个训练窗按合并 mean R 选配置。）", ""]
    rk = R.get("risk")
    if isinstance(rk, dict):
        per = _as_dict(rk.get("per_symbol"))
        lines += ["## 风险：MAE / MFE 与杠杆", ""]
        rows = [[s, _sg(_as_dict(per.get(s)).get("mae_R_med"), ".2f"), _sg(_as_dict(per.get(s)).get("mae_R_p95"), ".2f"),
                 _sg(_as_dict(per.get(s)).get("mfe_R_med"), ".2f"), _sg(_as_dict(per.get(s)).get("mfe_R_p95"), ".2f"),
                 _pct(_as_dict(per.get(s)).get("max_mae_pct")), _sg(_as_dict(per.get(s)).get("safe_lev"), ".1f")]
                for s in syms]
        lines += _table(["币", "MAE 中位 (R)", "MAE p95 (R)", "MFE 中位 (R)", "MFE p95 (R)", "最大 MAE", "最大安全杠杆 ×"], rows)
        lines += ["", f"（推断：用整根 K 线高低点，盘中平仓那根偏保守；最大安全杠杆 = 1 / (最大 MAE 比例 + 维持保证金率 "
                      f"{_sg(rk.get('mmr'), '.1%')})，逐仓。）", ""]
    pf = R.get("portfolio")
    if isinstance(pf, dict):
        lines += ["## 组合（多币共享资金）", "",
                  f"- 设置：初始 {_sg(pf.get('init'), 'g')}，每笔风险 {_pct(pf.get('risk'))}，"
                  f"最大同时持仓 {pf.get('max_pos') or '不限'}，杠杆上限 {pf.get('leverage') or '不限'}",
                  f"- 结果：期末 {_sg(pf.get('final'), '.2f')}（{_pct(pf.get('ret'))}），已实现权益最大回撤 {_pct(pf.get('mdd'))}",
                  f"- 成交 {_int(pf.get('n_taken'))} 笔；因持仓上限跳过 {_int(pf.get('n_skip_maxpos'))}，"
                  f"因杠杆上限跳过 {_int(pf.get('n_skip_lev'))}，按 MAE 判断强平 {_int(pf.get('n_liq'))}",
                  "", "（推断：事后模拟，按已实现盈亏记权益；R 已含全部成本。）", ""]
    return lines


# ---------------------------------------------------------------- 公开接口

def render(R: dict) -> str:
    """把结果字典 R 渲染为 Markdown 文本。缺失的键写「未检查」，不会崩溃。"""
    if not isinstance(R, dict):
        raise TypeError("render 的参数必须是 dict（结果字典 R）")
    syms = _symbols(R)
    lines: list[str] = []
    lines += _sec_header(R)
    lines += _sec_flags(R)
    lines += _sec_hypothesis(R)
    lines += _sec_costs(R, syms)
    lines += _sec_base(R, syms)
    lines += _sec_years(R, syms)
    lines += _sec_grid(R, syms)
    lines += _sec_robust(R, syms)
    lines += _sec_checks(R, syms)
    lines += [END_LINE, ""]
    return "\n".join(lines)


def write(R: dict, path) -> Path:
    """把报告写入 path。目标已存在时不覆盖，自动改名为 xxx_2.md、xxx_3.md …。返回实际路径。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = render(R)
    candidate = p
    k = 2
    while True:
        try:
            with open(candidate, "x", encoding="utf-8") as fh:
                fh.write(text)
            return candidate
        except FileExistsError:
            candidate = p.with_name(f"{p.stem}_{k}{p.suffix}")
            k += 1
