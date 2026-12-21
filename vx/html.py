"""HTML 报告：纯 Python 生成内联 SVG，单文件、无外部依赖、离线可看。

内容：警报 → 基线按币表 → 权益曲线（1% 风险复利）与回撤 → 按年柱状图 → 参数热力图（基线画框）
→ R 分布 → 随机进场对照直方图 → MAE / MFE 散点 → 滚动前推 → 组合曲线。
Markdown 报告（report.py）仍是权威的文字版；这里只负责“看图”。K 线上标交易用 vx.ui。

配色：分类色按固定顺序给币（BTC、ETH 先），热力图用蓝↔红发散色、灰色中点；浅色 / 深色两套。
每个图形元素都带 <title>（悬停显示数值）。
"""
from __future__ import annotations

import html as _h
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"]
_CSS = """
.vx{color-scheme:light;--bg:#fff;--fg:#191919;--fg2:#666;--grid:#e6e6e6;--axis:#bdbdbd;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;
--neg:#ec4647;--pos:#257de0;--mid:#efefef;--warn:#b42318;--note:#8a6100;
font:14px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans CJK SC",sans-serif;background:var(--bg);color:var(--fg);
max-width:1080px;margin:0 auto;padding:24px}
@media (prefers-color-scheme:dark){.vx{color-scheme:dark;--bg:#191919;--fg:#efefef;--fg2:#9c9c9c;--grid:#2e2e2e;--axis:#555;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;
--neg:#eb6263;--pos:#338ced;--mid:#383838;--warn:#f97066;--note:#fdb022}}
.vx h1{font-size:22px;margin:0 0 4px}.vx h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid var(--grid);padding-bottom:4px}
.vx .sub{color:var(--fg2)}.vx table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin:6px 0}
.vx td,.vx th{padding:3px 10px;border-bottom:1px solid var(--grid);text-align:right}.vx th{color:var(--fg2);font-weight:500}
.vx td:first-child,.vx th:first-child{text-align:left}.vx .warn{color:var(--warn)}.vx .note{color:var(--note)}
.vx svg text{fill:var(--fg2);font-size:11px}.vx svg .lab{fill:var(--fg);font-size:12px}
.vx .legend span{display:inline-block;margin-right:14px}.vx .legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:5px;vertical-align:middle}
.vx .cap{color:var(--fg2);font-size:12px;margin:2px 0 0}
"""


def _e(x) -> str:
    return _h.escape(str(x))


def _f(x, spec="+.3f", suf="") -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if not math.isfinite(v) else f"{v:{spec}}{suf}"


def _day(ms) -> str:
    return datetime.fromtimestamp(int(ms) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def _ticks(lo, hi, n=5):
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = math.ceil(lo / step) * step
    return [start + k * step for k in range(int((hi - start) / step) + 1)]


def _frame(w, h, pad, xlo, xhi, ylo, yhi, *, ylab_fmt="{:.2f}", xlabels=None):
    """坐标轴与网格；返回 (svg 片段, x 映射, y 映射)。"""
    L, R, T, B = pad
    sx = lambda x: L + (x - xlo) / ((xhi - xlo) or 1) * (w - L - R)      # noqa: E731
    sy = lambda y: h - B - (y - ylo) / ((yhi - ylo) or 1) * (h - T - B)  # noqa: E731
    out = []
    for t in _ticks(ylo, yhi):
        y = sy(t)
        out.append(f'<line x1="{L}" x2="{w - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)"/>'
                   f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{_e(ylab_fmt.format(t))}</text>')
    out.append(f'<line x1="{L}" x2="{w - R}" y1="{h - B}" y2="{h - B}" stroke="var(--axis)"/>')
    for x, lab in (xlabels or []):
        out.append(f'<text x="{sx(x):.1f}" y="{h - B + 16}" text-anchor="middle">{_e(lab)}</text>')
    return "".join(out), sx, sy


def _legend(items) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i style="background:var({c})"></i>{_e(n)}</span>' for n, c in items) + "</div>"


def _spread(ys, gap: float, lo: float, hi: float) -> list:
    """把末端标签的 y 坐标错开，相邻至少 gap，并保持在 [lo, hi] 内（按原顺序返回）。"""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):            # 自上而下推开
        out[b] = max(out[b], out[a] + gap)
    if order and out[order[-1]] > hi:             # 超出底部：自下而上整体往上收
        out[order[-1]] = hi
        for a, b in zip(order[::-1], order[::-1][1:]):
            out[b] = min(out[b], out[a] - gap)
    return [min(max(y, lo), hi) for y in out]


def _equity(viz, syms) -> str:
    """每币基线 1% 风险复利权益（按进场时间）；最多画前 8 个币。"""
    series = []
    for k, s in enumerate(syms[:8]):
        d = viz["per_symbol"].get(s) or {}
        R = np.asarray(d.get("R", []), dtype=float)
        if R.size == 0:
            continue
        o = np.argsort(np.asarray(d["entry_ms"]), kind="stable")
        eq = np.cumprod(1.0 + 0.01 * R[o])
        series.append((s, SERIES[k], np.asarray(d["entry_ms"])[o].astype(float), eq))
    if not series:
        return "<p class='sub'>没有成交。</p>"
    w, h, pad = 1000, 300, (56, 70, 12, 26)
    xlo = min(t[2][0] for t in series)
    xhi = max(t[2][-1] for t in series)
    ylo = min(min(e.min() for *_, e in series), 1.0)
    yhi = max(max(e.max() for *_, e in series), 1.0)
    xl = [(t, _day(t)[:7]) for t in np.linspace(xlo, xhi, 6)]
    fr, sx, sy = _frame(w, h, pad, xlo, xhi, ylo, yhi, ylab_fmt="{:.2f}", xlabels=xl)
    parts = [fr, f'<line x1="{pad[0]}" x2="{w - pad[1]}" y1="{sy(1.0):.1f}" y2="{sy(1.0):.1f}" stroke="var(--axis)" stroke-dasharray="3 3"/>']
    lab_y = _spread([sy(e[-1]) + 4 for *_, e in series], gap=14.0, lo=pad[2] + 10, hi=h - pad[3] - 6)
    for (name, col, x, e), ly in zip(series, lab_y):
        step = max(1, len(x) // 1500)
        pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(x[::step], e[::step]))
        parts.append(f'<polyline fill="none" stroke="var({col})" stroke-width="2" points="{pts}"><title>{_e(name)} 期末 {e[-1]:.3f}×</title></polyline>'
                     f'<text class="lab" x="{sx(x[-1]) + 4:.1f}" y="{ly:.1f}">{_e(name)} {e[-1]:.2f}×</text>')
    svg = f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="权益曲线">{"".join(parts)}</svg>'
    return _legend([(n, c) for n, c, *_ in series]) + svg + \
        '<p class="cap">每笔按 1% 风险复利，按进场时间排序；纵轴为权益倍数（已验证：来自基线逐笔 R）。</p>'


def _years(by_year, syms) -> str:
    years = sorted({int(y) for s in syms for y in (by_year.get(s) or {})})
    if not years:
        return ""
    w, h, pad = 1000, 240, (56, 34, 12, 26)
    vals = [[(by_year.get(s) or {}).get(y, {}).get("mean_R", float("nan")) for s in syms[:8]] for y in years]
    flat = [v for row in vals for v in row if math.isfinite(v)] or [0.0]
    ylo, yhi = min(min(flat), 0.0), max(max(flat), 0.0)
    pad_y = (yhi - ylo) * 0.08 or 0.05
    ylo, yhi = ylo - pad_y, yhi + pad_y
    gw = (w - pad[0] - pad[1]) / len(years)
    k = len(syms[:8])
    bw = max(2.0, (gw * 0.8 - 2 * (k - 1)) / k)
    fr, _sx, sy = _frame(w, h, pad, 0, len(years), ylo, yhi, ylab_fmt="{:+.2f}",
                         xlabels=[(i + 0.5, str(y)) for i, y in enumerate(years)])
    parts = [fr]
    for i, y in enumerate(years):
        for j, s in enumerate(syms[:8]):
            v = vals[i][j]
            if not math.isfinite(v):
                continue
            x = pad[0] + i * gw + gw * 0.1 + j * (bw + 2)
            y0, y1 = sy(0.0), sy(v)
            n = (by_year.get(s) or {}).get(y, {}).get("n", 0)
            parts.append(f'<rect x="{x:.1f}" y="{min(y0, y1):.1f}" width="{bw:.1f}" height="{max(abs(y1 - y0), 1):.1f}" rx="2" '
                         f'fill="var({SERIES[j]})"><title>{_e(s)} {y}：{n} 笔，平均 {v:+.3f}R</title></rect>')
    return _legend([(s, SERIES[j]) for j, s in enumerate(syms[:8])]) + \
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="按年平均 R">{"".join(parts)}</svg>'


def _div_color(v, vmax) -> str:
    """蓝（正）↔ 灰（0）↔ 红（负），用 color-mix 按强度混合。"""
    if not math.isfinite(v):
        return "transparent"
    a = min(1.0, abs(v) / (vmax or 1)) * 100
    return f"color-mix(in oklab, var({'--pos' if v > 0 else '--neg'}) {a:.0f}%, var(--mid))"


def _heatmap(hm) -> str:
    if not hm:
        return "<p class='sub'>网格只有一个配置，没有热力图。</p>"
    z = np.asarray(hm["z"], dtype=float)
    ny, nx = z.shape
    cw, ch, L, T = max(44, min(90, 900 // max(nx, 1))), 30, 110, 22
    w, h = L + cw * nx + 10, T + ch * ny + 30
    vmax = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    parts = []
    for i in range(ny):
        parts.append(f'<text x="{L - 6}" y="{T + i * ch + ch / 2 + 4}" text-anchor="end">{_e(hm["y_vals"][i])}</text>')
        for j in range(nx):
            v = z[i, j]
            x, y = L + j * cw, T + i * ch
            parts.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cw - 2}" height="{ch - 2}" rx="3" fill="{_div_color(v, vmax)}">'
                         f'<title>{_e(hm["y_name"])}={_e(hm["y_vals"][i])}，{_e(hm["x_name"])}={_e(hm["x_vals"][j])}：'
                         f'{"不合格（笔数不足）" if not math.isfinite(v) else f"{v:+.3f}R"}</title></rect>'
                         f'<text class="lab" x="{x + cw / 2}" y="{y + ch / 2 + 4}" text-anchor="middle">{_f(v, "+.2f")}</text>')
    by, bx = hm["base"]
    parts.append(f'<rect x="{L + bx * cw}" y="{T + by * ch}" width="{cw}" height="{ch}" fill="none" stroke="var(--fg)" stroke-width="2" rx="3"/>')
    for j in range(nx):
        parts.append(f'<text x="{L + j * cw + cw / 2}" y="{T + ny * ch + 16}" text-anchor="middle">{_e(hm["x_vals"][j])}</text>')
    parts.append(f'<text x="{L}" y="14">{_e(hm["y_name"])} ↓ ／ {_e(hm["x_name"])} →</text>')
    return f'<svg viewBox="0 0 {w} {h}" width="{min(w, 1000)}" role="img" aria-label="参数热力图">{"".join(parts)}</svg>' + \
        '<p class="cap">各币等权 mean R（只含合格配置）；其他参数固定在基线；加框 = 基线。蓝为正、红为负（已验证）。</p>'


def _hist(vals, marker=None, marker_name="", xlab="R", bins=40) -> str:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return ""
    lo, hi = float(v.min()), float(v.max())
    if marker is not None and math.isfinite(marker):
        lo, hi = min(lo, marker), max(hi, marker)
    if hi <= lo:
        hi = lo + 1e-9
    cnt, edges = np.histogram(v, bins=bins, range=(lo, hi))
    w, h, pad = 1000, 200, (56, 12, 12, 26)
    fr, sx, sy = _frame(w, h, pad, lo, hi, 0, max(cnt.max(), 1), ylab_fmt="{:.0f}",
                        xlabels=[(t, f"{t:+.2f}") for t in _ticks(lo, hi, 6)])
    parts = [fr]
    for c, a, b in zip(cnt, edges[:-1], edges[1:]):
        if c:
            parts.append(f'<rect x="{sx(a) + 1:.1f}" y="{sy(c):.1f}" width="{max(sx(b) - sx(a) - 2, 1):.1f}" height="{sy(0) - sy(c):.1f}" rx="2" '
                         f'fill="var(--s1)"><title>{a:+.3f} ~ {b:+.3f} {xlab}：{c}</title></rect>')
    if marker is not None and math.isfinite(marker):
        x = sx(marker)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{pad[2]}" y2="{h - pad[3]}" stroke="var(--s2)" stroke-width="2"/>'
                     f'<text class="lab" x="{x + 5:.1f}" y="{pad[2] + 12}">{_e(marker_name)} {marker:+.3f}</text>')
    return f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">{"".join(parts)}</svg>'


def _scatter(viz, syms) -> str:
    xs, ys, cols, names = [], [], [], []
    use = syms[:3]                                    # 散点最多 3 种颜色（多了分不清）
    for k, s in enumerate(syms):
        d = viz["per_symbol"].get(s) or {}
        m = np.asarray(d.get("maeR", []), dtype=float)
        if m.size == 0:
            continue
        xs.append(-m)
        ys.append(np.asarray(d["mfeR"], dtype=float))
        cols.append(SERIES[k] if s in use else "--s1")
        names.append(s)
    if not xs:
        return ""
    allx, ally = np.concatenate(xs), np.concatenate(ys)
    w, h, pad = 1000, 300, (56, 12, 12, 26)
    xlo, xhi = float(np.percentile(allx, 0.5)), 0.0
    yhi = float(np.percentile(ally, 99.5)) or 1.0
    fr, sx, sy = _frame(w, h, pad, xlo, xhi, 0, yhi, ylab_fmt="{:.1f}R",
                        xlabels=[(t, f"{t:.1f}R") for t in _ticks(xlo, xhi, 6)])
    parts = [fr]
    for x, y, c, s in zip(xs, ys, cols, names):
        step = max(1, x.size // 1500)
        for a, b in zip(x[::step], y[::step]):
            if xlo <= a and b <= yhi:
                parts.append(f'<circle cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="2.5" fill="var({c})" fill-opacity="0.55"><title>{_e(s)} MAE {-a:.2f}R MFE {b:.2f}R</title></circle>')
    leg = [(s, SERIES[k]) for k, s in enumerate(use) if s in names]
    if len(names) > 3:
        leg.append(("其他币", "--s1"))
    return _legend(leg) + f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="MAE/MFE">{"".join(parts)}</svg>' + \
        '<p class="cap">横轴 = 最大不利波动（MAE，越左越深），纵轴 = 最大有利波动（MFE），单位 R。整根高低点口径，盘中平仓那根偏保守（推断）。</p>'


def _curve(ms, eq, label) -> str:
    if not ms:
        return ""
    x = np.asarray(ms, dtype=float)
    y = np.asarray(eq, dtype=float)
    w, h, pad = 1000, 240, (56, 34, 12, 26)
    fr, sx, sy = _frame(w, h, pad, x[0], x[-1], min(y.min(), y[0]), y.max(), ylab_fmt="{:.0f}",
                        xlabels=[(t, _day(t)[:7]) for t in np.linspace(x[0], x[-1], 6)])
    pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(x, y))
    return f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{_e(label)}">{fr}' \
           f'<polyline fill="none" stroke="var(--s1)" stroke-width="2" points="{pts}"><title>{_e(label)} 期末 {y[-1]:.2f}</title></polyline></svg>'


def _table(head, rows) -> str:
    return "<table><tr>" + "".join(f"<th>{_e(x)}</th>" for x in head) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{_e(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def render(R: dict, viz: dict) -> str:
    syms = list(R.get("symbols") or [])
    base = R.get("base") or {}
    pe = base.get("per_symbol") or {}
    out = [f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
           f'<title>{_e(R.get("name"))} · {_e(R.get("phase"))}</title><style>{_CSS}</style><body><div class="vx">',
           f'<h1>{_e(R.get("name"))}</h1><div class="sub">阶段 {_e(R.get("phase"))} ｜ 周期 {_e(R.get("tf"))} ｜ 进场 {_e(R.get("entry"))} ｜ '
           f'基线 {_e(base.get("label"))} ｜ 生成 {_e(R.get("generated_utc"))}</div>']
    if R.get("summary"):
        out.append(f'<p>{_e(R["summary"])}</p>')
    fl = R.get("flags") or []
    out.append("<h2>警报与注意</h2>" + ("<ul>" + "".join(
        f'<li class="{"warn" if f.level == "警报" else "note"}">[{_e(f.level)}] {_e(f.code)}：{_e(f.text)}</li>' for f in fl) + "</ul>"
        if fl else "<p>没有触发任何警报。</p>"))
    rows = [[s, pe.get(s, {}).get("n", "—"), _f(pe.get(s, {}).get("mean_R")), _f(pe.get(s, {}).get("t_R"), "+.2f"),
             _f(pe.get(s, {}).get("gross_bp"), "+.1f"), _f(pe.get(s, {}).get("cost_bp"), ".1f")] for s in syms]
    pl = base.get("pooled") or {}
    rows.append(["合并", pl.get("n", "—"), _f(pl.get("mean_R")), _f(pl.get("t_R"), "+.2f"), _f(pl.get("gross_bp"), "+.1f"), _f(pl.get("cost_bp"), ".1f")])
    out.append("<h2>基线按币结果</h2>" + _table(["币", "笔数", "平均 R", "t", "毛 bp", "成本 bp"], rows))
    out.append("<h2>权益曲线</h2>" + _equity(viz, syms))
    out.append("<h2>按年平均 R</h2>" + _years(viz.get("by_year") or {}, syms))
    out.append("<h2>参数热力图</h2>" + _heatmap(viz.get("heatmap")))
    allR = np.concatenate([np.asarray((viz["per_symbol"].get(s) or {}).get("R", []), dtype=float) for s in syms]) if syms else np.zeros(0)
    out.append("<h2>逐笔 R 分布（各币合并）</h2>" + _hist(np.clip(allR, -5, 20), pl.get("mean_R"), "平均"))
    ctl = viz.get("control")
    if ctl:
        cp = (R.get("control") or {}).get("pooled") or {}
        out.append("<h2>随机进场对照</h2>" + _hist(ctl["pooled"], ctl["base"], "基线", bins=30) +
                   f'<p class="cap">{_e(R["control"]["n_draws"])} 组随机进场（同样的出场、成本、按月信号数、全段多空比例）的合并 mean R 分布；'
                   f'基线超过 {_f(cp.get("base_pct"), ".0%")} 的随机组（已验证）。</p>')
    out.append("<h2>MAE / MFE</h2>" + _scatter(viz, syms))
    rk = (R.get("risk") or {}).get("per_symbol") or {}
    out.append(_table(["币", "MAE 中位", "MAE p95", "MFE 中位", "最大 MAE", "最大安全杠杆"],
                      [[s, _f(rk.get(s, {}).get("mae_R_med"), ".2f", "R"), _f(rk.get(s, {}).get("mae_R_p95"), ".2f", "R"),
                        _f(rk.get(s, {}).get("mfe_R_med"), ".2f", "R"), _f(rk.get(s, {}).get("max_mae_pct"), ".1%"),
                        _f(rk.get(s, {}).get("safe_lev"), ".1f", "×")] for s in syms]))
    wf = R.get("wf") or {}
    if wf.get("windows"):
        out.append("<h2>dev 段滚动前推</h2>" + _table(
            ["训练窗", "选中配置", "训练 mean R", "测试窗", "测试笔数", "测试 mean R"],
            [[x["train_period"], x["label"], _f(x["train_mean_R"]), x["test_period"], x["test_n"], _f(x["test_mean_R"])] for x in wf["windows"]]) +
            f'<p class="cap">拼接后的样本外 mean R {_f(wf.get("oos_mean_R"))}（{wf.get("oos_n")} 笔，t {_f(wf.get("oos_t"), "+.2f")}）；'
            f'全段最优配置样本内 {_f(wf.get("is_best_mean_R"))}（已验证）。</p>')
    pf = R.get("portfolio")
    if pf and viz.get("portfolio"):
        out.append("<h2>组合（共享资金）</h2>" + _curve(viz["portfolio"]["ms"], viz["portfolio"]["eq"], "组合权益") +
                   f'<p class="cap">初始 {pf["init"]:g} → 期末 {pf["final"]:.2f}（{pf["ret"]:+.1%}），最大回撤 {pf["mdd"]:.1%}；'
                   f'成交 {pf["n_taken"]} 笔，因持仓上限跳过 {pf["n_skip_maxpos"]}，因杠杆上限跳过 {pf["n_skip_lev"]}，强平 {pf["n_liq"]}（推断：事后模拟）。</p>')
    out.append('<p class="sub">本报告只陈述事实，不构成结论；负面结果照实写。文字版见同名 .md。</p></div></body></html>')
    return "\n".join(out)


def write(R: dict, viz: dict, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render(R, viz), encoding="utf-8")
    return p
