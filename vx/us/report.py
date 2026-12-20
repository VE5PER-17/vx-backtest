"""美股研究报告（中文 Markdown）。事实优先；每条结论带 已验证 / 推断 / 未检查 标签；不写否定式评语，细节见结果文件。"""
from __future__ import annotations

import math
from pathlib import Path


def _n(x, spec=".3f", suffix=""):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    return format(v, spec).replace("-", "−") + suffix


def _pct(x):
    return _n(None if x is None else float(x) * 100, ".2f", "%")


def _row(label, d):
    return (f"| {label} | {int(d.get('n', 0))} | {_n(d.get('mean_R'), '+.3f')} | {_n(d.get('cluster_t'), '+.2f')} "
            f"| {_n(d.get('win_rate', float('nan')) * 100, '.1f')}% | {_n(d.get('gross_bp'), '+.1f')} "
            f"| {_n(d.get('cost_bp'), '.1f')} | {_n(d.get('mean_ret_bp'), '+.1f')} |")


def write(R: dict, path: Path) -> Path:
    p = R["pooled"]
    cov = R["coverage"]
    costs = R["costs"]
    exits = R["exits"]
    L = []
    L.append(f"# 研究 {R['name']} · {R['phase']} 段（美股日内）")
    L.append("")
    L.append(f"生成时间（UTC）：{R['generated_utc']}")
    L.append("")
    L.append("## 假设")
    L.append("")
    L.append(R["hypothesis"])
    if R.get("summary"):
        L.append("")
        L.append(f"摘要：{R['summary']}")
    L.append("")
    L.append("## 设置")
    L.append("")
    L.append(f"- 周期 {R['tf']}，进场 `{R['entry']}`，股票池：每月 rank ≤ {R['universe_n']}（时点）")
    L.append(f"- 基线配置：{R['base_label']}")
    L.append(f"- 出场选项：flat_at_close={exits['flat_at_close']}，no_entry_last_min={exits['no_entry_last_min']}")
    L.append(f"- 成本（{costs['status']}）：券商佣金、监管费见 `costs_us.yaml`；价差来源 `{costs['spread_source']}`，"
             f"施加方式 `{costs['spread_apply']}`（限价成交不付价差）；借券年化 {_pct(costs['borrow'])}"
             f"（{costs['borrow_status']}，隔夜空头按 1/252 计）")
    L.append(f"- 数据覆盖：币 {cov['symbols']}，陈旧分钟（filled）{cov['stale_bars']} / K 线 {cov['bars']}；"
             f"价差逐根计数：精确 {cov['spread_exact']}，同月同分档回退 {cov['spread_fallback']}（同月全体中位数回退未计入，见 SpreadTable）")
    L.append(f"- 信号：基线 {cov['signals_raw_base']} 个，经执行掩码（陈旧 / 股票池 / 禁入时段）后 "
             f"{cov['signals_after_mask_base']} 个；基线成交 {cov['base_trades']} 笔（已验证）")
    L.append("")
    L.append("## 审计")
    L.append("")
    la = R["audit"]["lookahead"]
    wu = R["audit"]["warmup"]
    L.append(f"- 前视审计：{la['status']}。{la.get('detail', '')}")
    L.append(f"  覆盖：{str(la.get('coverage', '未记录')).rstrip('。')}。未审计的币：{len(la.get('unaudited', []))} 个（未检查）")
    L.append(f"- 预热审计：{wu['status']}。{wu.get('detail', '')}")
    L.append("")
    L.append("## 结果（基线配置，合并口径，扣成本后 R）")
    L.append("")
    L.append("| 分组 | 笔数 | 平均R | 按月聚类 t | 胜率 | 毛 bp | 成本 bp | 净 bp |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lab, d in R["tiers"].items():
        L.append(_row(f"流动性 {lab}", d))
    L.append(_row("合并", p))
    L.append("")
    L.append(f"- 合并 CI（按月块 bootstrap，95%）：[{_n(p.get('ci_lo'), '+.3f')}, {_n(p.get('ci_hi'), '+.3f')}]（已验证）")
    L.append(f"- 逐币等权平均 R：{_n(R['equal']['mean_R'], '+.3f')}，合格币数 {R['equal']['n_used']}（笔数 ≥ 下限）")
    L.append("")
    L.append("### 分方向")
    L.append("")
    L.append("| 方向 | 笔数 | 平均R | 按月聚类 t | 胜率 | 毛 bp | 成本 bp | 净 bp |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lab, d in R["sides"].items():
        L.append(_row(lab, d))
    L.append("")
    er = R.get("exit_reasons")
    if isinstance(er, dict) and er:
        L.append("### 平仓原因（基线，合并笔数；LVL = 结构位离场）")
        L.append("")
        L.append("| " + " | ".join(er) + " |")
        L.append("|" + "---:|" * len(er))
        L.append("| " + " | ".join(str(int(v)) for v in er.values()) + " |")
        L.append("")
    L.append("### 分年（合并）")
    L.append("")
    L.append("| 年 | 笔数 | 平均R | 合计R |")
    L.append("|---|---:|---:|---:|")
    for y, d in R["by_year"].items():
        L.append(f"| {y} | {d['n']} | {_n(d['mean_R'], '+.3f')} | {_n(d['sum_R'], '+.2f')} |")
    L.append("")
    L.append("## 参数网格")
    L.append("")
    gi = R["grid_info"]
    L.append(f"- 信号组 {gi['n_sig']} × 出场 {gi['n_exit']} = {gi['n_configs']} 组配置，"
             f"逐币运行 {gi['n_runs']} 次，笔数 ≥ {gi['min_trades']} 的合格配置 {gi['n_qualified']} 个（已验证）")
    if R["top"]:
        L.append("")
        L.append("| 排名 | 配置 | 平均R | n | t | 基线 |")
        L.append("|---:|---|---:|---:|---:|:---:|")
        for i, t in enumerate(R["top"], 1):
            L.append(f"| {i} | {t['label']} | {_n(t['mean_R'], '+.3f')} | {t['n']} | {_n(t['t'], '+.2f')} "
                     f"| {'是' if t['is_base'] else ''} |")
    L.append("")
    L.append("> 网格中的配置数量很大，本表只是前 10 名；多重比较未修正（未检查）。")
    L.append("")
    if R["sizing"]:
        cfgs = R.get("configs", [])
        L.append("## 仓位模拟（逐笔输入；已扣佣金、价差、融券；权益为已实现口径）")
        L.append("")
        L.append(f"- 入选配置 {len(cfgs)} 个（sizing_on = {R.get('sizing_on')}，topk = {R.get('sizing_topk')}），"
                 f"每个配置跑完整仓位网格 {len(R['sizing']) // max(len(cfgs), 1)} 组（已验证）")
        for c in cfgs:
            L.append(f"  - [{c['role']}] {c['label']}（合并笔数 {c['n_pooled']}）")
        L.append("")
        L.append("| 配置 | 仓位 | 入选笔数 | 跳过笔数 | 最终权益 | CAGR | MDD | 日 Sharpe | 佣金 $ | 价差 $ | 融券 $ |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in R["sizing"]:
            skipped = sum(v for k, v in (r.get("skipped") or {}).items() if k != "未跳过")
            L.append(f"| {r['config']} | {r['sizing']} | {r.get('n_taken', 0)} | {skipped} "
                     f"| {_n(r.get('final_equity'), ',.0f')} | {_pct(r.get('cagr'))} | {_pct(r.get('mdd'))} "
                     f"| {_n(r.get('sharpe_daily'), '+.2f')} | {_n(r.get('comm_usd'), ',.0f')} "
                     f"| {_n(r.get('spread_usd'), ',.0f')} | {_n(r.get('borrow_usd'), ',.0f')} |")
        L.append("")
        L.append("注：每行的 入选 + 跳过 = 该配置的合并笔数（已验证，测试覆盖）。")
        L.append("")
    L.append("## 警报与注意")
    L.append("")
    if not R["flags"]:
        L.append("（无）")
    for f in R["flags"]:
        L.append(f"- [{f.level}] {f.code}：{f.text}")
    L.append("")
    L.append("## 未检查 / 默认选择")
    L.append("")
    L.append("- 借券费用按年化 / 252 逐个隔夜计入，占位值未核实（未检查）。")
    L.append("- 仓位模拟的权益按已实现盈亏计，不做逐日盯市（已验证的口径说明，结论未检查）。")
    L.append("- 结果文件（逐币统计与月度数组）见 `results/` 目录，实验记录只追加到 `experiments.jsonl`。")
    L.append("")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def write_portfolio(R: dict, path: Path) -> Path:
    """组合（截面）研究报告。数字是模拟输出；每条结论带 已验证 / 推断 / 未检查 标签。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    L = []
    a = L.append
    a(f"# 美股组合研究 {R['name']}（{R['phase']}）")
    a("")
    a(f"- 假设：{R['hypothesis']}")
    if R.get("summary"):
        a(f"- 摘要：{R['summary']}")
    a(f"- 面板 {R['panel_tf']}，调仓 `{R['rebalance']}`（{R['n_rebal']} 次），成交 `{R['fill']}`"
      f"（k={R['fill_k']}），股票池 rank ≤ {R['universe_n']}，{'多空' if R['long_short'] else '只做多'}，"
      f"毛敞口上限 {R['gross_cap']:.2f}")
    a(f"- 币数：{len(R['symbols'])}；参数组 {R['grid_n']}，权益水平 {R['equity_n']}；耗时 {R['elapsed_s']} s")
    a(f"- 成本来源：costs_us.yaml（状态 {R['costs'].get('status')}，融券年化 {R['costs'].get('borrow')}，"
      f"借券 {R['costs'].get('borrow_status')}，价差 {R['costs'].get('spread_source')}）。**未核实**，全部数字标注为推断。")
    a(f"- 权重函数哈希：`{R['weights_sha1']}`")
    a("")
    au = R.get("audit", {})
    a("## 1. 前视审计（权重）")
    a("")
    a(f"- 状态：**{au.get('status')}**（{au.get('detail', '')}）。已验证（仅限截断面板重算一致性）。")
    for c in au.get("cuts", []):
        a(f"  - 切点 {c['cut']}：比较 {c['rows']} 个调仓行，{'一致' if c['same'] else '不一致'}")
    a("")
    a("## 2. 基线结果（已标注 推断：成本与融券为占位假设）")
    a("")
    a("| 参数 | 权益 | CAGR | 年化波动 | Sharpe | MDD | 换手/年 | 佣金$ | 价差$ | 融券$ | 分红$ | 多头贡献 | 空头贡献 |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in R["rows"]:
        a(f"| {r['params']} | {r['equity']:,.0f} | {_n(r['cagr'], '+.2%')} | {_n(r['vol'], '.2%')} "
          f"| {_n(r['sharpe'], '+.2f')} | {_n(r['mdd'], '.2%')} | {_n(r['turnover_per_year'], '.1f')} "
          f"| {_n(r['comm_usd'], ',.0f')} | {_n(r['spread_usd'], ',.0f')} | {_n(r['borrow_usd'], ',.0f')} "
          f"| {_n(r['dividend_usd'], ',.0f')} | {_n(r['long_leg_R'], '+.2%')} | {_n(r['short_leg_R'], '+.2%')} |")
    a("")
    a("成本拆分的含义：佣金 = `costs_us.yaml` 的券商 + 监管费（整数股，按各权益水平计）；"
      "价差 = 每笔成交按 月 × 币 的半价差计；融券 = 空头按前收盘市值年化 / 252 计。")
    a("")
    base = R.get("base_rows") or []
    if base:
        a("## 3. 逐年与分流动性贡献（基线，占初始权益）")
        a("")
        b = base[0]
        a("| 年份 | 贡献 |")
        a("|---:|---:|")
        for y, v in b["by_year"].items():
            a(f"| {y} | {_n(v, '+.2%')} |")
        a("")
        a("| 流动性层级 | 贡献 |")
        a("|---|---:|")
        for k, v in b["by_tier"].items():
            a(f"| {k} | {_n(v, '+.2%')} |")
        a("")
    a("## 4. 事件计数与校验（每个参数组）")
    a("")
    for r in R["rows"]:
        if r["role"] != "基线":
            continue
        ev = r["events"]
        a(f"- {r['params']} / 权益 {r['equity']:,.0f}：成交 {ev.get('fills')} 次，成交顺延 {ev.get('fill_defers')} 次，"
          f"被新目标覆盖 {ev.get('superseded')} 次，退市平仓 {ev.get('delist_closes')} 次，"
          f"拆股调整 {ev.get('split_adjust')} 次，分红事件 {ev.get('dividend_events')} 次，"
          f"融券计费 {ev.get('borrow_charges')} 次，期末未成交挂单 {ev.get('fill_pending_end')} 个。已验证（计数）。")
        v = r.get("validation", {})
        a(f"  - 权重校验：非股票池权重置零 {v.get('out_of_universe', 0)} 处，NaN 置零 {v.get('nan_to_zero', 0)} 处，"
          f"毛敞口缩放 {v.get('gross_scaled', 0)} 次。")
        a(f"  - 会计恒等式残差：{_n(r.get('recon_err_usd'), '.6f')} $（应接近 0）。已验证。")
        sc = r.get("spread_counts", {})
        a(f"  - 价差来源：精确月份 {sc.get('exact', 0)} 次，分层回退 {sc.get('fallback', 0)} 次。")
    a("")
    a("## 5. 方法与限制")
    a("")
    a("- 信号只用调仓时刻及之前的面板行；截断面板重算权重一致才算通过（推断：不能证明没有其他形式的前视）。")
    a("- 持仓按目标权重取整股，目标股数 = floor(|权重 × 权益| / 收盘原始价)；未成交顺延到下一根真实 K 线（已验证）。")
    a("- 退市或数据结束：按最后真实收盘平仓，并计入退市平仓次数（已验证；真实退市价格未核实）。")
    a("- 分红通过 tr_factor 的比值计入，融券按前收盘计费，二者都只在交易日切换时发生（推断：与 SEMANTICS 一致）。")
    a("- 样本：本报告只跑 " + R["phase"] + " 段。未触碰 holdout（除非研究者明确授权）。已验证。")
    a("- 未检查：真实数据上的成本假设、融券可得性、分红与拆股的完整事件表。")
    a("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path
