/* vx 研究台前端。无构建步骤；图表用 TradingView lightweight-charts v5。时间一律 UTC（K 线弹窗另附北京时间）。 */
"use strict";
const LW = window.LightweightCharts;
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fin = (x) => typeof x === "number" && isFinite(x);

// 颜色跟着币走，不跟着排名走（BTC21 与 BTC 同色）
const COIN_COLOR = { BTC: "#257de0", ETH: "#f47230", SOL: "#00b894", XRP: "#6a4ce2", DOGE: "#f2a600", BNB: "#ee7fac", ADA: "#008a17", LINK: "#ec4647" };
const SLOTS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17", "#ec4647"];
function hexA(h, a) { return `rgba(${parseInt(h.slice(1, 3), 16)}, ${parseInt(h.slice(3, 5), 16)}, ${parseInt(h.slice(5, 7), 16)}, ${a})`; }
function coinColor(sym, i) { const b = String(sym).replace(/\d+$/, ""); return COIN_COLOR[b] || SLOTS[i % SLOTS.length]; }
const ENTRY_CN = { close: "信号根收盘价", next_open: "下一根开盘价", limit: "限价单", stop: "突破止损单" };
const TF_MS = { "1m": 6e4, "3m": 18e4, "5m": 3e5, "15m": 9e5, "30m": 18e5, "1H": 36e5, "2H": 72e5, "4H": 144e5, "6H": 216e5, "12H": 432e5, "1D": 864e5 };

const f1 = (x) => (fin(x) ? (x > 0 ? "+" : "") + x.toFixed(1) : "—");
const f2 = (x) => (fin(x) ? (x > 0 ? "+" : "") + x.toFixed(2) : "—");
const f3 = (x) => (fin(x) ? (x > 0 ? "+" : "") + x.toFixed(3) : "—");
const pct = (x, d = 1) => (fin(x) ? (x * 100).toFixed(d) + "%" : "—");
const int = (x) => (fin(x) ? Math.round(x).toLocaleString("en-US") : "—");
const sgn = (x) => (fin(x) ? (x > 0 ? "pos" : x < 0 ? "neg" : "") : "");
const utc = (ms) => new Date(ms).toISOString().slice(0, 16).replace("T", " ");
const bj = (ms) => new Date(ms + 8 * 3600e3).toISOString().slice(0, 16).replace("T", " ");

async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok && !j.error) j.error = `HTTP ${r.status}`;
  return j;
}

const state = { charts: [], options: null };
function disposeCharts() { state.charts.forEach((c) => { try { c.remove(); } catch (e) { } }); state.charts = []; }

// ------------------------------------------------------------------ 路由
function parseHash() {
  const h = location.hash.replace(/^#/, "") || "/";
  const [path, qs] = h.split("?");
  const q = Object.fromEntries(new URLSearchParams(qs || ""));
  return { parts: path.split("/").filter(Boolean).map(decodeURIComponent), q };
}
function setQuery(q) {
  const { parts } = parseHash();
  const qs = new URLSearchParams(Object.entries(q).filter(([, v]) => v !== undefined && v !== null && v !== "")).toString();
  const h = "#/" + parts.map(encodeURIComponent).join("/") + (qs ? "?" + qs : "");
  if (location.hash !== h) { history.replaceState(null, "", h); }
}
window.addEventListener("hashchange", route);
async function route() {
  disposeCharts();
  const { parts, q } = parseHash();
  if (parts[0] === "s" && parts[1]) return viewStudy(parts[1], q);
  return viewHome();
}

// ------------------------------------------------------------------ 首页
function sparkSVG(perSym, syms) {
  const series = syms.map((s, i) => ({ s, i, v: (perSym[s] || {}).spark || [] })).filter((x) => x.v.length > 1);
  if (!series.length) return '<div class="faint" style="height:64px">没有逐笔数据</div>';
  const all = series.flatMap((x) => x.v);
  let lo = Math.min(0, ...all), hi = Math.max(0, ...all);
  if (hi - lo < 1e-9) hi = lo + 1;
  const W = 360, H = 64, y = (v) => H - 4 - ((v - lo) / (hi - lo)) * (H - 8);
  const zero = `<line x1="0" x2="${W}" y1="${y(0)}" y2="${y(0)}" stroke="#d6d6cf" stroke-dasharray="3 3"/>`;
  const lines = series.map(({ s, i, v }) => {
    const pts = v.map((val, k) => `${((k / (v.length - 1)) * W).toFixed(1)},${y(val).toFixed(1)}`).join(" ");
    return `<polyline fill="none" stroke="${coinColor(s, i)}" stroke-width="2" stroke-linejoin="round" points="${pts}"/>`;
  }).join("");
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="基线逐笔累计净 bp">${zero}${lines}</svg>`;
}
function flagChips(codes, max = 6) {
  const ALERT = new Set(["BAD_ORDERS", "BTC_ETH", "GROSS_LT_COST", "LOOKAHEAD", "ONE_COIN", "POOL_VS_EQUAL", "TOO_GOOD", "WARMUP"]);
  return (codes || []).slice(0, max).map((c) => `<span class="chip ${ALERT.has(c) ? "alert" : "note"}">${esc(FLAG_SHORT[c] || c)}</span>`).join("");
}
const FLAG_SHORT = {
  AUDIT_SKIPPED: "审计跳过", COST_PLACEHOLDER: "成本占位", END_CLOSED: "段末强平", FUNDING_DEFAULT: "资金费默认",
  LOW_N: "笔数少", SIGN_SPLIT: "各币正负不一", T_WEAK: "t<2", BAD_ORDERS: "不合法委托", BTC_ETH: "BTC/ETH 为负",
  GROSS_LT_COST: "毛收益<成本", LOOKAHEAD: "前视失败", ONE_COIN: "集中一个币", POOL_VS_EQUAL: "合并与等权反号",
  TOO_GOOD: "好得可疑", END_HEAVY: "段末强平占比大", NO_EXIT_RULE: "只有止损", WARMUP: "预热失败",
};

async function viewHome() {
  const app = $("#app");
  app.innerHTML = '<p class="muted pad">加载研究列表…</p>';
  const d = await api("/api/studies");
  if (d.error) { app.innerHTML = `<div class="errbox">${esc(d.error)}</div>`; return; }
  $("#host").textContent = d.host ? `主机 ${d.host}` : "";
  const cards = d.studies.map((s) => {
    const L = s.latest;
    const syms = L ? Object.keys(L.per_symbol || {}) : s.symbols || [];
    const rows = L && L.per_symbol ? syms.map((sym, i) => {
      const m = L.per_symbol[sym];
      return `<tr><td><span class="dot" style="background:${coinColor(sym, i)}"></span>${esc(sym)}</td><td class="n">${int(m.n)}</td>
        <td class="n ${sgn(m.mean_ret_bp)}">${f1(m.mean_ret_bp)}</td><td class="n">${f2(m.t_R)}</td><td class="n">${pct(m.win_rate, 0)}</td></tr>`;
    }).join("") : "";
    const sum = s.summary ? esc(s.summary) : s.hypothesis ? `<span class="faint">假设：</span>${esc(s.hypothesis)}` : "";
    return `<a class="card" href="#/s/${encodeURIComponent(s.name)}">
      <div class="card-title"><b>${esc(s.name)}</b><span class="tag">${esc(s.tf || "?")}</span><span class="tag">${esc(ENTRY_CN[s.entry] || s.entry || "")}</span></div>
      <div class="card-sum">${sum || '<span class="faint">没有简介</span>'}</div>
      ${s.describe_error ? `<div class="errbox">读取 study.py 出错：${esc(s.describe_error)}</div>` : ""}
      ${L && !L.error ? sparkSVG(L.per_symbol, syms) : ""}
      ${L && L.error ? `<div class="errbox">${esc(L.error)}</div>` : ""}
      ${rows ? `<table class="mini"><tr><th>币</th><th>笔数</th><th>每笔净 bp</th><th>t（按 R）</th><th>胜率</th></tr>${rows}</table>` : '<div class="faint">还没有成功的运行</div>'}
      <div class="chips">${L ? flagChips(L.flags) : ""}</div>
      <div class="card-foot">${L ? `基线 ${esc(L.base_label || "")} · 最近 ${esc(L.time_utc || "")} UTC（${L.source === "ui" ? "界面" : "命令行"}）· ` : ""}运行 ${s.n_runs} 次 · 累计试验 ${s.n_trials}</div>
    </a>`;
  }).join("");
  app.innerHTML = `<h1>研究</h1><p class="muted" style="margin:0 0 16px">用 vx 跑过的研究（自动扫描 studies/ 下的 study.py）。小曲线是基线配置的逐笔累计净 bp，按币分开。</p>
    <div class="cards">${cards || '<p class="muted">没有找到 vx 研究</p>'}</div>`;
}

// ------------------------------------------------------------------ 研究详情
async function viewStudy(name, q) {
  const app = $("#app");
  app.innerHTML = '<p class="muted pad">加载…</p>';
  const [sd, opts] = await Promise.all([api(`/api/study?name=${encodeURIComponent(name)}`), state.options || api("/api/options")]);
  state.options = opts;
  if (sd.error) { app.innerHTML = `<div class="errbox">${esc(sd.error)}</div>`; return; }
  const desc = sd.describe || {};
  const okRuns = sd.runs.filter((r) => r.has_results);
  const runId = q.run && sd.runs.some((r) => r.id === q.run) ? q.run : (okRuns[0] || {}).id;
  const runOpts = sd.runs.map((r) => `<option value="${esc(r.id)}" ${r.id === runId ? "selected" : ""} ${r.has_results ? "" : "disabled"}>
      ${esc(r.time_utc)} UTC · ${r.source === "ui" ? "界面" : "命令行"} · ${esc(r.phase)} · ${r.n_configs ?? 0} 组${r.status !== "ok" ? " · " + esc(r.status) : ""}</option>`).join("");

  app.innerHTML = `
    <div class="crumb"><a href="#/">← 全部研究</a></div>
    <h1>${esc(name)}</h1>
    <div class="lead">${desc.summary ? esc(desc.summary) : '<span class="faint">没有简介（在 study.py 的 vx.Study(...) 里加 summary="..."）</span>'}</div>
    <details style="margin:6px 0 14px"><summary>假设（原文照录）</summary><p>${esc(desc.hypothesis || "")}</p></details>
    ${desc.error ? `<div class="errbox">读取 study.py 出错：${esc(desc.error)}</div>` : ""}
    <div class="section">
      <div class="section-head"><h2>信息</h2>
        <div class="right"><label class="muted">运行 <select id="run-sel">${runOpts || "<option>没有运行</option>"}</select></label>
        <button id="report-btn" type="button">报告原文</button></div></div>
      <div id="info" class="info"></div>
    </div>
    <div id="run-area"></div>
    <div class="section" id="form-sec"></div>`;
  $("#run-sel").onchange = (e) => { setQuery({ run: e.target.value }); viewStudy(name, { run: e.target.value }); };
  $("#report-btn").onclick = () => showReport(name, runId);
  renderForm(name, desc, sd.n_trials);
  if (!runId) { $("#run-area").innerHTML = '<div class="section muted">还没有成功的运行。可以在下面用表单在开发段跑一次。</div>'; fillInfo(desc, null, sd); return; }
  const rd = await api(`/api/run?study=${encodeURIComponent(name)}&run=${encodeURIComponent(runId)}`);
  if (rd.error) { $("#run-area").innerHTML = `<div class="errbox">${esc(rd.error)}</div>`; fillInfo(desc, null, sd); return; }
  fillInfo(desc, rd, sd);
  const pi = q.pi !== undefined ? +q.pi : rd.base_idx;
  const ei = q.ei !== undefined ? +q.ei : rd.base_exit;
  renderRun(name, runId, desc, rd, pi, ei);
}

function fillInfo(desc, rd, sd) {
  const m = (rd && rd.meta) || {};
  const run = (rd && rd.run) || {};
  const data = m.data || {};
  const ranges = Object.entries(data).map(([s, v]) => `${esc(s)}：${esc(v.first_utc)} → ${esc(v.last_utc)}${v.warm_bars ? `（预热 ${v.warm_bars} 根）` : ""}`).join("<br>");
  const costs = m.costs || {};
  const costTxt = costs.profile ? `${esc(costs.profile)}（${costs.status === "placeholder_unverified" ? "占位值，未核实" : esc(costs.status || "")}）` : esc(run.costs || desc.costs || "");
  const au = m.audit ? { la: m.audit.lookahead?.status, wu: m.audit.warmup?.status } : run.audit ? { la: run.audit.lookahead, wu: run.audit.warmup } : null;
  const audit = au ? `前视：${esc(au.la || "?")} · 预热：${esc(au.wu || "?")}` : "未记录（见报告原文）";
  const tf = (rd && m.tf) || desc.tf;
  const items = [
    ["周期", esc(tf)], ["币种", esc(((rd && rd.symbols) || desc.symbols || []).join("、"))],
    ["进场方式", esc(ENTRY_CN[desc.entry] || desc.entry) + (desc.entry === "limit" || desc.entry === "stop" ? `，委托有效 ${desc.ttl} 根` : "")],
    ["成本档", costTxt], ["累计试验次数（命令行 + 界面）", int(sd.n_trials)], ["审计", audit],
    ["这次运行", rd ? `${esc(run.time_utc)} UTC · ${run.source === "ui" ? "界面" : "命令行"} · 阶段 ${esc(run.phase)} · ${run.n_configs} 组` : "—"],
    ["参数网格（当前 study.py）", (desc.grid_names || []).map((k, i) => `${esc(k)} ∈ {${esc(desc.grid_values[i].join(", "))}}`).join("<br>") || "无"],
  ];
  if (ranges) items.push(["数据区间（UTC）", ranges]);
  if (run.overrides && Object.keys(run.overrides).length) items.push(["界面改动", `<code>${esc(JSON.stringify(run.overrides))}</code>`]);
  $("#info").innerHTML = items.map(([k, v]) => `<div><span>${k}</span>${v}</div>`).join("");
}

function renderRun(name, runId, desc, rd, pi, ei) {
  const area = $("#run-area");
  const flags = (rd.flags || []).map((f) => {
    const lv = f.level === "警报" || ["BAD_ORDERS", "BTC_ETH", "GROSS_LT_COST", "LOOKAHEAD", "ONE_COIN", "POOL_VS_EQUAL", "TOO_GOOD", "WARMUP"].includes(f.code) ? "alert" : "note";
    return `<li class="${lv}"><b>${esc(f.level || (lv === "alert" ? "警报" : "注意"))}</b>${esc(f.text)} <span class="faint">${esc(f.code)}</span></li>`;
  }).join("");
  const unit = rd.unit_hint.unit;
  area.innerHTML = `
    <div class="section"><div class="section-head"><h2>不利事实与警报</h2><span class="faint" style="font-size:12px">这次运行的基线配置</span></div>
      <ul class="flags">${flags || '<li>没有警报</li>'}</ul>
      ${unit === "bp" ? `<p class="faint" style="font-size:12px;margin:8px 0 0">这个规则没有真实止损（止损出场 ${rd.unit_hint.n_stop_exits} 笔），R 没有意义，全部只看 bp。</p>` : ""}</div>
    <div class="section" id="cell-sec">
      <div class="section-head"><h2>当前配置</h2><span id="cell-label" class="muted"></span></div>
      <div id="cell-stats"></div>
    </div>
    <div class="section">
      <div class="section-head"><h2>净值曲线与回撤</h2>
        <div class="right">
          <div class="seg" id="mode"><button data-v="bp" class="on" type="button">累计 bp</button><button data-v="cmp" type="button">复利</button></div>
          <label class="muted">杠杆 <select id="lev"><option>1</option><option>2</option><option>3</option><option>5</option></select> 倍</label>
          <label class="muted"><input type="checkbox" id="bnh"> 叠加同期买入持有</label>
          <span id="coin-toggles"></span>
        </div></div>
      <div id="cell-warn"></div>
      <div class="chart-wrap"><div class="legend" id="eq-legend"></div><div id="eq" class="chart"></div></div>
      <p class="faint" style="font-size:12px;margin:6px 0 0">横轴为平仓时间（UTC）。下方子图是回撤。复利：每笔按「杠杆 × 本笔净收益」滚动本金，不考虑持仓期内的浮亏与爆仓（未检查）。买入持有是同一段时间一直拿着多单、1 倍、不计成本。</p>
    </div>
    <div class="section" id="heat-sec"></div>
    <div class="section" id="trades-sec"></div>`;
  renderHeat(name, runId, desc, rd, pi, ei);
  loadCell(name, runId, desc, rd, pi, ei);
}

function cellStatRows(rd, pi, ei, cell) {
  const syms = rd.symbols;
  const C = rd.cells;
  const unit = rd.unit_hint.unit;
  const rows = syms.map((s, si) => {
    const g = (k) => C[k][si][pi][ei];
    const v = cell && cell.symbols ? cell.symbols[s] : null;
    const ex = v ? curveStats(v.trades) : null;
    return `<tr><td><span class="dot" style="background:${coinColor(s, si)}"></span>${esc(s)}</td>
      <td class="n">${int(g("n"))}</td><td class="n">${pct(g("win_rate"))}</td>
      <td class="n ${sgn(g("mean_ret_bp"))}">${f1(g("mean_ret_bp"))}</td><td class="n">${f1(g("gross_bp"))}</td><td class="n">${f1(g("cost_bp"))}</td>
      <td class="n">${ex ? f2(ex.t) : "…"}</td><td class="n">${ex ? f1(ex.median) : "…"}</td>
      <td class="n ${sgn(ex && ex.sum)}">${ex ? f1(ex.sum) : "…"}</td><td class="n">${ex ? f1(ex.mdd) : "…"}</td>
      ${unit === "R" ? `<td class="n">${f3(g("mean_R"))}</td><td class="n">${f2(g("t_R"))}</td><td class="n">${fin(g("pf")) ? g("pf").toFixed(2) : "—"}</td>` : ""}
      <td class="n">${v ? (v.reproduced ? "✓" : `<span class="neg">✗ 存档 ${int(v.stored.n)} 笔</span>`) : "…"}</td></tr>`;
  }).join("");
  return `<table class="statgrid"><tr><th>币</th><th>笔数</th><th>胜率</th><th>每笔净 bp</th><th>毛 bp</th><th>成本 bp</th><th>t（按 bp）</th><th>净 bp 中位数</th><th>累计净 bp</th><th>最大回撤 bp</th>
    ${unit === "R" ? "<th>平均 R</th><th>t（按 R）</th><th>PF</th>" : ""}<th title="用当前 study.py 复算的笔数与每笔净 bp 是否和这次运行的存档一致">复算核对</th></tr>${rows}</table>
    <p class="faint" style="font-size:12px;margin:6px 0 0">每个币分开算，不只看合并。成本按 ${esc(rd.costs_profile || "")} 档（占位值，未核实）。</p>`;
}

function curveStats(trades) {
  const x = trades.map((t) => t.net_bp);
  const n = x.length;
  if (!n) return { t: NaN, median: NaN, sum: 0, mdd: 0 };
  const mean = x.reduce((a, b) => a + b, 0) / n;
  const sd = n > 1 ? Math.sqrt(x.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : NaN;
  const s = [...x].sort((a, b) => a - b);
  const median = n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  let cum = 0, peak = 0, mdd = 0;
  for (const v of x) { cum += v; peak = Math.max(peak, cum); mdd = Math.min(mdd, cum - peak); }
  return { t: sd > 0 ? mean / (sd / Math.sqrt(n)) : NaN, median, sum: cum, mdd };
}

async function loadCell(name, runId, desc, rd, pi, ei) {
  $("#cell-label").textContent = `${rd.param_labels[pi]} / ${rd.exit_labels[ei]}${pi === rd.base_idx && ei === rd.base_exit ? "（基线）" : ""}`;
  $("#cell-stats").innerHTML = cellStatRows(rd, pi, ei, null);
  $("#trades-sec").innerHTML = '<p class="muted">复算这一格的逐笔…（同一时间只跑一个计算，可能要排队）</p>';
  const cell = await api(`/api/cell?study=${encodeURIComponent(name)}&run=${encodeURIComponent(runId)}&pi=${pi}&ei=${ei}`);
  if (cell.error) {
    $("#trades-sec").innerHTML = `<div class="errbox">${esc(cell.error)}${cell.stderr ? "\n\n" + esc(cell.stderr) : ""}</div>`;
    return;
  }
  $("#cell-stats").innerHTML = cellStatRows(rd, pi, ei, cell);
  const warn = [];
  if (cell.code_changed) warn.push("这次运行之后 study.py 的策略代码改过：曲线与逐笔按当前代码复算（看「复算核对」列是否一致）。");
  if (Object.values(cell.symbols).some((v) => !v.reproduced)) warn.push("复算结果和这次运行的存档对不上：以存档统计为准，曲线仅供参考。");
  $("#cell-warn").innerHTML = warn.map((w) => `<div class="warnbox">${esc(w)}</div>`).join("");
  drawEquity(rd, cell);
  renderTrades(desc, rd, cell);
}

// ------------------------------------------------------------------ 净值曲线
function chartBase(el, extra = {}) {
  const c = LW.createChart(el, {
    autoSize: true,
    layout: { background: { type: "solid", color: "#ffffff" }, textColor: "#5f5f5f", fontSize: 11,
      fontFamily: getComputedStyle(document.body).fontFamily, panes: { separatorColor: "#e4e4df" } },
    grid: { vertLines: { color: "#f3f3ef" }, horzLines: { color: "#f3f3ef" } },
    rightPriceScale: { borderVisible: false },
    timeScale: { borderVisible: false, timeVisible: true, secondsVisible: false },
    crosshair: { mode: 0 },
    localization: { locale: "zh-CN" },
    ...extra,
  });
  state.charts.push(c);
  return c;
}

function equitySeries(trades, mode, lev, startSec) {
  const pts = [{ time: startSec, value: mode === "bp" ? 0 : 1 }];
  let cum = 0, eq = 1;
  for (const t of [...trades].sort((a, b) => a.exit_ts - b.exit_ts)) {
    cum += t.net_bp;
    eq *= Math.max(0, 1 + (lev * t.net_bp) / 1e4);
    const time = Math.floor(t.exit_ts / 1000);
    const value = mode === "bp" ? cum : eq;
    if (time <= pts[pts.length - 1].time) pts[pts.length - 1].value = value;
    else pts.push({ time, value });
  }
  return pts;
}
function ddSeries(pts, mode) {
  let peak = -Infinity;
  return pts.map((p) => { peak = Math.max(peak, p.value); return { time: p.time, value: mode === "bp" ? p.value - peak : (p.value / peak - 1) * 100 }; });
}

function drawEquity(rd, cell) {
  const el = $("#eq");
  const syms = rd.symbols.filter((s) => cell.symbols[s]);
  const hidden = new Set();
  const tog = $("#coin-toggles");
  tog.innerHTML = syms.map((s, i) => `<label class="muted" style="margin-left:6px"><input type="checkbox" data-s="${esc(s)}" checked> <span class="dot" style="background:${coinColor(s, rd.symbols.indexOf(s))}"></span>${esc(s)}</label>`).join("");
  let chart = null;
  const draw = () => {
    if (chart) { try { chart.remove(); } catch (e) { } state.charts = state.charts.filter((c) => c !== chart); }
    el.innerHTML = "";
    const mode = $("#mode .on").dataset.v;
    const lev = +$("#lev").value;
    $("#lev").disabled = mode === "bp";
    chart = chartBase(el);
    const fmt = mode === "bp" ? (v) => (v > 0 ? "+" : "") + v.toFixed(0) + " bp" : (v) => v.toFixed(3);
    const legendItems = [];
    syms.forEach((s) => {
      if (hidden.has(s)) return;
      const i = rd.symbols.indexOf(s);
      const v = cell.symbols[s];
      const startSec = Math.floor(Date.parse(v.first_utc + "Z") / 1000);
      const pts = equitySeries(v.trades, mode, lev, startSec);
      const col = coinColor(s, i);
      const ser = chart.addSeries(LW.LineSeries, { color: col, lineWidth: 2, priceLineVisible: false, lastValueVisible: true,
        priceFormat: { type: "custom", formatter: fmt } }, 0);
      ser.setData(pts);
      legendItems.push({ ser, label: s, col, fmt });
      if ($("#bnh").checked && v.bnh.length) {
        const c0 = v.bnh[0][1];
        const b = chart.addSeries(LW.LineSeries, { color: col, lineWidth: 1, lineStyle: 2, priceLineVisible: false,
          lastValueVisible: false, priceFormat: { type: "custom", formatter: fmt } }, 0);
        b.setData(v.bnh.map(([t, c]) => ({ time: t, value: mode === "bp" ? (c / c0 - 1) * 1e4 : c / c0 })));
        legendItems.push({ ser: b, label: s + " 买入持有", col, fmt, dashed: true });
      }
      const dd = chart.addSeries(LW.AreaSeries, { lineColor: col, topColor: hexA(col, 0), bottomColor: hexA(col, 0.25), lineWidth: 1,
        priceLineVisible: false, lastValueVisible: false, invertFilledArea: true,
        priceFormat: { type: "custom", formatter: mode === "bp" ? (x) => x.toFixed(0) + " bp" : (x) => x.toFixed(1) + "%" } }, 1);
      dd.setData(ddSeries(pts, mode));
    });
    try { chart.panes()[1].setHeight(110); } catch (e) { }
    chart.timeScale().fitContent();
    const leg = $("#eq-legend");
    const paint = (param) => {
      leg.innerHTML = legendItems.map((it) => {
        let val = null;
        if (param && param.seriesData) { const d = param.seriesData.get(it.ser); if (d) val = d.value; }
        return `<span><span class="dot" style="background:${it.col};${it.dashed ? "opacity:.5" : ""}"></span>${esc(it.label)} <b class="num">${val === null ? "" : esc(it.fmt(val))}</b></span>`;
      }).join("") + (param && param.time ? `<span class="t">${utc(param.time * 1000)} UTC</span>` : "");
    };
    paint(null);
    chart.subscribeCrosshairMove(paint);
  };
  $("#mode").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; $("#mode .on").classList.remove("on"); b.classList.add("on"); draw(); };
  $("#lev").onchange = draw;
  $("#bnh").onchange = draw;
  tog.onchange = (e) => { const s = e.target.dataset.s; if (e.target.checked) hidden.delete(s); else hidden.add(s); draw(); };
  draw();
}

// ------------------------------------------------------------------ 参数网格热力图
function mix(a, b, t) {
  const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const A = p(a), B = p(b);
  return "#" + A.map((v, i) => Math.round(v + (B[i] - v) * t).toString(16).padStart(2, "0")).join("");
}
const MID = "#efefef", BLUE = "#1b64be", RED = "#c62f30", SEQ0 = "#e8f1fc";
function heatColor(v, lim, kind) {
  if (!fin(v)) return "#fafaf8";
  if (kind === "seq") return mix(SEQ0, BLUE, Math.min(1, Math.max(0, v / (lim || 1))));
  const t = Math.min(1, Math.abs(v) / (lim || 1));
  return mix(MID, v >= 0 ? BLUE : RED, t);
}

function renderHeat(name, runId, desc, rd, pi, ei) {
  const sec = $("#heat-sec");
  const pd = rd.param_dicts;
  const keys = Object.keys(pd[0] || {});
  const axes = [...keys, "出场"];
  const valsOf = (k) => (k === "出场" ? rd.exit_labels.map((_, i) => String(i)) : [...new Set(pd.map((d) => d[k]))]);
  const sel = { sym: rd.symbols[0], metric: "mean_ret_bp", x: axes[0], y: axes.length > 1 ? axes[1] : axes[0] };
  if (axes.length > 2 && rd.exit_labels.length === 1) sel.y = axes[1];
  const cur = { ...pd[pi], 出场: String(ei) };
  const METRICS = { mean_ret_bp: ["每笔净 bp", "div"], t_R: ["t（按 R）", "div"], n: ["笔数", "seq"], win_rate: ["胜率", "win"] };
  const draw = () => {
    const si = rd.symbols.indexOf(sel.sym);
    const xs = valsOf(sel.x), ys = sel.y === sel.x ? [null] : valsOf(sel.y);
    const fixed = axes.filter((k) => k !== sel.x && k !== sel.y);
    const find = (xv, yv) => {
      const want = { ...cur, [sel.x]: xv };
      if (yv !== null) want[sel.y] = yv;
      const e = +want["出场"];
      const p = pd.findIndex((d) => keys.every((k) => d[k] === want[k]));
      return p < 0 ? null : [p, e];
    };
    const [label, kind] = METRICS[sel.metric];
    const vals = [];
    xs.forEach((xv) => ys.forEach((yv) => { const f = find(xv, yv); if (f) vals.push(rd.cells[sel.metric][si][f[0]][f[1]]); }));
    let lim = Math.max(...vals.filter(fin).map((v) => (kind === "win" ? Math.abs(v - 0.5) : Math.abs(v))), 1e-9);
    const minN = (rd.meta && rd.meta.min_trades) || desc.min_trades || 30;
    const fmtV = (v) => (sel.metric === "n" ? int(v) : sel.metric === "win_rate" ? pct(v, 0) : sel.metric === "t_R" ? f2(v) : f1(v));
    const lbl = (k, v) => (k === "出场" ? rd.exit_labels[+v] : `${k}=${v}`);
    let html = `<table class="heat"><tr><th>${esc(sel.y === sel.x ? "" : sel.y)} \\ ${esc(sel.x)}</th>${xs.map((x) => `<th>${esc(sel.x === "出场" ? rd.exit_labels[+x] : x)}</th>`).join("")}</tr>`;
    ys.forEach((yv) => {
      html += `<tr><th>${yv === null ? "" : esc(sel.y === "出场" ? rd.exit_labels[+yv] : yv)}</th>`;
      xs.forEach((xv) => {
        const f = find(xv, yv);
        if (!f) { html += "<td></td>"; return; }
        const v = rd.cells[sel.metric][si][f[0]][f[1]];
        const n = rd.cells.n[si][f[0]][f[1]];
        const col = kind === "win" ? heatColor(fin(v) ? v - 0.5 : v, lim, "div") : heatColor(v, lim, kind);
        const dark = kind !== "seq" && fin(v) && Math.abs(kind === "win" ? v - 0.5 : v) / lim > 0.6 || kind === "seq" && v / lim > 0.6;
        const cls = [n < minN ? "thin" : "", f[0] === pi && f[1] === ei ? "sel" : "", f[0] === rd.base_idx && f[1] === rd.base_exit ? "base" : ""].join(" ");
        const tip = `${rd.param_labels[f[0]]} / ${rd.exit_labels[f[1]]}\n${sel.sym}：${label} ${fmtV(v)}，笔数 ${int(n)}，每笔净 ${f1(rd.cells.mean_ret_bp[si][f[0]][f[1]])} bp，t ${f2(rd.cells.t_R[si][f[0]][f[1]])}`;
        html += `<td class="${cls}" data-p="${f[0]}" data-e="${f[1]}" title="${esc(tip)}" style="background:${col};color:${dark ? "#fff" : "#191919"}">${fmtV(v)}</td>`;
      });
      html += "</tr>";
    });
    html += "</table>";
    const fixedTxt = fixed.length ? "其余参数固定为当前配置：" + fixed.map((k) => esc(lbl(k, cur[k]))).join("，") : "";
    const legendBar = kind === "seq" ? `linear-gradient(90deg, ${SEQ0}, ${BLUE})` : `linear-gradient(90deg, ${RED}, ${MID}, ${BLUE})`;
    const legendTxt = kind === "seq" ? `0 → ${fmtV(lim)}` : kind === "win" ? `${pct(0.5 - lim, 0)} ← 50% → ${pct(0.5 + lim, 0)}` : `${fmtV(-lim)} ← 0 → ${fmtV(lim)}`;
    $("#heat-body").innerHTML = `<div class="heat-scroll">${html}</div>
      <div class="heat-legend"><span>红 = 负，蓝 = 正</span><span class="bar" style="background:${legendBar}"></span><span class="num">${legendTxt}</span>
      <span>· 斜纹 = 笔数 &lt; ${minN} · 黑框 = 当前 · • = 基线</span></div>
      <p class="faint" style="font-size:12px;margin:6px 0 0">${fixedTxt}。全网格共 ${rd.param_labels.length * rd.exit_labels.length} 组，最好的那格是从这么多组里挑出来的（多重比较）。点格子切换配置。</p>`;
    $("#heat-body").querySelectorAll("td[data-p]").forEach((td) => {
      td.onclick = () => { const p = +td.dataset.p, e = +td.dataset.e; setQuery({ run: runId, pi: p, ei: e }); disposeCharts(); renderRun(name, runId, desc, rd, p, e); };
    });
  };
  const opt = (arr, v, f = (x) => x) => arr.map((a) => `<option value="${esc(a)}" ${a === v ? "selected" : ""}>${esc(f(a))}</option>`).join("");
  sec.innerHTML = `<div class="section-head"><h2>参数网格</h2></div>
    <div class="heat-ctl">
      <label>币 <select id="h-sym">${opt(rd.symbols, sel.sym)}</select></label>
      <label>指标 <select id="h-met">${opt(Object.keys(METRICS), sel.metric, (k) => METRICS[k][0])}</select></label>
      <label>横轴 <select id="h-x">${opt(axes, sel.x)}</select></label>
      <label>纵轴 <select id="h-y">${opt(axes, sel.y)}</select></label>
    </div><div id="heat-body"></div>`;
  $("#h-sym").onchange = (e) => { sel.sym = e.target.value; draw(); };
  $("#h-met").onchange = (e) => { sel.metric = e.target.value; draw(); };
  $("#h-x").onchange = (e) => { sel.x = e.target.value; draw(); };
  $("#h-y").onchange = (e) => { sel.y = e.target.value; draw(); };
  draw();
}

// ------------------------------------------------------------------ 逐笔与 K 线
function renderTrades(desc, rd, cell) {
  const sec = $("#trades-sec");
  const syms = rd.symbols.filter((s) => cell.symbols[s]);
  let sym = syms[0], page = 0;
  const PER = 50;
  const unit = rd.unit_hint.unit;
  const draw = () => {
    const tr = cell.symbols[sym].trades;
    const pages = Math.max(1, Math.ceil(tr.length / PER));
    page = Math.min(page, pages - 1);
    const rows = tr.slice(page * PER, page * PER + PER).map((t, k) => {
      const i = page * PER + k;
      return `<tr class="click" data-i="${i}"><td class="n faint">${i + 1}</td><td>${t.side === "多" ? "▲ 多" : "▼ 空"}</td>
        <td class="n">${utc(t.entry_ts)}</td><td class="n">${utc(t.exit_ts)}</td><td class="n">${t.bars_held}</td>
        <td class="n">${t.entry_fill.toPrecision(6)}</td><td class="n">${t.exit_fill.toPrecision(6)}</td><td>${esc(t.reason_cn)}</td>
        <td class="n ${sgn(t.gross_bp)}">${f1(t.gross_bp)}</td><td class="n">${f1(t.fee_bp + t.slip_bp)}</td><td class="n">${f1(t.funding_bp)}</td>
        <td class="n ${sgn(t.net_bp)}"><b>${f1(t.net_bp)}</b></td>${unit === "R" ? `<td class="n">${f2(t.R)}</td>` : ""}</tr>`;
    }).join("");
    sec.innerHTML = `<div class="section-head"><h2>逐笔</h2>
        <div class="right"><div class="seg" id="t-sym">${syms.map((s) => `<button type="button" data-s="${esc(s)}" class="${s === sym ? "on" : ""}">${esc(s)} ${cell.symbols[s].trades.length}</button>`).join("")}</div></div></div>
      <div style="overflow:auto"><table class="data"><tr><th>#</th><th>方向</th><th>进场（UTC）</th><th>出场（UTC）</th><th class="n">持有根数</th><th class="n">进场价</th><th class="n">出场价</th><th>出场原因</th>
        <th class="n">毛 bp</th><th class="n">费+滑点 bp</th><th class="n">资金费 bp</th><th class="n">净 bp</th>${unit === "R" ? '<th class="n">R</th>' : ""}</tr>${rows || '<tr><td colspan="13" class="muted">没有成交</td></tr>'}</table></div>
      <div class="pager"><span class="faint">点一行看 K 线 · 第 ${page + 1} / ${pages} 页</span><button type="button" id="pg-prev">上一页</button><button type="button" id="pg-next">下一页</button></div>`;
    $("#t-sym").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; sym = b.dataset.s; page = 0; draw(); };
    $("#pg-prev").onclick = () => { page = Math.max(0, page - 1); draw(); };
    $("#pg-next").onclick = () => { page = Math.min(pages - 1, page + 1); draw(); };
    sec.querySelectorAll("tr[data-i]").forEach((r) => { r.onclick = () => showTrade(desc, rd, sym, tr[+r.dataset.i], +r.dataset.i + 1); });
  };
  draw();
}

let kchart = null;
function closeModal() { $("#modal").hidden = true; if (kchart) { try { kchart.remove(); } catch (e) { } kchart = null; } }
$("#modal-close").onclick = closeModal;
$("#modal").onclick = (e) => { if (e.target.id === "modal") closeModal(); };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

async function showTrade(desc, rd, sym, t, idx) {
  const tf = (rd.meta && rd.meta.tf) || desc.tf;
  const ms = TF_MS[tf] || 36e5;
  const hold = Math.max(1, (t.exit_ts - t.entry_ts) / ms);
  const pre = Math.round(Math.min(300, Math.max(40, hold * 0.8)));
  const post = Math.round(Math.min(200, Math.max(25, hold * 0.4)));
  const from = Math.min(t.sig_ts, t.entry_ts) - pre * ms, to = t.exit_ts + post * ms;
  const unit = rd.unit_hint.unit;
  $("#modal-title").innerHTML = `<b>${esc(sym)} 第 ${idx} 笔 · ${t.side} · ${esc(tf)}</b> · 净 <b class="${sgn(t.net_bp)}">${f1(t.net_bp)} bp</b>${unit === "R" ? ` · ${f2(t.R)}R` : ""} · ${esc(t.reason_cn)}<br>
    <span class="muted">信号 ${utc(t.sig_ts)} · 进场 ${utc(t.entry_ts)} · 出场 ${utc(t.exit_ts)}（UTC）｜北京时间 进场 ${bj(t.entry_ts)} · 出场 ${bj(t.exit_ts)}</span>`;
  $("#modal-body").innerHTML = '<div id="kc" class="kchart"></div><p class="faint" style="font-size:12px;margin:6px 0 0">K 线来自开发段数据（vx 的阶段锁只放行 2024-07-01 之前）。蓝色箭头 = 进场，黑色箭头 = 出场，灰点 = 信号根；虚线是进场价、出场价（有真实止损时还有止损、止盈）。</p>';
  $("#modal").hidden = false;
  const k = await api(`/api/candles?sym=${encodeURIComponent(sym)}&tf=${encodeURIComponent(tf)}&from=${from}&to=${to}`);
  if (k.error) { $("#modal-body").innerHTML = `<div class="errbox">${esc(k.error)}</div>`; return; }
  kchart = LW.createChart($("#kc"), {
    autoSize: true, layout: { background: { type: "solid", color: "#fff" }, textColor: "#5f5f5f", fontSize: 11 },
    grid: { vertLines: { color: "#f3f3ef" }, horzLines: { color: "#f3f3ef" } },
    rightPriceScale: { borderVisible: false }, timeScale: { borderVisible: false, timeVisible: true, secondsVisible: false },
  });
  const cs = kchart.addSeries(LW.CandlestickSeries, { upColor: "#26a69a", downColor: "#ef5350", borderVisible: false, wickUpColor: "#26a69a", wickDownColor: "#ef5350" });
  cs.setData(k.t.map((tt, i) => ({ time: tt, open: k.o[i], high: k.h[i], low: k.l[i], close: k.c[i] })));
  const long = t.side === "多";
  const mk = [
    { time: Math.floor(t.sig_ts / 1000), position: long ? "belowBar" : "aboveBar", color: "#9a9a92", shape: "circle", text: "信号" },
    { time: Math.floor(t.entry_ts / 1000), position: long ? "belowBar" : "aboveBar", color: "#1b64be", shape: long ? "arrowUp" : "arrowDown", text: `${t.side} ${t.entry_fill.toPrecision(6)}` },
    { time: Math.floor(t.exit_ts / 1000), position: long ? "aboveBar" : "belowBar", color: "#191919", shape: long ? "arrowDown" : "arrowUp", text: `出 ${t.exit_fill.toPrecision(6)}` },
  ].sort((a, b) => a.time - b.time);
  LW.createSeriesMarkers(cs, mk);
  const line = (price, color, title, style = 2) => { if (fin(price)) cs.createPriceLine({ price, color, lineWidth: 1, lineStyle: style, axisLabelVisible: true, title }); };
  line(t.entry_fill, "#1b64be", "进场");
  line(t.exit_fill, "#191919", "出场");
  if (t.entry_ref !== t.entry_fill) line(t.entry_ref, "#7aa7e0", "委托价", 3);
  if (unit === "R") { line(t.sl0, "#c62f30", "初始止损"); if (t.stop_at_exit !== t.sl0) line(t.stop_at_exit, "#e08a8a", "平仓时止损", 3); }
  if (fin(t.tp0)) line(t.tp0, "#008a17", "止盈");
  kchart.timeScale().fitContent();
}

async function showReport(name, runId) {
  if (!runId) return;
  $("#modal-title").innerHTML = "<b>报告原文</b>";
  $("#modal-body").innerHTML = '<p class="muted">加载…</p>';
  $("#modal").hidden = false;
  const r = await api(`/api/report?study=${encodeURIComponent(name)}&run=${encodeURIComponent(runId)}`);
  $("#modal-title").innerHTML = `<b>${esc(r.name || "报告原文")}</b>`;
  $("#modal-body").innerHTML = r.error ? `<div class="errbox">${esc(r.error)}</div>` : `<pre class="report">${esc(r.text)}</pre>`;
}

// ------------------------------------------------------------------ 运行表单（只能跑开发段）
const EXIT_KEYS = [["sl_mult", "止损倍数 sl_mult", "数字，>0"], ["tp_R", "止盈 tp_R", "R 倍数；无 = 不设"], ["be_R", "保本 be_R", "R 倍数；无 = 不设"],
  ["trail", "移动止损 trail", "起始R/ATR倍数，如 2/3；无"], ["time_stop", "时间止损 time_stop", "持有根数，如 60；或 根数/最低R"], ["partial", "分批止盈 partial", "比例/R，如 0.5/1；无"]];
function fmtVal(v) { if (v === null || v === undefined) return "无"; if (Array.isArray(v)) return v.map((x) => (x === null ? "inf" : x)).join("/"); return String(v); }
function parseTok(tok, kind) {
  tok = tok.trim();
  if (tok === "") return undefined;
  if (tok === "无" || tok.toLowerCase() === "none") return null;
  if (kind === "str") return tok;
  if (tok.includes("/")) return tok.split("/").map((x) => (/^(inf|\+inf)$/i.test(x.trim()) ? 1e308 : Number(x)));
  const n = Number(tok);
  if (!isFinite(n)) throw new Error(`「${tok}」不是数字`);
  return kind === "int" && !Number.isInteger(n) ? n : n;
}
function parseList(s, kind) {
  const out = s.split(/[,，;；\s]+/).map((x) => parseTok(x, kind)).filter((x) => x !== undefined);
  return out;
}
function kindOf(vals) { return vals.every((v) => typeof v === "number") ? (vals.every(Number.isInteger) ? "int" : "num") : "str"; }

function renderForm(name, desc, nTrials) {
  const sec = $("#form-sec");
  if (!desc.grid_names) { sec.innerHTML = ""; return; }
  const opts = state.options || {};
  const tfMs = TF_MS[desc.tf];
  const symOk = (tfs) => tfs.includes(desc.tf) || tfs.some((t) => TF_MS[t] && TF_MS[t] < tfMs && tfMs % TF_MS[t] === 0);
  const symList = Object.entries(opts.symbols || {}).filter(([, tfs]) => symOk(tfs)).map(([s]) => s);
  const gridRows = desc.grid_names.map((k, i) => `<div class="lbl">${esc(k)}</div><input type="text" data-g="${esc(k)}" value="${esc(desc.grid_values[i].join(", "))}">
      <label class="muted">基线 <select data-b="${esc(k)}"></select></label>`).join("");
  const ex = desc.exits || {};
  const exitRows = EXIT_KEYS.map(([k, lab, hint]) => `<div class="lbl" title="${esc(hint)}">${esc(lab)}</div><input type="text" data-x="${k}" value="${esc((ex[k] || [null]).map(fmtVal).join(", "))}" placeholder="${esc(hint)}">
      <label class="muted">基线 <select data-bx="${k}"></select></label>`).join("");
  sec.innerHTML = `<details id="form-det"><summary><b style="color:#191919">在开发段重跑</b>（改参数取值 / 出场 / 币种 / 成本档；策略代码不变）</summary>
    <div class="form-sub">信号参数（逗号分隔多个取值）</div><div class="form-grid">${gridRows || '<div class="lbl">无参数</div><div></div><div></div>'}</div>
    <div class="form-sub">出场（「无」表示不设；时间止损的单位是 K 线根数）</div><div class="form-grid">${exitRows}
      <div class="lbl">保本偏移 be_off</div><input type="text" data-beoff value="${esc(ex.be_off ?? 0)}"><div></div></div>
    <div class="form-sub">币种</div><div class="symbox">${symList.map((s) => `<label><input type="checkbox" data-sym="${esc(s)}" ${desc.symbols.includes(s) ? "checked" : ""}> ${esc(s)}</label>`).join("")}</div>
    <div class="form-sub">成本档（只能选已登记的）</div>
    <select id="f-cost">${Object.entries(opts.costs || {}).map(([k, v]) => `<option value="${esc(k)}" ${k === desc.costs ? "selected" : ""}>${esc(k)}（${esc(v.status === "placeholder_unverified" ? "占位值，未核实" : v.status)}）</option>`).join("")}</select>
    <div class="form-foot"><button class="primary" id="f-go" type="button">在开发段运行</button><span id="f-info" class="muted"></span></div>
    <p class="faint" style="font-size:12px">只跑 2024-07-01 之前的开发段，审计严格（前视 / 预热不过就中止）。每次运行都写进 results/ui/experiments_ui.jsonl，计入累计试验次数（当前 ${int(nTrials)}）。验证段和留出段只能在命令行跑。</p>
    </details>`;
  const kinds = Object.fromEntries(desc.grid_names.map((k, i) => [k, kindOf(desc.grid_values[i])]));
  const refresh = () => {
    let err = null, nSig = 1, nEx = 1;
    const grid = {}, exits = {};
    try {
      desc.grid_names.forEach((k) => {
        const vals = parseList(sec.querySelector(`[data-g="${k}"]`).value, kinds[k]);
        if (!vals.length) throw new Error(`参数 ${k} 至少要一个取值`);
        grid[k] = vals; nSig *= vals.length;
        const bs = sec.querySelector(`[data-b="${k}"]`), prev = bs.value || String(desc.base[k]);
        bs.innerHTML = vals.map((v) => `<option ${String(v) === prev ? "selected" : ""}>${esc(v)}</option>`).join("");
      });
      EXIT_KEYS.forEach(([k]) => {
        const vals = parseList(sec.querySelector(`[data-x="${k}"]`).value, "num");
        if (!vals.length) throw new Error(`出场 ${k} 至少要一个取值（不用就写 无）`);
        exits[k] = vals; nEx *= vals.length;
        const bs = sec.querySelector(`[data-bx="${k}"]`), prev = bs.value;
        bs.innerHTML = vals.map((v) => `<option ${fmtVal(v) === prev ? "selected" : ""}>${esc(fmtVal(v))}</option>`).join("");
      });
    } catch (e) { err = e.message; }
    const syms = [...sec.querySelectorAll("[data-sym]:checked")].map((x) => x.dataset.sym);
    if (!syms.length) err = err || "至少选一个币";
    $("#f-info").textContent = err ? `⚠ ${err}` : `将运行 ${nSig} × ${nEx} = ${(nSig * nEx).toLocaleString()} 组配置 × ${syms.length} 个币（计入试验次数 +${nSig * nEx}）`;
    $("#f-go").disabled = !!err || nSig * nEx > 50000;
    return { err, grid, exits, syms };
  };
  sec.oninput = sec.onchange = (e) => { if (!e.target.matches("[data-b],[data-bx]")) refresh(); };
  refresh();
  // 初始基线选中当前 study.py 的基线
  desc.grid_names.forEach((k) => { const s = sec.querySelector(`[data-b="${k}"]`); if (s) s.value = String(desc.base[k]); });
  const bd = (desc.exit_dicts || [])[desc.base_exit] || {};
  EXIT_KEYS.forEach(([k]) => { const s = sec.querySelector(`[data-bx="${k}"]`); if (s && k in bd) s.value = fmtVal(bd[k]); });
  $("#f-go").onclick = async () => {
    const { err, grid, exits, syms } = refresh();
    if (err) return;
    const base = {};
    desc.grid_names.forEach((k) => { const raw = sec.querySelector(`[data-b="${k}"]`).value; base[k] = grid[k].find((v) => String(v) === raw); });
    // 基线出场下标：按 sl_mult, tp_R, be_R, trail, time_stop, partial 的乘积顺序（与 vx.Exits 一致）
    let idx = 0;
    for (const [k] of EXIT_KEYS) {
      const raw = sec.querySelector(`[data-bx="${k}"]`).value;
      const j = Math.max(0, exits[k].findIndex((v) => fmtVal(v) === raw));
      idx = idx * exits[k].length + j;
    }
    const overrides = { grid, base, exits: { ...exits, be_off: Number(sec.querySelector("[data-beoff]").value) || 0 }, base_exit: idx, symbols: syms, costs: $("#f-cost").value };
    $("#f-go").disabled = true;
    const r = await api("/api/submit", { method: "POST", headers: { "Content-Type": "application/json", "X-VXUI": "1" }, body: JSON.stringify({ study: name, overrides }) });
    if (r.error) { $("#f-info").textContent = "⚠ " + r.error; $("#f-go").disabled = false; return; }
    $("#f-info").textContent = `已提交任务 ${r.job}，完成后会出现在上面的「运行」下拉框里。`;
    openJobs(); pollJobs(name);
  };
}

// ------------------------------------------------------------------ 任务抽屉
function openJobs() { $("#jobs").hidden = false; refreshJobs(); }
$("#jobs-btn").onclick = () => { $("#jobs").hidden ? openJobs() : ($("#jobs").hidden = true); };
$("#jobs-close").onclick = () => { $("#jobs").hidden = true; };
async function refreshJobs() {
  const d = await api("/api/jobs");
  const jobs = d.jobs || [];
  const active = jobs.filter((j) => j.status === "排队中" || j.status === "运行中").length;
  $("#jobs-badge").textContent = active ? String(active) : "";
  $("#jobs-list").innerHTML = jobs.map((j) => `<div class="job"><b>${esc(j.study)}</b> · ${esc(j.status)} · <span class="faint">${esc(j.id)}</span>
      ${j.error ? `<div class="errbox" style="margin-top:6px">${esc(j.error)}</div>` : ""}
      ${j.result ? `<div class="muted">耗时 ${j.result.elapsed_s ?? "?"} s · <a href="#/s/${encodeURIComponent(j.study)}">打开研究</a></div>` : ""}
      ${j.log && j.log.length ? `<pre>${esc(j.log.join("\n"))}</pre>` : ""}</div>`).join("") || '<p class="muted">这次服务启动以来还没有界面任务。</p>';
  return active;
}
let polling = false;
async function pollJobs(name) {
  if (polling) return;
  polling = true;
  for (;;) {
    await new Promise((r) => setTimeout(r, 1500));
    const active = await refreshJobs();
    if (!active) break;
  }
  polling = false;
  const { parts } = parseHash();
  if (parts[0] === "s" && parts[1] === name) { setQuery({}); viewStudy(name, {}); }
}

refreshJobs();
route();
