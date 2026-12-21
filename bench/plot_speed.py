"""把 bench_speed.py 的结果画成 README 用的横向条形图（对数轴），浅色、深色各一张 SVG。

运行：python bench/plot_speed.py bench/results_i7-14700KF.json [bench/results_i7-14700KF_random.json]
"""
import json
import math
import sys
from pathlib import Path

THEMES = {
    "light": {"bg": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e3e3e3", "vx": "#257de0", "other": "#a8a8a8"},
    "dark": {"bg": "#0d1117", "text": "#efefef", "muted": "#9c9c9c", "grid": "#3a3a3a", "vx": "#338ced", "other": "#6b6b6b"},
}


def fmt(ms):
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def render(res, th, alt=None):
    rows = [
        ("vx · 8 threads", res["vx_threads_s"] * 1e3, True, ""),
        ("vx · 1 thread", res["vx_1thread_s"] * 1e3, True, ""),
        (f"vectorbt {res.get('vbt_version', '')}", res["vbt_s"] * 1e3, False,
         f"  {res['vbt_s'] / res['vx_1thread_s']:.0f}× slower than vx · 1 thread"),
        ("pure Python (same rules)", res["py_s_extrapolated"] * 1e3, False,
         f"  {res['py_s_extrapolated'] / res['vx_1thread_s']:.0f}× slower (extrapolated)"),
    ]
    W, left, right, top, rh, bh = 860, 190, 250, 44, 46, 20
    lo, hi = 1.0, 5.0                                        # 10 ms … 100 s（log10 ms）
    pw = W - left - right
    x = lambda ms: left + (math.log10(ms) - lo) / (hi - lo) * pw
    H = top + rh * len(rows) + (96 if alt else 74)
    t = th
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">',
           f'<text x="0" y="18" font-size="15" font-weight="600" fill="{t["text"]}">'
           f'Time for {res["n_backtests"]:,} backtests (lower is better)</text>']
    base = top + rh * len(rows)
    for p, lab in zip(range(1, 6), ["10 ms", "100 ms", "1 s", "10 s", "100 s"]):
        xx = x(10 ** p)
        out.append(f'<line x1="{xx:.1f}" y1="{top - 6}" x2="{xx:.1f}" y2="{base}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{xx:.1f}" y="{base + 18}" font-size="12" text-anchor="middle" fill="{t["muted"]}">{lab}</text>')
    for i, (name, ms, is_vx, note) in enumerate(rows):
        y = top + i * rh + (rh - bh) / 2
        x0, x1 = left, x(ms)
        w = max(x1 - x0, 6)
        r = 4
        col = t["vx"] if is_vx else t["other"]
        out.append(f'<path d="M{x0:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{bh - 2 * r} '
                   f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{col}"/>')
        out.append(f'<text x="{left - 12}" y="{y + bh / 2 + 5:.1f}" font-size="13.5" text-anchor="end" '
                   f'fill="{t["text"]}" font-weight="{600 if is_vx else 400}">{name}</text>')
        out.append(f'<text x="{x0 + w + 8:.1f}" y="{y + bh / 2 + 5:.1f}" font-size="13" fill="{t["text"]}" '
                   f'paint-order="stroke" stroke="{t["bg"]}" stroke-width="5" stroke-linejoin="round">'
                   f'<tspan font-weight="600">{fmt(ms)}</tspan><tspan fill="{t["muted"]}">{note}</tspan></text>')
    out.append(f'<text x="0" y="{H - (44 if alt else 26)}" font-size="11.5" fill="{t["muted"]}">'
               f'{res["n_bars"]:,} hourly bars · 10 signal params × 100 stop/target pairs · fees + slippage · '
               f'per-config trade count and mean return</text>')
    y_last = H - 26 if alt else H - 8
    out.append(f'<text x="0" y="{y_last}" font-size="11.5" fill="{t["muted"]}">'
               f'{res["cpu"]} · median of 5 runs after JIT warm-up · reproduce: bench/bench_speed.py</text>')
    if alt:
        out.append(f'<text x="0" y="{H - 8}" font-size="11.5" fill="{t["muted"]}">'
                   f'With 10 unrelated random signal sets instead (no shared trades to reuse): vx · 1 thread '
                   f'{fmt(alt["vx_1thread_s"] * 1e3)}, vx · 8 threads {fmt(alt["vx_threads_s"] * 1e3)}, '
                   f'vectorbt {fmt(alt["vbt_s"] * 1e3)} ({alt["vbt_s"] / alt["vx_1thread_s"]:.0f}× / '
                   f'{alt["vbt_s"] / alt["vx_threads_s"]:.0f}×)</text>')
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    res = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    alt = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")) if len(sys.argv) > 2 else None
    d = Path(__file__).resolve().parents[1] / "docs" / "img"
    d.mkdir(parents=True, exist_ok=True)
    for name, th in THEMES.items():
        (d / f"speed_{name}.svg").write_text(render(res, th, alt), encoding="utf-8")
    print("written", d)
