"""美股成本：佣金 / 交收费 / 监管费（按股数与原始价格，在仓位层计算），以及借券成本参数。

口径（来自项目 vx.yaml 的 us.costs，只读）：
- 平台费（每单）  = clamp(per_share × 股数, min_per_order, max_pct_of_value × 成交额)，买卖双边
                   clamp(x, lo, hi) = min(max(x, lo), hi)
- 交收费（每单）  = max(clearing_per_share × 股数, clearing_min)，买卖双边
- 监管费只对卖出收取（做空开仓 = 卖出）：
    SEC    = sec_fee_rate × 卖出成交额
    FINRA TAF = min(finra_taf_per_share × 股数, finra_taf_max)
    CAT    = cat_fee_per_share × 股数（YAML 把整个 regulatory 块标为「只对卖出收取」，这里照办）
- 成交额 = 原始价格（调整价 × raw_factor）× 整数股数；股数为整数。
- 价差不在这里算：价差进入撮合内核的滑点（只对吃单；限价成交不付价差）。
- 借券：short_borrow_annual（占位值），只对跨夜空头计，按 1/252 每个交易日计一次（见 docs/US.md）。
"""
from __future__ import annotations

import numpy as np

from vx.us import config as ucfg


class CostModel:
    """成本参数的只读视图。所有数值从 YAML 读取，代码里不写死任何费率。"""

    def __init__(self, path=None):
        c = ucfg.load_costs(path)
        b = c["broker_median"]
        r = c["regulatory"]
        self.status = str(b.get("status", "未标注"))
        self.per_share = float(b["per_share"])
        self.min_per_order = float(b["min_per_order"])
        self.max_pct_of_value = float(b["max_pct_of_value"])
        self.clearing_per_share = float(b["clearing_per_share"])
        self.clearing_min = float(b["clearing_min"])
        self.sec_fee_rate = float(r["sec_fee_rate"])
        self.finra_taf_per_share = float(r["finra_taf_per_share"])
        self.finra_taf_max = float(r["finra_taf_max"])
        self.cat_fee_per_share = float(r["cat_fee_per_share"])
        self.spread_apply = str(c.get("spread", {}).get("apply", "each_side_on_taker"))
        self.spread_source = str(c.get("spread", {}).get("source", ""))
        bo = c.get("borrow", {})
        self.short_borrow_annual = float(bo.get("short_borrow_annual", 0.0))
        self.borrow_status = str(bo.get("status", "未标注"))
        self.raw = c

    def order_fee(self, shares, raw_px, *, sell: bool):
        """单笔订单（一次成交）的费用，美元。shares 为整数（可以是数组），raw_px 为原始价格（同形或标量）。

        返回 dict(platform, clearing, sec, taf, cat, total)；total 为各项之和。"""
        q = np.asarray(shares, dtype=np.float64)
        px = np.asarray(raw_px, dtype=np.float64)
        value = q * px
        platform = np.minimum(np.maximum(self.per_share * q, self.min_per_order),
                              self.max_pct_of_value * value)
        clearing = np.maximum(self.clearing_per_share * q, self.clearing_min)
        if sell:
            sec = self.sec_fee_rate * value
            taf = np.minimum(self.finra_taf_per_share * q, self.finra_taf_max)
            cat = self.cat_fee_per_share * q
        else:
            sec = np.zeros_like(value)
            taf = np.zeros_like(value)
            cat = np.zeros_like(value)
        total = platform + clearing + sec + taf + cat
        return {"platform": platform, "clearing": clearing, "sec": sec, "taf": taf, "cat": cat, "total": total}

    def trade_commission(self, shares, entry_raw_px, exit_raw_px, *, is_short: bool):
        """一笔完整交易（一次进场 + 一次出场，各一单）的佣金与监管费合计（美元）。

        多头：进场买、出场卖；空头：进场卖（做空）、出场买。监管费随卖出侧计。"""
        entry_sell = is_short
        exit_sell = not is_short
        fe = self.order_fee(shares, entry_raw_px, sell=entry_sell)
        fx = self.order_fee(shares, exit_raw_px, sell=exit_sell)
        return fe["total"] + fx["total"]
