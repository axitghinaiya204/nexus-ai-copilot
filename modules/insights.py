import html
import math
import re
from datetime import datetime
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st

from modules.analytics import format_money, get_currency_info
from modules.rag_engine import retrieve_context

try:
    from modules.chatbot import _call_gemini_resilient, _get_gemini_config
    HAS_CHATBOT_LLM = True
except ImportError:
    HAS_CHATBOT_LLM = False


FILTER_TABS = [
    "All",
    "Top Performers",
    "Alerts & Declines",
    "Demand Surges",
    "Recommendations",
]

CATEGORY_STYLES = {
    "Top Performers": ("#34d399", "rgba(16, 185, 129, 0.14)", "rgba(16, 185, 129, 0.28)"),
    "Alerts & Declines": ("#fb7185", "rgba(244, 63, 94, 0.14)", "rgba(244, 63, 94, 0.28)"),
    "Demand Surges": ("#22d3ee", "rgba(6, 182, 212, 0.14)", "rgba(6, 182, 212, 0.28)"),
    "Recommendations": ("#a78bfa", "rgba(139, 92, 246, 0.16)", "rgba(139, 92, 246, 0.30)"),
}

SPARKLE_ICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
    "stroke='black' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z'/>"
    "<path d='M20 3v4'/><path d='M22 5h-4'/></svg>"
)
SPARKLE_ICON_URI = f"data:image/svg+xml,{quote(SPARKLE_ICON_SVG, safe='')}"


# ---------------------------------------------------------------------------
# 1. Formatting & Schema Resolution Helpers
# ---------------------------------------------------------------------------
def _safe_float(value, default: float = 0.0) -> float:
    try:
        num = float(value)
        return default if (math.isnan(num) or math.isinf(num)) else num
    except (TypeError, ValueError):
        return default


def _fmt_currency(val: float, symbol: str) -> str:
    v = _safe_float(val, 0.0)
    return f"-{symbol}{abs(v):,.0f}" if v < 0 else f"{symbol}{v:,.0f}"


def _find_col(cols: list[str], aliases: tuple[str, ...]) -> str | None:
    norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in cols}
    for alias in aliases:
        key = re.sub(r"[^a-z0-9]", "", alias.lower())
        if key in norm:
            return norm[key]
    for c in cols:
        cl = c.lower()
        for alias in aliases:
            if alias in cl:
                return c
    return None


def _resolve_roles(df: pd.DataFrame, col_map: dict) -> dict[str, str | None]:
    cols = list(df.columns)
    alias_map = {
        "date": ("invoicedate", "orderdate", "date", "timestamp", "txn_date", "created_at"),
        "invoice": ("invoice", "invoiceno", "orderid", "order_id", "billno", "transactionid"),
        "product": ("description", "product", "productname", "item", "sku", "stockcode"),
        "quantity": ("quantity", "qty", "units", "volume"),
        "country": ("country", "region", "market", "state", "city", "territory"),
        "customer": ("customerid", "customer_id", "customer", "client", "buyer", "userid"),
        "cost": ("totalcost", "total_cost", "cogs", "unitcost", "cost"),
        "profit": ("profit", "netprofit", "grossprofit", "net_profit", "pnl"),
        "revenue": ("revenue", "sales", "totalsales", "amount", "turnover", "totalprice", "gmv"),
    }
    roles: dict[str, str | None] = {}
    for role, aliases in alias_map.items():
        mapped = col_map.get(role) if isinstance(col_map, dict) else None
        if mapped and mapped in cols:
            roles[role] = mapped
        elif role == "revenue" and "Revenue" in cols:
            roles[role] = "Revenue"
        else:
            roles[role] = _find_col(cols, aliases)

    if not roles.get("date"):
        for c in cols:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                roles["date"] = c
                break
    return roles


def _short_doc_label(doc_name: str, page: int | None = None) -> str:
    low = (doc_name or "").lower()
    if "annual" in low and "report" in low:
        base = "Annual Report"
    elif "strategy" in low or "pricing" in low:
        base = "Pricing Memo"
    elif "supply" in low or "inventory" in low:
        base = "Supply Chain Policy"
    else:
        base = re.sub(r"\.[a-zA-Z0-9]+$", "", doc_name or "Document").replace("_", " ").strip()
    return f"{base} p.{page}" if page else base


def _safety_stock_note(kb: dict | None) -> str:
    """Pull actual safety-stock policy wording from RAG KB when indexed."""
    if not kb or not kb.get("chunks"):
        return "Strong momentum. Maintain safety stock buffer per Supply Chain Policy."
    hits = retrieve_context("safety stock buffer policy days", kb, top_k=1, min_score=0.01)
    if hits:
        txt = str(hits[0].get("text", ""))
        m_days = re.search(r"(\d+)\s*days?", txt, re.IGNORECASE)
        if m_days:
            # Prefer domestic/overseas context transparently without misstating
            if "domestic" in txt.lower() and "overseas" in txt.lower():
                m_pair = re.findall(r"(\d+)\s*days?\s+for\s+(domestic|overseas)", txt, re.IGNORECASE)
                if len(m_pair) >= 2:
                    return (
                        f"Strong momentum. Maintain {m_pair[0][0]}-day {m_pair[0][1].lower()} / "
                        f"{m_pair[1][0]}-day {m_pair[1][1].lower()} safety stock per Supply Chain Policy."
                    )
            return f"Strong momentum. Maintain {m_days.group(1)}-day safety stock per Supply Chain Policy."
    return "Strong momentum. Maintain safety stock buffer per Supply Chain Policy."


def _md_to_safe_html(text: str) -> str:
    safe = html.escape((text or "").strip())
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<em>\1</em>", safe)
    lines_out: list[str] = []
    for raw in safe.splitlines():
        line = raw.strip()
        if not line:
            continue
        if re.match(r"^[-*\u2022]\s+", line):
            item = re.sub(r"^[-*\u2022]\s+", "", line)
            lines_out.append(f'<div class="m7-st-li">&bull; {item}</div>')
        else:
            lines_out.append(f'<div class="m7-st-p">{line}</div>')
    return "".join(lines_out)


# ---------------------------------------------------------------------------
# 2. Live 6-Card Insight Builder (Matches Exact 1 + 2 + 2 + 1 Grid)
# ---------------------------------------------------------------------------
def _build_insights_bundle(
    df_clean: pd.DataFrame,
    col_map: dict,
    ml_forecast: dict | None,
    kb: dict | None,
    dataset_name: str,
    symbol: str,
    rate: float,
) -> dict:
    roles = _resolve_roles(df_clean, col_map)
    cards: list[dict] = []

    rev_s = (
        pd.to_numeric(df_clean[roles["revenue"]], errors="coerce").fillna(0.0) * rate
        if roles.get("revenue")
        else None
    )
    prof_s = (
        pd.to_numeric(df_clean[roles["profit"]], errors="coerce").fillna(0.0) * rate
        if roles.get("profit")
        else None
    )
    qty_s = (
        pd.to_numeric(df_clean[roles["quantity"]], errors="coerce").fillna(0.0)
        if roles.get("quantity")
        else None
    )
    dt_s = pd.to_datetime(df_clean[roles["date"]], errors="coerce") if roles.get("date") else None

    total_rev = float(rev_s.sum()) if rev_s is not None else 0.0
    total_prof = float(prof_s.sum()) if prof_s is not None else None
    margin_pct = (
        (total_prof / total_rev * 100.0)
        if (total_prof is not None and abs(total_rev) > 0)
        else None
    )
    total_orders = (
        int(df_clean[roles["invoice"]].nunique())
        if roles.get("invoice")
        else int(len(df_clean))
    )
    aov = (total_rev / total_orders) if total_orders > 0 else 0.0

    # --- Pre-aggregate SKU totals & period velocity ---
    prod_totals = pd.DataFrame()
    vel_df = pd.DataFrame()
    window_label = "3M"

    if roles.get("product") and rev_s is not None:
        p_col = roles["product"]
        prod_data: dict[str, pd.Series] = {
            "Product": df_clean[p_col].astype(str).str.strip(),
            "_rev": rev_s,
            "_qty": qty_s if qty_s is not None else pd.Series(1.0, index=df_clean.index),
        }
        if roles.get("invoice"):
            prod_data["_inv"] = df_clean[roles["invoice"]]
        tmp_p = pd.DataFrame(prod_data)
        tmp_p = tmp_p[tmp_p["Product"].str.len() > 0]

        if roles.get("invoice"):
            prod_totals = (
                tmp_p.groupby("Product", as_index=False)
                .agg(Revenue=("_rev", "sum"), Units=("_qty", "sum"), Orders=("_inv", "nunique"))
                .sort_values("Revenue", ascending=False)
                .reset_index(drop=True)
            )
        else:
            prod_totals = (
                tmp_p.groupby("Product", as_index=False)
                .agg(Revenue=("_rev", "sum"), Units=("_qty", "sum"))
                .sort_values("Revenue", ascending=False)
                .reset_index(drop=True)
            )
            prod_totals["Orders"] = prod_totals["Units"]

        if dt_s is not None and dt_s.notna().any():
            valid_dt = dt_s.notna()
            min_dt, max_dt = dt_s[valid_dt].min(), dt_s[valid_dt].max()
            span_days = int((max_dt - min_dt).days)
            if span_days >= 120:
                cut_rec = max_dt - pd.Timedelta(days=90)
                cut_pri = max_dt - pd.Timedelta(days=180)
                window_label = "3M"
            else:
                half = max(1, span_days // 2)
                cut_rec = max_dt - pd.Timedelta(days=half)
                cut_pri = min_dt - pd.Timedelta(days=1)
                window_label = "Recent"

            tmp_v = pd.DataFrame({
                "Product": df_clean.loc[valid_dt, p_col].astype(str).str.strip(),
                "_dt": dt_s[valid_dt],
                "_rev": rev_s[valid_dt],
            })
            rec_g = (
                tmp_v[tmp_v["_dt"] > cut_rec]
                .groupby("Product", as_index=False)["_rev"]
                .sum()
                .rename(columns={"_rev": "Recent"})
            )
            pri_g = (
                tmp_v[(tmp_v["_dt"] > cut_pri) & (tmp_v["_dt"] <= cut_rec)]
                .groupby("Product", as_index=False)["_rev"]
                .sum()
                .rename(columns={"_rev": "Prior"})
            )
            vel_df = pri_g.merge(rec_g, on="Product", how="left").fillna({"Recent": 0.0})
            vel_df = vel_df[vel_df["Prior"] > 0].copy()
            if not vel_df.empty:
                min_prior = max(1.0, float(vel_df["Prior"].sum()) * 0.0015)
                robust = vel_df[vel_df["Prior"] >= min_prior]
                vel_df = (robust if len(robust) >= 4 else vel_df).copy()
                vel_df["Delta"] = vel_df["Recent"] - vel_df["Prior"]
                vel_df["Pct"] = (vel_df["Delta"] / vel_df["Prior"]) * 100.0

    # --- SLOT 1: Top Performers (1 card) ---
    if not prod_totals.empty:
        top1 = prod_totals.iloc[0]
        p_name = str(top1["Product"])
        p_rev = _safe_float(top1["Revenue"])
        p_units = _safe_float(top1["Units"])
        unit_text = f"{p_units:,.0f} units" if qty_s is not None else f"{int(top1['Orders']):,} orders"
        cards.append({
            "id": "INS-TOP-1",
            "category": "Top Performers",
            "severity": "Positive",
            "title": f"{p_name} leads total revenue",
            "metric": _fmt_currency(p_rev, symbol),
            "detail": f"Generated {_fmt_currency(p_rev, symbol)} across {unit_text}.",
            "recommendation": "Protect pricing floor and stock availability on this hero SKU.",
            "copilot_prompt": f"Give me a complete revenue, profit, and trend breakdown for product '{p_name}'.",
            "source_tag": "Live Data",
        })
    else:
        cards.append({
            "id": "INS-TOP-1",
            "category": "Top Performers",
            "severity": "Positive",
            "title": f"Total revenue reached {format_money(total_rev, symbol)}",
            "metric": f"{total_orders:,} orders",
            "detail": f"Generated {_fmt_currency(total_rev, symbol)} across {total_orders:,} orders.",
            "recommendation": "Review top segments to scale highest-converting channels.",
            "copilot_prompt": "Show overall revenue, profit, and month wise trend summary.",
            "source_tag": "Live Data",
        })

    # --- SLOTS 2 & 3: Alerts & Declines (2 cards) ---
    decline_added = 0
    if not vel_df.empty:
        dec = vel_df[vel_df["Pct"] < -5.0].sort_values("Pct", ascending=True)
        if dec.empty:
            dec = vel_df[vel_df["Delta"] < 0].sort_values("Pct", ascending=True)
        for idx_d, (_, r) in enumerate(dec.head(2).iterrows(), start=1):
            p_name = str(r["Product"])
            pct = _safe_float(r["Pct"])
            pri_v = _safe_float(r["Prior"])
            rec_v = _safe_float(r["Recent"])
            cards.append({
                "id": f"INS-DEC-{idx_d}",
                "category": "Alerts & Declines",
                "severity": "Critical" if pct <= -30.0 else "Warning",
                "title": f"{p_name} declined {pct:.1f}% ({window_label})",
                "metric": f"{pct:.1f}%",
                "detail": (
                    f"Sales dropped from {_fmt_currency(pri_v, symbol)} to "
                    f"{_fmt_currency(rec_v, symbol)}. Review discontinuation memo."
                ),
                "recommendation": "Review pricing, stock availability, and discontinuation criteria.",
                "copilot_prompt": (
                    f"Why did '{p_name}' decline {pct:.1f}%? Analyze its trend and check my discontinuation memo."
                ),
                "source_tag": f"{window_label} Velocity",
            })
            decline_added += 1

    # Fallback if dataset lacks enough declining SKUs
    if decline_added < 2 and not prod_totals.empty:
        tail_skus = prod_totals[prod_totals["Revenue"] > 0].sort_values("Revenue", ascending=True)
        for _, r in tail_skus.iterrows():
            if decline_added >= 2:
                break
            p_name = str(r["Product"])
            if any(c["title"].startswith(p_name) for c in cards):
                continue
            p_rev = _safe_float(r["Revenue"])
            cards.append({
                "id": f"INS-DEC-FB-{decline_added + 1}",
                "category": "Alerts & Declines",
                "severity": "Warning",
                "title": f"{p_name} shows low revenue contribution",
                "metric": _fmt_currency(p_rev, symbol),
                "detail": (
                    f"Generated only {_fmt_currency(p_rev, symbol)} across "
                    f"{_safe_float(r['Units']):,.0f} units. Review discontinuation memo."
                ),
                "recommendation": "Evaluate clearance markdown or bundle liquidation.",
                "copilot_prompt": "Which products are underperforming and what should we do?",
                "source_tag": "SKU Audit",
            })
            decline_added += 1

    # --- SLOTS 4 & 5: Demand Surges (2 cards) ---
    safety_note = _safety_stock_note(kb)
    surge_added = 0
    if not vel_df.empty:
        # Prefer robust positive growth SKUs while avoiding extreme tiny-base artifacts
        srg = vel_df[vel_df["Pct"] > 5.0].sort_values("Pct", ascending=False)
        if not srg.empty:
            used_names = {c["id"] for c in cards}
            for idx_s, (_, r) in enumerate(srg.iterrows(), start=1):
                if surge_added >= 2:
                    break
                p_name = str(r["Product"])
                pct = _safe_float(r["Pct"])
                rec_v = _safe_float(r["Recent"])
                # Cap runaway base percentages strictly via factual phrasing
                pct_label = f"+{pct:.1f}%" if pct <= 999.0 else f"+{pct:,.0f}%"
                cards.append({
                    "id": f"INS-SRG-{idx_s}",
                    "category": "Demand Surges",
                    "severity": "Opportunity",
                    "title": f"{p_name} surging {pct_label} ({window_label})",
                    "metric": pct_label,
                    "detail": safety_note,
                    "recommendation": "Increase replenishment buffer and verify lead times.",
                    "copilot_prompt": (
                        f"Analyze the demand surge for '{p_name}' ({pct_label}, recent revenue {_fmt_currency(rec_v, symbol)}) "
                        "and check our safety stock policy."
                    ),
                    "source_tag": f"{window_label} Momentum",
                })
                surge_added += 1

    # Fallback from M5 demand_df or next top revenue SKUs
    if surge_added < 2 and isinstance(ml_forecast, dict) and isinstance(ml_forecast.get("demand_df"), pd.DataFrame):
        ddf = ml_forecast["demand_df"]
        if "Product" in ddf.columns and "StockRisk" in ddf.columns:
            hot = ddf[ddf["StockRisk"].isin(["High Demand", "New Trend"])]
            for _, r in hot.iterrows():
                if surge_added >= 2:
                    break
                p_name = str(r["Product"])
                cards.append({
                    "id": f"INS-SRG-ML-{surge_added + 1}",
                    "category": "Demand Surges",
                    "severity": "Opportunity",
                    "title": f"{p_name} flagged as {r['StockRisk']}",
                    "metric": str(r["StockRisk"]),
                    "detail": safety_note,
                    "recommendation": "Pre-allocate replenishment stock ahead of supplier lead time.",
                    "copilot_prompt": f"Analyze demand forecast and stock risk for '{p_name}'.",
                    "source_tag": "ML (M5)",
                })
                surge_added += 1

    if surge_added < 2 and len(prod_totals) >= 3:
        for _, r in prod_totals.iloc[1:5].iterrows():
            if surge_added >= 2:
                break
            p_name = str(r["Product"])
            if any(p_name in c["title"] for c in cards):
                continue
            p_rev = _safe_float(r["Revenue"])
            cards.append({
                "id": f"INS-SRG-FB-{surge_added + 1}",
                "category": "Demand Surges",
                "severity": "Opportunity",
                "title": f"{p_name} holding strong revenue velocity",
                "metric": _fmt_currency(p_rev, symbol),
                "detail": safety_note,
                "recommendation": "Monitor reorder point and keep safety stock topped up.",
                "copilot_prompt": f"Show weekly trend and stockout risk for '{p_name}'.",
                "source_tag": "Live Data",
            })
            surge_added += 1

    # --- SLOT 6: Recommendations (1 card, RAG-grounded when available) ---
    rec_card: dict | None = None
    if kb and kb.get("chunks"):
        doc_hits = retrieve_context(
            "supplier delay stockout Q3 revenue dip multi-sourcing Shenzhen",
            kb,
            top_k=1,
            min_score=0.02,
        )
        if doc_hits:
            hit = doc_hits[0]
            txt = str(hit.get("text", "")).strip()
            src_lbl = _short_doc_label(str(hit.get("doc_name") or hit.get("source") or "Document"), hit.get("page"))
            if "supplier delay" in txt.lower() or "stockout" in txt.lower():
                delay_m = re.search(r"(\d+-day\s+supplier\s+delay(?:\s+from\s+our\s+([A-Za-z]+))?)", txt, re.IGNORECASE)
                q_m = re.search(r"(Q[1-4]\s+20\d{2})", txt)
                q_txt = q_m.group(1) if q_m else "recent"
                if delay_m:
                    loc = delay_m.group(2)
                    days_part = re.search(r"\d+-day", delay_m.group(1)).group(0)
                    delay_desc = f"an {days_part} {loc} supplier delay" if loc else f"an {days_part} supplier delay"
                else:
                    delay_desc = "a supplier delay causing stockouts"
                rec_card = {
                    "id": "INS-REC-1",
                    "category": "Recommendations",
                    "severity": "Opportunity",
                    "title": "Mitigate single-supplier stockout risk",
                    "metric": src_lbl,
                    "detail": (
                        f"{src_lbl} attributes the {q_txt} dip to {delay_desc}. "
                        "Enforce multi-sourcing for Tier-A SKUs."
                    ),
                    "recommendation": "Activate secondary vendors for SKUs driving >12% of monthly revenue.",
                    "copilot_prompt": (
                        f"Using {hit.get('doc_name', 'my Annual Report')} page {hit.get('page', 2)}, "
                        "explain the supplier delay impact and recovery plan."
                    ),
                    "source_tag": "RAG (M4)",
                }
            else:
                snippet = (txt[:125].rsplit(" ", 1)[0] + "...") if len(txt) > 128 else txt
                rec_card = {
                    "id": "INS-REC-1",
                    "category": "Recommendations",
                    "severity": "Opportunity",
                    "title": f"Review policy guidance in {src_lbl}",
                    "metric": src_lbl,
                    "detail": snippet,
                    "recommendation": "Align operational guardrails with current revenue and SKU trends.",
                    "copilot_prompt": f"Summarize key recommendations from '{hit.get('doc_name', 'my documents')}'.",
                    "source_tag": "RAG (M4)",
                }

    if rec_card is None:
        if roles.get("country") and total_rev > 0:
            c_df = (
                pd.DataFrame({"Market": df_clean[roles["country"]].astype(str).str.strip(), "_rev": rev_s})
                .groupby("Market", as_index=False)["_rev"]
                .sum()
                .sort_values("_rev", ascending=False)
            )
            top_m = c_df.iloc[0]
            share = _safe_float(top_m["_rev"]) / total_rev * 100.0
            rec_card = {
                "id": "INS-REC-1",
                "category": "Recommendations",
                "severity": "Opportunity",
                "title": f"Diversify beyond {top_m['Market']} ({share:.1f}% share)",
                "metric": f"{share:.1f}% share",
                "detail": (
                    f"{top_m['Market']} generates {_fmt_currency(top_m['_rev'], symbol)} of total sales. "
                    "Expand campaigns in runner-up markets to reduce concentration risk."
                ),
                "recommendation": "Scale localization and supplier redundancy across top 3 regions.",
                "copilot_prompt": "Country wise revenue and profit breakdown with growth recommendations.",
                "source_tag": "Live Data",
            }
        else:
            rec_card = {
                "id": "INS-REC-1",
                "category": "Recommendations",
                "severity": "Opportunity",
                "title": "Enforce SKU margin & replenishment guardrails",
                "metric": f"{margin_pct:.1f}% margin" if margin_pct is not None else "Live Review",
                "detail": "Pair top-performing hero SKUs with multi-sourcing and monitor slow movers for clearance.",
                "recommendation": "Run monthly discontinuation audits on bottom-decile items.",
                "copilot_prompt": "Give strategic recommendations based on top and worst performing products.",
                "source_tag": "Live Data",
            }

    cards.append(rec_card)

    counts = {
        "total": len(cards),
        "critical": sum(1 for c in cards if c["severity"] == "Critical"),
        "warning": sum(1 for c in cards if c["severity"] == "Warning"),
        "opportunity": sum(1 for c in cards if c["severity"] == "Opportunity"),
        "positive": sum(1 for c in cards if c["severity"] == "Positive"),
        "outliers": 0,
    }

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_name": dataset_name,
        "currency_symbol": symbol,
        "kpis": {
            "total_revenue": total_rev,
            "total_profit": total_prof,
            "margin_pct": margin_pct,
            "total_orders": total_orders,
            "aov": aov,
            "rows": int(len(df_clean)),
        },
        "counts": counts,
        "insights": cards,
    }


def _build_local_strategy(bundle: dict) -> str:
    sym = bundle["currency_symbol"]
    k = bundle["kpis"]
    cards = bundle["insights"]
    margin_s = f" at **{k['margin_pct']:.1f}% margin**" if k.get("margin_pct") is not None else ""
    lead = (
        f"**Deep-Dive Strategy ({bundle['dataset_name']}):** Total revenue is "
        f"**{format_money(k['total_revenue'], sym)}** across **{k['total_orders']:,} orders**{margin_s}."
    )
    bullets = []
    for c in cards[:3]:
        bullets.append(f"- **{c['category']}:** {c['title']} — {c['recommendation']}")
    rec_items = [c for c in cards if c["category"] == "Recommendations"]
    if rec_items:
        bullets.append(f"- **Priority Action:** {rec_items[0]['detail']}")
    return "\n".join([lead] + bullets[:4])


def _generate_gemini_strategy(bundle: dict, kb: dict | None, add_log) -> tuple[str, str | None]:
    fallback = _build_local_strategy(bundle)
    if not HAS_CHATBOT_LLM:
        return fallback, "Gemini helper unavailable (showing local strategy)."
    api_key, env_model = _get_gemini_config()
    if not api_key:
        return fallback, "GEMINI_API_KEY missing in .env (showing local strategy)."

    ctx_lines = [
        f"- [{c['category']}] {c['title']} — {c['detail']}"
        for c in bundle["insights"]
    ]
    rag_txt = ""
    if kb and kb.get("chunks"):
        hits = retrieve_context("Q4 recovery plan safety stock product discontinuation", kb, top_k=2, min_score=0.02)
        if hits:
            rag_txt = "\n".join(f"- [{h.get('title', 'Doc')}] {h.get('text', '')}" for h in hits)

    sys_prompt = (
        "You are a senior retail strategy advisor for NEXUS AI. Write a concise Deep-Dive Strategy "
        "STRICTLY using the computed insight cards and RAG policy context provided. Do NOT fabricate numbers. "
        "Format: 1 bold headline sentence, followed by exactly 3 short bullet points ('- '): "
        "1) Protect & Scale Surging SKUs, 2) Turnaround / Discontinue Decliners, 3) Supply Chain Resilience. "
        "Keep total length under 125 words."
    )
    user_txt = (
        f"DATASET: {bundle['dataset_name']} | CURRENCY: {bundle['currency_symbol']}\n"
        f"INSIGHT CARDS:\n" + "\n".join(ctx_lines) + "\n\n"
        f"POLICY CONTEXT:\n{rag_txt or 'None'}"
    )
    log_fn = add_log if callable(add_log) else (lambda *a, **k: None)
    reply, err, resolved_m, ok = _call_gemini_resilient(
        api_key=api_key,
        preferred_model=st.session_state.get("cb_model_choice", env_model),
        system_text=sys_prompt,
        contents=[{"role": "user", "parts": [{"text": user_txt}]}],
        temperature=0.25,
        max_tokens=700,
        timeout=16,
        add_log=log_fn,
        json_mode=False,
    )
    if ok and reply:
        log_fn("INSIGHTS", f"Generated deep-dive strategy via {resolved_m}")
        return reply.strip(), None
    return fallback, f"{err} (Showing local strategy)"


# ---------------------------------------------------------------------------
# 3. Main Page Renderer — AI Insights (M7)
# ---------------------------------------------------------------------------
def render_ai_insights(add_log=None):
    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    card_bg = "#0c1220" if is_dark else "#ffffff"
    card_border = "#1b2540" if is_dark else "#e2e8f0"
    tab_idle_bg = "#0c1220" if is_dark else "#f8fafc"
    tab_idle_border = "#1f2b47" if is_dark else "#cbd5e1"
    tab_idle_text = "#e2e8f0" if is_dark else "#1e293b"
    text_primary = "#f1f5f9" if is_dark else "#0f172a"
    text_muted = "#8b9ab5" if is_dark else "#64748b"
    link_col = "#7e86ff" if is_dark else "#4f46e5"
    link_hover = "#a5b4fc" if is_dark else "#3730a3"
    strategy_bg = "#0e1526" if is_dark else "#f8fafc"
    footer_border = "#1b2540" if is_dark else "#e2e8f0"

    if "df_clean" not in st.session_state or st.session_state.df_clean.empty:
        st.warning("Please load and clean a dataset in **Data Management (M1)** before opening **AI Insights (M7)**.")
        return

    df_clean = st.session_state.df_clean
    col_map = st.session_state.get("col_map", {})
    ml_forecast = st.session_state.get("ml_forecast")
    dataset_name = st.session_state.get("dataset_name", "Dataset")
    dm_version = int(st.session_state.get("dm_version", 0))
    symbol, rate = get_currency_info()
    kb = st.session_state.get("di_doc_kb") or st.session_state.get("rag_kb")

    sig = (
        dataset_name,
        len(df_clean),
        dm_version,
        symbol,
        bool(ml_forecast and "raw" in ml_forecast),
        int(kb.get("chunk_count", len(kb.get("chunks", [])))) if isinstance(kb, dict) else 0,
    )

    if st.session_state.get("m7_cache_sig") != sig or "m7_insights" not in st.session_state:
        bundle = _build_insights_bundle(df_clean, col_map, ml_forecast, kb, dataset_name, symbol, rate)
        st.session_state["m7_insights"] = bundle
        st.session_state["m7_cache_sig"] = sig
        st.session_state["m7_exec_brief"] = _build_local_strategy(bundle)
        if callable(add_log):
            add_log("INSIGHTS", f"Refreshed {len(bundle['insights'])} AI Insight cards for {dataset_name}")
    else:
        bundle = st.session_state["m7_insights"]

    st.session_state.setdefault("m7_active_tab", "All")
    st.session_state.setdefault("m7_strategy_open", False)
    st.session_state.setdefault("m7_strategy_text", "")
    st.session_state.setdefault("m7_strategy_warn", None)

    active_tab = st.session_state["m7_active_tab"]
    if active_tab not in FILTER_TABS:
        active_tab = "All"
        st.session_state["m7_active_tab"] = "All"

    # ---------------- SCOPED PIXEL-MATCHED CSS ----------------
    st.markdown(f"""
<style>
/* Snug auto-width filter pills on left edge */
[data-testid="stMain"] .st-key-m7_tabs_row [data-testid="stHorizontalBlock"] {{
    display: flex !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 8px !important;
}}
[data-testid="stMain"] .st-key-m7_tabs_row [data-testid="stColumn"],
[data-testid="stMain"] .st-key-m7_tabs_row [data-testid="column"] {{
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: fit-content !important;
}}
[data-testid="stMain"] [class*="st-key-m7_tab_act_"] button,
[data-testid="stMain"] [class*="st-key-m7_tab_act_"] button:hover,
[data-testid="stMain"] [class*="st-key-m7_tab_act_"] button:focus {{
    background: #615bf5 !important;
    border: 1px solid #615bf5 !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    height: 36px !important;
    min-height: 36px !important;
    padding: 0 15px !important;
    box-shadow: 0 3px 10px rgba(97, 91, 245, 0.30) !important;
    width: auto !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] [class*="st-key-m7_tab_act_"] button p {{
    color: #ffffff !important;
    font-size: 0.84rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] [class*="st-key-m7_tab_idl_"] button {{
    background: {tab_idle_bg} !important;
    border: 1px solid {tab_idle_border} !important;
    color: {tab_idle_text} !important;
    border-radius: 10px !important;
    height: 36px !important;
    min-height: 36px !important;
    padding: 0 15px !important;
    box-shadow: none !important;
    width: auto !important;
    white-space: nowrap !important;
    transition: border-color 0.15s ease, background 0.15s ease !important;
}}
[data-testid="stMain"] [class*="st-key-m7_tab_idl_"] button p {{
    color: {tab_idle_text} !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] [class*="st-key-m7_tab_idl_"] button:hover {{
    border-color: #615bf5 !important;
    background: rgba(97, 91, 245, 0.10) !important;
}}
/* Purple-to-Cyan Gradient Deep-Dive Strategy Button */
[data-testid="stMain"] .st-key-m7_gen_strat_btn button,
[data-testid="stMain"] .st-key-m7_gen_strat_btn button:hover,
[data-testid="stMain"] .st-key-m7_gen_strat_btn button:focus {{
    background: linear-gradient(90deg, #625df5 0%, #249ad9 58%, #06b6d4 100%) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 18px !important;
    box-shadow: 0 4px 16px rgba(34, 211, 238, 0.18) !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] .st-key-m7_gen_strat_btn button:hover {{
    filter: brightness(1.06) !important;
}}
[data-testid="stMain"] .st-key-m7_gen_strat_btn button::before {{
    content: "";
    display: inline-block;
    width: 14px;
    height: 14px;
    flex-shrink: 0;
    background-color: rgba(255, 255, 255, 0.94);
    -webkit-mask-image: url("{SPARKLE_ICON_URI}");
    mask-image: url("{SPARKLE_ICON_URI}");
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
}}
[data-testid="stMain"] .st-key-m7_gen_strat_btn button p {{
    color: #ffffff !important;
    font-size: 0.84rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}}
/* Insight Grid Cards */
[data-testid="stMain"] [class*="st-key-m7_card_"] {{
    background-color: {card_bg} !important;
    border: 1px solid {card_border} !important;
    border-radius: 14px !important;
    padding: 22px 24px 20px 24px !important;
    min-height: 204px !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    box-sizing: border-box !important;
    margin-bottom: 18px !important;
    transition: border-color 0.16s ease !important;
}}
[data-testid="stMain"] [class*="st-key-m7_card_"]:hover {{
    border-color: #2f3e66 !important;
}}
[data-testid="stMain"] [class*="st-key-m7_card_"] > [data-testid="stVerticalBlockBorderWrapper"] {{
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
    height: 100% !important;
}}
[data-testid="stMain"] [class*="st-key-m7_card_"] > [data-testid="stVerticalBlock"] {{
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    gap: 10px !important;
}}
.m7-card-content {{
    min-height: 112px;
}}
.m7-badge {{
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    line-height: 1.25;
    padding: 4px 12px;
    border-radius: 999px;
    border: 1px solid transparent;
    margin-bottom: 14px;
}}
.m7-card-title {{
    font-size: 1.02rem;
    font-weight: 700;
    color: {text_primary};
    line-height: 1.32;
    margin-bottom: 7px;
}}
.m7-card-desc {{
    font-size: 0.85rem;
    color: {text_muted};
    line-height: 1.50;
}}
/* Flat Indigo Text-Link Button ("Ask Copilot About This") */
[data-testid="stMain"] [class*="st-key-m7_ask_"] button,
[data-testid="stMain"] [class*="st-key-m7_ask_"] button:hover,
[data-testid="stMain"] [class*="st-key-m7_ask_"] button:focus,
[data-testid="stMain"] [class*="st-key-m7_ask_"] button:active {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    min-height: 22px !important;
    height: auto !important;
    width: auto !important;
    display: inline-flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    outline: none !important;
}}
[data-testid="stMain"] [class*="st-key-m7_ask_"] button p {{
    color: {link_col} !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    margin: 0 !important;
    text-align: left !important;
}}
[data-testid="stMain"] [class*="st-key-m7_ask_"] button:hover p {{
    color: {link_hover} !important;
    text-decoration: underline !important;
}}
/* Optional Deep-Dive Strategy Panel (shown only when button clicked) */
[data-testid="stMain"] .st-key-m7_strat_panel {{
    background: {strategy_bg} !important;
    border: 1px solid rgba(97, 91, 245, 0.38) !important;
    border-radius: 14px !important;
    padding: 18px 22px !important;
    margin: 4px 0 18px 0 !important;
}}
[data-testid="stMain"] .st-key-m7_strat_panel > [data-testid="stVerticalBlockBorderWrapper"] {{
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}}
.m7-st-p {{
    font-size: 0.9rem;
    color: {text_primary};
    line-height: 1.55;
    margin-bottom: 8px;
}}
.m7-st-li {{
    font-size: 0.86rem;
    color: {text_muted};
    line-height: 1.52;
    margin: 4px 0 4px 4px;
}}
[data-testid="stMain"] .st-key-m7_close_strat button {{
    background: transparent !important;
    border: 1px solid {tab_idle_border} !important;
    color: {text_muted} !important;
    border-radius: 8px !important;
    height: 30px !important;
    min-height: 30px !important;
    padding: 0 10px !important;
}}
[data-testid="stMain"] .st-key-m7_close_strat button p {{
    font-size: 0.78rem !important;
    color: {text_muted} !important;
    margin: 0 !important;
}}
</style>
""", unsafe_allow_html=True)

    # ---------------- ROW 1: FILTER PILLS (LEFT) + GRADIENT GEMINI BUTTON (RIGHT) ----------------
    top_l, top_gap, top_r = st.columns([6.3, 0.55, 3.15], vertical_alignment="center")

    with top_l:
        with st.container(key="m7_tabs_row", border=False):
            tab_cols = st.columns(len(FILTER_TABS), gap="small")
            for t_idx, tab_name in enumerate(FILTER_TABS):
                is_act = active_tab == tab_name
                wrap_key = f"m7_tab_{'act' if is_act else 'idl'}_{t_idx}"
                with tab_cols[t_idx]:
                    with st.container(key=wrap_key, border=False):
                        if st.button(tab_name, key=f"m7_tbtn_{t_idx}"):
                            st.session_state["m7_active_tab"] = tab_name
                            st.rerun()

    with top_r:
        with st.container(key="m7_gen_strat_btn", border=False):
            if st.button("Generate Deep-Dive Strategy (Gemini AI)", key="m7_gen_click", use_container_width=True):
                with st.spinner("Generating deep-dive strategy..."):
                    strat_txt, warn_txt = _generate_gemini_strategy(bundle, kb, add_log)
                st.session_state["m7_strategy_text"] = strat_txt
                st.session_state["m7_strategy_warn"] = warn_txt
                st.session_state["m7_strategy_open"] = True
                st.session_state["m7_exec_brief"] = strat_txt
                st.rerun()

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # ---------------- OPTIONAL DEEP-DIVE STRATEGY PANEL ----------------
    if st.session_state.get("m7_strategy_open") and st.session_state.get("m7_strategy_text"):
        with st.container(key="m7_strat_panel", border=True):
            sh_l, sh_r = st.columns([5.2, 0.65], vertical_alignment="center")
            with sh_l:
                st.markdown(
                    f'<div style="font-size:0.95rem;font-weight:700;color:#22d3ee;">Deep-Dive Strategy Brief</div>',
                    unsafe_allow_html=True,
                )
            with sh_r:
                with st.container(key="m7_close_strat", border=False):
                    if st.button("Close", key="m7_close_strat_btn", use_container_width=True):
                        st.session_state["m7_strategy_open"] = False
                        st.rerun()
            if st.session_state.get("m7_strategy_warn"):
                st.caption(f"Note: {st.session_state['m7_strategy_warn']}")
            st.markdown(_md_to_safe_html(st.session_state["m7_strategy_text"]), unsafe_allow_html=True)

    # ---------------- ROW 2+: 3-COLUMN INSIGHT CARDS GRID ----------------
    visible_cards = (
        bundle["insights"]
        if active_tab == "All"
        else [c for c in bundle["insights"] if c["category"] == active_tab]
    )

    if not visible_cards:
        st.info("No insight cards available in this category for the current dataset.")
    else:
        for row_start in range(0, len(visible_cards), 3):
            row_items = visible_cards[row_start: row_start + 3]
            grid_cols = st.columns(3, gap="medium")
            for c_idx in range(3):
                if c_idx >= len(row_items):
                    continue
                item = row_items[c_idx]
                cat = item["category"]
                fg, bg, bdr = CATEGORY_STYLES.get(cat, CATEGORY_STYLES["Recommendations"])
                card_idx = row_start + c_idx

                with grid_cols[c_idx]:
                    with st.container(key=f"m7_card_{card_idx}", border=True):
                        st.markdown(
                            f'<div class="m7-card-content">'
                            f'<div class="m7-badge" style="color:{fg};background:{bg};border-color:{bdr};">'
                            f'{html.escape(cat)}'
                            f'</div>'
                            f'<div class="m7-card-title">{html.escape(item["title"])}</div>'
                            f'<div class="m7-card-desc">{html.escape(item["detail"])}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        with st.container(key=f"m7_ask_{card_idx}", border=False):
                            if st.button("Ask Copilot About This", key=f"m7_ask_btn_{item['id']}_{active_tab}"):
                                st.session_state["cb_pending_prompt"] = item["copilot_prompt"]
                                if callable(add_log):
                                    add_log("INSIGHTS", f"Sent insight {item['id']} to AI Chatbot")
                                redirected = False
                                for nav_key in ("nav_page", "active_page", "current_page", "selected_page", "page"):
                                    cur_v = st.session_state.get(nav_key)
                                    if isinstance(cur_v, str) and "insight" in cur_v.lower():
                                        st.session_state[nav_key] = "AI Chatbot"
                                        redirected = True
                                        break
                                if redirected:
                                    st.rerun()
                                else:
                                    st.toast("Prompt queued! Open AI Chatbot (M3/6) from the sidebar.", icon="\u2705")

    # ---------------- COMPACT FOOTER (Matches Screenshot Bottom Line) ----------------
    st.markdown("<div style='min-height:110px;'></div>", unsafe_allow_html=True)
    is_demo = "demo" in dataset_name.lower()
    mode_tag = "Demo Mode" if is_demo else "Live Mode"
    mode_desc = (
        "Sample retail dataset preloaded (with simulated cost column for profit demo). "
        "ML calculations &amp; RAG retrieval run live in-browser; Python/FastAPI/PostgreSQL backend is simulated for this demo."
        if is_demo
        else f"Live dataset ({html.escape(dataset_name)}, {len(df_clean):,} rows) analyzed in Python with live RAG &amp; Gemini integration."
    )
    st.markdown(
        f'<div style="border-top:1px solid {footer_border};padding-top:14px;display:flex;justify-content:space-between;align-items:center;font-size:0.79rem;color:{text_muted};flex-wrap:wrap;gap:10px;">'
        f'<div style="max-width:78%;"><span style="color:#818cf8;font-weight:700;">{mode_tag}</span> &mdash; {mode_desc}</div>'
        f'<div style="white-space:nowrap;">NEXUS AI v1.0 &bull; LLM + RAG + ML</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# Convenience aliases for app.py imports
render_insights = render_ai_insights
render_insights_page = render_ai_insights
