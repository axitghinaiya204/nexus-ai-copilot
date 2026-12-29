from __future__ import annotations

import csv
import html
import io
import math
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

from modules.analytics import get_currency_info

try:
    from modules.chatbot import _call_gemini_resilient, _get_gemini_config
    HAS_CHATBOT_LLM = True
except ImportError:
    HAS_CHATBOT_LLM = False


REPORT_TYPES = [
    "Monthly Performance Report",
    "Sales Summary",
    "ML Forecast & Risk Report",
    "Full Executive Briefing",
]

SYMBOL_TO_CODE = {
    "\u20b9": "INR",
    "$": "USD",
    "\u20ac": "EUR",
    "\u00a3": "GBP",
    "\u00a5": "JPY",
}


# ---------------------------------------------------------------------------
# 1. Safe Formatting & Schema Resolution Helpers
# ---------------------------------------------------------------------------
def _safe_float(val, default: float = 0.0) -> float:
    try:
        num = float(val)
        return default if (math.isnan(num) or math.isinf(num)) else num
    except (TypeError, ValueError):
        return default


def _currency_code(symbol: str) -> str:
    clean = (symbol or "").strip()
    if clean in SYMBOL_TO_CODE:
        return SYMBOL_TO_CODE[clean]
    if clean.isalpha() and 2 <= len(clean) <= 4:
        return clean.upper()
    return clean or "USD"


def _fmt_money_full(val: float, symbol: str) -> str:
    v = _safe_float(val, 0.0)
    sign = "-" if v < 0 else ""
    return f"{sign}{symbol}{abs(v):,.0f}"


def _fmt_money_compact(val: float, symbol: str) -> str:
    """Compact notation: INR uses Cr/L/K (e.g. ₹2.17Cr, ₹91.34L); others use B/M/K."""
    v = _safe_float(val, 0.0)
    sign = "-" if v < 0 else ""
    av = abs(v)
    if _currency_code(symbol) == "INR":
        if av >= 1e7:
            return f"{sign}{symbol}{av / 1e7:.2f}Cr"
        if av >= 1e5:
            return f"{sign}{symbol}{av / 1e5:.2f}L"
        if av >= 1e3:
            return f"{sign}{symbol}{av / 1e3:.1f}K"
        return f"{sign}{symbol}{av:,.0f}"
    if av >= 1e9:
        return f"{sign}{symbol}{av / 1e9:.2f}B"
    if av >= 1e6:
        return f"{sign}{symbol}{av / 1e6:.2f}M"
    if av >= 1e3:
        return f"{sign}{symbol}{av / 1e3:.1f}K"
    return f"{sign}{symbol}{av:,.0f}"


def _pdf_safe(val) -> str:
    """Convert Unicode symbols unsupported by standard Helvetica into clean ASCII."""
    txt = str(val if val is not None else "")
    replacements = {
        "\u20b9": "INR ",
        "\u20ac": "EUR ",
        "\u00a3": "GBP ",
        "\u00a5": "JPY ",
        "\u2022": "-",
        "\u2014": "-",
        "\u2013": "-",
        "\u2192": "->",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00b2": "2",
    }
    for old, new in replacements.items():
        txt = txt.replace(old, new)
    cleaned = txt.encode("latin-1", errors="ignore").decode("latin-1")
    return html.escape(cleaned)


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (name or "report").strip().lower()).strip("_")
    return s[:48] or "report"


def _find_col(cols: list[str], aliases: tuple[str, ...]) -> str | None:
    norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in cols}
    for alias in aliases:
        k = re.sub(r"[^a-z0-9]", "", alias.lower())
        if k in norm:
            return norm[k]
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


# ---------------------------------------------------------------------------
# 2. Live Data Snapshot Builder (Dataset + M5 ML Evaluation + M7 Insights)
# ---------------------------------------------------------------------------
def _collect_snapshot(
    df_clean: pd.DataFrame,
    col_map: dict,
    dataset_name: str,
    ml_forecast: dict | None,
    m7_bundle: dict | None,
    symbol: str,
    rate: float,
) -> dict:
    roles = _resolve_roles(df_clean, col_map)
    curr_code = _currency_code(symbol)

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

    # Months count & monthly summary
    months_count = 0
    monthly_rows: list[dict] = []
    peak_month_label = "N/A"
    peak_month_val = 0.0
    if dt_s is not None and dt_s.notna().any():
        valid = dt_s.notna()
        periods = dt_s[valid].dt.to_period("M").astype(str)
        months_count = int(periods.nunique())
        if rev_s is not None:
            m_dict: dict[str, pd.Series] = {"Period": periods, "_rev": rev_s[valid]}
            agg_spec: dict[str, tuple[str, str]] = {"Revenue": ("_rev", "sum")}
            if prof_s is not None:
                m_dict["_prof"] = prof_s[valid]
                agg_spec["Profit"] = ("_prof", "sum")
            if roles.get("invoice"):
                m_dict["_inv"] = df_clean.loc[valid, roles["invoice"]]
                agg_spec["Orders"] = ("_inv", "nunique")
            mdf = (
                pd.DataFrame(m_dict)
                .groupby("Period", as_index=False)
                .agg(**agg_spec)
                .sort_values("Period")
                .reset_index(drop=True)
            )
            prev_r = mdf["Revenue"].shift(1)
            mdf["MoM_Pct"] = np.where(
                prev_r.abs() > 0, ((mdf["Revenue"] - prev_r) / prev_r.abs()) * 100.0, np.nan
            )
            if not mdf.empty:
                p_row = mdf.loc[mdf["Revenue"].idxmax()]
                peak_month_label = str(p_row["Period"])
                peak_month_val = _safe_float(p_row["Revenue"])
            for _, r in mdf.iterrows():
                rv = _safe_float(r["Revenue"])
                pv = _safe_float(r["Profit"]) if "Profit" in mdf.columns else None
                mom_v = _safe_float(r["MoM_Pct"], float("nan"))
                monthly_rows.append({
                    "Period": str(r["Period"]),
                    "Revenue": rv,
                    "Profit": pv,
                    "Margin_Pct": (pv / rv * 100.0) if (pv is not None and abs(rv) > 0) else None,
                    "Orders": int(r["Orders"]) if "Orders" in mdf.columns else None,
                    "MoM_Pct": None if math.isnan(mom_v) else mom_v,
                })

    # Top products summary
    top_products: list[dict] = []
    if roles.get("product") and rev_s is not None:
        p_dict: dict[str, pd.Series] = {
            "Product": df_clean[roles["product"]].astype(str).str.strip(),
            "_rev": rev_s,
        }
        p_agg: dict[str, tuple[str, str]] = {"Revenue": ("_rev", "sum")}
        if prof_s is not None:
            p_dict["_prof"] = prof_s
            p_agg["Profit"] = ("_prof", "sum")
        if qty_s is not None:
            p_dict["_qty"] = qty_s
            p_agg["Units"] = ("_qty", "sum")
        pdf = (
            pd.DataFrame(p_dict)
            .groupby("Product", as_index=False)
            .agg(**p_agg)
        )
        pdf = pdf[pdf["Product"].str.len() > 0].sort_values("Revenue", ascending=False).head(10)
        for _, r in pdf.iterrows():
            rv = _safe_float(r["Revenue"])
            pv = _safe_float(r["Profit"]) if "Profit" in pdf.columns else None
            uv = int(round(_safe_float(r["Units"]))) if "Units" in pdf.columns else None
            top_products.append({
                "Product": str(r["Product"]),
                "Revenue": rv,
                "Share_Pct": (rv / total_rev * 100.0) if abs(total_rev) > 0 else 0.0,
                "Profit": pv,
                "Margin_Pct": (pv / rv * 100.0) if (pv is not None and abs(rv) > 0) else None,
                "Units": uv,
            })

    # ML Evaluation Models Table (from M5)
    ml_models: list[dict] = []
    best_model_name = ""
    best_r2_num = float("nan")
    best_mape_num = float("nan")
    best_fc_val = float("nan")
    ml_target = "Revenue"
    ml_horizon_steps = 1
    ml_horizon_label = "Next Month"
    demand_rows: list[dict] = []

    if isinstance(ml_forecast, dict) and "raw" in ml_forecast:
        raw = ml_forecast["raw"]
        best_model_name = str(raw.get("best_model", ""))
        ml_target = str(ml_forecast.get("target", "Revenue"))
        ml_horizon_steps = int(raw.get("horizon_months", 1))
        ml_horizon_label = str(ml_forecast.get("horizon_label", "Next Month"))
        models_dict = raw.get("models", {})
        mult = 1.0 if ml_target == "Orders" else rate

        if isinstance(models_dict, dict):
            for m_name, m_obj in models_dict.items():
                if not isinstance(m_obj, dict):
                    continue
                metrics = m_obj.get("metrics", {}) or {}
                rmse_raw = _safe_float(metrics.get("rmse"), float("nan"))
                rmse_val = rmse_raw * mult if not math.isnan(rmse_raw) else float("nan")
                mape_val = _safe_float(metrics.get("mape"), float("nan"))
                r2_val = _safe_float(metrics.get("r2"), float("nan"))
                fc_list = m_obj.get("forecast", [0.0])
                fc_arr = np.asarray(fc_list if len(fc_list) else [0.0], dtype=float) * mult
                fc_val = float(np.sum(fc_arr[:ml_horizon_steps])) if ml_horizon_steps > 1 else float(fc_arr[0])

                is_best = str(m_name) == best_model_name
                ml_models.append({
                    "Model": str(m_name),
                    "RMSE": rmse_val,
                    "MAPE": mape_val,
                    "R2": r2_val,
                    "Forecast": fc_val,
                    "Is_Best": is_best,
                })

            # Sort with winning model first, then lowest RMSE
            ml_models.sort(
                key=lambda x: (
                    0 if x["Is_Best"] else 1,
                    float("inf") if math.isnan(x["RMSE"]) else x["RMSE"],
                )
            )
            if ml_models:
                top_m = ml_models[0]
                if not best_model_name:
                    best_model_name = top_m["Model"]
                best_r2_num = top_m["R2"]
                best_mape_num = top_m["MAPE"]
                best_fc_val = top_m["Forecast"]

        ddf = ml_forecast.get("demand_df")
        if isinstance(ddf, pd.DataFrame) and not ddf.empty and "Product" in ddf.columns:
            for _, row in ddf.head(8).iterrows():
                demand_rows.append({
                    "Product": str(row.get("Product", "")),
                    "StockRisk": str(row.get("StockRisk", "Stable")),
                    "Trend": str(row.get("Trend", row.get("Growth", "-"))),
                })

    # Subtitle formatted identically to reference screenshot
    if months_count > 0:
        m_word = "month" if months_count == 1 else "months"
        subtitle = f"Dataset: {dataset_name} \u2022 {months_count} {m_word} \u2022 Currency: {curr_code}"
    else:
        subtitle = f"Dataset: {dataset_name} \u2022 {len(df_clean):,} rows \u2022 Currency: {curr_code}"

    # Horizon label for 4th KPI card
    if ml_horizon_steps == 1:
        fc_kpi_label = "NEXT 30D FORECAST"
    else:
        fc_kpi_label = f"NEXT {ml_horizon_steps * 30}D FORECAST"

    insights_list = list(m7_bundle.get("insights", [])) if isinstance(m7_bundle, dict) else []

    return {
        "generated_date": datetime.now().strftime("%Y-%m-%d"),
        "generated_ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_name": dataset_name,
        "subtitle": subtitle,
        "symbol": symbol,
        "currency_code": curr_code,
        "months_count": months_count,
        "rows": int(len(df_clean)),
        "total_rev": total_rev,
        "total_prof": total_prof,
        "margin_pct": margin_pct,
        "total_orders": total_orders,
        "aov": aov,
        "peak_month_label": peak_month_label,
        "peak_month_val": peak_month_val,
        "has_profit": total_prof is not None,
        "has_ml": bool(ml_models),
        "ml_target": ml_target,
        "ml_horizon_steps": ml_horizon_steps,
        "ml_horizon_label": ml_horizon_label,
        "fc_kpi_label": fc_kpi_label,
        "best_model_name": best_model_name,
        "best_r2": best_r2_num,
        "best_mape": best_mape_num,
        "best_fc": best_fc_val,
        "ml_models": ml_models,
        "demand_rows": demand_rows,
        "monthly_rows": monthly_rows,
        "top_products": top_products,
        "insights": insights_list,
    }


def _build_local_summary(snap: dict, report_type: str) -> str:
    sym = snap["symbol"]
    rev_txt = _fmt_money_full(snap["total_rev"], sym)
    ord_txt = f"{snap['total_orders']:,}"

    if report_type == "Monthly Performance Report" and snap["monthly_rows"]:
        last_m = snap["monthly_rows"][-1]
        mom_txt = f" ({last_m['MoM_Pct']:+.1f}% MoM)" if last_m.get("MoM_Pct") is not None else ""
        return (
            f"Across {snap['months_count']} active months, NEXUS AI recorded {rev_txt} in total revenue "
            f"and {ord_txt} orders. Peak month was {snap['peak_month_label']} "
            f"({_fmt_money_full(snap['peak_month_val'], sym)}), and the latest month {last_m['Period']} "
            f"closed at {_fmt_money_full(last_m['Revenue'], sym)}{mom_txt}."
        )

    if report_type == "Sales Summary" and snap["top_products"]:
        tp = snap["top_products"][0]
        prof_part = (
            f" and {_fmt_money_full(snap['total_prof'], sym)} in total profit ({snap['margin_pct']:.1f}% margin)"
            if (snap["total_prof"] is not None and snap["margin_pct"] is not None)
            else ""
        )
        return (
            f"Across the active dataset, NEXUS AI generated {rev_txt} in revenue{prof_part} "
            f"across {ord_txt} orders (AOV {_fmt_money_full(snap['aov'], sym)}). "
            f"Top-selling SKU '{tp['Product']}' contributed {_fmt_money_full(tp['Revenue'], sym)} "
            f"({tp['Share_Pct']:.1f}% share)."
        )

    # Full Executive Briefing & ML Forecast & Risk Report (matches reference sentence structure)
    if snap["has_ml"]:
        r2_s = f"{snap['best_r2']:.3f}" if not math.isnan(snap["best_r2"]) else "N/A"
        mape_s = f"{snap['best_mape']:.1f}%" if not math.isnan(snap["best_mape"]) else "N/A"
        fc_txt = (
            f"{int(round(snap['best_fc'])):,} orders"
            if snap["ml_target"] == "Orders"
            else _fmt_money_full(snap["best_fc"], sym)
        )
        if report_type == "ML Forecast & Risk Report":
            surging_cnt = sum(
                1 for d in snap["demand_rows"] if d.get("StockRisk") in ("High Demand", "New Trend")
            )
            return (
                f"Evaluated {len(snap['ml_models'])} forecasting models on {snap['dataset_name']}. "
                f"The winning model ({snap['best_model_name']}, R\u00b2={r2_s}, MAPE={mape_s}) "
                f"projects {fc_txt} for {snap['ml_horizon_label']}, with {surging_cnt} SKU(s) "
                "flagged for elevated stockout risk."
            )
        return (
            f"Across the active dataset, NEXUS AI recorded {rev_txt} in revenue and {ord_txt} orders. "
            f"The best-performing forecasting model ({snap['best_model_name']}, R\u00b2={r2_s}) "
            f"projects {fc_txt} for the next period."
        )

    prof_clause = (
        f" and {_fmt_money_full(snap['total_prof'], sym)} in profit"
        if snap["total_prof"] is not None
        else ""
    )
    return (
        f"Across the active dataset, NEXUS AI recorded {rev_txt} in revenue{prof_clause} "
        f"and {ord_txt} orders. Run Future Predictions (M5) to populate model evaluation metrics "
        "and next-period revenue forecasts in this briefing."
    )


def _generate_gemini_summary(snap: dict, report_type: str, add_log) -> tuple[str, str | None]:
    fallback = _build_local_summary(snap, report_type)
    if not HAS_CHATBOT_LLM:
        return fallback, "Gemini helper unavailable — showing local executive summary."
    api_key, env_model = _get_gemini_config()
    if not api_key:
        return fallback, "GEMINI_API_KEY not found in .env — showing local executive summary."

    sym = snap["symbol"]
    facts = [
        f"Report Type: {report_type}",
        f"Dataset: {snap['dataset_name']} | Rows: {snap['rows']:,} | Currency: {snap['currency_code']}",
        f"Total Revenue: {_fmt_money_full(snap['total_rev'], sym)} | Total Orders: {snap['total_orders']:,} | AOV: {_fmt_money_full(snap['aov'], sym)}",
    ]
    if snap["total_prof"] is not None:
        m_txt = f" ({snap['margin_pct']:.1f}% margin)" if snap["margin_pct"] is not None else ""
        facts.append(f"Total Profit: {_fmt_money_full(snap['total_prof'], sym)}{m_txt}")
    if snap["has_ml"]:
        r2_s = f"{snap['best_r2']:.3f}" if not math.isnan(snap["best_r2"]) else "N/A"
        mape_s = f"{snap['best_mape']:.1f}%" if not math.isnan(snap["best_mape"]) else "N/A"
        fc_txt = (
            f"{int(round(snap['best_fc'])):,} orders"
            if snap["ml_target"] == "Orders"
            else _fmt_money_full(snap["best_fc"], sym)
        )
        facts.append(
            f"Best ML Model: {snap['best_model_name']} | R2={r2_s} | MAPE={mape_s} | Forecast ({snap['ml_horizon_label']}): {fc_txt}"
        )
    if snap["top_products"]:
        tp0 = snap["top_products"][0]
        facts.append(f"Top Product: {tp0['Product']} ({_fmt_money_full(tp0['Revenue'], sym)}, {tp0['Share_Pct']:.1f}% share)")
    if snap["monthly_rows"]:
        lm = snap["monthly_rows"][-1]
        facts.append(f"Peak Month: {snap['peak_month_label']} ({_fmt_money_full(snap['peak_month_val'], sym)}) | Latest Month: {lm['Period']} ({_fmt_money_full(lm['Revenue'], sym)})")

    sys_prompt = (
        "You are an executive analyst for NEXUS AI. Write ONE crisp, board-ready Executive Summary "
        "paragraph (2 to 3 sentences, 45 to 75 words) STRICTLY from the verified metrics provided. "
        "Do NOT invent any numbers, do NOT use bullet points, headings, or markdown asterisks."
    )
    log_fn = add_log if callable(add_log) else (lambda *a, **k: None)
    reply, err, resolved_m, ok = _call_gemini_resilient(
        api_key=api_key,
        preferred_model=st.session_state.get("cb_model_choice", env_model),
        system_text=sys_prompt,
        contents=[{"role": "user", "parts": [{"text": "\n".join(facts)}]}],
        temperature=0.2,
        max_tokens=450,
        timeout=16,
        add_log=log_fn,
        json_mode=False,
    )
    if ok and reply:
        clean_reply = re.sub(r"\*+", "", reply).strip()
        log_fn("REPORTS", f"Generated AI Executive Summary via {resolved_m}")
        return clean_reply, None
    return fallback, f"{err} (Showing local executive summary.)"


# ---------------------------------------------------------------------------
# 3. View Builders (KPIs + Section Tables shared across UI, HTML, CSV, PDF)
# ---------------------------------------------------------------------------
def _get_kpi_items(snap: dict, report_type: str) -> list[tuple[str, str, bool]]:
    """Returns 4 tuples of (LABEL, VALUE, IS_CYAN_HIGHLIGHT)."""
    sym = snap["symbol"]
    rev_c = _fmt_money_compact(snap["total_rev"], sym)
    prof_c = _fmt_money_compact(snap["total_prof"], sym) if snap["total_prof"] is not None else "N/A"
    ord_c = f"{snap['total_orders']:,}"
    aov_c = _fmt_money_compact(snap["aov"], sym)

    if snap["has_ml"]:
        fc_c = (
            f"{int(round(snap['best_fc'])):,}"
            if snap["ml_target"] == "Orders"
            else _fmt_money_compact(snap["best_fc"], sym)
        )
    else:
        fc_c = "Run M5"

    if report_type == "Monthly Performance Report":
        peak_c = _fmt_money_compact(snap["peak_month_val"], sym) if snap["monthly_rows"] else "N/A"
        return [
            ("TOTAL REVENUE", rev_c, False),
            ("TOTAL PROFIT", prof_c, False),
            ("TOTAL ORDERS", ord_c, False),
            (f"PEAK ({snap['peak_month_label']})", peak_c, True),
        ]

    if report_type == "Sales Summary":
        return [
            ("TOTAL REVENUE", rev_c, False),
            ("TOTAL PROFIT", prof_c, False),
            ("TOTAL ORDERS", ord_c, False),
            ("AVG ORDER VALUE", aov_c, True),
        ]

    if report_type == "ML Forecast & Risk Report":
        mape_c = f"{snap['best_mape']:.1f}%" if (snap["has_ml"] and not math.isnan(snap["best_mape"])) else "N/A"
        r2_c = f"{snap['best_r2']:.3f}" if (snap["has_ml"] and not math.isnan(snap["best_r2"])) else "N/A"
        risk_cnt = sum(1 for d in snap["demand_rows"] if d.get("StockRisk") in ("High Demand", "New Trend"))
        return [
            (snap["fc_kpi_label"], fc_c, True),
            ("BEST MODEL MAPE", mape_c, False),
            ("BEST MODEL R\u00b2", r2_c, False),
            ("HIGH-DEMAND SKUS", f"{risk_cnt:,}", False),
        ]

    # Full Executive Briefing — exact 4 KPIs from reference screenshot
    return [
        ("TOTAL REVENUE", rev_c, False),
        ("TOTAL PROFIT", prof_c, False),
        ("TOTAL ORDERS", ord_c, False),
        (snap["fc_kpi_label"], fc_c, True),
    ]


def _get_table_sections(snap: dict, report_type: str) -> list[dict]:
    """Build ordered section tables matching the selected report type."""
    sym = snap["symbol"]
    is_orders = snap["ml_target"] == "Orders"
    sections: list[dict] = []

    def _ml_section() -> dict:
        rows = []
        for m in snap["ml_models"]:
            if math.isnan(m["RMSE"]):
                rmse_s = "N/A"
            elif is_orders:
                rmse_s = f"{m['RMSE']:,.1f}"
            else:
                rmse_s = f"{sym}{m['RMSE']:,.0f}"
            mape_s = "N/A" if math.isnan(m["MAPE"]) else f"{m['MAPE']:.1f}%"
            r2_s = "N/A" if math.isnan(m["R2"]) else f"{m['R2']:.3f}"
            fc_s = f"{int(round(m['Forecast'])):,}" if is_orders else f"{sym}{m['Forecast']:,.0f}"
            rows.append([m["Model"], rmse_s, mape_s, r2_s, fc_s])
        return {
            "heading": "ML MODEL EVALUATION SUMMARY",
            "headers": ["Model", "RMSE", "MAPE", "R\u00b2", "Forecast"],
            "rows": rows,
            "bold_cols": {0, 4},
            "empty_msg": "Run Future Predictions (M5) to populate the ML model evaluation table.",
        }

    def _monthly_section() -> dict:
        headers = ["Period", "Revenue"]
        if snap["has_profit"]:
            headers += ["Profit", "Margin %"]
        headers.append("MoM %")
        rows = []
        for r in snap["monthly_rows"][-18:]:
            row = [r["Period"], _fmt_money_full(r["Revenue"], sym)]
            if snap["has_profit"]:
                p_txt = _fmt_money_full(r["Profit"], sym) if r.get("Profit") is not None else "N/A"
                m_txt = f"{r['Margin_Pct']:.1f}%" if r.get("Margin_Pct") is not None else "N/A"
                row += [p_txt, m_txt]
            row.append("N/A" if r.get("MoM_Pct") is None else f"{r['MoM_Pct']:+.1f}%")
            rows.append(row)
        return {
            "heading": "MONTHLY PERFORMANCE SUMMARY",
            "headers": headers,
            "rows": rows,
            "bold_cols": {0, 1},
            "empty_msg": "No date-indexed monthly records found in the active dataset.",
        }

    def _products_section() -> dict:
        headers = ["Product", "Revenue", "Share %"]
        if snap["has_profit"]:
            headers += ["Profit", "Margin %"]
        else:
            headers.append("Units")
        rows = []
        for p in snap["top_products"]:
            row = [p["Product"], _fmt_money_full(p["Revenue"], sym), f"{p['Share_Pct']:.1f}%"]
            if snap["has_profit"]:
                p_txt = _fmt_money_full(p["Profit"], sym) if p.get("Profit") is not None else "N/A"
                m_txt = f"{p['Margin_Pct']:.1f}%" if p.get("Margin_Pct") is not None else "N/A"
                row += [p_txt, m_txt]
            else:
                row.append(f"{p['Units']:,}" if p.get("Units") is not None else "-")
            rows.append(row)
        return {
            "heading": "TOP PRODUCTS SUMMARY",
            "headers": headers,
            "rows": rows,
            "bold_cols": {0, 1},
            "empty_msg": "No product column found in the active dataset.",
        }

    def _risk_section() -> dict:
        rows = [[d["Product"], d["StockRisk"], d["Trend"]] for d in snap["demand_rows"]]
        return {
            "heading": "SKU DEMAND & STOCK RISK TRACKER",
            "headers": ["Product", "Stock Risk", "Trend"],
            "rows": rows,
            "bold_cols": {0},
            "empty_msg": "No SKU demand tracker rows available from M5 yet.",
        }

    if report_type == "Monthly Performance Report":
        sections.append(_monthly_section())
    elif report_type == "Sales Summary":
        sections.append(_products_section())
    elif report_type == "ML Forecast & Risk Report":
        sections.append(_ml_section())
        if snap["demand_rows"]:
            sections.append(_risk_section())
    else:
        # Full Executive Briefing matches the exact clean reference screenshot
        sections.append(_ml_section())

    return sections


def _render_report_card_html(
    snap: dict,
    report_type: str,
    summary_text: str,
    is_dark: bool,
) -> str:
    card_bg = "#0c1220" if is_dark else "#ffffff"
    card_bdr = "#1c2742" if is_dark else "#e2e8f0"
    kpi_bg = "#0f1628" if is_dark else "#f8fafc"
    kpi_bdr = "#1d2a45" if is_dark else "#e2e8f0"
    title_col = "#f8fafc" if is_dark else "#0f172a"
    sub_col = "#7e8fa9" if is_dark else "#64748b"
    sec_col = "#7c85ff" if is_dark else "#4f46e5"
    body_col = "#d8e2f0" if is_dark else "#1e293b"
    th_col = "#7e8fa9" if is_dark else "#64748b"
    td_col = "#cbd5e1" if is_dark else "#334155"
    td_bold = "#f1f5f9" if is_dark else "#0f172a"
    div_col = "#1a2540" if is_dark else "#e2e8f0"
    cyan_col = "#22d3ee" if is_dark else "#0891b2"

    kpis = _get_kpi_items(snap, report_type)
    kpi_parts: list[str] = []
    for lbl, val, is_cyan in kpis:
        val_color = cyan_col if is_cyan else title_col
        kpi_parts.append(
            f'<div class="m8-kpi-card" style="background:{kpi_bg};border:1px solid {kpi_bdr};">'
            f'<div class="m8-kpi-lbl" style="color:{sub_col};">{html.escape(lbl)}</div>'
            f'<div class="m8-kpi-val" style="color:{val_color};">{html.escape(val)}</div>'
            f'</div>'
        )

    sec_blocks: list[str] = []
    for sec in _get_table_sections(snap, report_type):
        if sec["rows"]:
            th_parts = []
            for idx_h, h_txt in enumerate(sec["headers"]):
                w_css = "width:44%;" if idx_h == 0 else ""
                th_parts.append(
                    f'<th style="color:{th_col};border-bottom:1px solid {div_col};{w_css}">'
                    f'{html.escape(h_txt)}</th>'
                )
            tr_parts = []
            for row in sec["rows"]:
                tds = []
                for idx_c, cell_v in enumerate(row):
                    is_b = idx_c in sec["bold_cols"]
                    c_col = td_bold if is_b else td_col
                    fw = "700" if is_b else "500"
                    tds.append(
                        f'<td style="color:{c_col};font-weight:{fw};border-bottom:1px solid {div_col};">'
                        f'{html.escape(str(cell_v))}</td>'
                    )
                tr_parts.append(f'<tr>{"".join(tds)}</tr>')
            tbl_html = (
                '<table class="m8-doc-tbl">'
                f'<thead><tr>{"".join(th_parts)}</tr></thead>'
                f'<tbody>{"".join(tr_parts)}</tbody>'
                '</table>'
            )
        else:
            tbl_html = f'<div class="m8-empty" style="color:{sub_col};">{html.escape(sec["empty_msg"])}</div>'

        sec_blocks.append(
            '<div class="m8-sec-block">'
            f'<div class="m8-sec-head" style="color:{sec_col};">{html.escape(sec["heading"])}</div>'
            f'{tbl_html}'
            '</div>'
        )

    doc_title = html.escape(f"NEXUS AI \u2014 {report_type}")
    doc_sub = html.escape(snap["subtitle"])
    gen_date = html.escape(snap["generated_date"])
    sum_html = html.escape(summary_text)

    # Zero leading 4-space indentation so Markdown never treats HTML as code block
    return (
        f'<div class="m8-sheet" style="background:{card_bg};border:1px solid {card_bdr};">'
        f'<div class="m8-sheet-head" style="border-bottom:1px solid {div_col};">'
        f'<div class="m8-sheet-head-l">'
        f'<div class="m8-doc-title" style="color:{title_col};">{doc_title}</div>'
        f'<div class="m8-doc-sub" style="color:{sub_col};">{doc_sub}</div>'
        f'</div>'
        f'<div class="m8-sheet-head-r" style="color:{sub_col};">'
        f'<div class="m8-gen-lbl">Generated</div>'
        f'<div class="m8-gen-date">{gen_date}</div>'
        f'</div>'
        f'</div>'
        f'<div class="m8-kpi-grid">{"".join(kpi_parts)}</div>'
        f'<div class="m8-sec-block">'
        f'<div class="m8-sec-head" style="color:{sec_col};">EXECUTIVE SUMMARY</div>'
        f'<div class="m8-summary-txt" style="color:{body_col};">{sum_html}</div>'
        f'</div>'
        f'{"".join(sec_blocks)}'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# 4. Export Builders: CSV, Standalone HTML (optional auto-print), Direct PDF
# ---------------------------------------------------------------------------
def _build_csv_bytes(snap: dict, report_type: str, summary_text: str) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Report", f"NEXUS AI - {report_type}"])
    w.writerow(["Metadata", snap["subtitle"]])
    w.writerow(["Generated", snap["generated_date"]])
    w.writerow(["Executive Summary", summary_text])
    w.writerow([])

    w.writerow(["KPI", "Value"])
    for lbl, val, _ in _get_kpi_items(snap, report_type):
        w.writerow([lbl, val])
    w.writerow([])

    for sec in _get_table_sections(snap, report_type):
        w.writerow([sec["heading"]])
        if sec["rows"]:
            w.writerow(sec["headers"])
            for r in sec["rows"]:
                w.writerow(r)
        w.writerow([])

    # Include top products & monthly summary for Full Executive Briefing CSV export
    if report_type == "Full Executive Briefing":
        if snap["monthly_rows"]:
            w.writerow(["MONTHLY PERFORMANCE"])
            w.writerow(["Period", "Revenue", "Profit", "MoM %"])
            for r in snap["monthly_rows"]:
                w.writerow([r["Period"], round(r["Revenue"], 2), "" if r["Profit"] is None else round(r["Profit"], 2), "" if r["MoM_Pct"] is None else round(r["MoM_Pct"], 1)])
            w.writerow([])
        if snap["top_products"]:
            w.writerow(["TOP PRODUCTS"])
            w.writerow(["Product", "Revenue", "Share %"])
            for p in snap["top_products"]:
                w.writerow([p["Product"], round(p["Revenue"], 2), round(p["Share_Pct"], 1)])
    return buf.getvalue().encode("utf-8-sig")


def _build_html_export(
    snap: dict,
    report_type: str,
    summary_text: str,
    auto_print: bool = False,
) -> str:
    kpis = _get_kpi_items(snap, report_type)
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-l">{html.escape(lbl)}</div>'
        f'<div class="kpi-v{" cyan" if is_c else ""}">{html.escape(val)}</div></div>'
        for lbl, val, is_c in kpis
    )

    sec_html_parts = []
    for sec in _get_table_sections(snap, report_type):
        if sec["rows"]:
            th = "".join(f"<th>{html.escape(h)}</th>" for h in sec["headers"])
            trs = []
            for row in sec["rows"]:
                tds = "".join(
                    f'<td class="{"b" if i in sec["bold_cols"] else ""}">{html.escape(str(c))}</td>'
                    for i, c in enumerate(row)
                )
                trs.append(f"<tr>{tds}</tr>")
            body_tbl = f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"
        else:
            body_tbl = f'<p class="muted">{html.escape(sec["empty_msg"])}</p>'
        sec_html_parts.append(f'<section><h2>{html.escape(sec["heading"])}</h2>{body_tbl}</section>')

    print_script = (
        "<script>window.addEventListener('load',function(){setTimeout(function(){window.print();},300);});</script>"
        if auto_print
        else ""
    )

    css = """
    * { box-sizing: border-box; }
    body { margin: 0; padding: 32px 18px; background: #070b14; color: #e2e8f0;
           font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    .sheet { max-width: 860px; margin: 0 auto; background: #0c1220; border: 1px solid #1c2742;
             border-radius: 14px; padding: 32px 36px; }
    .head { display: flex; justify-content: space-between; align-items: flex-start;
            border-bottom: 1px solid #1a2540; padding-bottom: 18px; margin-bottom: 22px; gap: 16px; }
    h1 { margin: 0 0 6px 0; font-size: 22px; color: #f8fafc; font-weight: 800; }
    .sub { font-size: 13px; color: #7e8fa9; }
    .gen { text-align: right; font-size: 12.5px; color: #7e8fa9; white-space: nowrap; }
    .gen strong { display: block; color: #94a3b8; margin-top: 2px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 26px; }
    .kpi { background: #0f1628; border: 1px solid #1d2a45; border-radius: 10px; padding: 14px 16px; }
    .kpi-l { font-size: 10.5px; font-weight: 700; color: #7e8fa9; letter-spacing: 0.4px; margin-bottom: 7px; }
    .kpi-v { font-size: 20px; font-weight: 800; color: #f8fafc; }
    .kpi-v.cyan { color: #22d3ee; }
    section { margin-top: 22px; }
    h2 { margin: 0 0 10px 0; font-size: 12px; letter-spacing: 0.7px; color: #7c85ff; font-weight: 700; }
    .summ { font-size: 14px; line-height: 1.62; color: #d8e2f0; margin: 0; }
    table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
    th { text-align: left; color: #7e8fa9; font-weight: 600; padding: 9px 6px 10px 0;
         border-bottom: 1px solid #1a2540; }
    td { padding: 11px 6px 11px 0; border-bottom: 1px solid #1a2540; color: #cbd5e1; }
    td.b { color: #f1f5f9; font-weight: 700; }
    .muted { color: #7e8fa9; font-size: 13px; }
    .foot { margin-top: 24px; padding-top: 12px; border-top: 1px solid #1a2540;
            display: flex; justify-content: space-between; font-size: 11.5px; color: #64748b; }
    @media print {
      body { background: #ffffff; color: #0f172a; padding: 0; }
      .sheet { background: #ffffff; border: none; border-radius: 0; padding: 12px; max-width: 100%; }
      .head, th, td, .foot { border-color: #cbd5e1; }
      h1, .kpi-v, td.b { color: #0f172a; }
      .kpi-v.cyan { color: #0e7490; }
      .kpi { background: #f8fafc; border-color: #cbd5e1; }
      .summ, td { color: #1e293b; }
      h2 { color: #4338ca; }
    }
    """

    title_full = f"NEXUS AI \u2014 {report_type}"
    return (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'/>"
        f"<title>{html.escape(title_full)}</title><style>{css}</style></head><body>"
        f"<div class='sheet'>"
        f"<div class='head'><div><h1>{html.escape(title_full)}</h1>"
        f"<div class='sub'>{html.escape(snap['subtitle'])}</div></div>"
        f"<div class='gen'>Generated<strong>{html.escape(snap['generated_date'])}</strong></div></div>"
        f"<div class='kpi-grid'>{kpi_html}</div>"
        f"<section><h2>EXECUTIVE SUMMARY</h2><p class='summ'>{html.escape(summary_text)}</p></section>"
        f"{''.join(sec_html_parts)}"
        f"<div class='foot'><span>NEXUS AI Decision Support Copilot</span>"
        f"<span>NEXUS AI v1.0 &bull; LLM + RAG + ML</span></div>"
        f"</div>{print_script}</body></html>"
    )


def _build_pdf_bytes(snap: dict, report_type: str, summary_text: str) -> bytes | None:
    if not HAS_REPORTLAB:
        return None
    try:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=A4,
            leftMargin=36,
            rightMargin=36,
            topMargin=36,
            bottomMargin=36,
            title=f"NEXUS AI - {report_type}",
        )
        styles = getSampleStyleSheet()
        title_s = ParagraphStyle("T", parent=styles["Heading1"], fontSize=16, textColor=colors.white, spaceAfter=3)
        sub_s = ParagraphStyle("S", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#94a3b8"))
        gen_s = ParagraphStyle("G", parent=styles["Normal"], fontSize=8.2, textColor=colors.HexColor("#cbd5e1"), alignment=2)
        sec_s = ParagraphStyle("SH", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#4f46e5"), fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=6)
        body_s = ParagraphStyle("B", parent=styles["Normal"], fontSize=9.3, leading=14, textColor=colors.HexColor("#1e293b"))
        kpi_l_s = ParagraphStyle("KL", parent=styles["Normal"], fontSize=7.2, textColor=colors.HexColor("#64748b"), fontName="Helvetica-Bold")
        kpi_v_s = ParagraphStyle("KV", parent=styles["Normal"], fontSize=12.5, textColor=colors.HexColor("#0f172a"), fontName="Helvetica-Bold")
        kpi_c_s = ParagraphStyle("KC", parent=styles["Normal"], fontSize=12.5, textColor=colors.HexColor("#0891b2"), fontName="Helvetica-Bold")
        th_s = ParagraphStyle("TH", parent=styles["Normal"], fontSize=8.3, textColor=colors.HexColor("#64748b"), fontName="Helvetica-Bold")
        td_s = ParagraphStyle("TD", parent=styles["Normal"], fontSize=8.3, textColor=colors.HexColor("#334155"))
        td_b_s = ParagraphStyle("TDB", parent=styles["Normal"], fontSize=8.3, textColor=colors.HexColor("#0f172a"), fontName="Helvetica-Bold")

        story = []
        hdr = Table(
            [[
                [Paragraph(_pdf_safe(f"NEXUS AI - {report_type}"), title_s), Paragraph(_pdf_safe(snap["subtitle"]), sub_s)],
                Paragraph(_pdf_safe(f"Generated<br/><b>{snap['generated_date']}</b>"), gen_s),
            ]],
            colWidths=[420, 103],
        )
        hdr.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0c1220")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 16),
            ("RIGHTPADDING", (0, 0), (-1, -1), 16),
            ("TOPPADDING", (0, 0), (-1, -1), 14),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
            ("LINEBELOW", (0, 0), (-1, -1), 2.5, colors.HexColor("#06b6d4")),
        ]))
        story.append(hdr)
        story.append(Spacer(1, 14))

        # 4 KPI Cards Row
        kpis = _get_kpi_items(snap, report_type)
        kpi_cells = []
        for lbl, val, is_c in kpis:
            kpi_cells.append([Paragraph(_pdf_safe(lbl), kpi_l_s), Paragraph(_pdf_safe(val), kpi_c_s if is_c else kpi_v_s)])
        kpi_tbl = Table([kpi_cells], colWidths=[130.75, 130.75, 130.75, 130.75])
        kpi_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
            ("GRID", (0, 0), (-1, -1), 0.7, colors.HexColor("#cbd5e1")),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ]))
        story.append(kpi_tbl)

        story.append(Paragraph("EXECUTIVE SUMMARY", sec_s))
        story.append(Paragraph(_pdf_safe(summary_text), body_s))

        for sec in _get_table_sections(snap, report_type):
            story.append(Paragraph(_pdf_safe(sec["heading"]), sec_s))
            if sec["rows"]:
                n_cols = len(sec["headers"])
                first_w = 225.0
                rem_w = (523.0 - first_w) / max(n_cols - 1, 1)
                widths = [first_w] + [rem_w] * (n_cols - 1)
                tdata = [[Paragraph(_pdf_safe(h), th_s) for h in sec["headers"]]]
                for row in sec["rows"]:
                    tdata.append([
                        Paragraph(_pdf_safe(c), td_b_s if i in sec["bold_cols"] else td_s)
                        for i, c in enumerate(row)
                    ])
                tbl = Table(tdata, colWidths=widths, repeatRows=1)
                tbl.setStyle(TableStyle([
                    ("LINEBELOW", (0, 0), (-1, 0), 0.9, colors.HexColor("#cbd5e1")),
                    ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]))
                story.append(tbl)
            else:
                story.append(Paragraph(_pdf_safe(sec["empty_msg"]), body_s))

        doc.build(story)
        return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 5. Main Page Renderer — Reports (M8)
# ---------------------------------------------------------------------------
def render_reports(add_log=None):
    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    bar_bg = "#0b1120" if is_dark else "#ffffff"
    bar_bdr = "#1c2742" if is_dark else "#e2e8f0"
    sel_bg = "#090f1d" if is_dark else "#f8fafc"
    sel_bdr = "#24324e" if is_dark else "#cbd5e1"
    sel_txt = "#f1f5f9" if is_dark else "#0f172a"
    out_btn_bg = "#0f172a" if is_dark else "#f8fafc"
    out_btn_bdr = "#26334f" if is_dark else "#cbd5e1"
    out_btn_txt = "#f1f5f9" if is_dark else "#0f172a"
    footer_bdr = "#1b2540" if is_dark else "#e2e8f0"
    text_muted = "#8493b0" if is_dark else "#64748b"

    if "df_clean" not in st.session_state or st.session_state.df_clean.empty:
        st.warning("Please load and clean a dataset in **Data Management (M1)** before opening **Reports (M8)**.")
        return

    df_clean = st.session_state.df_clean
    col_map = st.session_state.get("col_map", {})
    dataset_name = st.session_state.get("dataset_name", "Dataset")
    dm_version = int(st.session_state.get("dm_version", 0))
    ml_forecast = st.session_state.get("ml_forecast")
    m7_bundle = st.session_state.get("m7_insights")
    symbol, rate = get_currency_info()

    ml_best_key = (
        str(ml_forecast.get("raw", {}).get("best_model", ""))
        if isinstance(ml_forecast, dict) and "raw" in ml_forecast
        else ""
    )
    ml_h_key = int(ml_forecast.get("raw", {}).get("horizon_months", 0)) if isinstance(ml_forecast, dict) and "raw" in ml_forecast else 0
    sig = (dataset_name, len(df_clean), dm_version, symbol, ml_best_key, ml_h_key)

    if st.session_state.get("m8_data_sig") != sig or "m8_snap" not in st.session_state:
        snap = _collect_snapshot(df_clean, col_map, dataset_name, ml_forecast, m7_bundle, symbol, rate)
        st.session_state["m8_snap"] = snap
        st.session_state["m8_data_sig"] = sig
        st.session_state["m8_ai_summaries"] = {}
        st.session_state["m8_warn_msg"] = None
    else:
        snap = st.session_state["m8_snap"]

    st.session_state.setdefault("m8_report_type", "Full Executive Briefing")
    st.session_state.setdefault("m8_ai_summaries", {})

    # ---------------- SCOPED PIXEL-MATCHED CSS ----------------
    st.markdown(f"""
<style>
/* Top Action Bar Card */
[data-testid="stMain"] .st-key-m8_toolbar {{
    background-color: {bar_bg} !important;
    border: 1px solid {bar_bdr} !important;
    border-radius: 14px !important;
    padding: 13px 16px !important;
    margin-bottom: 22px !important;
    box-sizing: border-box !important;
}}
[data-testid="stMain"] .st-key-m8_toolbar > [data-testid="stVerticalBlockBorderWrapper"] {{
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}}
/* Report Type Selectbox */
[data-testid="stMain"] .st-key-m8_sel_wrap [data-baseweb="select"] > div {{
    background-color: {sel_bg} !important;
    border: 1px solid {sel_bdr} !important;
    border-radius: 9px !important;
    min-height: 38px !important;
    height: 38px !important;
    color: {sel_txt} !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] .st-key-m8_sel_wrap [data-baseweb="select"] span,
[data-testid="stMain"] .st-key-m8_sel_wrap [data-baseweb="select"] svg {{
    color: {sel_txt} !important;
    fill: {sel_txt} !important;
}}
/* Purple Primary Button: Generate AI Executive Summary */
[data-testid="stMain"] .st-key-m8_gen_btn button,
[data-testid="stMain"] .st-key-m8_gen_btn button:hover,
[data-testid="stMain"] .st-key-m8_gen_btn button:focus {{
    background: linear-gradient(90deg, #5c57f3 0%, #6d66f7 100%) !important;
    border: none !important;
    border-radius: 9px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 14px !important;
    box-shadow: 0 4px 14px rgba(97, 91, 245, 0.28) !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] .st-key-m8_gen_btn button p {{
    color: #ffffff !important;
    font-size: 0.80rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] .st-key-m8_gen_btn button:hover {{
    filter: brightness(1.06) !important;
}}
/* Secondary Outlined Buttons: Download CSV & Download HTML */
[data-testid="stMain"] .st-key-m8_csv_btn button,
[data-testid="stMain"] .st-key-m8_html_btn button {{
    background: {out_btn_bg} !important;
    border: 1px solid {out_btn_bdr} !important;
    border-radius: 9px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 12px !important;
    box-shadow: none !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] .st-key-m8_csv_btn button p,
[data-testid="stMain"] .st-key-m8_html_btn button p {{
    color: {out_btn_txt} !important;
    font-size: 0.80rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] .st-key-m8_csv_btn button:hover,
[data-testid="stMain"] .st-key-m8_html_btn button:hover {{
    border-color: #4f638d !important;
    background: rgba(99, 102, 241, 0.10) !important;
}}
/* Emerald Green Primary Button: Print / Save PDF */
[data-testid="stMain"] .st-key-m8_pdf_btn button,
[data-testid="stMain"] .st-key-m8_pdf_btn button:hover,
[data-testid="stMain"] .st-key-m8_pdf_btn button:focus {{
    background: linear-gradient(90deg, #10b981 0%, #059669 100%) !important;
    border: none !important;
    border-radius: 9px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 14px !important;
    box-shadow: 0 4px 14px rgba(16, 185, 129, 0.24) !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] .st-key-m8_pdf_btn button p {{
    color: #ffffff !important;
    font-size: 0.80rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] .st-key-m8_pdf_btn button:hover {{
    filter: brightness(1.06) !important;
}}
/* Centered Executive Report Document Card */
.m8-sheet {{
    border-radius: 14px;
    padding: 28px 34px 26px 34px;
    box-sizing: border-box;
    width: 100%;
}}
.m8-sheet-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    padding-bottom: 18px;
    margin-bottom: 22px;
}}
.m8-doc-title {{
    font-size: 1.38rem;
    font-weight: 800;
    line-height: 1.25;
    margin-bottom: 6px;
}}
.m8-doc-sub {{
    font-size: 0.84rem;
    line-height: 1.4;
}}
.m8-sheet-head-r {{
    text-align: right;
    white-space: nowrap;
    font-size: 0.80rem;
    line-height: 1.45;
}}
.m8-gen-date {{
    font-weight: 700;
    font-size: 0.83rem;
}}
.m8-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 26px;
}}
@media (max-width: 900px) {{
    .m8-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
.m8-kpi-card {{
    border-radius: 11px;
    padding: 15px 17px;
    box-sizing: border-box;
}}
.m8-kpi-lbl {{
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 7px;
}}
.m8-kpi-val {{
    font-size: 1.25rem;
    font-weight: 800;
    line-height: 1.2;
}}
.m8-sec-block {{
    margin-top: 22px;
}}
.m8-sec-head {{
    font-size: 0.77rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 10px;
}}
.m8-summary-txt {{
    font-size: 0.89rem;
    line-height: 1.62;
}}
.m8-doc-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    margin-top: 4px;
}}
.m8-doc-tbl th {{
    text-align: left;
    font-weight: 600;
    font-size: 0.79rem;
    padding: 6px 8px 10px 0;
}}
.m8-doc-tbl td {{
    text-align: left;
    padding: 11px 8px 11px 0;
}}
.m8-empty {{
    font-size: 0.84rem;
    font-style: italic;
    padding: 8px 0;
}}
</style>
""", unsafe_allow_html=True)

    # ---------------- ROW 1: TOP ACTION TOOLBAR ----------------
    active_type = st.session_state.get("m8_report_type", "Full Executive Briefing")
    if active_type not in REPORT_TYPES:
        active_type = "Full Executive Briefing"
        st.session_state["m8_report_type"] = active_type

    active_summary = (
        st.session_state["m8_ai_summaries"].get(active_type)
        or _build_local_summary(snap, active_type)
    )

    stamp = datetime.now().strftime("%Y%m%d")
    slug = _slugify(active_type)

    csv_bytes = _build_csv_bytes(snap, active_type, active_summary)
    html_bytes = _build_html_export(snap, active_type, active_summary, auto_print=False).encode("utf-8")
    pdf_bytes = _build_pdf_bytes(snap, active_type, active_summary)
    if pdf_bytes is not None:
        pdf_btn_data = pdf_bytes
        pdf_btn_file = f"nexus_ai_{slug}_{stamp}.pdf"
        pdf_btn_mime = "application/pdf"
    else:
        pdf_btn_data = _build_html_export(snap, active_type, active_summary, auto_print=True).encode("utf-8")
        pdf_btn_file = f"nexus_ai_{slug}_print_{stamp}.html"
        pdf_btn_mime = "text/html"

    with st.container(key="m8_toolbar", border=True):
        c_sel, c_gen, c_sp, c_csv, c_html, c_pdf = st.columns(
            [2.15, 2.45, 0.95, 1.32, 1.42, 1.46],
            vertical_alignment="center",
            gap="small",
        )
        with c_sel:
            with st.container(key="m8_sel_wrap", border=False):
                picked_type = st.selectbox(
                    "Report Template",
                    REPORT_TYPES,
                    index=REPORT_TYPES.index(active_type),
                    key="m8_type_select",
                    label_visibility="collapsed",
                )
            if picked_type != active_type:
                st.session_state["m8_report_type"] = picked_type
                st.session_state["m8_warn_msg"] = None
                st.rerun()

        with c_gen:
            with st.container(key="m8_gen_btn", border=False):
                if st.button("Generate AI Executive Summary", key="m8_gen_click", use_container_width=True):
                    with st.spinner("Generating AI executive summary..."):
                        ai_txt, warn_txt = _generate_gemini_summary(snap, active_type, add_log)
                    st.session_state["m8_ai_summaries"][active_type] = ai_txt
                    st.session_state["m8_warn_msg"] = warn_txt
                    st.rerun()

        with c_sp:
            st.markdown("", unsafe_allow_html=True)

        with c_csv:
            with st.container(key="m8_csv_btn", border=False):
                st.download_button(
                    "Download CSV",
                    data=csv_bytes,
                    file_name=f"nexus_ai_{slug}_{stamp}.csv",
                    mime="text/csv",
                    key="m8_dl_csv",
                    use_container_width=True,
                )

        with c_html:
            with st.container(key="m8_html_btn", border=False):
                st.download_button(
                    "Download HTML",
                    data=html_bytes,
                    file_name=f"nexus_ai_{slug}_{stamp}.html",
                    mime="text/html",
                    key="m8_dl_html",
                    use_container_width=True,
                )

        with c_pdf:
            with st.container(key="m8_pdf_btn", border=False):
                st.download_button(
                    "Print / Save PDF",
                    data=pdf_btn_data,
                    file_name=pdf_btn_file,
                    mime=pdf_btn_mime,
                    key="m8_dl_pdf",
                    use_container_width=True,
                )

    if st.session_state.get("m8_warn_msg"):
        st.caption(f"Note: {st.session_state['m8_warn_msg']}")

    # ---------------- ROW 2: CENTERED EXECUTIVE REPORT CARD ----------------
    active_summary = (
        st.session_state["m8_ai_summaries"].get(active_type)
        or _build_local_summary(snap, active_type)
    )
    _, mid_col, _ = st.columns([0.58, 8.84, 0.58])
    with mid_col:
        card_html = _render_report_card_html(snap, active_type, active_summary, is_dark=is_dark)
        st.markdown(card_html, unsafe_allow_html=True)

    # ---------------- COMPACT FOOTER ----------------
    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
    is_demo = "demo" in dataset_name.lower()
    mode_tag = "Demo Mode" if is_demo else "Live Mode"
    mode_desc = (
        "Sample retail dataset preloaded (with simulated cost column for profit demo). "
        "ML calculations &amp; RAG retrieval run live in-browser; Python/FastAPI/PostgreSQL backend is simulated for this demo."
        if is_demo
        else f"Live dataset ({html.escape(dataset_name)}, {snap['rows']:,} rows) exported with dynamic Python, ML &amp; Gemini reporting."
    )
    st.markdown(
        f'<div style="border-top:1px solid {footer_bdr};padding-top:14px;display:flex;justify-content:space-between;align-items:center;font-size:0.79rem;color:{text_muted};flex-wrap:wrap;gap:10px;">'
        f'<div style="max-width:78%;"><span style="color:#818cf8;font-weight:700;">{mode_tag}</span> &mdash; {mode_desc}</div>'
        f'<div style="white-space:nowrap;">NEXUS AI v1.0 &bull; LLM + RAG + ML</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# Convenience aliases for app.py imports
render_reports_page = render_reports
render_report_center = render_reports
