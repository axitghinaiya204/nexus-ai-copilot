from __future__ import annotations

import html
import math
import re
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from modules.analytics import get_currency_info
    HAS_ANALYTICS_CFG = True
except ImportError:
    HAS_ANALYTICS_CFG = False

try:
    from sklearn.ensemble import RandomForestRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


SYMBOL_TO_CODE = {
    "\u20b9": "INR",
    "$": "USD",
    "\u20ac": "EUR",
    "\u00a3": "GBP",
    "\u00a5": "JPY",
}

CATEGORY_RULES = [
    (
        "Lighting & Decor",
        ("light", "lantern", "candle", "holder", "lamp", "frame", "mirror", "clock", "vase", "sign", "garland", "bunting", "decoration", "hanging", "wreath", "ornament", "heart"),
    ),
    (
        "Home & Kitchen",
        ("cake", "cakestand", "mug", "cup", "tea", "coffee", "plate", "bowl", "jar", "tin", "kettle", "bottle", "jug", "cutlery", "spoon", "tray", "dish", "kitchen", "apron", "lunch", "beaker", "glass", "coaster"),
    ),
    (
        "Bags & Accessories",
        ("bag", "tote", "purse", "wallet", "pouch", "backpack", "shopper", "luggage", "umbrella", "scarf", "charm", "necklace", "bracelet", "ring", "earring", "key"),
    ),
    (
        "Stationery & Craft",
        ("card", "notebook", "pen", "pencil", "tape", "sticker", "paper", "wrap", "ribbon", "stamp", "craft", "felt", "knit", "sewing", "book", "journal", "diary", "calendar"),
    ),
    (
        "Seasonal & Gifts",
        ("christmas", "xmas", "easter", "halloween", "gift", "party", "retro", "vintage", "toy", "game", "doll", "box", "set of", "cushion", "pillow", "blanket"),
    ),
]

CATEGORY_PALETTE = [
    "#22d3ee",
    "#6366f1",
    "#f59e0b",
    "#10b981",
    "#fb7185",
    "#a855f7",
]

# Inline SVG icons matching the compact KPI badge cards
KPI_ICONS = {
    "revenue": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3h12M6 8h12M6 13h4a4 4 0 0 0 0-8M6 13l7 8"/></svg>',
    "profit": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
    "orders": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 2L3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4z"/><line x1="3" y1="6" x2="21" y2="6"/><path d="M16 10a4 4 0 0 1-8 0"/></svg>',
    "aov": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="5" width="20" height="14" rx="2"/><line x1="2" y1="10" x2="22" y2="10"/></svg>',
    "forecast": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><line x1="7" y1="17" x2="17" y2="7"/><polyline points="7 7 17 7 17 17"/></svg>',
}


# ---------------------------------------------------------------------------
# 1. Safe Formatting & Schema Helpers
# ---------------------------------------------------------------------------
def _safe_float(val, default: float = 0.0) -> float:
    try:
        num = float(val)
        return default if (math.isnan(num) or math.isinf(num)) else num
    except (TypeError, ValueError):
        return default


def _safe_currency() -> tuple[str, float]:
    if HAS_ANALYTICS_CFG:
        try:
            sym, rate = get_currency_info()
            return str(sym), float(rate)
        except Exception:
            pass
    raw = str(st.session_state.get("currency", "INR")).upper()
    if "USD" in raw or "$" in raw:
        return "$", 0.012
    if "EUR" in raw or "\u20ac" in raw:
        return "\u20ac", 0.011
    if "GBP" in raw or "\u00a3" in raw:
        return "\u00a3", 0.0095
    return "\u20b9", 1.0


def _currency_code(symbol: str) -> str:
    clean = (symbol or "").strip()
    if clean in SYMBOL_TO_CODE:
        return SYMBOL_TO_CODE[clean]
    if clean.isalpha() and 2 <= len(clean) <= 4:
        return clean.upper()
    return clean or "INR"


def _fmt_money_compact(val: float, symbol: str) -> str:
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


def _fmt_money_axis(val: float, symbol: str) -> str:
    v = _safe_float(val, 0.0)
    sign = "-" if v < 0 else ""
    av = abs(v)
    if _currency_code(symbol) == "INR":
        if av >= 1e7:
            num = av / 1e7
            return f"{sign}{symbol}{num:.0f}Cr" if abs(num - round(num)) < 0.05 else f"{sign}{symbol}{num:.1f}Cr"
        if av >= 1e5:
            num = av / 1e5
            return f"{sign}{symbol}{num:.0f}L" if abs(num - round(num)) < 0.05 else f"{sign}{symbol}{num:.1f}L"
        if av >= 1e3:
            return f"{sign}{symbol}{av / 1e3:.0f}K"
        return f"{sign}{symbol}{av:,.0f}"
    if av >= 1e6:
        num = av / 1e6
        return f"{sign}{symbol}{num:.0f}M" if abs(num - round(num)) < 0.05 else f"{sign}{symbol}{num:.1f}M"
    if av >= 1e3:
        return f"{sign}{symbol}{av / 1e3:.0f}K"
    return f"{sign}{symbol}{av:,.0f}"


def _fmt_money_full(val: float, symbol: str) -> str:
    v = _safe_float(val, 0.0)
    sign = "-" if v < 0 else ""
    return f"{sign}{symbol}{abs(v):,.0f}"


def _fmt_units_compact(val: float) -> str:
    av = abs(_safe_float(val, 0.0))
    if av >= 1e6:
        return f"{av / 1e6:.2f}M"
    if av >= 1e3:
        return f"{av / 1e3:.1f}K"
    return f"{int(round(av)):,}"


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
        "category": ("category", "productcategory", "segment", "department", "group"),
        "quantity": ("quantity", "qty", "units", "volume"),
        "price": ("unitprice", "price", "rate", "sellingprice"),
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


def _classify_product(name: str) -> str:
    txt = (name or "").lower()
    for cat_name, keywords in CATEGORY_RULES:
        if any(kw in txt for kw in keywords):
            return cat_name
    return "Other Retail"


def _estimate_chunks_from_pages(doc_obj: dict, chunk_size: int = 320, overlap: int = 60) -> int:
    """Count chunks using the exact M4 window spec (320 chars, 60 overlap)."""
    step = max(chunk_size - overlap, 80)
    total = 0
    for val in doc_obj.values():
        texts: list[str] = []
        if isinstance(val, str):
            texts.append(val)
        elif isinstance(val, dict):
            for sub in val.values():
                if isinstance(sub, str):
                    texts.append(sub)
                elif isinstance(sub, list):
                    texts.extend(str(x) for x in sub if x)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    texts.append(item)
                elif isinstance(item, dict):
                    texts.append(str(item.get("text", item.get("content", ""))))
        for t in texts:
            clean = re.sub(r"\s+", " ", t).strip()
            if not clean:
                continue
            if len(clean) <= chunk_size:
                total += 1
            else:
                total += 1 + math.ceil((len(clean) - chunk_size) / step)
    return total


# ---------------------------------------------------------------------------
# 2. Live RAG Index Reader
# ---------------------------------------------------------------------------
def _get_rag_status() -> dict:
    doc_cnt = 0
    chunk_cnt = 0
    source_note = "Open M4 to index"

    # Check indexed vector store dictionaries first
    for kb_key in ("di_doc_kb", "rag_kb", "doc_kb"):
        kb = st.session_state.get(kb_key)
        if isinstance(kb, dict):
            chunks = kb.get("chunks")
            c_raw = kb.get("chunk_count", len(chunks) if isinstance(chunks, list) else 0)
            c_val = int(_safe_float(c_raw, 0))
            if c_val > 0:
                chunk_cnt = c_val
                docs_val = kb.get("doc_count") or kb.get("docs") or kb.get("sources")
                if isinstance(docs_val, (int, float)):
                    doc_cnt = int(docs_val)
                elif isinstance(docs_val, (list, dict, set)):
                    doc_cnt = len(docs_val)
                source_note = "TF-IDF Vector Store"
                break

    # Fallback check for standalone chunk lists
    if chunk_cnt == 0:
        for ch_key in ("rag_chunks", "di_chunks", "doc_chunks"):
            ch = st.session_state.get(ch_key)
            if isinstance(ch, list) and ch:
                chunk_cnt = len(ch)
                source_note = "Indexed chunks"
                break

    # Check document containers to get exact doc count (and chunk preview if unindexed)
    for d_key in ("di_doc_pages", "doc_pages", "di_docs", "rag_docs", "documents", "uploaded_docs"):
        d_obj = st.session_state.get(d_key)
        if isinstance(d_obj, dict) and d_obj:
            if doc_cnt == 0:
                doc_cnt = len(d_obj)
            if chunk_cnt == 0:
                est_chunks = _estimate_chunks_from_pages(d_obj, chunk_size=320, overlap=60)
                if est_chunks > 0:
                    chunk_cnt = est_chunks
                    source_note = f"{doc_cnt} docs • Ready"
            break
        elif isinstance(d_obj, list) and d_obj:
            if doc_cnt == 0:
                doc_cnt = len(d_obj)
            break

    if chunk_cnt > 0 and source_note == "TF-IDF Vector Store":
        source_note = f"{doc_cnt} docs indexed" if doc_cnt > 0 else "TF-IDF indexed"
    elif doc_cnt > 0 and chunk_cnt == 0:
        source_note = f"{doc_cnt} docs • Open M4"

    return {
        "doc_count": doc_cnt,
        "chunk_count": chunk_cnt,
        "is_indexed": chunk_cnt > 0,
        "note": source_note,
    }


# ---------------------------------------------------------------------------
# 3. Lightweight Multi-Model Forecast Fallback (Used only if M5 is Pending)
# ---------------------------------------------------------------------------
def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    err = y_t - y_p
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.where(np.abs(y_t) > 1e-6, np.abs(y_t), np.nan)
    mape_vals = np.abs(err / denom) * 100.0
    mape = float(np.nanmean(mape_vals)) if np.any(np.isfinite(mape_vals)) else 0.0
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-6 else 0.0
    return rmse, mape, r2


def _design_fourier(t_idx: np.ndarray, months_1_12: np.ndarray) -> np.ndarray:
    rad = 2.0 * np.pi * months_1_12 / 12.0
    return np.column_stack([np.ones_like(t_idx), t_idx, np.sin(rad), np.cos(rad)])


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 0.8) -> np.ndarray:
    eye = np.eye(X.shape[1])
    eye[0, 0] = 0.0  # Do not penalize intercept
    return np.linalg.solve(X.T @ X + alpha * eye, X.T @ y)


def _auto_forecast_monthly(mdf: pd.DataFrame, horizon: int = 3) -> dict | None:
    """Fast holdout evaluation on monthly revenue when M5 has not been run yet."""
    if mdf.empty or len(mdf) < 4:
        return None

    work = mdf.copy().reset_index(drop=True)
    # Exclude partial trailing month from model training if clearly truncated
    if len(work) >= 6 and "ActiveDays" in work.columns:
        med_days = float(work["ActiveDays"].iloc[:-1].median())
        last_days = float(work["ActiveDays"].iloc[-1])
        if med_days >= 20 and last_days < 0.72 * med_days:
            train_df = work.iloc[:-1].copy().reset_index(drop=True)
            partial_excluded = True
        else:
            train_df = work.copy()
            partial_excluded = False
    else:
        train_df = work.copy()
        partial_excluded = False

    n = len(train_df)
    if n < 4:
        train_df = work.copy()
        n = len(train_df)
        partial_excluded = False

    y = train_df["Revenue"].to_numpy(dtype=float)
    periods = pd.PeriodIndex(train_df["Period"], freq="M")
    t = np.arange(n, dtype=float)
    m_nums = periods.month.to_numpy(dtype=float)

    # Holdout split (up to 4 months, at least 2 when enough history exists)
    if n >= 10:
        h = min(4, max(2, n // 5))
    elif n >= 6:
        h = 2
    else:
        h = 1

    split = n - h
    t_tr, t_val = t[:split], t[split:]
    m_tr, m_val = m_nums[:split], m_nums[split:]
    y_tr, y_val = y[:split], y[split:]

    future_periods = [periods[-1] + (k + 1) for k in range(horizon)]
    t_fut = np.arange(n, n + horizon, dtype=float)
    m_fut = np.array([p.month for p in future_periods], dtype=float)

    candidates: list[dict] = []

    # 1. Linear Trend
    X_lin_tr = np.column_stack([np.ones_like(t_tr), t_tr])
    X_lin_val = np.column_stack([np.ones_like(t_val), t_val])
    w_lin = _fit_ridge(X_lin_tr, y_tr, alpha=0.05)
    p_lin_val = np.maximum(X_lin_val @ w_lin, 0.0)
    rmse, mape, r2 = _compute_metrics(y_val, p_lin_val)
    X_lin_all = np.column_stack([np.ones_like(t), t])
    X_lin_fut = np.column_stack([np.ones_like(t_fut), t_fut])
    w_lin_all = _fit_ridge(X_lin_all, y, alpha=0.05)
    fc_lin = np.maximum(X_lin_fut @ w_lin_all, 0.0)
    candidates.append({"Model": "Linear Regression", "RMSE": rmse, "MAPE": mape, "R2": r2, "Forecast": fc_lin})

    # 2. Fourier Trend + Seasonality (Ridge)
    if n >= 8:
        Xf_tr = _design_fourier(t_tr, m_tr)
        Xf_val = _design_fourier(t_val, m_val)
        w_f = _fit_ridge(Xf_tr, y_tr, alpha=0.8)
        pf_val = np.maximum(Xf_val @ w_f, 0.0)
        rmse, mape, r2 = _compute_metrics(y_val, pf_val)
        Xf_all = _design_fourier(t, m_nums)
        Xf_fut = _design_fourier(t_fut, m_fut)
        w_f_all = _fit_ridge(Xf_all, y, alpha=0.8)
        fc_f = np.maximum(Xf_fut @ w_f_all, 0.0)
        candidates.append({"Model": "Seasonal Fourier Ridge", "RMSE": rmse, "MAPE": mape, "R2": r2, "Forecast": fc_f})

    # 3. Seasonal Naive / Trend-Adjusted EMA (when >= 14 months)
    if n >= 14:
        ser_all = pd.Series(y)
        pred_vals = []
        for idx_v in range(split, n):
            same_m = [y[i] for i in range(idx_v) if int(m_nums[i]) == int(m_nums[idx_v])]
            recent_avg = float(np.mean(y[max(0, idx_v - 3):idx_v]))
            pred_vals.append(0.65 * float(np.mean(same_m)) + 0.35 * recent_avg if same_m else recent_avg)
        rmse, mape, r2 = _compute_metrics(y_val, np.asarray(pred_vals))
        fc_sn = []
        recent_tail = float(np.mean(y[-3:]))
        for fm in m_fut:
            same_m = [y[i] for i in range(n) if int(m_nums[i]) == int(fm)]
            fc_sn.append(max(0.65 * float(np.mean(same_m)) + 0.35 * recent_tail if same_m else recent_tail, 0.0))
        candidates.append({"Model": "Seasonal Blend EMA", "RMSE": rmse, "MAPE": mape, "R2": r2, "Forecast": np.asarray(fc_sn)})

    # 4. Random Forest Regressor (if scikit-learn available and enough months)
    if HAS_SKLEARN and n >= 14:
        Xrf = np.column_stack([
            t,
            np.sin(2.0 * np.pi * m_nums / 12.0),
            np.cos(2.0 * np.pi * m_nums / 12.0),
        ])
        rf_val = RandomForestRegressor(n_estimators=120, max_depth=4, random_state=42)
        rf_val.fit(Xrf[:split], y_tr)
        prf = np.maximum(rf_val.predict(Xrf[split:]), 0.0)
        rmse, mape, r2 = _compute_metrics(y_val, prf)
        rf_all = RandomForestRegressor(n_estimators=120, max_depth=4, random_state=42)
        rf_all.fit(Xrf, y)
        Xrf_fut = np.column_stack([
            t_fut,
            np.sin(2.0 * np.pi * m_fut / 12.0),
            np.cos(2.0 * np.pi * m_fut / 12.0),
        ])
        fc_rf = np.maximum(rf_all.predict(Xrf_fut), 0.0)
        candidates.append({"Model": "Random Forest (Auto)", "RMSE": rmse, "MAPE": mape, "R2": r2, "Forecast": fc_rf})

    # Choose lowest RMSE (best holdout fit)
    candidates.sort(key=lambda c: c["RMSE"])
    best = candidates[0]
    fc_vals = np.asarray(best["Forecast"], dtype=float)
    sigma = max(float(best["RMSE"]), float(np.std(y)) * 0.08)
    ci_half = np.array([1.96 * sigma * math.sqrt(1.0 + 0.14 * k) for k in range(horizon)], dtype=float)

    return {
        "source": "Auto-ML",
        "best_model": best["Model"],
        "r2": float(best["R2"]),
        "mape": float(best["MAPE"]),
        "rmse": float(best["RMSE"]),
        "forecast_labels": [p.strftime("%b %Y") for p in future_periods],
        "forecast_vals": fc_vals.tolist(),
        "ci_upper": (fc_vals + ci_half).tolist(),
        "ci_lower": np.maximum(fc_vals - ci_half, 0.0).tolist(),
        "partial_excluded": partial_excluded,
        "models_table": [
            {
                "Model": c["Model"],
                "RMSE": c["RMSE"],
                "MAPE": c["MAPE"],
                "R2": c["R2"],
                "Next 30D": float(c["Forecast"][0]),
            }
            for c in candidates
        ],
    }


def _extract_m5_forecast(ml_fc: dict | None, mdf: pd.DataFrame, rate: float) -> dict | None:
    """Read live M5 forecast results if target is Revenue; fallback otherwise."""
    if not isinstance(ml_fc, dict) or "raw" not in ml_fc:
        return None
    raw = ml_fc.get("raw", {})
    if not isinstance(raw, dict):
        return None
    models = raw.get("models", {})
    if not isinstance(models, dict) or not models:
        return None

    target = str(ml_fc.get("target", "Revenue"))
    # Keep chart strictly in currency units; only use M5 forecast curve when target is Revenue
    if target.lower() != "revenue":
        return None

    best_name = str(raw.get("best_model", ""))
    if best_name not in models:
        best_name = next(iter(models.keys()))
    best_obj = models.get(best_name, {})
    metrics = best_obj.get("metrics", {}) or {}
    r2_val = _safe_float(metrics.get("r2"), float("nan"))
    mape_val = _safe_float(metrics.get("mape"), float("nan"))
    rmse_val = _safe_float(metrics.get("rmse"), float("nan")) * rate

    fc_raw = best_obj.get("forecast", [])
    if not fc_raw:
        return None
    fc_arr = np.asarray(fc_raw[:3], dtype=float) * rate
    horizon = len(fc_arr)

    # Extract explicit CI bounds if M5 stored them; otherwise compute 95% CI from RMSE
    upper_raw = (
        best_obj.get("ci_upper")
        or best_obj.get("upper")
        or best_obj.get("upper_bound")
        or best_obj.get("yhat_upper")
    )
    lower_raw = (
        best_obj.get("ci_lower")
        or best_obj.get("lower")
        or best_obj.get("lower_bound")
        or best_obj.get("yhat_lower")
    )
    if upper_raw is not None and lower_raw is not None and len(upper_raw) >= horizon and len(lower_raw) >= horizon:
        ci_upper = (np.asarray(upper_raw[:horizon], dtype=float) * rate).tolist()
        ci_lower = np.maximum(np.asarray(lower_raw[:horizon], dtype=float) * rate, 0.0).tolist()
    else:
        sigma = rmse_val if (not math.isnan(rmse_val) and rmse_val > 0) else float(np.std(fc_arr)) * 0.25 + float(abs(fc_arr[0])) * 0.12
        half = np.array([1.96 * sigma * math.sqrt(1.0 + 0.12 * k) for k in range(horizon)], dtype=float)
        ci_upper = (fc_arr + half).tolist()
        ci_lower = np.maximum(fc_arr - half, 0.0).tolist()

    if not mdf.empty:
        last_p = pd.Period(mdf["Period"].iloc[-1], freq="M")
        fc_labels = [(last_p + (k + 1)).strftime("%b %Y") for k in range(horizon)]
    else:
        now_p = pd.Period(datetime.now().strftime("%Y-%m"), freq="M")
        fc_labels = [(now_p + (k + 1)).strftime("%b %Y") for k in range(horizon)]

    models_table = []
    for m_name, m_obj in models.items():
        if not isinstance(m_obj, dict):
            continue
        mm = m_obj.get("metrics", {}) or {}
        m_fc = m_obj.get("forecast", [0.0])
        models_table.append({
            "Model": str(m_name),
            "RMSE": _safe_float(mm.get("rmse"), float("nan")) * rate,
            "MAPE": _safe_float(mm.get("mape"), float("nan")),
            "R2": _safe_float(mm.get("r2"), float("nan")),
            "Next 30D": _safe_float(m_fc[0] if len(m_fc) else 0.0, 0.0) * rate,
        })
    models_table.sort(key=lambda x: (0 if x["Model"] == best_name else 1, float("inf") if math.isnan(x["RMSE"]) else x["RMSE"]))

    return {
        "source": "M5 Live",
        "best_model": best_name,
        "r2": r2_val,
        "mape": mape_val,
        "rmse": rmse_val,
        "forecast_labels": fc_labels,
        "forecast_vals": fc_arr.tolist(),
        "ci_upper": ci_upper,
        "ci_lower": ci_lower,
        "partial_excluded": False,
        "models_table": models_table,
    }


# ---------------------------------------------------------------------------
# 4. Decline Alerts Engine (Monthly + Top SKU Drop + M5 Demand Risks)
# ---------------------------------------------------------------------------
def _compute_decline_alerts(
    df_clean: pd.DataFrame,
    roles: dict[str, str | None],
    rev_s: pd.Series | None,
    dt_s: pd.Series | None,
    mdf: pd.DataFrame,
    ml_fc: dict | None,
    symbol: str,
) -> list[dict]:
    alerts: list[dict] = []

    # 1. Month-over-Month sharp revenue drop (>= 15%)
    if len(mdf) >= 2:
        prev_rev = _safe_float(mdf["Revenue"].iloc[-2], 0.0)
        curr_rev = _safe_float(mdf["Revenue"].iloc[-1], 0.0)
        if prev_rev > 0:
            mom_pct = ((curr_rev - prev_rev) / prev_rev) * 100.0
            if mom_pct <= -15.0:
                alerts.append({
                    "Type": "Monthly Revenue",
                    "Item": f"{mdf['Period'].iloc[-1]} vs {mdf['Period'].iloc[-2]}",
                    "Change %": round(mom_pct, 1),
                    "Impact": _fmt_money_compact(curr_rev - prev_rev, symbol),
                    "Detail": f"Dropped from {_fmt_money_compact(prev_rev, symbol)} to {_fmt_money_compact(curr_rev, symbol)}",
                })

    # 2. Top Active SKU declines (Last 90d vs Prior 90d, drop >= 20%)
    if roles.get("product") and rev_s is not None and dt_s is not None and dt_s.notna().any():
        max_dt = dt_s.max()
        min_dt = dt_s.min()
        span_days = int((max_dt - min_dt).days)
        if span_days >= 120:
            win_days = 90 if span_days >= 200 else max(30, span_days // 2)
            cur_start = max_dt - pd.Timedelta(days=win_days)
            prv_start = cur_start - pd.Timedelta(days=win_days)
            mask_cur = dt_s > cur_start
            mask_prv = (dt_s > prv_start) & (dt_s <= cur_start)

            prod_s = df_clean[roles["product"]].astype(str).str.strip()
            prv_df = (
                pd.DataFrame({"Product": prod_s[mask_prv], "_rev": rev_s[mask_prv]})
                .groupby("Product", as_index=False)["_rev"]
                .sum()
                .rename(columns={"_rev": "PrevRev"})
            )
            prv_df = prv_df[(prv_df["Product"].str.len() > 0) & (prv_df["PrevRev"] > 0)]
            top_prev = prv_df.sort_values("PrevRev", ascending=False).head(40)

            if not top_prev.empty:
                cur_df = (
                    pd.DataFrame({"Product": prod_s[mask_cur], "_rev": rev_s[mask_cur]})
                    .groupby("Product", as_index=False)["_rev"]
                    .sum()
                    .rename(columns={"_rev": "CurrRev"})
                )
                merged = top_prev.merge(cur_df, on="Product", how="left").fillna({"CurrRev": 0.0})
                merged["DeltaPct"] = ((merged["CurrRev"] - merged["PrevRev"]) / merged["PrevRev"]) * 100.0
                declining = merged[merged["DeltaPct"] <= -20.0].sort_values("DeltaPct").head(12)
                for _, row in declining.iterrows():
                    alerts.append({
                        "Type": "SKU Decline",
                        "Item": str(row["Product"]),
                        "Change %": round(float(row["DeltaPct"]), 1),
                        "Impact": _fmt_money_compact(float(row["CurrRev"] - row["PrevRev"]), symbol),
                        "Detail": f"Last {win_days}d vs prior {win_days}d",
                    })

    # 3. M5 Demand Tracker Declines (only add items not already listed)
    if isinstance(ml_fc, dict):
        ddf = ml_fc.get("demand_df")
        if isinstance(ddf, pd.DataFrame) and not ddf.empty and "Product" in ddf.columns:
            existing_names = {a["Item"].lower() for a in alerts}
            for _, row in ddf.iterrows():
                p_name = str(row.get("Product", "")).strip()
                trend_txt = str(row.get("Trend", row.get("Growth", ""))).lower()
                risk_txt = str(row.get("StockRisk", "")).lower()
                is_decl = any(k in trend_txt or k in risk_txt for k in ("declin", "drop", "slow", "overstock", "down"))
                if p_name and is_decl and p_name.lower() not in existing_names:
                    alerts.append({
                        "Type": "M5 Trend Risk",
                        "Item": p_name,
                        "Change %": None,
                        "Impact": str(row.get("StockRisk", "Watch")),
                        "Detail": f"M5 Trend: {row.get('Trend', '-')}",
                    })
                    existing_names.add(p_name.lower())

    return alerts


# ---------------------------------------------------------------------------
# 5. Cached Overview Snapshot Builder (Vectorized for 1M+ Rows)
# ---------------------------------------------------------------------------
def _build_overview_snapshot(
    df_clean: pd.DataFrame,
    col_map: dict,
    dataset_name: str,
    ml_fc: dict | None,
    symbol: str,
    rate: float,
) -> dict:
    roles = _resolve_roles(df_clean, col_map)
    qty_s = (
        pd.to_numeric(df_clean[roles["quantity"]], errors="coerce").fillna(0.0)
        if roles.get("quantity")
        else None
    )

    if roles.get("revenue"):
        rev_s = pd.to_numeric(df_clean[roles["revenue"]], errors="coerce").fillna(0.0) * rate
    elif qty_s is not None and roles.get("price"):
        price_s = pd.to_numeric(df_clean[roles["price"]], errors="coerce").fillna(0.0) * rate
        rev_s = qty_s * price_s
    else:
        rev_s = None

    has_actual_profit = bool(roles.get("profit"))
    if has_actual_profit:
        prof_s = pd.to_numeric(df_clean[roles["profit"]], errors="coerce").fillna(0.0) * rate
        total_profit = float(prof_s.sum())
    else:
        total_profit = float(rev_s.sum()) * 0.42 if rev_s is not None else 0.0

    total_rev = float(rev_s.sum()) if rev_s is not None else 0.0
    margin_pct = (total_profit / total_rev * 100.0) if abs(total_rev) > 0 else 0.0
    total_orders = int(df_clean[roles["invoice"]].nunique()) if roles.get("invoice") else int(len(df_clean))
    aov = (total_rev / total_orders) if total_orders > 0 else 0.0
    total_units = float(qty_s.clip(lower=0).sum()) if qty_s is not None else 0.0

    # Monthly Revenue Aggregation
    dt_s = pd.to_datetime(df_clean[roles["date"]], errors="coerce") if roles.get("date") else None
    mdf = pd.DataFrame(columns=["Period", "Label", "Revenue", "ActiveDays"])
    months_tracked = 0
    mom_pct: float | None = None

    if dt_s is not None and rev_s is not None and dt_s.notna().any():
        valid = dt_s.notna()
        dt_v = dt_s[valid]
        m_tmp = pd.DataFrame({
            "Period": dt_v.dt.to_period("M").astype(str),
            "DayKey": dt_v.dt.date,
            "Revenue": rev_s[valid],
        })
        mdf = (
            m_tmp.groupby("Period", as_index=False)
            .agg(Revenue=("Revenue", "sum"), ActiveDays=("DayKey", "nunique"))
            .sort_values("Period")
            .reset_index(drop=True)
        )
        mdf["Label"] = pd.PeriodIndex(mdf["Period"], freq="M").strftime("%b %Y")
        months_tracked = int(len(mdf))
        if months_tracked >= 2 and abs(_safe_float(mdf["Revenue"].iloc[-2])) > 0:
            mom_pct = (
                (_safe_float(mdf["Revenue"].iloc[-1]) - _safe_float(mdf["Revenue"].iloc[-2]))
                / abs(_safe_float(mdf["Revenue"].iloc[-2]))
            ) * 100.0

    # Forecast (M5 Live first, fast Auto-ML fallback second)
    forecast = _extract_m5_forecast(ml_fc, mdf, rate) or _auto_forecast_monthly(mdf, horizon=3)

    # Top 5 Products + Category Breakdown (fast: classify only aggregated unique products!)
    top_products_df = pd.DataFrame(columns=["Product", "Revenue"])
    cat_df = pd.DataFrame(columns=["Category", "Revenue"])
    cat_estimated = True

    if rev_s is not None and roles.get("product"):
        prod_clean = df_clean[roles["product"]].astype(str).str.strip()
        agg_p = (
            pd.DataFrame({"Product": prod_clean, "Revenue": rev_s})
            .groupby("Product", as_index=False)["Revenue"]
            .sum()
        )
        agg_p = agg_p[(agg_p["Product"].str.len() > 0) & (agg_p["Revenue"] > 0)].sort_values("Revenue", ascending=False)
        top_products_df = agg_p.head(5).copy().reset_index(drop=True)

        if roles.get("category"):
            cat_estimated = False
            cat_s = df_clean[roles["category"]].astype(str).str.strip()
            cat_df = (
                pd.DataFrame({"Category": cat_s, "Revenue": rev_s})
                .groupby("Category", as_index=False)["Revenue"]
                .sum()
            )
            cat_df = cat_df[cat_df["Revenue"] > 0].sort_values("Revenue", ascending=False).head(6)
        else:
            cat_estimated = True
            agg_p["Category"] = agg_p["Product"].map(_classify_product)
            cat_df = (
                agg_p.groupby("Category", as_index=False)["Revenue"]
                .sum()
                .sort_values("Revenue", ascending=False)
                .head(6)
            )

    # Decline Alerts
    alerts = _compute_decline_alerts(df_clean, roles, rev_s, dt_s, mdf, ml_fc, symbol)

    return {
        "dataset_name": dataset_name,
        "rows": int(len(df_clean)),
        "total_rev": total_rev,
        "total_profit": total_profit,
        "has_actual_profit": has_actual_profit,
        "margin_pct": margin_pct,
        "total_orders": total_orders,
        "aov": aov,
        "total_units": total_units,
        "months_tracked": months_tracked,
        "mom_pct": mom_pct,
        "monthly_df": mdf,
        "forecast": forecast,
        "top_products_df": top_products_df,
        "cat_df": cat_df,
        "cat_estimated": cat_estimated,
        "alerts": alerts,
    }


def _build_executive_brief(snap: dict, rag: dict, symbol: str) -> tuple[str, str]:
    """Return (source_label, brief_text) prioritizing live M7/M8 Gemini text."""
    m8_sums = st.session_state.get("m8_ai_summaries")
    if isinstance(m8_sums, dict):
        for k_pref in ("Full Executive Briefing", "ML Forecast & Risk Report", "Sales Summary"):
            if m8_sums.get(k_pref):
                return "Gemini AI • From M8 Reports", str(m8_sums[k_pref])

    m7_brief = st.session_state.get("m7_exec_brief")
    if isinstance(m7_brief, str) and m7_brief.strip():
        return "Gemini AI • From M7 Insights", m7_brief.strip()

    fc = snap.get("forecast")
    parts = [
        f"Revenue stands at {_fmt_money_compact(snap['total_rev'], symbol)} across {snap['total_orders']:,} orders "
        f"(AOV {_fmt_money_compact(snap['aov'], symbol)})."
    ]
    if not snap["top_products_df"].empty:
        top_p = str(snap["top_products_df"].iloc[0]["Product"])
        top_v = _fmt_money_compact(_safe_float(snap["top_products_df"].iloc[0]["Revenue"]), symbol)
        parts.append(f"Top SKU '{top_p}' leads with {top_v}.")
    if fc:
        fc_v = _fmt_money_compact(_safe_float(fc["forecast_vals"][0]), symbol)
        r2_s = f"{fc['r2']:.3f}" if not math.isnan(fc["r2"]) else "N/A"
        parts.append(f"{fc['best_model']} projects {fc_v} next 30 days (R\u00b2={r2_s}).")
    if rag["chunk_count"] > 0:
        parts.append(f"RAG Index holds {rag['chunk_count']:,} searchable chunks.")
    if snap["alerts"]:
        parts.append(f"{len(snap['alerts'])} decline alert(s) flagged for review.")
    return "Live Data Briefing", " ".join(parts)


# ---------------------------------------------------------------------------
# 6. Plotly Chart Builders (Matched to Dark/Light Dashboard Aesthetic)
# ---------------------------------------------------------------------------
def _make_forecast_figure(snap: dict, symbol: str, is_dark: bool) -> go.Figure:
    mdf = snap["monthly_df"]
    fc = snap.get("forecast")
    fig = go.Figure()

    grid_col = "rgba(148, 163, 184, 0.11)" if is_dark else "rgba(100, 116, 139, 0.15)"
    tick_col = "#7e8fa9" if is_dark else "#475569"
    hover_bg = "#0f172a" if is_dark else "#ffffff"
    hover_bdr = "#334155" if is_dark else "#cbd5e1"
    hover_txt = "#f1f5f9" if is_dark else "#0f172a"

    if not mdf.empty:
        x_hist = mdf["Label"].tolist()
        y_hist = mdf["Revenue"].tolist()
        hist_text = [_fmt_money_compact(v, symbol) for v in y_hist]

        fig.add_trace(go.Scatter(
            x=x_hist,
            y=y_hist,
            mode="lines+markers",
            name="Actual Revenue (Live)",
            line=dict(color="#6d6af8", width=2.5),
            marker=dict(size=6, color="#818cf8", line=dict(width=1.2, color="#1e1b4b" if is_dark else "#ffffff")),
            customdata=hist_text,
            hovertemplate="<b>Actual Revenue : %{x}</b><br>%{customdata}<extra></extra>",
        ))

        if fc and fc.get("forecast_labels"):
            # Anchor forecast at last actual point for a seamless visual transition
            x_fc = [x_hist[-1]] + list(fc["forecast_labels"])
            y_fc = [y_hist[-1]] + list(fc["forecast_vals"])
            y_hi = [y_hist[-1]] + list(fc["ci_upper"])
            y_lo = [y_hist[-1]] + list(fc["ci_lower"])
            fc_text = [_fmt_money_compact(v, symbol) for v in y_fc]

            # Shaded 95% Confidence Band
            fig.add_trace(go.Scatter(
                x=x_fc,
                y=y_hi,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=x_fc,
                y=y_lo,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(34, 211, 238, 0.16)",
                name="95% Confidence Band",
                hoverinfo="skip",
            ))
            # Dashed Forecast Line
            fig.add_trace(go.Scatter(
                x=x_fc,
                y=y_fc,
                mode="lines+markers",
                name=f"ML Forecast ({fc['best_model']})",
                line=dict(color="#22d3ee", width=2.5, dash="dash"),
                marker=dict(size=7, symbol="diamond", color="#22d3ee"),
                customdata=fc_text,
                hovertemplate="<b>Forecast : %{x}</b><br>%{customdata}<extra></extra>",
            ))

            # Vertical divider line at forecast boundary
            fig.add_vline(
                x=x_hist[-1],
                line_width=1.4,
                line_dash="dot",
                line_color="rgba(226, 232, 240, 0.45)" if is_dark else "rgba(71, 85, 105, 0.45)",
            )

        # Clean Y-axis ticks formatted in Cr/L or M/K
        all_y = list(y_hist) + (list(fc["ci_upper"]) if fc else [])
        y_max = max(all_y) if all_y else 1.0
        y_ticks = np.linspace(0, y_max * 1.08, 4)
        fig.update_yaxes(
            tickvals=y_ticks.tolist(),
            ticktext=[_fmt_money_axis(v, symbol) for v in y_ticks],
            gridcolor=grid_col,
            zeroline=False,
            tickfont=dict(color=tick_col, size=11),
            fixedrange=True,
        )

    fig.update_xaxes(
        showgrid=False,
        tickangle=-40,
        tickfont=dict(color=tick_col, size=10.5),
        fixedrange=True,
    )
    fig.update_layout(
        height=318,
        margin=dict(l=8, r=12, t=12, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="left",
            x=0,
            font=dict(color=tick_col, size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=hover_bg,
            bordercolor=hover_bdr,
            font=dict(color=hover_txt, size=12),
        ),
    )
    return fig


def _make_top_products_fig(top_df: pd.DataFrame, symbol: str, is_dark: bool) -> go.Figure:
    fig = go.Figure()
    tick_col = "#cbd5e1" if is_dark else "#334155"
    grid_col = "rgba(148, 163, 184, 0.10)" if is_dark else "rgba(100, 116, 139, 0.14)"
    if not top_df.empty:
        disp = top_df.iloc[::-1].copy()
        labels = [s if len(s) <= 28 else s[:26] + "..." for s in disp["Product"].astype(str)]
        vals = disp["Revenue"].tolist()
        fig.add_trace(go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color="#f59e0b", line=dict(width=0)),
            text=[_fmt_money_compact(v, symbol) for v in vals],
            textposition="inside",
            insidetextfont=dict(color="#0f172a", size=11, family="sans-serif"),
            hovertemplate="<b>%{y}</b><br>Revenue: %{text}<extra></extra>",
        ))
    fig.update_layout(
        height=230,
        margin=dict(l=8, r=12, t=8, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor=grid_col, showticklabels=False, zeroline=False),
        yaxis=dict(tickfont=dict(color=tick_col, size=11)),
        showlegend=False,
    )
    return fig


def _make_category_donut_fig(cat_df: pd.DataFrame, symbol: str, is_dark: bool) -> go.Figure:
    fig = go.Figure()
    tick_col = "#cbd5e1" if is_dark else "#334155"
    if not cat_df.empty:
        vals = cat_df["Revenue"].tolist()
        fig.add_trace(go.Pie(
            labels=cat_df["Category"].tolist(),
            values=vals,
            hole=0.62,
            marker=dict(colors=CATEGORY_PALETTE[:len(vals)], line=dict(color="#0c1220" if is_dark else "#ffffff", width=2)),
            textinfo="percent",
            textfont=dict(color="#f8fafc", size=10.5),
            customdata=[_fmt_money_compact(v, symbol) for v in vals],
            hovertemplate="<b>%{label}</b><br>%{customdata} (%{percent})<extra></extra>",
        ))
    fig.update_layout(
        height=230,
        margin=dict(l=6, r=6, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(font=dict(color=tick_col, size=11), bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def _trigger_nav(target_label: str, on_navigate=None) -> None:
    if callable(on_navigate):
        on_navigate(target_label)
        return
    # Update common navigation state keys if present in app.py
    for nav_key in ("nav_page", "active_page", "selected_page", "current_page", "page"):
        if nav_key in st.session_state:
            st.session_state[nav_key] = target_label
            st.rerun()
    st.info(f"Open **{target_label}** from the left sidebar.")


# ---------------------------------------------------------------------------
# 7. Main Page Renderer — Overview
# ---------------------------------------------------------------------------
def render_overview(add_log=None, on_navigate=None):
    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    card_bg = "#0c1220" if is_dark else "#ffffff"
    sub_bg = "#090f1d" if is_dark else "#f8fafc"
    border_col = "#1c2742" if is_dark else "#e2e8f0"
    text_primary = "#f8fafc" if is_dark else "#0f172a"
    text_body = "#d6e0f0" if is_dark else "#1e293b"
    text_muted = "#7e8fa9" if is_dark else "#64748b"

    if "df_clean" not in st.session_state or st.session_state.df_clean.empty:
        st.warning("Please load a dataset in **Data Management (M1)** to populate the **Overview** dashboard.")
        return

    df_clean = st.session_state.df_clean
    col_map = st.session_state.get("col_map", {})
    dataset_name = str(st.session_state.get("dataset_name", "Dataset"))
    dm_version = int(st.session_state.get("dm_version", 0))
    ml_fc = st.session_state.get("ml_forecast")
    symbol, rate = _safe_currency()

    ml_sig = (
        str(ml_fc.get("raw", {}).get("best_model", "")),
        str(ml_fc.get("target", "")),
    ) if isinstance(ml_fc, dict) and "raw" in ml_fc else ("", "")
    cache_sig = (dataset_name, len(df_clean), dm_version, symbol, ml_sig)

    if st.session_state.get("ov_cache_sig") != cache_sig or "ov_snap" not in st.session_state:
        snap = _build_overview_snapshot(df_clean, col_map, dataset_name, ml_fc, symbol, rate)
        st.session_state["ov_snap"] = snap
        st.session_state["ov_cache_sig"] = cache_sig
    else:
        snap = st.session_state["ov_snap"]

    # Always read live RAG index directly (fast dictionary read)
    rag = _get_rag_status()
    fc = snap.get("forecast")

    # ---------------- SCOPED THEME CSS ----------------
    st.markdown(f"""
<style>
[data-testid="stMain"] .st-key-ov_chart_card,
[data-testid="stMain"] .st-key-ov_brief_card,
[data-testid="stMain"] .st-key-ov_prod_card,
[data-testid="stMain"] .st-key-ov_cat_card {{
    background-color: {card_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 14px !important;
    padding: 18px 20px !important;
    box-sizing: border-box !important;
}}
[data-testid="stMain"] .st-key-ov_chart_card > [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"] .st-key-ov_brief_card > [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"] .st-key-ov_prod_card > [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"] .st-key-ov_cat_card > [data-testid="stVerticalBlockBorderWrapper"] {{
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}}
.ov-kpi-row {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 13px;
    margin-bottom: 16px;
}}
@media (max-width: 1180px) {{
    .ov-kpi-row {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
}}
@media (max-width: 720px) {{
    .ov-kpi-row {{ grid-template-columns: repeat(1, minmax(0, 1fr)); }}
}}
.ov-kpi-card {{
    background: {card_bg};
    border: 1px solid {border_col};
    border-radius: 14px;
    padding: 16px 18px 15px 18px;
    box-sizing: border-box;
    min-height: 132px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.ov-kpi-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}}
.ov-kpi-lbl {{
    font-size: 0.78rem;
    font-weight: 600;
    color: {text_muted};
}}
.ov-icon-box {{
    width: 28px;
    height: 28px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.ov-kpi-val {{
    font-size: 1.56rem;
    font-weight: 800;
    color: {text_primary};
    line-height: 1.15;
    margin-bottom: 11px;
    letter-spacing: -0.02em;
}}
.ov-pill {{
    display: inline-block;
    font-size: 0.70rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    white-space: nowrap;
    width: fit-content;
}}
.ov-card-title {{
    font-size: 1.00rem;
    font-weight: 700;
    color: {text_primary};
    margin: 0 0 2px 0;
}}
.ov-card-sub {{
    font-size: 0.78rem;
    color: {text_muted};
    margin: 0;
}}
.ov-brief-box {{
    background: {sub_bg};
    border: 1px dashed {"#263452" if is_dark else "#cbd5e1"};
    border-radius: 11px;
    padding: 15px 16px;
    margin: 10px 0 12px 0;
    min-height: 136px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}}
.ov-brief-tag {{
    font-size: 0.69rem;
    font-weight: 700;
    color: #818cf8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
}}
.ov-brief-txt {{
    font-size: 0.81rem;
    color: {text_body};
    line-height: 1.55;
}}
.ov-mini-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 11px;
    margin-top: 12px;
}}
.ov-mini-card {{
    background: {card_bg};
    border: 1px solid {border_col};
    border-radius: 12px;
    padding: 13px 15px;
    min-height: 78px;
    box-sizing: border-box;
}}
.ov-mini-lbl {{
    font-size: 0.67rem;
    font-weight: 700;
    color: {text_muted};
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 5px;
}}
.ov-mini-val {{
    font-size: 1.06rem;
    font-weight: 800;
    line-height: 1.2;
}}
.ov-mini-sub {{
    font-size: 0.69rem;
    color: {text_muted};
    margin-top: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
[data-testid="stMain"] .st-key-ov_explore_btn button {{
    background: {sub_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 9px !important;
    height: 36px !important;
    min-height: 36px !important;
}}
[data-testid="stMain"] .st-key-ov_explore_btn button p {{
    color: {text_primary} !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
}}
[data-testid="stMain"] .st-key-ov_copilot_btn button,
[data-testid="stMain"] .st-key-ov_copilot_btn button:hover {{
    background: linear-gradient(90deg, #5c57f3 0%, #6f66f8 100%) !important;
    border: none !important;
    border-radius: 9px !important;
    height: 39px !important;
    min-height: 39px !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.28) !important;
}}
[data-testid="stMain"] .st-key-ov_copilot_btn button p {{
    color: #ffffff !important;
    font-size: 0.82rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
}}
</style>
""", unsafe_allow_html=True)

    # ---------------- ROW 1: 5 KPI CARDS (WITH LIVE NEXT 30D FORECAST) ----------------
    mom_val = snap.get("mom_pct")
    if mom_val is None:
        mom_txt = "No prior mo"
        mom_bg, mom_fg = "rgba(100,116,139,0.18)", text_muted
    elif mom_val >= 0:
        mom_txt = f"+{mom_val:.1f}% vs prev mo"
        mom_bg, mom_fg = "rgba(16,185,129,0.16)", "#34d399"
    else:
        mom_txt = f"{mom_val:.1f}% vs prev mo"
        mom_bg, mom_fg = "rgba(244,63,94,0.16)", "#fb7185"

    margin_lbl = f"{snap['margin_pct']:.1f}% Margin" + ("" if snap["has_actual_profit"] else " (Est.)")
    units_lbl = f"{_fmt_units_compact(snap['total_units'])} units sold"

    # Next 30D Forecast KPI values
    if fc and fc.get("forecast_vals"):
        fc_30d = _safe_float(fc["forecast_vals"][0], 0.0)
        fc_val_txt = _fmt_money_compact(fc_30d, symbol)
        fc_src = fc["source"]
        fc_model_short = fc["best_model"].split("(")[0].strip()
        fc_pill_txt = f"{fc_model_short} • {fc_src}"
        fc_pill_bg, fc_pill_fg = "rgba(34,211,238,0.15)", "#22d3ee"
    else:
        fc_val_txt = "—"
        fc_pill_txt = "M5 Pending"
        fc_pill_bg, fc_pill_fg = "rgba(100,116,139,0.20)", text_muted

    kpi_html = (
        '<div class="ov-kpi-row">'
        # Card 1: Total Revenue
        '<div class="ov-kpi-card">'
        f'<div class="ov-kpi-top"><span class="ov-kpi-lbl">Total Revenue</span>'
        f'<span class="ov-icon-box" style="background:rgba(99,102,241,0.16);color:#818cf8;">{KPI_ICONS["revenue"]}</span></div>'
        f'<div class="ov-kpi-val">{html.escape(_fmt_money_compact(snap["total_rev"], symbol))}</div>'
        f'<span class="ov-pill" style="background:{mom_bg};color:{mom_fg};">{html.escape(mom_txt)}</span>'
        '</div>'
        # Card 2: Total Profit
        '<div class="ov-kpi-card">'
        f'<div class="ov-kpi-top"><span class="ov-kpi-lbl">Total Profit</span>'
        f'<span class="ov-icon-box" style="background:rgba(16,185,129,0.16);color:#34d399;">{KPI_ICONS["profit"]}</span></div>'
        f'<div class="ov-kpi-val">{html.escape(_fmt_money_compact(snap["total_profit"], symbol))}</div>'
        f'<span class="ov-pill" style="background:rgba(16,185,129,0.16);color:#34d399;">{html.escape(margin_lbl)}</span>'
        '</div>'
        # Card 3: Total Orders
        '<div class="ov-kpi-card">'
        f'<div class="ov-kpi-top"><span class="ov-kpi-lbl">Total Orders</span>'
        f'<span class="ov-icon-box" style="background:rgba(20,184,166,0.16);color:#2dd4bf;">{KPI_ICONS["orders"]}</span></div>'
        f'<div class="ov-kpi-val">{snap["total_orders"]:,}</div>'
        f'<span class="ov-pill" style="background:rgba(20,184,166,0.16);color:#2dd4bf;">{snap["months_tracked"]} months tracked</span>'
        '</div>'
        # Card 4: Avg Order Value
        '<div class="ov-kpi-card">'
        f'<div class="ov-kpi-top"><span class="ov-kpi-lbl">Avg Order Value</span>'
        f'<span class="ov-icon-box" style="background:rgba(245,158,11,0.16);color:#fbbf24;">{KPI_ICONS["aov"]}</span></div>'
        f'<div class="ov-kpi-val">{html.escape(_fmt_money_full(snap["aov"], symbol))}</div>'
        f'<span class="ov-pill" style="background:rgba(16,185,129,0.16);color:#34d399;">{html.escape(units_lbl)}</span>'
        '</div>'
        # Card 5: Next 30D Forecast
        '<div class="ov-kpi-card">'
        f'<div class="ov-kpi-top"><span class="ov-kpi-lbl">Next 30D Forecast</span>'
        f'<span class="ov-icon-box" style="background:rgba(99,102,241,0.16);color:#818cf8;">{KPI_ICONS["forecast"]}</span></div>'
        f'<div class="ov-kpi-val" style="color:{"#22d3ee" if fc else text_primary};">{html.escape(fc_val_txt)}</div>'
        f'<span class="ov-pill" style="background:{fc_pill_bg};color:{fc_pill_fg};">{html.escape(fc_pill_txt)}</span>'
        '</div>'
        '</div>'
    )
    st.markdown(kpi_html, unsafe_allow_html=True)

    # ---------------- ROW 2: FORECAST CHART (LEFT) + BRIEFING & 2x2 MINI CARDS (RIGHT) ----------------
    col_chart, col_side = st.columns([2.18, 1.0], gap="medium")

    with col_chart:
        with st.container(key="ov_chart_card", border=True):
            ch_l, ch_r = st.columns([3.0, 1.15], vertical_alignment="center")
            with ch_l:
                if fc:
                    r2_txt = f"{fc['r2']:.3f}" if not math.isnan(fc["r2"]) else "N/A"
                    sub_note = f"Best Model: {fc['best_model']} (R\u00b2={r2_txt}) \u2022 95% confidence band shown"
                    if fc.get("partial_excluded"):
                        sub_note += " \u2022 Partial tail month excluded from fit"
                else:
                    sub_note = "Insufficient monthly history for forecasting"
                st.markdown(
                    '<div class="ov-card-title">Historical Monthly Revenue &amp; 3-Month ML Forecast</div>'
                    f'<div class="ov-card-sub">{html.escape(sub_note)}</div>',
                    unsafe_allow_html=True,
                )
            with ch_r:
                with st.container(key="ov_explore_btn", border=False):
                    if st.button("Explore ML Engine \u2192", key="ov_btn_ml", use_container_width=True):
                        _trigger_nav("Future Predictions", on_navigate)

            fig_fc = _make_forecast_figure(snap, symbol, is_dark)
            st.plotly_chart(fig_fc, use_container_width=True, config={"displayModeBar": False})

    with col_side:
        with st.container(key="ov_brief_card", border=True):
            st.markdown(
                '<div class="ov-card-title" style="color:#818cf8;">AI Copilot Executive Briefing</div>',
                unsafe_allow_html=True,
            )
            brief_tag, brief_text = _build_executive_brief(snap, rag, symbol)
            st.markdown(
                '<div class="ov-brief-box">'
                f'<div class="ov-brief-tag">{html.escape(brief_tag)}</div>'
                f'<div class="ov-brief-txt">{html.escape(brief_text)}</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="ov_copilot_btn", border=False):
                if st.button("Open Unified AI Copilot", key="ov_btn_copilot", use_container_width=True):
                    _trigger_nav("AI Chatbot", on_navigate)

        # Live 2x2 Mini Cards: DATA MODULE | RAG INDEX | BEST MODEL R2 | DECLINE ALERTS
        rag_val_txt = f"{rag['chunk_count']:,} chunks"
        rag_col = "#818cf8" if rag["is_indexed"] else text_muted

        if fc and not math.isnan(fc["r2"]):
            r2_val_txt = f"{fc['r2']:.3f}"
            r2_col = "#34d399" if fc["r2"] >= 0.70 else ("#22d3ee" if fc["r2"] >= 0.30 else "#fbbf24")
            r2_sub_txt = f"{fc['best_model'].split('(')[0].strip()} ({fc['source']})"
        else:
            r2_val_txt = "—"
            r2_col = "#22d3ee"
            r2_sub_txt = "Run M5 to evaluate"

        alerts = snap["alerts"]
        alert_cnt = len(alerts)
        alert_val_txt = f"{alert_cnt} {'alert' if alert_cnt == 1 else 'alerts'}"
        alert_col = "#fb7185" if alert_cnt > 0 else "#34d399"
        if alert_cnt > 0:
            top_a = alerts[0]
            chg_s = f" ({top_a['Change %']:+.1f}%)" if top_a.get("Change %") is not None else ""
            alert_sub_txt = f"{top_a['Item'][:22]}{chg_s}"
        else:
            alert_sub_txt = "No major declines"

        mini_html = (
            '<div class="ov-mini-grid">'
            # 1. DATA MODULE
            '<div class="ov-mini-card">'
            '<div class="ov-mini-lbl">DATA MODULE</div>'
            f'<div class="ov-mini-val" style="color:#34d399;">{snap["rows"]:,} rows</div>'
            f'<div class="ov-mini-sub">{html.escape(snap["dataset_name"][:24])}</div>'
            '</div>'
            # 2. RAG INDEX
            '<div class="ov-mini-card">'
            '<div class="ov-mini-lbl">RAG INDEX</div>'
            f'<div class="ov-mini-val" style="color:{rag_col};">{html.escape(rag_val_txt)}</div>'
            f'<div class="ov-mini-sub">{html.escape(rag["note"])}</div>'
            '</div>'
            # 3. BEST MODEL R2
            '<div class="ov-mini-card">'
            '<div class="ov-mini-lbl">BEST MODEL R&sup2;</div>'
            f'<div class="ov-mini-val" style="color:{r2_col};">{html.escape(r2_val_txt)}</div>'
            f'<div class="ov-mini-sub">{html.escape(r2_sub_txt)}</div>'
            '</div>'
            # 4. DECLINE ALERTS
            '<div class="ov-mini-card">'
            '<div class="ov-mini-lbl">DECLINE ALERTS</div>'
            f'<div class="ov-mini-val" style="color:{alert_col};">{html.escape(alert_val_txt)}</div>'
            f'<div class="ov-mini-sub">{html.escape(alert_sub_txt)}</div>'
            '</div>'
            '</div>'
        )
        st.markdown(mini_html, unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 3: TOP 5 PRODUCTS + REVENUE BY CATEGORY ----------------
    col_p, col_c = st.columns([1.05, 0.95], gap="medium")

    with col_p:
        with st.container(key="ov_prod_card", border=True):
            st.markdown('<div class="ov-card-title">Top 5 Products by Revenue</div>', unsafe_allow_html=True)
            if not snap["top_products_df"].empty:
                st.plotly_chart(
                    _make_top_products_fig(snap["top_products_df"], symbol, is_dark),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            else:
                st.info("No product revenue column detected in active dataset.")

    with col_c:
        with st.container(key="ov_cat_card", border=True):
            est_tag = ' <span style="color:#f59e0b;font-size:0.78rem;font-weight:700;">(Est.)</span>' if snap["cat_estimated"] else ""
            st.markdown(f'<div class="ov-card-title">Revenue by Category{est_tag}</div>', unsafe_allow_html=True)
            if not snap["cat_df"].empty:
                st.plotly_chart(
                    _make_category_donut_fig(snap["cat_df"], symbol, is_dark),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            else:
                st.info("No category or product description column detected.")

    # ---------------- COLLAPSED DETAILS DRAWER (CLEAN DEFAULT LAYOUT) ----------------
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.expander("Inspect Decline Alerts & Forecast Details", expanded=False):
        t_alert, t_models = st.tabs([
            f"Decline Alerts ({alert_cnt})",
            "Forecast Model Comparison",
        ])
        with t_alert:
            if alerts:
                st.dataframe(pd.DataFrame(alerts), hide_index=True, use_container_width=True)
            else:
                st.success("No sharp monthly or top-SKU revenue declines detected.")
        with t_models:
            if fc and fc.get("models_table"):
                mdf_show = pd.DataFrame(fc["models_table"]).copy()
                mdf_show["RMSE"] = mdf_show["RMSE"].apply(lambda v: "N/A" if math.isnan(_safe_float(v, float("nan"))) else _fmt_money_full(v, symbol))
                mdf_show["MAPE"] = mdf_show["MAPE"].apply(lambda v: "N/A" if math.isnan(_safe_float(v, float("nan"))) else f"{v:.1f}%")
                mdf_show["R2"] = mdf_show["R2"].apply(lambda v: "N/A" if math.isnan(_safe_float(v, float("nan"))) else f"{v:.3f}")
                mdf_show["Next 30D"] = mdf_show["Next 30D"].apply(lambda v: _fmt_money_compact(v, symbol))
                st.dataframe(mdf_show, hide_index=True, use_container_width=True)
            else:
                st.info("Run Future Predictions (M5) for full multi-model evaluation.")

    # ---------------- COMPACT FOOTER ----------------
    fc_mode_note = f"{fc['source']} ({fc['best_model']})" if fc else "M5 Pending"
    st.markdown(
        f'<div style="border-top:1px solid {border_col};margin-top:20px;padding-top:12px;display:flex;justify-content:space-between;align-items:center;font-size:0.79rem;color:{text_muted};flex-wrap:wrap;gap:8px;">'
        f'<div><span style="color:#818cf8;font-weight:700;">Overview</span> &mdash; Live Dataset, Forecast ({html.escape(fc_mode_note)}), RAG ({rag["chunk_count"]:,} chunks) &amp; Decline Alerts ({alert_cnt}).</div>'
        f'<div style="white-space:nowrap;">NEXUS AI v1.0 &bull; LLM + RAG + ML</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# Convenience aliases for app.py imports
render_overview_page = render_overview
render_dashboard = render_overview
