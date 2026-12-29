from __future__ import annotations

import html
import importlib.metadata as importlib_metadata
import importlib.util as importlib_util
import json
import os
import platform
import sys
import time
from datetime import datetime

import pandas as pd
import streamlit as st

try:
    from modules.analytics import get_currency_info
    HAS_ANALYTICS_CFG = True
except ImportError:
    HAS_ANALYTICS_CFG = False

try:
    from modules.chatbot import _call_gemini_resilient, _get_gemini_config
    HAS_CHATBOT_LLM = True
except ImportError:
    HAS_CHATBOT_LLM = False


PACKAGE_SPECS = [
    ("Streamlit", "streamlit", "streamlit", "Dashboard UI & Session State"),
    ("Pandas", "pandas", "pandas", "Data Cleaning & Analytics"),
    ("NumPy", "numpy", "numpy", "Vector Math & Fallback TF-IDF"),
    ("Scikit-Learn", "sklearn", "scikit-learn", "ML Models & TF-IDF Vectorizer"),
    ("Plotly", "plotly", "plotly", "Interactive Charts"),
    ("ReportLab", "reportlab", "reportlab", "Direct A4 PDF Export (M8)"),
    ("pypdf", "pypdf", "pypdf", "PDF Text Parsing (M4)"),
    ("PyPDF2", "PyPDF2", "PyPDF2", "Legacy PDF Fallback (M4)"),
    ("Requests", "requests", "requests", "Gemini REST API Calls"),
    ("python-dotenv", "dotenv", "python-dotenv", "Environment Variable Loader"),
]

ARCHITECTURE_STEPS = [
    ("M1", "Data Mgmt", "Upload & cleaning", "#6366f1"),
    ("M2", "Analytics", "KPIs & charts", "#8b5cf6"),
    ("M5", "ML Forecast", "Multi-model eval", "#06b6d4"),
    ("M4", "RAG Engine", "Chunking & TF-IDF", "#22d3ee"),
    ("M3/6", "AI Chatbot", "Pandas + RAG + LLM", "#10b981"),
    ("M7", "AI Insights", "Signals & actions", "#f59e0b"),
    ("M8", "Reports", "CSV / HTML / PDF", "#fb7185"),
]

STACK_ITEMS = [
    ("Frontend & Runtime", "Python + Streamlit", "Modular multi-page UI with scoped CSS themes."),
    ("Data & Analytics Engine", "Pandas + NumPy + Plotly", "Dynamic schema detection and live KPI aggregations."),
    ("Forecasting Layer (M5)", "Scikit-Learn + Time-Series", "Model comparison with RMSE, MAPE, R2 & SKU risk."),
    ("RAG Search Engine (M4)", "TF-IDF + Cosine Similarity", "In-memory chunking (320 chars, 60 overlap) & retrieval."),
    ("LLM Reasoning Layer", "Gemini API + Local Fallback", "Grounded executive briefs, chat & strategy generation."),
    ("Storage & Persistence", "In-Memory (st.session_state)", "Zero external DB required; resets on full app restart."),
]

SCHEMA_TABLES = [
    "Users",
    "Datasets",
    "Business_Records",
    "Documents",
    "Chat_History",
    "Predictions",
    "Reports",
]

CURRENCY_CODES = ["INR", "USD", "EUR", "GBP"]
CURRENCY_LABELS = {
    "INR": "\u20b9 INR",
    "USD": "$ USD",
    "EUR": "\u20ac EUR",
    "GBP": "\u00a3 GBP",
}


# ---------------------------------------------------------------------------
# 1. Safe Inspection & Currency Helpers
# ---------------------------------------------------------------------------
def _safe_currency() -> tuple[str, float]:
    if HAS_ANALYTICS_CFG:
        try:
            sym, rate = get_currency_info()
            return str(sym), float(rate)
        except Exception:
            pass
    return str(st.session_state.get("currency", "INR")), 1.0


def _detect_currency_code(raw_val: str) -> str:
    txt = str(raw_val or "").upper()
    if "USD" in txt or "$" in txt:
        return "USD"
    if "EUR" in txt or "\u20ac" in txt:
        return "EUR"
    if "GBP" in txt or "\u00a3" in txt:
        return "GBP"
    return "INR"


def _store_currency_value(selected_code: str, existing_raw: str) -> None:
    existing_str = str(existing_raw or "")
    label_val = CURRENCY_LABELS[selected_code]
    if any(sym in existing_str for sym in ("\u20b9", "$", "\u20ac", "\u00a3")):
        st.session_state["currency"] = label_val
    else:
        st.session_state["currency"] = selected_code


def _read_gemini_env() -> tuple[str, str]:
    if HAS_CHATBOT_LLM:
        try:
            key, model_name = _get_gemini_config()
            return str(key or "").strip(), str(model_name or "").strip()
        except Exception:
            pass
    key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    model_name = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip()
    return key, model_name


def _mask_secret(secret: str) -> str:
    s = (secret or "").strip()
    if not s:
        return "Not configured"
    if len(s) <= 10:
        return f"{'*' * len(s)} ({len(s)} chars)"
    return f"{s[:4]}{'*' * 8}{s[-4:]} ({len(s)} chars)"


def _get_pkg_status_rows() -> list[dict]:
    rows: list[dict] = []
    for display_name, import_name, pip_name, purpose in PACKAGE_SPECS:
        found = importlib_util.find_spec(import_name) is not None
        ver = "Missing"
        if found:
            try:
                ver = importlib_metadata.version(pip_name)
            except Exception:
                ver = "Installed"
        rows.append({
            "Package": display_name,
            "Status": "Installed" if found else "Not Installed",
            "Version": ver,
            "Role": purpose,
        })
    return rows


def _collect_module_health() -> tuple[list[dict], int, dict]:
    df_clean = st.session_state.get("df_clean")
    has_df = isinstance(df_clean, pd.DataFrame) and not df_clean.empty
    df_rows = int(len(df_clean)) if has_df else 0
    df_cols = int(len(df_clean.columns)) if has_df else 0
    df_mem_mb = 0.0
    if has_df:
        try:
            df_mem_mb = float(df_clean.memory_usage(deep=True).sum()) / (1024.0 * 1024.0)
        except Exception:
            df_mem_mb = 0.0

    doc_pages = st.session_state.get("di_doc_pages")
    doc_cnt = len(doc_pages) if isinstance(doc_pages, dict) else 0
    kb = st.session_state.get("di_doc_kb") or st.session_state.get("rag_kb")
    chunk_cnt = int(kb.get("chunk_count", len(kb.get("chunks", [])))) if isinstance(kb, dict) else 0
    has_rag = isinstance(kb, dict) and chunk_cnt > 0

    ml_fc = st.session_state.get("ml_forecast")
    has_ml = isinstance(ml_fc, dict) and "raw" in ml_fc
    best_model = str(ml_fc.get("raw", {}).get("best_model", "")) if has_ml else ""

    m7_bundle = st.session_state.get("m7_insights")
    has_m7 = isinstance(m7_bundle, dict) and bool(m7_bundle.get("insights"))
    m7_cnt = len(m7_bundle.get("insights", [])) if has_m7 else 0

    has_m8 = isinstance(st.session_state.get("m8_snap"), dict) or isinstance(
        st.session_state.get("m8_report_data"), dict
    )
    m8_hist = st.session_state.get("m8_history")
    m8_hist_cnt = len(m8_hist) if isinstance(m8_hist, list) else 0

    api_key, env_model = _read_gemini_env()
    has_ai_live = bool(api_key) and HAS_CHATBOT_LLM

    modules = [
        {"Code": "M1", "Module": "Data Management", "Ready": has_df},
        {"Code": "M2", "Module": "Business Analytics", "Ready": has_df},
        {"Code": "M3/6", "Module": "AI Chatbot", "Ready": has_df or has_ai_live},
        {"Code": "M4", "Module": "Document Intelligence", "Ready": has_rag},
        {"Code": "M5", "Module": "Future Predictions", "Ready": has_ml},
        {"Code": "M7", "Module": "AI Insights", "Ready": has_m7},
        {"Code": "M8", "Module": "Reports", "Ready": has_m8},
        {"Code": "CFG", "Module": "Settings & Architecture", "Ready": True},
    ]

    ready_count = sum(1 for m in modules if m["Ready"])
    meta = {
        "has_df": has_df,
        "df_rows": df_rows,
        "df_cols": df_cols,
        "df_mem_mb": df_mem_mb,
        "doc_cnt": doc_cnt,
        "chunk_cnt": chunk_cnt,
        "has_rag": has_rag,
        "has_ml": has_ml,
        "best_model": best_model,
        "has_m7": has_m7,
        "m7_cnt": m7_cnt,
        "has_m8": has_m8,
        "m8_hist_cnt": m8_hist_cnt,
        "has_api_key": bool(api_key),
        "has_ai_live": has_ai_live,
        "env_model": env_model,
        "session_keys": len(list(st.session_state.keys())),
    }
    return modules, ready_count, meta


def _ping_gemini(api_key: str, model_id: str, add_log) -> tuple[bool, str]:
    if not HAS_CHATBOT_LLM:
        return False, "modules.chatbot helper could not be imported."
    if not api_key:
        return False, "GEMINI_API_KEY is not configured in .env or environment variables."
    t0 = time.perf_counter()
    log_fn = add_log if callable(add_log) else (lambda *a, **k: None)
    reply, err, resolved_m, ok = _call_gemini_resilient(
        api_key=api_key,
        preferred_model=model_id,
        system_text="Reply with the single word OK.",
        contents=[{"role": "user", "parts": [{"text": "Ping"}]}],
        temperature=0.0,
        max_tokens=30,
        timeout=12,
        add_log=log_fn,
        json_mode=False,
    )
    ms = int((time.perf_counter() - t0) * 1000)
    if ok and reply:
        log_fn("SETTINGS", f"Gemini ping succeeded via {resolved_m} ({ms} ms)")
        return True, f"Connected via {resolved_m} in {ms} ms."
    return False, f"Ping failed ({ms} ms): {err}"


def _read_session_logs() -> list[dict]:
    for key in ("sys_logs", "logs", "activity_logs", "system_logs", "app_logs"):
        raw = st.session_state.get(key)
        if isinstance(raw, list) and raw:
            norm: list[dict] = []
            for entry in raw[-30:]:
                if isinstance(entry, dict):
                    norm.append({
                        "Time": str(entry.get("time", entry.get("ts", entry.get("timestamp", "")))),
                        "Module": str(entry.get("module", entry.get("tag", entry.get("source", "APP")))),
                        "Message": str(entry.get("message", entry.get("msg", entry.get("text", str(entry))))),
                    })
                elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                    norm.append({
                        "Time": str(entry[0]) if len(entry) >= 3 else "",
                        "Module": str(entry[-2]),
                        "Message": str(entry[-1]),
                    })
                else:
                    norm.append({"Time": "", "Module": "APP", "Message": str(entry)})
            return list(reversed(norm))
    return []


# ---------------------------------------------------------------------------
# 2. Main Page Renderer — Settings & Architecture
# ---------------------------------------------------------------------------
def render_settings(add_log=None):
    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    card_bg = "#0c1220" if is_dark else "#ffffff"
    sub_bg = "#0a101f" if is_dark else "#f8fafc"
    border_col = "#1c2742" if is_dark else "#e2e8f0"
    row_border = "#1a2540" if is_dark else "#cbd5e1"
    text_primary = "#f1f5f9" if is_dark else "#0f172a"
    text_body = "#d6e0f0" if is_dark else "#1e293b"
    text_muted = "#7d8ca8" if is_dark else "#64748b"

    btn_bg = "#121a2d" if is_dark else "#f8fafc"
    btn_bdr = "#273552" if is_dark else "#cbd5e1"
    sel_bg = "#0d1526" if is_dark else "#f8fafc"
    sel_bdr = "#475569" if is_dark else "#94a3b8"
    pill_bg = "rgba(99, 102, 241, 0.14)" if is_dark else "#eef2ff"
    pill_txt = "#7c85ff" if is_dark else "#4338ca"
    pill_bdr = "rgba(99, 102, 241, 0.24)" if is_dark else "#c7d2fe"

    dataset_name = str(st.session_state.get("dataset_name", "None loaded"))
    raw_currency = st.session_state.get("currency", "INR")
    symbol, _ = _safe_currency()
    active_curr_code = _detect_currency_code(str(raw_currency))

    api_key, env_model = _read_gemini_env()
    active_model = str(st.session_state.get("cb_model_choice") or env_model or "gemini-2.5-flash")
    modules, ready_count, meta = _collect_module_health()
    pkg_rows = _get_pkg_status_rows()

    st.session_state.setdefault("set_ping_result", None)
    st.session_state.setdefault("set_reset_confirm", False)
    st.session_state.setdefault("set_log_drawer_open", False)

    # ---------------- SCOPED THEME CSS ----------------
    st.markdown(f"""
<style>
[data-testid="stMain"] .st-key-set_pref_card,
[data-testid="stMain"] .st-key-set_schema_card,
[data-testid="stMain"] .st-key-set_arch_card,
[data-testid="stMain"] .st-key-set_env_card {{
    background-color: {card_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 14px !important;
    padding: 22px 24px !important;
    box-sizing: border-box !important;
}}
[data-testid="stMain"] .st-key-set_pref_card,
[data-testid="stMain"] .st-key-set_schema_card {{
    min-height: 224px !important;
    height: 100% !important;
}}
[data-testid="stMain"] .st-key-set_pref_card > [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"] .st-key-set_schema_card > [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"] .st-key-set_arch_card > [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"] .st-key-set_env_card > [data-testid="stVerticalBlockBorderWrapper"] {{
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}}
.set-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
}}
@media (max-width: 900px) {{
    .set-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
.set-kpi {{
    background: {card_bg};
    border: 1px solid {border_col};
    border-radius: 13px;
    padding: 15px 18px;
}}
.set-kpi-lbl {{
    color: {text_muted};
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 6px;
}}
.set-kpi-val {{
    color: {text_primary};
    font-size: 1.42rem;
    font-weight: 800;
    line-height: 1.2;
}}
.set-kpi-sub {{
    color: {text_muted};
    font-size: 0.75rem;
    margin-top: 5px;
}}
.set-sec-title {{
    font-size: 1.04rem;
    font-weight: 700;
    color: {text_primary};
    margin-bottom: 14px;
}}
.set-pref-label {{
    font-size: 0.90rem;
    font-weight: 500;
    color: {text_body};
    padding: 6px 0;
}}
/* Preferences Action Buttons (Dark Mode & Toggle Drawer) */
[data-testid="stMain"] .st-key-set_theme_btn_wrap button,
[data-testid="stMain"] .st-key-set_drawer_btn_wrap button {{
    background-color: {btn_bg} !important;
    border: 1px solid {btn_bdr} !important;
    border-radius: 9px !important;
    min-height: 36px !important;
    height: 36px !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] .st-key-set_theme_btn_wrap button p,
[data-testid="stMain"] .st-key-set_drawer_btn_wrap button p {{
    color: {text_primary} !important;
    font-size: 0.84rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] .st-key-set_theme_btn_wrap button:hover,
[data-testid="stMain"] .st-key-set_drawer_btn_wrap button:hover {{
    border-color: #6366f1 !important;
    background-color: rgba(99, 102, 241, 0.12) !important;
}}
/* Preferences Currency Selectbox */
[data-testid="stMain"] .st-key-set_curr_sel_wrap [data-baseweb="select"] > div {{
    background-color: {sel_bg} !important;
    border: 1.5px solid {sel_bdr} !important;
    border-radius: 9px !important;
    min-height: 38px !important;
    height: 38px !important;
    color: {text_primary} !important;
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] .st-key-set_curr_sel_wrap [data-baseweb="select"] span,
[data-testid="stMain"] .st-key-set_curr_sel_wrap [data-baseweb="select"] svg {{
    color: {text_primary} !important;
    fill: {text_primary} !important;
}}
/* PostgreSQL Schema Badges */
.set-schema-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    margin: 4px 0 18px 0;
}}
.set-schema-pill {{
    background: {pill_bg};
    color: {pill_txt};
    border: 1px solid {pill_bdr};
    border-radius: 7px;
    padding: 6px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.77rem;
    font-weight: 700;
    line-height: 1.2;
    white-space: nowrap;
}}
.set-schema-desc {{
    color: {text_muted};
    font-size: 0.84rem;
    line-height: 1.56;
    margin-top: 2px;
}}
/* FastAPI Log Drawer */
.set-log-drawer {{
    background: #070c17;
    border: 1px solid #1e2a45;
    border-radius: 12px;
    padding: 14px 16px;
    margin-top: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.76rem;
    color: #cbd5e1;
    max-height: 220px;
    overflow-y: auto;
}}
.set-log-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #22d3ee;
    font-weight: 700;
    border-bottom: 1px solid #1a2540;
    padding-bottom: 7px;
    margin-bottom: 8px;
}}
.set-log-line {{
    padding: 3px 0;
    line-height: 1.45;
    border-bottom: 1px dashed rgba(51, 65, 85, 0.35);
}}
/* System Architecture Section (Unchanged) */
.set-flow {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin: 8px 0 16px 0;
}}
.set-node {{
    flex: 1 1 108px;
    background: {sub_bg};
    border: 1px solid {row_border};
    border-radius: 10px;
    padding: 11px 12px;
    text-align: center;
    min-width: 104px;
}}
.set-node-code {{
    font-size: 0.70rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    margin-bottom: 3px;
}}
.set-node-name {{
    font-size: 0.84rem;
    font-weight: 700;
    color: {text_primary};
    line-height: 1.25;
}}
.set-node-sub {{
    font-size: 0.71rem;
    color: {text_muted};
    margin-top: 3px;
}}
.set-arrow {{
    color: #64748b;
    font-size: 1rem;
    font-weight: 700;
    user-select: none;
}}
.set-stack-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
}}
@media (max-width: 900px) {{
    .set-stack-grid {{ grid-template-columns: repeat(1, minmax(0, 1fr)); }}
}}
.set-stack-box {{
    background: {sub_bg};
    border: 1px solid {row_border};
    border-radius: 10px;
    padding: 13px 15px;
}}
.set-stack-lbl {{
    font-size: 0.71rem;
    font-weight: 700;
    color: #22d3ee;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
}}
.set-stack-val {{
    font-size: 0.89rem;
    font-weight: 700;
    color: {text_primary};
    margin-bottom: 4px;
}}
.set-stack-sub {{
    font-size: 0.77rem;
    color: {text_muted};
    line-height: 1.42;
}}
.set-info-box {{
    background: {sub_bg};
    border: 1px solid {row_border};
    border-radius: 10px;
    padding: 10px 14px;
    margin: 6px 0 12px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    font-size: 0.83rem;
    color: {text_body};
}}
[data-testid="stMain"] .st-key-set_ping_btn button,
[data-testid="stMain"] .st-key-set_ping_btn button:hover {{
    background: linear-gradient(90deg, #5c57f3 0%, #6d66f7 100%) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 9px !important;
    height: 38px !important;
    min-height: 38px !important;
}}
[data-testid="stMain"] .st-key-set_ping_btn button p {{
    color: #ffffff !important;
    font-size: 0.82rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
}}
</style>
""", unsafe_allow_html=True)

    # ---------------- ROW 1: TOP SYSTEM KPI STRIP ----------------
    ai_status_txt = "Gemini Live" if meta["has_ai_live"] else "Offline Fallback"
    ai_status_col = "#34d399" if meta["has_ai_live"] else "#fbbf24"
    ai_sub_txt = active_model if meta["has_ai_live"] else "Local Pandas & Rules"
    ds_val_txt = f"{meta['df_rows']:,} rows" if meta["has_df"] else "No Dataset"
    ds_sub_txt = f"{meta['df_mem_mb']:.2f} MB in RAM" if meta["has_df"] else "Load in M1"
    rag_val_txt = f"{meta['doc_cnt']} docs • {meta['chunk_cnt']} chunks"
    rag_sub_txt = "TF-IDF Vector Store (RAM)" if meta["has_rag"] else "Not indexed yet"

    kpi_html = (
        '<div class="set-kpi-grid">'
        '<div class="set-kpi">'
        '<div class="set-kpi-lbl">MODULES READY</div>'
        f'<div class="set-kpi-val" style="color:#818cf8;">{ready_count} / {len(modules)}</div>'
        f'<div class="set-kpi-sub">{html.escape(dataset_name)}</div>'
        '</div>'
        '<div class="set-kpi">'
        '<div class="set-kpi-lbl">AI ENGINE STATUS</div>'
        f'<div class="set-kpi-val" style="color:{ai_status_col};">{html.escape(ai_status_txt)}</div>'
        f'<div class="set-kpi-sub">{html.escape(ai_sub_txt)}</div>'
        '</div>'
        '<div class="set-kpi">'
        '<div class="set-kpi-lbl">RAG VECTOR STORE</div>'
        f'<div class="set-kpi-val" style="color:#22d3ee;">{html.escape(rag_val_txt)}</div>'
        f'<div class="set-kpi-sub">{html.escape(rag_sub_txt)}</div>'
        '</div>'
        '<div class="set-kpi">'
        '<div class="set-kpi-lbl">SESSION MEMORY</div>'
        f'<div class="set-kpi-val">{html.escape(ds_val_txt)}</div>'
        f'<div class="set-kpi-sub">{html.escape(ds_sub_txt)} • {meta["session_keys"]} keys</div>'
        '</div>'
        '</div>'
    )
    st.markdown(kpi_html, unsafe_allow_html=True)

    # ---------------- ROW 2: PREFERENCES (LEFT) + POSTGRESQL SCHEMA (RIGHT) ----------------
    col_l, col_r = st.columns([1.0, 1.0], gap="medium")

    with col_l:
        with st.container(key="set_pref_card", border=True):
            st.markdown('<div class="set-sec-title">Preferences</div>', unsafe_allow_html=True)

            # Row 1: Theme Appearance
            tl_1, tr_1 = st.columns([2.2, 1.05], vertical_alignment="center")
            with tl_1:
                st.markdown('<div class="set-pref-label">Theme Appearance</div>', unsafe_allow_html=True)
            with tr_1:
                theme_btn_txt = "Dark Mode" if is_dark else "Light Mode"
                with st.container(key="set_theme_btn_wrap", border=False):
                    if st.button(theme_btn_txt, key="set_theme_toggle_btn", use_container_width=True):
                        next_theme = "Light" if is_dark else "Dark"
                        st.session_state["theme"] = next_theme
                        if callable(add_log):
                            add_log("SETTINGS", f"Switched theme to {next_theme} Mode")
                        st.rerun()

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

            # Row 2: Display Currency
            tl_2, tr_2 = st.columns([2.2, 1.05], vertical_alignment="center")
            with tl_2:
                st.markdown('<div class="set-pref-label">Display Currency</div>', unsafe_allow_html=True)
            with tr_2:
                curr_idx = CURRENCY_CODES.index(active_curr_code) if active_curr_code in CURRENCY_CODES else 0
                with st.container(key="set_curr_sel_wrap", border=False):
                    picked_code = st.selectbox(
                        "Display Currency",
                        CURRENCY_CODES,
                        index=curr_idx,
                        format_func=lambda c: CURRENCY_LABELS[c],
                        key="set_currency_sel",
                        label_visibility="collapsed",
                    )
                if picked_code != active_curr_code:
                    _store_currency_value(picked_code, str(raw_currency))
                    if callable(add_log):
                        add_log("SETTINGS", f"Updated display currency to {CURRENCY_LABELS[picked_code]}")
                    st.rerun()

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

            # Row 3: FastAPI Log Drawer
            tl_3, tr_3 = st.columns([2.2, 1.05], vertical_alignment="center")
            with tl_3:
                st.markdown('<div class="set-pref-label">FastAPI Log Drawer</div>', unsafe_allow_html=True)
            with tr_3:
                with st.container(key="set_drawer_btn_wrap", border=False):
                    if st.button("Toggle Drawer", key="set_drawer_toggle_btn", use_container_width=True):
                        next_open = not bool(st.session_state.get("set_log_drawer_open", False))
                        st.session_state["set_log_drawer_open"] = next_open
                        if callable(add_log):
                            state_word = "Opened" if next_open else "Closed"
                            add_log("SETTINGS", f"{state_word} FastAPI Log Drawer")
                        st.rerun()

    with col_r:
        with st.container(key="set_schema_card", border=True):
            st.markdown(
                '<div class="set-sec-title">PostgreSQL Schema (Production Target)</div>',
                unsafe_allow_html=True,
            )
            pills_html = "".join(
                f'<span class="set-schema-pill">{html.escape(tbl)}</span>'
                for tbl in SCHEMA_TABLES
            )
            st.markdown(
                f'<div class="set-schema-pills">{pills_html}</div>'
                '<div class="set-schema-desc">'
                'In the live Python backend, FastAPI orchestrates LangChain, FAISS vector storage, '
                'Scikit-learn/XGBoost/Prophet models, and PostgreSQL via SQLAlchemy.'
                '</div>',
                unsafe_allow_html=True,
            )

    # Toggleable FastAPI Log Drawer
    if st.session_state.get("set_log_drawer_open", False):
        drawer_logs = _read_session_logs()
        if drawer_logs:
            log_lines_html = "".join(
                f'<div class="set-log-line">'
                f'<span style="color:#64748b;">{html.escape(row["Time"] or "--:--:--")}</span> '
                f'<span style="color:#34d399;font-weight:700;">[{html.escape(row["Module"])}]</span> '
                f'<span>{html.escape(row["Message"])}</span>'
                f'</div>'
                for row in drawer_logs
            )
        else:
            py_ver = sys.version.split()[0]
            log_lines_html = (
                f'<div class="set-log-line">'
                f'<span style="color:#64748b;">{datetime.now().strftime("%H:%M:%S")}</span> '
                f'<span style="color:#34d399;font-weight:700;">[INFO]</span> '
                f'<span>Session active (Python {html.escape(py_ver)}) &mdash; {meta["session_keys"]} state keys loaded.</span>'
                f'</div>'
                '<div class="set-log-line">'
                '<span style="color:#64748b;">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</span> '
                '<span style="color:#818cf8;font-weight:700;">[RAG]</span> '
                f'<span>Indexed {meta["doc_cnt"]} docs &bull; {meta["chunk_cnt"]} chunks in RAM.</span>'
                '</div>'
            )
        st.markdown(
            '<div class="set-log-drawer">'
            '<div class="set-log-hdr">'
            '<span>&gt;_ FastAPI / Session Log Drawer</span>'
            f'<span style="color:#94a3b8;font-weight:500;">{len(drawer_logs)} events</span>'
            '</div>'
            f'{log_lines_html}'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 3: END-TO-END ARCHITECTURE (UNCHANGED) ----------------
    with st.container(key="set_arch_card", border=True):
        st.markdown('<div class="set-sec-title">System Architecture Pipeline (M1 &rarr; M8)</div>', unsafe_allow_html=True)

        flow_parts: list[str] = []
        for idx, (code, name, sub, accent) in enumerate(ARCHITECTURE_STEPS):
            flow_parts.append(
                f'<div class="set-node" style="border-top:3px solid {accent};">'
                f'<div class="set-node-code" style="color:{accent};">{html.escape(code)}</div>'
                f'<div class="set-node-name">{html.escape(name)}</div>'
                f'<div class="set-node-sub">{html.escape(sub)}</div>'
                '</div>'
            )
            if idx < len(ARCHITECTURE_STEPS) - 1:
                flow_parts.append('<div class="set-arrow">&rarr;</div>')
        st.markdown(f'<div class="set-flow">{"".join(flow_parts)}</div>', unsafe_allow_html=True)

        stack_parts: list[str] = []
        for lbl, val, sub in STACK_ITEMS:
            stack_parts.append(
                '<div class="set-stack-box">'
                f'<div class="set-stack-lbl">{html.escape(lbl)}</div>'
                f'<div class="set-stack-val">{html.escape(val)}</div>'
                f'<div class="set-stack-sub">{html.escape(sub)}</div>'
                '</div>'
            )
        st.markdown(f'<div class="set-stack-grid">{"".join(stack_parts)}</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 4: ENVIRONMENT, DEPENDENCIES, LOGS & AI CONTROLS ----------------
    with st.container(key="set_env_card", border=True):
        eh_l, eh_r = st.columns([3.4, 1.2], vertical_alignment="center")
        with eh_l:
            st.markdown('<div class="set-sec-title" style="margin-bottom:4px;">Environment, Dependencies &amp; Logs</div>', unsafe_allow_html=True)

        diag_payload = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "python_version": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.release()}",
            "theme": st.session_state.get("theme", "Dark"),
            "currency": symbol,
            "dataset_name": dataset_name,
            "active_model": active_model,
            "api_key_configured": meta["has_api_key"],
            "modules_ready": f"{ready_count}/{len(modules)}",
            "rag_docs": meta["doc_cnt"],
            "rag_chunks": meta["chunk_cnt"],
            "dataset_rows": meta["df_rows"],
            "packages": pkg_rows,
        }
        with eh_r:
            st.download_button(
                "Download Diagnostics JSON",
                data=json.dumps(diag_payload, indent=2).encode("utf-8"),
                file_name=f"nexus_ai_diagnostics_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json",
                key="set_dl_diag",
                use_container_width=True,
            )

        tab_env, tab_log, tab_ai = st.tabs([
            "Installed Packages & Runtime",
            "Session Activity Logs",
            "AI & Cache Controls",
        ])
        with tab_env:
            rt_line = (
                f"Python **{sys.version.split()[0]}** | OS: **{platform.system()} {platform.release()}** | "
                f"Active Session Keys: **{meta['session_keys']}**"
            )
            st.markdown(rt_line)
            st.dataframe(pd.DataFrame(pkg_rows), hide_index=True, use_container_width=True)

        with tab_log:
            log_rows = _read_session_logs()
            if log_rows:
                st.dataframe(pd.DataFrame(log_rows), hide_index=True, use_container_width=True)
            else:
                st.info("No session activity logs recorded yet.")

        with tab_ai:
            st.markdown(
                f'<div class="set-info-box">'
                f'<span>GEMINI_API_KEY (.env)</span>'
                f'<strong>{html.escape(_mask_secret(api_key))}</strong>'
                f'</div>',
                unsafe_allow_html=True,
            )
            model_inp = st.text_input(
                "Active Gemini Model ID",
                value=active_model,
                key="set_model_input",
            )
            b_save, b_ping = st.columns(2, gap="small")
            with b_save:
                if st.button("Apply Model ID", key="set_apply_model", use_container_width=True):
                    clean_m = (model_inp or "").strip()
                    if clean_m:
                        st.session_state["cb_model_choice"] = clean_m
                        if callable(add_log):
                            add_log("SETTINGS", f"Updated active model ID to {clean_m}")
                        st.success(f"Applied model: {clean_m}")
                    else:
                        st.warning("Model ID cannot be empty.")
            with b_ping:
                with st.container(key="set_ping_btn", border=False):
                    if st.button("Test Gemini Connection", key="set_ping_click", use_container_width=True):
                        with st.spinner("Pinging Gemini API..."):
                            ok, msg = _ping_gemini(api_key, (model_inp or active_model).strip(), add_log)
                        st.session_state["set_ping_result"] = (ok, msg)
                        st.rerun()

            ping_res = st.session_state.get("set_ping_result")
            if isinstance(ping_res, tuple) and len(ping_res) == 2:
                ok_p, msg_p = ping_res
                if ok_p:
                    st.success(msg_p)
                else:
                    st.error(msg_p)

            rc1, rc2, rc3 = st.columns(3, gap="small")
            with rc1:
                if st.button("Rebuild RAG", key="set_rst_rag", use_container_width=True):
                    for k_name in ("di_doc_kb", "rag_kb", "rag_pinned_context"):
                        st.session_state.pop(k_name, None)
                    if callable(add_log):
                        add_log("SETTINGS", "Cleared RAG vector store caches")
                    st.toast("RAG cache cleared — rebuilds on next M4/Chatbot visit.")
            with rc2:
                if st.button("Reset ML", key="set_rst_ml", use_container_width=True):
                    for k_name in ("ml_forecast", "m7_cache_sig", "m8_data_sig"):
                        st.session_state.pop(k_name, None)
                    if callable(add_log):
                        add_log("SETTINGS", "Cleared M5 ML forecast state")
                    st.toast("ML forecast state cleared.")
            with rc3:
                if st.button("Reset Insights", key="set_rst_ins", use_container_width=True):
                    for k_name in (
                        "m7_insights",
                        "m7_cache_sig",
                        "m7_exec_brief",
                        "m7_strategy_text",
                        "m8_snap",
                        "m8_data_sig",
                        "m8_ai_summaries",
                    ):
                        st.session_state.pop(k_name, None)
                    if callable(add_log):
                        add_log("SETTINGS", "Cleared M7 insights and M8 report cache")
                    st.toast("Insights & Reports cache reset.")

            confirm_wip = st.checkbox(
                "Unlock full session reset (clears chat, ML, insights & report caches)",
                key="set_reset_confirm",
            )
            if st.button("Clear Workspace Caches", key="set_full_clear", disabled=not confirm_wip, use_container_width=True):
                keep_keys = {"theme", "currency", "cb_model_choice", "set_currency_sel", "set_model_input"}
                for k_name in list(st.session_state.keys()):
                    if k_name in keep_keys:
                        continue
                    if k_name.startswith(("cb_", "m7_", "m8_", "ml_", "rag_", "di_")):
                        st.session_state.pop(k_name, None)
                st.session_state["set_reset_confirm"] = False
                if callable(add_log):
                    add_log("SETTINGS", "Cleared workspace caches while keeping dataset loaded")
                st.rerun()

    # ---------------- COMPACT FOOTER ----------------
    stamp_txt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.markdown(
        f'<div style="border-top:1px solid {border_col};margin-top:22px;padding-top:12px;display:flex;justify-content:space-between;align-items:center;font-size:0.79rem;color:{text_muted};flex-wrap:wrap;gap:8px;">'
        f'<div><span style="color:#818cf8;font-weight:700;">System Console</span> &mdash; Live runtime checks, Gemini ping &amp; M1&ndash;M8 architecture view. Checked: {html.escape(stamp_txt)}.</div>'
        f'<div style="white-space:nowrap;">NEXUS AI v1.0 &bull; LLM + RAG + ML</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# Convenience aliases for app.py imports
render_settings_page = render_settings
render_architecture = render_settings
render_settings_and_architecture = render_settings
