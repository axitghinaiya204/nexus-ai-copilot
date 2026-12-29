import sys
from pathlib import Path
from datetime import datetime
from urllib.parse import quote
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules.data_management import render_data_management
from modules.analytics import render_overview, render_business_analytics
from modules.forecasting import render_forecasting
from modules.rag_engine import render_rag_engine
from modules.chatbot import render_chatbot
from modules.insights import render_ai_insights
from modules.reports import render_reports
from modules.settings import render_settings
from modules.overview import render_overview

st.set_page_config(
    page_title="NEXUS AI — Decision Support Copilot",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 1. Session State
defaults = {
    "selected_page": "Overview",
    "theme": "Dark",
    "currency": "₹ INR",
    "show_logs": False,
    "logs": [
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "event": "SYSTEM",
            "detail": "NEXUS AI Streamlit Engine initialized",
        }
    ],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def add_log(event, detail):
    st.session_state.logs.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "event": event,
            "detail": detail,
        },
    )


# 2. SVG Mask Helper (crisp Lucide outline icons inside real Streamlit buttons)
def _svg_mask_uri(inner_paths: str, stroke_width: str = "1.9") -> str:
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
        f"fill='none' stroke='black' stroke-width='{stroke_width}' "
        f"stroke-linecap='round' stroke-linejoin='round'>{inner_paths}</svg>"
    )
    return f"data:image/svg+xml,{quote(svg, safe='')}"


# 3. Navigation Items
NAV_ITEMS = [
    (
        "Overview",
        "nav_overview",
        "",
        "<rect width='7' height='7' x='3' y='3' rx='1'/>"
        "<rect width='7' height='7' x='14' y='3' rx='1'/>"
        "<rect width='7' height='7' x='14' y='14' rx='1'/>"
        "<rect width='7' height='7' x='3' y='14' rx='1'/>",
    ),
    (
        "Data Management",
        "nav_data",
        "M1",
        "<ellipse cx='12' cy='5' rx='9' ry='3'/>"
        "<path d='M3 5v14a9 3 0 0 0 18 0V5'/>"
        "<path d='M3 12a9 3 0 0 0 18 0'/>",
    ),
    (
        "Business Analytics",
        "nav_analytics",
        "M2",
        "<path d='M3 3v16a2 2 0 0 0 2 2h16'/>"
        "<path d='M18 17V9'/>"
        "<path d='M13 17V5'/>"
        "<path d='M8 17v-3'/>",
    ),
    (
        "AI Chatbot",
        "nav_chat",
        "M3/6",
        "<path d='M12 8V4H8'/>"
        "<rect width='16' height='12' x='4' y='8' rx='2'/>"
        "<path d='M2 14h2'/><path d='M20 14h2'/>"
        "<path d='M15 13v2'/><path d='M9 13v2'/>",
    ),
    (
        "Document Intelligence",
        "nav_docs",
        "M4",
        "<path d='M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z'/>"
        "<path d='M14 2v4a2 2 0 0 0 2 2h4'/>"
        "<circle cx='11.5' cy='14.5' r='2.5'/>"
        "<path d='M13.3 16.3 15 18'/>",
    ),
    (
        "Future Predictions",
        "nav_forecast",
        "M5",
        "<polyline points='22 7 13.5 15.5 8.5 10.5 2 17'/>"
        "<polyline points='16 7 22 7 22 13'/>",
    ),
    (
        "AI Insights",
        "nav_insights",
        "M7",
        "<path d='M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5'/>"
        "<path d='M9 18h6'/><path d='M10 22h4'/>",
    ),
    (
        "Reports",
        "nav_reports",
        "M8",
        "<path d='M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z'/>"
        "<path d='M14 2v4a2 2 0 0 0 2 2h4'/>"
        "<path d='M12 18v-6'/>"
        "<path d='m9 15 3 3 3-3'/>",
    ),
    (
        "Settings & Architecture",
        "nav_settings",
        "",
        "<path d='M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z'/>"
        "<circle cx='12' cy='12' r='3'/>",
    ),
]

TERM_ICON_URI = _svg_mask_uri(
    "<polyline points='4 17 10 11 4 5'/><line x1='12' x2='20' y1='19' y2='19'/>",
    stroke_width="2.1",
)
SUN_ICON_URI = _svg_mask_uri(
    "<circle cx='12' cy='12' r='4'/>"
    "<path d='M12 2v2'/><path d='M12 20v2'/>"
    "<path d='m4.93 4.93 1.41 1.41'/><path d='m17.66 17.66 1.41 1.41'/>"
    "<path d='M2 12h2'/><path d='M20 12h2'/>"
    "<path d='m6.34 17.66-1.41 1.41'/><path d='m19.07 4.93-1.41 1.41'/>",
    stroke_width="1.9",
)
MOON_ICON_URI = _svg_mask_uri(
    "<path d='M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z'/>",
    stroke_width="1.9",
)

# 4. Theme Palette
is_dark = st.session_state.theme == "Dark"
if is_dark:
    bg_main = "#070b14"
    bg_sidebar = "#0d1222"
    bg_card = "#0e1526"
    border_col = "#1e2942"
    header_border = "#182238"
    text_primary = "#f1f5f9"
    text_muted = "#94a3b8"
    nav_text = "#9db0cf"
    nav_icon = "#8fa3c4"
    badge_bg = "#1b253c"
    badge_fg = "#8ba0c4"
    pill_bg = "#131b2e"
    pill_border = "#24314f"
    hover_bg = "#162038"
    engine_bg = "rgba(37, 50, 94, 0.34)"
    engine_border = "#283663"
    engine_title_col = "#8aa5ff"
else:
    bg_main = "#f4f6fb"
    bg_sidebar = "#ffffff"
    bg_card = "#ffffff"
    border_col = "#e2e8f0"
    header_border = "#e2e8f0"
    text_primary = "#0f172a"
    text_muted = "#475569"
    nav_text = "#475569"
    nav_icon = "#64748b"
    badge_bg = "#eef2ff"
    badge_fg = "#4f46e5"
    pill_bg = "#f8fafc"
    pill_border = "#e2e8f0"
    hover_bg = "#eef2ff"
    engine_bg = "#eef2ff"
    engine_border = "#c7d2fe"
    engine_title_col = "#4f46e5"

# Build per-item CSS for crisp SVG icons & right-aligned module pills
nav_dynamic_rules = []
for _, nav_key, badge_text, icon_paths in NAV_ITEMS:
    mask_uri = _svg_mask_uri(icon_paths)
    sel_before = (
        f"[data-testid='stSidebar'] div[data-testid='stElementContainer']:has(.nx-m-{nav_key}) "
        f"+ div[data-testid='stElementContainer'] button::before, "
        f"[data-testid='stSidebar'] div.element-container:has(.nx-m-{nav_key}) "
        f"+ div.element-container button::before, "
        f".st-key-{nav_key} button::before"
    )
    nav_dynamic_rules.append(
        f"{sel_before} {{ -webkit-mask-image: url(\"{mask_uri}\"); mask-image: url(\"{mask_uri}\"); }}"
    )
    if badge_text:
        sel_after = (
            f"[data-testid='stSidebar'] div[data-testid='stElementContainer']:has(.nx-m-{nav_key}) "
            f"+ div[data-testid='stElementContainer'] button::after, "
            f"[data-testid='stSidebar'] div.element-container:has(.nx-m-{nav_key}) "
            f"+ div.element-container button::after, "
            f".st-key-{nav_key} button::after"
        )
        nav_dynamic_rules.append(
            f"{sel_after} {{ content: \"{badge_text}\"; }}"
        )

nav_dynamic_css = "\n".join(nav_dynamic_rules)
theme_icon_uri = SUN_ICON_URI if is_dark else MOON_ICON_URI
logs_btn_bg = "rgba(99, 102, 241, 0.16)" if st.session_state.show_logs else pill_bg
logs_btn_border = "#6366f1" if st.session_state.show_logs else pill_border
logs_icon_col = "#a5b4fc" if st.session_state.show_logs else text_primary

# 5. Global SaaS CSS
st.markdown(f"""
<style>
.stApp {{
    background-color: {bg_main};
    color: {text_primary};
    font-size: 16px;
}}
header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 1.8rem !important;
}}
[data-testid="stDecoration"],
[data-testid="stAppDeployButton"] {{
    display: none !important;
}}
.block-container {{
    padding-top: 0.7rem !important;
    padding-bottom: 2.2rem !important;
    padding-left: 1.6rem !important;
    padding-right: 1.6rem !important;
    max-width: 100% !important;
}}
div[data-testid="stElementContainer"]:has(.nx-marker),
div.element-container:has(.nx-marker) {{
    display: none !important;
}}
/* ================= SIDEBAR ================= */
section[data-testid="stSidebar"] {{
    background-color: {bg_sidebar} !important;
    border-right: 1px solid {header_border} !important;
}}
section[data-testid="stSidebar"][aria-expanded="true"] {{
    width: 286px !important;
    min-width: 286px !important;
}}
section[data-testid="stSidebar"] > div:first-child {{
    padding-top: 1.15rem !important;
    padding-left: 0.9rem !important;
    padding-right: 0.9rem !important;
    padding-bottom: 1.1rem !important;
}}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    gap: 5px !important;
}}
section[data-testid="stSidebar"] hr {{
    border: none !important;
    border-top: 1px solid {header_border} !important;
    margin: 0.55rem 0 0.85rem 0 !important;
}}
section[data-testid="stSidebar"] button {{
    display: flex !important;
    flex-direction: row !important;
    align-items: center !important;
    justify-content: flex-start !important;
    width: 100% !important;
    min-height: 46px !important;
    height: 46px !important;
    padding: 0 13px 0 15px !important;
    border-radius: 12px !important;
    gap: 0 !important;
    transition: background 0.16s ease, color 0.16s ease, box-shadow 0.16s ease !important;
}}
section[data-testid="stSidebar"] button > * {{
    flex: 0 1 auto !important;
    min-width: 0 !important;
    display: flex !important;
    align-items: center !important;
}}
section[data-testid="stSidebar"] button p,
section[data-testid="stSidebar"] button span {{
    font-size: 0.94rem !important;
    line-height: 1.2 !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    margin: 0 !important;
}}
section[data-testid="stSidebar"] button::before {{
    content: "";
    display: inline-block;
    width: 18px;
    height: 18px;
    flex-shrink: 0;
    margin-right: 13px;
    -webkit-mask-repeat: no-repeat;
    -webkit-mask-position: center;
    -webkit-mask-size: contain;
    mask-repeat: no-repeat;
    mask-position: center;
    mask-size: contain;
    background-color: {nav_icon};
    transition: background-color 0.16s ease;
}}
section[data-testid="stSidebar"] button::after {{
    margin-left: auto;
    flex-shrink: 0;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.25px;
    padding: 3px 9px;
    border-radius: 7px;
    line-height: 1.25;
    background-color: {badge_bg};
    color: {badge_fg};
    transition: background-color 0.16s ease, color 0.16s ease;
}}
section[data-testid="stSidebar"] button[kind="secondary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"],
section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"] {{
    background: transparent !important;
    border: 1px solid transparent !important;
    color: {nav_text} !important;
    box-shadow: none !important;
}}
section[data-testid="stSidebar"] button[kind="secondary"] p,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] p,
section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"] p {{
    font-weight: 500 !important;
    color: {nav_text} !important;
}}
section[data-testid="stSidebar"] button[kind="secondary"]:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"]:hover {{
    background: {hover_bg} !important;
    color: {text_primary} !important;
}}
section[data-testid="stSidebar"] button[kind="secondary"]:hover p,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover p,
section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"]:hover p {{
    color: {text_primary} !important;
}}
section[data-testid="stSidebar"] button[kind="secondary"]:hover::before,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover::before,
section[data-testid="stSidebar"] button[data-testid="baseButton-secondary"]:hover::before {{
    background-color: {text_primary} !important;
}}
section[data-testid="stSidebar"] button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
section[data-testid="stSidebar"] button[data-testid="baseButton-primary"] {{
    background: linear-gradient(90deg, #4f46e5 0%, #6366f1 100%) !important;
    border: none !important;
    color: #ffffff !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.36) !important;
}}
section[data-testid="stSidebar"] button[kind="primary"] p,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p,
section[data-testid="stSidebar"] button[data-testid="baseButton-primary"] p {{
    font-weight: 700 !important;
    color: #ffffff !important;
}}
section[data-testid="stSidebar"] button[kind="primary"]::before,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]::before,
section[data-testid="stSidebar"] button[data-testid="baseButton-primary"]::before {{
    background-color: #ffffff !important;
}}
section[data-testid="stSidebar"] button[kind="primary"]::after,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]::after,
section[data-testid="stSidebar"] button[data-testid="baseButton-primary"]::after {{
    background-color: rgba(255, 255, 255, 0.22) !important;
    color: #ffffff !important;
}}
{nav_dynamic_css}
/* ================= MAIN CANVAS ================= */
[data-testid="stMain"] [data-testid="stHorizontalBlock"] {{
    gap: 1.15rem;
}}
div[data-testid="stElementContainer"]:has(.nx-topbar-mark) + div[data-testid="stHorizontalBlock"],
div.element-container:has(.nx-topbar-mark) + div[data-testid="stHorizontalBlock"] {{
    gap: 0.6rem !important;
}}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"],
.main [data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: {bg_card};
    border: 1px solid {border_col} !important;
    border-radius: 16px !important;
    padding: 22px 24px !important;
}}
[data-testid="stMain"] button[kind="primary"],
.main button[kind="primary"] {{
    background: linear-gradient(90deg, #4f46e5 0%, #6366f1 100%) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 12px !important;
    min-height: 44px !important;
    padding: 0.55rem 1.1rem !important;
}}
[data-testid="stMain"] button[kind="secondary"],
.main button[kind="secondary"] {{
    background-color: {pill_bg} !important;
    border: 1px solid {pill_border} !important;
    color: {text_primary} !important;
    border-radius: 12px !important;
    min-height: 42px !important;
}}
[data-testid="stMain"] button p,
.main button p {{
    font-size: 0.94rem !important;
    font-weight: 600 !important;
}}
div[data-testid="stElementContainer"]:has([data-testid="stSelectbox"]),
.st-key-curr_select {{
    margin-bottom: 0 !important;
}}
[data-testid="stSelectbox"] > div > div {{
    background-color: {pill_bg} !important;
    border: 1px solid {pill_border} !important;
    border-radius: 12px !important;
    color: {text_primary} !important;
    min-height: 40px !important;
    height: 40px !important;
}}
[data-testid="stSelectbox"] div[data-baseweb="select"] span,
[data-testid="stSelectbox"] div[data-baseweb="select"] div {{
    font-size: 0.87rem !important;
    font-weight: 600 !important;
    color: {text_primary} !important;
}}
[data-testid="stSelectbox"] svg {{
    fill: {text_muted} !important;
    color: {text_muted} !important;
}}
div[data-testid="stElementContainer"]:has(.nx-m-logs) + div[data-testid="stElementContainer"] button,
div.element-container:has(.nx-m-logs) + div.element-container button,
.st-key-btn_logs button,
div[data-testid="stElementContainer"]:has(.nx-m-theme) + div[data-testid="stElementContainer"] button,
div.element-container:has(.nx-m-theme) + div.element-container button,
.st-key-btn_theme button {{
    position: relative !important;
    width: 40px !important;
    min-width: 40px !important;
    height: 40px !important;
    min-height: 40px !important;
    padding: 0 !important;
    border-radius: 11px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}}
div[data-testid="stElementContainer"]:has(.nx-m-logs) + div[data-testid="stElementContainer"] button,
div.element-container:has(.nx-m-logs) + div.element-container button,
.st-key-btn_logs button {{
    background-color: {logs_btn_bg} !important;
    border: 1px solid {logs_btn_border} !important;
}}
div[data-testid="stElementContainer"]:has(.nx-m-theme) + div[data-testid="stElementContainer"] button,
div.element-container:has(.nx-m-theme) + div.element-container button,
.st-key-btn_theme button {{
    background-color: {pill_bg} !important;
    border: 1px solid {pill_border} !important;
}}
div[data-testid="stElementContainer"]:has(.nx-m-logs) + div[data-testid="stElementContainer"] button:hover,
.st-key-btn_logs button:hover,
div[data-testid="stElementContainer"]:has(.nx-m-theme) + div[data-testid="stElementContainer"] button:hover,
.st-key-btn_theme button:hover {{
    background-color: {hover_bg} !important;
    border-color: #3b4f7a !important;
}}
.st-key-btn_logs button > *,
.st-key-btn_theme button > *,
div[data-testid="stElementContainer"]:has(.nx-m-logs) + div[data-testid="stElementContainer"] button > *,
div[data-testid="stElementContainer"]:has(.nx-m-theme) + div[data-testid="stElementContainer"] button > * {{
    display: none !important;
}}
div[data-testid="stElementContainer"]:has(.nx-m-logs) + div[data-testid="stElementContainer"] button::before,
div.element-container:has(.nx-m-logs) + div.element-container button::before,
.st-key-btn_logs button::before,
div[data-testid="stElementContainer"]:has(.nx-m-theme) + div[data-testid="stElementContainer"] button::before,
div.element-container:has(.nx-m-theme) + div.element-container button::before,
.st-key-btn_theme button::before {{
    content: "";
    width: 18px;
    height: 18px;
    -webkit-mask-repeat: no-repeat;
    -webkit-mask-position: center;
    -webkit-mask-size: contain;
    mask-repeat: no-repeat;
    mask-position: center;
    mask-size: contain;
}}
div[data-testid="stElementContainer"]:has(.nx-m-logs) + div[data-testid="stElementContainer"] button::before,
div.element-container:has(.nx-m-logs) + div.element-container button::before,
.st-key-btn_logs button::before {{
    background-color: {logs_icon_col};
    -webkit-mask-image: url("{TERM_ICON_URI}");
    mask-image: url("{TERM_ICON_URI}");
}}
div[data-testid="stElementContainer"]:has(.nx-m-theme) + div[data-testid="stElementContainer"] button::before,
div.element-container:has(.nx-m-theme) + div.element-container button::before,
.st-key-btn_theme button::before {{
    background-color: {text_primary};
    -webkit-mask-image: url("{theme_icon_uri}");
    mask-image: url("{theme_icon_uri}");
}}
</style>
""", unsafe_allow_html=True)

# Shared live module state flags
has_clean_data = "df_clean" in st.session_state and not st.session_state.df_clean.empty
has_ml = "ml_forecast" in st.session_state
rag_kb = st.session_state.get("rag_kb")
has_rag = isinstance(rag_kb, dict) and len(rag_kb.get("chunks", [])) > 0

# 6. Sidebar Render
with st.sidebar:
    st.markdown(f"""
<div style="display:flex;align-items:center;gap:14px;padding:2px 4px 10px 4px;">
<div style="width:46px;height:46px;border-radius:13px;background:linear-gradient(135deg,#22d3ee 0%,#3b82f6 52%,#6366f1 100%);box-shadow:0 4px 18px rgba(56,189,248,0.28);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
<svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/><path d="M20 3v4"/><path d="M22 5h-4"/><path d="M4 17v2"/><path d="M5 18H3"/></svg>
</div>
<div>
<div style="font-size:1.28rem;font-weight:800;line-height:1.1;color:{text_primary};letter-spacing:0.25px;">NEXUS <span style="color:#818cf8;">AI</span></div>
<div style="font-size:0.79rem;color:{text_muted};margin-top:3px;">Decision Support Copilot</div>
</div>
</div>
""", unsafe_allow_html=True)

    st.divider()

    for page_key, nav_key, _, _ in NAV_ITEMS:
        st.markdown(f'<span class="nx-marker nx-m-{nav_key}"></span>', unsafe_allow_html=True)
        is_active = st.session_state.selected_page == page_key
        if st.button(
            page_key,
            key=nav_key,
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            if not is_active:
                st.session_state.selected_page = page_key
                st.rerun()

    st.markdown("<div style='height:54px;'></div>", unsafe_allow_html=True)

    dot_color = "#10b981" if has_clean_data else "#f59e0b"
    engine_title = "Local Python + Gemini" if (has_clean_data and has_rag) else ("Local Python Engine" if has_clean_data else "Awaiting Dataset")
    if has_clean_data and has_ml and has_rag:
        engine_sub = "M1–M6 active (RAG + AI) • M7, M8 pending."
    elif has_clean_data and has_ml:
        engine_sub = "M1, M2, M5 active • Open M3/M4 to build RAG."
    elif has_clean_data:
        engine_sub = "M1 & M2 active • M3/6, M4 & M5 ready."
    else:
        engine_sub = "Load a dataset in Data Management (M1)."

    st.markdown(f"""
<div style="background:{engine_bg};border:1px solid {engine_border};border-radius:14px;padding:15px 16px;">
<div style="display:flex;align-items:center;gap:9px;font-size:0.9rem;font-weight:700;color:{engine_title_col};">
<span style="width:9px;height:9px;border-radius:50%;background:{dot_color};display:inline-block;flex-shrink:0;"></span>
<span>{engine_title}</span>
</div>
<div style="font-size:0.8rem;color:{text_muted};margin-top:6px;line-height:1.45;">{engine_sub}</div>
</div>
""", unsafe_allow_html=True)

# 7. Top Header Bar Render
has_data = has_clean_data
dataset_label = "No dataset loaded"
if has_data:
    d_name = st.session_state.get("dataset_name", "Dataset")
    short_name = d_name if len(d_name) <= 19 else d_name[:17] + "…"
    date_col = st.session_state.get("col_map", {}).get("date")
    if date_col and date_col in st.session_state.df_clean.columns:
        months_cnt = st.session_state.df_clean[date_col].dt.to_period("M").nunique()
        dataset_label = f"{short_name} • {months_cnt} mo"
    else:
        dataset_label = short_name

doc_count = len(st.session_state.get("rag_extra_docs", {})) or len(st.session_state.get("uploaded_pdfs", []))
chunk_count = len(rag_kb.get("chunks", [])) if isinstance(rag_kb, dict) else int(st.session_state.get("rag_chunks", 0))

if has_data and has_ml and has_rag:
    status_label = "M1–M6 AI Live"
elif has_data and has_ml:
    status_label = "M1, M2, M5 Live"
elif has_data and has_rag:
    status_label = "Data + RAG Live"
elif has_data:
    status_label = "Data + M2 Live"
else:
    status_label = "M1–M6 Ready"

status_dot = "#10b981" if has_data else "#f59e0b"
status_text = "#34d399" if (has_data and is_dark) else ("#059669" if has_data else "#f59e0b")
status_bg = "rgba(16,185,129,0.09)" if has_data else "rgba(245,158,11,0.09)"
status_border = "rgba(16,185,129,0.34)" if has_data else "rgba(245,158,11,0.34)"

db_svg = (
    "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='#22d3ee' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' style='flex-shrink:0;'>"
    "<ellipse cx='12' cy='5' rx='9' ry='3'/>"
    "<path d='M3 5v14a9 3 0 0 0 18 0V5'/>"
    "<path d='M3 12a9 3 0 0 0 18 0'/></svg>"
)
doc_svg = (
    "<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='#818cf8' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round' style='flex-shrink:0;'>"
    "<path d='M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z'/>"
    "<path d='M14 2v4a2 2 0 0 0 2 2h4'/>"
    "<line x1='8' x2='16' y1='13' y2='13'/>"
    "<line x1='8' x2='14' y1='17' y2='17'/></svg>"
)

st.markdown('<span class="nx-marker nx-topbar-mark"></span>', unsafe_allow_html=True)
t_title, t_pills, t_curr, t_status, t_log, t_theme = st.columns(
    [1.85, 3.65, 1.05, 1.75, 0.42, 0.42],
    vertical_alignment="center",
    gap="small",
)

with t_title:
    st.markdown(
        f"<div style='font-size:1.85rem;font-weight:800;color:{text_primary};letter-spacing:-0.4px;line-height:1.15;white-space:nowrap;'>"
        f"{st.session_state.selected_page}</div>",
        unsafe_allow_html=True,
    )

with t_pills:
    st.markdown(f"""
<div style="display:flex;align-items:center;justify-content:flex-end;gap:8px;flex-wrap:nowrap;">
<span style="display:inline-flex;align-items:center;gap:8px;height:40px;background:{pill_bg};border:1px solid {pill_border};border-radius:999px;padding:0 15px;font-size:0.84rem;font-weight:500;color:{text_primary};white-space:nowrap;">{db_svg}<span>{dataset_label}</span></span>
<span style="display:inline-flex;align-items:center;gap:8px;height:40px;background:{pill_bg};border:1px solid {pill_border};border-radius:999px;padding:0 15px;font-size:0.84rem;font-weight:500;color:{text_primary};white-space:nowrap;">{doc_svg}<span>{doc_count} Docs • {chunk_count} Chunks</span></span>
</div>
""", unsafe_allow_html=True)

with t_curr:
    curr_options = ["₹ INR", "$ USD", "£ GBP", "€ EUR"]
    currency_choice = st.selectbox(
        "Currency",
        curr_options,
        index=curr_options.index(st.session_state.currency),
        key="curr_select",
        label_visibility="collapsed",
    )
    if currency_choice != st.session_state.currency:
        st.session_state.currency = currency_choice
        add_log("UI", f"Currency switched to {currency_choice}")
        st.rerun()

with t_status:
    st.markdown(f"""
<div style="display:flex;align-items:center;justify-content:center;gap:8px;height:40px;background:{status_bg};border:1px solid {status_border};border-radius:999px;padding:0 14px;font-size:0.84rem;font-weight:600;color:{status_text};white-space:nowrap;">
<span style="width:8px;height:8px;border-radius:50%;background:{status_dot};display:inline-block;flex-shrink:0;"></span>
<span>{status_label}</span>
</div>
""", unsafe_allow_html=True)

with t_log:
    st.markdown('<span class="nx-marker nx-m-logs"></span>', unsafe_allow_html=True)
    if st.button("\u200b", key="btn_logs", help="Toggle Live System Log Drawer"):
        st.session_state.show_logs = not st.session_state.show_logs
        st.rerun()

with t_theme:
    st.markdown('<span class="nx-marker nx-m-theme"></span>', unsafe_allow_html=True)
    if st.button("\u200b", key="btn_theme", help="Switch Dark / Light Mode"):
        st.session_state.theme = "Light" if is_dark else "Dark"
        add_log("UI", f"Theme switched to {st.session_state.theme}")
        st.rerun()

st.markdown(
    f"<hr style='border:none;border-top:1px solid {header_border};margin:12px 0 22px 0;'/>",
    unsafe_allow_html=True,
)

# Optional Live Log Drawer
if st.session_state.show_logs:
    with st.container(border=True):
        st.markdown(
            f"<div style='font-size:1rem;font-weight:700;color:{text_primary};margin-bottom:10px;'>Live System &amp; API Log Drawer</div>",
            unsafe_allow_html=True,
        )
        for log in st.session_state.logs[:8]:
            st.code(f"[{log['time']}] {log['event']} — {log['detail']}", language="text")

# 8. Page Routing
page = st.session_state.selected_page


def _render_pending_module(title, code_tag, desc):
    with st.container(border=True):
        st.markdown(f"""
<div style="padding:52px 24px;text-align:center;">
<div style="display:inline-block;background:rgba(99,102,241,0.14);color:#818cf8;border:1px solid rgba(99,102,241,0.3);border-radius:999px;padding:6px 15px;font-size:0.84rem;font-weight:600;margin-bottom:14px;">{code_tag} • Pending</div>
<div style="font-size:1.55rem;font-weight:700;color:{text_primary};margin-bottom:10px;">{title}</div>
<div style="font-size:1rem;color:{text_muted};max-width:560px;margin:0 auto;line-height:1.55;">{desc}</div>
</div>
""", unsafe_allow_html=True)


if page == "Overview":
    render_overview(add_log)
elif page == "Data Management":
    render_data_management(add_log)
elif page == "Business Analytics":
    render_business_analytics(add_log)
elif page == "Future Predictions":
    render_forecasting(add_log)
elif page == "AI Chatbot":
    render_chatbot(add_log)
elif page == "Document Intelligence":
    render_rag_engine(add_log)
elif page == "AI Insights":  # Match your exact sidebar label string
    render_ai_insights(add_log)
elif page == "Reports":  # Apne exact sidebar label se match kar lein
    render_reports(add_log)
elif page == "Settings & Architecture":  # Apne exact sidebar label se match karein
    render_settings(add_log)