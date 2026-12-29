import html
import math
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from modules.analytics import get_currency_info

# Known non-product / service-fee / adjustment codes in retail datasets
_NON_PRODUCT_CODES = {
    "POST",
    "DOT",
    "M",
    "D",
    "C2",
    "B",
    "S",
    "BANK CHARGES",
    "AMAZONFEE",
    "ADJUST",
    "ADJUST2",
    "CRUK",
    "PADS",
    "TEST001",
    "TEST002",
    "SAMPLES",
}

_NON_PRODUCT_DESC_REGEX = (
    r"^(?:POSTAGE|DOTCOM POSTAGE|MANUAL|BANK CHARGES|ADJUST BAD DEBT|"
    r"CARRIAGE|AMAZON FEE|DISCOUNT|SAMPLES)$"
)


def _merge_compatible_sheets(sheets: dict) -> tuple[pd.DataFrame, int]:
    """Merge multi-sheet Excel workbooks only when sheet headers match the first sheet."""
    non_empty = [
        (name, df)
        for name, df in sheets.items()
        if isinstance(df, pd.DataFrame) and not df.empty
    ]
    if not non_empty:
        return pd.DataFrame(), 0

    _, base_df = non_empty[0]
    base_cols = {str(c).strip().lower() for c in base_df.columns}
    compatible = [base_df.copy()]

    for _, df in non_empty[1:]:
        cur_cols = {str(c).strip().lower() for c in df.columns}
        if not base_cols:
            continue
        overlap = len(base_cols & cur_cols) / float(len(base_cols))
        if overlap >= 0.75:
            compatible.append(df.copy())

    if len(compatible) == 1:
        return compatible[0], 1

    # Align duplicate header spacing/case only when exact lowercase match exists
    base_map = {str(c).strip().lower(): c for c in compatible[0].columns}
    aligned = [compatible[0]]
    for extra in compatible[1:]:
        rename_dict = {}
        for col in extra.columns:
            low = str(col).strip().lower()
            if low in base_map and col != base_map[low]:
                rename_dict[col] = base_map[low]
        aligned.append(extra.rename(columns=rename_dict))

    return pd.concat(aligned, ignore_index=True), len(aligned)


# Cache renamed so old single-sheet cache is never reused
@st.cache_data(show_spinner=False)
def _load_local_retail_all_sheets_cached(path_str: str) -> tuple[pd.DataFrame, int]:
    sheets = pd.read_excel(path_str, sheet_name=None)
    return _merge_compatible_sheets(sheets)


def detect_columns(df: pd.DataFrame) -> dict:
    """Automatically map business columns (compatible with analytics.py & forecasting.py)."""
    cols = [(c, str(c).lower().strip()) for c in df.columns]

    def _find(keywords, exclude=()):
        for kw in keywords:
            for orig, low in cols:
                if kw in low and not any(ex in low for ex in exclude):
                    return orig
        return None

    return {
        "invoice": _find(["invoice", "order"]),
        "date": _find(["invoicedate", "date", "time"]),
        "stock_code": _find(["stockcode", "stock_code", "stock code", "sku", "itemcode", "item_code"]),
        "product": _find(
            ["description", "desc", "product", "item"],
            exclude=("category", "cat", "stockcode", "stock_code", "stock code", "sku", "itemcode", "item_code"),
        ),
        "category": _find(["category", "dept", "department", "segment", "product_group"]),
        "quantity": _find(["quantity", "qty", "quant"]),
        "price": _find(["unitprice", "unit price", "unit_price", "price", "rate"], exclude=("cost",)),
        "revenue": _find(["revenue", "total_sales", "sales", "amount"]),
        "cost": _find(["unitcost", "unit cost", "unit_cost", "cost", "cogs"]),
        "profit": _find(["profit", "margin"]),
        "customer": _find(["customer", "cust", "client"]),
        "country": _find(["country", "nation", "region"]),
    }


def _compute_health(df: pd.DataFrame, col_map: dict) -> dict:
    total_rows = int(len(df))
    cust_col = col_map.get("customer")
    qty_col = col_map.get("quantity")
    price_col = col_map.get("price")
    date_col = col_map.get("date")

    if cust_col and cust_col in df.columns:
        s = df[cust_col]
        is_na = s.isna().to_numpy(dtype=bool)
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            str_vals = s.fillna("").astype(str).str.strip()
            is_empty_tok = (~is_na) & str_vals.isin(
                ["", "nan", "NaN", "None", "<NA>", "NA"]
            ).to_numpy(dtype=bool)
            missing_cust = int((is_na | is_empty_tok).sum())
            labeled_guests = int(str_vals.eq("Guest").sum())
        else:
            missing_cust = int(is_na.sum())
            labeled_guests = 0
        has_cust_col = True
    else:
        missing_cust = None
        labeled_guests = 0
        has_cust_col = False

    dup_count = int(df.duplicated().sum())

    neg_mask = np.zeros(total_rows, dtype=bool)
    has_num_cols = False
    if qty_col and qty_col in df.columns:
        q_num = pd.to_numeric(df[qty_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        neg_mask |= np.where(np.isfinite(q_num), q_num <= 0, False)
        has_num_cols = True
    if price_col and price_col in df.columns:
        p_num = pd.to_numeric(df[price_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        neg_mask |= np.where(np.isfinite(p_num), p_num <= 0, False)
        has_num_cols = True
    neg_count = int(neg_mask.sum()) if has_num_cols else None

    months_count = None
    if date_col and date_col in df.columns:
        dt = pd.to_datetime(df[date_col], errors="coerce").dropna()
        if not dt.empty:
            months_count = int(dt.dt.to_period("M").nunique())

    return {
        "total_rows": total_rows,
        "missing_cust": missing_cust,
        "labeled_guests": labeled_guests,
        "has_cust_col": has_cust_col,
        "dup_count": dup_count,
        "neg_count": neg_count,
        "months_count": months_count,
    }


def _kpi_card_html(title, value, badge_text, badge_style, icon_svg, icon_bg, icon_color, is_dark):
    bg = "#0e1526" if is_dark else "#ffffff"
    border = "#1e2942" if is_dark else "#e2e8f0"
    title_col = "#94a3b8" if is_dark else "#475569"
    val_col = "#f8fafc" if is_dark else "#0f172a"

    badge_map = {
        "green": ("rgba(16,185,129,0.16)", "#10b981"),
        "red": ("rgba(244,63,94,0.16)", "#fb7185"),
        "teal": ("rgba(20,184,166,0.16)", "#2dd4bf"),
        "muted": ("rgba(148,163,184,0.16)", "#94a3b8"),
    }
    b_bg, b_col = badge_map.get(badge_style, badge_map["muted"])

    return f"""
<div style="background:{bg};border:1px solid {border};border-radius:16px;padding:22px 24px;min-height:178px;display:flex;flex-direction:column;justify-content:space-between;margin-top:6px;margin-bottom:18px;">
<div style="display:flex;align-items:center;justify-content:space-between;gap:10px;">
<span style="font-size:1rem;color:{title_col};font-weight:500;">{title}</span>
<span style="width:42px;height:42px;border-radius:11px;background:{icon_bg};color:{icon_color};display:inline-flex;align-items:center;justify-content:center;flex-shrink:0;">{icon_svg}</span>
</div>
<div style="font-size:clamp(1.75rem,2.3vw,2.55rem);font-weight:800;color:{val_col};letter-spacing:-0.5px;margin:14px 0 12px 0;line-height:1.1;">{value}</div>
<div>
<span style="display:inline-block;background:{b_bg};color:{b_col};font-size:0.84rem;font-weight:600;padding:5px 13px;border-radius:999px;">{badge_text}</span>
</div>
</div>
"""


def _format_cell(val, kind, symbol, rate):
    if pd.isna(val):
        return "—"
    if kind == "date":
        dt = pd.to_datetime(val, errors="coerce")
        return dt.strftime("%Y-%m-%d") if pd.notna(dt) else str(val)
    if kind == "money":
        num = pd.to_numeric(val, errors="coerce")
        if pd.isna(num):
            return str(val)
        converted = float(num) * rate
        if abs(converted) >= 100 or symbol == "₹":
            return f"{symbol}{converted:,.0f}"
        return f"{symbol}{converted:,.2f}"
    if kind == "qty":
        num = pd.to_numeric(val, errors="coerce")
        if pd.isna(num):
            return str(val)
        return f"{int(num):,}" if float(num).is_integer() else f"{float(num):,.2f}"
    if kind == "cust":
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        return str(val).strip()
    return str(val)


def _infer_category(prod_series: pd.Series) -> pd.Series:
    """Fast unique-value keyword mapping so 1M+ rows classify in milliseconds."""
    rules = [
        ("Lighting & Candles", r"CANDLE|T-LIGHT|TEA LIGHT|LANTERN|NIGHT LIGHT|LIGHT|LAMP|TORCH"),
        ("Kitchen & Dining", r"MUG|CUP|PLATE|BOWL|CAKE|TEAPOT|LUNCH|APRON|COASTER|NAPKIN|CUTLERY|SPOON|TRAY|JAR|GLASS|TIN\b|KITCHEN"),
        ("Bags & Accessories", r"BAG|TOTE|PURSE|WALLET|UMBRELLA|KEYRING|SCARF|NECKLACE|BRACELET|POUCH|BACKPACK|SHOPPER"),
        ("Stationery & Party", r"CARD|WRAP|NOTEBOOK|JOURNAL|STICKER|PENCIL|PEN\b|DIARY|RIBBON|BUNTING|BALLOON|PARTY|PAPER"),
        ("Home Decor", r"HEART|SIGN|FRAME|CLOCK|CUSHION|MIRROR|VASE|WREATH|WALL|HANGING|DOOR|GARDEN|FLOWER|BOX|HOOK|HOLDER"),
    ]
    unique_vals = pd.Series(prod_series.dropna().astype(str).unique())
    txt = unique_vals.str.upper()
    cats = pd.Series("Other Gifts", index=unique_vals.index, dtype="object")
    for label, pattern in rules:
        mask = (cats == "Other Gifts") & txt.str.contains(pattern, regex=True, na=False)
        cats.loc[mask] = label
    cat_lookup = dict(zip(unique_vals.tolist(), cats.tolist()))
    return prod_series.astype(str).map(cat_lookup).fillna("Other Gifts")


def _clean_dataframe(
    df_raw: pd.DataFrame,
    enrich_demo: bool = False,
    filter_nonprod: bool = True,
    cost_ratio: float = 0.58,
) -> tuple[pd.DataFrame, dict, int]:
    col_map = detect_columns(df_raw)
    df_clean = df_raw.copy()

    # 1. Deduplication
    df_clean = df_clean.drop_duplicates()

    # 2. Type Casting & Missing Date Removal
    date_col = col_map.get("date")
    if date_col and date_col in df_clean.columns:
        df_clean[date_col] = pd.to_datetime(df_clean[date_col], errors="coerce")
        df_clean = df_clean.dropna(subset=[date_col])

    # 3. Domain / Range Filtering + Revenue Feature Engineering
    qty_col = col_map.get("quantity")
    price_col = col_map.get("price")
    rev_col = col_map.get("revenue")

    if qty_col and qty_col in df_clean.columns:
        df_clean[qty_col] = pd.to_numeric(df_clean[qty_col], errors="coerce")
    if price_col and price_col in df_clean.columns:
        df_clean[price_col] = pd.to_numeric(df_clean[price_col], errors="coerce")

    if qty_col and price_col and qty_col in df_clean.columns and price_col in df_clean.columns:
        df_clean = df_clean[(df_clean[qty_col] > 0) & (df_clean[price_col] > 0)]
        df_clean["Revenue"] = df_clean[qty_col] * df_clean[price_col]
    elif rev_col and rev_col in df_clean.columns:
        df_clean["Revenue"] = pd.to_numeric(df_clean[rev_col], errors="coerce")
        df_clean = df_clean.dropna(subset=["Revenue"])

    for opt_key in ("cost", "profit"):
        opt_col = col_map.get(opt_key)
        if opt_col and opt_col in df_clean.columns:
            df_clean[opt_col] = pd.to_numeric(df_clean[opt_col], errors="coerce")

    # 4. Product Imputation
    prod_col = col_map.get("product")
    if prod_col and prod_col in df_clean.columns:
        df_clean[prod_col] = (
            df_clean[prod_col]
            .fillna("Unknown Product")
            .astype(str)
            .str.strip()
            .replace({"": "Unknown Product", "nan": "Unknown Product"})
        )

    # 5. Optional Non-Product / Service Fee Row Filtering
    nonprod_removed = 0
    if filter_nonprod and not df_clean.empty:
        nonprod_mask = pd.Series(False, index=df_clean.index)
        code_col = col_map.get("stock_code")
        if code_col and code_col in df_clean.columns:
            codes_up = df_clean[code_col].fillna("").astype(str).str.strip().str.upper()
            nonprod_mask = nonprod_mask | codes_up.isin(_NON_PRODUCT_CODES)
        if prod_col and prod_col in df_clean.columns:
            descs_up = df_clean[prod_col].fillna("").astype(str).str.strip().str.upper()
            nonprod_mask = nonprod_mask | descs_up.str.match(_NON_PRODUCT_DESC_REGEX, na=False)
        nonprod_removed = int(nonprod_mask.sum())
        if nonprod_removed > 0:
            df_clean = df_clean.loc[~nonprod_mask]

    df_clean = df_clean.reset_index(drop=True)

    # 6. Vectorized Missing CustomerID Labeling -> "Guest"
    cust_col = col_map.get("customer")
    if cust_col and cust_col in df_clean.columns and len(df_clean) > 0:
        s_raw = df_clean[cust_col]
        is_na = s_raw.isna().to_numpy(dtype=bool)
        str_raw = s_raw.fillna("").astype(str).str.strip()
        is_missing = is_na | str_raw.isin(
            ["", "nan", "NaN", "None", "<NA>", "NA"]
        ).to_numpy(dtype=bool)

        s_num = pd.to_numeric(s_raw, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finite_mask = np.isfinite(s_num)
        s_num_safe = np.where(finite_mask, s_num, 0.0)
        is_whole_num = finite_mask & (~is_missing) & (np.mod(s_num_safe, 1.0) == 0.0)

        out_arr = np.full(len(df_clean), "Guest", dtype=object)
        non_miss = ~is_missing
        if non_miss.any():
            out_arr[non_miss] = str_raw.to_numpy(dtype=object)[non_miss]
        if is_whole_num.any():
            out_arr[is_whole_num] = s_num_safe[is_whole_num].astype("int64").astype(str)
        df_clean[cust_col] = pd.Series(out_arr, index=df_clean.index, dtype="object")

    # 7. Optional Demo Enrichment (only fills columns missing from raw file)
    demo_added = []
    if enrich_demo and not df_clean.empty:
        cur_map = detect_columns(df_clean)
        if not cur_map.get("category") and prod_col and prod_col in df_clean.columns:
            df_clean["Category"] = _infer_category(df_clean[prod_col])
            demo_added.append("Category")
        if not cur_map.get("cost") and price_col and price_col in df_clean.columns:
            df_clean["UnitCost"] = (df_clean[price_col] * float(cost_ratio)).round(2)
            demo_added.append("UnitCost")
        if not cur_map.get("profit") and "Revenue" in df_clean.columns:
            cur_cost_col = detect_columns(df_clean).get("cost")
            if cur_cost_col and qty_col and qty_col in df_clean.columns:
                df_clean["Profit"] = df_clean["Revenue"] - (df_clean[cur_cost_col] * df_clean[qty_col])
                demo_added.append("Profit")

    st.session_state["dm_demo_cols"] = demo_added
    updated_map = detect_columns(df_clean)
    return df_clean, updated_map, nonprod_removed


def render_data_management(add_log):
    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    bg_tile = "#0b1120" if is_dark else "#f8fafc"
    bg_input = "#0b1120" if is_dark else "#f8fafc"
    border_col = "#1e2942" if is_dark else "#e2e8f0"
    border_dash = "#2b3856" if is_dark else "#cbd5e1"
    text_primary = "#f1f5f9" if is_dark else "#0f172a"
    text_muted = "#94a3b8" if is_dark else "#475569"
    row_hover = "rgba(99, 102, 241, 0.08)" if is_dark else "#f1f5f9"
    row_border = "#182238" if is_dark else "#e2e8f0"

    # Session defaults for Data Management UI
    st.session_state.setdefault("dm_version", 0)
    st.session_state.setdefault("dm_page", 1)
    st.session_state.setdefault("dm_last_search", "")
    st.session_state.setdefault("dm_uploader_idx", 0)
    st.session_state.setdefault("dm_health_cache", {})
    st.session_state.setdefault("dm_demo_cols", [])
    st.session_state.setdefault("dm_sheets_count", 1)

    # Scoped SaaS CSS
    st.markdown(f"""
<style>
[data-testid="stFileUploaderDropzone"] {{
    background-color: {bg_tile} !important;
    border: 1.5px dashed {border_dash} !important;
    border-radius: 14px !important;
    padding: 18px 20px !important;
}}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {{
    color: {text_muted} !important;
    font-size: 0.9rem !important;
}}
[data-testid="stFileUploaderDropzone"] button {{
    background: linear-gradient(90deg, #4f46e5 0%, #6366f1 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.2rem !important;
}}
.st-key-dm_clean_btn button,
[data-testid="stMain"] [data-testid="stElementContainer"]:has(.dm-green-btn) + [data-testid="stElementContainer"] button,
[data-testid="stMain"] div.element-container:has(.dm-green-btn) + div.element-container button,
.main div.element-container:has(.dm-green-btn) + div.element-container button {{
    background: linear-gradient(90deg, #10b981 0%, #059669 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 11px !important;
    min-height: 48px !important;
    box-shadow: 0 4px 16px rgba(16, 185, 129, 0.30) !important;
}}
.st-key-dm_clean_btn button:hover,
[data-testid="stMain"] [data-testid="stElementContainer"]:has(.dm-green-btn) + [data-testid="stElementContainer"] button:hover,
[data-testid="stMain"] div.element-container:has(.dm-green-btn) + div.element-container button:hover {{
    background: linear-gradient(90deg, #059669 0%, #047857 100%) !important;
}}
.st-key-dm_clean_btn button:disabled,
[data-testid="stMain"] [data-testid="stElementContainer"]:has(.dm-green-btn) + [data-testid="stElementContainer"] button:disabled,
[data-testid="stMain"] div.element-container:has(.dm-green-btn) + div.element-container button:disabled {{
    background: {bg_tile} !important;
    color: {text_muted} !important;
    border: 1px solid {border_col} !important;
    box-shadow: none !important;
    opacity: 0.65 !important;
}}
[data-testid="stCheckbox"] label p {{
    color: {text_muted} !important;
    font-size: 0.85rem !important;
}}
[data-testid="stTextInput"] input {{
    background-color: {bg_input} !important;
    border: 1px solid {border_col} !important;
    border-radius: 10px !important;
    color: {text_primary} !important;
    font-size: 0.92rem !important;
    padding: 0.58rem 0.95rem !important;
}}
[data-testid="stTextInput"] input::placeholder {{
    color: #64748b !important;
}}
.dm-table-wrap {{
    width: 100%;
    overflow-x: auto;
    margin-top: 12px;
}}
.dm-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.92rem;
}}
.dm-table thead th {{
    text-align: left;
    color: {text_muted};
    font-weight: 600;
    font-size: 0.86rem;
    padding: 13px 14px;
    border-bottom: 1px solid {border_col};
    white-space: nowrap;
}}
.dm-table tbody td {{
    padding: 14px 14px;
    border-bottom: 1px solid {row_border};
    color: {text_primary};
    white-space: nowrap;
}}
.dm-table tbody td.dm-bold {{
    font-weight: 600;
    color: {"#f8fafc" if is_dark else "#0f172a"};
}}
.dm-table tbody td.dm-muted {{
    color: {text_muted};
}}
.dm-table tbody tr:hover {{
    background-color: {row_hover};
}}
.dm-table tbody tr:last-child td {{
    border-bottom: none;
}}
</style>
""", unsafe_allow_html=True)

    # Flash status message after rerun
    flash = st.session_state.pop("dm_status", None)
    if flash:
        kind, msg = flash
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        else:
            st.error(msg)

    has_raw = "df_raw" in st.session_state and not st.session_state.df_raw.empty
    has_clean = "df_clean" in st.session_state and not st.session_state.df_clean.empty
    active_df = st.session_state.df_clean if has_clean else (st.session_state.df_raw if has_raw else None)
    active_map = detect_columns(active_df) if active_df is not None else {}

    # ---------------- ROW 1: UPLOAD CARD + COLUMN IDENTIFICATION CARD ----------------
    col_up_card, col_id_card = st.columns([2.15, 1.05])

    with col_up_card:
        with st.container(border=True):
            st.markdown(f"""
<div style="text-align:center;padding:12px 8px 14px 8px;">
<div style="width:58px;height:58px;border-radius:15px;background:rgba(99,102,241,0.14);border:1px solid rgba(99,102,241,0.28);display:inline-flex;align-items:center;justify-content:center;margin-bottom:14px;">
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#818cf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 14.9A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.24"/><path d="M12 12v9"/><path d="m16 16-4-4-4 4"/></svg>
</div>
<div style="font-size:1.3rem;font-weight:700;color:{text_primary};line-height:1.25;">Upload Business Dataset (.csv, .xlsx, .xls)</div>
<div style="font-size:0.9rem;color:{text_muted};margin-top:6px;">Local Python/Pandas parsing • Multi-sheet Excel workbooks with matching headers are auto-merged.</div>
</div>
""", unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                "Upload Business Dataset",
                type=["csv", "xlsx", "xls"],
                key=f"dm_uploader_{st.session_state.dm_uploader_idx}",
                label_visibility="collapsed",
            )

            b_sp1, b_mid, b_sp2 = st.columns([0.8, 1.8, 0.8])
            with b_mid:
                sample_label = "Reset to Sample Dataset (All Sheets)" if has_raw else "⚡ Load Online Retail II (All Sheets)"
                load_local = st.button(sample_label, key="dm_load_sample", use_container_width=True)

            # Handle uploaded file safely
            if uploaded_file is not None:
                upload_id = f"{uploaded_file.name}_{uploaded_file.size}"
                if st.session_state.get("last_upload_id") != upload_id:
                    try:
                        fname = uploaded_file.name.lower()
                        sheets_loaded = 1
                        if fname.endswith(".csv"):
                            df_new = pd.read_csv(uploaded_file)
                        elif fname.endswith(".xls"):
                            try:
                                sheets = pd.read_excel(uploaded_file, sheet_name=None, engine="xlrd")
                                df_new, sheets_loaded = _merge_compatible_sheets(sheets)
                            except ImportError:
                                st.session_state.dm_status = (
                                    "error",
                                    "Install `xlrd` (`pip install xlrd`) to read `.xls` files, or save the file as `.xlsx`/`.csv`.",
                                )
                                st.session_state.last_upload_id = upload_id
                                st.rerun()
                        else:
                            sheets = pd.read_excel(uploaded_file, sheet_name=None)
                            df_new, sheets_loaded = _merge_compatible_sheets(sheets)

                        st.session_state.df_raw = df_new
                        st.session_state.pop("df_clean", None)
                        st.session_state.pop("dm_clean_summary", None)
                        st.session_state.pop("ml_forecast", None)
                        st.session_state["dm_demo_cols"] = []
                        st.session_state["dm_sheets_count"] = sheets_loaded
                        st.session_state.col_map = detect_columns(df_new)
                        st.session_state.dataset_name = uploaded_file.name
                        st.session_state.last_upload_id = upload_id
                        st.session_state.dm_version += 1
                        st.session_state.dm_page = 1
                        sheet_msg = f" ({sheets_loaded} sheets merged)" if sheets_loaded > 1 else ""
                        st.session_state.dm_status = (
                            "success",
                            f"Loaded `{uploaded_file.name}`{sheet_msg} — **{len(df_new):,}** rows. Click **Clean & Preprocess Data** below.",
                        )
                        add_log("DATA", f"Uploaded {uploaded_file.name} ({len(df_new):,} rows, {sheets_loaded} sheet(s))")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error reading file: {e}")

            # Handle Load / Reset Local Online Retail II Dataset (ALL matching sheets)
            if load_local:
                local_path = Path("data/online_retail_II.xlsx")
                if local_path.exists():
                    with st.spinner("Loading all sheets from Online Retail II (first load may take 30–60 sec)..."):
                        df_new, sheets_loaded = _load_local_retail_all_sheets_cached(str(local_path.resolve()))
                        df_new = df_new.copy()
                    st.session_state.df_raw = df_new
                    st.session_state.pop("df_clean", None)
                    st.session_state.pop("dm_clean_summary", None)
                    st.session_state.pop("ml_forecast", None)
                    st.session_state["dm_demo_cols"] = []
                    st.session_state["dm_sheets_count"] = sheets_loaded
                    st.session_state.col_map = detect_columns(df_new)
                    st.session_state.dataset_name = "online_retail_II.xlsx"
                    st.session_state.last_upload_id = "__local_sample_all__"
                    st.session_state.dm_uploader_idx += 1
                    st.session_state.dm_version += 1
                    st.session_state.dm_page = 1
                    sheet_msg = f" across **{sheets_loaded} merged sheets**" if sheets_loaded > 1 else ""
                    st.session_state.dm_status = (
                        "success",
                        f"Loaded Online Retail II (**{len(df_new):,}** rows{sheet_msg}). Now click **Clean & Preprocess Data** below.",
                    )
                    add_log("DATA", f"Loaded local online_retail_II.xlsx ({len(df_new):,} rows, {sheets_loaded} sheet(s))")
                    st.rerun()
                else:
                    st.warning("`data/online_retail_II.xlsx` not found. Verify the file is placed inside the `data/` folder.")

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    with col_id_card:
        with st.container(border=True):
            st.markdown(
                f"<div style='font-size:0.86rem;font-weight:700;letter-spacing:0.7px;color:{text_muted};text-transform:uppercase;margin-bottom:14px;'>Automatic Column Identification</div>",
                unsafe_allow_html=True,
            )

            col_specs = [
                ("InvoiceNo", "invoice"),
                ("InvoiceDate", "date"),
                ("StockCode", "stock_code"),
                ("Product", "product"),
                ("Category", "category"),
                ("Quantity", "quantity"),
                ("UnitPrice", "price"),
                ("Revenue", "revenue"),
                ("UnitCost", "cost"),
                ("Profit", "profit"),
                ("CustomerID", "customer"),
                ("Country", "country"),
            ]

            demo_cols = set(st.session_state.get("dm_demo_cols", [])) if has_clean else set()
            tiles_html = ['<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">']
            for label, key in col_specs:
                matched = active_map.get(key) if active_df is not None else None
                if matched:
                    if matched in demo_cols:
                        badge_bg, badge_fg, badge_txt = "rgba(245,158,11,0.16)", "#f59e0b", "EST"
                        title_attr = f"Estimated/derived demo column: {html.escape(str(matched))}"
                    else:
                        badge_bg, badge_fg, badge_txt = "rgba(16,185,129,0.16)", "#10b981", "OK"
                        title_attr = f"Detected column: {html.escape(str(matched))}"
                else:
                    badge_bg, badge_fg, badge_txt = "rgba(148,163,184,0.14)", "#64748b", "—"
                    title_attr = "Not found in current dataset" if active_df is not None else "No dataset loaded"

                tiles_html.append(
                    f'<div title="{title_attr}" style="background:{bg_tile};border:1px solid {border_col};border-radius:10px;padding:10px 12px;display:flex;align-items:center;justify-content:space-between;gap:6px;">'
                    f'<span style="font-size:0.86rem;font-weight:600;color:{text_primary};overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{label}</span>'
                    f'<span style="background:{badge_bg};color:{badge_fg};font-size:0.72rem;font-weight:700;padding:2px 8px;border-radius:6px;flex-shrink:0;">{badge_txt}</span>'
                    f'</div>'
                )
            tiles_html.append("</div>")
            st.markdown("".join(tiles_html), unsafe_allow_html=True)

    # ---------------- ROW 2: 4 BIG HEALTH KPI CARDS ----------------
    health = None
    if active_df is not None:
        cache_key = f"{st.session_state.dm_version}_{'clean' if has_clean else 'raw'}"
        cache = st.session_state.dm_health_cache
        if cache_key not in cache:
            cache.clear()
            cache[cache_key] = _compute_health(active_df, active_map)
        health = cache[cache_key]

    d_name = st.session_state.get("dataset_name", "Dataset")
    short_d_name = d_name if len(d_name) <= 20 else d_name[:18] + "…"
    sheets_cnt = int(st.session_state.get("dm_sheets_count", 1))

    icon_rows = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/></svg>'
    icon_user = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><line x1="17" x2="22" y1="8" y2="13"/><line x1="22" x2="17" y1="8" y2="13"/></svg>'
    icon_dup = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>'
    icon_warn = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>'

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        if health:
            sh_txt = f" • {sheets_cnt} sh" if sheets_cnt > 1 else ""
            m_txt = f" • {health['months_count']} mo" if health["months_count"] else ""
            c_txt = " (Clean)" if has_clean else ""
            st.markdown(_kpi_card_html(
                "Total Rows",
                f"{health['total_rows']:,}",
                f"{short_d_name}{sh_txt}{m_txt}{c_txt}",
                "green",
                icon_rows, "rgba(99,102,241,0.16)", "#818cf8", is_dark,
            ), unsafe_allow_html=True)
        else:
            st.markdown(_kpi_card_html(
                "Total Rows", "—", "Awaiting dataset", "muted",
                icon_rows, "rgba(99,102,241,0.16)", "#818cf8", is_dark,
            ), unsafe_allow_html=True)

    with k2:
        if health and health["has_cust_col"]:
            mc = health["missing_cust"]
            if mc > 0:
                mc_badge, mc_style = "Needs labeling", "red"
            elif has_clean and health["labeled_guests"] > 0:
                mc_badge, mc_style = f"{health['labeled_guests']:,} labeled Guest", "green"
            else:
                mc_badge, mc_style = "All labeled", "green"
            st.markdown(_kpi_card_html(
                "Missing CustomerID",
                f"{mc:,}",
                mc_badge,
                mc_style,
                icon_user, "rgba(245,158,11,0.16)", "#f59e0b", is_dark,
            ), unsafe_allow_html=True)
        else:
            st.markdown(_kpi_card_html(
                "Missing CustomerID",
                "—",
                "Col not found" if health else "Awaiting dataset",
                "muted",
                icon_user, "rgba(245,158,11,0.16)", "#f59e0b", is_dark,
            ), unsafe_allow_html=True)

    with k3:
        if health:
            dc = health["dup_count"]
            st.markdown(_kpi_card_html(
                "Duplicate Records",
                f"{dc:,}",
                "Detected" if dc > 0 else "Clean",
                "red" if dc > 0 else "green",
                icon_dup, "rgba(20,184,166,0.16)", "#2dd4bf", is_dark,
            ), unsafe_allow_html=True)
        else:
            st.markdown(_kpi_card_html(
                "Duplicate Records", "—", "Awaiting dataset", "muted",
                icon_dup, "rgba(20,184,166,0.16)", "#2dd4bf", is_dark,
            ), unsafe_allow_html=True)

    with k4:
        if health and health["neg_count"] is not None:
            nc = health["neg_count"]
            st.markdown(_kpi_card_html(
                "Negative / Cancelled",
                f"{nc:,}",
                "Returns found" if nc > 0 else "Clean",
                "red" if nc > 0 else "green",
                icon_warn, "rgba(99,102,241,0.16)", "#818cf8", is_dark,
            ), unsafe_allow_html=True)
        else:
            st.markdown(_kpi_card_html(
                "Negative / Cancelled",
                "—",
                "Qty/Price missing" if health else "Awaiting dataset",
                "muted",
                icon_warn, "rgba(99,102,241,0.16)", "#818cf8", is_dark,
            ), unsafe_allow_html=True)

    # ---------------- ROW 3: CLEANING ACTION BAR ----------------
    with st.container(border=True):
        c_text, c_btn = st.columns([3.3, 1.15], vertical_alignment="center")
        with c_text:
            clean_summary = st.session_state.get("dm_clean_summary")
            extra_html = ""
            if has_clean and clean_summary:
                np_cnt = clean_summary.get("nonprod_removed", 0)
                np_txt = f" • {np_cnt:,} fee rows" if np_cnt > 0 else ""
                extra_html = (
                    f"<span style='display:inline-block;margin-left:10px;background:rgba(16,185,129,0.14);"
                    f"color:#10b981;font-size:0.78rem;font-weight:700;padding:3px 10px;border-radius:999px;'>"
                    f"Cleaned • {clean_summary['removed']:,} removed{np_txt}</span>"
                )
            st.markdown(f"""
<div style="font-size:0.98rem;color:{text_muted};line-height:1.45;">
<span style="font-weight:700;color:{text_primary};">Data Cleaning &amp; Preprocessing:</span>
&nbsp;Deduplicate rows, remove negative/cancelled quantities, filter service fees, and label missing CustomerIDs.{extra_html}
</div>
""", unsafe_allow_html=True)
        with c_btn:
            st.markdown('<span class="dm-green-btn"></span>', unsafe_allow_html=True)
            do_clean = st.button(
                "✨ Clean & Preprocess Data",
                key="dm_clean_btn",
                disabled=not has_raw,
                use_container_width=True,
            )

        cb1, cb2 = st.columns(2)
        with cb1:
            filter_nonprod = st.checkbox(
                "Remove non-product / fee rows (POST, DOT, M, BANK CHARGES, ADJUST, etc.)",
                value=True,
                key="dm_filter_nonprod",
                help="Removes postage, manual adjustments, and bank fee rows so sales analytics and ML forecasts stay accurate.",
            )
        with cb2:
            enrich_demo = st.checkbox(
                "Auto-fill missing Category & Demo UnitCost/Profit (Est. 58% cost / 42% margin)",
                value=True,
                key="dm_enrich_demo",
                help="If your uploaded file already contains these columns, original values are kept untouched.",
            )

    if do_clean and has_raw:
        with st.spinner("Cleaning and preprocessing dataset..."):
            raw_len = len(st.session_state.df_raw)
            df_clean, updated_map, nonprod_removed = _clean_dataframe(
                st.session_state.df_raw,
                enrich_demo=enrich_demo,
                filter_nonprod=filter_nonprod,
            )
            removed = raw_len - len(df_clean)
            st.session_state.df_clean = df_clean
            st.session_state.col_map = updated_map
            st.session_state.pop("ml_forecast", None)
            st.session_state.dm_version += 1
            st.session_state.dm_page = 1
            st.session_state.dm_clean_summary = {
                "raw": raw_len,
                "clean": len(df_clean),
                "removed": removed,
                "nonprod_removed": nonprod_removed,
            }
            demo_cols_added = st.session_state.get("dm_demo_cols", [])
            est_note = (
                f" Demo columns added: {', '.join(demo_cols_added)} (EST)."
                if demo_cols_added
                else ""
            )
            np_note = f" Includes {nonprod_removed:,} non-product/fee rows." if nonprod_removed > 0 else ""
            st.session_state.dm_status = (
                "success",
                f"Done! **{len(df_clean):,}** valid rows ready with `Revenue` ({removed:,} rows removed).{np_note}{est_note}",
            )
            add_log("CLEAN", f"Cleaned dataset: {len(df_clean):,} valid rows ({removed:,} removed, {nonprod_removed:,} fee rows)")
        st.rerun()

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 4: DATASET PREVIEW TABLE WITH SEARCH & PAGINATION ----------------
    with st.container(border=True):
        if active_df is None:
            p_left, p_right = st.columns([2.5, 1.2], vertical_alignment="center")
            with p_left:
                st.markdown(
                    f"<div style='font-size:1.25rem;font-weight:700;color:{text_primary};'>Dataset Preview (0 matching rows)</div>",
                    unsafe_allow_html=True,
                )
            with p_right:
                st.text_input(
                    "Search",
                    placeholder="Search product, invoice, country...",
                    key="dm_search_empty",
                    disabled=True,
                    label_visibility="collapsed",
                )
            st.markdown(f"""
<div style="height:260px;border:1.5px dashed {border_dash};border-radius:14px;background:{bg_tile};display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;margin-top:14px;padding:20px;">
<div style="font-size:1.05rem;font-weight:700;color:{text_primary};">No Dataset Loaded Yet</div>
<div style="font-size:0.88rem;color:{text_muted};margin-top:6px;">Upload a CSV/Excel file above or click <b>Load Online Retail II (All Sheets)</b>.</div>
</div>
""", unsafe_allow_html=True)
            return

        # Filter + Pagination
        search_val = st.session_state.get("dm_search_input", "")
        if search_val != st.session_state.dm_last_search:
            st.session_state.dm_page = 1
            st.session_state.dm_last_search = search_val

        view_df = active_df
        if search_val.strip():
            q = search_val.strip()
            search_cols = [
                active_map.get(k)
                for k in ("product", "invoice", "stock_code", "country", "category", "customer")
                if active_map.get(k) and active_map.get(k) in active_df.columns
            ]
            if search_cols:
                mask = pd.Series(False, index=active_df.index)
                for sc in search_cols:
                    mask = mask | active_df[sc].astype(str).str.contains(q, case=False, na=False, regex=False)
                view_df = active_df[mask]

        total_matching = len(view_df)
        page_size = 12
        total_pages = max(1, math.ceil(total_matching / page_size))
        curr_page = min(max(1, int(st.session_state.dm_page)), total_pages)
        st.session_state.dm_page = curr_page

        p_left, p_right = st.columns([2.4, 1.25], vertical_alignment="center")
        with p_left:
            st.markdown(
                f"<div style='font-size:1.25rem;font-weight:700;color:{text_primary};'>Dataset Preview ({total_matching:,} matching rows)</div>",
                unsafe_allow_html=True,
            )
        with p_right:
            st.text_input(
                "Search",
                placeholder="Search product, invoice, country...",
                key="dm_search_input",
                label_visibility="collapsed",
            )

        start_idx = (curr_page - 1) * page_size
        page_df = view_df.iloc[start_idx : start_idx + page_size]

        symbol, rate = get_currency_info()
        preferred = [
            ("InvoiceNo", active_map.get("invoice"), "text"),
            ("InvoiceDate", active_map.get("date"), "date"),
            ("Product", active_map.get("product"), "bold"),
            ("Category", active_map.get("category"), "text"),
            ("Quantity", active_map.get("quantity"), "qty"),
            ("UnitPrice", active_map.get("price"), "money"),
            ("UnitCost", active_map.get("cost"), "money"),
            ("Revenue", active_map.get("revenue"), "money"),
            ("Profit", active_map.get("profit"), "money"),
            ("CustomerID", active_map.get("customer"), "cust"),
            ("Country", active_map.get("country"), "text"),
        ]
        display_cols = []
        has_rev_col = bool(active_map.get("revenue") and active_map.get("revenue") in active_df.columns)
        for label, col_name, kind in preferred:
            if col_name and col_name in active_df.columns:
                if label == "UnitPrice" and has_rev_col:
                    continue
                display_cols.append((label, col_name, kind))

        if not display_cols:
            display_cols = [(c, c, "text") for c in list(active_df.columns)[:9]]

        if page_df.empty:
            st.markdown(
                f"<div style='padding:40px 16px;text-align:center;color:{text_muted};font-size:0.95rem;'>No matching rows found for `{html.escape(search_val)}`.</div>",
                unsafe_allow_html=True,
            )
        else:
            thead_html = "".join(f"<th>{html.escape(lbl)}</th>" for lbl, _, _ in display_cols)
            rows_html = []
            for _, row in page_df.iterrows():
                tds = []
                for lbl, col_name, kind in display_cols:
                    raw_val = row[col_name]
                    disp = _format_cell(raw_val, kind, symbol, rate)
                    safe = html.escape(disp)
                    cls = " class='dm-bold'" if kind == "bold" else (" class='dm-muted'" if disp == "—" else "")
                    tds.append(f"<td{cls}>{safe}</td>")
                rows_html.append(f"<tr>{''.join(tds)}</tr>")

            table_html = (
                f'<div class="dm-table-wrap"><table class="dm-table">'
                f'<thead><tr>{thead_html}</tr></thead>'
                f'<tbody>{"".join(rows_html)}</tbody>'
                f'</table></div>'
            )
            st.markdown(table_html, unsafe_allow_html=True)

        st.markdown(
            f"<hr style='border:none;border-top:1px solid {border_col};margin:14px 0 12px 0;'/>",
            unsafe_allow_html=True,
        )

        pg_left, pg_spacer, pg_prev, pg_next = st.columns(
            [2.0, 2.8, 0.72, 0.72],
            vertical_alignment="center",
        )
        with pg_left:
            st.markdown(
                f"<div style='font-size:0.9rem;color:{text_muted};'>Page <b style='color:{text_primary};'>{curr_page}</b> of <b style='color:{text_primary};'>{total_pages:,}</b></div>",
                unsafe_allow_html=True,
            )
        with pg_prev:
            if st.button("Prev", key="dm_prev_btn", disabled=(curr_page <= 1), use_container_width=True):
                st.session_state.dm_page = curr_page - 1
                st.rerun()
        with pg_next:
            if st.button("Next", key="dm_next_btn", disabled=(curr_page >= total_pages), use_container_width=True):
                st.session_state.dm_page = curr_page + 1
                st.rerun()
