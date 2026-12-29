import html
import math
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# Currency conversion rates (Base: GBP since Online Retail II is in GBP)
CURRENCY_RATES = {
    "₹ INR": ("₹", 105.0),
    "$ USD": ("$", 1.27),
    "£ GBP": ("£", 1.0),
    "€ EUR": ("€", 1.17),
}


def get_currency_info():
    curr = st.session_state.get("currency", "₹ INR")
    return CURRENCY_RATES.get(curr, ("₹", 105.0))


def format_money(value, symbol):
    abs_val = abs(value)
    if symbol == "₹":
        if abs_val >= 1e7:
            return f"{symbol}{value / 1e7:,.2f}Cr"
        elif abs_val >= 1e5:
            return f"{symbol}{value / 1e5:,.2f}L"
        elif abs_val >= 1e3:
            return f"{symbol}{value:,.0f}"
        return f"{symbol}{value:,.2f}"
    else:
        if abs_val >= 1e6:
            return f"{symbol}{value / 1e6:,.2f}M"
        elif abs_val >= 1e3:
            return f"{symbol}{value / 1e3:,.1f}K"
        return f"{symbol}{value:,.2f}"


def _format_table_money(value, symbol):
    if pd.isna(value):
        return "—"
    num = float(value)
    if abs(num) >= 100 or symbol == "₹":
        return f"{symbol}{num:,.0f}"
    return f"{symbol}{num:,.2f}"


def _format_units(value):
    if value >= 1e6:
        return f"{value / 1e6:,.2f}M units sold"
    return f"{int(round(value)):,} units sold"


def _nice_ticks(max_val, symbol, n_ticks=5):
    if max_val <= 0:
        return [0, 1], [f"{symbol}0", f"{symbol}1"]
    target = (max_val * 1.15) / (n_ticks - 1)
    mag = 10 ** math.floor(math.log10(target))
    norm = target / mag
    if norm <= 1:
        step = 1 * mag
    elif norm <= 2:
        step = 2 * mag
    elif norm <= 2.5:
        step = 2.5 * mag
    elif norm <= 5:
        step = 5 * mag
    else:
        step = 10 * mag
    top = math.ceil((max_val * 1.1) / step) * step
    vals = []
    v = 0.0
    while v <= top + step * 0.01:
        vals.append(v)
        v += step
    labels = []
    for val in vals:
        if val == 0:
            labels.append(f"{symbol}0")
        elif symbol == "₹":
            if val >= 1e7:
                labels.append(f"{symbol}{round(val / 1e7, 2):g}Cr")
            elif val >= 1e5:
                labels.append(f"{symbol}{round(val / 1e5, 2):g}L")
            else:
                labels.append(f"{symbol}{val:,.0f}")
        else:
            if val >= 1e6:
                labels.append(f"{symbol}{round(val / 1e6, 2):g}M")
            elif val >= 1e3:
                labels.append(f"{symbol}{round(val / 1e3, 1):g}K")
            else:
                labels.append(f"{symbol}{val:,.0f}")
    return vals, labels


def _kpi_card_html(title, value, badge_text, badge_style, icon_text, icon_bg, icon_color, is_dark):
    bg = "#0e1526" if is_dark else "#ffffff"
    border = "#1e2942" if is_dark else "#e2e8f0"
    title_col = "#94a3b8" if is_dark else "#475569"
    val_col = "#f8fafc" if is_dark else "#0f172a"

    badge_map = {
        "green": ("rgba(16,185,129,0.16)", "#10b981"),
        "teal": ("rgba(20,184,166,0.16)", "#2dd4bf"),
        "red": ("rgba(244,63,94,0.16)", "#fb7185"),
        "muted": ("rgba(148,163,184,0.16)", "#94a3b8"),
    }
    b_bg, b_col = badge_map.get(badge_style, badge_map["muted"])

    return f"""
<div style="background:{bg};border:1px solid {border};border-radius:16px;padding:22px 24px;min-height:178px;display:flex;flex-direction:column;justify-content:space-between;margin-bottom:20px;">
<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
<span style="font-size:1rem;color:{title_col};font-weight:500;">{title}</span>
<span style="width:40px;height:40px;border-radius:11px;background:{icon_bg};color:{icon_color};display:inline-flex;align-items:center;justify-content:center;font-size:1.18rem;font-weight:700;flex-shrink:0;">{icon_text}</span>
</div>
<div style="font-size:clamp(1.65rem,2.2vw,2.5rem);font-weight:800;color:{val_col};letter-spacing:-0.5px;margin:14px 0 12px 0;line-height:1.1;white-space:nowrap;">{value}</div>
<div>
<span style="display:inline-block;background:{b_bg};color:{b_col};font-size:0.84rem;font-weight:600;padding:5px 13px;border-radius:999px;">{badge_text}</span>
</div>
</div>
"""


def _mini_stat_html(label, value, val_color, is_dark):
    bg = "#0e1526" if is_dark else "#ffffff"
    border = "#1e2942" if is_dark else "#e2e8f0"
    return f"""
<div style="background:{bg};border:1px solid {border};border-radius:14px;padding:18px 20px;min-height:94px;margin-top:14px;display:flex;flex-direction:column;justify-content:center;">
<div style="font-size:0.78rem;font-weight:700;letter-spacing:0.65px;color:#64748b;text-transform:uppercase;">{label}</div>
<div style="font-size:1.42rem;font-weight:800;color:{val_color};margin-top:6px;line-height:1.15;">{value}</div>
</div>
"""


def _empty_placeholder_html(title, subtitle, height=260, is_dark=True):
    border = "#283552" if is_dark else "#cbd5e1"
    bg = "rgba(148,163,184,0.04)" if is_dark else "#f8fafc"
    t_col = "#cbd5e1" if is_dark else "#334155"
    s_col = "#64748b" if is_dark else "#64748b"
    return f"""
<div style="height:{height}px;border:1.5px dashed {border};border-radius:14px;background:{bg};display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:22px;margin-top:8px;">
<div style="font-size:1.08rem;font-weight:700;color:{t_col};">{title}</div>
<div style="font-size:0.9rem;color:{s_col};margin-top:8px;max-width:380px;line-height:1.5;">{subtitle}</div>
</div>
"""


def _make_short_labels(series: pd.Series, max_len: int = 18) -> list[str]:
    short_labels = []
    used = set()
    for idx, raw_name in enumerate(series.astype(str)):
        clean = raw_name.strip()
        lbl = clean if len(clean) <= max_len else clean[: max_len - 2].rstrip() + "…"
        if lbl in used:
            lbl = f"{lbl} ({idx + 1})"
        used.add(lbl)
        short_labels.append(lbl)
    return short_labels


def _clean_customer_id_str(series: pd.Series) -> pd.Series:
    def _fmt_one(val):
        if pd.isna(val):
            return ""
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        s = str(val).strip()
        if s.endswith(".0") and s[:-2].isdigit():
            return s[:-2]
        return s

    return series.map(_fmt_one)


def render_overview(add_log):
    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    text_primary = "#f1f5f9" if is_dark else "#0f172a"
    text_muted = "#94a3b8" if is_dark else "#475569"
    grid_col = "rgba(148,163,184,0.14)" if is_dark else "rgba(15,23,42,0.09)"
    card_bg = "#0e1526" if is_dark else "#ffffff"
    border_col = "#1e2942" if is_dark else "#e2e8f0"

    symbol, rate = get_currency_info()
    has_data = "df_clean" in st.session_state and not st.session_state.df_clean.empty

    # Defaults when no data is loaded yet
    rev_str, rev_badge, rev_style = "—", "Upload data (M1)", "muted"
    profit_str, profit_badge, profit_style = "—", "Cost col pending", "muted"
    ord_str, ord_badge = "—", "Pending dataset"
    aov_str, aov_badge = "—", "Pending dataset"
    row_count_str = "0 rows"
    monthly = None
    top5 = None
    cat_col = None
    df = None
    demo_cols = st.session_state.get("dm_demo_cols", [])

    if has_data:
        df = st.session_state.df_clean.copy()
        col_map = st.session_state.get("col_map", {})
        df["Converted_Revenue"] = pd.to_numeric(df["Revenue"], errors="coerce").fillna(0.0) * rate

        date_col = col_map.get("date")
        product_col = col_map.get("product")
        qty_col = col_map.get("quantity")
        invoice_col = col_map.get("invoice")

        cat_col = col_map.get("category") or next(
            (c for c in df.columns if any(k in c.lower() for k in ["category", "dept", "segment"])),
            None,
        )

        total_rev = float(df["Converted_Revenue"].sum())
        total_orders = int(df[invoice_col].nunique()) if invoice_col and invoice_col in df.columns else len(df)
        aov = total_rev / total_orders if total_orders > 0 else 0.0
        total_units = float(pd.to_numeric(df[qty_col], errors="coerce").sum()) if qty_col and qty_col in df.columns else 0.0

        profit_col = col_map.get("profit")
        if profit_col and profit_col in df.columns:
            total_profit = float(pd.to_numeric(df[profit_col], errors="coerce").sum() * rate)
            margin_pct = (total_profit / total_rev * 100) if total_rev > 0 else 0.0
            profit_str = format_money(total_profit, symbol)
            is_est = profit_col in demo_cols
            profit_badge = f"{margin_pct:.1f}% Margin (Est.)" if is_est else f"{margin_pct:.1f}% Margin"
            profit_style = "green" if margin_pct >= 0 else "red"

        rev_str = format_money(total_rev, symbol)
        ord_str = f"{total_orders:,}"
        aov_str = format_money(aov, symbol)
        aov_badge = _format_units(total_units) if qty_col and qty_col in df.columns else "Avg per order"
        row_count_str = f"{len(df):,} rows"

        if date_col and date_col in df.columns:
            df["Month"] = df[date_col].dt.to_period("M").astype(str)
            monthly = (
                df.groupby("Month", as_index=False)["Converted_Revenue"]
                .sum()
                .sort_values("Month")
            )
            monthly["MonthLabel"] = pd.to_datetime(monthly["Month"]).dt.strftime("%b %Y")
            n_months = len(monthly)
            ord_badge = f"{n_months} months tracked"

            if n_months >= 2 and monthly["Converted_Revenue"].iloc[-2] > 0:
                prev_m = monthly["Converted_Revenue"].iloc[-2]
                curr_m = monthly["Converted_Revenue"].iloc[-1]
                mom_pct = ((curr_m - prev_m) / prev_m) * 100
                sign = "+" if mom_pct >= 0 else ""
                rev_badge = f"{sign}{mom_pct:.1f}% vs prev mo"
                rev_style = "green" if mom_pct >= 0 else "red"
            else:
                rev_badge = f"{n_months} month tracked"
                rev_style = "teal"
        else:
            ord_badge = "Date col missing"

        if product_col and product_col in df.columns:
            top5 = (
                df.groupby(product_col, as_index=False)["Converted_Revenue"]
                .sum()
                .nlargest(5, "Converted_Revenue")
            )

    else:
        st.info("ℹ️ **Data Management (M1)** mein jaakar apna dataset load aur clean karein — uske baad saare real KPIs aur charts yahan live dikhenge.")

    # ---------------- ROW 1: 5 BIG KPI CARDS ----------------
    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        st.markdown(_kpi_card_html(
            "Total Revenue", rev_str, rev_badge, rev_style,
            symbol, "rgba(99,102,241,0.18)", "#818cf8", is_dark,
        ), unsafe_allow_html=True)

    with k2:
        st.markdown(_kpi_card_html(
            "Total Profit", profit_str, profit_badge, profit_style,
            symbol, "rgba(16,185,129,0.16)", "#10b981", is_dark,
        ), unsafe_allow_html=True)

    with k3:
        st.markdown(_kpi_card_html(
            "Total Orders", ord_str, ord_badge, "teal" if has_data else "muted",
            "🛍", "rgba(20,184,166,0.16)", "#2dd4bf", is_dark,
        ), unsafe_allow_html=True)

    with k4:
        st.markdown(_kpi_card_html(
            "Avg Order Value", aov_str, aov_badge, "green" if has_data else "muted",
            "💳", "rgba(245,158,11,0.18)", "#f59e0b", is_dark,
        ), unsafe_allow_html=True)

    with k5:
        st.markdown(_kpi_card_html(
            "Next 30D Forecast", "—", "M5 Pending", "muted",
            "↗", "rgba(99,102,241,0.18)", "#818cf8", is_dark,
        ), unsafe_allow_html=True)

    # ---------------- ROW 2: BIG REVENUE TREND + AI BRIEFING ----------------
    left_col, right_col = st.columns([1.88, 1.0])

    with left_col:
        with st.container(border=True):
            h_left, h_right = st.columns([2.7, 1.15], vertical_alignment="center")
            with h_left:
                st.markdown(f"""
<div style="font-size:1.32rem;font-weight:700;color:{text_primary};line-height:1.25;">Historical Monthly Revenue &amp; 3-Month ML Forecast</div>
<div style="font-size:0.92rem;color:{text_muted};margin-top:4px;">Best Model: <span style="color:#38bdf8;font-weight:600;">Pending (M5)</span> • Confidence band M5 mein judega</div>
""", unsafe_allow_html=True)
            with h_right:
                if st.button("Explore ML Engine →", key="btn_explore_ml", use_container_width=True):
                    st.session_state.selected_page = "Future Predictions"
                    st.rerun()

            if monthly is not None and not monthly.empty:
                max_rev = float(monthly["Converted_Revenue"].max())
                y_vals, y_labels = _nice_ticks(max_rev, symbol)
                custom_rev = [format_money(v, symbol) for v in monthly["Converted_Revenue"]]

                fig_line = go.Figure()
                fig_line.add_trace(go.Scatter(
                    x=monthly["MonthLabel"],
                    y=monthly["Converted_Revenue"],
                    mode="lines+markers",
                    name="Actual Revenue",
                    line=dict(color="#6366f1", width=3.5),
                    marker=dict(size=9, color="#6366f1", line=dict(color=card_bg, width=2)),
                    customdata=custom_rev,
                    hovertemplate="%{x}<br><b>%{customdata}</b><extra>Actual Revenue</extra>",
                ))

                fig_line.update_layout(
                    height=430,
                    margin=dict(l=16, r=18, t=24, b=62),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=text_muted, size=13.5),
                    xaxis=dict(
                        showgrid=False,
                        tickfont=dict(color=text_muted, size=13),
                        linecolor=border_col,
                    ),
                    yaxis=dict(
                        tickvals=y_vals,
                        ticktext=y_labels,
                        gridcolor=grid_col,
                        zeroline=False,
                        tickfont=dict(color=text_muted, size=13),
                    ),
                    legend=dict(
                        orientation="h",
                        yanchor="top",
                        y=-0.16,
                        xanchor="left",
                        x=0,
                        font=dict(color=text_muted, size=13.5),
                    ),
                    hovermode="x unified",
                )
                st.plotly_chart(fig_line, use_container_width=True, config={"displayModeBar": False})
                st.markdown(
                    f"<div style='font-size:0.86rem;color:{text_muted};margin-top:-8px;'>"
                    f"<span style='color:#6366f1;font-weight:700;'>●</span> Actual Revenue (Live) &nbsp;&nbsp;•&nbsp;&nbsp; "
                    f"<span style='color:#06b6d4;font-weight:700;'>┄</span> ML Forecast &amp; 95% Confidence Band: <i>Module 5 (Pending)</i></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(_empty_placeholder_html(
                    "Monthly Revenue Chart Empty",
                    "Data Management (M1) se dataset clean karne par actual revenue line yahan dikhegi. ML forecast M5 mein add hoga.",
                    height=405,
                    is_dark=is_dark,
                ), unsafe_allow_html=True)

    with right_col:
        with st.container(border=True):
            st.markdown("""
<div style="display:flex;align-items:center;gap:8px;font-size:1.12rem;font-weight:700;color:#818cf8;margin-bottom:10px;">
<span>✨</span><span>AI Copilot Executive Briefing</span>
</div>
""", unsafe_allow_html=True)
            st.markdown(_empty_placeholder_html(
                "AI Briefing Placeholder",
                "Gemini API summary, top SKU insights aur PDF citations yahan aayenge jab Module 3/6 (AI Chatbot) aur Module 4 (RAG) connect honge.",
                height=210,
                is_dark=is_dark,
            ), unsafe_allow_html=True)
            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
            if st.button("🤖  Open Unified AI Copilot", key="btn_open_copilot", type="primary", use_container_width=True):
                st.session_state.selected_page = "AI Chatbot"
                st.rerun()

        # 2x2 Big Mini Status Grid
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.markdown(_mini_stat_html("DATA MODULE", row_count_str, "#10b981" if has_data else "#94a3b8", is_dark), unsafe_allow_html=True)
        with r1c2:
            st.markdown(_mini_stat_html("RAG INDEX", "0 chunks", "#818cf8", is_dark), unsafe_allow_html=True)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.markdown(_mini_stat_html("BEST MODEL R²", "—", "#06b6d4", is_dark), unsafe_allow_html=True)
        with r2c2:
            st.markdown(_mini_stat_html("DECLINE ALERTS", "—", "#fb7185", is_dark), unsafe_allow_html=True)

    st.markdown("<div style='height:22px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 3: BIG TOP 5 PRODUCTS + REVENUE BY CATEGORY ----------------
    b_left, b_right = st.columns([1.15, 1.0])

    with b_left:
        with st.container(border=True):
            st.markdown(
                f"<div style='font-size:1.32rem;font-weight:700;color:{text_primary};margin-bottom:10px;'>Top 5 Products by Revenue</div>",
                unsafe_allow_html=True,
            )

            if top5 is not None and not top5.empty:
                product_col = st.session_state.col_map.get("product")
                plot_df = top5.iloc[::-1].copy()
                short_labels = _make_short_labels(plot_df[product_col], max_len=24)

                palette = ["#f59e0b", "#10b981", "#06b6d4", "#818cf8", "#6366f1"]
                bar_colors = palette[:len(plot_df)][::-1]
                max_p = float(plot_df["Converted_Revenue"].max())
                x_vals, x_labels = _nice_ticks(max_p, symbol)
                formatted_vals = [format_money(v, symbol) for v in plot_df["Converted_Revenue"]]

                fig_bar = go.Figure(go.Bar(
                    x=plot_df["Converted_Revenue"],
                    y=short_labels,
                    orientation="h",
                    marker=dict(color=bar_colors, line=dict(width=0)),
                    customdata=list(zip(plot_df[product_col].astype(str), formatted_vals)),
                    hovertemplate="<b>%{customdata[0]}</b><br>Revenue: %{customdata[1]}<extra></extra>",
                ))
                fig_bar.update_layout(
                    height=395,
                    margin=dict(l=12, r=24, t=14, b=28),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=text_muted, size=13),
                    xaxis=dict(
                        tickvals=x_vals,
                        ticktext=x_labels,
                        gridcolor=grid_col,
                        zeroline=False,
                        tickfont=dict(color=text_muted, size=13),
                    ),
                    yaxis=dict(
                        showgrid=False,
                        tickfont=dict(color=text_primary, size=13.5),
                    ),
                    bargap=0.25,
                )
                st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
            else:
                st.markdown(_empty_placeholder_html(
                    "Top 5 Products Empty",
                    "Dataset load aur clean hone ke baad top 5 products by revenue yahan dikhenge.",
                    height=365,
                    is_dark=is_dark,
                ), unsafe_allow_html=True)

    with b_right:
        with st.container(border=True):
            cat_is_est = bool(has_data and cat_col and cat_col in demo_cols)
            cat_tag = (
                " <span style='font-size:0.78rem;font-weight:600;color:#f59e0b;margin-left:6px;'>(Est.)</span>"
                if cat_is_est
                else ""
            )
            st.markdown(
                f"<div style='font-size:1.32rem;font-weight:700;color:{text_primary};margin-bottom:10px;'>"
                f"Revenue by Category{cat_tag}</div>",
                unsafe_allow_html=True,
            )

            if has_data and cat_col is not None:
                cat_df = (
                    df.groupby(cat_col, as_index=False)["Converted_Revenue"]
                    .sum()
                    .sort_values("Converted_Revenue", ascending=False)
                )
                if len(cat_df) > 5:
                    top_c = cat_df.head(4)
                    other_val = cat_df.iloc[4:]["Converted_Revenue"].sum()
                    cat_df = pd.concat(
                        [top_c, pd.DataFrame([{cat_col: "Other", "Converted_Revenue": other_val}])],
                        ignore_index=True,
                    )

                cat_colors = ["#6366f1", "#06b6d4", "#10b981", "#f59e0b", "#f43f5e"]
                fig_pie = go.Figure(go.Pie(
                    labels=cat_df[cat_col].astype(str),
                    values=cat_df["Converted_Revenue"],
                    hole=0.56,
                    marker=dict(colors=cat_colors[:len(cat_df)], line=dict(color=card_bg, width=2.5)),
                    textinfo="percent",
                    textposition="inside",
                    insidetextfont=dict(color="#ffffff", size=14.5),
                ))
                fig_pie.update_layout(
                    height=395,
                    margin=dict(l=12, r=12, t=14, b=28),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(
                        orientation="h",
                        yanchor="top",
                        y=-0.04,
                        xanchor="center",
                        x=0.5,
                        font=dict(color=text_muted, size=13.5),
                    ),
                )
                st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})
            else:
                st.markdown(_empty_placeholder_html(
                    "Category Column Pending",
                    "Online Retail II dataset mein default Category column nahi hota. Data Management mein auto-fill checkbox ON karke clean karein ya Category wali file upload karein.",
                    height=365,
                    is_dark=is_dark,
                ), unsafe_allow_html=True)

    # ---------------- FOOTER ----------------
    st.markdown(f"""
<div style="border-top:1px solid {border_col};margin-top:24px;padding-top:16px;display:flex;justify-content:space-between;align-items:center;font-size:0.86rem;color:{text_muted};flex-wrap:wrap;gap:10px;">
<div><span style="color:#818cf8;font-weight:700;">Local Mode</span> — M1 (Data Cleaning) &amp; M2 (Analytics) real data par chal rahe hain; ML Forecast, RAG &amp; Chatbot abhi placeholders hain (missing Category/Cost/Profit demo ke liye EST mark honge).</div>
<div style="white-space:nowrap;">NEXUS AI v1.0</div>
</div>
""", unsafe_allow_html=True)


def render_business_analytics(add_log):
    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    text_primary = "#f1f5f9" if is_dark else "#0f172a"
    text_muted = "#94a3b8" if is_dark else "#475569"
    muted_dim = "#64748b" if is_dark else "#64748b"
    border_col = "#1e2942" if is_dark else "#e2e8f0"
    row_border = "#182238" if is_dark else "#e2e8f0"
    grid_col = "rgba(148,163,184,0.12)" if is_dark else "rgba(15,23,42,0.08)"
    vgrid_col = "rgba(148,163,184,0.07)" if is_dark else "rgba(15,23,42,0.05)"
    row_hover = "rgba(99,102,241,0.08)" if is_dark else "#f1f5f9"
    input_bg = "#0b1120" if is_dark else "#f8fafc"
    card_bg = "#0e1526" if is_dark else "#ffffff"
    cust_id_col_css = "#818cf8" if is_dark else "#4f46e5"

    if "df_clean" not in st.session_state or st.session_state.df_clean.empty:
        st.warning("⚠️ Pehle **Data Management (M1)** page par jaakar dataset load aur clean karein.")
        return

    # Scoped CSS for Filter Dropdowns & Top 10 Customers SaaS Table
    st.markdown(f"""
<style>
.st-key-ba_time_filter [data-testid="stSelectbox"] > div > div,
.st-key-ba_cat_filter [data-testid="stSelectbox"] > div > div,
.st-key-ba_reg_filter [data-testid="stSelectbox"] > div > div,
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stSelectbox"] > div > div {{
    background-color: {input_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 10px !important;
    min-height: 40px !important;
    height: 40px !important;
}}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stDateInput"] input {{
    background-color: {input_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 10px !important;
    color: {text_primary} !important;
}}
.ba-table-wrap {{
    width: 100%;
    overflow-x: auto;
    margin-top: 10px;
}}
.ba-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.94rem;
}}
.ba-table thead th {{
    text-align: left;
    color: {text_muted};
    font-weight: 600;
    font-size: 0.86rem;
    padding: 13px 16px;
    border-bottom: 1px solid {border_col};
    white-space: nowrap;
}}
.ba-table tbody td {{
    padding: 16px 16px;
    border-bottom: 1px solid {row_border};
    color: {text_primary};
    white-space: nowrap;
}}
.ba-table tbody td.ba-cust {{
    font-weight: 600;
    color: {cust_id_col_css};
}}
.ba-table tbody td.ba-bold {{
    font-weight: 700;
    color: {"#f8fafc" if is_dark else "#0f172a"};
}}
.ba-table tbody td.ba-muted {{
    color: {muted_dim};
}}
.ba-table tbody tr:hover {{
    background-color: {row_hover};
}}
.ba-table tbody tr:last-child td {{
    border-bottom: none;
}}
</style>
""", unsafe_allow_html=True)

    df_all = st.session_state.df_clean.copy()
    col_map = st.session_state.get("col_map", {})
    demo_cols = set(st.session_state.get("dm_demo_cols", []))
    symbol, rate = get_currency_info()

    rev_source = "Revenue" if "Revenue" in df_all.columns else col_map.get("revenue")
    if rev_source and rev_source in df_all.columns:
        df_all["Converted_Revenue"] = pd.to_numeric(df_all[rev_source], errors="coerce").fillna(0.0) * rate
    else:
        st.warning("⚠️ Dataset mein `Revenue` column nahi mila. Pehle **Data Management (M1)** se data clean karein.")
        return

    date_col = col_map.get("date")
    if date_col and date_col in df_all.columns:
        df_all[date_col] = pd.to_datetime(df_all[date_col], errors="coerce")
        has_date = df_all[date_col].notna().any()
    else:
        has_date = False

    product_col = col_map.get("product")
    if not (product_col and product_col in df_all.columns):
        product_col = None

    invoice_col = col_map.get("invoice")
    if not (invoice_col and invoice_col in df_all.columns):
        invoice_col = None

    profit_col = col_map.get("profit")
    if profit_col and profit_col in df_all.columns:
        df_all["Converted_Profit"] = pd.to_numeric(df_all[profit_col], errors="coerce").fillna(0.0) * rate
        has_profit = True
        profit_is_est = profit_col in demo_cols
    else:
        has_profit = False
        profit_is_est = False

    cat_col = col_map.get("category") or next(
        (c for c in df_all.columns if any(k in c.lower() for k in ["category", "dept", "segment"])),
        None,
    )
    has_cat = bool(cat_col and cat_col in df_all.columns)

    country_col = col_map.get("country") or next(
        (c for c in df_all.columns if any(k in c.lower() for k in ["country", "region", "nation"])),
        None,
    )
    has_country = bool(country_col and country_col in df_all.columns)

    cust_col = col_map.get("customer")
    has_cust = bool(cust_col and cust_col in df_all.columns)

    # ---------------- BUILD FILTER OPTIONS SAFELY ----------------
    time_options = ["All Time"]
    if has_date:
        time_options.extend(["Last 30 Days", "Last 90 Days", "Last 6 Months", "Last 12 Months"])
        years = sorted(df_all[date_col].dropna().dt.year.unique().tolist(), reverse=True)
        for yr in years:
            time_options.append(f"Year {int(yr)}")
        time_options.append("Custom Range")

    cat_options = ["All Categories"]
    if has_cat:
        unique_cats = sorted(
            {str(v).strip() for v in df_all[cat_col].dropna().unique() if str(v).strip()}
        )
        cat_options.extend(unique_cats)

    reg_options = ["All Regions"]
    if has_country:
        unique_regs = sorted(
            {str(v).strip() for v in df_all[country_col].dropna().unique() if str(v).strip()}
        )
        reg_options.extend(unique_regs)

    # Reset stale filter values if user uploaded a different dataset
    if st.session_state.get("ba_time_filter") not in time_options:
        st.session_state["ba_time_filter"] = "All Time"
    if st.session_state.get("ba_cat_filter") not in cat_options:
        st.session_state["ba_cat_filter"] = "All Categories"
    if st.session_state.get("ba_reg_filter") not in reg_options:
        st.session_state["ba_reg_filter"] = "All Regions"

    # ---------------- ROW 1: COMPACT SaaS FILTER BAR ----------------
    with st.container(border=True):
        f_lbl, f_time, f_cat, f_reg, f_sp, f_cnt = st.columns(
            [0.72, 1.35, 1.55, 1.55, 1.1, 1.9],
            vertical_alignment="center",
        )
        with f_lbl:
            st.markdown(
                f"<div style='font-size:0.84rem;font-weight:700;letter-spacing:0.7px;color:{text_muted};text-transform:uppercase;'>FILTERS:</div>",
                unsafe_allow_html=True,
            )
        with f_time:
            sel_time = st.selectbox(
                "Time Filter",
                time_options,
                key="ba_time_filter",
                label_visibility="collapsed",
                disabled=not has_date,
            )
        with f_cat:
            sel_cat = st.selectbox(
                "Category Filter",
                cat_options,
                key="ba_cat_filter",
                label_visibility="collapsed",
                disabled=not has_cat,
            )
        with f_reg:
            sel_reg = st.selectbox(
                "Region Filter",
                reg_options,
                key="ba_reg_filter",
                label_visibility="collapsed",
                disabled=not has_country,
            )

        custom_start = None
        custom_end = None
        if has_date and sel_time == "Custom Range":
            min_d = df_all[date_col].min().date()
            max_d = df_all[date_col].max().date()
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            dc1, dc2, _ = st.columns([1.2, 1.2, 3.6])
            custom_start = dc1.date_input("Start Date", min_d, min_value=min_d, max_value=max_d, key="ba_start_d")
            custom_end = dc2.date_input("End Date", max_d, min_value=min_d, max_value=max_d, key="ba_end_d")

        # Apply filters
        df = df_all
        if has_date and sel_time != "All Time":
            max_dt = df_all[date_col].max().normalize()
            if sel_time == "Last 30 Days":
                df = df[df[date_col].dt.date >= (max_dt - pd.Timedelta(days=29)).date()]
            elif sel_time == "Last 90 Days":
                df = df[df[date_col].dt.date >= (max_dt - pd.Timedelta(days=89)).date()]
            elif sel_time == "Last 6 Months":
                df = df[df[date_col].dt.date >= (max_dt - pd.DateOffset(months=6)).date()]
            elif sel_time == "Last 12 Months":
                df = df[df[date_col].dt.date >= (max_dt - pd.DateOffset(months=12)).date()]
            elif sel_time.startswith("Year "):
                yr_val = int(sel_time.replace("Year ", "").strip())
                df = df[df[date_col].dt.year == yr_val]
            elif sel_time == "Custom Range" and custom_start and custom_end:
                df = df[(df[date_col].dt.date >= custom_start) & (df[date_col].dt.date <= custom_end)]

        if has_cat and sel_cat != "All Categories":
            df = df[df[cat_col].astype(str).str.strip() == sel_cat]

        if has_country and sel_reg != "All Regions":
            df = df[df[country_col].astype(str).str.strip() == sel_reg]

        with f_cnt:
            st.markdown(
                f"<div style='text-align:right;font-size:0.9rem;color:{text_muted};white-space:nowrap;'>"
                f"<b style='color:{text_primary};'>{len(df):,}</b> transactions selected</div>",
                unsafe_allow_html=True,
            )

    if df.empty:
        st.info("Selected filters mein koi transactions nahi hain. Filter badal kar dubara try karein.")
        return

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 2: MONTHLY REVENUE & ORDERS DUAL-AXIS TREND ----------------
    with st.container(border=True):
        st.markdown(
            f"<div style='font-size:1.3rem;font-weight:700;color:{text_primary};margin-bottom:8px;'>"
            f"Monthly Revenue &amp; Orders Dual-Axis Trend</div>",
            unsafe_allow_html=True,
        )

        if has_date:
            tmp_m = df.dropna(subset=[date_col]).copy()
            tmp_m["Month"] = tmp_m[date_col].dt.to_period("M").astype(str)
            if invoice_col:
                monthly = tmp_m.groupby("Month").agg(
                    Revenue=("Converted_Revenue", "sum"),
                    Orders=(invoice_col, "nunique"),
                ).reset_index()
            else:
                monthly = tmp_m.groupby("Month").agg(
                    Revenue=("Converted_Revenue", "sum"),
                    Orders=("Converted_Revenue", "count"),
                ).reset_index()

            monthly = monthly.sort_values("Month").reset_index(drop=True)
            monthly["MonthLabel"] = pd.to_datetime(monthly["Month"]).dt.strftime("%b %Y")

            max_rev = float(monthly["Revenue"].max()) if not monthly.empty else 0.0
            y_vals, y_labels = _nice_ticks(max_rev, symbol, n_ticks=4)
            rev_custom = [format_money(v, symbol) for v in monthly["Revenue"]]
            max_ord = float(monthly["Orders"].max()) if not monthly.empty else 0.0

            fig_dual = go.Figure()
            fig_dual.add_trace(go.Bar(
                x=monthly["MonthLabel"],
                y=monthly["Revenue"],
                name="Revenue",
                marker=dict(color="#6366f1", line=dict(width=0)),
                customdata=rev_custom,
                hovertemplate="Revenue: <b>%{customdata}</b><extra></extra>",
            ))
            fig_dual.add_trace(go.Scatter(
                x=monthly["MonthLabel"],
                y=monthly["Orders"],
                name="Orders",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#06b6d4", width=3),
                marker=dict(size=6, color="#06b6d4", line=dict(color=card_bg, width=1.2)),
                hovertemplate="Orders: <b>%{y:,}</b><extra></extra>",
            ))

            fig_dual.update_layout(
                height=420,
                margin=dict(l=18, r=18, t=22, b=58),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color=text_muted, size=12.5),
                bargap=0.26,
                xaxis=dict(
                    type="category",
                    categoryorder="array",
                    categoryarray=monthly["MonthLabel"].tolist(),
                    showgrid=True,
                    gridcolor=vgrid_col,
                    linecolor=border_col,
                    nticks=11,
                    tickfont=dict(color=text_muted, size=12.5),
                ),
                yaxis=dict(
                    title=dict(text="Revenue", font=dict(color=text_muted, size=12.5)),
                    tickvals=y_vals,
                    ticktext=y_labels,
                    gridcolor=grid_col,
                    zeroline=False,
                    tickfont=dict(color=text_muted, size=12.5),
                ),
                yaxis2=dict(
                    title=dict(text="Orders", font=dict(color=text_muted, size=12.5)),
                    overlaying="y",
                    side="right",
                    showgrid=False,
                    zeroline=False,
                    range=[0, max(10, max_ord * 1.2)],
                    tickfont=dict(color=text_muted, size=12.5),
                ),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.16,
                    xanchor="left",
                    x=0,
                    font=dict(color=text_primary, size=13),
                ),
                hovermode="x unified",
            )
            st.plotly_chart(fig_dual, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown(_empty_placeholder_html(
                "Date Column Missing",
                "Monthly dual-axis trend dikhane ke liye dataset mein InvoiceDate column hona zaroori hai.",
                height=340,
                is_dark=is_dark,
            ), unsafe_allow_html=True)

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 3: PRODUCT-WISE REVENUE VS PROFIT + DAY-OF-WEEK ----------------
    c_left, c_right = st.columns([1.1, 1.0])

    with c_left:
        with st.container(border=True):
            est_badge = (
                " <span style='font-size:0.78rem;font-weight:600;color:#f59e0b;margin-left:6px;'>(Est.)</span>"
                if (has_profit and profit_is_est)
                else ""
            )
            title_prod = (
                f"Product-wise Revenue vs Profit{est_badge}"
                if has_profit
                else "Product-wise Revenue"
            )
            st.markdown(
                f"<div style='font-size:1.3rem;font-weight:700;color:{text_primary};margin-bottom:6px;'>"
                f"{title_prod}</div>",
                unsafe_allow_html=True,
            )

            if product_col:
                agg_dict = {"Revenue": ("Converted_Revenue", "sum")}
                if has_profit:
                    agg_dict["Profit"] = ("Converted_Profit", "sum")

                prod_df = (
                    df.groupby(product_col, as_index=False)
                    .agg(**agg_dict)
                    .sort_values("Revenue", ascending=False)
                    .head(10)
                    .reset_index(drop=True)
                )
                short_names = _make_short_labels(prod_df[product_col], max_len=16)
                rev_fmt = [format_money(v, symbol) for v in prod_df["Revenue"]]

                max_prod_val = float(prod_df["Revenue"].max()) if not prod_df.empty else 0.0
                if has_profit and not prod_df.empty:
                    max_prod_val = max(max_prod_val, float(prod_df["Profit"].max()))
                py_vals, py_labels = _nice_ticks(max_prod_val, symbol, n_ticks=5)

                fig_prod = go.Figure()
                fig_prod.add_trace(go.Bar(
                    x=short_names,
                    y=prod_df["Revenue"],
                    name="Revenue",
                    marker=dict(color="#6366f1", line=dict(width=0)),
                    customdata=list(zip(prod_df[product_col].astype(str), rev_fmt)),
                    hovertemplate="<b>%{customdata[0]}</b><br>Revenue: %{customdata[1]}<extra></extra>",
                ))
                if has_profit:
                    prof_fmt = [format_money(v, symbol) for v in prod_df["Profit"]]
                    fig_prod.add_trace(go.Bar(
                        x=short_names,
                        y=prod_df["Profit"],
                        name="Profit",
                        marker=dict(color="#10b981", line=dict(width=0)),
                        customdata=list(zip(prod_df[product_col].astype(str), prof_fmt)),
                        hovertemplate="Profit: <b>%{customdata[1]}</b><extra></extra>",
                    ))

                fig_prod.update_layout(
                    height=395,
                    barmode="group",
                    bargap=0.26,
                    bargroupgap=0.08,
                    margin=dict(l=12, r=14, t=42, b=72),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=text_muted, size=12),
                    xaxis=dict(
                        type="category",
                        categoryorder="array",
                        categoryarray=short_names,
                        tickangle=-25,
                        showgrid=False,
                        linecolor=border_col,
                        tickfont=dict(color=text_muted, size=11.5),
                    ),
                    yaxis=dict(
                        tickvals=py_vals,
                        ticktext=py_labels,
                        gridcolor=grid_col,
                        zeroline=False,
                        tickfont=dict(color=text_muted, size=12),
                    ),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="left",
                        x=0,
                        font=dict(color=text_primary, size=12.5),
                    ),
                    hovermode="x unified",
                )
                st.plotly_chart(fig_prod, use_container_width=True, config={"displayModeBar": False})
                if not has_profit:
                    st.caption("Profit column abhi dataset mein nahi hai — Data Management (M1) mein EST auto-fill ON karke clean karein.")
            else:
                st.markdown(_empty_placeholder_html(
                    "Product Column Missing",
                    "Product-wise comparison ke liye dataset mein Product/Description column hona zaroori hai.",
                    height=355,
                    is_dark=is_dark,
                ), unsafe_allow_html=True)

    with c_right:
        with st.container(border=True):
            st.markdown(
                f"<div style='font-size:1.3rem;font-weight:700;color:{text_primary};margin-bottom:6px;'>"
                f"Day-of-Week Order Seasonality</div>",
                unsafe_allow_html=True,
            )

            if has_date:
                day_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
                weekday_order = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]

                tmp_d = df.dropna(subset=[date_col]).copy()
                tmp_d["DayName"] = tmp_d[date_col].dt.dayofweek.map(day_map)

                if invoice_col:
                    dow = tmp_d.groupby("DayName").agg(
                        Revenue=("Converted_Revenue", "sum"),
                        Orders=(invoice_col, "nunique"),
                    )
                else:
                    dow = tmp_d.groupby("DayName").agg(
                        Revenue=("Converted_Revenue", "sum"),
                        Orders=("Converted_Revenue", "count"),
                    )

                dow = dow.reindex(weekday_order, fill_value=0).reset_index()
                dow_rev_fmt = [format_money(v, symbol) for v in dow["Revenue"]]
                dow_ord_fmt = [f"{int(v):,}" for v in dow["Orders"]]
                max_dow = float(dow["Revenue"].max()) if not dow.empty else 0.0
                dy_vals, dy_labels = _nice_ticks(max_dow, symbol, n_ticks=4)

                fig_dow = go.Figure(go.Bar(
                    x=dow["DayName"],
                    y=dow["Revenue"],
                    marker=dict(color="#06b6d4", line=dict(width=0)),
                    customdata=list(zip(dow_rev_fmt, dow_ord_fmt)),
                    hovertemplate="<b>%{x}</b><br>Revenue: %{customdata[0]}<br>Orders: %{customdata[1]}<extra></extra>",
                ))
                fig_dow.update_layout(
                    height=395,
                    bargap=0.22,
                    margin=dict(l=12, r=14, t=42, b=72),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=text_muted, size=12),
                    xaxis=dict(
                        type="category",
                        categoryorder="array",
                        categoryarray=weekday_order,
                        showgrid=False,
                        linecolor=border_col,
                        tickfont=dict(color=text_muted, size=12.5),
                    ),
                    yaxis=dict(
                        tickvals=dy_vals,
                        ticktext=dy_labels,
                        gridcolor=grid_col,
                        zeroline=False,
                        tickfont=dict(color=text_muted, size=12),
                    ),
                )
                st.plotly_chart(fig_dow, use_container_width=True, config={"displayModeBar": False})
            else:
                st.markdown(_empty_placeholder_html(
                    "Date Column Missing",
                    "Day-of-week seasonality dikhane ke liye dataset mein InvoiceDate column hona zaroori hai.",
                    height=355,
                    is_dark=is_dark,
                ), unsafe_allow_html=True)

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 4: TOP 10 CUSTOMERS PERFORMANCE TABLE ----------------
    with st.container(border=True):
        st.markdown(
            f"<div style='font-size:1.3rem;font-weight:700;color:{text_primary};margin-bottom:6px;'>"
            f"Top 10 Customers Performance</div>",
            unsafe_allow_html=True,
        )

        if has_cust:
            cust_df = df.copy()
            cust_df["_CustClean"] = _clean_customer_id_str(cust_df[cust_col])
            anon_mask = cust_df["_CustClean"].str.lower().isin(
                ["", "guest", "nan", "none", "unknown", "<na>", "na"]
            )
            anon_count = int(anon_mask.sum())
            cust_known = cust_df[~anon_mask]

            if cust_known.empty:
                st.markdown(_empty_placeholder_html(
                    "No Identified Customers Found",
                    "Is filtered data mein sirf Guest/anonymous orders hain, isliye Top 10 Customers rank nahi ho sakte.",
                    height=220,
                    is_dark=is_dark,
                ), unsafe_allow_html=True)
            else:
                agg_cust = {"TotalSpend": ("Converted_Revenue", "sum")}
                if invoice_col:
                    agg_cust["Orders"] = (invoice_col, "nunique")
                else:
                    agg_cust["Orders"] = ("Converted_Revenue", "count")
                if has_date:
                    agg_cust["LastPurchase"] = (date_col, "max")

                top_cust = (
                    cust_known.groupby("_CustClean", as_index=False)
                    .agg(**agg_cust)
                    .sort_values("TotalSpend", ascending=False)
                    .head(10)
                    .reset_index(drop=True)
                )
                top_cust["AOV"] = top_cust.apply(
                    lambda r: (r["TotalSpend"] / r["Orders"]) if r["Orders"] > 0 else 0.0,
                    axis=1,
                )

                rows_html = []
                for _, r in top_cust.iterrows():
                    cid = html.escape(str(r["_CustClean"]))
                    orders_str = f"{int(r['Orders']):,}"
                    spend_str = html.escape(_format_table_money(r["TotalSpend"], symbol))
                    aov_str = html.escape(_format_table_money(r["AOV"], symbol))
                    if has_date and pd.notna(r.get("LastPurchase")):
                        last_str = pd.to_datetime(r["LastPurchase"]).strftime("%Y-%m-%d")
                    else:
                        last_str = "—"

                    rows_html.append(
                        f"<tr>"
                        f"<td class='ba-cust'>{cid}</td>"
                        f"<td>{orders_str}</td>"
                        f"<td class='ba-bold'>{spend_str}</td>"
                        f"<td>{aov_str}</td>"
                        f"<td class='ba-muted'>{last_str}</td>"
                        f"</tr>"
                    )

                table_html = (
                    '<div class="ba-table-wrap"><table class="ba-table">'
                    '<thead><tr>'
                    '<th>Customer ID</th>'
                    '<th>Orders</th>'
                    '<th>Total Spend</th>'
                    '<th>Avg Order Value</th>'
                    '<th>Last Purchase</th>'
                    '</tr></thead>'
                    f'<tbody>{"".join(rows_html)}</tbody>'
                    '</table></div>'
                )
                st.markdown(table_html, unsafe_allow_html=True)

                if anon_count > 0:
                    st.markdown(
                        f"<div style='font-size:0.78rem;color:{muted_dim};margin-top:10px;'>"
                        f"Note: {anon_count:,} anonymous / <b>Guest</b> rows customer ranking se alag rakhe gaye hain taaki asli top customers accurately dikhein.</div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.markdown(_empty_placeholder_html(
                "CustomerID Column Missing",
                "Top 10 Customers table ke liye dataset mein CustomerID column hona zaroori hai.",
                height=220,
                is_dark=is_dark,
            ), unsafe_allow_html=True)

    # ---------------- FOOTER ----------------
    est_note = (
        " (missing Category/Cost/Profit demo ke liye EST mark hain)"
        if (has_profit and profit_is_est)
        else ""
    )
    st.markdown(f"""
<div style="border-top:1px solid {border_col};margin-top:24px;padding-top:16px;display:flex;justify-content:space-between;align-items:center;font-size:0.86rem;color:{text_muted};flex-wrap:wrap;gap:10px;">
<div><span style="color:#818cf8;font-weight:700;">Local Mode</span> — M1 (Data Cleaning) &amp; M2 (Analytics) real data par chal rahe hain{est_note}; ML Forecast, RAG &amp; Chatbot abhi placeholders hain.</div>
<div style="white-space:nowrap;">NEXUS AI v1.0</div>
</div>
""", unsafe_allow_html=True)
