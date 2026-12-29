import html
import math
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modules.analytics import format_money, get_currency_info

# Standard normal Z-scores for dynamic confidence intervals
CI_Z_SCORES = {
    80: 1.2816,
    90: 1.6449,
    95: 1.9600,
}

HORIZON_MAP = {
    "Next Month (1M)": {"months": 1, "days": 30, "pred_col": "Next Month Pred"},
    "Next 3 Months (3M)": {"months": 3, "days": 90, "pred_col": "Next 3M Total"},
    "Next 6 Months (6M)": {"months": 6, "days": 180, "pred_col": "Next 6M Total"},
}

BASE_MODEL_NAMES = [
    "SARIMA-Style (Seasonal YoY)",
    "Prophet-Style (Trend + Seasonality)",
    "Random Forest Ensemble",
    "Gradient Boosting",
    "Linear Regression",
]

ENSEMBLE_NAME = "Ensemble Blend (Top-2)"
ALL_MODEL_NAMES = [ENSEMBLE_NAME] + BASE_MODEL_NAMES


def _format_table_metric(value: float, target: str, symbol: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if target == "Orders":
        return f"{int(round(value)):,}"
    num = float(value)
    if abs(num) >= 100 or symbol == "₹":
        return f"{symbol}{num:,.0f}"
    return f"{symbol}{num:,.2f}"


def _format_hover_metric(value: float, target: str, symbol: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if target == "Orders":
        return f"{int(round(value)):,} orders"
    return format_money(float(value), symbol)


def _nice_ticks(max_val: float, target: str, symbol: str, n_ticks: int = 4):
    if max_val <= 0:
        lbl0 = "0" if target == "Orders" else f"{symbol}0"
        lbl1 = "1" if target == "Orders" else f"{symbol}1"
        return [0, 1], [lbl0, lbl1]
    target_step = (max_val * 1.15) / (n_ticks - 1)
    mag = 10 ** math.floor(math.log10(target_step))
    norm = target_step / mag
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
            labels.append("0" if target == "Orders" else f"{symbol}0")
        elif target == "Orders":
            if val >= 1e6:
                labels.append(f"{round(val / 1e6, 2):g}M")
            elif val >= 1e3:
                labels.append(f"{round(val / 1e3, 1):g}K")
            else:
                labels.append(f"{val:,.0f}")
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


def _empty_placeholder_html(title: str, subtitle: str, height: int = 220, is_dark: bool = True) -> str:
    border = "#283552" if is_dark else "#cbd5e1"
    bg = "rgba(148,163,184,0.04)" if is_dark else "#f8fafc"
    t_col = "#cbd5e1" if is_dark else "#334155"
    s_col = "#64748b"
    return (
        f'<div style="height:{height}px;border:1.5px dashed {border};border-radius:14px;'
        f'background:{bg};display:flex;flex-direction:column;align-items:center;'
        f'justify-content:center;text-align:center;padding:22px;margin-top:8px;">'
        f'<div style="font-size:1.05rem;font-weight:700;color:{t_col};">{html.escape(title)}</div>'
        f'<div style="font-size:0.9rem;color:{s_col};margin-top:8px;max-width:420px;line-height:1.5;">'
        f'{html.escape(subtitle)}</div></div>'
    )


def _build_monthly_series(
    df: pd.DataFrame,
    col_map: dict,
    target: str,
    drop_partial: bool,
) -> tuple[pd.DataFrame, list[str]]:
    date_col = col_map.get("date")
    invoice_col = col_map.get("invoice")
    profit_col = col_map.get("profit")

    tmp = df.copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=[date_col])
    if tmp.empty:
        return pd.DataFrame(columns=["ds", "y"]), []

    min_date = tmp[date_col].min().normalize()
    max_date = tmp[date_col].max().normalize()
    tmp["_Month"] = tmp[date_col].dt.to_period("M").dt.to_timestamp()
    notes = []

    if target == "Revenue":
        rev_src = "Revenue" if "Revenue" in tmp.columns else col_map.get("revenue")
        tmp["_Val"] = pd.to_numeric(tmp[rev_src], errors="coerce").fillna(0.0)
        agg = tmp.groupby("_Month", as_index=False)["_Val"].sum()
    elif target == "Profit":
        tmp["_Val"] = pd.to_numeric(tmp[profit_col], errors="coerce").fillna(0.0)
        agg = tmp.groupby("_Month", as_index=False)["_Val"].sum()
    else:
        if invoice_col and invoice_col in tmp.columns:
            agg = (
                tmp.groupby("_Month", as_index=False)[invoice_col]
                .nunique()
                .rename(columns={invoice_col: "_Val"})
            )
        else:
            agg = (
                tmp.groupby("_Month", as_index=False)
                .size()
                .rename(columns={"size": "_Val"})
            )

    agg = agg.sort_values("_Month").set_index("_Month")
    full_idx = pd.date_range(agg.index.min(), agg.index.max(), freq="MS")
    ts = agg.reindex(full_idx, fill_value=0.0)

    if len(ts) > 6:
        first_partial = min_date.day > 5
        last_partial = max_date.day <= (max_date.days_in_month - 4)
        if drop_partial:
            if first_partial and len(ts) > 6:
                notes.append(f"Dropped partial first month ({ts.index[0].strftime('%b %Y')}, starts {min_date.strftime('%b %d')}).")
                ts = ts.iloc[1:]
            if last_partial and len(ts) > 6:
                notes.append(f"Dropped partial final month ({ts.index[-1].strftime('%b %Y')}, ends {max_date.strftime('%b %d')}).")
                ts = ts.iloc[:-1]
        elif last_partial:
            notes.append(f"Final month ({max_date.strftime('%b %Y')}) is partial (ends {max_date.strftime('%b %d')}) and may lower R².")

    ts.index.name = "ds"
    ts = ts.rename(columns={"_Val": "y"}).reset_index()
    return ts, notes


def _cap_extreme_outliers_iqr(y_train: np.ndarray, allow_negative: bool) -> np.ndarray:
    """
    Cap only extreme anomalies (3x IQR fence) inside training data.
    Unlike 98th percentile clipping, this preserves real festive peaks like Nov/Dec.
    Hold-out test actuals are never modified.
    """
    if len(y_train) < 12:
        return y_train.copy()
    q1, q3 = np.percentile(y_train, [25.0, 75.0])
    iqr = float(q3 - q1)
    if iqr <= 1e-9:
        return y_train.copy()
    hi_cap = float(q3 + 3.0 * iqr)
    lo_cap = float(q1 - 3.0 * iqr) if allow_negative else 0.0
    return np.clip(y_train, lo_cap, hi_cap)


def _calendar_features(idx: int, dt: pd.Timestamp, n_harmonics: int) -> list[float]:
    phase = (float(dt.month) - 0.5) / 12.0
    feats = [float(idx)]
    for k in range(1, n_harmonics + 1):
        angle = 2.0 * math.pi * k * phase
        feats.append(math.sin(angle))
        feats.append(math.cos(angle))
    is_nov_dec = 1.0 if dt.month in (11, 12) else 0.0
    feats.append(is_nov_dec)
    return feats


def _simple_linear_features(idx: int, dt: pd.Timestamp) -> list[float]:
    phase = (float(dt.month) - 0.5) / 12.0
    angle = 2.0 * math.pi * phase
    return [float(idx), math.sin(angle), math.cos(angle)]


def _basic_lag_features(history: list[float], idx: int, dt: pd.Timestamp, n_lags: int) -> list[float]:
    lags = [history[-k] if len(history) >= k else history[0] for k in range(1, n_lags + 1)]
    recent = history[-3:] if len(history) >= 3 else history
    phase = (float(dt.month) - 0.5) / 12.0
    return lags + [
        float(np.mean(recent)),
        float(idx),
        math.sin(2.0 * math.pi * phase),
        math.cos(2.0 * math.pi * phase),
    ]


def _fit_predict_ar_trend_fallback(y_tr: np.ndarray, steps: int, allow_negative: bool) -> np.ndarray:
    """Linear trend + Ridge AR(p) fallback when fewer than 14 months are available."""
    n = len(y_tr)
    if n < 5:
        val = float(y_tr[-1]) if n > 0 else 0.0
        return np.full(steps, val if allow_negative else max(0.0, val), dtype=float)

    t_train = np.arange(n, dtype=float).reshape(-1, 1)
    trend_model = LinearRegression().fit(t_train, y_tr)
    resid = y_tr - trend_model.predict(t_train)

    p = 2 if n >= 8 else 1
    X_ar = np.array([[resid[i - k] for k in range(1, p + 1)] for i in range(p, n)], dtype=float)
    y_ar = resid[p:]
    ar_model = Ridge(alpha=1.5).fit(X_ar, y_ar)
    resid_std = max(float(np.std(resid)), 1e-6)
    hist_r = resid.tolist()
    preds = np.empty(steps, dtype=float)

    for h in range(steps):
        feat = np.array([[hist_r[-k] for k in range(1, p + 1)]], dtype=float)
        r_hat = float(ar_model.predict(feat)[0])
        r_hat = max(-2.5 * resid_std, min(2.5 * resid_std, r_hat))
        t_hat = float(trend_model.predict(np.array([[float(n + h)]]))[0])
        val = t_hat + r_hat
        preds[h] = val if allow_negative else max(0.0, val)
        hist_r.append(r_hat)
    return preds


def _fit_predict_sarima_yoy(y_tr_raw: np.ndarray, steps: int, allow_negative: bool) -> np.ndarray:
    """Seasonal Lag-12 Year-over-Year model with volume-weighted growth & damped AR(1)."""
    n_tr = len(y_tr_raw)
    if n_tr < 14:
        return _fit_predict_ar_trend_fallback(y_tr_raw, steps, allow_negative)

    hist = y_tr_raw.tolist()
    preds = np.empty(steps, dtype=float)

    if not allow_negative:
        valid_pairs = [
            (float(y_tr_raw[i]), float(y_tr_raw[i - 12]))
            for i in range(12, n_tr)
            if y_tr_raw[i - 12] > 1e-6 and y_tr_raw[i] > 1e-6
        ]
        if len(valid_pairs) < 2:
            return _fit_predict_ar_trend_fallback(y_tr_raw, steps, allow_negative)

        sum_cur = sum(cur for cur, _ in valid_pairs)
        sum_prev = sum(prev for _, prev in valid_pairs)
        total_ratio = sum_cur / sum_prev if sum_prev > 1e-6 else 1.0
        med_ratio = float(np.median([cur / prev for cur, prev in valid_pairs]))

        # Blend volume-weighted ratio (less noisy) with median ratio (outlier resistant)
        raw_g = 0.65 * total_ratio + 0.35 * med_ratio
        shrink = len(valid_pairs) / float(len(valid_pairs) + 1.5)
        g = max(0.60, min(1.60, 1.0 + shrink * (raw_g - 1.0)))

        # Damped AR(1) on log residuals around the seasonal YoY baseline
        log_resids = np.array([math.log(cur / (prev * g)) for cur, prev in valid_pairs], dtype=float)
        if len(log_resids) >= 4:
            x_e = log_resids[:-1]
            y_e = log_resids[1:]
            phi = float(np.sum(x_e * y_e) / (np.sum(x_e * x_e) + 1.5))
            phi = max(-0.5, min(0.7, phi))
        else:
            phi = 0.0

        prev_e = max(-0.25, min(0.25, float(log_resids[-1])))
        fallback_avg = max(0.0, float(np.mean(y_tr_raw[-12:])))

        for h in range(steps):
            base = hist[n_tr + h - 12]
            prev_e = phi * prev_e
            if base <= 1e-6:
                val = fallback_avg
            else:
                val = max(0.0, base * g * math.exp(max(-0.25, min(0.25, prev_e))))
            preds[h] = val
            hist.append(val)
        return preds

    # Additive seasonal YoY differencing for targets that can be negative (Profit)
    diffs = np.array([float(y_tr_raw[i] - y_tr_raw[i - 12]) for i in range(12, n_tr)], dtype=float)
    shrink = len(diffs) / float(len(diffs) + 1.5)
    d_hat = shrink * float(np.median(diffs))
    resids = diffs - d_hat
    if len(resids) >= 4:
        x_e = resids[:-1]
        y_e = resids[1:]
        phi = float(np.sum(x_e * y_e) / (np.sum(x_e * x_e) + 1.5))
        phi = max(-0.5, min(0.65, phi))
    else:
        phi = 0.0

    r_std = max(float(np.std(resids)), 1e-6)
    prev_e = max(-2.0 * r_std, min(2.0 * r_std, float(resids[-1])))
    for h in range(steps):
        prev_e = phi * prev_e
        val = hist[n_tr + h - 12] + d_hat + prev_e
        preds[h] = val
        hist.append(val)
    return preds


def _fit_predict_seasonal_tree(
    model_factory,
    y_tr_proc: np.ndarray,
    d_train: list[pd.Timestamp],
    d_pred: list[pd.Timestamp],
    allow_negative: bool,
    y_model: np.ndarray,
    inv_fn,
    can_log: bool,
    max_log_cap: float | None,
) -> np.ndarray:
    """
    Use seasonal YoY differencing when >= 16 months exist so tree ensembles can
    capture full peak/trough seasonal magnitudes without data leakage.
    """
    n_tr = len(y_tr_proc)
    n_pr = len(d_pred)

    if n_tr >= 16:
        if not allow_negative:
            z_pairs = []
            for i in range(12, n_tr):
                if y_tr_proc[i - 12] > 1e-6 and y_tr_proc[i] >= 0.0:
                    z_val = math.log1p(float(y_tr_proc[i])) - math.log1p(float(y_tr_proc[i - 12]))
                    z_pairs.append(z_val)

            if len(z_pairs) >= 4:
                X_z, y_z = [], []
                for j in range(1, len(z_pairs)):
                    roll_2 = float(np.mean(z_pairs[max(0, j - 2):j]))
                    X_z.append([z_pairs[j - 1], roll_2])
                    y_z.append(z_pairs[j])

                model = model_factory(small_sample=(len(X_z) < 6)).fit(
                    np.array(X_z, dtype=float),
                    np.array(y_z, dtype=float),
                )

                z_hist = list(z_pairs)
                hist = y_tr_proc.tolist()
                fallback_avg = max(0.0, float(np.mean(y_tr_proc[-12:])))
                out = np.empty(n_pr, dtype=float)
                for step in range(n_pr):
                    feat = np.array([[z_hist[-1], float(np.mean(z_hist[-2:]))]], dtype=float)
                    z_hat = max(-0.5, min(0.5, float(model.predict(feat)[0])))
                    base_val = hist[n_tr + step - 12]
                    if base_val <= 1e-6:
                        val = fallback_avg
                        z_hist.append(0.0)
                    else:
                        val = math.expm1(max(0.0, math.log1p(base_val) + z_hat))
                        z_hist.append(z_hat)
                    out[step] = max(0.0, val)
                    hist.append(out[step])
                return out
        else:
            d_pairs = [float(y_tr_proc[i] - y_tr_proc[i - 12]) for i in range(12, n_tr)]
            if len(d_pairs) >= 4:
                X_d, y_d = [], []
                for j in range(1, len(d_pairs)):
                    roll_2 = float(np.mean(d_pairs[max(0, j - 2):j]))
                    X_d.append([d_pairs[j - 1], roll_2])
                    y_d.append(d_pairs[j])

                model = model_factory(small_sample=(len(X_d) < 6)).fit(
                    np.array(X_d, dtype=float),
                    np.array(y_d, dtype=float),
                )

                d_hist = list(d_pairs)
                d_std = max(float(np.std(d_pairs)), 1e-6)
                hist = y_tr_proc.tolist()
                out = np.empty(n_pr, dtype=float)
                for step in range(n_pr):
                    feat = np.array([[d_hist[-1], float(np.mean(d_hist[-2:]))]], dtype=float)
                    d_hat = max(-2.5 * d_std, min(2.5 * d_std, float(model.predict(feat)[0])))
                    val = hist[n_tr + step - 12] + d_hat
                    d_hist.append(d_hat)
                    out[step] = val
                    hist.append(val)
                return out

    # Standard fallback for shorter histories (< 16 months)
    n_lags = min(3, max(1, n_tr - 4))
    X_rows, y_rows = [], []
    for i in range(n_lags, n_tr):
        X_rows.append(_basic_lag_features(y_model[:i].tolist(), i, d_train[i], n_lags))
        y_rows.append(float(y_model[i]))

    if len(X_rows) < 4:
        return inv_fn(np.full(n_pr, float(np.mean(y_model)), dtype=float))

    model = model_factory(small_sample=(len(X_rows) < 10)).fit(
        np.array(X_rows, dtype=float),
        np.array(y_rows, dtype=float),
    )
    hist_m = y_model.tolist()
    out_m = np.empty(n_pr, dtype=float)
    for step, dt in enumerate(d_pred):
        feat = np.array([_basic_lag_features(hist_m, n_tr + step, dt, n_lags)], dtype=float)
        val = float(model.predict(feat)[0])
        if can_log and max_log_cap is not None:
            val = max(0.0, min(val, max_log_cap))
        elif not allow_negative:
            val = max(0.0, val)
        out_m[step] = val
        hist_m.append(val)
    return inv_fn(out_m)


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, allow_negative: bool) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))

    if len(y_true) < 2 or np.std(y_true) < 1e-9:
        r2 = float("nan")
    else:
        r2 = float(r2_score(y_true, y_pred))

    mask = (np.abs(y_true) > 1e-6) if allow_negative else (y_true > 0)
    if np.any(mask):
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)
    else:
        mape = float("nan")

    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2}


def _fit_base_models_once(
    y_train_raw: np.ndarray,
    d_train: list[pd.Timestamp],
    d_pred: list[pd.Timestamp],
    allow_negative: bool,
    use_log: bool,
    use_iqr_cap: bool,
    fast_mode: bool = False,
) -> dict[str, np.ndarray]:
    """Fit all 5 base monthly models strictly on training split and forecast d_pred."""
    n_tr = len(y_train_raw)
    n_pr = len(d_pred)

    y_tr_proc = _cap_extreme_outliers_iqr(y_train_raw, allow_negative) if use_iqr_cap else y_train_raw.copy()
    can_log = use_log and (not allow_negative) and bool(np.all(y_tr_proc >= 0.0))

    if can_log:
        y_model = np.log1p(y_tr_proc)
        max_log_cap = math.log1p(max(float(np.max(y_train_raw)), 1.0) * 3.0)
    else:
        y_model = y_tr_proc
        max_log_cap = None

    def _inv(arr: np.ndarray) -> np.ndarray:
        if can_log and max_log_cap is not None:
            return np.expm1(np.clip(arr, 0.0, max_log_cap))
        return arr if allow_negative else np.maximum(0.0, arr)

    preds: dict[str, np.ndarray] = {}

    # 1. SARIMA-Style (Seasonal Lag-12 YoY Growth + Damped AR(1))
    preds["SARIMA-Style (Seasonal YoY)"] = _fit_predict_sarima_yoy(y_tr_proc, n_pr, allow_negative)

    # 2. Prophet-Style (Trend + Fourier Harmonics + Festive Flag via Ridge)
    n_harm = 3 if n_tr >= 18 else (2 if n_tr >= 12 else 1)
    X_p_tr = np.array([_calendar_features(i, d_train[i], n_harm) for i in range(n_tr)], dtype=float)
    X_p_pr = np.array([_calendar_features(n_tr + i, d_pred[i], n_harm) for i in range(n_pr)], dtype=float)
    m_prophet = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X_p_tr, y_model)
    preds["Prophet-Style (Trend + Seasonality)"] = _inv(m_prophet.predict(X_p_pr))

    # 3. Random Forest Ensemble (Seasonal YoY Differencing when >= 16 months)
    rf_est = 60 if fast_mode else 140
    preds["Random Forest Ensemble"] = _fit_predict_seasonal_tree(
        lambda small_sample: RandomForestRegressor(
            n_estimators=rf_est,
            max_depth=2 if small_sample else 4,
            min_samples_leaf=1 if small_sample else 2,
            random_state=42,
            n_jobs=1,
        ),
        y_tr_proc, d_train, d_pred, allow_negative, y_model, _inv, can_log, max_log_cap,
    )

    # 4. Gradient Boosting (Seasonal YoY Differencing when >= 16 months)
    gb_est = 35 if fast_mode else 55
    preds["Gradient Boosting"] = _fit_predict_seasonal_tree(
        lambda small_sample: GradientBoostingRegressor(
            n_estimators=gb_est,
            learning_rate=0.05,
            max_depth=2 if small_sample else 3,
            min_samples_leaf=1 if small_sample else 2,
            random_state=42,
        ),
        y_tr_proc, d_train, d_pred, allow_negative, y_model, _inv, can_log, max_log_cap,
    )

    # 5. Linear Regression (Trend + 1st Seasonal Harmonic Baseline)
    X_l_tr = np.array([_simple_linear_features(i, d_train[i]) for i in range(n_tr)], dtype=float)
    X_l_pr = np.array([_simple_linear_features(n_tr + i, d_pred[i]) for i in range(n_pr)], dtype=float)
    m_lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_l_tr, y_model)
    preds["Linear Regression"] = _inv(m_lin.predict(X_l_pr))

    return preds


def _select_ensemble_pair_leak_free(
    y_train_raw: np.ndarray,
    d_train: list[pd.Timestamp],
    allow_negative: bool,
    use_log: bool,
    use_iqr_cap: bool,
) -> tuple[str, str]:
    """Select top-2 base models using an inner chronological split of y_train only."""
    n_tr = len(y_train_raw)
    if n_tr < 10:
        return ("SARIMA-Style (Seasonal YoY)", "Prophet-Style (Trend + Seasonality)")

    inner_val = max(2, int(round(n_tr * 0.22)))
    inner_split = n_tr - inner_val
    if inner_split < 6:
        return ("SARIMA-Style (Seasonal YoY)", "Prophet-Style (Trend + Seasonality)")

    inner_preds = _fit_base_models_once(
        y_train_raw[:inner_split],
        d_train[:inner_split],
        d_train[inner_split:],
        allow_negative=allow_negative,
        use_log=use_log,
        use_iqr_cap=use_iqr_cap,
        fast_mode=True,
    )
    y_inner_true = y_train_raw[inner_split:]
    scored = sorted(
        BASE_MODEL_NAMES,
        key=lambda m: float(math.sqrt(mean_squared_error(y_inner_true, inner_preds[m]))),
    )
    return (scored[0], scored[1])


def _train_monthly_pipeline(
    ts_df: pd.DataFrame,
    horizon_months: int,
    allow_negative: bool,
    use_log: bool,
    use_iqr_cap: bool,
) -> dict:
    dates = pd.to_datetime(ts_df["ds"]).tolist()
    y = ts_df["y"].to_numpy(dtype=float)
    n = len(y)

    # 80/20 chronological hold-out validation split (strictly leak-free)
    test_size = max(2, int(round(n * 0.2)))
    if n - test_size < 4:
        test_size = max(1, n - 4)
    split_idx = n - test_size

    y_train, y_test = y[:split_idx], y[split_idx:]
    d_train, d_test = dates[:split_idx], dates[split_idx:]
    last_date = dates[-1]
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=horizon_months, freq="MS").tolist()

    ens_pair_eval = _select_ensemble_pair_leak_free(y_train, d_train, allow_negative, use_log, use_iqr_cap)
    ens_pair_full = _select_ensemble_pair_leak_free(y, dates, allow_negative, use_log, use_iqr_cap)

    test_preds = _fit_base_models_once(y_train, d_train, d_test, allow_negative, use_log, use_iqr_cap, fast_mode=False)
    test_preds[ENSEMBLE_NAME] = 0.5 * (test_preds[ens_pair_eval[0]] + test_preds[ens_pair_eval[1]])

    fut_preds = _fit_base_models_once(y, dates, future_dates, allow_negative, use_log, use_iqr_cap, fast_mode=False)
    fut_preds[ENSEMBLE_NAME] = 0.5 * (fut_preds[ens_pair_full[0]] + fut_preds[ens_pair_full[1]])

    model_results = {}
    scale_floor = max(float(np.mean(np.abs(y))) * 0.05, 1e-6)
    for m_name in ALL_MODEL_NAMES:
        mt = _eval_metrics(y_test, test_preds[m_name], allow_negative)
        model_results[m_name] = {
            "metrics": mt,
            "test_pred": test_preds[m_name],
            "forecast": fut_preds[m_name],
            "err_std": max(float(mt["rmse"]), scale_floor),
        }

    ranked = sorted(ALL_MODEL_NAMES, key=lambda m: model_results[m]["metrics"]["rmse"])
    best_model = ranked[0]

    return {
        "dates": dates,
        "y": y,
        "split_idx": split_idx,
        "test_dates": d_test,
        "future_dates": future_dates,
        "models": model_results,
        "ranked_models": ranked,
        "best_model": best_model,
        "ensemble_pair": ens_pair_full,
        "horizon_months": horizon_months,
        "allow_negative": allow_negative,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def _compute_product_demand(df: pd.DataFrame, col_map: dict, horizon_days: int) -> pd.DataFrame:
    date_col = col_map.get("date")
    prod_col = col_map.get("product")
    qty_col = col_map.get("quantity")
    cat_col = col_map.get("category") or next(
        (c for c in df.columns if any(k in c.lower() for k in ["category", "dept", "segment"])),
        None,
    )

    if not (date_col and prod_col and qty_col):
        return pd.DataFrame()
    if date_col not in df.columns or prod_col not in df.columns or qty_col not in df.columns:
        return pd.DataFrame()

    tmp = df[[c for c in (date_col, prod_col, qty_col, cat_col) if c and c in df.columns]].copy()
    tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp[qty_col] = pd.to_numeric(tmp[qty_col], errors="coerce").fillna(0.0)
    tmp = tmp.dropna(subset=[date_col])
    tmp[prod_col] = tmp[prod_col].astype(str).str.strip()

    valid_mask = ~tmp[prod_col].str.lower().isin(["", "unknown product", "nan", "none"])
    tmp = tmp[valid_mask]
    if tmp.empty:
        return pd.DataFrame()

    min_d = tmp[date_col].min().normalize()
    max_d = tmp[date_col].max().normalize()
    span_days = max(1, (max_d - min_d).days + 1)

    if span_days >= 180:
        recent_days = 90
        prior_days = 90
        recent_start = max_d - pd.Timedelta(days=89)
        prior_end = recent_start - pd.Timedelta(days=1)
        prior_start = prior_end - pd.Timedelta(days=89)
    else:
        recent_days = max(1, span_days // 2)
        prior_days = max(1, span_days - recent_days)
        recent_start = max_d - pd.Timedelta(days=recent_days - 1)
        prior_end = recent_start - pd.Timedelta(days=1)
        prior_start = min_d

    dt_norm = tmp[date_col].dt.normalize()
    recent_df = tmp[dt_norm >= recent_start]
    prior_df = tmp[(dt_norm >= prior_start) & (dt_norm <= prior_end)]
    if recent_df.empty:
        return pd.DataFrame()

    rec_units = recent_df.groupby(prod_col, as_index=False)[qty_col].sum().rename(columns={qty_col: "RecentUnits"})
    pri_units = prior_df.groupby(prod_col, as_index=False)[qty_col].sum().rename(columns={qty_col: "PriorUnits"})

    merged = rec_units.merge(pri_units, on=prod_col, how="left")
    merged["PriorUnits"] = merged["PriorUnits"].fillna(0.0)
    merged["RecentRate"] = merged["RecentUnits"] / float(recent_days)
    merged["PriorRate"] = merged["PriorUnits"] / float(prior_days)
    merged["EstUnits"] = np.round(merged["RecentRate"] * float(horizon_days)).astype(int)

    if cat_col and cat_col in tmp.columns:
        cat_lookup = (
            tmp.groupby(prod_col)[cat_col]
            .agg(lambda s: str(s.mode().iloc[0]).strip() if not s.mode().empty else "General")
            .reset_index()
            .rename(columns={cat_col: "Category"})
        )
        merged = merged.merge(cat_lookup, on=prod_col, how="left")
        merged["Category"] = merged["Category"].fillna("General")
    else:
        merged["Category"] = "General"

    merged = merged.sort_values(["EstUnits", "RecentUnits"], ascending=False).head(8).reset_index(drop=True)

    momentums, risks, risk_types = [], [], []
    for _, row in merged.iterrows():
        pri_r = float(row["PriorRate"])
        rec_r = float(row["RecentRate"])
        if pri_r <= 0:
            momentums.append(None)
            risks.append("New Trend")
            risk_types.append("new")
        else:
            mom = ((rec_r - pri_r) / pri_r) * 100.0
            momentums.append(mom)
            if mom >= 25.0:
                risks.append("High Demand")
                risk_types.append("high")
            elif mom >= -15.0:
                risks.append("Balanced")
                risk_types.append("balanced")
            else:
                risks.append("Cooling")
                risk_types.append("low")

    merged["Momentum"] = momentums
    merged["StockRisk"] = risks
    merged["RiskType"] = risk_types
    merged = merged.rename(columns={prod_col: "Product"})
    return merged[["Product", "Category", "EstUnits", "Momentum", "StockRisk", "RiskType"]]


def render_forecasting(add_log):
    # Clear any legacy session keys from older versions
    st.session_state.pop("fp_granularity", None)
    st.session_state.pop("fp_use_winsor", None)

    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    text_primary = "#f1f5f9" if is_dark else "#0f172a"
    text_muted = "#94a3b8" if is_dark else "#475569"
    muted_dim = "#64748b"
    border_col = "#1e2942" if is_dark else "#e2e8f0"
    row_border = "#182238" if is_dark else "#e2e8f0"
    grid_col = "rgba(148,163,184,0.12)" if is_dark else "rgba(15,23,42,0.08)"
    vgrid_col = "rgba(148,163,184,0.07)" if is_dark else "rgba(15,23,42,0.05)"
    row_hover = "rgba(99,102,241,0.08)" if is_dark else "#f1f5f9"
    best_row_bg = "rgba(99,102,241,0.10)" if is_dark else "#eef2ff"
    input_bg = "#0b1120" if is_dark else "#f8fafc"
    card_bg = "#0e1526" if is_dark else "#ffffff"

    if "df_clean" not in st.session_state or st.session_state.df_clean.empty:
        st.warning("Please load and clean a dataset in **Data Management (M1)** before opening Future Predictions.")
        return

    df_clean = st.session_state.df_clean
    col_map = st.session_state.get("col_map", {})
    demo_cols = set(st.session_state.get("dm_demo_cols", []))
    date_col = col_map.get("date")
    if not (date_col and date_col in df_clean.columns):
        st.error("A valid date column is required for monthly forecasting.")
        return

    # Scoped dark/light SaaS CSS matching NEXUS AI design
    st.markdown(f"""
<style>
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stSelectbox"] > div > div {{
    background-color: {input_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 10px !important;
    min-height: 40px !important;
    height: 40px !important;
}}
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stSelectbox"] div[data-baseweb="select"] span,
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stSelectbox"] div[data-baseweb="select"] div {{
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: {text_primary} !important;
}}
[data-testid="stMain"] [data-testid="stExpander"] {{
    background-color: {input_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 10px !important;
    margin-top: 8px !important;
}}
[data-testid="stMain"] [data-testid="stExpander"] summary span,
[data-testid="stMain"] [data-testid="stCheckbox"] label p {{
    color: {text_muted} !important;
    font-size: 0.84rem !important;
}}
.fp-table-wrap {{
    width: 100%;
    overflow-x: auto;
    margin-top: 8px;
}}
.fp-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.93rem;
}}
.fp-table thead th {{
    text-align: left;
    color: {text_muted};
    font-weight: 600;
    font-size: 0.85rem;
    padding: 13px 16px;
    border-bottom: 1px solid {border_col};
    white-space: nowrap;
}}
.fp-table tbody td {{
    padding: 15px 16px;
    border-bottom: 1px solid {row_border};
    color: {text_primary};
    white-space: nowrap;
}}
.fp-table tbody tr.fp-row-best {{
    background-color: {best_row_bg};
}}
.fp-table tbody tr:hover {{
    background-color: {row_hover};
}}
.fp-table tbody tr:last-child td {{
    border-bottom: none;
}}
.fp-bold {{
    font-weight: 700;
    color: {"#f8fafc" if is_dark else "#0f172a"};
}}
.fp-green {{
    font-weight: 700;
    color: #10b981;
}}
.fp-cyan {{
    font-weight: 700;
    color: #06b6d4;
}}
.fp-amber {{
    font-weight: 700;
    color: #f59e0b;
}}
.fp-red {{
    font-weight: 700;
    color: #fb7185;
}}
.fp-muted {{
    color: {text_muted};
}}
.fp-best-pill {{
    display: inline-block;
    margin-left: 10px;
    background: rgba(16, 185, 129, 0.16);
    color: #10b981;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 6px;
    letter-spacing: 0.3px;
    vertical-align: middle;
}}
.fp-view-pill {{
    display: inline-block;
    margin-left: 8px;
    background: rgba(6, 182, 212, 0.16);
    color: #22d3ee;
    font-size: 0.70rem;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 6px;
    letter-spacing: 0.25px;
    vertical-align: middle;
}}
.fp-risk-high {{
    display: inline-block;
    background: rgba(244, 63, 94, 0.16);
    color: #fb7185;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
}}
.fp-risk-balanced {{
    display: inline-block;
    background: rgba(16, 185, 129, 0.16);
    color: #10b981;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
}}
.fp-risk-low {{
    display: inline-block;
    background: rgba(245, 158, 11, 0.16);
    color: #f59e0b;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
}}
.fp-risk-new {{
    display: inline-block;
    background: rgba(99, 102, 241, 0.16);
    color: #818cf8;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
}}
</style>
""", unsafe_allow_html=True)

    symbol, rate = get_currency_info()
    target_options = ["Revenue", "Orders"]
    profit_col = col_map.get("profit")
    if profit_col and profit_col in df_clean.columns:
        target_options.append("Profit")

    horizon_options = list(HORIZON_MAP.keys())
    model_options = ["Best Auto-Select"] + ALL_MODEL_NAMES
    ci_options = [80, 90, 95]

    if st.session_state.get("fp_target") not in target_options:
        st.session_state["fp_target"] = "Revenue"
    if st.session_state.get("fp_horizon") not in horizon_options:
        st.session_state["fp_horizon"] = "Next Month (1M)"
    if st.session_state.get("fp_model") not in model_options:
        st.session_state["fp_model"] = "Best Auto-Select"
    if st.session_state.get("fp_ci") not in ci_options:
        st.session_state["fp_ci"] = 80

    # ---------------- ROW 1: COMPACT MONTHLY-ONLY FILTER BAR ----------------
    with st.container(border=True):
        c_tgt, c_hor, c_mod, c_ci, c_note = st.columns(
            [1.08, 1.38, 1.68, 0.72, 1.9],
            vertical_alignment="center",
        )
        with c_tgt:
            target = st.selectbox(
                "Target",
                target_options,
                format_func=lambda x: f"Target: {x}",
                key="fp_target",
                label_visibility="collapsed",
            )
        with c_hor:
            horizon_label = st.selectbox(
                "Horizon",
                horizon_options,
                format_func=lambda x: f"Horizon: {x}",
                key="fp_horizon",
                label_visibility="collapsed",
            )
        with c_mod:
            model_choice = st.selectbox(
                "Model",
                model_options,
                format_func=lambda x: f"Model: {x}",
                key="fp_model",
                label_visibility="collapsed",
            )
        with c_ci:
            ci_level = st.selectbox(
                "CI",
                ci_options,
                format_func=lambda x: f"CI: {x}%",
                key="fp_ci",
                label_visibility="collapsed",
            )
        with c_note:
            st.markdown(
                f"<div style='text-align:right;font-size:0.8rem;font-style:italic;color:{muted_dim};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'>"
                f"Monthly ML • Single R² • v4</div>",
                unsafe_allow_html=True,
            )

        with st.expander("Advanced Monthly Pipeline Settings (Leak-Free)", expanded=False):
            o1, o2, o3 = st.columns(3)
            with o1:
                drop_partial = st.checkbox(
                    "Drop incomplete first/last month",
                    value=True,
                    key="fp_drop_partial",
                    help="Excludes partial boundary months so incomplete periods do not lower hold-out R².",
                )
            with o2:
                use_log = st.checkbox(
                    "Apply log1p target transform",
                    value=True,
                    key="fp_use_log",
                    help="Stabilizes variance across seasonal peaks (automatically skipped for Profit).",
                )
            with o3:
                use_iqr_cap = st.checkbox(
                    "Cap extreme training anomalies (3× IQR)",
                    value=True,
                    key="fp_use_iqr_cap",
                    help="Uses a 3× IQR fence strictly inside training months so true festive peaks remain untouched.",
                )

    horizon_cfg = HORIZON_MAP[horizon_label]
    horizon_months = horizon_cfg["months"]
    horizon_days = horizon_cfg["days"]
    pred_col_label = horizon_cfg["pred_col"]
    allow_negative = target == "Profit"

    dm_version = int(st.session_state.get("dm_version", 0))
    cache_key = (dm_version, "v4_monthly_only_single_r2", target, horizon_label, drop_partial, use_log, use_iqr_cap)

    if st.session_state.get("fp_cache_key") != cache_key or "ml_forecast" not in st.session_state:
        ts_df, data_notes = _build_monthly_series(df_clean, col_map, target, drop_partial)
        if len(ts_df) < 6:
            st.warning(
                f"Not enough monthly periods ({len(ts_df)} found, minimum 6 required for 80/20 hold-out validation). "
                "Please upload a dataset spanning at least 6 months (18–24+ months recommended for seasonal YoY models)."
            )
            return

        with st.spinner(f"Training 6 monthly ML & seasonal models on {len(ts_df)} months..."):
            result = _train_monthly_pipeline(
                ts_df, horizon_months, allow_negative, use_log, use_iqr_cap
            )
            demand_df = _compute_product_demand(df_clean, col_map, horizon_days)

        best_name = result["best_model"]
        best_res = result["models"][best_name]

        st.session_state["ml_forecast"] = {
            "raw": result,
            "demand_df": demand_df,
            "data_notes": data_notes,
            "partial_note": " ".join(data_notes) if data_notes else None,
            "target": target,
            "horizon_label": horizon_label,
            "freq_label": "Monthly",
            "best_model": best_name,
            "best_r2": float(best_res["metrics"]["r2"]) if not math.isnan(best_res["metrics"]["r2"]) else 0.0,
            "best_rmse_raw": float(best_res["metrics"]["rmse"]),
            "next_30d_raw": float(best_res["forecast"][0]),
            "dataset_name": st.session_state.get("dataset_name", "Dataset"),
            "dm_version": dm_version,
        }
        st.session_state["fp_cache_key"] = cache_key
        r2_log = f"{best_res['metrics']['r2']:.3f}" if not math.isnan(best_res["metrics"]["r2"]) else "N/A"
        add_log("ML", f"Monthly forecast ({target}, {horizon_label}, {len(ts_df)} mo) — Best: {best_name} (R2={r2_log})")

    bundle = st.session_state["ml_forecast"]
    result = bundle["raw"]
    demand_df = bundle["demand_df"]
    data_notes = bundle.get("data_notes", [])
    ranked = result["ranked_models"]
    best_model = result["best_model"]
    active_model = best_model if model_choice == "Best Auto-Select" else model_choice
    if active_model not in result["models"]:
        active_model = best_model

    sel_res = result["models"][active_model]
    mult = 1.0 if target == "Orders" else rate
    z_score = CI_Z_SCORES[ci_level]

    hist_dates = result["dates"]
    hist_y = result["y"] * mult
    test_dates = result["test_dates"]
    test_pred = sel_res["test_pred"] * mult
    fut_dates = result["future_dates"]
    fut_pred = sel_res["forecast"] * mult

    err_std = sel_res["err_std"] * mult
    fut_low = np.empty(horizon_months, dtype=float)
    fut_high = np.empty(horizon_months, dtype=float)
    for h in range(horizon_months):
        margin = z_score * err_std * math.sqrt(1.0 + 0.15 * h)
        lo = fut_pred[h] - margin
        fut_low[h] = lo if allow_negative else max(0.0, lo)
        fut_high[h] = fut_pred[h] + margin

    conn_dates = [hist_dates[-1]] + list(fut_dates)
    conn_pred = [float(hist_y[-1])] + [float(v) for v in fut_pred]
    conn_low = [float(hist_y[-1])] + [float(v) for v in fut_low]
    conn_high = [float(hist_y[-1])] + [float(v) for v in fut_high]

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 2: ACTUALS, 20% HOLD-OUT & FUTURE FORECAST CHART ----------------
    with st.container(border=True):
        profit_est_tag = (
            " <span style='font-size:0.78rem;font-weight:600;color:#f59e0b;margin-left:6px;'>(Est.)</span>"
            if (target == "Profit" and profit_col in demo_cols)
            else ""
        )
        n_mo = len(hist_dates)
        n_test = len(test_dates)
        st.markdown(
            f"<div style='font-size:1.3rem;font-weight:700;color:{text_primary};line-height:1.25;'>"
            f"Actuals, 20% Hold-Out Validation &amp; Future Forecast ({html.escape(active_model)}){profit_est_tag}</div>"
            f"<div style='font-size:0.82rem;color:{muted_dim};margin:4px 0 10px 0;'>"
            f"Monthly series: <b style='color:{text_muted};'>{n_mo}</b> complete months "
            f"(<b style='color:{text_muted};'>{n_mo - n_test}</b> train / <b style='color:{text_muted};'>{n_test}</b> hold-out test) "
            f"• Top-2 Blend: {html.escape(result['ensemble_pair'][0].split(' (')[0])} + {html.escape(result['ensemble_pair'][1].split(' (')[0])}</div>",
            unsafe_allow_html=True,
        )

        min_y = min(
            float(np.min(hist_y)) if len(hist_y) else 0.0,
            float(np.min(fut_low)) if len(fut_low) else 0.0,
        )
        max_y = max(
            float(np.max(hist_y)) if len(hist_y) else 0.0,
            float(np.max(test_pred)) if len(test_pred) else 0.0,
            float(np.max(fut_high)) if len(fut_high) else 0.0,
        )
        yaxis_cfg = dict(
            gridcolor=grid_col,
            zeroline=(min_y < 0),
            zerolinecolor=border_col,
            tickfont=dict(color=text_muted, size=12.5),
        )
        if min_y >= 0:
            y_vals, y_labels = _nice_ticks(max_y, target, symbol, n_ticks=4)
            yaxis_cfg["tickvals"] = y_vals
            yaxis_cfg["ticktext"] = y_labels

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist_dates,
            y=hist_y,
            mode="lines+markers",
            name="Actual",
            line=dict(color="#6366f1", width=3),
            marker=dict(size=6, color="#6366f1", line=dict(color=card_bg, width=1.2)),
            customdata=[_format_hover_metric(v, target, symbol) for v in hist_y],
            hovertemplate="%{x|%b %Y}<br>Actual: <b>%{customdata}</b><extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=test_dates,
            y=test_pred,
            mode="lines+markers",
            name="Validation Fit",
            line=dict(color="#f59e0b", width=2.4, dash="dot"),
            marker=dict(size=6, color="#f59e0b", line=dict(color=card_bg, width=1)),
            customdata=[_format_hover_metric(v, target, symbol) for v in test_pred],
            hovertemplate="%{x|%b %Y}<br>Validation Fit: <b>%{customdata}</b><extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=conn_dates,
            y=conn_high,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=conn_dates,
            y=conn_low,
            mode="lines",
            name=f"{ci_level}% CI",
            fill="tonexty",
            fillcolor="rgba(6, 182, 212, 0.16)",
            line=dict(width=0),
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=conn_dates,
            y=conn_pred,
            mode="lines+markers",
            name="Future Forecast",
            line=dict(color="#06b6d4", width=2.8, dash="dash"),
            marker=dict(size=6, color="#06b6d4", line=dict(color=card_bg, width=1.2)),
            customdata=[_format_hover_metric(v, target, symbol) for v in conn_pred],
            hovertemplate="%{x|%b %Y}<br>Forecast: <b>%{customdata}</b><extra></extra>",
        ))

        fig.update_layout(
            height=425,
            margin=dict(l=18, r=24, t=18, b=58),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=text_muted, size=12.5),
            xaxis=dict(
                showgrid=True,
                gridcolor=vgrid_col,
                linecolor=border_col,
                tickformat="%b %Y",
                tickfont=dict(color=text_muted, size=12.5),
            ),
            yaxis=yaxis_cfg,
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
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        note_parts = list(data_notes)
        if n_mo < 18:
            note_parts.append(
                f"Only {n_mo} months loaded. Load all compatible Excel sheets in Data Management (M1) for full Year-over-Year seasonal accuracy."
            )
        if note_parts:
            st.markdown(
                f"<div style='font-size:0.78rem;color:{muted_dim};margin-top:-6px;'>Note: {' • '.join(html.escape(n) for n in note_parts)}</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 3: MODEL COMPARISON LEADERBOARD (SINGLE R² ONLY) ----------------
    with st.container(border=True):
        st.markdown(
            f"<div style='font-size:1.3rem;font-weight:700;color:{text_primary};margin-bottom:6px;'>"
            f"Model Comparison Leaderboard (80/20 Hold-Out Validation)</div>",
            unsafe_allow_html=True,
        )

        rows_html = []
        for m_name in ranked:
            m_data = result["models"][m_name]
            mt = m_data["metrics"]
            is_best = m_name == best_model
            is_active = m_name == active_model

            row_cls = " class='fp-row-best'" if is_best else ""
            pills = ""
            if is_best:
                pills += "<span class='fp-best-pill'>BEST</span>"
            if is_active and not is_best:
                pills += "<span class='fp-view-pill'>VIEWING</span>"

            mae_str = html.escape(_format_table_metric(mt["mae"] * mult, target, symbol))
            rmse_str = html.escape(_format_table_metric(mt["rmse"] * mult, target, symbol))
            mape_str = f"{mt['mape']:.1f}%" if not math.isnan(mt["mape"]) else "N/A"

            r2_val = mt["r2"]
            if math.isnan(r2_val):
                r2_html = "<td class='fp-muted'>N/A</td>"
            else:
                r2_cls = "fp-green" if r2_val >= 0.70 else ("fp-cyan" if r2_val >= 0.40 else ("fp-amber" if r2_val >= 0.0 else "fp-red"))
                r2_html = f"<td class='{r2_cls}'>{r2_val:.3f}</td>"

            fut_val = float(np.sum(m_data["forecast"] * mult)) if horizon_months > 1 else float(m_data["forecast"][0] * mult)
            pred_str = html.escape(_format_table_metric(fut_val, target, symbol))

            rows_html.append(
                f"<tr{row_cls}>"
                f"<td class='fp-bold'>{html.escape(m_name)}{pills}</td>"
                f"<td>{mae_str}</td>"
                f"<td>{rmse_str}</td>"
                f"<td>{mape_str}</td>"
                f"{r2_html}"
                f"<td class='fp-bold'>{pred_str}</td>"
                f"</tr>"
            )

        leaderboard_html = (
            '<div class="fp-table-wrap"><table class="fp-table">'
            '<thead><tr>'
            '<th>Model</th>'
            '<th>MAE</th>'
            '<th>RMSE</th>'
            '<th>MAPE</th>'
            '<th>R²</th>'
            f'<th>{html.escape(pred_col_label)}</th>'
            '</tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody>'
            '</table></div>'
        )
        st.markdown(leaderboard_html, unsafe_allow_html=True)
        st.markdown(
            f"<div style='font-size:0.78rem;color:{muted_dim};margin-top:10px;'>"
            f"Evaluated strictly on unmodified 20% monthly hold-out actuals (no capping or data leakage). "
            f"<span style='color:#10b981;font-weight:700;'>≥0.70 Strong</span> • "
            f"<span style='color:#06b6d4;font-weight:700;'>0.40–0.69 Moderate</span> • "
            f"<span style='color:#f59e0b;font-weight:700;'>0.00–0.39 Weak</span> • "
            f"<span style='color:#fb7185;font-weight:700;'>&lt;0.00 Below Mean</span>.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 4: PRODUCT DEMAND FORECAST ----------------
    with st.container(border=True):
        st.markdown(
            f"<div style='font-size:1.3rem;font-weight:700;color:{text_primary};margin-bottom:6px;'>"
            f"Product Demand Forecast (Next {horizon_days} Days)</div>",
            unsafe_allow_html=True,
        )

        if demand_df is None or demand_df.empty:
            st.markdown(_empty_placeholder_html(
                "Quantity / Product Column Missing",
                "Product demand forecasting requires Product and Quantity columns in the cleaned dataset.",
                height=210,
                is_dark=is_dark,
            ), unsafe_allow_html=True)
        else:
            p_rows = []
            for _, row in demand_df.iterrows():
                p_name = html.escape(str(row["Product"]))
                cat_name = html.escape(str(row["Category"]))
                est_units = f"{int(row['EstUnits']):,}"

                mom = row["Momentum"]
                if mom is None or (isinstance(mom, float) and math.isnan(mom)):
                    mom_html = "<span class='fp-muted'>New</span>"
                elif mom >= 0:
                    mom_html = f"<span style='color:#10b981;font-weight:700;'>▲ {mom:.1f}%</span>"
                else:
                    mom_html = f"<span style='color:#fb7185;font-weight:700;'>▼ {abs(mom):.1f}%</span>"

                risk_txt = html.escape(str(row["StockRisk"]))
                r_type = row["RiskType"]
                if r_type == "high":
                    risk_html = f"<span class='fp-risk-high'>{risk_txt}</span>"
                elif r_type == "balanced":
                    risk_html = f"<span class='fp-risk-balanced'>{risk_txt}</span>"
                elif r_type == "low":
                    risk_html = f"<span class='fp-risk-low'>{risk_txt}</span>"
                else:
                    risk_html = f"<span class='fp-risk-new'>{risk_txt}</span>"

                p_rows.append(
                    f"<tr>"
                    f"<td class='fp-bold'>{p_name}</td>"
                    f"<td class='fp-muted'>{cat_name}</td>"
                    f"<td class='fp-bold'>{est_units}</td>"
                    f"<td>{mom_html}</td>"
                    f"<td>{risk_html}</td>"
                    f"</tr>"
                )

            demand_html = (
                '<div class="fp-table-wrap"><table class="fp-table">'
                '<thead><tr>'
                '<th>Product</th>'
                '<th>Category</th>'
                f'<th>Est. {horizon_days}D Units</th>'
                '<th>3M Momentum</th>'
                '<th>Stock Risk</th>'
                '</tr></thead>'
                f'<tbody>{"".join(p_rows)}</tbody>'
                '</table></div>'
            )
            st.markdown(demand_html, unsafe_allow_html=True)

    # ---------------- FOOTER ----------------
    st.markdown(f"""
<div style="border-top:1px solid {border_col};margin-top:24px;padding-top:16px;display:flex;justify-content:space-between;align-items:center;font-size:0.86rem;color:{text_muted};flex-wrap:wrap;gap:10px;">
<div><span style="color:#818cf8;font-weight:700;">Local Mode</span> — M1 (Multi-Sheet Cleaning), M2 (Analytics) &amp; M5 (Monthly ML Forecasting) run live on Python/scikit-learn; RAG &amp; Chatbot modules are pending.</div>
<div style="white-space:nowrap;">NEXUS AI v1.0 • LLM + RAG + ML</div>
</div>
""", unsafe_allow_html=True)
