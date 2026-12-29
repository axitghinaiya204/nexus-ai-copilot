import html
import json
import math
import os
import re
import socket
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from modules.analytics import format_money, get_currency_info
from modules.rag_engine import _build_business_chunks, build_rag_index, retrieve_context

GEMINI_API_HOST = "generativelanguage.googleapis.com"
GEMINI_API_BASE = f"https://{GEMINI_API_HOST}/v1beta"
EXCLUDED_MODEL_PARTS = (
    "tts",
    "audio",
    "image",
    "imagen",
    "veo",
    "embed",
    "aqa",
    "robotics",
    "computer-use",
    "live",
    "whisper",
    "transcribe",
    "nano-banana",
    "customtools",
    "cyber",
)
MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ALLOWED_AGGS = {"sum", "mean", "median", "min", "max", "count", "nunique"}
ALLOWED_FILTER_OPS = {"eq", "ne", "contains", "gt", "gte", "lt", "lte", "is_negative", "is_positive"}
ALLOWED_TIME_GROUPS = {"week", "week_of_month", "month", "quarter", "year", "day", "weekday", "hour"}


# ---------------------------------------------------------------------------
# 1. SVG Icons & Safe Markdown-to-HTML Helpers
# ---------------------------------------------------------------------------
def _svg_mask_uri(inner_paths: str, stroke_width: str = "2") -> str:
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
        f"fill='none' stroke='black' stroke-width='{stroke_width}' "
        f"stroke-linecap='round' stroke-linejoin='round'>{inner_paths}</svg>"
    )
    return f"data:image/svg+xml,{quote(svg, safe='')}"


SEND_ICON_URI = _svg_mask_uri(
    "<path d='m22 2-7 20-4-9-9-4Z'/><path d='M22 2 11 13'/>",
    stroke_width="2.1",
)

ROBOT_ICON_SVG = (
    "<svg width='21' height='21' viewBox='0 0 24 24' fill='none' stroke='white' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M12 8V4H8'/>"
    "<rect width='16' height='12' x='4' y='8' rx='2'/>"
    "<path d='M2 14h2'/><path d='M20 14h2'/>"
    "<path d='M15 13v2'/><path d='M9 13v2'/></svg>"
)

SPARKLE_ICON_SVG = (
    "<svg width='26' height='26' viewBox='0 0 24 24' fill='none' stroke='#818cf8' "
    "stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z'/>"
    "<path d='M20 3v4'/><path d='M22 5h-4'/>"
    "<path d='M4 17v2'/><path d='M5 18H3'/></svg>"
)


def _safe_float(val, default: float = 0.0) -> float:
    try:
        num = float(val)
        return default if (math.isnan(num) or math.isinf(num)) else num
    except (TypeError, ValueError):
        return default


def _fmt_num(val: float, symbol: str = "", is_money: bool = True, signed: bool = False) -> str:
    v = _safe_float(val, 0.0)
    if is_money:
        if signed:
            sign = "+" if v > 0 else ("-" if v < 0 else "")
            return f"{sign}{symbol}{abs(v):,.0f}"
        return f"-{symbol}{abs(v):,.0f}" if v < 0 else f"{symbol}{v:,.0f}"
    return f"{v:+,.0f}" if signed else f"{v:,.0f}"


def _md_to_safe_html(text: str) -> str:
    """Escape raw text and convert basic Markdown (**bold**, *italic*, bullets) to safe HTML."""
    safe = html.escape((text or "").strip())
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<em>\1</em>", safe)
    safe = re.sub(
        r"`([^`\n]+?)`",
        r"<code style='font-size:0.8em;padding:1px 5px;border-radius:4px;background:rgba(148,163,184,0.14);'>\1</code>",
        safe,
    )
    out_lines: list[str] = []
    for raw in safe.splitlines():
        line = raw.strip()
        if not line:
            continue
        if re.match(r"^[-*\u2022]\s+", line):
            item = re.sub(r"^[-*\u2022]\s+", "", line)
            out_lines.append(f'<div class="cb-li">&bull; {item}</div>')
        elif re.match(r"^\d+\.\s+", line):
            out_lines.append(f'<div class="cb-li">{line}</div>')
        else:
            out_lines.append(f'<div class="cb-p">{line}</div>')
    return "".join(out_lines)


def _strip_tag(txt: str) -> str:
    return (
        txt.replace("[DATA] ", "")
        .replace("[ML-M5] ", "")
        .replace("[PLAN] ", "")
        .strip()
    )


def _df_to_records(df: pd.DataFrame | None, max_rows: int = 80) -> list[dict]:
    if df is None or df.empty:
        return []
    sub = df.head(max_rows).copy()
    records: list[dict] = []
    for _, row in sub.iterrows():
        rec = {}
        for col in sub.columns:
            v = row[col]
            if isinstance(v, (np.integer, int)):
                rec[str(col)] = int(v)
            elif isinstance(v, (np.floating, float)):
                fv = float(v)
                rec[str(col)] = None if (math.isnan(fv) or math.isinf(fv)) else round(fv, 2)
            elif isinstance(v, (pd.Timestamp, datetime)):
                rec[str(col)] = v.strftime("%Y-%m-%d")
            else:
                rec[str(col)] = str(v) if pd.notna(v) else ""
        records.append(rec)
    return records


def _df_to_prompt_table(records: list[dict], max_rows: int = 24) -> str:
    if not records:
        return "None"
    sub = records[:max_rows]
    cols = list(sub[0].keys())
    header = " | ".join(cols)
    sep = " | ".join(["---"] * len(cols))
    lines = [header, sep]
    for r in sub:
        lines.append(" | ".join(str(r.get(c, "")) for c in cols))
    if len(records) > max_rows:
        lines.append(f"... ({len(records) - max_rows} more rows shown in UI table)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Environment & Gemini API Helpers (Dec 2026 Models + Fast Thinking)
# ---------------------------------------------------------------------------
def _load_env_file_fallback() -> None:
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        except OSError:
            continue


def _get_gemini_config() -> tuple[str, str]:
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
        project_env = Path(__file__).resolve().parent.parent / ".env"
        if project_env.is_file():
            load_dotenv(dotenv_path=project_env, override=False)
    except ImportError:
        pass
    _load_env_file_fallback()

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    model_name = (os.getenv("GEMINI_MODEL") or "auto").strip()
    if model_name.startswith("models/"):
        model_name = model_name.split("/", 1)[1]
    return api_key, model_name


def _mask_key(api_key: str) -> str:
    if not api_key:
        return "Missing"
    if len(api_key) <= 8:
        return "••••"
    return f"••••{api_key[-4:]}"


def _format_http_error(exc: urllib.error.HTTPError) -> str:
    detail = ""
    try:
        raw = exc.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        detail = str(parsed.get("error", {}).get("message", "")).strip()
    except Exception:
        detail = ""

    code = exc.code
    if code in (401, 403):
        return f"API key rejected (HTTP {code}). Check GEMINI_API_KEY in .env."
    if code == 404:
        return f"Model not found (HTTP 404). {detail}".strip()
    if code == 429:
        return "Rate limit reached (HTTP 429). Retry shortly or use Local Engine."
    if code in (503, 504):
        return f"Gemini temporarily busy (HTTP {code})."
    return f"Gemini API error (HTTP {code}). {detail}".strip()


def _has_proxy_env() -> bool:
    return any(
        bool(os.getenv(k))
        for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
    )


def _tcp_probe_gemini(timeout: float = 3.5) -> tuple[bool, str]:
    if _has_proxy_env():
        return True, "Proxy configured"
    try:
        with socket.create_connection((GEMINI_API_HOST, 443), timeout=timeout):
            return True, "Reachable"
    except (TimeoutError, socket.timeout):
        return False, f"Network timeout reaching {GEMINI_API_HOST}:443 (check Wi-Fi/VPN/firewall)."
    except OSError as exc:
        return False, f"Network unreachable ({GEMINI_API_HOST}:443): {exc}"


def _model_rank(name: str) -> tuple[int, float, str]:
    """Prioritize fastest stable Flash-Lite models (e.g., gemini-3.5-flash-lite) first."""
    low = name.lower()
    ver_match = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
    ver = float(ver_match.group(1)) if ver_match else 0.0
    is_unstable = any(tok in low for tok in ("exp", "preview"))
    is_lite = "lite" in low
    is_flash = "flash" in low
    is_pro = "pro" in low

    if low == "gemini-3.5-flash-lite":
        return (-1, -3.5, low)
    if is_flash and is_lite and not is_unstable:
        tier = 0
    elif is_flash and is_lite:
        tier = 1
    elif is_flash and not is_unstable:
        tier = 2
    elif is_flash:
        tier = 3
    elif low.startswith("gemini-helium") or low.startswith("gemini-4-hydrogen"):
        tier = 4
    elif is_pro and not is_unstable:
        tier = 5
    else:
        tier = 6
    return (tier, -ver, low)


def _build_thinking_config(model_name: str) -> dict | None:
    """LOW thinkingLevel for Gemini 3+/4 models; thinkingBudget=0 for 2.5 Flash-Lite."""
    low = model_name.lower()
    if any(tok in low for tok in ("gemini-3", "gemini-4", "gemini-helium")):
        return {"thinkingLevel": "LOW"}
    if low.startswith("gemini-2.5") and "flash" in low:
        return {"thinkingBudget": 0}
    return None


def _list_available_gemini_models(api_key: str, timeout: int = 8) -> tuple[list[str], str | None]:
    url = f"{GEMINI_API_BASE}/models"
    req = urllib.request.Request(url, headers={"x-goog-api-key": api_key}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        return [], _format_http_error(exc)
    except (TimeoutError, socket.timeout):
        return [], f"Model list timed out after {timeout}s."
    except urllib.error.URLError as exc:
        return [], f"Network error listing models: {exc.reason}"
    except Exception as exc:
        return [], f"Network error: {type(exc).__name__}"

    all_gemini: list[str] = []
    chat_gemini: list[str] = []
    for item in data.get("models", []):
        methods = item.get("supportedGenerationMethods", [])
        name = str(item.get("name", ""))
        if "generateContent" in methods and name.startswith("models/"):
            short_name = name.split("/", 1)[1]
            low = short_name.lower()
            if "gemini" not in low:
                continue
            all_gemini.append(short_name)
            if not any(bad in low for bad in EXCLUDED_MODEL_PARTS):
                chat_gemini.append(short_name)

    chosen = sorted(set(chat_gemini or all_gemini), key=_model_rank)
    return chosen, None


def _gemini_raw_call(
    api_key: str,
    model_name: str,
    system_text: str,
    contents: list[dict],
    temperature: float = 0.2,
    max_tokens: int = 1100,
    timeout: int = 16,
    json_mode: bool = False,
    use_thinking_cfg: bool = True,
) -> tuple[str | None, str | None, int | None, bool]:
    gen_cfg: dict = {
        "temperature": float(temperature),
        "maxOutputTokens": int(max_tokens),
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"
    if use_thinking_cfg:
        tcfg = _build_thinking_config(model_name)
        if tcfg:
            gen_cfg["thinkingConfig"] = tcfg

    payload = {
        "system_instruction": {"parts": [{"text": system_text}]},
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    url = f"{GEMINI_API_BASE}/models/{model_name}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        err_txt = _format_http_error(exc)
        if exc.code == 400 and use_thinking_cfg and "thinking" in err_txt.lower():
            return _gemini_raw_call(
                api_key, model_name, system_text, contents,
                temperature, max_tokens, timeout, json_mode, use_thinking_cfg=False
            )
        return None, err_txt, exc.code, exc.code == 504
    except (TimeoutError, socket.timeout):
        return None, f"Timed out after {timeout}s on {model_name}.", None, True
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return None, f"Timed out after {timeout}s on {model_name}.", None, True
        return None, f"Network error ({model_name}): {exc.reason}", None, False
    except Exception as exc:
        return None, f"Connection error ({model_name}): {type(exc).__name__}", None, False

    candidates = data.get("candidates", [])
    if not candidates:
        return None, f"{model_name} returned no answer.", None, False
    parts = candidates[0].get("content", {}).get("parts", [])
    answer_text = "".join(
        p.get("text", "")
        for p in parts
        if isinstance(p, dict) and "text" in p and not p.get("thought")
    ).strip()
    if answer_text:
        return answer_text, None, 200, False
    return None, f"{model_name} returned an empty response.", None, False


def _call_gemini_resilient(
    api_key: str,
    preferred_model: str,
    system_text: str,
    contents: list[dict],
    temperature: float,
    max_tokens: int,
    timeout: int,
    add_log,
    json_mode: bool = False,
) -> tuple[str | None, str | None, str, bool]:
    ok, probe_msg = _tcp_probe_gemini(timeout=3.5)
    if not ok:
        return None, probe_msg, preferred_model or "auto", False

    tried: set[str] = set()
    pref = (preferred_model or "").strip()
    if pref.lower() in ("gemini-2.5-flash", ""):
        pref = "auto"

    err: str | None = None
    if pref.lower() != "auto":
        tried.add(pref)
        reply, err, code, is_to = _gemini_raw_call(
            api_key, pref, system_text, contents,
            temperature=temperature, max_tokens=max_tokens, timeout=timeout, json_mode=json_mode
        )
        if reply:
            return reply, None, pref, True
        if code in (401, 403):
            return None, err, pref, False
        if not is_to and code not in (404, 429, 503, 504):
            return None, err, pref, False

    live_models = st.session_state.get("cb_available_models") or []
    if not live_models or (err and "404" in err):
        live_models, list_err = _list_available_gemini_models(api_key, timeout=8)
        if list_err:
            return None, f"{err} ({list_err})" if err else list_err, pref, False
        if not live_models:
            return None, "No generateContent Gemini models available for this key.", pref, False
        st.session_state["cb_available_models"] = live_models

    candidates = [m for m in live_models if m not in tried][:2]
    last_err = err
    for cand in candidates:
        tried.add(cand)
        reply, cand_err, cand_code, cand_to = _gemini_raw_call(
            api_key, cand, system_text, contents,
            temperature=temperature, max_tokens=max_tokens, timeout=timeout, json_mode=json_mode
        )
        if reply:
            st.session_state["cb_model_choice"] = cand
            add_log("CHAT", f"Auto-selected live Gemini model: {cand}")
            return reply, None, cand, True
        last_err = cand_err
        if cand_code in (401, 403):
            break
        if not cand_to and cand_code not in (404, 429, 503, 504):
            break

    return None, last_err or "Gemini request failed.", pref, False


def _test_gemini_connection(api_key: str, model_name: str) -> tuple[bool, str]:
    if not api_key:
        return False, "GEMINI_API_KEY missing in .env."
    ok, probe_msg = _tcp_probe_gemini(timeout=3.5)
    if not ok:
        return False, probe_msg

    target = model_name if (model_name and model_name.lower() not in ("auto", "gemini-2.5-flash")) else ""
    if not target:
        models, err = _list_available_gemini_models(api_key, timeout=8)
        if err or not models:
            return False, err or "No live Gemini models returned."
        st.session_state["cb_available_models"] = models
        target = models[0]

    t0 = time.perf_counter()
    reply, err, _, _ = _gemini_raw_call(
        api_key=api_key,
        model_name=target,
        system_text="Reply with OK only.",
        contents=[{"role": "user", "parts": [{"text": "Status check"}]}],
        temperature=0.0,
        max_tokens=120,
        timeout=14,
    )
    ms = int(round((time.perf_counter() - t0) * 1000))
    if reply:
        st.session_state["cb_model_choice"] = target
        return True, f"Connected to {target} in {ms} ms!"
    return False, f"{err} ({ms} ms)"


# ---------------------------------------------------------------------------
# 3. Local RAG Knowledge Base Sync
# ---------------------------------------------------------------------------
def _ensure_rag_kb(add_log) -> dict:
    df_clean = st.session_state.df_clean
    col_map = st.session_state.get("col_map", {})
    ml_forecast = st.session_state.get("ml_forecast")
    clean_summary = st.session_state.get("dm_clean_summary")
    dataset_name = st.session_state.get("dataset_name", "Dataset")
    extra_docs = list(st.session_state.get("rag_extra_docs", {}).items())
    symbol, _ = get_currency_info()
    dm_version = int(st.session_state.get("dm_version", 0))
    has_ml_now = bool(ml_forecast and "raw" in ml_forecast)

    kb = st.session_state.get("rag_kb")
    needs_build = (
        kb is None
        or kb.get("symbol") != symbol
        or kb.get("dm_version", dm_version) != dm_version
        or kb.get("doc_count", 0) != len(extra_docs)
        or (has_ml_now and not kb.get("has_ml"))
    )
    if needs_build:
        chunks = _build_business_chunks(df_clean, col_map, ml_forecast, clean_summary, dataset_name, extra_docs)
        vec, mat = build_rag_index(chunks)
        vocab_size = len(vec.vocabulary_) if vec is not None else 0
        kb = {
            "chunks": chunks,
            "vectorizer": vec,
            "matrix": mat,
            "vocab_size": vocab_size,
            "symbol": symbol,
            "has_ml": has_ml_now,
            "doc_count": len(extra_docs),
            "dm_version": dm_version,
            "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        st.session_state["rag_kb"] = kb
        add_log("RAG", f"Auto-indexed KB for Copilot: {len(chunks)} chunks")
    return kb


# ---------------------------------------------------------------------------
# 4. Dynamic Schema Role Resolver & Cached Fast Series (1M+ Row Speed)
# ---------------------------------------------------------------------------
def _find_col_alias(df_cols: list[str], aliases: tuple[str, ...]) -> str | None:
    norm_map = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in df_cols}
    for a in aliases:
        na = re.sub(r"[^a-z0-9]", "", a.lower())
        if na in norm_map:
            return norm_map[na]
    for c in df_cols:
        cl = c.lower()
        for a in aliases:
            if a in cl:
                return c
    return None


def _resolve_roles(df_clean: pd.DataFrame, col_map: dict) -> dict[str, str | None]:
    cols = list(df_clean.columns)
    roles: dict[str, str | None] = {}

    alias_table = {
        "date": ("invoicedate", "orderdate", "date", "timestamp", "txn_date", "created_at"),
        "invoice": ("invoice", "invoiceno", "orderid", "order_id", "billno", "transactionid", "receipt"),
        "product": ("description", "product", "productname", "item", "sku", "stockcode", "title"),
        "category": ("category", "segment", "department", "productline", "sub_category", "subcategory", "group"),
        "quantity": ("quantity", "qty", "units", "volume", "count"),
        "country": ("country", "region", "market", "nation", "state", "city", "territory"),
        "customer": ("customerid", "customer_id", "customer", "client", "buyer", "userid", "member"),
        "price": ("unitprice", "unit_price", "price", "mrp", "rate", "sellingprice"),
        "cost": ("totalcost", "total_cost", "cogs", "unitcost", "unit_cost", "cost"),
        "profit": ("profit", "netprofit", "grossprofit", "net_profit", "pnl", "marginamt"),
        "revenue": ("revenue", "sales", "totalsales", "amount", "turnover", "totalprice", "gmv"),
        "status": ("status", "orderstatus", "returnflag", "cancelled", "canceled", "state"),
    }

    for role, aliases in alias_table.items():
        mapped = col_map.get(role)
        if mapped and mapped in cols:
            roles[role] = mapped
        elif role == "revenue" and "Revenue" in cols:
            roles[role] = "Revenue"
        else:
            roles[role] = _find_col_alias(cols, aliases)

    # Extra fallback: detect datetime dtype if date role wasn't matched
    if not roles.get("date"):
        for c in cols:
            if pd.api.types.is_datetime64_any_dtype(df_clean[c]):
                roles["date"] = c
                break

    # Detect numeric columns (excluding id-like high-cardinality integers where useful)
    roles["numeric_cols"] = [
        c for c in cols if pd.api.types.is_numeric_dtype(df_clean[c])
    ]
    roles["all_cols"] = cols
    return roles


def _get_df_cache(
    df_clean: pd.DataFrame,
    roles: dict,
    dataset_name: str,
    dm_version: int,
) -> dict:
    """Cache parsed 1D Series (in base currency) so 1M+ row queries run in ~30-150ms."""
    sig = (dataset_name, len(df_clean), tuple(df_clean.columns), dm_version)
    cached = st.session_state.get("cb_df_cache")
    if cached and cached.get("sig") == sig:
        return cached

    cache: dict = {"sig": sig, "roles": roles}
    if roles.get("date"):
        cache["dt"] = pd.to_datetime(df_clean[roles["date"]], errors="coerce")
        valid_dt = cache["dt"].dropna()
        if not valid_dt.empty:
            cache["min_dt"] = valid_dt.min()
            cache["max_dt"] = valid_dt.max()
            cache["years"] = sorted(valid_dt.dt.year.unique().tolist())
            cache["has_hours"] = bool((valid_dt.dt.hour != 0).any())
        else:
            cache["min_dt"] = None
            cache["max_dt"] = None
            cache["years"] = []
            cache["has_hours"] = False
    else:
        cache["dt"] = None
        cache["min_dt"] = None
        cache["max_dt"] = None
        cache["years"] = []
        cache["has_hours"] = False

    for role in ("revenue", "profit", "cost", "quantity", "price"):
        cname = roles.get(role)
        if cname and cname in df_clean.columns:
            cache[role] = pd.to_numeric(df_clean[cname], errors="coerce").fillna(0.0)
        else:
            cache[role] = None

    # Cancelled/Return mask (Invoice starting with 'C' or status column keywords)
    cancel_mask = pd.Series(False, index=df_clean.index)
    if roles.get("invoice"):
        inv_s = df_clean[roles["invoice"]].astype(str).str.strip().str.upper()
        cancel_mask = cancel_mask | inv_s.str.startswith("C")
    if roles.get("status"):
        st_s = df_clean[roles["status"]].astype(str).str.lower()
        cancel_mask = cancel_mask | st_s.str.contains("cancel|return|refund|fail", na=False)
    cache["cancel_mask"] = cancel_mask
    cache["has_cancel_rows"] = bool(cancel_mask.any())

    for dim in ("country", "category"):
        cname = roles.get(dim)
        if cname and cname in df_clean.columns and df_clean[cname].nunique(dropna=True) <= 200:
            vals = sorted({str(v).strip() for v in df_clean[cname].dropna().unique() if len(str(v).strip()) >= 2})
            cache[f"{dim}_vals"] = vals
        else:
            cache[f"{dim}_vals"] = []

    st.session_state["cb_df_cache"] = cache
    return cache


# ---------------------------------------------------------------------------
# 5. Universal Natural-Language Query Parser & Pandas Execution Engine
# ---------------------------------------------------------------------------
def _extract_limit(q: str, default: int = 10) -> int:
    m = re.search(r"\b(?:top|bottom|first|last|best|worst|show|give)\s+(\d{1,3})\b", q)
    if m:
        return max(1, min(100, int(m.group(1))))
    m2 = re.search(r"\b(\d{1,3})\s+(?:products?|items?|skus?|customers?|countries?|categories?|weeks?|months?|days?|orders?|rows?)\b", q)
    if m2:
        return max(1, min(100, int(m2.group(1))))
    return default


def _extract_months(q: str) -> list[int]:
    found: set[int] = set()
    for word, num in MONTH_MAP.items():
        if word == "may":
            # Avoid matching modal verb "may I / you may"
            if re.search(
                r"\b(?:in|of|for|during|from|to|month|vs|and|compare)\s+may\b"
                r"|\bmay\s+(?:month|sales?|revenue|profit|loss|orders?|data|trend|week|day|20\d{2}|19\d{2})\b",
                q,
            ):
                found.add(5)
        else:
            if re.search(rf"\b{word}\b", q):
                found.add(num)
    return sorted(found)


def _match_arbitrary_column(q: str, df_clean: pd.DataFrame, roles: dict) -> str | None:
    """Detect user-mentioned arbitrary columns for generic CSVs (e.g. 'payment_mode wise')."""
    known = {roles.get(k) for k in ("date", "invoice", "product", "category", "quantity", "country", "customer", "price", "cost", "profit", "revenue")}
    # Check longest names first
    for c in sorted(df_clean.columns, key=len, reverse=True):
        if c in known:
            continue
        c_space = re.sub(r"[_\-]+", " ", c.lower()).strip()
        if len(c_space) < 3:
            continue
        if re.search(rf"\b{re.escape(c_space)}\s*(?:wise|breakdown|by|group)\b", q) or re.search(
            rf"\bby\s+{re.escape(c_space)}\b", q
        ):
            return c
    return None


def _match_filter_values(q: str, df_clean: pd.DataFrame, roles: dict, cache: dict) -> dict:
    filters: dict = {}
    for dim in ("country", "category"):
        vals = cache.get(f"{dim}_vals") or []
        # Longest match first so "United Kingdom" beats shorter tokens
        for v in sorted(vals, key=len, reverse=True):
            vl = v.lower()
            if len(vl) == 2 and vl in {"in", "or", "an", "as", "at", "by", "do", "go", "if", "is", "it", "me", "my", "no", "of", "on", "so", "to", "up", "us", "we"}:
                if vl == "us" and re.search(r"\b(?:US|U\.S\.|USA)\b", q):
                    filters[dim] = v
                    break
                continue
            if re.search(rf"\b{re.escape(vl)}\b", q):
                filters[dim] = v
                break

    # Explicit product keyword search: e.g. product "lamp", about "cakestand"
    if roles.get("product"):
        pm = re.search(r'(?:product|item|sku)\s+(?:named|called|like|for|about|is)?\s*["\']([^"\']{2,40})["\']', q)
        if not pm:
            pm = re.search(r'["\']([^"\']{3,40})["\']', q)
        if pm:
            kw = pm.group(1).strip()
            if kw.lower() not in MONTH_MAP:
                filters["product_kw"] = kw
    return filters


def _compute_loss_info(
    mask: pd.Series,
    cache: dict,
    rate: float,
) -> dict:
    info = {
        "neg_rev_rows": 0, "neg_rev_sum": 0.0,
        "neg_prof_rows": 0, "neg_prof_sum": 0.0,
        "cancel_rows": 0, "cancel_rev_sum": 0.0,
        "has_any_loss": False,
    }
    rev = cache.get("revenue")
    prof = cache.get("profit")
    cmask = cache.get("cancel_mask")
    if rev is not None:
        rsub = rev[mask]
        neg_r = rsub[rsub < 0]
        info["neg_rev_rows"] = int(len(neg_r))
        info["neg_rev_sum"] = float(neg_r.sum() * rate)
    if prof is not None:
        psub = prof[mask]
        neg_p = psub[psub < 0]
        info["neg_prof_rows"] = int(len(neg_p))
        info["neg_prof_sum"] = float(neg_p.sum() * rate)
    if cmask is not None and cache.get("has_cancel_rows"):
        csub = cmask & mask
        info["cancel_rows"] = int(csub.sum())
        if rev is not None and info["cancel_rows"] > 0:
            info["cancel_rev_sum"] = float(rev[csub].sum() * rate)
    info["has_any_loss"] = bool(
        info["neg_rev_rows"] > 0 or info["neg_prof_rows"] > 0 or info["cancel_rows"] > 0
    )
    return info


def _agg_frame_for_mask(
    df_clean: pd.DataFrame,
    mask: pd.Series,
    group_series: pd.Series,
    group_label: str,
    roles: dict,
    cache: dict,
    rate: float,
) -> pd.DataFrame:
    """Fast unified group-by aggregator computing Revenue, Profit, Loss/Returns, Orders, Units, Margin %."""
    data: dict[str, pd.Series] = {"_g": group_series[mask]}
    has_rev = cache.get("revenue") is not None
    has_prof = cache.get("profit") is not None
    has_qty = cache.get("quantity") is not None
    has_inv = bool(roles.get("invoice"))
    has_cust = bool(roles.get("customer"))
    cmask = cache.get("cancel_mask")

    if has_rev:
        rv = cache["revenue"][mask] * rate
        data["_rev"] = rv
        data["_neg_rev"] = np.where(rv < 0, rv, 0.0)
    if has_prof:
        pv = cache["profit"][mask] * rate
        data["_prof"] = pv
        data["_neg_prof"] = np.where(pv < 0, pv, 0.0)
    if has_qty:
        data["_qty"] = cache["quantity"][mask]
    if has_inv:
        data["_inv"] = df_clean.loc[mask, roles["invoice"]]
    if has_cust:
        data["_cust"] = df_clean.loc[mask, roles["customer"]]
    if cmask is not None and cache.get("has_cancel_rows"):
        data["_canc"] = cmask[mask].astype(int)

    tmp = pd.DataFrame(data)
    tmp = tmp.dropna(subset=["_g"])
    if tmp.empty:
        return pd.DataFrame()

    agg_spec: dict = {"Rows": ("_g", "size")}
    if has_rev:
        agg_spec["Revenue"] = ("_rev", "sum")
        agg_spec["Neg_Rev"] = ("_neg_rev", "sum")
    if has_prof:
        agg_spec["Profit"] = ("_prof", "sum")
        agg_spec["Neg_Profit"] = ("_neg_prof", "sum")
    if has_qty:
        agg_spec["Units"] = ("_qty", "sum")
    if has_inv:
        agg_spec["Orders"] = ("_inv", "nunique")
    if has_cust:
        agg_spec["Customers"] = ("_cust", "nunique")
    if "_canc" in data:
        agg_spec["Returns_Rows"] = ("_canc", "sum")

    out = tmp.groupby("_g", as_index=False, sort=True).agg(**agg_spec)
    out = out.rename(columns={"_g": group_label})

    if "Revenue" in out.columns and "Profit" in out.columns:
        out["Margin_%"] = np.where(out["Revenue"].abs() > 0, (out["Profit"] / out["Revenue"]) * 100.0, 0.0)
    if "Revenue" in out.columns and "Neg_Rev" in out.columns and out["Neg_Rev"].abs().sum() == 0:
        out = out.drop(columns=["Neg_Rev"])
    if "Profit" in out.columns and "Neg_Profit" in out.columns and out["Neg_Profit"].abs().sum() == 0:
        out = out.drop(columns=["Neg_Profit"])
    if "Rows" in out.columns and len(out.columns) >= 4:
        out = out.drop(columns=["Rows"])

    return out


def _make_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[str],
    title: str,
    symbol: str,
    chart_type: str = "line",
) -> dict | None:
    if df is None or df.empty or x_col not in df.columns:
        return None
    valid_y = [c for c in y_cols if c in df.columns]
    if not valid_y:
        return None
    sub = df.head(40)
    series_list = []
    for yc in valid_y:
        is_money = yc.lower() in {"revenue", "profit", "loss", "cost", "neg_rev", "neg_profit", "returns", "amount", "sales"}
        series_list.append({
            "name": yc.replace("_", " "),
            "values": [round(_safe_float(v), 2) for v in sub[yc].tolist()],
            "is_money": is_money,
        })
    return {
        "type": chart_type,
        "title": title,
        "labels": [str(v) for v in sub[x_col].tolist()],
        "series": series_list,
        "symbol": symbol,
    }


def _apply_filters(
    df_clean: pd.DataFrame,
    roles: dict,
    cache: dict,
    months: list[int],
    years: list[int],
    quarters: list[int],
    iso_week: int | None,
    last_n_days: int | None,
    date_range: tuple[str, str] | None,
    val_filters: dict,
    only_loss: bool = False,
) -> tuple[pd.Series, list[str]]:
    mask = pd.Series(True, index=df_clean.index)
    tags: list[str] = []
    dt = cache.get("dt")

    if dt is not None:
        if years:
            mask &= dt.dt.year.isin(years)
            tags.append(f"Year: {', '.join(str(y) for y in years)}")
        if months:
            mask &= dt.dt.month.isin(months)
            tags.append(f"Month: {', '.join(MONTH_NAMES[m] for m in months)}")
        if quarters:
            mask &= dt.dt.quarter.isin(quarters)
            tags.append(f"Quarter: {', '.join(f'Q{q}' for q in quarters)}")
        if iso_week is not None and not months:
            mask &= dt.dt.isocalendar().week.astype("Int64") == int(iso_week)
            tags.append(f"ISO Week: W{iso_week:02d}")
        if last_n_days and cache.get("max_dt") is not None:
            cutoff = cache["max_dt"] - pd.Timedelta(days=int(last_n_days))
            mask &= dt > cutoff
            tags.append(f"Last {last_n_days} days")
        if date_range:
            s_dt = pd.to_datetime(date_range[0], errors="coerce")
            e_dt = pd.to_datetime(date_range[1], errors="coerce")
            if pd.notna(s_dt) and pd.notna(e_dt):
                mask &= (dt >= s_dt) & (dt <= e_dt)
                tags.append(f"{date_range[0]} to {date_range[1]}")

    for dim in ("country", "category"):
        if dim in val_filters and roles.get(dim):
            target = val_filters[dim]
            mask &= df_clean[roles[dim]].astype(str).str.strip().str.lower() == target.lower()
            tags.append(f"{dim.title()}: {target}")

    if "product_kw" in val_filters and roles.get("product"):
        kw = val_filters["product_kw"]
        mask &= df_clean[roles["product"]].astype(str).str.contains(re.escape(kw), case=False, na=False)
        tags.append(f"Product ~ '{kw}'")

    if only_loss:
        lmask = pd.Series(False, index=df_clean.index)
        if cache.get("profit") is not None:
            lmask |= cache["profit"] < 0
        if cache.get("revenue") is not None:
            lmask |= cache["revenue"] < 0
        if cache.get("has_cancel_rows"):
            lmask |= cache["cancel_mask"]
        mask &= lmask
        tags.append("Loss/Returns only")

    return mask, tags


def _run_universal_local_engine(
    query: str,
    df_clean: pd.DataFrame,
    roles: dict,
    cache: dict,
    ml_forecast: dict | None,
    symbol: str,
    rate: float,
) -> dict:
    """Comprehensive instant pandas engine answering loss, profit, week/month/day/quarter/year, etc."""
    q = query.lower().strip()
    if re.fullmatch(r"(hi|hello|hey|namaste|hii+|helo|good\s+(morning|afternoon|evening))[\s!?.]*", q):
        return {
            "intents": ["Greeting"],
            "facts": [],
            "answer": (
                "**Hello! Main aapke dataset ke kisi bhi sawaal ka exact answer dene ke liye ready hoon.**\n"
                "- Poochhein: **week wise profit/loss**, **month wise sales**, **July week wise breakdown**, **top 10 products**, **worst/underperforming SKUs**, **customers**, **countries**, ya **dataset summary**.\n"
                "- Forecast ke liye **Future Predictions (M5)** run karke next month prediction bhi pooch sakte hain."
            ),
            "table_records": [],
            "table_title": "",
            "expand_table": False,
            "chart": None,
            "confidence": "high",
        }

    intents: list[str] = []
    facts: list[str] = []
    lines: list[str] = []
    table_df: pd.DataFrame | None = None
    table_title = ""
    expand_table = False
    chart_spec: dict | None = None
    confidence = "high"

    # Parse query attributes
    limit = _extract_limit(q, default=12)
    months = _extract_months(q)
    years_in_q = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", q)]
    years = [y for y in years_in_q if y in (cache.get("years") or [])]
    quarters = sorted({int(m) for m in re.findall(r"\bq([1-4])\b|\bquarter\s*([1-4])\b", q) for m in m if m})

    iso_week = None
    wm = re.search(r"\bweek\s*#?\s*(\d{1,2})\b", q)
    if wm and not re.search(r"\bweek\s*(?:wise|-wise|by|breakdown)\b", q):
        iso_week = int(wm.group(1))

    last_n_days = None
    dm = re.search(r"\b(?:last|past|recent)\s+(\d{1,3})\s*(days?|weeks?|months?)\b", q)
    if dm:
        num = int(dm.group(1))
        unit = dm.group(2)
        if unit.startswith("day"):
            last_n_days = num
        elif unit.startswith("week"):
            last_n_days = num * 7
        else:
            last_n_days = num * 30
    elif re.search(r"\blast\s+week\b", q):
        last_n_days = 7
    elif re.search(r"\blast\s+month\b", q) and not months:
        last_n_days = 30
    elif re.search(r"\byesterday\b", q):
        last_n_days = 1

    iso_dates = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", q)
    date_range = (iso_dates[0], iso_dates[1]) if len(iso_dates) >= 2 else None

    val_filters = _match_filter_values(q, df_clean, roles, cache)

    # Intent flags
    ask_loss = any(w in q for w in ["loss", "losses", "nuksan", "nuksaan", "return", "refund", "cancel", "negative", "minus"])
    ask_profit = any(w in q for w in ["profit", "margin", "munafa", "fayda", "net income", "gross", "earning"])
    ask_cost = any(w in q for w in ["cost", "cogs", "expense", "kharcha"])
    ask_underperf = any(w in q for w in ["underperform", "declin", "cooling", "slow", "worst", "lowest", "bottom", "weak", "dead", "kam", "gir", "drop", "dip"])
    ask_top = any(w in q for w in ["top", "highest", "best", "most", "largest", "sabse zyada", "sabse jada", "maximum", "max", "leader", "peak"])
    ask_compare = bool(re.search(r"\b(compare|versus|vs\.?|difference between)\b", q))
    ask_corr = any(w in q for w in ["correlation", "correlate", "relationship between", "corr"])
    ask_schema = any(w in q for w in ["column", "schema", "how many rows", "total rows", "dataset info", "dataset size", "shape", "describe", "missing", "null", "duplicate", "data quality"])
    ask_ml = any(w in q for w in ["predict", "forecast", "next month", "future", "r2", "rmse", "mae", "mape", "ml model", "sarima", "gradient", "agla mahina", "agle mahine"])
    ask_doc = any(w in q for w in ["doc", "pdf", "report", "policy", "sop", "memo", "annual report", "mentioned"])
    ask_exec = any(w in q for w in ["analyse", "analyze", "summary", "overall", "overview", "performance", "kpi", "explain"])
    ask_cust = any(w in q for w in ["customer", "client", "buyer", "repeat", "grahak"])
    ask_orders = bool(re.search(r"\b(orders?|invoices?|transactions?|aov|average order)\b", q))
    ask_price = bool(re.search(r"\b(price|mrp|rate|unit price)\b", q))
    ask_qty = any(w in q for w in ["quantity", "qty", "units", "volume"])
    ask_table = any(w in q for w in ["table", "list", "all ", "breakdown", "wise", "weekly", "monthly", "daily", "quarterly", "yearly", "show "])
    ask_chart = any(w in q for w in ["chart", "graph", "plot", "trend", "visual", "wise", "weekly", "monthly", "daily", "quarterly", "yearly", "compare"])

    # Time granularity detection
    granularity: str | None = None
    if re.search(r"\b(weekday|weekend|day of week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", q):
        granularity = "weekday"
    elif re.search(r"\b(hour|hourly|peak hour|time of day)\b", q) and cache.get("has_hours"):
        granularity = "hour"
    elif re.search(r"\b(week|weekly|weekwise|hafta|hafte|wow)\b", q) and iso_week is None:
        granularity = "week_of_month" if months else "week"
    elif re.search(r"\b(day\s*wise|daywise|day-wise|daily|per day|date\s*wise|each day|roz)\b", q):
        granularity = "day"
    elif re.search(r"\b(quarter|quarterly|qoq)\b", q) and not quarters:
        granularity = "quarter"
    elif re.search(r"\b(year\s*wise|yearwise|year-wise|yearly|annual|yoy|har saal)\b", q) and not ask_doc:
        granularity = "year"
    elif re.search(r"\b(month\s*wise|monthwise|month-wise|monthly|all months|per month|mahine|mahina\s*wise|sales trend|revenue trend|profit trend|loss trend|trend|mom)\b", q):
        granularity = "month"

    # Dimension detection
    dimension: str | None = None
    if re.search(r"\b(products?|items?|skus?|stockcode|description)\b", q):
        dimension = "product"
    elif re.search(r"\b(categor|segment|department)\b", q):
        dimension = "category"
    elif re.search(r"\b(countr|region|market|desh|state|city|territory)\b", q):
        dimension = "country"
    elif ask_cust:
        dimension = "customer"
    else:
        arb_col = _match_arbitrary_column(q, df_clean, roles)
        if arb_col:
            dimension = f"col:{arb_col}"

    # Sort direction & metric
    sort_asc = bool(
        re.search(r"\b(worst|lowest|bottom|least|smallest|minimum|min|slowest|weakest|underperform|declin|kam)\b", q)
    )
    if ask_loss and not ask_profit:
        primary_sort = "Neg_Profit" if (cache.get("profit") is not None) else ("Neg_Rev" if cache.get("revenue") is not None else "Revenue")
    elif ask_profit:
        primary_sort = "Profit" if cache.get("profit") is not None else "Revenue"
    elif ask_qty and not any(w in q for w in ["revenue", "sales"]):
        primary_sort = "Units"
    elif ask_orders and not any(w in q for w in ["revenue", "sales", "profit"]):
        primary_sort = "Orders"
    else:
        primary_sort = "Revenue"

    # Check if user asked a dataset schema / meta / quality question
    if ask_schema:
        intents.append("Dataset Schema")
        n_rows, n_cols = df_clean.shape
        miss_total = int(df_clean.isna().sum().sum())
        dups = int(df_clean.duplicated().sum())
        date_span = (
            f"{cache['min_dt'].strftime('%Y-%m-%d')} to {cache['max_dt'].strftime('%Y-%m-%d')}"
            if cache.get("min_dt") is not None
            else "No date column"
        )
        facts.append(f"[DATA] Dataset Shape: {n_rows:,} rows x {n_cols} columns | Date Range: {date_span}.")
        facts.append(f"[DATA] Missing Values: {miss_total:,} cells | Exact Duplicate Rows: {dups:,}.")
        schema_rows = []
        for c in df_clean.columns:
            schema_rows.append({
                "Column": c,
                "Type": str(df_clean[c].dtype),
                "Missing": int(df_clean[c].isna().sum()),
                "Unique": int(df_clean[c].nunique(dropna=True)),
            })
        table_df = pd.DataFrame(schema_rows)
        table_title = "Dataset Schema & Data Quality"
        expand_table = True
        lines = [
            f"**Dataset has {n_rows:,} rows and {n_cols} columns ({date_span}).**",
            f"- Columns: `{', '.join(df_clean.columns[:10])}`{'...' if n_cols > 10 else ''}.",
            f"- Data quality: **{miss_total:,}** missing cells, **{dups:,}** exact duplicate rows.",
        ]
        return {
            "intents": intents,
            "facts": facts,
            "answer": "\n".join(lines),
            "table_records": _df_to_records(table_df),
            "table_title": table_title,
            "expand_table": expand_table,
            "chart": None,
            "confidence": "high",
        }

    # Correlation analysis
    if ask_corr:
        intents.append("Correlation")
        num_cols = roles.get("numeric_cols") or []
        if len(num_cols) >= 2:
            # Sample safely if > 200k rows so correlation is instant
            sub_num = df_clean[num_cols].sample(min(len(df_clean), 200_000), random_state=42) if len(df_clean) > 200_000 else df_clean[num_cols]
            corr_df = sub_num.corr(numeric_only=True).round(3)
            # Find mentioned pair or strongest pair
            mentioned = [c for c in num_cols if re.sub(r"[_\-]+", " ", c.lower()) in q]
            pairs = []
            for i, c1 in enumerate(num_cols):
                for c2 in num_cols[i + 1:]:
                    val = _safe_float(corr_df.loc[c1, c2], 0.0)
                    pairs.append((c1, c2, val))
            pairs.sort(key=lambda x: abs(x[2]), reverse=True)
            if len(mentioned) >= 2:
                c1, c2 = mentioned[0], mentioned[1]
                rval = _safe_float(corr_df.loc[c1, c2], 0.0)
                lead = f"Correlation between **{c1}** and **{c2}** is **{rval:+.3f}**."
            elif pairs:
                c1, c2, rval = pairs[0]
                lead = f"Strongest correlation is **{c1}** vs **{c2}** (**{rval:+.3f}**)."
            else:
                lead = "Computed numeric correlation matrix."
            top_pairs_txt = "; ".join(f"{a} vs {b}: {v:+.3f}" for a, b, v in pairs[:4])
            facts.append(f"[DATA] {lead.replace('**', '')}")
            facts.append(f"[DATA] Top pairs: {top_pairs_txt}.")
            table_df = corr_df.reset_index().rename(columns={"index": "Column"})
            table_title = "Correlation Matrix"
            expand_table = True
            return {
                "intents": intents,
                "facts": facts,
                "answer": f"**{lead.replace('**', '')}**\n- Top pairs: {top_pairs_txt}.\n- Full matrix niche table mein diya gaya hai.",
                "table_records": _df_to_records(table_df),
                "table_title": table_title,
                "expand_table": expand_table,
                "chart": None,
                "confidence": "high",
            }

    # Build filtered mask
    base_mask, filter_tags = _apply_filters(
        df_clean, roles, cache, months, years, quarters, iso_week, last_n_days, date_range, val_filters, only_loss=False
    )
    scope_txt = f" ({', '.join(filter_tags)})" if filter_tags else ""
    if int(base_mask.sum()) == 0:
        return {
            "intents": intents or ["Filter"],
            "facts": [f"[DATA] 0 rows matched filter{scope_txt}."],
            "answer": f"**Is filter ke liye dataset mein 0 rows mili{scope_txt}.**\n- Date range ya country/product spelling check karke dobara poochhein.\n- Dataset range: **{cache['min_dt'].strftime('%Y-%m-%d') if cache.get('min_dt') is not None else 'N/A'}** to **{cache['max_dt'].strftime('%Y-%m-%d') if cache.get('max_dt') is not None else 'N/A'}**.",
            "table_records": [],
            "table_title": "",
            "expand_table": False,
            "chart": None,
            "confidence": "high",
        }

    # Helper KPIs for filtered scope
    loss_info = _compute_loss_info(base_mask, cache, rate)
    rev_tot = float(cache["revenue"][base_mask].sum() * rate) if cache.get("revenue") is not None else 0.0
    prof_tot = float(cache["profit"][base_mask].sum() * rate) if cache.get("profit") is not None else None
    cost_tot = float(cache["cost"][base_mask].sum() * rate) if cache.get("cost") is not None else None
    qty_tot = float(cache["quantity"][base_mask].sum()) if cache.get("quantity") is not None else None
    ord_tot = int(df_clean.loc[base_mask, roles["invoice"]].nunique()) if roles.get("invoice") else int(base_mask.sum())
    cust_tot = int(df_clean.loc[base_mask, roles["customer"]].nunique()) if roles.get("customer") else None
    margin_pct = (prof_tot / rev_tot * 100.0) if (prof_tot is not None and abs(rev_tot) > 0) else None
    aov = (rev_tot / ord_tot) if ord_tot > 0 else None

    if cache.get("revenue") is not None:
        facts.append(f"[DATA] Revenue{scope_txt}: {format_money(rev_tot, symbol)} ({_fmt_num(rev_tot, symbol)}) across {int(base_mask.sum()):,} rows.")
    if prof_tot is not None:
        facts.append(f"[DATA] Profit{scope_txt}: {format_money(prof_tot, symbol)} ({_fmt_num(prof_tot, symbol)}) | Margin: {margin_pct:.1f}%.")
    if cost_tot is not None and (ask_cost or ask_profit):
        facts.append(f"[DATA] Cost{scope_txt}: {format_money(cost_tot, symbol)} ({_fmt_num(cost_tot, symbol)}).")
    facts.append(f"[DATA] Orders{scope_txt}: {ord_tot:,}" + (f" | AOV: {_fmt_num(aov, symbol)}" if aov is not None else "") + ".")
    if qty_tot is not None and (ask_qty or ask_exec or dimension):
        facts.append(f"[DATA] Units Sold{scope_txt}: {qty_tot:,.0f}.")
    if cust_tot is not None and (ask_cust or ask_exec):
        facts.append(f"[DATA] Unique Customers{scope_txt}: {cust_tot:,}.")
    if ask_loss or loss_info["has_any_loss"]:
        if loss_info["has_any_loss"]:
            l_parts = []
            if loss_info["neg_rev_rows"] > 0:
                l_parts.append(f"Neg Revenue: {_fmt_num(loss_info['neg_rev_sum'], symbol)} ({loss_info['neg_rev_rows']:,} rows)")
            if loss_info["neg_prof_rows"] > 0:
                l_parts.append(f"Neg Profit: {_fmt_num(loss_info['neg_prof_sum'], symbol)} ({loss_info['neg_prof_rows']:,} rows)")
            if loss_info["cancel_rows"] > 0:
                l_parts.append(f"Returns/Cancelled: {loss_info['cancel_rows']:,} rows ({_fmt_num(loss_info['cancel_rev_sum'], symbol)})")
            facts.append(f"[DATA] Direct Loss/Returns{scope_txt}: {' | '.join(l_parts)}.")
        elif ask_loss:
            facts.append(f"[DATA] Direct negative revenue/profit/cancelled rows{scope_txt}: 0 (cleaned dataset).")

    # Tag descriptive intents
    if ask_loss:
        intents.append("Loss & Returns")
    if ask_profit:
        intents.append("Profit & Margin")
    if ask_cost:
        intents.append("Cost Analysis")
    if ask_ml:
        intents.append("ML Forecast")
    if ask_doc:
        intents.append("Document RAG")
    if ask_compare:
        intents.append("Comparison")

    # ---- CASE A: Compare two months or two years ----
    if ask_compare and cache.get("dt") is not None and (len(months) >= 2 or len(years) >= 2):
        dt = cache["dt"]
        comp_rows = []
        if len(months) >= 2:
            g_label = "Month"
            for m_num in months[:4]:
                mm, _ = _apply_filters(df_clean, roles, cache, [m_num], years, quarters, None, None, None, val_filters)
                rv = float(cache["revenue"][mm].sum() * rate) if cache.get("revenue") is not None else 0.0
                pv = float(cache["profit"][mm].sum() * rate) if cache.get("profit") is not None else 0.0
                ov = int(df_clean.loc[mm, roles["invoice"]].nunique()) if roles.get("invoice") else int(mm.sum())
                li = _compute_loss_info(mm, cache, rate)
                row_d = {g_label: MONTH_NAMES[m_num], "Revenue": round(rv, 0), "Orders": ov}
                if cache.get("profit") is not None:
                    row_d["Profit"] = round(pv, 0)
                    row_d["Margin_%"] = round((pv / rv * 100.0) if rv else 0.0, 1)
                if li["has_any_loss"]:
                    row_d["Loss_Returns"] = round(li["neg_prof_sum"] if li["neg_prof_rows"] else li["neg_rev_sum"], 0)
                comp_rows.append(row_d)
        else:
            g_label = "Year"
            for y_num in sorted(years)[:4]:
                ym, _ = _apply_filters(df_clean, roles, cache, months, [y_num], quarters, None, None, None, val_filters)
                rv = float(cache["revenue"][ym].sum() * rate) if cache.get("revenue") is not None else 0.0
                pv = float(cache["profit"][ym].sum() * rate) if cache.get("profit") is not None else 0.0
                ov = int(df_clean.loc[ym, roles["invoice"]].nunique()) if roles.get("invoice") else int(ym.sum())
                row_d = {g_label: str(y_num), "Revenue": round(rv, 0), "Orders": ov}
                if cache.get("profit") is not None:
                    row_d["Profit"] = round(pv, 0)
                    row_d["Margin_%"] = round((pv / rv * 100.0) if rv else 0.0, 1)
                comp_rows.append(row_d)

        table_df = pd.DataFrame(comp_rows)
        table_title = f"Comparison ({g_label}-wise){scope_txt}"
        expand_table = True
        y_cols = [c for c in ("Revenue", "Profit") if c in table_df.columns]
        chart_spec = _make_chart(table_df, g_label, y_cols, table_title, symbol, chart_type="bar")

        if len(table_df) >= 2:
            a, b = table_df.iloc[0], table_df.iloc[-1]
            diff = float(b["Revenue"] - a["Revenue"])
            pct = (diff / a["Revenue"] * 100.0) if a["Revenue"] else 0.0
            lead = f"{a[g_label]} vs {b[g_label]}: Revenue {_fmt_num(a['Revenue'], symbol)} -> {_fmt_num(b['Revenue'], symbol)} ({pct:+.1f}%, {_fmt_num(diff, symbol, signed=True)})."
            lines.append(f"**{lead}**")
            if "Profit" in table_df.columns:
                pdiff = float(b["Profit"] - a["Profit"])
                lines.append(f"- Profit: {_fmt_num(a['Profit'], symbol)} -> {_fmt_num(b['Profit'], symbol)} ({_fmt_num(pdiff, symbol, signed=True)}).")
            lines.append(f"- Orders: {int(a['Orders']):,} -> {int(b['Orders']):,}.")
            facts.append(f"[DATA] {lead}")

        return {
            "intents": intents,
            "facts": facts,
            "answer": "\n".join(lines),
            "table_records": _df_to_records(table_df),
            "table_title": table_title,
            "expand_table": expand_table,
            "chart": chart_spec,
            "confidence": "high",
        }

    # ---- CASE B: Time-Series Breakdown (week / week_of_month / month / quarter / year / day / weekday / hour) ----
    if granularity and cache.get("dt") is not None:
        intents.append(f"{granularity.replace('_', ' ').title()} Analysis")
        dt = cache["dt"]
        valid_mask = base_mask & dt.notna()
        g_label = "Period"
        if granularity == "week":
            iso = dt.dt.isocalendar()
            g_series = iso.year.astype("Int64").astype(str) + "-W" + iso.week.astype("Int64").astype(str).str.zfill(2)
            g_label = "Week"
        elif granularity == "week_of_month":
            wom = ((dt.dt.day - 1) // 7) + 1
            day_rng = wom.map({1: "W1 (1-7)", 2: "W2 (8-14)", 3: "W3 (15-21)", 4: "W4 (22-28)", 5: "W5 (29-31)"})
            if len(years) == 1 or len(cache.get("years") or []) == 1:
                g_series = day_rng
            else:
                g_series = dt.dt.year.astype("Int64").astype(str) + " " + day_rng.astype(str)
            g_label = "Month_Week"
        elif granularity == "month":
            g_series = dt.dt.to_period("M").astype(str)
            g_label = "Month"
        elif granularity == "quarter":
            g_series = dt.dt.year.astype("Int64").astype(str) + "-Q" + dt.dt.quarter.astype("Int64").astype(str)
            g_label = "Quarter"
        elif granularity == "year":
            g_series = dt.dt.year.astype("Int64").astype(str)
            g_label = "Year"
        elif granularity == "day":
            g_series = dt.dt.strftime("%Y-%m-%d")
            g_label = "Date"
        elif granularity == "weekday":
            g_series = dt.dt.day_name()
            g_label = "Weekday"
        else:
            g_series = dt.dt.hour.astype("Int64").astype(str).str.zfill(2) + ":00"
            g_label = "Hour"

        table_df = _agg_frame_for_mask(df_clean, valid_mask, g_series, g_label, roles, cache, rate)
        if not table_df.empty:
            if granularity == "weekday":
                table_df["_ord"] = table_df[g_label].map({d: i for i, d in enumerate(WEEKDAY_ORDER)}).fillna(99)
                table_df = table_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
            else:
                table_df = table_df.sort_values(g_label).reset_index(drop=True)

            # Add period-over-period % change for ordered periods
            if granularity not in ("weekday", "hour") and len(table_df) >= 2 and "Revenue" in table_df.columns:
                prev_r = table_df["Revenue"].shift(1)
                table_df["Chg_%"] = np.where(prev_r.abs() > 0, ((table_df["Revenue"] - prev_r) / prev_r.abs()) * 100.0, np.nan)
                table_df["Chg_Val"] = table_df["Revenue"] - prev_r

            # Pick headline & key insights
            metric_col = "Profit" if (ask_profit and not ask_loss and "Profit" in table_df.columns) else "Revenue"
            if ask_loss and "Neg_Profit" in table_df.columns:
                metric_col = "Neg_Profit"
            elif ask_loss and "Neg_Rev" in table_df.columns:
                metric_col = "Neg_Rev"

            best_r = table_df.loc[table_df[metric_col].idxmax()]
            worst_r = table_df.loc[table_df[metric_col].idxmin()]

            display_title = f"{g_label.replace('_', ' ')}-wise Summary{scope_txt}"
            table_title = display_title
            expand_table = True

            # Chart: bar for weekday/week_of_month/year/quarter, line for week/month/day/hour
            if ask_loss and any(c in table_df.columns for c in ("Neg_Profit", "Neg_Rev")):
                loss_col = "Neg_Profit" if "Neg_Profit" in table_df.columns else "Neg_Rev"
                y_cols = [loss_col] + (["Profit"] if "Profit" in table_df.columns and loss_col != "Profit" else [])
                ctype = "bar"
            elif ask_profit and "Profit" in table_df.columns:
                y_cols = ["Revenue", "Profit"] if "Revenue" in table_df.columns else ["Profit"]
                ctype = "bar" if granularity in ("weekday", "week_of_month", "year", "quarter") else "line"
            else:
                y_cols = ["Revenue"] + (["Profit"] if "Profit" in table_df.columns and len(table_df) <= 24 else [])
                ctype = "bar" if granularity in ("weekday", "week_of_month", "year", "quarter") else "line"

            chart_spec = _make_chart(table_df, g_label, y_cols, display_title, symbol, chart_type=ctype)

            # Compose concise summary
            if ask_loss and loss_info["has_any_loss"]:
                l_col = "Neg_Profit" if "Neg_Profit" in table_df.columns else ("Neg_Rev" if "Neg_Rev" in table_df.columns else None)
                if l_col:
                    wl = table_df.loc[table_df[l_col].idxmin()]
                    lines.append(
                        f"**{g_label.replace('_', ' ')}-wise Loss/Returns{scope_txt}: Total {_fmt_num(float(table_df[l_col].sum()), symbol)}; worst was {wl[g_label]} ({_fmt_num(wl[l_col], symbol)}).**"
                    )
                else:
                    lines.append(f"**{display_title} ({len(table_df)} periods) — Returns rows: {loss_info['cancel_rows']:,}.**")
            elif ask_loss and not loss_info["has_any_loss"]:
                lines.append(
                    f"**Cleaned dataset mein negative revenue/profit rows 0 hain{scope_txt}; {g_label.replace('_', ' ')}-wise lowest revenue {worst_r[g_label]} ({_fmt_num(worst_r['Revenue'], symbol)}) raha.**"
                )
            else:
                tot_line = f"Total {_fmt_num(rev_tot, symbol)}"
                if prof_tot is not None:
                    tot_line += f", Profit {_fmt_num(prof_tot, symbol)} ({margin_pct:.1f}%)"
                lines.append(f"**{display_title} ({len(table_df)} periods): {tot_line}.**")

            lines.append(
                f"- Highest **{metric_col.replace('_', ' ')}**: **{best_r[g_label]}** ({_fmt_num(best_r[metric_col], symbol)}) | Lowest: **{worst_r[g_label]}** ({_fmt_num(worst_r[metric_col], symbol)})."
            )
            if "Chg_%" in table_df.columns and table_df["Chg_%"].notna().any():
                drop_idx = table_df["Chg_Val"].idxmin()
                if pd.notna(drop_idx) and table_df.loc[drop_idx, "Chg_Val"] < 0:
                    dr = table_df.loc[drop_idx]
                    prev_lbl = table_df.loc[drop_idx - 1, g_label] if drop_idx > 0 else "prev"
                    lines.append(
                        f"- Largest drop: **{prev_lbl} -> {dr[g_label]}** ({dr['Chg_%']:.1f}%, {_fmt_num(dr['Chg_Val'], symbol, signed=True)}). Full breakdown niche table mein hai."
                    )
                else:
                    lines.append(f"- Har {g_label.lower().replace('_', ' ')} ke exact numbers niche expandable table aur chart mein hain.")
            elif granularity == "weekday":
                wknd = table_df[table_df[g_label].isin(["Saturday", "Sunday"])]["Revenue"].sum() if "Revenue" in table_df.columns else 0
                wkdy = table_df[~table_df[g_label].isin(["Saturday", "Sunday"])]["Revenue"].sum() if "Revenue" in table_df.columns else 0
                lines.append(f"- Weekday Revenue: **{_fmt_num(wkdy, symbol)}** | Weekend Revenue: **{_fmt_num(wknd, symbol)}**.")

            facts.append(f"[DATA] {g_label}-wise Peak: {best_r[g_label]} ({_fmt_num(best_r[metric_col], symbol)}) | Low: {worst_r[g_label]} ({_fmt_num(worst_r[metric_col], symbol)}).")

            # If > 60 rows (e.g., daily over 2 years), keep newest 60 in UI table
            if len(table_df) > 60:
                table_df = table_df.tail(60).reset_index(drop=True)
                table_title += " (latest 60)"

            return {
                "intents": intents,
                "facts": facts,
                "answer": "\n".join(lines[:3]),
                "table_records": _df_to_records(table_df, max_rows=80),
                "table_title": table_title,
                "expand_table": expand_table,
                "chart": chart_spec,
                "confidence": "high",
            }

    # ---- CASE C: Dimension Breakdown (product / category / country / customer / arbitrary column) ----
    if dimension:
        if dimension.startswith("col:"):
            dim_col = dimension.split(":", 1)[1]
            dim_label = dim_col
        else:
            dim_col = roles.get(dimension)
            dim_label = dimension.title()

        if dim_col and dim_col in df_clean.columns:
            intents.append(f"{dim_label} Breakdown")

            # Special underperforming 90D drop when user asks underperforming/declining products without month filter
            if dimension == "product" and ask_underperf and not months and not ask_loss and cache.get("dt") is not None and cache.get("revenue") is not None:
                dt = cache["dt"]
                if (cache["max_dt"] - cache["min_dt"]).days >= 120:
                    cut_rec = cache["max_dt"] - pd.Timedelta(days=90)
                    cut_pri = cache["max_dt"] - pd.Timedelta(days=180)
                    tmp_u = pd.DataFrame({
                        "Product": df_clean.loc[base_mask, dim_col].astype(str).str.strip(),
                        "_dt": dt[base_mask],
                        "_rev": cache["revenue"][base_mask] * rate,
                    })
                    rec = tmp_u[tmp_u["_dt"] > cut_rec].groupby("Product", as_index=False)["_rev"].sum().rename(columns={"_rev": "Recent_90D"})
                    pri = tmp_u[(tmp_u["_dt"] > cut_pri) & (tmp_u["_dt"] <= cut_rec)].groupby("Product", as_index=False)["_rev"].sum().rename(columns={"_rev": "Prior_90D"})
                    mg = pri.merge(rec, on="Product", how="left").fillna({"Recent_90D": 0.0})
                    min_pri = max(1.0, float(mg["Prior_90D"].sum()) * 0.0005)
                    mg = mg[mg["Prior_90D"] >= min_pri].copy()
                    if not mg.empty:
                        mg["Drop_Val"] = mg["Recent_90D"] - mg["Prior_90D"]
                        mg["Drop_%"] = (mg["Drop_Val"] / mg["Prior_90D"]) * 100.0
                        dec = mg[mg["Drop_Val"] < 0].sort_values("Drop_Val", ascending=True).head(limit).reset_index(drop=True)
                        grw = mg[mg["Drop_Val"] > 0].sort_values("Drop_Val", ascending=False).head(3)
                        if not dec.empty:
                            top_d = "; ".join(f"{r['Product']} ({r['Drop_%']:.1f}%, {_fmt_num(r['Drop_Val'], symbol, signed=True)})" for _, r in dec.head(2).iterrows())
                            lines = [
                                f"**Last 90 days mein sabse zyada revenue drop in SKUs mein hua: {top_d}.**",
                                f"- Action: Slow SKUs par clearance bundles/discounts review karein aur pricing/stockouts check karein.",
                            ]
                            if not grw.empty:
                                g_txt = "; ".join(f"{r['Product']} ({r['Drop_%']:+.1f}%)" for _, r in grw.head(2).iterrows())
                                lines.append(f"- Focus shift: Fast-growing 90D SKUs — **{g_txt}**.")
                            facts.append(f"[DATA] Biggest 90D Drops: {top_d}.")
                            return {
                                "intents": intents,
                                "facts": facts,
                                "answer": "\n".join(lines),
                                "table_records": _df_to_records(dec),
                                "table_title": f"Underperforming {dim_label}s (90D vs Prior 90D){scope_txt}",
                                "expand_table": True,
                                "chart": _make_chart(dec.head(10), "Product", ["Prior_90D", "Recent_90D"], "90D Revenue Drop SKUs", symbol, "bar"),
                                "confidence": "high",
                            }

            # Standard group-by breakdown (top/bottom/loss/profit/units/orders)
            grp_mask = base_mask
            if ask_loss and loss_info["has_any_loss"]:
                lmask, _ = _apply_filters(df_clean, roles, cache, months, years, quarters, iso_week, last_n_days, date_range, val_filters, only_loss=True)
                grp_mask = lmask
            table_df = _agg_frame_for_mask(df_clean, grp_mask, df_clean[dim_col].astype(str).str.strip(), dim_label, roles, cache, rate)

            if not table_df.empty:
                sort_col = primary_sort if primary_sort in table_df.columns else ("Revenue" if "Revenue" in table_df.columns else table_df.columns[1])
                asc = sort_asc or (ask_loss and sort_col in ("Neg_Profit", "Neg_Rev"))
                if sort_col == "Revenue" and asc:
                    table_df = table_df[table_df["Revenue"] > 0] if not ask_loss else table_df
                table_df = table_df.sort_values(sort_col, ascending=asc).head(limit).reset_index(drop=True)

                if "Revenue" in table_df.columns and abs(rev_tot) > 0:
                    table_df["Share_%"] = (table_df["Revenue"] / rev_tot) * 100.0

                tag_dir = "Worst / Lowest" if asc else "Top"
                if ask_loss and loss_info["has_any_loss"]:
                    tag_dir = "Loss / Returns"
                table_title = f"{tag_dir} {len(table_df)} {dim_label}s by {sort_col.replace('_', ' ')}{scope_txt}"
                expand_table = ask_table or len(table_df) >= 3

                top1 = table_df.iloc[0]
                is_m = sort_col not in ("Orders", "Units", "Customers", "Returns_Rows")
                v1 = _fmt_num(top1[sort_col], symbol, is_money=is_m)
                extra_m = f", Margin {top1['Margin_%']:.1f}%" if "Margin_%" in table_df.columns else (
                    f", {top1['Share_%']:.1f}% share" if "Share_%" in table_df.columns else ""
                )
                lines.append(f"**{tag_dir} {dim_label}{scope_txt}: {top1[dim_label]} ({v1}{extra_m}).**")
                if len(table_df) > 1:
                    next_items = "; ".join(
                        f"{r[dim_label]} ({_fmt_num(r[sort_col], symbol, is_money=is_m)})"
                        for _, r in table_df.iloc[1:4].iterrows()
                    )
                    lines.append(f"- Next: {next_items}.")
                if dimension == "customer" and roles.get("invoice") and roles.get("customer"):
                    c_ord = df_clean.loc[base_mask].groupby(roles["customer"])[roles["invoice"]].nunique()
                    rep_cnt = int((c_ord > 1).sum())
                    rep_pct = (rep_cnt / len(c_ord) * 100.0) if len(c_ord) else 0.0
                    lines.append(f"- Repeat customers: **{rep_cnt:,} / {len(c_ord):,} ({rep_pct:.1f}%)** placed >1 order.")
                elif ask_loss and not loss_info["has_any_loss"]:
                    lines.append("- Note: Cleaned dataset mein 0 negative loss/return rows hain, isliye lowest-revenue/profit items dikhaye hain.")
                else:
                    lines.append(f"- Poori {len(table_df)}-row breakdown niche expandable table mein dekh sakte hain.")

                facts.append(f"[DATA] {table_title}: #1 {top1[dim_label]} ({v1}).")
                y_cols = [sort_col]
                if "Profit" in table_df.columns and sort_col == "Revenue":
                    y_cols.append("Profit")
                chart_spec = _make_chart(table_df.head(10), dim_label, y_cols, table_title, symbol, chart_type="bar")

                return {
                    "intents": intents,
                    "facts": facts,
                    "answer": "\n".join(lines[:3]),
                    "table_records": _df_to_records(table_df),
                    "table_title": table_title,
                    "expand_table": expand_table,
                    "chart": chart_spec,
                    "confidence": "high",
                }

    # ---- CASE D: Specific Month / Year / Quarter / Country / Category / Product Filter Summary ----
    if filter_tags and not ask_ml and not ask_doc:
        intents.append("Filtered Summary")
        dt = cache.get("dt")
        # Auto-provide helpful week-wise breakdown when user asks about a single month (e.g., "show the loss in july month")
        if months and len(months) == 1 and dt is not None:
            m_num = months[0]
            valid_mask = base_mask & dt.notna()
            wom = ((dt.dt.day - 1) // 7) + 1
            day_rng = wom.map({1: "W1 (1-7)", 2: "W2 (8-14)", 3: "W3 (15-21)", 4: "W4 (22-28)", 5: "W5 (29-31)"})
            g_series = day_rng if (len(years) == 1 or len(cache.get("years") or []) == 1) else (dt.dt.year.astype("Int64").astype(str) + " " + day_rng.astype(str))
            table_df = _agg_frame_for_mask(df_clean, valid_mask, g_series, "Month_Week", roles, cache, rate)
            table_title = f"{MONTH_NAMES[m_num]} Week-wise Breakdown{scope_txt}"
            expand_table = ask_loss or ask_table

            # Compute MoM comparison vs previous month!
            mom_txt = ""
            m_agg_all = _agg_frame_for_mask(df_clean, dt.notna(), dt.dt.to_period("M").astype(str), "Month", roles, cache, rate)
            if not m_agg_all.empty:
                m_agg_all = m_agg_all.sort_values("Month").reset_index(drop=True)
                matched = m_agg_all[m_agg_all["Month"].str.endswith(f"-{m_num:02d}")]
                if years:
                    matched = matched[matched["Month"].str.startswith(str(years[0]))]
                if not matched.empty:
                    idx_m = int(matched.index[-1])
                    cur_r = m_agg_all.iloc[idx_m]
                    if idx_m > 0:
                        prev_r = m_agg_all.iloc[idx_m - 1]
                        diff_v = float(cur_r["Revenue"] - prev_r["Revenue"])
                        pct_v = (diff_v / prev_r["Revenue"] * 100.0) if prev_r["Revenue"] else 0.0
                        mom_txt = f"vs {prev_r['Month']}: {_fmt_num(diff_v, symbol, signed=True)} ({pct_v:+.1f}%)"
                        facts.append(f"[DATA] MoM for {cur_r['Month']}: {mom_txt}.")

            if ask_loss and not loss_info["has_any_loss"]:
                lines.append(f"**{MONTH_NAMES[m_num]}{scope_txt}: Revenue {_fmt_num(rev_tot, symbol)}" + (f", Profit {_fmt_num(prof_tot, symbol)}" if prof_tot is not None else "") + f" — 0 negative loss/return rows.**")
                if mom_txt:
                    lines.append(f"- Month-over-month change: **{mom_txt}**.")
                if table_df is not None and not table_df.empty:
                    lw = table_df.loc[table_df["Revenue"].idxmin()]
                    lines.append(f"- Weakest week in {MONTH_NAMES[m_num]}: **{lw['Month_Week']}** ({_fmt_num(lw['Revenue'], symbol)}). Full week-wise table niche hai.")
            elif ask_loss and loss_info["has_any_loss"]:
                lval = loss_info["neg_prof_sum"] if loss_info["neg_prof_rows"] > 0 else loss_info["neg_rev_sum"]
                lines.append(f"**{MONTH_NAMES[m_num]} Loss/Returns{scope_txt}: {_fmt_num(lval, symbol)}** ({loss_info['neg_prof_rows'] or loss_info['neg_rev_rows']} neg rows, {loss_info['cancel_rows']} cancelled).")
                lines.append(f"- Net Revenue: **{_fmt_num(rev_tot, symbol)}**" + (f" | Net Profit: **{_fmt_num(prof_tot, symbol)} ({margin_pct:.1f}%)**" if prof_tot is not None else "") + ".")
                if mom_txt:
                    lines.append(f"- {mom_txt}.")
            else:
                lines.append(f"**{MONTH_NAMES[m_num]}{scope_txt}: Revenue {_fmt_num(rev_tot, symbol)}" + (f", Profit {_fmt_num(prof_tot, symbol)} ({margin_pct:.1f}%)" if prof_tot is not None else "") + f", {ord_tot:,} orders.**")
                if mom_txt:
                    lines.append(f"- Change: **{mom_txt}**.")
                lines.append(f"- {MONTH_NAMES[m_num]} ka week-wise breakdown niche table aur chart mein diya hai.")

            if table_df is not None and not table_df.empty:
                y_cols = [c for c in ("Revenue", "Profit") if c in table_df.columns]
                chart_spec = _make_chart(table_df, "Month_Week", y_cols, table_title, symbol, "bar")
        else:
            lines.append(f"**Filtered Summary{scope_txt}: Revenue {_fmt_num(rev_tot, symbol)}" + (f", Profit {_fmt_num(prof_tot, symbol)} ({margin_pct:.1f}%)" if prof_tot is not None else "") + f".**")
            lines.append(f"- Orders: **{ord_tot:,}**" + (f" | AOV: **{_fmt_num(aov, symbol)}**" if aov is not None else "") + (f" | Units: **{qty_tot:,.0f}**" if qty_tot is not None else "") + ".")
            if ask_loss:
                if loss_info["has_any_loss"]:
                    lines.append(f"- Loss/Returns: Neg Rev {_fmt_num(loss_info['neg_rev_sum'], symbol)} ({loss_info['neg_rev_rows']:,} rows), Cancelled {loss_info['cancel_rows']:,}.")
                else:
                    lines.append("- Is filtered data mein 0 negative loss/return rows hain.")
            # Show top 5 products inside filter
            if roles.get("product"):
                table_df = _agg_frame_for_mask(df_clean, base_mask, df_clean[roles["product"]].astype(str).str.strip(), "Product", roles, cache, rate)
                if table_df is not None and not table_df.empty:
                    table_df = table_df.sort_values("Revenue", ascending=False).head(10).reset_index(drop=True)
                    table_title = f"Top Products{scope_txt}"

        return {
            "intents": intents,
            "facts": facts,
            "answer": "\n".join(lines[:3]),
            "table_records": _df_to_records(table_df),
            "table_title": table_title,
            "expand_table": expand_table,
            "chart": chart_spec,
            "confidence": "high",
        }

    # ---- CASE E: Overall Profit / Loss / Price / Orders / ML Forecast / Executive Summary ----
    if ask_loss and not ask_ml and not ask_doc:
        if loss_info["has_any_loss"]:
            l_val = loss_info["neg_prof_sum"] if loss_info["neg_prof_rows"] > 0 else loss_info["neg_rev_sum"]
            lines.append(f"**Total Loss/Returns: {_fmt_num(l_val, symbol)} ({loss_info['neg_prof_rows'] or loss_info['neg_rev_rows']:,} negative rows, {loss_info['cancel_rows']:,} cancelled).**")
            if roles.get("product"):
                lmask, _ = _apply_filters(df_clean, roles, cache, [], [], [], None, None, None, {}, only_loss=True)
                table_df = _agg_frame_for_mask(df_clean, lmask, df_clean[roles["product"]].astype(str).str.strip(), "Product", roles, cache, rate)
                if table_df is not None and not table_df.empty:
                    sc = "Neg_Profit" if "Neg_Profit" in table_df.columns else "Revenue"
                    table_df = table_df.sort_values(sc, ascending=True).head(limit).reset_index(drop=True)
                    table_title = "Top Loss-Making / Returned Products"
                    expand_table = True
                    lines.append(f"- Top loss SKU: **{table_df.iloc[0]['Product']}** ({_fmt_num(table_df.iloc[0][sc], symbol)}).")
            lines.append(f"- Overall Net Revenue: **{_fmt_num(rev_tot, symbol)}**" + (f" | Net Profit: **{_fmt_num(prof_tot, symbol)} ({margin_pct:.1f}%)**" if prof_tot is not None else "") + ".")
        else:
            lines.append(f"**Is cleaned dataset mein negative revenue/profit rows 0 hain (returns M1 mein clean ho chuke hain).**")
            if cache.get("dt") is not None:
                m_df = _agg_frame_for_mask(df_clean, cache["dt"].notna(), cache["dt"].dt.to_period("M").astype(str), "Month", roles, cache, rate)
                if not m_df.empty and len(m_df) >= 2:
                    m_df = m_df.sort_values("Month").reset_index(drop=True)
                    m_df["MoM_Drop"] = m_df["Revenue"].diff()
                    m_df["MoM_%"] = (m_df["MoM_Drop"] / m_df["Revenue"].shift(1)) * 100.0
                    w_i = m_df["MoM_Drop"].idxmin()
                    if pd.notna(w_i):
                        wr = m_df.loc[w_i]
                        pr = m_df.loc[w_i - 1]
                        lines.append(f"- Sabse bada monthly drop: **{pr['Month']} -> {wr['Month']}** ({wr['MoM_%']:.1f}%, {_fmt_num(wr['MoM_Drop'], symbol, signed=True)}).")
                    table_df = m_df
                    table_title = "Monthly Drops (MoM Comparison)"
                    expand_table = True
                    chart_spec = _make_chart(m_df, "Month", ["Revenue"] + (["Profit"] if "Profit" in m_df.columns else []), table_title, symbol, "line")
            lines.append(f"- Tip: Aap **`july week wise loss`** ya **`product wise lowest revenue`** bhi pooch sakte hain.")
        return {
            "intents": intents,
            "facts": facts,
            "answer": "\n".join(lines[:3]),
            "table_records": _df_to_records(table_df),
            "table_title": table_title,
            "expand_table": expand_table,
            "chart": chart_spec,
            "confidence": "high",
        }

    if ask_profit and not ask_ml and not ask_exec and not ask_doc:
        if prof_tot is not None:
            lines.append(f"**Total Profit: {format_money(prof_tot, symbol)} ({_fmt_num(prof_tot, symbol)}) — Net Margin {margin_pct:.1f}%.**")
            lines.append(f"- Revenue: **{_fmt_num(rev_tot, symbol)}**" + (f" | Cost: **{_fmt_num(cost_tot, symbol)}**" if cost_tot is not None else "") + f" | Orders: **{ord_tot:,}**.")
            if roles.get("product"):
                table_df = _agg_frame_for_mask(df_clean, base_mask, df_clean[roles["product"]].astype(str).str.strip(), "Product", roles, cache, rate)
                if table_df is not None and not table_df.empty and "Profit" in table_df.columns:
                    table_df = table_df.sort_values("Profit", ascending=False).head(10).reset_index(drop=True)
                    table_title = "Top 10 Most Profitable Products"
                    expand_table = ask_table
                    lines.append(f"- Most profitable SKU: **{table_df.iloc[0]['Product']}** ({_fmt_num(table_df.iloc[0]['Profit'], symbol)}, {table_df.iloc[0]['Margin_%']:.1f}% margin).")
        else:
            lines.append(f"**Dataset mein separate Profit column nahi hai; Total Revenue {_fmt_num(rev_tot, symbol)} hai.**")
            lines.append("- Profit & margin analysis ke liye M1 mein cost/profit column wala dataset load karein.")
        return {
            "intents": intents,
            "facts": facts,
            "answer": "\n".join(lines[:3]),
            "table_records": _df_to_records(table_df),
            "table_title": table_title,
            "expand_table": expand_table,
            "chart": None,
            "confidence": "high",
        }

    if ask_price and cache.get("price") is not None:
        intents.append("Pricing Stats")
        ps = cache["price"][base_mask] * rate
        ps_pos = ps[ps > 0]
        if not ps_pos.empty:
            avg_p, med_p, min_p, max_p = float(ps_pos.mean()), float(ps_pos.median()), float(ps_pos.min()), float(ps_pos.max())
            facts.append(f"[DATA] Unit Price: Avg {symbol}{avg_p:,.2f}, Median {symbol}{med_p:,.2f}, Min {symbol}{min_p:,.2f}, Max {symbol}{max_p:,.2f}.")
            return {
                "intents": intents,
                "facts": facts,
                "answer": f"**Unit Price Stats: Average {symbol}{avg_p:,.2f} (Median {symbol}{med_p:,.2f}).**\n- Range: Min **{symbol}{min_p:,.2f}** to Max **{symbol}{max_p:,.2f}**.\n- Product-wise price check karne ke liye `top products by revenue` ya specific product name poochein.",
                "table_records": [],
                "table_title": "",
                "expand_table": False,
                "chart": None,
                "confidence": "high",
            }

    # Add ML facts whenever relevant
    ml_line = ""
    if ml_forecast and "raw" in ml_forecast:
        raw = ml_forecast["raw"]
        target = ml_forecast.get("target", "Revenue")
        horizon_lbl = ml_forecast.get("horizon_label", "Next Month (1M)")
        mult = 1.0 if target == "Orders" else rate
        best_model = raw["best_model"]
        bm = raw["models"][best_model]["metrics"]
        horizon_steps = int(raw.get("horizon_months", 1))
        pred_arr = np.asarray(raw["models"][best_model]["forecast"], dtype=float) * mult
        pred_val = float(np.sum(pred_arr)) if horizon_steps > 1 else float(pred_arr[0])
        pred_s = f"{int(round(pred_val)):,} orders" if target == "Orders" else f"{symbol}{pred_val:,.0f}"
        r2_s = f"{bm['r2']:.3f}" if not math.isnan(_safe_float(bm.get("r2"), float("nan"))) else "N/A"
        mape_s = f"{bm['mape']:.1f}%" if not math.isnan(_safe_float(bm.get("mape"), float("nan"))) else "N/A"
        ml_line = f"Best ML Model: {best_model} (R2={r2_s}, MAPE={mape_s}) | {horizon_lbl} Pred: {pred_s}."
        facts.append(f"[ML-M5] {ml_line}")
        demand_df = ml_forecast.get("demand_df")
        if isinstance(demand_df, pd.DataFrame) and not demand_df.empty:
            hot = demand_df[demand_df["StockRisk"].isin(["High Demand", "New Trend"])].head(3)
            if not hot.empty:
                facts.append("[ML-M5] Surging SKUs: " + "; ".join(f"{r['Product']} ({r['StockRisk']})" for _, r in hot.iterrows()) + ".")
    elif ask_ml or ask_exec:
        ml_line = "Future Predictions (M5) abhi run nahi hua hai — sidebar se M5 open karein."
        facts.append(f"[ML-M5] {ml_line}")

    if ask_ml:
        return {
            "intents": intents,
            "facts": facts,
            "answer": f"**{ml_line}**\n- Historical Revenue: **{_fmt_num(rev_tot, symbol)}**" + (f" | Profit: **{_fmt_num(prof_tot, symbol)} ({margin_pct:.1f}%)**" if prof_tot is not None else "") + f" across {ord_tot:,} orders.\n- Detail ke liye **Future Predictions (M5)** tab dekhein ya `month wise sales trend` poochein.",
            "table_records": [],
            "table_title": "",
            "expand_table": False,
            "chart": None,
            "confidence": "high",
        }

    # Check direct product name keyword match (if user typed a product word without quotes)
    if not (ask_exec or ask_doc or ask_orders) and roles.get("product"):
        stop_words = {
            "the", "and", "for", "with", "show", "give", "what", "how", "many", "much", "which", "who",
            "sales", "revenue", "profit", "loss", "total", "data", "dataset", "this", "that", "from",
            "about", "all", "are", "was", "were", "can", "you", "tell", "me", "my", "our", "does", "did",
            "hai", "ka", "ki", "ke", "ko", "mein", "batao", "dikhao", "kya", "kitna", "sab", "week", "month",
        }
        cand_tokens = [t for t in re.findall(r"[a-zA-Z0-9]{4,}", q) if t not in stop_words and t not in MONTH_MAP]
        if cand_tokens:
            prod_s = df_clean[roles["product"]].astype(str)
            hit_mask = pd.Series(True, index=df_clean.index)
            matched_toks = []
            for tok in cand_tokens[:2]:
                tm = prod_s.str.contains(re.escape(tok), case=False, na=False)
                if 0 < int(tm.sum()) < len(df_clean) * 0.6:
                    hit_mask &= tm
                    matched_toks.append(tok)
            if matched_toks and int(hit_mask.sum()) > 0:
                intents.append("Product Search")
                h_rev = float(cache["revenue"][hit_mask].sum() * rate) if cache.get("revenue") is not None else 0.0
                h_prof = float(cache["profit"][hit_mask].sum() * rate) if cache.get("profit") is not None else None
                h_qty = float(cache["quantity"][hit_mask].sum()) if cache.get("quantity") is not None else 0.0
                t_df = _agg_frame_for_mask(df_clean, hit_mask, prod_s.str.strip(), "Product", roles, cache, rate)
                if not t_df.empty:
                    t_df = t_df.sort_values("Revenue", ascending=False).head(10).reset_index(drop=True)
                lines = [
                    f"**Matching '{' '.join(matched_toks)}' ({int(hit_mask.sum()):,} rows): Revenue {_fmt_num(h_rev, symbol)}" + (f", Profit {_fmt_num(h_prof, symbol)}" if h_prof is not None else "") + ".**",
                    f"- Total Units: **{h_qty:,.0f}** across **{len(t_df) if t_df is not None else 0}** top matched SKU(s).",
                    "- Top matching SKUs niche table mein diye hain.",
                ]
                facts.append(f"[DATA] Matched '{' '.join(matched_toks)}': {_fmt_num(h_rev, symbol)} across {int(hit_mask.sum()):,} rows.")
                return {
                    "intents": intents,
                    "facts": facts,
                    "answer": "\n".join(lines),
                    "table_records": _df_to_records(t_df),
                    "table_title": f"Matches for '{' '.join(matched_toks)}'",
                    "expand_table": True,
                    "chart": None,
                    "confidence": "medium",
                }

    # Executive Summary / Orders / Default KPI + low confidence flag for Gemini JSON Planner
    if ask_exec or ask_orders:
        intents.append("Executive Summary" if ask_exec else "Order KPIs")
        lines.append(f"**Total Revenue: {format_money(rev_tot, symbol)} ({_fmt_num(rev_tot, symbol)})" + (f" | Profit: {format_money(prof_tot, symbol)} ({margin_pct:.1f}%)" if prof_tot is not None else "") + ".**")
        lines.append(f"- Orders: **{ord_tot:,}**" + (f" | AOV: **{_fmt_num(aov, symbol)}**" if aov is not None else "") + (f" | Units: **{qty_tot:,.0f}**" if qty_tot is not None else "") + ".")
        if ml_line:
            lines.append(f"- {ml_line}")
        confidence = "high"
    else:
        intents.append("General KPI")
        lines.append(f"**Dataset Overview: Revenue {format_money(rev_tot, symbol)}" + (f" | Profit {format_money(prof_tot, symbol)} ({margin_pct:.1f}%)" if prof_tot is not None else "") + ".**")
        lines.append(f"- Orders: **{ord_tot:,}** | Rows: **{len(df_clean):,}**" + (f" | Date Range: **{cache['min_dt'].strftime('%Y-%m-%d')} to {cache['max_dt'].strftime('%Y-%m-%d')}**" if cache.get("min_dt") is not None else "") + ".")
        lines.append("- Specific answer ke liye poochhein: `week wise profit`, `july month loss`, `top 10 customers`, `country wise sales`, ya `correlation`.")
        confidence = "low"

    return {
        "intents": intents,
        "facts": facts,
        "answer": "\n".join(lines[:3]),
        "table_records": _df_to_records(table_df),
        "table_title": table_title,
        "expand_table": expand_table,
        "chart": chart_spec,
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# 6. Safe Gemini JSON Query Planner (Zero exec/eval!)
# ---------------------------------------------------------------------------
def _schema_summary_text(df_clean: pd.DataFrame, roles: dict, cache: dict) -> str:
    cols_desc = [f"{c} ({df_clean[c].dtype})" for c in df_clean.columns]
    dspan = (
        f"{cache['min_dt'].strftime('%Y-%m-%d')} to {cache['max_dt'].strftime('%Y-%m-%d')}"
        if cache.get("min_dt") is not None
        else "none"
    )
    c_sample = ", ".join((cache.get("country_vals") or [])[:12])
    k_sample = ", ".join((cache.get("category_vals") or [])[:12])
    return (
        f"Columns: {', '.join(cols_desc)}\n"
        f"Roles: date={roles.get('date')}, revenue={roles.get('revenue')}, profit={roles.get('profit')}, "
        f"cost={roles.get('cost')}, qty={roles.get('quantity')}, product={roles.get('product')}, "
        f"category={roles.get('category')}, country={roles.get('country')}, customer={roles.get('customer')}, invoice={roles.get('invoice')}\n"
        f"Rows: {len(df_clean):,} | Date range: {dspan}\n"
        f"Sample countries: {c_sample}\nSample categories: {k_sample}"
    )


def _plan_and_execute_with_gemini(
    api_key: str,
    model_name: str,
    query: str,
    df_clean: pd.DataFrame,
    roles: dict,
    cache: dict,
    symbol: str,
    rate: float,
    add_log,
) -> tuple[dict | None, str | None]:
    """Ask Gemini for a strict validated JSON query plan and execute it safely in pandas."""
    sys_prompt = (
        "You are a safe pandas JSON query planner. Output ONLY a valid JSON object matching this exact schema:\n"
        '{"can_answer": true, "title": "short title", '
        '"filters": [{"column": "<exact col>", "op": "eq|ne|contains|gt|gte|lt|lte|is_negative|is_positive", "value": "<val or number>"}], '
        '"date_filter": {"year": null, "month": null, "quarter": null, "last_n_days": null}, '
        '"group_by": "week|week_of_month|month|quarter|year|day|weekday|hour|<exact col>|null", '
        '"metrics": [{"column": "<exact col>", "agg": "sum|mean|median|min|max|count|nunique", "alias": "label"}], '
        '"sort_by": "<alias>", "sort_asc": false, "limit": 15, "chart_type": "bar|line|none"}\n'
        "Use ONLY exact column names from the schema. Set can_answer=false for pure greetings or non-data/doc-only questions."
    )
    user_txt = f"SCHEMA:\n{_schema_summary_text(df_clean, roles, cache)}\n\nQUESTION: {query}"
    raw_json, err, resolved_m, ok = _call_gemini_resilient(
        api_key=api_key,
        preferred_model=model_name,
        system_text=sys_prompt,
        contents=[{"role": "user", "parts": [{"text": user_txt}]}],
        temperature=0.0,
        max_tokens=450,
        timeout=12,
        add_log=add_log,
        json_mode=True,
    )
    if not ok or not raw_json:
        return None, err

    try:
        plan = json.loads(raw_json)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw_json, re.DOTALL)
        if not m:
            return None, "Planner returned invalid JSON."
        try:
            plan = json.loads(m.group(0))
        except Exception:
            return None, "Planner JSON parse failed."

    if not isinstance(plan, dict) or not plan.get("can_answer", False):
        return None, None

    # Validate & execute plan strictly without eval/exec
    mask = pd.Series(True, index=df_clean.index)
    valid_cols = set(df_clean.columns)
    money_cols = {roles.get(k) for k in ("revenue", "profit", "cost", "price") if roles.get(k)}

    for flt in (plan.get("filters") or [])[:5]:
        col = flt.get("column")
        op = flt.get("op")
        val = flt.get("value")
        if col not in valid_cols or op not in ALLOWED_FILTER_OPS:
            continue
        ser = df_clean[col]
        if op == "is_negative":
            mask &= pd.to_numeric(ser, errors="coerce") < 0
        elif op == "is_positive":
            mask &= pd.to_numeric(ser, errors="coerce") > 0
        elif op == "eq":
            if pd.api.types.is_numeric_dtype(ser):
                mask &= pd.to_numeric(ser, errors="coerce") == _safe_float(val, float("nan"))
            else:
                mask &= ser.astype(str).str.strip().str.lower() == str(val).strip().lower()
        elif op == "ne":
            mask &= ser.astype(str).str.strip().str.lower() != str(val).strip().lower()
        elif op == "contains":
            mask &= ser.astype(str).str.contains(re.escape(str(val)), case=False, na=False)
        elif op in ("gt", "gte", "lt", "lte"):
            num_s = pd.to_numeric(ser, errors="coerce")
            target_v = _safe_float(val, 0.0)
            if col in money_cols and rate and rate != 1.0:
                # If user filter looks like converted currency, keep raw comparison safely
                pass
            if op == "gt":
                mask &= num_s > target_v
            elif op == "gte":
                mask &= num_s >= target_v
            elif op == "lt":
                mask &= num_s < target_v
            elif op == "lte":
                mask &= num_s <= target_v

    df_flt = plan.get("date_filter") or {}
    dt = cache.get("dt")
    if isinstance(df_flt, dict) and dt is not None:
        if df_flt.get("year"):
            mask &= dt.dt.year == int(df_flt["year"])
        if df_flt.get("month"):
            mask &= dt.dt.month == int(df_flt["month"])
        if df_flt.get("quarter"):
            mask &= dt.dt.quarter == int(df_flt["quarter"])
        if df_flt.get("last_n_days") and cache.get("max_dt") is not None:
            mask &= dt > (cache["max_dt"] - pd.Timedelta(days=int(df_flt["last_n_days"])))

    if int(mask.sum()) == 0:
        return None, None

    metrics = [m for m in (plan.get("metrics") or [])[:5] if m.get("column") in valid_cols and m.get("agg") in ALLOWED_AGGS]
    if not metrics:
        return None, None

    gb = plan.get("group_by")
    work = pd.DataFrame(index=df_clean.index[mask])
    agg_kwargs = {}
    for m in metrics:
        col = m["column"]
        agg = m["agg"]
        alias = str(m.get("alias") or f"{col}_{agg}").replace(" ", "_")[:32]
        if col in money_cols and agg in ("sum", "mean", "median", "min", "max"):
            work[alias] = pd.to_numeric(df_clean.loc[mask, col], errors="coerce") * rate
        elif agg in ("sum", "mean", "median", "min", "max"):
            work[alias] = pd.to_numeric(df_clean.loc[mask, col], errors="coerce")
        else:
            work[alias] = df_clean.loc[mask, col]
        agg_kwargs[alias] = (alias, agg)

    if gb in ALLOWED_TIME_GROUPS and dt is not None:
        dtm = dt[mask]
        if gb == "week":
            iso = dtm.dt.isocalendar()
            g_s = iso.year.astype("Int64").astype(str) + "-W" + iso.week.astype("Int64").astype(str).str.zfill(2)
        elif gb == "week_of_month":
            wom = ((dtm.dt.day - 1) // 7) + 1
            g_s = wom.map({1: "W1 (1-7)", 2: "W2 (8-14)", 3: "W3 (15-21)", 4: "W4 (22-28)", 5: "W5 (29-31)"})
        elif gb == "month":
            g_s = dtm.dt.to_period("M").astype(str)
        elif gb == "quarter":
            g_s = dtm.dt.year.astype("Int64").astype(str) + "-Q" + dtm.dt.quarter.astype("Int64").astype(str)
        elif gb == "year":
            g_s = dtm.dt.year.astype("Int64").astype(str)
        elif gb == "day":
            g_s = dtm.dt.strftime("%Y-%m-%d")
        elif gb == "weekday":
            g_s = dtm.dt.day_name()
        else:
            g_s = dtm.dt.hour.astype("Int64").astype(str).str.zfill(2) + ":00"
        work["_g"] = g_s
        out_df = work.dropna(subset=["_g"]).groupby("_g", as_index=False).agg(**agg_kwargs).rename(columns={"_g": gb.title()})
        x_col = gb.title()
    elif gb in valid_cols:
        work["_g"] = df_clean.loc[mask, gb].astype(str).str.strip()
        out_df = work.dropna(subset=["_g"]).groupby("_g", as_index=False).agg(**agg_kwargs).rename(columns={"_g": gb})
        x_col = gb
    else:
        # Scalar aggregation
        row = {}
        for alias, (_, agg) in agg_kwargs.items():
            s = work[alias]
            if agg == "sum":
                row[alias] = round(_safe_float(s.sum()), 2)
            elif agg == "mean":
                row[alias] = round(_safe_float(s.mean()), 2)
            elif agg == "median":
                row[alias] = round(_safe_float(s.median()), 2)
            elif agg == "min":
                row[alias] = round(_safe_float(s.min()), 2)
            elif agg == "max":
                row[alias] = round(_safe_float(s.max()), 2)
            elif agg == "count":
                row[alias] = int(s.count())
            elif agg == "nunique":
                row[alias] = int(s.nunique())
        out_df = pd.DataFrame([row])
        x_col = None

    lim = max(1, min(60, int(plan.get("limit") or 15)))
    sort_by = str(plan.get("sort_by") or "")
    sort_asc = bool(plan.get("sort_asc", False))
    if sort_by in out_df.columns:
        out_df = out_df.sort_values(sort_by, ascending=sort_asc)
    out_df = out_df.head(lim).reset_index(drop=True)

    title = str(plan.get("title") or "Custom Query Result")
    chart_spec = None
    if x_col and plan.get("chart_type") in ("bar", "line"):
        y_cols = [c for c in out_df.columns if c != x_col][:2]
        chart_spec = _make_chart(out_df, x_col, y_cols, title, symbol, plan["chart_type"])

    facts = [f"[PLAN] Executed validated query via {resolved_m}: {title} ({len(out_df)} rows from {int(mask.sum()):,} matched records)."]
    records = _df_to_records(out_df)
    return {
        "title": title,
        "records": records,
        "chart": chart_spec,
        "facts": facts,
        "model": resolved_m,
    }, None


# ---------------------------------------------------------------------------
# 7. Gemini Grounded Synthesis Helper
# ---------------------------------------------------------------------------
def _build_grounded_contents(
    history: list[dict],
    user_question: str,
    computed_facts: list[str],
    table_records: list[dict],
    retrieved_chunks: list[dict],
    max_history_msgs: int = 4,
) -> list[dict]:
    contents: list[dict] = []
    recent = history[-max_history_msgs:] if max_history_msgs > 0 else []
    for msg in recent:
        role = "user" if msg.get("role") == "user" else "model"
        text = str(msg.get("content", "")).strip()
        if not text:
            continue
        if not contents and role != "user":
            continue
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += f"\n\n{text}"
        else:
            contents.append({"role": role, "parts": [{"text": text}]})

    facts_block = "\n".join(f"- {f}" for f in computed_facts) if computed_facts else "None"
    tbl_block = _df_to_prompt_table(table_records, max_rows=20)
    rag_block = "\n\n".join(
        f"[{c['id']} | {c['source']} | {c['title']}]\n{c['text']}" for c in retrieved_chunks
    ) if retrieved_chunks else "None"

    prompt_txt = (
        f"LIVE COMPUTED METRICS:\n{facts_block}\n\n"
        f"COMPUTED TABLE:\n{tbl_block}\n\n"
        f"RAG CHUNKS:\n{rag_block}\n\n"
        f"USER QUESTION:\n{user_question.strip()}"
    )
    if contents and contents[-1]["role"] == "user":
        contents[-1]["parts"][0]["text"] += f"\n\n{prompt_txt}"
    else:
        contents.append({"role": "user", "parts": [{"text": prompt_txt}]})
    return contents


def _synthesize_with_gemini(
    api_key: str,
    preferred_model: str,
    history: list[dict],
    user_question: str,
    computed_facts: list[str],
    table_records: list[dict],
    retrieved_chunks: list[dict],
    temperature: float,
    add_log,
) -> tuple[str | None, str | None, str, bool]:
    system_text = (
        "You are NEXUS AI Unified Copilot. Answer STRICTLY using LIVE COMPUTED METRICS, COMPUTED TABLE, and RAG CHUNKS. "
        "Do NOT invent any numbers, PDF facts, or memo statements not present in the context. "
        "If the user asked for loss/returns and 0 negative rows exist, state that honestly and highlight the drops/lowest items shown. "
        "Keep every reply COMPACT & CRISP like an executive chat bubble: "
        "1 bold lead sentence with exact answer & numbers, followed by 2 to 3 short bullet points ('- '). "
        "Total visible text must stay under 115 words (the full table is displayed right beneath your bubble). "
        "Match the user's language (English, Hindi, or Romanized Hinglish)."
    )
    contents = _build_grounded_contents(history, user_question, computed_facts, table_records, retrieved_chunks)
    return _call_gemini_resilient(
        api_key=api_key,
        preferred_model=preferred_model,
        system_text=system_text,
        contents=contents,
        temperature=temperature,
        max_tokens=900,
        timeout=16,
        add_log=add_log,
        json_mode=False,
    )


# ---------------------------------------------------------------------------
# 8. Starter Prompts & UI Renderers
# ---------------------------------------------------------------------------
def _build_starter_prompts(extra_docs: dict, ml_forecast: dict | None) -> list[str]:
    p1 = "Show week wise profit and loss."
    p2 = "Show me the monthly sales and profit trend."
    if extra_docs:
        p3 = "What was the reason for the revenue decline mentioned in my uploaded docs?"
    elif ml_forecast and "raw" in ml_forecast:
        p3 = "Predict next month's revenue and show best ML model."
    else:
        p3 = "Show July month week wise revenue and loss."
    p4 = "Compare top 10 products by profit and margin, and highlight underperforming SKUs."
    p5 = "Show weekday vs weekend sales and top 5 customers."
    return [p1, p2, p3, p4, p5]


def _render_compact_chart(chart_spec: dict | None, is_dark: bool, key: str) -> None:
    if not HAS_PLOTLY or not chart_spec or not chart_spec.get("labels"):
        return
    text_col = "#cbd5e1" if is_dark else "#334155"
    grid_col = "rgba(148,163,184,0.12)" if is_dark else "rgba(15,23,42,0.08)"
    sym = chart_spec.get("symbol", "")
    palette = ["#22d3ee", "#818cf8", "#f59e0b", "#34d399"]
    ctype = chart_spec.get("type", "line")

    fig = go.Figure()
    for i, s in enumerate(chart_spec.get("series") or []):
        col = palette[i % len(palette)]
        pfx = sym if s.get("is_money", False) else ""
        if ctype == "bar":
            fig.add_trace(
                go.Bar(
                    x=chart_spec["labels"],
                    y=s["values"],
                    name=s["name"],
                    marker_color=col,
                    hovertemplate=f"%{{x}}<br>{s['name']}: {pfx}%{{y:,.0f}}<extra></extra>",
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=chart_spec["labels"],
                    y=s["values"],
                    name=s["name"],
                    mode="lines+markers",
                    line={"color": col, "width": 2.3},
                    marker={"size": 5, "color": col},
                    fill="tozeroy" if i == 0 else None,
                    fillcolor="rgba(34,211,238,0.08)" if i == 0 else None,
                    hovertemplate=f"%{{x}}<br>{s['name']}: {pfx}%{{y:,.0f}}<extra></extra>",
                )
            )

    fig.update_layout(
        title={"text": chart_spec.get("title", ""), "font": {"size": 12, "color": text_col}},
        barmode="group",
        height=215,
        margin={"l": 10, "r": 12, "t": 34, "b": 14},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": text_col, "size": 10.5},
        yaxis={"gridcolor": grid_col, "zerolinecolor": grid_col},
        xaxis={"gridcolor": grid_col},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        showlegend=len(chart_spec.get("series") or []) > 1,
    )
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})


def _render_user_bubble(content: str) -> None:
    st.markdown(
        f'<div class="cb-row-user"><div class="cb-bubble-user">{html.escape(content)}</div></div>',
        unsafe_allow_html=True,
    )


def _render_assistant_bubble(msg: dict, is_dark: bool, idx: int) -> None:
    trace = msg.get("trace") or {}
    sources = msg.get("sources") or []
    facts = trace.get("facts") or []
    intents = " • ".join(trace.get("intents") or ["General KPI"])
    engine_label = trace.get("engine", "Universal Engine")
    has_ml = bool(trace.get("has_ml", False))
    used_gemini = bool(trace.get("used_gemini", False))
    used_planner = bool(trace.get("used_planner", False))
    latency_ms = trace.get("latency_ms", 0)

    ml_cls = "cb-pill-ml" if has_ml else "cb-pill-muted"
    rag_cls = "cb-pill-rag" if sources else "cb-pill-muted"
    eng_txt = "[Grounded Engine]" if used_gemini else "[Local Pandas Engine]"
    eng_cls = "cb-pill-eng" if used_gemini else "cb-pill-ml"
    plan_pill = (
        '<span class="cb-arrow">&rarr;</span><span class="cb-pill cb-pill-data">[Query Planner]</span>'
        if used_planner
        else ""
    )

    badges_html = (
        '<span class="cb-pill cb-pill-data">[Data Analysis]</span>'
        f'{plan_pill}'
        '<span class="cb-arrow">&rarr;</span>'
        f'<span class="cb-pill {ml_cls}">[ML Engine]</span>'
        '<span class="cb-arrow">&rarr;</span>'
        f'<span class="cb-pill {rag_cls}">[RAG Retriever]</span>'
        '<span class="cb-arrow">&rarr;</span>'
        f'<span class="cb-pill {eng_cls}">{eng_txt}</span>'
        '<span class="cb-trace-trigger">&#9662; Show trace</span>'
    )

    facts_html = "".join(f'<div class="cb-t-item">&bull; {html.escape(f)}</div>' for f in facts)
    src_html = "".join(
        f'<div class="cb-t-item">&bull; <strong>{html.escape(s["id"])}</strong> {html.escape(s["title"])} '
        f'<span style="color:#10b981;">({min(100.0, max(0.0, float(s.get("score", 0.0)) * 100.0)):.1f}%)</span></div>'
        for s in sources
    )
    facts_section = f'<div class="cb-t-sec">Computed Metrics ({len(facts)})</div>{facts_html}' if facts_html else ""
    src_section = f'<div class="cb-t-sec">RAG Citations ({len(sources)})</div>{src_html}' if src_html else ""

    trace_panel = (
        '<div class="cb-trace-box">'
        f'<div class="cb-t-head">Intent: {html.escape(intents)} &nbsp;&bull;&nbsp; {html.escape(engine_label)} &nbsp;&bull;&nbsp; {latency_ms} ms</div>'
        f'{facts_section}{src_section}'
        '</div>'
    )

    warn_html = (
        f'<div class="cb-warn">{html.escape(msg["warning"])}</div>'
        if msg.get("warning")
        else ""
    )

    body_html = _md_to_safe_html(msg.get("content", ""))

    st.markdown(
        f'<div class="cb-row-bot"><div class="cb-bubble-bot">'
        f'<details class="cb-trace"><summary class="cb-badge-row">{badges_html}</summary>{trace_panel}</details>'
        f'{warn_html}'
        f'<div class="cb-bot-body">{body_html}</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    tbl_records = msg.get("table_records") or []
    if tbl_records:
        t_title = msg.get("table_title") or "Data Breakdown"
        with st.expander(f"View table: {t_title} ({len(tbl_records)} rows)", expanded=bool(msg.get("expand_table", False))):
            t_df = pd.DataFrame(tbl_records)
            st.dataframe(
                t_df,
                hide_index=True,
                use_container_width=True,
                height=min(265, 42 + 34 * len(t_df)),
                key=f"cb_tbl_{idx}",
            )

    if msg.get("chart"):
        _render_compact_chart(msg.get("chart"), is_dark=is_dark, key=f"cb_chart_{idx}")


# ---------------------------------------------------------------------------
# 9. Main Render Function
# ---------------------------------------------------------------------------
def render_chatbot(add_log):
    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    card_bg = "#0c1222" if is_dark else "#ffffff"
    bot_bg = "#0f172a" if is_dark else "#f8fafc"
    text_primary = "#f1f5f9" if is_dark else "#0f172a"
    text_muted = "#8b9ab5" if is_dark else "#64748b"
    border_col = "#1b2540" if is_dark else "#e2e8f0"
    chip_bg = "#0e1628" if is_dark else "#f8fafc"
    chip_border = "#202c49" if is_dark else "#cbd5e1"
    chip_hover_bg = "#16223d" if is_dark else "#eef2ff"
    input_bg = "#090f1d" if is_dark else "#f8fafc"
    input_border = "#202c49" if is_dark else "#cbd5e1"
    sparkle_bg = "#131a2f" if is_dark else "#eef2ff"
    sparkle_border = "#1e2a4a" if is_dark else "#c7d2fe"
    trace_bg = "#090f1d" if is_dark else "#f1f5f9"
    bullet_text = "#dbe4f3" if is_dark else "#1e293b"

    if "df_clean" not in st.session_state or st.session_state.df_clean.empty:
        st.warning("Please load and clean a dataset in **Data Management (M1)** before opening the AI Chatbot.")
        return

    df_clean = st.session_state.df_clean
    col_map = st.session_state.get("col_map", {})
    ml_forecast = st.session_state.get("ml_forecast")
    dataset_name = st.session_state.get("dataset_name", "Dataset")
    extra_docs = st.session_state.get("rag_extra_docs", {})
    dm_version = int(st.session_state.get("dm_version", 0))
    symbol, rate = get_currency_info()

    roles = _resolve_roles(df_clean, col_map)
    cache = _get_df_cache(df_clean, roles, dataset_name, dm_version)
    api_key, env_model = _get_gemini_config()
    kb = _ensure_rag_kb(add_log)

    st.session_state.setdefault("cb_messages", [])
    st.session_state.setdefault("cb_available_models", [])
    st.session_state.setdefault("cb_model_choice", env_model)
    st.session_state.setdefault("cb_pending_prompt", None)
    st.session_state.setdefault("cb_mode", "Gemini + RAG" if api_key else "Local Pandas + RAG")
    st.session_state.setdefault("cb_top_k", 4)
    st.session_state.setdefault("cb_temp", 0.2)

    # ---------------- SCOPED MEDIUM-CENTERED CSS ----------------
    st.markdown(f"""
<style>
[data-testid="stMain"] .st-key-cb_stage {{
    width: 100% !important;
    min-height: calc(100vh - 210px) !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: center !important;
    padding: 20px 0 !important;
    margin: 0 !important;
    box-sizing: border-box !important;
}}
[data-testid="stMain"] .st-key-cb_stage > [data-testid="stVerticalBlock"] {{
    width: 100% !important;
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 0 !important;
}}
[data-testid="stMain"] .st-key-cb_stage > [data-testid="stLayoutWrapper"] {{
    width: 100% !important;
    display: flex !important;
    justify-content: center !important;
}}
[data-testid="stMain"] .st-key-cb_main_card {{
    width: 86% !important;
    max-width: 1160px !important;
    min-width: min(100%, 720px) !important;
    margin: 0 auto !important;
    background-color: {card_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 16px !important;
    padding: 0 !important;
    overflow: hidden !important;
    box-sizing: border-box !important;
}}
[data-testid="stMain"] .st-key-cb_main_card > [data-testid="stVerticalBlockBorderWrapper"] {{
    width: 100% !important;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    border-radius: 16px !important;
}}
[data-testid="stMain"] .st-key-cb_main_card > [data-testid="stVerticalBlock"] {{
    width: 100% !important;
    gap: 0 !important;
    align-items: stretch !important;
    justify-content: flex-start !important;
}}
[data-testid="stMain"] .st-key-cb_head {{
    padding: 15px 24px !important;
    border-bottom: 1px solid {border_col} !important;
}}
[data-testid="stMain"] .st-key-cb_body_empty {{
    min-height: 455px !important;
    padding: 34px 36px !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: stretch !important;
}}
[data-testid="stMain"] .st-key-cb_body_empty > [data-testid="stVerticalBlock"] {{
    min-height: 382px !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: stretch !important;
    gap: 0 !important;
}}
[data-testid="stMain"] .st-key-cb_body_scroll {{
    padding: 18px 24px 12px 24px !important;
    border: none !important;
    background: transparent !important;
}}
[data-testid="stMain"] .st-key-cb_body_scroll [data-testid="stVerticalBlock"] {{
    justify-content: flex-start !important;
    align-items: stretch !important;
    gap: 0.45rem !important;
}}
[data-testid="stMain"] .st-key-cb_foot {{
    padding: 14px 22px !important;
    border-top: 1px solid {border_col} !important;
}}
[data-testid="stMain"] .st-key-cb_foot [data-testid="stForm"] {{
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
}}
[data-testid="stMain"] .st-key-cb_foot [data-testid="InputInstructions"] {{
    display: none !important;
}}
[data-testid="stMain"] .st-key-cb_head [data-testid="stHorizontalBlock"],
[data-testid="stMain"] .st-key-cb_foot [data-testid="stHorizontalBlock"],
[data-testid="stMain"] .st-key-cb_body_empty [data-testid="stHorizontalBlock"] {{
    gap: 0.75rem !important;
}}
[data-testid="stMain"] .st-key-cb_clear_btn button,
[data-testid="stMain"] .st-key-cb_gear_btn button {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: {text_muted} !important;
    min-height: 34px !important;
    height: 34px !important;
    padding: 0 8px !important;
    border-radius: 8px !important;
}}
[data-testid="stMain"] .st-key-cb_clear_btn button p,
[data-testid="stMain"] .st-key-cb_gear_btn button p {{
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    color: {text_muted} !important;
    margin: 0 !important;
}}
[data-testid="stMain"] .st-key-cb_clear_btn button:hover p,
[data-testid="stMain"] .st-key-cb_gear_btn button:hover p {{
    color: {text_primary} !important;
}}
[data-testid="stMain"] [class*="st-key-cb_chip_"] button {{
    background: {chip_bg} !important;
    border: 1px solid {chip_border} !important;
    color: {text_primary} !important;
    border-radius: 10px !important;
    min-height: 44px !important;
    height: auto !important;
    padding: 10px 18px !important;
    box-shadow: none !important;
    white-space: normal !important;
    transition: border-color 0.15s ease, background 0.15s ease !important;
}}
[data-testid="stMain"] [class*="st-key-cb_chip_"] button p {{
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    color: {text_primary} !important;
    white-space: normal !important;
    text-align: center !important;
    line-height: 1.38 !important;
    margin: 0 !important;
}}
[data-testid="stMain"] [class*="st-key-cb_chip_"] button:hover {{
    background: {chip_hover_bg} !important;
    border-color: #6366f1 !important;
}}
/* Single clean indigo focus border on bottom input */
[data-testid="stMain"] .st-key-cb_foot [data-testid="stTextInputRootElement"] {{
    background-color: {input_bg} !important;
    border: 1px solid {input_border} !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] .st-key-cb_foot [data-testid="stTextInputRootElement"]:focus-within {{
    border: 1px solid #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.20) !important;
}}
[data-testid="stMain"] .st-key-cb_foot [data-baseweb="input"],
[data-testid="stMain"] .st-key-cb_foot [data-baseweb="base-input"] {{
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] .st-key-cb_foot input {{
    background-color: transparent !important;
    border: none !important;
    color: {text_primary} !important;
    height: 44px !important;
    padding: 0 16px !important;
    font-size: 0.9rem !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] .st-key-cb_foot input::placeholder {{
    color: {text_muted} !important;
}}
/* Purple gradient Send button */
[data-testid="stMain"] .st-key-cb_foot [data-testid="stFormSubmitButton"] button,
[data-testid="stMain"] .st-key-cb_foot [data-testid="stFormSubmitButton"] button:hover,
[data-testid="stMain"] .st-key-cb_foot [data-testid="stFormSubmitButton"] button:focus,
[data-testid="stMain"] .st-key-cb_foot [data-testid="stFormSubmitButton"] button:active {{
    background-color: #5450e8 !important;
    background-image: linear-gradient(90deg, #5450e8 0%, #6366f1 100%) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    height: 44px !important;
    min-height: 44px !important;
    padding: 0 18px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 7px !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.34) !important;
    outline: none !important;
}}
[data-testid="stMain"] .st-key-cb_foot [data-testid="stFormSubmitButton"] button:hover {{
    filter: brightness(1.07) !important;
}}
[data-testid="stMain"] .st-key-cb_foot [data-testid="stFormSubmitButton"] button::before {{
    content: "";
    display: inline-block;
    width: 15px;
    height: 15px;
    flex-shrink: 0;
    background-color: #ffffff;
    -webkit-mask-image: url("{SEND_ICON_URI}");
    mask-image: url("{SEND_ICON_URI}");
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
}}
[data-testid="stMain"] .st-key-cb_foot [data-testid="stFormSubmitButton"] button p,
[data-testid="stMain"] .st-key-cb_foot [data-testid="stFormSubmitButton"] button span {{
    color: #ffffff !important;
    font-size: 0.9rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
}}
/* Bubbles & Pipeline Badges */
.cb-row-user {{
    display: flex;
    justify-content: flex-end;
    margin: 6px 0 8px 0;
}}
.cb-bubble-user {{
    background: linear-gradient(90deg, #5652ee 0%, #6366f1 100%);
    color: #ffffff;
    font-size: 0.9rem;
    font-weight: 500;
    line-height: 1.44;
    padding: 11px 20px;
    border-radius: 13px 13px 4px 13px;
    max-width: 76%;
    box-shadow: 0 4px 14px rgba(86,82,238,0.22);
}}
.cb-row-bot {{
    display: flex;
    justify-content: flex-start;
    margin: 0 0 6px 0;
}}
.cb-bubble-bot {{
    background: {bot_bg};
    border: 1px solid {border_col};
    border-radius: 13px;
    padding: 15px 19px;
    width: 90%;
    max-width: 90%;
    color: {text_primary};
}}
.cb-trace {{
    margin: 0 0 10px 0;
}}
.cb-trace summary {{
    list-style: none;
    cursor: pointer;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 5px;
    user-select: none;
}}
.cb-trace summary::-webkit-details-marker {{
    display: none;
}}
.cb-pill {{
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 6px;
    border: 1px solid transparent;
    line-height: 1.35;
    white-space: nowrap;
}}
.cb-pill-data {{
    background: rgba(99,102,241,0.16);
    border-color: rgba(99,102,241,0.34);
    color: #a5b4fc;
}}
.cb-pill-ml {{
    background: rgba(6,182,212,0.14);
    border-color: rgba(6,182,212,0.32);
    color: #22d3ee;
}}
.cb-pill-rag {{
    background: rgba(245,158,11,0.14);
    border-color: rgba(245,158,11,0.34);
    color: #f59e0b;
}}
.cb-pill-eng {{
    background: rgba(16,185,129,0.14);
    border-color: rgba(16,185,129,0.34);
    color: #34d399;
}}
.cb-pill-muted {{
    background: rgba(148,163,184,0.10);
    border-color: rgba(148,163,184,0.24);
    color: {text_muted};
}}
.cb-arrow {{
    color: {text_muted};
    font-size: 0.75rem;
    padding: 0 1px;
}}
.cb-trace-trigger {{
    color: {text_muted};
    font-size: 0.74rem;
    margin-left: 5px;
    white-space: nowrap;
}}
.cb-trace-trigger:hover {{
    color: {text_primary};
}}
.cb-trace-box {{
    margin-top: 8px;
    background: {trace_bg};
    border: 1px solid {border_col};
    border-radius: 9px;
    padding: 10px 14px;
    font-size: 0.78rem;
    color: {text_muted};
}}
.cb-t-head {{
    font-weight: 700;
    color: #818cf8;
    margin-bottom: 5px;
}}
.cb-t-sec {{
    font-weight: 700;
    color: {text_primary};
    margin: 7px 0 3px 0;
    font-size: 0.75rem;
}}
.cb-t-item {{
    line-height: 1.45;
    margin: 2px 0;
}}
.cb-bot-body {{
    font-size: 0.9rem;
    line-height: 1.56;
    color: {text_primary};
}}
.cb-p {{
    margin: 0 0 7px 0;
}}
.cb-li {{
    margin: 3px 0 3px 4px;
    color: {bullet_text};
}}
.cb-warn {{
    font-size: 0.76rem;
    color: #fbbf24;
    background: rgba(245,158,11,0.10);
    border: 1px solid rgba(245,158,11,0.28);
    border-radius: 7px;
    padding: 5px 10px;
    margin-bottom: 8px;
}}
</style>
""", unsafe_allow_html=True)

    mode = st.session_state.get("cb_mode", "Gemini + RAG" if api_key else "Local Pandas + RAG")
    top_k = int(st.session_state.get("cb_top_k", 4))
    temperature = float(st.session_state.get("cb_temp", 0.2))
    active_model = str(st.session_state.get("cb_model_choice", env_model)).strip() or "auto"

    submitted = False
    typed_prompt = ""
    with st.container(key="cb_stage", border=False):
        with st.container(key="cb_main_card", border=True):
            # 1) Card Header
            with st.container(key="cb_head", border=False):
                h_left, h_gear, h_clear = st.columns([4.5, 0.42, 0.85], vertical_alignment="center", gap="small")
                with h_left:
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:13px;">'
                        f'<div style="width:40px;height:40px;border-radius:11px;background:linear-gradient(135deg,#22d3ee 0%,#3b82f6 52%,#6366f1 100%);display:flex;align-items:center;justify-content:center;flex-shrink:0;">{ROBOT_ICON_SVG}</div>'
                        f'<div>'
                        f'<div style="font-size:1.03rem;font-weight:700;color:{text_primary};line-height:1.2;">NEXUS AI Unified Copilot</div>'
                        f'<div style="font-size:0.79rem;color:{text_muted};margin-top:2px;">Universal Dataset Engine (Loss, Profit, Week/Month/Day-wise) + ML + RAG + Gemini</div>'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )
                with h_gear:
                    with st.container(key="cb_gear_btn", border=False):
                        with st.popover("\u2699", help="Engine & Gemini Settings", use_container_width=True):
                            st.markdown(
                                f"**API Key:** `{_mask_key(api_key)}`  |  **Model:** `{active_model}`  |  **Rows:** `{len(df_clean):,}`"
                            )
                            mode_opts = ["Gemini + RAG", "Local Pandas + RAG"]
                            if st.session_state["cb_mode"] not in mode_opts:
                                st.session_state["cb_mode"] = mode_opts[0 if api_key else 1]
                            st.selectbox("Mode", mode_opts, key="cb_mode")
                            st.slider("RAG Top-K", 2, 6, key="cb_top_k")
                            st.slider("Temperature", 0.0, 1.0, step=0.1, key="cb_temp")
                            avail = st.session_state["cb_available_models"]
                            if avail:
                                if st.session_state["cb_model_choice"] not in avail:
                                    st.session_state["cb_model_choice"] = avail[0]
                                st.selectbox("Gemini Model", avail, key="cb_model_choice")
                            else:
                                typed_m = st.text_input(
                                    "Gemini Model (or 'auto')",
                                    value=st.session_state["cb_model_choice"],
                                    key="cb_model_text_val",
                                )
                                if typed_m.strip() and typed_m.strip() != st.session_state["cb_model_choice"]:
                                    st.session_state["cb_model_choice"] = typed_m.strip()
                            c1, c2 = st.columns(2)
                            with c1:
                                if st.button("Load Live Models", use_container_width=True, disabled=not api_key, key="cb_load_models"):
                                    models, err = _list_available_gemini_models(api_key)
                                    if err:
                                        st.error(err)
                                    elif models:
                                        st.session_state["cb_available_models"] = models
                                        st.session_state["cb_model_choice"] = models[0]
                                        st.success(f"{len(models)} loaded ({models[0]})")
                                        st.rerun()
                            with c2:
                                if st.button("Refresh RAG", use_container_width=True, key="cb_refresh_kb"):
                                    st.session_state["rag_kb"] = None
                                    st.session_state["cb_df_cache"] = None
                                    _ensure_rag_kb(add_log)
                                    st.rerun()
                            if st.button("Test Connection", use_container_width=True, disabled=not api_key, key="cb_test_conn"):
                                with st.spinner("Testing Gemini API..."):
                                    ok, msg = _test_gemini_connection(api_key, st.session_state["cb_model_choice"])
                                if ok:
                                    st.success(msg)
                                else:
                                    st.error(msg)
                with h_clear:
                    if st.button("Clear Chat", key="cb_clear_btn", use_container_width=True):
                        st.session_state["cb_messages"] = []
                        st.session_state["cb_pending_prompt"] = None
                        st.rerun()

            # 2) Card Body
            if not st.session_state["cb_messages"]:
                with st.container(key="cb_body_empty", border=False):
                    prompts = _build_starter_prompts(extra_docs, ml_forecast)
                    st.markdown(
                        f'<div style="display:flex;flex-direction:column;align-items:center;text-align:center;padding:8px 10px 24px 10px;">'
                        f'<div style="width:54px;height:54px;border-radius:14px;background:{sparkle_bg};border:1px solid {sparkle_border};display:flex;align-items:center;justify-content:center;margin-bottom:16px;">{SPARKLE_ICON_SVG}</div>'
                        f'<div style="font-size:1.18rem;font-weight:700;color:{text_primary};margin-bottom:8px;">Ask anything about your dataset — loss, profit, week-wise, month-wise &amp; more</div>'
                        f'<div style="font-size:0.88rem;color:{text_muted};max-width:680px;">Live Pandas computes exact tables &amp; charts on all {len(df_clean):,} rows; every answer shows a full Pipeline Trace.</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    _, r1c1, r1c2, _ = st.columns([0.75, 1.7, 1.8, 0.75], gap="small")
                    with r1c1:
                        if st.button(prompts[0], key="cb_chip_0", use_container_width=True):
                            st.session_state["cb_pending_prompt"] = prompts[0]
                            st.rerun()
                    with r1c2:
                        if st.button(prompts[1], key="cb_chip_1", use_container_width=True):
                            st.session_state["cb_pending_prompt"] = prompts[1]
                            st.rerun()

                    st.markdown("<div style='height:11px;'></div>", unsafe_allow_html=True)

                    _, r2c, _ = st.columns([0.82, 2.96, 0.82])
                    with r2c:
                        if st.button(prompts[2], key="cb_chip_2", use_container_width=True):
                            st.session_state["cb_pending_prompt"] = prompts[2]
                            st.rerun()

                    st.markdown("<div style='height:11px;'></div>", unsafe_allow_html=True)

                    _, r3c, _ = st.columns([0.48, 3.64, 0.48])
                    with r3c:
                        if st.button(prompts[3], key="cb_chip_3", use_container_width=True):
                            st.session_state["cb_pending_prompt"] = prompts[3]
                            st.rerun()

                    st.markdown("<div style='height:11px;'></div>", unsafe_allow_html=True)

                    _, r4c, _ = st.columns([0.92, 2.76, 0.92])
                    with r4c:
                        if st.button(prompts[4], key="cb_chip_4", use_container_width=True):
                            st.session_state["cb_pending_prompt"] = prompts[4]
                            st.rerun()
            else:
                with st.container(key="cb_body_scroll", height=460, border=False):
                    for idx, msg in enumerate(st.session_state["cb_messages"]):
                        if msg["role"] == "user":
                            _render_user_bubble(msg["content"])
                        else:
                            _render_assistant_bubble(msg, is_dark=is_dark, idx=idx)

            # 3) Card Bottom Input Bar
            with st.container(key="cb_foot", border=False):
                with st.form("cb_chat_form", clear_on_submit=True, border=False):
                    in_col, btn_col = st.columns([5.7, 0.95], vertical_alignment="center", gap="small")
                    with in_col:
                        typed_prompt = st.text_input(
                            "Business question",
                            placeholder="Ask anything (e.g., week wise profit, July loss, top 10 customers, UK vs France)...",
                            key="cb_prompt_input",
                            label_visibility="collapsed",
                        )
                    with btn_col:
                        submitted = st.form_submit_button("Send", type="primary", use_container_width=True)

    # ---------------- EXECUTE QUERY (LOCAL UNIVERSAL ENGINE + OPTIONAL GEMINI PLANNER & SYNTHESIS) ----------------
    pending = st.session_state.get("cb_pending_prompt")
    if pending:
        st.session_state["cb_pending_prompt"] = None
    active_prompt = typed_prompt.strip() if (submitted and typed_prompt.strip()) else pending

    if active_prompt:
        t0 = time.perf_counter()
        history_before = list(st.session_state["cb_messages"])
        st.session_state["cb_messages"].append({"role": "user", "content": active_prompt})

        with st.spinner("Analyzing dataset..."):
            local_res = _run_universal_local_engine(
                active_prompt, df_clean, roles, cache, ml_forecast, symbol, rate
            )
            intents = local_res["intents"]
            computed_facts = list(local_res["facts"])
            table_records = list(local_res["table_records"])
            table_title = local_res["table_title"]
            expand_table = bool(local_res["expand_table"])
            chart_spec = local_res["chart"]
            reply = local_res["answer"]
            sources = [] if intents == ["Greeting"] else retrieve_context(active_prompt, kb, top_k=top_k)

            use_gemini = (mode == "Gemini + RAG") and bool(api_key) and (intents != ["Greeting"])
            warning_msg = None
            used_gemini = False
            used_planner = False
            engine_used = "Local Pandas + RAG"

            if use_gemini:
                # If local engine wasn't sure (custom multi-filter/column query), let Gemini generate a safe JSON plan
                if local_res["confidence"] == "low":
                    plan_out, plan_err = _plan_and_execute_with_gemini(
                        api_key=api_key,
                        model_name=active_model,
                        query=active_prompt,
                        df_clean=df_clean,
                        roles=roles,
                        cache=cache,
                        symbol=symbol,
                        rate=rate,
                        add_log=add_log,
                    )
                    if plan_out:
                        used_planner = True
                        table_records = plan_out["records"]
                        table_title = plan_out["title"]
                        expand_table = True
                        chart_spec = plan_out["chart"] or chart_spec
                        computed_facts = plan_out["facts"] + computed_facts
                        intents = ["Custom Query Plan"]
                    elif plan_err:
                        warning_msg = f"{plan_err} (Answered with local Pandas engine)"

                # Synthesize crisp answer via Gemini if no hard network error already occurred
                if warning_msg is None:
                    g_reply, g_err, resolved_m, g_ok = _synthesize_with_gemini(
                        api_key=api_key,
                        preferred_model=active_model,
                        history=history_before,
                        user_question=active_prompt,
                        computed_facts=computed_facts,
                        table_records=table_records,
                        retrieved_chunks=sources,
                        temperature=temperature,
                        add_log=add_log,
                    )
                    if g_ok and g_reply:
                        reply = g_reply
                        used_gemini = True
                        engine_used = f"Gemini ({resolved_m}) + Pandas + RAG"
                        add_log("CHAT", f"Answered via {resolved_m} ({len(table_records)} table rows)")
                    else:
                        warning_msg = f"{g_err} (Showing exact local Pandas answer)"
                        engine_used = "Local Pandas Fallback"
                        add_log("CHAT", f"Local Pandas answer used ({g_err})")
            else:
                add_log("CHAT", f"Local Pandas answered ({intents[0]}, {len(table_records)} rows)")

        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        st.session_state["cb_messages"].append({
            "role": "assistant",
            "content": reply,
            "sources": sources,
            "table_records": table_records,
            "table_title": table_title,
            "expand_table": expand_table,
            "chart": chart_spec,
            "warning": warning_msg,
            "trace": {
                "intents": intents,
                "facts": computed_facts,
                "engine": engine_used,
                "has_ml": kb["has_ml"],
                "used_gemini": used_gemini,
                "used_planner": used_planner,
                "latency_ms": latency_ms,
            },
        })
        st.rerun()

    # ---------------- COMPACT SYMMETRIC FOOTER ----------------
    mode_tag = "Live Mode + Gemini" if api_key else "Local Pandas + RAG"
    mode_desc = (
        f"{html.escape(dataset_name)} ({len(df_clean):,} rows) queried live in Python; Gemini handles custom plans &amp; synthesis."
        if api_key
        else f"{html.escape(dataset_name)} ({len(df_clean):,} rows) queried live in Python offline. Add GEMINI_API_KEY in .env to enable Gemini."
    )
    st.markdown(
        f'<div style="border-top:1px solid {border_col};margin-top:22px;padding-top:12px;display:flex;justify-content:space-between;align-items:center;font-size:0.8rem;color:{text_muted};flex-wrap:wrap;gap:8px;">'
        f'<div><span style="color:#818cf8;font-weight:700;">{mode_tag}</span> &mdash; {mode_desc}</div>'
        f'<div style="white-space:nowrap;">NEXUS AI v1.0 &bull; LLM + RAG + ML</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
