import html
import io
import math
import re
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    try:
        from PyPDF2 import PdfReader
        HAS_PYPDF = True
    except ImportError:
        HAS_PYPDF = False

from modules.analytics import format_money, get_currency_info

# ---------------------------------------------------------------------------
# 1. Default Demo Documents (Matches 3 Docs • 12 Chunks at 320 / 60)
# ---------------------------------------------------------------------------
DEFAULT_DEMO_DOCS: dict[str, list[str]] = {
    "Annual_Performance_Report_2025_26.pdf": [
        (
            "FY 2025-26 Executive Summary: Total revenue grew 14.2% year-over-year driven by "
            "strong repeat demand in Home Decor and seasonal gift bundles. Gross margin stabilized "
            "at 42.8% despite higher regional fulfillment and last-mile carrier costs across metro markets."
        ),
        (
            "Q3 2026 Revenue Dip Analysis: In August and September 2026, overall revenue declined "
            "sharply compared to Q2 2026. The primary reason for the decline in revenue was an 18-day "
            "supplier delay from our Shenzhen electronics partner, which caused a prolonged stockout "
            "across top-selling Lighting and Electronics SKUs. Additional expedited air freight fees "
            "compressed Q3 gross margin by 290 bps before shipments normalized."
        ),
        (
            "Q4 2026 Recovery Plan: To rebound from the Q3 supplier delay, management activated "
            "secondary suppliers in Bengaluru and Vietnam, restored full inventory levels by "
            "mid-October 2026, and launched holiday bundling promotions. Target gross margin for "
            "Q4 2026 is 44.5%."
        ),
        (
            "FY 2027 Strategic Outlook: Management plans to expand regional warehousing capacity "
            "by 22%, tighten vendor lead-time buffers, and lift direct repeat customer share from "
            "38% to 46% while maintaining positive free cash flow."
        ),
    ],
    "Product_Strategy_and_Pricing_Memo.pdf": [
        (
            "Pricing & Margin Architecture: Core Hero SKUs carry a 45% target gross margin with "
            "competitive price matching against regional marketplaces. Entry-level accessories "
            "serve as basket builders with minimum 28% gross margin floors and curated multi-pack bundles."
        ),
        (
            "Product Discontinuation Criteria: Any SKU generating below 8% net contribution margin "
            "or experiencing three consecutive months of declining sales velocity is flagged for "
            "product discontinuation review. Approved exit items follow a structured clearance "
            "markdown ladder starting at 15%, moving to 30% after 45 days, and ending in value "
            "bundle liquidation."
        ),
        (
            "Holiday Promotion Guardrails: Sitewide discounting is capped at 20% except for seasonal "
            "clearance lots. High-demand Electronics and Lighting hero items receive priority "
            "replenishment budgets to protect peak Q4 conversion rates."
        ),
    ],
    "Inventory_and_Supply_Chain_Policy.pdf": [
        (
            "Safety Stock Policy: All active SKUs must maintain mandatory safety stock buffers of "
            "14 days for domestic vendors, 30 days for overseas partners, and 45 days ahead of peak "
            "festive quarters. Reorder points trigger automatically when on-hand cover drops below "
            "buffer plus lead time."
        ),
        (
            "Supplier SLA Penalties: Overseas suppliers exceeding agreed lead times by more than "
            "5 business days incur a 3% invoice SLA penalty. Multi-sourcing is mandatory for any "
            "SKU generating more than 12% of monthly revenue."
        ),
        (
            "Cycle Counts & Dead-Stock Governance: Class-A inventory undergoes bi-weekly cycle counts "
            "with 99.2% target accuracy. Non-moving stock exceeding 120 days without sales escalates "
            "to Merchandising for transfer, re-bundling, or liquidation approval."
        ),
    ],
}

QUICK_SEARCH_PILLS = [
    "supplier delay stockout",
    "safety stock policy",
    "product discontinuation",
]

STOP_HIGHLIGHT_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "have", "has", "had", "into", "over", "than", "then", "also", "any", "all",
    "more", "most", "some", "such", "about", "when", "what", "which", "who",
    "how", "why", "can", "will", "not", "but", "our", "your",
}

DOC_ICON_SVG = (
    "<svg width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='#818cf8' "
    "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/>"
    "<polyline points='14 2 14 8 20 8'/>"
    "<line x1='16' y1='13' x2='8' y2='13'/>"
    "<line x1='16' y1='17' x2='8' y2='17'/></svg>"
)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy TF-IDF Fallback (Only if scikit-learn is unavailable)
# ---------------------------------------------------------------------------
class _FallbackTfidfVectorizer:
    def __init__(self) -> None:
        self.vocabulary_: dict[str, int] = {}
        self.idf_: np.ndarray = np.array([])

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]{2,}", (text or "").lower())

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        docs_toks = [self._tokenize(t) for t in texts]
        vocab: dict[str, int] = {}
        df_counts: Counter = Counter()
        for toks in docs_toks:
            for tok in set(toks):
                if tok not in vocab:
                    vocab[tok] = len(vocab)
                df_counts[tok] += 1
        self.vocabulary_ = vocab
        n_docs = len(texts)
        n_vocab = len(vocab)
        if n_vocab == 0:
            return np.zeros((n_docs, 1), dtype=float)
        self.idf_ = np.array([math.log((1 + n_docs) / (1 + df_counts[t])) + 1.0 for t in vocab], dtype=float)
        mat = np.zeros((n_docs, n_vocab), dtype=float)
        for i, toks in enumerate(docs_toks):
            cnt = Counter(toks)
            for tok, c in cnt.items():
                j = vocab[tok]
                mat[i, j] = (1.0 + math.log(c)) * self.idf_[j]
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        return mat

    def transform(self, texts: list[str]) -> np.ndarray:
        n_docs = len(texts)
        n_vocab = len(self.vocabulary_)
        if n_vocab == 0:
            return np.zeros((n_docs, 1), dtype=float)
        mat = np.zeros((n_docs, n_vocab), dtype=float)
        for i, text in enumerate(texts):
            cnt = Counter(self._tokenize(text))
            for tok, c in cnt.items():
                j = self.vocabulary_.get(tok)
                if j is not None:
                    mat[i, j] = (1.0 + math.log(c)) * self.idf_[j]
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        return mat


# ---------------------------------------------------------------------------
# 3. Text Chunking & Document Parsing Helpers
# ---------------------------------------------------------------------------
def _split_into_pages(raw_text: str, page_chars: int = 1600) -> list[str]:
    text = (raw_text or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    if "\f" in text:
        pages = [p.strip() for p in text.split("\f") if p.strip()]
        if pages:
            return pages
    if "---PAGE---" in text:
        pages = [p.strip() for p in text.split("---PAGE---") if p.strip()]
        if pages:
            return pages
    # Auto-paginate long .txt / .md uploads along paragraph boundaries
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:
        return [text]
    pages: list[str] = []
    cur = ""
    for para in paras:
        if not cur:
            cur = para
        elif len(cur) + len(para) + 2 <= page_chars:
            cur = f"{cur}\n\n{para}"
        else:
            pages.append(cur)
            cur = para
    if cur:
        pages.append(cur)
    return pages


def _chunk_page_text(text: str, chunk_size: int = 320, chunk_overlap: int = 60) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    chunk_size = max(100, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size - 40))
    if len(clean) <= chunk_size:
        return [clean]

    chunks: list[str] = []
    start = 0
    n = len(clean)
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # Prefer clean word break near end of window
            sp = clean.rfind(" ", start + max(40, chunk_size - 32), end)
            if sp > start:
                end = sp
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(start + 40, end - chunk_overlap)
        # Snap start forward slightly to avoid mid-word prefix if easy
        if 0 < next_start < n and clean[next_start - 1] != " ":
            sp_fwd = clean.find(" ", next_start, min(n, next_start + 18))
            if sp_fwd != -1:
                next_start = sp_fwd + 1
        start = next_start
    return chunks


def _extract_uploaded_pages(uploaded_file) -> list[str]:
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    if name.endswith(".pdf"):
        if not HAS_PYPDF:
            st.warning(f"PDF text extraction ke liye `pypdf` install karein (`pip install pypdf`). File `{uploaded_file.name}` skip hui.")
            return []
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [(p.extract_text() or "").strip() for p in reader.pages]
            return [p for p in pages if p]
        except Exception as exc:
            st.warning(f"Could not read PDF `{uploaded_file.name}`: {exc}")
            return []
    decoded = raw_bytes.decode("utf-8", errors="replace")
    return _split_into_pages(decoded)


def _highlight_query_terms(text: str, query: str) -> str:
    safe = html.escape(text or "")
    tokens = [
        t for t in dict.fromkeys(re.findall(r"[a-zA-Z0-9]{2,}", (query or "").lower()))
        if t not in STOP_HIGHLIGHT_WORDS
    ]
    if not tokens:
        return safe
    # Longest tokens first so partial words don't split longer matches
    tokens.sort(key=len, reverse=True)
    # Match whole words or plural/ing stems cleanly outside HTML entities
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in tokens) + r"(?:s|es|ed|ing)?)\b",
        re.IGNORECASE,
    )
    return pattern.sub(r'<mark class="di-hl">\1</mark>', safe)


# ---------------------------------------------------------------------------
# 4. Shared RAG Engine API (Required by modules/chatbot.py)
# ---------------------------------------------------------------------------
def _build_document_chunks(
    doc_pages_map: dict[str, list[str]],
    chunk_size: int = 320,
    chunk_overlap: int = 60,
) -> list[dict]:
    chunks: list[dict] = []
    doc_idx = 0
    for doc_name, pages in doc_pages_map.items():
        doc_idx += 1
        c_num = 0
        for p_idx, p_text in enumerate(pages, start=1):
            pieces = _chunk_page_text(p_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for piece in pieces:
                c_num += 1
                chunks.append({
                    "id": f"D{doc_idx}-P{p_idx}-C{c_num}",
                    "source": doc_name,
                    "doc_name": doc_name,
                    "page": p_idx,
                    "title": f"{doc_name} • Page {p_idx}",
                    "text": piece,
                })
    return chunks


def _build_business_chunks(
    df_clean: pd.DataFrame | None,
    col_map: dict | None,
    ml_forecast: dict | None,
    clean_summary: dict | None,
    dataset_name: str = "Dataset",
    extra_docs: list[tuple[str, str]] | None = None,
) -> list[dict]:
    """Build combined dataset + ML + document chunks consumed by modules/chatbot.py."""
    chunks: list[dict] = []
    symbol, rate = get_currency_info()
    chunk_size = int(st.session_state.get("di_chunk_size", 320))
    chunk_overlap = int(st.session_state.get("di_chunk_overlap", 60))

    # 1. Dataset KPI summary chunk
    if df_clean is not None and not df_clean.empty:
        col_map = col_map or {}
        rev_col = col_map.get("revenue") or ("Revenue" if "Revenue" in df_clean.columns else None)
        prof_col = col_map.get("profit") or ("Profit" if "Profit" in df_clean.columns else None)
        inv_col = col_map.get("invoice")
        prod_col = col_map.get("product")
        ctry_col = col_map.get("country")

        rev_txt = ""
        if rev_col and rev_col in df_clean.columns:
            rv = float(pd.to_numeric(df_clean[rev_col], errors="coerce").fillna(0.0).sum() * rate)
            rev_txt = f"Total Revenue: {format_money(rv, symbol)} ({symbol}{rv:,.0f}). "
        prof_txt = ""
        if prof_col and prof_col in df_clean.columns:
            pv = float(pd.to_numeric(df_clean[prof_col], errors="coerce").fillna(0.0).sum() * rate)
            prof_txt = f"Total Profit: {format_money(pv, symbol)} ({symbol}{pv:,.0f}). "
        ord_txt = ""
        if inv_col and inv_col in df_clean.columns:
            ord_txt = f"Unique Orders: {int(df_clean[inv_col].nunique()):,}. "

        chunks.append({
            "id": "KPI-1",
            "source": f"{dataset_name} (Live Data)",
            "doc_name": dataset_name,
            "page": 1,
            "title": f"{dataset_name} KPI Overview",
            "text": f"Dataset {dataset_name} contains {len(df_clean):,} cleaned rows and {len(df_clean.columns)} columns. {rev_txt}{prof_txt}{ord_txt}",
        })

        if prod_col and prod_col in df_clean.columns and rev_col and rev_col in df_clean.columns:
            tmp_p = (
                df_clean.assign(_r=pd.to_numeric(df_clean[rev_col], errors="coerce").fillna(0.0) * rate)
                .groupby(prod_col, as_index=False)["_r"]
                .sum()
                .sort_values("_r", ascending=False)
                .head(5)
            )
            top_s = "; ".join(f"{r[prod_col]} ({symbol}{r['_r']:,.0f})" for _, r in tmp_p.iterrows())
            chunks.append({
                "id": "KPI-2",
                "source": f"{dataset_name} (Top Products)",
                "doc_name": dataset_name,
                "page": 1,
                "title": "Top 5 Products by Revenue",
                "text": f"Top revenue products in {dataset_name}: {top_s}.",
            })

        if ctry_col and ctry_col in df_clean.columns and rev_col and rev_col in df_clean.columns:
            tmp_c = (
                df_clean.assign(_r=pd.to_numeric(df_clean[rev_col], errors="coerce").fillna(0.0) * rate)
                .groupby(ctry_col, as_index=False)["_r"]
                .sum()
                .sort_values("_r", ascending=False)
                .head(5)
            )
            top_cs = "; ".join(f"{r[ctry_col]} ({symbol}{r['_r']:,.0f})" for _, r in tmp_c.iterrows())
            chunks.append({
                "id": "KPI-3",
                "source": f"{dataset_name} (Top Markets)",
                "doc_name": dataset_name,
                "page": 1,
                "title": "Top 5 Markets by Revenue",
                "text": f"Top countries/markets in {dataset_name}: {top_cs}.",
            })

    # 2. Cleaning summary chunk
    if isinstance(clean_summary, dict) and clean_summary:
        chunks.append({
            "id": "CLN-1",
            "source": "Data Management (M1)",
            "doc_name": "Data Management Summary",
            "page": 1,
            "title": "M1 Cleaning Summary",
            "text": " ".join(f"{k}: {v}" for k, v in list(clean_summary.items())[:10]),
        })

    # 3. ML forecast chunk
    if isinstance(ml_forecast, dict) and "raw" in ml_forecast:
        raw = ml_forecast["raw"]
        bm_name = raw.get("best_model", "Best Model")
        bm_metrics = raw.get("models", {}).get(bm_name, {}).get("metrics", {})
        target = ml_forecast.get("target", "Revenue")
        h_lbl = ml_forecast.get("horizon_label", "Next Month")
        chunks.append({
            "id": "ML-1",
            "source": "Future Predictions (M5)",
            "doc_name": "ML Forecast",
            "page": 1,
            "title": f"M5 Forecast ({h_lbl})",
            "text": (
                f"Best ML model for {target} is {bm_name}. "
                f"R2={bm_metrics.get('r2', 'N/A')}, MAPE={bm_metrics.get('mape', 'N/A')}%."
            ),
        })

    # 4. Indexed / Uploaded Documents (page-aware if available)
    di_pages = st.session_state.get("di_doc_pages") or {}
    if extra_docs:
        doc_map_for_rag: dict[str, list[str]] = {}
        for fname, ftext in extra_docs:
            if fname in di_pages and di_pages[fname]:
                doc_map_for_rag[fname] = di_pages[fname]
            else:
                doc_map_for_rag[fname] = _split_into_pages(ftext)
        chunks.extend(_build_document_chunks(doc_map_for_rag, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    elif di_pages:
        chunks.extend(_build_document_chunks(di_pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap))

    return chunks


def build_rag_index(chunks: list[dict]):
    if not chunks:
        return None, None
    texts = [f"{c.get('title', '')} {c.get('text', '')}" for c in chunks]
    if HAS_SKLEARN:
        vec = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        try:
            mat = vec.fit_transform(texts)
            return vec, mat
        except ValueError:
            return None, None
    vec = _FallbackTfidfVectorizer()
    mat = vec.fit_transform(texts)
    return vec, mat


def retrieve_context(query: str, kb: dict | None, top_k: int = 3, min_score: float = 0.005) -> list[dict]:
    if not kb or not kb.get("chunks") or kb.get("vectorizer") is None or kb.get("matrix") is None:
        return []
    q = (query or "").strip()
    if not q:
        return []

    vec = kb["vectorizer"]
    mat = kb["matrix"]
    chunks = kb["chunks"]
    try:
        q_vec = vec.transform([q])
        if HAS_SKLEARN and hasattr(mat, "tocsr"):
            scores = cosine_similarity(q_vec, mat).flatten()
        else:
            scores = (q_vec @ mat.T).flatten()
    except Exception:
        return []

    order = np.argsort(scores)[::-1]
    results: list[dict] = []
    for idx in order:
        sc = float(scores[idx])
        if sc < min_score:
            continue
        item = dict(chunks[int(idx)])
        item["score"] = sc
        results.append(item)
        if len(results) >= int(top_k):
            break
    return results


# ---------------------------------------------------------------------------
# 5. Document Intelligence State & Sync
# ---------------------------------------------------------------------------
def _sync_di_state(add_log=None) -> dict:
    """Keep Document Intelligence pages, rag_extra_docs, and TF-IDF index synchronized."""
    if "di_doc_pages" not in st.session_state:
        st.session_state["di_doc_pages"] = {k: list(v) for k, v in DEFAULT_DEMO_DOCS.items()}
        st.session_state["di_custom_docs"] = set()
    st.session_state.setdefault("di_chunk_size", 320)
    st.session_state.setdefault("di_chunk_overlap", 60)
    st.session_state.setdefault("di_processed_uploads", set())

    # Pull in any extra docs added from outside this page
    extra_docs = st.session_state.get("rag_extra_docs")
    if isinstance(extra_docs, dict) and extra_docs:
        for fname, ftext in extra_docs.items():
            if fname not in st.session_state["di_doc_pages"] and isinstance(ftext, str) and ftext.strip():
                st.session_state["di_doc_pages"][fname] = _split_into_pages(ftext)
                st.session_state["di_custom_docs"].add(fname)
    else:
        st.session_state["rag_extra_docs"] = {
            fname: "\n\n".join(pages) for fname, pages in st.session_state["di_doc_pages"].items()
        }

    # Build/rebuild Document Intelligence vector store if missing
    di_kb = st.session_state.get("di_doc_kb")
    if di_kb is None:
        di_kb = _rebuild_di_vector_store(add_log=add_log)
    return di_kb


def _rebuild_di_vector_store(add_log=None) -> dict:
    doc_pages = st.session_state["di_doc_pages"]
    c_size = int(st.session_state.get("di_chunk_size", 320))
    c_over = min(int(st.session_state.get("di_chunk_overlap", 60)), max(0, c_size - 40))
    st.session_state["di_chunk_overlap"] = c_over

    # Mirror flat texts to rag_extra_docs so AI Chatbot sees all indexed documents
    st.session_state["rag_extra_docs"] = {
        fname: "\n\n".join(pages) for fname, pages in doc_pages.items()
    }
    # Force AI Chatbot KB rebuild on next turn
    st.session_state["rag_kb"] = None

    chunks = _build_document_chunks(doc_pages, chunk_size=c_size, chunk_overlap=c_over)
    vec, mat = build_rag_index(chunks)
    per_doc_counts: Counter = Counter(c["doc_name"] for c in chunks)
    di_kb = {
        "chunks": chunks,
        "vectorizer": vec,
        "matrix": mat,
        "doc_count": len(doc_pages),
        "chunk_count": len(chunks),
        "per_doc_chunks": dict(per_doc_counts),
        "chunk_size": c_size,
        "chunk_overlap": c_over,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    st.session_state["di_doc_kb"] = di_kb
    if callable(add_log):
        add_log("RAG", f"Re-indexed {len(doc_pages)} docs -> {len(chunks)} chunks (size={c_size}, overlap={c_over})")
    return di_kb


def _render_doc_preview_body(doc_name: str, pages: list[str], chunks: list[dict], is_custom: bool, add_log) -> None:
    doc_chunks = [c for c in chunks if c["doc_name"] == doc_name]
    st.caption(f"{len(pages)} pages • {len(doc_chunks)} indexed chunks")
    tab_pages, tab_chunks = st.tabs(["Page View", f"Indexed Chunks ({len(doc_chunks)})"])
    with tab_pages:
        for i, p_txt in enumerate(pages, start=1):
            st.markdown(f"**Page {i}**")
            st.info(p_txt)
    with tab_chunks:
        for ch in doc_chunks:
            st.markdown(f"`{ch['id']}` — **Page {ch['page']}** ({len(ch['text'])} chars)")
            st.code(ch["text"], language=None)
    if is_custom:
        if st.button("Remove Document", key=f"di_del_{doc_name}", type="secondary"):
            st.session_state["di_doc_pages"].pop(doc_name, None)
            st.session_state["di_custom_docs"].discard(doc_name)
            st.session_state["di_preview_doc"] = None
            _rebuild_di_vector_store(add_log=add_log)
            st.rerun()


if hasattr(st, "dialog"):
    @st.dialog("Document Preview", width="large")
    def _open_preview_dialog(doc_name: str, pages: list[str], chunks: list[dict], is_custom: bool, add_log):
        st.markdown(f"#### {doc_name}")
        _render_doc_preview_body(doc_name, pages, chunks, is_custom, add_log)
else:
    _open_preview_dialog = None


# ---------------------------------------------------------------------------
# 6. Main Page Renderer — Document Intelligence (M4)
# ---------------------------------------------------------------------------
def render_document_intelligence(add_log=None):
    is_dark = st.session_state.get("theme", "Dark") == "Dark"
    card_bg = "#0d1323" if is_dark else "#ffffff"
    row_bg = "#0a101f" if is_dark else "#f8fafc"
    input_bg = "#080d19" if is_dark else "#f8fafc"
    border_col = "#1d2742" if is_dark else "#e2e8f0"
    row_border = "#1a243d" if is_dark else "#cbd5e1"
    btn_outline_bg = "#0d1424" if is_dark else "#ffffff"
    btn_outline_border = "#2c3854" if is_dark else "#cbd5e1"
    text_primary = "#f1f5f9" if is_dark else "#0f172a"
    text_body = "#d6e0f0" if is_dark else "#1e293b"
    text_muted = "#8493b0" if is_dark else "#64748b"
    track_inactive = "#e2e8f0" if is_dark else "#cbd5e1"
    bar_bg = "#1e293b" if is_dark else "#e2e8f0"
    hl_bg = "rgba(180,115,24,0.34)" if is_dark else "rgba(251,191,36,0.35)"
    hl_text = "#facc15" if is_dark else "#92400e"
    hl_border = "rgba(217,119,6,0.42)" if is_dark else "rgba(217,119,6,0.5)"

    di_kb = _sync_di_state(add_log=add_log)
    doc_pages: dict[str, list[str]] = st.session_state["di_doc_pages"]
    custom_docs: set[str] = st.session_state["di_custom_docs"]

    # Apply quick-pill query BEFORE creating text_input widget
    pending_q = st.session_state.pop("di_pending_query", None)
    if pending_q is not None:
        st.session_state["di_query_input"] = pending_q
        st.session_state["di_active_query"] = pending_q
    st.session_state.setdefault("di_query_input", QUICK_SEARCH_PILLS[0])
    st.session_state.setdefault("di_active_query", QUICK_SEARCH_PILLS[0])

    # Pre-compute slider track percentages for crisp dual-color BaseWeb sliders
    cur_csize = int(st.session_state.get("di_chunk_size_slider", st.session_state.get("di_chunk_size", 320)))
    cur_cover = int(st.session_state.get("di_chunk_overlap_slider", st.session_state.get("di_chunk_overlap", 60)))
    csize_pct = max(0.0, min(100.0, (cur_csize - 120) / (800 - 120) * 100.0))
    cover_pct = max(0.0, min(100.0, (cur_cover - 0) / (200 - 0) * 100.0))

    # ---------------- SCOPED PIXEL-MATCHED CSS ----------------
    st.markdown(f"""
<style>
/* Top & Bottom Cards */
[data-testid="stMain"] .st-key-di_lib_card,
[data-testid="stMain"] .st-key-di_ctrl_card,
[data-testid="stMain"] .st-key-di_search_card {{
    background-color: {card_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 14px !important;
    padding: 20px 22px !important;
    box-sizing: border-box !important;
}}
[data-testid="stMain"] .st-key-di_lib_card,
[data-testid="stMain"] .st-key-di_ctrl_card {{
    min-height: 294px !important;
}}
[data-testid="stMain"] .st-key-di_lib_card > [data-testid="stVerticalBlock"],
[data-testid="stMain"] .st-key-di_ctrl_card > [data-testid="stVerticalBlock"],
[data-testid="stMain"] .st-key-di_search_card > [data-testid="stVerticalBlock"] {{
    gap: 0.72rem !important;
}}
/* Remove nested border wrappers duplication */
[data-testid="stMain"] .st-key-di_lib_card > [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"] .st-key-di_ctrl_card > [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMain"] .st-key-di_search_card > [data-testid="stVerticalBlockBorderWrapper"] {{
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}}
/* Document Row Boxes */
[data-testid="stMain"] [class*="st-key-di_doc_row_"] {{
    background-color: {row_bg} !important;
    border: 1px solid {row_border} !important;
    border-radius: 10px !important;
    padding: 11px 16px !important;
    margin: 0 !important;
}}
[data-testid="stMain"] [class*="st-key-di_doc_row_"] > [data-testid="stVerticalBlockBorderWrapper"] {{
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}}
/* Purple + Upload .txt / .md popover trigger */
[data-testid="stMain"] .st-key-di_upload_wrap [data-testid="stPopover"] button,
[data-testid="stMain"] .st-key-di_upload_wrap [data-testid="stPopover"] button:hover {{
    background: linear-gradient(90deg, #5b56f2 0%, #6d63f7 100%) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    height: 36px !important;
    min-height: 36px !important;
    padding: 0 15px !important;
    box-shadow: 0 4px 12px rgba(99,102,241,0.28) !important;
}}
[data-testid="stMain"] .st-key-di_upload_wrap [data-testid="stPopover"] button p {{
    color: #ffffff !important;
    font-size: 0.81rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    white-space: nowrap !important;
}}
[data-testid="stMain"] .st-key-di_upload_wrap [data-testid="stPopover"] button svg {{
    display: none !important;
}}
/* Outlined Preview buttons */
[data-testid="stMain"] [class*="st-key-di_prev_"] button {{
    background: {btn_outline_bg} !important;
    border: 1px solid {btn_outline_border} !important;
    color: {text_primary} !important;
    border-radius: 8px !important;
    height: 32px !important;
    min-height: 32px !important;
    padding: 0 14px !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] [class*="st-key-di_prev_"] button p {{
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    color: {text_primary} !important;
    margin: 0 !important;
}}
[data-testid="stMain"] [class*="st-key-di_prev_"] button:hover {{
    border-color: #6366f1 !important;
    background: rgba(99,102,241,0.12) !important;
}}
/* Custom Dual-Color Sliders */
[data-testid="stMain"] .st-key-di_slider_purple [data-testid="stSliderThumbValue"],
[data-testid="stMain"] .st-key-di_slider_purple [data-testid="stSliderTickBar"],
[data-testid="stMain"] .st-key-di_slider_cyan [data-testid="stSliderThumbValue"],
[data-testid="stMain"] .st-key-di_slider_cyan [data-testid="stSliderTickBar"] {{
    display: none !important;
}}
[data-testid="stMain"] .st-key-di_slider_purple [data-baseweb="slider"] > div > div,
[data-testid="stMain"] .st-key-di_slider_cyan [data-baseweb="slider"] > div > div {{
    height: 6px !important;
    border-radius: 99px !important;
}}
[data-testid="stMain"] .st-key-di_slider_purple [data-baseweb="slider"] > div > div {{
    background: linear-gradient(to right, #6c63f6 0%, #6c63f6 {csize_pct:.2f}%, {track_inactive} {csize_pct:.2f}%, {track_inactive} 100%) !important;
}}
[data-testid="stMain"] .st-key-di_slider_cyan [data-baseweb="slider"] > div > div {{
    background: linear-gradient(to right, #06b6d4 0%, #06b6d4 {cover_pct:.2f}%, {track_inactive} {cover_pct:.2f}%, {track_inactive} 100%) !important;
}}
[data-testid="stMain"] .st-key-di_slider_purple [data-baseweb="slider"] > div > div > div:not([role="slider"]),
[data-testid="stMain"] .st-key-di_slider_cyan [data-baseweb="slider"] > div > div > div:not([role="slider"]) {{
    background: transparent !important;
}}
[data-testid="stMain"] .st-key-di_slider_purple [role="slider"] {{
    background-color: #6c63f6 !important;
    border: 2px solid #818cf8 !important;
    width: 15px !important;
    height: 15px !important;
    box-shadow: 0 0 0 2px rgba(108,99,246,0.22) !important;
}}
[data-testid="stMain"] .st-key-di_slider_cyan [role="slider"] {{
    background-color: #06b6d4 !important;
    border: 2px solid #22d3ee !important;
    width: 15px !important;
    height: 15px !important;
    box-shadow: 0 0 0 2px rgba(6,182,212,0.22) !important;
}}
/* Cyan Re-Index Vector Store Button */
[data-testid="stMain"] .st-key-di_reindex_btn button,
[data-testid="stMain"] .st-key-di_reindex_btn button:hover {{
    background: linear-gradient(90deg, #068fae 0%, #06a6c7 100%) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    height: 42px !important;
    min-height: 42px !important;
    box-shadow: 0 4px 12px rgba(6,182,212,0.22) !important;
    margin-top: 8px !important;
}}
[data-testid="stMain"] .st-key-di_reindex_btn button:hover {{
    filter: brightness(1.07) !important;
}}
[data-testid="stMain"] .st-key-di_reindex_btn button p {{
    color: #ffffff !important;
    font-size: 0.88rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
}}
/* Quick Query Pills */
[data-testid="stMain"] [class*="st-key-di_pill_"] button {{
    background: {row_bg} !important;
    border: 1px solid {btn_outline_border} !important;
    color: {text_body} !important;
    border-radius: 8px !important;
    height: 30px !important;
    min-height: 30px !important;
    padding: 0 11px !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] [class*="st-key-di_pill_"] button p {{
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    color: {text_body} !important;
    white-space: nowrap !important;
    margin: 0 !important;
}}
[data-testid="stMain"] [class*="st-key-di_pill_"] button:hover {{
    border-color: #6366f1 !important;
    background: rgba(99,102,241,0.12) !important;
}}
/* Search Form */
[data-testid="stMain"] .st-key-di_search_card [data-testid="stForm"] {{
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
}}
[data-testid="stMain"] .st-key-di_search_card [data-testid="InputInstructions"] {{
    display: none !important;
}}
[data-testid="stMain"] .st-key-di_search_card [data-testid="stTextInputRootElement"] {{
    background-color: {input_bg} !important;
    border: 1px solid {border_col} !important;
    border-radius: 9px !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] .st-key-di_search_card [data-testid="stTextInputRootElement"]:focus-within {{
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,0.18) !important;
}}
[data-testid="stMain"] .st-key-di_search_card [data-baseweb="input"],
[data-testid="stMain"] .st-key-di_search_card [data-baseweb="base-input"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}}
[data-testid="stMain"] .st-key-di_search_card input {{
    background: transparent !important;
    border: none !important;
    color: {text_primary} !important;
    height: 42px !important;
    padding: 0 15px !important;
    font-size: 0.89rem !important;
}}
[data-testid="stMain"] .st-key-di_search_card [data-testid="stFormSubmitButton"] button,
[data-testid="stMain"] .st-key-di_search_card [data-testid="stFormSubmitButton"] button:hover {{
    background: linear-gradient(90deg, #5652ee 0%, #6366f1 100%) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 9px !important;
    height: 42px !important;
    min-height: 42px !important;
    box-shadow: 0 4px 12px rgba(99,102,241,0.28) !important;
}}
[data-testid="stMain"] .st-key-di_search_card [data-testid="stFormSubmitButton"] button p {{
    color: #ffffff !important;
    font-size: 0.88rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
}}
/* Send Top Context Outlined Button */
[data-testid="stMain"] .st-key-di_send_cb_btn button {{
    background: transparent !important;
    border: 1px solid {btn_outline_border} !important;
    color: #818cf8 !important;
    border-radius: 9px !important;
    height: 38px !important;
    min-height: 38px !important;
    padding: 0 18px !important;
    box-shadow: none !important;
    width: auto !important;
}}
[data-testid="stMain"] .st-key-di_send_cb_btn button p {{
    color: #818cf8 !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    margin: 0 !important;
}}
[data-testid="stMain"] .st-key-di_send_cb_btn button:hover {{
    border-color: #6366f1 !important;
    background: rgba(99,102,241,0.12) !important;
}}
/* Result Cards & Amber Keyword Highlights */
.di-res-card {{
    background: {row_bg};
    border: 1px solid {row_border};
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 11px;
}}
.di-res-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 7px;
}}
.di-res-title {{
    color: #818cf8;
    font-size: 0.86rem;
    font-weight: 700;
}}
.di-score-wrap {{
    display: flex;
    align-items: center;
    gap: 9px;
    flex-shrink: 0;
}}
.di-score-track {{
    width: 74px;
    height: 4px;
    border-radius: 99px;
    background: {bar_bg};
    overflow: hidden;
}}
.di-score-fill {{
    height: 100%;
    border-radius: 99px;
    background: #10b981;
}}
.di-score-val {{
    color: #34d399;
    font-size: 0.77rem;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    min-width: 30px;
    text-align: right;
}}
.di-res-body {{
    color: {text_body};
    font-size: 0.87rem;
    line-height: 1.56;
}}
.di-hl {{
    background: {hl_bg};
    color: {hl_text};
    border: 1px solid {hl_border};
    border-radius: 4px;
    padding: 0 5px;
    font-weight: 600;
}}
.di-card-title {{
    font-size: 1.02rem;
    font-weight: 700;
    color: {text_primary};
    line-height: 1.25;
}}
.di-slider-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.84rem;
    margin: 2px 0 -8px 0;
}}
.di-doc-meta {{
    display: flex;
    align-items: center;
    gap: 13px;
}}
.di-doc-name {{
    color: {text_primary};
    font-size: 0.87rem;
    font-weight: 700;
    line-height: 1.3;
}}
.di-doc-sub {{
    color: {text_muted};
    font-size: 0.76rem;
    margin-top: 2px;
}}
</style>
""", unsafe_allow_html=True)

    # ---------------- ROW 1: LIBRARY (LEFT) + CHUNKING & VECTOR STORE (RIGHT) ----------------
    col_lib, col_ctrl = st.columns([2.35, 1.0], gap="medium")

    with col_lib:
        with st.container(key="di_lib_card", border=True):
            lh_l, lh_r = st.columns([3.2, 1.22], vertical_alignment="center", gap="small")
            with lh_l:
                st.markdown(
                    f'<div class="di-card-title">Indexed Documents Library '
                    f'({di_kb["doc_count"]} Docs &bull; {di_kb["chunk_count"]} Chunks)</div>',
                    unsafe_allow_html=True,
                )
            with lh_r:
                with st.container(key="di_upload_wrap", border=False):
                    with st.popover("+ Upload .txt / .md", use_container_width=True):
                        st.markdown("**Add document to Vector Store**")
                        uploaded_files = st.file_uploader(
                            "Upload .txt, .md or .pdf",
                            type=["txt", "md", "pdf"],
                            accept_multiple_files=True,
                            key="di_file_uploader",
                            label_visibility="collapsed",
                        )
                        if uploaded_files:
                            added_any = False
                            for uf in uploaded_files:
                                sig = (uf.name, len(uf.getvalue()))
                                if sig in st.session_state["di_processed_uploads"]:
                                    continue
                                pages = _extract_uploaded_pages(uf)
                                if pages:
                                    st.session_state["di_doc_pages"][uf.name] = pages
                                    st.session_state["di_custom_docs"].add(uf.name)
                                    st.session_state["di_processed_uploads"].add(sig)
                                    added_any = True
                            if added_any:
                                _rebuild_di_vector_store(add_log=add_log)
                                st.toast("Document uploaded & indexed!", icon="\u2705")
                                st.rerun()

            per_doc_chunks = di_kb.get("per_doc_chunks") or {}
            for idx, (doc_name, pages) in enumerate(doc_pages.items()):
                n_pages = len(pages)
                n_chunks = int(per_doc_chunks.get(doc_name, 0))
                p_lbl = "page" if n_pages == 1 else "pages"
                c_lbl = "chunk" if n_chunks == 1 else "chunks"

                with st.container(key=f"di_doc_row_{idx}", border=True):
                    dc_l, dc_r = st.columns([5.2, 0.96], vertical_alignment="center", gap="small")
                    with dc_l:
                        st.markdown(
                            f'<div class="di-doc-meta">'
                            f'<div style="flex-shrink:0;display:flex;align-items:center;">{DOC_ICON_SVG}</div>'
                            f'<div>'
                            f'<div class="di-doc-name">{html.escape(doc_name)}</div>'
                            f'<div class="di-doc-sub">{n_pages} {p_lbl} &bull; {n_chunks} {c_lbl}</div>'
                            f'</div></div>',
                            unsafe_allow_html=True,
                        )
                    with dc_r:
                        if st.button("Preview", key=f"di_prev_{idx}", use_container_width=True):
                            if _open_preview_dialog is not None:
                                _open_preview_dialog(
                                    doc_name,
                                    pages,
                                    di_kb["chunks"],
                                    doc_name in custom_docs,
                                    add_log,
                                )
                            else:
                                st.session_state["di_preview_doc"] = doc_name

            # Inline fallback preview only for older Streamlit without st.dialog
            if _open_preview_dialog is None and st.session_state.get("di_preview_doc") in doc_pages:
                p_name = st.session_state["di_preview_doc"]
                with st.expander(f"Preview: {p_name}", expanded=True):
                    _render_doc_preview_body(
                        p_name, doc_pages[p_name], di_kb["chunks"], p_name in custom_docs, add_log
                    )

    with col_ctrl:
        with st.container(key="di_ctrl_card", border=True):
            st.markdown('<div class="di-card-title">Chunking &amp; Vector Store</div>', unsafe_allow_html=True)

            st.markdown(
                f'<div class="di-slider-head">'
                f'<span style="color:{text_body};font-weight:500;">Chunk Size</span>'
                f'<span style="color:#818cf8;font-weight:700;">{cur_csize} chars</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="di_slider_purple", border=False):
                new_csize = st.slider(
                    "Chunk Size",
                    min_value=120,
                    max_value=800,
                    value=int(st.session_state["di_chunk_size"]),
                    step=20,
                    key="di_chunk_size_slider",
                    label_visibility="collapsed",
                )

            st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)

            st.markdown(
                f'<div class="di-slider-head">'
                f'<span style="color:{text_body};font-weight:500;">Chunk Overlap</span>'
                f'<span style="color:#06b6d4;font-weight:700;">{cur_cover} chars</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="di_slider_cyan", border=False):
                new_cover = st.slider(
                    "Chunk Overlap",
                    min_value=0,
                    max_value=200,
                    value=int(st.session_state["di_chunk_overlap"]),
                    step=10,
                    key="di_chunk_overlap_slider",
                    label_visibility="collapsed",
                )

            st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

            if st.button("Re-Index Vector Store", key="di_reindex_btn", use_container_width=True):
                st.session_state["di_chunk_size"] = int(new_csize)
                st.session_state["di_chunk_overlap"] = min(int(new_cover), max(0, int(new_csize) - 40))
                di_kb = _rebuild_di_vector_store(add_log=add_log)
                st.toast(
                    f"Re-indexed {di_kb['doc_count']} docs into {di_kb['chunk_count']} chunks!",
                    icon="\u2705",
                )
                st.rerun()

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ---------------- ROW 2: SEMANTIC SEARCH TESTER ----------------
    with st.container(key="di_search_card", border=True):
        sh_l, sh_r = st.columns([2.55, 2.35], vertical_alignment="center", gap="small")
        with sh_l:
            st.markdown(
                '<div class="di-card-title">Semantic Search Tester (Live TF-IDF Cosine Similarity)</div>',
                unsafe_allow_html=True,
            )
        with sh_r:
            pcols = st.columns([1.08, 0.96, 1.12], gap="small")
            for p_idx, pill_txt in enumerate(QUICK_SEARCH_PILLS):
                with pcols[p_idx]:
                    if st.button(pill_txt, key=f"di_pill_{p_idx}", use_container_width=True):
                        st.session_state["di_pending_query"] = pill_txt
                        st.rerun()

        with st.form("di_search_form", clear_on_submit=False, border=False):
            q_col, b_col = st.columns([6.3, 0.72], vertical_alignment="center", gap="small")
            with q_col:
                q_typed = st.text_input(
                    "Search query",
                    placeholder="Search indexed documents (e.g., supplier delay stockout)...",
                    key="di_query_input",
                    label_visibility="collapsed",
                )
            with b_col:
                s_clicked = st.form_submit_button("Search", type="primary", use_container_width=True)

        if s_clicked:
            st.session_state["di_active_query"] = q_typed.strip()

        active_q = (st.session_state.get("di_active_query") or "").strip()
        hits = retrieve_context(active_q, di_kb, top_k=3, min_score=0.01) if active_q else []

        if not active_q:
            st.markdown(
                f'<div style="color:{text_muted};font-size:0.86rem;padding:12px 4px;">'
                f'Enter a search query or click any quick pill above to test live TF-IDF retrieval.</div>',
                unsafe_allow_html=True,
            )
        elif not hits:
            st.markdown(
                f'<div style="color:{text_muted};font-size:0.86rem;padding:12px 4px;">'
                f'No matching chunks found for <strong>{html.escape(active_q)}</strong>. Try another keyword.</div>',
                unsafe_allow_html=True,
            )
        else:
            cards_html: list[str] = []
            for h in hits:
                score = max(0.0, min(1.0, float(h.get("score", 0.0))))
                # Scale visually so 0.27 fills ~38%, 0.18 ~24%, 0.07 ~10%
                bar_pct = max(5.0, min(100.0, score * 135.0))
                title_txt = html.escape(h.get("title") or f"{h.get('doc_name', 'Doc')} • Page {h.get('page', 1)}")
                body_hl = _highlight_query_terms(h.get("text", ""), active_q)
                cards_html.append(
                    f'<div class="di-res-card">'
                    f'<div class="di-res-head">'
                    f'<div class="di-res-title">{title_txt}</div>'
                    f'<div class="di-score-wrap">'
                    f'<div class="di-score-track"><div class="di-score-fill" style="width:{bar_pct:.1f}%;"></div></div>'
                    f'<div class="di-score-val">{score:.2f}</div>'
                    f'</div></div>'
                    f'<div class="di-res-body">{body_hl}</div>'
                    f'</div>'
                )
            st.markdown("".join(cards_html), unsafe_allow_html=True)

            # Outlined action button bottom-left
            if st.button("Send Top Context to AI Chatbot \u2192", key="di_send_cb_btn"):
                top_h = hits[0]
                st.session_state["rag_pinned_context"] = top_h
                st.session_state["cb_pending_prompt"] = (
                    f"Using my indexed document '{top_h['doc_name']}' (Page {top_h['page']}), "
                    f"explain the details related to: {active_q}"
                )
                # Ensure AI Chatbot picks up latest uploaded docs immediately
                st.session_state["rag_kb"] = None
                if callable(add_log):
                    add_log("RAG", f"Sent top context ({top_h['id']}, score={top_h['score']:.2f}) to AI Chatbot")
                # Attempt clean page redirect if app stores navigation in a standard key
                redirected = False
                for nav_key in ("nav_page", "active_page", "current_page", "selected_page", "page"):
                    cur_v = st.session_state.get(nav_key)
                    if isinstance(cur_v, str) and "document" in cur_v.lower():
                        st.session_state[nav_key] = "AI Chatbot"
                        redirected = True
                        break
                if redirected:
                    st.rerun()
                else:
                    st.success(
                        f"Top context (**{top_h['title']}**) AI Chatbot mein queue ho gaya! "
                        f"Sidebar se **AI Chatbot (M3/6)** open karein."
                    )

    # ---------------- COMPACT FOOTER ----------------
    has_live_df = "df_clean" in st.session_state and not st.session_state.df_clean.empty
    mode_tag = "Live Mode" if has_live_df else "Demo Mode"
    mode_desc = (
        "Live dataset loaded. TF-IDF RAG retrieval &amp; document chunking run locally in Python; "
        "upload custom .txt / .md / .pdf files anytime."
        if has_live_df
        else "Sample retail dataset preloaded (with simulated cost column for profit demo). "
             "ML calculations &amp; RAG retrieval run live in-browser; Python/FastAPI/PostgreSQL backend is simulated for this demo."
    )
    st.markdown(
        f'<div style="border-top:1px solid {border_col};margin-top:24px;padding-top:12px;display:flex;justify-content:space-between;align-items:center;font-size:0.79rem;color:{text_muted};flex-wrap:wrap;gap:8px;">'
        f'<div><span style="color:#818cf8;font-weight:700;">{mode_tag}</span> &mdash; {mode_desc}</div>'
        f'<div style="white-space:nowrap;">NEXUS AI v1.0 &bull; LLM + RAG + ML</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# Convenience aliases in case app.py imports an alternate renderer name
render_rag_engine = render_document_intelligence
render_rag_page = render_document_intelligence
