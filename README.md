# NEXUS AI — Intelligent Business Decision Support Copilot

NEXUS AI is a modular, AI-powered Business Intelligence (BI) dashboard built with **Python** and **Streamlit**. It unifies data cleaning, interactive KPI analytics, multi-model ML forecasting, TF-IDF document search (RAG), Gemini AI reasoning, and automated executive reporting inside one cohesive workspace.

---

## Problem Statement

Modern small-to-mid-sized businesses and analysts deal with four recurring bottlenecks when turning raw data into decisions:

- **Fragmented workflows:** Sales spreadsheets, forecasting notebooks, annual report PDFs, and presentation decks live in separate tools, forcing teams to switch contexts and manually stitch insights together.
- **Backward-looking dashboards:** Standard BI tools mostly report historical totals without combining automated forecasting, confidence ranges, or early-warning alerts for declining products and revenue drops.
- **Unstructured document overload:** Valuable business context buried inside lengthy PDF reports is tedious to search and difficult to cross-reference against live numerical KPIs.
- **AI hallucination risk:** Asking standalone LLMs directly about business figures can produce inaccurate or fabricated calculations, and pure cloud-only workflows break completely when an API key or internet connection is unavailable.

---

## Solution

**NEXUS AI** addresses each bottleneck through a unified, grounded decision-support pipeline:

- **One end-to-end 8-module platform:** Consolidates data preparation (M1), analytics (M2), document RAG (M4), ML forecasting (M5), conversational Q&A (M3/6), AI insights (M7), executive reporting (M8), and system architecture (CFG) inside a single Streamlit interface.
- **Predictive analytics with early warnings:** Evaluates multiple time-series models using RMSE, MAPE, and R² to produce 3-month revenue forecasts with 95% confidence bands, paired with automated monthly and top-SKU decline alerts.
- **In-memory Document Intelligence (RAG):** Parses uploaded PDF reports into overlapping text chunks (320-character window, 60-character overlap) and retrieves relevant passages via TF-IDF and cosine similarity alongside structured metrics.
- **Verified math + grounded Gemini reasoning:** Executes every calculation strictly in Python (Pandas, NumPy, ML models) and restricts the **Gemini API** to natural-language explanation and summarization over those verified numbers—with an offline rule-based fallback so the app keeps working without an API key or network.
- **One-click executive reporting:** Transforms live KPIs, summaries, and ML evaluations into 4 ready-to-share templates exported in **CSV**, print-ready **HTML**, and **A4 PDF** (via ReportLab).

---

## Key Features & Modules

| Module | File | What It Does |
| :--- | :--- | :--- |
| **Overview** | `modules/overview.py` | Executive KPI cards (Revenue, Profit, Orders, AOV, Next 30D Forecast), 3-month forecast chart with 95% confidence band, live RAG Index count, Best Model R², Decline Alerts, Top 5 Products, and Category breakdown. |
| **Data Management (M1)** | `modules/data_management.py` | Dataset upload, preprocessing, cleaning summary, and automatic schema/column detection. |
| **Business Analytics (M2)** | `modules/analytics.py` | Interactive Plotly visualisations, multi-currency conversion (`INR`, `USD`, `EUR`, `GBP`), and trend analysis. |
| **AI Chatbot (M3/6)** | `modules/chatbot.py` | Conversational BI copilot grounded in verified Pandas metrics and retrieved RAG document chunks, with offline fallback. |
| **Document Intelligence (M4)** | `modules/rag_engine.py` | PDF parsing, text chunking (320-char windows, 60-char overlap), and in-memory TF-IDF + cosine similarity retrieval. |
| **Future Predictions (M5)** | `modules/forecasting.py` | Multi-model time-series evaluation comparing models using RMSE, MAPE, and R², plus SKU demand/stock risk tracking. |
| **AI Insights (M7)** | `modules/insights.py` | Automated business signals, decline/surge detection, and strategic action briefs. |
| **Reports (M8)** | `modules/reports.py` | 4 report templates (`Full Executive Briefing`, `Monthly Performance Report`, `Sales Summary`, `ML Forecast & Risk Report`) with one-click **CSV**, print-ready **HTML**, and **A4 PDF** (ReportLab) export. |
| **Settings & Architecture** | `modules/settings.py` | Dark/Light theme toggle, currency selector, toggleable FastAPI/session log drawer, PostgreSQL production target schema, `M1 → M8` architecture diagram, live Gemini API ping, package diagnostics, and safe cache resets. |

---

## Architecture Flow

```text
M1 (Data Mgmt) → M2 (Analytics) → M5 (ML Forecast) → M4 (RAG Engine) → M3/6 (AI Chatbot) → M7 (AI Insights) → M8 (Reports)
```

- **Separation of Concerns:** Python computes all KPIs, aggregations, and forecasts; Gemini only interprets and summarizes verified outputs.
- **Resilient Fallback:** Missing `GEMINI_API_KEY` or API downtime gracefully switches summaries to local rule-based generation.
- **Production Target Note:** The interactive app runs in-memory via `st.session_state` (`backend/main.py` is a starter backend file). FastAPI, LangChain, FAISS, and PostgreSQL via SQLAlchemy (covering `Users`, `Datasets`, `Business_Records`, `Documents`, `Chat_History`, `Predictions`, and `Reports`) are documented inside **Settings & Architecture** as the production deployment roadmap.

---

## Folder Structure

```text
nexus-ai-copilot/
├── app.py                     # Main Streamlit entry point & sidebar navigation
├── backend/
│   └── main.py                # FastAPI starter file (production roadmap)
├── data/                      # Optional local folder for Excel dataset & PDF reports
├── modules/
│   ├── overview.py
│   ├── data_management.py
│   ├── analytics.py
│   ├── chatbot.py
│   ├── rag_engine.py
│   ├── forecasting.py
│   ├── insights.py
│   ├── reports.py
│   └── settings.py
├── .env.example               # Template for environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **UI & Runtime:** Python, Streamlit, Custom Scoped CSS, Plotly
- **Data & ML:** Pandas, NumPy, Scikit-Learn (`openpyxl` for Excel files)
- **Document RAG:** `pypdf` / `PyPDF2`, TF-IDF Vectorization, Cosine Similarity
- **Generative AI:** Google Gemini API (`requests`, `python-dotenv`)
- **Reporting:** ReportLab (A4 PDF), Standalone HTML/CSS (`@media print`), UTF-8 CSV

---

## How to Run Locally (Windows)

### 1. Download or Clone the Repository
- **Easy way:** Click the green **`<> Code`** button above → **`Download ZIP`** → extract the folder on your computer.
- **Git way:**
  ```bash
  git clone [https://github.com/](https://github.com/)axitghinaiya204/nexus-ai-copilot.git
  cd nexus-ai-copilot
  ```

### 2. Create & Activate Virtual Environment
Open Command Prompt / PowerShell inside the project folder:
```bash
python -m venv venv
venv\Scripts\activate
```
*(On macOS/Linux, use `source venv/bin/activate`.)*

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables (Optional but Recommended)
1. Copy `.env.example` and rename the copy to **`.env`**.
2. Add your own Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
*(Without a `.env` key, the dashboard still runs in local fallback mode.)*

### 5. Download & Add Dataset (`online_retail_II.xlsx`)
Since the dataset file (~43 MB) exceeds GitHub's 25 MB browser upload limit, it is hosted under **GitHub Releases**:

1. Download **`online_retail_II.xlsx`** here: [Download Dataset (v1.0-data)](https://github.com/axitghinaiya204/nexus-ai-copilot/releases/download/v1.0-data/online_retail_II.xlsx)
2. Create a `data/` folder in the project root directory (if not already present) and place the downloaded file inside (`data/online_retail_II.xlsx`).
3. *(Optional)* Place your annual report PDFs inside the `data/` folder — or upload both datasets and PDFs directly from **Data Management (M1)** and **Document Intelligence (M4)** inside the app.

### 6. Launch the App
```bash
streamlit run app.py
```
Your browser will open automatically at **`http://localhost:8501`**.

---

## Security Note
Never commit your `.env` file, API keys, or `.streamlit/secrets.toml` to a public repository.
