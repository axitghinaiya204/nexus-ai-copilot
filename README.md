# NEXUS AI — Intelligent Business Decision Support Copilot

NEXUS AI is a modular, AI-powered Business Intelligence (BI) dashboard built with **Python** and **Streamlit**. It brings together data cleaning, interactive KPI analytics, multi-model ML forecasting, TF-IDF document search (RAG), Gemini AI reasoning, and automated executive reporting in one unified workspace.

---

## Key Features & Modules

| Module | File | What It Does |
| :--- | :--- | :--- |
| **Overview** | `modules/overview.py` | Executive KPI summary (Revenue, Profit, Orders, AOV, Next 30D Forecast), 3-month forecast chart with 95% confidence band, live RAG Index count, Best Model R², and Decline Alerts. |
| **Data Management (M1)** | `modules/data_management.py` | Dataset upload, preprocessing, cleaning summary, and automatic schema/column detection. |
| **Business Analytics (M2)** | `modules/analytics.py` | Interactive Plotly visualizations, multi-currency conversion (`INR`, `USD`, `EUR`, `GBP`), and trend analysis. |
| **AI Chatbot (M3/6)** | `modules/chatbot.py` | Conversational BI copilot grounded in verified Pandas metrics and retrieved RAG document chunks, with offline fallback. |
| **Document Intelligence (M4)** | `modules/rag_engine.py` | PDF parsing, text chunking (320-char windows, 60-char overlap), and in-memory TF-IDF + cosine similarity retrieval. |
| **Future Predictions (M5)** | `modules/forecasting.py` | Multi-model time-series evaluation comparing models using RMSE, MAPE, and R², plus SKU demand/stock risk tracking. |
| **AI Insights (M7)** | `modules/insights.py` | Automated business signals, decline/surge detection, and strategic action briefs. |
| **Reports (M8)** | `modules/reports.py` | 4 report templates (`Full Executive Briefing`, `Monthly Performance Report`, `Sales Summary`, `ML Forecast & Risk Report`) with one-click **CSV**, print-ready **HTML**, and **A4 PDF** (ReportLab) export. |
| **Settings & Architecture** | `modules/settings.py` | Dark/Light theme toggle, currency selector, toggleable session log drawer, `M1 → M8` architecture diagram, live Gemini API ping, package diagnostics, and safe cache resets. |

---

## Architecture Flow

```text
M1 (Data Mgmt) → M2 (Analytics) → M5 (ML Forecast) → M4 (RAG Engine) → M3/6 (AI Chatbot) → M7 (AI Insights) → M8 (Reports)
```

- **Verified Math vs. AI Reasoning:** All numbers, KPIs, and forecasts are computed in Python (Pandas, NumPy, ML models). The **Gemini API** is used strictly as the natural-language reasoning and summary layer over those verified values to prevent hallucinated figures.
- **Offline Fallback:** If `GEMINI_API_KEY` is missing or the network is unavailable, the dashboard continues working smoothly with local rule-based summaries.
- **Production Target Note:** The current interactive app runs in-memory via `st.session_state` (`backend/main.py` is a starter backend file). FastAPI, LangChain, FAISS, and PostgreSQL (SQLAlchemy) are documented inside Settings & Architecture as the production deployment roadmap.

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
  git clone [https://github.com/](https://github.com/)<your-username>/nexus-ai-copilot.git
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
1. Make a copy of `.env.example` and rename it to **`.env`**.
2. Add your own Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
*(Without a `.env` key, the dashboard still runs in local fallback mode.)*

### 5. Add Dataset & PDF Reports (If not included in `data/`)
Create a `data/` folder in the root directory and place your Excel dataset (e.g., `online_retail_II.xlsx`) and annual report PDFs inside — or upload files directly from **Data Management (M1)** and **Document Intelligence (M4)** inside the app.

### 6. Launch the App
```bash
streamlit run app.py
```
Your browser will open automatically at **`http://localhost:8501`**.

---

## Security Note
Never commit your `.env` file, API keys, or `.streamlit/secrets.toml` to a public repository.
