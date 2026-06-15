# 📈 FinSight — AI Financial Advisor

A full-stack Gen AI project with 3 layers:
1. **Data Agent** → fetches real financial data (yfinance, SEC EDGAR, news)
2. **RAG Knowledge Base** → ChromaDB + sentence-transformers (all free, local)
3. **LLM Advisor** → LLaMA 3.3 70B via Groq (free API)

---

## 🚀 Quick Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get a FREE Groq API key
- Go to https://console.groq.com
- Sign up (no credit card needed)
- Create an API key (starts with `gsk_...`)

### 3. Run the app
```bash
streamlit run app.py
```

### 4. Use the app
1. Paste your Groq API key in the sidebar under **⚙️ Settings**
2. Type a ticker (e.g. `AAPL`) and click **Fetch & Add to DB**
3. Go to **💬 AI Advisor** tab and start asking questions!

---

## 📁 Project Structure

```
financial_ai/
├── app.py                  # Main Streamlit UI
├── requirements.txt        # Python dependencies
├── agents/
│   └── data_agent.py       # Layer 1: Data ingestion (yfinance, SEC, news)
├── rag/
│   ├── vector_store.py     # Layer 2: ChromaDB + embeddings
│   └── llm_advisor.py      # Layer 3: Groq LLM (LLaMA 3.3 70B)
└── data/
    └── chromadb/           # Auto-created: vector DB storage
```

---

## 💡 Example Questions to Ask

- *"Is Apple overvalued right now?"*
- *"Compare Tesla and Ford's financial health"*
- *"Which company has the strongest balance sheet?"*
- *"What are the risks of investing in NVDA?"*
- *"Analyse Microsoft's profitability metrics"*
- *"Which stock has the best free cash flow yield?"*

---

## 🛠️ Tech Stack

| Component | Tool | Cost |
|-----------|------|------|
| Data ingestion | `yfinance` + SEC EDGAR | Free |
| Embeddings | `sentence-transformers` (local) | Free |
| Vector DB | ChromaDB (local) | Free |
| LLM | LLaMA 3.3 70B via Groq | Free |
| UI | Streamlit | Free |

**Total cost: $0** ✅

---

## ⚠️ Disclaimer

FinSight is for educational purposes only. It does not constitute professional financial advice.
Always consult a licensed financial advisor before making investment decisions.
