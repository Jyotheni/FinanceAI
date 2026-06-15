"""
Layer 2: RAG Financial Knowledge Base
- Converts financial data into text documents
- Embeds them using sentence-transformers (free, local)
- Stores in ChromaDB (free, local vector DB)
- Retrieves relevant context for user queries
"""

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import json
import os
from datetime import datetime
from typing import Optional
import hashlib


# ─── Chunking / Document Builder ─────────────────────────────────
class FinancialDocumentBuilder:
    """Converts raw financial data dicts into readable text documents for embedding."""

    def build_documents(self, ticker: str, all_data: dict) -> list[dict]:
        """Returns list of {id, text, metadata} dicts."""
        docs = []
        data = all_data.get("data", {})

        # Company overview doc
        overview = data.get("Company overview", {})
        if overview and "error" not in overview:
            docs.append({
                "id": f"{ticker}_overview_{_hash(str(overview))}",
                "text": self._format_overview(overview),
                "metadata": {
                    "ticker": ticker,
                    "doc_type": "company_overview",
                    "fetched_at": overview.get("fetched_at", ""),
                },
            })

        # Financials doc
        financials = data.get("Financial statements", {})
        if financials and "error" not in financials:
            docs.append({
                "id": f"{ticker}_financials_{_hash(str(financials))}",
                "text": self._format_financials(financials),
                "metadata": {
                    "ticker": ticker,
                    "doc_type": "financial_statements",
                    "fetched_at": financials.get("fetched_at", ""),
                },
            })

        # Analyst ratings doc
        ratings = data.get("Analyst ratings", {})
        if ratings and "error" not in ratings:
            docs.append({
                "id": f"{ticker}_ratings_{_hash(str(ratings))}",
                "text": self._format_ratings(ratings),
                "metadata": {
                    "ticker": ticker,
                    "doc_type": "analyst_ratings",
                    "fetched_at": ratings.get("fetched_at", ""),
                },
            })

        # Price performance doc
        perf = data.get("Price performance", {})
        if perf and "error" not in perf:
            docs.append({
                "id": f"{ticker}_performance_{_hash(str(perf))}",
                "text": self._format_performance(perf),
                "metadata": {
                    "ticker": ticker,
                    "doc_type": "price_performance",
                    "fetched_at": perf.get("fetched_at", ""),
                },
            })

        # News docs (one per article)
        news_list = data.get("News articles", [])
        if isinstance(news_list, list):
            for i, article in enumerate(news_list[:8]):
                if "error" not in article and article.get("title"):
                    docs.append({
                        "id": f"{ticker}_news_{i}_{_hash(article.get('title',''))}",
                        "text": self._format_news(article),
                        "metadata": {
                            "ticker": ticker,
                            "doc_type": "news",
                            "published": article.get("published", ""),
                            "publisher": article.get("publisher", ""),
                        },
                    })

        return docs

    def _format_overview(self, d: dict) -> str:
        mc = _fmt_large(d.get("market_cap"))
        return f"""Company Overview: {d.get('name', 'N/A')} ({d.get('ticker', '')})
Sector: {d.get('sector', 'N/A')} | Industry: {d.get('industry', 'N/A')} | Country: {d.get('country', 'N/A')}
Market Cap: {mc} | Employees: {d.get('employees', 'N/A')}
Current Price: ${d.get('current_price', 'N/A')} | 52-Week High: ${d.get('52w_high', 'N/A')} | 52-Week Low: ${d.get('52w_low', 'N/A')}
P/E Ratio: {d.get('pe_ratio', 'N/A')} | Forward P/E: {d.get('forward_pe', 'N/A')} | P/B Ratio: {d.get('pb_ratio', 'N/A')}
EV/EBITDA: {d.get('ev_ebitda', 'N/A')} | Beta: {d.get('beta', 'N/A')} | Dividend Yield: {d.get('dividend_yield', 'N/A')}
Analyst Target Price: ${d.get('target_price', 'N/A')} | Recommendation: {d.get('recommendation', 'N/A')}
Business Summary: {d.get('summary', 'N/A')[:600]}"""

    def _format_financials(self, d: dict) -> str:
        ticker = d.get("ticker", "")
        parts = [f"Financial Statements for {ticker}"]

        inc = d.get("income_statement", {})
        if inc:
            parts.append(f"""
Income Statement (Period: {inc.get('period', 'N/A')}):
  Total Revenue: {_fmt_large(inc.get('total_revenue'))}
  Gross Profit: {_fmt_large(inc.get('gross_profit'))}
  Operating Income: {_fmt_large(inc.get('operating_income'))}
  Net Income: {_fmt_large(inc.get('net_income'))}
  EBITDA: {_fmt_large(inc.get('ebitda'))}
  EPS (Basic): ${inc.get('eps', 'N/A')}""")

        bal = d.get("balance_sheet", {})
        if bal:
            parts.append(f"""
Balance Sheet (Period: {bal.get('period', 'N/A')}):
  Total Assets: {_fmt_large(bal.get('total_assets'))}
  Total Liabilities: {_fmt_large(bal.get('total_liabilities'))}
  Total Equity: {_fmt_large(bal.get('total_equity'))}
  Cash & Equivalents: {_fmt_large(bal.get('cash'))}
  Total Debt: {_fmt_large(bal.get('total_debt'))}
  Current Ratio: {bal.get('current_ratio', 'N/A')}""")

        cf = d.get("cash_flow", {})
        if cf:
            parts.append(f"""
Cash Flow (Period: {cf.get('period', 'N/A')}):
  Operating Cash Flow: {_fmt_large(cf.get('operating_cash_flow'))}
  Capital Expenditure: {_fmt_large(cf.get('capital_expenditure'))}
  Free Cash Flow: {_fmt_large(cf.get('free_cash_flow'))}""")

        return "\n".join(parts)

    def _format_ratings(self, d: dict) -> str:
        return f"""Analyst Ratings for {d.get('ticker', '')}:
Consensus Recommendation: {d.get('recommendation', 'N/A')}
Number of Analysts: {d.get('number_of_analysts', 'N/A')}
Mean Price Target: ${d.get('target_price_mean', 'N/A')}
High Price Target: ${d.get('target_price_high', 'N/A')}
Low Price Target: ${d.get('target_price_low', 'N/A')}"""

    def _format_performance(self, d: dict) -> str:
        vs = f"{d.get('vs_sp500_pct',0):+.2f}%" if d.get("vs_sp500_pct") is not None else "N/A"
        return f"""Price Performance for {d.get('ticker', '')} (Past 1 Year):
1-Year Return: {d.get('return_1y_pct', 'N/A')}%
S&P 500 Return (same period): {d.get('sp500_return_1y_pct', 'N/A')}%
Performance vs S&P 500: {vs}
Start Price (1Y ago): ${d.get('start_price', 'N/A')}
Current Price: ${d.get('end_price', 'N/A')}
52-Week High: ${d.get('price_52w_high', 'N/A')}
52-Week Low: ${d.get('price_52w_low', 'N/A')}
Annualised Volatility: {d.get('annualised_volatility_pct', 'N/A')}%
Maximum Drawdown: {d.get('max_drawdown_pct', 'N/A')}%
Best Month: {d.get('best_month', 'N/A')} ({d.get('best_month_return_pct', 'N/A')}%)
Worst Month: {d.get('worst_month', 'N/A')} ({d.get('worst_month_return_pct', 'N/A')}%)"""

    def _format_news(self, d: dict) -> str:
        return f"""News Article for {d.get('ticker', '')}:
Title: {d.get('title', '')}
Publisher: {d.get('publisher', '')} | Published: {d.get('published', '')}
Summary: {d.get('summary', '')}"""


# ─── Vector Store ─────────────────────────────────────────────────
class FinancialVectorStore:
    """ChromaDB-backed vector store with local sentence-transformer embeddings."""

    EMBED_MODEL = "all-MiniLM-L6-v2"  # Free, ~90MB, downloaded once

    def __init__(self, persist_dir: str = "./data/chromadb"):
        os.makedirs(persist_dir, exist_ok=True)
        self._model_cache_dir = "./data/models"
        os.makedirs(self._model_cache_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="financial_data",
            metadata={"hnsw:space": "cosine"},
        )
        self._embed_model = None  # Lazy load
        self.doc_builder = FinancialDocumentBuilder()

    def _get_embedder(self):
        if self._embed_model is None:
            self._embed_model = SentenceTransformer(
                self.EMBED_MODEL,
                cache_folder=self._model_cache_dir,
            )
        return self._embed_model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        embedder = self._get_embedder()
        return embedder.encode(texts, show_progress_bar=False).tolist()

    def add_financial_data(self, ticker: str, all_data: dict) -> int:
        """Embed and store all financial data for a ticker. Returns doc count."""
        docs = self.doc_builder.build_documents(ticker, all_data)
        if not docs:
            return 0

        ids = [d["id"] for d in docs]
        texts = [d["text"] for d in docs]
        metadatas = [d["metadata"] for d in docs]
        embeddings = self.embed_texts(texts)

        # Upsert (add or replace)
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(docs)

    def query(self, question: str, ticker_filter: Optional[str] = None, n_results: int = 6) -> list[dict]:
        """Retrieve most relevant documents for a query."""
        query_embedding = self.embed_texts([question])[0]

        where = None
        if ticker_filter:
            where = {"ticker": ticker_filter.upper()}

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, self.collection.count() or 1),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, self.collection.count() or 1),
                include=["documents", "metadatas", "distances"],
            )

        docs = []
        if results and results["documents"]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                docs.append({
                    "text": doc,
                    "metadata": meta,
                    "relevance_score": round(1 - dist, 3),
                })
        return docs

    def get_stored_tickers(self) -> list[str]:
        """Return list of tickers in the database."""
        try:
            all_meta = self.collection.get(include=["metadatas"])
            tickers = set()
            for m in all_meta.get("metadatas", []):
                if m and m.get("ticker"):
                    tickers.add(m["ticker"])
            return sorted(list(tickers))
        except Exception:
            return []

    def get_ticker_doc_count(self, ticker: str) -> int:
        try:
            result = self.collection.get(
                where={"ticker": ticker.upper()},
                include=["metadatas"],
            )
            return len(result.get("metadatas", []))
        except Exception:
            return 0

    def delete_ticker(self, ticker: str):
        """Remove all documents for a ticker."""
        try:
            result = self.collection.get(
                where={"ticker": ticker.upper()},
                include=["metadatas"],
            )
            ids = result.get("ids", [])
            if ids:
                self.collection.delete(ids=ids)
        except Exception:
            pass

    def total_documents(self) -> int:
        return self.collection.count()


# ─── Helpers ──────────────────────────────────────────────────────
def _hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:8]

def _fmt_large(val) -> str:
    if val is None:
        return "N/A"
    try:
        v = float(val)
        if abs(v) >= 1e12:
            return f"${v/1e12:.2f}T"
        if abs(v) >= 1e9:
            return f"${v/1e9:.2f}B"
        if abs(v) >= 1e6:
            return f"${v/1e6:.2f}M"
        return f"${v:,.0f}"
    except Exception:
        return str(val)
