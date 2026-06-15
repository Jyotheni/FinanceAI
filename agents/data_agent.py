"""
Layer 1: Data Ingestion Agent
Fetches financial data from free sources:
- yfinance (stock prices, company info, financials)
- SEC EDGAR (official filings)
- Financial news via RSS
"""

import yfinance as yf
import requests
import feedparser
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional
import time
import json


class FinancialDataAgent:
    """Autonomous agent that fetches and structures financial data."""

    SEC_HEADERS = {
        "User-Agent": "FinancialAI contact@financialai.com",
        "Accept-Encoding": "gzip, deflate",
    }

    def __init__(self):
        self.news_feeds = [
            "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
            "https://feeds.bloomberg.com/markets/news.rss",
        ]

    # ─── Stock Data ───────────────────────────────────────────────
    def fetch_company_overview(self, ticker: str) -> dict:
        """Fetch comprehensive company overview from yfinance."""
        try:
            stock = yf.Ticker(ticker.upper())
            info = stock.info

            return {
                "ticker": ticker.upper(),
                "name": info.get("longName", "N/A"),
                "sector": info.get("sector", "N/A"),
                "industry": info.get("industry", "N/A"),
                "country": info.get("country", "N/A"),
                "summary": info.get("longBusinessSummary", "N/A"),
                "employees": info.get("fullTimeEmployees", "N/A"),
                "website": info.get("website", "N/A"),
                "market_cap": info.get("marketCap", "N/A"),
                "pe_ratio": info.get("trailingPE", "N/A"),
                "forward_pe": info.get("forwardPE", "N/A"),
                "pb_ratio": info.get("priceToBook", "N/A"),
                "ps_ratio": info.get("priceToSalesTrailing12Months", "N/A"),
                "ev_ebitda": info.get("enterpriseToEbitda", "N/A"),
                "dividend_yield": info.get("dividendYield", "N/A"),
                "beta": info.get("beta", "N/A"),
                "52w_high": info.get("fiftyTwoWeekHigh", "N/A"),
                "52w_low": info.get("fiftyTwoWeekLow", "N/A"),
                "current_price": info.get("currentPrice", "N/A"),
                "target_price": info.get("targetMeanPrice", "N/A"),
                "recommendation": info.get("recommendationKey", "N/A"),
                "source": "yfinance",
                "fetched_at": datetime.now().isoformat(),
            }
        except Exception as e:
            return {"error": str(e), "ticker": ticker}

    def fetch_financials(self, ticker: str) -> dict:
        """Fetch income statement, balance sheet, cash flow."""
        try:
            stock = yf.Ticker(ticker.upper())
            result = {"ticker": ticker.upper(), "source": "yfinance"}

            # Income statement (annual)
            income = stock.financials
            if not income.empty:
                latest = income.iloc[:, 0]
                result["income_statement"] = {
                    "period": str(income.columns[0].date()),
                    "total_revenue": _safe_float(latest.get("Total Revenue")),
                    "gross_profit": _safe_float(latest.get("Gross Profit")),
                    "operating_income": _safe_float(latest.get("Operating Income")),
                    "net_income": _safe_float(latest.get("Net Income")),
                    "ebitda": _safe_float(latest.get("EBITDA")),
                    "eps": _safe_float(latest.get("Basic EPS")),
                }

            # Balance sheet
            balance = stock.balance_sheet
            if not balance.empty:
                latest = balance.iloc[:, 0]
                result["balance_sheet"] = {
                    "period": str(balance.columns[0].date()),
                    "total_assets": _safe_float(latest.get("Total Assets")),
                    "total_liabilities": _safe_float(latest.get("Total Liabilities Net Minority Interest")),
                    "total_equity": _safe_float(latest.get("Stockholders Equity")),
                    "cash": _safe_float(latest.get("Cash And Cash Equivalents")),
                    "total_debt": _safe_float(latest.get("Total Debt")),
                    "current_ratio": None,  # calculated below
                }
                ca = latest.get("Current Assets")
                cl = latest.get("Current Liabilities")
                if ca and cl and cl != 0:
                    result["balance_sheet"]["current_ratio"] = round(float(ca) / float(cl), 2)

            # Cash flow
            cashflow = stock.cashflow
            if not cashflow.empty:
                latest = cashflow.iloc[:, 0]
                result["cash_flow"] = {
                    "period": str(cashflow.columns[0].date()),
                    "operating_cash_flow": _safe_float(latest.get("Operating Cash Flow")),
                    "capital_expenditure": _safe_float(latest.get("Capital Expenditure")),
                    "free_cash_flow": _safe_float(latest.get("Free Cash Flow")),
                }

            result["fetched_at"] = datetime.now().isoformat()
            return result

        except Exception as e:
            return {"error": str(e), "ticker": ticker}

    def fetch_price_history(self, ticker: str, period: str = "1y") -> pd.DataFrame:
        """Fetch historical price data."""
        try:
            stock = yf.Ticker(ticker.upper())
            hist = stock.history(period=period)
            return hist
        except Exception as e:
            return pd.DataFrame()

    def fetch_analyst_ratings(self, ticker: str) -> dict:
        """Fetch analyst recommendations and price targets."""
        try:
            stock = yf.Ticker(ticker.upper())
            info = stock.info
            recs = stock.recommendations

            result = {
                "ticker": ticker.upper(),
                "target_price_mean": info.get("targetMeanPrice"),
                "target_price_high": info.get("targetHighPrice"),
                "target_price_low": info.get("targetLowPrice"),
                "recommendation": info.get("recommendationKey"),
                "number_of_analysts": info.get("numberOfAnalystOpinions"),
                "source": "yfinance",
                "fetched_at": datetime.now().isoformat(),
            }

            if recs is not None and not recs.empty:
                recent = recs.tail(10)
                result["recent_recommendations"] = recent.to_dict(orient="records")

            return result
        except Exception as e:
            return {"error": str(e), "ticker": ticker}

    # ─── SEC EDGAR ────────────────────────────────────────────────
    def fetch_sec_filings(self, ticker: str, limit: int = 5) -> list[dict]:
        """Fetch recent SEC filings from EDGAR."""
        try:
            # Get CIK number
            search_url = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt=2020-01-01&forms=10-K,10-Q"
            company_url = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&company={ticker}&type=10-K&dateb=&owner=include&count=5&search_text=&output=atom"

            feed = feedparser.parse(company_url)
            filings = []

            for entry in feed.entries[:limit]:
                filings.append({
                    "ticker": ticker.upper(),
                    "title": entry.get("title", ""),
                    "filing_date": entry.get("updated", ""),
                    "link": entry.get("link", ""),
                    "summary": entry.get("summary", "")[:500],
                    "source": "SEC EDGAR",
                })

            return filings
        except Exception as e:
            return [{"error": str(e)}]

    # ─── News ─────────────────────────────────────────────────────
    def fetch_news(self, ticker: str, limit: int = 10) -> list[dict]:
        """Fetch recent news for a ticker."""
        try:
            stock = yf.Ticker(ticker.upper())
            news = stock.news or []

            articles = []
            for item in news[:limit]:
                articles.append({
                    "ticker": ticker.upper(),
                    "title": item.get("title", ""),
                    "publisher": item.get("publisher", ""),
                    "link": item.get("link", ""),
                    "published": datetime.fromtimestamp(
                        item.get("providerPublishTime", 0)
                    ).isoformat() if item.get("providerPublishTime") else "",
                    "summary": item.get("summary", "")[:400],
                    "source": "Yahoo Finance News",
                })

            return articles
        except Exception as e:
            return [{"error": str(e)}]

    # ─── Compare multiple tickers ─────────────────────────────────
    def fetch_comparison_data(self, tickers: list[str]) -> dict:
        """Fetch comparison data for multiple tickers."""
        comparison = {}
        for ticker in tickers:
            overview = self.fetch_company_overview(ticker)
            comparison[ticker.upper()] = overview
            time.sleep(0.3)  # Be polite to the API
        return comparison

    def fetch_price_performance(self, ticker: str) -> dict:
        """Compute price performance stats for RAG storage."""
        try:
            stock = yf.Ticker(ticker.upper())
            hist = stock.history(period="1y")
            if hist.empty:
                return {"error": "No price history available"}

            close = hist["Close"]
            start_price = close.iloc[0]
            end_price = close.iloc[-1]
            return_1y = ((end_price / start_price) - 1) * 100

            monthly = hist["Close"].resample("ME").last()
            monthly_returns = monthly.pct_change().dropna() * 100
            best_month = monthly_returns.idxmax()
            worst_month = monthly_returns.idxmin()

            daily_returns = close.pct_change().dropna()
            volatility = daily_returns.std() * (252 ** 0.5) * 100

            rolling_max = close.cummax()
            drawdown = ((close - rolling_max) / rolling_max) * 100
            max_drawdown = drawdown.min()

            spy = yf.Ticker("SPY").history(period="1y")["Close"]
            spy_return = ((spy.iloc[-1] / spy.iloc[0]) - 1) * 100 if not spy.empty else None

            return {
                "ticker": ticker.upper(),
                "period": "1 year",
                "start_price": round(float(start_price), 2),
                "end_price": round(float(end_price), 2),
                "return_1y_pct": round(float(return_1y), 2),
                "vs_sp500_pct": round(float(return_1y - spy_return), 2) if spy_return else None,
                "sp500_return_1y_pct": round(float(spy_return), 2) if spy_return else None,
                "annualised_volatility_pct": round(float(volatility), 2),
                "max_drawdown_pct": round(float(max_drawdown), 2),
                "best_month": best_month.strftime("%B %Y") if hasattr(best_month, "strftime") else str(best_month),
                "best_month_return_pct": round(float(monthly_returns.max()), 2),
                "worst_month": worst_month.strftime("%B %Y") if hasattr(worst_month, "strftime") else str(worst_month),
                "worst_month_return_pct": round(float(monthly_returns.min()), 2),
                "price_52w_high": round(float(close.max()), 2),
                "price_52w_low": round(float(close.min()), 2),
                "source": "yfinance",
                "fetched_at": datetime.now().isoformat(),
            }
        except Exception as e:
            return {"error": str(e), "ticker": ticker}

    # ─── Master fetch function ────────────────────────────────────
    def fetch_all(self, ticker: str, progress_callback=None) -> dict:
        """Fetch everything for a ticker."""
        steps = [
            ("Company overview", self.fetch_company_overview),
            ("Financial statements", self.fetch_financials),
            ("Analyst ratings", self.fetch_analyst_ratings),
            ("Price performance", self.fetch_price_performance),
            ("News articles", self.fetch_news),
        ]

        result = {"ticker": ticker.upper(), "data": {}}

        for label, fn in steps:
            if progress_callback:
                progress_callback(label)
            try:
                result["data"][label] = fn(ticker)
            except Exception as e:
                result["data"][label] = {"error": str(e)}
            time.sleep(0.2)

        return result


# ─── Helper ───────────────────────────────────────────────────────
def _safe_float(val) -> Optional[float]:
    try:
        if val is None:
            return None
        return round(float(val), 2)
    except Exception:
        return None
