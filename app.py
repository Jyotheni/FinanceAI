"""
FinSight — AI Financial Advisor
Main Streamlit Application
"""

import streamlit as st
import sys
import os
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.data_agent import FinancialDataAgent
from rag.vector_store import FinancialVectorStore
from rag.llm_advisor import FinancialAdvisorLLM, PlainLLM


# ─── Helper (defined early so all tabs can use it) ─────────────────
def _fmt(val) -> str:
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

# ─── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="FinSight AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .main { background: #0a0e1a; }

    .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 100%);
        color: #e8eaf0;
    }

    /* Header */
    .finsight-header {
        background: linear-gradient(90deg, #0d1b2a, #112240);
        border-bottom: 1px solid #1e3a5f;
        padding: 1.2rem 2rem;
        margin: -1rem -1rem 2rem -1rem;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .finsight-logo {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.6rem;
        font-weight: 500;
        color: #4fc3f7;
        letter-spacing: -0.5px;
    }
    .finsight-tagline {
        font-size: 0.8rem;
        color: #546e8a;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    /* Metric cards */
    .metric-card {
        background: #112240;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
    }
    .metric-label {
        font-size: 0.7rem;
        color: #546e8a;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.4rem;
        font-weight: 500;
        color: #e8eaf0;
    }
    .metric-delta-pos { color: #4caf50; font-size: 0.8rem; }
    .metric-delta-neg { color: #ef5350; font-size: 0.8rem; }

    /* Chat messages */
    .chat-user {
        background: #1e3a5f;
        border-radius: 12px 12px 2px 12px;
        padding: 0.9rem 1.2rem;
        margin: 0.5rem 0;
        border-left: 3px solid #4fc3f7;
        color: #e8eaf0;
    }
    .chat-ai {
        background: #112240;
        border-radius: 12px 12px 12px 2px;
        padding: 0.9rem 1.2rem;
        margin: 0.5rem 0;
        border-left: 3px solid #26a69a;
        color: #e8eaf0;
        line-height: 1.7;
    }
    .chat-label {
        font-size: 0.65rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 0.4rem;
        color: #546e8a;
    }

    /* Ticker badge */
    .ticker-badge {
        display: inline-block;
        background: #1e3a5f;
        border: 1px solid #4fc3f7;
        color: #4fc3f7;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        margin: 0.2rem;
    }

    /* Section headers */
    .section-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 3px;
        text-transform: uppercase;
        color: #4fc3f7;
        padding: 0.3rem 0;
        border-bottom: 1px solid #1e3a5f;
        margin-bottom: 1rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #071020 !important;
        border-right: 1px solid #1e3a5f;
    }

    /* Buttons */
    .stButton > button {
        background: #1e3a5f;
        color: #4fc3f7;
        border: 1px solid #4fc3f7;
        border-radius: 6px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem;
        letter-spacing: 1px;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: #4fc3f7;
        color: #0a0e1a;
    }

    /* Input fields */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        background: #112240 !important;
        color: #e8eaf0 !important;
        border: 1px solid #1e3a5f !important;
        border-radius: 8px !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: transparent;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #112240;
        color: #546e8a;
        border-radius: 6px 6px 0 0;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 1px;
    }
    .stTabs [aria-selected="true"] {
        background: #1e3a5f !important;
        color: #4fc3f7 !important;
    }

    /* Plotly chart backgrounds */
    .js-plotly-plot .plotly .bg { fill: transparent !important; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #071020; }
    ::-webkit-scrollbar-thumb { background: #1e3a5f; border-radius: 3px; }

    /* Disclaimer */
    .disclaimer {
        background: #1a1200;
        border: 1px solid #3d2e00;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        font-size: 0.72rem;
        color: #8d7340;
        margin-top: 1rem;
    }

    /* News item */
    .news-item {
        background: #112240;
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
    }
    .news-title { font-weight: 500; color: #e8eaf0; font-size: 0.9rem; }
    .news-meta { color: #546e8a; font-size: 0.72rem; margin-top: 0.3rem; }

    .status-dot-green { display: inline-block; width: 8px; height: 8px; background: #4caf50; border-radius: 50%; margin-right: 6px; }
    .status-dot-red { display: inline-block; width: 8px; height: 8px; background: #ef5350; border-radius: 50%; margin-right: 6px; }
</style>
""", unsafe_allow_html=True)


# ─── Session state init ───────────────────────────────────────────
def init_state():
    defaults = {
        "messages": [],
        "vector_store": None,
        "llm": None,
        "agent": None,
        "groq_key": os.getenv("GROQ_API_KEY", ""),
        "active_tickers": [],
        "selected_ticker": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─── Lazy init services ───────────────────────────────────────────
@st.cache_resource
def get_vector_store():
    return FinancialVectorStore(persist_dir="./data/chromadb")

@st.cache_resource
def get_agent():
    return FinancialDataAgent()

def get_llm():
    return FinancialAdvisorLLM(groq_api_key=st.session_state.groq_key)

vs = get_vector_store()
agent = get_agent()


# ─── Header ───────────────────────────────────────────────────────
st.markdown("""
<div class="finsight-header">
    <div>
        <div class="finsight-logo">📈 FinSight</div>
        <div class="finsight-tagline">AI-Powered Financial Intelligence</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-title">⚙ Settings</div>', unsafe_allow_html=True)

    groq_key = st.text_input(
        "Groq API Key",
        value=st.session_state.groq_key,
        type="password",
        placeholder="gsk_...",
        help="Free at console.groq.com — no credit card needed",
    )
    if groq_key != st.session_state.groq_key:
        st.session_state.groq_key = groq_key

    if groq_key:
        st.markdown('<span class="status-dot-green"></span><small style="color:#4caf50">LLM Ready</small>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-dot-red"></span><small style="color:#ef5350">No API Key</small>', unsafe_allow_html=True)
        st.caption("Get a free key at [console.groq.com](https://console.groq.com)")

    st.markdown("---")
    st.markdown('<div class="section-title">🏢 Add Company</div>', unsafe_allow_html=True)

    ticker_input = st.text_input(
        "Ticker Symbol",
        placeholder="AAPL, TSLA, MSFT...",
        key="ticker_input_field",
    ).upper().strip()

    if st.button("🔍 Fetch & Add to DB", use_container_width=True):
        if ticker_input:
            with st.spinner(f"Fetching data for {ticker_input}..."):
                progress_placeholder = st.empty()
                def update_progress(label):
                    progress_placeholder.caption(f"⏳ {label}...")

                data = agent.fetch_all(ticker_input, progress_callback=update_progress)
                progress_placeholder.empty()

                with st.spinner("Embedding into knowledge base..."):
                    doc_count = vs.add_financial_data(ticker_input, data)

                st.success(f"✅ Added {doc_count} documents for **{ticker_input}**")
                st.rerun()
        else:
            st.warning("Enter a ticker symbol first")

    # Quick add popular tickers
    st.markdown('<div class="section-title" style="margin-top:1rem">⚡ Quick Add</div>', unsafe_allow_html=True)
    popular = [["AAPL", "MSFT", "GOOGL"], ["TSLA", "AMZN", "NVDA"], ["META", "BRK-B", "JPM"]]
    for row in popular:
        cols = st.columns(3)
        for col, t in zip(cols, row):
            if col.button(t, key=f"quick_{t}", use_container_width=True):
                with st.spinner(f"Fetching {t}..."):
                    data = agent.fetch_all(t)
                    vs.add_financial_data(t, data)
                st.success(f"Added {t}")
                st.rerun()

    st.markdown("---")

    # Database status
    st.markdown('<div class="section-title">🗄 Knowledge Base</div>', unsafe_allow_html=True)
    stored = vs.get_stored_tickers()
    total_docs = vs.total_documents()

    st.metric("Total Documents", total_docs, label_visibility="visible")

    if stored:
        st.markdown("**Stored companies:**")
        badges = " ".join([f'<span class="ticker-badge">{t}</span>' for t in stored])
        st.markdown(badges, unsafe_allow_html=True)

        if st.button("🗑️ Clear All Data", use_container_width=True, type="secondary"):
            for t in stored:
                vs.delete_ticker(t)
            st.success("Database cleared")
            st.rerun()
    else:
        st.caption("No companies added yet")


# ─── Main content tabs ────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(["💬 AI Advisor", "📊 Company Dashboard", "🔍 Compare", "📰 News", "🆚 RAG vs Plain LLM"])


# ══════════════════════════════════════════════════════════════════
# TAB 1: AI Chat
# ══════════════════════════════════════════════════════════════════
with tab1:
    col_chat, col_info = st.columns([3, 1])

    with col_chat:
        st.markdown('<div class="section-title">AI Financial Advisor</div>', unsafe_allow_html=True)

        # Suggested prompts
        if not st.session_state.messages and stored:
            st.markdown("**Suggested questions:**")
            suggestions = [
                f"Analyse {stored[0]}'s financial health" if stored else "What companies are in the database?",
                f"Is {stored[0]} overvalued or undervalued?" if stored else "What can you tell me?",
                f"Compare {stored[0]} and {stored[1]}" if len(stored) > 1 else "What are the key risks?",
                "Which company has the best free cash flow?",
            ]
            scols = st.columns(2)
            for i, s in enumerate(suggestions[:4]):
                if scols[i % 2].button(s, key=f"sug_{i}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": s})
                    st.rerun()

        # Chat history
        chat_container = st.container()
        with chat_container:
            for msg in st.session_state.messages:
                if msg["role"] == "user":
                    st.markdown(f"""
                    <div class="chat-user">
                        <div class="chat-label">You</div>
                        {msg['content']}
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="chat-ai">
                        <div class="chat-label">FinSight AI</div>
                        {msg['content'].replace(chr(10), '<br>')}
                    </div>""", unsafe_allow_html=True)

        # Input
        with st.form("chat_form", clear_on_submit=True):
            user_input = st.text_area(
                "Ask anything about the companies in your database...",
                placeholder="e.g. Is Apple a good buy right now? What are Tesla's biggest risks?",
                height=90,
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("Send →", use_container_width=True)

        if submitted and user_input.strip():
            question = user_input.strip()
            st.session_state.messages.append({"role": "user", "content": question})

            llm = get_llm()

            # Retrieve relevant context
            with st.spinner("Searching knowledge base..."):
                docs = vs.query(question, n_results=6)

            # Stream response
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]

            with st.spinner("FinSight is thinking..."):
                response_placeholder = st.empty()
                full_response = ""

                for token in llm.stream_chat(question, docs, history):
                    full_response += token
                    response_placeholder.markdown(f"""
                    <div class="chat-ai">
                        <div class="chat-label">FinSight AI</div>
                        {full_response.replace(chr(10), '<br>')}▌
                    </div>""", unsafe_allow_html=True)

                response_placeholder.empty()

            st.session_state.messages.append({"role": "assistant", "content": full_response})
            st.rerun()

        # Clear chat
        if st.session_state.messages:
            if st.button("🗑 Clear conversation"):
                st.session_state.messages = []
                st.rerun()

    with col_info:
        st.markdown('<div class="section-title">Context Used</div>', unsafe_allow_html=True)
        if st.session_state.messages and stored:
            last_q = next(
                (m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user"),
                None
            )
            if last_q:
                relevant = vs.query(last_q, n_results=4)
                for doc in relevant:
                    meta = doc.get("metadata", {})
                    score = doc.get("relevance_score", 0)
                    color = "#4caf50" if score > 0.6 else "#ff9800" if score > 0.3 else "#546e8a"
                    st.markdown(f"""
                    <div class="metric-card" style="padding: 0.7rem">
                        <div style="font-family: monospace; font-size: 0.7rem; color: {color}">
                            {meta.get('ticker','?')} · {meta.get('doc_type','').replace('_',' ')}
                        </div>
                        <div style="font-size: 0.65rem; color: #546e8a; margin-top: 0.2rem">
                            relevance: {score:.0%}
                        </div>
                    </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="disclaimer">
        ⚠️ <strong>Disclaimer:</strong> FinSight is for educational purposes only.
        Not professional financial advice. Always consult a licensed financial advisor before investing.
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# TAB 2: Company Dashboard
# ══════════════════════════════════════════════════════════════════
with tab2:
    if not stored:
        st.info("Add companies using the sidebar to view dashboards.")
    else:
        selected = st.selectbox("Select Company", stored, key="dashboard_ticker")

        if selected:
            with st.spinner(f"Loading {selected} data..."):
                stock = yf.Ticker(selected)
                info = stock.info
                hist = stock.history(period="1y")

            name = info.get("longName", selected)
            price = info.get("currentPrice", info.get("regularMarketPrice", "N/A"))
            prev_close = info.get("previousClose", None)

            # Header row
            st.markdown(f"### {name} `{selected}`")
            rec = info.get("recommendationKey", "").upper()
            rec_color = {"BUY": "#4caf50", "STRONG_BUY": "#2e7d32", "HOLD": "#ff9800",
                         "SELL": "#ef5350", "STRONG_SELL": "#b71c1c"}.get(rec, "#546e8a")
            st.markdown(f'<span style="background:{rec_color};color:white;padding:3px 10px;border-radius:4px;font-size:0.8rem;font-weight:600">{rec or "N/A"}</span>', unsafe_allow_html=True)

            # Key metrics
            st.markdown("---")
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            delta = None
            if price != "N/A" and prev_close:
                delta = f"{((float(price)/float(prev_close)-1)*100):+.2f}%"

            m1.metric("Price", f"${price}" if price != "N/A" else "N/A", delta)
            m2.metric("Market Cap", _fmt(info.get("marketCap")))
            m3.metric("P/E Ratio", f"{info.get('trailingPE', 'N/A'):.1f}" if info.get('trailingPE') else "N/A")
            m4.metric("EPS (TTM)", f"${info.get('trailingEps', 'N/A'):.2f}" if info.get('trailingEps') else "N/A")
            m5.metric("52W High", f"${info.get('fiftyTwoWeekHigh', 'N/A')}")
            m6.metric("52W Low", f"${info.get('fiftyTwoWeekLow', 'N/A')}")

            st.markdown("---")
            left, right = st.columns([3, 2])

            with left:
                # Price chart
                if not hist.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=hist.index, y=hist["Close"],
                        mode="lines",
                        name="Close Price",
                        line=dict(color="#4fc3f7", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(79,195,247,0.08)",
                    ))
                    # 50-day MA
                    if len(hist) >= 50:
                        ma50 = hist["Close"].rolling(50).mean()
                        fig.add_trace(go.Scatter(
                            x=hist.index, y=ma50,
                            mode="lines", name="50-Day MA",
                            line=dict(color="#ff9800", width=1.5, dash="dot"),
                        ))
                    fig.update_layout(
                        title=f"{selected} — 1 Year Price",
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(10,14,26,0.8)",
                        font=dict(family="IBM Plex Sans", color="#e8eaf0", size=11),
                        legend=dict(orientation="h", y=-0.15),
                        margin=dict(l=0, r=0, t=40, b=40),
                        height=320,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # Volume chart
                if not hist.empty:
                    colors = ["#4caf50" if c >= o else "#ef5350"
                              for c, o in zip(hist["Close"], hist["Open"])]
                    fig2 = go.Figure(go.Bar(
                        x=hist.index, y=hist["Volume"],
                        marker_color=colors, name="Volume",
                        opacity=0.8,
                    ))
                    fig2.update_layout(
                        title="Volume",
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(10,14,26,0.8)",
                        font=dict(family="IBM Plex Sans", color="#e8eaf0", size=11),
                        margin=dict(l=0, r=0, t=40, b=20),
                        height=180,
                        showlegend=False,
                    )
                    st.plotly_chart(fig2, use_container_width=True)

            with right:
                # Valuation metrics radar
                metrics = {
                    "P/E": info.get("trailingPE"),
                    "Fwd P/E": info.get("forwardPE"),
                    "P/B": info.get("priceToBook"),
                    "P/S": info.get("priceToSalesTrailing12Months"),
                    "EV/EBITDA": info.get("enterpriseToEbitda"),
                }
                clean = {k: v for k, v in metrics.items() if v and isinstance(v, (int, float)) and v > 0}
                if clean:
                    fig3 = go.Figure(go.Bar(
                        x=list(clean.keys()),
                        y=list(clean.values()),
                        marker_color="#4fc3f7",
                        marker_line_color="#1e3a5f",
                        marker_line_width=1,
                    ))
                    fig3.update_layout(
                        title="Valuation Multiples",
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(10,14,26,0.8)",
                        font=dict(family="IBM Plex Sans", color="#e8eaf0", size=11),
                        margin=dict(l=0, r=0, t=40, b=20),
                        height=220,
                    )
                    st.plotly_chart(fig3, use_container_width=True)

                # Financials summary table
                st.markdown('<div class="section-title">Financials</div>', unsafe_allow_html=True)
                fin_data = {
                    "Revenue (TTM)": _fmt(info.get("totalRevenue")),
                    "Gross Margin": f"{info.get('grossMargins',0)*100:.1f}%" if info.get("grossMargins") else "N/A",
                    "Net Margin": f"{info.get('profitMargins',0)*100:.1f}%" if info.get("profitMargins") else "N/A",
                    "ROE": f"{info.get('returnOnEquity',0)*100:.1f}%" if info.get("returnOnEquity") else "N/A",
                    "Debt/Equity": f"{info.get('debtToEquity','N/A')}",
                    "Free Cash Flow": _fmt(info.get("freeCashflow")),
                    "Dividend Yield": f"{info.get('dividendYield',0)*100:.2f}%" if info.get("dividendYield") else "None",
                    "Beta": f"{info.get('beta','N/A')}",
                }
                df = pd.DataFrame(list(fin_data.items()), columns=["Metric", "Value"])
                st.dataframe(df, hide_index=True, use_container_width=True)

                # Analyst target
                target = info.get("targetMeanPrice")
                if target and price != "N/A":
                    upside = ((float(target) / float(price)) - 1) * 100
                    color = "#4caf50" if upside > 0 else "#ef5350"
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Analyst Price Target</div>
                        <div class="metric-value">${target:.2f}</div>
                        <div style="color:{color};font-size:0.85rem;margin-top:4px">
                            {'▲' if upside > 0 else '▼'} {abs(upside):.1f}% {'upside' if upside > 0 else 'downside'}
                        </div>
                    </div>""", unsafe_allow_html=True)

            # Business summary
            summary = info.get("longBusinessSummary", "")
            if summary:
                with st.expander("📋 Business Overview"):
                    st.write(summary)


# ══════════════════════════════════════════════════════════════════
# TAB 3: Compare
# ══════════════════════════════════════════════════════════════════
with tab3:
    if len(stored) < 2:
        st.info("Add at least 2 companies to use the comparison tool.")
    else:
        st.markdown('<div class="section-title">Company Comparison</div>', unsafe_allow_html=True)
        selected_compare = st.multiselect(
            "Select companies to compare (2–6)",
            stored,
            default=stored[:min(3, len(stored))],
            key="compare_select",
        )

        if len(selected_compare) >= 2:
            with st.spinner("Loading comparison data..."):
                compare_data = {}
                for t in selected_compare:
                    stock = yf.Ticker(t)
                    compare_data[t] = stock.info

            # Build comparison dataframe
            rows = []
            fields = [
                ("Current Price", "currentPrice", "$"),
                ("Market Cap", "marketCap", "$B"),
                ("P/E Ratio", "trailingPE", "x"),
                ("Forward P/E", "forwardPE", "x"),
                ("P/B Ratio", "priceToBook", "x"),
                ("EV/EBITDA", "enterpriseToEbitda", "x"),
                ("Revenue TTM", "totalRevenue", "$B"),
                ("Gross Margin", "grossMargins", "%"),
                ("Net Margin", "profitMargins", "%"),
                ("ROE", "returnOnEquity", "%"),
                ("Beta", "beta", ""),
                ("Dividend Yield", "dividendYield", "%"),
            ]

            for label, key, unit in fields:
                row = {"Metric": label}
                for t in selected_compare:
                    val = compare_data[t].get(key)
                    if val is None:
                        row[t] = "N/A"
                    elif unit == "$B":
                        row[t] = f"${val/1e9:.1f}B" if val >= 1e9 else f"${val/1e6:.0f}M"
                    elif unit == "$":
                        row[t] = f"${val:.2f}"
                    elif unit == "%":
                        row[t] = f"{val*100:.1f}%" if val < 10 else f"{val:.1f}%"
                    elif unit == "x":
                        row[t] = f"{val:.1f}x"
                    else:
                        row[t] = f"{val:.2f}"
                rows.append(row)

            df_compare = pd.DataFrame(rows)
            st.dataframe(df_compare, hide_index=True, use_container_width=True, height=480)

            # Price performance chart
            st.markdown('<div class="section-title">Price Performance (1 Year)</div>', unsafe_allow_html=True)
            fig_perf = go.Figure()
            colors_list = ["#4fc3f7", "#26a69a", "#ff9800", "#ef5350", "#ab47bc", "#66bb6a"]

            for i, t in enumerate(selected_compare):
                hist = yf.Ticker(t).history(period="1y")
                if not hist.empty:
                    normalized = (hist["Close"] / hist["Close"].iloc[0] - 1) * 100
                    fig_perf.add_trace(go.Scatter(
                        x=hist.index, y=normalized,
                        mode="lines", name=t,
                        line=dict(color=colors_list[i % len(colors_list)], width=2),
                    ))

            fig_perf.add_hline(y=0, line_dash="dot", line_color="#546e8a", line_width=1)
            fig_perf.update_layout(
                title="Normalized Returns (%)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(10,14,26,0.8)",
                font=dict(family="IBM Plex Sans", color="#e8eaf0", size=11),
                yaxis_title="Return (%)",
                legend=dict(orientation="h", y=-0.15),
                margin=dict(l=0, r=0, t=40, b=40),
                height=380,
            )
            st.plotly_chart(fig_perf, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# TAB 4: News
# ══════════════════════════════════════════════════════════════════
with tab4:
    if not stored:
        st.info("Add companies to view their news.")
    else:
        news_ticker = st.selectbox("Select Company", stored, key="news_ticker")
        if news_ticker:
            with st.spinner("Fetching latest news..."):
                articles = agent.fetch_news(news_ticker, limit=15)

            st.markdown(f'<div class="section-title">Latest News — {news_ticker}</div>', unsafe_allow_html=True)

            for article in articles:
                if "error" in article or not article.get("title"):
                    continue
                link = article.get("link", "#")
                pub = article.get("publisher", "Unknown")
                date = article.get("published", "")[:10] if article.get("published") else ""
                summary = article.get("summary", "")

                st.markdown(f"""
                <div class="news-item">
                    <div class="news-title"><a href="{link}" target="_blank" style="color:#4fc3f7;text-decoration:none">{article['title']}</a></div>
                    <div class="news-meta">{pub} · {date}</div>
                    {'<div style="color:#9ea8b3;font-size:0.8rem;margin-top:0.4rem">'+summary+'</div>' if summary else ''}
                </div>""", unsafe_allow_html=True)





# ══════════════════════════════════════════════════════════════════
# TAB 5: RAG vs Plain LLM Comparison
# ══════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("""
    <div style="background:#0d1b2a;border:1px solid #1e3a5f;border-radius:12px;padding:1.2rem 1.5rem;margin-bottom:1.5rem">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.7rem;letter-spacing:3px;color:#4fc3f7;margin-bottom:0.5rem">WHAT IS THIS?</div>
        <div style="color:#9ea8b3;font-size:0.88rem;line-height:1.7">
        Ask the <b style="color:#e8eaf0">exact same financial question</b> to two models simultaneously.<br>
        <span style="color:#ef5350">Left</span>: Plain LLaMA — no data, no context, just raw model knowledge (how ChatGPT works).<br>
        <span style="color:#4caf50">Right</span>: Your RAG pipeline — same model, but grounded with real live financial data from the knowledge base.<br>
        <br>Watch how the same 70B model gives completely different quality answers depending on whether it has real data or not.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not stored:
        st.warning("⚠️ Add at least one company to the knowledge base first so the RAG side has data to work with.")
    else:
        # ── Preset questions ──────────────────────────────────────
        st.markdown('<div class="section-title">Try a preset question</div>', unsafe_allow_html=True)
        presets = [
            f"What is {stored[0]}'s current P/E ratio and is it overvalued?",
            f"What was {stored[0]}'s revenue and net income in the latest year?",
            f"How did {stored[0]} perform compared to the S&P 500 this year?",
            f"What is {stored[0]}'s free cash flow and debt situation?",
        ]
        if len(stored) > 1:
            presets.append(f"Compare {stored[0]} and {stored[1]} — which is the better investment?")

        preset_cols = st.columns(len(presets[:4]))
        for i, (col, q) in enumerate(zip(preset_cols, presets[:4])):
            if col.button(q[:45] + "...", key=f"preset_cmp_{i}", use_container_width=True):
                st.session_state["cmp_question"] = q

        # ── Question input ────────────────────────────────────────
        cmp_question = st.text_input(
            "Your question",
            value=st.session_state.get("cmp_question", ""),
            placeholder="e.g. What is Apple's P/E ratio and is it overvalued?",
            key="cmp_input",
        )

        ticker_filter_cmp = st.selectbox(
            "Focus on ticker (optional)",
            ["All companies"] + stored,
            key="cmp_ticker_filter",
        )
        ticker_for_query = None if ticker_filter_cmp == "All companies" else ticker_filter_cmp

        run_col, _ = st.columns([1, 3])
        run_btn = run_col.button("⚡ Run Comparison", use_container_width=True, key="run_cmp")

        if run_btn and cmp_question.strip():
            question = cmp_question.strip()
            llm_rag = get_llm()
            llm_plain = PlainLLM(groq_api_key=st.session_state.groq_key)

            # Retrieve docs for RAG side
            with st.spinner("Searching knowledge base..."):
                docs = vs.query(question, ticker_filter=ticker_for_query, n_results=6)

            st.markdown("---")

            # ── Side by side columns ──────────────────────────────
            left_col, right_col = st.columns(2)

            # Headers
            with left_col:
                st.markdown("""
                <div style="background:#1a0a0a;border:1px solid #5c1a1a;border-radius:10px 10px 0 0;
                            padding:0.8rem 1.2rem;border-bottom:2px solid #ef5350">
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                                letter-spacing:3px;color:#ef5350;margin-bottom:0.2rem">PLAIN LLM</div>
                    <div style="color:#9ea8b3;font-size:0.78rem">LLaMA 3.3 70B — No data, no context</div>
                    <div style="color:#546e8a;font-size:0.7rem;margin-top:0.3rem">
                        ✗ No real-time data &nbsp;·&nbsp; ✗ No financial DB &nbsp;·&nbsp; ✗ May hallucinate figures
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with right_col:
                st.markdown("""
                <div style="background:#0a1a0a;border:1px solid #1a5c1a;border-radius:10px 10px 0 0;
                            padding:0.8rem 1.2rem;border-bottom:2px solid #4caf50">
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                                letter-spacing:3px;color:#4caf50;margin-bottom:0.2rem">RAG PIPELINE</div>
                    <div style="color:#9ea8b3;font-size:0.78rem">LLaMA 3.3 70B + Your Financial Knowledge Base</div>
                    <div style="color:#546e8a;font-size:0.7rem;margin-top:0.3rem">
                        ✓ Live financial data &nbsp;·&nbsp; ✓ Grounded answers &nbsp;·&nbsp; ✓ Cites real numbers
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Response areas
            plain_placeholder = left_col.empty()
            rag_placeholder = right_col.empty()

            plain_text = ""
            rag_text = ""

            plain_placeholder.markdown("""
            <div style="background:#110808;border:1px solid #3d1515;border-top:none;
                        border-radius:0 0 10px 10px;padding:1rem 1.2rem;min-height:300px;
                        color:#9ea8b3;font-size:0.85rem">
                <i>Generating...</i>
            </div>""", unsafe_allow_html=True)

            rag_placeholder.markdown("""
            <div style="background:#081108;border:1px solid #153d15;border-top:none;
                        border-radius:0 0 10px 10px;padding:1rem 1.2rem;min-height:300px;
                        color:#9ea8b3;font-size:0.85rem">
                <i>Generating...</i>
            </div>""", unsafe_allow_html=True)

            # Stream plain LLM first
            for token in llm_plain.stream_chat(question):
                plain_text += token
                plain_placeholder.markdown(f"""
                <div style="background:#110808;border:1px solid #3d1515;border-top:none;
                            border-radius:0 0 10px 10px;padding:1rem 1.2rem;min-height:300px;
                            color:#ccc;font-size:0.85rem;line-height:1.7;white-space:pre-wrap">
{plain_text}▌</div>""", unsafe_allow_html=True)

            plain_placeholder.markdown(f"""
            <div style="background:#110808;border:1px solid #3d1515;border-top:none;
                        border-radius:0 0 10px 10px;padding:1rem 1.2rem;min-height:300px;
                        color:#ccc;font-size:0.85rem;line-height:1.7;white-space:pre-wrap">
{plain_text}</div>""", unsafe_allow_html=True)

            # Stream RAG LLM
            for token in llm_rag.stream_chat(question, docs):
                rag_text += token
                rag_placeholder.markdown(f"""
                <div style="background:#081108;border:1px solid #153d15;border-top:none;
                            border-radius:0 0 10px 10px;padding:1rem 1.2rem;min-height:300px;
                            color:#ccc;font-size:0.85rem;line-height:1.7;white-space:pre-wrap">
{rag_text}▌</div>""", unsafe_allow_html=True)

            rag_placeholder.markdown(f"""
            <div style="background:#081108;border:1px solid #153d15;border-top:none;
                        border-radius:0 0 10px 10px;padding:1rem 1.2rem;min-height:300px;
                        color:#ccc;font-size:0.85rem;line-height:1.7;white-space:pre-wrap">
{rag_text}</div>""", unsafe_allow_html=True)

            # ── Score comparison ──────────────────────────────────
            st.markdown("---")
            st.markdown('<div class="section-title">Analysis</div>', unsafe_allow_html=True)

            # Count specific numbers mentioned (rough proxy for groundedness)
            import re
            plain_numbers = len(re.findall(r'\$[\d,.]+|[\d]+\.?[\d]*%|[\d]+\.[\d]+x', plain_text))
            rag_numbers = len(re.findall(r'\$[\d,.]+|[\d]+\.?[\d]*%|[\d]+\.[\d]+x', rag_text))
            plain_uncertain = plain_text.lower().count("i don't know") + plain_text.lower().count("i'm not sure") + plain_text.lower().count("as of my") + plain_text.lower().count("training data") + plain_text.lower().count("may have changed")
            rag_uncertain = rag_text.lower().count("i don't know") + rag_text.lower().count("i'm not sure")

            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Plain LLM — specific figures cited", plain_numbers)
            sc2.metric("RAG — specific figures cited", rag_numbers, delta=f"+{rag_numbers - plain_numbers} more" if rag_numbers > plain_numbers else None)
            sc3.metric("Plain LLM — uncertainty phrases", plain_uncertain)
            sc4.metric("RAG — uncertainty phrases", rag_uncertain)

            # Show what docs the RAG used
            with st.expander(f"📂 Documents retrieved for RAG ({len(docs)} chunks)"):
                for i, doc in enumerate(docs, 1):
                    meta = doc.get("metadata", {})
                    score = doc.get("relevance_score", 0)
                    color = "#4caf50" if score > 0.6 else "#ff9800" if score > 0.3 else "#546e8a"
                    st.markdown(f"""
                    <div style="background:#112240;border:1px solid #1e3a5f;border-radius:8px;
                                padding:0.6rem 0.9rem;margin-bottom:0.4rem">
                        <span style="font-family:monospace;font-size:0.7rem;color:{color}">
                            [{i}] {meta.get('ticker','?')} · {meta.get('doc_type','').replace('_',' ')} · relevance: {score:.0%}
                        </span>
                        <div style="color:#546e8a;font-size:0.72rem;margin-top:0.3rem">{doc['text'][:180]}...</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("""
            <div class="disclaimer">
            ⚠️ <b>Notice:</b> The Plain LLM uses general training knowledge only and may cite outdated or
            approximate figures. The RAG pipeline answers from your live financial database built moments ago.
            </div>""", unsafe_allow_html=True)
