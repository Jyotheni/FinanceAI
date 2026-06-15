"""
Layer 3: LLM Financial Advisor
Uses Groq API (free tier) with LLaMA 3.3 70B for reasoning.
Falls back to local Ollama if Groq key not set.
"""

import os
import json
import requests
from typing import Generator, Optional


# ─── System Prompt ────────────────────────────────────────────────
SYSTEM_PROMPT = """You are FinSight, an expert AI financial advisor and analyst.

Your role:
- Analyse company financials, valuations, and market position
- Provide clear, evidence-based investment insights
- Explain financial metrics in plain English
- Help users understand risks and opportunities
- Compare companies across sectors

You ONLY answer based on the financial data provided in the context.
If data is not available in the context, say so clearly.

Response style:
- Be direct and specific — use numbers from the data
- Structure answers with clear sections when needed
- Highlight both opportunities AND risks
- End with a concise 1-2 sentence bottom line when giving investment opinions

IMPORTANT: Always add a disclaimer that this is for educational purposes only,
not professional financial advice.
"""

# ─── Groq Client ──────────────────────────────────────────────────
class FinancialAdvisorLLM:
    """
    LLM advisor using Groq (free) → LLaMA 3.3 70B.
    Get a free key at: https://console.groq.com
    """

    GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
    MODEL = "llama-3.3-70b-versatile"  # Best free model on Groq
    FALLBACK_MODEL = "llama3-8b-8192"

    def __init__(self, groq_api_key: Optional[str] = None):
        self.api_key = groq_api_key or os.getenv("GROQ_API_KEY", "")

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def build_prompt(self, user_question: str, retrieved_docs: list[dict]) -> str:
        """Build the full prompt with retrieved context."""
        if not retrieved_docs:
            context = "No financial data found in the database. Please add companies first."
        else:
            context_parts = []
            for i, doc in enumerate(retrieved_docs, 1):
                meta = doc.get("metadata", {})
                score = doc.get("relevance_score", 0)
                context_parts.append(
                    f"[Document {i} | Type: {meta.get('doc_type','N/A')} | "
                    f"Ticker: {meta.get('ticker','N/A')} | Relevance: {score:.2f}]\n"
                    f"{doc['text']}"
                )
            context = "\n\n---\n\n".join(context_parts)

        return f"""FINANCIAL DATA CONTEXT:
{context}

USER QUESTION:
{user_question}

Please answer based on the financial data above. Be specific with numbers and metrics."""

    def chat(self, user_question: str, retrieved_docs: list[dict],
             conversation_history: list[dict] = None) -> str:
        """Single response (non-streaming)."""
        if not self.is_configured():
            return self._no_key_message()

        messages = self._build_messages(user_question, retrieved_docs, conversation_history)

        try:
            response = requests.post(
                self.GROQ_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.MODEL,
                    "messages": messages,
                    "temperature": 0.3,
                    "max_tokens": 1500,
                },
                timeout=60,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as e:
            if "model_not_found" in str(e) or "429" in str(e):
                return self._fallback_chat(messages)
            return f"Error communicating with Groq API: {e}"
        except Exception as e:
            return f"Error: {str(e)}"

    def stream_chat(self, user_question: str, retrieved_docs: list[dict],
                    conversation_history: list[dict] = None) -> Generator[str, None, None]:
        """Streaming response — yields tokens one by one."""
        if not self.is_configured():
            yield self._no_key_message()
            return

        messages = self._build_messages(user_question, retrieved_docs, conversation_history)

        try:
            response = requests.post(
                self.GROQ_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.MODEL,
                    "messages": messages,
                    "temperature": 0.3,
                    "max_tokens": 1500,
                    "stream": True,
                },
                stream=True,
                timeout=60,
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    line = line.decode("utf-8")
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0]["delta"].get("content", "")
                            if delta:
                                yield delta
                        except json.JSONDecodeError:
                            continue

        except Exception as e:
            yield f"\n\nError: {str(e)}"

    def _build_messages(self, user_question, retrieved_docs, conversation_history):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        if conversation_history:
            messages.extend(conversation_history[-6:])  # Keep last 3 turns

        full_prompt = self.build_prompt(user_question, retrieved_docs)
        messages.append({"role": "user", "content": full_prompt})
        return messages

    def _fallback_chat(self, messages: list) -> str:
        """Try smaller model as fallback."""
        try:
            response = requests.post(
                self.GROQ_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.FALLBACK_MODEL,
                    "messages": messages,
                    "temperature": 0.3,
                    "max_tokens": 1500,
                },
                timeout=60,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            return f"Error with fallback model: {str(e)}"

    def _no_key_message(self) -> str:
        return """⚠️ **Groq API key not configured.**

To use the AI advisor:
1. Go to [console.groq.com](https://console.groq.com) and sign up (free)
2. Create an API key
3. Enter it in the sidebar under **⚙️ Settings**

Groq is completely free with generous rate limits — no credit card required."""


# ─── Plain LLM (no RAG) — simulates ChatGPT behaviour ────────────
PLAIN_SYSTEM_PROMPT = """You are a general-purpose AI assistant answering financial questions.
You rely only on your training knowledge — you have no access to real-time data,
live stock prices, current financial statements, or recent news.
Answer as best you can from general knowledge, but be honest when you don't know
specific current figures."""

class PlainLLM:
    """
    Calls the same LLaMA model but WITHOUT any RAG context.
    Simulates how ChatGPT / a plain LLM would respond to the same question.
    """

    GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
    MODEL = "llama-3.3-70b-versatile"

    def __init__(self, groq_api_key: str = ""):
        self.api_key = groq_api_key or os.getenv("GROQ_API_KEY", "")

    def stream_chat(self, question: str):
        """Stream response with NO financial context injected."""
        if not self.api_key:
            yield "⚠️ No API key configured."
            return

        messages = [
            {"role": "system", "content": PLAIN_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        try:
            response = requests.post(
                self.GROQ_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.MODEL,
                    "messages": messages,
                    "temperature": 0.7,
                    "max_tokens": 1000,
                    "stream": True,
                },
                stream=True,
                timeout=60,
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    line = line.decode("utf-8")
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0]["delta"].get("content", "")
                            if delta:
                                yield delta
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            yield f"\n\nError: {str(e)}"
