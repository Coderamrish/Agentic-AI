from __future__ import annotations

import ast
from datetime import datetime
import hashlib
import math
import operator
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import threading
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import numpy as np
import requests

load_dotenv(Path(__file__).resolve().with_name(".env"))

# -------------------
# 0. Constants & Secret Helpers
# -------------------
APP_NAME = "Saarthi AI"
DEFAULT_MODEL = "openai/gpt-oss-20b"
AVAILABLE_MODELS: Dict[str, str] = {
    "openai/gpt-oss-20b": "Saarthi Fast (20B)",
    "openai/gpt-oss-120b": "Saarthi Pro (120B)",
    "qwen/qwen3.8-27b": "Qwen 3.8 (27B)",
}

_DB_PATH = str(Path(__file__).resolve().with_name("chatbot.db"))
_DB_LOCK = threading.Lock()
_LLM_CACHE: Dict[tuple, ChatGroq] = {}


def _get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read a secret from environment variables, falling back to Streamlit secrets."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st

        secret_val = st.secrets.get(key)
        if secret_val is not None:
            text = str(secret_val).strip()
            if text:
                os.environ.setdefault(key, text)
                return text
    except Exception:
        pass
    return default


def is_api_key_configured() -> bool:
    """Return True when GROQ_API_KEY is available from env or Streamlit secrets."""
    return bool(_get_secret("GROQ_API_KEY"))


def get_llm(model_name: str = DEFAULT_MODEL, temperature: float = 0.2) -> ChatGroq:
    """Lazily create and cache a ChatGroq client for the requested config."""
    api_key = _get_secret("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to your .env file locally or "
            "App Settings -> Secrets on Streamlit Cloud."
        )
    chosen_model = model_name if model_name in AVAILABLE_MODELS else DEFAULT_MODEL
    temp = round(max(0.0, min(1.0, float(temperature))), 2)
    cache_key = (api_key[-6:], chosen_model, temp)
    if cache_key not in _LLM_CACHE:
        _LLM_CACHE[cache_key] = ChatGroq(
            model=chosen_model,
            temperature=temp,
            api_key=api_key,
        )
    return _LLM_CACHE[cache_key]


# -------------------
# 1. Embeddings (OpenAI if configured, else local hash fallback)
# -------------------
class LocalHashEmbeddings(Embeddings):
    """Deterministic local embeddings fallback (word + char n-gram hashing).

    Used when OPENAI_API_KEY is not set, because Groq does not provide an
    embeddings API.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _embed_text(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        features = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
        for tok in tokens:
            if len(tok) >= 3:
                features.extend(tok[i : i + 3] for i in range(len(tok) - 2))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_text(text)


def _build_embeddings() -> Embeddings:
    openai_key = _get_secret("OPENAI_API_KEY")
    if openai_key:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small", api_key=openai_key)
    return LocalHashEmbeddings()


def get_embedding_mode() -> str:
    return (
        "OpenAI (text-embedding-3-small)"
        if _get_secret("OPENAI_API_KEY")
        else "Local Hash Fallback"
    )


embeddings = _build_embeddings()

# -------------------
# 2. Multi-PDF Vector Store (per thread)
# -------------------
_THREAD_VECTOR_STORES: Dict[str, FAISS] = {}
_THREAD_METADATA: Dict[str, List[dict]] = {}
_THREAD_DOC_EXCERPTS: Dict[str, Dict[str, List[dict]]] = {}


def _get_vector_store(thread_id: Optional[str]) -> Optional[FAISS]:
    if thread_id and str(thread_id) in _THREAD_VECTOR_STORES:
        return _THREAD_VECTOR_STORES[str(thread_id)]
    return None


def _pick_overview_chunks(chunks: list, source_name: str, max_chunks: int = 8) -> List[dict]:
    if not chunks:
        return []
    if len(chunks) <= max_chunks:
        indices = list(range(len(chunks)))
    else:
        step = (len(chunks) - 1) / (max_chunks - 1)
        indices = sorted({round(i * step) for i in range(max_chunks)})
    out = []
    for idx in indices:
        doc = chunks[idx]
        page_num = doc.metadata.get("page")
        out.append(
            {
                "source": source_name,
                "page": (int(page_num) + 1) if isinstance(page_num, int) else None,
                "content": doc.page_content[:900],
            }
        )
    return out


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """
    Build or extend a FAISS vector store for the uploaded PDF(s) in this thread.

    Returns a summary dict for the newly indexed PDF.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    thread_key = str(thread_id)
    display_name = filename or "document.pdf"

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()
        if not docs:
            raise ValueError("No readable text pages were found in this PDF.")

        for doc in docs:
            doc.metadata["source_file"] = display_name

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        if not chunks:
            raise ValueError("This PDF appears to be empty or image-only (no text extracted).")

        new_store = FAISS.from_documents(chunks, embeddings)
        if thread_key in _THREAD_VECTOR_STORES:
            _THREAD_VECTOR_STORES[thread_key].merge_from(new_store)
        else:
            _THREAD_VECTOR_STORES[thread_key] = new_store

        summary = {
            "filename": display_name,
            "documents": len(docs),
            "chunks": len(chunks),
            "indexed_at": datetime.now().strftime("%H:%M"),
        }

        existing_meta = _THREAD_METADATA.setdefault(thread_key, [])
        existing_meta = [m for m in existing_meta if m.get("filename") != display_name]
        existing_meta.append(summary)
        _THREAD_METADATA[thread_key] = existing_meta

        excerpts = _THREAD_DOC_EXCERPTS.setdefault(thread_key, {})
        excerpts[display_name] = _pick_overview_chunks(chunks, display_name)

        return summary
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


def clear_thread_documents(thread_id: str) -> None:
    key = str(thread_id)
    _THREAD_VECTOR_STORES.pop(key, None)
    _THREAD_METADATA.pop(key, None)
    _THREAD_DOC_EXCERPTS.pop(key, None)


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_VECTOR_STORES


def thread_documents_list(thread_id: str) -> List[dict]:
    return list(_THREAD_METADATA.get(str(thread_id), []))


def thread_document_metadata(thread_id: str) -> dict:
    """Backward-compatible helper returning the latest document metadata dict."""
    docs = _THREAD_METADATA.get(str(thread_id), [])
    return docs[-1] if docs else {}


# -------------------
# 3. Safe AST Calculator
# -------------------
_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_ALLOWED_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "min": min,
    "max": max,
}
_ALLOWED_CONSTS = {"pi": math.pi, "e": math.e}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
        return _ALLOWED_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_safe_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent is too large.")
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _ALLOWED_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unsupported function '{node.func.id}'.")
        args = [_safe_eval_node(a) for a in node.args]
        return float(fn(*args))
    raise ValueError("Unsupported mathematical expression.")


# -------------------
# 4. Tools
# -------------------
_ddg_search = DuckDuckGoSearchRun(region="us-en")


@tool
def web_search(query: str) -> dict:
    """
    Search the live web using DuckDuckGo for recent news, facts, documentation,
    or real-world information.
    """
    try:
        output = _ddg_search.invoke(query)
        return {"query": query, "results": output}
    except Exception as exc:
        return {"query": query, "error": f"Web search failed: {exc}"}


@tool
def calculator(
    expression: Optional[str] = None,
    first_num: Optional[float] = None,
    second_num: Optional[float] = None,
    operation: Optional[str] = None,
) -> dict:
    """
    Evaluate a mathematical expression safely (e.g. '(4850 * 0.15) + sqrt(144)',
    '2**10', 'round(pi * 5**2, 2)') OR perform a basic operation using
    first_num, second_num, and operation ('add', 'sub', 'mul', 'div').
    """
    try:
        if expression:
            cleaned = expression.replace("^", "**").strip()
            tree = ast.parse(cleaned, mode="eval")
            result = _safe_eval_node(tree.body)
            if math.isfinite(result) and result.is_integer():
                result_out: int | float = int(result)
            else:
                result_out = round(result, 10)
            return {"expression": expression, "result": result_out}

        if first_num is not None and second_num is not None and operation:
            ops = {
                "add": lambda a, b: a + b,
                "sub": lambda a, b: a - b,
                "mul": lambda a, b: a * b,
                "div": lambda a, b: a / b,
            }
            if operation == "div" and second_num == 0:
                return {"error": "Division by zero is not allowed."}
            if operation not in ops:
                return {"error": f"Unsupported operation '{operation}'."}
            return {
                "first_num": first_num,
                "second_num": second_num,
                "operation": operation,
                "result": ops[operation](first_num, second_num),
            }

        return {"error": "Provide either `expression` or (first_num, second_num, operation)."}
    except Exception as exc:
        return {"error": str(exc)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock quote for a ticker symbol (e.g. 'AAPL', 'TSLA', 'MSFT')
    using Alpha Vantage.
    """
    api_key = _get_secret("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return {
            "error": "Set ALPHA_VANTAGE_API_KEY in .env or Streamlit Cloud Secrets to use stock lookup."
        }
    ticker = symbol.strip().upper()
    try:
        r = requests.get(
            "https://www.alphavantage.co/query",
            params={"function": "GLOBAL_QUOTE", "symbol": ticker, "apikey": api_key},
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
        quote = data.get("Global Quote") or {}
        if not quote:
            return {"symbol": ticker, "raw": data, "error": f"No quote data returned for '{ticker}'."}
        return {
            "symbol": quote.get("01. symbol", ticker),
            "price": quote.get("05. price"),
            "open": quote.get("02. open"),
            "high": quote.get("03. high"),
            "low": quote.get("04. low"),
            "volume": quote.get("06. volume"),
            "latest_trading_day": quote.get("07. latest trading day"),
            "change": quote.get("09. change"),
            "change_percent": quote.get("10. change percent"),
        }
    except requests.RequestException as exc:
        return {"error": f"Failed to fetch stock price for '{ticker}': {exc}"}


@tool
def get_current_datetime() -> dict:
    """Get the current local date, time, and day of the week."""
    now = datetime.now().astimezone()
    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": now.strftime("%A"),
        "timezone": str(now.tzinfo),
        "formatted": now.strftime("%A, %B %d, %Y at %I:%M %p %Z"),
    }


@tool
def rag_tool(query: str, config: RunnableConfig, thread_id: Optional[str] = None) -> dict:
    """
    Search the uploaded PDF document(s) for this chat thread and return relevant
    excerpts with filename and page citations.
    """
    cfg_thread = None
    if config and isinstance(config, dict):
        cfg_thread = config.get("configurable", {}).get("thread_id")
    active_thread = str(cfg_thread or thread_id or "")

    store = _get_vector_store(active_thread)
    if store is None:
        return {
            "error": "No PDF document is indexed for this chat yet. Ask the user to upload a PDF.",
            "query": query,
            "citations": [],
        }

    results = store.similarity_search_with_score(query, k=5)
    citations = []
    context = []
    for doc, score in results:
        source_file = doc.metadata.get("source_file") or doc.metadata.get("source") or "PDF"
        page = doc.metadata.get("page")
        page_num = (int(page) + 1) if isinstance(page, int) else None
        context.append(doc.page_content)
        citations.append(
            {
                "source_file": source_file,
                "page": page_num,
                "distance": round(float(score), 4),
                "excerpt": doc.page_content[:260].replace("\n", " ").strip(),
            }
        )

    return {
        "query": query,
        "context": context,
        "citations": citations,
        "source_files": [m["filename"] for m in _THREAD_METADATA.get(active_thread, [])],
    }


@tool
def summarize_document(config: RunnableConfig, thread_id: Optional[str] = None) -> dict:
    """
    Retrieve evenly distributed overview excerpts across the entire uploaded PDF(s)
    in this chat thread. Use this when the user asks to summarize, overview, or list
    key topics of their uploaded document(s).
    """
    cfg_thread = None
    if config and isinstance(config, dict):
        cfg_thread = config.get("configurable", {}).get("thread_id")
    active_thread = str(cfg_thread or thread_id or "")

    excerpts_map = _THREAD_DOC_EXCERPTS.get(active_thread)
    if not excerpts_map:
        return {
            "error": "No PDF document is indexed for this chat yet. Ask the user to upload a PDF.",
            "documents": [],
        }

    return {
        "documents": [
            {
                "filename": name,
                "excerpts": items,
            }
            for name, items in excerpts_map.items()
        ],
        "metadata": _THREAD_METADATA.get(active_thread, []),
    }


tools = [
    rag_tool,
    summarize_document,
    web_search,
    get_stock_price,
    calculator,
    get_current_datetime,
]


# -------------------
# 5. LangGraph State & Nodes
# -------------------
class ChatState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: str
    summary: str
    summary_count: int


def _classify_intent(text: str, has_doc: bool) -> str:
    low = text.lower().strip()
    if re.search(
        r"\b(who are you|what are you|what is your name|what's your name|your name|"
        r"who made you|who built you|who created you|are you chatgpt|are you openai|"
        r"introduce yourself)\b",
        low,
    ):
        return "identity"
    if has_doc and re.search(
        r"\b(summariz\w*|summary|overview|key points|tl;?dr|main topics|outline)\b",
        low,
    ):
        return "summary"
    if has_doc and re.search(
        r"\b(pdf|document|doc|file|paper|notes|chapter|page|report|resume|upload|according to|from the)\b",
        low,
    ):
        return "rag"
    if re.search(r"\b(stock|share price|ticker|market|nasdaq|nyse|aapl|tsla|msft|nvda|googl)\b", low):
        return "finance"
    if re.search(r"\b(calculate|compute|solve|sqrt|percent|percentage|\d+\s*[\+\-\*/\^]\s*\d+)\b", low):
        return "math"
    if re.search(r"\b(today|current time|current date|what day is|what time is|what date is)\b", low):
        return "datetime"
    if re.search(r"\b(latest|news|search|current|recent|2025|2026|weather|who won|price of)\b", low):
        return "web_search"
    return "general"


def router_node(state: ChatState, config: RunnableConfig):
    """Classify the latest user request so the agent gets tailored context & tool hints."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")
    has_doc = thread_has_document(str(thread_id)) if thread_id else False

    last_user_text = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            last_user_text = str(msg.content)
            break

    intent = _classify_intent(last_user_text, has_doc)
    return {"intent": intent}


def should_summarize(state: ChatState) -> str:
    """Trigger memory compaction when a conversation grows long."""
    msgs = state.get("messages", [])
    already = state.get("summary_count", 0) or 0
    if len(msgs) >= 20 and (len(msgs) - already) >= 16:
        return "summarize"
    return "agent"


def summarize_node(state: ChatState, config: RunnableConfig):
    """Condense older messages into state['summary'] without polluting visible chat."""
    msgs = state.get("messages", [])
    keep_recent = 8
    to_summarize = msgs[:-keep_recent]
    if not to_summarize:
        return {}

    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    model_name = configurable.get("model_name", DEFAULT_MODEL)

    existing_summary = state.get("summary", "") or ""
    transcript = []
    for m in to_summarize[-24:]:
        role = "User" if isinstance(m, HumanMessage) else ("Saarthi AI" if isinstance(m, AIMessage) else "Tool")
        content = str(m.content).strip()
        if content:
            transcript.append(f"{role}: {content[:350]}")

    prompt = (
        "Maintain a concise factual memory summary (max 6 bullet points) of this conversation "
        "for Saarthi AI. Preserve user preferences, names, facts, and document topics.\n\n"
        f"Previous summary:\n{existing_summary or 'None'}\n\n"
        "New conversation lines:\n" + "\n".join(transcript)
    )
    try:
        llm = get_llm(model_name=model_name, temperature=0.0)
        res = llm.invoke([HumanMessage(content=prompt)])
        return {"summary": str(res.content).strip(), "summary_count": len(to_summarize)}
    except Exception:
        return {}


_INTENT_HINTS = {
    "identity": (
        "The user is greeting you or asking who you are. Reply warmly as Saarthi AI, "
        "your assistant. Mention briefly how you can help (PDF analysis, web research, "
        "live stock quotes, calculations, and everyday Q&A). Never mention ChatGPT, OpenAI, "
        "Groq, or any underlying model name."
    ),
    "summary": (
        "The user wants a summary or overview of uploaded PDF(s). Call `summarize_document` "
        "first, then present a structured, easy-to-scan summary with bullet points and key takeaways."
    ),
    "rag": (
        "The user appears to be asking about uploaded PDF(s). Prefer calling `rag_tool` "
        "and cite the filename and page numbers from its response."
    ),
    "finance": (
        "The user is asking about stocks or markets. Use `get_stock_price` for ticker quotes "
        "and `web_search` if they want news or analysis."
    ),
    "math": "Use the `calculator` tool for exact numerical computation.",
    "datetime": "Call `get_current_datetime` to report the accurate local date and time.",
    "web_search": "Use `web_search` for up-to-date information and summarize cleanly.",
}


def _build_system_message(
    thread_id: Optional[str],
    intent: str,
    summary: str,
    custom_instructions: str,
) -> SystemMessage:
    docs = thread_documents_list(str(thread_id)) if thread_id else []
    if docs:
        doc_lines = "\n".join(
            f"- `{d['filename']}` ({d['documents']} pages, {d['chunks']} chunks)" for d in docs
        )
        doc_block = f"Indexed PDFs for this conversation:\n{doc_lines}"
    else:
        doc_block = "No PDFs are currently uploaded in this conversation."

    today = datetime.now().strftime("%A, %B %d, %Y")
    parts = [
        f"You are **{APP_NAME}**, an intelligent, articulate, and helpful personal assistant.",
        "STRICT IDENTITY RULE: Whenever greeted or asked who you are, who built you, or what model "
        "you are, always respond naturally as **Saarthi AI**, your assistant. "
        "**NEVER** claim to be ChatGPT, OpenAI, GPT, Groq, Qwen, or any other AI brand or company. "
        "Do not say 'I am a large language model developed by OpenAI'.",
        f"Today's date is {today}.",
        "STYLE: Give clear, well-structured Markdown answers (headings, concise bullet points, "
        "tables, and syntax-highlighted code blocks when helpful). Be direct, accurate, and friendly.",
        doc_block,
    ]
    if intent in _INTENT_HINTS:
        parts.append(f"CONTEXT HINT: {_INTENT_HINTS[intent]}")
    if summary:
        parts.append(f"CONVERSATION MEMORY SUMMARY (older turns):\n{summary}")
    if custom_instructions.strip():
        parts.append(f"USER CUSTOM INSTRUCTIONS:\n{custom_instructions.strip()}")
    return SystemMessage(content="\n\n".join(parts))


def saarthi_agent_node(state: ChatState, config: RunnableConfig):
    """Main reasoning node that invokes the configured Groq LLM with optional tools."""
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    thread_id = configurable.get("thread_id")
    model_name = configurable.get("model_name", DEFAULT_MODEL)
    temperature = configurable.get("temperature", 0.2)
    use_tools = configurable.get("use_tools", True)
    custom_instructions = configurable.get("custom_instructions", "") or ""

    intent = state.get("intent", "general")
    summary = state.get("summary", "") or ""

    system_msg = _build_system_message(thread_id, intent, summary, custom_instructions)
    history = list(state.get("messages", []))
    if summary and len(history) > 14:
        history = history[-14:]

    llm = get_llm(model_name=model_name, temperature=temperature)
    runnable = llm.bind_tools(tools) if (use_tools and intent != "identity") else llm
    response = runnable.invoke([system_msg, *history], config=config)
    return {"messages": [response]}


tool_node = ToolNode(tools)

# -------------------
# 6. Checkpointer & Compiled Graph
# -------------------
conn = sqlite3.connect(database=_DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("router", router_node)
graph.add_node("summarize", summarize_node)
graph.add_node("saarthi_agent", saarthi_agent_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "router")
graph.add_conditional_edges(
    "router",
    should_summarize,
    {"summarize": "summarize", "agent": "saarthi_agent"},
)
graph.add_edge("summarize", "saarthi_agent")
graph.add_conditional_edges(
    "saarthi_agent",
    tools_condition,
    {"tools": "tools", END: END},
)
graph.add_edge("tools", "saarthi_agent")

chatbot = graph.compile(checkpointer=checkpointer)


# -------------------
# 7. Thread & Diagnostics Helpers
# -------------------
def get_graph_mermaid() -> str:
    try:
        return chatbot.get_graph().draw_mermaid()
    except Exception:
        return (
            "flowchart LR\n"
            "  START --> router\n"
            "  router -->|long thread| summarize\n"
            "  router --> saarthi_agent\n"
            "  summarize --> saarthi_agent\n"
            "  saarthi_agent -->|tool call| tools\n"
            "  tools --> saarthi_agent\n"
            "  saarthi_agent --> END"
        )


def retrieve_all_threads() -> List[str]:
    """Return unique thread IDs ordered from most recently updated to oldest."""
    latest_by_thread: Dict[str, str] = {}
    with _DB_LOCK:
        for checkpoint in checkpointer.list(None):
            tid = str(checkpoint.config["configurable"]["thread_id"])
            ts = str(checkpoint.checkpoint.get("ts") or "")
            if tid not in latest_by_thread or ts > latest_by_thread[tid]:
                latest_by_thread[tid] = ts
    return [
        tid
        for tid, _ in sorted(
            latest_by_thread.items(), key=lambda item: item[1], reverse=True
        )
    ]


def get_thread_title(thread_id: str, max_len: int = 38) -> str:
    """Derive a human-readable sidebar title from the first user message."""
    try:
        state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
        for msg in state.values.get("messages", []):
            if isinstance(msg, HumanMessage):
                text = " ".join(str(msg.content).split()).strip()
                if text:
                    return text if len(text) <= max_len else text[: max_len - 1].rstrip() + "…"
    except Exception:
        pass
    return "New conversation"


def get_thread_summary(thread_id: str) -> str:
    try:
        state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
        return str(state.values.get("summary") or "")
    except Exception:
        return ""


def delete_thread(thread_id: str) -> None:
    """Delete a conversation's SQLite checkpoints and any indexed documents."""
    tid = str(thread_id)
    with _DB_LOCK:
        cur = conn.cursor()
        for table in ("checkpoints", "writes"):
            try:
                cur.execute(f"DELETE FROM {table} WHERE thread_id = ?", (tid,))
            except sqlite3.Error:
                pass
        conn.commit()
    clear_thread_documents(tid)


def sanitize_identity_reply(text: str) -> str:
    """Safety net ensuring accidental model self-references stay aligned with Saarthi AI."""
    if not text:
        return text
    patterns = [
        (
            r"(?i)\bi(?:['’]m| am)\s+chatgpt\b[^.!\n]*(?:openai)?[^.!\n]*[.!]?",
            "I am Saarthi AI, your assistant.",
        ),
        (
            r"(?i)\bdeveloped\s+by\s+openai\b",
            "designed to assist you as Saarthi AI",
        ),
        (
            r"(?i)\bcreated\s+by\s+openai\b",
            "designed to assist you as Saarthi AI",
        ),
    ]
    cleaned = text
    for pat, repl in patterns:
        cleaned = re.sub(pat, repl, cleaned)
    return cleaned
