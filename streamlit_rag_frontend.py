import json
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import streamlit as st

from langraph_rag_backend import (
    APP_NAME,
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    chatbot,
    clear_thread_documents,
    delete_thread,
    get_embedding_mode,
    get_graph_mermaid,
    get_thread_summary,
    get_thread_title,
    ingest_pdf,
    is_api_key_configured,
    retrieve_all_threads,
    sanitize_identity_reply,
    thread_documents_list,
)

# =========================== Page Config ===========================
st.set_page_config(
    page_title=APP_NAME,
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================== Modern UI Styles ===========================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Main canvas subtle ambient gradient */
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(900px 420px at 15% -5%, rgba(124, 92, 255, 0.14), transparent 60%),
        radial-gradient(760px 380px at 85% 0%, rgba(6, 182, 212, 0.10), transparent 58%),
        #0B0F1A;
}

/* Keep top bar clean and translucent */
[data-testid="stHeader"] {
    background: rgba(11, 15, 26, 0.72);
    backdrop-filter: blur(12px);
}

/* Centered comfortable reading width */
.block-container {
    max-width: 920px;
    padding-top: 2.2rem;
    padding-bottom: 5rem;
}

/* Hide Streamlit footer & menu clutter */
#MainMenu, footer {
    visibility: hidden;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1424 0%, #0A0E19 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

.saarthi-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 2px 14px 2px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    margin-bottom: 14px;
}

.saarthi-logo {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    background: linear-gradient(135deg, #7C5CFF 0%, #06B6D4 100%);
    box-shadow: 0 8px 24px rgba(124, 92, 255, 0.32);
    flex-shrink: 0;
}

.saarthi-brand-title {
    font-size: 1.18rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    line-height: 1.15;
}

.saarthi-brand-sub {
    font-size: 0.73rem;
    color: #94A3B8;
    font-weight: 500;
}

/* Top context pills */
.status-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 18px;
}

.pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.16);
    color: #CBD5E1;
}

.pill-accent {
    background: rgba(124, 92, 255, 0.14);
    border-color: rgba(124, 92, 255, 0.35);
    color: #DDD6FE;
}

.pill-cyan {
    background: rgba(6, 182, 212, 0.12);
    border-color: rgba(6, 182, 212, 0.32);
    color: #A5F3FC;
}

/* Welcome hero */
.hero-wrap {
    text-align: center;
    padding: 2.2rem 1rem 1.4rem 1rem;
    margin-bottom: 0.8rem;
}

.hero-badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #C4B5FD;
    background: rgba(124, 92, 255, 0.13);
    border: 1px solid rgba(124, 92, 255, 0.32);
    margin-bottom: 14px;
}

.hero-title {
    font-size: clamp(2.1rem, 4.2vw, 3.1rem);
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.1;
    margin: 0 0 12px 0;
    background: linear-gradient(120deg, #FFFFFF 15%, #C4B5FD 55%, #67E8F9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    max-width: 600px;
    margin: 0 auto 20px auto;
    font-size: 1rem;
    line-height: 1.55;
    color: #94A3B8;
}

.cap-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    margin-bottom: 10px;
}

.cap-chip {
    padding: 6px 12px;
    border-radius: 10px;
    font-size: 0.78rem;
    font-weight: 500;
    color: #CBD5E1;
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(148, 163, 184, 0.14);
}

/* Doc chip in sidebar */
.doc-chip {
    padding: 8px 10px;
    border-radius: 10px;
    background: rgba(16, 185, 129, 0.09);
    border: 1px solid rgba(16, 185, 129, 0.25);
    margin-bottom: 6px;
    font-size: 0.78rem;
    color: #D1FAE5;
}

.doc-chip-meta {
    font-size: 0.7rem;
    color: #94A3B8;
    margin-top: 2px;
}

/* Citation card */
.cite-card {
    padding: 8px 11px;
    border-radius: 9px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(148, 163, 184, 0.14);
    margin-bottom: 6px;
    font-size: 0.8rem;
    color: #CBD5E1;
}

.cite-head {
    font-weight: 600;
    color: #A5F3FC;
    margin-bottom: 3px;
}

/* Chat message containers */
[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.65rem;
    border: 1px solid rgba(148, 163, 184, 0.10);
    background: rgba(255, 255, 255, 0.025);
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: rgba(124, 92, 255, 0.08);
    border-color: rgba(124, 92, 255, 0.22);
}

/* Modern button tweaks */
.stButton > button {
    border-radius: 10px;
    font-weight: 500;
    transition: all 0.18s ease;
    border: 1px solid rgba(148, 163, 184, 0.16);
}

.stButton > button:hover {
    border-color: rgba(124, 92, 255, 0.55);
    transform: translateY(-1px);
}

/* Chat input bar */
[data-testid="stChatInput"] {
    border-radius: 14px;
}

/* Setup card when API key is missing */
.setup-card {
    padding: 1.5rem 1.7rem;
    border-radius: 16px;
    background: rgba(239, 68, 68, 0.07);
    border: 1px solid rgba(239, 68, 68, 0.30);
    margin-top: 1rem;
}

.sidebar-section-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748B;
    margin: 12px 0 6px 2px;
}
</style>
""",
    unsafe_allow_html=True,
)


# =========================== Utilities ===========================
def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    tid = str(thread_id)
    if tid not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].insert(0, tid)


def reset_chat() -> None:
    tid = generate_thread_id()
    st.session_state["thread_id"] = tid
    add_thread(tid)
    st.session_state["message_history"] = []
    st.session_state["thread_titles"][tid] = "New conversation"


def _parse_tool_payload(raw_content) -> dict:
    if isinstance(raw_content, dict):
        return raw_content
    if isinstance(raw_content, str):
        try:
            parsed = json.loads(raw_content)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _format_tool_label(tool_name: str) -> str:
    labels = {
        "rag_tool": "Searching uploaded PDFs",
        "summarize_document": "Analyzing full document structure",
        "web_search": "Searching the web",
        "get_stock_price": "Fetching live stock quote",
        "calculator": "Computing exact math",
        "get_current_datetime": "Checking current date & time",
    }
    return labels.get(tool_name, f"Running `{tool_name}`")


def _extract_citations(tool_name: str, raw_content) -> list[dict]:
    if tool_name != "rag_tool":
        return []
    payload = _parse_tool_payload(raw_content)
    return list(payload.get("citations") or [])


def load_conversation(thread_id: str) -> list[dict]:
    """Reconstruct UI message history (including tool names & citations) from LangGraph state."""
    state = chatbot.get_state(config={"configurable": {"thread_id": str(thread_id)}})
    messages = state.values.get("messages", [])
    reconstructed: list[dict] = []
    pending_tools: list[str] = []
    pending_citations: list[dict] = []

    for msg in messages:
        if isinstance(msg, HumanMessage):
            pending_tools = []
            pending_citations = []
            reconstructed.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, ToolMessage):
            tname = getattr(msg, "name", "tool") or "tool"
            if tname not in pending_tools:
                pending_tools.append(tname)
            pending_citations.extend(_extract_citations(tname, msg.content))
        elif isinstance(msg, AIMessage):
            content = str(msg.content or "").strip()
            if content:
                reconstructed.append(
                    {
                        "role": "assistant",
                        "content": sanitize_identity_reply(content),
                        "tools": list(pending_tools),
                        "citations": list(pending_citations),
                    }
                )
                pending_tools = []
                pending_citations = []
    return reconstructed


def build_export_markdown(title: str, messages: list[dict]) -> str:
    lines = [f"# {APP_NAME} — {title}", ""]
    for msg in messages:
        speaker = "You" if msg["role"] == "user" else APP_NAME
        lines.append(f"### {speaker}")
        lines.append(msg.get("content", ""))
        if msg.get("tools"):
            lines.append(f"\n*Tools used:* {', '.join(msg['tools'])}")
        lines.append("")
    return "\n".join(lines)


def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    seen = set()
    unique_cites = []
    for c in citations:
        key = (c.get("source_file"), c.get("page"), c.get("excerpt", "")[:60])
        if key not in seen:
            seen.add(key)
            unique_cites.append(c)
    with st.expander(f"📄 Sources ({len(unique_cites)})", expanded=False):
        for c in unique_cites:
            page_txt = f" · Page {c['page']}" if c.get("page") else ""
            st.markdown(
                f"""<div class="cite-card">
                    <div class="cite-head">{c.get('source_file', 'PDF')}{page_txt}</div>
                    <div>{c.get('excerpt', '')}…</div>
                </div>""",
                unsafe_allow_html=True,
            )


def get_cached_title(thread_id: str) -> str:
    titles = st.session_state["thread_titles"]
    if thread_id not in titles:
        titles[thread_id] = get_thread_title(thread_id)
    return titles[thread_id]


# ======================= Session Initialization ===================
if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "pending_prompt" not in st.session_state:
    st.session_state["pending_prompt"] = None

if "model_name" not in st.session_state:
    st.session_state["model_name"] = DEFAULT_MODEL

if "temperature" not in st.session_state:
    st.session_state["temperature"] = 0.2

if "use_tools" not in st.session_state:
    st.session_state["use_tools"] = True

if "custom_instructions" not in st.session_state:
    st.session_state["custom_instructions"] = ""

add_thread(st.session_state["thread_id"])
thread_key = str(st.session_state["thread_id"])

# Sync current docs from backend
active_docs = thread_documents_list(thread_key)

# ============================ Sidebar ============================
with st.sidebar:
    st.markdown(
        f"""
        <div class="saarthi-brand">
            <div class="saarthi-logo">🧭</div>
            <div>
                <div class="saarthi-brand-title">{APP_NAME}</div>
                <div class="saarthi-brand-sub">LangGraph Multi-Tool Assistant</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("＋  New Chat", use_container_width=True, type="primary"):
        reset_chat()
        st.rerun()

    # Agent Studio Settings
    with st.expander("⚙️  Agent Studio", expanded=False):
        model_keys = list(AVAILABLE_MODELS.keys())
        current_idx = model_keys.index(st.session_state["model_name"]) if st.session_state["model_name"] in model_keys else 0
        st.session_state["model_name"] = st.selectbox(
            "Engine",
            options=model_keys,
            index=current_idx,
            format_func=lambda k: AVAILABLE_MODELS[k],
        )
        st.session_state["temperature"] = st.slider(
            "Creativity (Temperature)",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["temperature"]),
            step=0.05,
        )
        st.session_state["use_tools"] = st.toggle(
            "Enable Agent Tools",
            value=bool(st.session_state["use_tools"]),
            help="Allow Saarthi AI to use PDF RAG, web search, stock lookup, calculator, and clock.",
        )
        st.session_state["custom_instructions"] = st.text_area(
            "Custom Instructions",
            value=st.session_state["custom_instructions"],
            placeholder="e.g., Answer in concise bullet points with Python examples.",
            height=78,
        )

    # Knowledge Base (Multi-PDF RAG)
    st.markdown('<div class="sidebar-section-label">Knowledge Base (PDFs)</div>', unsafe_allow_html=True)
    uploaded_pdfs = st.file_uploader(
        "Upload PDF(s) for this chat",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded_pdfs:
        existing_names = {d["filename"] for d in active_docs}
        for pdf in uploaded_pdfs:
            if pdf.name not in existing_names:
                with st.status(f"Indexing `{pdf.name}`…", expanded=True) as status_box:
                    try:
                        summary = ingest_pdf(
                            pdf.getvalue(),
                            thread_id=thread_key,
                            filename=pdf.name,
                        )
                        status_box.update(
                            label=f"✅ Indexed `{pdf.name}` ({summary['documents']} pages)",
                            state="complete",
                            expanded=False,
                        )
                        active_docs = thread_documents_list(thread_key)
                    except Exception as exc:
                        status_box.update(label=f"❌ Failed `{pdf.name}`", state="error", expanded=True)
                        st.error(f"Could not index `{pdf.name}`: {exc}")

    if active_docs:
        for d in active_docs:
            st.markdown(
                f"""<div class="doc-chip">
                    📄 <strong>{d['filename']}</strong>
                    <div class="doc-chip-meta">{d['documents']} pages · {d['chunks']} chunks</div>
                </div>""",
                unsafe_allow_html=True,
            )
        if st.button("Clear PDFs", use_container_width=True, key="clear-pdfs-btn"):
            clear_thread_documents(thread_key)
            st.rerun()
    else:
        st.caption("No PDFs indexed in this chat yet.")

    st.caption(f"Embeddings: `{get_embedding_mode()}`")

    # Conversation History
    st.markdown('<div class="sidebar-section-label">Conversations</div>', unsafe_allow_html=True)
    search_query = st.text_input(
        "Search conversations",
        placeholder="🔍 Filter chats…",
        label_visibility="collapsed",
    ).strip().lower()

    selected_thread = None
    deleted_thread = None
    threads = list(st.session_state["chat_threads"])
    shown_count = 0
    for tid in threads:
        title = get_cached_title(tid)
        if search_query and search_query not in title.lower():
            continue
        shown_count += 1
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        with c1:
            is_active = tid == thread_key
            if st.button(
                f"{'● ' if is_active else ''}{title}",
                key=f"side-thread-{tid}",
                use_container_width=True,
                type="secondary",
            ):
                selected_thread = tid
        with c2:
            if st.button("✕", key=f"del-thread-{tid}", help="Delete conversation"):
                deleted_thread = tid

    if shown_count == 0:
        st.caption("No matching conversations.")

    # Handle thread switch / delete
    if deleted_thread:
        delete_thread(deleted_thread)
        st.session_state["chat_threads"] = [t for t in st.session_state["chat_threads"] if t != deleted_thread]
        st.session_state["thread_titles"].pop(deleted_thread, None)
        if deleted_thread == thread_key:
            reset_chat()
        st.rerun()

    if selected_thread and selected_thread != thread_key:
        st.session_state["thread_id"] = selected_thread
        st.session_state["message_history"] = load_conversation(selected_thread)
        st.rerun()

    # Utilities & Graph Inspector
    with st.expander("🧠  Memory, Export & Graph", expanded=False):
        if st.session_state["message_history"]:
            export_md = build_export_markdown(
                get_cached_title(thread_key), st.session_state["message_history"]
            )
            st.download_button(
                "⬇ Export Chat (.md)",
                data=export_md,
                file_name=f"saarthi-chat-{thread_key[:8]}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        summary_text = get_thread_summary(thread_key)
        if summary_text:
            st.markdown("**Active Memory Summary**")
            st.caption(summary_text)
        else:
            st.caption("Memory auto-compacts after 20+ messages.")
        st.markdown("**LangGraph Flow**")
        st.code(get_graph_mermaid(), language="mermaid")


# ============================ Main Layout ========================
# Status strip
model_label = AVAILABLE_MODELS.get(st.session_state["model_name"], st.session_state["model_name"])
tools_badge = "Tools ON" if st.session_state["use_tools"] else "Direct Chat"
doc_badge = f"{len(active_docs)} PDF{'s' if len(active_docs) != 1 else ''}" if active_docs else "No PDFs"
msg_count = len(st.session_state["message_history"])

st.markdown(
    f"""
    <div class="status-strip">
        <span class="pill pill-accent">🧭 {APP_NAME}</span>
        <span class="pill">⚡ {model_label}</span>
        <span class="pill pill-cyan">🛠 {tools_badge}</span>
        <span class="pill">📄 {doc_badge}</span>
        <span class="pill">💬 {msg_count} msg{'s' if msg_count != 1 else ''}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Friendly API key check (prevents redacted Streamlit Cloud traceback)
if not is_api_key_configured():
    st.markdown(
        f"""
        <div class="setup-card">
            <h3 style="margin-top:0;color:#FCA5A5;">🔑 API Key Required</h3>
            <p style="color:#E2E8F0;margin-bottom:0.6rem;">
                <strong>{APP_NAME}</strong> needs <code>GROQ_API_KEY</code> to start responding.
                Add it to your local <code>.env</code> file, or on <strong>Streamlit Cloud</strong> open
                <em>Manage app → Settings → Secrets</em> and paste:
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.code(
        'GROQ_API_KEY = "gsk_your_actual_groq_api_key"\nALPHA_VANTAGE_API_KEY = "your_alpha_vantage_key"',
        language="toml",
    )
    st.stop()

# Empty-state Hero & Quick Prompts
if not st.session_state["message_history"]:
    st.markdown(
        f"""
        <div class="hero-wrap">
            <div class="hero-badge">Powered by LangGraph · Persistent Memory</div>
            <h1 class="hero-title">Meet {APP_NAME}</h1>
            <p class="hero-subtitle">
                Your intelligent assistant for analyzing PDFs, researching the live web,
                tracking markets, solving math, and having focused conversations.
            </p>
            <div class="cap-row">
                <span class="cap-chip">📄 Multi-PDF RAG</span>
                <span class="cap-chip">🌐 Live Web Search</span>
                <span class="cap-chip">📈 Stock Quotes</span>
                <span class="cap-chip">🧮 Safe AST Math</span>
                <span class="cap-chip">🧠 Auto Memory</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if active_docs:
        prompts = [
            ("📑 Summarize PDF", "Give me a clear, structured summary with key takeaways from the uploaded PDF."),
            ("🔎 Find Key Facts", "What are the most important concepts, figures, or conclusions in the uploaded PDF?"),
            ("❓ Study Questions", "Create 5 insightful quiz questions with answers based on my uploaded PDF."),
            ("🧭 About Saarthi AI", "Who are you and how can you help me?"),
        ]
    else:
        prompts = [
            ("🧭 Introduce Yourself", "Who are you and what can you help me with?"),
            ("📈 Live Stock Check", "Check the latest stock price of AAPL and summarize its daily move."),
            ("🌐 Latest AI News", "Search the web for the top AI developments happening recently."),
            ("🧮 Smart Calculation", "Calculate (4850 * 1.18) + sqrt(144) and show a quick breakdown."),
        ]

    col1, col2 = st.columns(2)
    for idx, (label, text) in enumerate(prompts):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            if st.button(f"{label}\n\n{text}", key=f"starter-{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = text
                st.rerun()

# Render existing conversation history
for message in st.session_state["message_history"]:
    avatar = "🧑‍💻" if message["role"] == "user" else "🧭"
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "assistant" and message.get("tools"):
            st.caption("🛠 Tools used: " + " · ".join(f"`{t}`" for t in message["tools"]))
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("citations"):
            render_citations(message["citations"])

# Chat Input (either typed or clicked starter card)
typed_input = st.chat_input(
    f"Message {APP_NAME} — ask anything, search the web, or query your PDFs…"
)
user_input = typed_input or st.session_state.pop("pending_prompt", None)

if user_input:
    # Auto-title thread on first user message
    if not st.session_state["message_history"]:
        clean_title = " ".join(user_input.split()).strip()
        st.session_state["thread_titles"][thread_key] = (
            clean_title if len(clean_title) <= 38 else clean_title[:37].rstrip() + "…"
        )

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {
            "thread_id": thread_key,
            "model_name": st.session_state["model_name"],
            "temperature": st.session_state["temperature"],
            "use_tools": st.session_state["use_tools"],
            "custom_instructions": st.session_state["custom_instructions"],
        },
        "metadata": {"thread_id": thread_key, "app": APP_NAME},
        "run_name": "saarthi_chat_turn",
    }

    with st.chat_message("assistant", avatar="🧭"):
        status_holder = {"box": None}
        used_tools: list[str] = []
        collected_citations: list[dict] = []

        def ai_only_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                node_name = metadata.get("langgraph_node") if isinstance(metadata, dict) else None

                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool") or "tool"
                    if tool_name not in used_tools:
                        used_tools.append(tool_name)
                    collected_citations.extend(_extract_citations(tool_name, message_chunk.content))
                    label = f"🔧 {_format_tool_label(tool_name)}…"
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(label, expanded=True)
                        status_holder["box"].write(f"Called `{tool_name}`")
                    else:
                        status_holder["box"].update(label=label, state="running", expanded=True)
                        status_holder["box"].write(f"Called `{tool_name}`")

                # Stream ONLY the main agent node's visible tokens (never summarize_node)
                if (
                    node_name == "saarthi_agent"
                    and isinstance(message_chunk, AIMessage)
                    and message_chunk.content
                ):
                    yield str(message_chunk.content)

        try:
            raw_reply = st.write_stream(ai_only_stream())
            ai_message = sanitize_identity_reply(str(raw_reply or ""))
            if status_holder["box"] is not None:
                n = len(used_tools)
                status_holder["box"].update(
                    label=f"✅ Completed using {n} tool{'s' if n != 1 else ''}: {', '.join(used_tools)}",
                    state="complete",
                    expanded=False,
                )
            if collected_citations:
                render_citations(collected_citations)

            st.session_state["message_history"].append(
                {
                    "role": "assistant",
                    "content": ai_message,
                    "tools": used_tools,
                    "citations": collected_citations,
                }
            )
            # Keep current thread at top of sidebar
            if thread_key in st.session_state["chat_threads"]:
                st.session_state["chat_threads"].remove(thread_key)
                st.session_state["chat_threads"].insert(0, thread_key)
        except Exception as exc:
            if status_holder["box"] is not None:
                status_holder["box"].update(label="⚠️ Execution interrupted", state="error", expanded=True)
            st.error(f"{APP_NAME} encountered an issue while responding: {exc}")
