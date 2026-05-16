import streamlit as st
import tempfile
import os
import time
from pathlib import Path
from datetime import datetime

from analyzer import process_files, is_supported, SUPPORTED_EXTENSIONS, read_file, extract_structure
from rag_engine import RAGEngine

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CodeSage",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
code, pre, .stCode { font-family: 'JetBrains Mono', monospace !important; }

[data-testid="metric-container"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 16px 20px;
}
[data-testid="metric-container"] label {
    color: #94a3b8 !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-size: 1.6rem !important;
    font-weight: 700;
}

[data-testid="stSidebar"] {
    background: #0f172a !important;
    border-right: 1px solid #1e293b;
}
[data-testid="stSidebar"] .stButton button {
    width: 100%;
    background: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 8px;
    font-size: 0.875rem;
    margin-bottom: 4px;
    transition: all 0.2s;
}
[data-testid="stSidebar"] .stButton button:hover {
    background: #334155;
    border-color: #38bdf8;
    color: #38bdf8;
}

.stButton button[kind="primary"] {
    background: #0ea5e9 !important;
    color: #0f172a !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}

.chat-user {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px 12px 4px 12px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #e2e8f0;
    font-size: 0.9rem;
    max-width: 85%;
    margin-left: auto;
}
.chat-assistant {
    background: #0c1a2e;
    border: 1px solid #1e3a5f;
    border-left: 3px solid #38bdf8;
    border-radius: 4px 12px 12px 12px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #e2e8f0;
    font-size: 0.9rem;
    max-width: 92%;
}
.chat-meta {
    color: #475569;
    font-size: 0.72rem;
    margin-top: 4px;
    font-family: 'JetBrains Mono', monospace;
}

.section-header {
    color: #94a3b8;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid #1e293b;
}

.badge-green { background:#064e3b; color:#34d399; border-radius:20px; padding:3px 10px; font-size:0.75rem; font-weight:600; }
.badge-blue  { background:#0c2340; color:#38bdf8; border-radius:20px; padding:3px 10px; font-size:0.75rem; font-weight:600; }
.badge-gray  { background:#1e293b; color:#64748b; border-radius:20px; padding:3px 10px; font-size:0.75rem; font-weight:600; }

.file-tag {
    display: inline-block;
    background: #1e3a5f;
    color: #7dd3fc;
    border-radius: 6px;
    padding: 2px 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    margin: 2px;
}

.footer {
    text-align: center;
    color: #334155;
    font-size: 0.75rem;
    padding: 20px 0 8px;
    border-top: 1px solid #1e293b;
    margin-top: 40px;
}

hr { border-color: #1e293b !important; }

[data-testid="stExpander"] {
    background: #1e293b;
    border: 1px solid #334155 !important;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ── Language map ──────────────────────────────────────────────────────────────
LANG_MAP = {
    ".py": ("Python", "python"),
    ".js": ("JavaScript", "javascript"),
    ".ts": ("TypeScript", "typescript"),
    ".java": ("Java", "java"),
    ".cpp": ("C++", "cpp"),
    ".c": ("C", "c"),
    ".go": ("Go", "go"),
    ".rs": ("Rust", "rust"),
}

QUICK_PROMPTS = {
    "🐛 Find Bugs": "Find all potential bugs and errors in the uploaded code.",
    "📖 Explain Code": "Explain what this code does, its purpose and main logic.",
    "✨ Suggest Improvements": "Suggest concrete improvements for this code.",
    "📝 Generate Docs": "Generate documentation for all functions and classes in this code.",
    "🔍 Security Review": "Review the code for security vulnerabilities and risks.",
    "⚡ Performance Tips": "Identify performance bottlenecks and suggest optimizations.",
}

# ── Session state init ────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "rag": RAGEngine(),
        "structures": [],
        "chunks": [],
        "chat_history": [],
        "indexed": False,
        "total_chunks": 0,
        "file_sources": {},
        "preview_file": None,
        "last_retrieved": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ── Helpers ───────────────────────────────────────────────────────────────────
def lang_info(filename):
    ext = Path(filename).suffix.lower()
    return LANG_MAP.get(ext, ("Text", "text"))

def status_badge(indexed):
    if indexed:
        return '<span class="badge-green">● Indexed</span>'
    return '<span class="badge-gray">○ No Index</span>'

def render_chat_history():
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-user">💬 {msg["content"]}'
                f'<div class="chat-meta">{msg["timestamp"]}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            content = msg["content"].replace("\n", "<br>")
            st.markdown(
                f'<div class="chat-assistant">{content}'
                f'<div class="chat-meta">🔮 CodeSage · {msg["timestamp"]}</div></div>',
                unsafe_allow_html=True,
            )

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔮 CodeSage")
    st.markdown('<p style="color:#475569;font-size:0.8rem">AI Code Analysis · RAG + LLM</p>', unsafe_allow_html=True)
    st.divider()

    st.markdown('<div class="section-header">Status</div>', unsafe_allow_html=True)
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown(status_badge(st.session_state.indexed), unsafe_allow_html=True)
    with col_s2:
        files_count = len(st.session_state.structures)
        badge_cls = "badge-blue" if files_count else "badge-gray"
        st.markdown(f'<span class="{badge_cls}">{files_count} file{"s" if files_count != 1 else ""}</span>', unsafe_allow_html=True)

    st.markdown(
        f'<p style="color:#475569;font-size:0.78rem;margin-top:8px">{st.session_state.total_chunks} chunks indexed</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown('<div class="section-header">Quick Actions</div>', unsafe_allow_html=True)
    for label, prompt in QUICK_PROMPTS.items():
        if st.button(label, key=f"qa_{label}", disabled=not st.session_state.indexed):
            st.session_state["_pending_prompt"] = prompt

    st.divider()

    if st.session_state.structures:
        st.markdown('<div class="section-header">Loaded Files</div>', unsafe_allow_html=True)
        for s in st.session_state.structures:
            lang_name, _ = lang_info(s["filename"])
            if st.button(f"📄 {s['filename']}", key=f"prev_{s['filename']}"):
                st.session_state.preview_file = s["filename"]
            st.markdown(
                f'<p style="color:#475569;font-size:0.72rem;margin:-8px 0 6px 4px">'
                f'{lang_name} · {s["lines"]} lines</p>',
                unsafe_allow_html=True,
            )
        st.divider()

    if st.button("🗑️ Clear & Reset", key="reset_btn"):
        st.session_state.rag.reset()
        for key in ["structures", "chunks", "chat_history", "last_retrieved", "file_sources"]:
            st.session_state[key] = [] if key != "file_sources" else {}
        st.session_state.indexed = False
        st.session_state.total_chunks = 0
        st.session_state.preview_file = None
        st.success("Session cleared.")
        st.rerun()

    st.divider()
    st.markdown('<p style="color:#1e3a5f;font-size:0.72rem">Model: codellama · FAISS · MiniLM</p>', unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:8px 0 24px">
  <h1 style="margin:0;color:#38bdf8;font-size:2rem;font-weight:700;letter-spacing:-0.5px">🔮 CodeSage</h1>
  <p style="margin:4px 0 0;color:#475569;font-size:0.9rem">AI-powered source code analysis · NLP · RAG · LLM</p>
</div>
""", unsafe_allow_html=True)

# ── Metrics row ───────────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("Files Indexed", len(st.session_state.structures))
with m2:
    st.metric("Chunks in FAISS", st.session_state.total_chunks)
with m3:
    total_lines = sum(s["lines"] for s in st.session_state.structures)
    st.metric("Total Lines", total_lines)
with m4:
    turns = len([m for m in st.session_state.chat_history if m["role"] == "user"])
    st.metric("Chat Turns", turns)

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_upload, tab_preview, tab_chat, tab_chunks, tab_history = st.tabs([
    "📁 Upload & Index",
    "👁️ Code Preview",
    "💬 Chat Assistant",
    "🧩 Retrieved Chunks",
    "📋 Session History",
])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 1 — UPLOAD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_upload:
    col_up, col_meta = st.columns([1, 1], gap="large")

    with col_up:
        st.markdown('<div class="section-header">Upload Source Files</div>', unsafe_allow_html=True)
        st.markdown(
            f'<p style="color:#475569;font-size:0.82rem;margin-bottom:12px">'
            f'Supported: {", ".join(sorted(SUPPORTED_EXTENSIONS))}</p>',
            unsafe_allow_html=True,
        )

        uploaded = st.file_uploader(
            "Drag & drop files here or click to browse",
            type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
        )

        if uploaded:
            st.markdown(f'<span class="badge-blue">{len(uploaded)} file(s) selected</span>', unsafe_allow_html=True)
            st.markdown("")

        analyze_btn = st.button(
            "🚀 Analyze & Index Files",
            type="primary",
            disabled=not uploaded,
            use_container_width=True,
        )

        if analyze_btn and uploaded:
            tmp_dir = tempfile.mkdtemp()
            temp_paths = []

            for uf in uploaded:
                tmp_path = os.path.join(tmp_dir, uf.name)
                raw = uf.getbuffer()
                with open(tmp_path, "wb") as f:
                    f.write(raw)
                temp_paths.append(tmp_path)
                st.session_state.file_sources[uf.name] = raw.tobytes().decode("utf-8", errors="replace")

            supported = [p for p in temp_paths if is_supported(p)]
            skipped = len(temp_paths) - len(supported)

            if not supported:
                st.error("No supported files found in selection.")
            else:
                prog = st.progress(0, text="Parsing files…")
                time.sleep(0.2)
                prog.progress(25, text="Chunking code…")
                chunks, structures = process_files(supported)
                prog.progress(55, text="Generating embeddings…")
                n = st.session_state.rag.build_index(chunks)
                prog.progress(90, text="Building FAISS index…")
                time.sleep(0.2)
                prog.progress(100, text="Done.")

                st.session_state.structures = structures
                st.session_state.chunks = chunks
                st.session_state.indexed = True
                st.session_state.total_chunks = n
                if not st.session_state.preview_file and structures:
                    st.session_state.preview_file = structures[0]["filename"]

                time.sleep(0.3)
                prog.empty()
                msg = f"✅ Indexed **{n} chunks** from **{len(structures)} file(s)**."
                if skipped:
                    msg += f" ({skipped} unsupported file(s) skipped)"
                st.success(msg)
                st.rerun()

    with col_meta:
        st.markdown('<div class="section-header">File Metadata</div>', unsafe_allow_html=True)
        if st.session_state.structures:
            for s in st.session_state.structures:
                lang_name, _ = lang_info(s["filename"])
                with st.expander(f"📄 {s['filename']}", expanded=False):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown(f"**Language:** `{lang_name}`")
                        st.markdown(f"**Lines:** `{s['lines']}`")
                    with c2:
                        st.markdown(f"**Functions:** `{len(s['functions'])}`")
                        st.markdown(f"**Classes:** `{len(s['classes'])}`")

                    if s["classes"]:
                        st.markdown("**Classes detected:**")
                        st.markdown(
                            " ".join(f'<span class="file-tag">{c}</span>' for c in s["classes"]),
                            unsafe_allow_html=True,
                        )

                    if s["functions"]:
                        st.markdown("**Functions detected:**")
                        preview_fns = s["functions"][:10]
                        more = len(s["functions"]) - 10
                        tags = " ".join(f'<span class="file-tag">{fn}</span>' for fn in preview_fns)
                        if more > 0:
                            tags += f' <span class="badge-gray">+{more} more</span>'
                        st.markdown(tags, unsafe_allow_html=True)

                    if s["imports"]:
                        st.markdown("**Imports:**")
                        st.markdown(
                            " ".join(f'<span class="file-tag">{i}</span>' for i in s["imports"][:10]),
                            unsafe_allow_html=True,
                        )
        else:
            st.markdown('<p style="color:#475569;font-size:0.85rem">No files loaded yet.</p>', unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 2 — CODE PREVIEW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_preview:
    if not st.session_state.file_sources:
        st.markdown('<p style="color:#475569">Upload and index files first.</p>', unsafe_allow_html=True)
    else:
        file_names = list(st.session_state.file_sources.keys())
        default_idx = 0
        if st.session_state.preview_file in file_names:
            default_idx = file_names.index(st.session_state.preview_file)

        selected_file = st.selectbox("Select file to preview", options=file_names, index=default_idx)

        if selected_file:
            source = st.session_state.file_sources[selected_file]
            lang_name, syntax_lang = lang_info(selected_file)
            lines = source.splitlines()

            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                st.markdown(f'<span class="badge-blue">{lang_name}</span>', unsafe_allow_html=True)
            with ic2:
                st.markdown(f'<span class="badge-gray">{len(lines)} lines</span>', unsafe_allow_html=True)
            with ic3:
                st.markdown(f'<span class="badge-gray">{len(source)} chars</span>', unsafe_allow_html=True)

            st.markdown("")
            st.code(source, language=syntax_lang, line_numbers=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 3 — CHAT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_chat:
    col_chat, col_suggest = st.columns([2, 1], gap="large")

    with col_chat:
        st.markdown('<div class="section-header">Chat with your code</div>', unsafe_allow_html=True)

        chat_box = st.container(height=460)
        with chat_box:
            if not st.session_state.chat_history:
                st.markdown(
                    '<p style="color:#334155;text-align:center;margin-top:80px;font-size:0.9rem">'
                    '🔮 Ask anything about your code…</p>',
                    unsafe_allow_html=True,
                )
            else:
                render_chat_history()

        if not st.session_state.indexed:
            st.warning("⚠️ Index files first (Upload & Index tab) to start chatting.")
        else:
            inp_col, btn_col = st.columns([5, 1])
            with inp_col:
                user_input = st.text_input(
                    "Message",
                    placeholder="e.g. What does the main function do?",
                    label_visibility="collapsed",
                    key="chat_input",
                )
            with btn_col:
                send = st.button("Send ➤", type="primary", use_container_width=True)

            pending = st.session_state.pop("_pending_prompt", None)
            question = pending or (user_input.strip() if send and user_input.strip() else None)

            if question:
                ts = datetime.now().strftime("%H:%M:%S")
                st.session_state.chat_history.append({
                    "role": "user", "content": question, "timestamp": ts, "retrieved": [],
                })

                with st.spinner("🔍 Retrieving context…"):
                    retrieved = st.session_state.rag.retrieve(question)
                    st.session_state.last_retrieved = retrieved

                with st.spinner("🤖 Generating answer…"):
                    answer = st.session_state.rag.query(question)

                ts2 = datetime.now().strftime("%H:%M:%S")
                st.session_state.chat_history.append({
                    "role": "assistant", "content": answer, "timestamp": ts2, "retrieved": retrieved,
                })
                st.rerun()

    with col_suggest:
        st.markdown('<div class="section-header">Suggestions Panel</div>', unsafe_allow_html=True)
        st.markdown('<p style="color:#475569;font-size:0.8rem;margin-bottom:12px">Quick analysis actions:</p>', unsafe_allow_html=True)

        for label, prompt in QUICK_PROMPTS.items():
            if st.button(label, key=f"chat_qa_{label}", disabled=not st.session_state.indexed, use_container_width=True):
                st.session_state["_pending_prompt"] = prompt
                st.rerun()

        if st.session_state.chat_history:
            st.markdown("---")
            st.markdown('<div class="section-header">Last Response Stats</div>', unsafe_allow_html=True)
            bot_msgs = [m for m in st.session_state.chat_history if m["role"] == "assistant"]
            user_msgs = [m for m in st.session_state.chat_history if m["role"] == "user"]
            if bot_msgs:
                words = len(bot_msgs[-1]["content"].split())
                st.markdown(f'<p style="color:#64748b;font-size:0.8rem">📝 Response: <b style="color:#38bdf8">{words}</b> words</p>', unsafe_allow_html=True)
                st.markdown(f'<p style="color:#64748b;font-size:0.8rem">🧩 Chunks used: <b style="color:#38bdf8">{len(st.session_state.last_retrieved)}</b></p>', unsafe_allow_html=True)
                st.markdown(f'<p style="color:#64748b;font-size:0.8rem">💬 Total turns: <b style="color:#38bdf8">{len(user_msgs)}</b></p>', unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 4 — RETRIEVED CHUNKS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_chunks:
    st.markdown('<div class="section-header">Source Chunks Retrieved (Last Query)</div>', unsafe_allow_html=True)

    if not st.session_state.last_retrieved:
        st.markdown('<p style="color:#475569">No query made yet. Ask a question in the Chat tab.</p>', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<span class="badge-blue">{len(st.session_state.last_retrieved)} chunks retrieved</span><br><br>',
            unsafe_allow_html=True,
        )
        for i, chunk in enumerate(st.session_state.last_retrieved, 1):
            meta = chunk["metadata"]
            _, syntax_lang = lang_info(meta["filename"])
            with st.expander(
                f"Chunk {i} · {meta['filename']} · Lines {meta['start_line']}–{meta['end_line']}",
                expanded=(i == 1),
            ):
                bc1, bc2, bc3 = st.columns(3)
                with bc1:
                    st.markdown(f'<span class="badge-blue">{meta["filename"]}</span>', unsafe_allow_html=True)
                with bc2:
                    st.markdown(f'<span class="badge-gray">L{meta["start_line"]}–L{meta["end_line"]}</span>', unsafe_allow_html=True)
                with bc3:
                    n_lines = meta["end_line"] - meta["start_line"] + 1
                    st.markdown(f'<span class="badge-gray">{n_lines} lines</span>', unsafe_allow_html=True)
                st.code(chunk["text"], language=syntax_lang)

    st.markdown("---")
    st.markdown('<div class="section-header">All Indexed Chunks</div>', unsafe_allow_html=True)

    if not st.session_state.chunks:
        st.markdown('<p style="color:#475569">No chunks indexed yet.</p>', unsafe_allow_html=True)
    else:
        filter_opts = ["All"] + sorted({c["metadata"]["filename"] for c in st.session_state.chunks})
        filter_file = st.selectbox("Filter by file", options=filter_opts, key="chunk_filter")
        filtered = [
            c for c in st.session_state.chunks
            if filter_file == "All" or c["metadata"]["filename"] == filter_file
        ]
        st.markdown(f'<p style="color:#475569;font-size:0.8rem">{len(filtered)} chunks shown</p>', unsafe_allow_html=True)

        for chunk in filtered[:30]:
            meta = chunk["metadata"]
            _, syntax_lang = lang_info(meta["filename"])
            with st.expander(f"{meta['filename']} · L{meta['start_line']}–L{meta['end_line']}", expanded=False):
                st.code(chunk["text"], language=syntax_lang)

        if len(filtered) > 30:
            st.info(f"Showing first 30 of {len(filtered)} chunks.")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TAB 5 — SESSION HISTORY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab_history:
    st.markdown('<div class="section-header">Full Session History</div>', unsafe_allow_html=True)

    if not st.session_state.chat_history:
        st.markdown('<p style="color:#475569">No messages yet.</p>', unsafe_allow_html=True)
    else:
        hc1, hc2 = st.columns([3, 1])
        with hc1:
            export_lines = []
            for m in st.session_state.chat_history:
                role = "You" if m["role"] == "user" else "CodeSage"
                export_lines.append(f"[{m['timestamp']}] {role}:\n{m['content']}\n")
            st.download_button(
                "⬇️ Export Chat (.txt)",
                data="\n".join(export_lines),
                file_name=f"codesage_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
            )
        with hc2:
            if st.button("Clear Chat", key="clear_chat"):
                st.session_state.chat_history = []
                st.session_state.last_retrieved = []
                st.rerun()

        st.markdown("")
        render_chat_history()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="footer">CodeSage · NLP + RAG + LLM · Built with Streamlit · Local · No cloud · Academic project</div>',
    unsafe_allow_html=True,
)