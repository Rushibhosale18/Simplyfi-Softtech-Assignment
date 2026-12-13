"""Streamlit SaaS frontend (DataMind AI) for the RAG-Based Dataset Chatbot."""

from __future__ import annotations

import hashlib
import html
import logging
from pathlib import Path
from typing import Any

import streamlit as st

from src.chatbot import ChatResponse, IndexedDatasetInfo, RAGChatbot
from src.config import AppConfig, FALLBACK_RESPONSE, load_config, setup_logging
from src.data_loader import DatasetLoadError
from src.embeddings import EmbeddingError
from src.llm import LLMError, SUPPORTED_GROQ_MODELS
from src.vector_store import VectorStoreError

APP_VERSION = "v1.2.0"
STYLES_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"

setup_logging()
logger = logging.getLogger("rag_chatbot.app")

st.set_page_config(
    page_title="DataMind AI — RAG Dataset Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="auto",
)

BRAND_LOGO_SVG = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M12 2L2 7l10 5 10-5-10-5z"/>
  <path d="M2 17l10 5 10-5"/>
  <path d="M2 12l10 5 10-5"/>
</svg>
"""


def _inject_custom_css() -> None:
    """Load scoped stylesheet from assets/styles.css."""
    if STYLES_PATH.exists():
        css_text = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def _format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _load_runtime_config() -> AppConfig:
    """Load config from `.env`/env vars and safely merge Streamlit Cloud `st.secrets`."""
    cfg = load_config()
    if cfg.groq_api_key:
        return cfg
    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        secret_model = str(st.secrets.get("GROQ_MODEL", cfg.groq_model)).strip() or cfg.groq_model
        if secret_key:
            return AppConfig(
                groq_api_key=secret_key,
                groq_model=secret_model,
                groq_timeout_seconds=cfg.groq_timeout_seconds,
                embedding_model=cfg.embedding_model,
                default_dataset_path=cfg.default_dataset_path,
                vector_store_dir=cfg.vector_store_dir,
                top_k=cfg.top_k,
                similarity_threshold=cfg.similarity_threshold,
                max_chunk_chars=cfg.max_chunk_chars,
                chunk_overlap_chars=cfg.chunk_overlap_chars,
            )
    except Exception:
        pass
    return cfg


@st.cache_resource(show_spinner="Loading SentenceTransformer model...")
def get_cached_chatbot(embedding_model: str) -> RAGChatbot:
    """Cache the RAGChatbot instance and embedding model across Streamlit reruns."""
    cfg = _load_runtime_config()
    return RAGChatbot(config=cfg)


def _init_session_state(cfg: AppConfig) -> None:
    defaults: dict[str, Any] = {
        "messages": [],
        "chat_sessions": [],
        "dataset_key": None,
        "dataset_info": None,
        "dataset_size_label": "—",
        "is_custom_dataset": False,
        "uploader_nonce": 0,
        "last_sidebar_upload": None,
        "last_main_upload": None,
        "last_indexing_status": "Initializing...",
        "last_source_count": 0,
        "pending_question": None,
        "top_k": cfg.top_k,
        "similarity_threshold": cfg.similarity_threshold,
        "groq_model": cfg.groq_model,
        "session_api_key": "",
        "upload_notice": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _archive_current_chat() -> None:
    """Save non-empty current chat to sidebar history before starting a new chat."""
    msgs = st.session_state.messages
    if not msgs:
        return
    first_user = next((m["content"] for m in msgs if m["role"] == "user"), "Conversation")
    title = first_user[:34] + ("..." if len(first_user) > 34 else "")
    st.session_state.chat_sessions.insert(
        0,
        {"title": title, "messages": list(msgs)},
    )
    st.session_state.chat_sessions = st.session_state.chat_sessions[:8]
    st.session_state.messages = []


def _load_default_dataset(chatbot: RAGChatbot, cfg: AppConfig, force: bool = False) -> None:
    default_path: Path = cfg.default_dataset_path
    dataset_key = f"default::{default_path.resolve()}"
    if not force and st.session_state.dataset_key == dataset_key and chatbot.dataset_info is not None:
        return

    with st.spinner(f"Indexing default dataset ({default_path.name})..."):
        info = chatbot.index_dataset(default_path, use_cache=True, save_index=True)
        size_bytes = default_path.stat().st_size if default_path.exists() else 0
        st.session_state.dataset_key = dataset_key
        st.session_state.dataset_info = info
        st.session_state.dataset_size_label = _format_file_size(size_bytes)
        st.session_state.is_custom_dataset = False
        st.session_state.messages = []
        st.session_state.chat_sessions = []
        st.session_state.last_source_count = 0
        st.session_state.last_indexing_status = (
            f"Ready ({info.stats.cleaned_records}/{info.stats.raw_records} records indexed)"
        )


def _load_uploaded_dataset(chatbot: RAGChatbot, uploaded_file: Any) -> None:
    raw_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
    dataset_key = f"upload::{uploaded_file.name}::{file_hash}"

    if st.session_state.dataset_key == dataset_key and chatbot.dataset_info is not None:
        return

    with st.spinner(f"Processing and indexing '{uploaded_file.name}'..."):
        info = chatbot.index_dataset(
            uploaded_file,
            filename=uploaded_file.name,
            use_cache=False,
            save_index=False,
        )
        size_label = _format_file_size(len(raw_bytes))
        st.session_state.dataset_key = dataset_key
        st.session_state.dataset_info = info
        st.session_state.dataset_size_label = size_label
        st.session_state.is_custom_dataset = True
        st.session_state.messages = []
        st.session_state.chat_sessions = []
        st.session_state.last_source_count = 0
        st.session_state.last_indexing_status = (
            f"Indexed {info.stats.cleaned_records} records ({info.vector_count} chunks)"
        )
        st.session_state.upload_notice = (
            f"Knowledge base updated to **{uploaded_file.name}** ({size_label}) — "
            f"{info.stats.cleaned_records} records, {info.vector_count} chunks indexed."
        )
        st.toast(f"Loaded '{uploaded_file.name}' ({info.stats.cleaned_records} records)", icon="✅")


def _handle_uploaders(
    chatbot: RAGChatbot,
    cfg: AppConfig,
    sidebar_file: Any,
    main_file: Any,
) -> None:
    """Coordinate sidebar and main-workspace file uploaders cleanly."""
    sidebar_token = (
        f"{sidebar_file.name}:{len(sidebar_file.getvalue())}:{hashlib.md5(sidebar_file.getvalue()).hexdigest()[:8]}"
        if sidebar_file is not None
        else None
    )
    main_token = (
        f"{main_file.name}:{len(main_file.getvalue())}:{hashlib.md5(main_file.getvalue()).hexdigest()[:8]}"
        if main_file is not None
        else None
    )

    if main_token and main_token != st.session_state.last_main_upload:
        st.session_state.last_main_upload = main_token
        _load_uploaded_dataset(chatbot, main_file)
        return

    if sidebar_token and sidebar_token != st.session_state.last_sidebar_upload:
        st.session_state.last_sidebar_upload = sidebar_token
        _load_uploaded_dataset(chatbot, sidebar_file)
        return

    if st.session_state.dataset_key is None or chatbot.dataset_info is None:
        _load_default_dataset(chatbot, cfg)


def _render_sources(response: ChatResponse) -> None:
    """Render expandable View Sources citation cards beneath grounded assistant answers."""
    if response.sources:
        with st.expander(f"View Sources ({len(response.sources)})", expanded=False):
            for src in response.sources:
                question_line = html.escape(src.question or "N/A (Non-FAQ record)")
                answer_line = html.escape(src.answer or src.text)
                source_id_safe = html.escape(src.source_id)
                category_badge = (
                    f" • {html.escape(src.category)}" if src.category else ""
                )
                extra_chunk_html = ""
                if src.text and src.text not in (src.answer or "") and len(src.text) > len(answer_line) + 60:
                    extra_chunk_html = (
                        f'<div style="margin-top:0.25rem;opacity:0.78;font-size:0.79rem;">'
                        f'<strong>Retrieved Chunk:</strong> {html.escape(src.text)}</div>'
                    )
                st.markdown(
                    f"""
                    <div class="dm-source-card">
                        <div class="dm-source-header">
                            <span class="dm-source-id">Source ID: {source_id_safe}{category_badge}</span>
                            <span class="dm-score-badge">Similarity: {src.score:.4f}</span>
                        </div>
                        <div><strong>Original Record:</strong> {question_line}</div>
                        <div style="margin-top:0.22rem;"><strong>Retrieved Content:</strong> {answer_line}</div>
                        {extra_chunk_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    elif response.all_candidates:
        with st.expander("View Sources (0 sources met grounding threshold)", expanded=False):
            st.caption(
                f"Highest similarity score was {response.max_similarity:.4f} "
                f"(threshold: {response.threshold_used:.2f}). "
                "None of these records met grounding criteria and none were used to generate an answer."
            )
            for cand in response.all_candidates:
                st.write(
                    f"- **Source ID:** `{cand.source_id}` | **Similarity Score:** `{cand.score:.4f}` (below threshold)"
                )


def _render_sidebar(cfg: AppConfig, chatbot: RAGChatbot) -> Any:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="dm-brand-card">
                <div class="dm-brand-logo">{BRAND_LOGO_SVG}</div>
                <div>
                    <div class="dm-brand-title-row">
                        <span class="dm-brand-name">DataMind AI</span>
                        <span class="dm-version-pill">{APP_VERSION}</span>
                    </div>
                    <div class="dm-brand-sub">Intelligent Dataset Assistant</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active_key = (st.session_state.session_api_key or cfg.groq_api_key).strip()
        if active_key:
            st.markdown(
                """
                <div class="dm-status-pill">
                    <span class="dm-dot-green"></span>
                    <span>System Online • Grounded RAG</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="dm-status-pill">
                    <span class="dm-dot-amber"></span>
                    <span>Retrieval Ready • Groq Key Needed</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if st.button("＋ New Chat", key="btn_new_chat", use_container_width=True):
            _archive_current_chat()
            st.rerun()

        st.markdown('<div class="dm-sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="dm-sidebar-section-label">Chat History</div>', unsafe_allow_html=True)
        if st.session_state.chat_sessions:
            for idx, sess in enumerate(st.session_state.chat_sessions):
                if st.button(
                    f"💬 {sess['title']}",
                    key=f"restore_sess_{idx}",
                    use_container_width=True,
                ):
                    had_active = bool(st.session_state.messages)
                    _archive_current_chat()
                    target_idx = idx + 1 if had_active else idx
                    restored = st.session_state.chat_sessions.pop(target_idx)
                    st.session_state.messages = restored["messages"]
                    st.rerun()
        else:
            st.caption("No archived chats yet.")

        if st.session_state.messages or st.session_state.chat_sessions:
            if st.button("🗑 Clear Chat History", key="btn_clear_chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.chat_sessions = []
                st.session_state.last_source_count = 0
                st.rerun()

        st.markdown('<div class="dm-sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="dm-sidebar-section-label">Dataset Upload (CSV / JSON)</div>', unsafe_allow_html=True)
        sidebar_file = st.file_uploader(
            "Upload CSV or JSON",
            type=["csv", "json"],
            key=f"sidebar_uploader_{st.session_state.uploader_nonce}",
            label_visibility="collapsed",
            help="Supported formats: CSV and JSON. Uploading replaces the active knowledge base and clears chat history.",
        )

        if st.session_state.is_custom_dataset:
            if st.button("↺ Restore Default FAQ Dataset", key="btn_restore_default", use_container_width=True):
                st.session_state.uploader_nonce += 1
                st.session_state.last_sidebar_upload = None
                st.session_state.last_main_upload = None
                st.session_state.upload_notice = None
                _load_default_dataset(chatbot, cfg, force=True)
                st.rerun()

        info: IndexedDatasetInfo | None = st.session_state.dataset_info
        if info is not None:
            safe_name = html.escape(info.dataset_name)
            safe_size = html.escape(st.session_state.dataset_size_label)
            safe_model = html.escape(info.embedding_model)
            st.markdown('<div class="dm-sidebar-divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="dm-sidebar-section-label">Dataset Information</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="dm-sidebar-info-box">
                    <div><strong>File:</strong> {safe_name} ({safe_size})</div>
                    <div><strong>Total Records:</strong> {info.stats.raw_records} (Clean: {info.stats.cleaned_records})</div>
                    <div><strong>Indexed Chunks:</strong> {info.vector_count}</div>
                    <div><strong>Embeddings:</strong> {safe_model}</div>
                    <div><strong>Vector DB:</strong> FAISS IndexFlatIP ({info.vector_dimension}d)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="dm-sidebar-divider"></div>', unsafe_allow_html=True)
        with st.expander("⚙ Retrieval & Groq Settings", expanded=False):
            model_options = list(dict.fromkeys([cfg.groq_model, *SUPPORTED_GROQ_MODELS]))
            st.session_state.groq_model = st.selectbox(
                "Groq LLM Model",
                options=model_options,
                index=model_options.index(st.session_state.groq_model)
                if st.session_state.groq_model in model_options
                else 0,
            )

            if cfg.groq_api_key:
                st.success("Groq API Key configured", icon="🔑")
            else:
                st.session_state.session_api_key = st.text_input(
                    "Groq API Key (Session Only)",
                    value=st.session_state.session_api_key,
                    type="password",
                    placeholder="gsk_...",
                )

            st.session_state.top_k = st.slider(
                "Top-K Records",
                min_value=1,
                max_value=8,
                value=int(st.session_state.top_k),
            )
            st.session_state.similarity_threshold = st.slider(
                "Similarity Threshold",
                min_value=0.0,
                max_value=0.90,
                value=float(st.session_state.similarity_threshold),
                step=0.05,
                help="Matches below this cosine similarity score are rejected.",
            )

    return sidebar_file


def _render_hero_and_metrics(info: IndexedDatasetInfo | None) -> None:
    st.markdown(
        """
        <div class="dm-hero">
            <h1 class="dm-hero-title">Your Data. Your Answers. Powered by AI.</h1>
            <p class="dm-hero-subtitle">Ask questions about your dataset and get accurate, source-grounded answers.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if info is None:
        return

    safe_model = html.escape(info.embedding_model)
    safe_name = html.escape(info.dataset_name)
    kb_status = "Active • FAISS" if info.vector_count > 0 else "Empty"

    st.markdown(
        f"""
        <div class="dm-metrics-grid">
            <div class="dm-metric-card">
                <div class="dm-metric-top">
                    <span class="dm-metric-label">Total Records</span>
                    <span class="dm-metric-icon">📄</span>
                </div>
                <div class="dm-metric-value">{info.stats.cleaned_records}</div>
                <div class="dm-metric-foot">Raw: {info.stats.raw_records} • Deduped: {info.stats.duplicates_removed}</div>
            </div>
            <div class="dm-metric-card">
                <div class="dm-metric-top">
                    <span class="dm-metric-label">Indexed Documents</span>
                    <span class="dm-metric-icon">🧩</span>
                </div>
                <div class="dm-metric-value">{info.vector_count}</div>
                <div class="dm-metric-foot">{info.vector_dimension}d normalized vectors</div>
            </div>
            <div class="dm-metric-card">
                <div class="dm-metric-top">
                    <span class="dm-metric-label">Embedding Model</span>
                    <span class="dm-metric-icon">🧬</span>
                </div>
                <div class="dm-metric-value">{safe_model}</div>
                <div class="dm-metric-foot">Sentence Transformers</div>
            </div>
            <div class="dm-metric-card">
                <div class="dm-metric-top">
                    <span class="dm-metric-label">Knowledge Base Status</span>
                    <span class="dm-metric-icon">🟢</span>
                </div>
                <div class="dm-metric-value">{kb_status}</div>
                <div class="dm-metric-foot">{safe_name}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_upload_and_diagnostics(
    info: IndexedDatasetInfo | None, chatbot: RAGChatbot, cfg: AppConfig
) -> Any:
    """Render compact side-by-side Knowledge Base Upload and Analytics/Diagnostics panels."""
    main_file = None
    col_upload, col_diag = st.columns(2)

    with col_upload:
        with st.expander("📂 Upload Your Knowledge Base", expanded=False):
            st.markdown(
                """
                <div class="dm-upload-title">Upload Your Knowledge Base</div>
                <p class="dm-upload-desc">Upload your CSV or JSON file to build your searchable knowledge base.</p>
                """,
                unsafe_allow_html=True,
            )
            if info is not None:
                safe_name = html.escape(info.dataset_name)
                safe_size = html.escape(st.session_state.dataset_size_label)
                st.markdown(
                    f"""
                    <div class="dm-upload-banner">
                        <span><strong>Active:</strong> {safe_name} ({safe_size})</span>
                        <span>{info.stats.cleaned_records} records • {info.vector_count} chunks</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            main_file = st.file_uploader(
                "Drag and drop a CSV or JSON file",
                type=["csv", "json"],
                key=f"main_uploader_{st.session_state.uploader_nonce}",
                help="Replaces the active dataset and clears chat history.",
            )
            if st.session_state.upload_notice:
                st.success(st.session_state.upload_notice)
            if st.session_state.is_custom_dataset:
                if st.button("↺ Restore Default Dataset", key="btn_main_restore", use_container_width=True):
                    st.session_state.uploader_nonce += 1
                    st.session_state.last_sidebar_upload = None
                    st.session_state.last_main_upload = None
                    st.session_state.upload_notice = None
                    _load_default_dataset(chatbot, cfg, force=True)
                    st.rerun()

    with col_diag:
        with st.expander("📊 System Analytics & Diagnostics", expanded=False):
            if info is not None:
                ds_status = html.escape(f"Loaded ({info.dataset_name})")
                emb_name = html.escape(f"{info.embedding_model} ({info.vector_dimension}d)")
                vdb_status = html.escape(f"FAISS IndexFlatIP ({info.vector_count} vectors)")
                idx_status = html.escape(st.session_state.last_indexing_status)
                st.markdown(
                    f"""
                    <div class="dm-diag-grid">
                        <div class="dm-diag-item">
                            <div class="dm-diag-key">Dataset Status</div>
                            <div class="dm-diag-val">{ds_status}</div>
                        </div>
                        <div class="dm-diag-item">
                            <div class="dm-diag-key">Embedding Model</div>
                            <div class="dm-diag-val">{emb_name}</div>
                        </div>
                        <div class="dm-diag-item">
                            <div class="dm-diag-key">Vector DB Status</div>
                            <div class="dm-diag-val">{vdb_status}</div>
                        </div>
                        <div class="dm-diag-item">
                            <div class="dm-diag-key">Retrieval Top-K</div>
                            <div class="dm-diag-val">{int(st.session_state.top_k)}</div>
                        </div>
                        <div class="dm-diag-item">
                            <div class="dm-diag-key">Similarity Threshold</div>
                            <div class="dm-diag-val">{float(st.session_state.similarity_threshold):.2f}</div>
                        </div>
                        <div class="dm-diag-item">
                            <div class="dm-diag-key">Last Indexing Status</div>
                            <div class="dm-diag-val">{idx_status}</div>
                        </div>
                        <div class="dm-diag-item">
                            <div class="dm-diag-key">Retrieved Source Count</div>
                            <div class="dm-diag-val">{int(st.session_state.last_source_count)}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    return main_file


def _process_question(question: str, chatbot: RAGChatbot, cfg: AppConfig) -> None:
    st.session_state.messages.append({"role": "user", "content": question, "response": None})

    active_key = (st.session_state.session_api_key or cfg.groq_api_key).strip()
    active_model = st.session_state.groq_model

    try:
        chatbot.configure_llm(api_key=active_key, model=active_model)
        with st.spinner("Searching dataset and generating grounded answer..."):
            response = chatbot.ask(
                question=question,
                top_k=st.session_state.top_k,
                similarity_threshold=st.session_state.similarity_threshold,
                model_override=active_model,
            )
        st.session_state.last_source_count = len(response.sources)
        st.session_state.messages.append(
            {"role": "assistant", "content": response.answer, "response": response}
        )
    except LLMError as exc:
        st.session_state.last_source_count = 0
        err_msg = f"LLM Error: {exc}"
        st.session_state.messages.append(
            {"role": "assistant", "content": err_msg, "response": None, "is_error": True}
        )
    except Exception as exc:
        st.session_state.last_source_count = 0
        logger.exception("Unhandled error answering question")
        err_msg = f"Unexpected error: {exc}"
        st.session_state.messages.append(
            {"role": "assistant", "content": err_msg, "response": None, "is_error": True}
        )


def main() -> None:
    _inject_custom_css()
    cfg = _load_runtime_config()
    _init_session_state(cfg)
    chatbot = get_cached_chatbot(cfg.embedding_model)

    sidebar_file = _render_sidebar(cfg, chatbot)

    info: IndexedDatasetInfo | None = st.session_state.dataset_info
    _render_hero_and_metrics(info)
    main_file = _render_upload_and_diagnostics(info, chatbot, cfg)

    try:
        prev_key = st.session_state.dataset_key
        _handle_uploaders(chatbot, cfg, sidebar_file=sidebar_file, main_file=main_file)
        if st.session_state.dataset_key != prev_key:
            st.rerun()
    except (DatasetLoadError, ValueError, EmbeddingError, VectorStoreError) as exc:
        st.session_state.last_indexing_status = f"Error: {exc}"
        st.error(f"Dataset processing error: {exc}")

    info = st.session_state.dataset_info

    # Empty-state welcome & dataset-grounded suggested questions
    if not st.session_state.messages and info is not None:
        st.markdown(
            f"""
            <div class="dm-welcome-card">
                <div class="dm-welcome-header">
                    <div class="dm-welcome-avatar">DM</div>
                    <h3 class="dm-welcome-title">Hello! I'm DataMind AI.</h3>
                </div>
                <p class="dm-welcome-text">
                    I can answer questions using information available in your uploaded dataset. Ask me anything about your data.
                </p>
                <div class="dm-welcome-hint">
                    <strong>Strict Grounding:</strong> Unsupported questions return <code>{FALLBACK_RESPONSE}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        samples = info.stats.sample_questions[:3]
        if samples:
            st.markdown("**Suggested Questions from Active Dataset**")
            cols = st.columns(len(samples))
            for idx, sample_q in enumerate(samples):
                if cols[idx].button(
                    f"✨ {sample_q}",
                    key=f"sample_q_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.pending_question = sample_q
                    st.rerun()

    # Render conversation history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("is_error"):
                st.error(msg["content"])
            else:
                st.markdown(msg["content"])
                resp = msg.get("response")
                if isinstance(resp, ChatResponse):
                    _render_sources(resp)

    st.markdown(
        f'<div class="dm-footer">DataMind AI {APP_VERSION} • Powered by Retrieval-Augmented Generation</div>',
        unsafe_allow_html=True,
    )

    user_input = st.chat_input("Ask a question about your dataset...")
    if st.session_state.pending_question:
        user_input = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_input:
        if info is None:
            st.error("Please upload a valid CSV or JSON dataset first.")
            return
        _process_question(user_input, chatbot, cfg)
        st.rerun()


if __name__ == "__main__":
    main()
