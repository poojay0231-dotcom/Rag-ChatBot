"""
Streamlit app for local-first document Q&A with Ollama.
Implements the Mozilla.ai lightweight RAG blueprint.
"""

import json
import os
import shutil
import traceback

import streamlit as st
from dotenv import load_dotenv

from utils.local_qa import LocalDocumentQASystem
from utils.ollama_manager import get_ollama_config_from_env

# Load environment variables
load_dotenv()

# Read model from config.json as authoritative source
_CONFIG = {}
_CONFIG_PATH = "config.json"
if os.path.exists(_CONFIG_PATH):
    with open(_CONFIG_PATH) as f:
        _CONFIG = json.load(f)
_MODEL_NAME = (
    (_CONFIG.get("model", {}).get("ollama", {}) or {}).get("model_name") or os.getenv("OLLAMA_MODEL") or "llama3.2"
)

# Configure page
st.set_page_config(
    page_title="Local Document Q&A with Ollama", page_icon="📚", layout="wide", initial_sidebar_state="expanded"
)

# Create directories
os.makedirs("uploads", exist_ok=True)
os.makedirs("documents", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Initialize session state
if "qa_system" not in st.session_state:
    st.session_state.qa_system = None
if "system_ready" not in st.session_state:
    st.session_state.system_ready = False
if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False

# Authoritative model name (from config.json > env > default)
CURRENT_MODEL = _MODEL_NAME

# Auto-reset if model config changed (e.g., after code update)
if st.session_state.qa_system is not None:
    old_model = st.session_state.qa_system.ollama_config.model_name
    if old_model != CURRENT_MODEL:
        st.session_state.qa_system = None
        st.session_state.system_ready = False
        st.session_state.documents_loaded = False


def initialize_system():
    """Initialize the Q&A system with Ollama."""
    try:
        os.environ["OLLAMA_MODEL"] = CURRENT_MODEL
        ollama_config = get_ollama_config_from_env()

        st.write(f"Testing model '{CURRENT_MODEL}' on {ollama_config.base_url}...")
        import requests as _req

        test_resp = _req.post(
            f"{ollama_config.base_url}/api/chat",
            json={"model": CURRENT_MODEL, "messages": [{"role": "user", "content": "ping"}], "stream": False},
            timeout=30,
        )
        if test_resp.status_code != 200:
            available = _req.get(f"{ollama_config.base_url}/api/tags", timeout=10)
            model_list = [m["name"] for m in available.json().get("models", [])]
            st.error(f"Model '{CURRENT_MODEL}' returned status {test_resp.status_code}. Available models: {model_list}")
            return False
        st.write(f"✓ Model '{CURRENT_MODEL}' responds correctly")

        st.write("Creating Q&A system...")
        qa_system = LocalDocumentQASystem(
            ollama_config=ollama_config, sections_cache_path="data/processed_sections.json"
        )

        if os.path.exists("documents") and len(os.listdir("documents")) > 0:
            st.write("Loading documents...")
            qa_system.load_or_process_documents("documents")
            st.session_state.documents_loaded = True

        st.session_state.qa_system = qa_system
        st.session_state.system_ready = True
        return True
    except Exception as e:
        st.error(f"Error initializing system: {e}")
        st.code(traceback.format_exc(), language="text")
        return False


def process_uploads():
    """Process uploaded files."""
    try:
        # Get uploaded files from sidebar
        uploaded_files = st.session_state.get("uploaded_files", [])

        if not uploaded_files:
            st.warning("No files selected")
            return

        progress_bar = st.progress(0)

        # Copy files to documents folder
        for i, file in enumerate(uploaded_files):
            file_path = os.path.join("documents", file.name)
            with open(file_path, "wb") as f:
                f.write(file.getbuffer())
            progress_bar.progress((i + 1) / len(uploaded_files))

        st.success(f"Uploaded {len(uploaded_files)} files")

        # Reinitialize system to process new documents
        if st.session_state.qa_system:
            st.session_state.qa_system.load_or_process_documents("documents", force_reprocess=True)
            st.session_state.documents_loaded = True
            st.success("Documents processed and indexed!")

    except Exception as e:
        st.error(f"Error processing files: {e}")


# Sidebar
with st.sidebar:
    st.title("⚙️ Configuration & Upload")

    # System status
    st.subheader("System Status")

    with st.expander("🔧 Config", expanded=False):
        st.code(f"Configured model: {CURRENT_MODEL}", language="text")
        if st.session_state.qa_system is not None:
            st.code(f"Active model: {st.session_state.qa_system.ollama_config.model_name}", language="text")

    if st.session_state.qa_system is None:
        if st.button("🚀 Initialize System", use_container_width=True, type="primary"):
            status = st.status(f"Initializing with model '{CURRENT_MODEL}'...", expanded=True)
            with status:
                success = initialize_system()
            if success and st.session_state.system_ready:
                st.rerun()
    else:
        ollama_info = st.session_state.qa_system.ollama_manager.get_model_info()
        config_model = st.session_state.qa_system.ollama_config.model_name
        if config_model != CURRENT_MODEL:
            st.warning(f"⚠ Model changed from '{config_model}' to '{CURRENT_MODEL}'. Reinitialize.")
            if st.button("🔄 Reinitialize", use_container_width=True, type="primary"):
                st.session_state.qa_system = None
                st.session_state.system_ready = False
                st.rerun()
        if ollama_info.get("status") == "available":
            st.success("✓ Connected to Ollama")
            st.info(f"Model: {config_model}")
            st.metric(
                "Loaded Sections",
                len(st.session_state.qa_system.sections) if st.session_state.qa_system.sections else 0,
            )
        else:
            st.error(f"✗ Model not available: {config_model}")

    st.divider()

    # Document Upload
    st.subheader("📄 Upload Documents")

    st.file_uploader(
        "Choose PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        key="uploaded_files",
    )

    if st.button("📤 Process Uploads", use_container_width=True):
        if st.session_state.uploaded_files:
            with st.spinner("Processing documents..."):
                process_uploads()
        else:
            st.warning("No files selected")

    st.divider()

    # Advanced Settings
    with st.expander("⚙️ Advanced Settings"):
        col1, col2 = st.columns(2)

        with col1:
            st.session_state.temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=0.3,
                step=0.1,
                help="Lower = more focused, Higher = more creative",
            )

            st.session_state.top_k = st.slider("Top-K", min_value=1, max_value=100, value=40, step=5)

        with col2:
            st.session_state.top_p = st.slider("Top-P", min_value=0.0, max_value=1.0, value=0.95, step=0.05)

            st.session_state.retrieval_k = st.slider(
                "Retrieval Top-K",
                min_value=1,
                max_value=10,
                value=5,
                step=1,
                help="Number of document sections to retrieve",
            )

    st.divider()

    # Cleanup options
    with st.expander("🗑️ Cleanup"):
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.success("Chat history cleared")

        if st.button("Clear Processed Documents", use_container_width=True):
            if os.path.exists("documents"):
                shutil.rmtree("documents")
            os.makedirs("documents", exist_ok=True)
            st.session_state.documents_loaded = False
            st.session_state.qa_system = None
            st.session_state.system_ready = False
            st.success("Documents cleared")
            st.rerun()

        if st.button("Clear All Data", use_container_width=True):
            for folder in ["documents", "uploads", "data"]:
                if os.path.exists(folder):
                    shutil.rmtree(folder)
            os.makedirs("documents", exist_ok=True)
            os.makedirs("uploads", exist_ok=True)
            os.makedirs("data", exist_ok=True)
            st.session_state.qa_system = None
            st.session_state.system_ready = False
            st.session_state.documents_loaded = False
            st.session_state.messages = []
            st.success("All data cleared")
            st.rerun()


# Main content
st.title("📚 Local Document Q&A with Ollama")

# Check if system is initialized
if not st.session_state.system_ready:
    st.warning(
        "System not initialized. Click '🚀 Initialize System' in the sidebar to begin. "
        "Make sure Ollama is running with `ollama serve`"
    )
    st.stop()

if not st.session_state.documents_loaded:
    st.info("Upload and process documents to get started.")
    st.stop()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
question = st.chat_input("Ask a question about your documents...")

if question:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": question})

    # Display user message
    with st.chat_message("user"):
        st.markdown(question)

    # Generate response
    with st.chat_message("assistant"), st.spinner("Thinking..."):
        try:
            qa_system = st.session_state.qa_system

            # Update system parameters if changed
            if hasattr(st.session_state, "temperature"):
                qa_system.ollama_config.temperature = st.session_state.temperature
            if hasattr(st.session_state, "top_k"):
                qa_system.ollama_config.top_k = st.session_state.top_k
            if hasattr(st.session_state, "top_p"):
                qa_system.ollama_config.top_p = st.session_state.top_p
            if hasattr(st.session_state, "retrieval_k"):
                qa_system.retrieval_top_k = st.session_state.retrieval_k

            # Get answer with sources
            result = qa_system.answer_question(question)
            answer = result["answer"]
            sources = result.get("sources", [])
            retrieval_info = result.get("retrieval_info", {})

            # Display answer
            st.markdown(answer)

            # Display sources if available
            if sources:
                st.divider()
                st.subheader("📖 Sources")
                for source in sources:
                    col1, col2, col3 = st.columns([3, 1, 1])
                    with col1:
                        st.caption(f"**{source.get('title', 'Untitled')}**")
                    with col2:
                        st.caption(f"File: {source.get('file', 'Unknown')}")
                    with col3:
                        st.caption(f"Page: {source.get('page', 1)}")

            # Display retrieval info
            if retrieval_info:
                with st.expander("i️ Retrieval Info"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Matched Sections", retrieval_info.get("total_matched", 0))
                    with col2:
                        st.metric("Used Sections", retrieval_info.get("sections_used", 0))
                    with col3:
                        st.metric("Search Terms", len(retrieval_info.get("search_terms", [])))

        except Exception as e:
            st.error(f"Error: {e!s}")
            answer = f"Error generating response: {e!s}"

    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": answer})
