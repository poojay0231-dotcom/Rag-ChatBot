"""
Streamlit UI for local-first document Q&A using PyMuPDF4LLM and Llama.cpp.
Implements the Mozilla.ai Find-Retrieve-Answer blueprint using LLM-based section finding.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import streamlit as st

from utils.document_processor import PyMuPDFDocumentProcessor
from utils.llama_cpp_manager import LlamaConfig, LlamaCppManager
from utils.ollama_manager import OllamaConfig, OllamaManager
from utils.qa_workflow import DocumentQAWorkflow

st.set_page_config(page_title="Local Document Q&A", page_icon="", layout="wide", initial_sidebar_state="expanded")


@st.cache_resource
def load_config():
    with open("config.json") as f:
        return json.load(f)


config = load_config()

for _path_key, path_val in config.get("paths", {}).items():
    Path(path_val).mkdir(parents=True, exist_ok=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "workflow" not in st.session_state:
    st.session_state.workflow = None
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False
if "llm_manager" not in st.session_state:
    st.session_state.llm_manager = None
if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = False
if "sections_dir" not in st.session_state:
    st.session_state.sections_dir = None


@st.cache_resource
def initialize_processor():
    return PyMuPDFDocumentProcessor(
        chunk_size=config["document_processing"]["chunk_size"],
        min_section_size=config["document_processing"]["min_section_size"],
    )


def load_model():
    if st.session_state.model_loaded and st.session_state.llm_manager:
        return st.session_state.llm_manager

    backend = config.get("llm_backend", "ollama")

    manager: Any = None
    if backend == "llamacpp":
        model_path = config["model"]["model_path"]
        if not os.path.exists(model_path):
            st.warning("Model file not found at: " + model_path)
            st.info("Place a GGUF model file at the configured path, or update config.json")
            return None

        try:
            with st.spinner("Loading model via llama.cpp... (one-time only)"):
                llm_config = LlamaConfig(
                    model_path=model_path,
                    context_length=config["model"]["context_length"],
                    max_tokens=config["model"]["max_tokens"],
                    temperature=config["model"]["temperature"],
                    top_p=config["model"]["top_p"],
                    top_k=config["model"]["top_k"],
                    n_gpu_layers=config["model"]["n_gpu_layers"],
                    n_threads=config["model"]["n_threads"],
                    verbose=config["model"]["verbose"],
                )
                manager = LlamaCppManager(llm_config)
                manager.load_model()
                st.session_state.llm_manager = manager
                st.session_state.model_loaded = True
            return manager
        except ImportError as e:
            st.error(f"llama-cpp-python not available: {e}")
            st.info('Set "llm_backend": "ollama" in config.json to use Ollama instead')
            return None
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            return None
    else:
        ollama_cfg = config["model"].get("ollama", {})
        model_name = ollama_cfg.get("model_name") or os.getenv("OLLAMA_MODEL") or "llama3.2"
        try:
            with st.spinner(f"Connecting to Ollama with model '{model_name}'..."):
                ollama_cfg_obj = OllamaConfig(
                    base_url=ollama_cfg.get("base_url", "http://localhost:11434"),
                    model_name=model_name,
                    temperature=ollama_cfg.get("temperature", 0.3),
                    top_p=ollama_cfg.get("top_p", 0.95),
                    top_k=ollama_cfg.get("top_k", 40),
                    context_length=ollama_cfg.get("context_length", 4096),
                    max_tokens=ollama_cfg.get("max_tokens", 1024),
                    timeout=ollama_cfg.get("timeout", 120),
                )
                manager = OllamaManager(ollama_cfg_obj)
                st.session_state.llm_manager = manager
                st.session_state.model_loaded = True
            return manager
        except Exception as e:
            st.error(f"Failed to connect to Ollama: {e}")
            return None


def setup_workflow():
    if st.session_state.workflow is not None:
        return True
    if not st.session_state.documents_processed or not st.session_state.sections_dir:
        return False

    llm_manager = load_model()
    if llm_manager is None:
        return False

    try:
        sections_path = config["document_processing"]["save_sections_to"]
        with open(sections_path) as f:
            sections = json.load(f)

        wf_config = config.get("workflow", {})
        st.session_state.workflow = DocumentQAWorkflow(
            sections=sections,
            llm_manager=llm_manager,
            retrieval_top_k=wf_config.get("retrieval_top_k", 5),
            context_max_length=wf_config.get("context_max_length", 4000),
        )
        return True
    except Exception as e:
        st.error(f"Failed to set up workflow: {e}")
        return False


with st.sidebar:
    st.title("Document Q&A")
    st.markdown("---")
    st.subheader("Upload & Process")

    uploaded_files = st.file_uploader("Upload documents", type=["pdf", "txt", "md"], accept_multiple_files=True)

    if uploaded_files and st.button("Process Documents", use_container_width=True, type="primary"):
        with st.spinner("Processing documents..."):
            try:
                uploads_dir = config["paths"]["uploads_folder"]
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(uploads_dir, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                processor = initialize_processor()
                sections = processor.process_document_folder(uploads_dir)

                if sections:
                    sections_dir = config["paths"]["sections_folder"]
                    processor.save_sections_as_files(sections, sections_dir)
                    processor.save_sections_to_json(sections, config["document_processing"]["save_sections_to"])

                    st.session_state.sections_dir = sections_dir
                    st.session_state.documents_processed = True
                    st.session_state.workflow = None

                    st.success(f"Processed {len(sections)} sections!")
                else:
                    st.warning("No documents to process")
            except Exception as e:
                st.error(f"Processing failed: {e}")

    st.markdown("---")
    st.subheader("Status")

    col1, col2 = st.columns(2)
    with col1:
        if st.session_state.documents_processed:
            st.success("Sections ready")
        else:
            st.info("No documents")
    with col2:
        if st.session_state.model_loaded:
            backend = config.get("llm_backend", "ollama")
            label = "Ollama ready" if backend == "ollama" else "Model loaded"
            st.success(label)
        else:
            backend = config.get("llm_backend", "ollama")
            label = "Waiting for Ollama..." if backend == "ollama" else "Model pending"
            st.info(label)

    st.markdown("---")
    st.subheader("Control")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("Clear All Data", use_container_width=True):
        st.session_state.workflow = None
        st.session_state.documents_processed = False
        st.session_state.sections_dir = None
        st.session_state.messages = []

        for folder_key in ["uploads_folder", "sections_folder", "data_folder"]:
            folder = config["paths"].get(folder_key)
            if folder and os.path.exists(folder):
                shutil.rmtree(folder)
            if folder:
                os.makedirs(folder, exist_ok=True)
        st.success("Cleared!")
        st.rerun()

    st.markdown("---")
    with st.expander("Configuration", expanded=False):
        wf = config.get("workflow", {})
        ollama_model = (
            (config.get("model", {}).get("ollama", {}) or {}).get("model_name")
            or os.getenv("OLLAMA_MODEL")
            or "llama3.2"
        )
        st.json(
            {
                "Ollama Model": ollama_model,
                "Model Key": config["model"].get("model_key", "N/A"),
                "Max Checks": wf.get("max_sections_to_check", "auto"),
                "Chunk Size": config["document_processing"]["chunk_size"],
            }
        )

st.title("Chat with Your Documents")
st.markdown("*Local, private, and fully offline document Q&A using LLM-based Find-Retrieve-Answer*")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sections_checked"):
            with st.expander("Sections Checked", expanded=False):
                for s in message["sections_checked"]:
                    st.caption(s)

if st.session_state.documents_processed:
    user_input = st.chat_input("Ask a question about your documents...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            if not setup_workflow():
                st.error("Failed to load model. Check configuration.")
            else:
                with st.spinner("Thinking..."):
                    try:
                        result = st.session_state.workflow.answer_question(user_input)
                        answer = result.answer
                        sources = result.sources

                        if "I need more info" in answer or "couldn't find" in answer:
                            st.warning(answer)
                        elif answer.startswith("Generation Error"):
                            st.error(answer)
                        else:
                            st.markdown(answer)

                        if sources:
                            with st.expander("Sources", expanded=False):
                                for s in sources:
                                    title = s.get("title", "Untitled")
                                    file_ = s.get("file", "Unknown")
                                    page = s.get("page", 1)
                                    st.caption(f"**{title}** — {file_} (p. {page})")

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sections_checked": [s.get("title", "") for s in sources],
                            }
                        )
                    except Exception as e:
                        error_msg = f"Error: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})
else:
    st.info(
        "Upload and process documents to get started!\n\n"
        "Supported formats: PDF, TXT, Markdown\n\n"
        "This app uses:\n"
        "- PyMuPDF4LLM for document extraction\n"
        "- Llama.cpp for local LLM inference\n"
        "- LLM-based Find-Retrieve-Answer (Mozilla.ai blueprint)"
    )

st.markdown("---")
st.markdown(
    "<div style='text-align: center; font-size: 12px; color: gray;'>"
    "Local Document Q&A • "
    "<a href='https://blueprints.mozilla.ai/all-blueprints/"
    "query-structured-documents-using-a-lightweight-llm-workflow'>"
    "Mozilla.ai Blueprint</a>"
    "</div>",
    unsafe_allow_html=True,
)
