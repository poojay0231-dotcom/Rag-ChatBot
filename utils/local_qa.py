"""
Enhanced RAG module with local-first Ollama integration.
Implements Find-Retrieve-Answer workflow from Mozilla.ai blueprint.
"""

import os
from typing import Any

from utils.document_processor import PyMuPDFDocumentProcessor
from utils.ollama_manager import OllamaConfig, OllamaManager, get_ollama_config_from_env
from utils.qa_workflow import DocumentQAWorkflow


class LocalDocumentQASystem:
    """
    Local-first document Q&A system using PyMuPDF4LLM and Ollama.
    Implements the lightweight RAG workflow without external API dependencies.
    """

    def __init__(
        self,
        ollama_config: OllamaConfig | None = None,
        sections_cache_path: str = "data/processed_sections.json",
        chunk_size: int = 1000,
        min_section_size: int = 100,
        retrieval_top_k: int = 5,
        context_max_length: int = 4000,
    ):
        """
        Initialize the local document Q&A system.

        Args:
            ollama_config: OllamaConfig instance (uses env vars if None)
            sections_cache_path: Path to cache processed sections
            chunk_size: Size of text chunks
            min_section_size: Minimum section size
            retrieval_top_k: Number of top sections to retrieve
            context_max_length: Maximum context length for prompts
        """
        # Initialize Ollama
        if ollama_config is None:
            ollama_config = get_ollama_config_from_env()

        self.ollama_config = ollama_config
        self.ollama_manager = OllamaManager(ollama_config)
        self.sections_cache_path = sections_cache_path

        # Initialize document processor
        self.doc_processor = PyMuPDFDocumentProcessor(chunk_size=chunk_size, min_section_size=min_section_size)

        # Initialize Q&A workflow (will be set when sections are loaded)
        self.qa_workflow: DocumentQAWorkflow | None = None
        self.sections: list[dict[str, Any]] | None = None

        # Configuration
        self.retrieval_top_k = retrieval_top_k
        self.context_max_length = context_max_length

    def load_or_process_documents(self, documents_folder: str, force_reprocess: bool = False) -> list[dict[str, Any]]:
        """
        Load documents from folder or use cached sections.

        Args:
            documents_folder: Path to folder containing documents
            force_reprocess: Force reprocessing even if cache exists

        Returns:
            List of processed sections
        """
        # Check if cache exists and is valid
        if not force_reprocess and os.path.exists(self.sections_cache_path):
            try:
                self.sections = self.doc_processor.load_sections_from_json(self.sections_cache_path)
                self._initialize_qa_workflow()
                print(f"✓ Loaded {len(self.sections)} sections from cache")
                return self.sections
            except Exception as e:
                print(f"Warning: Could not load cache: {e}. Reprocessing...")

        # Process documents from folder
        if not os.path.exists(documents_folder):
            raise FileNotFoundError(f"Documents folder not found: {documents_folder}")

        print(f"Processing documents from {documents_folder}...")
        self.sections = self.doc_processor.process_document_folder(documents_folder)

        # Save to cache
        os.makedirs(os.path.dirname(self.sections_cache_path) or ".", exist_ok=True)
        self.doc_processor.save_sections_to_json(self.sections, self.sections_cache_path)

        self._initialize_qa_workflow()
        return self.sections

    def _initialize_qa_workflow(self):
        """Initialize the Q&A workflow with current sections."""
        if not self.sections:
            raise RuntimeError("No sections available. Load documents first.")

        self.qa_workflow = DocumentQAWorkflow(
            sections=self.sections,
            llm_manager=self.ollama_manager,
            retrieval_top_k=self.retrieval_top_k,
            context_max_length=self.context_max_length,
        )

    def answer_question(self, question: str) -> dict[str, Any]:
        """
        Answer a question based on loaded documents.

        Args:
            question: User's question

        Returns:
            Dictionary with answer, sources, confidence, and metadata
        """
        if self.qa_workflow is None:
            raise RuntimeError("No documents loaded. Call load_or_process_documents() first.")

        try:
            result = self.qa_workflow.answer_question(question)
            return {
                "answer": result.answer,
                "sources": result.sources,
                "confidence": result.confidence,
                "retrieval_info": result.retrieval_info,
            }
        except Exception as e:
            return {
                "answer": f"Error answering question: {e!s}",
                "sources": [],
                "confidence": 0.0,
                "retrieval_info": {"error": str(e)},
            }

    def stream_answer_question(self, question: str):
        """
        Answer a question with streaming output.

        Args:
            question: User's question

        Yields:
            Tuples of (text_chunk, sources, metadata)
        """
        if self.qa_workflow is None:
            raise RuntimeError("No documents loaded. Call load_or_process_documents() first.")

        try:
            yield from self.qa_workflow.stream_answer_question(question)
        except Exception as e:
            yield f"Error: {e!s}", [], {"error": str(e)}

    def get_system_info(self) -> dict[str, Any]:
        """Get system information."""
        return {
            "ollama": self.ollama_manager.get_model_info(),
            "documents_loaded": len(self.sections) if self.sections else 0,
            "retrieval_top_k": self.retrieval_top_k,
            "context_max_length": self.context_max_length,
        }

    def ensure_ready(self) -> bool:
        """
        Ensure the system is ready (Ollama running, model available, documents loaded).

        Returns:
            True if ready, False otherwise
        """
        # Check Ollama connection
        if not self.ollama_manager._check_connection():
            print("Error: Cannot connect to Ollama server")
            return False

        # Ensure model is available
        if not self.ollama_manager.ensure_model_available():
            print(f"Error: Could not load model {self.ollama_config.model_name}")
            return False

        # Check if documents are loaded
        if self.sections is None or len(self.sections) == 0:
            print("Warning: No documents loaded yet")
            return False

        return True


# Global instance
_qa_system: LocalDocumentQASystem | None = None


def initialize_qa_system(
    ollama_config: OllamaConfig | None = None,
    documents_folder: str = "documents",
    sections_cache_path: str = "data/processed_sections.json",
    **kwargs,
) -> LocalDocumentQASystem:
    """
    Initialize the global Q&A system.

    Args:
        ollama_config: Ollama configuration
        documents_folder: Path to documents folder
        sections_cache_path: Path to cache file
        **kwargs: Additional arguments for LocalDocumentQASystem

    Returns:
        Initialized LocalDocumentQASystem instance
    """
    global _qa_system

    _qa_system = LocalDocumentQASystem(ollama_config=ollama_config, sections_cache_path=sections_cache_path, **kwargs)

    # Load or process documents
    if os.path.exists(documents_folder):
        _qa_system.load_or_process_documents(documents_folder)

    return _qa_system


def get_qa_system() -> LocalDocumentQASystem:
    """Get the global Q&A system instance."""
    global _qa_system

    if _qa_system is None:
        raise RuntimeError("Q&A system not initialized. Call initialize_qa_system() first.")

    return _qa_system


def ask_question(question: str) -> dict[str, Any]:
    """
    Ask a question using the global Q&A system.

    Args:
        question: User's question

    Returns:
        Dictionary with answer and metadata
    """
    system = get_qa_system()
    return system.answer_question(question)


def stream_question(question: str):
    """
    Ask a question with streaming output.

    Args:
        question: User's question

    Yields:
        Text chunks and metadata
    """
    system = get_qa_system()
    yield from system.stream_answer_question(question)
