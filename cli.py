#!/usr/bin/env python3
"""
CLI for local-first document Q&A using PyMuPDF4LLM and Llama.cpp.
Implements the Mozilla.ai Find-Retrieve-Answer blueprint workflow.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from utils.document_processor import PyMuPDFDocumentProcessor
from utils.llama_cpp_manager import LlamaConfig, LlamaCppManager
from utils.ollama_manager import OllamaConfig, OllamaManager
from utils.qa_workflow import DocumentQAWorkflow


class DocumentQACLI:
    def __init__(self, config_path: str = "config.json"):
        with open(config_path) as f:
            self.config = json.load(f)

        for path_val in self.config.get("paths", {}).values():
            Path(path_val).mkdir(parents=True, exist_ok=True)

        self.processor = PyMuPDFDocumentProcessor(
            chunk_size=self.config["document_processing"]["chunk_size"],
            min_section_size=self.config["document_processing"]["min_section_size"],
        )
        self.llm_manager: Any = None
        self.workflow: Any = None

    def download_model(self) -> None:
        backend = self.config.get("llm_backend", "ollama")
        if backend == "ollama":
            ollama_cfg = self.config["model"].get("ollama", {})
            cfg = OllamaConfig(
                base_url=ollama_cfg.get("base_url", "http://localhost:11434"),
                model_name=ollama_cfg.get("model_name", "qwen2.5:7b"),
            )
            manager = OllamaManager(cfg)
            print(f"Pulling model '{cfg.model_name}' via Ollama...")
            if manager.ensure_model_available():
                print(f"✓ Model '{cfg.model_name}' is ready")
            else:
                print(f"Failed to pull model '{cfg.model_name}'")
                sys.exit(1)
        else:
            model_key = self.config["model"]["model_key"]
            models_folder = self.config["paths"]["models_folder"]
            dummy = LlamaCppManager(LlamaConfig(model_path=""))
            print(f"Downloading {model_key}...")
            model_path = dummy.download_model(model_key, models_folder)
            self.config["model"]["model_path"] = model_path
            print(f"Model ready at: {model_path}")

    def process_documents(self, folder_path: str | None = None) -> None:
        folder = folder_path or self.config["paths"]["documents_folder"]
        if not os.path.exists(folder):
            print(f"Folder not found: {folder}")
            return

        print(f"Processing documents from: {folder}")
        sections = self.processor.process_document_folder(folder)
        if not sections:
            print("No documents processed")
            return

        sections_dir = self.config["paths"]["sections_folder"]
        self.processor.save_sections_as_files(sections, sections_dir)
        self.processor.save_sections_to_json(sections, self.config["document_processing"]["save_sections_to"])
        print(f"Processed {len(sections)} sections")

    def setup_model(self) -> None:
        backend = self.config.get("llm_backend", "ollama")

        if backend == "llamacpp":
            model_path = self.config["model"]["model_path"]
            if not os.path.exists(model_path):
                print(f"Model not found: {model_path}")
                print("Use --download-model first or update config.json")
                sys.exit(1)

            mc = self.config["model"]
            llm_config = LlamaConfig(
                model_path=model_path,
                context_length=mc.get("context_length", 4096),
                max_tokens=mc.get("max_tokens", 1024),
                temperature=mc.get("temperature", 0.3),
                top_p=mc.get("top_p", 0.95),
                top_k=mc.get("top_k", 40),
                n_gpu_layers=mc.get("n_gpu_layers", 0),
                n_threads=mc.get("n_threads", 4),
                verbose=mc.get("verbose", False),
            )
            self.llm_manager = LlamaCppManager(llm_config)
            self.llm_manager.load_model()
        else:
            ollama_cfg = self.config["model"].get("ollama", {})
            ollama_config = OllamaConfig(
                base_url=ollama_cfg.get("base_url", "http://localhost:11434"),
                model_name=ollama_cfg.get("model_name", "qwen2.5:7b"),
                temperature=ollama_cfg.get("temperature", 0.3),
                top_p=ollama_cfg.get("top_p", 0.95),
                top_k=ollama_cfg.get("top_k", 40),
                context_length=ollama_cfg.get("context_length", 4096),
                max_tokens=ollama_cfg.get("max_tokens", 1024),
                timeout=ollama_cfg.get("timeout", 120),
            )
            self.llm_manager = OllamaManager(ollama_config)
            print(f"Connected to Ollama ({ollama_config.model_name})")

    def setup_workflow(self) -> None:
        sections_path = self.config["document_processing"]["save_sections_to"]
        if not os.path.exists(sections_path):
            raise RuntimeError("No processed sections found. Run --process first.")

        if self.llm_manager is None:
            raise RuntimeError("Model not loaded. Call setup_model() first.")

        with open(sections_path) as f:
            sections = json.load(f)

        wf = self.config.get("workflow", {})
        self.workflow = DocumentQAWorkflow(
            sections=sections,
            llm_manager=self.llm_manager,
            retrieval_top_k=wf.get("retrieval_top_k", 5),
            context_max_length=wf.get("context_max_length", 4000),
        )

    def ask_question(self, question: str) -> None:
        if self.workflow is None:
            raise RuntimeError("Workflow not set up.")
        result = self.workflow.answer_question(question)
        print(f"\nQuestion: {question}")
        print(f"Answer: {result.answer}")
        if result.sources:
            titles = [s.get("title", "Untitled") for s in result.sources]
            print(f"Sections used: {', '.join(titles)}")

    def interactive_mode(self) -> None:
        print("\nInteractive Mode - Type 'quit' to stop\n")
        while True:
            try:
                q = input("Q: ").strip()
                if q.lower() in ("quit", "exit", "q"):
                    break
                if q:
                    self.ask_question(q)
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")

    def list_models(self) -> None:
        backend = self.config.get("llm_backend", "ollama")
        if backend == "ollama":
            OllamaManager.list_available_models()
        else:
            dummy = LlamaCppManager(LlamaConfig(model_path=""))
            dummy.list_available_models()


def main():
    parser = argparse.ArgumentParser(
        description="Local-first document Q&A using PyMuPDF4LLM and Llama.cpp",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --download-model
  python cli.py --process documents/
  python cli.py --ask "What is the main topic?"
  python cli.py --interactive
  python cli.py --download-model --process documents/ --interactive
        """,
    )
    parser.add_argument("--config", default="config.json", help="Config file path")
    parser.add_argument("--download-model", action="store_true", help="Download model")
    parser.add_argument("--list-models", action="store_true", help="List models")
    parser.add_argument("--process", metavar="FOLDER", help="Process documents")
    parser.add_argument("--ask", metavar="QUESTION", help="Ask a question")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")

    args = parser.parse_args()

    try:
        cli = DocumentQACLI(args.config)

        if args.list_models:
            cli.list_models()
            return

        if args.download_model:
            cli.download_model()

        if args.process:
            cli.process_documents(args.process)
        else:
            sections_dir = cli.config["paths"]["sections_folder"]
            if not os.path.exists(sections_dir) or not list(Path(sections_dir).glob("*.txt")):
                print("No processed sections found. Use --process to process documents.")

        if args.ask or args.interactive:
            cli.setup_model()
            cli.setup_workflow()
            if args.ask:
                cli.ask_question(args.ask)
            if args.interactive:
                cli.interactive_mode()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
