"""
Example usage of the local-first document Q&A system.
Demonstrates Python API, CLI, and Streamlit interfaces.
"""

import json
import os
from pathlib import Path


def example_python_api():
    """Demonstrate using the system as a Python library."""
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Python API")
    print("=" * 60 + "\n")

    from utils.document_processor import PyMuPDFDocumentProcessor
    from utils.llama_cpp_manager import LlamaConfig, LlamaCppManager
    from utils.qa_workflow import DocumentQAWorkflow

    with open("config.json") as f:
        config = json.load(f)

    print("Step 1: Processing documents...")
    processor = PyMuPDFDocumentProcessor(
        chunk_size=config["document_processing"]["chunk_size"],
        min_section_size=config["document_processing"]["min_section_size"],
    )

    sample_doc = "documents/sample.txt"
    Path("documents").mkdir(exist_ok=True)
    if not os.path.exists(sample_doc):
        with open(sample_doc, "w") as f:
            f.write("""# Machine Learning Basics

## What is Machine Learning?

Machine Learning is a subset of artificial intelligence that enables
systems to learn from data without being explicitly programmed.

### Types of Machine Learning

1. Supervised Learning - Learning from labeled data
2. Unsupervised Learning - Finding patterns in unlabeled data
3. Reinforcement Learning - Learning through rewards and penalties

## Neural Networks

Neural networks are inspired by biological neurons and consist of
interconnected nodes (neurons) that process information.

### Components

- Input layer: Receives data
- Hidden layers: Process information
- Output layer: Produces predictions
""")

    sections = processor.process_document_folder("documents/")
    sections_dir = "data/sections"
    processor.save_sections_as_files(sections, sections_dir)
    print(f"Processed {len(sections)} sections")

    print("\nStep 2: Loading model...")
    model_path = config["model"]["model_path"]
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Download with: python cli.py --download-model")
        return

    llm_config = LlamaConfig(
        model_path=model_path,
        context_length=config["model"]["context_length"],
        max_tokens=config["model"]["max_tokens"],
        temperature=config["model"]["temperature"],
        n_gpu_layers=config["model"]["n_gpu_layers"],
    )
    llm_manager = LlamaCppManager(llm_config)
    llm_manager.load_model()

    print("\nStep 3: Setting up Q&A workflow...")
    workflow = DocumentQAWorkflow(
        llm_manager=llm_manager,
        sections_dir=sections_dir,
    )

    print("\nStep 4: Asking questions...\n")
    questions = [
        "What is machine learning?",
        "Name the types of machine learning",
        "What are neural networks?",
    ]

    for question in questions:
        print(f"Q: {question}")
        result = workflow.answer_question(question)
        print(f"A: {result.answer[:200] if result.answer else result.result}")
        print(f"   Sections checked: {result.sections_checked}")
        print()

    llm_manager.unload_model()
    print("Done!")


def example_context_manager():
    """Demonstrate safe resource management with context manager."""
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Context Manager (Automatic Cleanup)")
    print("=" * 60 + "\n")

    import json

    from utils.llama_cpp_manager import LlamaConfig, LlamaCppContextManager

    with open("config.json") as f:
        config = json.load(f)

    model_path = config["model"]["model_path"]
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    llm_config = LlamaConfig(model_path=model_path)

    with LlamaCppContextManager(llm_config) as llm_manager:
        print("Model loaded via context manager")
        prompt = "What is artificial intelligence? (answer in one sentence)"
        result = llm_manager.generate(prompt)
        print(f"\nQ: {prompt}")
        print(f"A: {result}")

    print("\nModel automatically unloaded")


def example_cli():
    """Show CLI usage examples."""
    print("\n" + "=" * 60)
    print("EXAMPLE 3: CLI Usage")
    print("=" * 60 + "\n")

    examples = [
        ("Download model", "python cli.py --download-model"),
        ("List models", "python cli.py --list-models"),
        ("Process documents", "python cli.py --process documents/"),
        ("Ask a question", "python cli.py --ask 'What is X?'"),
        ("Interactive mode", "python cli.py --interactive"),
        ("Full workflow", "python cli.py --download-model --process documents/ --interactive"),
    ]

    for desc, cmd in examples:
        print(f"  {desc}")
        print(f"    $ {cmd}\n")


def example_streamlit():
    """Show Streamlit UI usage."""
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Streamlit UI")
    print("=" * 60 + "\n")

    print("Start the web interface:")
    print("  $ streamlit run app_local.py")
    print("\nThen:")
    print("  1. Upload PDF, TXT, or Markdown files in the sidebar")
    print("  2. Click 'Process Documents'")
    print("  3. Ask questions in the chat box")


def example_configuration():
    """Show configuration options."""
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Configuration")
    print("=" * 60 + "\n")

    with open("config.json") as f:
        config = json.load(f)

    print("Current configuration:\n")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    import sys

    print("\n" + "=" * 60)
    print("Local Document Q&A - Examples")
    print("=" * 60)

    print("""
Run examples:
  1. Show CLI usage:          python examples.py cli
  2. Show Streamlit usage:    python examples.py streamlit
  3. Show configuration:      python examples.py config
  4. Context manager:         python examples.py context
  5. Full Python API demo:    python examples.py api

Run all:
  python examples.py all
""")

    if len(sys.argv) > 1:
        example_type = sys.argv[1].lower()
    else:
        example_type = input("Choose example (cli/streamlit/config/context/api/all): ").lower()

    if example_type in ("cli", "all"):
        example_cli()
    if example_type in ("streamlit", "all"):
        example_streamlit()
    if example_type in ("config", "all"):
        example_configuration()
    if example_type in ("context", "all"):
        try:
            example_context_manager()
        except Exception as e:
            print(f"Could not run context manager example: {e}")
    if example_type in ("api", "all"):
        try:
            example_python_api()
        except Exception as e:
            print(f"Could not run Python API example: {e}")
    if example_type not in ("cli", "streamlit", "config", "context", "api", "all"):
        print(f"Unknown example: {example_type}")
