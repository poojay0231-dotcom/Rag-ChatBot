# Local Document Q&A

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![Ruff](https://img.shields.io/badge/linted%20with-ruff-orange)](https://github.com/astral-sh/ruff)
[![Mypy](https://img.shields.io/badge/type%20checked-mypy-blue)](https://mypy-lang.org)
[![Tests](https://img.shields.io/badge/tests-pytest-green)](https://pytest.org)

Fully offline document Q&A using PyMuPDF4LLM, Ollama, and/or Llama.cpp. Inspired by the [Mozilla.ai lightweight RAG blueprint](https://blueprints.mozilla.ai/all-blueprints/query-structured-documents-using-a-lightweight-llm-workflow).

- **No API keys** — everything runs locally
- **Dual backend** — Ollama or llama.cpp (GGUF models)
- **Multi-interface** — Streamlit web UI, CLI, and Python API
- **Formats** — PDF, TXT, Markdown
- **Pre-commit** — linting, formatting, type checking, and tests on every commit

## Quick Start

```bash
# Install
pip install -r requirements_local.txt

# Using Ollama (default)
ollama pull llama3.2
streamlit run app_ollama.py

# Or using llama.cpp with a GGUF model
streamlit run app_local.py
```

## Interfaces

| Interface | Command |
|-----------|---------|
| Web UI (Ollama) | `streamlit run app_ollama.py` |
| Web UI (llama.cpp) | `streamlit run app_local.py` |
| CLI | `python cli.py --interactive` |
| Python API | `python examples.py api` |

## Project Structure

```
├── app_ollama.py              # Streamlit UI (Ollama backend)
├── app_local.py               # Streamlit UI (dual backend)
├── cli.py                     # CLI interface
├── config.json                # Configuration
├── utils/
│   ├── document_processor.py  # PDF/TXT/MD extraction via PyMuPDF4LLM
│   ├── ollama_manager.py      # Ollama API wrapper
│   ├── llama_cpp_manager.py   # Llama.cpp wrapper for GGUF models
│   ├── qa_workflow.py         # Find-Retrieve-Answer workflow
│   └── local_qa.py            # High-level orchestrator
├── tests/                     # Unit tests (pytest)
├── pyproject.toml             # Tool config (ruff, mypy, pytest)
└── .pre-commit-config.yaml    # Pre-commit hooks
```

## Quality

Pre-commit runs automatically on every commit with four stages:

| Stage | Tool | What it checks |
|-------|------|----------------|
| Linting | `ruff` | Code quality, unused imports, bugs |
| Formatting | `ruff format` | Consistent code style |
| Type checking | `mypy` | Type annotation correctness |
| Tests | `pytest` | 23+ unit tests pass |

```bash
# Run manually
pre-commit run --all-files
```

## Documentation

- [Detailed README](README_LOCAL.md) — full installation, configuration, troubleshooting
- [Features Reference](FEATURES.md) — feature matrix, advanced usage
- [Implementation Summary](IMPLEMENTATION_SUMMARY.md) — architecture details

## License

Apache 2.0 — Based on [Mozilla.ai blueprint](https://blueprints.mozilla.ai/all-blueprints/query-structured-documents-using-a-lightweight-llm-workflow)
