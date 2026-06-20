# Local-First Document Q&A with PyMuPDF4LLM & Llama.cpp

A lightweight, fully-offline document question-answering system inspired by the [Mozilla.ai lightweight RAG blueprint](https://blueprints.mozilla.ai/all-blueprints/query-structured-documents-using-a-lightweight-llm-workflow).

## Features

✨ **Fully Local & Offline** - Everything runs on your machine, no API calls required
📄 **PyMuPDF4LLM** - Smart document extraction with heading hierarchy preservation
⚡ **Llama.cpp** - Efficient inference with GGUF-quantized models
🎯 **Find-Retrieve-Answer** - Lightweight RAG workflow (simpler than traditional RAG)
💻 **Multi-Interface** - CLI, Streamlit UI, and Python API
🔧 **Configurable** - Easy JSON-based configuration
📚 **Multiple Formats** - Supports PDF, TXT, and Markdown files

## Architecture

```
┌─────────────────────┐
│  Document Input     │  (PDF, TXT, MD)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ PyMuPDF4LLM         │  Extract + Parse structure
│ Document Processor  │  Maintain heading hierarchy
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Section Chunking    │  Split by size, preserve context
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ JSON Persistence    │  Save for reuse
└──────────┬──────────┘
           │
           ▼
┌──────────────────────────────────────────┐
│  Find-Retrieve-Answer Workflow           │
├──────────────────────────────────────────┤
│ 1. FIND: Extract query terms, build      │
│    inverted index of documents           │
│                                          │
│ 2. RETRIEVE: Score sections by term      │
│    matches (TF-IDF-like scoring)         │
│                                          │
│ 3. ANSWER: Format top-K sections +       │
│    query into prompt, generate answer    │
│    with Llama.cpp                        │
└──────────┬───────────────────────────────┘
           │
           ▼
┌─────────────────────┐
│ Answer + Sources    │  Formatted results
└─────────────────────┘
```

## Installation

### Prerequisites

- **Python 3.10+**
- **RAM**: Minimum 8GB (12GB+ recommended for 7B models)
- **Disk**: 10GB for model + documents
- **OS**: Windows, macOS, or Linux

### 1. Clone Repository

```bash
cd streamlit-rag-chatbot
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
# Core dependencies for local-first Q&A
pip install -r requirements_local.txt

# On Windows with GPU support (optional)
# pip install llama-cpp-python --force-reinstall --no-cache-dir
```

### 4. Download a Model

Models are GGUF-quantized for efficient inference. Recommended options:

- **Qwen 2.5 7B Instruct** (4.6GB) - Best all-rounder ⭐
- **Mistral 7B Instruct** (4.9GB) - Fast and capable
- **Llama 2 7B Chat** (3.8GB) - Reliable classic

**Option A: CLI Download**
```bash
python cli.py --download-model
```

**Option B: Manual Download**
Download directly from [Hugging Face](https://huggingface.co/search/models?library=gguf&sort=likes) and place in `models/` folder.

## Quick Start

### 1. CLI Interface

```bash
# First time setup (download model + process documents)
python cli.py --download-model --process documents/ --interactive

# Just ask a question
python cli.py --ask "What is the main topic?"

# Interactive mode
python cli.py -i

# List available models
python cli.py --list-models
```

### 2. Streamlit UI

```bash
streamlit run app_local.py
```

Then:
1. Upload PDF/TXT/MD files in the sidebar
2. Click "Process Documents"
3. Type questions in the chat box

### 3. Python API

```python
from utils.document_processor import PyMuPDFDocumentProcessor
from utils.llama_cpp_manager import LlamaCppManager, LlamaConfig
from utils.qa_workflow import DocumentQAWorkflow
import json

# Load config
with open("config.json") as f:
    config = json.load(f)

# Process documents
processor = PyMuPDFDocumentProcessor()
sections = processor.process_document_folder("documents/")

# Set up model
llm_config = LlamaConfig(
    model_path="models/qwen2.5-7b-instruct-q4_k_m.gguf",
    n_gpu_layers=0  # Use CPU, set to -1 for all GPU layers
)
llm_manager = LlamaCppManager(llm_config)
llm_manager.load_model()

# Create workflow
workflow = DocumentQAWorkflow(
    sections=sections,
    llm_manager=llm_manager,
    retrieval_top_k=5
)

# Ask a question
result = workflow.answer_question("What is the main topic?")
print(result.answer)
print("Sources:", result.sources)
```

## Configuration

Edit `config.json` to customize behavior:

```json
{
  "model": {
    "model_key": "qwen2.5-7b-instruct",
    "model_path": "models/qwen2.5-7b-instruct-q4_k_m.gguf",
    "context_length": 4096,
    "max_tokens": 1024,
    "temperature": 0.3,
    "n_gpu_layers": 0
  },
  "document_processing": {
    "chunk_size": 1000,
    "min_section_size": 100
  },
  "retrieval": {
    "top_k": 5,
    "context_max_length": 4000
  }
}
```

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_size` | 1000 | Max characters per chunk |
| `top_k` | 5 | Number of sections to retrieve |
| `temperature` | 0.3 | Lower = more deterministic |
| `n_gpu_layers` | 0 | 0 = CPU only, -1 = all available GPU |
| `context_length` | 4096 | Model's context window |

## Workflow Explanation

### Find Phase
```
Query: "How does machine learning work?"
↓
Extract terms: ["machine", "learning", "work"]
Build inverted index: term → [section_ids]
```

### Retrieve Phase
```
Score sections by term matches:
  Section 1: 3 matches (machine + learning + work) → Score: 1.0
  Section 2: 2 matches (machine + learning) → Score: 0.67
  Section 3: 1 match (work) → Score: 0.33
↓
Return top-5 sections
```

### Answer Phase
```
Format prompt:
  [Context from top sections]
  Question: How does machine learning work?
  Answer: [LLM generates response]
```

## Performance Tips

### Faster Inference
- Use **Q4_K_M quantization** (4-5GB models)
- Set `n_gpu_layers=-1` if you have NVIDIA/AMD GPU
- Reduce `context_length` if memory is limited
- Use smaller models (3-7B range)

### Faster Document Processing
- Process large PDFs in batches
- Pre-process and save sections to JSON for reuse
- Use `min_section_size` to filter tiny sections

### Better Answers
- Increase `top_k` retrieval for more context
- Use longer `context_length` (up to 8192)
- Experiment with `temperature` (lower = more focused)
- Ensure documents are well-structured with headings

## Supported Document Formats

### PDF
- Uses PyMuPDF4LLM for intelligent extraction
- Preserves heading hierarchy and structure
- Handles tables, images (as context), and text

### Markdown
- Parsed by heading levels (# to ######)
- Maintains structure for better retrieval

### Plain Text
- Treated as single document
- No heading hierarchy

## Troubleshooting

### Issue: Model won't load
**Solution**: Ensure model path exists, has read permissions, and is in GGUF format
```bash
# Check if model exists
ls -la models/
```

### Issue: Out of memory (OOM)
**Solution**: 
- Use smaller model or quantization (Q4 instead of Q5)
- Reduce `context_length` in config
- Set `n_gpu_layers=0` to use CPU

### Issue: Slow inference on CPU
**Solution**:
- Enable GPU acceleration (`n_gpu_layers=-1`)
- Use quantized models (Q4_K_M)
- Reduce `max_tokens` if generating too long

### Issue: Poor answer quality
**Solution**:
- Check document quality and structure
- Increase `top_k` for more retrieval context
- Use higher quality model (Qwen > Mistral > Llama 2)
- Ensure documents have clear headings

## Development

### Project Structure
```
streamlit-rag-chatbot/
├── cli.py                       # CLI interface
├── app_local.py                # Streamlit UI
├── config.json                 # Configuration
├── requirements_local.txt      # Dependencies
├── utils/
│   ├── document_processor.py   # PyMuPDF4LLM wrapper
│   ├── llama_cpp_manager.py    # Llama.cpp manager
│   ├── qa_workflow.py          # Find-Retrieve-Answer
│   └── prompt.py               # Prompt templates
├── documents/                  # Place docs here
├── models/                     # GGUF models
├── data/                       # Processed sections JSON
└── uploads/                    # Temporary uploads
```

### Adding New Components

**Custom Prompt Template**
```python
# In utils/qa_workflow.py
class PromptBuilder:
    QA_PROMPT_TEMPLATE = """Your custom template here"""
```

**Custom Retrieval Strategy**
```python
# In utils/qa_workflow.py
class DocumentRetriever:
    def retrieve(self, query, top_k=5):
        # Implement your retrieval logic
        pass
```

## References

- [Mozilla.ai Lightweight RAG Blueprint](https://blueprints.mozilla.ai/all-blueprints/query-structured-documents-using-a-lightweight-llm-workflow)
- [PyMuPDF4LLM Documentation](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/index.html)
- [Llama.cpp GitHub](https://github.com/ggerganov/llama.cpp)
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)

## License

Apache 2.0 - Based on Mozilla.ai blueprint

## Acknowledgments

- Mozilla.ai for the lightweight RAG blueprint
- Llama.cpp for efficient inference
- PyMuPDF for document processing
