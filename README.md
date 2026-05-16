# 🔮 CodeSage

AI assistant for source code analysis using NLP, RAG, and LLM.

## Stack

| Component | Technology |
|-----------|------------|
| UI | Gradio 4.x |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector Store | FAISS (CPU) |
| RAG Pipeline | LangChain |
| LLM | Ollama (`codellama`) |
| Code Parsing | Pygments |

## Features

- Upload `.py`, `.js`, `.java`, `.cpp`, `.c`, `.ts`, `.go`, `.rs` files
- Automatic code chunking with overlap
- Semantic search over code using FAISS
- Chat-based Q&A powered by local LLM
- Quick actions: Find Bugs · Explain Code · Suggest Improvements · Generate Docs

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

## Setup

```bash
# 1. Clone / enter project directory
cd codesage

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull LLM model via Ollama
ollama pull codellama

# 5. Start Ollama (if not already running)
ollama serve &

# 6. Run CodeSage
python app.py
```

Open browser at: **http://localhost:7860**

## Usage

1. Click **Upload Source Files** → select one or more code files
2. Click **🚀 Analyze Files** → system parses, chunks, and indexes code
3. Use **Quick Action** buttons or type a custom question
4. Chat with CodeSage about your code

## Project Structure

```
codesage/
├── app.py           # Gradio UI + event wiring
├── analyzer.py      # File reading, Pygments parsing, chunking
├── rag_engine.py    # FAISS index, embedding, Ollama LLM call
├── prompts.py       # Prompt templates + intent routing
├── requirements.txt
└── README.md
```

## Configuration

Edit `rag_engine.py` to change models:

```python
EMBED_MODEL = "all-MiniLM-L6-v2"   # embedding model
OLLAMA_MODEL = "codellama"          # LLM (must be pulled via ollama pull)
TOP_K = 5                           # retrieved chunks per query
```

Edit `analyzer.py` to change chunking:

```python
CHUNK_SIZE = 40    # lines per chunk
CHUNK_OVERLAP = 5  # overlap lines between consecutive chunks
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `LLM error: connection refused` | Run `ollama serve` in a separate terminal |
| Model not found | Run `ollama pull codellama` |
| Slow first query | Embeddings warm up on first use; subsequent queries are fast |
| No chunks extracted | Ensure files are UTF-8 and non-empty |
