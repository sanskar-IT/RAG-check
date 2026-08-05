# Archive — Local Document Intelligence

A 100% offline Retrieval-Augmented Generation (RAG) system with cross-encoder re-ranking. Upload documents, ask questions, get answers grounded in your data. Nothing leaves your machine.

---

## System Architecture

### How RAG Works in This Project

```mermaid
flowchart TB
    subgraph Ingestion["Document Ingestion"]
        PDF["PDF File"] -->|PyMuPDFLoader| SPLIT[/"Text Splitter\nRecursiveCharacterTextSplitter"/]
        IMG["Image File"] -->|Tesseract OCR\npytesseract| SPLIT
        TXT["Pasted Text"] -->|Direct Input| SPLIT
        SPLIT -->|chunk_size=400\noverlap=100| CHUNKS["Text Chunks"]
    end

    subgraph Embedding["Embedding & Storage"]
        CHUNKS -->|mxbai-embed-large| EMB["Ollama Embedding\nFunction"]
        EMB -->|cosine similarity| VS[("Vector Store\nChromaDB / SQLite")]
    end

    subgraph Retrieval["Query & Retrieval"]
        Q["User Question"] -->|mxbai-embed-large| QEMB["Query Embedding"]
        QEMB -->|top-50 results| VS
        VS -->|raw chunks| FILTER{"Document\nScope Filter"}
        FILTER -->|filtered pool| RERANK["Cross-Encoder\nRe-ranker\nms-marco-MiniLM-L-6-v2"]
        RERANK -->|top-3 chunks| CONTEXT["Relevant Context"]
    end

    subgraph Generation["Response Generation"]
        CONTEXT -->|grounded prompt| LLM["Ollama LLM\nlfm2.5-thinking:latest"]
        LLM -->|streaming| OUT["Chat Response\nin Streamlit UI"]
    end

    style Ingestion fill:#1c1815,stroke:#c8963e,color:#d6cfc4
    style Embedding fill:#1c1815,stroke:#6b8f71,color:#d6cfc4
    style Retrieval fill:#1c1815,stroke:#c8963e,color:#d6cfc4
    style Generation fill:#1c1815,stroke:#6b8f71,color:#d6cfc4
```

### Project File Map

```mermaid
flowchart LR
    ROOT["📁 llm-rag-with-reranker-demo"]

    ROOT --> APP["app.py\nMain Application"]
    ROOT --> REQ["requirements.txt\nDependencies"]
    ROOT --> MAKE["Makefile\nBuild Automation"]
    ROOT --> README["README.md\nThis File"]
    ROOT --> CI[".github/workflows\nci.yml"]
    ROOT --> SCRATCH["scratch/\ntest_rag.py"]
    ROOT --> STORE["*.db files\nVector Stores"]

    subgraph APPMOD["app.py Modules"]
        direction TB
        M1["Document Processing\nprocess_document()\nextract_text_from_image()\nchunks_from_text()"]
        M2["Vector Operations\nget_vector_collection()\nadd_to_vector_collection()\nquery_collection()"]
        M3["Retrieval & Generation\nre_rank_cross_encoders()\ncall_llm()"]
        M4["Session State\nget_ingested_docs()\nget_chat_messages()\nfilter_docs_by_selected()"]
        M5["UI Layer\nStreamlit Components\nCustom CSS Theme"]
    end

    APP --> APPMOD

    subgraph DEPS["requirements.txt"]
        direction TB
        D1["streamlit — Web UI"]
        D2["ollama — Local inference"]
        D3["chromadb — Vector database"]
        D4["sentence-transformers — Re-ranking"]
        D5["PyMuPDF — PDF parsing"]
        D6["pytesseract + Pillow — OCR"]
        D7["langchain-community — Text splitting"]
        D8["ruff — Linting"]
    end

    REQ --> DEPS

    style ROOT fill:#14110f,stroke:#c8963e,color:#d6cfc4
    style APP fill:#1c1815,stroke:#c8963e,color:#d6cfc4
    style REQ fill:#1c1815,stroke:#6b8f71,color:#d6cfc4
    style MAKE fill:#1c1815,stroke:#6b8f71,color:#d6cfc4
    style APPMOD fill:#252220,stroke:#4a4035,color:#d6cfc4
    style DEPS fill:#252220,stroke:#4a4035,color:#d6cfc4
```

### Data Flow: File-by-File

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            DOCUMENT INGESTION                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   PDF/Image/Text                                                           │
│        │                                                                    │
│        ▼                                                                    │
│   ┌─────────────┐     ┌──────────────────┐     ┌─────────────────────┐     │
│   │ app.py       │     │ requirements.txt  │     │ External Services   │     │
│   │              │     │                   │     │                     │     │
│   │ PyMuPDF ─────┼────▶│ PyMuPDF==1.24.14  │     │                     │     │
│   │ pytesseract ─┼────▶│ pytesseract       │────▶│ Tesseract OCR       │     │
│   │              │     │   ==0.3.11        │     │ (system install)    │     │
│   │              │     │ Pillow==10.4.0    │     │                     │     │
│   └──────┬───────┘     └───────────────────┘     └─────────────────────┘     │
│          │                                                                  │
│          ▼                                                                  │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │ langchain_community.RecursiveCharacterTextSplitter              │       │
│   │ (chunk_size=400, overlap=100)                                   │       │
│   └──────────────────────────┬──────────────────────────────────────┘       │
│                              │                                              │
│                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │ OllamaEmbeddingFunction (mxbai-embed-large:latest)              │       │
│   │ → Converts each chunk to a dense vector                         │       │
│   └──────────────────────────┬──────────────────────────────────────┘       │
│                              │                                              │
│                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │ chromadb.Collection (or SimpleChromaDB fallback)                │       │
│   │ → Stores: id, document, metadata, embedding                     │       │
│   │ → Persisted to ./demo-rag-chroma/ or ./*_store.db                │       │
│   └─────────────────────────────────────────────────────────────────┘       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                              QUERY PIPELINE                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   User Question                                                            │
│        │                                                                    │
│        ▼                                                                    │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │ 1. EMBED QUESTY                                                 │       │
│   │    OllamaEmbeddingFunction(question) → query vector             │       │
│   └──────────────────────────┬──────────────────────────────────────┘       │
│                              │                                              │
│                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │ 2. VECTOR SEARCH                                                │       │
│   │    collection.query(query, n_results=50)                         │       │
│   │    → Top 50 most similar chunks (cosine similarity)             │       │
│   └──────────────────────────┬──────────────────────────────────────┘       │
│                              │                                              │
│                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │ 3. DOCUMENT SCOPE FILTER                                        │       │
│   │    filter_docs_by_selected()                                    │       │
│   │    → Keep only chunks from user-selected documents              │       │
│   └──────────────────────────┬──────────────────────────────────────┘       │
│                              │                                              │
│                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │ 4. CROSS-ENCODER RE-RANKING                                     │       │
│   │    CrossEncoder('ms-marco-MiniLM-L-6-v2')                       │       │
│   │    → Re-scores each chunk against the question                  │       │
│   │    → Selects top 3 most relevant chunks                         │       │
│   └──────────────────────────┬──────────────────────────────────────┘       │
│                              │                                              │
│                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │ 5. LLM GENERATION                                               │       │
│   │    ollama.chat(model='lfm2.5-thinking:latest')                  │       │
│   │    → System prompt + context + question → streamed response     │       │
│   └──────────────────────────┬──────────────────────────────────────┘       │
│                              │                                              │
│                              ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │ 6. UI RENDER                                                    │       │
│   │    st.chat_message() + st.expander("Source Excerpts")           │       │
│   │    → Displays answer and retrieved source documents             │       │
│   └─────────────────────────────────────────────────────────────────┘       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
llm-rag-with-reranker-demo/
├── app.py                    # Main application — all backend + UI logic
├── requirements.txt          # All dependencies (production + dev)
├── Makefile                  # Build/run/lint automation
├── README.md                 # This file
├── .github/
│   └── workflows/
│       └── ci.yml            # GitHub Actions CI (ruff linting)
├── scratch/
│   └── test_rag.py           # Validation script for Ollama + vector store
├── .venv/                    # Python virtual environment
├── demo-rag-chroma/          # ChromaDB persistence directory (if available)
└── *_store.db                # SQLite fallback vector stores
```

---

## Key Features

- **100% Local & Private** — No data leaves your machine. All inference, embedding, and re-ranking runs locally via Ollama.
- **Archive UI** — Distinctive scholarly reading-room theme. Not a generic AI chat wrapper.
- **Multi-Modal Ingestion** — PDFs (PyMuPDF), images (Tesseract OCR), and pasted text.
- **Document Scope Control** — Toggle individual documents on/off to narrow retrieval.
- **Cross-Encoder Re-ranking** — `ms-marco-MiniLM-L-6-v2` re-scores results before LLM generation for higher answer quality.
- **Pure-Python Fallback** — Auto-switches to SQLite + NumPy vector store if ChromaDB fails to import (Windows-friendly).
- **Streaming Responses** — Token-by-token output in the chat interface.
- **Source Excerpts** — Expandable panel shows exactly which document passages grounded the answer.

---

## Prerequisites

1. **Python 3.10–3.12** (added to PATH)
2. **Ollama** — [ollama.com/download](https://ollama.com/download)
3. **Tesseract OCR** — Required for image text extraction
   - Windows: `choco install tesseract` or download from [tesseract-ocr.github.io](https://tesseract-ocr.github.io/tessdoc/)
   - Linux: `sudo apt-get install tesseract-ocr`

---

## Offline Preparation

Pull models while connected to the internet:

```powershell
ollama pull lfm2.5-thinking:latest
ollama pull mxbai-embed-large:latest
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
```

---

## Setup & Run

```powershell
cd C:\Users\Sanskar\Documents\llm-rag-with-reranker-demo
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama serve
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Models Used

| Component | Model | Purpose |
|-----------|-------|---------|
| LLM | `lfm2.5-thinking:latest` | Answer generation |
| Embeddings | `mxbai-embed-large:latest` | Vector encoding |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Relevance re-scoring |

---

## FAQ

**Q: ChromaDB fails to install on Windows?**
A: The app auto-falls back to `SimpleChromaDB` (SQLite + NumPy). No compiler needed.

**Q: Tesseract not found when uploading images?**
A: Install Tesseract OCR and ensure it's on your system PATH.

**Q: Empty results when querying?**
A: Upload and ingest documents first. The vector store must contain chunks before retrieval works.
