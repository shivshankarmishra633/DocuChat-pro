# DocuChat Pro

**DocuChat Pro** is a production-style Retrieval-Augmented Generation (RAG) chatbot built in Python that answers user questions **strictly from uploaded PDF documents** with verified page-level citations (`[Source: <filename>, Page <page_number>]`).

---

## Key Features

- **Multi-PDF Ingestion & Deduplication (`PyMuPDF`)**: Extracts text page-by-page, preserves original 1-based page numbers and sanitized filenames, skips empty pages, detects scanned/image-only PDFs with clear OCR guidance, and prevents duplicate ingestion via SHA-256 document hashing.
- **Token-Measured Chunking (`LangChain` + `tiktoken`)**: Splits text within page boundaries using `RecursiveCharacterTextSplitter` measured explicitly in **tokens** (`cl100k_base`, default `500` tokens with `75`-token overlap) so page provenance is never lost across page breaks.
- **Dense Semantic Search (`BAAI/bge-small-en-v1.5` + `ChromaDB`)**: Encodes passages in normalized batches and applies official BGE retrieval query instructions (`Represent this sentence for searching relevant passages: `) against a persistent cosine-similarity ChromaDB collection.
- **Sparse Lexical Search (`rank-bm25`)**: Synchronized `BM25Okapi` keyword index for exact terminology, acronyms, IDs, and numbers.
- **Hybrid Retrieval via Reciprocal Rank Fusion (RRF)**: Combines dense semantic rankings and sparse BM25 rankings using RRF (`1 / (k + rank)`), deduplicating chunks while preserving individual component scores.
- **Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)**: Jointly scores `(query, passage)` pairs to select the top-k highest-precision passages before LLM generation.
- **Strict Grounding, Hallucination Refusal & Prompt-Injection Defense**:
  - Treats all PDF content as untrusted data inside `<retrieved_context>` tags and neutralizes embedded prompt-injection patterns.
  - Verifies every inline citation against retrieved chunks and strips fabricated citations.
  - Returns the exact fallback when supporting evidence is insufficient:
    > `I don't know. The uploaded documents do not contain sufficient information to answer this question.`
- **Conversational Memory & Follow-Up Rewriting**: Rewrites context-dependent follow-up questions into standalone search queries without letting chat history act as unverified factual evidence.
- **RAGAS Evaluation Suite**: Measures **Faithfulness**, **Answer Relevancy**, **Context Precision**, and **Context Recall**.
- **SaaS-Style Streamlit Frontend & Docker Support**: Multi-view dashboard, streaming answers, expandable retrieved-context inspector, document manager, and runtime settings.

---

## System Architecture

```text
PDF UPLOAD ──▶ PDF VALIDATION (Magic Bytes, Size, Sanitization)
                     │
                     ▼
        PYMUPDF PAGE-BY-PAGE EXTRACTION (1-Based Page Numbers)
                     │
                     ▼
        TEXT CLEANING & TOKEN CHUNKING (500 Tokens / 75 Overlap)
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
BGE-SMALL EMBEDDINGS         BM25 TOKENIZER
        │                         │
        ▼                         ▼
   CHROMADB (COSINE)         BM25OKAPI INDEX
        │                         │
        └────────────┬────────────┘
                     │   ◄── FOLLOW-UP QUERY REWRITING (Chat Memory)
                     ▼
        HYBRID RETRIEVAL + RECIPROCAL RANK FUSION (RRF)
                     │
                     ▼
        CROSS-ENCODER RERANKING (ms-marco-MiniLM-L-6-v2)
                     │
                     ▼
        EVIDENCE SUFFICIENCY GATE ──(Insufficient)──▶ EXACT REFUSAL MESSAGE
                     │ (Sufficient)
                     ▼
        UNTRUSTED-DATA SANITIZATION + GROUNDED PROMPT
                     │
                     ▼
        OPENAI-COMPATIBLE LLM STREAMING GENERATION
                     │
                     ▼
        CITATION VERIFICATION ──▶ FINAL ANSWER + SOURCE BADGES
```

### Design & Scoring Notes
1. **Token vs. Character Chunking**: `backend/chunking.py` configures LangChain's `RecursiveCharacterTextSplitter` with `length_function=tiktoken.get_encoding("cl100k_base").encode`. Therefore, `CHUNK_SIZE_TOKENS=500` and `CHUNK_OVERLAP_TOKENS=75` are measured strictly in **tokens**, not characters.
2. **Cross-Encoder Scores Are Logits, Not Probabilities**: `cross-encoder/ms-marco-MiniLM-L-6-v2` outputs raw unbounded logits (typically `-11` to `+11`), not calibrated `[0, 1]` probabilities. Furthermore, high retrieval similarity or reranker scores indicate textual relevance, not guaranteed factual truth.
3. **Production Security Considerations**: This application includes single-tenant safeguards (PDF signature validation, size limits, path-traversal protection, prompt-injection neutralization, and `.env` secret management). For multi-tenant production deployments, add user authentication (OAuth2/OIDC), per-tenant ChromaDB collections or metadata ACL filtering, rate limiting, and encrypted object storage (S3/GCS).

---

## Project Structure

```text
DocuChat-Pro/
├── app.py                      # Main Streamlit application entrypoint
├── requirements.txt            # Pinned Python dependencies
├── Dockerfile                  # Production container image definition
├── docker-compose.yml          # Multi-volume Docker Compose deployment
├── .dockerignore
├── .env.example                # Environment variable template
├── .gitignore
├── README.md
│
├── backend/
│   ├── __init__.py
│   ├── config.py               # Environment settings & canonical refusal constant
│   ├── security.py             # PDF validation, filename sanitization, injection defense
│   ├── document_loader.py      # PyMuPDF extraction, empty/scanned PDF detection
│   ├── chunking.py             # Token-aware LangChain splitter with page metadata
│   ├── embeddings.py           # Cached BAAI/bge-small-en-v1.5 embedder
│   ├── vector_store.py         # Persistent ChromaDB cosine vector store
│   ├── bm25_retriever.py       # rank-bm25 keyword index synchronized with ChromaDB
│   ├── hybrid_retriever.py     # Hybrid search + Reciprocal Rank Fusion (RRF)
│   ├── reranker.py             # Cached CrossEncoder reranker
│   ├── prompt_templates.py     # Grounded system prompts & untrusted context wrappers
│   ├── llm_client.py           # OpenAI-compatible sync & streaming LLM client
│   ├── memory.py               # Bounded conversational memory buffer
│   ├── query_rewriter.py       # Standalone follow-up query rewriter
│   ├── citation_handler.py     # Citation verification & anti-fabrication filter
│   └── rag_pipeline.py         # End-to-end RAG orchestrator
│
├── frontend/
│   ├── __init__.py
│   ├── components.py           # SaaS CSS styling, KPI cards, citation badges, chunk viewer
│   ├── sidebar.py              # Navigation, PDF uploader, document scope & index controls
│   └── chat_interface.py       # Streaming chat UI with expandable context panels
│
├── evaluation/
│   ├── evaluate_ragas.py       # RAGAS evaluation runner (4 metrics)
│   ├── sample_dataset.json     # Sample QA + ground-truth dataset
│   └── README.md               # Detailed RAGAS evaluation guide
│
├── tests/
│   ├── __init__.py
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   ├── test_citations.py
│   └── test_rag_pipeline.py
│
└── data/
    ├── uploads/                # Persisted validated PDFs
    └── chroma/                 # Persisted ChromaDB vector database
```

---

## Local Setup & Execution

### 1. Configure Environment Variables

Copy `.env.example` to `.env` and set your OpenAI-compatible API credentials:

**Linux / macOS:**
```bash
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```
*(Compatible with OpenAI, Azure OpenAI, OpenRouter, Together, Groq, vLLM, LM Studio, or Ollama at `http://localhost:11434/v1`.)*

---

### 2. Run Locally on Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

---

### 3. Run Locally on Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## Running with Docker

1. Ensure `.env` exists in the project root (`cp .env.example .env` and add `OPENAI_API_KEY`).
2. Build and start the container:
   ```bash
   docker compose up --build
   ```
3. Access the UI at `http://localhost:8501`.
4. Uploaded PDFs (`./data/uploads`), ChromaDB vectors (`./data/chroma`), and downloaded HuggingFace models (`huggingface_cache` Docker volume) persist across restarts.

---

## Running Unit Tests

Execute the automated `pytest` suite:

```bash
pytest -v
```

---

## Running RAGAS Evaluation

See `evaluation/README.md` for full instructions. Quick start after ingesting your target PDF(s):

```bash
python evaluation/evaluate_ragas.py   --dataset evaluation/sample_dataset.json   --output evaluation/ragas_results.json
```

---

## Sample PDF Testing Workflow

1. Launch the app (`streamlit run app.py` or `docker compose up --build`).
2. In the left sidebar under **Upload PDFs**, select one or more text-based PDFs (for example, a product manual, financial report, or technical specification) and click **Process & Index PDFs**.
3. Verify the KPI cards update with **Indexed PDFs**, **Extracted Pages**, and **Vector + BM25 Chunks**.
4. Ask a factual question answered by the PDF — verify the answer includes `[Source: <filename>, Page <number>]` badges and expand **View Retrieved & Reranked Context** to inspect CrossEncoder logits, RRF scores, cosine similarity, and BM25 scores.
5. Ask a follow-up question using pronouns (e.g., *"What are its main limitations?"*) to verify standalone query rewriting.
6. Ask an out-of-scope question not covered by the PDF (e.g., *"What is the weather in Tokyo today?"*) and verify the assistant returns the exact refusal string.
