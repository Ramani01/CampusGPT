# CampusGPT — VIT-AP AI Assistant

An AI-powered university knowledge assistant that uses **Retrieval-Augmented Generation (RAG)** to answer questions from VIT-AP university documents.

CampusGPT combines hybrid information retrieval, vector databases, CrossEncoder reranking, and grounded LLM generation to provide answers with supporting document references.

> **Project status:** Active development. Core hybrid retrieval, grounded generation, reliability guards, and regression tests have been implemented. Final end-to-end Qdrant validation is pending.

## Overview

University information is often spread across PDFs, policies, academic regulations, and schedules. Finding specific rules or numbers manually can be time-consuming.

CampusGPT allows users to ask questions in natural language and retrieve relevant passages from an indexed university document collection. Instead of relying solely on an LLM's pretrained weights, it retrieves supporting passages and validates answers against that evidence.

## Key Features

- **Document-based RAG:** Retrieves information from university documents before generating answers.
- **PDF ingestion:** Extracts, processes, and chunks PDF content using `pypdf` and `RecursiveCharacterTextSplitter`.
- **Hybrid retrieval:** Combines dense vector search and sparse BM25 retrieval.
- **Dual vector database support:** Supports ChromaDB (rollback-safe default) and Qdrant.
- **Reciprocal Rank Fusion (RRF):** Combines dense and sparse retrieval results.
- **CrossEncoder reranking:** Reorders deduplicated candidate passages using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Metadata filtering:** Supports filtering by document category and document type.
- **Grounded generation:** Instructs the LLM to answer strictly from retrieved evidence.
- **Evidence-based abstention:** Refuses to answer when retrieved evidence is missing or too weak.
- **Numeric grounding:** Checks numerical claims against retrieved context.
- **Flexible LLM support:** Supports Google Gemini API (cloud) and local inference via Ollama (`qwen2.5:3b`) or local Transformers (`Qwen/Qwen2.5-0.5B-Instruct`).
- **Offline-safe web fallback:** Triggers external fallback only when configured thresholds miss and refuses safely when offline/unavailable.
- **Evaluation framework:** Tracks retrieval metrics (`Recall@k`, `MRR`, `nDCG@10`) and answer-quality metrics.
- **Docker support:** Provides containerized infrastructure for Qdrant, FastAPI backend, Nginx, and Cloudflare Tunnel.

## System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[FastAPI Backend]
    B --> C[Query Validation & Processing]
    C --> D[Dense Retrieval]
    C --> E[Sparse BM25 Retrieval]
    D --> F[Hybrid Fusion - RRF]
    E --> F
    F --> G[Candidate Deduplication & CrossEncoder Reranking]
    G --> H{Sufficient Evidence?}
    H -->|No| I[Abstain or Safe Web Fallback]
    H -->|Yes| J[Grounded Prompt Construction]
    J --> K[Cloud / Local LLM Inference]
    K --> L[Numeric Grounding & Validation]
    L --> M[Answer with Source References]
    I --> M
    M --> N[Web Frontend]
```

## Technology Stack

| Component | Technologies |
|---|---|
| Programming language | Python |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| PDF & text splitting | `pypdf`, `langchain-text-splitters` |
| Vector databases | ChromaDB, Qdrant (`qdrant-client`) |
| Dense retrieval | 384-dimensional embeddings (`sentence-transformers`) |
| Sparse retrieval | BM25 (`rank-bm25` + Qdrant sparse BM25 encoder) |
| Hybrid fusion | Reciprocal Rank Fusion (RRF) |
| Reranking | CrossEncoder (`ms-marco-MiniLM-L-6-v2`) |
| Cloud & local LLMs | Google Gemini API, Ollama (`qwen2.5:3b`), `Qwen/Qwen2.5-0.5B-Instruct` |
| Fine-tuning / PEFT | LoRA / PEFT (`peft`, `transformers`, `torch`) |
| Infrastructure | Docker, Docker Compose, Nginx |
| Testing | Pytest |

## RAG Pipeline

### 1. Document Ingestion

- Loads university PDF documents from `campusgpt/data/pdfs/`.
- Extracts text using `pypdf`.
- Splits extracted content into chunks (`chunk_size=1000`, `chunk_overlap=200`).
- Stores metadata including `source`, `category`, `document_type`, and `page_number`.

### 2. Embedding and Indexing

Extracted chunks are converted into 384-dimensional dense embeddings. CampusGPT supports two vector database backends controlled by `RETRIEVAL_BACKEND`:

- **ChromaDB (`chroma`, default):** Original retrieval backend preserved intact as the safe rollback option.
- **Qdrant (`qdrant`):** Hybrid retrieval backend with dense and sparse vector support stored in a named Docker volume (`qdrant_data`).

### 3. Hybrid Retrieval

CampusGPT combines two retrieval signals using Reciprocal Rank Fusion (RRF):

- **Dense retrieval:** Captures semantic similarity via embeddings.
- **Sparse retrieval:** Captures exact keywords, codes, and university terminology via BM25 weighting.

### 4. Deduplication & Reranking

Candidate chunks are deduplicated before passing into the `CrossEncoder`, reordering top passages by query-passage relevance while avoiding redundant CPU inference.

### 5. Grounded Generation & Guardrails

The generation pipeline applies:
- Pre-generation evidence sufficiency and threshold checks.
- Offline-safe web fallback (never generates factual answers when external lookup fails offline).
- Context-grounded prompt instructions and numeric grounding validation.
- Disabling the closed-book LoRA adapter (`disable_adapter()`) by default during grounded RAG so memorized QA responses do not override retrieved documents.

## Evaluation and Results

CampusGPT evaluates retrieval quality, CPU latency, and grounded answer reliability quantitatively.

### Retrieval benchmark (30-query dataset)

Measured on Qdrant hybrid retrieval + deduplicated CrossEncoder reranking (`eval_dataset.json`):

| Metric | Qdrant hybrid + reranking |
|---|---:|
| Recall@5 | 0.9833 |
| Recall@10 | 1.0000 |
| MRR | 0.9333 |
| nDCG@10 | 0.9493 |

### Reranking CPU optimization

CPU ablation comparing 20 raw candidates against 12 deduplicated candidates:

| Metric | 20 raw candidates | 12 deduplicated candidates |
|---|---:|---:|
| Recall@5 | 0.9833 | 0.9833 |
| Recall@10 | 1.0000 | 1.0000 |
| MRR | 0.9333 | 0.9333 |
| nDCG@10 | 0.9458 | 0.9493 |
| Mean reranking latency | 1540 ms | 847 ms |

This reduced mean CPU reranking latency by approximately 45% without degrading retrieval quality.

### Answer quality evaluation (55-case benchmark)

Measured across the 55-case evaluation suite (`eval_phase52_dataset.json`) on ChromaDB (412 chunks) with `Qwen/Qwen2.5-0.5B-Instruct` (`max_new_tokens=256`):

| Metric | Baseline (LoRA + Old Prompt) | Phase 5.2 (Base Qwen + Grounded Prompt) | Phase 5.3 (Reliable Grounded Pipeline) |
|---|---:|---:|---:|
| Exact answer correctness | 18.2% | 38.2% | 60.0% |
| Claim-level faithfulness | 48.8% | 82.1% | 95.3% |
| Numerical accuracy | 50.0% | 74.9% | 84.2% |
| Completeness | 40.8% | 73.0% | 77.9% |
| Abstention accuracy | 0.0% | 25.0% | 100.0% |
| Conflict detection accuracy | 0.0% | 33.3% | 66.7% |

> **Note:** These 55-case metrics reflect offline `chroma` evaluation runs (`max_new_tokens=256`; current default `LOCAL_MAX_NEW_TOKENS` in `campusgpt/app.py` is `180` for lower CPU latency) and should not be interpreted as production-wide accuracy guarantees. Final end-to-end validation on `qdrant` is still pending.

### Reliability regression suite

Automated suite via `pytest campusgpt/tests/ -v` (**39 tests total**):

- **28 offline unit & reliability tests** covering zero-context guards, weak-evidence abstention, offline fallback refusal, LoRA adapter gating, numeric hallucination guards, evaluator calibration, and deduplication.
- **11 Qdrant integration tests** verifying dense/sparse/hybrid retrieval, RRF, filtering, reranking, corpus `avgdl` consistency, and FastAPI `/api/query` smoke checks (require Qdrant running on `localhost:6333`).

## Project Engineering Challenges

### 1. Closed-book fine-tuning interfering with RAG
The original LoRA adapter was trained on short closed-book QA pairs, which caused memorized answers to override retrieved document context. Disabling the LoRA adapter by default (`GROUNDED_RAG_DISABLE_CLOSED_BOOK_ADAPTER=1`) during grounded RAG restored faithfulness to retrieved passages.

### 2. Qdrant storage corruption on Windows
Qdrant raised an `OutputTooSmall` error on Windows NTFS bind-mounted directories. Migrating persistence to a named Docker volume (`qdrant_data:/qdrant/storage`) resolved the error and preserved collections across restarts.

### 3. Retrieval and generation reliability
Retrieved passages alone do not prevent fabricated numbers or offline hallucinations. Pre-generation sufficiency checks, numeric validation, and explicit offline fallback refusal prevent unsupported claims.

### 4. CPU latency optimization
Deduplicating candidates before CrossEncoder reranking (`1540 ms` -> `847 ms`) and bounding local CPU generation tokens (`LOCAL_MAX_NEW_TOKENS=180`) improved response times while preserving retrieval accuracy.

## Repository Structure

```text
├── campusgpt/                 # FastAPI backend, frontend assets, RAG modules, scripts, and tests
│   ├── data/pdfs/             # Source university PDFs
│   ├── rag/                   # Hybrid retriever, sparse BM25, Qdrant store, dedup, grounding, evaluation
│   ├── scripts/               # Evaluation, migration, profiling, and live verification scripts
│   ├── tests/                 # Pytest unit and reliability regression suites
│   ├── .env.example           # Documented environment variable defaults (RETRIEVAL_BACKEND=chroma)
│   ├── app.py                 # Main FastAPI application
│   └── build_db.py            # Offline ChromaDB index builder
├── campusgpt_hf/              # Mirror repository for Hugging Face Spaces
├── dataset/                   # Fine-tuning datasets and preparation scripts
├── docker-compose.yml         # Qdrant, FastAPI backend (7860), Nginx (80), Cloudflare Tunnel
└── nginx.conf                 # Reverse proxy configuration
```

## Running Locally

### Prerequisites

- Python 3.10+ (tested on Python 3.11)
- Docker Desktop (required for Qdrant or full Docker Compose deployment)
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Ramani01/CampusGPT.git
cd CampusGPT
```

### 2. Configure environment variables

Copy the template environment file:

- **Windows (PowerShell):**
  ```powershell
  Copy-Item campusgpt/.env.example campusgpt/.env
  ```
- **Linux / macOS:**
  ```bash
  cp campusgpt/.env.example campusgpt/.env
  ```

`campusgpt/.env.example` defaults safely to `RETRIEVAL_BACKEND=chroma`. To trial Qdrant hybrid retrieval, set `RETRIEVAL_BACKEND=qdrant` in `campusgpt/.env` and ensure `GEMINI_API_KEY` (or a local Ollama/Transformers setup) is configured. Keep secrets out of version control.

### 3. Install Python dependencies

```bash
cd campusgpt
python -m venv venv
# Windows: .\venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 4. Build and populate vector storage

If starting from a fresh clone without prebuilt vector data:

```bash
# Build ChromaDB from campusgpt/data/pdfs/
python build_db.py
```

If using `RETRIEVAL_BACKEND=qdrant`, start Qdrant from the repository root and migrate chunks + corpus statistics into the named volume:

```bash
# From repository root
docker compose up -d qdrant

# From campusgpt/
python scripts/migrate_chroma_to_qdrant.py
```

### 5. Start FastAPI

From `campusgpt/`:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

*(To launch the full containerized stack with Nginx on port `80` and FastAPI on `7860`, run `docker compose up -d --build` from the repository root.)*

## Testing

Start Qdrant first if running the full integration suite (`docker compose up -d qdrant`), then run pytest from the repository root:

```bash
pytest campusgpt/tests/ -v
```

## Future Improvements

- Improve multi-page PDF table and schedule extraction.
- Improve numerical precision on complex local CPU queries.
- Expand conflict detection across university documents.
- Complete final end-to-end validation on Qdrant.
- Expand evaluation dataset coverage and deployment monitoring.

## License

Add an appropriate license before making the repository public, and verify redistribution permissions for all included university PDF documents.
