"""Compare retrieval quality, latency, and memory: ChromaDB+BM25 vs Qdrant Hybrid."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.qdrant_store import get_qdrant_client  # noqa: E402
from rag.retriever import QdrantHybridRetriever  # noqa: E402


BENCHMARK_QUERIES = [
    {"query": "What is the attendance requirement to write examinations?", "category": None, "document_type": None},
    {"query": "What are the main curfew timings and rules for hostellers?", "category": "hostel", "document_type": None},
    {"query": "What is the university policy on academic plagiarism and malpractice?", "category": "ethics", "document_type": None},
    {"query": "What is the schedule for AISP 2025?", "category": "academic", "document_type": "schedule"},
    {"query": "What are the VITREE January 2025 admission eligibility criteria?", "category": "admission", "document_type": "brochure"},
    {"query": "How does VIT-AP handle intellectual property rights and patents?", "category": None, "document_type": None},
]


def get_process_rss_mb() -> float | None:
    """Read current process RSS in MB using stdlib/WinAPI or psutil if available."""
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def main() -> int:
    # Load campusgpt/.env if present
    env_path = CAMPUSGPT_DIR / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    import app as campus_app

    # Ensure reranker is loaded once and shared across both pipelines
    campus_app.load_reranker()

    qdrant_client = get_qdrant_client()
    retriever = QdrantHybridRetriever(
        client=qdrant_client,
        embedding_fn=campus_app.emb_fn,
        reranker=campus_app.reranker,
    )

    top_k = 4
    comparisons = []

    for entry in BENCHMARK_QUERIES:
        q = entry["query"]
        cat = entry["category"]
        doc_type = entry["document_type"]

        # 1. Existing ChromaDB + BM25 + RRF + CrossEncoder
        t0 = time.perf_counter()
        if cat and doc_type:
            where_filter = {"$and": [{"category": cat}, {"document_type": doc_type}]}
        elif cat:
            where_filter = {"category": cat}
        elif doc_type:
            where_filter = {"document_type": doc_type}
        else:
            where_filter = {}

        if where_filter:
            vec_raw = campus_app.collection.query(query_texts=[q], n_results=20, where=where_filter)
        else:
            vec_raw = campus_app.collection.query(query_texts=[q], n_results=20)

        vec_cands = []
        if vec_raw and vec_raw.get("documents"):
            for i in range(len(vec_raw["documents"][0])):
                vec_cands.append({
                    "id": vec_raw["ids"][0][i],
                    "document": vec_raw["documents"][0][i],
                    "metadata": vec_raw["metadatas"][0][i],
                    "similarity": round((1.0 / (1.0 + vec_raw["distances"][0][i])) * 100.0, 2),
                })

        bm25_cands = campus_app.bm25_searcher.search(q, top_n=20, category=cat, document_type=doc_type)
        fused = campus_app.reciprocal_rank_fusion(vec_cands, bm25_cands)
        chroma_final = campus_app.rerank_passages(q, fused, top_k=top_k) if campus_app.reranker else fused[:top_k]
        chroma_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. Qdrant Hybrid (Dense + Sparse IDF + Prefetch RRF) + CrossEncoder
        qdrant_diag = retriever.retrieve_with_diagnostics(
            query=q,
            top_k=top_k,
            mode="hybrid",
            category=cat,
            document_type=doc_type,
            enable_rerank=campus_app.reranker is not None,
            candidate_limit=20,
        )
        qdrant_final = qdrant_diag["results"]

        chroma_ids = [r["id"] for r in chroma_final]
        qdrant_ids = [r["id"] for r in qdrant_final]
        overlap_count = len(set(chroma_ids) & set(qdrant_ids))

        comparisons.append({
            "query": q,
            "filters": {"category": cat, "document_type": doc_type},
            "chroma_ms": chroma_ms,
            "qdrant_timings_ms": qdrant_diag["timings_ms"],
            "overlap_at_4": overlap_count,
            "chroma_top_sources": [r["metadata"].get("source") for r in chroma_final],
            "qdrant_top_sources": [r["metadata"].get("source") for r in qdrant_final],
            "chroma_top_ids": chroma_ids,
            "qdrant_top_ids": qdrant_ids,
        })

    summary = {
        "chroma_count": campus_app.collection.count(),
        "qdrant_count": qdrant_client.get_collection(os.environ.get("QDRANT_COLLECTION", "vitap")).points_count,
        "reranker_loaded": campus_app.reranker is not None,
        "rss_mb": get_process_rss_mb(),
        "comparisons": comparisons,
    }
    print(json.dumps(summary, indent=2))
    qdrant_client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
