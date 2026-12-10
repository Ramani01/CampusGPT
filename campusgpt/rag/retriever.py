"""Qdrant-based dense, sparse (BM25-IDF), and hybrid RRF retrieval with optional reranking."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Literal, Optional

from chromadb.utils import embedding_functions
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    Prefetch,
)

from rag.generation import deduplicate_retrieved_items
from rag.qdrant_store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    get_qdrant_client,
    get_qdrant_config,
    resolve_corpus_sparse_encoder,
)
from rag.sparse import SparseBM25Encoder, SparseCorpusStats, tokenize

logger = logging.getLogger(__name__)

RetrievalMode = Literal["dense", "sparse", "hybrid"]
VALID_MODES: frozenset[str] = frozenset({"dense", "sparse", "hybrid"})


def _cosine_similarity_pct(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity percentage in [0, 100] between two dense vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    cos = max(0.0, min(1.0, dot / (norm_a * norm_b)))
    return round(cos * 100.0, 2)


def build_metadata_filter(
    category: Optional[str] = None,
    document_type: Optional[str] = None,
) -> Optional[Filter]:
    """Build a Qdrant payload Filter for category and/or document_type."""
    conditions: list[FieldCondition] = []
    if category:
        conditions.append(FieldCondition(key="category", match=MatchValue(value=category)))
    if document_type:
        conditions.append(FieldCondition(key="document_type", match=MatchValue(value=document_type)))
    if not conditions:
        return None
    return Filter(must=conditions)


class QdrantHybridRetriever:
    """
    Production Qdrant retriever supporting dense, sparse, and RRF hybrid search,
    metadata filtering, and optional CrossEncoder reranking.
    """

    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        collection_name: Optional[str] = None,
        embedding_fn: Optional[Any] = None,
        sparse_encoder: Optional[SparseBM25Encoder] = None,
        reranker: Optional[Any] = None,
    ) -> None:
        cfg = get_qdrant_config()
        self.client = client or get_qdrant_client()
        self.collection_name = collection_name or cfg.collection_name
        self.expected_dim = cfg.vector_dim
        self._embedding_fn = embedding_fn
        self._sparse_encoder = sparse_encoder
        self.corpus_stats: Optional[SparseCorpusStats] = None
        self.reranker = reranker

    @property
    def sparse_encoder(self) -> SparseBM25Encoder:
        """Lazily resolve a sparse encoder calibrated to the indexed Qdrant corpus."""
        if self._sparse_encoder is None:
            try:
                resolved_enc, stats = resolve_corpus_sparse_encoder(
                    client=self.client,
                    collection_name=self.collection_name,
                    persist=True,
                )
                self._sparse_encoder = resolved_enc
                self.corpus_stats = stats
            except Exception as exc:
                logger.warning(
                    "Falling back to default SparseBM25Encoder for '%s': %s",
                    self.collection_name,
                    exc,
                )
                self._sparse_encoder = SparseBM25Encoder()
        return self._sparse_encoder

    @sparse_encoder.setter
    def sparse_encoder(self, value: SparseBM25Encoder) -> None:
        self._sparse_encoder = value

    def refresh_sparse_stats(self) -> Optional[SparseCorpusStats]:
        """Re-synchronize sparse encoder statistics from indexed documents in Qdrant."""
        resolved_enc, stats = resolve_corpus_sparse_encoder(
            client=self.client,
            collection_name=self.collection_name,
            encoder=self._sparse_encoder,
            persist=True,
        )
        self._sparse_encoder = resolved_enc
        self.corpus_stats = stats
        return stats

    @property
    def embedding_fn(self) -> Any:
        """Lazily initialize the existing 384-d ONNX embedding function if not injected."""
        if self._embedding_fn is None:
            self._embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        return self._embedding_fn

    def embed_query(self, query: str) -> list[float]:
        """Generate a dense query vector using the exact same model used at ingestion."""
        if hasattr(self.embedding_fn, "embed_query"):
            raw = self.embedding_fn.embed_query([query])[0]
        else:
            raw = self.embedding_fn([query])[0]
        vec = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        if len(vec) != self.expected_dim:
            raise ValueError(
                f"Dense query embedding dimension mismatch: got {len(vec)}, expected {self.expected_dim}."
            )
        return [float(x) for x in vec]

    def _format_point(self, point: Any, query_vec: Optional[list[float]]) -> dict[str, Any]:
        """Format a Qdrant ScoredPoint into the CampusGPT candidate schema."""
        payload = dict(point.payload or {})
        document = payload.pop("document", "")
        chroma_id = payload.pop("chroma_id", None)

        dense_vec = None
        if isinstance(point.vector, dict):
            dense_vec = point.vector.get(DENSE_VECTOR_NAME)
        elif isinstance(point.vector, list):
            dense_vec = point.vector

        if query_vec is not None and dense_vec is not None:
            similarity = _cosine_similarity_pct(query_vec, dense_vec)
        else:
            # Fallback if vector wasn't returned
            similarity = round(max(0.0, min(1.0, float(point.score))) * 100.0, 2)

        return {
            "id": chroma_id or str(point.id),
            "qdrant_id": str(point.id),
            "document": document,
            "metadata": payload,
            "score": float(point.score),
            "similarity": similarity,
        }

    def _rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        """Optionally rerank deduplicated candidates with the shared CrossEncoder instance."""
        deduped = deduplicate_retrieved_items(candidates) if candidates else []
        if not self.reranker or not deduped:
            return deduped[:top_k]

        pairs = [[query, item["document"]] for item in deduped]
        try:
            scores = self.reranker.predict(pairs)
            for idx, score in enumerate(scores):
                deduped[idx]["rerank_score"] = float(score)
            deduped.sort(key=lambda x: x["rerank_score"], reverse=True)
            return deduped[:top_k]
        except Exception as exc:
            logger.warning("CrossEncoder reranking failed; returning pre-rerank order: %s", exc)
            return deduped[:top_k]

    def _query_points_with_retry(self, **kwargs: Any) -> Any:
        """Execute client.query_points with one retry on transient timeout/keepalive errors."""
        try:
            return self.client.query_points(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            transient = any(
                tok in msg or tok in type(exc).__name__.lower()
                for tok in ("timeout", "timed out", "remoteprotocol", "connection", "reset", "responsehandling")
            )
            if not transient:
                raise
            logger.warning("Transient Qdrant query error (%s); retrying...", exc)
            if isinstance(self.client, QdrantClient):
                try:
                    fresh = get_qdrant_client()
                    try:
                        self.client.close()
                    except Exception:
                        pass
                    self.client = fresh
                except Exception:
                    pass
            return self.client.query_points(**kwargs)

    def retrieve_with_diagnostics(
        self,
        query: str,
        top_k: int = 4,
        mode: RetrievalMode = "hybrid",
        category: Optional[str] = None,
        document_type: Optional[str] = None,
        enable_rerank: bool = True,
        candidate_limit: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Execute Qdrant retrieval and return formatted results alongside stage timings.
        """
        t_start = time.perf_counter()
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported retrieval mode {mode!r}; expected one of {sorted(VALID_MODES)}")
        if top_k <= 0:
            return {
                "results": [],
                "candidates_count": 0,
                "top_dense_similarity": 0.0,
                "timings_ms": {"embed_ms": 0.0, "qdrant_ms": 0.0, "rerank_ms": 0.0, "total_ms": 0.0},
            }

        cleaned_query = (query or "").strip()
        if not cleaned_query or not tokenize(cleaned_query, remove_stopwords=False):
            return {
                "results": [],
                "candidates_count": 0,
                "top_dense_similarity": 0.0,
                "timings_ms": {"embed_ms": 0.0, "qdrant_ms": 0.0, "rerank_ms": 0.0, "total_ms": 0.0},
            }

        fetch_limit = candidate_limit if candidate_limit is not None else max(20, top_k * 4)
        query_filter = build_metadata_filter(category=category, document_type=document_type)

        # 1. Encode query vectors as needed
        t_embed_start = time.perf_counter()
        dense_vec: Optional[list[float]] = None
        sparse_vec = None
        if mode in ("dense", "hybrid"):
            dense_vec = self.embed_query(cleaned_query)
        if mode in ("sparse", "hybrid"):
            sparse_vec = self.sparse_encoder.encode_query(cleaned_query)
        embed_ms = (time.perf_counter() - t_embed_start) * 1000.0

        # Handle empty sparse vector cleanly
        if mode == "sparse" and (sparse_vec is None or not sparse_vec.indices):
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "results": [],
                "candidates_count": 0,
                "top_dense_similarity": 0.0,
                "timings_ms": {
                    "embed_ms": round(embed_ms, 2),
                    "qdrant_ms": 0.0,
                    "rerank_ms": 0.0,
                    "total_ms": round(total_ms, 2),
                },
            }

        # 2. Query Qdrant (with single retry on transient timeout/stale keepalive)
        t_qdrant_start = time.perf_counter()
        if mode == "dense":
            response = self._query_points_with_retry(
                collection_name=self.collection_name,
                query=dense_vec,
                using=DENSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=fetch_limit,
                with_payload=True,
                with_vectors=[DENSE_VECTOR_NAME],
            )
        elif mode == "sparse":
            response = self._query_points_with_retry(
                collection_name=self.collection_name,
                query=sparse_vec,
                using=SPARSE_VECTOR_NAME,
                query_filter=query_filter,
                limit=fetch_limit,
                with_payload=True,
                with_vectors=False,
            )
        else:
            # Hybrid Prefetch + server-side RRF (fall back to dense if query had only stopwords)
            if sparse_vec is not None and sparse_vec.indices:
                response = self._query_points_with_retry(
                    collection_name=self.collection_name,
                    prefetch=[
                        Prefetch(
                            query=dense_vec,
                            using=DENSE_VECTOR_NAME,
                            filter=query_filter,
                            limit=fetch_limit,
                        ),
                        Prefetch(
                            query=sparse_vec,
                            using=SPARSE_VECTOR_NAME,
                            filter=query_filter,
                            limit=fetch_limit,
                        ),
                    ],
                    query=FusionQuery(fusion=Fusion.RRF),
                    limit=fetch_limit,
                    with_payload=True,
                    with_vectors=[DENSE_VECTOR_NAME],
                )
            else:
                response = self._query_points_with_retry(
                    collection_name=self.collection_name,
                    query=dense_vec,
                    using=DENSE_VECTOR_NAME,
                    query_filter=query_filter,
                    limit=fetch_limit,
                    with_payload=True,
                    with_vectors=[DENSE_VECTOR_NAME],
                )
        qdrant_ms = (time.perf_counter() - t_qdrant_start) * 1000.0

        candidates = [self._format_point(pt, dense_vec) for pt in (response.points or [])]
        top_dense_similarity = max((c["similarity"] for c in candidates), default=0.0)

        # 3. Optional CrossEncoder reranking
        t_rerank_start = time.perf_counter()
        if enable_rerank and self.reranker and candidates:
            final_results = self._rerank(cleaned_query, candidates, top_k=top_k)
        else:
            final_results = candidates[:top_k]
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        retrieval_ms = embed_ms + qdrant_ms
        return {
            "results": final_results,
            "candidates_count": len(candidates),
            "top_dense_similarity": top_dense_similarity,
            "sparse_avgdl": round(self.sparse_encoder.avgdl, 4),
            "timings_ms": {
                "embed_ms": round(embed_ms, 2),
                "qdrant_ms": round(qdrant_ms, 2),
                "retrieval_ms": round(retrieval_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        mode: RetrievalMode = "hybrid",
        category: Optional[str] = None,
        document_type: Optional[str] = None,
        enable_rerank: bool = True,
        candidate_limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Convenience method returning only the ranked result list."""
        return self.retrieve_with_diagnostics(
            query=query,
            top_k=top_k,
            mode=mode,
            category=category,
            document_type=document_type,
            enable_rerank=enable_rerank,
            candidate_limit=candidate_limit,
        )["results"]
