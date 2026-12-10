"""Qdrant vector database client, collection initialization, and health checks."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

from rag.sparse import SparseBM25Encoder, SparseCorpusStats

logger = logging.getLogger(__name__)

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_STATS_DIR = CAMPUSGPT_DIR / "qdrant_storage"

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_QDRANT_COLLECTION = "vitap"
DEFAULT_VECTOR_DIM = 384
DEFAULT_QDRANT_TIMEOUT = 25.0

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

PAYLOAD_INDEX_SCHEMA: dict[str, PayloadSchemaType] = {
    "source": PayloadSchemaType.KEYWORD,
    "category": PayloadSchemaType.KEYWORD,
    "document_type": PayloadSchemaType.KEYWORD,
    "page_number": PayloadSchemaType.INTEGER,
}


@dataclass(frozen=True)
class QdrantConfig:
    """Runtime configuration for Qdrant connectivity and collection schema."""

    url: str
    collection_name: str
    vector_dim: int
    api_key: Optional[str] = None
    timeout: float = DEFAULT_QDRANT_TIMEOUT


def get_qdrant_config() -> QdrantConfig:
    """Load Qdrant configuration dynamically from environment variables."""
    url = os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL).strip() or DEFAULT_QDRANT_URL
    collection_name = (
        os.environ.get("QDRANT_COLLECTION", DEFAULT_QDRANT_COLLECTION).strip()
        or DEFAULT_QDRANT_COLLECTION
    )
    raw_dim = os.environ.get("QDRANT_VECTOR_DIM", str(DEFAULT_VECTOR_DIM)).strip()
    try:
        vector_dim = int(raw_dim)
    except ValueError as exc:
        raise ValueError(f"QDRANT_VECTOR_DIM must be an integer, got {raw_dim!r}") from exc
    if vector_dim <= 0:
        raise ValueError(f"QDRANT_VECTOR_DIM must be positive, got {vector_dim}")

    raw_timeout = os.environ.get("QDRANT_TIMEOUT", str(DEFAULT_QDRANT_TIMEOUT)).strip()
    try:
        timeout = float(raw_timeout)
    except ValueError:
        timeout = DEFAULT_QDRANT_TIMEOUT

    api_key = os.environ.get("QDRANT_API_KEY", "").strip() or None
    return QdrantConfig(
        url=url,
        collection_name=collection_name,
        vector_dim=vector_dim,
        api_key=api_key,
        timeout=timeout,
    )


def get_qdrant_client(
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: Optional[float] = None,
) -> QdrantClient:
    """Create a QdrantClient instance using explicit overrides or environment config."""
    cfg = get_qdrant_config()
    return QdrantClient(
        url=url or cfg.url,
        api_key=api_key if api_key is not None else cfg.api_key,
        timeout=timeout if timeout is not None else cfg.timeout,
    )


def _extract_vector_size(vectors_config: Any) -> Optional[int]:
    """Extract dense vector size from Qdrant collection vectors config."""
    if vectors_config is None:
        return None
    if isinstance(vectors_config, VectorParams):
        return vectors_config.size
    if hasattr(vectors_config, "size"):
        return vectors_config.size
    if isinstance(vectors_config, dict):
        dense_cfg = vectors_config.get(DENSE_VECTOR_NAME) or next(iter(vectors_config.values()), None)
        if dense_cfg is not None and hasattr(dense_cfg, "size"):
            return dense_cfg.size
    return None


def _has_hybrid_schema(info: Any) -> bool:
    """Check whether collection exposes both named dense and sparse vectors."""
    vectors_cfg = getattr(info.config.params, "vectors", None)
    sparse_cfg = getattr(info.config.params, "sparse_vectors", None)
    has_dense = isinstance(vectors_cfg, dict) and DENSE_VECTOR_NAME in vectors_cfg
    has_sparse = isinstance(sparse_cfg, dict) and SPARSE_VECTOR_NAME in sparse_cfg
    return has_dense and has_sparse


def ensure_collection(
    client: Optional[QdrantClient] = None,
    collection_name: Optional[str] = None,
    vector_size: Optional[int] = None,
    recreate: bool = False,
) -> dict[str, Any]:
    """
    Initialize the Qdrant collection with named dense (cosine) + sparse (IDF) vectors
    and required payload indexes.

    Creates the collection if missing (or when ``recreate=True``), validates dense
    dimension compatibility if present, and ensures keyword/integer payload indexes exist.
    """
    cfg = get_qdrant_config()
    qdrant = client or get_qdrant_client()
    target_collection = collection_name or cfg.collection_name
    target_dim = vector_size if vector_size is not None else cfg.vector_dim

    if target_dim <= 0:
        raise ValueError(f"vector_size must be positive, got {target_dim}")

    if recreate and qdrant.collection_exists(collection_name=target_collection):
        qdrant.delete_collection(collection_name=target_collection)
        logger.info("Deleted existing Qdrant collection '%s' for schema upgrade.", target_collection)

    created = False
    hybrid_enabled = True
    if not qdrant.collection_exists(collection_name=target_collection):
        qdrant.create_collection(
            collection_name=target_collection,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(
                    size=target_dim,
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams(
                    modifier=Modifier.IDF,
                )
            },
        )
        created = True
        logger.info(
            "Created Qdrant hybrid collection '%s' (dense dim=%d cosine, sparse=IDF).",
            target_collection,
            target_dim,
        )
    else:
        info = qdrant.get_collection(collection_name=target_collection)
        existing_dim = _extract_vector_size(info.config.params.vectors)
        if existing_dim is not None and existing_dim != target_dim:
            raise ValueError(
                f"Existing Qdrant collection '{target_collection}' has vector_dim={existing_dim}, "
                f"expected {target_dim}."
            )
        hybrid_enabled = _has_hybrid_schema(info)
        if not hybrid_enabled:
            logger.warning(
                "Qdrant collection '%s' uses legacy unnamed vector schema without '%s' sparse vectors. "
                "Re-run migration with --recreate to enable hybrid search.",
                target_collection,
                SPARSE_VECTOR_NAME,
            )

    for field_name, field_schema in PAYLOAD_INDEX_SCHEMA.items():
        qdrant.create_payload_index(
            collection_name=target_collection,
            field_name=field_name,
            field_schema=field_schema,
        )

    return {
        "collection": target_collection,
        "created": created,
        "vector_dim": target_dim,
        "distance": Distance.COSINE.value,
        "hybrid_enabled": hybrid_enabled,
        "payload_indexes": list(PAYLOAD_INDEX_SCHEMA.keys()),
    }


def check_qdrant_health(
    client: Optional[QdrantClient] = None,
    collection_name: Optional[str] = None,
) -> dict[str, Any]:
    """
    Check Qdrant server reachability and inspect target collection status.

    Never raises on connectivity errors; returns a structured status payload instead.
    """
    cfg = get_qdrant_config()
    target_collection = collection_name or cfg.collection_name
    qdrant = client or get_qdrant_client()

    result: dict[str, Any] = {
        "healthy": False,
        "connected": False,
        "url": cfg.url,
        "collection": target_collection,
        "collection_exists": False,
        "points_count": None,
        "vector_dim": None,
        "sparse_enabled": False,
        "payload_indexes": [],
        "error": None,
    }

    try:
        collections_resp = qdrant.get_collections()
        result["connected"] = True
        existing_names = [c.name for c in collections_resp.collections]
        result["collection_exists"] = target_collection in existing_names

        if result["collection_exists"]:
            info = qdrant.get_collection(collection_name=target_collection)
            result["points_count"] = info.points_count
            result["vector_dim"] = _extract_vector_size(info.config.params.vectors)
            result["sparse_enabled"] = _has_hybrid_schema(info)
            result["payload_indexes"] = sorted(info.payload_schema.keys()) if info.payload_schema else []

        result["healthy"] = True
    except Exception as exc:
        result["error"] = str(exc)

    return result


def get_sparse_stats_path(
    collection_name: Optional[str] = None,
    stats_dir: Optional[Path] = None,
) -> Path:
    """Return the path for persisted corpus sparse statistics JSON."""
    cfg = get_qdrant_config()
    target = collection_name or cfg.collection_name
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", target)
    base_dir = stats_dir or Path(os.environ.get("QDRANT_SPARSE_STATS_DIR", str(DEFAULT_STATS_DIR)))
    return base_dir / f"sparse_stats_{safe_name}.json"


def save_sparse_stats(
    stats: SparseCorpusStats,
    collection_name: Optional[str] = None,
    path: Optional[Path] = None,
) -> Path:
    """Persist corpus sparse statistics to disk."""
    target_path = path or get_sparse_stats_path(collection_name=collection_name)
    return stats.save(target_path)


def load_sparse_stats(
    collection_name: Optional[str] = None,
    path: Optional[Path] = None,
) -> Optional[SparseCorpusStats]:
    """Load persisted corpus sparse statistics if present and valid."""
    target_path = path or get_sparse_stats_path(collection_name=collection_name)
    try:
        return SparseCorpusStats.load(target_path)
    except Exception as exc:
        logger.warning("Failed to load sparse corpus stats from %s: %s", target_path, exc)
        return None


def compute_corpus_stats_from_qdrant(
    client: QdrantClient,
    collection_name: Optional[str] = None,
    encoder: Optional[SparseBM25Encoder] = None,
    batch_size: int = 256,
) -> SparseCorpusStats:
    """Scroll all indexed documents in Qdrant and compute corpus BM25 statistics."""
    cfg = get_qdrant_config()
    target_collection = collection_name or cfg.collection_name
    active_encoder = encoder or SparseBM25Encoder()

    documents: list[str] = []
    next_offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=target_collection,
            limit=batch_size,
            offset=next_offset,
            with_payload=["document"],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            doc = payload.get("document")
            if isinstance(doc, str):
                documents.append(doc)
        if next_offset is None:
            break

    return active_encoder.compute_corpus_stats(documents, source=f"qdrant:{target_collection}")


def resolve_corpus_sparse_encoder(
    client: QdrantClient,
    collection_name: Optional[str] = None,
    encoder: Optional[SparseBM25Encoder] = None,
    persist: bool = True,
    stats_path: Optional[Path] = None,
) -> tuple[SparseBM25Encoder, SparseCorpusStats]:
    """
    Resolve a SparseBM25Encoder calibrated to the indexed documents in Qdrant.

    Uses cached stats only when doc_count matches the live collection points_count
    and encoder parameters (k1, b, remove_stopwords) match; otherwise computes
    directly from Qdrant indexed documents.
    """
    cfg = get_qdrant_config()
    target_collection = collection_name or cfg.collection_name
    base_encoder = encoder or SparseBM25Encoder()

    info = client.get_collection(collection_name=target_collection)
    points_count = int(info.points_count or 0)

    cached = load_sparse_stats(collection_name=target_collection, path=stats_path)
    if (
        cached is not None
        and cached.doc_count == points_count
        and cached.doc_count > 0
        and cached.k1 == base_encoder.k1
        and cached.b == base_encoder.b
        and cached.remove_stopwords == base_encoder.remove_stopwords
    ):
        return SparseBM25Encoder.from_corpus_stats(cached), cached

    if points_count == 0:
        empty_stats = base_encoder.compute_corpus_stats([], source=f"qdrant:{target_collection}")
        return base_encoder, empty_stats

    computed = compute_corpus_stats_from_qdrant(
        client=client,
        collection_name=target_collection,
        encoder=base_encoder,
    )
    if persist:
        try:
            save_sparse_stats(computed, collection_name=target_collection, path=stats_path)
        except Exception as exc:
            logger.warning("Could not persist sparse corpus stats: %s", exc)
    return SparseBM25Encoder.from_corpus_stats(computed), computed


def upsert_documents_incremental(
    client: QdrantClient,
    collection_name: Optional[str],
    point_ids: Sequence[str | int],
    documents: Sequence[str],
    dense_vectors: Sequence[Sequence[float]],
    payloads: Sequence[dict[str, Any]],
    encoder: Optional[SparseBM25Encoder] = None,
    persist_stats: bool = True,
    stats_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Incrementally upsert documents into Qdrant using consistent corpus sparse statistics.

    - If the collection already contains indexed documents, new/updated documents are
      encoded with the existing corpus avgdl and identical encoder configuration.
    - If the collection is empty, corpus statistics are computed from the initial batch.
    - After upserting, corpus statistics are recalculated from the indexed documents
      and persisted so future incremental updates and queries stay aligned.
    """
    if not (len(point_ids) == len(documents) == len(dense_vectors) == len(payloads)):
        raise ValueError("point_ids, documents, dense_vectors, and payloads must have equal length.")

    cfg = get_qdrant_config()
    target_collection = collection_name or cfg.collection_name

    if not documents:
        resolved_enc, stats = resolve_corpus_sparse_encoder(
            client=client,
            collection_name=target_collection,
            encoder=encoder,
            persist=persist_stats,
            stats_path=stats_path,
        )
        return {
            "upserted": 0,
            "avgdl_used": resolved_enc.avgdl,
            "stats_before": stats.to_dict(),
            "stats_after": stats.to_dict(),
        }

    active_encoder, stats_before = resolve_corpus_sparse_encoder(
        client=client,
        collection_name=target_collection,
        encoder=encoder,
        persist=False,
        stats_path=stats_path,
    )

    if stats_before.doc_count == 0:
        initial_stats = active_encoder.compute_corpus_stats(documents, source=f"initial:{target_collection}")
        active_encoder = SparseBM25Encoder.from_corpus_stats(initial_stats)

    avgdl_used = active_encoder.avgdl
    points: list[PointStruct] = []
    for pid, doc, dense_vec, payload in zip(point_ids, documents, dense_vectors, payloads):
        sparse_vec = active_encoder.encode_document(doc, avgdl=avgdl_used)
        full_payload = dict(payload)
        full_payload["document"] = doc
        points.append(
            PointStruct(
                id=pid,
                vector={
                    DENSE_VECTOR_NAME: [float(x) for x in dense_vec],
                    SPARSE_VECTOR_NAME: sparse_vec,
                },
                payload=full_payload,
            )
        )

    client.upsert(collection_name=target_collection, points=points, wait=True)

    stats_after = compute_corpus_stats_from_qdrant(
        client=client,
        collection_name=target_collection,
        encoder=active_encoder,
    )
    if persist_stats:
        save_sparse_stats(stats_after, collection_name=target_collection, path=stats_path)

    return {
        "upserted": len(points),
        "avgdl_used": avgdl_used,
        "stats_before": stats_before.to_dict(),
        "stats_after": stats_after.to_dict(),
    }
