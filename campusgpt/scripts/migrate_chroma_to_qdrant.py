"""Repeatable, idempotent migration script from ChromaDB to Qdrant."""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import chromadb
from qdrant_client.models import PointStruct

# Ensure campusgpt/ is importable regardless of current working directory
CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.dedup import build_deduplication_report, compute_text_sha256, select_canonical_source  # noqa: E402
from rag.qdrant_store import (  # noqa: E402
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    ensure_collection,
    get_qdrant_client,
    get_qdrant_config,
    resolve_corpus_sparse_encoder,
    save_sparse_stats,
)
from rag.sparse import SparseBM25Encoder  # noqa: E402

# Fixed namespace for deterministic UUIDv5 generation from ChromaDB string IDs
CHROMA_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "campusgpt:vitap:chromadb")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("migrate_chroma_to_qdrant")


@dataclass
class MigrationReport:
    """Summary of a ChromaDB -> Qdrant migration run."""

    chroma_count: int = 0
    qdrant_count_before: int = 0
    qdrant_count_after: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    regenerated_embeddings: int = 0
    failures: list[dict[str, str]] = field(default_factory=list)


def load_env_file(env_path: Path) -> None:
    """Load key=value pairs from .env without overriding already-set env vars."""
    if not env_path.exists():
        return
    with env_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def chroma_id_to_uuid5(chroma_id: str) -> str:
    """Convert a ChromaDB string ID into a deterministic UUIDv5 string."""
    if not chroma_id or not isinstance(chroma_id, str):
        raise ValueError(f"Invalid ChromaDB ID: {chroma_id!r}")
    return str(uuid.uuid5(CHROMA_ID_NAMESPACE, chroma_id))


def _normalize_vector(raw_embedding: Any, expected_dim: int) -> list[float]:
    """Convert numpy/list embedding to float list and validate dimension and finiteness."""
    if raw_embedding is None:
        raise ValueError("Missing embedding vector")
    vec = raw_embedding.tolist() if hasattr(raw_embedding, "tolist") else list(raw_embedding)
    if len(vec) != expected_dim:
        raise ValueError(f"Expected {expected_dim}-d vector, got {len(vec)}-d")
    floats = [float(x) for x in vec]
    if not all(math.isfinite(x) for x in floats):
        raise ValueError("Embedding vector contains NaN or Inf values")
    return floats


def _build_payload(chroma_id: str, document: Any, metadata: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Build Qdrant point payload preserving document text, metadata, and original ID."""
    if document is None or not isinstance(document, str):
        raise ValueError(f"Invalid document text for ID {chroma_id!r}")

    payload: dict[str, Any] = {}
    if metadata:
        for key, value in metadata.items():
            if value is not None:
                payload[key] = value

    if "page_number" in payload:
        try:
            payload["page_number"] = int(payload["page_number"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid page_number {payload['page_number']!r}") from exc

    payload["chroma_id"] = chroma_id
    payload["document"] = document
    return payload


def migrate_chroma_to_qdrant(
    chroma_path: Path,
    chroma_collection_name: str,
    qdrant_collection_name: Optional[str] = None,
    batch_size: int = 64,
    regenerate_missing: bool = False,
    recreate: bool = False,
) -> MigrationReport:
    """Read all records from ChromaDB in batches and idempotently upsert into Qdrant."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    report = MigrationReport()

    # 1. Connect to ChromaDB in read-only fashion (never mutates ChromaDB)
    if not chroma_path.exists():
        raise FileNotFoundError(f"ChromaDB path does not exist: {chroma_path}")
    chroma_client = chromadb.PersistentClient(path=str(chroma_path))
    chroma_collection = chroma_client.get_collection(name=chroma_collection_name)
    report.chroma_count = chroma_collection.count()
    logger.info(
        "Connected to ChromaDB collection '%s' at %s (%d records).",
        chroma_collection_name,
        chroma_path,
        report.chroma_count,
    )

    # 2. Connect to Qdrant and ensure hybrid collection + payload indexes
    qdrant_cfg = get_qdrant_config()
    target_qdrant_collection = qdrant_collection_name or qdrant_cfg.collection_name
    qdrant_client = get_qdrant_client()
    schema_info = ensure_collection(
        client=qdrant_client,
        collection_name=target_qdrant_collection,
        vector_size=qdrant_cfg.vector_dim,
        recreate=recreate,
    )
    if not schema_info.get("hybrid_enabled"):
        qdrant_client.close()
        raise RuntimeError(
            f"Qdrant collection '{target_qdrant_collection}' uses a legacy single-vector schema. "
            "Re-run with --recreate to upgrade to named dense+sparse vectors."
        )
    report.qdrant_count_before = qdrant_client.get_collection(target_qdrant_collection).points_count or 0
    logger.info(
        "Target Qdrant hybrid collection '%s' ready at %s (points before migration: %d, expected dim: %d).",
        target_qdrant_collection,
        qdrant_cfg.url,
        report.qdrant_count_before,
        qdrant_cfg.vector_dim,
    )

    if report.chroma_count == 0:
        report.qdrant_count_after = report.qdrant_count_before
        logger.warning("ChromaDB collection is empty. Nothing to migrate.")
        return report

    # Compute corpus average document length consistently from indexed documents
    all_docs_data = chroma_collection.get(include=["documents"])
    sparse_encoder = SparseBM25Encoder()
    if not recreate and report.qdrant_count_before > 0:
        sparse_encoder, corpus_stats = resolve_corpus_sparse_encoder(
            client=qdrant_client,
            collection_name=target_qdrant_collection,
            encoder=sparse_encoder,
            persist=False,
        )
        corpus_avgdl = corpus_stats.avgdl
        logger.info(
            "Using existing Qdrant corpus stats avgdl=%.2f tokens across %d indexed points.",
            corpus_avgdl,
            corpus_stats.doc_count,
        )
    else:
        corpus_stats = sparse_encoder.compute_corpus_stats(
            all_docs_data.get("documents") or [],
            source=f"chromadb:{chroma_collection_name}",
        )
        sparse_encoder = SparseBM25Encoder.from_corpus_stats(corpus_stats)
        corpus_avgdl = corpus_stats.avgdl
        logger.info(
            "Computed corpus avgdl=%.2f tokens across %d documents.",
            corpus_avgdl,
            report.chroma_count,
        )

    fallback_emb_fn = None
    total_batches = math.ceil(report.chroma_count / batch_size)

    # 3. Page through ChromaDB and upsert batches into Qdrant
    for batch_idx, offset in enumerate(range(0, report.chroma_count, batch_size), start=1):
        batch = chroma_collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas", "embeddings"],
        )
        ids = batch.get("ids") or []
        documents = batch.get("documents") or []
        metadatas = batch.get("metadatas") or []
        embeddings = batch.get("embeddings")

        points_to_upsert: list[PointStruct] = []
        batch_chroma_ids: list[str] = []

        for i, chroma_id in enumerate(ids):
            report.processed += 1
            doc = documents[i] if i < len(documents) else None
            meta = metadatas[i] if i < len(metadatas) else {}
            raw_emb = embeddings[i] if embeddings is not None and i < len(embeddings) else None

            try:
                if raw_emb is None and regenerate_missing:
                    if fallback_emb_fn is None:
                        from chromadb.utils import embedding_functions

                        fallback_emb_fn = embedding_functions.DefaultEmbeddingFunction()
                    raw_emb = fallback_emb_fn([doc])[0]
                    report.regenerated_embeddings += 1

                vector = _normalize_vector(raw_emb, qdrant_cfg.vector_dim)
                sparse_vec = sparse_encoder.encode_document(doc, avgdl=corpus_avgdl)
                point_id = chroma_id_to_uuid5(chroma_id)
                payload = _build_payload(chroma_id, doc, meta)
                points_to_upsert.append(
                    PointStruct(
                        id=point_id,
                        vector={
                            DENSE_VECTOR_NAME: vector,
                            SPARSE_VECTOR_NAME: sparse_vec,
                        },
                        payload=payload,
                    )
                )
                batch_chroma_ids.append(chroma_id)
            except Exception as exc:
                report.failed += 1
                err_msg = str(exc)
                report.failures.append({"chroma_id": str(chroma_id), "error": err_msg})
                logger.error("Record validation failed for '%s': %s", chroma_id, err_msg)

        if points_to_upsert:
            try:
                qdrant_client.upsert(
                    collection_name=target_qdrant_collection,
                    points=points_to_upsert,
                    wait=True,
                )
                report.succeeded += len(points_to_upsert)
            except Exception as exc:
                # Fall back to single-point upserts so exact failing IDs are isolated and reported
                logger.warning(
                    "Batch %d/%d upsert failed (%s). Retrying individually to isolate failing IDs...",
                    batch_idx,
                    total_batches,
                    exc,
                )
                for cid, point in zip(batch_chroma_ids, points_to_upsert):
                    try:
                        qdrant_client.upsert(
                            collection_name=target_qdrant_collection,
                            points=[point],
                            wait=True,
                        )
                        report.succeeded += 1
                    except Exception as item_exc:
                        report.failed += 1
                        report.failures.append({"chroma_id": cid, "error": str(item_exc)})
                        logger.error("Upsert failed for '%s': %s", cid, item_exc)

        logger.info(
            "Batch %d/%d complete | processed=%d/%d | succeeded=%d | failed=%d",
            batch_idx,
            total_batches,
            report.processed,
            report.chroma_count,
            report.succeeded,
            report.failed,
        )

    report.qdrant_count_after = qdrant_client.get_collection(target_qdrant_collection).points_count or 0
    # Refresh and persist corpus sparse statistics from the indexed Qdrant collection
    _, final_stats = resolve_corpus_sparse_encoder(
        client=qdrant_client,
        collection_name=target_qdrant_collection,
        encoder=sparse_encoder,
        persist=True,
    )
    save_sparse_stats(final_stats, collection_name=target_qdrant_collection)
    qdrant_client.close()
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotently migrate ChromaDB records and embeddings into Qdrant."
    )
    parser.add_argument(
        "--chroma-path",
        type=Path,
        default=CAMPUSGPT_DIR / "chroma_db",
        help="Path to the persistent ChromaDB directory.",
    )
    parser.add_argument(
        "--chroma-collection",
        type=str,
        default=None,
        help="Source ChromaDB collection name (defaults to CHROMA_COLLECTION or 'vitap').",
    )
    parser.add_argument(
        "--qdrant-collection",
        type=str,
        default=None,
        help="Target Qdrant collection name (defaults to QDRANT_COLLECTION or 'vitap').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of records per migration batch (default: 64).",
    )
    parser.add_argument(
        "--regenerate-missing",
        action="store_true",
        help="Regenerate embeddings via DefaultEmbeddingFunction only if missing in ChromaDB.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate the target Qdrant collection before migrating (required when upgrading schema).",
    )
    return parser.parse_args()


def main() -> int:
    load_env_file(CAMPUSGPT_DIR / ".env")
    args = parse_args()

    chroma_collection_name = args.chroma_collection or os.environ.get("CHROMA_COLLECTION", "vitap")
    report = migrate_chroma_to_qdrant(
        chroma_path=args.chroma_path,
        chroma_collection_name=chroma_collection_name,
        qdrant_collection_name=args.qdrant_collection,
        batch_size=args.batch_size,
        regenerate_missing=args.regenerate_missing,
        recreate=args.recreate,
    )

    logger.info(
        "Migration finished | chroma_count=%d | qdrant_before=%d | qdrant_after=%d | "
        "succeeded=%d | failed=%d | regenerated_embeddings=%d",
        report.chroma_count,
        report.qdrant_count_before,
        report.qdrant_count_after,
        report.succeeded,
        report.failed,
        report.regenerated_embeddings,
    )

    if report.failures:
        logger.error("Failed records (%d): %s", report.failed, report.failures)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
