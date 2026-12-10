"""Tests for Qdrant dense, sparse, hybrid RRF retrieval and API compatibility."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from qdrant_client import models

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.qdrant_store import (  # noqa: E402
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    ensure_collection,
    get_qdrant_client,
)
from rag.retriever import QdrantHybridRetriever  # noqa: E402
from rag.sparse import SparseBM25Encoder, token_to_index, tokenize  # noqa: E402


class FakeCrossEncoder:
    """Deterministic lightweight reranker stub matching CrossEncoder.predict interface."""

    def __init__(self, prefer_substring: str = "hostel") -> None:
        self.prefer_substring = prefer_substring.lower()

    def predict(self, pairs: list[list[str]]) -> list[float]:
        scores: list[float] = []
        for idx, (_query, doc) in enumerate(pairs):
            if self.prefer_substring in doc.lower():
                scores.append(10.0 - idx * 0.01)
            else:
                scores.append(-1.0 - idx * 0.01)
        return scores


@pytest.fixture(scope="module")
def qdrant_client():
    client = get_qdrant_client()
    yield client
    client.close()


@pytest.fixture(scope="module")
def live_retriever(qdrant_client):
    return QdrantHybridRetriever(client=qdrant_client, reranker=None)


def test_sparse_encoder_token_consistency_and_empty_inputs():
    encoder = SparseBM25Encoder()
    assert tokenize("What is the VIT-AP 75% attendance rule?") == ["what", "vit", "ap", "75", "attendance", "rule"]
    assert token_to_index("attendance") == token_to_index("attendance")

    empty_doc = encoder.encode_document("   ... ")
    assert empty_doc.indices == []
    assert empty_doc.values == []

    empty_query = encoder.encode_query("the and of")
    assert empty_query.indices == []
    assert empty_query.values == []

    doc_vec = encoder.encode_document("VIT-AP attendance attendance policy")
    q_vec = encoder.encode_query("attendance policy")
    assert set(q_vec.indices).issubset(set(doc_vec.indices))


def test_dense_only_retrieval(live_retriever):
    results = live_retriever.retrieve(
        query="What is the minimum attendance requirement for examinations?",
        top_k=4,
        mode="dense",
        enable_rerank=False,
    )
    assert len(results) == 4
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    for item in results:
        assert item["id"]
        assert item["document"]
        assert "source" in item["metadata"]
        assert 0.0 <= item["similarity"] <= 100.0
        assert "rerank_score" not in item


def test_sparse_only_retrieval(live_retriever):
    results = live_retriever.retrieve(
        query="plagiarism malpractice ethics",
        top_k=4,
        mode="sparse",
        enable_rerank=False,
    )
    assert len(results) > 0
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert any(
        "ethics" in r["metadata"].get("category", "").lower()
        or "plagiarism" in r["document"].lower()
        for r in results
    )


def test_hybrid_retrieval(live_retriever):
    results = live_retriever.retrieve(
        query="hostel affidavit curfew rules",
        top_k=5,
        mode="hybrid",
        enable_rerank=False,
    )
    assert len(results) == 5
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert any(r["metadata"].get("category") == "hostel" for r in results)


def test_rrf_ranking_boosts_multi_channel_overlap(qdrant_client):
    temp_collection = "_test_rrf_ranking_vitap"
    ensure_collection(client=qdrant_client, collection_name=temp_collection, vector_size=4, recreate=True)
    try:
        encoder = SparseBM25Encoder()
        # Point 1: rank-0 dense match, zero sparse match
        # Point 2: strong in BOTH dense (rank 1) and sparse (rank 1) -> wins under RRF
        # Point 3: rank-0 sparse match, poor dense match (behind filler points)
        docs = [
            "general campus notice",
            "hostel curfew attendance policy overlap rareterm",
            "specific keyword overlap rareterm rareterm",
        ] + [f"filler campus document {i}" for i in range(6)]
        avgdl = encoder.compute_avgdl(docs)
        points = [
            models.PointStruct(
                id=1,
                vector={
                    DENSE_VECTOR_NAME: [1.0, 0.0, 0.0, 0.0],
                    SPARSE_VECTOR_NAME: encoder.encode_document(docs[0], avgdl=avgdl),
                },
                payload={"chroma_id": "p1", "document": docs[0], "source": "s1.pdf", "category": "academic", "document_type": "policy"},
            ),
            models.PointStruct(
                id=2,
                vector={
                    DENSE_VECTOR_NAME: [0.9, 0.1, 0.0, 0.0],
                    SPARSE_VECTOR_NAME: encoder.encode_document(docs[1], avgdl=avgdl),
                },
                payload={"chroma_id": "p2", "document": docs[1], "source": "s2.pdf", "category": "hostel", "document_type": "affidavit"},
            ),
            models.PointStruct(
                id=3,
                vector={
                    DENSE_VECTOR_NAME: [0.0, 0.0, 1.0, 0.0],
                    SPARSE_VECTOR_NAME: encoder.encode_document(docs[2], avgdl=avgdl),
                },
                payload={"chroma_id": "p3", "document": docs[2], "source": "s3.pdf", "category": "ethics", "document_type": "policy"},
            ),
        ] + [
            models.PointStruct(
                id=10 + i,
                vector={
                    DENSE_VECTOR_NAME: [0.5, 0.5, 0.0, 0.0],
                    SPARSE_VECTOR_NAME: encoder.encode_document(docs[3 + i], avgdl=avgdl),
                },
                payload={"chroma_id": f"filler_{i}", "document": docs[3 + i], "source": "s4.pdf", "category": "academic", "document_type": "policy"},
            )
            for i in range(6)
        ]
        qdrant_client.upsert(collection_name=temp_collection, points=points, wait=True)

        class StubEmb:
            def embed_query(self, _texts):
                return [[1.0, 0.0, 0.0, 0.0]]

        # Override expected_dim=4 via config patch
        with patch.dict(os.environ, {"QDRANT_VECTOR_DIM": "4"}):
            retriever = QdrantHybridRetriever(
                client=qdrant_client,
                collection_name=temp_collection,
                embedding_fn=StubEmb(),
                sparse_encoder=encoder,
            )
            results = retriever.retrieve("rareterm overlap", top_k=3, mode="hybrid", enable_rerank=False)
            assert len(results) == 3
            assert results[0]["id"] == "p2"
    finally:
        if qdrant_client.collection_exists(temp_collection):
            qdrant_client.delete_collection(temp_collection)


def test_category_and_document_type_filters(live_retriever):
    hostel_only = live_retriever.retrieve(
        query="rules and affidavit",
        top_k=5,
        mode="hybrid",
        category="hostel",
        enable_rerank=False,
    )
    assert len(hostel_only) > 0
    assert all(r["metadata"].get("category") == "hostel" for r in hostel_only)

    schedule_only = live_retriever.retrieve(
        query="schedule dates",
        top_k=5,
        mode="hybrid",
        category="academic",
        document_type="schedule",
        enable_rerank=False,
    )
    assert len(schedule_only) > 0
    assert all(
        r["metadata"].get("category") == "academic"
        and r["metadata"].get("document_type") == "schedule"
        for r in schedule_only
    )


def test_reranking_enabled_and_disabled(qdrant_client):
    base_retriever = QdrantHybridRetriever(client=qdrant_client, reranker=FakeCrossEncoder("affidavit"))

    without_rerank = base_retriever.retrieve(
        query="hostel rules and attendance",
        top_k=4,
        mode="hybrid",
        enable_rerank=False,
    )
    assert len(without_rerank) == 4
    assert all("rerank_score" not in r for r in without_rerank)

    with_rerank = base_retriever.retrieve(
        query="hostel rules and attendance",
        top_k=4,
        mode="hybrid",
        enable_rerank=True,
    )
    assert len(with_rerank) == 4
    assert all("rerank_score" in r for r in with_rerank)
    rerank_scores = [r["rerank_score"] for r in with_rerank]
    assert rerank_scores == sorted(rerank_scores, reverse=True)


def test_empty_and_no_result_queries(live_retriever):
    for empty_q in ("", "   ", "?!..."):
        assert live_retriever.retrieve(empty_q, top_k=4, mode="hybrid") == []
        assert live_retriever.retrieve(empty_q, top_k=4, mode="dense") == []
        assert live_retriever.retrieve(empty_q, top_k=4, mode="sparse") == []

    no_match_filter = live_retriever.retrieve(
        query="attendance",
        top_k=4,
        mode="hybrid",
        category="nonexistent_category_xyz",
    )
    assert no_match_filter == []

    no_match_sparse = live_retriever.retrieve(
        query="zxqvbnmasdfghjkl99999",
        top_k=4,
        mode="sparse",
    )
    assert no_match_sparse == []


def test_api_query_response_compatibility():
    import app as campus_app

    # Mock LLM/web calls and model loaders so TestClient verifies API contract quickly
    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "generate_gemini_response", return_value="Students must maintain 75% attendance."),
        patch.object(campus_app, "search_web", return_value=[]),
        patch.object(campus_app, "GEMINI_API_KEY", "test-key"),
    ):
        with TestClient(campus_app.app) as client:
            payload = {
                "query": "What is the attendance requirement to write examinations?",
                "top_k": 3,
                "rag_mode": True,
                "enable_hybrid": True,
                "enable_rerank": False,
                "enable_rewrite": False,
            }

            with patch.dict(os.environ, {"RETRIEVAL_BACKEND": "chroma"}):
                chroma_resp = client.post("/api/query", json=payload)
            with patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}):
                qdrant_resp = client.post("/api/query", json=payload)

            assert chroma_resp.status_code == 200
            assert qdrant_resp.status_code == 200

            c_json = chroma_resp.json()
            q_json = qdrant_resp.json()

            expected_top_keys = {"answer", "results", "ollama_connected", "active_model", "rewritten_query"}
            assert expected_top_keys.issubset(c_json.keys())
            assert expected_top_keys.issubset(q_json.keys())
            assert len(q_json["results"]) == 3

            for item in q_json["results"]:
                assert {"id", "document", "metadata", "similarity"}.issubset(item.keys())
                assert "source" in item["metadata"]
