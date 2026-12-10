"""Regression tests for zero-context, weak-context, offline web fallback, LoRA gating, timeout retry, and numeric hallucination."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.generation import OFFLINE_WEB_UNAVAILABLE_ANSWER, UNAVAILABLE_ANSWER, has_sufficient_evidence  # noqa: E402
from rag.retriever import QdrantHybridRetriever  # noqa: E402


class _StubRet:
    reranker = None

    def __init__(self, results: list[dict], top_sim: float = 0.0) -> None:
        self._results = results
        self._top_sim = top_sim

    def retrieve_with_diagnostics(self, **kwargs):
        return {
            "results": list(self._results),
            "candidates_count": len(self._results),
            "top_dense_similarity": self._top_sim if self._results else 0.0,
            "timings_ms": {"retrieval_ms": 3.0, "rerank_ms": 1.0, "total_ms": 4.0},
        }


def test_zero_context_never_calls_local_llm_and_abstains():
    import app as campus_app

    called = {"local": False, "ollama": False}

    def forbid_local(*args, **kwargs):
        called["local"] = True
        return [{"generated_text": "Fabricated curfew 7:30 PM"}]

    def forbid_ollama(*args, **kwargs):
        called["ollama"] = True
        return SimpleNamespace(status_code=200, json=lambda: {"response": "Fabricated answer"})

    fake_pipe = SimpleNamespace(
        tokenizer=SimpleNamespace(apply_chat_template=lambda m, **kw: "prompt"),
        model=None,
        __call__=forbid_local,
    )

    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "init_qdrant", lambda: None),
        patch.object(campus_app, "get_qdrant_retriever", return_value=_StubRet([], top_sim=0.0)),
        patch.object(campus_app, "fine_tuned_pipeline", fake_pipe),
        patch.object(campus_app, "GEMINI_API_KEY", None),
        patch.object(campus_app, "get_available_model", return_value="qwen2.5:3b"),
        patch.object(campus_app, "search_web", return_value=[]),
        patch.object(campus_app.requests, "post", side_effect=forbid_ollama),
        patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}),
    ):
        with TestClient(campus_app.app) as client:
            resp = client.post(
                "/api/query",
                json={"query": "What is the attendance rule?", "category": "nonexistent_cat", "top_k": 4},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert called["local"] is False
            assert called["ollama"] is False
            assert data["results"] == []
            assert data["web_fallback_triggered"] is True
            assert data["answer"] == OFFLINE_WEB_UNAVAILABLE_ANSWER


def test_weak_context_rerank_guard_blocks_llm_hallucination():
    import app as campus_app

    # Weak CrossEncoder scores (< -1.5) for both a VIT-AP-scoped and a non-VIT-AP query
    weak_vitap_chunks = [
        {
            "id": "HOSTELLERS-AFFIDAVIT.txt_0",
            "document": "On class days, all hostellers need to be inside the hostel by 7.30 pm.",
            "metadata": {"source": "HOSTELLERS-AFFIDAVIT.pdf", "category": "hostel", "document_type": "affidavit"},
            "similarity": 50.03,
            "rerank_score": -1.94,
        }
    ]
    assert has_sufficient_evidence(weak_vitap_chunks) is False

    llm_invoked = {"count": 0}

    def count_llm(*args, **kwargs):
        llm_invoked["count"] += 1
        return SimpleNamespace(status_code=200, json=lambda: {"response": "Rs. 45,000 per semester."})

    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "init_qdrant", lambda: None),
        patch.object(campus_app, "get_qdrant_retriever", return_value=_StubRet(weak_vitap_chunks, top_sim=50.03)),
        patch.object(campus_app, "fine_tuned_pipeline", None),
        patch.object(campus_app, "GEMINI_API_KEY", None),
        patch.object(campus_app, "get_available_model", return_value="qwen2.5:3b"),
        patch.object(campus_app, "search_web", return_value=[]),
        patch.object(campus_app.requests, "post", side_effect=count_llm),
        patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}),
    ):
        with TestClient(campus_app.app) as client:
            # VIT-AP query with weak evidence must abstain deterministically without calling LLM
            r1 = client.post(
                "/api/query",
                json={"query": "What is the latest 2026 B.Tech Category 1 hostel mess fee structure in INR?"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["answer"] == UNAVAILABLE_ANSWER
            assert d1["active_model"] == "Weak Evidence Guard"
            assert llm_invoked["count"] == 0

            # Non-VIT-AP query with weak evidence routes to web fallback, and when offline refuses cleanly
            r2 = client.post(
                "/api/query",
                json={"query": "What is the APSRTC bus timing from Vijayawada railway station?"},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["web_fallback_triggered"] is True
            assert d2["results"] == []
            assert d2["answer"] == OFFLINE_WEB_UNAVAILABLE_ANSWER
            assert llm_invoked["count"] == 0


def test_offline_web_fallback_cannot_fabricate_even_with_local_model():
    import app as campus_app

    # External query below calibrated 44.0% threshold, Gemini fails (DNS/network), DDG returns []
    irrelevant_local = [
        {
            "id": "IDP+Draft.txt_1",
            "document": "VIT-AP University was established in Amaravati.",
            "metadata": {"source": "IDP+Draft.pdf", "category": "academic", "document_type": "policy"},
            "similarity": 38.5,
        }
    ]

    local_called = {"flag": False}

    class SpyPipeline:
        tokenizer = SimpleNamespace(apply_chat_template=lambda m, **kw: "prompt")
        model = None

        def __call__(self, *args, **kwargs):
            local_called["flag"] = True
            return [{"generated_text": "promptYes, Tuesday is a statutory holiday."}]

    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "init_qdrant", lambda: None),
        patch.object(campus_app, "get_qdrant_retriever", return_value=_StubRet(irrelevant_local, top_sim=38.5)),
        patch.object(campus_app, "fine_tuned_pipeline", SpyPipeline()),
        patch.object(campus_app, "GEMINI_API_KEY", "test-key"),
        patch.object(campus_app, "generate_gemini_response", side_effect=campus_app.GeminiAPIError("DNS failed")),
        patch.object(campus_app, "get_available_model", return_value=None),
        patch.object(campus_app, "search_web", return_value=[]),
        patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}),
    ):
        with TestClient(campus_app.app) as client:
            resp = client.post("/api/query", json={"query": "Is tomorrow a public holiday in Andhra Pradesh?"})
            assert resp.status_code == 200
            data = resp.json()
            assert local_called["flag"] is False
            assert data["web_fallback_triggered"] is True
            assert data["results"] == []
            assert "holiday" not in data["answer"].lower() or "unavailable" in data["answer"].lower()
            assert data["answer"] == OFFLINE_WEB_UNAVAILABLE_ANSWER


def test_grounded_rag_disables_closed_book_lora_adapter_by_default():
    import app as campus_app

    events: list[str] = []

    class SpyModel:
        @contextmanager
        def disable_adapter(self):
            events.append("disabled_enter")
            try:
                yield
            finally:
                events.append("disabled_exit")

    class SpyPipeline:
        def __init__(self) -> None:
            self.tokenizer = SimpleNamespace(apply_chat_template=lambda m, **kw: "PROMPT::")
            self.model = SpyModel()

        def __call__(self, prompt, **kwargs):
            events.append("generate_called")
            assert events[-2] == "disabled_enter"
            return [{"generated_text": prompt + "The motto is Apply Knowledge, Improve Life!"}]

    with (
        patch.object(campus_app, "fine_tuned_pipeline", SpyPipeline()),
        patch.object(campus_app, "GEMINI_API_KEY", None),
        patch.object(campus_app, "get_available_model", return_value=None),
    ):
        # Local grounded RAG
        ans, _, model_name, _, _ = campus_app._synthesize_answer(
            query="What is the motto?",
            context_text="[Excerpt 1]\nApply Knowledge, Improve Life!",
            is_external=False,
            history=None,
            active_model=None,
        )
        assert "Apply Knowledge, Improve Life!" in ans
        assert model_name == "Fine-Tuned CampusGPT (Local)"
        assert events == ["disabled_enter", "generate_called", "disabled_exit"]

        # Web-snippet grounded RAG must ALSO disable the closed-book VIT-AP LoRA adapter
        events.clear()
        ans_web, _, _, _, _ = campus_app._synthesize_answer(
            query="What is the weather?",
            context_text="[Web Excerpt 1]\nSunny 30C in Amaravati.",
            is_external=True,
            history=None,
            active_model=None,
        )
        assert ans_web
        assert events == ["disabled_enter", "generate_called", "disabled_exit"]


def test_numeric_hallucination_regression_cases():
    import app as campus_app

    # Case A: Model misstates M.Sc. tuition fee as Rs. 3,000 + hallucinates Rs. 99,999 registration fee
    msc_chunks = [
        {
            "id": "msc_2",
            "document": "M.Sc. Data Science Category-1 Annual Tuition Fee at VIT-AP is Rs. 80,000. Caution Deposit Rs. 3,000/- refundable.",
            "metadata": {"source": "M.Sc.Programme-With-Entrance-Information-Brochure.pdf", "category": "admission", "document_type": "brochure"},
            "similarity": 69.0,
            "rerank_score": 5.2,
        }
    ]

    def fake_ollama_hallucinate(url, json=None, timeout=25):
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "response": (
                    "The annual tuition fee is Rs. 80,000. "
                    "A non-refundable registration fee of Rs. 99,999 is also charged."
                )
            },
        )

    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "init_qdrant", lambda: None),
        patch.object(campus_app, "get_qdrant_retriever", return_value=_StubRet(msc_chunks, top_sim=69.0)),
        patch.object(campus_app, "fine_tuned_pipeline", None),
        patch.object(campus_app, "GEMINI_API_KEY", None),
        patch.object(campus_app, "get_available_model", return_value="qwen2.5:3b"),
        patch.object(campus_app.requests, "post", side_effect=fake_ollama_hallucinate),
        patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}),
    ):
        with TestClient(campus_app.app) as client:
            resp = client.post("/api/query", json={"query": "What is the M.Sc. Data Science tuition fee at VIT-AP?"})
            assert resp.status_code == 200
            ans = resp.json()["answer"]
            assert "80,000" in ans
            assert "99,999" not in ans

    # Case B: Purely fabricated web numeric answer is also stripped/abstained
    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "init_qdrant", lambda: None),
        patch.object(campus_app, "get_qdrant_retriever", return_value=_StubRet([], top_sim=0.0)),
        patch.object(campus_app, "fine_tuned_pipeline", None),
        patch.object(campus_app, "GEMINI_API_KEY", None),
        patch.object(campus_app, "get_available_model", return_value="qwen2.5:3b"),
        patch.object(campus_app, "search_web", return_value=[{"title": "AP Bus", "snippet": "APSRTC runs buses from Vijayawada.", "url": "https://example.com"}]),
        patch.object(
            campus_app.requests,
            "post",
            side_effect=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: {"response": "Buses leave every 17 minutes at Rs. 450."}),
        ),
        patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}),
    ):
        with TestClient(campus_app.app) as client:
            resp = client.post("/api/query", json={"query": "What is the APSRTC bus timing?"})
            assert resp.status_code == 200
            assert resp.json()["answer"] == UNAVAILABLE_ANSWER


def test_qdrant_transient_timeout_retry_and_503_on_persistent_failure():
    import app as campus_app

    # 1. Transient timeout on first query_points call succeeds on retry
    calls = {"n": 0}

    class FlakyClient:
        def query_points(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("timed out")
            pt = SimpleNamespace(
                id="p1",
                score=0.75,
                vector={"dense": [1.0, 0.0, 0.0, 0.0]},
                payload={"chroma_id": "c1", "document": "75% attendance required", "source": "VIT-AP-Academic-Regulations.pdf"},
            )
            return SimpleNamespace(points=[pt])

    class StubEmb:
        def embed_query(self, _texts):
            return [[1.0, 0.0, 0.0, 0.0]]

    with patch.dict(os.environ, {"QDRANT_VECTOR_DIM": "4"}):
        ret = QdrantHybridRetriever(
            client=FlakyClient(),
            embedding_fn=StubEmb(),
            reranker=None,
        )
        res = ret.retrieve("attendance", top_k=2, mode="dense", enable_rerank=False)
        assert calls["n"] == 2
        assert len(res) == 1
        assert res[0]["id"] == "c1"

    # 2. Persistent Qdrant timeout surfaces clean 503 Service Unavailable (not raw 500)
    class DeadRetriever:
        def retrieve_with_diagnostics(self, **kwargs):
            raise TimeoutError("timed out")

    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "init_qdrant", lambda: None),
        patch.object(campus_app, "get_qdrant_retriever", return_value=DeadRetriever()),
        patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}),
    ):
        with TestClient(campus_app.app) as client:
            resp = client.post("/api/query", json={"query": "What is the attendance rule?"})
            assert resp.status_code == 503
            assert "unavailable" in resp.json()["detail"].lower()
