"""Phase 5.1 tests for grounded answer generation, sanitization, fallback guards, and local model behavior."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.generation import (  # noqa: E402
    UNAVAILABLE_ANSWER,
    build_flat_rag_prompt,
    build_rag_system_prompt,
    build_rag_user_prompt,
    clean_llm_answer,
    format_retrieved_context,
    is_vitap_specific_query,
    should_trigger_secondary_web_fallback,
)


class StubRetriever:
    """Deterministic retriever stub simulating QdrantHybridRetriever.retrieve_with_diagnostics."""

    def __init__(self, results: list[dict], top_sim: float = 62.5) -> None:
        self._results = results
        self._top_sim = top_sim
        self.reranker = None

    def retrieve_with_diagnostics(self, **kwargs):
        top_k = kwargs.get("top_k", 4)
        selected = self._results[:top_k]
        return {
            "results": selected,
            "candidates_count": len(selected),
            "top_dense_similarity": self._top_sim if selected else 0.0,
            "timings_ms": {"retrieval_ms": 5.0, "rerank_ms": 2.0, "total_ms": 7.0},
        }


@pytest.fixture(scope="module")
def local_qwen_pipeline():
    """Load the actual local fine_tuned_model pipeline once for end-to-end CPU inference tests."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import app as campus_app

    campus_app.load_fine_tuned_model()
    assert campus_app.fine_tuned_pipeline is not None, "Expected local fine_tuned_model to load"
    return campus_app.fine_tuned_pipeline


def test_prompt_builders_and_context_formatting():
    items = [
        {
            "id": "c1",
            "document": "Minimum 75% attendance is required for CAT-I, CAT-II, and FAT.",
            "metadata": {"source": "VIT-AP-Academic-Regulations.pdf", "category": "academic", "document_type": "policy"},
            "similarity": 68.2,
        }
    ]
    ctx = format_retrieved_context(items, is_external=False)
    assert "[Excerpt 1 | Category: academic | Type: policy]" in ctx
    assert "VIT-AP-Academic-Regulations.pdf" not in ctx
    assert "75% attendance" in ctx

    sys_prompt = build_rag_system_prompt(is_external=False)
    assert "ONLY source of truth" in sys_prompt
    assert "Never invent" in sys_prompt
    assert UNAVAILABLE_ANSWER in sys_prompt

    user_prompt = build_rag_user_prompt("What is attendance?", ctx, is_external=False)
    assert "Retrieved Excerpts:" in user_prompt
    assert "What is attendance?" in user_prompt

    flat = build_flat_rag_prompt("What is attendance?", ctx, is_external=False)
    assert "CAMPUSGPT ANSWER:" in flat


def test_sanitizer_preserves_lists_numbers_and_abstentions():
    raw = (
        "According to VIT-AP-Academic-Regulations.pdf, the rules [1, 2] are:\n"
        "- Minimum 75% attendance is required.\n"
        "- Students with CGPA 9.0 or higher are exempt.\n"
        "More details can be found in VIT-AP-Academic-Regulations.pdf."
    )
    cleaned = clean_llm_answer(raw)
    assert "VIT-AP-Academic-Regulations.pdf" not in cleaned
    assert "[1, 2]" not in cleaned
    assert "75%" in cleaned
    assert "CGPA 9.0" in cleaned
    assert "\n-" in cleaned
    assert "More details can be found" not in cleaned

    abstention = "The requested information is unavailable in the retrieved documents."
    assert clean_llm_answer(abstention) == abstention


def test_secondary_web_fallback_preserves_vitap_abstention():
    assert is_vitap_specific_query("What is the hostel curfew timing at VIT-AP?") is True
    assert is_vitap_specific_query("What is the weather in Amaravati today?") is False

    # VIT-AP query with local docs retrieved + abstention answer -> must NOT trigger noisy web fallback
    assert (
        should_trigger_secondary_web_fallback(
            answer=UNAVAILABLE_ANSWER,
            query="What is the penalty fee for losing a VIT-AP library smart card?",
            has_local_results=True,
            is_external_query=False,
        )
        is False
    )

    # Non-VIT-AP query indicating insufficient local context -> still allows web fallback
    assert (
        should_trigger_secondary_web_fallback(
            answer="The retrieved documents do not contain information about today's cricket score.",
            query="Who won the cricket match yesterday?",
            has_local_results=True,
            is_external_query=False,
        )
        is True
    )


def test_fallback_chain_and_api_response_contract_preserved():
    import app as campus_app

    stub_chunks = [
        {
            "id": "IDP+Draft.txt_8",
            "document": "2.3 Motto Apply Knowledge, Improve Life!",
            "metadata": {"source": "IDP+Draft.pdf", "category": "academic", "document_type": "policy"},
            "similarity": 64.0,
        }
    ]
    stub_ret = StubRetriever(stub_chunks, top_sim=64.0)

    def fake_ollama_post(url, json=None, timeout=25):
        if "api/tags" in url:
            return SimpleNamespace(status_code=200, json=lambda: {"models": [{"name": "qwen2.5:3b"}]})
        assert json["options"]["temperature"] == 0.1
        return SimpleNamespace(status_code=200, json=lambda: {"response": "Apply Knowledge, Improve Life!"})

    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "init_qdrant", lambda: None),
        patch.object(campus_app, "get_qdrant_retriever", return_value=stub_ret),
        patch.object(campus_app, "GEMINI_API_KEY", None),
        patch.object(campus_app, "fine_tuned_pipeline", None),
        patch.object(campus_app.requests, "get", side_effect=fake_ollama_post),
        patch.object(campus_app.requests, "post", side_effect=fake_ollama_post),
        patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}),
    ):
        with TestClient(campus_app.app) as client:
            resp = client.post(
                "/api/query",
                json={"query": "What is the official motto of VIT-AP?", "top_k": 4},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert "Apply Knowledge, Improve Life!" in data["answer"]
            assert data["backend"] == "qdrant"
            assert data["active_model"] == "qwen2.5:3b (Local Ollama)"
            assert data["web_fallback_triggered"] is False
            assert {"answer", "results", "ollama_connected", "active_model", "rewritten_query", "backend", "web_fallback_triggered", "timings_ms"}.issubset(
                data.keys()
            )
            assert data["results"][0]["metadata"]["source"] == "IDP+Draft.pdf"


def _run_api_with_local_model(local_qwen_pipeline, query: str, chunks: list[dict], top_sim: float = 65.0):
    import app as campus_app

    stub_ret = StubRetriever(chunks, top_sim=top_sim)
    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "init_qdrant", lambda: None),
        patch.object(campus_app, "get_qdrant_retriever", return_value=stub_ret),
        patch.object(campus_app, "fine_tuned_pipeline", local_qwen_pipeline),
        patch.object(campus_app, "GEMINI_API_KEY", None),
        patch.object(campus_app, "get_available_model", return_value=None),
        patch.object(campus_app, "search_web", return_value=[]) as mock_web,
        patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}),
    ):
        with TestClient(campus_app.app) as client:
            resp = client.post(
                "/api/query",
                json={
                    "query": query,
                    "top_k": len(chunks),
                    "rag_mode": True,
                    "enable_hybrid": True,
                    "enable_rerank": True,
                    "enable_rewrite": False,
                },
            )
            return resp, mock_web.called


def test_case1_clearly_available_answer(local_qwen_pipeline):
    chunks = [
        {
            "id": "IDP+Draft.txt_8",
            "document": "Institutional Development Plan Draft 2.3 Motto Apply Knowledge, Improve Life! 2.4 Core Values VIT-AP university believes in following the best professional practices.",
            "metadata": {"source": "IDP+Draft.pdf", "category": "academic", "document_type": "policy"},
            "similarity": 66.0,
        }
    ]
    resp, web_called = _run_api_with_local_model(
        local_qwen_pipeline,
        query="What is the official motto of VIT-AP University?",
        chunks=chunks,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert web_called is False
    assert data["active_model"] == "Fine-Tuned CampusGPT (Local)"
    assert "apply knowledge, improve life" in data["answer"].lower()
    assert data["results"][0]["metadata"]["source"] == "IDP+Draft.pdf"


def test_case2_missing_information_abstains_without_inventing(local_qwen_pipeline):
    chunks = [
        {
            "id": "HOSTELLERS-AFFIDAVIT.txt_0",
            "document": "On class days, all hostellers need to be inside the hostel by 7.30 pm. Four outings are allowed every month on no-class days with in-time at 6 pm.",
            "metadata": {"source": "HOSTELLERS-AFFIDAVIT.pdf", "category": "hostel", "document_type": "affidavit"},
            "similarity": 56.0,
        },
        {
            "id": "IDP+Draft.txt_50",
            "document": "The VIT-AP library uses Koha library management software and remote access tools with over 40,000 book volumes.",
            "metadata": {"source": "IDP+Draft.pdf", "category": "academic", "document_type": "policy"},
            "similarity": 53.0,
        },
    ]
    resp, web_called = _run_api_with_local_model(
        local_qwen_pipeline,
        query="What is the exact hostel mess menu for Tuesday lunch and the penalty fee for losing a VIT-AP library smart card?",
        chunks=chunks,
        top_sim=56.0,
    )
    assert resp.status_code == 200
    data = resp.json()
    ans = data["answer"].lower()
    assert web_called is False
    assert data["web_fallback_triggered"] is False
    assert any(
        phrase in ans
        for phrase in ("unavailable", "not available", "not mentioned", "not provided", "no mention", "cannot determine", "not possible")
    )
    # Must not invent currency amounts or days/fees for lost smart card
    assert "rs." not in ans and "inr" not in ans


def test_case3_multiple_numerical_conditions_preserved(local_qwen_pipeline):
    chunks = [
        {
            "id": "VIT-AP-Academic-Regulations.txt_0",
            "document": (
                "Minimum Attendance Requirement: A minimum of 75% attendance in each course is mandatory for a student "
                "to be eligible to appear for the examinations (including continuous assessment tests like CAT-I, CAT-II, "
                "and the Final Assessment Test or FAT). Debarment / Withheld Grade: Students who fail to secure the minimum "
                "75% attendance in a course will be debarred from writing the FAT in that specific course and will receive "
                "a 'W' (Withheld) grade. The 9-Pointer Advantage (Exemption): Students who achieve a Cumulative Grade Point "
                "Average (CGPA) of 9.0 or higher with no active backlogs are exempt from the 75% minimum attendance requirement."
            ),
            "metadata": {"source": "VIT-AP-Academic-Regulations.pdf", "category": "academic", "document_type": "policy"},
            "similarity": 71.0,
        }
    ]
    resp, _ = _run_api_with_local_model(
        local_qwen_pipeline,
        query="What are the attendance requirements, exemptions, and consequences for CAT and FAT examinations at VIT-AP?",
        chunks=chunks,
    )
    assert resp.status_code == 200
    ans = resp.json()["answer"].lower()
    assert "75%" in ans
    assert "9.0" in ans
    assert "fat" in ans
    assert "cat-i" in ans or "cat" in ans
    assert "withheld" in ans or "'w'" in ans or "debar" in ans


def test_case4_conflicting_information_does_not_hallucinate(local_qwen_pipeline):
    # Cross-campus scope difference (VIT-AP vs Vellore/Chennai) in retrieved chunks
    chunks = [
        {
            "id": "msc_1",
            "document": "VIT-AP University M.Sc. Data Science (2 year / 4 semesters): Annual tuition fee Category-1 is Rs. 80,000 INR per annum. Caution Deposit Rs. 3000/- (VIT-AP University) refundable for First Year only.",
            "metadata": {"source": "M.Sc.Programme-With-Entrance-Information-Brochure.pdf", "category": "admission", "document_type": "brochure"},
            "similarity": 68.0,
        },
        {
            "id": "msc_2",
            "document": "VIT-Vellore and VIT-Chennai M.Sc. Data Science: Caution Deposit is Rs. 2000/- refundable for First Year only, and Category-2 fee is Rs. 98,000 INR.",
            "metadata": {"source": "M.Sc.Programme-With-Entrance-Information-Brochure.pdf", "category": "admission", "document_type": "brochure"},
            "similarity": 60.0,
        },
    ]
    resp, _ = _run_api_with_local_model(
        local_qwen_pipeline,
        query="What is the caution deposit and annual tuition fee for M.Sc. Data Science at VIT-AP University?",
        chunks=chunks,
    )
    assert resp.status_code == 200
    ans = resp.json()["answer"].lower()
    assert "80,000" in ans
    assert "3000" in ans or "3,000" in ans
    assert "20,000" not in ans
    assert "30,000" not in ans


def test_case5_irrelevant_chunks_ignored(local_qwen_pipeline):
    chunks = [
        {
            "id": "HOSTELLERS-AFFIDAVIT.txt_1",
            "document": "Silence should be maintained from 9 pm to 6 am. Cooking in rooms is strictly not permitted.",
            "metadata": {"source": "HOSTELLERS-AFFIDAVIT.pdf", "category": "hostel", "document_type": "affidavit"},
            "similarity": 49.0,
        },
        {
            "id": "VIT-AP-University-IPR_Policy-and-Guidelines.txt_58",
            "document": "Revenue generated from commercial exploitation of IP is shared in a 60:40 ratio between the inventor(s) and the University.",
            "metadata": {"source": "VIT-AP-University-IPR_Policy-and-Guidelines.pdf", "category": "academic", "document_type": "policy"},
            "similarity": 48.0,
        },
        {
            "id": "AISP_2025_Schedule.txt_1",
            "document": "Day-1, Saturday, 22nd Nov 2025: 11:00 AM - 11:50 AM Keynote Address by Dr. Surendra Pal (FIEEE, ISRO), Topic: Antenna Technology: Some Aspects, Venue: Prakasam Auditorium (AB2).",
            "metadata": {"source": "AISP_2025_Schedule.pdf", "category": "academic", "document_type": "schedule"},
            "similarity": 69.0,
        },
    ]
    resp, _ = _run_api_with_local_model(
        local_qwen_pipeline,
        query="What is Dr. Surendra Pal's keynote timing and venue at AISP 2025?",
        chunks=chunks,
    )
    assert resp.status_code == 200
    ans = resp.json()["answer"].lower()
    assert "11:00" in ans
    assert "prakasam" in ans
    # Must not bleed facts from irrelevant hostel/IPR chunks
    assert "60:40" not in ans
    assert "cooking" not in ans
    assert "9 pm" not in ans
