"""Phase 5.3 unit and integration tests for numeric grounding, conflict detection, table extraction, and latency optimizations."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.generation import UNAVAILABLE_ANSWER, deduplicate_retrieved_items, format_retrieved_context  # noqa: E402
from rag.grounding import (  # noqa: E402
    detect_context_conflicts,
    ensure_conflict_preservation,
    extract_numbers_normalized,
    query_requests_calculation,
    validate_numeric_grounding,
)
from rag.table_extract import (  # noqa: E402
    extract_pdf_text_structured,
    split_text_preserving_tables,
    structure_chunk_for_prompt,
)


def test_numeric_grounding_strips_hallucinations_and_abstains():
    # 1. Purely fabricated numeric answer on missing-info query -> abstains
    docs = ["The VIT-AP library uses KOHA software and RemoteXs with 19,734 volumes of books."]
    res_abstain = validate_numeric_grounding(
        answer="The exact penalty fee for losing a VIT-AP library smart card is INR 5000.",
        retrieved_docs=docs,
        query="What is the exact penalty fee in INR for losing a VIT-AP library smart card?",
    )
    assert res_abstain["abstained"] is True
    assert res_abstain["answer"] == UNAVAILABLE_ANSWER
    assert "5000" in res_abstain["unsupported_numbers"]

    # 1b. Ungrounded vague hedge on missing-info query -> abstains
    res_hedge = validate_numeric_grounding(
        answer="The exact fee for paper re-evaluation varies based on several factors. Contact the relevant department for details.",
        retrieved_docs=["A minimum of 75% attendance in each course is mandatory for FAT examinations."],
        query="What is the exact fee in INR to apply for paper re-evaluation after a VIT-AP FAT examination?",
    )
    assert res_hedge["abstained"] is True
    assert res_hedge["answer"] == UNAVAILABLE_ANSWER

    # 2. Mixed valid sentence + hallucinated arithmetic example -> keeps valid sentence only
    docs_eq = ["The statistical procedure of Equi percentile Equating is used by VIT to normalize scores across test forms."]
    res_partial = validate_numeric_grounding(
        answer=(
            "VIT uses Equipercentile Equating to normalize scores across test forms. "
            "For instance, if Session I score is 85 and Session II is 70, they sum to 155 and normalize to 80%."
        ),
        retrieved_docs=docs_eq,
        query="How does VIT normalize scores across test forms?",
    )
    assert res_partial["abstained"] is False
    assert "Equipercentile Equating" in res_partial["answer"]
    assert "155" not in res_partial["answer"]
    assert "85" not in res_partial["answer"]


def test_numeric_grounding_respects_explicit_calculations_and_equivalences():
    docs = [
        "First year GATE Qualified stipend is Rs. 31,000 per month. Second year GATE Qualified stipend is Rs. 35,000 per month.",
        "Students consuming liquor will be suspended for one year. Exam conducted on 7th December 2024.",
    ]

    # Explicit calculation requested: 31000 + 35000 = 66000 is allowed
    assert query_requests_calculation("Calculate the total of first year and second year GATE stipend?") is True
    res_calc = validate_numeric_grounding(
        answer="The combined total of first year (Rs. 31,000) and second year (Rs. 35,000) stipend is Rs. 66,000.",
        retrieved_docs=docs,
        query="Calculate the total of first year and second year GATE stipend?",
    )
    assert res_calc["abstained"] is False
    assert "66,000" in res_calc["answer"]

    # Word-number ("one" == "1") and ordinal ("7th" == "7") equivalences must pass cleanly
    res_equiv = validate_numeric_grounding(
        answer="Consuming liquor leads to suspension for 1 year. The exam was held on December 7, 2024.",
        retrieved_docs=docs,
        query="What is the liquor penalty and exam date?",
    )
    assert res_equiv["abstained"] is False
    assert res_equiv["unsupported_numbers"] == []
    assert "1 year" in res_equiv["answer"]
    assert "December 7, 2024" in res_equiv["answer"]


def test_conflict_detection_preserves_both_values_and_sources():
    # 1. Genuine conflict across two sources for the same hostel cash rule
    items = [
        {
            "document": "16. Students are advised not to keep large amounts of cash (i.e. more than Rs. 3000) in their rooms.",
            "metadata": {"source": "HOSTELLERS-AFFIDAVIT.pdf", "category": "hostel", "document_type": "affidavit"},
        },
        {
            "document": "Revised hostel notice: Students are permitted to keep up to Rs. 5000 in cash inside their hostel rooms.",
            "metadata": {"source": "Hostel-Circular.pdf", "category": "hostel", "document_type": "policy"},
        },
    ]
    conflicts = detect_context_conflicts("What is the maximum cash allowed in hostel rooms?", items)
    assert len(conflicts) == 1
    assert conflicts[0]["metric"] == "currency"

    # Even if LLM picks only Rs. 5000, conflict preserver restores Rs. 3000 + both source references
    preserved = ensure_conflict_preservation(
        "Students are permitted to keep up to Rs. 5000 in cash inside their hostel rooms.",
        conflicts,
    )
    assert "3000" in preserved
    assert "5000" in preserved
    assert "HOSTELLERS-AFFIDAVIT.pdf" in preserved
    assert "Hostel-Circular.pdf" in preserved

    # 2. Corpus stipend discrepancy (IDP+Draft vs VITREE brochure)
    stipend_items = [
        {
            "document": "Provide monthly stipends of up to Rs. 31,000 to research scholars.",
            "metadata": {"source": "IDP+Draft.pdf", "category": "academic", "document_type": "policy"},
        },
        {
            "document": "13. Research Fellowship (Ph.D) AP and Bhopal Campus: GATE Qualified Second year Rs. 35,000.",
            "metadata": {"source": "vitree-january-2025-information-brochure.pdf", "category": "admission", "document_type": "brochure"},
        },
    ]
    stipend_conflicts = detect_context_conflicts("What monthly research fellowship stipend is offered to scholars?", stipend_items)
    assert len(stipend_conflicts) >= 1


def test_conflict_detection_ignores_distinct_campuses_categories_and_years():
    # Different campuses -> NOT a conflict
    campus_items = [
        {
            "document": "VIT-AP University M.Sc. Data Science Caution Deposit is Rs. 3000/- refundable for First Year only.",
            "metadata": {"source": "Brochure-AP.pdf", "category": "admission", "document_type": "brochure"},
        },
        {
            "document": "Vellore and Chennai campus M.Sc. Data Science Caution Deposit is Rs. 2000/- refundable for First Year only.",
            "metadata": {"source": "Brochure-Vellore.pdf", "category": "admission", "document_type": "brochure"},
        },
    ]
    assert detect_context_conflicts("What is the M.Sc. Data Science caution deposit?", campus_items) == []

    # Different academic years -> NOT a conflict
    year_items = [
        {
            "document": "VITREE 2025 entrance exam duration is 2 hours on 7th December 2024.",
            "metadata": {"source": "vitree-2025.pdf", "category": "admission", "document_type": "brochure"},
        },
        {
            "document": "VITMEE 2026 entrance exam duration is 3 hours on 28th April 2026.",
            "metadata": {"source": "vitmee-2026.pdf", "category": "admission", "document_type": "brochure"},
        },
    ]
    assert detect_context_conflicts("What is the entrance exam duration?", year_items) == []

    # Different scholarship rank tiers -> NOT a conflict
    tier_items = [
        {
            "document": "VITEEE rank holders of 1 to 50 receive 75% Tuition fee waiver for four years.",
            "metadata": {"source": "DocA.pdf", "category": "admission", "document_type": "policy"},
        },
        {
            "document": "VITEEE rank holders of 51 to 100 receive 55% Tuition fee waiver for four years.",
            "metadata": {"source": "DocB.pdf", "category": "admission", "document_type": "policy"},
        },
    ]
    assert detect_context_conflicts("What tuition fee waiver is provided to VITEEE rank holders?", tier_items) == []


def test_table_and_schedule_extraction_and_runtime_structuring():
    # 1. Real PDF layout extraction preserves stipend table row/column alignment
    vitree_pdf = CAMPUSGPT_DIR / "data" / "pdfs" / "vitree-january-2025-information-brochure.pdf"
    extracted = extract_pdf_text_structured(vitree_pdf)
    assert "First year | ₹ 31,000 | ₹ 25,000" in extracted
    assert "Second year | ₹ 35,000 | ₹ 31,000" in extracted

    # 2. Table-preserving chunker keeps table header on continuation chunks
    table_text = "Category | Tuition Fee | Caution Deposit\n" + "\n".join(
        f"Tier-{i} | Rs. {80000 + i * 1000} | Rs. 3000" for i in range(40)
    )
    chunks = split_text_preserving_tables(table_text, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(ch.startswith("Category | Tuition Fee | Caution Deposit") for ch in chunks)

    # 3. Runtime structuring separates flattened AISP schedule slots cleanly
    flattened_schedule = (
        "Day-1, Saturday, 22nd Nov 2025 10:50 AM - 11:00 AM Tea/Coffee Break : Prakasam Auditorium Lobby (AB2) "
        "11:00 AM - 11:50 AM Keynote Address by: Dr. Surendra Pal (FIEEE, ISRO) Topic: Antenna Technology Venue: Prakasam Auditorium (AB2)"
    )
    structured = structure_chunk_for_prompt(flattened_schedule, {"document_type": "schedule"})
    lines = structured.splitlines()
    assert any(ln.startswith("10:50 AM - 11:00 AM") for ln in lines)
    assert any(ln.startswith("11:00 AM - 11:50 AM") and "Dr. Surendra Pal" in ln for ln in lines)


def test_deduplication_and_api_pipeline_integration():
    # 1. Prompt deduplication drops duplicate Code-of-Ethics chunks
    dup_items = [
        {"document": "Ragging is prohibited. Appeals go to Registrar.", "metadata": {"source": "Code-of-Ethics-VIT-AP.pdf", "category": "ethics", "document_type": "policy"}},
        {"document": "Ragging is prohibited.   Appeals go to Registrar.", "metadata": {"source": "Code-of-Ethics-VIT-AP (1).pdf", "category": "ethics", "document_type": "policy"}},
    ]
    assert len(deduplicate_retrieved_items(dup_items)) == 1
    ctx = format_retrieved_context(dup_items)
    assert ctx.count("Excerpt") == 1

    # 2. Reranker deduplicates before predicting
    import app as campus_app

    seen_pairs = []

    class RecordingReranker:
        def predict(self, pairs):
            seen_pairs.extend(pairs)
            return [1.0 - idx * 0.1 for idx in range(len(pairs))]

    with patch.object(campus_app, "reranker", RecordingReranker()):
        reranked = campus_app.rerank_passages("ragging appeal", dup_items, top_k=2)
        assert len(seen_pairs) == 1
        assert len(reranked) == 1

    # 3. End-to-end /api/query integration: numeric grounding + conflict preservation + timings_ms
    conflict_chunks = [
        {
            "id": "c1",
            "document": "16. Students are advised not to keep large amounts of cash (i.e. more than Rs. 3000) in their rooms.",
            "metadata": {"source": "HOSTELLERS-AFFIDAVIT.pdf", "category": "hostel", "document_type": "affidavit"},
            "similarity": 68.0,
        },
        {
            "id": "c2",
            "document": "Revised hostel notice: Students are permitted to keep up to Rs. 5000 in cash inside their hostel rooms.",
            "metadata": {"source": "Hostel-Circular.pdf", "category": "hostel", "document_type": "policy"},
            "similarity": 66.0,
        },
    ]

    class StubRet:
        reranker = None

        def retrieve_with_diagnostics(self, **kwargs):
            return {
                "results": conflict_chunks,
                "candidates_count": 2,
                "top_dense_similarity": 68.0,
                "timings_ms": {"retrieval_ms": 4.0, "rerank_ms": 1.0, "total_ms": 5.0},
            }

    # Stub LLM returns only Rs. 5000 plus a hallucinated Rs. 9999 sentence
    def fake_ollama_post(url, json=None, timeout=25):
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "response": (
                    "Students are permitted to keep up to Rs. 5000 in cash inside their hostel rooms. "
                    "A fine of Rs. 9999 applies for violations."
                )
            },
        )

    with (
        patch.object(campus_app, "load_fine_tuned_model", lambda: None),
        patch.object(campus_app, "load_reranker", lambda: None),
        patch.object(campus_app, "init_qdrant", lambda: None),
        patch.object(campus_app, "get_qdrant_retriever", return_value=StubRet()),
        patch.object(campus_app, "GEMINI_API_KEY", None),
        patch.object(campus_app, "fine_tuned_pipeline", None),
        patch.object(campus_app, "get_available_model", return_value="qwen2.5:3b"),
        patch.object(campus_app.requests, "post", side_effect=fake_ollama_post),
        patch.dict(os.environ, {"RETRIEVAL_BACKEND": "qdrant"}),
    ):
        with TestClient(campus_app.app) as client:
            resp = client.post("/api/query", json={"query": "What is the maximum cash allowed in hostel rooms?", "top_k": 2})
            assert resp.status_code == 200
            data = resp.json()
            assert "9999" not in data["answer"]
            assert "5000" in data["answer"]
            assert "3000" in data["answer"]
            assert "HOSTELLERS-AFFIDAVIT.pdf" in data["answer"]
            assert "Hostel-Circular.pdf" in data["answer"]
            assert {"retrieval_ms", "rerank_ms", "prompt_ms", "generation_ms", "total_ms"}.issubset(
                data["timings_ms"].keys()
            )
