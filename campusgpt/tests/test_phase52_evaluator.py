"""Unit tests for Phase 5.2 deterministic answer quality evaluator and calibration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.evaluator import (  # noqa: E402
    aggregate_results,
    decompose_claims,
    evaluate_case,
    extract_canonical_numbers,
    is_abstention,
    score_citations,
    score_claim_faithfulness,
    score_numerical_accuracy,
)
from scripts.evaluate_phase52 import validate_evaluator_calibration  # noqa: E402


def test_canonical_number_and_time_normalization():
    nums = extract_canonical_numbers("On class days 7.30 pm, caution deposit Rs. 3,000/- and fee 80,000 INR.")
    assert "7:30" in nums
    assert "3000" in nums
    assert "80000" in nums

    # Markdown list numbers like "1. " and "2. " must not be flagged as hallucinated numbers
    list_nums = extract_canonical_numbers("1. Maintain 75% attendance.\n2. CGPA 9.0 is exempt.", strip_list_prefixes=True)
    assert "1" not in list_nums
    assert "2" not in list_nums
    assert "75" in list_nums
    assert "9.0" in list_nums


def test_claim_faithfulness_catches_unsupported_numbers_and_claims():
    docs = ["Caution Deposit Rs. 3000/- (VIT-AP University) refundable for First Year only."]
    res_good = score_claim_faithfulness(
        answer="The refundable caution deposit for VIT-AP University is Rs. 3000/- for the First Year only.",
        retrieved_docs=docs,
        question="What is the caution deposit at VIT-AP?",
    )
    assert res_good["claim_faithfulness"] == 1.0

    res_hallucinated = score_claim_faithfulness(
        answer="The caution deposit is Rs. 20,000 per student.",
        retrieved_docs=docs,
        question="What is the caution deposit at VIT-AP?",
    )
    assert res_hallucinated["claim_faithfulness"] == 0.0
    assert len(res_hallucinated["unsupported_claims"]) == 1


def test_retrieval_vs_generation_failure_separation():
    case = {
        "id": "sep_test",
        "origin": "targeted",
        "domain": "regulations",
        "case_type": "answerable",
        "query": "What is the attendance requirement and exemption?",
        "expected_sources": ["VIT-AP-Academic-Regulations.pdf"],
        "expected_facts": [
            {"label": "75% attendance", "any_of": ["75%"]},
            {"label": "9.0 CGPA exemption", "any_of": ["9.0"]},
        ],
        "required_numbers": ["75", "9.0"],
    }

    # Case A: Retrieval missed the 9.0 chunk -> retrieval_failure
    partial_ret = [{"document": "A minimum of 75% attendance is required.", "metadata": {"source": "VIT-AP-Academic-Regulations.pdf"}}]
    ev_ret_fail = evaluate_case(case, "A minimum of 75% attendance is required.", partial_ret)
    assert ev_ret_fail["retrieval_evidence_recall"] == 0.5
    assert ev_ret_fail["failure_type"] == "retrieval_failure"

    # Case B: Retrieval supplied full evidence, but generator omitted 9.0 -> generation_failure
    full_ret = [{"document": "A minimum of 75% attendance is required. Students with 9.0 CGPA are exempt.", "metadata": {"source": "VIT-AP-Academic-Regulations.pdf"}}]
    ev_gen_fail = evaluate_case(case, "A minimum of 75% attendance is required.", full_ret)
    assert ev_gen_fail["retrieval_evidence_recall"] == 1.0
    assert ev_gen_fail["failure_type"] == "generation_failure"

    # Case C: Retrieval supplied full evidence and generator got both -> pass
    ev_pass = evaluate_case(case, "A minimum of 75% attendance is required, and 9.0 CGPA students are exempt.", full_ret)
    assert ev_pass["exact_answer_correctness"] == 1.0
    assert ev_pass["failure_type"] == "pass"


def test_manual_calibration_examples_and_dataset_integrity():
    cal = validate_evaluator_calibration()
    assert cal["exact_agreement_rate"] == 1.0
    assert cal["faithfulness_agreement_rate"] == 1.0

    ds_path = CAMPUSGPT_DIR / "scripts" / "eval_phase52_dataset.json"
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    assert len(ds["cases"]) == 55
    origins = {c["origin"] for c in ds["cases"]}
    assert origins == {"eval_dataset", "phase4_live_trial", "targeted"}
    assert sum(1 for c in ds["cases"] if c["case_type"] == "missing_info") == 4
    assert sum(1 for c in ds["cases"] if c["case_type"] == "conflict") == 3
