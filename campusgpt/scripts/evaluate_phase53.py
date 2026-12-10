"""Phase 5.3 Benchmark Runner: Reuses Phase 5.2 dataset & evaluator and compares against Phase 5.2 results."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

import app as campus_app  # noqa: E402
from rag.evaluator import aggregate_results, evaluate_case  # noqa: E402
from rag.generation import (  # noqa: E402
    build_rag_system_prompt,
    build_rag_user_prompt,
    clean_llm_answer,
    format_retrieved_context,
    should_trigger_secondary_web_fallback,
)
from rag.grounding import (  # noqa: E402
    detect_context_conflicts,
    ensure_conflict_preservation,
    validate_numeric_grounding,
)
from scripts.evaluate_phase52 import detect_retrieval_backend, retrieve_for_case  # noqa: E402


def run_phase53_case(case: dict[str, Any], backend: str, top_k: int = 4) -> dict[str, Any]:
    """Execute full Phase 5.3 retrieval + conflict detection + grounded generation + validation."""
    chunks, ret_ms = retrieve_for_case(case, backend=backend, top_k=top_k)
    query = case["query"]

    t_p0 = time.perf_counter()
    conflicts = detect_context_conflicts(query, chunks)
    ctx = format_retrieved_context(chunks, is_external=False, conflicts=conflicts)
    messages = [
        {"role": "system", "content": build_rag_system_prompt(is_external=False)},
        {"role": "user", "content": build_rag_user_prompt(query=query, context_text=ctx, is_external=False)},
    ]
    prompt = campus_app.fine_tuned_pipeline.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    prompt_ms = (time.perf_counter() - t_p0) * 1000.0

    t_g0 = time.perf_counter()
    model_obj = getattr(campus_app.fine_tuned_pipeline, "model", None)
    adapter_ctx = model_obj.disable_adapter() if (model_obj is not None and hasattr(model_obj, "disable_adapter")) else None
    max_new = int(os.environ.get("LOCAL_MAX_NEW_TOKENS", "256"))
    with torch.inference_mode():
        if adapter_ctx is not None:
            with adapter_ctx:
                outputs = campus_app.fine_tuned_pipeline(prompt, max_new_tokens=max_new, do_sample=False)
        else:
            outputs = campus_app.fine_tuned_pipeline(prompt, max_new_tokens=max_new, do_sample=False)
    gen_ms = (time.perf_counter() - t_g0) * 1000.0

    raw = outputs[0]["generated_text"]
    raw = raw[len(prompt):].strip() if raw.startswith(prompt) else raw.strip()

    t_v0 = time.perf_counter()
    numeric_check = validate_numeric_grounding(
        answer=raw,
        retrieved_docs=[str(c.get("document") or "") for c in chunks],
        query=query,
    )
    validated_ans = numeric_check["answer"]
    web_fallback = should_trigger_secondary_web_fallback(
        answer=validated_ans,
        query=query,
        has_local_results=bool(chunks),
        is_external_query=False,
        category=case.get("category"),
        document_type=case.get("document_type"),
    )
    cleaned = clean_llm_answer(validated_ans)
    if conflicts:
        cleaned = ensure_conflict_preservation(cleaned, conflicts)
    val_ms = (time.perf_counter() - t_v0) * 1000.0

    total_ms = ret_ms + prompt_ms + gen_ms + val_ms
    ev = evaluate_case(
        case=case,
        answer=cleaned,
        retrieved_results=chunks,
        web_fallback_triggered=web_fallback,
        latency_ms=total_ms,
    )
    ev["stage_timings_ms"] = {
        "retrieval_rerank_ms": round(ret_ms, 2),
        "prompt_ms": round(prompt_ms, 2),
        "generation_ms": round(gen_ms, 2),
        "validation_ms": round(val_ms, 2),
        "total_ms": round(total_ms, 2),
    }
    ev["numeric_removed_claims"] = numeric_check["removed_claims"]
    ev["numeric_abstained"] = numeric_check["abstained"]
    ev["conflicts_detected_count"] = len(conflicts)
    return ev


def build_phase53_markdown(
    p52_summary: dict[str, Any],
    p53_summary: dict[str, Any],
    p53_by_origin: dict[str, Any],
    p53_rows: list[dict[str, Any]],
    backend_used: str,
) -> str:
    """Render Phase 5.3 vs Phase 5.2 comparison report."""
    lines = [
        "# CampusGPT Phase 5.3 — Grounded Answer Reliability Report",
        "",
        f"- **Generated (UTC)**: `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Retrieval Backend Used**: `{backend_used}` (412 chunks, hybrid search + deduplicated CrossEncoder reranking)",
        f"- **Benchmark Dataset**: `eval_phase52_dataset.json` (`{p53_summary['total_cases']}` cases)",
        "- **Local Model**: `Qwen/Qwen2.5-0.5B-Instruct` (`disable_adapter()`, `torch.inference_mode()`, `do_sample=False`, `max_new_tokens=256`)",
        "",
        "---",
        "",
        "## 1. Phase 5.2 vs. Phase 5.3 Benchmark Comparison (55 Cases)",
        "",
        "| Metric | Phase 5.2 (Base Qwen2.5-0.5B) | Phase 5.3 (Reliable Grounded) | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]

    metrics = [
        ("Exact Answer Correctness", "exact_answer_correctness", "{:.1%}"),
        ("Exact Correct (When Retrieval Complete)", "exact_correct_when_retrieval_complete", "{:.1%}"),
        ("Claim-Level Faithfulness", "claim_faithfulness", "{:.1%}"),
        ("Numerical Accuracy", "numerical_accuracy", "{:.1%}"),
        ("Completeness", "completeness", "{:.1%}"),
        ("Abstention Accuracy (Missing Info)", "abstention_accuracy", "{:.1%}"),
        ("False Abstention Rate (Answerable)", "false_abstention_rate", "{:.1%}"),
        ("Conflict Detection Accuracy", "conflict_detection_accuracy", "{:.1%}"),
        ("Citation Precision", "citation_precision", "{:.1%}"),
        ("Retrieval Evidence Recall", "retrieval_evidence_recall", "{:.1%}"),
    ]

    for label, key, fmt in metrics:
        v52 = p52_summary[key]
        v53 = p53_summary[key]
        diff = v53 - v52
        sign = "+" if diff >= 0 else ""
        lines.append(f"| {label} | {fmt.format(v52)} | {fmt.format(v53)} | {sign}{diff:.1%} |")

    for lat_key, lat_label in [("mean", "Mean Latency (ms)"), ("p50", "P50 Latency (ms)"), ("p95", "P95 Latency (ms)")]:
        v52 = p52_summary["latency_ms"][lat_key]
        v53 = p53_summary["latency_ms"][lat_key]
        pct = ((v53 - v52) / v52 * 100.0) if v52 else 0.0
        lines.append(f"| {lat_label} | {v52:.1f} | {v53:.1f} | {v53 - v52:+.1f} ({pct:+.1f}%) |")

    fb52 = p52_summary["failure_breakdown"]
    fb53 = p53_summary["failure_breakdown"]
    lines.extend([
        "",
        "### Failure Attribution Comparison (55 Cases)",
        "",
        "| Phase | Pass | Retrieval Failure Only | Generation Failure Only | Both |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Phase 5.2 | {fb52['pass']} | {fb52['retrieval_failure']} | {fb52['generation_failure']} | {fb52['both']} |",
        f"| Phase 5.3 | {fb53['pass']} | {fb53['retrieval_failure']} | {fb53['generation_failure']} | {fb53['both']} |",
        "",
        "---",
        "",
        "## 2. Per-Stage Latency Breakdown (Phase 5.3)",
        "",
    ])

    ret_mean = sum(r["stage_timings_ms"]["retrieval_rerank_ms"] for r in p53_rows) / len(p53_rows)
    pr_mean = sum(r["stage_timings_ms"]["prompt_ms"] for r in p53_rows) / len(p53_rows)
    gen_mean = sum(r["stage_timings_ms"]["generation_ms"] for r in p53_rows) / len(p53_rows)
    val_mean = sum(r["stage_timings_ms"]["validation_ms"] for r in p53_rows) / len(p53_rows)

    lines.extend([
        "| Stage | Mean (ms) | Share of Total |",
        "| :--- | :---: | :---: |",
        f"| Retrieval + Deduplicated Rerank | {ret_mean:.1f} | {ret_mean / p53_summary['latency_ms']['mean']:.1%} |",
        f"| Prompt + Table/Schedule Structuring + Conflict Scan | {pr_mean:.1f} | {pr_mean / p53_summary['latency_ms']['mean']:.1%} |",
        f"| Local CPU Generation (Qwen2.5-0.5B) | {gen_mean:.1f} | {gen_mean / p53_summary['latency_ms']['mean']:.1%} |",
        f"| Numeric Validation + Sanitization + Conflict Preservation | {val_mean:.1f} | {val_mean / p53_summary['latency_ms']['mean']:.1%} |",
        "",
        "---",
        "",
        "## 3. Dataset Slice Breakdown (Phase 5.3)",
        "",
        "| Slice | Cases | Exact Correct | Claim Faithfulness | Numerical Acc | Completeness |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for origin_key, origin_label in [
        ("eval_dataset", "eval_dataset.json (30)"),
        ("phase4_live_trial", "Phase 4 in-corpus (13)"),
        ("targeted", "Targeted edge cases (12)"),
    ]:
        sub = p53_by_origin.get(origin_key, {})
        if sub:
            lines.append(
                f"| {origin_label} | {sub['total_cases']} | {sub['exact_answer_correctness']:.1%} | "
                f"{sub['claim_faithfulness']:.1%} | {sub['numerical_accuracy']:.1%} | {sub['completeness']:.1%} |"
            )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 5.3 evaluation against Phase 5.2 benchmark.")
    parser.add_argument("--dataset", default=str(CAMPUSGPT_DIR / "scripts" / "eval_phase52_dataset.json"))
    parser.add_argument("--p52-json", default=str(CAMPUSGPT_DIR / "scripts" / "phase52_eval_results.json"))
    parser.add_argument("--backend", choices=["auto", "qdrant", "chroma"], default="auto")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--out-json", default=str(CAMPUSGPT_DIR / "scripts" / "phase53_eval_results.json"))
    parser.add_argument("--out-md", default=str(CAMPUSGPT_DIR / "scripts" / "phase53_eval_report.md"))
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = dataset["cases"]
    p52_data = json.loads(Path(args.p52_json).read_text(encoding="utf-8"))
    p52_summary = p52_data["summaries"]["base_qwen_p51_prompt"]

    backend_used = detect_retrieval_backend(args.backend)
    campus_app.load_fine_tuned_model()
    campus_app.load_reranker()
    assert campus_app.fine_tuned_pipeline is not None

    rows: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, start=1):
        ev = run_phase53_case(case, backend=backend_used, top_k=args.top_k)
        rows.append(ev)
        print(
            f"[{idx:02d}/{len(cases)}] {case['id']}: exact={ev['exact_answer_correctness']} "
            f"faith={ev['claim_faithfulness']} num={ev['numerical_accuracy']} "
            f"lat={ev['latency_ms']:.0f}ms fail={ev['failure_type']}",
            flush=True,
        )

    p53_summary = aggregate_results(rows)
    p53_by_origin = {
        origin: aggregate_results([r for r in rows if r["origin"] == origin])
        for origin in ("eval_dataset", "phase4_live_trial", "targeted")
    }

    payload = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "retrieval_backend_used": backend_used,
            "top_k": args.top_k,
            "total_cases": len(cases),
        },
        "phase52_baseline_summary": p52_summary,
        "phase53_summary": p53_summary,
        "phase53_by_origin": p53_by_origin,
        "per_case_results": rows,
    }
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(
        build_phase53_markdown(p52_summary, p53_summary, p53_by_origin, rows, backend_used),
        encoding="utf-8",
    )
    print(json.dumps({"phase52": p52_summary, "phase53": p53_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
