"""Profile CPU CrossEncoder reranking, weak-context scores, and Qwen2.5-0.5B generation latency."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.generation import (  # noqa: E402
    build_rag_system_prompt,
    build_rag_user_prompt,
    deduplicate_retrieved_items,
    format_retrieved_context,
)
from rag.qdrant_store import get_qdrant_client, resolve_corpus_sparse_encoder  # noqa: E402
from rag.retriever import QdrantHybridRetriever  # noqa: E402
from scripts.evaluate_phase31 import compute_metrics, summarize_latencies, summarize_metrics  # noqa: E402


def main() -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import app as campus_app

    campus_app.load_reranker()
    campus_app.load_fine_tuned_model()
    qdrant_client = get_qdrant_client()
    sparse_enc, _ = resolve_corpus_sparse_encoder(qdrant_client, persist=False)

    dataset = json.loads((CAMPUSGPT_DIR / "scripts" / "eval_dataset.json").read_text(encoding="utf-8"))
    in_corpus = dataset["in_corpus_queries"]
    external_queries = dataset["external_queries"]

    retriever = QdrantHybridRetriever(
        client=qdrant_client,
        embedding_fn=campus_app.emb_fn,
        sparse_encoder=sparse_enc,
        reranker=campus_app.reranker,
    )

    # Warmup
    _ = retriever.retrieve_with_diagnostics("warmup attendance requirement", top_k=4, mode="hybrid", enable_rerank=True)

    # 1. Profile Reranker: candidate_limit=20 vs 12 (with and without dedup before rerank)
    rerank_configs = [
        ("limit20_raw", 20, False),
        ("limit20_dedup", 20, True),
        ("limit12_dedup", 12, True),
        ("limit10_dedup", 10, True),
    ]

    rerank_profile: dict[str, Any] = {}
    in_corpus_top_rerank_scores: list[dict[str, Any]] = []
    for name, cand_limit, dedup_before in rerank_configs:
        rows = []
        ret_ms_list = []
        rr_ms_list = []
        for q in in_corpus:
            diag = retriever.retrieve_with_diagnostics(
                query=q["query"],
                top_k=cand_limit,
                mode="hybrid",
                category=q["category"],
                document_type=q["document_type"],
                enable_rerank=False,
                candidate_limit=cand_limit,
            )
            cands = diag["results"]
            if dedup_before:
                cands = deduplicate_retrieved_items(cands)
            t_rr = time.perf_counter()
            if cands and campus_app.reranker:
                pairs = [[q["query"], c["document"]] for c in cands]
                scores = campus_app.reranker.predict(pairs)
                for idx, sc in enumerate(scores):
                    cands[idx]["rerank_score"] = float(sc)
                cands.sort(key=lambda x: x["rerank_score"], reverse=True)
            rr_ms = (time.perf_counter() - t_rr) * 1000.0
            final = cands[:10]
            m = compute_metrics([r["id"] for r in final], q["relevant_ids"], q["relevant_groups"])
            rows.append(m)
            ret_ms_list.append(diag["timings_ms"]["retrieval_ms"])
            rr_ms_list.append(rr_ms)
            if name == "limit20_dedup":
                in_corpus_top_rerank_scores.append({
                    "id": q["id"],
                    "top_dense_sim": diag["top_dense_similarity"],
                    "top_rerank_score": round(final[0]["rerank_score"], 3) if final else -99.0,
                })
        rerank_profile[name] = {
            "metrics": summarize_metrics(rows),
            "retrieval_ms": summarize_latencies(ret_ms_list),
            "rerank_ms": summarize_latencies(rr_ms_list),
        }

    # Also measure CrossEncoder scores on external / unanswerable queries
    ext_scores = []
    for eq in external_queries:
        diag = retriever.retrieve_with_diagnostics(
            query=eq["query"],
            top_k=4,
            mode="hybrid",
            enable_rerank=True,
            candidate_limit=12,
        )
        res = diag["results"]
        ext_scores.append({
            "id": eq["id"],
            "query": eq["query"],
            "top_dense_sim": diag["top_dense_similarity"],
            "top_rerank_score": round(res[0]["rerank_score"], 3) if res and "rerank_score" in res[0] else -99.0,
        })

    # 2. Verify LoRA adapter disable_adapter() behavior & profile CPU generation
    pipe = campus_app.fine_tuned_pipeline
    model_obj = pipe.model
    tok = pipe.tokenizer
    print("torch.get_num_threads():", torch.get_num_threads(), "os.cpu_count():", os.cpu_count())
    print("Model class:", type(model_obj).__name__, "has disable_adapter:", hasattr(model_obj, "disable_adapter"))
    print("Model config use_cache:", getattr(model_obj.config, "use_cache", None))

    # Test adapter difference on a simple probe
    probe_prompt = "Question: What is the official motto of VIT-AP University?\nAnswer:"
    probe_inputs = tok(probe_prompt, return_tensors="pt")
    with torch.inference_mode():
        logits_lora = model_obj(**probe_inputs).logits[0, -1, :5].tolist()
        with model_obj.disable_adapter():
            logits_base = model_obj(**probe_inputs).logits[0, -1, :5].tolist()
    max_logit_diff = max(abs(a - b) for a, b in zip(logits_lora, logits_base))
    with torch.inference_mode():
        logits_after = model_obj(**probe_inputs).logits[0, -1, :5].tolist()
    restored_diff = max(abs(a - b) for a, b in zip(logits_lora, logits_after))

    # Profile generation across 4 representative queries with top_k=4 max_new=256 vs top_k=3 max_new=160
    sample_queries = [
        in_corpus[0],   # q01 DYOD
        in_corpus[9],   # q10 MSc Data Science
        in_corpus[12],  # q13 Attendance
        in_corpus[24],  # q25 Motto
    ]
    gen_profiles: dict[str, list[dict[str, Any]]] = {"k4_max256": [], "k3_max160": []}

    for cfg_name, top_k_ctx, max_new in [("k4_max256", 4, 256), ("k3_max160", 3, 160)]:
        for q in sample_queries:
            diag = retriever.retrieve_with_diagnostics(
                query=q["query"],
                top_k=top_k_ctx,
                mode="hybrid",
                category=q["category"],
                document_type=q["document_type"],
                enable_rerank=True,
                candidate_limit=12,
            )
            ctx = format_retrieved_context(diag["results"], is_external=False)
            messages = [
                {"role": "system", "content": build_rag_system_prompt(is_external=False)},
                {"role": "user", "content": build_rag_user_prompt(q["query"], ctx, is_external=False)},
            ]
            formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(formatted, return_tensors="pt")
            in_len = int(inputs["input_ids"].shape[1])

            t0 = time.perf_counter()
            with torch.inference_mode(), model_obj.disable_adapter():
                out_ids = model_obj.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.eos_token_id,
                )
            gen_ms = (time.perf_counter() - t0) * 1000.0
            out_tokens = int(out_ids.shape[1] - in_len)
            answer_text = tok.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
            gen_profiles[cfg_name].append({
                "id": q["id"],
                "input_tokens": in_len,
                "output_tokens": out_tokens,
                "gen_ms": round(gen_ms, 2),
                "ms_per_token": round(gen_ms / max(1, out_tokens), 2),
                "answer_preview": answer_text[:180],
            })

    report = {
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "lora_disable_verified": {
            "max_logit_diff_disabled_vs_enabled": round(max_logit_diff, 6),
            "restored_diff_after_context": round(restored_diff, 6),
        },
        "rerank_ablation": rerank_profile,
        "in_corpus_rerank_scores_min_p10_median": {
            "min": min(x["top_rerank_score"] for x in in_corpus_top_rerank_scores),
            "p10": sorted(x["top_rerank_score"] for x in in_corpus_top_rerank_scores)[2],
            "median": round(statistics.median(x["top_rerank_score"] for x in in_corpus_top_rerank_scores), 3),
            "lowest5": sorted(in_corpus_top_rerank_scores, key=lambda x: x["top_rerank_score"])[:5],
        },
        "external_rerank_scores": sorted(ext_scores, key=lambda x: x["top_rerank_score"]),
        "generation_profile": gen_profiles,
    }
    out_path = CAMPUSGPT_DIR / "scripts" / "cpu_profile_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    qdrant_client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
