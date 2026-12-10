"""Phase 3.1 comprehensive evaluation: ChromaDB vs Qdrant, Reranking ablation, and Threshold calibration."""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.qdrant_store import get_qdrant_client, resolve_corpus_sparse_encoder  # noqa: E402
from rag.retriever import QdrantHybridRetriever  # noqa: E402

EXTERNAL_KEYWORDS = [
    r"\bnews\b", r"\bevent\b", r"\bevents\b", r"\brecent\b", r"\blatest\b",
    r"\bhappen\b", r"\bhappened\b", r"\bcurrent\b", r"\btoday\b", r"\byesterday\b",
    r"\bweather\b", r"\bcalendar\b", r"\bweb\b", r"\binternet\b", r"\bgoogle\b",
    r"\b2025\b", r"\b2026\b", r"\blast year\b", r"\bthis year\b",
]


def load_env() -> None:
    env_path = CAMPUSGPT_DIR / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def compute_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    relevant_groups: list[list[str]],
) -> dict[str, float]:
    """Compute Recall@5, Recall@10, MRR@10, and nDCG@10 (chunk-level and group-level)."""
    rel_set = set(relevant_ids)
    top5 = retrieved_ids[:5]
    top10 = retrieved_ids[:10]

    # Chunk-level Recall@K
    recall5_chunk = len(set(top5) & rel_set) / len(rel_set) if rel_set else 0.0
    recall10_chunk = len(set(top10) & rel_set) / len(rel_set) if rel_set else 0.0

    # Group-level Recall@K (each distinct relevant passage counts once even if duplicated in corpus)
    recall5_group = (
        sum(1 for grp in relevant_groups if set(grp) & set(top5)) / len(relevant_groups)
        if relevant_groups
        else 0.0
    )
    recall10_group = (
        sum(1 for grp in relevant_groups if set(grp) & set(top10)) / len(relevant_groups)
        if relevant_groups
        else 0.0
    )

    # MRR@10
    mrr = 0.0
    for idx, cid in enumerate(top10, start=1):
        if cid in rel_set:
            mrr = 1.0 / idx
            break

    # Standard binary nDCG@10 on relevant_ids
    dcg = 0.0
    for idx, cid in enumerate(top10, start=1):
        if cid in rel_set:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(10, len(rel_set))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg10_chunk = (dcg / idcg) if idcg > 0 else 0.0

    # Group-deduplicated nDCG@10 (each relevant group credited at most once)
    seen_groups: set[int] = set()
    dcg_group = 0.0
    for idx, cid in enumerate(top10, start=1):
        for g_idx, grp in enumerate(relevant_groups):
            if g_idx not in seen_groups and cid in grp:
                seen_groups.add(g_idx)
                dcg_group += 1.0 / math.log2(idx + 1)
                break
    ideal_group_hits = min(10, len(relevant_groups))
    idcg_group = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_group_hits + 1))
    ndcg10_group = (dcg_group / idcg_group) if idcg_group > 0 else 0.0

    return {
        "recall_at_5": recall5_group,
        "recall_at_10": recall10_group,
        "chunk_recall_at_5": recall5_chunk,
        "chunk_recall_at_10": recall10_chunk,
        "mrr": mrr,
        "ndcg_at_10": ndcg10_group,
        "chunk_ndcg_at_10": ndcg10_chunk,
    }


def summarize_metrics(per_query: list[dict[str, Any]]) -> dict[str, float]:
    if not per_query:
        return {}
    keys = ["recall_at_5", "recall_at_10", "chunk_recall_at_5", "chunk_recall_at_10", "mrr", "ndcg_at_10", "chunk_ndcg_at_10"]
    return {k: round(sum(q[k] for q in per_query) / len(per_query), 4) for k in keys}


def summarize_latencies(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return {
        "mean_ms": round(statistics.mean(ordered), 2),
        "p50_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "min_ms": round(ordered[0], 2),
        "max_ms": round(ordered[-1], 2),
    }


def run_chroma_hybrid(
    campus_app: Any,
    query: str,
    category: str | None,
    document_type: str | None,
    top_k: int = 10,
    candidate_limit: int = 20,
    enable_rerank: bool = False,
) -> dict[str, Any]:
    """Run ChromaDB + BM25 + RRF (and optional reranking) with separate retrieval/rerank timings."""
    t_ret_start = time.perf_counter()
    if category and document_type:
        where_filter = {"$and": [{"category": category}, {"document_type": document_type}]}
    elif category:
        where_filter = {"category": category}
    elif document_type:
        where_filter = {"document_type": document_type}
    else:
        where_filter = {}

    if where_filter:
        vec_raw = campus_app.collection.query(query_texts=[query], n_results=candidate_limit, where=where_filter)
    else:
        vec_raw = campus_app.collection.query(query_texts=[query], n_results=candidate_limit)

    vec_cands: list[dict[str, Any]] = []
    if vec_raw and vec_raw.get("documents"):
        for i in range(len(vec_raw["documents"][0])):
            dist = vec_raw["distances"][0][i]
            vec_cands.append({
                "id": vec_raw["ids"][0][i],
                "document": vec_raw["documents"][0][i],
                "metadata": vec_raw["metadatas"][0][i],
                "similarity": round((1.0 / (1.0 + dist)) * 100.0, 2),
            })

    bm25_cands = campus_app.bm25_searcher.search(
        query,
        top_n=candidate_limit,
        category=category,
        document_type=document_type,
    )
    fused = campus_app.reciprocal_rank_fusion(vec_cands, bm25_cands)
    retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

    t_rerank_start = time.perf_counter()
    if enable_rerank and campus_app.reranker and fused:
        final_results = campus_app.rerank_passages(query, list(fused), top_k=top_k)
    else:
        final_results = fused[:top_k]
    rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0

    top_vec_sim = vec_cands[0]["similarity"] if vec_cands else 0.0
    return {
        "results": final_results,
        "top_dense_similarity": top_vec_sim,
        "retrieval_ms": round(retrieval_ms, 2),
        "rerank_ms": round(rerank_ms, 2),
        "total_ms": round(retrieval_ms + rerank_ms, 2),
    }


def main() -> int:
    load_env()
    import app as campus_app

    dataset_path = CAMPUSGPT_DIR / "scripts" / "eval_dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    in_corpus = dataset["in_corpus_queries"]
    external_queries = dataset["external_queries"]

    # Load reranker once
    campus_app.load_reranker()
    qdrant_client = get_qdrant_client()
    sparse_enc, corpus_stats = resolve_corpus_sparse_encoder(qdrant_client, persist=True)

    retriever_no_rerank = QdrantHybridRetriever(
        client=qdrant_client,
        embedding_fn=campus_app.emb_fn,
        sparse_encoder=sparse_enc,
        reranker=None,
    )
    retriever_with_rerank = QdrantHybridRetriever(
        client=qdrant_client,
        embedding_fn=campus_app.emb_fn,
        sparse_encoder=sparse_enc,
        reranker=campus_app.reranker,
    )

    # Warmup ONNX + CrossEncoder + Qdrant + ChromaDB
    _ = run_chroma_hybrid(campus_app, "warmup attendance", None, None, top_k=5, enable_rerank=True)
    _ = retriever_with_rerank.retrieve_with_diagnostics("warmup attendance", top_k=5, mode="hybrid", enable_rerank=True)

    configs = [
        ("chroma_hybrid_no_rerank", "chroma", False),
        ("chroma_hybrid_rerank", "chroma", True),
        ("qdrant_hybrid_no_rerank", "qdrant", False),
        ("qdrant_hybrid_rerank", "qdrant", True),
    ]

    eval_results: dict[str, Any] = {
        "corpus_stats": corpus_stats.to_dict(),
        "chroma_count": campus_app.collection.count(),
        "qdrant_count": qdrant_client.get_collection(corpus_stats.source.split(":", 1)[-1]).points_count,
        "reranker_loaded": campus_app.reranker is not None,
        "num_in_corpus_queries": len(in_corpus),
        "num_external_queries": len(external_queries),
        "configurations": {},
        "per_query_comparison": [],
        "threshold_calibration": {},
    }

    per_query_store: dict[str, dict[str, Any]] = {q["id"]: {"query": q["query"], "domain": q["domain"], "filters": {"category": q["category"], "document_type": q["document_type"]}} for q in in_corpus}

    for cfg_name, backend, use_rerank in configs:
        query_rows: list[dict[str, Any]] = []
        ret_latencies: list[float] = []
        rerank_latencies: list[float] = []
        total_latencies: list[float] = []
        by_domain: dict[str, list[dict[str, Any]]] = {}
        filtered_rows: list[dict[str, Any]] = []
        unfiltered_rows: list[dict[str, Any]] = []

        for q in in_corpus:
            if backend == "chroma":
                out = run_chroma_hybrid(
                    campus_app,
                    query=q["query"],
                    category=q["category"],
                    document_type=q["document_type"],
                    top_k=10,
                    candidate_limit=20,
                    enable_rerank=use_rerank,
                )
                ret_ms = out["retrieval_ms"]
                rr_ms = out["rerank_ms"]
                tot_ms = out["total_ms"]
            else:
                active_ret = retriever_with_rerank if use_rerank else retriever_no_rerank
                diag = active_ret.retrieve_with_diagnostics(
                    query=q["query"],
                    top_k=10,
                    mode="hybrid",
                    category=q["category"],
                    document_type=q["document_type"],
                    enable_rerank=use_rerank,
                    candidate_limit=20,
                )
                out = diag
                ret_ms = diag["timings_ms"]["retrieval_ms"]
                rr_ms = diag["timings_ms"]["rerank_ms"]
                tot_ms = diag["timings_ms"]["total_ms"]

            retrieved_ids = [r["id"] for r in out["results"]]
            m = compute_metrics(retrieved_ids, q["relevant_ids"], q["relevant_groups"])
            row = {
                "id": q["id"],
                "domain": q["domain"],
                **m,
                "retrieval_ms": ret_ms,
                "rerank_ms": rr_ms,
                "total_ms": tot_ms,
                "top_dense_similarity": out["top_dense_similarity"],
                "top5_ids": retrieved_ids[:5],
            }
            query_rows.append(row)
            ret_latencies.append(ret_ms)
            rerank_latencies.append(rr_ms)
            total_latencies.append(tot_ms)
            by_domain.setdefault(q["domain"], []).append(row)
            if q["category"] or q["document_type"]:
                filtered_rows.append(row)
            else:
                unfiltered_rows.append(row)

            per_query_store[q["id"]][cfg_name] = {
                "recall_at_5": m["recall_at_5"],
                "recall_at_10": m["recall_at_10"],
                "mrr": round(m["mrr"], 4),
                "ndcg_at_10": round(m["ndcg_at_10"], 4),
                "top_dense_similarity": out["top_dense_similarity"],
                "retrieval_ms": ret_ms,
                "rerank_ms": rr_ms,
                "top3_ids": retrieved_ids[:3],
            }

        eval_results["configurations"][cfg_name] = {
            "overall": summarize_metrics(query_rows),
            "by_domain": {dom: summarize_metrics(rows) for dom, rows in by_domain.items()},
            "filtered_subset": summarize_metrics(filtered_rows),
            "unfiltered_subset": summarize_metrics(unfiltered_rows),
            "latency": {
                "retrieval_ms": summarize_latencies(ret_latencies),
                "rerank_ms": summarize_latencies(rerank_latencies),
                "total_ms": summarize_latencies(total_latencies),
            },
        }

    eval_results["per_query_comparison"] = list(per_query_store.values())

    # --- Requirement 5: Calibrate Qdrant similarity threshold for web fallback ---
    in_corpus_sims_qdrant_hybrid: list[dict[str, Any]] = []
    in_corpus_sims_qdrant_dense: list[dict[str, Any]] = []
    in_corpus_sims_chroma: list[dict[str, Any]] = []
    for q in in_corpus:
        has_kw = any(re.search(pat, q["query"].lower()) for pat in EXTERNAL_KEYWORDS)
        qh = retriever_no_rerank.retrieve_with_diagnostics(
            q["query"], top_k=4, mode="hybrid", category=q["category"], document_type=q["document_type"], enable_rerank=False, candidate_limit=20
        )
        qd = retriever_no_rerank.retrieve_with_diagnostics(
            q["query"], top_k=4, mode="dense", category=q["category"], document_type=q["document_type"], enable_rerank=False, candidate_limit=20
        )
        ch = run_chroma_hybrid(campus_app, q["query"], q["category"], q["document_type"], top_k=4, candidate_limit=20, enable_rerank=False)
        in_corpus_sims_qdrant_hybrid.append({"id": q["id"], "query": q["query"], "sim": qh["top_dense_similarity"], "has_external_keyword": has_kw})
        in_corpus_sims_qdrant_dense.append({"id": q["id"], "query": q["query"], "sim": qd["top_dense_similarity"], "has_external_keyword": has_kw})
        in_corpus_sims_chroma.append({"id": q["id"], "query": q["query"], "sim": ch["top_dense_similarity"], "has_external_keyword": has_kw})

    ext_sims_qdrant_hybrid: list[dict[str, Any]] = []
    ext_sims_qdrant_dense: list[dict[str, Any]] = []
    ext_sims_chroma: list[dict[str, Any]] = []
    for eq in external_queries:
        has_kw = any(re.search(pat, eq["query"].lower()) for pat in EXTERNAL_KEYWORDS)
        qh = retriever_no_rerank.retrieve_with_diagnostics(eq["query"], top_k=4, mode="hybrid", enable_rerank=False, candidate_limit=20)
        qd = retriever_no_rerank.retrieve_with_diagnostics(eq["query"], top_k=4, mode="dense", enable_rerank=False, candidate_limit=20)
        ch = run_chroma_hybrid(campus_app, eq["query"], None, None, top_k=4, candidate_limit=20, enable_rerank=False)
        ext_sims_qdrant_hybrid.append({"id": eq["id"], "query": eq["query"], "type": eq["type"], "sim": qh["top_dense_similarity"], "has_external_keyword": has_kw})
        ext_sims_qdrant_dense.append({"id": eq["id"], "query": eq["query"], "type": eq["type"], "sim": qd["top_dense_similarity"], "has_external_keyword": has_kw})
        ext_sims_chroma.append({"id": eq["id"], "query": eq["query"], "type": eq["type"], "sim": ch["top_dense_similarity"], "has_external_keyword": has_kw})

    def _dist_stats(items: list[dict[str, Any]]) -> dict[str, float]:
        vals = sorted(x["sim"] for x in items)
        return {
            "min": round(vals[0], 2),
            "p10": round(vals[max(0, math.floor(0.10 * (len(vals) - 1)))], 2),
            "median": round(statistics.median(vals), 2),
            "mean": round(statistics.mean(vals), 2),
            "p90": round(vals[min(len(vals) - 1, math.ceil(0.90 * (len(vals) - 1)))], 2),
            "max": round(vals[-1], 2),
        }

    sweep = []
    for thr in [30.0, 32.0, 35.0, 38.0, 40.0, 42.0, 44.0, 45.0, 46.0, 48.0, 50.0, 52.0]:
        tp = sum(1 for x in ext_sims_qdrant_hybrid if x["sim"] < thr)
        fn = len(ext_sims_qdrant_hybrid) - tp
        fp = sum(1 for x in in_corpus_sims_qdrant_hybrid if x["sim"] < thr)
        tn = len(in_corpus_sims_qdrant_hybrid) - fp
        tpr = tp / len(ext_sims_qdrant_hybrid)
        fpr = fp / len(in_corpus_sims_qdrant_hybrid)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0
        sweep.append({
            "threshold": thr,
            "tp_external_caught": tp,
            "fn_external_missed": fn,
            "fp_incorp_false_fallback": fp,
            "tn_incorp_kept_local": tn,
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "youden_j": round(tpr - fpr, 4),
        })

    eval_results["threshold_calibration"] = {
        "qdrant_hybrid_in_corpus_dist": _dist_stats(in_corpus_sims_qdrant_hybrid),
        "qdrant_hybrid_external_dist": _dist_stats(ext_sims_qdrant_hybrid),
        "qdrant_dense_in_corpus_dist": _dist_stats(in_corpus_sims_qdrant_dense),
        "qdrant_dense_external_dist": _dist_stats(ext_sims_qdrant_dense),
        "chroma_in_corpus_dist": _dist_stats(in_corpus_sims_chroma),
        "chroma_external_dist": _dist_stats(ext_sims_chroma),
        "threshold_sweep_qdrant_hybrid": sweep,
        "in_corpus_samples": in_corpus_sims_qdrant_hybrid,
        "external_samples": ext_sims_qdrant_hybrid,
        "chroma_in_corpus_samples": in_corpus_sims_chroma,
        "chroma_external_samples": ext_sims_chroma,
    }

    out_path = CAMPUSGPT_DIR / "scripts" / "phase31_eval_results.json"
    out_path.write_text(json.dumps(eval_results, indent=2), encoding="utf-8")
    print(f"Saved full Phase 3.1 evaluation results to {out_path}")
    print(json.dumps({
        "corpus_stats": eval_results["corpus_stats"],
        "configurations": eval_results["configurations"],
        "threshold_dists": {
            "qdrant_hybrid_in_corpus": eval_results["threshold_calibration"]["qdrant_hybrid_in_corpus_dist"],
            "qdrant_hybrid_external": eval_results["threshold_calibration"]["qdrant_hybrid_external_dist"],
            "chroma_in_corpus": eval_results["threshold_calibration"]["chroma_in_corpus_dist"],
            "chroma_external": eval_results["threshold_calibration"]["chroma_external_dist"],
        },
        "threshold_sweep_qdrant_hybrid": sweep,
    }, indent=2))

    qdrant_client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
