# CampusGPT Phase 5.3 — Grounded Answer Reliability Report

- **Generated (UTC)**: `2026-12-09T13:58:40.324341+00:00`
- **Retrieval Backend Used**: `chroma` (412 chunks, hybrid search + deduplicated CrossEncoder reranking)
- **Benchmark Dataset**: `eval_phase52_dataset.json` (`55` cases)
- **Local Model**: `Qwen/Qwen2.5-0.5B-Instruct` (`disable_adapter()`, `torch.inference_mode()`, `do_sample=False`, `max_new_tokens=256`)

---

## 1. Phase 5.2 vs. Phase 5.3 Benchmark Comparison (55 Cases)

| Metric | Phase 5.2 (Base Qwen2.5-0.5B) | Phase 5.3 (Reliable Grounded) | Delta |
| :--- | :---: | :---: | :---: |
| Exact Answer Correctness | 38.2% | 60.0% | +21.8% |
| Exact Correct (When Retrieval Complete) | 38.9% | 61.1% | +22.2% |
| Claim-Level Faithfulness | 82.1% | 95.3% | +13.3% |
| Numerical Accuracy | 74.9% | 84.2% | +9.4% |
| Completeness | 73.0% | 77.9% | +4.9% |
| Abstention Accuracy (Missing Info) | 25.0% | 100.0% | +75.0% |
| False Abstention Rate (Answerable) | 0.0% | 0.0% | +0.0% |
| Conflict Detection Accuracy | 33.3% | 66.7% | +33.3% |
| Citation Precision | 89.5% | 89.5% | +0.0% |
| Retrieval Evidence Recall | 99.4% | 99.4% | +0.0% |
| Mean Latency (ms) | 28255.0 | 45291.5 | +17036.5 (+60.3%) |
| P50 Latency (ms) | 22511.6 | 40550.0 | +18038.5 (+80.1%) |
| P95 Latency (ms) | 49975.4 | 78748.0 | +28772.6 (+57.6%) |

### Failure Attribution Comparison (55 Cases)

| Phase | Pass | Retrieval Failure Only | Generation Failure Only | Both |
| :--- | :---: | :---: | :---: | :---: |
| Phase 5.2 | 21 | 1 | 33 | 0 |
| Phase 5.3 | 33 | 1 | 21 | 0 |

---

## 2. Per-Stage Latency Breakdown (Phase 5.3)

| Stage | Mean (ms) | Share of Total |
| :--- | :---: | :---: |
| Retrieval + Deduplicated Rerank | 5625.3 | 12.4% |
| Prompt + Table/Schedule Structuring + Conflict Scan | 19.2 | 0.0% |
| Local CPU Generation (Qwen2.5-0.5B) | 39632.2 | 87.5% |
| Numeric Validation + Sanitization + Conflict Preservation | 14.8 | 0.0% |

---

## 3. Dataset Slice Breakdown (Phase 5.3)

| Slice | Cases | Exact Correct | Claim Faithfulness | Numerical Acc | Completeness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| eval_dataset.json (30) | 30 | 63.3% | 95.5% | 81.1% | 78.3% |
| Phase 4 in-corpus (13) | 13 | 53.8% | 94.0% | 84.6% | 76.9% |
| Targeted edge cases (12) | 12 | 58.3% | 96.4% | 91.7% | 77.8% |
