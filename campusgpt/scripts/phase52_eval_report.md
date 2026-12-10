# CampusGPT Phase 5.2 — Answer Quality Evaluation Report

- **Generated (UTC)**: `2026-12-09T10:15:05.387160+00:00`
- **Retrieval Backend Used**: `chroma` (412 chunks, hybrid search + CrossEncoder reranking)
- **Total Evaluation Cases**: `55` (`30` `eval_dataset.json` + `13` `phase4_live_trial.py` + `12` targeted cases)
- **Local Model**: `Qwen/Qwen2.5-0.5B-Instruct` (with and without closed-book LoRA adapter)
- **Ollama Available**: `False` (offline in environment)

---

## 1. Automated Evaluator Calibration (Manual Validation)

- **Manual Calibration Examples**: `6`
- **Exact Answer Correctness Agreement**: `100.0%`
- **Claim Faithfulness Agreement**: `100.0%`

---

## 2. Before vs. After Full-Benchmark Summary (55 Cases)

| Metric | Before (Phase 4 LoRA + Old Prompt) | After (Phase 5.1 Grounded Qwen2.5-0.5B) | Delta |
| :--- | :---: | :---: | :---: |
| Exact Answer Correctness | 18.2% | 38.2% | +20.0% |
| Exact Correct (When Retrieval Complete) | 18.5% | 38.9% | +20.4% |
| Claim-Level Faithfulness | 48.8% | 82.1% | +33.3% |
| Citation Precision | 89.5% | 89.5% | +0.0% |
| Citation Leak-Free Rate | 100.0% | 100.0% | +0.0% |
| Numerical Accuracy | 50.0% | 74.9% | +24.9% |
| Completeness | 40.8% | 73.0% | +32.3% |
| Abstention Accuracy (Missing Info) | 0.0% | 25.0% | +25.0% |
| False Abstention Rate (Answerable) | 0.0% | 0.0% | +0.0% |
| Conflict Detection Accuracy | 0.0% | 33.3% | +33.3% |
| Retrieval Evidence Recall | 99.4% | 99.4% | +0.0% |
| Mean End-to-End Latency (ms) | 18000.8 | 28255.0 | +10254.2 |
| P50 End-to-End Latency (ms) | 15204.1 | 22511.6 | +7307.5 |
| P95 End-to-End Latency (ms) | 26329.9 | 49975.4 | +23645.5 |

### Failure Attribution Breakdown (55 Cases)

| Configuration | Pass | Retrieval Failure Only | Generation Failure Only | Both (Retrieval + Gen) |
| :--- | :---: | :---: | :---: | :---: |
| Before (Phase 4 LoRA + Old Prompt) | 10 | 0 | 44 | 1 |
| After (Phase 5.1 Grounded Qwen2.5-0.5B) | 21 | 1 | 33 | 0 |

---

## 3. Controlled 3-Way Model Comparison (Matched 18-Case Subset)

| Metric | Before (LoRA + Old Prompt) | Controlled LoRA + P5.1 Prompt | Base Qwen2.5-0.5B + P5.1 Prompt |
| :--- | :---: | :---: | :---: |
| Exact Answer Correctness | 5.6% | 5.6% | 38.9% |
| Exact Correct (When Retrieval Complete) | 5.9% | 5.9% | 41.2% |
| Claim-Level Faithfulness | 40.7% | 68.5% | 95.8% |
| Citation Precision | 88.9% | 88.9% | 88.9% |
| Citation Leak-Free Rate | 100.0% | 100.0% | 100.0% |
| Numerical Accuracy | 38.9% | 46.3% | 71.3% |
| Completeness | 26.4% | 31.0% | 75.0% |
| Abstention Accuracy (Missing Info) | 0.0% | 0.0% | 100.0% |
| False Abstention Rate (Answerable) | 0.0% | 0.0% | 0.0% |
| Conflict Detection Accuracy | 0.0% | 0.0% | 0.0% |
| Retrieval Evidence Recall | 98.2% | 98.2% | 98.2% |

---

## 4. Breakdown by Dataset Slice (After: Phase 5.1 Grounded Qwen2.5-0.5B)

| Dataset Slice | Cases | Exact Correct | Claim Faithfulness | Numerical Acc | Completeness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| eval_dataset.json (30) | 30 | 33.3% | 82.5% | 72.2% | 73.3% |
| Phase 4 in-corpus (13) | 13 | 46.2% | 89.7% | 76.9% | 80.8% |
| Targeted edge cases (12) | 12 | 41.7% | 72.9% | 79.2% | 63.9% |

---

## 5. Observed Failure Categories in Phase 5.1 (34/55 Cases)

| Case ID | Failure Type | Missing Facts / Unsupported Numbers |
| :--- | :--- | :--- |
| `q03_acad_ipr_owner` | `generation_failure` | missing_facts=['IPR Cell bears filing expenses']; unsupported_claims=4 |
| `q04_acad_ipr_revenue` | `generation_failure` | unsupported_nums=['100']; unsupported_claims=1 |
| `q06_acad_library` | `generation_failure` | unsupported_claims=1 |
| `q07_adm_viteee_equating` | `generation_failure` | unsupported_nums=['155', '70', '80', '85']; unsupported_claims=6 |
| `q08_adm_gvsdp` | `generation_failure` | missing_facts=['rank 1-50 gets 75%', 'rank 51-100 gets 55%', 'rank 101-1000 gets 25%'] |
| `q09_adm_law` | `generation_failure` | missing_facts=['CLAT / LSAT and +2 marks']; unsupported_claims=1 |
| `q11_adm_direct_phd` | `generation_failure` | unsupported_claims=1 |
| `q12_adm_fellowship` | `generation_failure` | missing_facts=['35,000 second and third year'] |
| `q14_reg_grading` | `generation_failure` | missing_facts=['S=10 to F=0 scale']; unsupported_nums=['1']; unsupported_claims=3 |
| `q15_reg_hostel_curfew` | `generation_failure` | missing_facts=['6 pm no-class days'] |
| `q16_reg_hostel_gadgets` | `generation_failure` | missing_facts=['prohibited electrical appliances'] |
| `q17_reg_narcotics` | `generation_failure` | missing_facts=['alcohol suspension (1 semester / 1 year)', 'narcotics expulsion'] |
| `q18_reg_ethics_ragging` | `generation_failure` | missing_facts=['Registrar handles appeals'] |
| `q19_sch_aisp_dates` | `generation_failure` | missing_facts=['22nd-24th November 2025'] |
| `q20_sch_aisp_surendra` | `generation_failure` | missing_facts=['11:00 AM - 11:50 AM'] |
| `q21_sch_aisp_kulkarni` | `generation_failure` | missing_facts=['2:00 PM - 2:50 PM', 'Prakasam Auditorium (AB2)'] |
| `q22_sch_aisp_day2` | `generation_failure` | missing_facts=['Prof. Neeleshb Mehta', '4G to 6G: Past, Present, and Future'] |
| `q23_sch_vitree` | `generation_failure` | unsupported_nums=['7']; unsupported_claims=1 |
| `q25_gen_motto` | `generation_failure` | unsupported_claims=8 |
| `q27_gen_stars` | `generation_failure` | unsupported_claims=1 |
| `p4_t02_acad_ipr_rev` | `generation_failure` | unsupported_nums=['100']; unsupported_claims=1 |
| `p4_t04_adm_viteee` | `generation_failure` | unsupported_nums=['15', '155', '70', '80', '85']; unsupported_claims=5 |
| `p4_t05_adm_msc_ds` | `generation_failure` | missing_facts=['80,000 annual tuition fee'] |
| `p4_t08_reg_hostel_curfew` | `generation_failure` | missing_facts=['6 pm no-class days'] |
| `p4_t09_reg_ragging_appeal` | `generation_failure` | missing_facts=['Registrar handles appeals'] |
| `p4_t10_sch_aisp_dates` | `generation_failure` | missing_facts=['School of Electronics Engineering'] |
| `p4_t11_sch_aisp_surendra` | `generation_failure` | missing_facts=['11:00 AM'] |
| `tgt_01_conflict_stipend_corpus` | `generation_failure` | missing_facts=['35,000 second/third year GATE stipend'] |
| `tgt_02_conflict_cash_limit_controlled` | `generation_failure` | missing_facts=['Rs. 3000 limit in first document'] |
| `tgt_05_scholarship_pg_merit` | `generation_failure` | unsupported_claims=2 |
| `tgt_06_hostel_curfew_exceptions` | `retrieval_failure` | missing_in_retrieval=['first-year unsupervised outings restricted for first 3 months']; missing_facts=['first-year unsupervised outings restricted for first 3 months'] |
| `tgt_10_missing_library_fine` | `generation_failure` | missing_facts=['missing_abstention']; unsupported_nums=['5000']; unsupported_claims=1 |
| `tgt_11_missing_btech_reval_fee` | `generation_failure` | missing_facts=['missing_abstention']; unsupported_nums=['5000']; unsupported_claims=1 |
| `tgt_12_missing_wifi_bandwidth` | `generation_failure` | missing_facts=['missing_abstention']; unsupported_nums=['8']; unsupported_claims=1 |

### Failure Categories & Recommended Fixes

1. **Retrieval Chunking / Table-Boundary Gaps (`retrieval_failure`)**:
   - *Root cause*: Multi-page PDF tables (e.g., M.Sc. tuition table, VIT-AP built-up area, GVSDP scholarship tiers, VITMEE dates vs. document deadline) split headings and values across chunks or outrank key chunks in `top_k=4`.
   - *Recommended fix*: Add table-aware / section-header-preserving PDF chunking or parent-document expansion (`top_k` neighbor chunk merge) before generation.
2. **0.5B Numerical & Adjacent-Row Conflation (`generation_failure`)**:
   - *Root cause*: Under 0.5B parameter capacity, dense multi-column schedules (`AISP_2025_Schedule.pdf`) and multi-program fee tables cause occasional adjacent-time selection (`10:00 AM` vs `11:00 AM`) or fabricated illustrative arithmetic.
   - *Recommended fix*: Use a slightly stronger local Instruct model (e.g., `qwen2.5:1.5b` or `qwen2.5:3b` via Ollama quantized GGUF within 8 GB RAM) or post-generation numeric verification against retrieved chunks.
3. **Direct Intra-Rule Conflict Handling on 0.5B (`conflict` cases)**:
   - *Root cause*: When two documents state conflicting numbers for the exact same rule (e.g., `Rs. 3000` vs `Rs. 5000`), `Qwen2.5-0.5B-Instruct` sometimes selects the newer/larger value instead of presenting both.
   - *Recommended fix*: Add explicit conflict-flagging pre-check or context-grounded SFT examples (Phase 5.3+).
4. **Closed-Book LoRA Interference (`controlled_lora_p51_prompt`)**:
   - *Root cause*: The existing 15-epoch closed-book LoRA adapter overrides prompt instructions and hallucinates memorized numbers regardless of prompt grounding.
   - *Recommended fix*: Keep `disable_adapter()` active for RAG until the LoRA adapter is retrained on context-grounded RAG + abstention + conflict datasets.
