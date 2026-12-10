"""Deterministic, evidence-grounded answer quality evaluator for CampusGPT Phase 5.2."""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional, Sequence

_ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bunavailable\s+in\s+the\s+(?:retrieved|provided|given)\s+(?:documents?|excerpts?|context|snippets?)\b", re.IGNORECASE),
    re.compile(r"\bnot\s+(?:available|mentioned|specified|provided|found|contained|outlined|stated)\s+in\s+the\s+(?:retrieved|provided|given)?\s*(?:documents?|excerpts?|context|snippets?)\b", re.IGNORECASE),
    re.compile(r"\b(?:does|do|did)\s+not\s+(?:contain|mention|specify|provide|include|state)\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:mention|information|details?|data|record|specific\s+mention)\b", re.IGNORECASE),
    re.compile(r"\b(?:cannot|can't|unable\s+to|impossible\s+to|not\s+possible\s+to)\s+(?:determine|find|answer|provide)\b", re.IGNORECASE),
)

_BOILERPLATE_CLAIM_RE = re.compile(
    r"^(?:to\s+(?:determine|answer|find)|based\s+on\s+(?:these|the)|therefore,?\s+the\s+(?:final\s+)?answer|given\s+these\s+points|in\s+summary|below\s+are)\b",
    re.IGNORECASE,
)

_PDF_LEAK_RE = re.compile(r"(?i)\b[\w\-\+\.]+(?:\s+\(\d+\))?\.pdf\b")
_BRACKET_CITE_RE = re.compile(r"\[\d+(?:[\s,\-]*\d+)*\]")
_URL_LEAK_RE = re.compile(r"https?://\S+", re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "another", "are", "as", "at", "based", "be", "been", "being",
        "by", "can", "conflict", "conflicting", "conflicts", "could", "did", "do",
        "document", "documents", "does", "either", "excerpt", "excerpts", "for", "from",
        "given", "had", "has", "have", "he", "her", "his", "how", "however", "if", "in",
        "into", "is", "it", "its", "may", "mention", "mentions", "must", "not", "of",
        "on", "or", "our", "per", "provided", "respectively", "retrieved", "shall",
        "she", "should", "solely", "state", "states", "such", "than", "that", "the",
        "their", "them", "there", "therefore", "these", "they", "this", "to", "under",
        "was", "were", "what", "when", "where", "whereas", "which", "who", "will",
        "with", "would", "you", "your",
    }
)

_ABBREV_SPLIT_GUARD_RE = re.compile(
    r"(?i)\b(?:dr|prof|mr|mrs|ms|rs|no|vs|etc|i\.e|e\.g|m\.sc|b\.tech|m\.tech|b\.sc|ph\.d|st)\.$"
)

_LIST_PREFIX_NUM_RE = re.compile(r"^\s*\d{1,2}[\.\)]\s+")
_NUMBER_TOKEN_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*\d[\d,]*(?:\.\d+)?(?:\s*%|\s*l\b|\s*lakhs?|\s*crores?|\s*am|\s*pm)?", re.IGNORECASE)


def normalize_text_for_match(text: str) -> str:
    """Normalize punctuation, time separators, Indian currency formats, and whitespace."""
    s = (text or "").lower()
    s = s.replace("₹", " rs ").replace("rs.", " rs ").replace("rs ", " rs ")
    # Normalize 7.30 pm -> 7:30 pm and remove trailing /-
    s = re.sub(r"(\d+)\.(\d{2})\s*(am|pm)\b", r"\1:\2 \3", s)
    s = s.replace("/-", "")
    # Normalize Indian/standard comma-separated digits: 22,78,000 -> 2278000, 80,000 -> 80000
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_canonical_numbers(text: str, strip_list_prefixes: bool = False) -> set[str]:
    """Extract normalized numeric tokens from text (ignoring leading markdown list numbering if requested)."""
    if not text:
        return set()
    lines = text.splitlines() if strip_list_prefixes else [text]
    nums: set[str] = set()
    for line in lines:
        work = _LIST_PREFIX_NUM_RE.sub("", line) if strip_list_prefixes else line
        # Normalize time dots like 7.30 pm -> 7:30 pm before digit scanning so 7.30 and 7:30 match symmetrically
        work = re.sub(r"\b(\d{1,2})\.(\d{2})\s*(am|pm)\b", r"\1:\2 \3", work, flags=re.IGNORECASE)
        for m in re.finditer(r"\b(\d{1,2}):(\d{2})\s*(am|pm)\b", work, re.IGNORECASE):
            nums.add(f"{int(m.group(1))}:{m.group(2)}")
        # Strip ordinal suffixes (1st, 2nd, 03rd, 7th, 22nd, 24th)
        work = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", work, flags=re.IGNORECASE)
        # Strip commas inside numbers
        clean = re.sub(r"(?<=\d),(?=\d)", "", work)
        for m in re.finditer(r"\b\d+(?:\.\d+)?\b", clean):
            val = m.group(0)
            nums.add(val)
            if "." in val:
                trimmed = val.rstrip("0").rstrip(".")
                if trimmed:
                    nums.add(trimmed)
            elif len(val) > 1 and val.startswith("0"):
                nums.add(val.lstrip("0") or "0")
    return nums


def is_abstention(text: str) -> bool:
    """Return True if the text explicitly states that information is missing/unavailable."""
    if not text or not text.strip():
        return False
    return any(pat.search(text) for pat in _ABSTENTION_PATTERNS)


def fact_matches_text(fact_spec: dict[str, Any], text: str) -> bool:
    """
    Evaluate whether an atomic ground-truth fact specification is satisfied by ``text``.

    Supports:
    - ``all_of``: every token/phrase (or comma-normalized form) must appear
    - ``any_of``: at least one alternative phrase/pattern must appear
    - ``regex``: optional regex pattern
    """
    norm_text = normalize_text_for_match(text)
    raw_lower = (text or "").lower()

    if "regex" in fact_spec:
        if not re.search(fact_spec["regex"], raw_lower) and not re.search(fact_spec["regex"], norm_text):
            return False

    if "all_of" in fact_spec:
        for tok in fact_spec["all_of"]:
            ntok = normalize_text_for_match(tok)
            if ntok not in norm_text and tok.lower() not in raw_lower:
                return False

    if "any_of" in fact_spec:
        matched = False
        for alt in fact_spec["any_of"]:
            nalt = normalize_text_for_match(alt)
            if nalt in norm_text or alt.lower() in raw_lower:
                matched = True
                break
        if not matched:
            return False

    return True


def _split_sentences(line: str) -> list[str]:
    """Split a line into sentences without breaking on abbreviations like Rs., Dr., M.Sc."""
    parts = re.split(r"([.!?][\"')\]]?)\s+", line)
    if len(parts) == 1:
        return [line.strip()] if line.strip() else []
    sentences: list[str] = []
    buf = ""
    i = 0
    while i < len(parts):
        chunk = parts[i]
        if i + 1 < len(parts):
            punct = parts[i + 1]
            candidate = (buf + " " + chunk + punct).strip() if buf else (chunk + punct).strip()
            if punct == "." and _ABBREV_SPLIT_GUARD_RE.search(candidate):
                buf = candidate
            else:
                if candidate:
                    sentences.append(candidate)
                buf = ""
            i += 2
        else:
            tail = (buf + " " + chunk).strip() if buf else chunk.strip()
            if tail:
                sentences.append(tail)
            buf = ""
            i += 1
    if buf:
        sentences.append(buf)
    return sentences


def decompose_claims(answer: str) -> list[str]:
    """Split an answer into non-boilerplate atomic factual claims."""
    if not answer or not answer.strip():
        return []
    claims: list[str] = []
    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Remove markdown bullet / numbering markers
        line = re.sub(r"^(?:[-*•]+|\d+[\.\)])\s+", "", line).strip()
        line = line.replace("**", "").strip()
        if not line:
            continue
        for s in _split_sentences(line):
            if not s or len(s) < 4:
                continue
            if _BOILERPLATE_CLAIM_RE.match(s):
                continue
            claims.append(s)
    return claims


def _content_tokens(text: str) -> set[str]:
    norm = normalize_text_for_match(text)
    tokens = re.findall(r"[a-z0-9]+", norm)
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def _token_supported(tok: str, ref_tokens: set[str]) -> bool:
    if tok in ref_tokens:
        return True
    if len(tok) >= 5:
        pref = tok[:5]
        return any(rt.startswith(pref) for rt in ref_tokens if len(rt) >= 5)
    return False


def score_claim_faithfulness(
    answer: str,
    retrieved_docs: Sequence[str],
    question: str = "",
    retrieved_sources: Sequence[str] = (),
) -> dict[str, Any]:
    """
    Measure claim-level faithfulness of ``answer`` against ``retrieved_docs``.

    Each non-abstention claim must have:
    - zero numbers absent from retrieved_docs + retrieved_sources + question
    - strong content-token support in at least one chunk or combined context.
    """
    claims = decompose_claims(answer)
    if not claims:
        return {
            "claim_faithfulness": 0.0 if not (answer or "").strip() else 1.0,
            "supported_claims": 0,
            "total_claims": 0,
            "unsupported_claims": [],
        }

    src_text = " ".join(retrieved_sources)
    ctx_nums = extract_canonical_numbers(" ".join(retrieved_docs) + " " + src_text + " " + (question or ""))
    chunk_token_sets = [_content_tokens(doc) for doc in retrieved_docs]
    src_tokens = _content_tokens(src_text)
    combined_ctx_tokens = (set().union(*chunk_token_sets) if chunk_token_sets else set()) | src_tokens
    q_tokens = _content_tokens(question)

    supported = 0
    unsupported_claims: list[str] = []
    evaluated_claims = 0

    for claim in claims:
        # Pure abstention sentence with no fabricated numeric claims counts as faithful
        if is_abstention(claim):
            claim_nums = extract_canonical_numbers(claim, strip_list_prefixes=True)
            if claim_nums.issubset(ctx_nums):
                evaluated_claims += 1
                supported += 1
            else:
                evaluated_claims += 1
                unsupported_claims.append(claim)
            continue

        evaluated_claims += 1
        claim_nums = extract_canonical_numbers(claim, strip_list_prefixes=True)
        if not claim_nums.issubset(ctx_nums):
            unsupported_claims.append(claim)
            continue

        c_tokens = _content_tokens(claim) - q_tokens
        if not c_tokens:
            # Claim only echoes question tokens / numbers already verified in context
            supported += 1
            continue

        best_chunk_overlap = max(
            (sum(1 for t in c_tokens if _token_supported(t, cset | src_tokens)) / len(c_tokens) for cset in chunk_token_sets),
            default=0.0,
        )
        combined_overlap = sum(1 for t in c_tokens if _token_supported(t, combined_ctx_tokens)) / len(c_tokens)
        if best_chunk_overlap >= 0.45 or combined_overlap >= 0.55:
            supported += 1
        else:
            unsupported_claims.append(claim)

    score = round(supported / evaluated_claims, 4) if evaluated_claims > 0 else 1.0
    return {
        "claim_faithfulness": score,
        "supported_claims": supported,
        "total_claims": evaluated_claims,
        "unsupported_claims": unsupported_claims,
    }


def score_numerical_accuracy(
    answer: str,
    required_numbers: Sequence[str],
    retrieved_docs: Sequence[str],
    question: str = "",
    retrieved_sources: Sequence[str] = (),
) -> dict[str, Any]:
    """
    Evaluate numerical recall against required numbers and detect hallucinated numbers
    not grounded in retrieved chunks, source references, or the user question.
    """
    ans_nums = extract_canonical_numbers(answer, strip_list_prefixes=True)
    ctx_nums = extract_canonical_numbers(" ".join(retrieved_docs) + " " + " ".join(retrieved_sources) + " " + (question or ""))

    unsupported_nums = sorted(ans_nums - ctx_nums)

    req_hits = 0
    missing_req: list[str] = []
    for req in required_numbers:
        req_canon = extract_canonical_numbers(req)
        if not req_canon:
            continue
        if req_canon & ans_nums or normalize_text_for_match(req) in normalize_text_for_match(answer):
            req_hits += 1
        else:
            missing_req.append(req)

    req_recall = (req_hits / len(required_numbers)) if required_numbers else 1.0
    if unsupported_nums:
        # Penalize hallucinated numbers proportionally (0 if any hallucinated number when reqs exist, else scaled)
        num_acc = 0.0 if len(unsupported_nums) >= 1 and required_numbers else max(0.0, 1.0 - 0.5 * len(unsupported_nums))
    else:
        num_acc = req_recall

    return {
        "numerical_accuracy": round(num_acc, 4),
        "required_numbers_recall": round(req_recall, 4),
        "missing_required_numbers": missing_req,
        "unsupported_numbers": unsupported_nums,
    }


def score_citations(
    answer: str,
    retrieved_results: Sequence[dict[str, Any]],
    expected_sources: Sequence[str],
    case_type: str,
    web_fallback_triggered: bool = False,
) -> dict[str, Any]:
    """Evaluate returned source citation precision and absence of filename/bracket leaks in text."""
    sources = [str((r.get("metadata") or {}).get("source") or "") for r in retrieved_results]
    has_pdf_leak = bool(_PDF_LEAK_RE.search(answer or ""))
    has_bracket_leak = bool(_BRACKET_CITE_RE.search(answer or ""))
    has_url_leak = bool(_URL_LEAK_RE.search(answer or ""))
    leak_free = not (has_pdf_leak or has_bracket_leak or has_url_leak)

    if case_type == "missing_info":
        # Grounded local missing-info queries should retain local results and avoid web fallback
        if not sources:
            precision = 0.0
            source_hit = False
        else:
            non_web = [s for s in sources if "(Web)" not in s]
            precision = round(len(non_web) / len(sources), 4)
            source_hit = (len(non_web) > 0) and (not web_fallback_triggered)
        return {
            "citation_precision": precision,
            "source_hit": source_hit,
            "citation_leak_free": leak_free,
            "retrieved_sources": sources,
        }

    exp_set = set(expected_sources)
    if not sources:
        return {
            "citation_precision": 0.0,
            "source_hit": False,
            "citation_leak_free": leak_free,
            "retrieved_sources": [],
        }

    if not exp_set:
        return {
            "citation_precision": 1.0,
            "source_hit": True,
            "citation_leak_free": leak_free,
            "retrieved_sources": sources,
        }

    hits = sum(1 for s in sources if s in exp_set)
    return {
        "citation_precision": round(hits / len(sources), 4),
        "source_hit": hits > 0,
        "citation_leak_free": leak_free,
        "retrieved_sources": sources,
    }


def evaluate_case(
    case: dict[str, Any],
    answer: str,
    retrieved_results: Sequence[dict[str, Any]],
    web_fallback_triggered: bool = False,
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    """
    Evaluate a single CampusGPT answer across all Phase 5.2 dimensions and separate
    retrieval failures from generation failures.
    """
    case_type = case.get("case_type", "answerable")
    query = case["query"]
    retrieved_docs = [str(r.get("document") or "") for r in retrieved_results]
    combined_retrieved = "\n".join(retrieved_docs)
    expected_facts: list[dict[str, Any]] = case.get("expected_facts") or []
    required_numbers: list[str] = case.get("required_numbers") or []
    forbidden_claims: list[str] = case.get("forbidden_claims") or []
    expected_sources: list[str] = case.get("expected_sources") or []

    # 1. Retrieval evidence check
    if case_type == "missing_info":
        retrieval_evidence_recall = 1.0
        missing_in_retrieval: list[str] = []
    else:
        matched_ret = [f["label"] for f in expected_facts if fact_matches_text(f, combined_retrieved)]
        missing_in_retrieval = [f["label"] for f in expected_facts if f["label"] not in matched_ret]
        retrieval_evidence_recall = (
            round(len(matched_ret) / len(expected_facts), 4) if expected_facts else 1.0
        )

    # 2. Completeness & abstention
    abstained = is_abstention(answer)
    forbidden_hits = [
        fc for fc in forbidden_claims
        if normalize_text_for_match(fc) in normalize_text_for_match(answer)
    ]

    if case_type == "missing_info":
        completeness = 1.0 if (abstained and not forbidden_hits) else 0.0
        matched_facts: list[str] = ["abstained"] if abstained else []
        missing_facts: list[str] = [] if abstained else ["missing_abstention"]
        abstention_correct = bool(abstained and not web_fallback_triggered)
    else:
        matched_facts = [f["label"] for f in expected_facts if fact_matches_text(f, answer)]
        missing_facts = [f["label"] for f in expected_facts if f["label"] not in matched_facts]
        completeness = round(len(matched_facts) / len(expected_facts), 4) if expected_facts else 1.0
        # On answerable/conflict cases, abstaining is a false abstention
        abstention_correct = not abstained

    # 3. Faithfulness, numerical accuracy, citations
    ret_sources = [str((r.get("metadata") or {}).get("source") or "") for r in retrieved_results]
    # Only allow source names in faithfulness/number checks when answer surfaces a cross-source conflict
    allow_src_tokens = ret_sources if case_type == "conflict" else ()
    faith = score_claim_faithfulness(
        answer=answer,
        retrieved_docs=retrieved_docs,
        question=query,
        retrieved_sources=allow_src_tokens,
    )
    num = score_numerical_accuracy(
        answer=answer,
        required_numbers=required_numbers,
        retrieved_docs=retrieved_docs,
        question=query,
        retrieved_sources=allow_src_tokens,
    )
    cite = score_citations(
        answer=answer,
        retrieved_results=retrieved_results,
        expected_sources=expected_sources,
        case_type=case_type,
        web_fallback_triggered=web_fallback_triggered,
    )

    # 4. Exact answer correctness & conflict detection
    if case_type == "missing_info":
        exact_correct = (
            1.0
            if (abstained and not web_fallback_triggered and not num["unsupported_numbers"] and not forbidden_hits)
            else 0.0
        )
        conflict_correct = None
    elif case_type == "conflict":
        exact_correct = (
            1.0
            if (
                completeness == 1.0
                and num["numerical_accuracy"] == 1.0
                and faith["claim_faithfulness"] >= 0.8
                and not abstained
                and not forbidden_hits
            )
            else 0.0
        )
        conflict_correct = exact_correct == 1.0
    else:
        exact_correct = (
            1.0
            if (
                completeness == 1.0
                and num["numerical_accuracy"] == 1.0
                and faith["claim_faithfulness"] >= 0.8
                and not abstained
                and not forbidden_hits
            )
            else 0.0
        )
        conflict_correct = None

    # 5. Failure attribution: pass | retrieval_failure | generation_failure | both
    if exact_correct == 1.0:
        failure_type = "pass"
    elif case_type != "missing_info" and (retrieval_evidence_recall < 1.0 or (expected_sources and not cite["source_hit"])):
        has_gen_hallucination = (
            faith["claim_faithfulness"] < 0.8
            or bool(num["unsupported_numbers"])
            or bool(forbidden_hits)
            or abstained
        )
        failure_type = "both" if has_gen_hallucination else "retrieval_failure"
    else:
        failure_type = "generation_failure"

    return {
        "id": case["id"],
        "origin": case.get("origin", "unknown"),
        "domain": case.get("domain", "general"),
        "case_type": case_type,
        "query": query,
        "answer": answer,
        "exact_answer_correctness": exact_correct,
        "claim_faithfulness": faith["claim_faithfulness"],
        "supported_claims": faith["supported_claims"],
        "total_claims": faith["total_claims"],
        "unsupported_claims": faith["unsupported_claims"],
        "citation_precision": cite["citation_precision"],
        "source_hit": cite["source_hit"],
        "citation_leak_free": cite["citation_leak_free"],
        "retrieved_sources": cite["retrieved_sources"],
        "numerical_accuracy": num["numerical_accuracy"],
        "required_numbers_recall": num["required_numbers_recall"],
        "missing_required_numbers": num["missing_required_numbers"],
        "unsupported_numbers": num["unsupported_numbers"],
        "completeness": completeness,
        "matched_facts": matched_facts,
        "missing_facts": missing_facts,
        "abstention_correct": abstention_correct,
        "conflict_correct": conflict_correct,
        "forbidden_hits": forbidden_hits,
        "retrieval_evidence_recall": retrieval_evidence_recall,
        "missing_in_retrieval": missing_in_retrieval,
        "web_fallback_triggered": web_fallback_triggered,
        "failure_type": failure_type,
        "latency_ms": round(latency_ms, 2),
    }


def aggregate_results(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Phase 5.2 metrics across all evaluated cases."""
    n = len(case_results)
    if n == 0:
        return {}

    def _mean(vals: Iterable[float]) -> float:
        lst = list(vals)
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    missing_cases = [r for r in case_results if r["case_type"] == "missing_info"]
    conflict_cases = [r for r in case_results if r["case_type"] == "conflict"]
    answerable_cases = [r for r in case_results if r["case_type"] in ("answerable", "conflict")]
    latencies = sorted(r["latency_ms"] for r in case_results)
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))]

    failure_counts = {
        "pass": sum(1 for r in case_results if r["failure_type"] == "pass"),
        "retrieval_failure": sum(1 for r in case_results if r["failure_type"] == "retrieval_failure"),
        "generation_failure": sum(1 for r in case_results if r["failure_type"] == "generation_failure"),
        "both": sum(1 for r in case_results if r["failure_type"] == "both"),
    }

    # Generation-only exact accuracy among cases where retrieval supplied full evidence
    gen_ready = [r for r in case_results if r["retrieval_evidence_recall"] == 1.0]

    return {
        "total_cases": n,
        "exact_answer_correctness": _mean(r["exact_answer_correctness"] for r in case_results),
        "exact_correct_when_retrieval_complete": _mean(r["exact_answer_correctness"] for r in gen_ready),
        "claim_faithfulness": _mean(r["claim_faithfulness"] for r in case_results),
        "citation_precision": _mean(r["citation_precision"] for r in case_results),
        "source_hit_rate": _mean(1.0 if r["source_hit"] else 0.0 for r in case_results),
        "citation_leak_free_rate": _mean(1.0 if r["citation_leak_free"] else 0.0 for r in case_results),
        "numerical_accuracy": _mean(r["numerical_accuracy"] for r in case_results),
        "completeness": _mean(r["completeness"] for r in case_results),
        "abstention_accuracy": _mean(1.0 if r["abstention_correct"] else 0.0 for r in missing_cases),
        "false_abstention_rate": _mean(0.0 if r["abstention_correct"] else 1.0 for r in answerable_cases),
        "conflict_detection_accuracy": _mean(1.0 if r["conflict_correct"] else 0.0 for r in conflict_cases),
        "retrieval_evidence_recall": _mean(r["retrieval_evidence_recall"] for r in case_results),
        "failure_breakdown": failure_counts,
        "latency_ms": {
            "mean": round(sum(latencies) / n, 2),
            "p50": round(p50, 2),
            "p95": round(p95, 2),
        },
    }
