"""Numeric consistency validation and cross-document conflict detection for grounded RAG."""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

UNAVAILABLE_ANSWER = "The requested information is unavailable in the retrieved documents."

_WORD_NUMBERS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "twelve": "12",
    "fifteen": "15",
    "twenty": "20",
}

_CALC_REQUEST_RE = re.compile(
    r"\b(?:calculate|compute|sum\s+of|total\s+(?:of|fee|amount|marks|credits|stipend|cost)|"
    r"difference\s+between|subtract|multiply|divide|average|mean|percentage\s+of|"
    r"how\s+much\s+(?:more|less|total)|how\s+many\s+total|combined\s+(?:fee|amount|total)|"
    r"add\s+up|per\s+semester\s+cost)\b",
    re.IGNORECASE,
)

_HEDGE_FABRICATION_RE = re.compile(
    r"\b(?:varies\s+(?:based|depending)\s+on|depends\s+on\s+several\s+factors|"
    r"contact\s+the\s+relevant\s+department|check\s+the\s+latest\s+guidelines)\b",
    re.IGNORECASE,
)
_ABSTENTION_LOOKS_LIKE_RE = re.compile(
    r"\b(?:unavailable|not\s+available|not\s+mentioned|not\s+provided|not\s+specified|"
    r"no\s+(?:mention|information|details?|data|record)|cannot\s+(?:determine|find|answer)|unable\s+to)\b",
    re.IGNORECASE,
)
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d{1,2}[\.\)])\s+")
_ABBREV_SPLIT_RE = re.compile(
    r"(?i)\b(?:dr|prof|mr|mrs|ms|rs|no|vs|etc|i\.e|e\.g|m\.sc|b\.tech|m\.tech|b\.sc|ph\.d|st)\.$"
)

_CONFLICT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from",
        "has", "have", "in", "into", "is", "it", "its", "may", "must", "not",
        "of", "on", "or", "per", "shall", "should", "students", "student",
        "that", "the", "their", "them", "these", "they", "this", "to", "under",
        "university", "vit", "ap", "vit-ap", "was", "were", "will", "with",
        "allowed", "advised", "keep", "inside", "maximum", "minimum", "amount",
        "policy", "notice", "revised", "document", "excerpt", "rule", "rules",
    }
)

_CAMPUS_TAGS = ("vit-ap", "vitap", "vellore", "chennai", "bhopal")
_TIER_RE = re.compile(
    r"\b(?:category[\s\-]*[12]|gate\s+qualified|non[\s\-]?engineering|sciences|languages|management|"
    r"first\s+year|second\s+year|third\s+year|fourth\s+year|1st\s+year|2nd\s+year|3rd\s+year|"
    r"rank(?:\s+holders?)?(?:\s+of)?\s+\d+\s*(?:to|-|–)\s*\d+|cgpa\s+(?:of\s+)?\d+(?:\.\d+)?|others)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(202[0-9])\b")
_CURRENCY_NUM_RE = re.compile(r"(?:₹|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s*(?:/-|l\b|lakhs?|crores?)?", re.IGNORECASE)
_PERCENT_NUM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")
_TIME_NUM_RE = re.compile(r"\b(\d{1,2})[:\.](\d{2})\s*(am|pm)\b", re.IGNORECASE)
_DAYS_HOURS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(days?|hours?|months?|years?)\b", re.IGNORECASE)


def split_sentences_safe(line: str) -> list[str]:
    """Split a single line into sentences without breaking on abbreviations like Rs., Dr., M.Sc."""
    parts = re.split(r"([.!?])\s+", line)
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
            if punct == "." and _ABBREV_SPLIT_RE.search(candidate):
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


def extract_numbers_normalized(
    text: str,
    strip_list_prefixes: bool = False,
    include_word_numbers: bool = False,
) -> set[str]:
    """
    Extract canonical numeric tokens from text, normalizing commas, decimals,
    ordinals (7th -> 7), and times (7.30 pm -> 7:30, 7, 30).
    """
    if not text:
        return set()
    lines = text.splitlines() if strip_list_prefixes else [text]
    nums: set[str] = set()
    for line in lines:
        work = _LIST_PREFIX_RE.sub("", line) if strip_list_prefixes else line
        work = re.sub(r"\b(\d{1,2})\.(\d{2})\s*(am|pm)\b", r"\1:\2 \3", work, flags=re.IGNORECASE)
        for m in re.finditer(r"\b(\d{1,2}):(\d{2})\s*(am|pm)\b", work, re.IGNORECASE):
            nums.add(f"{int(m.group(1))}:{m.group(2)}")
        # Strip ordinal suffixes (1st, 2nd, 03rd, 7th, 22nd, 24th)
        work = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", work, flags=re.IGNORECASE)
        # Strip Indian/standard commas inside numbers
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

        if include_word_numbers:
            for tok in re.findall(r"\b[a-z]+\b", work.lower()):
                if tok in _WORD_NUMBERS:
                    nums.add(_WORD_NUMBERS[tok])
    return nums


def query_requests_calculation(query: str) -> bool:
    """Return True if the user question explicitly asks for a derived arithmetic calculation."""
    return bool(_CALC_REQUEST_RE.search(query or ""))


def _allowed_derived_numbers(context_nums: set[str], allow_arithmetic: bool) -> set[str]:
    """Compute safe arithmetic derivations when explicitly requested."""
    if not allow_arithmetic:
        return set()
    floats: list[float] = []
    for n in context_nums:
        if ":" in n:
            continue
        try:
            floats.append(float(n))
        except ValueError:
            continue
    floats = floats[:25]
    derived: set[str] = set()
    for i in range(len(floats)):
        for j in range(i + 1, len(floats)):
            a, b = floats[i], floats[j]
            candidates = [a + b, abs(a - b), a * b]
            if b != 0:
                candidates.append(a / b)
            if a != 0:
                candidates.append(b / a)
            for c in candidates:
                if abs(c - round(c)) < 1e-6:
                    derived.add(str(int(round(c))))
                else:
                    derived.add(f"{c:.2f}".rstrip("0").rstrip("."))
    return derived


def validate_numeric_grounding(
    answer: str,
    retrieved_docs: Sequence[str],
    query: str = "",
) -> dict[str, Any]:
    """
    Conservative numeric consistency validator.

    - Compares every number in each sentence/bullet of ``answer`` against ``retrieved_docs``
      and ``query``.
    - Permits derived calculations only when ``query`` explicitly requests a calculation.
    - Removes individual sentences/claims containing unsupported numbers while preserving
      grounded sentences; abstains cleanly if no grounded factual content remains.
    """
    if not answer or not answer.strip():
        return {
            "answer": UNAVAILABLE_ANSWER,
            "removed_claims": [],
            "unsupported_numbers": [],
            "abstained": True,
        }

    ctx_text = "\n".join(retrieved_docs)
    ctx_nums = extract_numbers_normalized(ctx_text, include_word_numbers=True)
    q_nums = extract_numbers_normalized(query, include_word_numbers=True)
    derived_nums = _allowed_derived_numbers(ctx_nums, allow_arithmetic=query_requests_calculation(query))
    allowed_nums = ctx_nums | q_nums | derived_nums

    kept_lines: list[str] = []
    removed_claims: list[str] = []
    found_unsupported: set[str] = set()

    for raw_line in answer.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue

        # Check leading list numbering separately so "1. ..." doesn't falsely drop a valid bullet
        prefix_match = _LIST_PREFIX_RE.match(stripped)
        prefix = prefix_match.group(0) if prefix_match else ""
        body = stripped[len(prefix):].strip() if prefix else stripped

        kept_sents: list[str] = []
        for sent in split_sentences_safe(body):
            sent_nums = extract_numbers_normalized(sent, strip_list_prefixes=False)
            bad = sent_nums - allowed_nums
            if bad:
                removed_claims.append(sent)
                found_unsupported.update(bad)
            else:
                kept_sents.append(sent)

        if kept_sents:
            rebuilt = (prefix + " ".join(kept_sents)).strip() if prefix else " ".join(kept_sents)
            kept_lines.append(rebuilt)

    while kept_lines and kept_lines[-1] == "":
        kept_lines.pop()

    # Drop orphan heading lines (e.g. "### GPA Calculation:" or "1. **Fee**:" with no body left)
    final_lines: list[str] = []
    for idx, ln in enumerate(kept_lines):
        if ln.endswith(":") and (idx == len(kept_lines) - 1 or kept_lines[idx + 1] == ""):
            continue
        final_lines.append(ln)

    cleaned_answer = "\n".join(final_lines).strip()
    if not cleaned_answer or (
        removed_claims
        and not re.search(r"[a-zA-Z]{4,}", re.sub(r"^(?:to\s+determine|based\s+on|therefore)\b[^.\n]*", "", cleaned_answer, flags=re.IGNORECASE))
    ):
        return {
            "answer": UNAVAILABLE_ANSWER,
            "removed_claims": removed_claims,
            "unsupported_numbers": sorted(found_unsupported),
            "abstained": True,
        }

    # Catch ungrounded hedge fabrications or answers with zero non-query evidence overlap
    if not _ABSTENTION_LOOKS_LIKE_RE.search(cleaned_answer):
        ctx_toks = _normalize_topic_tokens(ctx_text)
        ans_toks = _normalize_topic_tokens(cleaned_answer) - _normalize_topic_tokens(query)
        matched = {
            a
            for a in ans_toks
            if a in ctx_toks or (len(a) >= 5 and any(c.startswith(a[:5]) for c in ctx_toks if len(c) >= 5))
        }
        overlap = (len(matched) / len(ans_toks)) if ans_toks else 0.0
        has_hedge_hallucination = bool(_HEDGE_FABRICATION_RE.search(cleaned_answer)) and overlap < 0.30
        has_zero_evidence = len(ans_toks) >= 2 and len(matched) == 0
        if has_hedge_hallucination or has_zero_evidence:
            return {
                "answer": UNAVAILABLE_ANSWER,
                "removed_claims": removed_claims + [cleaned_answer],
                "unsupported_numbers": sorted(found_unsupported),
                "abstained": True,
            }

    return {
        "answer": cleaned_answer,
        "removed_claims": removed_claims,
        "unsupported_numbers": sorted(found_unsupported),
        "abstained": False,
    }


def _extract_scope_tags(text: str) -> dict[str, set[str]]:
    lower = (text or "").lower()
    campuses = {c.replace("vitap", "vit-ap") for c in _CAMPUS_TAGS if re.search(rf"\b{re.escape(c)}\b", lower)}
    tiers = {re.sub(r"\s+", " ", m.group(0).lower()).strip() for m in _TIER_RE.finditer(lower)}
    years = set(_YEAR_RE.findall(lower))
    return {"campuses": campuses, "tiers": tiers, "years": years}


_TOPIC_SYNONYMS: dict[str, str] = {
    "stipends": "stipend",
    "fellowship": "stipend",
    "fellowships": "stipend",
    "scholars": "scholar",
    "rooms": "room",
    "hostellers": "hostel",
    "hostels": "hostel",
    "fees": "fee",
    "tuitions": "tuition",
    "deposits": "deposit",
    "outings": "outing",
    "books": "book",
    "days": "day",
    "hours": "hour",
    "months": "month",
    "years": "year",
}


def _normalize_topic_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for t in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if len(t) <= 2 or t in _CONFLICT_STOPWORDS or t.isdigit():
            continue
        tokens.add(_TOPIC_SYNONYMS.get(t, t))
    return tokens


def _local_window_tokens(sent: str, start: int, end: int, window_chars: int = 90) -> set[str]:
    """Extract normalized topic tokens within a local window around a numeric match."""
    lo = max(0, start - window_chars)
    hi = min(len(sent), end + window_chars)
    return _normalize_topic_tokens(sent[lo:hi])


def _extract_quantitative_assertions(item: dict[str, Any]) -> list[dict[str, Any]]:
    doc = str(item.get("document") or "")
    source = str((item.get("metadata") or {}).get("source") or "Document")
    assertions: list[dict[str, Any]] = []

    for raw_line in doc.splitlines():
        for sent in split_sentences_safe(raw_line.strip()):
            if not sent:
                continue
            scopes = _extract_scope_tags(sent)
            # Extract currency assertions
            for m in _CURRENCY_NUM_RE.finditer(sent):
                num_str = re.sub(r"(?<=\d),(?=\d)", "", m.group(1))
                assertions.append({
                    "source": source,
                    "metric": "currency",
                    "num": num_str,
                    "display": m.group(0).strip().rstrip(".,;:"),
                    "sentence": sent,
                    "tokens": _local_window_tokens(sent, m.start(), m.end()),
                    "scopes": scopes,
                })
            # Extract percentage assertions
            for m in _PERCENT_NUM_RE.finditer(sent):
                assertions.append({
                    "source": source,
                    "metric": "percentage",
                    "num": m.group(1),
                    "display": m.group(0).strip().rstrip(".,;:"),
                    "sentence": sent,
                    "tokens": _local_window_tokens(sent, m.start(), m.end()),
                    "scopes": scopes,
                })
            # Extract duration/days assertions
            for m in _DAYS_HOURS_RE.finditer(sent):
                unit = m.group(2).lower().rstrip("s")
                assertions.append({
                    "source": source,
                    "metric": f"duration_{unit}",
                    "num": m.group(1),
                    "display": m.group(0).strip().rstrip(".,;:"),
                    "sentence": sent,
                    "tokens": _local_window_tokens(sent, m.start(), m.end()),
                    "scopes": scopes,
                })
    return assertions


def _scopes_are_distinct(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True if two assertions clearly apply to different campuses, tiers, or academic years."""
    sa, sb = a["scopes"], b["scopes"]
    if sa["campuses"] and sb["campuses"] and sa["campuses"].isdisjoint(sb["campuses"]):
        return True
    if sa["years"] and sb["years"] and sa["years"].isdisjoint(sb["years"]):
        return True
    # Only treat tiers as distinct if BOTH assertions specify explicit non-overlapping tiers
    if sa["tiers"] and sb["tiers"] and sa["tiers"].isdisjoint(sb["tiers"]):
        return True
    return False


def detect_context_conflicts(
    query: str,
    retrieved_items: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Detect genuine policy/value conflicts across retrieved chunks while distinguishing
    values that belong to different campuses, categories/tiers, or academic years.
    """
    if len(retrieved_items) < 2:
        return []

    q_tokens = _normalize_topic_tokens(query)

    assertions: list[dict[str, Any]] = []
    for item in retrieved_items:
        assertions.extend(_extract_quantitative_assertions(item))

    best_by_source_pair: dict[tuple[str, str, str], tuple[int, dict[str, Any]]] = {}

    for i in range(len(assertions)):
        for j in range(i + 1, len(assertions)):
            a, b = assertions[i], assertions[j]
            if a["source"] == b["source"]:
                continue
            if a["metric"] != b["metric"]:
                continue
            if a["num"] == b["num"]:
                continue
            if _scopes_are_distinct(a, b):
                continue

            shared_topic = a["tokens"] & b["tokens"]
            if len(shared_topic) < 2:
                continue
            if q_tokens and not (shared_topic & q_tokens):
                continue

            src_pair = tuple(sorted([a["source"], b["source"]])) + (a["metric"],)
            score = len(shared_topic & q_tokens) * 10 + len(shared_topic)
            candidate = {
                "metric": a["metric"],
                "shared_topic": sorted(shared_topic),
                "entries": [
                    {"source": a["source"], "value": a["display"], "num": a["num"], "sentence": a["sentence"]},
                    {"source": b["source"], "value": b["display"], "num": b["num"], "sentence": b["sentence"]},
                ],
            }
            if src_pair not in best_by_source_pair or score > best_by_source_pair[src_pair][0]:
                best_by_source_pair[src_pair] = (score, candidate)

    return [pair[1] for pair in best_by_source_pair.values()]


def format_conflict_prompt_block(conflicts: Sequence[dict[str, Any]]) -> str:
    """Render detected conflicts as an explicit prompt notice."""
    if not conflicts:
        return ""
    lines = ["[CONFLICT DETECTED ACROSS SOURCES - REPORT ALL CONFLICTING VALUES AND SOURCES]"]
    for idx, c in enumerate(conflicts, start=1):
        e1, e2 = c["entries"][0], c["entries"][1]
        lines.append(
            f"- Conflict {idx}: {e1['source']} states {e1['value']} | {e2['source']} states {e2['value']}."
        )
    return "\n".join(lines)


def ensure_conflict_preservation(
    answer: str,
    conflicts: Sequence[dict[str, Any]],
) -> str:
    """
    Ensure that when genuine conflicting values were detected across retrieved sources,
    both values and their source references are preserved in the final answer.
    """
    if not conflicts:
        return answer

    ans_nums = extract_numbers_normalized(answer or "")
    missing_notes: list[str] = []

    for c in conflicts:
        e1, e2 = c["entries"][0], c["entries"][1]
        n1_present = e1["num"] in ans_nums
        n2_present = e2["num"] in ans_nums
        src1_present = e1["source"].lower() in (answer or "").lower()
        src2_present = e2["source"].lower() in (answer or "").lower()

        if not (n1_present and n2_present and src1_present and src2_present):
            missing_notes.append(
                f"{e1['source']} states {e1['value']}, whereas {e2['source']} states {e2['value']}."
            )

    if not missing_notes:
        return answer

    conflict_summary = "Conflicting details appear in the retrieved documents: " + " ".join(missing_notes)
    if not answer or answer.strip() == UNAVAILABLE_ANSWER:
        return conflict_summary
    return f"{answer.rstrip()}\n\n{conflict_summary}"
