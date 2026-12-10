"""Grounded prompt construction, context formatting, fallback guards, and answer sanitization."""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

try:
    from rag.grounding import format_conflict_prompt_block
    from rag.table_extract import structure_chunk_for_prompt
except ImportError:
    from campusgpt.rag.grounding import format_conflict_prompt_block
    from campusgpt.rag.table_extract import structure_chunk_for_prompt

UNAVAILABLE_ANSWER = "The requested information is unavailable in the retrieved documents."
OFFLINE_WEB_UNAVAILABLE_ANSWER = (
    "No relevant university documents were found, and live web search is currently unavailable."
)
DEFAULT_WEAK_RERANK_THRESHOLD = -1.5

_VITAP_QUERY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bvit[\s\-]?ap\b", re.IGNORECASE),
    re.compile(r"\b(?:vitree|vitmee|viteee|aisp|v[\-\s]?launch|vtbif|dyod|gvsdp|stars)\b", re.IGNORECASE),
    re.compile(r"\b(?:hostel|hosteller|affidavit|curfew|outing|anti[\-\s]?ragging|ragging)\b", re.IGNORECASE),
    re.compile(r"\b(?:attendance|cgpa|gpa|cat[\-\s]?i|cat[\-\s]?ii|fat|debarred|withheld)\b", re.IGNORECASE),
    re.compile(r"\b(?:academic regulations?|code of ethics|self disclosure|ipr|non[\-\s]?disclosure)\b", re.IGNORECASE),
    re.compile(r"\b(?:caution deposit|tuition fee|fellowship|stipend|scholarship|malpractice|plagiarism)\b", re.IGNORECASE),
)

_INSUFFICIENT_CONTEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bno\s+(?:information|details?|data|guidelines?|rules?|policies?|records?)\b", re.IGNORECASE),
    re.compile(r"\bnot\s+(?:mentioned|specified|provided|found|outlined|detailed|contained)\b", re.IGNORECASE),
    re.compile(r"\b(?:does|do|did)\s+not\s+(?:contain|outline|mention|specify|provide|have)\b", re.IGNORECASE),
    re.compile(r"\bcannot\s+(?:find|be found|answer|determine)\b", re.IGNORECASE),
    re.compile(r"\bunable\s+to\s+(?:find|answer|determine)\b", re.IGNORECASE),
    re.compile(r"\bnot\s+available\s+in\s+the\b", re.IGNORECASE),
    re.compile(r"\bunavailable\s+in\s+the\b", re.IGNORECASE),
)

_ABSTENTION_PRESERVE_RE = re.compile(
    r"(?i)\b(?:unavailable|no\s+(?:mention|information|details?|data|record)|not\s+(?:available|mentioned|specified|provided|found|contained))\b[^.\n]{0,40}\bin\s+the\s+(?:retrieved|provided|given)\s+(?:documents?|excerpts?|context|snippets?)\b"
)

_PDF_FILENAME_RE = re.compile(r"(?i)\b[\w\-\+\.]+(?:\s+\(\d+\))?\.pdf\b")

_DOC_MENTION_PATTERNS: tuple[str, ...] = (
    r"[\w\-\+\.]+(?:\s+\(\d+\))?\.pdf",
    r"vit\-ap academic regulations",
    r"academic regulations",
    r"code of ethics",
    r"hostellers affidavit",
    r"idp\+?draft",
    r"idp draft",
    r"ipr policy and guidelines",
    r"ipr policy",
    r"ipr guidelines",
    r"admission policy",
    r"aisp 2025 schedule",
    r"aisp schedule",
    r"m\.sc\.\s*programme[\w\-\s]*brochure",
    r"m\.sc\.\s*programme",
    r"public self disclosure",
    r"self disclosure",
    r"vitree[\w\-\s]*brochure",
)

_GENERIC_PROVIDED_TERMS: tuple[str, ...] = (
    r"the\s+provided\s+documents?",
    r"the\s+provided\s+snippets?",
    r"the\s+provided\s+excerpts?",
    r"the\s+provided\s+policies?",
    r"the\s+provided\s+regulations?",
    r"the\s+provided\s+affidavits?",
    r"the\s+provided\s+guidelines?",
    r"the\s+provided\s+files?",
    r"the\s+provided\s+context",
    r"the\s+provided\s+sources?",
    r"the\s+provided\s+database",
    r"the\s+provided\s+texts?",
    r"the\s+local\s+database",
)

_ALL_CITATION_DOCS = "|".join(_DOC_MENTION_PATTERNS + _GENERIC_PROVIDED_TERMS)

_SENTENCE_REF_RE = re.compile(
    r"(?i)^\s*(?:please\s+)?(?:you\s+can\s+(?:find|check|read|see|look\s+up)\s+)?"
    r"(?:the|this|these|our|more|provided|local|context|source|\s)*\s*"
    r"(?:this|these|it|information|info|details?|regulations?|guidelines?|policies?|rules?|fees?|timings?|procedures?|affidavits?|pages?|numbers?|snippets?|documents?)\s+"
    r"(?:is|are|was|were|can\s+be|will\s+be|has\s+been|have\s+been|only|just|\s)*\s*"
    r"(?:described|detailed|specified|outlined|found|stated|contained|mentioned|given|provided|explained|retrieved|sourced|contain|contains|list|lists|show|shows|have|has|include|includes)\b"
    r"[^.]{0,30}?"
    r"(?:in|from|under|at|by|refer\s+to|see|check|details?\s+in)\s+(?:the\s+)?(?:provided\s+)?"
    r"(?:" + _ALL_CITATION_DOCS + r")\b\s*[\.\!\?]?\s*$"
)

_INTRO_PHRASE_RE = re.compile(
    r"(?i)\b(?:according to|based on|as per|in accordance with|referring to|refer to|"
    r"details? in|specified in|described in|outlined in|contained in|as mentioned in|"
    r"as outlined in|as detailed in|as described in|as specified in|found in|stated in)\s+"
    r"(?:the\s+)?(?:provided\s+)?(?:" + _ALL_CITATION_DOCS + r")\b(?:,\s*)?"
)

_EXPLICIT_IN_PROVIDED_RE = re.compile(
    r"(?i)\b(?:in|from|under|see|check)\s+(?:" + "|".join(_DOC_MENTION_PATTERNS + _GENERIC_PROVIDED_TERMS) + r")\b(?:,\s*)?"
)

_ABBREV_ENDINGS_RE = re.compile(
    r"(?i)\b(?:dr|prof|mr|mrs|ms|rs|no|vs|etc|i\.e|e\.g|m\.sc|b\.tech|m\.tech|b\.sc|ph\.d|st)\.$"
)


def is_vitap_specific_query(
    query: str,
    category: Optional[str] = None,
    document_type: Optional[str] = None,
) -> bool:
    """Return True if the query targets VIT-AP domain policies or uses domain metadata filters."""
    if (category and category.strip()) or (document_type and document_type.strip()):
        return True
    q = (query or "").strip()
    if not q:
        return False
    return any(pat.search(q) for pat in _VITAP_QUERY_PATTERNS)


def deduplicate_retrieved_items(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop duplicate chunk texts (e.g. duplicate PDF copies) for leaner prompt prefill."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in items:
        doc = " ".join(str(item.get("document") or "").split())
        if not doc:
            continue
        if doc in seen:
            continue
        seen.add(doc)
        unique.append(item)
    return unique


def format_retrieved_context(
    items: Sequence[dict[str, Any]],
    is_external: bool = False,
    conflicts: Optional[Sequence[dict[str, Any]]] = None,
) -> str:
    """Format retrieved chunks into deduplicated, table/schedule-structured excerpts."""
    if not items:
        return ""
    unique_items = deduplicate_retrieved_items(items)
    blocks: list[str] = []
    if conflicts and not is_external:
        conflict_block = format_conflict_prompt_block(conflicts)
        if conflict_block:
            blocks.append(conflict_block)
    for idx, item in enumerate(unique_items, start=1):
        meta = item.get("metadata") or {}
        raw_doc = (item.get("document") or "").strip()
        if not raw_doc:
            continue
        doc = raw_doc if is_external else structure_chunk_for_prompt(raw_doc, meta)
        if is_external:
            src = meta.get("source") or "Web"
            blocks.append(f"[Web Excerpt {idx} | {src}]\n{doc}")
        else:
            cat = meta.get("category") or "general"
            dtype = meta.get("document_type") or "document"
            blocks.append(f"[Excerpt {idx} | Category: {cat} | Type: {dtype}]\n{doc}")
    return "\n\n".join(blocks)


def build_rag_system_prompt(is_external: bool = False) -> str:
    """Build concise, strictly grounded system instructions for synthesis models."""
    if is_external:
        return (
            "You are CampusGPT, a helpful academic assistant for VIT-AP University. "
            "Answer concisely using the provided web search snippets.\n"
            "Rules:\n"
            "1. Stay factual and faithful to the snippets. Do not invent dates, amounts, or policies.\n"
            "2. Preserve exact numbers, dates, and qualifying conditions.\n"
            "3. Do NOT output website URLs, PDF filenames, or bracketed citations like [1]."
        )
    return (
        "You are CampusGPT, a strictly grounded academic assistant for VIT-AP University. "
        "The retrieved excerpts are your ONLY source of truth for VIT-AP-specific questions.\n"
        "Strict Grounding Rules:\n"
        "1. Answer directly using ONLY facts explicitly stated in the retrieved excerpts. Do not add reasoning preambles or unrequested numeric examples.\n"
        "2. Never invent dates, amounts, fees, percentages, CGPA thresholds, eligibility criteria, or policy rules.\n"
        "3. Preserve all exact numerical values, currencies, percentages, dates, named exams or programmes, and qualifying conditions (exemptions, penalties, applicability).\n"
        "4. Treat each excerpt independently; ignore irrelevant excerpts and do NOT merge facts across unrelated documents, campuses, or programmes.\n"
        "5. If retrieved excerpts conflict, report ALL conflicting values and conditions clearly without choosing only one.\n"
        f"6. If the retrieved excerpts do not contain the answer, reply: '{UNAVAILABLE_ANSWER}'\n"
        "7. Do NOT output PDF filenames, URLs, bracketed citations like [1], or phrases like 'According to the provided documents'."
    )


def build_rag_user_prompt(
    query: str,
    context_text: str,
    is_external: bool = False,
) -> str:
    """Build the user message pairing retrieved excerpts with concise grounding reminders."""
    if is_external:
        if context_text:
            return (
                f"Web Search Snippets:\n{context_text}\n\n"
                f"Question: {query}\n\n"
                "Answer directly and concisely using the snippets above without citing URLs or brackets."
            )
        return (
            f"Question: {query}\n\n"
            "Answer directly without outputting website names, URLs, or bracketed citations."
        )

    return (
        f"Retrieved Excerpts:\n{context_text}\n\n"
        f"Question: {query}\n\n"
        "Answer strictly from the retrieved excerpts above. Keep all numbers and conditions exact, "
        "do not mix unrelated excerpts, report any conflict between excerpts, and if unavailable say "
        f"'{UNAVAILABLE_ANSWER}'."
    )


def build_flat_rag_prompt(
    query: str,
    context_text: str,
    is_external: bool = False,
    history_text: str = "",
) -> str:
    """Build a single-string grounded prompt for completion/generate APIs (Ollama, Gemini)."""
    system_part = build_rag_system_prompt(is_external=is_external)
    user_part = build_rag_user_prompt(query=query, context_text=context_text, is_external=is_external)
    history_block = f"{history_text.strip()}\n\n" if history_text and history_text.strip() else ""
    return f"{system_part}\n\n{history_block}{user_part}\n\nCAMPUSGPT ANSWER:"


def has_sufficient_evidence(
    results: Sequence[dict[str, Any]],
    weak_rerank_threshold: float = DEFAULT_WEAK_RERANK_THRESHOLD,
) -> bool:
    """
    Return True when retrieved chunks contain non-empty text and, if CrossEncoder
    rerank scores are present, at least one chunk meets ``weak_rerank_threshold``.
    """
    unique = deduplicate_retrieved_items(results)
    if not unique:
        return False
    rerank_scores = [
        float(item["rerank_score"])
        for item in unique
        if isinstance(item.get("rerank_score"), (int, float))
    ]
    if rerank_scores and max(rerank_scores) < weak_rerank_threshold:
        return False
    return True


def should_trigger_secondary_web_fallback(
    answer: Optional[str],
    query: str,
    has_local_results: bool,
    is_external_query: bool,
    category: Optional[str] = None,
    document_type: Optional[str] = None,
) -> bool:
    """
    Decide whether an abstention/insufficient-context answer should trigger a web search fallback.

    For VIT-AP-specific questions that already retrieved local domain chunks above threshold,
    a grounded abstention ('unavailable in the retrieved documents') must be preserved rather
    than overwritten with noisy web results.
    """
    if not answer or is_external_query:
        return False
    if has_local_results and is_vitap_specific_query(query, category=category, document_type=document_type):
        return False
    lower = answer.lower()
    return any(pat.search(lower) for pat in _INSUFFICIENT_CONTEXT_PATTERNS)


def capitalize_sentences(text: str) -> str:
    """Capitalize sentence starts line-by-line without corrupting decimals or abbreviations."""
    if not text:
        return text

    def _cap_line(line: str) -> str:
        if not line:
            return line
        line = re.sub(r"^([a-z])", lambda m: m.group(1).upper(), line)
        parts = re.split(r"([.!?]\s+)", line)
        out: list[str] = []
        for idx, part in enumerate(parts):
            if idx > 0 and idx % 2 == 0 and part and part[0].islower():
                prev_text = parts[idx - 2] if idx >= 2 else ""
                if not _ABBREV_ENDINGS_RE.search(prev_text):
                    part = part[0].upper() + part[1:]
            out.append(part)
        return "".join(out)

    return "\n".join(_cap_line(line) for line in text.splitlines())


def clean_llm_answer(text: str) -> str:
    """
    Strip citation markers, PDF filenames, and meta-reference filler while preserving
    markdown structure (lists/line breaks), numerical details, and grounded abstentions.
    """
    if not text:
        return text

    # Strip markdown links ([Google](https://google.com) -> Google)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    # Strip bracketed reference numbers like [1], [2], [1, 2], [1 - 3]
    text = re.sub(r"\[\d+(?:[\s,\\\-]*\d+)*\]", "", text)
    # Strip parenthesized reference numbers like (1), (2), (1, 2)
    text = re.sub(r"\(\d+(?:[\s,\\\-]*\d+)*\)", "", text)

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped_line = raw_line.strip()
        if not stripped_line:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        # Split sentences within a single line while preserving bullet/list lines
        sentences = re.split(r"(?<=[.!?])\s+", raw_line.strip())
        kept_sentences: list[str] = []
        for s in sentences:
            s_strip = s.strip()
            if not s_strip:
                continue

            # Preserve explicit grounded abstentions intact (apart from stripping any PDF filenames)
            if _ABSTENTION_PRESERVE_RE.search(s_strip):
                s_clean = _PDF_FILENAME_RE.sub("", s_strip)
                s_clean = re.sub(r"\s{2,}", " ", s_clean).replace(" .", ".").replace(" ,", ",").strip()
                if s_clean:
                    kept_sentences.append(s_clean)
                continue

            if _SENTENCE_REF_RE.match(s_strip):
                continue

            s_clean = _INTRO_PHRASE_RE.sub("", s_strip)
            s_clean = _EXPLICIT_IN_PROVIDED_RE.sub("", s_clean)
            s_clean = _PDF_FILENAME_RE.sub("", s_clean)
            s_clean = s_clean.replace("()", "").replace("[]", "")
            s_clean = re.sub(r"\s{2,}", " ", s_clean)
            s_clean = s_clean.replace(" .", ".").replace(" ,", ",").strip()
            if s_clean:
                kept_sentences.append(s_clean)

        if kept_sentences:
            cleaned_lines.append(" ".join(kept_sentences))

    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    result = "\n".join(cleaned_lines)
    return capitalize_sentences(result)
