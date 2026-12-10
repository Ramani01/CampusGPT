"""Table- and schedule-aware PDF extraction, chunking, and prompt structuring."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

_TIME_RANGE_RE = re.compile(
    r"(?<!\n)\s+(?=(?:0?\d|1[0-2])[:.]\d{2}\s*(?:AM|PM)\s*[-–]\s*(?:0?\d|1[0-2])[:.]\d{2}\s*(?:AM|PM))",
    re.IGNORECASE,
)
_DAY_HEADER_RE = re.compile(r"(?<!\n)\s+(?=Day[-\s]?\d+\s*,\s*(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))", re.IGNORECASE)
_SCHEDULE_FIELD_RE = re.compile(r"(?<!\n)\s+(?=(?:Keynote Address by|Topic|Session Host|Venue|Session Chair|Track\s+\d+[A-Z])\s*:?)", re.IGNORECASE)
_TIER_BREAK_RE = re.compile(
    r"(?<!\n)\s+(?=(?:VITEEE rank holders|First year|Second year|Third year|Fourth year|"
    r"Category-\d+|Caution Deposit|Direct Ph\.D\.|For Direct Ph\.D\.|For Ph\.D\.|"
    r"Minimum Attendance Requirement|Debarment / Withheld Grade|The 9-Pointer Advantage|"
    r"Calculation Period|Semester Grade Point Average|Cumulative Grade Point Average)\b)",
    re.IGNORECASE,
)
_BULLET_BREAK_RE = re.compile(r"(?<!\n)\s+(?=[•])")
_NUMBERED_ITEM_RE = re.compile(r"(?<!\n)\s+(?=\d{1,2}\.\s+[A-Z])")
_MULTI_SPACE_COL_RE = re.compile(r"[ \t]{3,}")


def extract_pdf_text_structured(pdf_path: str | Path) -> str:
    """
    Extract text from a PDF while preserving table column alignment (' | ') and
    schedule row breaks using pypdf layout extraction with standard fallback.
    """
    reader = PdfReader(str(pdf_path))
    pages_out: list[str] = []

    for idx, page in enumerate(reader.pages):
        raw_text = ""
        try:
            raw_text = page.extract_text(extraction_mode="layout") or ""
        except Exception:
            raw_text = ""
        if not raw_text.strip():
            raw_text = page.extract_text() or ""

        if not raw_text.strip():
            pages_out.append(f"[Empty Page {idx + 1}]\n")
            continue

        cleaned_lines: list[str] = []
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped:
                if cleaned_lines and cleaned_lines[-1] != "":
                    cleaned_lines.append("")
                continue
            # Convert wide horizontal column gaps (3+ spaces) into explicit pipe separators
            row = _MULTI_SPACE_COL_RE.sub(" | ", stripped)
            row = re.sub(r"\s+\|\s+", " | ", row)
            cleaned_lines.append(row)

        pages_out.append("\n".join(cleaned_lines) + "\n")

    return "".join(pages_out)


def _is_table_or_schedule_line(line: str) -> bool:
    """Heuristic detecting tabular/schedule lines that should stay grouped with headers."""
    if "|" in line:
        return True
    if re.search(r"\b(?:0?\d|1[0-2])[:.]\d{2}\s*(?:AM|PM)\b", line, re.IGNORECASE):
        return True
    if re.search(r"(?:₹|rs\.?|%|\brank\s+\d+|\bcategory-\d+)", line, re.IGNORECASE):
        return True
    return False


def split_text_preserving_tables(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """
    Split extracted document text into chunks while preserving table rows and repeating
    nearby table headers if a table spans chunk boundaries.
    """
    if not text or not text.strip():
        return []

    lines = text.splitlines()
    blocks: list[tuple[bool, list[str]]] = []
    cur_lines: list[str] = []
    cur_is_table: Optional[bool] = None

    for line in lines:
        is_tbl = _is_table_or_schedule_line(line)
        if cur_is_table is None:
            cur_is_table = is_tbl
            cur_lines.append(line)
        elif is_tbl == cur_is_table:
            cur_lines.append(line)
        else:
            blocks.append((cur_is_table, cur_lines))
            cur_lines = [line]
            cur_is_table = is_tbl
    if cur_lines and cur_is_table is not None:
        blocks.append((cur_is_table, cur_lines))

    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )

    chunks: list[str] = []
    for is_tbl, blk_lines in blocks:
        blk_text = "\n".join(blk_lines).strip()
        if not blk_text:
            continue
        if len(blk_text) <= chunk_size:
            if chunks and len(chunks[-1]) + 1 + len(blk_text) <= chunk_size:
                chunks[-1] = chunks[-1] + "\n" + blk_text
            else:
                chunks.append(blk_text)
            continue

        if is_tbl:
            header = blk_lines[0].strip() if blk_lines else ""
            cur = ""
            for row in blk_lines:
                candidate = (cur + "\n" + row).strip() if cur else row.strip()
                if len(candidate) <= chunk_size:
                    cur = candidate
                else:
                    if cur:
                        chunks.append(cur)
                    # Repeat table header on continuation chunk for column context
                    if header and row.strip() != header and len(header) + 1 + len(row.strip()) <= chunk_size:
                        cur = header + "\n" + row.strip()
                    else:
                        cur = row.strip()
            if cur:
                chunks.append(cur)
        else:
            for sub in fallback_splitter.split_text(blk_text):
                if sub.strip():
                    chunks.append(sub.strip())

    return chunks


def structure_chunk_for_prompt(text: str, metadata: Optional[dict[str, Any]] = None) -> str:
    """
    Restore readable row/line structure on flattened schedule, fee-table, and rule chunks
    at query time without mutating stored database records.
    """
    if not text or not text.strip():
        return ""

    doc_type = str((metadata or {}).get("document_type") or "").lower()
    work = text.strip()

    # Collapse excessive inline whitespace while preserving existing newlines
    work = "\n".join(re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in work.splitlines())

    # Restore schedule slot line breaks
    if doc_type == "schedule" or re.search(r"\b(?:AM|PM)\s*[-–]\s*(?:0?\d|1[0-2])[:.]\d{2}", work, re.IGNORECASE):
        work = _DAY_HEADER_RE.sub("\n", work)
        work = _TIME_RANGE_RE.sub("\n", work)
        work = _SCHEDULE_FIELD_RE.sub(" | ", work)

    # Restore structured lines for fee tables, stipend tiers, bullets, and numbered clauses
    work = _TIER_BREAK_RE.sub("\n", work)
    work = _BULLET_BREAK_RE.sub("\n", work)
    work = _NUMBERED_ITEM_RE.sub("\n", work)

    # Tidy blank lines
    lines = [ln.strip() for ln in work.splitlines() if ln.strip()]
    return "\n".join(lines)
