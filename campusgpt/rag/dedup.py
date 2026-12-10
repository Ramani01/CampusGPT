"""Content-hash deduplication detection and reporting for PDFs and indexed chunks.

This module is strictly non-destructive by default: it detects duplicate PDFs and
duplicate indexed chunks using SHA-256 content hashes, proposes canonical sources,
and reports duplicate groups without automatically deleting existing records.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from pypdf import PdfReader

COPY_SUFFIX_RE = re.compile(r"(?:\s*\(\d+\)|[-_\s]+copy(?:\s*\d+)?)$", re.IGNORECASE)


def compute_bytes_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    """Normalize whitespace for resilient text-level content hashing."""
    return " ".join((text or "").split())


def compute_text_sha256(text: str, normalize: bool = True) -> str:
    """Compute SHA-256 hex digest of text (whitespace-normalized by default)."""
    target = normalize_text(text) if normalize else (text or "")
    return hashlib.sha256(target.encode("utf-8")).hexdigest()


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract concatenated page text from a PDF file matching app.py extraction."""
    reader = PdfReader(str(pdf_path))
    parts: list[str] = []
    for idx, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            parts.append(page_text + "\n")
        else:
            parts.append(f"[Empty Page {idx + 1}]\n")
    return "".join(parts)


def _has_copy_suffix(filename: str) -> bool:
    stem = Path(filename).stem
    return bool(COPY_SUFFIX_RE.search(stem))


def select_canonical_source(sources: Sequence[str]) -> str:
    """
    Deterministically choose the canonical source filename from a duplicate group.

    Priority:
    1. Filenames without copy suffixes such as ``(1)``, ``(2)``, ``-copy``.
    2. Shorter filename length.
    3. Case-insensitive alphabetical order (tie-broken by exact string).
    """
    if not sources:
        raise ValueError("Cannot select canonical source from empty sequence.")
    return sorted(
        sources,
        key=lambda name: (_has_copy_suffix(name), len(name), name.lower(), name),
    )[0]


def scan_pdf_duplicates(
    pdf_dir: Path,
    extracted_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Scan PDFs in ``pdf_dir`` and group duplicates by binary and extracted text hashes.

    Does not modify or delete any files or database records.
    """
    if not pdf_dir.exists():
        return {
            "pdf_count": 0,
            "unique_binary_count": 0,
            "unique_text_count": 0,
            "files": [],
            "binary_duplicate_groups": [],
            "text_duplicate_groups": [],
        }

    pdf_paths = sorted(p for p in pdf_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    files_info: list[dict[str, Any]] = []
    by_binary: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_text: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for pdf_path in pdf_paths:
        pdf_hash = compute_file_sha256(pdf_path)
        size_bytes = pdf_path.stat().st_size

        txt_path = (extracted_dir / f"{pdf_path.stem}.txt") if extracted_dir else None
        if txt_path is not None and txt_path.exists():
            extracted_text = txt_path.read_text(encoding="utf-8")
            text_source = "extracted_txt"
        else:
            extracted_text = extract_pdf_text(pdf_path)
            text_source = "pypdf"

        text_hash = compute_text_sha256(extracted_text, normalize=True)
        entry = {
            "filename": pdf_path.name,
            "size_bytes": size_bytes,
            "pdf_sha256": pdf_hash,
            "text_sha256": text_hash,
            "text_source": text_source,
            "char_count": len(extracted_text),
        }
        files_info.append(entry)
        by_binary[pdf_hash].append(entry)
        by_text[text_hash].append(entry)

    def _build_groups(grouped: dict[str, list[dict[str, Any]]], hash_key: str) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for digest, members in grouped.items():
            if len(members) <= 1:
                continue
            names = [m["filename"] for m in members]
            canonical = select_canonical_source(names)
            duplicates = [n for n in names if n != canonical]
            groups.append(
                {
                    "hash_type": hash_key,
                    "content_hash": digest,
                    "canonical_source": canonical,
                    "duplicate_sources": duplicates,
                    "all_sources": names,
                    "file_size_bytes": members[0]["size_bytes"],
                }
            )
        groups.sort(key=lambda g: g["canonical_source"])
        return groups

    return {
        "pdf_count": len(files_info),
        "unique_binary_count": len(by_binary),
        "unique_text_count": len(by_text),
        "files": files_info,
        "binary_duplicate_groups": _build_groups(by_binary, "pdf_sha256"),
        "text_duplicate_groups": _build_groups(by_text, "text_sha256"),
    }


def _group_chunk_duplicates(records: Iterable[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    """Group indexed chunks by normalized document text SHA-256 without mutating records."""
    by_chunk_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    total_chunks = 0
    for rec_id, doc_text, meta in records:
        total_chunks += 1
        src = str((meta or {}).get("source", ""))
        chunk_hash = compute_text_sha256(doc_text or "", normalize=True)
        by_chunk_hash[chunk_hash].append({"id": str(rec_id), "source": src})

    duplicate_chunk_groups: list[dict[str, Any]] = []
    source_pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    duplicate_records_count = 0

    for digest, items in by_chunk_hash.items():
        if len(items) <= 1:
            continue
        sources = [item["source"] for item in items if item["source"]]
        canonical_src = select_canonical_source(sources) if sources else items[0]["id"]
        canonical_ids = [item["id"] for item in items if item["source"] == canonical_src]
        duplicate_items = [item for item in items if item["source"] != canonical_src]
        if not duplicate_items:
            # Same-source duplicate chunks
            duplicate_items = items[1:]
            canonical_ids = [items[0]["id"]]
        duplicate_records_count += len(duplicate_items)
        for dup in duplicate_items:
            source_pair_counts[(canonical_src, dup["source"])] += 1
        duplicate_chunk_groups.append(
            {
                "chunk_sha256": digest,
                "canonical_source": canonical_src,
                "canonical_ids": canonical_ids,
                "duplicate_items": duplicate_items,
            }
        )

    source_summary = [
        {
            "proposed_canonical_source": canon,
            "duplicate_source": dup,
            "duplicate_chunk_count": count,
        }
        for (canon, dup), count in sorted(source_pair_counts.items())
    ]

    return {
        "total_chunks": total_chunks,
        "unique_chunks": len(by_chunk_hash),
        "duplicate_chunk_groups_count": len(duplicate_chunk_groups),
        "excess_duplicate_chunks": duplicate_records_count,
        "source_level_duplicates": source_summary,
        "duplicate_chunk_groups": duplicate_chunk_groups,
    }


def analyze_indexed_duplicates(
    chroma_collection: Any = None,
    qdrant_client: Any = None,
    qdrant_collection: Optional[str] = None,
) -> dict[str, Any]:
    """Inspect ChromaDB and Qdrant collections for duplicate chunk content (read-only)."""
    report: dict[str, Any] = {}

    if chroma_collection is not None:
        raw = chroma_collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        report["chroma"] = _group_chunk_duplicates(zip(ids, docs, metas))

    if qdrant_client is not None and qdrant_collection:
        records: list[tuple[str, str, dict[str, Any]]] = []
        next_offset = None
        while True:
            points, next_offset = qdrant_client.scroll(
                collection_name=qdrant_collection,
                limit=256,
                offset=next_offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                payload = dict(pt.payload or {})
                doc = str(payload.get("document", ""))
                rec_id = str(payload.get("chroma_id") or pt.id)
                records.append((rec_id, doc, payload))
            if next_offset is None:
                break
        report["qdrant"] = _group_chunk_duplicates(records)

    return report


def build_deduplication_report(
    pdf_dir: Path,
    extracted_dir: Optional[Path] = None,
    chroma_collection: Any = None,
    qdrant_client: Any = None,
    qdrant_collection: Optional[str] = None,
) -> dict[str, Any]:
    """Generate a full non-destructive content-hash deduplication report."""
    pdf_scan = scan_pdf_duplicates(pdf_dir=pdf_dir, extracted_dir=extracted_dir)
    indexed_scan = analyze_indexed_duplicates(
        chroma_collection=chroma_collection,
        qdrant_client=qdrant_client,
        qdrant_collection=qdrant_collection,
    )
    return {
        "auto_deleted": False,
        "pdf_scan": pdf_scan,
        "indexed_scan": indexed_scan,
    }
