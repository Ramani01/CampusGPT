"""Non-destructive content-hash deduplication report for PDFs, ChromaDB, and Qdrant."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import chromadb

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
if str(CAMPUSGPT_DIR) not in sys.path:
    sys.path.insert(0, str(CAMPUSGPT_DIR))

from rag.dedup import build_deduplication_report  # noqa: E402
from rag.qdrant_store import get_qdrant_client, get_qdrant_config  # noqa: E402


def main() -> int:
    env_path = CAMPUSGPT_DIR / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    chroma_client = chromadb.PersistentClient(path=str(CAMPUSGPT_DIR / "chroma_db"))
    chroma_collection = chroma_client.get_collection(
        name=os.environ.get("CHROMA_COLLECTION", "vitap")
    )

    qdrant_client = None
    qdrant_collection = get_qdrant_config().collection_name
    try:
        qdrant_client = get_qdrant_client()
        qdrant_client.get_collections()
    except Exception:
        qdrant_client = None

    report = build_deduplication_report(
        pdf_dir=CAMPUSGPT_DIR / "data" / "pdfs",
        extracted_dir=CAMPUSGPT_DIR / "extracted",
        chroma_collection=chroma_collection,
        qdrant_client=qdrant_client,
        qdrant_collection=qdrant_collection,
    )
    if qdrant_client is not None:
        qdrant_client.close()

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
