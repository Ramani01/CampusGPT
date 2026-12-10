"""Lightweight stateless BM25 sparse vector encoder for Qdrant Modifier.IDF."""

from __future__ import annotations

import json
import re
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from qdrant_client.models import SparseVector

# Compact stopword set preserving domain acronyms/numbers (vit, ap, fat, cat, 75, etc.)
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "he", "her", "his", "if", "in", "into", "is", "it",
        "its", "of", "on", "or", "our", "she", "that", "the", "their", "them",
        "there", "these", "they", "this", "to", "was", "were", "will", "with",
        "you", "your",
    }
)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
DEFAULT_AVGDL = 120.0


@dataclass(frozen=True)
class SparseCorpusStats:
    """Persisted corpus-level BM25 statistics computed from indexed documents."""

    doc_count: int
    total_tokens: int
    avgdl: float
    k1: float = 1.5
    b: float = 0.75
    remove_stopwords: bool = True
    source: str = "corpus"
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SparseCorpusStats:
        return cls(
            doc_count=int(data["doc_count"]),
            total_tokens=int(data["total_tokens"]),
            avgdl=float(data["avgdl"]),
            k1=float(data.get("k1", 1.5)),
            b=float(data.get("b", 0.75)),
            remove_stopwords=bool(data.get("remove_stopwords", True)),
            source=str(data.get("source", "corpus")),
            updated_at=str(data.get("updated_at", "")),
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> SparseCorpusStats | None:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text consistently for both document indexing and query encoding."""
    if not text or not isinstance(text, str):
        return []
    tokens = TOKEN_PATTERN.findall(text.lower())
    if not remove_stopwords:
        return tokens
    return [tok for tok in tokens if tok not in STOPWORDS]


def token_to_index(token: str) -> int:
    """Map a normalized token deterministically to a 31-bit non-negative integer index."""
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


class SparseBM25Encoder:
    """
    Encodes documents and queries into Qdrant SparseVectors compatible with
    collection-level ``Modifier.IDF`` for BM25-compatible scoring:

    - Document weight: ``(tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / avgdl)))``
    - Query weight: raw query term frequency ``q_tf``
    - Collection IDF: computed dynamically by Qdrant ``Modifier.IDF`` as
      ``ln((N - df + 0.5) / (df + 0.5) + 1)``
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        avgdl: float = DEFAULT_AVGDL,
        remove_stopwords: bool = True,
    ) -> None:
        if k1 <= 0:
            raise ValueError(f"k1 must be positive, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be in [0, 1], got {b}")
        if avgdl <= 0:
            raise ValueError(f"avgdl must be positive, got {avgdl}")

        self.k1 = k1
        self.b = b
        self.avgdl = avgdl
        self.remove_stopwords = remove_stopwords

    def compute_corpus_stats(
        self,
        documents: Iterable[str],
        source: str = "corpus",
    ) -> SparseCorpusStats:
        """Calculate corpus token statistics from indexed documents."""
        total_tokens = 0
        doc_count = 0
        for doc in documents:
            total_tokens += len(tokenize(doc, remove_stopwords=self.remove_stopwords))
            doc_count += 1
        avgdl = (total_tokens / doc_count) if (doc_count > 0 and total_tokens > 0) else self.avgdl
        return SparseCorpusStats(
            doc_count=doc_count,
            total_tokens=total_tokens,
            avgdl=avgdl,
            k1=self.k1,
            b=self.b,
            remove_stopwords=self.remove_stopwords,
            source=source,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )

    def compute_avgdl(self, documents: Iterable[str]) -> float:
        """Compute average tokenized document length across a corpus."""
        return self.compute_corpus_stats(documents).avgdl

    @classmethod
    def from_corpus_stats(cls, stats: SparseCorpusStats) -> SparseBM25Encoder:
        """Instantiate an encoder configured identically to persisted corpus statistics."""
        return cls(
            k1=stats.k1,
            b=stats.b,
            avgdl=stats.avgdl,
            remove_stopwords=stats.remove_stopwords,
        )

    def matches_stats(self, stats: SparseCorpusStats, avgdl_tol: float = 1e-6) -> bool:
        """Verify hyperparameter and avgdl consistency against corpus statistics."""
        return (
            self.k1 == stats.k1
            and self.b == stats.b
            and self.remove_stopwords == stats.remove_stopwords
            and abs(self.avgdl - stats.avgdl) <= avgdl_tol
        )

    def _tokenize_and_count(self, text: str) -> tuple[int, Counter[int]]:
        """Shared tokenization and hashed TF counting for document and query encoding."""
        tokens = tokenize(text, remove_stopwords=self.remove_stopwords)
        tf_by_index: Counter[int] = Counter()
        for tok in tokens:
            tf_by_index[token_to_index(tok)] += 1
        return len(tokens), tf_by_index

    def encode_document(self, text: str, avgdl: float | None = None) -> SparseVector:
        """Encode a document chunk into BM25 length-normalized TF sparse weights."""
        dl, tf_by_index = self._tokenize_and_count(text)
        if dl == 0:
            return SparseVector(indices=[], values=[])

        effective_avgdl = avgdl if avgdl and avgdl > 0 else self.avgdl
        length_norm = 1.0 - self.b + self.b * (dl / effective_avgdl)

        indices = sorted(tf_by_index.keys())
        values = [
            float((tf_by_index[idx] * (self.k1 + 1.0)) / (tf_by_index[idx] + self.k1 * length_norm))
            for idx in indices
        ]
        return SparseVector(indices=indices, values=values)

    def encode_documents(self, documents: Sequence[str], update_avgdl: bool = True) -> list[SparseVector]:
        """Encode a corpus using its measured average document length."""
        stats = self.compute_corpus_stats(documents)
        if update_avgdl and stats.doc_count > 0 and stats.total_tokens > 0:
            self.avgdl = stats.avgdl
        return [self.encode_document(doc, avgdl=stats.avgdl) for doc in documents]

    def encode_query(self, query: str) -> SparseVector:
        """Encode a query string into query term-frequency sparse weights."""
        dl, tf_by_index = self._tokenize_and_count(query)
        if dl == 0:
            return SparseVector(indices=[], values=[])

        indices = sorted(tf_by_index.keys())
        values = [float(tf_by_index[idx]) for idx in indices]
        return SparseVector(indices=indices, values=values)
