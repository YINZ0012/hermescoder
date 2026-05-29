"""Optional vector prefetch — stdlib TF-IDF, no sklearn.

Demonstrates swapping keyword recall for semantic-ish ranking while keeping
the MemoryProvider interface unchanged.

Note: MemoryManager allows at most one *external* provider besides builtin.
Use this in a custom Agent setup or a standalone demo (memory_vector_demo.py).

Run:
    PYTHONPATH=. python examples/memory_vector_demo.py
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from hermescoder.memory import MemoryProvider, MemoryStore

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class _TfidfIndex:
    def __init__(self, documents: list[tuple[str, str]]) -> None:
        """documents: list of (label, text)"""
        self._docs = documents
        self._df: Counter[str] = Counter()
        self._tf: list[Counter[str]] = []
        for _, text in documents:
            tokens = _tokenize(text)
            tf = Counter(tokens)
            self._tf.append(tf)
            for term in set(tokens):
                self._df[term] += 1
        self._n = max(len(documents), 1)

    def search(self, query: str, top_k: int = 5) -> list[str]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        q_tf = Counter(q_tokens)
        scores: list[tuple[float, str]] = []
        for (label, _), tf in zip(self._docs, self._tf):
            score = 0.0
            for term, q_count in q_tf.items():
                if term not in tf:
                    continue
                idf = math.log((1 + self._n) / (1 + self._df[term])) + 1.0
                score += (q_count * idf) * (tf[term] * idf)
            if score > 0:
                scores.append((score, label))
        scores.sort(key=lambda x: -x[0])
        return [label for _, label in scores[:top_k]]


class VectorMemoryProvider(MemoryProvider):
    """External provider — prefetch only, no memory tool."""

    name = "vector"

    def __init__(self, memory_dir: Path, top_k: int = 5):
        self._memory_dir = memory_dir
        self._top_k = top_k
        self._index: _TfidfIndex | None = None

    def initialize(self, session_id: str = "", **kwargs: Any) -> None:
        store = MemoryStore(self._memory_dir)
        store.load_from_disk()
        docs: list[tuple[str, str]] = []
        for entry in store.memory_entries:
            docs.append((f"[MEMORY] {entry}", entry))
        for entry in store.user_entries:
            docs.append((f"[USER] {entry}", entry))
        self._index = _TfidfIndex(docs) if docs else None

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if not self._index:
            return ""
        hits = self._index.search(query, top_k=self._top_k)
        if not hits:
            return ""
        return "\n".join(f"- {h}" for h in hits)

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return []
