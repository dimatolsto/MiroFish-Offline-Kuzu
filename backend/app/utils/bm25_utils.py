"""
BM25 helpers for retrieval paths.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Dict, Iterable, List, Optional

try:
    import bm25s
except Exception:  # pragma: no cover - runtime fallback
    bm25s = None


logger = logging.getLogger("mirofish.bm25")

_WORD_PATTERN = re.compile(r"(?u)\b\w+\b")
_CJK_CHAR_PATTERN = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7a3]"
)


def tokenize_for_bm25(text: str) -> List[str]:
    """
    Multilingual-safe tokenizer for BM25.

    Strategy:
    - Unicode normalize + lowercase
    - Unicode word tokens
    - Extra CJK character unigrams/bigrams
    - Fallback bigrams if token stream is still empty
    """
    if not text:
        return []

    normalized = unicodedata.normalize("NFKC", str(text)).lower().strip()
    if not normalized:
        return []

    tokens = [tok for tok in _WORD_PATTERN.findall(normalized) if len(tok) >= 2]

    cjk_chars = [ch for ch in normalized if _CJK_CHAR_PATTERN.match(ch)]
    if cjk_chars:
        tokens.extend(cjk_chars)
        if len(cjk_chars) > 1:
            tokens.extend(
                cjk_chars[idx] + cjk_chars[idx + 1]
                for idx in range(len(cjk_chars) - 1)
            )

    if tokens:
        return tokens

    compact = re.sub(r"\s+", "", normalized)
    if not compact:
        return []
    if len(compact) == 1:
        return [compact]
    return [compact[idx : idx + 2] for idx in range(len(compact) - 1)]


def normalize_score_map(score_map: Dict[str, float]) -> Dict[str, float]:
    """Normalize score map to [0, 1] range."""
    if not score_map:
        return {}
    max_score = max(score_map.values())
    if max_score <= 0:
        return {k: 0.0 for k in score_map}
    return {k: (max(v, 0.0) / max_score) for k, v in score_map.items()}


class BM25Ranker:
    """Small wrapper around bm25s with graceful fallback behavior."""

    def __init__(self, doc_ids: Iterable[str], documents: Iterable[str]):
        docs = list(documents)
        ids = list(doc_ids)
        if len(ids) != len(docs):
            raise ValueError("doc_ids and documents length mismatch")

        self.doc_ids: List[str] = ids
        self._doc_tokens: List[List[str]] = [
            tokenize_for_bm25(doc) or ["__empty__"] for doc in docs
        ]
        self._engine: Optional["bm25s.BM25"] = None
        self._ready = False

        if not self.doc_ids:
            self._ready = True
            return

        if bm25s is None:
            logger.warning("bm25s is unavailable; BM25 ranker will return zero scores.")
            self._ready = True
            return

        try:
            self._engine = bm25s.BM25()
            self._engine.index(
                self._doc_tokens,
                show_progress=False,
                leave_progress=False,
            )
            self._ready = True
        except Exception as exc:
            logger.warning("bm25s indexing failed, degrading to zero scores: %s", exc)
            self._engine = None
            self._ready = True

    def score(self, query: str) -> Dict[str, float]:
        """
        Return raw BM25 score map by doc_id.
        """
        if not self._ready or not self.doc_ids:
            return {}

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return {doc_id: 0.0 for doc_id in self.doc_ids}

        if self._engine is None:
            return {doc_id: 0.0 for doc_id in self.doc_ids}

        try:
            raw_scores = self._engine.get_scores(query_tokens)
            if hasattr(raw_scores, "tolist"):
                values = raw_scores.tolist()
            else:
                values = list(raw_scores)
            return {
                doc_id: float(values[idx]) if idx < len(values) else 0.0
                for idx, doc_id in enumerate(self.doc_ids)
            }
        except Exception as exc:
            logger.warning("bm25s scoring failed: %s", exc)
            return {doc_id: 0.0 for doc_id in self.doc_ids}
