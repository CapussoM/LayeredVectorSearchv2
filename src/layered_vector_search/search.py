"""Layered ranking: semantic vector similarity + category + attribute comparisons."""

from __future__ import annotations

import math

from .models import QueryContext, SearchResult, StoredItem
from .normalization import attribute_similarity


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0

    dot = sum(l * r for l, r in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class LayeredSearchEngine:
    """Ranks candidates using semantic and structured layers."""

    def rank(
        self,
        query: QueryContext,
        query_vector: list[float],
        candidates: list[StoredItem],
        limit: int = 5,
        attribute_weights: dict[str, float] | None = None,
    ) -> list[SearchResult]:
        ranked: list[SearchResult] = []
        for item in candidates:
            semantic = max(0.0, cosine_similarity(query_vector, item.embedding))
            attributes = attribute_similarity(
                query.attributes,
                item.attributes,
                attribute_weights=attribute_weights,
            )
            category = self._category_score(query.category, item.category)
            total = 0.75 * semantic + 0.25 * attributes + category

            ranked.append(
                SearchResult(
                    item=item,
                    semantic_score=semantic,
                    attribute_score=attributes,
                    category_score=category,
                    total_score=total,
                )
            )

        ranked.sort(key=lambda result: result.total_score, reverse=True)
        return ranked[:limit]

    @staticmethod
    def _category_score(query_category: str, candidate_category: str) -> float:
        if not query_category:
            return 0.0
        if query_category == candidate_category:
            return 0.10
        return -0.10
