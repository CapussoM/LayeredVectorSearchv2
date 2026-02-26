"""Normalization and scoring helpers for attribute-aware ranking."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any


def parse_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None

    normalized = value.strip().lower().replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", normalized)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def normalize_text(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def attribute_similarity(
    query_attributes: dict[str, Any],
    candidate_attributes: dict[str, Any],
    attribute_weights: dict[str, float] | None = None,
) -> float:
    if not query_attributes:
        return 0.0

    total = 0.0
    denominator = 0.0
    weights = attribute_weights or {}

    for field, query_value in query_attributes.items():
        weight = float(weights.get(field, 1.0))
        if weight <= 0:
            continue

        denominator += weight
        if field not in candidate_attributes:
            continue
        candidate_value = candidate_attributes[field]
        total += weight * _compare_values(query_value, candidate_value)

    if denominator == 0.0:
        return 0.0

    return max(0.0, min(1.0, total / denominator))


def _compare_values(left: Any, right: Any) -> float:
    left_numeric = parse_float(left)
    right_numeric = parse_float(right)
    if left_numeric is not None and right_numeric is not None:
        denominator = max(abs(left_numeric), 1.0)
        distance = min(abs(left_numeric - right_numeric) / denominator, 1.0)
        return 1.0 - distance

    left_text = normalize_text(left)
    right_text = normalize_text(right)
    if not left_text or not right_text:
        return 0.0
    if left_text == right_text:
        return 1.0
    if left_text in right_text or right_text in left_text:
        return 0.75

    ratio = SequenceMatcher(a=left_text, b=right_text).ratio()
    return max(0.0, min(1.0, ratio))
