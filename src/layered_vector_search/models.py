"""Core models shared by the ingestion/search pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

JsonDict = dict[str, Any]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class StructuredItem:
    category: str
    title: str
    attributes: JsonDict
    source_text: str
    description: str = ""
    canonical_attributes: JsonDict = field(default_factory=dict)


@dataclass
class StoredItem:
    item_id: str
    category: str
    title: str
    description: str
    attributes: JsonDict
    raw_text: str
    embedding: list[float]
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class QueryContext:
    text: str
    category: str = ""
    attributes: JsonDict = field(default_factory=dict)


@dataclass
class SearchResult:
    item: StoredItem
    semantic_score: float
    attribute_score: float
    category_score: float
    total_score: float
