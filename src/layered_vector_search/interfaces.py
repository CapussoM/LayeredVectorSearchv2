"""Pluggable protocol contracts for core layers."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Protocol, Sequence

from .models import QueryContext, StoredItem, StructuredItem


class OCRExtractor(Protocol):
    def extract_text(self, pdf_path: Path) -> str:
        """Extract text from a PDF path using local extraction/OCR."""


class StructuringLLM(Protocol):
    def structure_item(
        self,
        text: str,
        known_fields: Mapping[str, Sequence[str]] | None = None,
        category_hint: str | None = None,
    ) -> StructuredItem:
        """Convert raw text into category/title/attributes."""

    def structure_query(
        self,
        query_text: str,
        known_fields: Mapping[str, Sequence[str]] | None = None,
    ) -> QueryContext:
        """Extract category/attributes from the user query for layered ranking."""

    def describe_item(self, item: StructuredItem) -> str:
        """Generate a readable object description from structured fields."""


class EmbeddingModel(Protocol):
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate vectors for each input text."""


class VectorStore(Protocol):
    def upsert(self, item: StoredItem) -> None:
        """Insert or update a stored item."""

    def list_items(self, category: str | None = None) -> list[StoredItem]:
        """Return stored items, optionally category-filtered."""

    def get_item(self, item_id: str) -> StoredItem | None:
        """Return a single item by id."""

    def delete_item(self, item_id: str) -> bool:
        """Delete an item by id, returning True when deleted."""

    def delete_all_items(self) -> int:
        """Delete all items, returning number of deleted rows."""

    def delete_category(self, category: str) -> int:
        """Delete all items for one category, returning number of deleted rows."""
