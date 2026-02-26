"""End-to-end ingestion and search orchestration."""

from __future__ import annotations

import uuid
from pathlib import Path

from .interfaces import EmbeddingModel, OCRExtractor, StructuringLLM, VectorStore
from .models import QueryContext, SearchResult, StoredItem, StructuredItem
from .schema_memory import SchemaMemory
from .search import LayeredSearchEngine


class LayeredVectorSearchService:
    def __init__(
        self,
        ocr: OCRExtractor,
        llm: StructuringLLM,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        schema_memory: SchemaMemory,
        search_engine: LayeredSearchEngine | None = None,
    ) -> None:
        self.ocr = ocr
        self.llm = llm
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.schema_memory = schema_memory
        self.search_engine = search_engine or LayeredSearchEngine()

    def ingest_pdf(self, pdf_path: Path, category_hint: str | None = None) -> StoredItem:
        raw_text = self.ocr.extract_text(Path(pdf_path))
        return self._ingest_text(raw_text, category_hint=category_hint)

    def ingest_text(self, text: str, category_hint: str | None = None) -> StoredItem:
        return self._ingest_text(text, category_hint=category_hint)

    def _ingest_text(self, text: str, category_hint: str | None = None) -> StoredItem:
        known_fields = self.schema_memory.known_fields_by_category()
        structured = self.llm.structure_item(
            text,
            known_fields=known_fields,
            category_hint=category_hint,
        )

        category, canonical_attributes = self.schema_memory.canonicalize(
            structured.category,
            structured.attributes,
            persist=True,
        )
        structured.category = category
        structured.canonical_attributes = canonical_attributes
        structured.description = self.llm.describe_item(structured)

        embedding_text = self._embedding_text(structured)
        vector = self.embedding_model.embed_texts([embedding_text])[0]

        item = StoredItem(
            item_id=str(uuid.uuid4()),
            category=structured.category,
            title=structured.title or "Untitled item",
            description=structured.description,
            attributes=structured.canonical_attributes,
            raw_text=text,
            embedding=vector,
        )
        self.vector_store.upsert(item)
        return item

    def search(self, query_text: str, limit: int = 5) -> tuple[QueryContext, list[SearchResult]]:
        known_fields = self.schema_memory.known_fields_by_category()
        raw_query = self.llm.structure_query(query_text, known_fields=known_fields)

        normalized_category = ""
        normalized_attributes: dict[str, object] = {}
        if raw_query.category:
            normalized_category = self.schema_memory.normalize_category(raw_query.category)
            _, normalized_attributes = self.schema_memory.canonicalize(
                normalized_category,
                raw_query.attributes,
                persist=False,
            )

        query_context = QueryContext(
            text=query_text,
            category=normalized_category,
            attributes=normalized_attributes,
        )

        query_vector = self.embedding_model.embed_texts([query_text])[0]

        if query_context.category:
            candidates = self.vector_store.list_items(category=query_context.category)
            if not candidates:
                candidates = self.vector_store.list_items()
        else:
            candidates = self.vector_store.list_items()

        results = self.search_engine.rank(query_context, query_vector, candidates, limit=limit)
        return query_context, results

    def list_items(self, category: str | None = None) -> list[StoredItem]:
        return self.vector_store.list_items(category=category)

    def get_item(self, item_id: str) -> StoredItem | None:
        return self.vector_store.get_item(item_id)

    def delete_item(self, item_id: str) -> bool:
        return self.vector_store.delete_item(item_id)

    def delete_all_items(self) -> int:
        return self.vector_store.delete_all_items()

    def category_attribute_catalog(self) -> dict[str, list[str]]:
        return self.schema_memory.attribute_catalog_by_category()

    def delete_category(self, category: str) -> tuple[int, bool]:
        normalized = self.schema_memory.normalize_category(category)
        deleted_rows = self.vector_store.delete_category(normalized)
        removed_schema = self.schema_memory.delete_category(normalized, persist=True)
        return deleted_rows, removed_schema

    def similar_items(
        self,
        item_id: str,
        limit: int = 10,
        attribute_weights: dict[str, float] | None = None,
    ) -> tuple[StoredItem, QueryContext, list[SearchResult]]:
        source_item = self.vector_store.get_item(item_id)
        if source_item is None:
            raise ValueError("Selected item was not found.")

        candidates = [
            item
            for item in self.vector_store.list_items()
            if item.item_id != source_item.item_id
        ]
        if not candidates:
            raise ValueError("Need at least two stored items to run similarity.")

        query_context = QueryContext(
            text=source_item.raw_text,
            category=source_item.category,
            attributes=source_item.attributes,
        )

        results = self.search_engine.rank(
            query_context,
            source_item.embedding,
            candidates,
            limit=limit,
            attribute_weights=attribute_weights,
        )
        return source_item, query_context, results

    @staticmethod
    def _embedding_text(item: StructuredItem) -> str:
        attributes = item.canonical_attributes or item.attributes
        attributes_blob = " ".join(f"{key} {value}" for key, value in sorted(attributes.items()))
        return (
            f"category {item.category}; "
            f"title {item.title}; "
            f"attributes {attributes_blob}; "
            f"description {item.description}"
        )
