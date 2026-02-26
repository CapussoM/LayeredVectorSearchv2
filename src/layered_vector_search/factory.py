"""Dependency factory for assembling a layered vector search service."""

from __future__ import annotations

from .components.embedding import HashEmbeddingModel, OllamaEmbeddingModel
from .components.llm import OllamaStructuringLLM, RuleBasedStructuringLLM
from .components.ocr import PypdfTesseractOCR
from .components.vector_store import SQLiteVectorStore
from .config import Settings
from .schema_memory import SchemaMemory
from .service import LayeredVectorSearchService


def build_service(settings: Settings | None = None) -> LayeredVectorSearchService:
    settings = settings or Settings.from_env()

    if settings.llm_backend == "ollama":
        llm = OllamaStructuringLLM(model=settings.llm_model, base_url=settings.llm_base_url)
    else:
        llm = RuleBasedStructuringLLM()

    if settings.embedding_backend == "ollama":
        embedding = OllamaEmbeddingModel(
            model=settings.embedding_model,
            base_url=settings.llm_base_url,
        )
    else:
        embedding = HashEmbeddingModel(dimensions=settings.embedding_dim)

    if settings.ocr_backend != "pypdf_tesseract":
        raise ValueError(f"Unsupported OCR backend: {settings.ocr_backend}")
    ocr = PypdfTesseractOCR(min_text_chars=settings.ocr_min_text_chars)

    store = SQLiteVectorStore(settings.vector_db_path)
    schema_memory = SchemaMemory(settings.schema_memory_path)

    return LayeredVectorSearchService(
        ocr=ocr,
        llm=llm,
        embedding_model=embedding,
        vector_store=store,
        schema_memory=schema_memory,
    )
