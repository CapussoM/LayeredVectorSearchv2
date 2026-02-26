"""Application settings and environment-driven configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    base_dir: Path
    data_dir: Path
    uploads_dir: Path
    schema_memory_path: Path
    vector_db_path: Path
    llm_backend: str
    llm_model: str
    llm_base_url: str
    embedding_backend: str
    embedding_model: str
    embedding_dim: int
    ocr_backend: str
    ocr_min_text_chars: int

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> "Settings":
        resolved_base = base_dir or Path(os.getenv("LVS_BASE_DIR", Path.cwd())).resolve()
        data_dir = Path(os.getenv("LVS_DATA_DIR", resolved_base / "data")).resolve()
        uploads_dir = Path(os.getenv("LVS_UPLOADS_DIR", data_dir / "uploads")).resolve()
        schema_memory_path = Path(
            os.getenv("LVS_SCHEMA_MEMORY_PATH", data_dir / "schema_memory.json")
        ).resolve()
        vector_db_path = Path(
            os.getenv("LVS_VECTOR_DB_PATH", data_dir / "vector_store.db")
        ).resolve()

        settings = cls(
            base_dir=resolved_base,
            data_dir=data_dir,
            uploads_dir=uploads_dir,
            schema_memory_path=schema_memory_path,
            vector_db_path=vector_db_path,
            llm_backend=os.getenv("LVS_LLM_BACKEND", "rule"),
            llm_model=os.getenv("LVS_LLM_MODEL", "llama3.2:3b"),
            llm_base_url=os.getenv("LVS_LLM_BASE_URL", "http://localhost:11434"),
            embedding_backend=os.getenv("LVS_EMBEDDING_BACKEND", "hash"),
            embedding_model=os.getenv("LVS_EMBEDDING_MODEL", "nomic-embed-text"),
            embedding_dim=int(os.getenv("LVS_EMBEDDING_DIM", "256")),
            ocr_backend=os.getenv("LVS_OCR_BACKEND", "pypdf_tesseract"),
            ocr_min_text_chars=int(os.getenv("LVS_OCR_MIN_TEXT_CHARS", "80")),
        )
        settings.ensure_directories()
        return settings

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.schema_memory_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_db_path.parent.mkdir(parents=True, exist_ok=True)
