"""Local SQLite-backed vector storage."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ..models import StoredItem


class SQLiteVectorStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path))
        connection.row_factory = sqlite3.Row
        return connection

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS items (
                    item_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    attributes_json TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_items_category ON items(category)"
            )
            connection.commit()

    def upsert(self, item: StoredItem) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO items (
                    item_id,
                    category,
                    title,
                    description,
                    attributes_json,
                    raw_text,
                    embedding_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    category = excluded.category,
                    title = excluded.title,
                    description = excluded.description,
                    attributes_json = excluded.attributes_json,
                    raw_text = excluded.raw_text,
                    embedding_json = excluded.embedding_json,
                    created_at = excluded.created_at
                """,
                (
                    item.item_id,
                    item.category,
                    item.title,
                    item.description,
                    json.dumps(item.attributes, sort_keys=True),
                    item.raw_text,
                    json.dumps(item.embedding),
                    item.created_at,
                ),
            )
            connection.commit()

    def list_items(self, category: str | None = None) -> list[StoredItem]:
        with self._connect() as connection:
            if category:
                rows = connection.execute(
                    "SELECT * FROM items WHERE category = ?",
                    (category,),
                ).fetchall()
            else:
                rows = connection.execute("SELECT * FROM items").fetchall()

        return [self._row_to_item(row) for row in rows]

    def get_item(self, item_id: str) -> StoredItem | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM items WHERE item_id = ?",
                (item_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_item(row)

    def delete_item(self, item_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM items WHERE item_id = ?",
                (item_id,),
            )
            connection.commit()
        return cursor.rowcount > 0

    def delete_all_items(self) -> int:
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM items")
            connection.commit()
        return int(cursor.rowcount)

    def delete_category(self, category: str) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM items WHERE category = ?",
                (category,),
            )
            connection.commit()
        return int(cursor.rowcount)

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> StoredItem:
        return StoredItem(
            item_id=str(row["item_id"]),
            category=str(row["category"]),
            title=str(row["title"]),
            description=str(row["description"]),
            attributes=json.loads(str(row["attributes_json"])),
            raw_text=str(row["raw_text"]),
            embedding=[float(v) for v in json.loads(str(row["embedding_json"]))],
            created_at=str(row["created_at"]),
        )
