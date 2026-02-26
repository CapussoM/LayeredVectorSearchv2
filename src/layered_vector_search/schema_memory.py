"""Persistent schema memory to keep field names stable across extractions."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

JsonDict = dict[str, Any]


class SchemaMemory:
    def __init__(self, path: Path, similarity_threshold: float = 0.86) -> None:
        self.path = Path(path)
        self.similarity_threshold = similarity_threshold
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        raw = self.path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        if isinstance(loaded, dict):
            return loaded
        return {}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")

    def known_fields_by_category(self) -> dict[str, list[str]]:
        output: dict[str, list[str]] = {}
        for category, payload in self._data.items():
            fields = payload.get("known_fields", [])
            if isinstance(fields, list):
                output[category] = [str(field) for field in fields]
        return output

    def attribute_catalog_by_category(self) -> dict[str, list[str]]:
        """Return all discovered canonical attributes grouped by category."""
        return self.known_fields_by_category()

    def delete_category(self, category: str, *, persist: bool = True) -> bool:
        normalized_category = self.normalize_category(category)
        if normalized_category not in self._data:
            return False
        del self._data[normalized_category]
        if persist:
            self._save()
        return True

    def normalize_category(self, category: str) -> str:
        normalized = self._normalize_token(category)
        return normalized or "uncategorized"

    def canonicalize(
        self,
        category: str,
        attributes: JsonDict,
        *,
        persist: bool = True,
    ) -> tuple[str, JsonDict]:
        normalized_category = self.normalize_category(category)
        payload = self._data.setdefault(
            normalized_category, {"known_fields": [], "aliases": {}}
        )
        known_fields: list[str] = [
            str(field) for field in payload.setdefault("known_fields", [])
        ]
        aliases: dict[str, str] = {
            str(key): str(value) for key, value in payload.setdefault("aliases", {}).items()
        }

        canonical: JsonDict = {}
        for raw_key, value in attributes.items():
            alias = self._normalize_token(str(raw_key))
            if not alias:
                continue

            canonical_key = aliases.get(alias)
            if not canonical_key:
                canonical_key = self._best_match(alias, known_fields)
            if not canonical_key:
                canonical_key = alias
                if canonical_key not in known_fields:
                    known_fields.append(canonical_key)

            aliases[alias] = canonical_key
            canonical[canonical_key] = value

        payload["known_fields"] = sorted(set(known_fields))
        payload["aliases"] = aliases
        self._data[normalized_category] = payload

        if persist:
            self._save()

        return normalized_category, canonical

    @staticmethod
    def _normalize_token(token: str) -> str:
        token = token.strip().lower()
        token = token.replace("%", " percent ")
        token = token.replace("+", " plus ")
        token = re.sub(r"[^a-z0-9]+", "_", token)
        token = re.sub(r"_+", "_", token).strip("_")
        return token

    def _best_match(self, alias: str, known_fields: list[str]) -> str | None:
        if not known_fields:
            return None

        alias_initialism = self._initialism(alias)
        best_match: str | None = None
        best_score = 0.0

        for known_field in known_fields:
            if alias == known_field:
                return known_field

            known_initialism = self._initialism(known_field)
            if alias_initialism and alias_initialism == known_initialism:
                return known_field

            ratio = SequenceMatcher(a=alias, b=known_field).ratio()
            if ratio > best_score:
                best_score = ratio
                best_match = known_field

        if best_score >= self.similarity_threshold:
            return best_match
        return None

    @staticmethod
    def _initialism(field: str) -> str:
        pieces = [piece for piece in field.split("_") if piece]
        if not pieces:
            return ""
        if len(pieces) == 1:
            token = pieces[0]
            if len(token) <= 4:
                return token
            return token[0]
        return "".join(piece[0] for piece in pieces)
