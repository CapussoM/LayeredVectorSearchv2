"""Structured extraction and description generation backends."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence

import requests

from ..models import QueryContext, StructuredItem


class OllamaStructuringLLM:
    """Local LLM adapter using Ollama's generate endpoint."""

    PLACEHOLDER_CATEGORIES = {
        "",
        "category",
        "item",
        "object",
        "product",
        "unknown",
        "uncategorized",
        "snake_case_category",
        "snake_case_or_empty",
    }
    PLACEHOLDER_TITLES = {
        "",
        "title",
        "item",
        "untitled",
        "untitled_item",
        "short_item_title",
        "name",
    }
    PLACEHOLDER_ATTRIBUTE_KEYS = {
        "",
        "field",
        "field_name",
        "attribute",
        "attributes",
        "key",
        "value",
    }
    CATEGORY_ALIASES = {
        "phone": "smartphone",
        "telephone": "smartphone",
        "mobile": "smartphone",
        "cellphone": "smartphone",
        "cell_phone": "smartphone",
        "car": "vehicle",
        "automobile": "vehicle",
        "drill": "power_tool",
        "pencil": "stationery",
    }

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout_seconds: int = 120,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._fallback_llm = RuleBasedStructuringLLM()

    def structure_item(
        self,
        text: str,
        known_fields: Mapping[str, Sequence[str]] | None = None,
        category_hint: str | None = None,
    ) -> StructuredItem:
        fields_block = json.dumps(known_fields or {}, indent=2, sort_keys=True)
        hint = category_hint or ""
        prompt = (
            "Extract a single item from the text and return valid JSON only.\n"
            "JSON schema:\n"
            "{\n"
            '  "category": "<item category in snake_case>",\n'
            '  "title": "<short concrete item title>",\n'
            '  "attributes": {"attribute_name": "<attribute value>"}\n'
            "}\n"
            "Rules:\n"
            "- Reuse field names from known schema when semantically equivalent.\n"
            "- Keep fields concise and stable.\n"
            "- Include category explicitly.\n"
            "- Do not return placeholders like snake_case_category or short item title.\n"
            f"- Category hint: {hint or 'none'}\n"
            f"Known schema memory:\n{fields_block}\n\n"
            f"Text:\n{text}"
        )
        parsed = self._parse_json(self._generate(prompt, json_mode=True))
        fallback = self._fallback_llm.structure_item(
            text,
            known_fields=known_fields,
            category_hint=category_hint,
        )

        raw_category = str(parsed.get("category", "")).strip()
        category = self._resolve_category(
            raw_category,
            fallback=fallback.category,
            category_hint=category_hint,
        )
        raw_title = str(parsed.get("title", "")).strip()
        title = self._resolve_title(raw_title, fallback=fallback.title)
        llm_attributes = self._normalize_attributes(parsed.get("attributes"))
        attributes = dict(fallback.attributes)
        for key, value in llm_attributes.items():
            attributes.setdefault(key, value)
        self._fallback_llm._canonicalize_equivalent_attributes(attributes)

        return StructuredItem(
            category=category,
            title=title,
            attributes=attributes,
            source_text=text,
        )

    def structure_query(
        self,
        query_text: str,
        known_fields: Mapping[str, Sequence[str]] | None = None,
    ) -> QueryContext:
        fields_block = json.dumps(known_fields or {}, indent=2, sort_keys=True)
        prompt = (
            "Extract search intent and return valid JSON only.\n"
            "JSON schema:\n"
            "{\n"
            '  "category": "<snake_case_category_or_empty>",\n'
            '  "attributes": {"attribute_name": "<attribute value>"}\n'
            "}\n"
            "Rules:\n"
            "- Infer category only when explicit.\n"
            "- Use known field names where possible.\n"
            "- Do not return placeholders.\n"
            f"Known schema memory:\n{fields_block}\n\n"
            f"Query:\n{query_text}"
        )
        parsed = self._parse_json(self._generate(prompt, json_mode=True))
        fallback = self._fallback_llm.structure_query(
            query_text,
            known_fields=known_fields,
        )

        raw_category = str(parsed.get("category", "")).strip()
        category = self._resolve_category(raw_category, fallback=fallback.category)
        llm_attributes = self._normalize_attributes(parsed.get("attributes"))
        attributes = dict(fallback.attributes)
        for key, value in llm_attributes.items():
            attributes.setdefault(key, value)
        self._fallback_llm._canonicalize_equivalent_attributes(attributes)

        return QueryContext(text=query_text, category=category, attributes=attributes)

    def describe_item(self, item: StructuredItem) -> str:
        payload = json.dumps(
            {
                "category": item.category,
                "title": item.title,
                "attributes": item.canonical_attributes or item.attributes,
            },
            indent=2,
            sort_keys=True,
        )
        prompt = (
            "Write a concise description (2-4 sentences) of this object using factual values only.\n"
            f"Data:\n{payload}"
        )
        response = self._generate(prompt, json_mode=False)
        return response.strip()

    def _resolve_category(
        self,
        raw_category: str,
        *,
        fallback: str,
        category_hint: str | None = None,
    ) -> str:
        if category_hint:
            hinted = _snake_case(category_hint)
            return hinted or fallback or "uncategorized"

        candidate = _snake_case(raw_category) if raw_category else ""
        if self._is_placeholder_category(candidate):
            return fallback or "uncategorized"
        candidate = self._canonical_category_alias(candidate)
        return candidate or fallback or "uncategorized"

    def _canonical_category_alias(self, category: str) -> str:
        if not category:
            return category
        direct = self.CATEGORY_ALIASES.get(category)
        if direct:
            return direct

        singular = category[:-1] if category.endswith("s") else category
        alias = self.CATEGORY_ALIASES.get(singular)
        if alias:
            return alias

        if any(token in category for token in ("phone", "telephone", "mobile")):
            return "smartphone"
        return category

    def _resolve_title(self, raw_title: str, *, fallback: str) -> str:
        candidate = raw_title.strip()
        lowered = candidate.lower()
        normalized = _snake_case(candidate) if candidate else ""
        if not candidate or lowered in self.PLACEHOLDER_TITLES or normalized in self.PLACEHOLDER_TITLES:
            return fallback or "Untitled item"
        return candidate

    def _normalize_attributes(self, raw_attributes: Any) -> dict[str, Any]:
        if not isinstance(raw_attributes, dict):
            return {}

        normalized: dict[str, Any] = {}
        for raw_key, raw_value in raw_attributes.items():
            raw_key_text = str(raw_key).strip()
            if not raw_key_text:
                continue
            key = _snake_case(raw_key_text)
            if key == "uncategorized" or key in self.PLACEHOLDER_ATTRIBUTE_KEYS:
                continue
            if isinstance(raw_value, (dict, list, tuple, set)):
                continue
            if isinstance(raw_value, str):
                value = raw_value.strip()
                if not value:
                    continue
            else:
                value = raw_value
            normalized[key] = value
        return normalized

    def _is_placeholder_category(self, category: str) -> bool:
        if not category:
            return True
        if category in self.PLACEHOLDER_CATEGORIES:
            return True
        return "snake_case" in category

    def _generate(self, prompt: str, *, json_mode: bool) -> str:
        request_body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        if json_mode:
            request_body["format"] = "json"

        response = requests.post(
            f"{self.base_url}/api/generate",
            json=request_body,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload.get("response", "")).strip()

    def _parse_json(self, text: str) -> dict[str, Any]:
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        candidate = _extract_first_json_object(text)
        if not candidate:
            return {}
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
        return {}


class RuleBasedStructuringLLM:
    """Heuristic local fallback used for tests or no-LLM environments."""

    CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
        "vehicle": ("audi", "car", "license plate", "hp", "horsepower", "transmission"),
        "stationery": ("pencil", "lead diameter", "abs", "sketching"),
        "power_tool": ("drill", "rpm", "watt", "corded", "voltage"),
        "smartphone": (
            "smartphone",
            "phone",
            "telephone",
            "mobile",
            "android",
            "ios",
            "ram",
            "rear camera",
            "front camera",
            "cpu",
            "processor",
        ),
    }
    UNIT_SUFFIXES: dict[str, str] = {
        "hp": "hp",
        "horsepower": "hp",
        "w": "w",
        "watt": "w",
        "watts": "w",
        "kw": "kw",
        "v": "v",
        "volt": "v",
        "volts": "v",
        "mm": "mm",
        "cm": "cm",
        "m": "m",
        "g": "g",
        "gram": "g",
        "grams": "g",
        "kg": "kg",
        "kilogram": "kg",
        "kilograms": "kg",
        "rpm": "rpm",
        "nm": "nm",
        "mah": "mah",
        "mp": "mp",
        "megapixel": "mp",
        "megapixels": "mp",
        "gb": "gb",
        "mb": "mb",
        "tb": "tb",
        "hz": "hz",
        "khz": "khz",
        "mhz": "mhz",
        "ghz": "ghz",
        "inch": "inch",
        "in": "inch",
        "l": "l",
        "ml": "ml",
        "bar": "bar",
        "psi": "psi",
    }
    CATEGORY_STOPWORDS: set[str] = {
        "this",
        "that",
        "the",
        "a",
        "an",
        "new",
        "used",
        "im",
        "i",
        "trying",
        "want",
        "looking",
    }
    ATTRIBUTE_LABEL_STOPWORDS: set[str] = {
        "the",
        "a",
        "an",
        "of",
        "for",
        "with",
        "from",
        "to",
        "and",
        "or",
        "is",
        "are",
        "has",
        "have",
        "its",
        "this",
        "that",
        "item",
        "model",
        "version",
    }

    def structure_item(
        self,
        text: str,
        known_fields: Mapping[str, Sequence[str]] | None = None,
        category_hint: str | None = None,
    ) -> StructuredItem:
        category = self._infer_category(text, category_hint)
        title = self._infer_title(text)
        category_fields = tuple((known_fields or {}).get(category, ()))
        attributes = self._extract_attributes(text, category_fields)

        return StructuredItem(
            category=category,
            title=title,
            attributes=attributes,
            source_text=text,
        )

    def structure_query(
        self,
        query_text: str,
        known_fields: Mapping[str, Sequence[str]] | None = None,
    ) -> QueryContext:
        category = self._infer_category(query_text, None)
        category_fields = tuple((known_fields or {}).get(category, ()))
        attributes = self._extract_attributes(query_text, category_fields)
        return QueryContext(text=query_text, category=category, attributes=attributes)

    def describe_item(self, item: StructuredItem) -> str:
        attributes = item.canonical_attributes or item.attributes
        if not attributes:
            return f"{item.title} is categorized as {item.category.replace('_', ' ')}."
        fields = ", ".join(f"{key}: {value}" for key, value in sorted(attributes.items()))
        return (
            f"{item.title} is a {item.category.replace('_', ' ')} item. "
            f"Key attributes include {fields}."
        )

    def _infer_category(self, text: str, category_hint: str | None) -> str:
        if category_hint:
            return _snake_case(category_hint)

        lowered = text.lower()
        for category, keywords in self.CATEGORY_KEYWORDS.items():
            if any(keyword in lowered for keyword in keywords):
                return category

        derived = self._derive_category_from_text(text)
        if derived:
            return derived
        return "uncategorized"

    def _infer_title(self, text: str) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return "Untitled item"

        first_line = lines[0]
        split = re.split(r"\s+[–-]\s+", first_line)
        if split and split[0].strip():
            return split[0].strip()

        sentence = re.split(r"[.!?]", first_line)[0]
        words = sentence.split()
        return " ".join(words[:8]) if words else "Untitled item"

    def _extract_attributes(
        self, text: str, known_fields: Sequence[str] | None = None
    ) -> dict[str, Any]:
        attributes: dict[str, Any] = {}
        lowered = text.lower()

        year = _first_match(r"\b(19\d{2}|20\d{2})\b", text)
        if year:
            attributes["year"] = int(year)

        horsepower = _first_match(r"(\d{2,4})\s*(?:hp|horsepower)\b", lowered)
        if horsepower:
            attributes["horsepower_hp"] = int(horsepower)

        power_kw = _first_match(r"(\d{1,4}(?:\.\d+)?)\s*(?:kw|kilowatt(?:s)?)\b", lowered)
        if power_kw:
            attributes["power_kw"] = float(power_kw)

        power_w = _first_match(r"(\d{2,5})\s*(?:w|watt(?:s)?)\b", lowered)
        if power_w:
            attributes["power_w"] = int(power_w)

        lead_mm = _first_match(r"(\d{1,2}(?:\.\d+)?)\s*mm\s*(?:lead|diameter|chuck)?", lowered)
        if lead_mm:
            attributes.setdefault("diameter_mm", float(lead_mm))

        length_mm = _first_match(r"(\d{2,4}(?:\.\d+)?)\s*millimeter", lowered)
        if length_mm:
            attributes["length_mm"] = float(length_mm)

        weight_kg = _first_match(r"(\d{1,3}(?:\.\d+)?)\s*kilogram", lowered)
        if weight_kg:
            attributes["weight_kg"] = float(weight_kg)

        weight_g = _first_match(r"(\d{1,4}(?:\.\d+)?)\s*gram", lowered)
        if weight_g and "weight_kg" not in attributes:
            attributes["weight_g"] = float(weight_g)

        rpm = _first_match(r"(\d{3,6})\s*(?:rpm|revolutions per minute)", lowered)
        if rpm:
            attributes["max_rpm"] = int(rpm)

        voltage = _first_match(r"(\d{2,4})\s*volt", lowered)
        if voltage:
            attributes["voltage_v"] = int(voltage)

        transmission = _first_match(r"\b(automatic|manual)\b", lowered)
        if transmission:
            attributes["transmission"] = transmission

        ram_gb = _first_match(r"\b(\d+(?:\.\d+)?)\s*gb\s*(?:of\s*)?ram\b", lowered)
        if not ram_gb:
            ram_gb = _first_match(r"\bram(?:\s+memory)?\s*(?:of|:)?\s*(\d+(?:\.\d+)?)\s*gb\b", lowered)
        if ram_gb:
            attributes["ram_gb"] = self._to_number(ram_gb)

        rear_camera_mp = _first_match(
            r"\b(\d+(?:\.\d+)?)\s*mp(?:ix(?:el)?s?)?\s*(?:for\s+the\s+)?(?:rear|back)\s*camera\b",
            lowered,
        )
        if not rear_camera_mp:
            rear_camera_mp = _first_match(
                r"\b(?:rear|back)\s*camera(?:\s*(?:of|:|-))?\s*(\d+(?:\.\d+)?)\s*mp(?:ix(?:el)?s?)?\b",
                lowered,
            )
        if rear_camera_mp:
            attributes["rear_camera_mp"] = self._to_number(rear_camera_mp)

        front_camera_mp = _first_match(
            r"\b(\d+(?:\.\d+)?)\s*mp(?:ix(?:el)?s?)?\s*(?:for\s+the\s+)?front\s*camera\b",
            lowered,
        )
        if not front_camera_mp:
            front_camera_mp = _first_match(
                r"\bfront\s*camera(?:\s*(?:of|:|-))?\s*(\d+(?:\.\d+)?)\s*mp(?:ix(?:el)?s?)?\b",
                lowered,
            )
        if front_camera_mp:
            attributes["front_camera_mp"] = self._to_number(front_camera_mp)

        camera_mp = _first_match(
            r"\b(\d+(?:\.\d+)?)\s*mp(?:ix(?:el)?s?)?\s*camera\b",
            lowered,
        )
        if camera_mp and "rear_camera_mp" not in attributes and "front_camera_mp" not in attributes:
            attributes["camera_mp"] = self._to_number(camera_mp)

        cpu_ghz = _first_match(r"\b(\d+(?:\.\d+)?)\s*ghz\s*(?:cpu|processor)\b", lowered)
        if not cpu_ghz:
            cpu_ghz = _first_match(
                r"\b(?:cpu|processor)(?:\s*(?:clock|speed|frequency))?\s*(?:of|:|-)?\s*(\d+(?:\.\d+)?)\s*ghz\b",
                lowered,
            )
        if cpu_ghz:
            attributes["cpu_ghz"] = self._to_number(cpu_ghz)

        material = _first_match(r"\b(abs|aluminum|steel|plastic)\b", lowered)
        if material:
            attributes["material"] = material.upper() if material == "abs" else material

        color = _first_match(
            r"\b(green|blue|red|black|white|silver|gray|grey|yellow|orange)\b",
            lowered,
        )
        if color:
            attributes["color"] = color

        license_plate = _first_match(r"\b([A-Z]{2}\d{3}[A-Z]{2})\b", text)
        if license_plate:
            attributes["license_plate"] = license_plate

        brand = _first_match(
            r"\b(?:brand|manufacturer|maker)\s*(?::|=)?\s*([a-z][a-z0-9-]{1,30})\b",
            lowered,
        )
        if not brand:
            brand = _first_match(
                r"\b(?:smartphone|phone|telephone|mobile)\s+from\s+([a-z][a-z0-9-]{1,30})\b",
                lowered,
            )
        if brand:
            attributes["brand"] = brand

        # Generic key/value extraction helps unseen item types start from scratch.
        for key, value in self._extract_explicit_key_value_attributes(text).items():
            attributes.setdefault(key, value)

        # Generic numeric-unit extraction enriches existing categories with new fields.
        for key, value in self._extract_generic_numeric_unit_attributes(text).items():
            attributes.setdefault(key, value)

        # Normalize noisy alternatives when a more canonical field is present.
        self._canonicalize_equivalent_attributes(attributes)

        # Keep known-field names stable whenever a generic key is close to an existing field.
        if known_fields:
            attributes = self._align_with_known_fields(attributes, known_fields)

        return attributes

    def _derive_category_from_text(self, text: str) -> str:
        title = self._infer_title(text)
        tokens = [
            token
            for token in re.findall(r"[a-zA-Z]+", title.lower())
            if token not in self.CATEGORY_STOPWORDS
        ]
        if not tokens:
            return ""
        if len(tokens) >= 2 and len(tokens[1]) > 2:
            return _snake_case(f"{tokens[0]}_{tokens[1]}")
        return _snake_case(tokens[0])

    def _extract_explicit_key_value_attributes(self, text: str) -> dict[str, Any]:
        attributes: dict[str, Any] = {}
        pattern = re.compile(
            r"\b([A-Za-z][A-Za-z0-9 /_-]{1,40}?)\s*(?::|=|\bis\b|\bare\b|-)\s*([^,;\n]+)",
            flags=re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            raw_key = match.group(1).strip()
            raw_value = match.group(2).strip().strip(".")
            key = self._normalize_attribute_label(raw_key)
            if not key:
                continue
            key, value = self._coerce_attribute_value(key, raw_value)
            attributes[key] = value
        return attributes

    def _extract_generic_numeric_unit_attributes(self, text: str) -> dict[str, Any]:
        attributes: dict[str, Any] = {}
        prefix_pattern = re.compile(
            r"\b([A-Za-z][A-Za-z0-9]*(?:\s+[A-Za-z][A-Za-z0-9]*){0,2})\s+"
            r"(-?\d+(?:\.\d+)?)\s*"
            r"(hp|horsepower|kw|w|watt|watts|v|volt|volts|mm|cm|m|kg|g|"
            r"rpm|nm|mah|mp|megapixel|megapixels|gb|mb|tb|hz|khz|mhz|ghz|"
            r"inch|in|l|ml|bar|psi)\b",
            flags=re.IGNORECASE,
        )
        suffix_pattern = re.compile(
            r"\b(-?\d+(?:\.\d+)?)\s*"
            r"(hp|horsepower|kw|w|watt|watts|v|volt|volts|mm|cm|m|kg|g|"
            r"rpm|nm|mah|mp|megapixel|megapixels|gb|mb|tb|hz|khz|mhz|ghz|"
            r"inch|in|l|ml|bar|psi)\s+"
            r"([A-Za-z][A-Za-z0-9]*(?:\s+[A-Za-z][A-Za-z0-9]*){0,2})\b",
            flags=re.IGNORECASE,
        )

        for match in prefix_pattern.finditer(text):
            raw_key = match.group(1).strip()
            number = match.group(2)
            unit = match.group(3).lower()
            self._add_generic_numeric_attribute(attributes, raw_key, number, unit)

        for match in suffix_pattern.finditer(text):
            number = match.group(1)
            unit = match.group(2).lower()
            raw_key = match.group(3).strip()
            self._add_generic_numeric_attribute(attributes, raw_key, number, unit)

        return attributes

    def _add_generic_numeric_attribute(
        self,
        attributes: dict[str, Any],
        raw_key: str,
        number: str,
        unit: str,
    ) -> None:
        raw_key_tokens = _snake_case(raw_key).split("_")
        if raw_key_tokens and raw_key_tokens[-1] in self.ATTRIBUTE_LABEL_STOPWORDS:
            return

        key = self._normalize_attribute_label(raw_key)
        if not key:
            return

        suffix = self.UNIT_SUFFIXES.get(unit)
        if not suffix:
            return

        if suffix == "mp" and key in {"rear", "front"}:
            key = f"{key}_camera"
        if suffix in {"hz", "khz", "mhz", "ghz"} and "camera" in key:
            return
        if suffix == "mp" and ("cpu" in key or "processor" in key):
            return

        composed_key = key if key.endswith(f"_{suffix}") else f"{key}_{suffix}"
        value = self._to_number(number)
        attributes[composed_key] = value

    def _canonicalize_equivalent_attributes(self, attributes: dict[str, Any]) -> None:
        if "ram_gb" in attributes and "ram" in attributes:
            del attributes["ram"]

        if "cpu_hz" in attributes and "cpu_ghz" not in attributes:
            value = self._parse_number(attributes["cpu_hz"])
            if value is not None:
                attributes["cpu_ghz"] = value / 1_000_000_000 if value > 20 else value
            del attributes["cpu_hz"]
        elif "cpu_hz" in attributes:
            del attributes["cpu_hz"]

        if "rear_mp" in attributes:
            if "rear_camera_mp" not in attributes:
                attributes["rear_camera_mp"] = attributes["rear_mp"]
            del attributes["rear_mp"]
        if "front_mp" in attributes:
            if "front_camera_mp" not in attributes:
                attributes["front_camera_mp"] = attributes["front_mp"]
            del attributes["front_mp"]

        if "ram" in attributes and "ram_gb" not in attributes:
            parsed = self._parse_number_with_unit(attributes["ram"], target_unit="gb")
            if parsed is not None:
                attributes["ram_gb"] = parsed

        if "camera_mp" not in attributes and "rear_camera_mp" in attributes:
            attributes["camera_mp"] = attributes["rear_camera_mp"]

    def _parse_number(self, value: Any) -> float | None:
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            match = re.search(r"-?\d+(?:\.\d+)?", value)
            if match:
                return float(match.group(0))
        return None

    def _parse_number_with_unit(self, value: Any, target_unit: str) -> int | float | None:
        if isinstance(value, (int, float)):
            return int(value) if float(value).is_integer() else float(value)
        if not isinstance(value, str):
            return None
        match = re.search(r"(-?\d+(?:\.\d+)?)\s*([A-Za-z]+)?", value.strip())
        if not match:
            return None
        number = float(match.group(1))
        unit = (match.group(2) or "").lower()
        suffix = self.UNIT_SUFFIXES.get(unit, unit)
        if target_unit == "gb":
            if suffix in {"gb", ""}:
                return int(number) if number.is_integer() else number
            if suffix == "mb":
                converted = number / 1024
                return int(converted) if converted.is_integer() else converted
            if suffix == "tb":
                converted = number * 1024
                return int(converted) if converted.is_integer() else converted
        return None

    def _align_with_known_fields(
        self, attributes: dict[str, Any], known_fields: Sequence[str]
    ) -> dict[str, Any]:
        if not known_fields:
            return attributes

        aligned: dict[str, Any] = {}
        for key, value in attributes.items():
            candidate = key
            best_match = None
            best_ratio = 0.0
            for known_field in known_fields:
                ratio = SequenceMatcher(a=candidate, b=known_field).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_match = known_field
            if best_match and best_ratio >= 0.90:
                candidate = best_match
            aligned[candidate] = value
        return aligned

    def _normalize_attribute_label(self, label: str) -> str:
        label = _snake_case(label)
        if not label:
            return ""
        tokens = [
            token
            for token in label.split("_")
            if token
            and token not in self.ATTRIBUTE_LABEL_STOPWORDS
            and not any(char.isdigit() for char in token)
        ]
        if not tokens:
            return ""
        if len(tokens) > 3:
            tokens = tokens[-3:]
        return "_".join(tokens)

    def _coerce_attribute_value(self, key: str, raw_value: str) -> tuple[str, Any]:
        value_text = raw_value.strip()
        numeric_with_unit = re.match(
            r"^(-?\d+(?:\.\d+)?)\s*([A-Za-z%]+)\b",
            value_text,
            flags=re.IGNORECASE,
        )
        if numeric_with_unit:
            number = numeric_with_unit.group(1)
            unit = numeric_with_unit.group(2).lower()
            suffix = self.UNIT_SUFFIXES.get(unit)
            if suffix:
                key = key if key.endswith(f"_{suffix}") else f"{key}_{suffix}"
            return key, self._to_number(number)

        numeric_only = re.match(r"^-?\d+(?:\.\d+)?$", value_text)
        if numeric_only:
            return key, self._to_number(value_text)

        return key, value_text

    @staticmethod
    def _to_number(value: str) -> int | float:
        if "." in value:
            return float(value)
        return int(value)


def _extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for index, char in enumerate(text[start:], start=start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _first_match(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    return match.group(1)


def _snake_case(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_") or "uncategorized"
