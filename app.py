"""Flask UI for ingesting, inspecting, deleting, and searching layered vectors."""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from layered_vector_search import Settings, build_service
from layered_vector_search.sample_data import EXAMPLE_ITEMS

RESULT_LIMIT = 10


def _normalize_field_name(field_name: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", field_name.strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized


def _parse_attribute_weights(raw_value: str) -> dict[str, float]:
    raw = raw_value.strip()
    if not raw:
        return {}

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Attribute weights must be valid JSON.") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Attribute weights must be a JSON object.")

    weights: dict[str, float] = {}
    for key, value in parsed.items():
        normalized_key = _normalize_field_name(str(key))
        if not normalized_key:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Weight for '{key}' must be numeric.") from exc
        if numeric < 0:
            raise ValueError(f"Weight for '{key}' must be >= 0.")
        weights[normalized_key] = numeric
    return weights


def create_app(settings: Settings | None = None) -> Flask:
    base_dir = Path(__file__).resolve().parent
    settings = settings or Settings.from_env(base_dir=base_dir)
    service = build_service(settings)

    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.getenv("LVS_SECRET_KEY", "dev-secret-key")
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
    app.config["SERVICE"] = service
    app.config["SETTINGS"] = settings

    def sorted_items():
        return sorted(service.list_items(), key=lambda item: item.created_at, reverse=True)

    def render_search(*, query: str = "", query_context=None, results=None) -> str:
        return render_template(
            "search.html",
            active_nav="search",
            query=query,
            query_context=query_context,
            results=results or [],
        )

    def render_similarity(
        *,
        selected_item_id: str = "",
        source_item=None,
        query_context=None,
        results=None,
        attribute_weights_raw: str = "",
        attribute_weights: dict[str, float] | None = None,
    ) -> str:
        return render_template(
            "similarity.html",
            active_nav="similarity",
            stored_items=sorted_items(),
            selected_item_id=selected_item_id,
            source_item=source_item,
            query_context=query_context,
            results=results or [],
            attribute_weights_raw=attribute_weights_raw,
            attribute_weights=attribute_weights or {},
        )

    @app.get("/")
    def index() -> str:
        return redirect(url_for("ingest_page"))

    @app.get("/ingest")
    def ingest_page() -> str:
        return render_template("ingest.html", active_nav="ingest")

    @app.get("/readme")
    def readme_page() -> str:
        readme_path = base_dir / "README.md"
        try:
            readme_text = readme_path.read_text(encoding="utf-8")
        except OSError as exc:
            flash(f"Unable to load README: {exc}", "error")
            readme_text = ""
        return render_template(
            "readme.html",
            active_nav="readme",
            readme_text=readme_text,
        )

    @app.post("/ingest/seed")
    def seed_examples() -> str:
        try:
            for example_text in EXAMPLE_ITEMS:
                service.ingest_text(example_text)
            flash(f"Seeded {len(EXAMPLE_ITEMS)} example items.", "success")
        except Exception as exc:  # noqa: BLE001 - app boundary
            flash(f"Seeding failed: {exc}", "error")
        return redirect(url_for("ingest_page"))

    @app.post("/ingest/text")
    def ingest_text() -> str:
        text = request.form.get("text_input", "").strip()
        category_hint = request.form.get("category_hint", "").strip() or None

        if not text:
            flash("Text input is required.", "error")
            return redirect(url_for("ingest_page"))

        try:
            item = service.ingest_text(text, category_hint=category_hint)
            flash(f"Ingested item '{item.title}' in category '{item.category}'.", "success")
        except Exception as exc:  # noqa: BLE001 - app boundary
            flash(f"Text ingestion failed: {exc}", "error")

        return redirect(url_for("items_page"))

    @app.post("/ingest/pdf")
    def ingest_pdf() -> str:
        uploaded_file = request.files.get("pdf_file")
        category_hint = request.form.get("category_hint_pdf", "").strip() or None

        if uploaded_file is None or uploaded_file.filename == "":
            flash("PDF upload is required.", "error")
            return redirect(url_for("ingest_page"))

        if not uploaded_file.filename.lower().endswith(".pdf"):
            flash("Only PDF files are supported.", "error")
            return redirect(url_for("ingest_page"))

        safe_name = secure_filename(uploaded_file.filename)
        destination = settings.uploads_dir / f"{uuid.uuid4().hex}_{safe_name}"
        uploaded_file.save(destination)

        try:
            item = service.ingest_pdf(destination, category_hint=category_hint)
            flash(f"Ingested PDF item '{item.title}' in category '{item.category}'.", "success")
        except Exception as exc:  # noqa: BLE001 - app boundary
            flash(f"PDF ingestion failed: {exc}", "error")

        return redirect(url_for("items_page"))

    @app.route("/search", methods=["GET", "POST"])
    def search_page() -> str:
        if request.method == "GET":
            return render_search()

        query = request.form.get("query", "").strip()
        if not query:
            flash("Search query is required.", "error")
            return redirect(url_for("search_page"))

        try:
            query_context, results = service.search(query, limit=RESULT_LIMIT)
        except Exception as exc:  # noqa: BLE001 - app boundary
            flash(f"Search failed: {exc}", "error")
            return redirect(url_for("search_page"))

        return render_search(query=query, query_context=query_context, results=results)

    @app.get("/items")
    def items_page() -> str:
        stored_items = sorted_items()
        attribute_catalog = service.category_attribute_catalog()
        category_counts: dict[str, int] = {}
        for item in stored_items:
            category_counts[item.category] = category_counts.get(item.category, 0) + 1
        category_list = sorted(set(category_counts) | set(attribute_catalog))

        return render_template(
            "items.html",
            active_nav="items",
            stored_items=stored_items,
            attribute_catalog=attribute_catalog,
            category_counts=category_counts,
            category_list=category_list,
        )

    @app.post("/items/<item_id>/delete")
    def delete_item(item_id: str) -> str:
        deleted = service.delete_item(item_id)
        if deleted:
            flash("Item deleted.", "success")
        else:
            flash("Item not found; nothing deleted.", "error")
        return redirect(url_for("items_page"))

    @app.post("/items/delete-category")
    def delete_category() -> str:
        category = request.form.get("category", "").strip()
        if not category:
            flash("Category is required.", "error")
            return redirect(url_for("items_page"))

        deleted_rows, removed_schema = service.delete_category(category)
        normalized = service.schema_memory.normalize_category(category)
        if deleted_rows > 0 or removed_schema:
            flash(
                f"Deleted category '{normalized}' "
                f"({deleted_rows} stored item(s) removed).",
                "success",
            )
        else:
            flash(f"Category '{normalized}' not found.", "error")
        return redirect(url_for("items_page"))

    @app.post("/items/delete-all")
    def delete_all_items() -> str:
        deleted_count = service.delete_all_items()
        if deleted_count > 0:
            flash(f"Deleted {deleted_count} items.", "success")
        else:
            flash("No items to delete.", "error")
        return redirect(url_for("items_page"))

    @app.route("/similarity", methods=["GET", "POST"])
    def similarity_page() -> str:
        selected_item_id = ""
        attribute_weights_raw = ""
        if request.method == "POST":
            selected_item_id = request.form.get("item_id", "").strip()
            attribute_weights_raw = request.form.get("attribute_weights", "").strip()
        else:
            selected_item_id = request.args.get("item_id", "").strip()
            attribute_weights_raw = request.args.get("attribute_weights", "").strip()

        if not selected_item_id:
            return render_similarity(attribute_weights_raw=attribute_weights_raw)

        try:
            attribute_weights = _parse_attribute_weights(attribute_weights_raw)
        except ValueError as exc:
            flash(str(exc), "error")
            return render_similarity(
                selected_item_id=selected_item_id,
                attribute_weights_raw=attribute_weights_raw,
            )

        try:
            source_item, query_context, results = service.similar_items(
                selected_item_id,
                limit=RESULT_LIMIT,
                attribute_weights=attribute_weights,
            )
        except Exception as exc:  # noqa: BLE001 - app boundary
            flash(f"Similarity retrieval failed: {exc}", "error")
            return render_similarity(
                selected_item_id=selected_item_id,
                attribute_weights_raw=attribute_weights_raw,
                attribute_weights=attribute_weights,
            )

        return render_similarity(
            selected_item_id=selected_item_id,
            source_item=source_item,
            query_context=query_context,
            results=results,
            attribute_weights_raw=attribute_weights_raw,
            attribute_weights=attribute_weights,
        )

    return app


if __name__ == "__main__":
    flask_app = create_app()
    flask_app.run(host="127.0.0.1", port=5000, debug=True)
