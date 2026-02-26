#!/usr/bin/env python3
"""CLI workflow to test ingestion, storage, and similarity retrieval end-to-end."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from layered_vector_search import Settings, build_service
from layered_vector_search.sample_data import EXAMPLE_ITEMS


def _reset_local_state(settings: Settings) -> None:
    for path in [settings.vector_db_path, settings.schema_memory_path]:
        if path.exists():
            path.unlink()


def _item_to_dict(item) -> dict[str, object]:
    return {
        "item_id": item.item_id,
        "category": item.category,
        "title": item.title,
        "attributes": item.attributes,
        "description": item.description,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run end-to-end local test: ingest seed items, optionally ingest a new item, "
            "inspect storage, and run similarity retrieval."
        )
    )
    parser.add_argument(
        "--new-item",
        type=str,
        default="",
        help="Raw item text to ingest as a new item.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="Search query for similarity retrieval. Defaults to --new-item text.",
    )
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="Skip seeding the default example items.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete local vector DB and schema memory before running.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Max number of search results to print.",
    )
    args = parser.parse_args()

    settings = Settings.from_env(base_dir=ROOT)
    if args.reset:
        _reset_local_state(settings)

    service = build_service(settings)

    if not args.no_seed:
        print("Seeding example items...")
        for index, text in enumerate(EXAMPLE_ITEMS, start=1):
            item = service.ingest_text(text)
            print(
                f"  {index}. {item.title} | category={item.category} | "
                f"attributes={json.dumps(item.attributes, sort_keys=True)}"
            )

    if args.new_item:
        print("\nIngesting new item...")
        new_item = service.ingest_text(args.new_item)
        print(json.dumps(_item_to_dict(new_item), indent=2, sort_keys=True))

    stored_items = service.list_items()
    print(f"\nStored items count: {len(stored_items)}")
    for item in stored_items:
        print(
            f"- {item.title} | category={item.category} | "
            f"attributes={json.dumps(item.attributes, sort_keys=True)}"
        )

    query = args.query.strip() or args.new_item.strip()
    if query:
        print("\nRunning similarity retrieval...")
        context, results = service.search(query, limit=args.limit)
        print(
            "Query context:",
            json.dumps(
                {
                    "text": context.text,
                    "category": context.category,
                    "attributes": context.attributes,
                },
                indent=2,
                sort_keys=True,
            ),
        )
        print("Results:")
        for idx, result in enumerate(results, start=1):
            print(
                f"  {idx}. {result.item.title} [{result.item.category}] "
                f"total={result.total_score:.3f} "
                f"semantic={result.semantic_score:.3f} "
                f"attribute={result.attribute_score:.3f} "
                f"category={result.category_score:.3f}"
            )
            print(
                f"     attrs={json.dumps(result.item.attributes, sort_keys=True)}"
            )
    else:
        print("\nNo query supplied. Use --query or --new-item to run retrieval.")


if __name__ == "__main__":
    main()
