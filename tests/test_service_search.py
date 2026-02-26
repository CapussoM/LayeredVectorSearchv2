from pathlib import Path

from layered_vector_search.components.embedding import HashEmbeddingModel
from layered_vector_search.components.llm import RuleBasedStructuringLLM
from layered_vector_search.components.vector_store import SQLiteVectorStore
from layered_vector_search.schema_memory import SchemaMemory
from layered_vector_search.service import LayeredVectorSearchService


class NoopOCR:
    def extract_text(self, pdf_path: Path) -> str:
        raise NotImplementedError


def build_service(tmp_path):
    return LayeredVectorSearchService(
        ocr=NoopOCR(),
        llm=RuleBasedStructuringLLM(),
        embedding_model=HashEmbeddingModel(dimensions=256),
        vector_store=SQLiteVectorStore(tmp_path / "vectors.db"),
        schema_memory=SchemaMemory(tmp_path / "schema_memory.json"),
    )


def test_text_ingest_creates_description_and_attributes(tmp_path):
    service = build_service(tmp_path)
    item = service.ingest_text(
        "Mechanical Pencil – Green 2.5mm. The pencil has green body and weighs 12 grams."
    )

    assert item.title == "Mechanical Pencil"
    assert item.category == "stationery"
    assert item.description
    assert "diameter_mm" in item.attributes


def test_layered_search_prefers_matching_vehicle_variant(tmp_path):
    service = build_service(tmp_path)

    service.ingest_text(
        "Audi A3 – 2020 – 220 HP. The vehicle has automatic transmission and plate AB123CD."
    )
    service.ingest_text(
        "Audi A3 – 2018 – 150 HP. The car uses a manual gearbox and plate XY987ZT."
    )
    service.ingest_text(
        "Corded Electric Drill – 900W. The drill reaches 3000 rpm and uses 230 volt supply."
    )

    query, results = service.search("Audi A3 2020 220 HP automatic", limit=3)

    assert query.category == "vehicle"
    assert results
    best = results[0].item
    assert best.category == "vehicle"
    assert best.attributes.get("year") == 2020
    assert best.attributes.get("horsepower_hp") == 220


def test_delete_item_removes_it_from_store(tmp_path):
    service = build_service(tmp_path)
    created = service.ingest_text(
        "Audi A3 – 2020 – 220 HP. Automatic transmission and plate AB123CD."
    )

    assert service.get_item(created.item_id) is not None
    assert service.delete_item(created.item_id) is True
    assert service.get_item(created.item_id) is None
    assert service.delete_item(created.item_id) is False


def test_similarity_from_item_returns_other_items_only(tmp_path):
    service = build_service(tmp_path)

    source = service.ingest_text(
        "Audi A3 – 2020 – 220 HP. Automatic transmission and plate AB123CD."
    )
    other = service.ingest_text(
        "Audi A3 – 2018 – 150 HP. Manual transmission and plate XY987ZT."
    )

    source_item, _, results = service.similar_items(source.item_id, limit=5)

    assert source_item.item_id == source.item_id
    assert results
    assert all(result.item.item_id != source.item_id for result in results)
    assert any(result.item.item_id == other.item_id for result in results)


def test_similarity_from_item_accepts_attribute_weights(tmp_path):
    service = build_service(tmp_path)

    source = service.ingest_text(
        "Audi A3 – 2020 – 220 HP. Automatic transmission and plate AB123CD."
    )
    service.ingest_text(
        "Audi A3 – 2018 – 150 HP. Manual transmission and plate XY987ZT."
    )

    _, _, results = service.similar_items(
        source.item_id,
        limit=5,
        attribute_weights={"horsepower_hp": 3.0, "transmission": 0.5},
    )

    assert results


def test_delete_all_items_clears_store(tmp_path):
    service = build_service(tmp_path)
    service.ingest_text("Audi A3 – 2020 – 220 HP. Automatic transmission and plate AB123CD.")
    service.ingest_text("Corded Electric Drill – 900W. 3000 rpm and 230 volt supply.")

    deleted = service.delete_all_items()
    assert deleted >= 2
    assert service.list_items() == []


def test_new_type_discovers_attributes_and_builds_catalog(tmp_path):
    service = build_service(tmp_path)

    first = service.ingest_text(
        "Smartphone X. battery: 5000 mAh, screen size: 6.7 inch, color: black."
    )
    second = service.ingest_text(
        "Smartphone Y. battery 4500 mAh, refresh rate: 120 Hz, charging power: 65 W."
    )

    assert first.category == "smartphone"
    assert second.category == "smartphone"

    catalog = service.category_attribute_catalog()
    smartphone_fields = set(catalog.get("smartphone", []))

    assert "battery_mah" in smartphone_fields
    assert "screen_size_inch" in smartphone_fields
    assert "refresh_rate_hz" in smartphone_fields
    assert "charging_power_w" in smartphone_fields


def test_existing_type_is_enriched_with_new_attributes(tmp_path):
    service = build_service(tmp_path)

    service.ingest_text(
        "Audi A3 – 2020 – 220 HP. Automatic transmission and plate AB123CD."
    )
    service.ingest_text(
        "Audi A3 performance pack. Torque: 320 Nm. Manual transmission."
    )

    vehicle_fields = set(service.category_attribute_catalog().get("vehicle", []))
    assert "horsepower_hp" in vehicle_fields
    assert "torque_nm" in vehicle_fields


def test_phone_sentence_extracts_smartphone_specs(tmp_path):
    service = build_service(tmp_path)

    item = service.ingest_text(
        "telephone from nokia with 3GB of ram, 12MP for the rear camera and 2.5ghz cpu"
    )

    assert item.category == "smartphone"
    assert item.attributes.get("brand") == "nokia"
    assert item.attributes.get("ram_gb") == 3
    assert item.attributes.get("rear_camera_mp") == 12
    assert item.attributes.get("cpu_ghz") == 2.5


def test_delete_category_removes_items_and_schema_catalog(tmp_path):
    service = build_service(tmp_path)
    service.ingest_text(
        "Audi A3 – 2020 – 220 HP. Automatic transmission and plate AB123CD."
    )
    service.ingest_text(
        "Audi A3 performance pack. Torque: 320 Nm. Manual transmission."
    )
    service.ingest_text(
        "Corded Electric Drill – 900W. 3000 rpm and 230 volt supply."
    )

    deleted_rows, removed_schema = service.delete_category("vehicle")
    assert deleted_rows >= 2
    assert removed_schema is True
    assert service.list_items(category="vehicle") == []
    assert "vehicle" not in service.category_attribute_catalog()
