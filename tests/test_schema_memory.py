from layered_vector_search.schema_memory import SchemaMemory


def test_schema_memory_reuses_canonical_fields(tmp_path):
    memory = SchemaMemory(tmp_path / "schema_memory.json")

    category_1, attrs_1 = memory.canonicalize(
        "Vehicle",
        {"Horse Power": "220 HP", "Year": 2020},
    )
    category_2, attrs_2 = memory.canonicalize(
        "vehicle",
        {"HP": "150", "year": 2018},
    )

    assert category_1 == "vehicle"
    assert category_2 == "vehicle"
    assert "horse_power" in attrs_1
    assert "horse_power" in attrs_2
    assert attrs_2["horse_power"] == "150"
