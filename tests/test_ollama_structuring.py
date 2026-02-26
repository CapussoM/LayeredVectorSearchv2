import json

from layered_vector_search.components.llm import OllamaStructuringLLM


def test_ollama_placeholder_category_and_title_fall_back_to_rules():
    llm = OllamaStructuringLLM(model="fake-model")
    llm._generate = lambda prompt, json_mode: json.dumps(  # type: ignore[method-assign]
        {
            "category": "snake_case_category",
            "title": "short item title",
            "attributes": {"ram": "3GB"},
        }
    )

    item = llm.structure_item(
        "telephone from nokia with 3GB of ram, 12MP for the rear camera and 2.5ghz cpu"
    )

    assert item.category == "smartphone"
    assert item.title != "short item title"
    assert item.attributes.get("ram_gb") == 3
    assert item.attributes.get("rear_camera_mp") == 12
    assert item.attributes.get("cpu_ghz") == 2.5


def test_ollama_category_aliases_phone_like_labels():
    llm = OllamaStructuringLLM(model="fake-model")
    llm._generate = lambda prompt, json_mode: json.dumps(  # type: ignore[method-assign]
        {
            "category": "telephones",
            "title": "Nokia phone",
            "attributes": {"ram": "3GB"},
        }
    )

    item = llm.structure_item("telephone from nokia with 3GB ram")

    assert item.category == "smartphone"
    assert item.attributes.get("ram_gb") == 3
