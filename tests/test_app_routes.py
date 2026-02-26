from pathlib import Path

from app import create_app
from layered_vector_search.config import Settings


def _build_app(tmp_path: Path):
    settings = Settings.from_env(base_dir=tmp_path)
    return create_app(settings)


def test_navigation_pages_render(tmp_path):
    app = _build_app(tmp_path)
    client = app.test_client()

    for route in ["/", "/ingest", "/items", "/search", "/similarity", "/readme"]:
        response = client.get(route, follow_redirects=True)
        assert response.status_code == 200


def test_readme_page_shows_project_content(tmp_path):
    app = _build_app(tmp_path)
    client = app.test_client()

    response = client.get("/readme")
    assert response.status_code == 200
    assert b"Project README" in response.data
    assert b"LayeredVectorSearch" in response.data


def test_seed_similarity_and_delete_flow(tmp_path):
    app = _build_app(tmp_path)
    client = app.test_client()

    seed_response = client.post("/ingest/seed", follow_redirects=True)
    assert seed_response.status_code == 200

    service = app.config["SERVICE"]
    items = service.list_items()
    assert len(items) >= 4

    source = items[0]
    similarity_response = client.post(
        "/similarity",
        data={
            "item_id": source.item_id,
            "attribute_weights": '{"horsepower_hp": 3, "transmission": 2}',
        },
        follow_redirects=True,
    )
    assert similarity_response.status_code == 200
    assert b"Most Similar Items" in similarity_response.data
    assert b"applied attribute weights" in similarity_response.data

    delete_response = client.post(
        f"/items/{source.item_id}/delete",
        follow_redirects=True,
    )
    assert delete_response.status_code == 200
    assert service.get_item(source.item_id) is None


def test_similarity_page_rejects_invalid_weight_json(tmp_path):
    app = _build_app(tmp_path)
    client = app.test_client()
    client.post("/ingest/seed", follow_redirects=True)

    service = app.config["SERVICE"]
    source = service.list_items()[0]

    response = client.post(
        "/similarity",
        data={"item_id": source.item_id, "attribute_weights": "{bad json"},
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert b"Attribute weights must be valid JSON." in response.data


def test_delete_all_items_route(tmp_path):
    app = _build_app(tmp_path)
    client = app.test_client()
    client.post("/ingest/seed", follow_redirects=True)

    service = app.config["SERVICE"]
    assert len(service.list_items()) > 0

    response = client.post("/items/delete-all", follow_redirects=True)
    assert response.status_code == 200
    assert b"Deleted" in response.data or b"No items to delete." in response.data
    assert service.list_items() == []


def test_items_page_shows_attribute_catalog(tmp_path):
    app = _build_app(tmp_path)
    client = app.test_client()
    client.post("/ingest/seed", follow_redirects=True)

    response = client.get("/items")
    assert response.status_code == 200
    assert b"Category Management" in response.data
    assert b"Delete Category" in response.data


def test_delete_category_route(tmp_path):
    app = _build_app(tmp_path)
    client = app.test_client()
    client.post("/ingest/seed", follow_redirects=True)

    service = app.config["SERVICE"]
    assert len(service.list_items(category="vehicle")) > 0
    assert "vehicle" in service.category_attribute_catalog()

    response = client.post(
        "/items/delete-category",
        data={"category": "vehicle"},
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert b"Deleted category" in response.data
    assert service.list_items(category="vehicle") == []
    assert "vehicle" not in service.category_attribute_catalog()
