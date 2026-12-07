import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app, get_service  # noqa: E402


@pytest.fixture()
def client(service):
    app.dependency_overrides[get_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_flow(client):
    assert client.get("/health").json()["model_available"] is False
    assert client.post("/predict", json={"book": {}}).status_code == 409
    r = client.post("/train", json={"model_name": "random_forest", "params": {"n_estimators": 15}})
    assert r.status_code == 200 and r.json()["metrics"]["r2"] > 0
    assert client.get("/health").json()["model_available"] is True
    p = client.post("/predict", json={"book": {"genre": "Botany", "condition": "fine", "pub_year": 1900}})
    assert p.status_code == 200 and p.json()["predicted_price"] > 0
    b = client.post("/predict/batch", json={"books": [{"genre": "Poetry"}, {"genre": "Art"}]})
    assert b.json()["count"] == 2
    assert client.get("/model/info").json()["status"] == "trained"


def test_errors(client):
    assert client.post("/train", json={"model_name": "bogus"}).status_code == 422
    client.post("/train", json={"params": {"n_estimators": 10}})
    assert client.post("/predict", json={"book": {"pages": -1}}).status_code == 422
    assert client.post("/predict", json={"book": {"genre": "Cars"}}).status_code == 422
