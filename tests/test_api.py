from fastapi.testclient import TestClient

from app import app
from networksecurity.constant.training_pipeline import DATA_FILE_PATH, TARGET_COLUMN

client = TestClient(app)


def first_csv_row():
    row = __import__("pandas").read_csv(DATA_FILE_PATH).iloc[0]
    return [int(value) for value in row.drop(labels=[TARGET_COLUMN]).tolist()]


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_good_real_row(in_trained_project):
    row = first_csv_row()
    assert len(row) == 30
    response = client.post("/predict", json={"rows": [row]})
    assert response.status_code == 200
    body = response.json()
    assert len(body["labels"]) == 1
    assert body["labels"][0] in (0, 1)
    assert len(body["probabilities"]) == 1
    assert 0.0 <= body["probabilities"][0] <= 1.0


def test_predict_multiple_rows(in_trained_project):
    row = first_csv_row()
    response = client.post("/predict", json={"rows": [row, row]})
    assert response.status_code == 200
    body = response.json()
    assert len(body["labels"]) == 2
    assert len(body["probabilities"]) == 2


def test_predict_wrong_length_returns_422(in_trained_project):
    response = client.post("/predict", json={"rows": [[1, 0, 1]]})
    assert response.status_code == 422


def test_predict_bad_value_returns_422(in_trained_project):
    row = first_csv_row()
    row[0] = 2
    response = client.post("/predict", json={"rows": [row]})
    assert response.status_code == 422


def test_predict_empty_rows_returns_422(in_trained_project):
    response = client.post("/predict", json={"rows": []})
    assert response.status_code == 422


def test_predict_without_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    response = client.post("/predict", json={"rows": [first_csv_row()]})
    assert response.status_code == 503
    assert "No trained model found" in response.json()["detail"]
