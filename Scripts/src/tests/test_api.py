"""すべてのエンドポイントを呼び出す。"""

from __future__ import annotations

import io

CSV = "plan,charge,tenure\nA,10.5,1\nB,,24\nA,30.0,5\n"


def test_health_reports_a_loaded_checkpoint(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["n_parameters"] == 27_552_258
    assert body["checkpoint"].endswith(".ckpt")


def test_normalize_decodes_csv_and_nulls_blank_cells(client) -> None:
    response = client.post("/normalize", json={"csv": CSV})
    assert response.status_code == 200
    body = response.json()
    assert body["columns"] == ["plan", "charge", "tenure"]
    assert body["n_rows"] == 3
    assert body["rows"][1]["charge"] is None


def test_preprocess_marks_text_columns_as_categorical(client) -> None:
    rows = client.post("/normalize", json={"csv": CSV}).json()["rows"]
    response = client.post("/preprocess", json={"rows": rows})
    assert response.status_code == 200
    body = response.json()
    assert body["categorical_columns"] == ["plan"]
    assert body["missing_cells"] == 1
    assert body["dtypes"]["charge"].startswith("float")


def test_infer_returns_probabilities(client, demo_split) -> None:
    X_train, y_train, X_test = demo_split
    payload = {
        "train_rows": X_train.to_dict(orient="records"),
        "train_labels": [int(v) for v in y_train],
        "test_rows": X_test.to_dict(orient="records"),
        "n_estimators": 1,
    }
    response = client.post("/infer", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["classes"] == [0, 1]
    assert body["n_train"] == 60
    assert body["n_test"] == 10
    assert len(body["probabilities"]) == 10
    for row in body["probabilities"]:
        assert len(row) == 2
        assert abs(sum(row) - 1.0) < 1e-5


def test_infer_rejects_mismatched_labels(client, demo_split) -> None:
    X_train, y_train, X_test = demo_split
    payload = {
        "train_rows": X_train.to_dict(orient="records"),
        "train_labels": [int(v) for v in y_train][:-1],
        "test_rows": X_test.to_dict(orient="records"),
    }
    assert client.post("/infer", json=payload).status_code == 422


def test_infer_rejects_an_empty_query_set(client, demo_split) -> None:
    X_train, y_train, _ = demo_split
    payload = {
        "train_rows": X_train.to_dict(orient="records"),
        "train_labels": [int(v) for v in y_train],
        "test_rows": [],
    }
    assert client.post("/infer", json=payload).status_code == 422


def test_visualize_returns_a_png_with_size_headers(client) -> None:
    payload = {
        "points": [
            {"model": "TabICLv2", "n_train": 200, "roc_auc": 0.8415},
            {"model": "TabICLv2", "n_train": 1000, "roc_auc": 0.853},
            {"model": "HistGBDT", "n_train": 200, "roc_auc": 0.7764},
            {"model": "HistGBDT", "n_train": 1000, "roc_auc": 0.8053},
        ],
        "title": "smoke test",
    }
    response = client.post("/visualize", json=payload)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert int(response.headers["X-Width"]) > 0
    assert int(response.headers["X-Height"]) > 0
    assert response.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(io.BytesIO(response.content).getvalue()) > 1000
