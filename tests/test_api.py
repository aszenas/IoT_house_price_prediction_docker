import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.database import get_connection


client = TestClient(app)


@pytest.fixture
def property_payload():
    """Return a valid property prediction request."""

    return {
        "bedrooms": 3,
        "bathrooms": 2.5,
        "sqft_living": 1800,
        "sqft_lot": 5000,
        "floors": 2,
        "waterfront": 0,
        "view": 0,
        "condition": 3,
        "grade": 8,
        "yr_built": 2005,
        "zipcode": "98115"
    }

def test_root():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["application"] == "House Price Prediction API"
    assert data["version"] == "1.0.0"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["database"] == "connected"
    assert data["model_artifacts"] == "available"

def test_prediction_creation_and_retrieval(property_payload):

    inference_id = None

    try:
        response = client.post(
            "/predict",
            json=property_payload
        )

        assert response.status_code == 201

        prediction = response.json()
        inference_id = prediction["inference_id"]

        assert prediction["predicted_price"] > 0
        assert prediction["currency"] == "USD"
        assert prediction["model_name"] == "ridge_a"
        assert prediction["model_version"] == "1.0.0"
        assert prediction["inference_time_ms"] >= 0

        history_response = client.get(
            "/predictions",
            params={"limit": 50}
        )

        assert history_response.status_code == 200

        records = history_response.json()

        saved_prediction = next(
            (
                record for record in records
                if record["inference_id"] == inference_id
            ),
            None
        )

        assert saved_prediction is not None

        assert (
            saved_prediction["predicted_price"]
            == prediction["predicted_price"]
        )

        assert (
            saved_prediction["input_features"]
            == property_payload
        )

    finally:
        if inference_id is not None:
            with get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        """
                        DELETE FROM inference_logs
                        WHERE inference_id = %s;
                        """,
                        (inference_id,)
                    )

@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("bedrooms", -3),
        ("bathrooms", 0),
        ("sqft_living", -100),
        ("grade", 20),
        ("zipcode", "invalid"),
        ("waterfront", 5)
    ]
)
def test_invalid_prediction(
    property_payload,
    field,
    invalid_value
):

    property_payload[field] = invalid_value

    response = client.post(
        "/predict",
        json=property_payload
    )

    assert response.status_code == 422

def test_prediction_statistics():

    response = client.get("/predictions/statistics")

    assert response.status_code == 200

    data = response.json()

    assert "summary" in data
    assert "by_backend" in data
    assert "daily_activity" in data

    assert data["summary"]["total_predictions"] >= 0

def test_dataset():

    response = client.get(
        "/dataset",
        params={"limit": 5, "offset": 0}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 21595
    assert len(data["records"]) == 5


def test_dataset_filtering():

    response = client.get(
        "/dataset",
        params={
            "limit": 10,
            "split_type": "train",
            "zipcode": "98115"
        }
    )

    assert response.status_code == 200

    records = response.json()["records"]

    assert len(records) > 0

    for record in records:
        assert record["split_type"] == "train"
        assert record["zipcode"] == "98115"


def test_dataset_statistics():

    response = client.get("/dataset/statistics")

    assert response.status_code == 200

    data = response.json()

    assert data["summary"]["total_records"] == 21595

    split_counts = {
        record["split_type"]: record["sample_count"]
        for record in data["by_split"]
    }

    assert split_counts == {
        "train": 15116,
        "validation": 3231,
        "test": 3248
    }

def test_models():

    response = client.get("/models")

    assert response.status_code == 200

    models = response.json()

    assert len(models) == 2

    selected = [
        model for model in models
        if model["is_selected"]
    ]

    assert len(selected) == 1
    assert selected[0]["model_name"] == "ridge_a"


def test_model_metrics():

    response = client.get("/models/metrics")

    assert response.status_code == 200
    assert len(response.json()) == 5


def test_model_test_metrics():

    response = client.get(
        "/models/metrics",
        params={"split_type": "test"}
    )

    assert response.status_code == 200

    records = response.json()

    assert len(records) == 1
    assert records[0]["model_name"] == "ridge_a"
    assert records[0]["split_type"] == "test"


def test_model_evaluations():

    response = client.get(
        "/models/evaluations",
        params={"limit": 10}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 3248
    assert len(data["records"]) == 10

    for record in data["records"]:

        assert record["split_type"] == "test"

        assert record["residual"] == pytest.approx(
            record["actual_price"]
            - record["predicted_price"]
        )