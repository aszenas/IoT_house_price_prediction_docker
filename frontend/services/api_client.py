import os
import requests

BASE_URL = os.getenv(
    "BACKEND_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

def get_health():
    response = requests.get(f"{BASE_URL}/health", timeout=10)
    response.raise_for_status()
    return response.json()


def create_prediction(payload: dict):
    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload,
        timeout=20
    )
    response.raise_for_status()
    return response.json()


def get_predictions(limit: int = 50, offset: int = 0):
    response = requests.get(
        f"{BASE_URL}/predictions",
        params={"limit": limit, "offset": offset},
        timeout=10
    )
    response.raise_for_status()
    return response.json()


def get_prediction_statistics():
    response = requests.get(
        f"{BASE_URL}/predictions/statistics",
        timeout=10
    )
    response.raise_for_status()
    return response.json()


def get_dataset(limit: int = 50, offset: int = 0, split_type=None, zipcode=None):
    params = {"limit": limit, "offset": offset}

    if split_type:
        params["split_type"] = split_type
    if zipcode:
        params["zipcode"] = zipcode

    response = requests.get(
        f"{BASE_URL}/dataset",
        params=params,
        timeout=15
    )
    response.raise_for_status()
    return response.json()


def get_dataset_statistics():
    response = requests.get(
        f"{BASE_URL}/dataset/statistics",
        timeout=15
    )
    response.raise_for_status()
    return response.json()


def get_models():
    response = requests.get(f"{BASE_URL}/models", timeout=10)
    response.raise_for_status()
    return response.json()


def get_model_metrics(model_id=None, split_type=None):
    params = {}
    if model_id is not None:
        params["model_id"] = model_id
    if split_type is not None:
        params["split_type"] = split_type

    response = requests.get(
        f"{BASE_URL}/models/metrics",
        params=params,
        timeout=10
    )
    response.raise_for_status()
    return response.json()


def get_model_evaluations(limit=100, offset=0, model_id=None):
    params = {
        "limit": limit,
        "offset": offset
    }

    if model_id is not None:
        params["model_id"] = model_id

    response = requests.get(
        f"{BASE_URL}/models/evaluations",
        params=params,
        timeout=20
    )
    response.raise_for_status()
    return response.json()