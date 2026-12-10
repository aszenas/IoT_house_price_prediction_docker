import json
import math
import pickle
from functools import lru_cache
from time import perf_counter

import pandas as pd
from psycopg.types.json import Jsonb

from ..config import (
    MODEL_PATH,
    MODEL_METADATA_PATH,
    BACKEND_INSTANCE
)

from ..database import get_connection
from ..schemas import PredictionRequest


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the trained model pipeline."""

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    with open(
        MODEL_METADATA_PATH,
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    return model, metadata

def predict_price(payload: PredictionRequest):
    """Generate a house price prediction."""

    model, metadata = load_model()

    features = payload.model_dump()

    # Reject ZIP codes not seen during model training
    known_zipcodes = (
        model.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .categories_[0]
    )

    if features["zipcode"] not in known_zipcodes:
        raise ValueError("Unsupported ZIP code.")

    input_df = pd.DataFrame([features])
    input_df = input_df[metadata["features"]]

    start_time = perf_counter()

    prediction = float(model.predict(input_df)[0])

    inference_time_ms = (
        perf_counter() - start_time
    ) * 1000

    if not math.isfinite(prediction) or prediction <= 0:
        raise ValueError(
            "The model could not generate a valid price "
            "for the provided property characteristics."
        )

    return {
        "input_features": features,
        "predicted_price": round(prediction, 2),
        "currency": metadata["currency"],
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
        "inference_time_ms": round(inference_time_ms, 4)
    }

def save_prediction(result):
    """Store the prediction in the database."""

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute(
                """
                SELECT model_id
                FROM models
                WHERE model_name = %s
                  AND model_version = %s
                  AND is_selected = TRUE;
                """,
                (
                    result["model_name"],
                    result["model_version"]
                )
            )

            model_row = cursor.fetchone()

            if model_row is None:
                raise RuntimeError(
                    "Selected model not found in database."
                )

            cursor.execute(
                """
                INSERT INTO inference_logs (
                    model_id,
                    input_features,
                    predicted_price,
                    currency,
                    inference_time_ms,
                    backend_instance
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING inference_id, created_at;
                """,
                (
                    model_row["model_id"],
                    Jsonb(result["input_features"]),
                    result["predicted_price"],
                    result["currency"],
                    result["inference_time_ms"],
                    BACKEND_INSTANCE
                )
            )

            saved_row = cursor.fetchone()

    return {
        "inference_id": saved_row["inference_id"],
        "predicted_price": result["predicted_price"],
        "currency": result["currency"],
        "model_name": result["model_name"],
        "model_version": result["model_version"],
        "inference_time_ms": result["inference_time_ms"],
        "backend_instance": BACKEND_INSTANCE,
        "created_at": saved_row["created_at"]
    }


def create_prediction(payload: PredictionRequest):
    """Generate and persist a prediction."""

    result = predict_price(payload)

    return save_prediction(result)


def get_predictions(limit: int, offset: int):
    """Retrieve previous predictions."""

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute(
                """
                SELECT
                    i.inference_id,
                    i.input_features,
                    i.predicted_price,
                    i.currency,
                    i.inference_time_ms,
                    i.backend_instance,
                    i.created_at,
                    m.model_name,
                    m.model_version
                FROM inference_logs i
                JOIN models m
                    ON i.model_id = m.model_id
                ORDER BY i.created_at DESC,
                         i.inference_id DESC
                LIMIT %s OFFSET %s;
                """,
                (limit, offset)
            )

            return cursor.fetchall()


def get_prediction_statistics():
    """Retrieve aggregated prediction statistics."""

    with get_connection() as conn:
        with conn.cursor() as cursor:

            # Overall prediction statistics
            cursor.execute("""
                SELECT
                    COUNT(*) AS total_predictions,
                    COUNT(DISTINCT backend_instance)
                        AS backend_instances,
                    AVG(predicted_price)
                        AS average_predicted_price,
                    MIN(predicted_price)
                        AS min_predicted_price,
                    MAX(predicted_price)
                        AS max_predicted_price,
                    AVG(inference_time_ms)
                        AS average_inference_time_ms,
                    MIN(inference_time_ms)
                        AS min_inference_time_ms,
                    MAX(inference_time_ms)
                        AS max_inference_time_ms
                FROM inference_logs;
            """)

            summary = cursor.fetchone()

            # Predictions grouped by backend instance
            cursor.execute("""
                SELECT
                    backend_instance,
                    COUNT(*) AS prediction_count,
                    AVG(inference_time_ms)
                        AS average_inference_time_ms
                FROM inference_logs
                GROUP BY backend_instance
                ORDER BY prediction_count DESC;
            """)

            by_backend = cursor.fetchall()

            # Daily prediction activity (UTC)
            cursor.execute("""
                SELECT
                    (created_at AT TIME ZONE 'UTC')::date
                        AS date,
                    COUNT(*) AS prediction_count,
                    AVG(predicted_price)
                        AS average_predicted_price
                FROM inference_logs
                GROUP BY 1
                ORDER BY 1;
            """)

            daily_activity = cursor.fetchall()

    return {
        "summary": summary,
        "by_backend": by_backend,
        "daily_activity": daily_activity
    }