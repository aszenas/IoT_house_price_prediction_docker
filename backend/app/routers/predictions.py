import logging

import psycopg
from fastapi import APIRouter, HTTPException, Query

from ..schemas import (
    PredictionRequest,
    PredictionResponse,
    PredictionHistoryItem,
    PredictionStatisticsResponse
)

from ..services.prediction_service import (
    create_prediction,
    get_predictions,
    get_prediction_statistics
)

logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Predictions"]
)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=201
)
def predict(payload: PredictionRequest):
    """Generate and save a house price prediction."""

    try:
        return create_prediction(payload)

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    except psycopg.OperationalError as exc:
        logger.exception("Database connection failed.")

        raise HTTPException(
            status_code=503,
            detail="Database unavailable."
        ) from exc

    except Exception as exc:
        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed."
        ) from exc


@router.get(
    "/predictions",
    response_model=list[PredictionHistoryItem]
)
def prediction_history(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0)
):
    """Retrieve previously saved predictions."""

    return get_predictions(limit, offset)


@router.get(
    "/predictions/statistics",
    response_model=PredictionStatisticsResponse
)
def prediction_statistics():
    """Retrieve aggregated prediction statistics."""

    return get_prediction_statistics()