from typing import Literal

from fastapi import APIRouter, Query

from ..schemas import (
    ModelRecord,
    ModelMetricRecord,
    ModelEvaluationsResponse
)

from ..services.model_service import (
    get_models,
    get_model_metrics,
    get_model_evaluations
)


router = APIRouter(
    prefix="/models",
    tags=["Models"]
)


@router.get(
    "",
    response_model=list[ModelRecord]
)
def models():
    """Retrieve available model configurations."""

    return get_models()


@router.get(
    "/metrics",
    response_model=list[ModelMetricRecord]
)
def model_metrics(
    model_id: int | None = Query(default=None, ge=1),
    split_type: Literal[
        "train", "validation", "test"
    ] | None = None
):
    """Retrieve model performance metrics."""

    return get_model_metrics(
        model_id=model_id,
        split_type=split_type
    )


@router.get(
    "/evaluations",
    response_model=ModelEvaluationsResponse
)
def model_evaluations(
    limit: int = Query(default=100, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
    model_id: int | None = Query(default=None, ge=1)
):
    """Retrieve individual model evaluation results."""

    return get_model_evaluations(
        limit=limit,
        offset=offset,
        model_id=model_id
    )