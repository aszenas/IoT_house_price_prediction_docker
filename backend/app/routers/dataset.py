from typing import Literal

from fastapi import APIRouter, Query

from ..schemas import (
    DatasetResponse,
    DatasetStatisticsResponse
)

from ..services.dataset_service import (
    get_dataset,
    get_dataset_statistics
)


router = APIRouter(
    prefix="/dataset",
    tags=["Dataset"]
)


@router.get(
    "",
    response_model=DatasetResponse
)
def dataset(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    split_type: Literal[
        "train", "validation", "test"
    ] | None = None,
    zipcode: str | None = Query(
        default=None,
        pattern=r"^[0-9]{5}$"
    )
):
    """Retrieve filtered and paginated property records."""

    return get_dataset(
        limit=limit,
        offset=offset,
        split_type=split_type,
        zipcode=zipcode
    )


@router.get(
    "/statistics",
    response_model=DatasetStatisticsResponse
)
def dataset_statistics():
    """Retrieve aggregated dataset statistics."""

    return get_dataset_statistics()