from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RootResponse(BaseModel):
    application: str
    version: str
    documentation: str
    backend_instance: str


class HealthResponse(BaseModel):
    status: str
    database: str
    model_artifacts: str
    version: str
    backend_instance: str


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    bedrooms: int = Field(ge=1, le=10)
    bathrooms: float = Field(gt=0, le=8)
    sqft_living: int = Field(gt=0, le=13540)
    sqft_lot: int = Field(gt=0, le=1651359)
    floors: float = Field(ge=1, le=3.5)
    waterfront: Literal[0, 1]
    view: int = Field(ge=0, le=4)
    condition: int = Field(ge=1, le=5)
    grade: int = Field(ge=1, le=13)
    yr_built: int = Field(ge=1900, le=2015)
    zipcode: str = Field(pattern=r"^[0-9]{5}$")


class PredictionResponse(BaseModel):
    inference_id: int
    predicted_price: float
    currency: str
    model_name: str
    model_version: str
    inference_time_ms: float
    backend_instance: str
    created_at: datetime


class PredictionHistoryItem(PredictionResponse):
    input_features: PredictionRequest