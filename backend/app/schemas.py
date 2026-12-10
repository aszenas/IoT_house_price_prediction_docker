from datetime import date, datetime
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

class PredictionStatisticsSummary(BaseModel):
    total_predictions: int
    backend_instances: int

    average_predicted_price: float | None
    min_predicted_price: float | None
    max_predicted_price: float | None

    average_inference_time_ms: float | None
    min_inference_time_ms: float | None
    max_inference_time_ms: float | None


class BackendStatistics(BaseModel):
    backend_instance: str
    prediction_count: int
    average_inference_time_ms: float


class DailyPredictionStatistics(BaseModel):
    date: date
    prediction_count: int
    average_predicted_price: float


class PredictionStatisticsResponse(BaseModel):
    summary: PredictionStatisticsSummary
    by_backend: list[BackendStatistics]
    daily_activity: list[DailyPredictionStatistics]

class PropertyRecord(BaseModel):
    sample_id: int
    property_id: int
    sale_date: date
    price: float
    bedrooms: int
    bathrooms: float
    sqft_living: int
    sqft_lot: int
    floors: float
    waterfront: bool
    view: int
    condition: int
    grade: int
    sqft_above: int
    sqft_basement: int
    yr_built: int
    yr_renovated: int
    zipcode: str
    lat: float
    long: float
    sqft_living15: int
    sqft_lot15: int
    split_type: str


class DatasetResponse(BaseModel):
    total: int
    limit: int
    offset: int
    records: list[PropertyRecord]

class DatasetSummary(BaseModel):
    total_records: int
    unique_properties: int
    unique_zipcodes: int
    average_price: float | None
    min_price: float | None
    max_price: float | None
    median_price: float | None
    average_living_area: float | None
    average_bedrooms: float | None
    average_bathrooms: float | None


class DatasetSplitStatistics(BaseModel):
    split_type: str
    sample_count: int
    average_price: float


class ZipcodeStatistics(BaseModel):
    zipcode: str
    sample_count: int
    average_price: float
    average_living_area: float


class BedroomStatistics(BaseModel):
    bedrooms: int
    sample_count: int
    average_price: float


class PriceDistributionItem(BaseModel):
    price_from: int
    sample_count: int


class DatasetStatisticsResponse(BaseModel):
    summary: DatasetSummary
    by_split: list[DatasetSplitStatistics]
    by_zipcode: list[ZipcodeStatistics]
    by_bedrooms: list[BedroomStatistics]
    price_distribution: list[PriceDistributionItem]

class ModelRecord(BaseModel):
    model_id: int
    model_name: str
    model_version: str
    algorithm: str
    hyperparameters: dict[str, float]
    features: list[str]
    is_selected: bool
    trained_at: datetime


class ModelMetricRecord(BaseModel):
    model_id: int
    model_name: str
    model_version: str
    is_selected: bool
    split_type: str
    mae: float
    rmse: float
    r2: float


class ModelEvaluationRecord(BaseModel):
    evaluation_id: int
    sample_id: int
    model_id: int
    model_name: str
    model_version: str
    split_type: str
    actual_price: float
    predicted_price: float
    residual: float


class ModelEvaluationsResponse(BaseModel):
    total: int
    limit: int
    offset: int
    records: list[ModelEvaluationRecord]