import logging

from fastapi import FastAPI, HTTPException
from .routers import predictions, dataset, models
from .schemas import RootResponse, HealthResponse
from .services.prediction_service import load_model

from .config import (
    APP_NAME,
    APP_VERSION,
    BACKEND_INSTANCE,
    MODEL_PATH,
    MODEL_METADATA_PATH
)

from .database import check_database_connection


logger = logging.getLogger(__name__)

app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "REST API for house price prediction, "
        "dataset analytics, model performance "
        "and prediction history."
    )
)

app.include_router(predictions.router)
app.include_router(dataset.router)
app.include_router(models.router)


@app.get(
    "/",
    tags=["System"],
    response_model=RootResponse
)
def root():
    """Return basic application information."""

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "documentation": "/docs",
        "backend_instance": BACKEND_INSTANCE
    }


@app.get(
    "/health",
    tags=["System"],
    response_model=HealthResponse
)
def health_check():
    """Check backend and database availability."""

    try:
        database_available = check_database_connection()

    except Exception:
        logger.exception("Database health check failed.")

        raise HTTPException(
            status_code=503,
            detail="Database connection unavailable."
        )

    model_files_available = (
        MODEL_PATH.is_file()
        and MODEL_METADATA_PATH.is_file()
    )

    if not database_available or not model_files_available:
        raise HTTPException(
            status_code=503,
            detail="Required application resources unavailable."
        )

    try:
        load_model()

    except Exception as exc:
        logger.exception("Model loading failed.")

        raise HTTPException(
            status_code=503,
            detail="Model unavailable."
        ) from exc

    return {
        "status": "healthy",
        "database": "connected",
        "model_artifacts": "available",
        "version": APP_VERSION,
        "backend_instance": BACKEND_INSTANCE
    }