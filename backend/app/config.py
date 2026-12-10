import os
import socket
from pathlib import Path

from dotenv import load_dotenv


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

load_dotenv(PROJECT_ROOT / ".env")

# Application configuration
APP_NAME = "House Price Prediction API"
APP_VERSION = "1.0.0"

# Database configuration
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5433"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "house_price_db")
POSTGRES_USER = os.getenv("POSTGRES_USER", "house_price_user")

# Model artifacts
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

# Backend instance identification
BACKEND_INSTANCE = socket.gethostname()