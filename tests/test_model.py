import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "artifacts"


def test_model_prediction():
    """Verify that the trained model can be loaded and used."""

    with open(ARTIFACTS_DIR / "model.pkl", "rb") as file:
        model = pickle.load(file)

    with open(
        ARTIFACTS_DIR / "model_metadata.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    property_data = pd.DataFrame([{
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
    }])

    prediction = model.predict(
        property_data[metadata["features"]]
    )

    assert prediction.shape == (1,)
    assert np.isfinite(prediction[0])
    assert prediction[0] > 0

    print(f"\nModel: {metadata['model_name']}")
    print(f"Version: {metadata['model_version']}")
    print(f"Predicted price: ${prediction[0]:,.2f}")