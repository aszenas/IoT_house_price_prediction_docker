import json
import pickle
from datetime import datetime, timezone

import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

from config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    RESULTS_DIR,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    TARGET,
    MODEL_CONFIGS,
    MODEL_VERSION
)

def load_datasets():
    """Load the prepared datasets."""

    train_df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv",
        dtype={"zipcode": str}
    )

    val_df = pd.read_csv(
        PROCESSED_DATA_DIR / "validation.csv",
        dtype={"zipcode": str}
    )

    test_df = pd.read_csv(
        PROCESSED_DATA_DIR / "test.csv",
        dtype={"zipcode": str}
    )

    print("Datasets loaded successfully.")
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")

    return train_df, val_df, test_df

def build_pipeline(alpha):
    """Create preprocessing and regression pipeline."""

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=alpha))
    ])

    return pipeline

def evaluate_model(model, X, y):
    """Calculate regression evaluation metrics."""

    predictions = model.predict(X)

    metrics = {
        "mae": float(mean_absolute_error(y, predictions)),
        "rmse": float(root_mean_squared_error(y, predictions)),
        "r2": float(r2_score(y, predictions))
    }

    return metrics, predictions


def train_models(train_df, val_df):
    """Train and compare the model configurations."""

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_val = val_df[FEATURES]
    y_val = val_df[TARGET]

    trained_models = {}
    results = []

    for model_name, params in MODEL_CONFIGS.items():

        print(f"\nTraining {model_name}...")
        print(f"Parameters: {params}")

        model = build_pipeline(**params)
        model.fit(X_train, y_train)

        trained_models[model_name] = model

        for split_type, X, y in [
            ("train", X_train, y_train),
            ("validation", X_val, y_val)
        ]:

            metrics, _ = evaluate_model(model, X, y)

            results.append({
                "model_name": model_name,
                "model_version": MODEL_VERSION,
                "alpha": params["alpha"],
                "split_type": split_type,
                **metrics
            })

            print(f"{split_type}: {metrics}")

    metrics_df = pd.DataFrame(results)

    validation_metrics = metrics_df[
        metrics_df["split_type"] == "validation"
    ]

    best_row = validation_metrics.loc[
        validation_metrics["mae"].idxmin()
    ]

    best_model_name = best_row["model_name"]
    best_model = trained_models[best_model_name]

    print(f"\nSelected model: {best_model_name}")
    print(f"Validation MAE: ${best_row['mae']:,.2f}")

    return best_model, best_model_name, metrics_df


def test_model(model, model_name, test_df, metrics_df):
    """Evaluate the selected model on the test dataset."""

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    test_metrics, predictions = evaluate_model(
        model,
        X_test,
        y_test
    )

    test_result = {
        "model_name": model_name,
        "model_version": MODEL_VERSION,
        "alpha": MODEL_CONFIGS[model_name]["alpha"],
        "split_type": "test",
        **test_metrics
    }

    metrics_df = pd.concat(
        [metrics_df, pd.DataFrame([test_result])],
        ignore_index=True
    )

    evaluations_df = pd.DataFrame({
        "sample_id": test_df["sample_id"],
        "model_name": model_name,
        "model_version": MODEL_VERSION,
        "actual_price": y_test,
        "predicted_price": predictions
    })

    evaluations_df["residual"] = (
        evaluations_df["actual_price"]
        - evaluations_df["predicted_price"]
    )

    print("\nFinal test results:")

    for name, value in test_metrics.items():
        print(f"{name.upper()}: {value:,.4f}")

    return metrics_df, evaluations_df


def save_artifacts(
    model,
    model_name,
    metrics_df,
    evaluations_df
):
    """Save model artifacts and evaluation results."""

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save the selected model pipeline
    with open(ARTIFACTS_DIR / "model.pkl", "wb") as file:
        pickle.dump(model, file)

    trained_at = datetime.now(timezone.utc).isoformat()

    # Save model metadata
    metadata = {
        "model_name": model_name,
        "model_version": MODEL_VERSION,
        "algorithm": "Ridge Regression",
        "hyperparameters": MODEL_CONFIGS[model_name],
        "features": FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET,
        "currency": "USD",
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__
    }

    with open(
        ARTIFACTS_DIR / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    # Mark the selected configuration
    metrics_df["is_selected"] = (
        metrics_df["model_name"] == model_name
    )

    metrics_df.to_csv(
        RESULTS_DIR / "model_metrics.csv",
        index=False
    )

    evaluations_df.to_csv(
        RESULTS_DIR / "model_evaluations.csv",
        index=False
    )

    print("\nModel and evaluation artifacts saved successfully.")


def main():

    train_df, val_df, test_df = load_datasets()

    best_model, best_model_name, metrics_df = train_models(
        train_df,
        val_df
    )

    metrics_df, evaluations_df = test_model(
        best_model,
        best_model_name,
        test_df,
        metrics_df
    )

    save_artifacts(
        best_model,
        best_model_name,
        metrics_df,
        evaluations_df
    )


if __name__ == "__main__":
    main()