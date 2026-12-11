import json
from pathlib import Path

import pandas as pd
from psycopg.types.json import Jsonb

from connection import get_connection


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "ml" / "results"

def load_seed_data():
    """Load datasets and model artifacts."""

    datasets = [
        pd.read_csv(
            PROCESSED_DATA_DIR / filename,
            dtype={"zipcode": str}
        )
        for filename in [
            "train.csv",
            "validation.csv",
            "test.csv"
        ]
    ]

    property_df = pd.concat(
        datasets,
        ignore_index=True
    )

    metrics_df = pd.read_csv(
        RESULTS_DIR / "model_metrics.csv"
    )

    evaluations_df = pd.read_csv(
        RESULTS_DIR / "model_evaluations.csv"
    )

    with open(
        ARTIFACTS_DIR / "model_metadata.json",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    print("Seed source files loaded successfully.")

    return (
        property_df,
        metrics_df,
        evaluations_df,
        metadata
    )

def seed_property_dataset(cursor, df):
    """Insert prepared property records."""

    df = df.rename(columns={
        "id": "property_id",
        "date": "sale_date"
    }).copy()

    df["sale_date"] = pd.to_datetime(
        df["sale_date"]
    ).dt.date

    df["waterfront"] = df["waterfront"].astype(bool)

    columns = [
        "sample_id",
        "property_id",
        "sale_date",
        "price",
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "floors",
        "waterfront",
        "view",
        "condition",
        "grade",
        "sqft_above",
        "sqft_basement",
        "yr_built",
        "yr_renovated",
        "zipcode",
        "lat",
        "long",
        "sqft_living15",
        "sqft_lot15",
        "split_type"
    ]

    records = list(
        df[columns].itertuples(
            index=False,
            name=None
        )
    )

    placeholders = ", ".join(["%s"] * len(columns))
    column_names = ", ".join(columns)

    query = f"""
        INSERT INTO property_dataset ({column_names})
        VALUES ({placeholders})
        ON CONFLICT (sample_id) DO NOTHING;
    """

    cursor.executemany(query, records)

    print(
        f"Property records processed: {len(records)}"
    )

def seed_models(cursor, metrics_df, metadata):
    """Insert model configurations."""

    model_configs = metrics_df[
        ["model_name", "model_version", "alpha"]
    ].drop_duplicates()

    query = """
        INSERT INTO models (
            model_name,
            model_version,
            algorithm,
            hyperparameters,
            features,
            is_selected,
            trained_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (model_name, model_version)
        DO NOTHING;
    """

    for row in model_configs.itertuples(index=False):

        is_selected = (
            row.model_name == metadata["model_name"]
            and row.model_version == metadata["model_version"]
        )

        cursor.execute(
            query,
            (
                row.model_name,
                row.model_version,
                metadata["algorithm"],
                Jsonb({"alpha": float(row.alpha)}),
                Jsonb(metadata["features"]),
                is_selected,
                metadata["trained_at"]
            )
        )

    print(f"Model configurations processed: {len(model_configs)}")


def get_model_ids(cursor):
    """Map model names and versions to database IDs."""

    cursor.execute("""
        SELECT
            model_id,
            model_name,
            model_version
        FROM models;
    """)

    return {
        (model_name, model_version): model_id
        for model_id, model_name, model_version
        in cursor.fetchall()
    }

def seed_model_metrics(cursor, df, model_ids):
    """Insert model performance metrics."""

    records = [
        (
            model_ids[(row.model_name, row.model_version)],
            row.split_type,
            float(row.mae),
            float(row.rmse),
            float(row.r2)
        )
        for row in df.itertuples(index=False)
    ]

    query = """
        INSERT INTO model_metrics (
            model_id,
            split_type,
            mae,
            rmse,
            r2
        )
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (model_id, split_type)
        DO NOTHING;
    """

    cursor.executemany(query, records)

    print(f"Model metrics processed: {len(records)}")


def seed_model_evaluations(cursor, df, model_ids):
    """Insert individual test predictions."""

    records = [
        (
            model_ids[(row.model_name, row.model_version)],
            int(row.sample_id),
            float(row.predicted_price),
            float(row.residual)
        )
        for row in df.itertuples(index=False)
    ]

    query = """
        INSERT INTO model_evaluations (
            model_id,
            sample_id,
            predicted_price,
            residual
        )
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (model_id, sample_id)
        DO NOTHING;
    """

    cursor.executemany(query, records)

    print(f"Model evaluations processed: {len(records)}")

def verify_seed_data(cursor, expected_counts):
    """Verify database record counts."""

    cursor.execute("""
        SELECT 'property_dataset', COUNT(*) FROM property_dataset
        UNION ALL
        SELECT 'models', COUNT(*) FROM models
        UNION ALL
        SELECT 'model_metrics', COUNT(*) FROM model_metrics
        UNION ALL
        SELECT 'model_evaluations', COUNT(*) FROM model_evaluations
        UNION ALL
        SELECT 'inference_logs', COUNT(*) FROM inference_logs;
    """)

    actual_counts = dict(cursor.fetchall())

    print("\nDatabase record counts:")

    for table, count in actual_counts.items():
        print(f" - {table}: {count}")

    for table, expected in expected_counts.items():

        actual = actual_counts[table]

        if actual != expected:
            raise ValueError(
                f"{table}: expected {expected}, got {actual}"
            )

    print("\nRecord count validation successful.")

def main():
    """Execute the database seeding pipeline."""

    (
        property_df,
        metrics_df,
        evaluations_df,
        metadata
    ) = load_seed_data()

    expected_counts = {
        "property_dataset": len(property_df),
        "models": len(
            metrics_df[
                ["model_name", "model_version"]
            ].drop_duplicates()
        ),
        "model_metrics": len(metrics_df),
        "model_evaluations": len(evaluations_df)
    }

    with get_connection() as conn:
        with conn.cursor() as cursor:

            seed_property_dataset(cursor, property_df)

            seed_models(cursor, metrics_df, metadata)

            model_ids = get_model_ids(cursor)

            seed_model_metrics(
                cursor,
                metrics_df,
                model_ids
            )

            seed_model_evaluations(
                cursor,
                evaluations_df,
                model_ids
            )

            verify_seed_data(cursor, expected_counts)

    print("\nDatabase seeding completed successfully.")


if __name__ == "__main__":
    main()