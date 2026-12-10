BEGIN;

-- =============================================
-- Property dataset
-- =============================================

CREATE TABLE IF NOT EXISTS property_dataset (
    sample_id INTEGER PRIMARY KEY,
    property_id BIGINT NOT NULL,
    sale_date DATE NOT NULL,
    price NUMERIC(12, 2) NOT NULL CHECK (price > 0),
    bedrooms SMALLINT NOT NULL CHECK (bedrooms BETWEEN 1 AND 10),
    bathrooms NUMERIC(4, 2) NOT NULL CHECK (bathrooms > 0),
    sqft_living INTEGER NOT NULL CHECK (sqft_living > 0),
    sqft_lot INTEGER NOT NULL CHECK (sqft_lot > 0),
    floors NUMERIC(3, 1) NOT NULL CHECK (floors > 0),
    waterfront BOOLEAN NOT NULL,
    view SMALLINT NOT NULL CHECK (view BETWEEN 0 AND 4),
    condition SMALLINT NOT NULL CHECK (condition BETWEEN 1 AND 5),
    grade SMALLINT NOT NULL CHECK (grade BETWEEN 1 AND 13),
    sqft_above INTEGER NOT NULL,
    sqft_basement INTEGER NOT NULL,
    yr_built SMALLINT NOT NULL,
    yr_renovated SMALLINT NOT NULL,
    zipcode VARCHAR(5) NOT NULL,
    lat DOUBLE PRECISION NOT NULL,
    long DOUBLE PRECISION NOT NULL,
    sqft_living15 INTEGER NOT NULL,
    sqft_lot15 INTEGER NOT NULL,
    split_type VARCHAR(10) NOT NULL
        CHECK (split_type IN ('train', 'validation', 'test'))
);


-- =============================================
-- Model configurations
-- =============================================

CREATE TABLE IF NOT EXISTS models (
    model_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_name VARCHAR(50) NOT NULL,
    model_version VARCHAR(20) NOT NULL,
    algorithm VARCHAR(100) NOT NULL,
    hyperparameters JSONB NOT NULL,
    features JSONB NOT NULL,
    is_selected BOOLEAN NOT NULL DEFAULT FALSE,
    trained_at TIMESTAMPTZ NOT NULL,

    UNIQUE (model_name, model_version)
);


-- =============================================
-- Model evaluation metrics
-- =============================================

CREATE TABLE IF NOT EXISTS model_metrics (
    metric_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id INTEGER NOT NULL REFERENCES models(model_id),
    split_type VARCHAR(10) NOT NULL
        CHECK (split_type IN ('train', 'validation', 'test')),
    mae DOUBLE PRECISION NOT NULL CHECK (mae >= 0),
    rmse DOUBLE PRECISION NOT NULL CHECK (rmse >= 0),
    r2 DOUBLE PRECISION NOT NULL CHECK (r2 <= 1),

    UNIQUE (model_id, split_type)
);


-- =============================================
-- Individual model evaluation results
-- =============================================

CREATE TABLE IF NOT EXISTS model_evaluations (
    evaluation_id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id INTEGER NOT NULL REFERENCES models(model_id),
    sample_id INTEGER NOT NULL REFERENCES property_dataset(sample_id),
    predicted_price DOUBLE PRECISION NOT NULL,
    residual DOUBLE PRECISION NOT NULL,

    UNIQUE (model_id, sample_id)
);


-- =============================================
-- Online prediction logs
-- =============================================

CREATE TABLE IF NOT EXISTS inference_logs (
    inference_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_id INTEGER NOT NULL REFERENCES models(model_id),
    input_features JSONB NOT NULL,
    predicted_price NUMERIC(12, 2) NOT NULL,
    currency VARCHAR(3) NOT NULL DEFAULT 'USD',
    inference_time_ms DOUBLE PRECISION NOT NULL
        CHECK (inference_time_ms >= 0),
    backend_instance VARCHAR(100) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


-- =============================================
-- Indexes
-- =============================================

CREATE INDEX IF NOT EXISTS idx_dataset_property_id
    ON property_dataset(property_id);

CREATE INDEX IF NOT EXISTS idx_dataset_split_type
    ON property_dataset(split_type);

CREATE INDEX IF NOT EXISTS idx_dataset_zipcode
    ON property_dataset(zipcode);

CREATE INDEX IF NOT EXISTS idx_dataset_sale_date
    ON property_dataset(sale_date);

CREATE INDEX IF NOT EXISTS idx_evaluations_sample_id
    ON model_evaluations(sample_id);

CREATE INDEX IF NOT EXISTS idx_inference_model_id
    ON inference_logs(model_id);

CREATE INDEX IF NOT EXISTS idx_inference_created_at
    ON inference_logs(created_at DESC);

CREATE UNIQUE INDEX IF NOT EXISTS idx_selected_model_version
    ON models(model_version)
    WHERE is_selected = TRUE;

COMMIT;