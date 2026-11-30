CREATE SCHEMA IF NOT EXISTS uplift;

CREATE TABLE IF NOT EXISTS uplift.raw_customers (
    customer_id BIGSERIAL PRIMARY KEY,
    feature_1 DOUBLE PRECISION,
    feature_2 DOUBLE PRECISION,
    feature_3 DOUBLE PRECISION,
    feature_4 DOUBLE PRECISION,
    feature_5 DOUBLE PRECISION,
    feature_6 DOUBLE PRECISION,
    feature_7 DOUBLE PRECISION,
    feature_8 DOUBLE PRECISION,
    feature_9 DOUBLE PRECISION,
    feature_10 DOUBLE PRECISION,
    feature_11 DOUBLE PRECISION,
    treatment INTEGER NOT NULL CHECK (treatment IN (0, 1)),
    visit INTEGER NOT NULL CHECK (visit IN (0, 1)),
    conversion INTEGER NOT NULL CHECK (conversion IN (0, 1)),
    source_file TEXT,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS uplift.feature_snapshots (
    snapshot_id BIGSERIAL PRIMARY KEY,
    customer_id BIGINT NOT NULL REFERENCES uplift.raw_customers(customer_id),
    feature_vector JSONB NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test')),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS uplift.model_runs (
    run_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    mlflow_run_id TEXT,
    trained_at TIMESTAMPTZ DEFAULT NOW(),
    train_rows BIGINT,
    validation_rows BIGINT,
    hyperparameters JSONB,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS uplift.predictions (
    prediction_id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES uplift.model_runs(run_id),
    customer_id BIGINT NOT NULL REFERENCES uplift.raw_customers(customer_id),
    predicted_uplift DOUBLE PRECISION NOT NULL,
    response_score DOUBLE PRECISION,
    recommended_action TEXT NOT NULL CHECK (recommended_action IN ('contact', 'do_not_contact')),
    policy_name TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS uplift.evaluation_results (
    result_id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES uplift.model_runs(run_id),
    metric_name TEXT NOT NULL,
    metric_value DOUBLE PRECISION NOT NULL,
    ci_lower DOUBLE PRECISION,
    ci_upper DOUBLE PRECISION,
    details JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS uplift.policy_results (
    policy_result_id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES uplift.model_runs(run_id),
    policy_name TEXT NOT NULL,
    budget NUMERIC NOT NULL,
    cost_per_contact NUMERIC NOT NULL,
    profit_per_conversion NUMERIC NOT NULL,
    customers_targeted INTEGER NOT NULL,
    expected_conversions NUMERIC NOT NULL,
    expected_incremental_conversions NUMERIC NOT NULL,
    expected_profit NUMERIC NOT NULL,
    expected_incremental_profit NUMERIC NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_predictions_run_uplift
ON uplift.predictions (run_id, predicted_uplift DESC);

CREATE INDEX IF NOT EXISTS idx_raw_treatment_conversion
ON uplift.raw_customers (treatment, conversion);