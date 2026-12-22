from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

PIPELINE_NAME = "NetworkSecurity"
TARGET_COLUMN = "Result"

DATA_FILE_PATH = PROJECT_ROOT / "Network_Data" / "phisingData.csv"
SCHEMA_FILE_PATH = PROJECT_ROOT / "data_schema" / "schema.yaml"

ARTIFACT_DIR = "Artifacts"
FINAL_MODEL_DIR = "final_model"
MODEL_FILE_NAME = "model.joblib"
PREPROCESSOR_FILE_NAME = "preprocessor.joblib"
REPORTS_DIR = "reports"
METRICS_FILE_NAME = "metrics.json"

TRAIN_FILE_NAME = "train.csv"
TEST_FILE_NAME = "test.csv"

TEST_SIZE = 0.2
SPLIT_SEED = 42

"""Data ingestion constants"""
DATA_INGESTION_DIR_NAME = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR = "feature_store"
DATA_INGESTION_INGESTED_DIR = "ingested"

"""Data validation constants"""
DATA_VALIDATION_DIR_NAME = "data_validation"
DATA_VALIDATION_VALID_DIR = "validated"
DATA_VALIDATION_DRIFT_REPORT_DIR = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_FILE_NAME = "report.yaml"
DRIFT_THRESHOLD = 0.05

"""Data transformation constants"""
DATA_TRANSFORMATION_DIR_NAME = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR = "transformed_object"
PREPROCESSING_OBJECT_FILE_NAME = "preprocessing.joblib"
DATA_TRANSFORMATION_IMPUTER_PARAMS = {
    "missing_values": float("nan"),
    "n_neighbors": 3,
    "weights": "uniform",
}

"""Model trainer constants"""
MODEL_TRAINER_DIR_NAME = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR = "trained_model"
CV_FOLDS = 3
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
