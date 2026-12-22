import json
import os

import numpy as np

from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.data_validation import DataValidation
from networksecurity.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    TrainingPipelineConfig,
)
from networksecurity.utils.ml_utils.metric.classification_metric import METRIC_NAMES


def test_transformation_shape(tmp_path):
    pipeline_config = TrainingPipelineConfig(artifact_root=str(tmp_path / "Artifacts"))
    ingestion = DataIngestion(
        DataIngestionConfig(pipeline_config, drop_duplicates=True)
    ).initiate_data_ingestion()
    validation = DataValidation(
        ingestion, DataValidationConfig(pipeline_config)
    ).initiate_data_validation()
    transformation = DataTransformation(
        validation, DataTransformationConfig(pipeline_config)
    ).initiate_data_transformation()

    train_arr = np.load(transformation.transformed_train_file_path)
    test_arr = np.load(transformation.transformed_test_file_path)

    assert train_arr.shape[1] == 31
    assert test_arr.shape[1] == 31
    assert train_arr.shape[0] + test_arr.shape[0] == ingestion.rows_after_dedup
    assert os.path.exists(transformation.transformed_object_file_path)


def test_trainer_cli_fast_writes_metrics_and_model(in_trained_project):
    metrics_path = in_trained_project / "reports" / "metrics.json"
    assert metrics_path.exists()
    with open(metrics_path, encoding="utf-8") as handle:
        metrics = json.load(handle)

    dataset = metrics["dataset"]
    assert dataset["rows_total"] == 500
    assert dataset["rows_after_dedup"] == (
        dataset["rows_total"] - dataset["duplicate_rows_removed"]
    )
    assert dataset["train_rows"] + dataset["test_rows"] == dataset["rows_after_dedup"]
    assert dataset["features"] == 30
    assert dataset["fast_mode"] is True
    assert dataset["source"].endswith("sample.csv")
    assert (
        metrics["model_selection"]["best_model"]
        in metrics["model_selection"]["candidates_cv_f1"]
    )

    for metric_name in METRIC_NAMES:
        payload = metrics["test_metrics"][metric_name]
        assert 0.0 <= payload["value"] <= 1.0
        assert payload["ci_low"] <= payload["value"] <= payload["ci_high"]
        assert payload["valid_resamples"] > 0
        baseline = metrics["majority_baseline"]["test_metrics"][metric_name]
        assert 0.0 <= baseline["value"] <= 1.0

    assert (in_trained_project / "final_model" / "model.joblib").exists()
    assert (in_trained_project / "final_model" / "preprocessor.joblib").exists()
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        assert metrics["mlflow"]["logged"] is False
