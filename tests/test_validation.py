import os

import pandas as pd
import pytest

from networksecurity.components.data_validation import DataValidation
from networksecurity.constant.training_pipeline import DATA_FILE_PATH
from networksecurity.entity.artifact_entity import DataIngestionArtifact
from networksecurity.entity.config_entity import DataValidationConfig, TrainingPipelineConfig


def make_validation():
    return DataValidation(data_ingestion_artifact=None, data_validation_config=None)


def test_schema_column_count_good(full_dataframe):
    validation = make_validation()
    assert validation.validate_number_of_columns(full_dataframe) is True
    assert len(validation.expected_columns) == 31


def test_schema_column_count_bad(full_dataframe):
    validation = make_validation()
    too_few = full_dataframe.drop(columns=["Result"])
    too_many = full_dataframe.assign(extra=1)
    assert validation.validate_number_of_columns(too_few) is False
    assert validation.validate_number_of_columns(too_many) is False


def test_drift_detection_returns_boolean_and_writes_report(tmp_path):
    config = DataValidationConfig(
        TrainingPipelineConfig(artifact_root=str(tmp_path / "Artifacts"))
    )
    validation = DataValidation(data_ingestion_artifact=None, data_validation_config=config)
    base = pd.DataFrame({"a": [1, 1, 1, 1, 1, 1, 1, 1], "Result": [1, 0, 1, 0, 1, 0, 1, 0]})
    current = pd.DataFrame({"a": [1, 1, 1, 1, 1, 1, 1, 1], "Result": [1, 0, 1, 0, 1, 0, 1, 0]})
    status = validation.detect_dataset_drift(base, current)
    assert status is True
    assert os.path.exists(config.drift_report_file_path)


def test_initiate_validation_raises_on_missing_columns(tmp_path):
    train = pd.read_csv(DATA_FILE_PATH).head(20)
    test = pd.read_csv(DATA_FILE_PATH).head(20)
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    train.to_csv(train_path, index=False)
    test.drop(columns=["Result"]).to_csv(test_path, index=False)

    ingestion_artifact = DataIngestionArtifact(
        trained_file_path=str(train_path),
        test_file_path=str(test_path),
        rows_total=20,
        rows_after_dedup=20,
        duplicate_rows_removed=0,
    )
    config = DataValidationConfig(
        TrainingPipelineConfig(artifact_root=str(tmp_path / "Artifacts"))
    )
    validation = DataValidation(ingestion_artifact, config)
    with pytest.raises(ValueError, match="Column validation failed"):
        validation.initiate_data_validation()
