import logging
import os

import pandas as pd
from scipy.stats import ks_2samp

from networksecurity.constant.training_pipeline import DRIFT_THRESHOLD, SCHEMA_FILE_PATH
from networksecurity.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from networksecurity.entity.config_entity import DataValidationConfig
from networksecurity.utils.main_utils.utils import read_yaml_file, write_yaml_file

logger = logging.getLogger(__name__)


class DataValidation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig,
    ):
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_validation_config = data_validation_config
        self._schema_config = read_yaml_file(str(SCHEMA_FILE_PATH))

    @property
    def expected_columns(self):
        columns = []
        for entry in self._schema_config["columns"]:
            columns.extend(entry.keys())
        return columns

    @staticmethod
    def read_data(file_path) -> pd.DataFrame:
        return pd.read_csv(file_path)

    def validate_number_of_columns(self, dataframe: pd.DataFrame) -> bool:
        number_of_columns = len(self.expected_columns)
        logger.info(
            "Required number of columns: %d; dataframe has %d",
            number_of_columns,
            len(dataframe.columns),
        )
        return len(dataframe.columns) == number_of_columns

    def detect_dataset_drift(
        self, base_df: pd.DataFrame, current_df: pd.DataFrame, threshold: float = DRIFT_THRESHOLD
    ) -> bool:
        status = True
        report = {}
        for column in base_df.columns:
            result = ks_2samp(base_df[column], current_df[column])
            drift_found = bool(result.pvalue < threshold)
            if drift_found:
                status = False
            report[column] = {
                "p_value": float(result.pvalue),
                "drift_status": drift_found,
            }
        report_path = self.data_validation_config.drift_report_file_path
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        write_yaml_file(file_path=report_path, content=report, replace=True)
        logger.info("Dataset drift detected: %s", not status)
        return status

    def initiate_data_validation(self) -> DataValidationArtifact:
        train_dataframe = self.read_data(self.data_ingestion_artifact.trained_file_path)
        test_dataframe = self.read_data(self.data_ingestion_artifact.test_file_path)

        train_columns_ok = self.validate_number_of_columns(train_dataframe)
        test_columns_ok = self.validate_number_of_columns(test_dataframe)
        if not train_columns_ok or not test_columns_ok:
            raise ValueError(
                "Column validation failed: expected "
                f"{len(self.expected_columns)} columns; "
                f"train has {len(train_dataframe.columns)}, "
                f"test has {len(test_dataframe.columns)}"
            )

        drift_status = self.detect_dataset_drift(
            base_df=train_dataframe, current_df=test_dataframe
        )
        if not drift_status:
            logger.warning("Dataset drift found between train and test split")

        os.makedirs(self.data_validation_config.valid_data_dir, exist_ok=True)
        train_dataframe.to_csv(
            self.data_validation_config.valid_train_file_path, index=False, header=True
        )
        test_dataframe.to_csv(
            self.data_validation_config.valid_test_file_path, index=False, header=True
        )

        return DataValidationArtifact(
            validation_status=bool(train_columns_ok and test_columns_ok and drift_status),
            valid_train_file_path=self.data_validation_config.valid_train_file_path,
            valid_test_file_path=self.data_validation_config.valid_test_file_path,
            drift_report_file_path=self.data_validation_config.drift_report_file_path,
        )
