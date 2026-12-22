import logging
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from networksecurity.constant.training_pipeline import TARGET_COLUMN
from networksecurity.entity.artifact_entity import DataIngestionArtifact
from networksecurity.entity.config_entity import DataIngestionConfig

logger = logging.getLogger(__name__)


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        self.data_ingestion_config = data_ingestion_config

    def read_data(self) -> pd.DataFrame:
        source = self.data_ingestion_config.source_file_path
        if not os.path.exists(source):
            raise FileNotFoundError(f"Training data file not found: {source}")
        dataframe = pd.read_csv(source)
        if TARGET_COLUMN not in dataframe.columns:
            raise ValueError(f"Target column '{TARGET_COLUMN}' is missing from {source}")
        return dataframe

    def drop_duplicate_rows(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        if not self.data_ingestion_config.drop_duplicates:
            return dataframe.reset_index(drop=True)
        return dataframe.drop_duplicates().reset_index(drop=True)

    def export_data_into_feature_store(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        feature_store_path = self.data_ingestion_config.feature_store_file_path
        os.makedirs(os.path.dirname(feature_store_path), exist_ok=True)
        dataframe.to_csv(feature_store_path, index=False, header=True)
        return dataframe

    def split_data_as_train_test(self, dataframe: pd.DataFrame):
        train_set, test_set = train_test_split(
            dataframe,
            test_size=self.data_ingestion_config.test_size,
            random_state=self.data_ingestion_config.seed,
            stratify=dataframe[TARGET_COLUMN],
        )
        for file_path, subset in (
            (self.data_ingestion_config.training_file_path, train_set),
            (self.data_ingestion_config.testing_file_path, test_set),
        ):
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            subset.to_csv(file_path, index=False, header=True)
        return train_set, test_set

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        dataframe = self.read_data()
        rows_total = len(dataframe)
        dataframe = self.drop_duplicate_rows(dataframe)
        rows_after_dedup = len(dataframe)
        self.export_data_into_feature_store(dataframe)
        self.split_data_as_train_test(dataframe)
        logger.info(
            "Read %d rows, removed %d exact duplicate rows, kept %d rows",
            rows_total,
            rows_total - rows_after_dedup,
            rows_after_dedup,
        )
        return DataIngestionArtifact(
            trained_file_path=self.data_ingestion_config.training_file_path,
            test_file_path=self.data_ingestion_config.testing_file_path,
            rows_total=rows_total,
            rows_after_dedup=rows_after_dedup,
            duplicate_rows_removed=rows_total - rows_after_dedup,
        )
