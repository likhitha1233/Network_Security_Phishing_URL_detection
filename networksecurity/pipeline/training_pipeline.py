import logging
import os

from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.model_trainer import ModelTrainer
from networksecurity.constant.training_pipeline import (
    ARTIFACT_DIR,
    DATA_FILE_PATH,
    PROJECT_ROOT,
    SPLIT_SEED,
    TEST_SIZE,
)
from networksecurity.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
    ModelTrainerArtifact,
)
from networksecurity.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelTrainerConfig,
    TrainingPipelineConfig,
)

logger = logging.getLogger(__name__)


class TrainingPipeline:
    def __init__(
        self,
        seed: int = SPLIT_SEED,
        fast: bool = False,
        source_file_path=None,
        drop_duplicates: bool = True,
        artifact_root: str = ARTIFACT_DIR,
    ):
        self.training_pipeline_config = TrainingPipelineConfig(
            seed=seed, fast=fast, artifact_root=artifact_root
        )
        self.source_file_path = source_file_path
        self.drop_duplicates = drop_duplicates

    def start_data_ingestion(self) -> DataIngestionArtifact:
        config = DataIngestionConfig(
            training_pipeline_config=self.training_pipeline_config,
            source_file_path=self.source_file_path,
            drop_duplicates=self.drop_duplicates,
        )
        artifact = DataIngestion(data_ingestion_config=config).initiate_data_ingestion()
        logger.info("Data ingestion artifact: %s", artifact)
        return artifact

    def start_data_validation(
        self, data_ingestion_artifact: DataIngestionArtifact
    ) -> DataValidationArtifact:
        config = DataValidationConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        artifact = DataValidation(
            data_ingestion_artifact=data_ingestion_artifact,
            data_validation_config=config,
        ).initiate_data_validation()
        logger.info("Data validation artifact: %s", artifact)
        return artifact

    def start_data_transformation(
        self, data_validation_artifact: DataValidationArtifact
    ) -> DataTransformationArtifact:
        config = DataTransformationConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        artifact = DataTransformation(
            data_validation_artifact=data_validation_artifact,
            data_transformation_config=config,
        ).initiate_data_transformation()
        logger.info("Data transformation artifact: %s", artifact)
        return artifact

    def start_model_trainer(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        dataset_info: dict,
    ) -> ModelTrainerArtifact:
        config = ModelTrainerConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        artifact = ModelTrainer(
            model_trainer_config=config,
            data_transformation_artifact=data_transformation_artifact,
            dataset_info=dataset_info,
        ).initiate_model_trainer()
        logger.info("Model trainer artifact: %s", artifact)
        return artifact

    def _dataset_source_label(self) -> str:
        source = self.source_file_path or str(DATA_FILE_PATH)
        try:
            return os.path.relpath(str(source), str(PROJECT_ROOT))
        except ValueError:
            return str(source)

    def run_pipeline(self) -> ModelTrainerArtifact:
        ingestion = self.start_data_ingestion()
        validation = self.start_data_validation(data_ingestion_artifact=ingestion)
        transformation = self.start_data_transformation(
            data_validation_artifact=validation
        )
        dataset_info = {
            "source": self._dataset_source_label(),
            "rows_total": ingestion.rows_total,
            "rows_after_dedup": ingestion.rows_after_dedup,
            "duplicate_rows_removed": ingestion.duplicate_rows_removed,
            "seed": self.training_pipeline_config.seed,
            "test_size": TEST_SIZE,
            "stratified": True,
            "fast_mode": self.training_pipeline_config.fast,
            "deduplicated_before_split": self.drop_duplicates,
        }
        return self.start_model_trainer(
            data_transformation_artifact=transformation, dataset_info=dataset_info
        )
