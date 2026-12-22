from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.model_trainer import ModelTrainer
from networksecurity.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from networksecurity.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    TrainingPipelineConfig,
)


class TrainingPipeline:
    def __init__(self):
        self.training_pipeline_config = TrainingPipelineConfig()

    def start_data_ingestion(self) -> DataIngestionArtifact:
        config = DataIngestionConfig(training_pipeline_config=self.training_pipeline_config)
        return DataIngestion(data_ingestion_config=config).initiate_data_ingestion()

    def start_data_validation(
        self, data_ingestion_artifact: DataIngestionArtifact
    ) -> DataValidationArtifact:
        config = DataValidationConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        return DataValidation(
            data_ingestion_artifact=data_ingestion_artifact,
            data_validation_config=config,
        ).initiate_data_validation()

    def start_data_transformation(
        self, data_validation_artifact: DataValidationArtifact
    ) -> DataTransformationArtifact:
        config = DataTransformationConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        return DataTransformation(
            data_validation_artifact=data_validation_artifact,
            data_transformation_config=config,
        ).initiate_data_transformation()

    def start_model_trainer(
        self, data_transformation_artifact: DataTransformationArtifact
    ) -> ModelTrainerArtifact:
        config = ModelTrainerConfig(
            training_pipeline_config=self.training_pipeline_config
        )
        return ModelTrainer(
            data_transformation_artifact=data_transformation_artifact,
            model_trainer_config=config,
        ).initiate_model_trainer()

    def run_pipeline(self) -> ModelTrainerArtifact:
        data_ingestion_artifact = self.start_data_ingestion()
        data_validation_artifact = self.start_data_validation(data_ingestion_artifact)
        data_transformation_artifact = self.start_data_transformation(
            data_validation_artifact
        )
        return self.start_model_trainer(data_transformation_artifact)
