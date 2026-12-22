from datetime import datetime
import os

from networksecurity.constant import training_pipeline


class TrainingPipelineConfig:
    def __init__(
        self,
        timestamp=None,
        seed: int = training_pipeline.SPLIT_SEED,
        fast: bool = False,
        artifact_root: str = training_pipeline.ARTIFACT_DIR,
    ):
        if timestamp is None:
            timestamp = datetime.now()
        self.timestamp = timestamp.strftime("%m_%d_%Y_%H_%M_%S")
        self.pipeline_name = training_pipeline.PIPELINE_NAME
        self.artifact_dir = os.path.join(artifact_root, self.timestamp)
        self.model_dir = training_pipeline.FINAL_MODEL_DIR
        self.reports_dir = training_pipeline.REPORTS_DIR
        self.seed = seed
        self.fast = fast


class DataIngestionConfig:
    def __init__(
        self,
        training_pipeline_config: TrainingPipelineConfig,
        source_file_path=None,
        drop_duplicates: bool = True,
    ):
        self.data_ingestion_dir = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.DATA_INGESTION_DIR_NAME,
        )
        self.feature_store_file_path = os.path.join(
            self.data_ingestion_dir,
            training_pipeline.DATA_INGESTION_FEATURE_STORE_DIR,
            training_pipeline.DATA_FILE_PATH.name,
        )
        self.training_file_path = os.path.join(
            self.data_ingestion_dir,
            training_pipeline.DATA_INGESTION_INGESTED_DIR,
            training_pipeline.TRAIN_FILE_NAME,
        )
        self.testing_file_path = os.path.join(
            self.data_ingestion_dir,
            training_pipeline.DATA_INGESTION_INGESTED_DIR,
            training_pipeline.TEST_FILE_NAME,
        )
        if source_file_path is None:
            self.source_file_path = str(training_pipeline.DATA_FILE_PATH)
        else:
            self.source_file_path = str(source_file_path)
        self.test_size = training_pipeline.TEST_SIZE
        self.seed = training_pipeline_config.seed
        self.drop_duplicates = drop_duplicates


class DataValidationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.data_validation_dir = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.DATA_VALIDATION_DIR_NAME,
        )
        self.valid_data_dir = os.path.join(
            self.data_validation_dir,
            training_pipeline.DATA_VALIDATION_VALID_DIR,
        )
        self.valid_train_file_path = os.path.join(
            self.valid_data_dir, training_pipeline.TRAIN_FILE_NAME
        )
        self.valid_test_file_path = os.path.join(
            self.valid_data_dir, training_pipeline.TEST_FILE_NAME
        )
        self.drift_report_file_path = os.path.join(
            self.data_validation_dir,
            training_pipeline.DATA_VALIDATION_DRIFT_REPORT_DIR,
            training_pipeline.DATA_VALIDATION_DRIFT_REPORT_FILE_NAME,
        )


class DataTransformationConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.data_transformation_dir = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.DATA_TRANSFORMATION_DIR_NAME,
        )
        transformed_dir = os.path.join(
            self.data_transformation_dir,
            training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
        )
        self.transformed_train_file_path = os.path.join(
            transformed_dir, training_pipeline.TRAIN_FILE_NAME.replace(".csv", ".npy")
        )
        self.transformed_test_file_path = os.path.join(
            transformed_dir, training_pipeline.TEST_FILE_NAME.replace(".csv", ".npy")
        )
        self.transformed_object_file_path = os.path.join(
            self.data_transformation_dir,
            training_pipeline.DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR,
            training_pipeline.PREPROCESSING_OBJECT_FILE_NAME,
        )


class ModelTrainerConfig:
    def __init__(self, training_pipeline_config: TrainingPipelineConfig):
        self.model_trainer_dir = os.path.join(
            training_pipeline_config.artifact_dir,
            training_pipeline.MODEL_TRAINER_DIR_NAME,
        )
        self.trained_model_file_path = os.path.join(
            training_pipeline_config.model_dir, training_pipeline.MODEL_FILE_NAME
        )
        self.preprocessor_file_path = os.path.join(
            training_pipeline_config.model_dir, training_pipeline.PREPROCESSOR_FILE_NAME
        )
        self.metrics_file_path = os.path.join(
            training_pipeline_config.reports_dir, training_pipeline.METRICS_FILE_NAME
        )
        self.seed = training_pipeline_config.seed
        self.fast = training_pipeline_config.fast
