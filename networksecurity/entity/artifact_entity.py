from dataclasses import dataclass


@dataclass
class DataIngestionArtifact:
    trained_file_path: str
    test_file_path: str
    rows_total: int
    rows_after_dedup: int
    duplicate_rows_removed: int


@dataclass
class DataValidationArtifact:
    validation_status: bool
    valid_train_file_path: str
    valid_test_file_path: str
    drift_report_file_path: str


@dataclass
class DataTransformationArtifact:
    transformed_object_file_path: str
    transformed_train_file_path: str
    transformed_test_file_path: str


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: str
    preprocessor_file_path: str
    metrics_file_path: str
    best_model_name: str
    best_cv_f1: float
