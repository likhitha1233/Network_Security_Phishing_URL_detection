import json
import logging
import os
from typing import Dict, Optional

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from networksecurity.constant.training_pipeline import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CV_FOLDS,
)
from networksecurity.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from networksecurity.entity.config_entity import ModelTrainerConfig
from networksecurity.utils.main_utils.utils import (
    load_numpy_array_data,
    load_object,
    save_object,
)
from networksecurity.utils.ml_utils.metric.classification_metric import (
    METRIC_NAMES,
    bootstrap_confidence_intervals,
    compute_metrics,
)

logger = logging.getLogger(__name__)


def build_candidate_models(fast: bool = False, seed: int = BOOTSTRAP_SEED) -> Dict[str, object]:
    if fast:
        return {
            "Random Forest": RandomForestClassifier(n_estimators=10, random_state=seed),
            "Decision Tree": DecisionTreeClassifier(random_state=seed),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=10, random_state=seed
            ),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "AdaBoost": AdaBoostClassifier(n_estimators=10, random_state=seed, algorithm="SAMME"),
        }
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "AdaBoost": AdaBoostClassifier(random_state=seed, algorithm="SAMME"),
    }


def select_best_model(X_train, y_train, seed: int = BOOTSTRAP_SEED, fast: bool = False):
    """Choose the model with the best mean 3-fold CV F1 on the training split only."""
    candidates = build_candidate_models(fast=fast, seed=seed)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    cv_scores = {}
    for name, model in candidates.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
        cv_scores[name] = float(np.mean(scores))
    best_name = max(cv_scores, key=cv_scores.get)
    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)
    logger.info("Cross-validation F1 scores: %s; best model: %s", cv_scores, best_name)
    return best_name, best_model, cv_scores


def _metrics_with_ci(y_true, y_pred, y_proba, seed, n_resamples=BOOTSTRAP_RESAMPLES):
    values = compute_metrics(y_true, y_pred, y_proba)
    intervals = bootstrap_confidence_intervals(
        y_true, y_pred, y_proba, n_resamples=n_resamples, seed=seed
    )
    return {
        name: {
            "value": values[name],
            "ci_low": intervals[name]["ci_low"],
            "ci_high": intervals[name]["ci_high"],
            "valid_resamples": intervals[name]["valid_resamples"],
        }
        for name in METRIC_NAMES
    }


def evaluate_on_test(model, X_train, y_train, X_test, y_test, seed=BOOTSTRAP_SEED, n_resamples=BOOTSTRAP_RESAMPLES):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    test_metrics = _metrics_with_ci(
        y_test, y_pred, y_proba, seed=seed, n_resamples=n_resamples
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_proba = baseline.predict_proba(X_test)[:, 1]
    baseline_metrics = _metrics_with_ci(
        y_test, baseline_pred, baseline_proba, seed=seed, n_resamples=n_resamples
    )
    return {
        "test_metrics": test_metrics,
        "majority_baseline": {
            "strategy": "most_frequent",
            "train_majority_label": int(np.bincount(y_train.astype(int)).argmax()),
            "test_metrics": baseline_metrics,
        },
    }


class ModelTrainer:
    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig,
        data_transformation_artifact: DataTransformationArtifact,
        dataset_info: Optional[dict] = None,
    ):
        self.model_trainer_config = model_trainer_config
        self.data_transformation_artifact = data_transformation_artifact
        self.dataset_info = dataset_info or {}

    def log_to_mlflow(self, model_name, model, cv_scores, evaluation):
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not tracking_uri:
            return {"logged": False, "reason": "MLFLOW_TRACKING_URI is not set"}
        try:
            import mlflow
            import mlflow.sklearn
        except ImportError as exc:
            return {"logged": False, "reason": f"mlflow is not installed: {exc}"}
        try:
            mlflow.set_tracking_uri(tracking_uri)
            with mlflow.start_run():
                mlflow.log_param("model_name", model_name)
                mlflow.log_param("seed", self.model_trainer_config.seed)
                mlflow.log_param("fast", self.model_trainer_config.fast)
                for candidate, score in cv_scores.items():
                    mlflow.log_metric("cv_f1", float(score), step=None)
                for metric_name, payload in evaluation["test_metrics"].items():
                    mlflow.log_metric(f"test_{metric_name}", payload["value"])
                mlflow.sklearn.log_model(model, "model")
            return {"logged": True, "reason": None}
        except Exception as exc:
            logger.warning("MLflow logging failed: %s", exc)
            return {"logged": False, "reason": f"MLflow logging failed: {exc}"}

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        train_arr = load_numpy_array_data(
            self.data_transformation_artifact.transformed_train_file_path
        )
        test_arr = load_numpy_array_data(
            self.data_transformation_artifact.transformed_test_file_path
        )
        X_train, y_train = train_arr[:, :-1], train_arr[:, -1].astype(int)
        X_test, y_test = test_arr[:, :-1], test_arr[:, -1].astype(int)

        best_name, best_model, cv_scores = select_best_model(
            X_train,
            y_train,
            seed=self.model_trainer_config.seed,
            fast=self.model_trainer_config.fast,
        )
        evaluation = evaluate_on_test(
            best_model, X_train, y_train, X_test, y_test, seed=self.model_trainer_config.seed
        )

        preprocessor = load_object(
            self.data_transformation_artifact.transformed_object_file_path
        )
        save_object(self.model_trainer_config.preprocessor_file_path, preprocessor)
        save_object(self.model_trainer_config.trained_model_file_path, best_model)

        dataset_info = dict(self.dataset_info)
        dataset_info["train_rows"] = int(X_train.shape[0])
        dataset_info["test_rows"] = int(X_test.shape[0])
        dataset_info["features"] = int(X_train.shape[1])

        metrics_payload = {
            "dataset": dataset_info,
            "model_selection": {
                "method": f"{CV_FOLDS}-fold stratified cross-validated F1 on the training split",
                "best_model": best_name,
                "best_cv_f1": cv_scores[best_name],
                "candidates_cv_f1": cv_scores,
            },
            "test_metrics": evaluation["test_metrics"],
            "majority_baseline": evaluation["majority_baseline"],
            "bootstrap": {
                "resamples": BOOTSTRAP_RESAMPLES,
                "confidence": 0.95,
                "seed": self.model_trainer_config.seed,
            },
            "labels": {"0": "phishing", "1": "legitimate", "positive_class": 1},
        }
        metrics_payload["mlflow"] = self.log_to_mlflow(
            best_name, best_model, cv_scores, evaluation
        )

        metrics_path = self.model_trainer_config.metrics_file_path
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        with open(metrics_path, "w", encoding="utf-8") as handle:
            json.dump(metrics_payload, handle, indent=2)
            handle.write("\n")

        logger.info(
            "Best model: %s (CV F1 %.4f). Metrics written to %s",
            best_name,
            cv_scores[best_name],
            metrics_path,
        )
        return ModelTrainerArtifact(
            trained_model_file_path=self.model_trainer_config.trained_model_file_path,
            preprocessor_file_path=self.model_trainer_config.preprocessor_file_path,
            metrics_file_path=metrics_path,
            best_model_name=best_name,
            best_cv_f1=float(cv_scores[best_name]),
        )
