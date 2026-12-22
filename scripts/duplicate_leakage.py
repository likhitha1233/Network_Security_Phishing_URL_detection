"""Compare test metrics with and without duplicate rows before splitting.

The original tutorial split the CSV before removing exact duplicate rows.
This script runs the same seed and split method twice:
  1. with_duplicates: keep the duplicate rows before splitting (tutorial-style)
  2. deduplicated: remove exact duplicate rows before splitting
"""
import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.model_trainer import evaluate_on_test, select_best_model
from networksecurity.constant.training_pipeline import (
    PROJECT_ROOT,
    REPORTS_DIR,
    SPLIT_SEED,
    TEST_SIZE,
)
from networksecurity.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    TrainingPipelineConfig,
)
from networksecurity.utils.main_utils.utils import load_numpy_array_data

logger = logging.getLogger(__name__)


def count_rows_in_both(train_df: pd.DataFrame, test_df: pd.DataFrame) -> int:
    """Count test rows that have an exact duplicate row in the training split."""
    train_rows = set(map(tuple, train_df.itertuples(index=False, name=None)))
    test_rows = list(map(tuple, test_df.itertuples(index=False, name=None)))
    return sum(1 for row in test_rows if row in train_rows)


def evaluate_case(drop_duplicates: bool, seed: int, fast: bool) -> dict:
    with tempfile.TemporaryDirectory() as tmp_dir:
        pipeline_config = TrainingPipelineConfig(
            seed=seed,
            fast=fast,
            artifact_root=os.path.join(tmp_dir, "Artifacts"),
        )
        ingestion_config = DataIngestionConfig(
            pipeline_config, drop_duplicates=drop_duplicates
        )
        ingestion_artifact = DataIngestion(ingestion_config).initiate_data_ingestion()
        validation_artifact = DataValidation(
            ingestion_artifact, DataValidationConfig(pipeline_config)
        ).initiate_data_validation()
        transformation_artifact = DataTransformation(
            validation_artifact, DataTransformationConfig(pipeline_config)
        ).initiate_data_transformation()

        train_arr = load_numpy_array_data(
            transformation_artifact.transformed_train_file_path
        )
        test_arr = load_numpy_array_data(
            transformation_artifact.transformed_test_file_path
        )
        X_train, y_train = train_arr[:, :-1], train_arr[:, -1].astype(int)
        X_test, y_test = test_arr[:, :-1], test_arr[:, -1].astype(int)

        best_name, best_model, cv_scores = select_best_model(
            X_train, y_train, seed=seed, fast=fast
        )
        evaluation = evaluate_on_test(
            best_model, X_train, y_train, X_test, y_test, seed=seed
        )

        train_df = pd.read_csv(ingestion_artifact.trained_file_path)
        test_df = pd.read_csv(ingestion_artifact.test_file_path)
        overlap = count_rows_in_both(train_df, test_df)

        return {
            "drop_duplicates_before_split": drop_duplicates,
            "rows_total": ingestion_artifact.rows_total,
            "rows_after_dedup": ingestion_artifact.rows_after_dedup,
            "duplicate_rows_removed": ingestion_artifact.duplicate_rows_removed,
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "test_rows_that_also_appear_in_train": overlap,
            "test_rows_that_also_appear_in_train_pct": round(
                100.0 * overlap / len(test_df), 2
            ),
            "best_model": best_name,
            "candidates_cv_f1": cv_scores,
            "test_metrics": evaluation["test_metrics"],
        }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure duplicate-row leakage: tutorial-style split vs deduplicated split."
    )
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--output",
        default=os.path.join(str(PROJECT_ROOT), REPORTS_DIR, "duplicate_leakage.json"),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with_duplicates = evaluate_case(False, args.seed, args.fast)
    deduplicated = evaluate_case(True, args.seed, args.fast)
    differences = {
        metric: with_duplicates["test_metrics"][metric]["value"]
        - deduplicated["test_metrics"][metric]["value"]
        for metric in with_duplicates["test_metrics"]
    }
    payload = {
        "seed": args.seed,
        "fast_mode": args.fast,
        "split": (
            f"stratified {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} split "
            f"with seed {args.seed} in both cases; only duplicate handling differs"
        ),
        "note": (
            "with_duplicates reproduces the tutorial behaviour of splitting before "
            "removing exact duplicate rows; deduplicated removes exact duplicate rows "
            "before splitting. Each case selects its best model by 3-fold CV F1 on "
            "its own training split and evaluates once on its own test split."
        ),
        "with_duplicates": with_duplicates,
        "deduplicated": deduplicated,
        "difference_with_minus_dedup": differences,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(json.dumps(differences, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
