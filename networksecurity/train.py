"""Train the phishing-website classifier offline from the committed CSV."""
import argparse
import logging

from networksecurity.constant.training_pipeline import SPLIT_SEED
from networksecurity.pipeline.training_pipeline import TrainingPipeline


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the phishing-website classifier offline."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SPLIT_SEED,
        help="Random seed for the split, cross-validation, and bootstrap (default: 42).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use smaller models for fast test runs.",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Optional CSV path to override Network_Data/phisingData.csv.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    pipeline = TrainingPipeline(
        seed=args.seed,
        fast=args.fast,
        source_file_path=args.data,
    )
    artifact = pipeline.run_pipeline()
    print(f"Best model: {artifact.best_model_name}")
    print(f"Best {3}-fold CV F1 (train split): {artifact.best_cv_f1:.4f}")
    print(f"Metrics written to: {artifact.metrics_file_path}")
    print(f"Model written to: {artifact.trained_model_file_path}")
    return artifact


if __name__ == "__main__":
    main()
