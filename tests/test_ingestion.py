import pandas as pd

from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.entity.config_entity import DataIngestionConfig, TrainingPipelineConfig


def make_config(tmp_path, seed=42, drop_duplicates=True):
    pipeline_config = TrainingPipelineConfig(
        seed=seed, artifact_root=str(tmp_path / "Artifacts")
    )
    return DataIngestionConfig(
        pipeline_config,
        source_file_path=str(tmp_path / "input.csv"),
        drop_duplicates=drop_duplicates,
    )


def write_dataset(path):
    patterns = [
        [1] * 30,
        [0] * 30,
        [1, 0] * 15,
        [0, 1] * 15,
        [1, 1, 0, 0, 1] * 6,
    ]
    rows = []
    for pattern in patterns:
        rows.append(pattern + [1])
        rows.append([(value - 1 if value in (0, 1) else value) for value in pattern] + [-1])
    # Repeat each unique row three times to create exact duplicates.
    data = pd.DataFrame(rows * 3)
    data.columns = [f"f{i}" for i in range(30)] + ["Result"]
    data.to_csv(path, index=False)
    return data


def test_dedup_before_split_no_duplicate_in_both_splits(tmp_path):
    source = tmp_path / "input.csv"
    write_dataset(source)
    config = make_config(tmp_path, drop_duplicates=True)
    artifact = DataIngestion(config).initiate_data_ingestion()

    assert artifact.rows_total == 30
    assert artifact.duplicate_rows_removed == 20
    assert artifact.rows_after_dedup == 10

    train_df = pd.read_csv(artifact.trained_file_path)
    test_df = pd.read_csv(artifact.test_file_path)
    train_rows = set(map(tuple, train_df.to_numpy().tolist()))
    test_rows = set(map(tuple, test_df.to_numpy().tolist()))
    assert train_rows.isdisjoint(test_rows)
    assert len(train_df) + len(test_df) == artifact.rows_after_dedup


def test_split_is_stratified_and_seeded(tmp_path):
    source = tmp_path / "input.csv"
    write_dataset(source)
    config = make_config(tmp_path, seed=42, drop_duplicates=False)
    artifact = DataIngestion(config).initiate_data_ingestion()

    train_df = pd.read_csv(artifact.trained_file_path)
    test_df = pd.read_csv(artifact.test_file_path)

    assert len(train_df) == 24
    assert len(test_df) == 6
    assert abs(train_df["Result"].mean() - test_df["Result"].mean()) < 0.01

    # Same seed must give the same split.
    other_dir = tmp_path / "second"
    other_dir.mkdir()
    other_source = other_dir / "input.csv"
    write_dataset(other_source)
    other_config = make_config(other_dir, seed=42, drop_duplicates=False)
    other_artifact = DataIngestion(other_config).initiate_data_ingestion()
    other_test = pd.read_csv(other_artifact.test_file_path)
    assert test_df.equals(other_test)
