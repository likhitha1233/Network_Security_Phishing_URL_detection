import os

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from networksecurity.constant.training_pipeline import DATA_FILE_PATH, TARGET_COLUMN


@pytest.fixture(scope="session")
def full_dataframe():
    return pd.read_csv(DATA_FILE_PATH)


@pytest.fixture(scope="session")
def sample_dataframe(full_dataframe):
    sample, _ = train_test_split(
        full_dataframe,
        train_size=500,
        random_state=7,
        stratify=full_dataframe[TARGET_COLUMN],
    )
    return sample.reset_index(drop=True)


@pytest.fixture(scope="session")
def sample_csv(tmp_path_factory, sample_dataframe):
    path = tmp_path_factory.mktemp("data") / "sample.csv"
    sample_dataframe.to_csv(path, index=False)
    return str(path)


@pytest.fixture(scope="session")
def trained_project(tmp_path_factory, sample_csv):
    """Run the real --fast CLI once in an isolated project directory."""
    from networksecurity.train import main as train_main

    project_dir = tmp_path_factory.mktemp("trained_project")
    previous_cwd = os.getcwd()
    os.chdir(project_dir)
    try:
        train_main(["--fast", "--seed", "42", "--data", sample_csv])
    finally:
        os.chdir(previous_cwd)
    return project_dir


@pytest.fixture
def in_trained_project(trained_project, monkeypatch):
    monkeypatch.chdir(trained_project)
    return trained_project
