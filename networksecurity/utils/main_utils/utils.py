import os
import pickle

import numpy as np
import yaml
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV


def read_yaml_file(file_path: str) -> dict:
    with open(file_path, "rb") as yaml_file:
        return yaml.safe_load(yaml_file)


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    if replace and os.path.exists(file_path):
        os.remove(file_path)
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w") as file:
        yaml.dump(content, file)


def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    dir_path = os.path.dirname(file_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    with open(file_path, "wb") as file_obj:
        np.save(file_obj, array)


def load_numpy_array_data(file_path: str) -> np.ndarray:
    with open(file_path, "rb") as file_obj:
        return np.load(file_obj)


def save_object(file_path: str, obj: object) -> None:
    dir_path = os.path.dirname(file_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    with open(file_path, "wb") as file_obj:
        pickle.dump(obj, file_obj)


def load_object(file_path: str) -> object:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist")
    with open(file_path, "rb") as file_obj:
        return pickle.load(file_obj)


def evaluate_models(X_train, y_train, X_test, y_test, models, param):
    report = {}
    for name, model in models.items():
        gs = GridSearchCV(model, param[name], cv=3)
        gs.fit(X_train, y_train)
        model.set_params(**gs.best_params_)
        model.fit(X_train, y_train)
        y_test_pred = model.predict(X_test)
        report[name] = r2_score(y_test, y_test_pred)
    return report
