"""FastAPI service for the offline phishing-website classifier."""
import logging
import os
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, field_validator

from networksecurity.constant.training_pipeline import (
    FINAL_MODEL_DIR,
    MODEL_FILE_NAME,
    PREPROCESSOR_FILE_NAME,
    SCHEMA_FILE_PATH,
    TARGET_COLUMN,
)
from networksecurity.utils.main_utils.utils import load_object, read_yaml_file
from networksecurity.utils.ml_utils.model.estimator import NetworkModel

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(FINAL_MODEL_DIR, MODEL_FILE_NAME)
PREPROCESSOR_PATH = os.path.join(FINAL_MODEL_DIR, PREPROCESSOR_FILE_NAME)

FEATURE_COLUMNS = [
    next(iter(entry))
    for entry in read_yaml_file(str(SCHEMA_FILE_PATH))["columns"]
    if next(iter(entry)) != TARGET_COLUMN
]

_model_cache = None


class PredictRequest(BaseModel):
    rows: List[List[float]]

    @field_validator("rows")
    @classmethod
    def validate_rows(cls, rows):
        if not rows:
            raise ValueError("rows must contain at least one row")
        for row_index, row in enumerate(rows):
            if len(row) != len(FEATURE_COLUMNS):
                raise ValueError(
                    f"row {row_index} has {len(row)} values; expected {len(FEATURE_COLUMNS)}"
                )
            for value in row:
                if value not in (-1.0, 0.0, 1.0):
                    raise ValueError(
                        f"row {row_index} contains {value}; values must be -1, 0, or 1"
                    )
        return rows


class PredictResponse(BaseModel):
    labels: List[int]
    probabilities: List[float]


app = FastAPI(
    title="Phishing Website Classifier",
    description=(
        "Classifies rows of 30 pre-computed features. "
        "Label 0 = phishing, label 1 = legitimate. "
        "probability = probability of label 1 (legitimate)."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^http://localhost(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def load_model() -> NetworkModel:
    global _model_cache
    model_key = (os.path.abspath(MODEL_PATH), os.path.abspath(PREPROCESSOR_PATH))
    if not (os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH)):
        raise HTTPException(
            status_code=503,
            detail=(
                "No trained model found. Run `python -m networksecurity.train` first."
            ),
        )
    if _model_cache is None or _model_cache[0] != model_key:
        preprocessor = load_object(PREPROCESSOR_PATH)
        model = load_object(MODEL_PATH)
        _model_cache = (model_key, NetworkModel(preprocessor=preprocessor, model=model))
    return _model_cache[1]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse(url="/docs")


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    network_model = load_model()
    dataframe = pd.DataFrame(request.rows, columns=FEATURE_COLUMNS, dtype=float)
    labels = network_model.predict(dataframe)
    probabilities = network_model.predict_proba(dataframe)
    return PredictResponse(
        labels=[int(label) for label in labels],
        probabilities=[float(probability) for probability in probabilities],
    )
