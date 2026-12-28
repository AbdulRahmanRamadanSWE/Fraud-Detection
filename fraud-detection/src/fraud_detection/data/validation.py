from pathlib import Path

import pandas as pd


def validate_training_frame(
    frame: pd.DataFrame,
    target: str = "is_fraud",
    id_column: str | None = "id",
) -> None:
    if frame.empty:
        raise ValueError("Training data is empty.")
    if target not in frame.columns:
        raise ValueError(f"Target column '{target}' is missing.")
    if frame[target].isna().any():
        raise ValueError(f"Target column '{target}' contains missing values.")
    labels = set(frame[target].dropna().unique())
    if not labels.issubset({0, 1, False, True}):
        raise ValueError(f"Target must be binary 0/1; found values: {labels}")
    if len(labels) != 2:
        raise ValueError("Training data must contain both target classes.")
    if id_column and id_column in frame.columns and frame[id_column].isna().any():
        raise ValueError(f"Identifier column '{id_column}' contains missing values.")


def validate_prediction_frame(
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    if frame.empty:
        raise ValueError("Prediction data is empty.")
    missing = sorted(set(feature_columns).difference(frame.columns))
    if missing:
        raise ValueError(f"Prediction data is missing required features: {missing}")


def validate_file(path: str | Path) -> Path:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Data file not found: {file_path}")
    return file_path
