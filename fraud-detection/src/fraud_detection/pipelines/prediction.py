import json
from pathlib import Path

import joblib
import pandas as pd

from fraud_detection.data.validation import validate_prediction_frame


def load_model_bundle(artifact_path: str | Path):
    artifact_path = Path(artifact_path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    metadata_path = artifact_path.with_name("metadata.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")
    model = joblib.load(artifact_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def predict_frame(
    frame: pd.DataFrame,
    model,
    metadata: dict,
    target: str = "is_fraud",
) -> pd.DataFrame:
    feature_columns = metadata["feature_columns"]
    validate_prediction_frame(frame, feature_columns)
    probabilities = model.predict_proba(frame[feature_columns])[:, 1]
    result = pd.DataFrame(index=frame.index)
    id_column = metadata.get("id_column")
    if id_column and id_column in frame.columns:
        result[id_column] = frame[id_column].values
    result[target] = probabilities
    return result
