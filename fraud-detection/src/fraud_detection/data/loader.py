from pathlib import Path

import pandas as pd

from fraud_detection.data.validation import validate_file, validate_training_frame


def load_training_data(
    path: str | Path,
    target: str = "is_fraud",
    id_column: str | None = "id",
) -> pd.DataFrame:
    file_path = validate_file(path)
    frame = pd.read_csv(file_path)
    validate_training_frame(frame, target=target, id_column=id_column)
    return frame


def load_prediction_data(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(validate_file(path))
