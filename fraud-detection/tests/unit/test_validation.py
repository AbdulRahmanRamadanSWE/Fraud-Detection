import pandas as pd
import pytest

from fraud_detection.data.validation import (
    validate_prediction_frame,
    validate_training_frame,
)


def test_valid_training_frame(sample_frame):
    validate_training_frame(sample_frame)


def test_missing_target_fails(sample_frame):
    with pytest.raises(ValueError, match="missing"):
        validate_training_frame(sample_frame.drop(columns="is_fraud"))


def test_single_class_fails():
    frame = pd.DataFrame({"x": [1, 2], "is_fraud": [0, 0]})
    with pytest.raises(ValueError, match="both target classes"):
        validate_training_frame(frame)


def test_missing_prediction_feature_fails():
    with pytest.raises(ValueError, match="missing required features"):
        validate_prediction_frame(pd.DataFrame({"x": [1]}), ["x", "country"])
