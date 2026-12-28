from fraud_detection.config import load_config
from fraud_detection.pipelines.training import train_model


def test_training_writes_artifacts(sample_frame, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = {
        "data": {"target": "is_fraud", "id_column": "id", "test_size": 0.2},
        "training": {
            "random_state": 42,
            "cv_folds": 3,
            "scoring": "average_precision",
            "model": "logistic_regression",
            "threshold": 0.5,
            "n_jobs": 1,
        },
        "models": {"logistic_regression": {"max_iter": 300, "class_weight": "balanced"}},
    }
    metadata = train_model(sample_frame, config, tmp_path / "artifacts/model.joblib")
    assert metadata["holdout_rows"] > 0
    assert (tmp_path / "artifacts/model.joblib").exists()
    assert (tmp_path / "artifacts/metadata.json").exists()
