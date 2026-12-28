import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from fraud_detection.evaluation.metrics import calculate_metrics
from fraud_detection.models.factory import build_estimator


def train_model(frame: pd.DataFrame, config: dict, artifact_path: str | Path) -> dict:
    data_cfg = config["data"]
    train_cfg = config["training"]
    target = data_cfg.get("target", "is_fraud")
    id_column = data_cfg.get("id_column", "id")

    excluded = {target}
    if id_column:
        excluded.add(id_column)
    feature_columns = [c for c in frame.columns if c not in excluded]
    if not feature_columns:
        raise ValueError("No feature columns remain after excluding target and ID.")

    X = frame[feature_columns].copy()
    y = frame[target].astype(int).copy()

    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=float(data_cfg.get("test_size", 0.2)),
        random_state=int(train_cfg.get("random_state", 42)),
        stratify=y,
    )

    model_name = train_cfg.get("model", "random_forest")
    model_config = config["models"].get(model_name, {})
    estimator = build_estimator(
        model_name,
        X_train,
        model_config,
        random_state=int(train_cfg.get("random_state", 42)),
        n_jobs=int(train_cfg.get("n_jobs", -1)),
    )

    cv = StratifiedKFold(
        n_splits=int(train_cfg.get("cv_folds", 5)),
        shuffle=True,
        random_state=int(train_cfg.get("random_state", 42)),
    )
    cv_results = cross_validate(
        estimator,
        X_train,
        y_train,
        scoring=train_cfg.get("scoring", "average_precision"),
        cv=cv,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    estimator.fit(X_train, y_train)

    threshold = float(train_cfg.get("threshold", 0.5))
    holdout_probabilities = estimator.predict_proba(X_holdout)[:, 1]
    metrics = calculate_metrics(y_holdout, holdout_probabilities, threshold)

    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, artifact_path)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "target": target,
        "id_column": id_column,
        "feature_columns": feature_columns,
        "threshold": threshold,
        "cv_scoring": train_cfg.get("scoring", "average_precision"),
        "cv_mean_score": float(cv_results["test_score"].mean()),
        "cv_fold_scores": [float(score) for score in cv_results["test_score"]],
        "holdout_metrics": metrics,
        "training_rows": int(len(X_train)),
        "holdout_rows": int(len(X_holdout)),
    }
    metadata_path = artifact_path.with_name("metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_path = Path("reports/metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metadata
