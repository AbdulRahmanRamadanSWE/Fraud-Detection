from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_detection.features.preprocessing import build_preprocessor


def build_estimator(
    model_name: str,
    X,
    model_config: dict[str, Any],
    random_state: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    if model_name == "logistic_regression":
        classifier = LogisticRegression(**model_config, random_state=random_state)
    elif model_name == "random_forest":
        classifier = RandomForestClassifier(
            **model_config, random_state=random_state, n_jobs=n_jobs
        )
    elif model_name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "XGBoost is optional. Install it with: pip install -e '.[xgboost]'"
            ) from exc
        classifier = XGBClassifier(
            **model_config,
            random_state=random_state,
            n_jobs=n_jobs,
            eval_metric="logloss",
        )
    else:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose logistic_regression, "
            "random_forest, or xgboost."
        )

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X)),
            ("classifier", classifier),
        ]
    )
