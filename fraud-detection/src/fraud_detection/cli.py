import json
from pathlib import Path

import pandas as pd
import typer
from rich import print

from fraud_detection.config import load_config
from fraud_detection.data.loader import load_prediction_data, load_training_data
from fraud_detection.data.validation import validate_training_frame
from fraud_detection.pipelines.prediction import load_model_bundle, predict_frame
from fraud_detection.pipelines.training import train_model

app = typer.Typer(no_args_is_help=True, help="Fraud detection ML workflow.")


@app.command("validate-data")
def validate_data(
    train: Path = typer.Option(..., exists=True, readable=True),
    test: Path | None = typer.Option(None, exists=True, readable=True),
    target: str = "is_fraud",
    id_column: str = "id",
):
    frame = pd.read_csv(train)
    validate_training_frame(frame, target=target, id_column=id_column)
    print(f"[green]Training data valid:[/green] {frame.shape}")
    if test:
        test_frame = pd.read_csv(test)
        if test_frame.empty:
            raise typer.BadParameter("Test data is empty.")
        print(f"[green]Test data loaded:[/green] {test_frame.shape}")


@app.command()
def train(
    config: Path = typer.Option("configs/default.yaml", exists=True),
    artifact: Path = typer.Option("artifacts/model.joblib"),
):
    cfg = load_config(config)
    data_cfg = cfg["data"]
    frame = load_training_data(
        data_cfg["train_path"],
        target=data_cfg.get("target", "is_fraud"),
        id_column=data_cfg.get("id_column", "id"),
    )
    metadata = train_model(frame, cfg, artifact)
    print(json.dumps(metadata, indent=2))


@app.command()
def predict(
    artifact: Path = typer.Option(..., exists=True),
    input: Path = typer.Option(..., exists=True),
    output: Path = typer.Option("reports/predictions.csv"),
):
    model, metadata = load_model_bundle(artifact)
    frame = load_prediction_data(input)
    predictions = predict_frame(frame, model, metadata, metadata.get("target", "is_fraud"))
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, index=False)
    print(f"[green]Predictions saved:[/green] {output}")


@app.command()
def evaluate(
    artifact: Path = typer.Option(..., exists=True),
    data: Path = typer.Option(..., exists=True),
):
    from fraud_detection.evaluation.metrics import calculate_metrics

    model, metadata = load_model_bundle(artifact)
    frame = load_training_data(
        data,
        target=metadata["target"],
        id_column=metadata.get("id_column"),
    )
    X = frame[metadata["feature_columns"]]
    probabilities = model.predict_proba(X)[:, 1]
    metrics = calculate_metrics(
        frame[metadata["target"]],
        probabilities,
        float(metadata.get("threshold", 0.5)),
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    app()
