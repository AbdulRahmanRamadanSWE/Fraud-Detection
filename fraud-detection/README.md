# Fraud Detection

A modular, reproducible machine-learning project for detecting fraudulent transactions. This repository is a software-engineered replacement for the original notebook workflow.

> **Dataset:** Kaggle Playground Series S6E11 (`playground-series-s6e11`).
> **Target:** `is_fraud`.
> **Important:** No model performance is claimed in this repository. Run the pipeline on the competition data to produce measured results.

## Design goals

- Keep exploratory analysis separate from production code.
- Fit all preprocessing only on training folds through an `sklearn.Pipeline`.
- Prevent target leakage by excluding the target and identifier columns from features.
- Use stratified holdout evaluation and stratified cross-validation.
- Evaluate probabilities with ROC-AUC and Average Precision (PR-AUC), not ROC-AUC on hard labels.
- Make model, threshold, paths, and random seed configurable.
- Persist a single preprocessing-plus-model artifact for consistent inference.
- Test data contracts, preprocessing, metrics, and end-to-end training.

## Quick start

Python 3.10+ is required.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

### Get the Kaggle data

Accept the competition rules on Kaggle first. Configure credentials using the Kaggle CLI's supported environment variables or `~/.kaggle/kaggle.json`. Do not commit credentials.

```bash
export KAGGLE_API_TOKEN="your-token"
bash scripts/download_data.sh
```

The script downloads `train.csv`, `test.csv`, and `sample_submission.csv` into `data/raw/`.

Alternatively, download the files manually and put them in `data/raw/`.

### Train and evaluate

```bash
fraud-detection validate-data --train data/raw/train.csv --test data/raw/test.csv
fraud-detection train --config configs/default.yaml
fraud-detection evaluate --artifact artifacts/model.joblib --data data/raw/train.csv
fraud-detection predict --artifact artifacts/model.joblib \
  --input data/raw/test.csv --output reports/submission.csv
```

`train` creates:
- `artifacts/model.joblib`: fitted preprocessing + estimator.
- `artifacts/metadata.json`: feature names, selected model, threshold and training metadata.
- `reports/metrics.json`: holdout metrics.
- `reports/feature_importance.csv` when the estimator exposes feature importances or coefficients.

The training command uses an internal stratified holdout split. Cross-validation is performed on the training partition only. The holdout is not used for hyperparameter selection or threshold tuning.

## Configuration

Edit `configs/default.yaml`:

```yaml
data:
  train_path: data/raw/train.csv
  target: is_fraud
  id_column: id
  test_size: 0.2

training:
  random_state: 42
  cv_folds: 5
  scoring: average_precision
  model: random_forest
  threshold: 0.5
  n_jobs: -1

models:
  logistic_regression:
    class_weight: balanced
    max_iter: 1500
    C: 1.0
  random_forest:
    n_estimators: 300
    max_depth: null
    min_samples_leaf: 2
    class_weight: balanced_subsample
  xgboost:
    n_estimators: 400
    max_depth: 5
    learning_rate: 0.05
    subsample: 0.8
    colsample_bytree: 0.8
```

Supported models: `logistic_regression`, `random_forest`, and optional `xgboost`. Install XGBoost with `pip install -e ".[xgboost]"`.

## Repository structure

```text
src/fraud_detection/
  api/             Optional FastAPI inference service
  data/             Loading and schema validation
  evaluation/       Classification metrics and reports
  features/         Train-fitted preprocessing
  models/           Estimator construction
  pipelines/        Training, evaluation and prediction orchestration
  cli.py            Command-line interface
configs/             YAML configuration
docs/                Architecture and decisions
tests/               Unit and integration tests
scripts/             Data download helper
```

## Engineering notes and limitations

1. **Feature selection:** the original notebook selected features using correlation computed before splitting. That leaks information from the holdout into feature selection. This rewrite starts with all eligible columns and lets preprocessing/model fitting occur inside cross-validation.
2. **Sampling:** no oversampling is applied by default. If added, it must run inside each training fold, never before splitting.
3. **Identifiers:** `id` is excluded from training by default but retained in prediction output.
4. **Threshold:** the default is 0.5. Choose a different threshold only using validation data and a documented business cost function.
5. **Competition submission:** the output uses the `id` column when present and writes predicted fraud probabilities to `is_fraud`.
6. **Temporal leakage:** if the data contains a meaningful transaction timestamp and the deployment setting is future-facing, replace random stratification with a chronological split. Confirm the dataset semantics before doing so.

## Development

```bash
make install
make test
make lint
make train
```

## Security

Never commit Kaggle tokens, API keys, private keys, or local credentials. Keep raw data and model artifacts out of version control unless the dataset license explicitly permits redistribution.
