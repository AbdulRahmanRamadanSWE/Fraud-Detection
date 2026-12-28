# Architecture

## Runtime flow

1. The CLI reads YAML configuration and loads the CSV.
2. Data validation checks the target contract and basic integrity.
3. The training orchestrator removes the target and configured identifier from predictors.
4. A scikit-learn pipeline fits imputers, scaling, one-hot encoding and the estimator together.
5. Stratified cross-validation evaluates the complete pipeline. Since preprocessing is inside the pipeline, every fold learns its own transformations.
6. The selected estimator is evaluated once on the untouched holdout partition.
7. The fitted pipeline and metadata are persisted separately.
8. Prediction loads the exact pipeline artifact and validates required input columns.

## Key decisions

- **Pipeline boundary:** preprocessing and estimator are serialized as one object to prevent training-serving skew.
- **No global feature selection:** the original notebook selected variables using the complete labeled dataset before the split. This was removed because it exposes holdout labels to feature selection.
- **No default resampling:** resampling changes the training distribution and must be evaluated within cross-validation folds. Class weighting is the initial baseline.
- **Probability metrics:** ROC-AUC and Average Precision use predicted probabilities. Hard-label ROC-AUC is invalid for ranking performance evaluation.
- **Identifier handling:** identifiers are excluded from model features and optionally copied to prediction output.
- **Reproducibility:** seeds, CV strategy, model family and threshold are configuration-controlled.

## Future extensions

- Add temporal validation if transaction timestamps imply a forward prediction problem.
- Add experiment tracking with MLflow after defining stable experiment and dataset version identifiers.
- Add data drift and prediction monitoring.
- Add cost-based threshold optimization using a documented fraud-loss / false-positive cost matrix.
- Add model registry and controlled promotion workflow.
