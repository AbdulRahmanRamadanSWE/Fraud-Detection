# Model Comparison Report

## 1. Experiment Overview

This report summarizes the classification models explored in the Fraud Detection project.

The objective was to investigate different machine learning approaches for identifying fraudulent transactions in an imbalanced binary classification dataset.

The experiments included linear classification, tree-based ensemble learning, gradient boosting, and model combination.

## 2. Models Evaluated

| Model | Approach | Role in Experiment |
|---|---|---|
| Logistic Regression | Linear classification | Baseline and hyperparameter optimization |
| Random Forest | Bagging-based ensemble | Nonlinear classification |
| XGBoost | Gradient boosting | Boosted tree-based classification |
| Voting Classifier | Ensemble combination | Combining multiple classifiers |

## 3. Recorded Experimental Results

The following values were recorded in the original notebook.

| Model / Experiment | Recorded ROC-AUC | Evaluation Status |
|---|---:|---|
| Logistic Regression — GridSearchCV | 0.9479 | Cross-validation result |
| Logistic Regression — Holdout | 0.9622 | Holdout result |
| Random Forest | 0.6012 | Requires recalculation |
| XGBoost | 0.7680 | Requires recalculation |
| Voting Classifier | 0.7152 | Requires recalculation |

**Important evaluation note:**

The ROC-AUC values reported for Random Forest, XGBoost, and Voting Classifier were calculated using hard class predictions rather than predicted probabilities.

ROC-AUC should generally be calculated using prediction scores or probabilities. Therefore, these three values are not directly comparable with the Logistic Regression ROC-AUC results and should not be interpreted as reliable estimates of ranking performance.

## 4. Initial Observations

### Logistic Regression

Logistic Regression produced a recorded holdout ROC-AUC of 0.9622, while its GridSearchCV result was 0.9479.

These results provide an initial reference point for the experiments.

However, the difference between cross-validation and holdout performance should be interpreted cautiously, particularly when validation procedures may have allowed preprocessing or feature-selection leakage.

### Ensemble Models

Random Forest, XGBoost, and Voting Classifier were also explored.

Their recorded ROC-AUC values require recalculation using probability-based predictions before drawing conclusions about their relative performance.

This highlights an important aspect of machine learning experimentation: the evaluation methodology is just as important as the model itself.

## 5. Evaluation Considerations

Fraud detection is an imbalanced classification problem. ROC-AUC alone does not fully describe the practical usefulness of a classifier.

Additional evaluation measures worth considering include:

- **Precision:** How many predicted fraudulent transactions were actually fraudulent?
- **Recall:** How many actual fraudulent transactions were detected?
- **F1-score:** A balance between precision and recall.
- **Average Precision:** A useful summary of the precision-recall trade-off.
- **Confusion Matrix:** A direct view of false positives and false negatives.

In a real fraud detection system, the cost of missing fraudulent transactions must also be considered alongside the cost of incorrectly flagging legitimate transactions.

## 6. Limitations

The current experiments have several limitations:

1. Evaluation procedures require further leakage checks.
2. Probability-based ROC-AUC evaluation should be applied consistently across all classifiers.
3. Precision-recall analysis should be included for a more informative assessment of minority-class detection.
4. Decision thresholds have not been systematically optimized.
5. The reported results should be treated as experimental observations rather than production-level performance estimates.

## 7. Future Experimental Directions

Potential next steps include:

- Re-evaluating all classifiers using predicted probabilities.
- Comparing ROC-AUC and Average Precision.
- Investigating precision-recall trade-offs.
- Performing leakage-safe cross-validation.
- Studying threshold selection under different false-positive and false-negative costs.

## 8. Conclusion

This experiment explored several machine learning approaches to fraud detection and highlighted the challenges of evaluating classifiers on imbalanced datasets.

An important takeaway is that reliable model comparison requires consistent evaluation procedures, appropriate metrics, and careful validation design.

The project serves as a practical foundation for further work in classification, ensemble learning, and responsible model evaluation.
