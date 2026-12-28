from fraud_detection.evaluation.metrics import calculate_metrics


def test_metrics_use_probabilities():
    result = calculate_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9], threshold=0.5)
    assert result["roc_auc"] == 1.0
    assert result["average_precision"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
