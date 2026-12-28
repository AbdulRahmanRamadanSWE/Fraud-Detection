from fraud_detection.features.preprocessing import build_preprocessor


def test_preprocessor_handles_numeric_and_categorical(sample_frame):
    X = sample_frame[["amount", "country"]]
    transformer = build_preprocessor(X)
    transformed = transformer.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] >= 3
