# ADR 0001: Pipeline-based preprocessing and stratified validation

- **Status:** Accepted
- **Context:** The notebook fitted preprocessing outside cross-validation and performed feature selection before the holdout split.
- **Decision:** Put all learned preprocessing in a scikit-learn Pipeline and perform stratified CV on the training partition only.
- **Consequences:** Fold-level preprocessing is isolated and the holdout is not used for model selection. Runtime may increase because preprocessing is refitted per fold.
