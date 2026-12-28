#!/usr/bin/env bash
set -euo pipefail

COMPETITION="playground-series-s6e11"
DESTINATION="data/raw"
mkdir -p "$DESTINATION"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "Kaggle CLI is missing. Install it with: pip install kaggle" >&2
  exit 1
fi

# Kaggle CLI credentials must be configured outside the repository.
kaggle competitions download -c "$COMPETITION" -p "$DESTINATION" --unzip

for file in train.csv test.csv sample_submission.csv; do
  if [[ ! -f "$DESTINATION/$file" ]]; then
    echo "Expected file not found after download: $DESTINATION/$file" >&2
    exit 1
  fi
done

echo "Dataset downloaded to $DESTINATION"
