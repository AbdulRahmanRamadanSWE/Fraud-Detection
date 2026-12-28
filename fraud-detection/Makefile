.PHONY: install test lint train validate

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

train:
	fraud-detection train --config configs/default.yaml

validate:
	fraud-detection validate-data --train data/raw/train.csv
