.PHONY: install download sample features train report test lint all

install:
	python -m pip install -e ".[advanced,dev]"

download:
	python scripts/download_data.py

sample:
	python scripts/generate_sample_data.py

features:
	python -m customer_analytics.pipeline features

train:
	python -m customer_analytics.pipeline train

report:
	python -m customer_analytics.pipeline report

test:
	pytest --cov=customer_analytics --cov-report=term-missing

lint:
	ruff check .
	black --check .

all:
	python -m customer_analytics.pipeline all
