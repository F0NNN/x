.PHONY: install train-retrieval train-ranking build-index serve test lint

install:
	pip install -e ".[dev]"

train-retrieval:
	python -m src.training.retrieval_trainer --config configs/model_config.yaml

train-ranking:
	python -m src.training.ranking_trainer --config configs/model_config.yaml

build-index:
	python scripts/build_index.py --config configs/model_config.yaml

export-onnx:
	python scripts/export_onnx.py --config configs/serving_config.yaml

serve:
	uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/
	mypy src/
