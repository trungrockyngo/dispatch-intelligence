.PHONY: install demo test data train-dpo clean

install:
	uv sync

demo:
	uv run python -m src.main run-demo

demo-real:
	uv run python -m src.main run-demo --real

test:
	uv run pytest -v

data:
	uv run python -m data.generate --out data/synthetic_requests.jsonl --n 1000

train-dpo:
	uv run python -m src.main train-dpo

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf dist build *.egg-info
