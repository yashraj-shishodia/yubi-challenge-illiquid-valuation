PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; elif command -v python3 >/dev/null 2>&1; then echo python3; else echo python; fi)
IMAGE_NAME := yubi-valuation

.PHONY: setup test run docker-build docker-run clean

setup:
	@if [ ! -d .venv ]; then python3 -m venv .venv --system-site-packages; fi
	.venv/bin/python -m pip install --no-cache-dir -r requirements.txt

test:
	$(PYTHON) -m pytest -v

run:
	$(PYTHON) -m src.cli --mode benchmark

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run:
	docker run --rm $(IMAGE_NAME)

clean:
	rm -rf artifacts/*.json artifacts/*.html .pytest_cache src/__pycache__ tests/__pycache__
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
