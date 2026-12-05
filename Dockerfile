FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml Makefile README.md SUBMISSION.md ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY samples/ ./samples/

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/artifacts && \
    chown -R appuser:appuser /app

USER appuser

CMD ["python", "-m", "src.cli", "--mode", "benchmark"]
