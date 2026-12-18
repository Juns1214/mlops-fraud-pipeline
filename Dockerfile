# Reproducible runtime for the pipeline (same pinned versions as requirements.txt).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DISABLE_PANDERA_IMPORT_WARNING=True

RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Default: run the whole pipeline. Mount data/raw/creditcard.csv or let
# src/fetch_data download it:
#   docker run --rm -v "$PWD/data/raw:/app/data/raw" -v "$PWD/reports:/app/reports" nordlys-fraud-pipeline
CMD ["python", "run_pipeline.py"]
