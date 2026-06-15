# TaskRank, self-contained scoring service.
# Builds the package, bakes a trained model, and serves the /rank API.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# libgomp1 is required by XGBoost's OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY taskrank ./taskrank
COPY configs ./configs

RUN pip install --upgrade pip && pip install -e .

# Train a model at build time so the API works out of the box.
RUN python -m taskrank.pipeline.train --out artifacts

EXPOSE 8000
CMD ["uvicorn", "taskrank.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
