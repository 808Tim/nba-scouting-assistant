# NBA Scouting Assistant: API and offline trainer (T7.4). One image, two targets.
#
#   base     used by docker-compose.yml: `trainer` and `api` share ./artifacts as a volume
#   release  the deployed image (Hugging Face Space, see deploy/): models + predictions.sqlite baked in
#
# Release build (after `python -m src.pipeline` has filled artifacts/ locally):
#   docker build --target release -t ghcr.io/<github-user>/nba-scouting-api:latest .
#   docker push ghcr.io/<github-user>/nba-scouting-api:latest
# Secrets (GEMINI_API_KEY) are never baked in: compose reads them from .env, the Space from its secrets.

FROM python:3.14-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# `src` is imported from the working directory, no package install needed
COPY config/ config/
COPY src/ src/
COPY data/processed/ data/processed/
COPY data/interim/ data/interim/
RUN mkdir -p artifacts && useradd --create-home --uid 1000 app && chown -R app /app
USER app

EXPOSE 8000
# a host may pass the port in $PORT; the Space and the local run use 8000
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]


FROM base AS release
# Only what the API serves: never the LLM cache or logs (they hold users' questions)
COPY --chown=app artifacts/m1/ artifacts/m1/
COPY --chown=app artifacts/m2a/ artifacts/m2a/
COPY --chown=app artifacts/m2b/ artifacts/m2b/
COPY --chown=app artifacts/m3/ artifacts/m3/
COPY --chown=app artifacts/predictions.sqlite artifacts/
