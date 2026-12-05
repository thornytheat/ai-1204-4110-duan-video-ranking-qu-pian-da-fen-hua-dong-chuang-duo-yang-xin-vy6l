FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    ARBITER_DB_PATH=/app/data/feed_arbiter.sqlite3 \
    ARBITER_CONFIG_PATH=/app/configs/feed_rerank.json

COPY src ./src
COPY configs ./configs
COPY sample_data ./sample_data
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python3", "-m", "feed_diversity_arbiter.api", "--host", "0.0.0.0", "--port", "8000"]
