# One image for the API, the worker and the one-off init-db step; compose.yaml picks the command.
FROM python:3.13-slim
WORKDIR /srv
COPY pyproject.toml .
COPY gpu_queue gpu_queue
RUN pip install --no-cache-dir . \
    && useradd --system --uid 10001 queue \
    && install -d -o queue /results
USER queue
CMD ["uvicorn", "gpu_queue.api:app", "--host", "0.0.0.0", "--port", "8090"]
