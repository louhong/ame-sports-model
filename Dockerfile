FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir ".[gcp]"
# Cloud Run Job: args select the job, e.g. ["cycle"] or ["nightly"]
ENV AME_CONFIG=/app/config/settings.yaml
ENTRYPOINT ["ame"]
CMD ["cycle"]
