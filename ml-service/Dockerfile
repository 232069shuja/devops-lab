# Flask model service. Built from this folder; compose.yaml passes ../model as the "model" context:
#   docker compose build ml-service
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app/ml-service
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt gunicorn==23.0.0

# Optional BERT engine (adds ~1 GB: CPU torch + transformers). Weights are mounted at run time, not baked in.
ARG WITH_BERT=0
COPY requirements-bert.txt ./
RUN if [ "$WITH_BERT" = "1" ]; then pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-bert.txt; fi

COPY . .
COPY --from=model . /app/model
RUN python -m pytest -q -p no:cacheprovider tests && useradd --create-home app
ENV LR_MODEL=/app/model/lr_model.json
USER app

EXPOSE 5000
HEALTHCHECK --interval=10s --timeout=4s --start-period=10s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)"
# One worker, several threads: with BERT enabled the model is loaded once, not once per worker.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "120", "app:app"]
