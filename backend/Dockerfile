# Flask API. Build context is the repo root:  docker build -f backend/Dockerfile .
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app/backend

COPY backend/requirements.txt ./
RUN grep -v '^pytest' requirements.txt > runtime.txt \
 && pip install --no-cache-dir -r runtime.txt gunicorn==23.0.0

# Optional BERT engine (adds ~1 GB: CPU torch + transformers). Weights are mounted at run time, not baked in.
ARG WITH_BERT=0
COPY backend/requirements-bert.txt ./
RUN if [ "$WITH_BERT" = "1" ]; then pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-bert.txt; fi

COPY backend/ /app/backend/
COPY model/lr_model.json /app/model/lr_model.json
RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 5000
HEALTHCHECK --interval=10s --timeout=4s --start-period=10s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)"
# One worker, several threads: with BERT enabled the model is loaded once, not once per worker.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "120", "app:app"]
