# RAG Eval: web UI + API serving the four int8 ONNX evaluators on CPU (no torch, no GPU).
#   docker compose up -d --build        then open http://<vm-ip>:8000
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_VERBOSITY=error \
    PORT=8000

WORKDIR /app

# Dependencies first, so code or data changes don't reinstall them.
COPY requirements.txt ./requirements.txt
COPY app/requirements.txt ./app/requirements.txt
RUN pip install -r app/requirements.txt

# Inference code, int8 models, UI and sample datasets (.dockerignore keeps secrets, training data,
# checkpoints and fp32 models out).
COPY . .

RUN useradd --create-home --uid 1000 app && chown -R app /app/samples
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/healthz', timeout=4)" || exit 1

# One worker: the models live in this process and the job runner is in-process.
CMD ["sh", "-c", "exec uvicorn app.server:app --host 0.0.0.0 --port ${PORT} --timeout-keep-alive 75"]
