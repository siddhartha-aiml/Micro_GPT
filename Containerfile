FROM docker.io/library/python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    LECTER_CHECKPOINT=/app/checkpoints/lecter_sft_best.pt \
    LECTER_TOKENIZER=/app/checkpoints/tokenizer/tokenizer.json \
    LECTER_DB_PATH=/app/data/sessions.db \
    LECTER_DEVICE=cpu

WORKDIR /app

# Install CPU-only PyTorch first to keep the image lean across arm64 and amd64
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"

# Install runtime dependencies
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir \
    "tokenizers>=0.19.0" \
    "numpy>=1.26.0" \
    "pyyaml>=6.0" \
    "pydantic>=2.6.0" \
    "fastapi>=0.110.0" \
    "uvicorn[standard]>=0.27.0" \
    "rich>=13.7.0" \
    "httpx>=0.27.0"

# Copy application source, configs, CLI entrypoint, checkpoints, and model-card metadata
COPY configs/ ./configs/
COPY src/ ./src/
COPY lecter_cli.py ./
COPY checkpoints/ ./checkpoints/
COPY eval_reports/ ./eval_reports/
COPY data/tokenized/dataset_stats.json ./data/tokenized/dataset_stats.json

RUN mkdir -p /app/data

ENV LECTER_TRAINING_LOG_DIR=/app/logs/training

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["python", "-m", "uvicorn", "src.harness.server:app", "--host", "0.0.0.0", "--port", "8000"]
