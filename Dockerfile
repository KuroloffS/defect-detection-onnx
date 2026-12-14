# Serving image: FastAPI + ONNX Runtime + the INT8 model. No PyTorch, so it stays small.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src:/app \
    MODEL_PATH=/app/models/model.int8.onnx \
    METADATA_PATH=/app/models/model.json \
    PORT=8000

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/defect/__init__.py src/defect/inference.py src/defect/transforms.py src/defect/
COPY app/__init__.py app/main.py app/
COPY models/ models/

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
