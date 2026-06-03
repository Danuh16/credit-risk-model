FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/

# Optional: copy a pre-trained model for file-based fallback
# (bind-mount models/ at runtime, or rely on MLflow registry instead)
# COPY models/ ./models/

ENV PYTHONPATH=/app

# MLflow model registry settings (override at runtime)
ENV MLFLOW_TRACKING_URI=""
ENV REGISTERED_MODEL_NAME=credit_risk_best_model
ENV MODEL_STAGE=latest

# Fallback: local model file
ENV MODEL_PATH=models/credit_risk_model.pkl

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
