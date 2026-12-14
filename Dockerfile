# Zomato Order Intelligence API - CPU-only image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Dependencies first so this layer is cached when only the code changes.
# The extra index provides the CPU build of torch (avoids multi-GB CUDA wheels).
COPY requirements.txt .
RUN pip install --no-cache-dir --retries 10 --timeout 120 --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Application code, saved models and the reference data the feature step joins.
COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY prompts/ prompts/
COPY models/ models/
COPY data/restaurants.csv data/help_center.json data/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
