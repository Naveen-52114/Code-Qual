FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    OLLAMA_MODEL=llama3.2

WORKDIR /app

# Install Python dependencies (FastAPI, LangGraph, FAISS, httpx, pytest)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy analyzer application
COPY analyzer/ ./analyzer/

WORKDIR /app/analyzer

EXPOSE 4000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:4000/health')" || exit 1

CMD ["python", "main.py"]
