# Use a slim Python base image to keep the container small
FROM python:3.12-slim

WORKDIR /code

# Install dependencies first (layer caching — rebuilds are fast when only app code changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY ./app ./app

# Directory for the persisted Chroma vector store (mount as a volume in prod
# so embeddings survive container restarts)
RUN mkdir -p /code/chroma_store
ENV CHROMA_PERSIST_DIR=/code/chroma_store

EXPOSE 8000

# Basic container health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]