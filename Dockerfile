# Small official Python image (3.12: the version every dependency supports)
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first: this layer is cached and only rebuilt when requirements change
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then the code, docs and prebuilt index (secrets are NOT copied: see .dockerignore)
COPY *.py ./
COPY docs ./docs
COPY index ./index

# Run as a non-root user (least privilege)
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
