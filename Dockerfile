FROM python:3.12-slim

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm

# Copy the project and install it.
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir .

EXPOSE 8000

# Serve the REST API by default.
CMD ["uvicorn", "cnlonto.api:app", "--host", "0.0.0.0", "--port", "8000"]
