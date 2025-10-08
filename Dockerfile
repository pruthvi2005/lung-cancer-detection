# Use Python 3.11 for stable TensorFlow/NumPy wheels on Linux
FROM python:3.11-slim

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ca-certificates \
    libjpeg62-turbo \
    zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only requirements first for better layer caching
COPY requirements.txt /app/requirements.txt

# Upgrade pip toolchain and install dependencies
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -r /app/requirements.txt

# Copy the rest of the app
COPY . /app

# Hugging Face Spaces provides $PORT; default to 7860 for local runs
ENV PORT=7860 \
    PYTHONUNBUFFERED=1 \
    TF_ENABLE_ONEDNN_OPTS=0

# Expose default port (Spaces will still map $PORT)
EXPOSE 7860

# Start Flask app via gunicorn; module:variable is app:app
CMD exec gunicorn --bind 0.0.0.0:${PORT} --workers 2 --threads 4 --timeout 120 app:app
