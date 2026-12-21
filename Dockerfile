# ---- Flight price prediction API ----
# Small official Python image
FROM python:3.12-slim

# Do not write .pyc files and show logs immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (this layer is cached when only code changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the API needs
COPY api/ api/
COPY src/ src/
COPY models/flight_price_model.joblib models/gender_model.joblib models/

EXPOSE 5000

# Docker checks the API every 30 seconds
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')"

# Gunicorn = production web server, 2 worker processes
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "api.app:app"]
