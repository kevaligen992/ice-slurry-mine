FROM python:3.11-slim

WORKDIR /app
COPY . /app
ENV PYTHONPATH=/app/src
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

EXPOSE 8080
CMD ["python3", "-m", "ice_slurry_mine.cli", "serve", "--host", "0.0.0.0", "--port", "8080"]
