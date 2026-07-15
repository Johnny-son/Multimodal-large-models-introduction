FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY requirement.txt .
RUN pip install --no-cache-dir -r requirement.txt

COPY src/ src/
COPY data/ data/

RUN useradd --create-home appuser && mkdir -p /app/results \
    && chown -R appuser:appuser /app
USER appuser

CMD ["python", "src/main.py"]
