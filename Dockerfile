FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    DEMETER_DB_PATH=/var/data/demeter.sqlite3 \
    DEMETER_IMAGERY_DIR=/var/data/imagery \
    DEMETER_SQLITE_JOURNAL_MODE=WAL \
    DEMETER_SQLITE_SYNCHRONOUS=NORMAL \
    DEMETER_ALLOWED_ORIGINS=*

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY imagery ./imagery
COPY ml ./ml
COPY frontend/src/sites.json ./frontend/src/sites.json

RUN mkdir -p /var/data /var/data/imagery

VOLUME ["/var/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health').read()"

CMD ["python", "-m", "backend.runtime", "--no-frontend"]
