# UC-15's API in Docker (Linux, CPU only). Settings as on Windows: .env and config/ from the checkout, mounted
# at run time (the gateway repo's docker/compose.uc15.yml). The database is a SQL login (UC15_DB), because a
# Linux container can't use Windows sign-in. Neither .env nor config/*.yml is copied into the image.
FROM python:3.14-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 HF_HOME=/opt/hf

# Microsoft ODBC Driver 18 for SQL Server; libraries the OCR and image packages load
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl gnupg ca-certificates libglib2.0-0 libgomp1 libgl1 \
 && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
 && curl -fsSL https://packages.microsoft.com/config/debian/12/prod.list -o /etc/apt/sources.list.d/mssql-release.list \
 && apt-get update \
 && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18 unixodbc \
 && apt-get purge -y gnupg && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# torch from the CPU index first, so requirements.txt doesn't pull the CUDA build
COPY requirements.txt ./
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# the duplicate check's similarity model, baked in so a start needs no download
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY api ./api
COPY core ./core
COPY processor ./processor
COPY prompts ./prompts
COPY reading ./reading
COPY storage ./storage
COPY utils ./utils
COPY uc15.py ./
COPY config/*.example.yml ./config/

RUN useradd --create-home --uid 10015 uc15 \
 && mkdir -p /app/api_data /app/.reader_cache \
 && chown -R uc15:uc15 /app/api_data /app/.reader_cache /opt/hf
USER uc15
EXPOSE 8015

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8015/v1/health', timeout=4)"

CMD ["uvicorn", "api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8015"]
