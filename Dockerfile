FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    AUDIT_VAULT_HOST=0.0.0.0 \
    AUDIT_VAULT_PORT=8000 \
    AUDIT_VAULT_DB=/app/data/audit_rag_vault.sqlite3 \
    AUDIT_VAULT_POLICY=/app/configs/audit_rag_policy.json

WORKDIR /app

COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests
COPY docs ./docs
COPY pyproject.toml requirements.txt README.md ./

RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["python3", "-m", "audit_rag_vault.api"]
