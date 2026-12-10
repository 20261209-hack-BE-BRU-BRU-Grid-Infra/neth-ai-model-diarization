FROM ghcr.io/google/osv-scanner@sha256:a70ffffc2bfd33482953e5d6b64c6fcdb30239717a07b0f0d3ab2859ce3e4cde AS scanner
FROM ubuntu:24.04@sha256:b7521181b30c566b297c6b60a0a59124213353c05552c67c76285ffef2866486 AS dependency-audit
WORKDIR /audit
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ca-certificates && rm -rf /var/lib/apt/lists/*
COPY scripts/requirements-audit.txt ./
RUN python3 -m venv /audit/tools && /audit/tools/bin/python -m pip --isolated install --disable-pip-version-check --require-hashes --only-binary=:all: --no-deps -r requirements-audit.txt
COPY --from=scanner /osv-scanner /usr/local/bin/osv-scanner
COPY uv.lock scripts/audit_lock.py ./
RUN python3 -I -S audit_lock.py --self-test && python3 -I -S audit_lock.py uv.lock > requirements.txt
ARG NETH_AUDIT_RUN_ID
RUN test -n "$NETH_AUDIT_RUN_ID" \
 && /audit/tools/bin/pip-audit --strict --no-deps --disable-pip -r requirements.txt \
 && osv-scanner scan source --no-resolve --lockfile=requirements.txt && touch /audit/passed

FROM ubuntu:24.04@sha256:b7521181b30c566b297c6b60a0a59124213353c05552c67c76285ffef2866486 AS environment
ENV DEBIAN_FRONTEND=noninteractive UV_PROJECT_ENVIRONMENT=/opt/neth/venv \
    UV_PYTHON=/usr/bin/python3 UV_PYTHON_DOWNLOADS=never PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1 \
    MODEL_DIR=/opt/neth/model PATH=/opt/neth/venv/bin:/usr/local/bin:/usr/sbin:/usr/bin:/bin
WORKDIR /opt/neth
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates curl libgomp1 && rm -rf /var/lib/apt/lists/*
RUN curl --retry 4 --fail --silent --show-error --location 'https://files.pythonhosted.org/packages/fa/b1/e01d6b8b1941530c1cac5553cbcfd3d28715afb18438032b7fe6a87f8dda/uv-0.13.14-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl' -o /tmp/uv.whl \
 && echo '85c4e2d5f0523ada5960ac12795462083e0b5a28a32498637563704d7bff4632  /tmp/uv.whl' | sha256sum -c - \
 && python3 -c "from zipfile import ZipFile; from pathlib import Path; z=ZipFile('/tmp/uv.whl'); Path('/usr/local/bin/uv').write_bytes(z.read(next(n for n in z.namelist() if n.endswith('/scripts/uv'))))" \
 && chmod 0755 /usr/local/bin/uv && rm /tmp/uv.whl
COPY pyproject.toml uv.lock ./
COPY --from=dependency-audit /audit/passed /opt/neth/dependencies-audited
RUN uv sync --locked --no-install-project --no-build --no-dev --no-cache
COPY src/engine.py src/fetch_model.py ./src/
RUN python -m src.fetch_model /opt/neth/model
COPY licenses/ ./model/licenses/
COPY src/ ./src/

FROM environment AS verified
COPY tests/ ./tests/
RUN NETH_TEST_MODEL_DIR=/opt/neth/model python -m unittest discover -s tests -v && touch /opt/neth/verified

FROM environment AS runtime
COPY --from=verified /opt/neth/verified /opt/neth/verified
USER 10001:10001
EXPOSE 8080
CMD ["python", "-m", "src.api"]
