FROM ubuntu:24.04@sha256:b7521181b30c566b297c6b60a0a59124213353c05552c67c76285ffef2866486 AS inputs
ENV DEBIAN_FRONTEND=noninteractive GIT_LFS_SKIP_SMUDGE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git python3-venv && rm -rf /var/lib/apt/lists/*
COPY build/upstream/recover.py /recover.py
COPY licenses/model.txt licenses/OpenMDW-1.1.txt /upstream/licenses/
ARG ADVISORY_DATE
RUN test -n "$ADVISORY_DATE" && python3 -I /recover.py fetch && mkdir /work /upstream/wheels /wheelhouse && chown -R 10001:10001 /checkout /work /upstream/wheels /wheelhouse
USER 10001:10001
RUN python3 -I /recover.py build

FROM scratch
COPY --from=inputs /upstream /upstream
COPY --from=inputs /wheelhouse /wheelhouse
