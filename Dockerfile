# Pinned to the Debian release as well as the Python minor version, so the base
# does not move under the image. For a citable artifact, pin the digest instead:
#   docker pull python:3.11-slim-bookworm
#   docker inspect --format='{{index .RepoDigests 0}}' python:3.11-slim-bookworm
# and replace the tag below with the resulting image@sha256:... reference.
FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY .streamlit ./.streamlit
COPY moth_omics ./moth_omics

# tests/, scripts/ and examples/ are copied so that a reviewer who pulls this
# image can run the suite and reproduce the case studies, not only launch the
# app. Reproduction is the point of shipping a container with a methods paper.
COPY tests ./tests
COPY scripts ./scripts
COPY examples ./examples

RUN pip install --no-cache-dir --no-deps -e .

RUN mkdir -p /app/data /app/cache /app/exports

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "moth_omics/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
