FROM ghcr.io/alexey077/mlops_hw1@sha256:1368aa17ceceffbfee88d0fc55b45f53bca31e1c3c07de3123be41ddeecad48b

ARG SERVER_VERSION=1.0.0
ARG MODEL_VERSION=1

LABEL org.opencontainers.image.source="https://github.com/alexey077/mlops_hw2" \
      org.opencontainers.image.description="MNIST Open Inference Protocol service for Kubernetes" \
      org.opencontainers.image.version="$SERVER_VERSION"

ENV SERVER_VERSION="$SERVER_VERSION" \
    MODEL_VERSION="$MODEL_VERSION" \
    MODEL_NAME=mnist \
    MODEL_PATH=/models/mnist-12.onnx

WORKDIR /app
USER root
COPY requirements-hw2.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements-hw2.txt \
    && python -m pip check \
    && rm /app/models/mnist-12.onnx
COPY service.py .

USER 10001:10001
CMD ["python", "-m", "uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
