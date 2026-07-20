# GPU serving image. Built on Ray's CUDA image so the KubeRay operator's
# head/worker containers and this app share a Ray version — a mismatch there
# fails at cluster join with an unhelpful error.
FROM rayproject/ray:2.35.0-py311-cu121

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl \
    && rm -rf /var/lib/apt/lists/*
USER ray

WORKDIR /app

# Dependencies first so code edits do not invalidate the (very large) vLLM layer.
COPY --chown=ray:users pyproject.toml README.md ./
RUN pip install --no-cache-dir "vllm==0.6.3" "ray[serve]==2.35.0"

COPY --chown=ray:users src/ ./src/
COPY --chown=ray:users config/ ./config/
RUN pip install --no-cache-dir --no-deps -e .

ENV TLS_CONFIG=/app/config/models.yaml \
    PYTHONUNBUFFERED=1 \
    # Weights are pulled once per node and shared via a PVC mount; without this
    # every replica re-downloads tens of GB on cold start.
    HF_HOME=/models/hf

EXPOSE 8000 8265

CMD ["serve", "run", "tls.serve:app_builder", "--host", "0.0.0.0"]
