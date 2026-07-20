.PHONY: help install test run-local load observability clean deploy

PY := .venv/bin/python
CONFIG ?= config/local.yaml

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:  ## Create venv and install the platform (no GPU deps)
	python3 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -e ".[dev]"

test:  ## Run the test suite
	$(PY) -m pytest tests/ -q

run-local:  ## Serve on :8000 with stub engines (no GPU needed)
	TLS_CONFIG=$(CONFIG) .venv/bin/uvicorn --factory tls.api:build_app \
		--host 0.0.0.0 --port 8000

load:  ## Load test: make load C=32 N=200
	$(PY) scripts/loadtest.py --concurrency $(or $(C),16) \
		--requests $(or $(N),100) --max-tokens 64 --stream

observability:  ## Start Prometheus + Grafana locally (localhost:3000)
	docker compose -f docker/docker-compose.yaml up -d
	@echo "Grafana  http://localhost:3000  (admin/admin)"
	@echo "Prometheus  http://localhost:9090"

deploy:  ## Apply Kubernetes manifests (needs KubeRay + a GPU cluster)
	kubectl apply -f deploy/k8s/base.yaml
	kubectl apply -f deploy/k8s/gpu-nodepool.yaml
	kubectl apply -f deploy/k8s/rayservice.yaml
	kubectl apply -f deploy/k8s/monitoring.yaml
	kubectl apply -f deploy/k8s/autoscaling.yaml

clean:
	docker compose -f docker/docker-compose.yaml down -v 2>/dev/null || true
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
