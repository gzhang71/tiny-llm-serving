"""Prometheus instrumentation.

The metrics that actually matter for LLM serving are not the usual RED metrics.
Request duration is nearly meaningless when a response can be 5 tokens or 5000,
so we track:

  TTFT  time to first token — what a streaming user perceives as "responsiveness".
        Dominated by queueing + prefill.
  TPOT  time per output token — perceived "typing speed" once started.
        Dominated by batch size and memory bandwidth.

Buckets are hand-tuned for these; the defaults would put every LLM request in
one bucket and tell you nothing.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry(auto_describe=True)

requests_total = Counter(
    "tls_requests_total",
    "Requests by model and outcome.",
    ["model", "status"],
    registry=REGISTRY,
)

tokens_total = Counter(
    "tls_tokens_total",
    "Tokens processed by model and kind (prompt|completion).",
    ["model", "kind"],
    registry=REGISTRY,
)

ttft_seconds = Histogram(
    "tls_time_to_first_token_seconds",
    "Time from request arrival to first streamed token.",
    ["model"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
    registry=REGISTRY,
)

tpot_seconds = Histogram(
    "tls_time_per_output_token_seconds",
    "Mean inter-token latency for a completed request.",
    ["model"],
    buckets=(0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.3, 0.6, 1.0),
    registry=REGISTRY,
)

request_seconds = Histogram(
    "tls_request_duration_seconds",
    "End-to-end request duration.",
    ["model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 300.0),
    registry=REGISTRY,
)

# --- engine gauges: scraped from the router, drive both dashboards and the
# --- KEDA/HPA autoscaling signal.

running_requests = Gauge(
    "tls_engine_running_requests",
    "Sequences currently decoding.",
    ["model"],
    registry=REGISTRY,
)

queued_requests = Gauge(
    "tls_engine_queued_requests",
    "Requests admitted to the engine but not yet decoding.",
    ["model"],
    registry=REGISTRY,
)

kv_cache_usage = Gauge(
    "tls_engine_kv_cache_usage_ratio",
    "Fraction of the paged KV cache in use. The real capacity ceiling: at 1.0 "
    "the engine preempts sequences regardless of spare compute.",
    ["model"],
    registry=REGISTRY,
)

backends_healthy = Gauge(
    "tls_backends_healthy",
    "Healthy backends per model.",
    ["model"],
    registry=REGISTRY,
)

routing_fallbacks_total = Counter(
    "tls_routing_fallbacks_total",
    "Times a request was served by a fallback model.",
    ["requested", "served"],
    registry=REGISTRY,
)


class RequestTracker:
    """Records TTFT/TPOT for one streaming request.

    Usage: construct at arrival, call `first_token()` on the first delta,
    `token()` per subsequent delta, and `finish(status)` at the end.
    """

    __slots__ = ("model", "_start", "_first_token_at", "_tokens", "_finished")

    def __init__(self, model: str) -> None:
        self.model = model
        self._start = time.perf_counter()
        self._first_token_at: float | None = None
        self._tokens = 0
        self._finished = False

    def token(self) -> None:
        self._tokens += 1
        if self._first_token_at is None:
            self._first_token_at = time.perf_counter()
            ttft_seconds.labels(self.model).observe(self._first_token_at - self._start)

    def finish(self, status: str = "ok", prompt_tokens: int = 0) -> None:
        if self._finished:
            return
        self._finished = True
        now = time.perf_counter()
        request_seconds.labels(self.model).observe(now - self._start)
        requests_total.labels(self.model, status).inc()
        if prompt_tokens:
            tokens_total.labels(self.model, "prompt").inc(prompt_tokens)
        if self._tokens:
            tokens_total.labels(self.model, "completion").inc(self._tokens)
        # TPOT excludes the first token: that one's cost is prefill, already
        # captured by TTFT. Averaging them together hides both signals.
        if self._first_token_at is not None and self._tokens > 1:
            decode_time = now - self._first_token_at
            tpot_seconds.labels(self.model).observe(decode_time / (self._tokens - 1))

    @property
    def tokens(self) -> int:
        return self._tokens


@contextmanager
def track(model: str):
    tracker = RequestTracker(model)
    try:
        yield tracker
    except BaseException:
        tracker.finish("error")
        raise
    else:
        tracker.finish("ok")


def sync_engine_gauges(router) -> None:  # noqa: ANN001 - avoids a circular import
    """Refresh engine gauges from live router state. Called on each /metrics
    scrape so the values are fresh rather than sampled on a timer."""
    for model in router.models:
        backends = router.backends_for(model.name)
        stats = [b.stats() for b in backends]
        running_requests.labels(model.name).set(sum(s.running for s in stats))
        queued_requests.labels(model.name).set(sum(s.queued for s in stats))
        usage = max((s.kv_cache_usage for s in stats), default=0.0)
        kv_cache_usage.labels(model.name).set(usage)
        backends_healthy.labels(model.name).set(sum(1 for b in backends if b.healthy))
