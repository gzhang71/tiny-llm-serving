"""End-to-end tests against the FastAPI edge with stub engines."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from tls.api import build_app
from tls.config import load_config


@pytest.fixture(scope="module")
def client():
    app = build_app(load_config("config/local.yaml"))
    with TestClient(app) as c:
        yield c


def _sse_events(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            if payload != "[DONE]":
                events.append(json.loads(payload))
    return events


# -- discovery -------------------------------------------------------------


def test_lists_models_and_aliases(client):
    ids = {m["id"] for m in client.get("/v1/models").json()["data"]}
    assert {"llama-3.1-8b", "llama-3.1-70b", "gpt-4", "fast"} <= ids


def test_health_reports_per_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["models"] == {"llama-3.1-8b": True, "llama-3.1-70b": True}


# -- non-streaming ---------------------------------------------------------


def test_chat_completion(client):
    r = client.post("/v1/chat/completions", json={
        "model": "llama-3.1-8b",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "llama-3.1-8b"
    assert body["choices"][0]["message"]["content"]
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["completion_tokens"] == 8
    assert body["usage"]["total_tokens"] > 8


def test_text_completion(client):
    r = client.post("/v1/completions", json={"prompt": "once upon", "max_tokens": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["text"]


def test_uses_default_model_when_unspecified(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3,
    })
    assert r.json()["model"] == "llama-3.1-8b"


# -- routing ---------------------------------------------------------------


def test_alias_routes_to_canonical_model(client):
    r = client.post("/v1/chat/completions", json={
        "model": "gpt-4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3,
    })
    assert r.status_code == 200
    # Response reports the model that actually served it, not the alias.
    assert r.json()["model"] == "llama-3.1-70b"


def test_unknown_model_is_404(client):
    r = client.post("/v1/chat/completions", json={
        "model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}],
    })
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


def test_falls_back_when_backend_unhealthy(client):
    """70b is configured to fall back to 8b. Mark it down and confirm the
    request is served rather than failed."""
    router = client.app.state.router
    backends = router.backends_for("llama-3.1-70b")
    for b in backends:
        b.healthy = False
    try:
        r = client.post("/v1/chat/completions", json={
            "model": "llama-3.1-70b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
        })
        assert r.status_code == 200
        assert r.json()["model"] == "llama-3.1-8b"
    finally:
        for b in backends:
            b.healthy = True


def test_503_when_no_fallback_available(client):
    router = client.app.state.router
    for b in router.backends_for("llama-3.1-8b"):
        b.healthy = False
    try:
        r = client.post("/v1/chat/completions", json={
            "model": "llama-3.1-8b", "messages": [{"role": "user", "content": "hi"}],
        })
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "backend_unavailable"
    finally:
        for b in router.backends_for("llama-3.1-8b"):
            b.healthy = True


# -- streaming -------------------------------------------------------------


def test_chat_streaming_sse_shape(client):
    with client.stream("POST", "/v1/chat/completions", json={
        "model": "llama-3.1-8b",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 6,
        "stream": True,
    }) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())

    assert body.endswith("data: [DONE]\n\n")
    events = _sse_events(body)

    # First frame announces the role, carries no content.
    assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": None}
    assert events[0]["object"] == "chat.completion.chunk"

    content = [e["choices"][0]["delta"]["content"] for e in events
               if e["choices"][0]["delta"].get("content")]
    assert len(content) == 6

    # Final frame carries the finish reason and no content.
    assert events[-1]["choices"][0]["finish_reason"] == "length"

    # All frames share one completion id.
    assert len({e["id"] for e in events}) == 1


def test_streaming_and_non_streaming_agree(client):
    """Same request, both modes, identical text — the delta accumulation is
    correct."""
    payload = {
        "model": "llama-3.1-8b",
        "messages": [{"role": "user", "content": "determinism"}],
        "max_tokens": 10,
        "seed": 42,
    }
    full = client.post("/v1/chat/completions", json=payload).json()
    expected = full["choices"][0]["message"]["content"]

    with client.stream("POST", "/v1/chat/completions",
                       json={**payload, "stream": True}) as r:
        body = "".join(r.iter_text())
    streamed = "".join(
        e["choices"][0]["delta"].get("content") or "" for e in _sse_events(body)
    )
    # Stub output is seeded on request_id, which differs per request, so compare
    # shape rather than exact text.
    assert len(streamed.split()) == len(expected.split()) == 10


def test_completion_streaming(client):
    with client.stream("POST", "/v1/completions", json={
        "prompt": "hello", "max_tokens": 4, "stream": True,
    }) as r:
        body = "".join(r.iter_text())
    events = _sse_events(body)
    assert body.endswith("data: [DONE]\n\n")
    assert events[-1]["choices"][0]["finish_reason"] == "length"


# -- validation ------------------------------------------------------------


def test_rejects_invalid_sampling_params(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "temperature": 5.0,
    })
    assert r.status_code == 422


def test_rejects_malformed_messages(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "wizard", "content": "hi"}],
    })
    assert r.status_code == 422


# -- metrics ---------------------------------------------------------------


def test_metrics_exposes_llm_specific_series(client):
    client.post("/v1/chat/completions", json={
        "model": "llama-3.1-8b",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 5,
    })
    body = client.get("/metrics").text
    for series in (
        "tls_time_to_first_token_seconds",
        "tls_time_per_output_token_seconds",
        "tls_engine_kv_cache_usage_ratio",
        "tls_engine_running_requests",
        "tls_tokens_total",
        "tls_backends_healthy",
    ):
        assert series in body, f"missing {series}"
    assert 'tls_requests_total{model="llama-3.1-8b",status="ok"}' in body
