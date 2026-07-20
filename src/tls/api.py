"""The FastAPI edge.

Owns the OpenAI-compatible surface, SSE streaming, and metrics. It holds no
model state itself — every request goes through the `Router` to an `Engine`
handle, which in production is a Ray Serve deployment handle and in local runs
is an in-process `StubEngine`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics
from .config import ModelConfig, PlatformConfig, load_config
from .engines.base import GenerationRequest, SamplingParams
from .protocol import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    DeltaMessage,
    ErrorDetail,
    ErrorResponse,
    ModelCard,
    ModelList,
    Usage,
    _completion_id,
)
from .router import ModelNotFound, NoHealthyBackend, Router

logger = logging.getLogger(__name__)
api = APIRouter()

# Marks the end of an SSE stream for OpenAI-compatible clients.
_SSE_DONE = "data: [DONE]\n\n"


def _error(status: int, message: str, type_: str, code: str | None = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(message=message, type=type_, code=code))
    return JSONResponse(status_code=status, content=body.model_dump())


def _render_prompt(messages: list[ChatMessage]) -> str:
    """Flatten a chat into a prompt string.

    Deliberately simple. A real deployment should apply the model's own chat
    template (`tokenizer.apply_chat_template`) — using the wrong template costs
    real quality, and each model family differs.
    """
    parts = [f"{m.role}: {m.content}" for m in messages]
    parts.append("assistant:")
    return "\n".join(parts)


def _estimate_tokens(text: str) -> int:
    """Rough prompt-token estimate for usage reporting. ~4 chars/token holds
    well enough for English; swap in the real tokenizer if you bill on it."""
    return max(1, len(text) // 4)


def _build_generation(
    prompt: str,
    model: ModelConfig,
    *,
    max_tokens: int | None,
    temperature: float,
    top_p: float,
    stop: list[str],
    seed: int | None,
) -> GenerationRequest:
    return GenerationRequest(
        prompt=prompt,
        model=model.name,
        params=SamplingParams(
            max_tokens=max_tokens or model.default_max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            seed=seed,
        ),
    )


def _pick(app_router: Router, requested: str | None) -> tuple[ModelConfig, Any]:
    model, backend = app_router.pick(requested)
    if requested and model.name != app_router.resolve(requested).name:
        metrics.routing_fallbacks_total.labels(requested, model.name).inc()
    return model, backend


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------


@api.get("/v1/models", response_model=ModelList)
async def list_models(request: Request) -> ModelList:
    router: Router = request.app.state.router
    cards: list[ModelCard] = []
    for model in router.models:
        cards.append(ModelCard(id=model.name))
        cards.extend(ModelCard(id=alias) for alias in model.aliases)
    return ModelList(data=cards)


@api.get("/health")
async def health(request: Request) -> Response:
    """Liveness + readiness. Returns 503 when no model can serve, so
    Kubernetes takes the pod out of the Service rather than sending it traffic
    it will only reject."""
    router: Router = request.app.state.router
    per_model = router.health()
    ready = any(per_model.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ok" if ready else "unavailable", "models": per_model},
    )


@api.get("/metrics")
async def prometheus_metrics(request: Request) -> Response:
    metrics.sync_engine_gauges(request.app.state.router)
    return Response(generate_latest(metrics.REGISTRY), media_type=CONTENT_TYPE_LATEST)


@api.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request) -> Response:
    router: Router = request.app.state.router
    try:
        model, backend = _pick(router, body.model)
    except ModelNotFound:
        return _error(404, f"model {body.model!r} not found", "invalid_request_error",
                      "model_not_found")
    except NoHealthyBackend:
        return _error(503, f"no healthy backend for {body.model!r}", "server_error",
                      "backend_unavailable")

    prompt = _render_prompt(body.messages)
    gen = _build_generation(
        prompt, model,
        max_tokens=body.max_tokens, temperature=body.temperature,
        top_p=body.top_p, stop=body.stop_list(), seed=body.seed,
    )
    prompt_tokens = _estimate_tokens(prompt)

    if body.stream:
        return StreamingResponse(
            _stream_chat(backend, gen, model.name, prompt_tokens, request),
            media_type="text/event-stream",
            # Streaming dies behind a buffering proxy; these headers are what
            # keep nginx/ingress from holding the whole response.
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    with metrics.track(model.name) as tracker:
        text_parts: list[str] = []
        finish_reason = "stop"
        async for chunk in backend.engine.generate(gen):
            if chunk.text:
                text_parts.append(chunk.text)
                tracker.token()
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
        tracker.finish("ok", prompt_tokens=prompt_tokens)

    completion = "".join(text_parts)
    return JSONResponse(
        ChatCompletionResponse(
            model=model.name,
            choices=[
                ChatCompletionChoice(
                    message=ChatMessage(role="assistant", content=completion),
                    finish_reason=finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=tracker.tokens,
                total_tokens=prompt_tokens + tracker.tokens,
            ),
        ).model_dump()
    )


async def _stream_chat(
    backend: Any,
    gen: GenerationRequest,
    model_name: str,
    prompt_tokens: int,
    request: Request,
) -> AsyncIterator[str]:
    completion_id = _completion_id("chatcmpl")

    def sse(chunk: ChatCompletionChunk) -> str:
        return f"data: {json.dumps(chunk.model_dump())}\n\n"

    tracker = metrics.RequestTracker(model_name)
    status = "ok"
    try:
        # The role-only opening frame is what OpenAI clients expect first.
        yield sse(ChatCompletionChunk(
            id=completion_id, model=model_name,
            choices=[ChatCompletionChunkChoice(delta=DeltaMessage(role="assistant"))],
        ))

        async for chunk in backend.engine.generate(gen):
            # Client gone: stop pulling from the engine. The generator's
            # finally-block marks the request cancelled, freeing the batch slot.
            if await request.is_disconnected():
                status = "cancelled"
                logger.info("client disconnected, aborting %s", gen.request_id)
                break

            if chunk.text:
                tracker.token()
                yield sse(ChatCompletionChunk(
                    id=completion_id, model=model_name,
                    choices=[ChatCompletionChunkChoice(
                        delta=DeltaMessage(content=chunk.text))],
                ))

            if chunk.finish_reason:
                yield sse(ChatCompletionChunk(
                    id=completion_id, model=model_name,
                    choices=[ChatCompletionChunkChoice(
                        delta=DeltaMessage(), finish_reason=chunk.finish_reason)],
                ))
                break

        yield _SSE_DONE
    except Exception as exc:  # noqa: BLE001
        status = "error"
        logger.exception("stream failed for %s", gen.request_id)
        # Headers are long gone by now, so a 500 is impossible — surface the
        # error inside the stream instead of truncating silently.
        yield f"data: {json.dumps({'error': {'message': str(exc), 'type': 'server_error'}})}\n\n"
        yield _SSE_DONE
    finally:
        tracker.finish(status, prompt_tokens=prompt_tokens)


@api.post("/v1/completions")
async def completions(body: CompletionRequest, request: Request) -> Response:
    router: Router = request.app.state.router
    try:
        model, backend = _pick(router, body.model)
    except ModelNotFound:
        return _error(404, f"model {body.model!r} not found", "invalid_request_error",
                      "model_not_found")
    except NoHealthyBackend:
        return _error(503, f"no healthy backend for {body.model!r}", "server_error",
                      "backend_unavailable")

    gen = _build_generation(
        body.prompt, model,
        max_tokens=body.max_tokens, temperature=body.temperature,
        top_p=body.top_p, stop=body.stop_list(), seed=body.seed,
    )
    prompt_tokens = _estimate_tokens(body.prompt)

    if body.stream:
        return StreamingResponse(
            _stream_completion(backend, gen, model.name, prompt_tokens, request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    with metrics.track(model.name) as tracker:
        parts: list[str] = []
        finish_reason = "stop"
        async for chunk in backend.engine.generate(gen):
            if chunk.text:
                parts.append(chunk.text)
                tracker.token()
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
        tracker.finish("ok", prompt_tokens=prompt_tokens)

    return JSONResponse(
        CompletionResponse(
            model=model.name,
            choices=[CompletionChoice(text="".join(parts), finish_reason=finish_reason)],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=tracker.tokens,
                total_tokens=prompt_tokens + tracker.tokens,
            ),
        ).model_dump()
    )


async def _stream_completion(
    backend: Any,
    gen: GenerationRequest,
    model_name: str,
    prompt_tokens: int,
    request: Request,
) -> AsyncIterator[str]:
    completion_id = _completion_id("cmpl")
    tracker = metrics.RequestTracker(model_name)
    status = "ok"
    try:
        async for chunk in backend.engine.generate(gen):
            if await request.is_disconnected():
                status = "cancelled"
                break
            if chunk.text:
                tracker.token()
            payload = CompletionResponse(
                id=completion_id, model=model_name,
                choices=[CompletionChoice(
                    text=chunk.text, finish_reason=chunk.finish_reason)],
            )
            yield f"data: {json.dumps(payload.model_dump())}\n\n"
            if chunk.finish_reason:
                break
        yield _SSE_DONE
    finally:
        tracker.finish(status, prompt_tokens=prompt_tokens)


# --------------------------------------------------------------------------
# app construction
# --------------------------------------------------------------------------


def build_app(config: PlatformConfig | None = None, router: Router | None = None) -> FastAPI:
    """Build the edge.

    Pass a pre-populated `router` to attach to Ray Serve deployments or to test
    fixtures. With neither argument, models are instantiated in-process from
    config — which is how local stub runs work.
    """
    config = config or load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.config = config
        if router is not None:
            app.state.router = router
            yield
            return

        # In-process mode: build and own the engines.
        from .engines.registry import build_engine  # noqa: PLC0415

        local = Router(config)
        engines = []
        for model in config.models:
            engine = build_engine(model)
            await engine.start()
            local.register(model.name, engine)
            engines.append(engine)
        app.state.router = local
        try:
            yield
        finally:
            for engine in engines:
                await engine.stop()

    app = FastAPI(title="tiny-llm-serving", version="0.1.0", lifespan=lifespan)
    app.include_router(api)
    return app
