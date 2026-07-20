"""The engine contract.

Everything above this layer — the FastAPI edge, the router, the Ray Serve
deployments — talks to models exclusively through `Engine`. That is what lets a
laptop run the whole platform against `StubEngine` while a GPU node runs the
identical code against `VLLMEngine`.
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field


@dataclass(slots=True)
class SamplingParams:
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    stop: list[str] = field(default_factory=list)
    seed: int | None = None


@dataclass(slots=True)
class GenerationRequest:
    prompt: str
    params: SamplingParams
    model: str
    request_id: str = field(default_factory=lambda: f"req-{uuid.uuid4().hex[:16]}")
    arrival_time: float = field(default_factory=time.monotonic)
    # Set when the client disconnects, so the engine can free the slot instead of
    # decoding tokens nobody will read.
    cancelled: bool = False


@dataclass(slots=True)
class GenerationChunk:
    """One step of output. `text` is the delta, not the accumulated string."""

    request_id: str
    text: str
    token_count: int = 1
    finish_reason: str | None = None


@dataclass(slots=True)
class EngineStats:
    """Sampled by the metrics layer and by the router's load-aware balancing."""

    running: int = 0
    queued: int = 0
    kv_cache_usage: float = 0.0  # fraction 0..1
    max_batch_size: int = 0


class Engine(ABC):
    """A model runtime that streams tokens.

    Implementations must be safe to call concurrently — the whole design assumes
    many in-flight requests share one engine so they can be batched together.
    """

    model_name: str

    @abstractmethod
    async def start(self) -> None:
        """Load weights, warm up, start background loops."""

    @abstractmethod
    async def stop(self) -> None:
        """Drain in-flight work and release GPU memory."""

    @abstractmethod
    def generate(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        """Stream deltas for one request until a chunk carries a finish_reason."""

    @abstractmethod
    def stats(self) -> EngineStats: ...
