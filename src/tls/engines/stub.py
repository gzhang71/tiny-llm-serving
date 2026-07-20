"""A GPU-free engine that exercises every code path above it.

This is not a mock in the test-double sense — it runs the real
`ContinuousBatcher`, streams token by token, honours max_tokens and stop
strings, and reports live batch/queue stats. The only thing it fakes is the
forward pass. That makes the edge, router, streaming, metrics, and autoscaling
signals all testable on a laptop.
"""

from __future__ import annotations

import random
from collections.abc import AsyncIterator

from .base import Engine, EngineStats, GenerationChunk, GenerationRequest
from .batching import ContinuousBatcher

# Deterministic-ish filler vocabulary. Real tokens, no model.
_VOCAB = (
    "the model serves tokens through a batched scheduler while the router "
    "balances load across replicas and prometheus records latency"
).split()


class StubEngine(Engine):
    def __init__(
        self,
        model_name: str,
        *,
        max_batch_size: int = 16,
        step_latency: float = 0.01,
        max_waiting_time: float = 0.005,
    ) -> None:
        self.model_name = model_name
        self._batcher = ContinuousBatcher(
            self._step,
            max_batch_size=max_batch_size,
            step_latency=step_latency,
            max_waiting_time=max_waiting_time,
        )

    def _step(self, request: GenerationRequest, index: int) -> str | None:
        """Produce token `index` for this request. Seeded per request so the
        same request_id always yields the same output — makes tests stable."""
        rng = random.Random(f"{request.request_id}:{index}")
        word = _VOCAB[rng.randrange(len(_VOCAB))]
        text = word if index == 0 else f" {word}"
        # Honour stop strings the way a real engine would: check the delta.
        for stop in request.params.stop:
            if stop and stop in text:
                return None
        return text

    async def start(self) -> None:
        await self._batcher.start()

    async def stop(self) -> None:
        await self._batcher.stop()

    def generate(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        return self._batcher.submit(request)

    def stats(self) -> EngineStats:
        running = self._batcher.running
        return EngineStats(
            running=running,
            queued=self._batcher.queued,
            # Stand-in for KV cache pressure: proportional to batch occupancy.
            kv_cache_usage=min(1.0, running / max(1, self._batcher.max_batch_size)),
            max_batch_size=self._batcher.max_batch_size,
        )
