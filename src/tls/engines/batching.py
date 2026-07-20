"""Continuous batching scheduler.

vLLM implements this internally, so `VLLMEngine` does not use this module. It
exists because the platform needs a batching engine that runs without a GPU —
and because the scheduling policy here is the one worth understanding when you
tune the real thing.

Static batching waits for N requests, runs them to completion together, and
every slot idles until the longest sequence finishes. Continuous batching
instead admits and evicts at *token* granularity: on every decode step, finished
sequences leave the batch and waiting ones take their place immediately. That is
the single biggest throughput win in LLM serving, and it is why a request that
arrives mid-generation does not wait for the batch ahead of it to drain.

The admission policy below is FCFS with a running-batch cap, which is what vLLM
does by default. The knobs that matter:

  max_batch_size   how many sequences decode concurrently. Higher = more
                   throughput, worse per-request latency, more KV cache.
  max_waiting_time how long the loop lingers to accumulate an initial batch
                   when idle. Trades TTFT for batch efficiency.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from .base import GenerationChunk, GenerationRequest


@dataclass
class _Sequence:
    """One request's state while it lives inside the batch."""

    request: GenerationRequest
    queue: asyncio.Queue[GenerationChunk | None] = field(default_factory=asyncio.Queue)
    generated: int = 0
    admitted_at: float | None = None
    done: bool = False


# A step function produces the next token's text for a sequence, or None when
# the sequence should stop. This is the seam where a real model would go.
StepFn = Callable[[GenerationRequest, int], "str | None"]


class ContinuousBatcher:
    """Runs a single decode loop over a dynamically changing batch."""

    def __init__(
        self,
        step_fn: StepFn,
        *,
        max_batch_size: int = 16,
        max_waiting_time: float = 0.005,
        step_latency: float = 0.01,
    ) -> None:
        self._step_fn = step_fn
        self._max_batch_size = max_batch_size
        self._max_waiting_time = max_waiting_time
        self._step_latency = step_latency

        self._waiting: deque[_Sequence] = deque()
        self._running: list[_Sequence] = []
        self._loop_task: asyncio.Task[None] | None = None
        self._wakeup = asyncio.Event()
        self._batch_size_samples: list[int] = []

    # -- lifecycle ---------------------------------------------------------

    async def start(self) -> None:
        if self._loop_task is None:
            self._loop_task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        if self._loop_task is not None:
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
            self._loop_task = None
        # Unblock anyone still awaiting chunks.
        for seq in [*self._running, *self._waiting]:
            seq.queue.put_nowait(None)
        self._running.clear()
        self._waiting.clear()

    # -- submission --------------------------------------------------------

    async def submit(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        seq = _Sequence(request=request)
        self._waiting.append(seq)
        self._wakeup.set()
        try:
            while True:
                chunk = await seq.queue.get()
                if chunk is None:  # engine shut down under us
                    return
                yield chunk
                if chunk.finish_reason is not None:
                    return
        finally:
            # Covers client disconnect mid-stream: mark cancelled so the decode
            # loop drops the sequence on its next pass rather than burning GPU
            # time producing tokens into a queue nobody reads.
            request.cancelled = True
            seq.done = True

    # -- scheduler ---------------------------------------------------------

    def _admit(self) -> None:
        """Move waiting sequences into the running batch while there is room."""
        while self._waiting and len(self._running) < self._max_batch_size:
            seq = self._waiting.popleft()
            if seq.request.cancelled:
                continue
            seq.admitted_at = time.monotonic()
            self._running.append(seq)

    async def _run_loop(self) -> None:
        while True:
            if not self._running and not self._waiting:
                # Fully idle: sleep until something arrives. No busy spin.
                self._wakeup.clear()
                await self._wakeup.wait()
                # Linger briefly so a burst forms one batch instead of N batches
                # of one. This is the TTFT-vs-throughput dial.
                if self._max_waiting_time > 0:
                    await asyncio.sleep(self._max_waiting_time)

            self._admit()
            if not self._running:
                continue

            # One decode step across the whole batch. A real engine does this as
            # a single fused forward pass; cost is ~flat in batch size until the
            # GPU saturates, which is exactly why batching pays.
            await asyncio.sleep(self._step_latency)
            self._batch_size_samples.append(len(self._running))

            still_running: list[_Sequence] = []
            for seq in self._running:
                if seq.request.cancelled or seq.done:
                    continue  # evicted; its slot is free this same step

                text = self._step_fn(seq.request, seq.generated)
                hit_limit = seq.generated + 1 >= seq.request.params.max_tokens

                if text is None or hit_limit:
                    if text is not None:
                        seq.generated += 1
                        seq.queue.put_nowait(
                            GenerationChunk(seq.request.request_id, text)
                        )
                    reason = "length" if text is not None and hit_limit else "stop"
                    seq.queue.put_nowait(
                        GenerationChunk(seq.request.request_id, "", 0, finish_reason=reason)
                    )
                    seq.done = True
                    continue

                seq.generated += 1
                seq.queue.put_nowait(GenerationChunk(seq.request.request_id, text))
                still_running.append(seq)

            self._running = still_running

    # -- introspection -----------------------------------------------------

    @property
    def running(self) -> int:
        return len(self._running)

    @property
    def queued(self) -> int:
        return len(self._waiting)

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    def mean_batch_size(self) -> float:
        if not self._batch_size_samples:
            return 0.0
        return sum(self._batch_size_samples) / len(self._batch_size_samples)
