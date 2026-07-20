"""vLLM adapter.

Wraps `AsyncLLMEngine`, which already does continuous batching, PagedAttention
KV cache management, and prefix caching. Our job is only to translate types and
surface its scheduler stats to the router and to Prometheus.

Requires Linux + CUDA. The import is deferred to `start()` so that importing
this module on a laptop — as the tests and the model registry do — does not
explode.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from .base import Engine, EngineStats, GenerationChunk, GenerationRequest

logger = logging.getLogger(__name__)


class VLLMEngine(Engine):
    def __init__(
        self,
        model_name: str,
        *,
        model_path: str,
        tensor_parallel_size: int = 1,
        # Fraction of *each* GPU's memory vLLM preallocates for weights + KV
        # cache. Leave headroom if anything else shares the device; raise toward
        # 0.95 on a dedicated GPU to buy KV cache, which is what caps your
        # concurrent batch size.
        gpu_memory_utilization: float = 0.90,
        max_model_len: int | None = None,
        max_num_seqs: int = 256,
        enable_prefix_caching: bool = True,
        dtype: str = "auto",
        **extra: Any,
    ) -> None:
        self.model_name = model_name
        self._model_path = model_path
        self._engine: Any = None
        self._args = dict(
            model=model_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            enable_prefix_caching=enable_prefix_caching,
            dtype=dtype,
            disable_log_requests=True,
            **extra,
        )

    async def start(self) -> None:
        from vllm import AsyncLLMEngine  # noqa: PLC0415
        from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: PLC0415

        logger.info("loading %s from %s", self.model_name, self._model_path)
        args = AsyncEngineArgs(**{k: v for k, v in self._args.items() if v is not None})
        self._engine = AsyncLLMEngine.from_engine_args(args)
        logger.info("engine ready: %s", self.model_name)

    async def stop(self) -> None:
        engine, self._engine = self._engine, None
        if engine is not None:
            shutdown = getattr(engine, "shutdown_background_loop", None)
            if shutdown is not None:
                shutdown()

    async def generate(  # type: ignore[override]
        self, request: GenerationRequest
    ) -> AsyncIterator[GenerationChunk]:
        from vllm import SamplingParams as VLLMSamplingParams  # noqa: PLC0415

        if self._engine is None:
            raise RuntimeError("engine not started")

        p = request.params
        sampling = VLLMSamplingParams(
            max_tokens=p.max_tokens,
            temperature=p.temperature,
            top_p=p.top_p,
            stop=p.stop or None,
            seed=p.seed,
        )

        previous = ""
        try:
            async for out in self._engine.generate(
                request.prompt, sampling, request.request_id
            ):
                completion = out.outputs[0]
                # vLLM streams the cumulative text; the wire protocol wants deltas.
                delta = completion.text[len(previous) :]
                previous = completion.text
                if delta:
                    yield GenerationChunk(request.request_id, delta)
                if completion.finish_reason is not None:
                    yield GenerationChunk(
                        request.request_id,
                        "",
                        token_count=0,
                        finish_reason=completion.finish_reason,
                    )
        except BaseException:
            # Client hung up or the task was cancelled: tell vLLM to evict the
            # sequence so the KV cache blocks come back immediately.
            await self._engine.abort(request.request_id)
            raise

    def stats(self) -> EngineStats:
        if self._engine is None:
            return EngineStats()
        # vLLM's scheduler is the source of truth for load-aware routing.
        try:
            sched = self._engine.engine.scheduler[0]
            running, waiting = len(sched.running), len(sched.waiting)
            block_mgr = sched.block_manager
            total = block_mgr.num_total_gpu_blocks
            free = block_mgr.get_num_free_gpu_blocks()
            usage = 1.0 - (free / total) if total else 0.0
        except Exception:  # internals shift between vLLM releases
            logger.debug("could not read vLLM scheduler stats", exc_info=True)
            return EngineStats()
        return EngineStats(
            running=running,
            queued=waiting,
            kv_cache_usage=usage,
            max_batch_size=self._args["max_num_seqs"],
        )
