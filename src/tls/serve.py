"""Ray Serve orchestration.

Division of labour:

  ModelDeployment   one replica == one engine == `gpu.count` GPUs. Ray places
                    it on a node with those GPUs free and autoscales the
                    replica count on in-flight request load.
  IngressDeployment the FastAPI edge, CPU-only, scaled independently. It holds
                    handles to the model deployments, not engines.

The split matters. Edge concurrency is cheap and should scale on RPS; model
replicas are expensive and scale on GPU saturation. Fusing them would make you
buy a GPU every time HTTP traffic rose.

Ray is imported lazily so the rest of the platform stays importable without it.
Run with:  serve run tls.serve:app_builder
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

from .config import ModelConfig, load_config
from .engines.base import EngineStats, GenerationChunk, GenerationRequest
from .engines.registry import build_engine
from .router import Router

logger = logging.getLogger(__name__)

# How often the edge refreshes per-replica load stats used for routing.
STATS_REFRESH_INTERVAL_S = 2.0


def _ray_actor_options(model: ModelConfig) -> dict[str, Any]:
    """Translate GPU config into Ray scheduling directives."""
    options: dict[str, Any] = {"num_cpus": 1}
    if model.gpu.count > 0:
        # For tensor-parallel models vLLM spawns its own worker actors, so the
        # replica actor reserves one GPU and the placement group reserves the
        # remaining shards.
        options["num_gpus"] = (
            1 if model.engine.tensor_parallel_size > 1 else model.gpu.count
        )
    if model.gpu.kind:
        # Custom Ray resource advertised by the node via
        #   ray start --resources='{"accelerator_a100-80gb": 8}'
        # This is what pins a 70b model to A100s instead of letting it land on
        # an A10G and OOM at load time.
        options["resources"] = {f"accelerator_{model.gpu.kind}": 0.01}
    return options


def _placement_group_bundles(model: ModelConfig) -> list[dict[str, float]] | None:
    """One bundle per tensor-parallel shard, so Ray reserves every GPU a
    replica needs atomically. Without this, two 4-GPU replicas can each grab 2
    GPUs on a node and deadlock waiting for the others."""
    tp = model.engine.tensor_parallel_size
    if tp <= 1:
        return None
    return [{"GPU": 1, "CPU": 1} for _ in range(tp)]


class DeploymentBackendAdapter:
    """Makes a Ray Serve handle quack like an `Engine`.

    Lets the router and the edge stay unaware of whether they are talking to an
    in-process engine or a remote replica.
    """

    def __init__(self, model_name: str, handle: Any) -> None:
        self.model_name = model_name
        self._handle = handle
        self._stats = EngineStats()

    async def start(self) -> None:  # replicas start themselves
        return None

    async def stop(self) -> None:
        return None

    async def generate(
        self, request: GenerationRequest
    ) -> AsyncIterator[GenerationChunk]:
        # `.options(stream=True)` yields chunks as the replica produces them,
        # rather than buffering the whole completion at the edge.
        gen = self._handle.generate.options(stream=True).remote(request)
        async for chunk in gen:
            yield chunk

    def stats(self) -> EngineStats:
        """Last sampled stats. Synchronous by design — it is called on the
        routing hot path and from metrics scrapes, neither of which can afford
        a round trip to every replica."""
        return self._stats

    async def refresh_stats(self) -> None:
        try:
            self._stats = await self._handle.stats.remote()
        except Exception:  # noqa: BLE001
            logger.debug("stats refresh failed for %s", self.model_name, exc_info=True)


async def _stats_refresh_loop(adapters: list[DeploymentBackendAdapter]) -> None:
    while True:
        await asyncio.sleep(STATS_REFRESH_INTERVAL_S)
        await asyncio.gather(*(a.refresh_stats() for a in adapters))


def build_serve_app(config_path: str | None = None):
    """Build the Ray Serve application graph."""
    from ray import serve  # noqa: PLC0415

    from .api import build_app  # noqa: PLC0415

    config = load_config(config_path)

    # One Router instance shared between graph construction and the running
    # edge, so handles registered in the ingress constructor are visible to the
    # request handlers regardless of startup ordering.
    router = Router(config)
    fastapi_app = build_app(config, router=router)

    @serve.deployment(
        autoscaling_config={
            "min_replicas": 2,
            "max_replicas": 8,
            "target_ongoing_requests": 64,
        },
        ray_actor_options={"num_cpus": 1},
    )
    @serve.ingress(fastapi_app)
    class IngressDeployment:
        """The FastAPI edge. CPU-only; scales on HTTP load, not GPU load."""

        def __init__(self, handles: dict[str, Any]) -> None:
            # Model names like "llama-3.1-8b" are not valid Python identifiers,
            # so handles arrive as a dict rather than kwargs. Ray Serve
            # resolves bound deployments nested inside containers.
            adapters = [
                DeploymentBackendAdapter(name, handle)
                for name, handle in handles.items()
            ]
            for adapter in adapters:
                router.register(adapter.model_name, adapter)
            self._refresher = asyncio.create_task(_stats_refresh_loop(adapters))

        def __del__(self) -> None:
            task = getattr(self, "_refresher", None)
            if task is not None:
                task.cancel()

    @serve.deployment
    class ModelDeployment:
        """One GPU-resident engine replica."""

        def __init__(self, model: ModelConfig) -> None:
            self._model = model
            self._engine = build_engine(model)
            self._start_lock = asyncio.Lock()
            self._started = False

        async def _ensure_started(self) -> None:
            # Model load takes tens of seconds; the lock keeps concurrent first
            # requests from each kicking off their own load.
            if self._started:
                return
            async with self._start_lock:
                if not self._started:
                    await self._engine.start()
                    self._started = True

        async def generate(
            self, request: GenerationRequest
        ) -> AsyncIterator[GenerationChunk]:
            """Ray Serve turns an async generator on a deployment into a
            streaming handle response, so tokens flow to the edge as produced."""
            await self._ensure_started()
            async for chunk in self._engine.generate(request):
                yield chunk

        async def stats(self) -> EngineStats:
            return self._engine.stats()

        async def check_health(self) -> None:
            """Ray calls this periodically; raising marks the replica unhealthy
            and triggers a replacement."""
            await self._ensure_started()

        async def __del__(self) -> None:
            # Ray Serve awaits an async __del__ during graceful shutdown, which
            # is what lets vLLM release GPU memory before the actor dies.
            await self._engine.stop()

    handles = {
        model.name: ModelDeployment.options(
            name=f"model-{model.name}",
            autoscaling_config={
                "min_replicas": model.autoscaling.min_replicas,
                "max_replicas": model.autoscaling.max_replicas,
                "target_ongoing_requests": model.autoscaling.target_ongoing_requests,
                "upscale_delay_s": model.autoscaling.upscale_delay_s,
                "downscale_delay_s": model.autoscaling.downscale_delay_s,
            },
            ray_actor_options=_ray_actor_options(model),
            placement_group_bundles=_placement_group_bundles(model),
            placement_group_strategy=model.gpu.placement_strategy,
            # Model load is slow; give a replica room before declaring failure.
            health_check_period_s=30,
            health_check_timeout_s=300,
            graceful_shutdown_timeout_s=60,
            # Ceiling on requests queued into one replica. Above the engine's
            # own batch limit so vLLM's scheduler — not Serve — decides
            # admission, but bounded so an overloaded replica sheds rather than
            # accumulating unbounded latency.
            max_ongoing_requests=model.engine.max_num_seqs * 2,
        ).bind(model)
        for model in config.models
    }

    return IngressDeployment.bind(handles)


def app_builder(args: dict[str, Any] | None = None):
    """Ray Serve application builder.

    Referenced by import path from the RayService manifest and by
    `serve run tls.serve:app_builder`. A builder rather than a module-level
    Application object so that importing this module never requires Ray.
    """
    args = args or {}
    return build_serve_app(args.get("config_path") or os.environ.get("TLS_CONFIG"))
