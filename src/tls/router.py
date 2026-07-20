"""Multi-model routing.

Two jobs:

1. Name resolution — map whatever the client asked for ("gpt-4o-mini", an
   alias, or nothing at all) onto a model this platform actually serves,
   falling back when the target is unhealthy.
2. Backend selection — pick which engine handle serves the request when a model
   has several.

The selection policy is least-loaded rather than round-robin. For LLM serving
that difference is large: request costs vary by orders of magnitude (a 20-token
classification vs. a 4k-token summary), so round-robin routinely parks a long
generation behind another long generation while a replica sits idle. Queue depth
plus KV-cache pressure is a far better signal than request count.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from .config import ModelConfig, PlatformConfig
from .engines.base import Engine, EngineStats

logger = logging.getLogger(__name__)


class ModelNotFound(LookupError):
    """Requested model is not in the registry."""


class NoHealthyBackend(RuntimeError):
    """Model is known but has no replica able to take work."""


@dataclass
class Backend:
    """One servable replica of a model."""

    engine: Engine
    healthy: bool = True

    def stats(self) -> EngineStats:
        return self.engine.stats()

    def load_score(self) -> float:
        """Lower is better. Queued work dominates because a queued request pays
        full latency, while an extra running sequence is nearly free until the
        KV cache fills."""
        s = self.stats()
        capacity = max(1, s.max_batch_size)
        return (s.queued * 2.0) + (s.running / capacity) + s.kv_cache_usage


class Router:
    def __init__(self, config: PlatformConfig) -> None:
        self._config = config
        self._models: dict[str, ModelConfig] = {m.name: m for m in config.models}
        self._backends: dict[str, list[Backend]] = {m.name: [] for m in config.models}
        # name or alias -> canonical name
        self._aliases: dict[str, str] = {}
        for m in config.models:
            self._aliases[m.name] = m.name
            for alias in m.aliases:
                self._aliases[alias] = m.name

    # -- registration ------------------------------------------------------

    def register(self, model_name: str, engine: Engine) -> Backend:
        if model_name not in self._models:
            raise ModelNotFound(model_name)
        backend = Backend(engine=engine)
        self._backends[model_name].append(backend)
        return backend

    # -- resolution --------------------------------------------------------

    def resolve(self, requested: str | None) -> ModelConfig:
        """Canonicalise a requested model name. Raises ModelNotFound."""
        if not requested:
            assert self._config.default_model  # set by config validation
            return self._models[self._config.default_model]
        canonical = self._aliases.get(requested)
        if canonical is None:
            raise ModelNotFound(requested)
        return self._models[canonical]

    def pick(self, requested: str | None) -> tuple[ModelConfig, Backend]:
        """Resolve a name and choose a backend, following the fallback chain.

        Returns the model actually selected, which may differ from the one
        requested if a fallback was taken — callers should report that model
        back to the client rather than the requested one.
        """
        model = self.resolve(requested)
        visited: set[str] = set()

        while model.name not in visited:
            visited.add(model.name)
            backend = self._least_loaded(self._backends[model.name])
            if backend is not None:
                return model, backend
            if model.fallback is None:
                break
            logger.warning(
                "no healthy backend for %s, falling back to %s",
                model.name,
                model.fallback,
            )
            model = self._models[model.fallback]

        raise NoHealthyBackend(model.name)

    @staticmethod
    def _least_loaded(backends: Sequence[Backend]) -> Backend | None:
        healthy = [b for b in backends if b.healthy]
        if not healthy:
            return None
        return min(healthy, key=Backend.load_score)

    # -- introspection -----------------------------------------------------

    @property
    def models(self) -> list[ModelConfig]:
        return list(self._models.values())

    def backends_for(self, model_name: str) -> list[Backend]:
        return list(self._backends.get(model_name, []))

    def health(self) -> dict[str, bool]:
        """Per-model: is at least one backend able to serve?"""
        return {
            name: any(b.healthy for b in backends)
            for name, backends in self._backends.items()
        }
