"""Router and config-validation tests."""

from __future__ import annotations

import pytest

from tls.config import PlatformConfig, load_config
from tls.engines.base import Engine, EngineStats
from tls.router import ModelNotFound, NoHealthyBackend, Router


class FakeEngine(Engine):
    """An engine that reports whatever load we tell it to."""

    def __init__(self, name: str, running: int = 0, queued: int = 0, kv: float = 0.0):
        self.model_name = name
        self._stats = EngineStats(running=running, queued=queued, kv_cache_usage=kv,
                                  max_batch_size=16)

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    def generate(self, request):  # pragma: no cover - not exercised here
        raise NotImplementedError

    def stats(self) -> EngineStats:
        return self._stats


@pytest.fixture
def config() -> PlatformConfig:
    return load_config("config/local.yaml")


# -- name resolution -------------------------------------------------------


def test_resolves_alias_to_canonical_name(config):
    router = Router(config)
    assert router.resolve("gpt-4").name == "llama-3.1-70b"
    assert router.resolve("fast").name == "llama-3.1-8b"


def test_resolves_none_to_default_model(config):
    assert Router(config).resolve(None).name == "llama-3.1-8b"


def test_unknown_name_raises(config):
    with pytest.raises(ModelNotFound):
        Router(config).resolve("nope")


# -- backend selection -----------------------------------------------------


def test_picks_least_loaded_backend(config):
    router = Router(config)
    busy = router.register("llama-3.1-8b", FakeEngine("busy", running=15, queued=8))
    idle = router.register("llama-3.1-8b", FakeEngine("idle", running=1, queued=0))
    _, chosen = router.pick("llama-3.1-8b")
    assert chosen is idle and chosen is not busy


def test_queue_depth_outweighs_running_count(config):
    """A replica with a full batch but no queue beats one with a short batch
    and a backlog — queued work is what actually costs latency."""
    router = Router(config)
    full_batch = router.register("llama-3.1-8b", FakeEngine("a", running=16, queued=0))
    router.register("llama-3.1-8b", FakeEngine("b", running=2, queued=5))
    _, chosen = router.pick("llama-3.1-8b")
    assert chosen is full_batch


def test_kv_cache_pressure_breaks_ties(config):
    router = Router(config)
    router.register("llama-3.1-8b", FakeEngine("hot", running=4, kv=0.95))
    cool = router.register("llama-3.1-8b", FakeEngine("cool", running=4, kv=0.10))
    _, chosen = router.pick("llama-3.1-8b")
    assert chosen is cool


# -- fallback --------------------------------------------------------------


def test_falls_back_to_configured_model(config):
    router = Router(config)
    router.register("llama-3.1-8b", FakeEngine("small"))
    down = router.register("llama-3.1-70b", FakeEngine("big"))
    down.healthy = False

    model, _ = router.pick("llama-3.1-70b")
    assert model.name == "llama-3.1-8b"


def test_raises_when_nothing_healthy(config):
    router = Router(config)
    for name in ("llama-3.1-8b", "llama-3.1-70b"):
        backend = router.register(name, FakeEngine(name))
        backend.healthy = False
    with pytest.raises(NoHealthyBackend):
        router.pick("llama-3.1-70b")


def test_no_backends_registered_raises(config):
    with pytest.raises(NoHealthyBackend):
        Router(config).pick("llama-3.1-8b")


# -- config validation -----------------------------------------------------


def test_rejects_gpu_count_mismatched_with_tensor_parallel():
    """The most expensive misconfiguration to discover at runtime: a 4-way
    tensor-parallel model scheduled onto 1 GPU."""
    with pytest.raises(ValueError, match="must equal"):
        PlatformConfig.model_validate({
            "models": [{
                "name": "m",
                "engine": {"type": "vllm", "model_path": "x", "tensor_parallel_size": 4},
                "gpu": {"count": 1},
            }]
        })


def test_rejects_unknown_fallback():
    with pytest.raises(ValueError, match="unknown fallback"):
        PlatformConfig.model_validate({
            "models": [{"name": "a", "engine": {"type": "stub"}, "fallback": "ghost"}]
        })


def test_rejects_self_fallback():
    with pytest.raises(ValueError, match="cannot be itself"):
        PlatformConfig.model_validate({
            "models": [{"name": "a", "engine": {"type": "stub"}, "fallback": "a"}]
        })


def test_rejects_alias_collision():
    with pytest.raises(ValueError, match="claimed by both"):
        PlatformConfig.model_validate({
            "models": [
                {"name": "a", "engine": {"type": "stub"}, "aliases": ["shared"]},
                {"name": "b", "engine": {"type": "stub"}, "aliases": ["shared"]},
            ]
        })


def test_rejects_unknown_default_model():
    with pytest.raises(ValueError, match="unknown default_model"):
        PlatformConfig.model_validate({
            "models": [{"name": "a", "engine": {"type": "stub"}}],
            "default_model": "b",
        })


def test_production_config_is_valid():
    """The shipped GPU config must actually parse, including its TP/GPU
    consistency rules."""
    config = load_config("config/models.yaml")
    assert {m.name for m in config.models} == {"llama-3.1-8b", "llama-3.1-70b"}
    big = next(m for m in config.models if m.name == "llama-3.1-70b")
    assert big.engine.tensor_parallel_size == big.gpu.count == 4
    assert big.gpu.placement_strategy == "STRICT_PACK"
