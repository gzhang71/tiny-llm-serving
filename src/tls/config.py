"""Configuration: the model registry plus edge settings.

One YAML file describes every model the platform serves and how it should be
placed on GPUs. The same file drives local stub runs, Ray Serve deployment
construction, and the Kubernetes manifests' expectations.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class AutoscalingConfig(BaseModel):
    """Replica autoscaling, applied by Ray Serve.

    `target_ongoing_requests` is the knob that matters: Ray adds replicas when
    the average number of in-flight requests per replica exceeds it. For LLMs
    set it near your engine's comfortable concurrent batch size — too low and
    you scale out while GPUs are half idle, too high and requests queue behind
    a saturated KV cache.
    """

    min_replicas: int = 1
    max_replicas: int = 4
    target_ongoing_requests: int = 16
    upscale_delay_s: float = 10.0
    # Scaling down is the expensive direction: a cold replica pays model load
    # time (tens of seconds for a large model), so decay slowly.
    downscale_delay_s: float = 300.0


class GPUConfig(BaseModel):
    """GPU scheduling intent, honoured by both Ray and Kubernetes."""

    count: int = 1  # GPUs per replica; must equal tensor_parallel_size
    kind: str | None = None  # e.g. "a100-80gb" -> node selector + Ray resource
    # Ray placement group strategy for multi-GPU replicas. STRICT_PACK keeps all
    # shards of a tensor-parallel model on one node so the all-reduce stays on
    # NVLink instead of crossing the network.
    placement_strategy: Literal["PACK", "STRICT_PACK", "SPREAD"] = "STRICT_PACK"


class EngineConfig(BaseModel):
    type: Literal["vllm", "stub"] = "vllm"
    model_path: str | None = None
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    max_model_len: int | None = None
    max_num_seqs: int = 256
    enable_prefix_caching: bool = True
    dtype: str = "auto"
    # Stub-only knobs, ignored by vLLM.
    step_latency: float = 0.01
    max_batch_size: int = 16


class ModelConfig(BaseModel):
    name: str
    aliases: list[str] = Field(default_factory=list)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    gpu: GPUConfig = Field(default_factory=GPUConfig)
    autoscaling: AutoscalingConfig = Field(default_factory=AutoscalingConfig)
    default_max_tokens: int = 512
    # Routed to when this model is unavailable. Must name another model.
    fallback: str | None = None

    @model_validator(mode="after")
    def _check_gpu_matches_tp(self) -> ModelConfig:
        tp = self.engine.tensor_parallel_size
        if self.engine.type == "vllm" and tp != self.gpu.count:
            raise ValueError(
                f"model {self.name}: gpu.count ({self.gpu.count}) must equal "
                f"engine.tensor_parallel_size ({tp}) — each shard needs its own GPU"
            )
        return self


class PlatformConfig(BaseModel):
    models: list[ModelConfig]
    default_model: str | None = None
    # Reject rather than queue forever once the edge is this far behind.
    max_queue_depth: int = 1000
    request_timeout_s: float = 600.0

    @model_validator(mode="after")
    def _check_references(self) -> PlatformConfig:
        names = {m.name for m in self.models}
        if not names:
            raise ValueError("config must define at least one model")
        for m in self.models:
            if m.fallback and m.fallback not in names:
                raise ValueError(f"model {m.name}: unknown fallback {m.fallback!r}")
            if m.fallback == m.name:
                raise ValueError(f"model {m.name}: fallback cannot be itself")
        if self.default_model and self.default_model not in names:
            raise ValueError(f"unknown default_model {self.default_model!r}")
        if self.default_model is None:
            self.default_model = self.models[0].name

        # Aliases share a namespace with real names; a collision would make
        # routing silently ambiguous.
        seen: dict[str, str] = {}
        for m in self.models:
            for key in (m.name, *m.aliases):
                if key in seen:
                    raise ValueError(
                        f"{key!r} is claimed by both {seen[key]!r} and {m.name!r}"
                    )
                seen[key] = m.name
        return self


def load_config(path: str | Path | None = None) -> PlatformConfig:
    path = Path(path or os.environ.get("TLS_CONFIG", "config/models.yaml"))
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    data: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    return PlatformConfig.model_validate(data)
