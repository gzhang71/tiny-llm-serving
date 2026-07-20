"""Engine construction from config."""

from __future__ import annotations

from ..config import ModelConfig
from .base import Engine


def build_engine(model: ModelConfig) -> Engine:
    cfg = model.engine
    if cfg.type == "stub":
        from .stub import StubEngine  # noqa: PLC0415

        return StubEngine(
            model.name,
            max_batch_size=cfg.max_batch_size,
            step_latency=cfg.step_latency,
        )

    if cfg.type == "vllm":
        # Imported lazily: pulling in vLLM costs seconds and requires CUDA.
        from .vllm_engine import VLLMEngine  # noqa: PLC0415

        if not cfg.model_path:
            raise ValueError(f"model {model.name}: engine.model_path is required for vllm")
        return VLLMEngine(
            model.name,
            model_path=cfg.model_path,
            tensor_parallel_size=cfg.tensor_parallel_size,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            max_model_len=cfg.max_model_len,
            max_num_seqs=cfg.max_num_seqs,
            enable_prefix_caching=cfg.enable_prefix_caching,
            dtype=cfg.dtype,
        )

    raise ValueError(f"unknown engine type {cfg.type!r}")
