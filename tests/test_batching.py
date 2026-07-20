"""Tests for the continuous batching scheduler."""

from __future__ import annotations

import asyncio

import pytest

from tls.engines.base import GenerationRequest, SamplingParams
from tls.engines.batching import ContinuousBatcher
from tls.engines.stub import StubEngine


def _req(n: int, max_tokens: int = 5) -> GenerationRequest:
    return GenerationRequest(
        prompt=f"prompt {n}",
        model="test",
        params=SamplingParams(max_tokens=max_tokens),
        request_id=f"req-{n}",
    )


async def _collect(engine: StubEngine, request: GenerationRequest) -> tuple[str, str | None]:
    text, reason = "", None
    async for chunk in engine.generate(request):
        text += chunk.text
        if chunk.finish_reason:
            reason = chunk.finish_reason
    return text, reason


@pytest.fixture
async def engine():
    e = StubEngine("test", max_batch_size=4, step_latency=0.001, max_waiting_time=0.001)
    await e.start()
    yield e
    await e.stop()


async def test_streams_until_finish_reason(engine):
    text, reason = await _collect(engine, _req(1, max_tokens=5))
    assert text
    assert reason == "length"


async def test_respects_max_tokens(engine):
    chunks = [c async for c in engine.generate(_req(2, max_tokens=3)) if c.text]
    assert len(chunks) == 3


async def test_output_is_deterministic_per_request_id(engine):
    first, _ = await _collect(engine, _req(3))
    second, _ = await _collect(engine, _req(3))
    assert first == second


async def test_concurrent_requests_share_a_batch(engine):
    """The point of continuous batching: N concurrent requests should take
    roughly as long as one, not N times as long."""
    loop = asyncio.get_running_loop()
    start = loop.time()
    results = await asyncio.gather(*(_collect(engine, _req(i, 5)) for i in range(4)))
    elapsed = loop.time() - start

    assert len(results) == 4
    assert all(text for text, _ in results)
    # 4 requests x 5 tokens serially would be ~20 steps; batched it is ~5.
    assert elapsed < 0.05, f"took {elapsed:.3f}s — requests were not batched"
    assert engine.stats().max_batch_size == 4


async def test_queues_beyond_max_batch_size(engine):
    """More requests than slots: extras wait, then get admitted as slots free
    up mid-flight rather than after the whole batch drains."""
    tasks = [asyncio.create_task(_collect(engine, _req(100 + i, 5))) for i in range(10)]
    await asyncio.sleep(0.005)
    stats = engine.stats()
    assert stats.running <= 4, "batch exceeded max_batch_size"
    assert stats.running + stats.queued > 0

    results = await asyncio.gather(*tasks)
    assert all(text for text, _ in results)


async def test_batcher_reports_mean_batch_size():
    batcher = ContinuousBatcher(
        lambda req, i: "x", max_batch_size=8, step_latency=0.001, max_waiting_time=0.001
    )
    await batcher.start()
    try:
        reqs = [_req(200 + i, 5) for i in range(6)]

        async def drain(r):
            async for _ in batcher.submit(r):
                pass

        await asyncio.gather(*(drain(r) for r in reqs))
        assert batcher.mean_batch_size() > 1.0, "requests were serialised, not batched"
    finally:
        await batcher.stop()


async def test_cancelled_request_frees_its_slot(engine):
    """Client disconnect mid-stream must evict the sequence."""
    request = _req(300, max_tokens=1000)
    stream = engine.generate(request)
    await stream.__anext__()
    await stream.aclose()

    assert request.cancelled
    await asyncio.sleep(0.01)
    assert engine.stats().running == 0


async def test_stop_string_ends_generation(engine):
    request = GenerationRequest(
        prompt="p",
        model="test",
        params=SamplingParams(max_tokens=100, stop=[" "]),
        request_id="req-stop",
    )
    text, reason = await _collect(engine, request)
    # Every token after the first is prefixed with a space, so it stops at one.
    assert reason == "stop"
    assert " " not in text
