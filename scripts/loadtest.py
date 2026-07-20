#!/usr/bin/env python3
"""Load generator that reports the metrics that matter for LLM serving.

Deliberately measures TTFT and inter-token latency separately rather than
request duration, for the same reason the server does: a request's wall time is
mostly a function of how many tokens were asked for, so it tells you almost
nothing about whether the service is healthy.

    python scripts/loadtest.py --concurrency 32 --requests 200 --stream

Ramping concurrency and watching where output throughput stops rising is how you
find the real capacity of a replica — that number is your
`target_ongoing_requests`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import httpx


class Result:
    __slots__ = ("ttft", "total", "tokens", "error")

    def __init__(self, ttft: float | None, total: float, tokens: int, error: str | None):
        self.ttft = ttft
        self.total = total
        self.tokens = tokens
        self.error = error


async def one_request(
    client: httpx.AsyncClient, url: str, model: str, max_tokens: int, stream: bool
) -> Result:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Explain continuous batching."}],
        "max_tokens": max_tokens,
        "stream": stream,
    }
    start = time.perf_counter()
    ttft: float | None = None
    tokens = 0

    try:
        if not stream:
            r = await client.post(url, json=payload, timeout=300)
            r.raise_for_status()
            tokens = r.json()["usage"]["completion_tokens"]
            return Result(None, time.perf_counter() - start, tokens, None)

        async with client.stream("POST", url, json=payload, timeout=300) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                delta = json.loads(body)["choices"][0].get("delta", {})
                if delta.get("content"):
                    tokens += 1
                    if ttft is None:
                        ttft = time.perf_counter() - start
        return Result(ttft, time.perf_counter() - start, tokens, None)
    except Exception as exc:  # noqa: BLE001
        return Result(ttft, time.perf_counter() - start, tokens, str(exc))


async def run(args: argparse.Namespace) -> None:
    url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 10)

    async with httpx.AsyncClient(limits=limits) as client:
        async def bounded() -> Result:
            async with sem:
                return await one_request(client, url, args.model, args.max_tokens,
                                         args.stream)

        print(f"→ {args.requests} requests, concurrency {args.concurrency}, "
              f"model={args.model}, stream={args.stream}")
        wall_start = time.perf_counter()
        results = await asyncio.gather(*(bounded() for _ in range(args.requests)))
        wall = time.perf_counter() - wall_start

    ok = [r for r in results if r.error is None]
    failed = [r for r in results if r.error is not None]
    total_tokens = sum(r.tokens for r in ok)

    def pct(values: list[float], p: float) -> float:
        if not values:
            return float("nan")
        ordered = sorted(values)
        idx = min(len(ordered) - 1, int(p * len(ordered)))
        return ordered[idx]

    print(f"\n  wall time            {wall:.2f}s")
    print(f"  ok / failed          {len(ok)} / {len(failed)}")
    print(f"  request throughput   {len(ok) / wall:.1f} req/s")
    print(f"  output throughput    {total_tokens / wall:.0f} tok/s   <- capacity")

    if args.stream:
        ttfts = [r.ttft for r in ok if r.ttft is not None]
        if ttfts:
            print(f"\n  TTFT  p50 {pct(ttfts, 0.50) * 1000:7.1f} ms"
                  f"   p95 {pct(ttfts, 0.95) * 1000:7.1f} ms"
                  f"   p99 {pct(ttfts, 0.99) * 1000:7.1f} ms")
        tpots = [
            (r.total - r.ttft) / (r.tokens - 1)
            for r in ok
            if r.ttft is not None and r.tokens > 1
        ]
        if tpots:
            print(f"  TPOT  p50 {pct(tpots, 0.50) * 1000:7.1f} ms"
                  f"   p95 {pct(tpots, 0.95) * 1000:7.1f} ms"
                  f"   mean {statistics.mean(tpots) * 1000:6.1f} ms")

    durations = [r.total for r in ok]
    if durations:
        print(f"\n  duration p50 {pct(durations, 0.50):.2f}s   p95 {pct(durations, 0.95):.2f}s")

    if failed:
        print(f"\n  first error: {failed[0].error[:200]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", default="llama-3.1-8b")
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--stream", action="store_true")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
