# tiny-llm-serving

An LLM serving platform with an OpenAI-compatible API: FastAPI at the edge, Ray
Serve for orchestration and autoscaling, vLLM as the engine, on Kubernetes, with
Prometheus and Grafana.

Streaming, continuous batching, multi-model routing, and GPU scheduling are the
four things it is actually built around.

```
          ┌──────────────────────────────────────────────────────┐
client ──►│ FastAPI edge  (CPU, scales on RPS)                   │
          │   OpenAI protocol · SSE streaming · routing · metrics│
          └───────────────┬──────────────────────────────────────┘
                          │  Ray Serve handles (streaming)
          ┌───────────────▼──────────────┐  ┌────────────────────┐
          │ model-llama-3.1-8b           │  │ model-llama-3.1-70b│
          │ 1 GPU/replica · 2–12 replicas│  │ 4 GPUs TP · 1–3    │
          │ vLLM: continuous batching    │  │ vLLM: STRICT_PACK  │
          └──────────────────────────────┘  └────────────────────┘
                     A10G node pool              A100 node pool
```

The edge and the engines scale on different signals on purpose. HTTP concurrency
is cheap; GPU replicas are expensive and slow to start. Fusing them would make
you buy a GPU every time HTTP traffic rose.

## Run it without a GPU

The platform layer is fully exercised by a stub engine that runs the real
continuous batching scheduler and streams real SSE — only the forward pass is
faked. Routing, streaming, batching, metrics, health, and fallback all behave as
they do in production.

```bash
make install
make test          # 38 tests
make run-local     # :8000, stub engines
```

```bash
curl -N localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"fast","messages":[{"role":"user","content":"hi"}],
       "max_tokens":20,"stream":true}'
```

Any OpenAI client works against it:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
for chunk in client.chat.completions.create(
    model="gpt-4",                      # alias → llama-3.1-70b
    messages=[{"role": "user", "content": "hi"}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="")
```

## The four features

### Streaming

SSE, OpenAI chunk format, deltas rather than cumulative text. Two details that
are easy to get wrong and painful to debug:

- **Client disconnect aborts generation.** `_stream_chat` polls
  `request.is_disconnected()` and stops pulling; the generator's `finally` marks
  the request cancelled so the scheduler frees the batch slot on its next step.
  Without this a user closing a tab keeps burning GPU time to the end of
  `max_tokens`.
- **Proxies must not buffer.** The response sets `X-Accel-Buffering: no`, and
  the ingress sets `proxy-buffering: off`. Miss either and the whole stream
  arrives at once, which looks exactly like "streaming is broken".

### Batching

vLLM does continuous batching internally. `src/tls/engines/batching.py`
implements it independently — that is what makes the behaviour observable
without a GPU, and it is the policy worth understanding before you tune the real
thing.

Static batching runs a fixed group to completion and idles every slot until the
longest sequence finishes. Continuous batching admits and evicts at *token*
granularity: finished sequences leave the batch mid-flight and waiting ones take
their place on the very next decode step.

Measured locally against the stub, 32 tokens per request:

| Concurrency | Output throughput | TTFT p50 | TPOT p50 |
|------------:|------------------:|---------:|---------:|
| 1           | 87 tok/s          | 19.8 ms  | 11.0 ms  |
| 16          | **1366 tok/s**    | 24.8 ms  | 11.2 ms  |

15.7× the throughput with per-token latency essentially unchanged. That flat
TPOT column is the whole point: batched sequences decode in one fused pass, so
throughput scales while each user's stream keeps the same speed.

```bash
make load C=1 N=32
make load C=16 N=64
```

Ramp concurrency until output throughput stops rising — that number is your
`target_ongoing_requests`.

### Multi-model routing

`src/tls/router.py`. Aliases (`gpt-4` → `llama-3.1-70b`), a default model, and
**least-loaded** backend selection rather than round-robin.

Round-robin is a poor fit here because request costs vary by orders of magnitude
— a 20-token classification and a 4000-token summary are the same "one request"
— so it routinely parks a long generation behind another while a replica sits
idle. The score weights queue depth heaviest, then batch occupancy, then KV
cache pressure:

```python
(queued * 2.0) + (running / max_batch_size) + kv_cache_usage
```

A queued request pays full latency; an extra running sequence is nearly free
until the KV cache fills.

Models can declare a `fallback`. When the 70b pool is down, requests are served
by the 8b model and the response reports the model that *actually* served it —
plus a `tls_routing_fallbacks_total` increment, because silently degraded
quality is worth alerting on.

### GPU scheduling

Four layers have to agree, and a mismatch at any one of them shows up as a pod
that never schedules or a replica that OOMs at load:

| Layer | Mechanism |
|---|---|
| Config | `gpu.count` must equal `tensor_parallel_size` — validated at load, not at 3am |
| Ray | `num_gpus`, custom `accelerator_*` resources to pin a model to a GPU class |
| Ray placement groups | one bundle per TP shard, `STRICT_PACK` so shards share NVLink |
| Kubernetes | `nvidia.com/gpu` limits, node selectors, taints, device plugin |

`STRICT_PACK` matters more than it looks: every decode step of a tensor-parallel
model does an all-reduce across shards. Let those shards land on different nodes
and step time is dominated by network round trips.

The placement-group bundles also prevent a real deadlock — without atomic
reservation, two 4-GPU replicas can each grab 2 GPUs on a node and wait forever
for the other's.

## Autoscaling

Three nested loops, each necessarily slower than the one inside it:

1. **Ray Serve replicas** — seconds. Scales on in-flight requests per replica,
   bounded by GPUs already in the cluster.
2. **KubeRay cluster autoscaler** — adds Ray worker pods when Serve wants a
   replica no node can host.
3. **Cluster autoscaler** — adds GPU nodes when worker pods go Pending. Minutes:
   provisioning, image pull, then weight load.

Invert that ordering and you provision nodes for demand an inner loop was about
to absorb.

**Do not autoscale LLM serving on GPU utilization.** Decode is
memory-bandwidth-bound, so an engine pegs the GPU near 100% whether it is
serving 2 requests or 200 — the signal carries almost no information about
headroom. `deploy/k8s/autoscaling.yaml` scales on KV cache occupancy, queue
depth, and p95 TTFT instead. KV cache is the real ceiling: vLLM begins
preempting and recomputing sequences when it fills, and throughput collapses
while GPU% still reads fine.

Scale-down is deliberately slow (`downscale_delay_s: 300`, one pod per 5 min).
Releasing a replica throws away a loaded model, and aggressive scale-down is the
usual cause of autoscaler oscillation on slow-starting workloads.

## Observability

```bash
make observability   # Prometheus :9090, Grafana :3000
```

Request duration is nearly meaningless for LLMs — it mostly measures how many
tokens were requested. The metrics that matter are split:

| Metric | Meaning |
|---|---|
| `tls_time_to_first_token_seconds` | Perceived responsiveness. Queueing + prefill. |
| `tls_time_per_output_token_seconds` | Perceived typing speed. Batch size + bandwidth. |
| `tls_engine_kv_cache_usage_ratio` | The real capacity ceiling. |
| `tls_engine_queued_requests` | Backlog — the autoscaling signal. |
| `tls_routing_fallbacks_total` | Silent quality degradation. |

TPOT deliberately excludes the first token, whose cost is prefill and is already
captured by TTFT; averaging them together hides both signals.

The dashboard (`deploy/grafana/`) pins each model to a fixed hue via explicit
overrides rather than Grafana's default by-order palette — otherwise filtering
to one model repaints the survivor and the colors quietly stop meaning anything.
Alerts and recording rules are in `deploy/k8s/monitoring.yaml`.

## Deploying to a GPU cluster

```bash
helm install kuberay-operator kuberay/kuberay-operator -n ray-system --create-namespace
helm install kube-prometheus-stack prometheus-community/kube-prometheus-stack -n monitoring --create-namespace

docker build -f docker/Dockerfile -t <registry>/tiny-llm-serving:0.1.0 .
docker push <registry>/tiny-llm-serving:0.1.0
# set that image in deploy/k8s/rayservice.yaml

make deploy
```

`RayService` rather than `RayCluster` is chosen for zero-downtime upgrades: on a
spec change KubeRay stands up a second cluster, waits for health, shifts
traffic, then tears down the old one. When a replica takes a minute to load
weights, in-place rolling updates are not viable.

## Layout

```
src/tls/
  api.py                 FastAPI edge: OpenAI protocol, SSE, metrics
  router.py              alias resolution, least-loaded selection, fallback
  config.py              model registry + validation
  metrics.py             Prometheus instrumentation (TTFT/TPOT)
  protocol.py            OpenAI-compatible schemas
  serve.py               Ray Serve deployments, GPU placement
  engines/
    base.py              the Engine contract everything else talks to
    batching.py          continuous batching scheduler
    vllm_engine.py       production engine (Linux + CUDA)
    stub.py              GPU-free engine, same interface
deploy/k8s/              RayService, GPU pools, autoscaling, monitoring
deploy/grafana/          dashboard
docker/                  image + local observability stack
scripts/loadtest.py      TTFT/TPOT-aware load generator
```

Everything above the engine layer talks only to the `Engine` ABC. That is what
lets the same code path run against a stub on a laptop and vLLM on an A100.

## What is verified, and what is not

Tested and measured on this machine: the edge, streaming, continuous batching,
routing and fallback, config validation, metrics, and the throughput numbers
above — all against stub engines.

**Not executed:** `vllm_engine.py`, `serve.py`, the Dockerfile, and every
Kubernetes manifest. They were written against the vLLM 0.6 / Ray 2.35 APIs but
have never been run — no GPU here, and vLLM does not install on macOS. Treat the
GPU path as reviewed-but-unproven code: expect to tune `max_num_seqs`,
`gpu_memory_utilization`, and the autoscaling thresholds for your actual
hardware, and expect at least one API-drift fix in `VLLMEngine.stats()`, which
reads vLLM scheduler internals that move between releases.
