<div align="center">

# PageServe

**An LLM inference engine built from scratch in readable PyTorch.**
Continuous batching over a paged KV cache, prefix caching, preemption and speculative decoding.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Transformers](https://img.shields.io/badge/Transformers-4.51%20to%205.x-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![Colab](https://img.shields.io/badge/Colab-T4%20%7C%20L4%20%7C%20A100-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](colab/PageServe_Colab.ipynb)

[Quick start](#quick-start) · [Colab](#running-on-a-colab-gpu) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [API](#api-reference) · [Configuration](#configuration)

</div>

---

## Overview

Serving an LLM through a plain `model.generate()` wrapper leaves most of the GPU idle:

1. **One request at a time.** Decoding a single token for a single sequence is memory-bandwidth bound. The GPU streams every weight to produce one token, so serving 32 users costs close to 32 times the latency of one.
2. **Static batching wastes work.** Padding requests into a fixed batch forces every request to wait for the longest prompt and the longest output.
3. **Contiguous KV caches fragment memory.** Reserving `max_length` of KV per sequence leaves most of it unused, which limits how many sequences fit at once.

PageServe addresses these problems with the same techniques used by production engines such as vLLM, SGLang and TGI. Each mechanism is implemented step by step in plain PyTorch so it can be read, tested and measured in isolation.

## Features

| Capability | Description |
|---|---|
| Continuous batching | Each scheduler step packs all running work (prefill chunks for new prompts plus one decode token per running sequence) into a single forward pass. Requests join and leave the batch between steps. |
| Paged KV cache | K/V tensors live in fixed-size blocks inside one pre-allocated pool. A custom attention backend for HuggingFace models reads and writes the pool through per-sequence block tables. No per-sequence `past_key_values`. |
| Chunked prefill | Long prompts are split across steps so they cannot stall in-flight decodes. |
| Automatic prefix caching | Full blocks are content-hashed with radix-tree semantics. Requests sharing a prompt prefix reuse its KV instead of recomputing it. |
| Preemption | When the pool is full, the newest request is swapped to pinned CPU memory or dropped for recompute, so the engine degrades gracefully instead of running out of memory. |
| Speculative decoding | N-gram (prompt lookup) or draft-model proposals, verified in one batched pass. Output is identical to greedy decoding. |
| Streaming API | Server-Sent Events on the native `/generate` endpoint and an OpenAI-compatible `/v1/completions` endpoint. Client disconnects release KV memory. |
| Measurement | Client-side TTFT, TPOT, ITL and E2E latency (p50 to p99), goodput, GPU utilisation and memory. Open-loop Poisson or closed-loop load with reproducible seeded workloads. |
| Portability | Runs on CUDA (T4, L4, A100), Apple MPS and CPU. Tested against Transformers 4.51 and 5.x. |

## Results at a glance

NVIDIA T4 (Colab), `Qwen2.5-1.5B-Instruct`, fp16. Full results in [`benchmarks/published/`](benchmarks/published).

| Benchmark | Baseline | PageServe | Improvement |
|---|---|---|---|
| Offline throughput vs. HF sequential | 27.5 tok/s | 780 tok/s | 28x |
| Offline throughput vs. HF static batching | 277 tok/s | 780 tok/s | 2.8x |
| Prefix caching, shared 1k-token system prompt | caching off | caching on | 1.9x |
| N-gram speculation, copy-heavy output | no speculation | n-gram | 1.5x |
| Serving capacity | 0.14 req/s | 3.7 req/s | 26x |

All requests met the SLO up to 4 req/s. N-gram speculation shows no gain on free-form chat, as expected. fp16 accuracy matches HuggingFace's own (99.7% top-1 agreement with fp32).

---

## Quick start

```bash
git clone https://github.com/TryingtobeingNikhil/vLLM_Inference_Engine.git
cd vLLM_Inference_Engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Start the engine on port 8001:

```bash
MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct python -m uvicorn inference_engine.server.app_v2:app --port 8001
```

Stream a completion:

```bash
curl -N localhost:8001/generate -H 'content-type: application/json' \
  -d '{"prompt": "Explain paged attention in one sentence.", "max_new_tokens": 64, "stream": true}'
```

The Phase 1 baseline (sequential HuggingFace `generate()`) runs the same way on port 8000:

```bash
python -m uvicorn inference_engine.server.app:app --port 8000
```

## Running on a Colab GPU

Open [`colab/PageServe_Colab.ipynb`](colab/PageServe_Colab.ipynb) in Colab, select a T4, L4 or A100 runtime and choose **Run all**. The notebook:

1. Clones the repository and runs [`scripts/colab_setup.sh`](scripts/colab_setup.sh), which keeps Colab's CUDA build of PyTorch and installs the remaining dependencies.
2. Runs the unit tests and the GPU smoke test ([`scripts/gpu_smoke_test.py`](scripts/gpu_smoke_test.py)), which performs exact-match checks of every engine feature on the GPU plus a real-model sanity check.
3. Runs the offline ablation and the serving benchmark with a model sized to the GPU.
4. Renders charts and tables and packages the results for download.

| GPU | Default model | Precision |
|---|---|---|
| T4 | `Qwen2.5-1.5B-Instruct` | fp16 (T4 has no bf16) |
| L4 | `Qwen2.5-3B-Instruct` | bf16 |
| A100 | `Qwen2.5-7B-Instruct` | bf16 |

The KV pool is sized automatically from free GPU memory.

To run the same steps from a terminal:

```bash
bash scripts/colab_setup.sh
python scripts/gpu_smoke_test.py
python -m benchmarks.bench_offline
python -m benchmarks.bench_serving
python -m benchmarks.plot_results results/*.json
```

---

## Architecture

```
 client ──► FastAPI (app_v2.py) ──► RequestQueue (FIFO, timeouts, backpressure)
                                          │
                  ┌───────────────────────▼─────────────────────────────┐
                  │ ContinuousBatchingScheduler (one step):             │
                  │  1. plan    decodes: 1 token each (+k speculative)  │
                  │             prefills: next chunk, ≤ token budget    │
                  │             admit new requests if blocks allow      │
                  │             (prefix-cache hits shared, not redone)  │
                  │             out of blocks? preempt newest: swap/    │
                  │             recompute                               │
                  │  2. execute ONE packed forward pass (worker thread) │
                  │  3. apply   append/verify tokens, stream them,      │
                  │             publish full blocks to prefix cache,    │
                  │             finish + free                           │
                  └──────┬───────────────────────────────▲──────────────┘
                         │ SequenceInputs                │ sampled tokens
                  ┌──────▼───────────────────────────────┴──────────────┐
                  │ ModelRunner: pack tokens → [1, T], positions,       │
                  │   slot mapping; HF model with the paged attention   │
                  │   backend; logits only where sampled                │
                  └──────┬──────────────────────────────────────────────┘
                         │ write new K/V / gather context via block tables
                  ┌──────▼─────────────────────┐  swap  ┌───────────────┐
                  │ PagedKVCacheManager        │ ◄────► │ CPUSwapManager│
                  │ [layers, blocks, 16, H, D] │        │ (pinned RAM)  │
                  └──────▲─────────────────────┘        └───────────────┘
                         │ block tables, ref counts, content hashes
                  ┌──────┴─────────────────────┐
                  │ BlockAllocator + prefix    │
                  │ cache (LRU of freed blocks)│
                  └────────────────────────────┘
```

### Unified scheduling state

Each sequence tracks `num_computed_tokens`: the number of its tokens that already have K/V in the pool. Every step processes some uncomputed tokens. That is many tokens for a prefill chunk, exactly one for a decode, and all of them again after a recompute preemption. Whenever a step reaches the last token, its logits predict the next one.

Prefill, chunked prefill, decode and recompute are therefore the same operation, which is what allows a single forward pass to mix them. See [`sequence.py`](inference_engine/engine/sequence.py).

### Packed batches and paged attention

The model runner concatenates every scheduled token into a single `[1, T]` batch with explicit `position_ids`, so no padding flows through the MLP layers. HuggingFace models dispatch attention through a registry, and PageServe registers its own backend in [`attention_wrapper.py`](inference_engine/engine/attention_wrapper.py).

Each layer passes the new keys and values to the backend, which scatters them into the pool at each token's slot (`block_table[pos // 16] * 16 + pos % 16`) and attends each query to its sequence's context through the block table:

- **Short queries** (decode, speculative verification): all sequences are batched. Contexts are gathered and processed with one masked SDPA call using fp32 accumulation. GQA is handled by folding query heads into the query axis.
- **Long queries** (prefill chunks): one fused `scaled_dot_product_attention` call per sequence.

This is a readable reference implementation. Production engines replace the gather step with a fused kernel (PagedAttention, FlashInfer) that reads the pool in place.

### Prefix caching

A full block's hash is `hash(parent_hash, its 16 tokens)`, so each hash identifies the entire prefix up to that block, forming a radix tree over blocks. New requests walk their prompt block by block and share every hit through reference counting.

Only full blocks are shared, and each sequence writes only to its private last block, so copy-on-write is unnecessary. Freed blocks retain their contents in an LRU pool until the memory is needed. See [`block_allocator.py`](inference_engine/engine/block_allocator.py).

### Preemption

Admission is first-come, first-served; preemption is last-in, first-out. When a running sequence cannot grow, the most recently arrived sequence is preempted. If it is decoding, it is swapped to a pinned CPU pool. Otherwise its blocks are released and it re-prefills later, which is usually inexpensive because its blocks remain in the prefix cache. No new requests are admitted while swapped sequences are waiting.

### Speculative decoding

Decoding is bandwidth bound, so verifying five tokens costs roughly the same as generating one. A proposer guesses `k` tokens, the target model scores `[last, d1..dk]` in a single pass, and drafts are accepted while they match the target's greedy choice, plus one additional bonus token. Output is identical to greedy decoding. See [`spec_decode.py`](inference_engine/engine/spec_decode.py).

| Method | Description |
|---|---|
| `SPECULATIVE_METHOD=ngram` | Prompt lookup. Continues the most recent earlier occurrence of the last `n` tokens. No extra model cost; effective for summarisation, RAG and code edits. |
| `SPECULATIVE_METHOD=draft` | A small model from the same family (for example `Qwen2.5-0.5B` for `Qwen2.5-7B`) with its own paged pool that shares the target's block tables. |

Speculation is most effective when the GPU is latency bound (small batches). At large batch sizes decoding becomes compute bound and verification competes with other requests. Speculation currently applies to greedy requests only.

---

## Project structure

```
inference_engine/
├── config.py                 # All tunables; every field overridable by env var
├── models/loader.py          # Direct-to-GPU loading, dtype auto (bf16/fp16/fp32), EOS ids
├── engine/
│   ├── sequential.py         # Phase 1: naive prefill → decode loop (+ streaming)
│   ├── sequence.py           # Per-request state, SamplingParams, latency metrics
│   ├── request_queue.py      # FIFO queue: timeouts, cancellation, backpressure
│   ├── scheduler.py          # Continuous batching: plan → execute → apply
│   ├── model_runner.py       # Packed batched forward pass, KV pool auto-sizing
│   ├── attention_wrapper.py  # Paged attention backend for HF models
│   ├── sampler.py            # Greedy / temperature / top-k / top-p
│   ├── spec_decode.py        # n-gram and draft-model proposers
│   ├── block_allocator.py    # Block tables, ref counts, prefix cache
│   ├── paged_kv_cache.py     # The device tensor pool
│   ├── cpu_swap_manager.py   # Pinned CPU pool for swapping
│   ├── kv_cache_config.py    # Bytes-per-token sizing from the model config
│   ├── kv_cache_tracker.py   # Logical KV accounting
│   ├── stage_tracker.py      # Per-step prefill/decode telemetry
│   └── metrics_aggregator.py # /metrics: percentiles, throughput, SLOs, step stats
├── server/
│   ├── app.py                # Phase 1 server (:8000)
│   ├── app_v2.py             # Engine server (:8001), SSE + OpenAI API
│   └── detokenizer.py        # Incremental detokenization for streaming
└── tests/                    # pytest suite (tiny offline models + real-model checks)
load_test/                    # Workloads, arrival processes, streaming client, reports, GPU monitor
benchmarks/
├── bench_offline.py          # In-process ablation: batching / prefix / speculation
├── bench_serving.py          # Launches servers, sweeps Poisson rates or concurrency
├── plot_results.py           # Charts from result JSON
└── legacy/                   # Original M2 micro-benchmarks
scripts/                      # colab_setup.sh, gpu_smoke_test.py
colab/PageServe_Colab.ipynb   # End-to-end Colab runbook
run_load_test.py              # Load-test CLI
run_validation*.py            # Original Phase 1 / Phase 2 validation scripts
```

## Development history

PageServe was built incrementally. Each phase adds one mechanism on top of the previous one.

| Phase | Milestone |
|---|---|
| 1 | Sequential baseline: single-request lock, synchronous token loop |
| 2 | Continuous batching scheduler: background loop, iteration-level scheduling |
| 3 | Request queue: FIFO with timeouts and backpressure |
| 4 | Prefill/decode separation: per-step prefill budget and chunked prefill |
| 5 | KV memory tracking |
| 6 | Block allocator: fixed 16-token blocks and block tables |
| 7 | Paged KV cache: one pre-allocated device pool |
| 8 | Paged attention integration: the model reads and writes the pool directly; one packed forward pass per step |
| 9 | CPU swapping: preemption without losing work |
| 10 | Unified metrics |
| 11 | Load testing |
| 12 | Prefix caching, speculative decoding, streaming and OpenAI API, GPU benchmarks |

---

## Benchmarks

All workloads are seeded. Every result file records the GPU, library versions and git commit.

### Offline ablation

Measures what each optimisation contributes, in-process and without HTTP overhead.

```bash
python -m benchmarks.bench_offline [--suites batching,prefix,spec] [--draft-model auto] [--quick]
```

| Suite | Workload | Systems compared |
|---|---|---|
| `batching` | Random prompts (256 to 512 tokens), outputs of 128 to 256 tokens | HF sequential, HF static batching, engine with batch size 1, continuous batching |
| `prefix` | 1k-token shared system prompt with short questions | Prefix caching off vs. on |
| `spec` | Copy-heavy prompts and chat questions; outputs end at EOS | None, n-gram, draft model |

Reported metrics: output tokens/s, speedup, TTFT/TPOT/ITL percentiles, peak GPU memory, mean GPU utilisation, prefix-hit rate and acceptance rate.

### Serving benchmark

Measures latency under load over HTTP.

```bash
python -m benchmarks.bench_serving [--configs sequential,continuous,prefix] \
    [--workload random|shared_prefix|repetitive|chat] [--rates 2 4 8 16 inf | --concurrency 1 8 32 64]

# Speculative decoding, with natural stopping
python -m benchmarks.bench_serving --configs prefix,ngram --workload chat --natural-stop
```

The benchmark launches one server per configuration and sweeps Poisson request rates (open loop) or fixed concurrency levels (closed loop) with a streaming client. For each level it reports throughput, TTFT/TPOT/ITL/E2E p50 to p99, goodput (the share of requests meeting TTFT ≤ 2 s and TPOT ≤ 100 ms), GPU utilisation and memory, and engine statistics from `/metrics`.

### Ad-hoc load tests

```bash
# Open loop, Poisson arrivals
python run_load_test.py --server phase2 --profile poisson --rps 8 --workload random \
    --num-requests 200 --stream --ignore-eos

# Closed loop
python run_load_test.py --server phase2 --concurrency 32 --stream

# Any OpenAI-compatible server (e.g. vLLM)
python run_load_test.py --server custom --url http://localhost:8000 --api openai \
    --model Qwen/Qwen2.5-1.5B-Instruct --stream
```

### Published results

Raw result files from real runs are stored in [`benchmarks/published/`](benchmarks/published) as JSON, Markdown and charts, each stamped with GPU, versions and git commit. The project website reads a trimmed copy generated by:

```bash
python -m benchmarks.export_site_data benchmarks/published/T4_2026-09-27 web/src/data/results/t4.json
```

A summary of the T4 results is in [Results at a glance](#results-at-a-glance).

### Methodology

| Metric | Definition |
|---|---|
| TTFT | Scheduled send time to first streamed token (includes queueing) |
| TPOT | (last token time − first token time) / (tokens − 1), per request |
| ITL | Every gap between streamed chunks, pooled across requests |
| E2E | Scheduled send time to last token |
| GPU utilisation | NVML's "time a kernel was running"; a busyness signal, not FLOP efficiency |

- Latency is measured from the scheduled send time, so a server that falls behind is charged for it. This avoids coordinated omission.
- Batching and prefix-caching benchmarks use `ignore_eos` so every system generates the same number of tokens.
- Speculative-decoding benchmarks let outputs end at EOS. Forcing generation past EOS makes models repeat themselves, which n-gram drafts predict almost perfectly and would overstate the speedup. Because greedy speculation is exact, all configurations still emit identical text.

---

## API reference

### `POST /generate`

Available on both servers.

```json
{
  "prompt": "...",
  "max_new_tokens": 128,
  "temperature": 0.0,
  "top_p": 1.0,
  "top_k": -1,
  "ignore_eos": false,
  "stream": false
}
```

**Non-streaming response fields:** `generated_text`, `prompt_tokens`, `generated_tokens`, `ttft_ms`, `tpot_ms`, `total_latency_ms`, `per_token_latencies_ms` (ITL), `queue_wait_time_ms`, `cached_prompt_tokens`, `spec_draft_tokens`, `spec_accepted_tokens`, `finish_reason`, and GPU memory.

**Streaming (`"stream": true`):** Server-Sent Events of the form `data: {"token_ids": [...], "text": "..."}` for each step, followed by one `{"done": true, ...}` event containing the full result, then `data: [DONE]`.

The Phase 1 server supports `max_new_tokens`, `ignore_eos` and `stream` only.

### `POST /v1/completions`

Engine server only. OpenAI-compatible request with `prompt`, `max_tokens`, `temperature`, `top_p` and `stream`, plus the `ignore_eos` extension. Streaming responses use OpenAI chunk format and end with a `usage` chunk.

### `GET /metrics`

Engine server only. Returns:

| Section | Contents |
|---|---|
| `system` | In-flight and waiting requests, throughput |
| `e2e_latency` | TTFT, TPOT, ITL, E2E and queue time, p50 to p99 |
| `engine` | KV blocks, prefix hit rate, preemptions |
| `speculative_decoding` | Acceptance rate, tokens per step |
| `engine_steps` | Average batch size, tokens per step, KV utilisation, step latency |
| `gpu_memory`, `paged_kv_cache`, `cpu_swap`, `queue_stats` | Resource state |
| `slo_compliance` | Share of requests meeting latency targets |

### `GET /health`

Returns the model, device, batch occupancy, queue depth, KV block usage and enabled features.

---

## Configuration

Every field in [`config.py`](inference_engine/config.py) can be set through an upper-case environment variable. Explicit constructor arguments take precedence.

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `Qwen/Qwen2-0.5B` | HuggingFace model id or local path (Llama, Qwen2, Qwen2.5, Qwen3 and Mistral-style decoders) |
| `DEVICE` | auto | `cuda`, `mps` or `cpu` |
| `DTYPE` | `auto` | bf16 on Ampere and newer, fp16 on T4 and MPS, fp32 on CPU |
| `MAX_BATCH_SIZE` | 64 (CUDA) / 8 | Maximum sequences in the running batch |
| `PREFILL_BUDGET_TOKENS` | 2048 / 512 | Prompt tokens processed per step across all sequences |
| `PREFILL_CHUNK_SIZE` | 512 / 128 | Prompt tokens per sequence per step |
| `MAX_MODEL_LEN` | min(model max, 4096) | Maximum prompt plus output length |
| `KV_BLOCK_SIZE` | 16 | Tokens per KV block |
| `KV_NUM_BLOCKS` | auto | `0` profiles GPU memory on CUDA, or uses `KV_CACHE_MAX_MEMORY_MB` otherwise |
| `GPU_MEMORY_UTILIZATION` | 0.85 | Fraction of GPU memory the engine may use |
| `KV_CACHE_MAX_MEMORY_MB` | 1024 | KV pool size on CPU and MPS |
| `ENABLE_PREFIX_CACHING` | 1 | Share KV for common prompt prefixes |
| `PREEMPTION_MODE` | `swap` | `swap` (falls back to recompute) or `recompute` |
| `SWAP_SPACE_GB` | 2 | CPU swap pool size |
| `SPECULATIVE_METHOD` | off | `ngram` or `draft` |
| `NUM_SPECULATIVE_TOKENS` | 4 | Draft tokens per step |
| `DRAFT_MODEL_NAME` | none | Draft model used when `SPECULATIVE_METHOD=draft` |
| `REQUEST_TIMEOUT_MS` | 60000 | Maximum queue wait before returning 504 |
| `MAX_QUEUE_SIZE` | 16 × batch size | Waiting requests allowed before returning 503 |

---

## Testing

```bash
pytest -m "not slow"     # About 20 s, offline: tiny random models, exact match vs. HF generate()
pytest                   # Adds real Qwen2-0.5B checks (downloads about 1 GB once)
```

The engine is verified token for token against HuggingFace `generate()` using float64 tiny models, under every configuration that changes how tokens are computed: chunked prefill, batching, prefix caching, swap and recompute preemption, and n-gram and draft speculation.

Additional suites cover the attention kernel against a naive reference (including sliding window and GQA), allocator reference counting and hashing, sampling, streaming, aborts, timeouts, and both HTTP servers end to end.

---

## Changelog

### v3

The v2 engine worked on small demos but did not implement what its architecture described. v3 corrects the following:

**Paged KV cache was not used for attention.** Each sequence kept its own HuggingFace `DynamicCache`, and the pool was a shadow copy written token by token with Python loops (roughly 20k small kernel launches for a 400-token prompt). Memory accounting was therefore inaccurate, and every sequence ran its own forward pass with no GPU batching. The model now reads and writes the pool directly, and each step is a single packed forward pass.

**Swap race condition.** A sequence swapped out during a decode step could appear in both `running` and `swapped_out`, then be swapped back in as a duplicate.

**Preemption policy.** New arrivals evicted the largest running sequence, which could starve older requests. The engine now uses FCFS admission with LIFO preemption and a recompute fallback.

**Metrics.**
- TTFT excluded queueing time.
- "Per-token latency" reported forward-pass time rather than inter-token latency.
- Throughput always divided by 60 s, under-reporting immediately after startup.
- The token window grew without bound unless `/metrics` was polled.
- Phase 1 TTFT ignored time spent waiting for the lock.

**Model sizing and loading.**
- `head_dim` was derived as `hidden / heads`, which is incorrect for several model families.
- CUDA used `device_map="auto"`, which could silently offload to CPU, and always loaded in fp16.
- Multiple EOS ids (common in instruct models) were ignored.

**Load tester.** Latency was measured after a client-side semaphore (coordinated omission), and TTFT was taken from the server instead of the client.

**MPS-specific issues.**
- Non-blocking host-to-device copies of temporary buffers raced, producing garbage output.
- `index_copy_` on MPS copies the entire destination tensor, about 1000x slower than `index_put_`.

## Roadmap

- Fused paged-attention kernel (Triton or FlashInfer) to replace gather plus matmul
- CUDA graphs for decode steps to remove Python and launch overhead at small batch sizes
- Rejection sampling so speculative decoding also applies to sampled requests
- Tensor parallelism for models that do not fit on a single GPU

---

## Author

Built by [Nikhil Mourya](https://github.com/TryingtobeingNikhil).
