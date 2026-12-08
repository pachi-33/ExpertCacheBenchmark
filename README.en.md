# ExpertCacheBenchmark

[简体中文](README.md)

An offline benchmark for **mixture-of-experts (MoE) weight caching**. It replays recorded expert routes in model-forward order, exposes them to cache policies at defined points, and records per-request, per-token, per-layer top-k hits and cache events. You can summarize a completed replay without running it again.

**Scope:** v1 compares cache hit rates and simulated weight-transfer volume. Transfer sizes are in virtual units by default. It does not simulate compute time, asynchronous copy overlap, latency, or time per output token (TPOT). The built-in policies are LFU, Strata adaptive residency, and the offline Belady baseline.

[Quick start](#quick-start) · [How replay works](#how-replay-works) · [Configuration and extensions](#configuration-and-extensions) · [Outputs and metrics](#outputs-and-metrics) · [Datasets](#datasets) · [Reproducing experiments](#reproducing-experiments)

## Quick start

Run these commands from the repository root with Python 3.11 or later. The runtime dependencies are NumPy and Pydantic 2. Unit tests do not require the trace dataset or accelerator hardware.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install -U huggingface_hub

# Download the 100-request sample, preserving the directory layout.
hf download pachi33/ExpertCacheBenchmark --repo-type dataset \
  --revision e57d183b4bf9f0b6bc083c7cf804843b4a7d60a0 \
  --include "router_results_sample100/**" --local-dir dataset

# Validate the manifest, routing arrays, and dataset fingerprint.
expertcache validate dataset/router_results_sample100/benchmark.json

# Cold-start LFU: 4 requests × 32 tokens, batch size 4.
expertcache run configs/lfu-smoke.json --output runs/quickstart-lfu

# Rebuild the summary from sealed detail without replaying.
expertcache postprocess runs/quickstart-lfu

# Export per-layer access records as JSONL.
expertcache export-detail runs/quickstart-lfu --output runs/quickstart-lfu/access.jsonl

# Run the unit tests.
python -m unittest discover -s tests -v
```

The smoke replay produces **5,120 per-request/token/layer access records**, with a resident budget of **1,024 units** and a separate **1-unit workspace**. See `hit_rate` and `transfer` in `runs/quickstart-lfu/summary.json`.

With dependencies installed, you can use `PYTHONPATH=src python -m expertcache` instead of installing the CLI. Use fresh paths for new run directories, profile files, and JSONL exports. The local `dataset/` and `runs/` directories are Git-ignored.

### Compare LFU and Strata with the same initialization

```bash
expertcache profile dataset/router_results_sample100/benchmark.json --max-requests 20 --output runs/profile-train20.json
expertcache run configs/lfu-profile-smoke.json --output runs/quickstart-lfu-profile
expertcache run configs/strata-smoke.json --output runs/quickstart-strata
```

Both smoke configs evaluate four held-out requests for 32 tokens each. Use `configs/lfu-eval.json` and `configs/strata-eval.json` for the remaining 80 requests at 512 tokens each. `configs/lfu-full.json` replays all 100 requests from a cold start. The first 20 requests in the sample's original order are all math: this split reproduces the published experiment, but is not evidence for a task-general policy ranking. See [Strata](docs/strata.md).

For the same profile with future visibility enabled, run `expertcache run configs/belady-eval.json --output runs/belady-eval`. This offline baseline minimizes deduplicated demand loads for a global cache with equal-size experts under its stated assumptions. It does not necessarily maximize the hit rate when repeated accesses are counted separately. See [Belady](docs/belady.md).

## How replay works

1. **Initialize.** Each run starts with a new cache shared by all requests in that run. Initialize from an empty pool, explicit preloads, a frequency profile, a separate warmup, or a saved snapshot.
2. **Replay.** Each active request contributes one token per decode step. For each layer, the runner reveals the current batch's routes, takes one hit/miss snapshot, applies the policy's actions, and serves outstanding demand. The same pre-demand snapshot determines the reported hits for every row in that batch-layer.
3. **Seal and summarize.** The runner saves the final cache and policy state, seals the detail files with checksums, and then computes the summary. If summary generation fails after sealing, fix the summary hook and rerun `postprocess`; no replay is needed.

**A miss and a transfer count different things.** If three requests in a batch-layer all need the same nonresident expert, all three are labeled as misses, but demand loads that expert only once. Experts not retained in the resident pool are served through the workspace, so the union of demanded experts can exceed the resident budget.

By default (`visibility: causal`), policies see only routes already revealed in the current phase. `visibility: oracle` explicitly exposes future routes for offline references and is recorded in the run manifest. Warmup and evaluation have separate route histories; any statistics that should carry over belong in the policy state. Python plugins are trusted code; the visibility interface is not a sandbox.

## Configuration and extensions

```json
{
  "dataset": "../dataset/router_results_sample100/benchmark.json",
  "cache": {
    "capacity_units": 1024,
    "workspace_units": 1,
    "default_expert_units": 1,
    "unit_name": "virtual_expert",
    "allocation": "global"
  },
  "initialization": {"mode": "cold"},
  "policy": {"name": "lfu"},
  "scheduler": {"batch_size": 4, "max_requests": 4, "max_tokens": 32}
}
```

Dataset, profile, warmup, and snapshot paths are relative to the config file; CLI output paths are relative to the working directory. The Pydantic config rejects unknown fields.

- **Memory:** `capacity_units` is the resident budget; `workspace_units` is separate and must fit the largest expert. Set `expert_sizes` when experts differ in size. Report bytes only when the configured sizes correspond to real weight bytes.
- **Allocation:** Choose `global`, `fixed_per_layer`, or `dynamic_per_layer`. For either per-layer mode, specify every active layer in `layer_capacity_units`; the quotas must fit within the resident budget.
- **Initialization:** `cold` starts empty; `preload` uses an explicit `experts` list; `profile` gives a `profile_path` to the policy; `warmup` replays a separate `warmup_dataset`; `restore` loads a compatible `snapshot_path` and skips the initialization hook. Profile and warmup request IDs must not overlap evaluation request IDs. Initialization, warmup, and evaluation transfers are counted separately. Preloaded experts start with zero online frequency in the built-in policies.
- **Scheduling:** The default is FIFO continuous batching; completed requests free slots for the following step. It supports dataset order, seeded shuffling, and request/token limits. To inject a scheduler, pass `scheduler=...` to `Benchmark` and implement `steps(requests, config, start_step)`; see [scheduler.py](src/expertcache/scheduler.py).

### Write a cache policy

Extend `CachePolicy`, set `policy.name` to `module:Class`, and pass constructor parameters through `policy.params`. The policy receives a read-only `Context` and returns a `CachePlan`. The engine applies actions in order, checks capacities, and records transfers. It does not choose which experts to evict on the policy's behalf.

| Hook | What it can see or do |
| --- | --- |
| `on_initialize`, `on_run_start` | Initialize policy state from an optional profile; prepare for evaluation after initialization or warmup. |
| `on_request_start`, `on_step_start` | Observe the new request's metadata or the active batch and token positions. |
| `on_layer_start` | Prefetch using causal history, before this layer's routes are revealed. |
| `on_routes_ready` | Observe the whole batch-layer's top-k routes and pre-demand hit/miss snapshot. |
| `on_layer_end`, `on_step_end` | Apply updates after demand has been served or after all layers in the step. |
| `on_request_end`, `on_run_end` | Release request state or finalize the run. |
| `on_actions_applied` | Observe cache events; this callback does not return a plan. |

Actions are `load`, `evict`, `pin`, `unpin`, and `quota`. `load(retain=False)` uses temporary workspace; pinned experts continue to consume resident capacity. Policy state can be saved and restored with `state_dict()` and `load_state_dict()`. See [the API](src/expertcache/api.py), [the runner](src/expertcache/runner.py), and [the original lifecycle diagrams](README.md#lifecycle).

## Outputs and metrics

| Output | Contents |
| --- | --- |
| `manifest.json` | Run status, resolved config, request mapping, and data/code fingerprints. |
| `initial_state.json`, `final_state.json` | Cache and policy snapshots before evaluation and after replay. |
| `detail/index.json` | Sealed shard index, counts, and SHA-256 checksums. |
| `detail/access-*.npy` | Structured per-request/token/layer rows with expert IDs, hit mask, hit count, and the probe tick. |
| `detail/cache_events.jsonl.gz` | Cache actions, transfers, and related context. |
| `summary.json` | Built-in metrics and optional custom summaries. |

- **`hit_rate`** aggregates equally weighted evaluation samples, one `hit_count/top_k` per request/token/layer. Percentiles rank observations **from highest to lowest** using linear interpolation: P10 corresponds to the conventional ascending Q90, and P99 to Q1. P50 equals the median.
- **`transfer`** counts completed loads by phase and reason, including unused prefetches, without double-counting starts and completions. It distinguishes miss occurrences from deduplicated demand. Eviction does not write weights back: the model assumes a host backing copy. Transfers complete immediately in v1; `simulated_time` is null.

A summary hook defines a `namespace` and `process(detail_reader, run_manifest)`. Run one with `expertcache postprocess RUN_DIR --hook module:Class`. Use `--only-hook` with a separate `--output` to leave the original summary untouched. Changing capacity, scheduling, or policy requires a new replay; calculating an additional metric does not require the source dataset.

The built-in `TaskHitRateSummary` groups by `metadata.task_type`. `TokenPositionHitRateSummary` first combines layers into one sample per request/token, then aligns requests by token position. Its percentiles therefore use a different sample unit from the headline `hit_rate`. Shorter requests contribute only to positions they reached. The [token-position report](docs/results/strata-full4k-bs1-cache35-token-position-20261018.md) includes repeated outputs and continuing cache state across requests; position trends alone do not establish the effect of cache adaptation.

## Datasets

The [Hugging Face dataset](https://huggingface.co/datasets/pachi33/ExpertCacheBenchmark) holds the route arrays and related data. This repository holds the replay framework, configs, and reports. Quick start pins dataset revision [`e57d183b`](https://huggingface.co/datasets/pachi33/ExpertCacheBenchmark/tree/e57d183b4bf9f0b6bc083c7cf804843b4a7d60a0).

| Release path | Requests | Recorded token positions |
| --- | ---: | ---: |
| `router_results_sample100/` | 100 | 51,200 |
| `cascade_balanced_4k/router_results_uint8/` | 4,000 | 2,048,000 |

The 100-request sample is a subset of the full release. The full dataset has 1,000 requests each from math, chat, agent, and coding/SWE workloads. Its recorded model is **`DeepSeek-V4-Flash-w8a8-mtp`**. Each request has 512 recorded output-token positions, top-k 6, and 256 experts per routed layer. Arrays use `[token, layer, topk]` order and retain all 43 layer indices; 0–2 are placeholders, so only layers 3–42 are evaluated. At one unit per expert, 1,024 units are 10% of the 10,240 evaluated expert weights.

The release includes rendered model inputs in `cascade_balanced_4k/final_prompt.jsonl`, but not the upstream raw `samples.jsonl`. It does not include prefill routes, rejected speculative drafts, original request timing, or measured transfer bytes. Capture concurrency (4) is independent of offline replay batch size. Use the data as a reproducible routed workload, not as a record of real-world subagent arrivals or a benchmark of MTP speed.

### Download the full dataset

```bash
hf download pachi33/ExpertCacheBenchmark --repo-type dataset \
  --revision e57d183b4bf9f0b6bc083c7cf804843b4a7d60a0 --local-dir dataset

# Validate the native replay manifest for the full release.
expertcache validate dataset/cascade_balanced_4k/router_results_uint8/benchmark.json

# Verify the complete download; skip this for a sample-only download.
(cd dataset && shasum -a 256 -c SHA256SUMS)
```

Point the config's `dataset` to `../dataset/cascade_balanced_4k/router_results_uint8/benchmark.json` and set the request/token limits and initialization explicitly. Changing only the path leaves the original sample limits in place. Rebuild any profile with an explicit training/evaluation split. To import a separate dump, use `expertcache import-router-dump DIRECTORY --valid-layers START-END` with the actual routed layer bounds for that model. See [input contracts](src/expertcache/contracts.py) and [exported JSON schemas](docs/schemas).

## Reproducing experiments

- [Capacity sweep](docs/results/capacity-sweep-20261018.md): LFU, Strata, and Belady at 10%, 15%, 25%, 30%, 35%, and 50% residency. The full sweep produces about 29.5 million access records.
- [Batch size 1 vs. 4](docs/results/batch-size-bs1-vs-bs4-20261018.md): compares matched profiles, request sets, and capacities. Strata's adaptation interval remains four decode steps, not a fixed number of tokens.
- [Full 4K Strata run](docs/results/strata-full4k-bs1-cache35-shuffled-20261018.md): **82.91% mean hit rate** on 3,980 held-out requests at batch size 1 and 35% residency, after a shuffled 20-request profile split. This is an offline hit rate, not a serving throughput result.

```bash
PYTHONPATH=src python scripts/run_strata_bs1.py \
  --dataset dataset/cascade_balanced_4k/router_results_uint8/benchmark.json \
  --output runs/strata-full4k-bs1-cache35-shuffled-20261018 \
  --cache-percent 35 --seed 20261018 --profile-requests 20 --backend native
```

For a full capacity sweep, first generate `runs/profile-train20.json` as shown above. Then run:

```bash
PYTHONPATH=src python scripts/capacity_sweep.py --output runs/capacity-sweep-new --workers 4
PYTHONPATH=src python scripts/verify_capacity_sweep.py runs/capacity-sweep-new/results.json --output runs/capacity-sweep-new/verification.json
```

The optional native backend requires a C++17 compiler and zlib headers; it supports the reported BS=1 Strata setup. Use `--backend python` for the same experiment with the Python runner. Both produce the standard detail format. See the [Chinese README](README.md#datasets) and the linked reports for the sweep and verification commands.
