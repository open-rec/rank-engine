# Configuration and latency

[OpenRec Rank Engine](../README.md)

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB` | `localhost`, `6379`, `0` | feature store |
| `REDIS_PASSWORD` | empty | optional Redis password |
| `REDIS_SOCKET_TIMEOUT` | `2` | connect/read timeout in seconds |
| `RANK_HOST`, `RANK_PORT` | `0.0.0.0`, `8123` | HTTP bind address |
| `RANK_WORKERS` | `1` | Uvicorn worker processes |
| `MODEL_TYPE` | `lr` | registered model type |
| `MODEL_PATH` | empty | checkpoint loaded at startup and retried lazily |
| `MODEL_FEATURE_PATH` | inferred | training feature-space sidecar |
| `MODEL_DIM` | `1024` | legacy checkpoint fallback dimension |
| `MODEL_REQUIRED` | `false` | fail startup when automatic loading fails |
| `MODEL_ROOT` | `/models` | model artifact root |
| `MODEL_STATE_DIR` | `${MODEL_ROOT}/active` | durable per-target recovery records; must be writable and survive restarts |
| `MODEL_DEVICE` | `auto` | inference device: `auto`, `cuda`, `cuda:0`, or `cpu` |
| `FEATURE_REFRESH_SECONDS` | `300` | Full refresh interval in seconds. Zero disables automatic refresh |
| `FEATURE_MISS_REFRESH_SECONDS` | `0` | Optional early full refresh on a missing item |
| `FEATURE_DELTA_SECONDS` | `0` | Change stream polling interval in seconds, including fractions |
| `RANK_GC_THRESHOLD` | `0` | Optional Python generation zero threshold |
| `RANK_GC_FREEZE_STARTUP` | `false` | Freeze tracked startup objects before model loading |
| `RANK_THREAD_SWITCH_MS` | `0` | CPython thread switch interval in ms. Zero keeps the current interval |

`rec-server` reaches this service via `rank.host` / `rank.port` in its
`application-cluster.properties`, defaulting to `127.0.0.1:8123`.

## Latency diagnostics

The `openrec_rank_event_loop_lag_seconds` histogram records delay beyond
a 50 ms heartbeat. `openrec_rank_gc_pause_seconds` records Python GC time
by generation. Warnings mark delays of at least 100 ms and HTTP requests
of at least 300 ms. `RANK_GC_THRESHOLD=7000` is an optional experiment
that changes the first Python GC threshold while the app runs. Test peak
memory and collection times before adopting it. Zero preserves runtime defaults.

`RANK_GC_FREEZE_STARTUP=true` runs a full Python collection immediately before
model startup and moves the remaining tracked objects into the permanent generation.
Subsequent collections skip the imported libraries and application scaffolding.
Models, refreshed snapshots and requests created afterwards remain eligible for
cyclic collection. This option is process-wide. Cycles involving frozen objects
may persist until the process exits. A worker extends the permanent generation
only once, even if application startup is retried. It never unfreezes objects
that the interpreter or other libraries may have frozen. Restart the worker to
disable the option. Keep the default off in shared interpreters. The `openrec_rank_gc_frozen_objects` gauge shows the
process-wide permanent generation size. Compare pause histograms, rank fallbacks and RSS
under the same traffic and refresh schedule before enabling it.

`RANK_THREAD_SWITCH_MS=1` asks CPython to give other Python threads a
chance to run more often during feature rebuilds and model loads. The
setting applies to the whole worker process. Zero preserves the interpreter's
interval. Positive values are whole milliseconds from 1 to 5. The worker
restores the previous interval on shutdown or startup failure. Check the
effective value in `openrec_rank_thread_switch_seconds`. Shorter intervals
can increase scheduling overhead. Compare scoring latency, load and refresh
duration, and CPU use on your workload before enabling this option.

`/metrics` exposes `openrec_rank_feature_snapshot_age_seconds`,
`openrec_rank_background_refresh_total` by result and the
`openrec_rank_background_refresh_seconds` histogram. Snapshot age measures
time in memory. Measure event-to-score delay with a timestamped probe.

## Replica synchronization

Cluster sets `MODEL_SYNC_SECONDS=2`. Zero disables the watcher for a direct local run.
Put immutable model files, feature sidecars and `MODEL_STATE_DIR` at the same paths
on every replica. The shared filesystem must support advisory locks, atomic rename
and durable writes. Each process prepares a runtime and scores a sample before
activating a published model. Release records carry model and feature digests.
A follower rechecks both files and the record revision before switching runtimes.

Compare `model_revisions` and `pending_targets` in the health response. A replica
unable to apply a published version returns HTTP 503 and reports
`openrec_rank_model_pending`. Preserve its last in-memory model while investigating.
Restore the published files or republish a verified release from the console.
