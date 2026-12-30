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
| `RANK_MODEL_CONFIG` | [conf/models.yaml](../conf/models.yaml) | YAML file defining item and user startup models |
| `RANK_BOOTSTRAP_ROOT` | `/bootstrap-models` in Compose | Read-only artifact directory visible to the server |
| `ITEM_MODEL_TYPE`, `USER_MODEL_TYPE` | From YAML | Select one target independently |
| `MODEL_TYPE` | empty | Legacy type override for both targets |
| `MODEL_PATH`, `USER_MODEL_PATH` | From the selected bundle | Override the item or user checkpoint path |
| `MODEL_FEATURE_PATH`, `USER_MODEL_FEATURE_PATH` | Paired with the checkpoint | Override the fitted feature file for one target |
| `MODEL_DIM` | `1024` | legacy checkpoint fallback dimension |
| `MODEL_REQUIRED` | `false` | fail startup when automatic loading fails |
| `MODEL_ROOT` | `/models` | model artifact root |
| `MODEL_STATE_DIR` | `${MODEL_ROOT}/active` | Durable records in file mode and default namespace for shared revisions |
| `RANK_RUNTIME_URL` | empty for direct runs | PostgreSQL or SQLite connection URL for model revisions |
| `RANK_RUNTIME_NAMESPACE` | `MODEL_STATE_DIR` | Set the same namespace on replicas serving the same model bundle |
| `MODEL_SYNC_SECONDS` | 2 with shared storage or Compose, otherwise 0 | Polling interval in seconds. Zero disables polling |
| `MODEL_DEVICE` | `auto` | inference device: `auto`, `cuda`, `cuda:0`, or `cpu` |
| `FEATURE_REFRESH_SECONDS` | `300` | Full refresh interval in seconds. Zero disables automatic refresh |
| `FEATURE_MISS_REFRESH_SECONDS` | `0` | Optional early full refresh on a missing item |
| `FEATURE_DELTA_SECONDS` | `0` | Change stream polling interval in seconds, including fractions |
| `RANK_GC_THRESHOLD` | `0` | Optional Python generation zero threshold |
| `RANK_GC_FREEZE_STARTUP` | `false` | Freeze tracked startup objects before model loading |
| `RANK_THREAD_SWITCH_MS` | `0` | CPython thread switch interval in ms. Zero keeps the current interval |

`rec-server` reaches this service via `rank.host` / `rank.port` in its
`application-cluster.properties`, defaulting to `127.0.0.1:8123`.

## Startup models

Both targets ship with LR. Edit [conf/models.yaml](../conf/models.yaml) to select
different models. For example, the following configuration uses LightGBM for
candidate items and FM for candidate users.

```yaml
item:
  type: lightgbm
user:
  type: fm
```

The engine selects `rank/<target>/<type>/<type>.pth` for LR and FM, or
`rank/<target>/lightgbm/lightgbm.txt` for LightGBM, with the matching
`<type>.features.json`. Set `model` and `feature` under either target for custom
paths. Relative YAML paths resolve under `RANK_BOOTSTRAP_ROOT`. A direct Python
run with an explicit YAML file and no root resolves paths beside that file.
Without either setting, direct runs only load checkpoints supplied by environment
variables or existing publications.

For each target, the target-specific type overrides `MODEL_TYPE`, which overrides
YAML. Changing the family selects the corresponding bundle files. Explicit path
variables refer to paths inside the serving process. When overriding a checkpoint
alone, its adjacent feature file is inferred. Historical replay with
`OPENREC_REPLAY_RANK_MODEL` selects both targets from the replay bundle.

The process reads YAML once at startup. Recreate the container after changing
its configuration. A verified publication takes priority for its own target.
Use rec-console to change a published model. Check `model.type`, `user_model.type`
and `model_runtime.source` in `GET /health` to confirm the active selection.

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

The Cluster launcher defaults to `RANK_RUNTIME_URL=postgresql://postgresql:5432/openrec`
and uses the application database role. Set `PGUSER` and `PGPASSWORD` for a direct run.
The role must be able to create and use `openrec_rank_runtime`. A single host can use
`sqlite:///var/lib/rank/runtime.db` with a writable parent directory. Keep polling
enabled on replicas. Zero still allows startup recovery and explicit publication.

With an empty URL each process reads and writes local JSON records. To synchronize in
file mode, use a common directory supporting advisory locks, atomic rename and durable
writes. Stop older writers before switching to database mode. With the default namespace,
an empty target can import a verified local file once per volume. A confirmed database
publication retires the corresponding local record as `item.migrated.json` or
`user.migrated.json` in `MODEL_STATE_DIR`. This archive also prevents automatic import
of a restored copy of the old JSON after a database reset. Preserve the archive in
backups. An explicit namespace skips both import and archival.

Later publications update the database. Before switching back to file mode, republish
the intended models and verify both targets. Use distinct namespaces for unrelated
deployments and replay datasets.

An empty target uses its configured default and logs the choice. A cold replica can also
start with defaults if storage is unreachable. Warm replicas retain their verified models.
Managed publication fails during the outage. Polling resumes automatically. A replica
checks model and feature digests, scores a sample and rechecks the revision before
activation. A matching verified model stays in memory.

Compare `model_revisions` and `pending_targets` in the health response. A replica
unable to apply a published version returns HTTP 503 and reports
`openrec_rank_model_pending`. Preserve its last in-memory model while investigating.
Restore the published files or republish a verified release from the console.
The `openrec_rank_runtime_unavailable` gauge reports storage outages independently
for each target, even when the local scorer remains ready.

## Scoring quality

The OpenRec Grafana dashboard groups these measurements by `target_type` and
`model_type`. A nonempty scoring request contributes one batch and one source-user
lookup. Candidate lookups count positions, including repeated IDs. The lookup
is recorded before filling missing vectors or assigning scores. A real prediction
of zero counts as a hit.

| Measurement | Prometheus series |
|---|---|
| Candidate hit rate | Rate of `openrec_rank_candidate_feature_hits_total` divided by rate of `openrec_rank_batch_size_sum` |
| Source-user hit rate | Rate of `openrec_rank_source_user_feature_hits_total` divided by rate of `openrec_rank_batch_size_count` |
| All candidates missing | `openrec_rank_all_candidates_missing_total` |
| Requested batch size | `openrec_rank_batch_size_bucket` |
| Executor latency | `openrec_rank_prediction_seconds_bucket` |

Empty batches do not affect either rate. Requests with no candidate hits skip the
executor. Verify the input IDs, Redis rows and refresh age if hit rates fall.
