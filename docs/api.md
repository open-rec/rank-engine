# Scoring API

[OpenRec Rank Engine](../README.md)

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | readiness; HTTP 503 until Redis and required model feature snapshots are usable |
| GET | `/metrics` | HTTP and business-error counters, latency, and per-target model state |
| POST | `/model/load` | load a checkpoint into memory |
| GET | `/model/current/{target}` | Wait for a concurrent load and return the active item or user model metadata, or null |
| POST | `/model/score` | score candidate items or users for a source user |
| POST | `/model/score/static` | score without per-candidate context when the active model permits it |
| POST | `/model/refresh-features` | rebuild the Redis-backed `item` and `user` feature caches |
| POST | `/clean` | drop the loaded model and free CUDA cache |
| GET | `/` | static `index.html` |

Rank-engine is an online inference service. Training belongs to rec-algorithm and runs
in the offline Spark job triggered by rec-console through Airflow. The former
`/model/train`, `/features`, and `/features/validate` endpoints have been removed;
feature discovery and selection validation use the rec-algorithm runner instead.
Deploy the companion rec-algorithm and rec-console changes together. Training can
complete while rank-engine is stopped and never activates a model automatically.

Loading a release builds both its model and feature snapshot before changing the
live scorer, so a failed load leaves the previously active version usable.

Every successful `/model/load` also atomically saves its load configuration to
`MODEL_STATE_DIR/{item,user}.json` before activating the model. The cluster default is
`/models/active` on the existing persistent model-artifact volume. Startup and lazy recovery restore
these records before considering bootstrap environment paths, including FM model type and factor
dimension. If a saved release is missing, corrupt, or cannot load, that target remains unavailable
and retries on its next score request; it never silently falls back to the bootstrap checkpoint.
Item and user recovery run independently. `/clean` unloads memory but retains the saved release,
which is restored on the next request or restart. Keep one worker for model lifecycle operations.

When upgrading an existing installation, re-publish its intended active versions through
rec-console once after deploying this change to create the recovery records. Earlier versions did
not write these records; the first startup without them still uses the configured bootstrap paths.
Standalone does not deploy rank-engine. Existing load/score response envelopes remain compatible.

`/health` reports diagnostic data and returns HTTP 200 when ready, or HTTP 503
when Redis is unavailable, an expected model is missing, or a feature snapshot is empty or has the
wrong dimension. Item ranking is required; user ranking is also required when configured, saved,
or loaded. Docker checks `/health`. This endpoint does not load a model or refresh features.
Callers that previously treated any HTTP 200 as liveness should now handle 503 during recovery.
The existing `openrec_rank_requests_total` counts HTTP status; business failures that retain HTTP
200 additionally increment `openrec_rank_business_errors_total{method,path,code}`. Monitor this
counter for nonzero rates, and `openrec_rank_models_loaded{target_type}` for item/user load state.
The legacy `openrec_rank_model_loaded` gauge continues to describe item ranking.

## Feature compatibility

The global catalog describes shared business features. Offline training saves each
model's selected subset, fitted encoders, feature-definition fingerprints, training
parameters and checksums in an immutable release. Publishing loads that selection;
changing it requires retraining in rec-algorithm.

New sidecars validate only their selected definitions against the installed catalog,
so unrelated catalog additions do not invalidate them. Older sidecars retain their
original provenance validation. Deployment rejects selected columns with no
materialized online values. This is a presence check, not a freshness or coverage SLA.
Each scoring request uses a consistent model and encoded-feature snapshot, including
during concurrent publication or refresh. Failed refresh keeps the previous snapshot.

CPU LR/FM models with a fitted sidecar precompute static user, candidate and session
projections when loading or refreshing a snapshot. Requests combine these projections
with batch-encoded context/interaction features; FM preserves interactions across all
feature roles. The additional numeric cache uses one float32 per entity for LR and
`factor_dim + 2` for FM, plus entity lookup indexes. Publication and refresh rebuild the
cache before activation. CUDA, LightGBM and legacy models use batched feature matrices;
CPU PyTorch inputs share the assembled NumPy buffer. These CPU optimizations require
no additional dependency or checkpoint conversion. Floating-point reassociation can produce small
score differences from the original dense evaluation.

Offline sample validation, point-in-time joins, FeatureSpace fitting and evaluation
gates are documented in [rec-algorithm](https://github.com/open-rec/rec-algorithm). Rank-engine only
loads the resulting checkpoint and fitted sidecar for online scoring.

### load a model first

`/model/score` returns `MODEL_NOT_LOAD_YET` until a checkpoint is loaded — this is the step most
easily missed. From the OpenRec workspace root, use:

```shell
curl -X POST http://127.0.0.1:8123/model/load \
  -H 'Content-Type: application/json' \
  -d '{"type": "lr", "model": "openrec/model/rank/item/lr/lr.pth", "feature": "openrec/model/rank/item/lr/lr.features.json"}'
```

When running from the `rank-engine` directory, prefix both host paths with `../`. The cluster
Compose does not use these relative paths: it mounts the selected bootstrap directory at `/bootstrap-models`
and configures `/bootstrap-models/rank/item/lr/lr.pth` plus the matching feature sidecar. User ranking
uses `/bootstrap-models/rank/user/lr/lr.pth`; requests set `target_type=user` and use `candidate_ids`.

| Field | Default | Meaning |
|---|---|---|
| `type` | `lr` | registered model type: `lr`, `fm`, or `lightgbm` |
| `model` | `lr.pth` | path to the PyTorch `state_dict` or LightGBM text model |
| `dim` | `1024` | input feature width — **must** match what the checkpoint was trained with |
| `feature` | `null` | persisted feature-space JSON; inferred from the model path when possible |
| `factor_dim` | inferred | optional FM latent width; normally inferred from the checkpoint |

When `feature` is available, rank-engine encodes the already-materialized Redis user/item rows with
the exact training vocabulary and derives `dim` from it. `dim` remains only as a compatibility
fallback for legacy checkpoints without a sidecar.

For a legacy model without a feature sidecar, `dim` constructs `LRModel(dim)` before
`load_state_dict`, so a mismatch fails to load. The current generated bootstrap checkpoint in
[model](https://github.com/open-rec/openrec/tree/master/model) includes a fitted sidecar and manifest; use their
recorded input dimension rather than a historical hard-coded width. The sample item LR
manifest currently records 423, which may change when the bundle is regenerated.

### score

Use `POST /model/score` for the general API. The optional `/model/score/static` route
accepts the same envelope and lets rec-server omit the per-candidate feature maps.
The engine checks the context and interaction dimensions on the exact runtime
used for inference, including after a model switch. A model using either block
returns HTTP 409 before scoring. Send the complete batch to `/model/score` in that
case. A previous engine without the optional route returns HTTP 404. Both successful
routes return the same score map. Include both paths in per-route monitoring.

```shell
curl -X POST http://127.0.0.1:8123/model/score \
  -H 'Content-Type: application/json' \
  -d '{"user_id": "test", "item_ids": ["5105858", "3785327", "123"]}'
```

```json
{
    "code": 0,
    "status": "success",
    "data": {
        "123": 0.0,
        "5105858": 0.6175433993339539,
        "3785327": 0.510399341583252
    },
    "message": ""
}
```

Items with no cached features score `0.0` rather than being dropped (`123` above). An unknown
`user_id` falls back to a zero user-feature vector, so the response is still well-formed.
