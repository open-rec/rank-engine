# Scoring API

[OpenRec Rank Engine](../README.md)

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | readiness; HTTP 503 until Redis and required model feature snapshots are usable |
| GET | `/metrics` | HTTP and business-error counters, latency, and per-target model state |
| POST | `/model/load` | verify and publish a checkpoint and its feature space for one target |
| GET | `/model/current/{target}` | Wait for a concurrent load and return the active item or user model metadata, or null |
| POST | `/model/score` | score candidate items or users for a source user |
| POST | `/model/score/static` | score without per-candidate context when the active model permits it |
| POST | `/model/refresh-features` | rebuild the Redis-backed `item` and `user` feature caches |
| POST | `/clean` | unload both models and their feature snapshots, retain the saved releases |
| GET | `/` | Redirect to the interactive API documentation at `/docs` (HTTP 307) |

Rank-engine is an online inference service. Training belongs to rec-algorithm and runs
in the offline Spark job triggered by rec-console through Airflow. The former
`/model/train`, `/features`, and `/features/validate` endpoints have been removed;
feature discovery and selection validation use the rec-algorithm runner instead.
Deploy the companion rec-algorithm and rec-console changes together. Training can
complete while rank-engine is stopped and never activates a model automatically.

Loading a release builds both its model and feature snapshot before changing the
live scorer, so a failed load leaves the previously active version usable.

Each successful `/model/load` saves the load settings and file digests before activation.
With `RANK_RUNTIME_URL`, the service commits a revision per namespace and target.
Replaying an identical publication leaves the revision unchanged. A competing writer
must synchronize before publishing another change. Without a URL, the service saves
`MODEL_STATE_DIR/{item,user}.json` by atomic rename, including when `MODEL_SYNC_SECONDS=0`.
File mode can read version 1 files without digests. Automatic migration to shared
storage requires the artifact digests.

### Publication confirmation

`POST /model/load` accepts optional `target_type` and `expected_digests`. Supply
both `model` and `feature` SHA-256 strings inside `expected_digests`. The loader
checks the files before preparation and again before activation. Legacy callers
can omit these fields and let the fitted encoder identify the target.

Managed loads and `GET /model/current/{target}` return `runtime_revision` and
`digests`. The current-model lookup waits for the target's activation and checks
that the active version still matches the database. A default has revision zero.
Business errors use the existing HTTP 200 envelope.

| Code | Meaning | Action |
|---|---|---|
| 1003 | Model preparation or validation failed | Inspect the checkpoint and feature sidecar. |
| 1006 | Concurrent publication changed the revision | Synchronize and check the active release before issuing another publication. |
| 1007 | Runtime storage unavailable | Restore access before publishing. A failed lookup cannot confirm an activation. |
| 1008 | Publication or activation remains unconfirmed | Retain the pending intent. Read the current model again after synchronization. |

If a commit acknowledgement is lost, rank-engine reads the latest record once.
Only an exact match can activate the prepared runtime. The console checks the
target, release path, both artifact digests and any acknowledged revision.

At startup a target without a record can use its configured bootstrap paths. Once the
process has seen a publication for that target, a missing or invalid record, a changed
artifact or a Redis read failure leaves the record untouched. An unloaded target retries
on its next score request. Repair the files or explicitly publish a verified release.
A failed verification of a known publication leaves the target pending and returns HTTP 503
on `/health` until recovery. A storage outage alone permits serving a verified local model.

`/health` includes `model_runtime` with `managed`, per-target `current` and `desired` revision
numbers, `source` (`default`, `file` or `runtime`), `last_sync` in epoch seconds and
`unavailable_targets`. Revision zero represents the configured default. During an outage
`desired` shows the last observed revision and may be absent for a cold target.
Compare `model_revisions` for the active publication digests and `pending_targets` for
verification failures. See [replica synchronization](operations.md#replica-synchronization).

`/clean` drops both active runtimes, revisions and snapshot statistics. In-flight requests
can finish on their captured runtimes. The next score request, replica synchronization
or restart can restore the saved releases. Keep one worker per service instance.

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

When running from the `rank-engine` directory, prefix both host paths with `../`.
Cluster mounts the selected bootstrap directory at `/bootstrap-models` and reads
[independent item and user defaults](operations.md#startup-models) from `conf/models.yaml`.
Pass `user_ids` or use `candidate_ids` with
`target_type=user` to select that model.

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

`user_id` identifies the person receiving recommendations. Both scoring routes accept
the following candidate lists.

| Candidate field | Model selection |
|---|---|
| `item_ids` | Item model by default. Legacy requests with explicit `target_type=user` still work. |
| `user_ids` | User model. The request can omit `target_type`. |
| `candidate_ids` | Generic list used by rec-server. Set `target_type` to `item` or `user`. The default is `item`. |

A nonempty `candidate_ids` takes precedence over a typed list. The server returns HTTP
422 if both typed lists are nonempty or if a nonempty `user_ids` conflicts with
`target_type=item`. Missing candidates receive a score of `0.0` for either model.

To rank users for `user_0`, send the candidate user IDs in `user_ids`.

```shell
curl -X POST http://127.0.0.1:8123/model/score \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"user_0","user_ids":["user_1","user_2"]}'
```

To rank items, pass `item_ids` instead.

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
