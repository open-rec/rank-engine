# Serving architecture and model extensions

Rank-engine owns online inference. Training definitions, feature encoders and checkpoint
contracts remain in rec-algorithm. The serving wrappers reuse those definitions rather
than maintaining a second copy of the training models.

## Application replicas

The OpenRec Cluster launcher shares model revisions through PostgreSQL. Each ranker
reads the latest item and user publications at startup, then polls for changes. A new
replica can start with an empty local state directory. It needs the same model files
and feature sidecars at the published paths. A shared volume or identical local
copies work. The database stores only load settings and checksums.

Each process validates releases locally and maintains its own inference and feature
state. An already loaded scorer reads memory on the request path. Compare
`model_runtime` and `model_revisions` on both `/health` responses after a publication.

HAProxy balances scoring across healthy instances and sends model management
to a primary with a backup. See the [application recovery guide](https://github.com/open-rec/openrec/blob/master/docs/reliability.md).

## Code ownership

Run `bash start.sh` from the repository root. The Uvicorn import path is
`core.server.main:app`. Use `python -m core.server.verify_replay` for the replay CLI.
The image copies the runtime package and default configuration separately.

| Location | Responsibility |
|---|---|
| `core/server/main.py` | FastAPI application, HTTP routes, worker lifecycle, health and metrics |
| `core/server/config.py` | Environment settings and model defaults |
| `core/server/proto.py`, `core/server/error_code.py` | Request and response schemas, business errors |
| `core/server/verify_replay.py` | Compare offline and online feature vectors at a replay cutoff |
| `core/service/feature_source.py` | Read Redis entities and materialize user, item and session rows |
| `core/service/event_features.py` | Merge event snapshots, validate replay cutoffs and recompute time windows |
| `core/service/feature_service.py` | Build encoded snapshots with a fitted feature space |
| `core/service/feature_refresh.py`, `core/service/feature_delta.py` | Schedule full refreshes, consume Redis changes and prepare replacement snapshots |
| `core/service/model_service.py` | Coordinate model loading, recovery, atomic runtime replacement and unloading |
| `core/service/publication.py` | Store release records, verify artifacts, probe models and lock shared publications |
| `core/service/runtime_store.py` | Read and append versioned model configurations in PostgreSQL or SQLite |
| `core/service/inference_service.py` | Pin a runtime for a request, prepare candidates and return scores |
| `core/models/registry.py` | Explicit registry of supported serving model types |
| `core/models/bootstrap.py` | Resolve item and user defaults from `conf/models.yaml` and environment overrides |
| `core/models/base.py` | `ModelDefinition`, `LoadedModel` and `Predictor` contracts |
| `core/models/lr/`, `core/models/fm/` | Model construction, checkpoint validation and serving forward entry points |
| `core/models/common/` | Shared LR/FM CPU projection preparation and scoring |
| `core/models/lightgbm/model.py` | LightGBM loading, validation and CPU/GPU predictor selection |
| `core/models/lightgbm/predictor.py` | Native CPU prediction and nvForest GPU execution |
| `core/models/lightgbm/converter.py` | GPU tree conversion preserving missing-value and sigmoid semantics |
| `core/backends/torch_backend.py` | Reusable Torch checkpoint helpers, device selection and batched execution |
| `core/inference/batch.py` | Candidate feature encoding and lazy dense-matrix assembly |
| `core/inference/runtime.py` | `ModelRuntime` and the batch/projection executor |
| `core/inference/metrics.py` | Feature hits, batch sizes and executor latency |
| `core/util/redis_util.py` | Shared Redis client |

`core/backends/` holds execution frameworks that can serve multiple model types. Torch is
shared by LR and FM. The current LightGBM predictor is model-specific and belongs under
`core/models/lightgbm/`; there is no separate LightGBM backend directory or service.
Both implement the `Predictor` interface where dense prediction is needed.

## Model lifecycle and request flow

1. `ModelService.load` resolves a registered definition and prepares the feature snapshot.
   It validates the target and feature-space model type, selects the device, and asks the
   definition to load the checkpoint and prepare an executor.
2. The service persists activation state and publishes a `ModelRuntime` containing the
   loaded model, definition, feature snapshot, executor and public metadata. Preparation
   must finish before the new runtime replaces the active one.
3. `InferenceService.score` captures one runtime for the request. It retains that runtime
   even if a background refresh or another load publishes a replacement.
4. Feature batching preserves the original candidate positions when encoding request
   context. Unknown candidates receive `0.0`. The executor scores known candidates and
   the service maps the results back to candidate IDs.
5. Feature refresh reuses the runtime's fitted encoder to prepare a new snapshot and
   executor, then replaces the runtime only
   if the active version still matches the one it started with. Existing requests can
   finish using their captured version. A failed preparation leaves that version usable.

Item and user targets use separate lifecycle locks and background workers for
publication polling and incremental refresh. A full item refresh can run while
the user model synchronizes. GPU model construction and shared database schema
initialization each have their own lock. Scoring only takes a short lock to
capture a runtime.

Scoring, health and metrics read the same active runtime for each target. The feature
builder holds no active snapshots. Removing a runtime releases its rows once any
requests or refresh workers using it finish.

Treat published snapshots and metadata as read-only. `ModelRuntime` is a frozen dataclass,
but its nested dictionaries and arrays are not deeply frozen. Do not mutate them after
publication. Projection caches belong to the executor; they are not stored in the feature
snapshot or attached to the training model.

## Adding a model

Create a definition in `core/models/<name>/model.py`. Set its `family` and checkpoint
`extension` and implement the following methods.

- `load(info, dim, device) -> LoadedModel`: load and validate weights, create a predictor,
  and return model-specific metadata. Preserve the artifact contract used by the producer.
- `prepare(loaded, snapshot)`: return an executor implementing `score(batch)`, ready for
  publication. A dense predictor can use `BatchExecutor(loaded.predictor)`.
- `Predictor.predict(matrix)`: return one score per input row in the same order. Existing
  models return positive-class probabilities, which callers use directly as ranking scores.

Register a definition instance in `MODEL_REGISTRY`. Generic model loading and scoring do
not need another model-type branch in `core/server/main.py` or the service classes. Registration
only enables online serving: a new model may also need training, release validation and
control-plane support in other repositories.

Bootstrap validation and bundle filenames come from the same registry.
Keep the producer and replay options aligned.

Use `TorchBackend` for compatible Torch models. Keep framework-independent or
model-specific predictors with their models. Introduce a new shared backend when adding
an execution framework that needs reusable infrastructure.

The current recovery record preserves the existing `Model` request fields, including FM's
`factor_dim`. If a new model needs additional load parameters, deliberately extend and
validate the request and recovery contracts; arbitrary metadata is not automatically
persisted as load configuration.

## Forward and operator optimization

LR and FM expose serving forward entry points in their respective `forward.py` files.
They currently delegate to the rec-algorithm model's forward method. These are places to
introduce model-specific execution changes without changing the training checkpoint.
Reusable custom or fused operators can be introduced under `operators/` when implemented;
that directory is not currently required.

CPU LR/FM may use static projections instead of calling the dense forward. Changing a
forward therefore also requires validating or disabling its projection optimization.
Exact model-type checks avoid replacing an arbitrary subclass's custom forward with the
standard LR/FM projection formula.

`InferenceBatch.matrix()` assembles dense input only when requested. Preserve this lazy
behavior: the projection executor consumes candidate IDs and dynamic feature blocks
without allocating the full dense batch. Rebuild projections when publishing new weights
or refreshing features.

LightGBM's GPU path preserves per-split missing-value semantics, including
`zero_as_missing`, and applies the original double-precision sigmoid to GPU-computed
margins. Keep these conversions with the model. GPU initialization errors fail activation;
they do not silently change the selected device to CPU. `MODEL_DEVICE=auto` selects CPU
when CUDA is unavailable. CPU deployments do not import CuPy or nvForest at startup.

## Compatibility and verification

This refactor preserves HTTP routes, request fields and defaults, response envelopes,
existing business error codes and checkpoint formats. New runtime publication codes are
listed in the [API guide](api.md#publication-confirmation).
`core.server.proto.UserItems` resolves `item_ids` and `user_ids` to `candidate_ids`
before runtime selection. A nonempty generic list takes precedence. See the
[scoring API](api.md#score) for target selection and conflict handling.
`session_id: null` still normalizes to an empty string. External consumers use HTTP.
Local tools that import Python modules should use the `core.` package prefix.

Run `./test.sh` from `rank-engine` for automatic GPU detection. Use
`RANK_TEST_DEVICE=cuda ./test.sh` to require real GPU validation. See
[Tests and replay](testing.md) for device selection and Python environment setup.

The suite covers model registration, dense/projection equivalence, publication and
refresh isolation, recovery, CPU/GPU device selection, LightGBM GPU precision and HTTP
load/score/refresh/clean behavior for both item and user targets. Add coverage for new
models at these boundaries, especially feature ordering and checkpoint compatibility.
Performance experiments should remain outside the repository, as separate local artifacts.
