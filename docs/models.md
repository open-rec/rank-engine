# Models and encoders

[OpenRec Rank Engine](../README.md)

## Models

LR, FM, and LightGBM are implemented. All consume the same persisted `FeatureSpace` vector; FM adds
second-order feature interactions and LightGBM uses tree inference without changing Redis materialization or `/model/score`.
Content-enabled sidecars can select item title, subcategory, tags and content age. Raw item
profiles are normalized through rec-algorithm's shared content materializer during every feature
refresh: title-like fields use the fitted sidecar's fixed-width feature hash, while content age is
recomputed from `pubTime` at refresh time. New item IDs therefore remain scoreable from content
without rebuilding a vocabulary.
See [serving architecture and model extensions](architecture.md) for the model lifecycle,
interface contracts and operator optimization guidance.

```text
core/
  server/      API, configuration, worker lifecycle and replay verification
  service/     feature refresh, model publication, recovery and scoring
  models/      model definitions, predictors and registry
    lr/        LR checkpoint loader and forward function
    fm/        FM checkpoint loader and forward function
    lightgbm/  CPU and GPU predictors and GPU conversion
    common/    static projections shared by LR and FM
  backends/    shared execution frameworks
  inference/   batches, versioned runtimes and scoring metrics
  util/        Redis client
```

`core/models/registry.py` declares the supported model definitions. A definition implements
`load(info, dim, device)` and `prepare(loaded, snapshot)`. Loading returns the model,
predictor and model-specific metadata; preparation returns an executor with `score(batch)`.
To add a model, implement and register a definition without adding branches to the HTTP
or service layers. Existing LR/FM definitions reuse rec-algorithm's training classes and
checkpoint format; their `forward.py` files are the serving entry points for future
operator optimizations. A changed forward must also validate or disable static projections.
Reusable custom operators can be added under `operators/` when needed.

ModelService publishes the model, feature snapshot and prepared executor together as a
`ModelRuntime`. Refresh builds a replacement runtime without mutating an in-flight
request's version. Projection caches belong to the executor, not the feature snapshot.
InferenceService preserves candidate ordering and missing-candidate behavior; dense matrices
are assembled lazily so projected LR/FM inference does not pay for unused dense inputs.
LightGBM-specific inference and nvForest integration live entirely under `core/models/lightgbm/`.
`core/backends/` is reserved for execution frameworks shared by multiple model types.
CUDA imports remain lazy, keeping CPU installations usable.

FM's `factor_dim` defaults to 8 during training and is recorded in the manifest. Loading also
derives it from the `factors` tensor, so activation and rollback remain self-contained.

Train a checkpoint with `rec-algorithm`, or use the generated example-fixture bootstrap bundle:

| Source | Type | Dim | Path |
|---|---|---|---|
| [model](https://github.com/open-rec/openrec/tree/master/model) | LR | from `lr.features.json` / `lr.manifest.json` (currently 423) | `openrec/model/rank/item/lr/lr.pth` from the workspace root |
| `rec-algorithm` `test_lr.py::test_train` | LR | depends on the fitted feature space | `{model_home}/rank/default/lr.pth` |

`model_home` uses `OPENREC_MODEL_HOME` first, then `OPENREC_MODEL_ROOT`, then the distribution
`openrec/model` when present, otherwise `rec-algorithm/model`. Every checkpoint must travel with its matching
`*.features.json`; the current default bundle is generated from `openrec/data/test`, not Douban.

## Session and request features

Fitted spaces can include `session`, `context`, and `interaction` roles in addition
to user/candidate vectors. `/model/score` accepts `session_id`, `context`, and
`candidate_contexts`; candidate-specific values override request values. Redis
`feature:session:*` snapshots use the same catalog compatibility check as user/item
snapshots, and session recency is recomputed on feature refresh. Missing sessions
use the existing cold-start zero vector.
An omitted, empty, or JSON `null` `session_id` means no session. The API normalizes
`null` to an empty string for compatibility with Java callers.

This serving capability does not imply that every feature is produced by
rec-server or available in cluster training. In particular, generic user-item
interaction values need an explicit candidate-context producer, and device or
subscription values must actually be supplied by the caller. The algorithm
runner advertises the narrower `training_models` capability set to rec-console.
Transformer experiment checkpoints are not supported by the serving lifecycle.


New producer snapshots also provide `recentEventStats` for refresh-time decay of
5m/1h/24h aggregates, 1/7/30-day conversion rates and commerce means. Legacy
snapshots retain their earlier limited refresh behavior until regenerated by
data-processor. Deploy and replay the producer alongside this consumer.
The LightGBM binary loader rejects non-binary objectives, including experiment
LambdaRank models whose raw scores are not click probabilities.
