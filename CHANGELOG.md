# Changelog

## 0.2.8 — 2026-12-30

- Add a CPU serving image for the starter workspace. Keep the separate CUDA and nvForest image for GPU deployments.
- Allow Compose to select the Dockerfile, serving image and model device.
- Install the CPU build of PyTorch in CI and check the installed runtime before testing.

## 0.2.7 — 2026-12-30

- Score explicit `user_ids` and `item_ids` as well as generic `candidate_ids`. Reject conflicting typed lists.
- Configure item and user defaults independently in `conf/models.yaml`. Both targets start with LR unless overridden.
- Synchronize verified model revisions through optional PostgreSQL or SQLite metadata. Preserve file mode and report pending targets in health checks.
- Move serving code into `core`, image recipes into `docker` and dependency lists into `requirements`. Exercise CUDA paths when a GPU is available.

## 0.2.6 — 2026-12-29

- Synchronize active model releases across ranking replicas. Check release digests before admitting a recovered model.
- Expose model revisions and pending targets in health responses. Replicas need the same artifact paths and shared storage with file locking and atomic rename.

## 0.2.5 — 2026-12-29

- Separate model lifecycle, feature, deployment, API and testing guides.
- Align the service version and CI dependency with OpenRec v0.2.5. The scoring interface and model formats remain unchanged.

## 0.2.3 — 2026-12-28

- Apply changed feature rows in the background and periodically rebuild the full snapshot. Incremental polling and refresh on a missing item are opt-in.
- Support historical event-time snapshots and the four catalog 19 temporal features. Use the matching rec-algorithm package and fitted feature space with each model.
- Expose snapshot refresh, garbage collection and thread switching metrics. Startup freezing, a custom GC threshold and a shorter interpreter switch interval are optional tuning controls. Test their effects under representative traffic.

## 0.2.2 — 2026-12-27

- Serialize typed score batches and verify the active model snapshot when receiving compact requests from rec-server. Full requests remain available for models that require context.
- Mount sample models from the distribution's `model/` directory or a custom root. Keep runtime releases in the shared model volume.
- Deploy the matching rank-engine before enabling compact requests on rec-server. Existing full scoring requests remain supported.

## 0.2.1 — 2026-12-26

- Expose GET /model/current/{target} under the model load lock so the console can resolve interrupted item and user activations.
- Verify runtime metadata through the HTTP load contract for LR, FM and LightGBM.

## 0.2.0 — 2026-10-18

- Separate HTTP handling, model lifecycle, feature loading and inference orchestration.
- Add a model registry and LR/FM serving forward entry points while reusing rec-algorithm
  checkpoint definitions; retain CPU projections and batched GPU inference.
- Keep LightGBM CPU/GPU prediction and conversion together under `models/lightgbm/`;
  reserve `backends/` for reusable execution frameworks such as Torch.
- Publish model, feature snapshot and executor as one runtime version, preserving
  in-flight requests during feature refresh and model replacement.
- Preserve existing HTTP and artifact contracts; add model-extension and HTTP lifecycle
  regression coverage. See [architecture and extension guidance](docs/architecture.md).

## 0.1.0 — 2026-10-05

First coordinated release. See [release notes](https://github.com/open-rec/rank-engine/blob/v0.1.0/RELEASE_NOTES.md) for features, compatibility and known limitations.
