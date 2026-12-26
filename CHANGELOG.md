# Changelog

## 0.2.1 — release candidate, 2026-12-26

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
