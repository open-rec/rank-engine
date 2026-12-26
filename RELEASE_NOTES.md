# rank-engine v0.2.1

Source release candidate for OpenRec, prepared 2026-12-26.

- Expose GET /model/current/{target} under the model load lock so the console can resolve interrupted item and user activations.
- Verify runtime metadata through the HTTP load contract for LR, FM and LightGBM.

Use the matching commits in the OpenRec distribution manifest. For rollback restore the
compatible v0.2.0 component set and its saved state. See [earlier changes](CHANGELOG.md).
