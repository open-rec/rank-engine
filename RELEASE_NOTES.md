# rank-engine v0.2.1

Released on 2026-12-26 as part of the OpenRec v0.2.1 source distribution.

- Expose GET /model/current/{target} under the model load lock so the console can resolve interrupted item and user activations.
- Verify runtime metadata through the HTTP load contract for LR, FM and LightGBM.

Use the commits in the [OpenRec v0.2.1 manifest](https://github.com/open-rec/openrec/blob/v0.2.1/release/openrec.json).
To roll back, restore the compatible v0.2.0 component set and its saved state.
See the [changelog](https://github.com/open-rec/rank-engine/blob/v0.2.1/CHANGELOG.md).
