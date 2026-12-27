# rank-engine v0.2.2

Part of the OpenRec v0.2.2 source distribution.

- Serialize typed score batches and verify the active model snapshot when receiving compact requests from rec-server. Full requests remain available for models that require context.
- Mount sample models from the distribution's `model/` directory or a custom root. Keep runtime releases in the shared model volume.
- Deploy the matching rank-engine before enabling compact requests on rec-server. Existing full scoring requests remain supported.

Use the [pinned component set](https://github.com/open-rec/openrec/blob/v0.2.2/release/openrec.json)
and the [upgrade and rollback guide](https://github.com/open-rec/openrec/blob/v0.2.2/RELEASE_NOTES.md).
See the [changelog](https://github.com/open-rec/rank-engine/blob/v0.2.2/CHANGELOG.md).
