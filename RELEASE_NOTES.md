# rank-engine v0.2.3

Part of the OpenRec v0.2.3 source distribution.

- Apply changed feature rows in the background and periodically rebuild the full snapshot. Incremental polling and refresh on a missing item are opt-in.
- Support historical event-time snapshots and the four catalog 19 temporal features. Use the matching rec-algorithm package and fitted feature space with each model.
- Expose snapshot refresh, garbage collection and thread switching metrics. Startup freezing, a custom GC threshold and a shorter interpreter switch interval are optional tuning controls. Test their effects under representative traffic.

See the [component guide](README.md) for setup and configuration.
