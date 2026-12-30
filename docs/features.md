# Refresh online features

[OpenRec Rank Engine](../README.md)

## Snapshot loading

Features are loaded when a model is loaded, not while the Python module is imported. Redis is read
with incremental `SCAN` calls rather than the blocking `KEYS` command. After `FEATURE_REFRESH_SECONDS` (300 by default), a scoring request schedules a background
refresh while continuing to use the last usable snapshot. Each target has at most one refresh
worker, and failed attempts are retried no more than once per interval.
`/model/refresh-features` remains synchronous and can force an immediate refresh. Item and User rank use independent `item` and `user` feature namespaces; each namespace
owns its source-user vectors, candidate vectors, FeatureSpace, dimension, and refresh timestamp, so
loading or refreshing one model cannot change the other's encoding. `/health` reports both under
`features.item` and `features.user`. If automatic loading starts before Redis has data, the first
score request retries it.

Both full and incremental refresh reuse the fitted encoder loaded with the checkpoint.
Changing the sidecar on disk does not change a running model's encoding, even when the
new file has the same dimension. Publish a new checkpoint and sidecar together through
`/model/load` to change the encoder. Keep published files immutable so that replicas and
restarts can validate them against the saved digests.

For fast-changing inventories, set `FEATURE_MISS_REFRESH_SECONDS` to a positive
minimum interval shorter than `FEATURE_REFRESH_SECONDS`. When an item candidate
is absent from the snapshot the request returns its normal missing score of
zero and can schedule an earlier background refresh. Concurrent misses share
one worker per target per process. This rebuilds the entire item snapshot.
Check refresh time, Redis load and memory headroom before shortening the
interval. Changes to known items use the ordinary interval. The default
miss interval is zero. A fixed replay clock disables early refresh and
`FEATURE_REFRESH_SECONDS=0` disables both automatic paths.

### Incremental Redis refresh

For a Cluster deployment with the matching data-processor, set
`FEATURE_DELTA_SECONDS=1` on both services. Start the streaming job first.
Leave `FEATURE_REFRESH_SECONDS=300` and `FEATURE_MISS_REFRESH_SECONDS=0`
for an initial trial. A smaller positive interval such as `0.25` reduces
the time between polls and adds CPU work under continuous writes. The
poller waits for this interval after each pass. The default is zero.
A fixed replay clock or `FEATURE_REFRESH_SECONDS=0` disables polling.

Each process captures the Redis Stream position before loading the
catalog. It reads up to 4,096 entries per target per pass, deduplicates
IDs and fetches the latest data for changed entities. Only changed rows
are encoded and projected. Each version shares the last full snapshot and
keeps the latest edits by ID. Large patches split across 4,096 buckets
and copy only touched buckets. Deleted base IDs carry a tombstone until
reconciliation. LR and FM retain the dense base matrix and store individual
updated projections, so removal never moves unrelated rows. Active requests
retain their original snapshot. A trimmed cursor triggers a full rebuild. On a failed
patch the process retains its cursor and retries. Full refresh still
ages untouched time windows and picks up direct writes outside the stream.
During a full scan, the service fetches up to 500 string keys per Redis
`MGET`. It retries a batch with individual pipelined reads on a nil result
to distinguish a concurrent deletion from a key with the wrong type.
User-to-user ranking builds both sides from the same user data, so it skips
the item and item-feature scans.

Each namespace in `/health` exposes `snapshot_age_seconds` since the last
full activation. `delta_age_seconds` measures time since the last published
batch and can grow while idle. Monitor `openrec_rank_delta_batches_total`
by result, `openrec_rank_delta_entities_total` and
`openrec_rank_delta_seconds`. A nonzero score may precede a click update.
Measure convergence with an article whose score changes on click.

Allow memory for the base, edited rows, in-flight requests and periodic
full rebuilds. Memory use depends on the number of distinct IDs changed
since the last rebuild. Repeated changes to the same ID replace its patch.
The distribution's `benchmark/run_feature_refresh.sh` exercises both
individual publications and HTTP scoring during concurrent writes.
