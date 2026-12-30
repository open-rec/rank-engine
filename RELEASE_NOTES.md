# OpenRec Rank Engine v0.2.7

- Score explicit `user_ids` and `item_ids` as well as generic `candidate_ids`. Reject conflicting typed lists.
- Configure item and user defaults independently in `conf/models.yaml`. Both targets start with LR unless overridden.
- Synchronize verified model revisions through optional PostgreSQL or SQLite metadata. Preserve file mode and report pending targets in health checks.
- Move serving code into `core`, image recipes into `docker` and dependency lists into `requirements`. Exercise CUDA paths when a GPU is available.

## Upgrade and rollback

Rebuild the serving image with rec-algorithm 0.2.7. Use `./start.sh` or
`core.server.main:app`. Each replica needs access to the same model artifacts.
Cluster configures PostgreSQL by default. An empty `RANK_RUNTIME_URL` selects
file mode. Review the [migration rules](https://github.com/open-rec/rank-engine/blob/v0.2.7/docs/operations.md#replica-synchronization)
before the first database publication.

Back up the previous active records and models. For rollback to file mode,
stop publishers, restore or republish the intended versions for both targets
and verify them with a scoring request before accepting traffic.
