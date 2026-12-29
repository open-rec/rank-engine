# rank-engine v0.2.6

- Synchronize active model releases across ranking replicas. Check release digests before admitting a recovered model.
- Expose model revisions and pending targets in health responses. Replicas need the same artifact paths and shared storage with file locking and atomic rename.

For deployment and rollback, follow the [OpenRec v0.2.6 release notes](https://github.com/open-rec/openrec/blob/v0.2.6/RELEASE_NOTES.md).
