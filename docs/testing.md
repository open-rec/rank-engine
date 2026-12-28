# Tests and replay

[OpenRec Rank Engine](../README.md)

## Test

From the `rank-engine` directory, install the sibling algorithm package and test dependencies, then run the focused unit suite.

```shell
pip install -e ../rec-algorithm
pip install -r requirements.txt -r requirements-test.txt
pytest -q test
```

The tests use in-memory feature snapshots and temporary checkpoints; Redis and a running
rank-engine service are not required. HTTP tests start a temporary local server.
GPU tests skip when CUDA is unavailable; to run them, install `requirements-cuda.txt`
and expose the GPU, then run the same suite. Coverage includes model registration,
versioned runtime refresh, CPU/GPU precision and the existing HTTP contracts.

## Reusable test image

Build `docker build -f Dockerfile.test -t openrec/rank-engine:test .` after building
`openrec/rank-engine:latest`. The test image keeps the serving dependencies and adds
pytest from `requirements-test-tools.txt`; it does not reinstall Torch.
Run tests with:

```shell
docker run --rm --entrypoint python -v "$PWD:/work:ro" \
  -w /work openrec/rank-engine:test -m pytest -p no:cacheprovider test
```

Use `--build-arg RANK_TEST_BASE_IMAGE=<image>` to test another serving image.

## Historical evaluation

Set `OPENREC_REPLAY_EPOCH_SECONDS` only for a disposable deployment of a fixed training
snapshot. The service checks the Redis feature snapshots against this cutoff and computes
recency, rolling windows and content age at that time. Health reports `replay_epoch_seconds`
(zero in live mode). In replay mode model metadata includes SHA-256 digests of the loaded
checkpoint and feature sidecar. Use an isolated model state directory for each family.

For an hourly Flink replay, also set `OPENREC_REPLAY_STREAM_SNAPSHOTS=true`
and use the producer's event-time mode. Pause ingestion before the decision,
wait for projection, and load a fresh snapshot at each new clock. Last event,
watermark and snapshot time must agree and precede the request. Retained
buckets are aged at request time. A zero-history bootstrap vector remains
valid. Snapshot mode without this flag still requires the exact cutoff.

## Check training and serving features at a replay cutoff

Use the matching rec-algorithm wheel and a disposable Redis instance initialized by
OpenRec from the same split and bootstrap bundle. Run from this repository with
the training CSVs and bundle available locally.

```bash
export REDIS_HOST=127.0.0.1 REDIS_PORT=6379
export OPENREC_REPLAY_EPOCH_SECONDS=1651680000
python verify_replay.py --data "$split/train" --model-root "$split/models"
```

The command checks the bundle hashes and clock, reconstructs both entity tables from
pre-cutoff events and loads live Redis data through FeatureService. It compares every
float32 input by entity ID for item LR, FM and LightGBM. A mismatch, non-finite value
or missing entity fails the command. The output only contains aggregate counts.
This read-only check covers fixed entity features. It excludes request context,
live stream updates and inference hardware. Feature-space schema 3 records optional
relative time and no-history encoders. Older sidecars keep their original transforms.

## Serving replay rankers

The LightGBM loader identifies the saved Booster objective and accepts
single-output `binary` and `lambdarank` models. Load the matching feature
sidecar with the existing `type=lightgbm` API. The LambdaRank load response
includes `objective=lambdarank`. The response score is a unit sigmoid of
the ranking margin for score fusion. It preserves ordering and has no
click-probability calibration. The binary loader keeps its existing response
and probability semantics. Other objectives fail activation.
