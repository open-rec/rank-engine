# Tests and replay

[OpenRec Rank Engine](../README.md)

## CPU and GPU images

The prebuilt OpenRec workspace uses `docker/Dockerfile.cpu` for CPU inference.
It installs CPU-only PyTorch and verifies the serving imports during the build.
The CUDA image remains in `docker/Dockerfile`. Pass `--gpu` to the Cluster
launcher to request one NVIDIA device. The CPU and GPU containers share the
model configuration and API.

## Run tests in Docker

Check out `rank-engine` and `rec-algorithm` side by side. From `rank-engine`, run the
suite with Docker and BuildKit. GPU runs require NVIDIA drivers and Docker GPU support.

```shell
./test.sh
```

By default, the script checks `nvidia-smi` on the host and mounts one GPU with
`docker run --gpus`. It uses the first entry in `CUDA_VISIBLE_DEVICES` when set.
If the host reports no GPU or the list is empty or `-1`, the suite runs on CPU
and reports CUDA-only tests as skipped.

```shell
# Require GPU execution on host GPU 2 and run only the device tests
RANK_TEST_DEVICE=cuda CUDA_VISIBLE_DEVICES=2 ./test.sh test/test_device.py test/test_lightgbm_device.py

# Exercise the CPU path even on a GPU host
RANK_TEST_DEVICE=cpu ./test.sh
```

Once CUDA is selected, the run fails if Docker cannot expose the device, PyTorch
cannot access it, or CuPy or nvForest cannot load. Host GPU 2 appears as device 0
inside a container with a single GPU. These test settings leave the running
service and its `MODEL_DEVICE` unchanged.

The first run builds a dedicated image using `docker/Dockerfile` and
`docker/Dockerfile.test`. Both use the repository root as their build context.
Subsequent runs reuse `openrec/rank-engine:test-cuda` or
`openrec/rank-engine:test` and mount both source trees read-only. After changing
dependencies, run `./test.sh --build`. To reuse a compatible serving image, set
`RANK_TEST_BASE_IMAGE` when building. GPU images must include `requirements/cuda.txt`.

Local test builds use the Tsinghua University PyPI mirror for both application
and test packages, matching OpenRec's `deploy/start.sh cluster --local`. With `CI=true`
or `CI=1`, the script uses `https://pypi.org/simple`. An explicit
`RANK_PIP_INDEX_URL` overrides either default. The CUDA-specific Torch wheel
still uses the additional PyTorch index in `requirements/cuda.txt`.

Tests run with external networking disabled. They use in-memory feature snapshots,
temporary checkpoints and a local HTTP server. No Redis or running cluster is required.

## Run tests in a Python environment

```shell
python -m pip install -e ../rec-algorithm
python -m pip install -r requirements/test.txt
python -m pytest -q test
```

For GPU validation, also install `requirements/cuda.txt` and run
`RANK_TEST_DEVICE=cuda python -m pytest -q test` with a visible GPU.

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
python -m core.server.verify_replay --data "$split/train" --model-root "$split/models"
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
