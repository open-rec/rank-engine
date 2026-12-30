# Start the service

[OpenRec Rank Engine](../README.md)

## How it fits in

```
rec-server ──POST score request──> rank-engine ──> registered LR / FM / LightGBM predictor
                                       │
                                       └──reads user:* / item:* features──> Redis
```

Standalone deliberately bypasses ranking. In cluster, a rank-call failure may be caught by
rec-server and leave `rankScore` unset while recall/operation processing still returns candidates.
The cluster startup gate therefore checks rank-engine health and requires rank scores in its
recommendation smoke. `/health` on rec-server is liveness; `/ready` controls recommendation
admission. Check these gates and the returned scores rather than assuming nonempty results prove
ranking ran. Rank-engine remains a Python service; its callers and Spark jobs use Java 21.

## Install

Training model classes (LR, FM and LightGBM) and feature encoders come from the sibling
`rec-algorithm` project; rank-engine owns their serving adapters.
For a host installation, start each install block from the parent of both checkouts.

```shell
cd rec-algorithm
pip install -r requirements.txt
pip install -e .
```

```shell
cd rank-engine
pip install -r requirements/base.txt
```

## Start

Run the service from the `rank-engine` directory. See [feature refresh](features.md) for Redis snapshot requirements.

```shell
bash start.sh            # Starts core.server.main:app with Uvicorn
```

All settings can be supplied through environment variables; local defaults still use Redis on
`localhost:6379` and listen on `0.0.0.0:8123`. Interactive docs: http://127.0.0.1:8123/docs

## Cluster mode

Start `bigdata-platform` first so its external Docker network and Redis service exist, then:

```shell
docker compose -f docker-compose.cluster.yml up -d --build
curl http://127.0.0.1:8123/health
```

Compose uses `docker/Dockerfile` with the repository root as its build context.
To build the serving image directly from `rank-engine/`, run

```shell
docker build -f docker/Dockerfile --build-context algorithm=../rec-algorithm -t openrec/rank-engine:latest .
```

The build reuses the official PyTorch 2.10.0 CUDA 12.8 base image and upgrades
its Python runtime to `torch==2.10.0+cu129` with CUDA 12.9 libraries. nvForest and
PyTorch share this environment; no separate inference process is needed. The first
build downloads the replacement Torch/CUDA wheels as well as the tree inference libraries.
The image uses Ubuntu system Python; pip installation is explicitly enabled inside
the container with `PIP_BREAK_SYSTEM_PACKAGES=1`. It
uses the sibling `rec-algorithm` directory as a BuildKit additional context, joins
`openrec-bigdata`, reads Redis at `redis:6379`, mounts `OPENREC_MODEL_ROOT` (default `../openrec/model`) read-only at
`/bootstrap-models`, and mounts [conf/models.yaml](../conf/models.yaml) read-only.
Use `RANK_MODEL_CONFIG` with an absolute host file path for a custom configuration.
See [startup models](operations.md#startup-models) for independent item and user selection. The separate
`openrec-model-artifacts` volume is mounted at `/models` for retained releases and local state.
This component can start without a database. The OpenRec Cluster assembly enables
[shared runtime revisions](operations.md#replica-synchronization) by default.
The default deployment does not
require an NVIDIA runtime. To explicitly reserve all visible GPUs, add the repository-owned
override:

```shell
docker compose -f docker-compose.cluster.yml -f docker-compose.gpu.yml up -d --build
```

`MODEL_DEVICE=auto` selects CUDA when available and otherwise falls back to CPU. Keep one worker
unless each worker having its own model and feature cache is intentional.
LR/FM use batched CUDA inference when a GPU is visible to PyTorch, or CPU snapshot
projections otherwise. LightGBM uses nvForest GPU inference when CUDA is available,
and its native CPU predictor otherwise. GPU LightGBM uses double precision to preserve
tree thresholds and probability accuracy. The adapter preserves per-split missing-value
semantics (including `zero_as_missing`) and applies the original double-precision sigmoid
to GPU-computed margins, avoiding the importer's float32 sigmoid parameter. This does not guarantee bitwise identical
scores or a speedup for every batch size. `/model/load` and `/health` report the selected
device. GPU model initialization must succeed before activation; a failure retains the
previous model instead of silently running the new model on CPU.
An explicit `MODEL_DEVICE=cuda` still fails if CUDA is unavailable; use `auto` for fallback.
For GPU inference outside Docker, install `pip install -r requirements/cuda.txt` in a
Linux/Python 3.11+ environment with a CUDA 12.9 compatible driver. CPU-only installations
can continue using `requirements/base.txt`. GPU containers require the GPU Compose override
above to expose the host GPU. Standalone does not deploy rank-engine.

Regional registries and Python package mirrors can be selected without editing repository files:

```shell
RANK_BASE_IMAGE=registry.example.com/pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime \
RANK_PIP_INDEX_URL=https://pypi.example.com/simple \
docker compose -f docker-compose.cluster.yml build rank-engine
```

For a build using a complete local wheel cache, pass the Docker build arguments
`PIP_FIND_LINKS` (a wheel index reachable from the build) and `PIP_NO_INDEX=1`.
The build validates the base Torch 2.10.0 / CUDA 12.8 runtime before installing
`requirements/cuda.txt`, then runs `pip check` and verifies Torch 2.10.0+cu129,
LightGBM and nvForest. CUDA toolkit and Python binding versions are pinned to match
the Torch wheel and prevent transitive CUDA upgrades. The base image's
unused torchvision and torchaudio packages are removed to avoid unrelated dependency constraints.

For a host-side `rec-server`, use:

```properties
rank.open=true
rank.host=127.0.0.1
rank.port=8123
```

If `rec-server` also runs in the `openrec-bigdata` Docker network, use `rank.host=rank-engine`.
