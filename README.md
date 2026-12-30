# OpenRec Rank Engine

[![CI](https://github.com/open-rec/rank-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/open-rec/rank-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141.1-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-EE4C2C?logo=pytorch&logoColor=white)

Score candidate items or users in an OpenRec cluster. [rec-server](https://github.com/open-rec/rec-server)
sends a source user and candidates for scoring and combines the returned scores
with retrieval scores. The FastAPI service listens on port `8123` and serves PyTorch LR/FM
and LightGBM models trained by [rec-algorithm](https://github.com/open-rec/rec-algorithm).
Standalone bypasses this service by default.

Production Python packages live in [core/](core/). Startup defaults live in
[conf/](conf/), image recipes in [docker/](docker/), dependency lists in
[requirements/](requirements/) and tests in [test/](test/).

## API

After [starting the service](docs/deployment.md), check `GET /health` and the
loaded model for each target. [Load a checkpoint and score candidates](docs/api.md)
with `POST /model/load` and `POST /model/score`. Check `rankScore` in the
recommendation response to confirm scoring ran.

| Guide | What you can do |
|---|---|
| [Start the service](docs/deployment.md) | Install dependencies, configure CPU or GPU execution and connect rec-server. |
| [Scoring API](docs/api.md) | Load a model, check readiness and score item or user candidates. |
| [Models and encoders](docs/models.md) | Pair checkpoints with fitted feature spaces and inspect supported predictors. |
| [Refresh online features](docs/features.md) | Configure snapshots, cache misses and incremental Redis updates. |
| [Configuration and latency](docs/operations.md) | Tune runtime settings and diagnose event loop lag and memory pressure. |
| [Tests and replay](docs/testing.md) | Run `./test.sh` with automatic GPU detection or check feature alignment at a historical cutoff. |

[Serving architecture](docs/architecture.md) · [Sample bundles](https://github.com/open-rec/openrec/tree/master/model)

[OpenRec quick start](https://github.com/open-rec/openrec#quick-start) · [Release notes](RELEASE_NOTES.md) · [Changelog](CHANGELOG.md) · [Q&A](https://github.com/open-rec/openrec/discussions/categories/q-a)
