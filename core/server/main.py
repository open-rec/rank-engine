import asyncio
import gc
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from functools import cache
from typing import Literal

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    Gauge,
    generate_latest,
)

from core.server.config import Config
from core.server.error_code import ErrorCode, ReException
from core.server.proto import Model, ReResponse, ScoreResponse, UserItems
from core.service import feature_delta, feature_refresh
from core.service.feature_service import FeatureService
from core.service.inference_service import CandidateContextRequired, InferenceService
from core.service.latency import monitor
from core.service.model_service import ModelService
from core.service.runtime_store import PublicationUnknown, RuntimeConflict, RuntimeUnavailable
from core.util.redis_util import get_redis_client


def startup():
    model_service.startup()


@cache
def freeze_startup_objects():
    # CPython may have a nonempty permanent generation before the first import.
    # Extend it once per worker. A global unfreeze would also release objects
    # frozen by the interpreter or the embedding application.
    gc.collect()
    gc.freeze()


@asynccontextmanager
async def lifespan(app):
    thresholds = gc.get_threshold()
    interval = sys.getswitchinterval()
    switch_ms = Config.SERVER.THREAD_SWITCH_MS
    workers = []
    stop = threading.Event()
    task = asyncio.create_task(monitor())
    try:
        if switch_ms:
            sys.setswitchinterval(switch_ms / 1000)
        if Config.SERVER.GC_THRESHOLD > 0:
            gc.set_threshold(Config.SERVER.GC_THRESHOLD, *thresholds[1:])
        if Config.SERVER.GC_FREEZE_STARTUP:
            freeze_startup_objects()
        startup()
        for target in feature_service.NAMESPACES:
            if model_service.sync_interval > 0:
                workers.append(threading.Thread(
                    target=model_service.watch_models, args=(target, stop),
                    name=f"model-publications-{target}", daemon=True,
                ))
            if feature_delta.enabled():
                workers.append(threading.Thread(
                    target=feature_refresh.poll_deltas, args=(model_service, target, stop),
                    name=f"feature-deltas-{target}", daemon=True,
                ))
        for worker in workers:
            worker.start()
        yield
    finally:
        stop.set()
        await asyncio.gather(*(asyncio.to_thread(w.join, 5) for w in workers if w.is_alive()))
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if Config.SERVER.GC_THRESHOLD > 0:
            gc.set_threshold(*thresholds)
        if switch_ms:
            sys.setswitchinterval(interval)


app = FastAPI(title="OpenRec Rank Engine", version="0.2.8", lifespan=lifespan)
Gauge("openrec_rank_thread_switch_seconds", "Python worker thread switch interval").set_function(
    sys.getswitchinterval
)
feature_service = FeatureService()
model_service = ModelService(feature_service)
inference_service = InferenceService(model_service)
request_count = Counter(
    "openrec_rank_requests",
    "Rank Engine requests",
    ["method", "path", "status"],
)
request_latency = Histogram(
    "openrec_rank_request_latency_seconds",
    "Rank Engine request latency",
    ["method", "path"],
)
model_loaded = Gauge(
    "openrec_rank_model_loaded", "Whether a ranking model is loaded"
)
models_loaded = Gauge(
    "openrec_rank_models_loaded", "Loaded models by target", ["target_type"]
)
model_pending = Gauge(
    "openrec_rank_model_pending", "Replica waiting for a published model", ["target_type"]
)
runtime_unavailable = Gauge(
    "openrec_rank_runtime_unavailable", "Shared model runtime storage unreachable", ["target_type"]
)
snapshot_age = Gauge(
    "openrec_rank_feature_snapshot_age_seconds", "Age of the active in-memory feature snapshot",
    ["target_type"],
)
business_errors = Counter(
    "openrec_rank_business_errors",
    "Failed business requests",
    ["method", "path", "code"],
)


def request_path(request):
    route = request.scope.get("route")
    return route.path if route else "unmatched"


@app.middleware("http")
async def observe_request(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)
    started = time.monotonic()
    status = "500"
    try:
        result = await call_next(request)
        status = str(result.status_code)
        return result
    finally:
        path = request_path(request)
        request_count.labels(request.method, path, status).inc()
        elapsed = time.monotonic() - started
        request_latency.labels(request.method, path).observe(elapsed)
        if elapsed >= .3:
            logging.warning("rank_slow_http path=%s status=%s seconds=%.3f", path, status, elapsed)


@app.get("/metrics")
def metrics():
    with model_service.model_lock:
        model_loaded.set(int(model_service.current("item") is not None))
        for target in ("item", "user"):
            model_pending.labels(target).set(int(target in model_service.stale))
            runtime_unavailable.labels(target).set(int(target in model_service.unavailable))
            models_loaded.labels(target).set(int(model_service.current(target) is not None))
        for target, stats in model_service.feature_stats().items():
            age = stats["snapshot_age_seconds"]
            snapshot_age.labels(target).set(age if age is not None else float("nan"))
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def response(data=None, message=""):
    return ReResponse(
        code=0, status="success", data=data, message=message
    ).to_dict()


@app.exception_handler(ReException)
async def re_exception_handler(request: Request, exception: ReException):
    error = exception.error_code
    business_errors.labels(
        request.method, request_path(request), str(error.code)
    ).inc()
    return JSONResponse(
        status_code=200,
        content=ReResponse(
            code=error.code, status="fail", data=None, message=error.message
        ).to_dict(),
    )


@app.exception_handler(Exception)
async def unknown_exception_handler(request: Request, exception: Exception):
    logging.exception("unhandled request error")
    business_errors.labels(
        request.method,
        request_path(request),
        str(ErrorCode.UNKNOWN_ERROR.code),
    ).inc()
    return JSONResponse(
        status_code=503 if request.url.path == "/health" else 200,
        content=ReResponse(
            code=ErrorCode.UNKNOWN_ERROR.code,
            status="fail",
            data=None,
            message=ErrorCode.UNKNOWN_ERROR.message,
        ).to_dict(),
    )


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    try:
        redis_ok = bool(get_redis_client().ping())
    except Exception:
        redis_ok = False
    with model_service.model_lock:
        item_runtime = model_service.current("item")
        user_runtime = model_service.current("user")
        loaded = item_runtime is not None
        current = item_runtime.info if loaded else None
        user_loaded = user_runtime is not None
        user_current = user_runtime.info if user_loaded else None
        features = model_service.feature_stats()
        revisions = dict(model_service.applied)
        runtime_status = model_service.runtime_status()
        pending = sorted(model_service.stale)
        user_published = "user" in model_service.published_targets
    required = {"item"}
    file_published = not model_service.store and model_service.state_path("user").exists()
    if user_loaded or user_published or Config.MODEL.DEFAULTS.user.model or file_published:
        required.add("user")
    target_ready = {}
    for target, present, info in (
        ("item", loaded, current),
        ("user", user_loaded, user_current),
    ):
        stats = features[target]
        target_ready[target] = bool(
            present
            and info
            and stats["users"]
            and stats["candidates"]
            and stats["dim"] == info["dim"]
        )
    result = response(
        {
            "redis": redis_ok,
            "replay_epoch_seconds": Config.SERVER.REPLAY_EPOCH_SECONDS,
            "model_loaded": loaded,
            "model": current,
            "features": features,
            "user_model_loaded": user_loaded,
            "user_model": user_current,
            "targets_ready": target_ready,
            "required_targets": sorted(required),
            "model_revisions": revisions,
            "model_runtime": runtime_status,
            "pending_targets": pending,
            "ready": redis_ok and not pending
            and all(target_ready[target] for target in required),
        }
    )
    return JSONResponse(
        status_code=200 if result["data"]["ready"] else 503, content=result
    )


@app.get("/model/current/{target}")
def current_model(target: Literal["item", "user"]):
    """Wait for in-flight activation before reconciling a lost load response."""
    try:
        return response(model_service.confirmed(target))
    except RuntimeUnavailable:
        raise ReException(ErrorCode.RUNTIME_UNAVAILABLE)
    except PublicationUnknown:
        raise ReException(ErrorCode.PUBLICATION_UNKNOWN)


@app.post("/model/load")
def load_model(info: Model):
    try:
        return response(model_service.load(info))
    except ReException:
        raise
    except RuntimeConflict:
        raise ReException(ErrorCode.RUNTIME_CONFLICT)
    except RuntimeUnavailable:
        raise ReException(ErrorCode.RUNTIME_UNAVAILABLE)
    except PublicationUnknown:
        raise ReException(ErrorCode.PUBLICATION_UNKNOWN)
    except FileNotFoundError:
        raise ReException(ErrorCode.MODEL_NOT_FOUND)
    except Exception:
        logging.exception("model load failed")
        raise ReException(ErrorCode.LOAD_MODEL_FAILED)


@app.post("/model/refresh-features")
def refresh_features():
    try:
        for target in ("item", "user"):
            model_service.refresh_features(target, force=True)
        return response(model_service.feature_stats())
    except Exception:
        logging.exception("feature refresh failed")
        raise ReException(ErrorCode.LOAD_MODEL_FAILED)


@app.post("/clean")
def clean():
    model_service.clean()
    return response(message="model unloaded")


@app.post("/model/score", response_model=ScoreResponse)
def score(user_items: UserItems):
    return response(inference_service.score(user_items))


@app.post("/model/score/static", response_model=ScoreResponse)
def score_static(user_items: UserItems):
    """Allow omitted candidate contexts only for a compatible active model."""
    try:
        return response(inference_service.score(user_items, static_only=True))
    except CandidateContextRequired as error:
        raise HTTPException(status_code=409, detail="Use /model/score with candidate contexts") from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=Config.SERVER.HOST, port=Config.SERVER.PORT)
