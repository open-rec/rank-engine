"""Encode and verify model publications and support the local file backend."""
import fcntl
import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from core.server.config import Config
from core.inference.batch import prepare_batch
from core.server.proto import Model, UserItems


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def artifacts(model, feature):
    return {"model": digest(model), "feature": digest(feature) if feature else None}


def read(path):
    """Derive the revision and load instructions from exactly the same bytes."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None, None
    return hashlib.sha256(raw).hexdigest(), raw


def feature_target(feature):
    """Resolve old load requests before taking a target lock. The fitted encoder rechecks it."""
    if not feature:
        return "item"
    with Path(feature).open(encoding="utf-8") as source:
        return json.load(source).get("target_type", "item")


def legacy_path(path):
    # The archive itself is a durable marker for this volume and target.
    return path.with_suffix(".migrated.json")


def archive_legacy(path):
    """Retire a file after a confirmed DB publication, under the file writer lock."""
    archive = legacy_path(path)
    if not path.exists() or archive.exists():
        return
    os.replace(path, archive)
    sync_directory(path.parent)


def sync_directory(directory):
    parent = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)


def decode(raw, target):
    record = json.loads(raw)
    if record["schema_version"] != 1 or record["target_type"] != target:
        raise ValueError("invalid persisted model state")
    files = record["load"]
    if not files.get("model") or not files.get("type"):
        raise ValueError("incomplete persisted model state")
    return Model(**files), record.get("digests")


def probe(runtime):
    """Score a representative candidate before changing the live model."""
    users, candidates = runtime.snapshot["users"], runtime.snapshot["items"]
    if not users or not candidates:
        raise ValueError("cannot verify an empty model snapshot")
    request = UserItems(user_id=next(iter(users)), candidate_ids=[next(iter(candidates))],
                        target_type=runtime.info["target_type"])
    batch = prepare_batch(request, runtime)
    if len(batch.candidate_ids) != 1:
        raise ValueError("model probe returned no candidates")
    scores = runtime.executor.score(batch)
    if len(scores) != 1 or not math.isfinite(float(scores[0])):
        raise ValueError("invalid model probe score")


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def revision(path):
    try:
        return digest(path)
    except FileNotFoundError:
        return None


def bootstrap(target_type):
    defaults = Config.MODEL.DEFAULTS
    target = defaults.user if target_type == "user" else defaults.item
    if not target.model:
        return None
    return Model(type=target.type, model=target.model, feature=target.feature, dim=Config.MODEL.DIM)


def encode(loaded_info, digests):
    target_type = loaded_info["target_type"]
    load = {
        "type": loaded_info["type"],
        "model": str(Path(loaded_info["path"]).resolve()),
        "feature": (
            str(Path(loaded_info["feature"]).resolve())
            if loaded_info["feature"]
            else None
        ),
        "dim": loaded_info["dim"],
        "factor_dim": loaded_info.get("factor_dim"),
    }
    return json.dumps({
        "schema_version": 1,
        "target_type": target_type,
        "load": load,
        "digests": digests,
    }).encode()


def persist(path, loaded_info, digests):
    raw = encode(loaded_info, digests)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
        return hashlib.sha256(raw).hexdigest()
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
