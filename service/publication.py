"""Coordinate model replicas through the existing shared model volume."""
import fcntl
import hashlib
import math
from contextlib import contextmanager
from pathlib import Path

from inference.batch import prepare_batch
from proto import UserItems


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def artifacts(model, feature):
    return {"model": digest(model), "feature": digest(feature) if feature else None}


def validate(record, target):
    if record["schema_version"] != 1 or record["target_type"] != target:
        raise ValueError("invalid persisted model state")
    files = record["load"]
    if record.get("digests") and record["digests"] != artifacts(files["model"], files["feature"]):
        raise ValueError("published model or feature digest mismatch")


def probe(runtime, features):
    """Score a representative candidate before changing the live model."""
    users, candidates = runtime.snapshot["users"], runtime.snapshot["items"]
    if not users or not candidates:
        raise ValueError("cannot verify an empty model snapshot")
    request = UserItems(user_id=next(iter(users)), candidate_ids=[next(iter(candidates))],
                        target_type=runtime.info["target_type"])
    batch = prepare_batch(request, runtime, features)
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
