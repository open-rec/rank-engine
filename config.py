import math
import os


def _int(name, default):
    return int(os.getenv(name, str(default)))


def delta_interval():
    seconds = float(os.getenv("FEATURE_DELTA_SECONDS", "0"))
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("FEATURE_DELTA_SECONDS must be finite and non-negative")
    return seconds


def thread_switch_ms():
    value = _int("RANK_THREAD_SWITCH_MS", 0)
    if not 0 <= value <= 5:
        raise ValueError("RANK_THREAD_SWITCH_MS must be 0 (unchanged) or 1 to 5 ms")
    return value


class RedisConfig(object):
    HOST = os.getenv("REDIS_HOST", "localhost")
    PORT = _int("REDIS_PORT", 6379)
    DB = _int("REDIS_DB", 0)
    PASSWORD = os.getenv("REDIS_PASSWORD") or None
    SOCKET_TIMEOUT = float(os.getenv("REDIS_SOCKET_TIMEOUT", "2"))


def replay_epoch():
    value = os.getenv("OPENREC_REPLAY_EPOCH_SECONDS", "").strip()
    if not value:
        return 0
    seconds = int(value)
    if not 0 < seconds < 10**10:
        raise ValueError("OPENREC_REPLAY_EPOCH_SECONDS must be positive Unix seconds")
    return seconds


class ServerConfig(object):
    REPLAY_EPOCH_SECONDS = replay_epoch()
    REPLAY_STREAM_SNAPSHOTS = os.getenv(
        "OPENREC_REPLAY_STREAM_SNAPSHOTS", ""
    ).lower() == "true"
    HOST = os.getenv("RANK_HOST", "0.0.0.0")
    PORT = _int("RANK_PORT", 8123)
    WORKERS = _int("RANK_WORKERS", 1)
    GC_THRESHOLD = _int("RANK_GC_THRESHOLD", 0)
    GC_FREEZE_STARTUP = os.getenv("RANK_GC_FREEZE_STARTUP", "false").lower() == "true"
    THREAD_SWITCH_MS = thread_switch_ms()


class ModelConfig(object):
    ROOT = os.getenv("MODEL_ROOT", "/models")
    STATE_DIR = os.getenv("MODEL_STATE_DIR", os.path.join(ROOT, "active"))
    TYPE = os.getenv("MODEL_TYPE", "lr")
    PATH = os.getenv("MODEL_PATH")
    FEATURE_PATH = os.getenv("MODEL_FEATURE_PATH")
    USER_PATH = os.getenv("USER_MODEL_PATH")
    USER_FEATURE_PATH = os.getenv("USER_MODEL_FEATURE_PATH")
    DIM = _int("MODEL_DIM", 1024)
    REQUIRED = os.getenv("MODEL_REQUIRED", "false").lower() == "true"
    DEVICE = os.getenv("MODEL_DEVICE", "auto").lower()
    FEATURE_REFRESH_SECONDS = _int("FEATURE_REFRESH_SECONDS", 300)
    FEATURE_DELTA_SECONDS = delta_interval()
    FEATURE_MISS_REFRESH_SECONDS = _int("FEATURE_MISS_REFRESH_SECONDS", 0)


class Config(object):
    REDIS = RedisConfig
    SERVER = ServerConfig
    MODEL = ModelConfig
