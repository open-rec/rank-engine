"""Optional shared, append-only model configuration. Model bytes stay in artifact storage."""
import hashlib
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass


class RuntimeUnavailable(RuntimeError):
    """Storage failed before a usable response was received."""


class RuntimeConflict(RuntimeError):
    """A different writer already published a successor."""


class PublicationUnknown(RuntimeError):
    """A transaction reached commit, but the database did not confirm its outcome."""


@dataclass(frozen=True)
class Snapshot:
    version: int = 0
    digest: str | None = None
    raw: bytes | None = None

    def verify(self):
        if self.version <= 0 or not self.raw or hashlib.sha256(self.raw).hexdigest() != self.digest:
            raise ValueError("invalid model runtime revision or digest")


class RuntimeStore:
    """Each target owns its transaction. Only schema initialization is shared."""

    def __init__(self, url, namespace):
        self.sqlite = url.startswith("sqlite:///")
        if not self.sqlite and not url.startswith(("postgresql://", "postgres://")):
            raise ValueError("unsupported rank runtime storage backend")
        self.url = url
        self.namespace = namespace
        self.initialized = False
        self._init_lock = threading.Lock()

    def _ensure_schema(self, db):
        with self._init_lock:
            if self.initialized:
                return
            # The process lock covers local workers. PostgreSQL also serializes replicas.
            if not self.sqlite:
                db.execute("SELECT pg_advisory_xact_lock(8367238123)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS openrec_rank_runtime (
                    namespace TEXT NOT NULL, target TEXT NOT NULL, revision BIGINT NOT NULL,
                    snapshot TEXT NOT NULL, digest TEXT NOT NULL,
                    PRIMARY KEY (namespace, target, revision)
                )
            """)
            db.commit()
            self.initialized = True

    @contextmanager
    def _transaction(self, *, publishing=False):
        if not self.sqlite:
            import psycopg

        database_error = sqlite3.Error if self.sqlite else psycopg.Error
        committing = False
        try:
            if self.sqlite:
                db = sqlite3.connect(self.url.removeprefix("sqlite://"), timeout=3)
            else:
                db = psycopg.connect(
                    self.url, connect_timeout=3, options="-c statement_timeout=5000 -c lock_timeout=3000"
                )
            try:
                if not self.initialized:
                    self._ensure_schema(db)
                with db:
                    yield db
                    committing = publishing
            finally:
                db.close()
        except database_error:
            self.initialized = False
            # Do not put connection strings or credentials in logs or API errors.
            if committing:
                raise PublicationUnknown("rank runtime commit not confirmed") from None
            raise RuntimeUnavailable("rank runtime storage unavailable") from None

    def _sql(self, query):
        return query if self.sqlite else query.replace("?", "%s")

    def _latest(self, db, target):
        row = db.execute(self._sql("""
            SELECT revision, digest, snapshot FROM openrec_rank_runtime
            WHERE namespace = ? AND target = ? ORDER BY revision DESC LIMIT 1
        """), (self.namespace, target)).fetchone()
        return Snapshot(row[0], row[1], row[2].encode()) if row else Snapshot()

    def read(self, target):
        with self._transaction() as db:
            return self._latest(db, target)

    def publish(self, target, expected, raw):
        digest = hashlib.sha256(raw).hexdigest()
        with self._transaction(publishing=True) as db:
            previous = self._latest(db, target)
            if previous.raw is not None:
                previous.verify()
                if previous.digest == digest:
                    return previous
            if previous.version != expected:
                raise RuntimeConflict("model runtime changed, synchronize before publishing")
            version = expected + 1
            write = db.execute(self._sql("""
                INSERT INTO openrec_rank_runtime(namespace, target, revision, snapshot, digest)
                VALUES (?, ?, ?, ?, ?) ON CONFLICT (namespace, target, revision) DO NOTHING
            """), (self.namespace, target, version, raw.decode(), digest))
            if write.rowcount != 1:
                raise RuntimeConflict("concurrent model publication")
            return Snapshot(version, digest, raw)
