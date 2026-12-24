"""SQLite persistence for monitoring data.

* WAL mode + busy timeout -> one writer thread and many readers can work
  concurrently (Streamlit sessions, background analysis threads).
* One connection per thread (sqlite3 connections are not shared).
* Versioned schema with forward-only migrations.
* All writes go through `write_batch`, executed inside a single transaction.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger("observability.storage")

SCHEMA_VERSION = 1

_MIGRATIONS: Dict[int, List[str]] = {
    1: [
        """CREATE TABLE IF NOT EXISTS traces (
            trace_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            root_span_id TEXT,
            start_time REAL NOT NULL,
            end_time REAL,
            duration_ms REAL,
            status TEXT NOT NULL,
            error_type TEXT,
            attributes TEXT
        )""",
        "CREATE INDEX IF NOT EXISTS ix_traces_start ON traces(start_time)",
        "CREATE INDEX IF NOT EXISTS ix_traces_status ON traces(status)",
        """CREATE TABLE IF NOT EXISTS spans (
            span_id TEXT PRIMARY KEY,
            trace_id TEXT NOT NULL,
            parent_span_id TEXT,
            name TEXT NOT NULL,
            kind TEXT NOT NULL,
            agent_name TEXT,
            operation TEXT,
            start_time REAL NOT NULL,
            end_time REAL,
            duration_ms REAL,
            status TEXT NOT NULL,
            error_type TEXT,
            error_message TEXT,
            thread_name TEXT,
            attributes TEXT
        )""",
        "CREATE INDEX IF NOT EXISTS ix_spans_trace ON spans(trace_id)",
        "CREATE INDEX IF NOT EXISTS ix_spans_start ON spans(start_time)",
        "CREATE INDEX IF NOT EXISTS ix_spans_kind_name ON spans(kind, name)",
        """CREATE TABLE IF NOT EXISTS agent_executions (
            execution_id TEXT PRIMARY KEY,
            trace_id TEXT NOT NULL,
            agent_name TEXT NOT NULL,
            operation TEXT,
            start_time REAL NOT NULL,
            end_time REAL,
            duration_ms REAL,
            status TEXT NOT NULL,
            llm_calls INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER,
            output_tokens INTEGER,
            total_tokens INTEGER,
            tokens_estimated INTEGER NOT NULL DEFAULT 0,
            retries INTEGER NOT NULL DEFAULT 0,
            failed_operations INTEGER NOT NULL DEFAULT 0
        )""",
        "CREATE INDEX IF NOT EXISTS ix_exec_trace ON agent_executions(trace_id)",
        "CREATE INDEX IF NOT EXISTS ix_exec_start ON agent_executions(start_time)",
        "CREATE INDEX IF NOT EXISTS ix_exec_agent ON agent_executions(agent_name, start_time)",
        """CREATE TABLE IF NOT EXISTS llm_calls (
            call_id TEXT PRIMARY KEY,
            trace_id TEXT NOT NULL,
            span_id TEXT NOT NULL,
            agent_name TEXT,
            provider TEXT NOT NULL,
            model TEXT,
            request_time REAL NOT NULL,
            response_time REAL,
            latency_ms REAL,
            ttft_ms REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            total_tokens INTEGER,
            token_source TEXT,
            status TEXT NOT NULL,
            error_type TEXT,
            retry_count INTEGER NOT NULL DEFAULT 0,
            streaming INTEGER NOT NULL DEFAULT 0,
            max_tokens INTEGER,
            prompt_chars INTEGER,
            response_chars INTEGER,
            finish_reason TEXT,
            prompt_payload TEXT,
            response_payload TEXT,
            cost_estimate REAL
        )""",
        "CREATE INDEX IF NOT EXISTS ix_llm_trace ON llm_calls(trace_id)",
        "CREATE INDEX IF NOT EXISTS ix_llm_time ON llm_calls(request_time)",
        "CREATE INDEX IF NOT EXISTS ix_llm_model ON llm_calls(model)",
        """CREATE TABLE IF NOT EXISTS events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT,
            span_id TEXT,
            ts REAL NOT NULL,
            event_type TEXT NOT NULL,
            agent_name TEXT,
            message TEXT,
            attributes TEXT
        )""",
        "CREATE INDEX IF NOT EXISTS ix_events_trace ON events(trace_id)",
        "CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts)",
        """CREATE TABLE IF NOT EXISTS errors (
            error_id TEXT PRIMARY KEY,
            fingerprint TEXT NOT NULL,
            trace_id TEXT,
            span_id TEXT,
            agent_name TEXT,
            operation TEXT,
            ts REAL NOT NULL,
            exc_type TEXT NOT NULL,
            message TEXT,
            stack TEXT,
            retry_count INTEGER NOT NULL DEFAULT 0,
            handled INTEGER
        )""",
        "CREATE INDEX IF NOT EXISTS ix_errors_ts ON errors(ts)",
        "CREATE INDEX IF NOT EXISTS ix_errors_fp ON errors(fingerprint)",
        "CREATE INDEX IF NOT EXISTS ix_errors_trace ON errors(trace_id)",
        """CREATE TABLE IF NOT EXISTS error_groups (
            fingerprint TEXT PRIMARY KEY,
            exc_type TEXT NOT NULL,
            sample_message TEXT,
            agent_name TEXT,
            operation TEXT,
            first_seen REAL NOT NULL,
            last_seen REAL NOT NULL,
            count INTEGER NOT NULL DEFAULT 0,
            last_trace_id TEXT
        )""",
        # Hourly aggregates. Survive raw-data retention so long-range history stays available.
        """CREATE TABLE IF NOT EXISTS metrics_hourly (
            bucket_start REAL PRIMARY KEY,
            executions INTEGER NOT NULL DEFAULT 0,
            exec_success INTEGER NOT NULL DEFAULT 0,
            exec_failed INTEGER NOT NULL DEFAULT 0,
            exec_duration_sum_ms REAL NOT NULL DEFAULT 0,
            llm_calls INTEGER NOT NULL DEFAULT 0,
            llm_failed INTEGER NOT NULL DEFAULT 0,
            llm_latency_sum_ms REAL NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens INTEGER NOT NULL DEFAULT 0,
            errors INTEGER NOT NULL DEFAULT 0
        )""",
        """CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        )""",
    ],
}

# table -> (columns, conflict clause)
_UPSERT_TABLES = {
    "traces": "trace_id",
    "spans": "span_id",
    "agent_executions": "execution_id",
    "llm_calls": "call_id",
    "errors": "error_id",
}


def _retry_locked(fn, attempts: int = 20, delay: float = 0.05):
    for i in range(attempts):
        try:
            return fn()
        except sqlite3.OperationalError as e:
            if "locked" not in str(e).lower() and "busy" not in str(e).lower() or i == attempts - 1:
                raise
            time.sleep(delay * (1 + i))


class Storage:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._local = threading.local()
        self._init_lock = threading.Lock()
        self._initialized = False
        self._connections: List[sqlite3.Connection] = []
        self._conn_lock = threading.Lock()

    # ------------------------------------------------------------------ setup
    def _connect(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        if self.db_path != ":memory:":
            directory = os.path.dirname(os.path.abspath(self.db_path))
            os.makedirs(directory, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        # Switching to WAL needs an exclusive lock and ignores the busy handler,
        # so several first-time connections can collide: retry briefly.
        _retry_locked(lambda: conn.execute("PRAGMA journal_mode=WAL").fetchone())
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=OFF")
        self._local.conn = conn
        with self._conn_lock:
            self._connections.append(conn)
        return conn

    def initialize(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            conn = self._connect()
            _retry_locked(lambda: conn.execute("BEGIN IMMEDIATE"))
            try:
                conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
                row = conn.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
                current = row["v"] or 0
                for version in sorted(v for v in _MIGRATIONS if v > current):
                    for stmt in _MIGRATIONS[version]:
                        conn.execute(stmt)
                    conn.execute("INSERT INTO schema_version(version) VALUES (?)", (version,))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            self._initialized = True

    def schema_version(self) -> int:
        self.initialize()
        row = self._connect().execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
        return int(row["v"] or 0)

    def close(self) -> None:
        with self._conn_lock:
            for c in self._connections:
                try:
                    c.close()
                except Exception:
                    pass
            self._connections.clear()
        self._local = threading.local()

    # ------------------------------------------------------------------ writes
    def write_batch(self, items: Sequence[Tuple[str, Dict[str, Any]]]) -> None:
        """Persist a batch of (table, row) items in one transaction.

        Rows for tables with a primary key are upserted, so a span written
        at start (status=running) is replaced by its final version.
        `error_groups` rows are merged (count += 1).
        """
        if not items:
            return
        self.initialize()
        _retry_locked(lambda: self._write_batch_once(items), attempts=5)

    def _write_batch_once(self, items: Sequence[Tuple[str, Dict[str, Any]]]) -> None:
        conn = self._connect()
        conn.execute("BEGIN IMMEDIATE")
        try:
            for table, row in items:
                if table == "events":
                    cols = list(row.keys())
                    conn.execute(
                        f"INSERT INTO events ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
                        [row[c] for c in cols],
                    )
                elif table == "error_groups":
                    conn.execute(
                        """INSERT INTO error_groups
                           (fingerprint, exc_type, sample_message, agent_name, operation, first_seen, last_seen, count, last_trace_id)
                           VALUES (?,?,?,?,?,?,?,1,?)
                           ON CONFLICT(fingerprint) DO UPDATE SET
                             last_seen=MAX(last_seen, excluded.last_seen),
                             count=count+1,
                             sample_message=excluded.sample_message,
                             last_trace_id=excluded.last_trace_id""",
                        (row["fingerprint"], row["exc_type"], row["sample_message"], row["agent_name"],
                         row["operation"], row["ts"], row["ts"], row["trace_id"]),
                    )
                elif table in _UPSERT_TABLES:
                    cols = list(row.keys())
                    pk = _UPSERT_TABLES[table]
                    updates = ",".join(f"{c}=excluded.{c}" for c in cols if c != pk)
                    conn.execute(
                        f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)}) "
                        f"ON CONFLICT({pk}) DO UPDATE SET {updates}",
                        [row[c] for c in cols],
                    )
                else:
                    raise ValueError(f"unknown table {table}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    # --------------------------------------------------------------- retention
    def rollup_and_cleanup(self, retention_days: int, rollup_retention_days: int, now: Optional[float] = None) -> Dict[str, int]:
        """Aggregate raw rows that are about to expire into `metrics_hourly`,
        then delete them. Returns the number of deleted rows per table."""
        self.initialize()
        now = time.time() if now is None else now
        cutoff = now - retention_days * 86400
        # Only roll up whole hours so a bucket is never split between raw + rollup.
        cutoff = cutoff - (cutoff % 3600)
        rollup_cutoff = now - rollup_retention_days * 86400
        conn = self._connect()
        deleted: Dict[str, int] = {}
        conn.execute("BEGIN IMMEDIATE")
        try:
            self._rollup_range(conn, 0, cutoff)
            for table, col in (("spans", "start_time"), ("agent_executions", "start_time"),
                               ("llm_calls", "request_time"), ("events", "ts"), ("errors", "ts"),
                               ("traces", "start_time")):
                cur = conn.execute(f"DELETE FROM {table} WHERE {col} < ?", (cutoff,))
                deleted[table] = cur.rowcount
            cur = conn.execute("DELETE FROM error_groups WHERE last_seen < ?", (cutoff,))
            deleted["error_groups"] = cur.rowcount
            cur = conn.execute("DELETE FROM metrics_hourly WHERE bucket_start < ?", (rollup_cutoff,))
            deleted["metrics_hourly"] = cur.rowcount
            conn.execute("INSERT INTO meta(key, value) VALUES('last_cleanup', ?) "
                         "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(now),))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        return deleted

    @staticmethod
    def _rollup_range(conn: sqlite3.Connection, start: float, end: float) -> None:
        bucket = "CAST(({col} / 3600) AS INTEGER) * 3600"
        conn.execute(
            f"""INSERT INTO metrics_hourly (bucket_start, executions, exec_success, exec_failed, exec_duration_sum_ms)
                SELECT {bucket.format(col='start_time')} AS b, COUNT(*),
                       SUM(status='completed'), SUM(status IN ('failed','timed_out','cancelled')),
                       COALESCE(SUM(duration_ms),0)
                FROM agent_executions WHERE start_time >= ? AND start_time < ? AND status != 'running'
                GROUP BY b
                ON CONFLICT(bucket_start) DO UPDATE SET
                  executions=executions+excluded.executions, exec_success=exec_success+excluded.exec_success,
                  exec_failed=exec_failed+excluded.exec_failed, exec_duration_sum_ms=exec_duration_sum_ms+excluded.exec_duration_sum_ms""",
            (start, end),
        )
        conn.execute(
            f"""INSERT INTO metrics_hourly (bucket_start, llm_calls, llm_failed, llm_latency_sum_ms, input_tokens, output_tokens, total_tokens)
                SELECT {bucket.format(col='request_time')} AS b, COUNT(*), SUM(status != 'completed'),
                       COALESCE(SUM(latency_ms),0),
                       COALESCE(SUM(CASE WHEN token_source='actual' THEN input_tokens END),0),
                       COALESCE(SUM(CASE WHEN token_source='actual' THEN output_tokens END),0),
                       COALESCE(SUM(CASE WHEN token_source='actual' THEN total_tokens END),0)
                FROM llm_calls WHERE request_time >= ? AND request_time < ?
                GROUP BY b
                ON CONFLICT(bucket_start) DO UPDATE SET
                  llm_calls=llm_calls+excluded.llm_calls, llm_failed=llm_failed+excluded.llm_failed,
                  llm_latency_sum_ms=llm_latency_sum_ms+excluded.llm_latency_sum_ms,
                  input_tokens=input_tokens+excluded.input_tokens, output_tokens=output_tokens+excluded.output_tokens,
                  total_tokens=total_tokens+excluded.total_tokens""",
            (start, end),
        )
        conn.execute(
            f"""INSERT INTO metrics_hourly (bucket_start, errors)
                SELECT {bucket.format(col='ts')} AS b, COUNT(*) FROM errors WHERE ts >= ? AND ts < ? GROUP BY b
                ON CONFLICT(bucket_start) DO UPDATE SET errors=errors+excluded.errors""",
            (start, end),
        )

    # ------------------------------------------------------------------- reads
    def query(self, sql: str, params: Iterable[Any] = ()) -> List[Dict[str, Any]]:
        self.initialize()
        cur = self._connect().execute(sql, tuple(params))
        return [dict(r) for r in cur.fetchall()]

    def get_trace(self, trace_id: str) -> Optional[Dict[str, Any]]:
        rows = self.query("SELECT * FROM traces WHERE trace_id = ?", (trace_id,))
        return rows[0] if rows else None

    def get_spans(self, trace_id: str) -> List[Dict[str, Any]]:
        return self.query("SELECT * FROM spans WHERE trace_id = ? ORDER BY start_time", (trace_id,))

    def get_llm_calls_for_trace(self, trace_id: str) -> List[Dict[str, Any]]:
        return self.query("SELECT * FROM llm_calls WHERE trace_id = ? ORDER BY request_time", (trace_id,))

    def get_events_for_trace(self, trace_id: str) -> List[Dict[str, Any]]:
        return self.query("SELECT * FROM events WHERE trace_id = ? ORDER BY ts, event_id", (trace_id,))

    def get_errors_for_trace(self, trace_id: str) -> List[Dict[str, Any]]:
        return self.query("SELECT * FROM errors WHERE trace_id = ? ORDER BY ts", (trace_id,))


class EphemeralStorage(Storage):
    """Read-side storage that opens a short-lived connection per query.

    Streamlit may run each rerun on a different thread; per-thread cached
    connections would accumulate. The dashboard therefore uses this class.
    """

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    def initialize(self) -> None:
        if self._initialized:
            return
        if self.db_path != ":memory:" and not os.path.exists(self.db_path):
            # Create the schema so an empty dashboard works on a fresh install.
            Storage(self.db_path).initialize()
        self._initialized = True

    def query(self, sql: str, params: Iterable[Any] = ()) -> List[Dict[str, Any]]:
        self.initialize()
        conn = self._open()
        try:
            return [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]
        finally:
            conn.close()
