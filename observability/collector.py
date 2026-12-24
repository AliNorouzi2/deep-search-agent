"""Non-blocking collector: agents enqueue records, one daemon thread writes them.

The calling thread never touches SQLite, so monitoring adds only the cost of
a `queue.put_nowait`. If the queue is full or the database fails, records are
dropped and counted - the research workflow is never blocked or crashed.
"""
from __future__ import annotations

import atexit
import logging
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .storage import Storage

logger = logging.getLogger("observability.collector")

_FLUSH = object()
_STOP = object()


class Collector:
    def __init__(
        self,
        storage: Storage,
        flush_interval_s: float = 0.5,
        batch_size: int = 200,
        queue_max_size: int = 10_000,
        maintenance: Optional[Callable[[], None]] = None,
        maintenance_interval_s: float = 6 * 3600,
    ):
        self.storage = storage
        self.flush_interval_s = flush_interval_s
        self.batch_size = batch_size
        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize=queue_max_size)
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._maintenance = maintenance
        self._maintenance_interval_s = maintenance_interval_s
        self._last_maintenance = 0.0
        self.dropped = 0
        self.write_failures = 0
        self.written = 0
        self._last_warning = 0.0

    # ----------------------------------------------------------------- public
    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="obs-writer", daemon=True)
            self._thread.start()
            atexit.register(self.stop)

    def submit(self, table: str, row: Dict[str, Any]) -> None:
        try:
            self._queue.put_nowait((table, row))
        except queue.Full:
            self.dropped += 1
            self._warn(f"observability queue full; dropped {self.dropped} record(s)")
        if self._thread is None or not self._thread.is_alive():
            try:
                self.start()
            except Exception:
                pass

    def flush(self, timeout: float = 5.0) -> bool:
        """Block until everything submitted so far is written (tests, shutdown)."""
        if self._thread is None or not self._thread.is_alive():
            self._drain_sync()
            return True
        done = threading.Event()
        try:
            self._queue.put((_FLUSH, done), timeout=timeout)
        except queue.Full:
            return False
        return done.wait(timeout)

    def stop(self) -> None:
        if self._thread and self._thread.is_alive():
            try:
                self._queue.put((_STOP, None), timeout=1)
                self._thread.join(timeout=5)
            except Exception:
                pass

    # ---------------------------------------------------------------- worker
    def _run(self) -> None:
        batch: List[Tuple[str, Dict[str, Any]]] = []
        deadline = time.monotonic() + self.flush_interval_s
        while True:
            timeout = max(0.0, deadline - time.monotonic())
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                item = None

            if item is not None:
                table, payload = item
                if table is _FLUSH:
                    self._write(batch)
                    batch = []
                    payload.set()
                    continue
                if table is _STOP:
                    self._write(batch)
                    return
                batch.append(item)

            if len(batch) >= self.batch_size or time.monotonic() >= deadline:
                self._write(batch)
                batch = []
                deadline = time.monotonic() + self.flush_interval_s
                self._maybe_maintain()

    def _drain_sync(self) -> None:
        batch = []
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item[0] in (_FLUSH, _STOP):
                if item[0] is _FLUSH:
                    item[1].set()
                continue
            batch.append(item)
        self._write(batch)

    def _write(self, batch: List[Tuple[str, Dict[str, Any]]]) -> None:
        if not batch:
            return
        try:
            self.storage.write_batch(batch)
            self.written += len(batch)
        except Exception as e:  # never propagate
            self.write_failures += 1
            self.dropped += len(batch)
            self._warn(f"observability write failed ({type(e).__name__}: {e}); dropped {len(batch)} record(s)")

    def _maybe_maintain(self) -> None:
        if self._maintenance is None:
            return
        now = time.monotonic()
        if self._last_maintenance and now - self._last_maintenance < self._maintenance_interval_s:
            return
        self._last_maintenance = now
        try:
            self._maintenance()
        except Exception as e:
            self._warn(f"observability retention cleanup failed: {e}")

    def _warn(self, msg: str) -> None:
        now = time.monotonic()
        if now - self._last_warning > 30:  # rate-limit warnings
            self._last_warning = now
            logger.warning(msg)

    def stats(self) -> Dict[str, int]:
        return {"queued": self._queue.qsize(), "written": self.written,
                "dropped": self.dropped, "write_failures": self.write_failures}
