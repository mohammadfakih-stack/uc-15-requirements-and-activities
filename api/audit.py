"""The API's audit log: one entry per event, append-only, each carrying the hash of the entry before it, so an edited
or removed entry breaks the chain from that point (`verify`). It holds who, when, which job, fingerprints, models,
costs and decisions: never document text, findings or comments.

Two homes, chosen by config/uc15.yml's storage switch:
- AuditLog: one JSON line per event in a local file (storage off: development and tests).
- AuditTable: rows in uc15.audit_event in UC-15's own database (storage on; tracker UC-15-T26). A trigger refuses
  any update or delete, and each row's previous hash is read under a lock in the insert's own transaction, so the
  chain holds with several service processes.

    python -m api.audit verify [path]      the file, or with storage on the table
"""
import hashlib
import json
import os
import sys
import threading
from datetime import datetime, timezone
from typing import Optional, Tuple

GENESIS = "0" * 64


def _digest(prev: str, entry: dict) -> str:
    body = json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256((prev + body).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._last = GENESIS
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self._last = json.loads(line)["hash"]

    def write(self, event: str, **fields) -> dict:
        with self._lock:
            entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event,
                     **{k: v for k, v in fields.items() if v is not None}, "prev": self._last}
            entry["hash"] = _digest(self._last, entry)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._last = entry["hash"]
            return entry


class AuditTable:
    """The audit log in uc15.audit_event: the same entries and the same chain as AuditLog's file."""

    def __init__(self, conn_params: dict):
        from storage import db
        self._conn_str = db.connection_string(conn_params)

    def _connect(self):
        import pyodbc
        return pyodbc.connect(self._conn_str, timeout=30)

    def write(self, event: str, **fields) -> dict:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT TOP 1 current_row_hash FROM uc15.audit_event WITH (UPDLOCK, HOLDLOCK) "
                        "ORDER BY audit_id DESC")
            row = cur.fetchone()
            prev = row[0] if row else GENESIS
            entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event,
                     **{k: v for k, v in fields.items() if v is not None}, "prev": prev}
            entry["hash"] = _digest(prev, entry)
            body = {k: v for k, v in entry.items() if k != "hash"}
            cur.execute("INSERT INTO uc15.audit_event (ts, event, job_id, caller, person, request_id, entry, "
                        "prev_row_hash, current_row_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (entry["ts"], event[:50], entry.get("job_id"), entry.get("caller"), entry.get("person"),
                         entry.get("request_id"), json.dumps(body, ensure_ascii=False, default=str), prev,
                         entry["hash"]))
            conn.commit()
            return entry
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()


def verify_table(conn_params: dict) -> Tuple[bool, int, Optional[int]]:
    """(intact, rows checked, the audit_id of the first broken row or None), over uc15.audit_event."""
    from storage import db
    import pyodbc
    conn = pyodbc.connect(db.connection_string(conn_params), timeout=30)
    try:
        cur = conn.cursor()
        cur.execute("SELECT audit_id, entry, prev_row_hash, current_row_hash FROM uc15.audit_event ORDER BY audit_id")
        prev, n = GENESIS, 0
        for n, (audit_id, entry, prev_hash, digest) in enumerate(cur.fetchall(), start=1):
            body = json.loads(entry)
            if prev_hash != prev or body.get("prev") != prev or _digest(prev, body) != digest:
                return False, n, audit_id
            prev = digest
        return True, n, None
    finally:
        conn.close()


def verify(path: str) -> Tuple[bool, int, Optional[int]]:
    """(intact, lines checked, the first broken line number or None)."""
    prev, n = GENESIS, 0
    if not os.path.exists(path):
        return True, 0, None
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            try:
                entry = json.loads(line)
                digest = entry.pop("hash")
            except (ValueError, KeyError):
                return False, n, n
            if entry.get("prev") != prev or _digest(prev, entry) != digest:
                return False, n, n
            prev = digest
    return True, n, None


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "verify":
        sys.exit("usage: python -m api.audit verify [path]")
    import uc15
    from api import settings
    if len(sys.argv) <= 2 and uc15.storage_enabled():
        from storage import db
        ok, rows, broken = verify_table(db.params())
        print(f"uc15.audit_event: {rows} row(s), " + ("intact" if ok else f"BROKEN at audit_id {broken}"))
        sys.exit(0 if ok else 1)
    target = sys.argv[2] if len(sys.argv) > 2 else os.path.join(settings.load()["data_dir"], "audit.jsonl")
    ok, lines, broken = verify(target)
    print(f"{target}: {lines} line(s), " + ("intact" if ok else f"BROKEN at line {broken}"))
    sys.exit(0 if ok else 1)
