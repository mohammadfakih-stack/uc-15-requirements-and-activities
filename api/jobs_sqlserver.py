"""The job store on UC-15's own SQL Server database (uc15.job, uc15.spend, uc15.service_setting; tracker UC-15-T26):
the same methods and the same row shapes as api/jobs.JobStore, so the API code is the same for both. Used when
config/uc15.yml has `storage: {enabled: true}`; the SQLite file stays for development and tests.

Differences from the SQLite file, by design:
- Results are kept: purge() deletes nothing, so a finished result is never "deleted" (no 410).
- Several service processes can share it (each call opens its own connection; ODBC pools them).
- It records which regulation and version the job saved under (set_saved), for the register.
It still never holds the documents: a job cut off by a restart is marked interrupted and sent again.
"""
from __future__ import annotations

import json
import secrets
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

from api.jobs import JobStore, _LABELS, _summary_json

# The SQLite store's columns, in its order, so rows look the same to the API.
_COLUMNS = ("job_id", "caller", "submitted_by", "kind", "state", "idempotency_key", "input_sha256", "regulation_id",
            "request_id", "created_at", "started_at", "finished_at", "collected_at", "cost_usd", "model_calls",
            "cancel_requested", "status", "error", "result", "title", "regulator", "reference", "version_id",
            "archived_at", "archived_by", "step", "progress_done", "progress_total", "saved_regulation_id",
            "saved_version_id", "summary")
_TIMES = {"created_at", "started_at", "finished_at", "collected_at", "archived_at"}
_LIST_COLUMNS = tuple(c for c in _COLUMNS if c != "result")


def _iso(value) -> Optional[str]:
    """A stored UTC time as the SQLite store writes it: 2026-12-07T10:15:00+00:00."""
    if value is None:
        return None
    return value.replace(tzinfo=timezone.utc).isoformat(timespec="seconds")


def _utc(text: str) -> datetime:
    """An ISO time (any offset) as naive UTC, for comparing with the table."""
    value = datetime.fromisoformat(text)
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


class SqlJobStore:
    public = staticmethod(JobStore.public)

    def __init__(self, conn_params: dict):
        from storage import db
        self._params = conn_params
        self._conn_str = db.connection_string(conn_params)
        with self._connect() as conn:
            missing = db.missing_migrations(conn.cursor())
        if missing:
            raise RuntimeError(f"UC-15's database lacks migration(s) {', '.join(missing)}: run "
                               f"`python -m storage.migrate --apply` first")

    @contextmanager
    def _connect(self):
        """A connection for one unit of work: committed if it ends normally, rolled back otherwise, always closed
        (pyodbc's own `with` commits but leaves the connection open)."""
        import pyodbc
        conn = pyodbc.connect(self._conn_str, timeout=30)
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _run(self, sql: str, args=(), fetch: str = None):
        """One statement in its own connection and transaction. fetch: None, 'one', 'all' or 'rowcount'."""
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, args)
            if fetch == "one":
                out = cur.fetchone()
            elif fetch == "all":
                out = cur.fetchall()
            elif fetch == "rowcount":
                out = cur.rowcount
            else:
                out = None
            conn.commit()
            return out

    @staticmethod
    def _row(columns, row) -> dict:
        out = {}
        for name, value in zip(columns, row):
            if name in _TIMES:
                value = _iso(value)
            elif name == "cancel_requested":
                value = int(bool(value))
            elif name == "job_id" and value is not None:
                value = value.strip()
            out[name] = value
        return out

    def _select(self, columns, where: str, args=(), order: str = "") -> list:
        rows = self._run(f"SELECT {', '.join(columns)} FROM uc15.job WHERE {where} {order}", args, "all")
        return [self._row(columns, r) for r in rows]

    # ---- jobs ------------------------------------------------------------------------------------------------- #
    def create(self, caller: str, kind: str, input_sha256: str, idempotency_key: Optional[str],
               regulation_id: Optional[int], request_id: str, submitted_by: Optional[str] = None,
               labels: Optional[dict] = None):
        """(job, created): an existing job when this caller (and person) already used the idempotency key."""
        import pyodbc
        labels = {k: (labels or {}).get(k) or None for k in _LABELS}

        def existing():
            rows = self._select(_COLUMNS, "caller = ? AND ISNULL(submitted_by, '') = ? AND idempotency_key = ?",
                                (caller, submitted_by or "", idempotency_key))
            return rows[0] if rows else None

        if idempotency_key:
            job = existing()
            if job:
                return job, False
        job_id = secrets.token_hex(8)
        try:
            self._run("INSERT INTO uc15.job (job_id, caller, submitted_by, kind, state, idempotency_key, input_sha256, "
                      "regulation_id, request_id, created_at, title, regulator, reference, version_id) "
                      "VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, SYSUTCDATETIME(), ?, ?, ?, ?)",
                      (job_id, caller, submitted_by, kind, idempotency_key, input_sha256, regulation_id, request_id,
                       *labels.values()))
        except pyodbc.IntegrityError:
            if idempotency_key:                       # the same key sent twice at once: the other request won
                job = existing()
                if job:
                    return job, False
            raise
        return self.get(job_id), True

    def get(self, job_id: str) -> Optional[dict]:
        rows = self._select(_COLUMNS, "job_id = ?", (job_id,))
        return rows[0] if rows else None

    def set_progress(self, job_id: str, step: str, done: int, total: int) -> None:
        self._run("UPDATE uc15.job SET step = ?, progress_done = ?, progress_total = ? WHERE job_id = ?",
                  (step, done, total, job_id))

    def set_saved(self, job_id: str, regulation_id: int, version_id: int) -> None:
        """The regulation and version the job's requirements are saved under in the register."""
        self._run("UPDATE uc15.job SET saved_regulation_id = ?, saved_version_id = ? WHERE job_id = ?",
                  (regulation_id, version_id, job_id))

    def latest_saved(self, caller: str, submitted_by: Optional[str], regulation_ids) -> dict:
        """{saved regulation id: job id}: this caller's (and person's) newest finished, unarchived analysis with its
        result, for each of these register regulations (the register's link to an analysis; tracker UC-15-T28)."""
        ids = sorted({int(r) for r in regulation_ids if r is not None})
        if not ids:
            return {}
        rows = self._run(
            "SELECT saved_regulation_id, job_id FROM (SELECT saved_regulation_id, job_id, ROW_NUMBER() OVER "
            "(PARTITION BY saved_regulation_id ORDER BY finished_at DESC, seq DESC) AS n FROM uc15.job "
            "WHERE caller = ? AND ISNULL(submitted_by, '') = ? AND state = 'done' AND result IS NOT NULL "
            f"AND archived_at IS NULL AND saved_regulation_id IN ({', '.join('?' * len(ids))})) z WHERE n = 1",
            (caller, submitted_by or "", *ids), "all")
        return {r[0]: r[1].strip() for r in rows}

    def owned(self, caller: str, submitted_by: Optional[str], archived: bool) -> list:
        """The caller's (and person's) jobs, newest first, without their results."""
        rows = self._select(_LIST_COLUMNS + ("CASE WHEN result IS NULL THEN 0 ELSE 1 END",),
                            "caller = ? AND ISNULL(submitted_by, '') = ? AND " +
                            ("archived_at IS NOT NULL" if archived else "archived_at IS NULL"),
                            (caller, submitted_by or ""), "ORDER BY created_at DESC, seq DESC")
        return [self._list(r) for r in rows]

    @staticmethod
    def _list(row: dict) -> dict:
        row["has_result"] = row.pop("CASE WHEN result IS NULL THEN 0 ELSE 1 END")
        return row

    def ended_since(self, caller: str, submitted_by: Optional[str], since: str, limit: int) -> list:
        rows = self._select(_LIST_COLUMNS + ("CASE WHEN result IS NULL THEN 0 ELSE 1 END",),
                            "caller = ? AND ISNULL(submitted_by, '') = ? AND archived_at IS NULL AND finished_at >= ?",
                            (caller, submitted_by or "", _utc(since)), "ORDER BY finished_at DESC, seq DESC")
        return [self._list(r) for r in rows[:limit]]

    def set_archived(self, job_id: str, by: Optional[str]) -> None:
        if by is None:
            self._run("UPDATE uc15.job SET archived_at = NULL, archived_by = NULL WHERE job_id = ?", (job_id,))
        else:
            self._run("UPDATE uc15.job SET archived_at = SYSUTCDATETIME(), archived_by = ? WHERE job_id = ? "
                      "AND archived_at IS NULL", (by, job_id))

    def active_for_regulation(self, regulation_id: int) -> Optional[str]:
        row = self._run("SELECT TOP 1 job_id FROM uc15.job WHERE regulation_id = ? AND state IN ('queued', 'running')",
                        (regulation_id,), "one")
        return row[0].strip() if row else None

    def start(self, job_id: str) -> bool:
        return self._run("UPDATE uc15.job SET state = 'running', started_at = SYSUTCDATETIME() WHERE job_id = ? "
                         "AND state = 'queued' AND cancel_requested = 0", (job_id,), "rowcount") == 1

    def finish(self, job_id: str, state: str, status: Optional[str] = None, error: Optional[str] = None,
               result: Optional[dict] = None) -> None:
        self._run("UPDATE uc15.job SET state = ?, status = ?, error = ?, result = ?, summary = ?, "
                  "finished_at = SYSUTCDATETIME() WHERE job_id = ?",
                  (state, status, (error or None) and error[:400],
                   json.dumps(result, ensure_ascii=False, default=str) if result is not None else None,
                   _summary_json(result), job_id))

    def set_summary(self, job_id: str, summary: dict) -> None:
        self._run("UPDATE uc15.job SET summary = ? WHERE job_id = ?", (json.dumps(summary, ensure_ascii=False), job_id))

    def request_cancel(self, job_id: str) -> str:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("UPDATE uc15.job SET cancel_requested = 1 WHERE job_id = ?", (job_id,))
            cur.execute("UPDATE uc15.job SET state = 'cancelled', finished_at = SYSUTCDATETIME(), error = 'cancelled' "
                        "WHERE job_id = ? AND state = 'queued'", (job_id,))
            cur.execute("SELECT state FROM uc15.job WHERE job_id = ?", (job_id,))
            state = cur.fetchone()[0]
            conn.commit()
            return state

    def cancel_requested(self, job_id: str) -> bool:
        row = self._run("SELECT cancel_requested FROM uc15.job WHERE job_id = ?", (job_id,), "one")
        return bool(row and row[0])

    def result(self, job_id: str) -> Optional[dict]:
        row = self._run("SELECT result FROM uc15.job WHERE job_id = ?", (job_id,), "one")
        return json.loads(row[0]) if row and row[0] else None

    def mark_collected(self, job_id: str) -> None:
        self._run("UPDATE uc15.job SET collected_at = SYSUTCDATETIME() WHERE job_id = ? AND collected_at IS NULL",
                  (job_id,))

    def interrupt_unfinished(self) -> int:
        return self._run("UPDATE uc15.job SET state = 'interrupted', finished_at = SYSUTCDATETIME(), "
                         "error = 'the service restarted; send the job again' WHERE state IN ('queued', 'running')",
                         (), "rowcount")

    def purge(self, result_days: float = 0, grace_minutes: float = 0) -> int:
        """Results are kept on the database (design decision 3): nothing is deleted."""
        return 0

    # ---- spend ------------------------------------------------------------------------------------------------ #
    def add_call(self, job_id: str, caller: str, cost: float) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("UPDATE uc15.job SET cost_usd = cost_usd + ?, model_calls = model_calls + 1 WHERE job_id = ?",
                        (cost, job_id))
            cur.execute("UPDATE uc15.spend WITH (UPDLOCK, SERIALIZABLE) SET cost_usd = cost_usd + ? "
                        "WHERE caller = ? AND day = CAST(SYSUTCDATETIME() AS DATE)", (cost, caller))
            if cur.rowcount == 0:
                cur.execute("INSERT INTO uc15.spend (caller, day, cost_usd) VALUES (?, CAST(SYSUTCDATETIME() AS DATE), ?)",
                            (caller, cost))
            conn.commit()

    def job_cost(self, job_id: str) -> float:
        row = self._run("SELECT cost_usd FROM uc15.job WHERE job_id = ?", (job_id,), "one")
        return float(row[0]) if row else 0.0

    def daily_cost(self, caller: str) -> float:
        row = self._run("SELECT cost_usd FROM uc15.spend WHERE caller = ? AND day = CAST(SYSUTCDATETIME() AS DATE)",
                        (caller,), "one")
        return float(row[0]) if row else 0.0

    # ---- the kill switch -------------------------------------------------------------------------------------- #
    def paused(self) -> bool:
        row = self._run("SELECT value FROM uc15.service_setting WHERE name = 'paused'", (), "one")
        return bool(row and row[0] == "1")

    def set_paused(self, paused: bool) -> None:
        value = "1" if paused else "0"
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("UPDATE uc15.service_setting SET value = ?, updated_at = SYSUTCDATETIME() WHERE name = 'paused'",
                        (value,))
            if cur.rowcount == 0:
                cur.execute("INSERT INTO uc15.service_setting (name, value) VALUES ('paused', ?)", (value,))
            conn.commit()
