"""The job file: one local SQLite file (part of Python; created on first start, nothing to set up) holding a row per
job and each key's spend per day. It never holds the documents: a job cut off by a restart is marked interrupted
and the caller sends it again. Results contain document text, so they are deleted after `result_days`, or for a
machine caller's job `collected_grace_minutes` after first collected.

Serves one service process. Several copies behind a load balancer need a shared store with the same methods."""
import collections
import json
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from typing import Optional

from processor.progress import REQUIREMENT_STEPS, STEPS


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    caller TEXT NOT NULL,
    submitted_by TEXT,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    idempotency_key TEXT,
    input_sha256 TEXT NOT NULL,
    regulation_id INTEGER,
    request_id TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    collected_at TEXT,
    cost_usd REAL NOT NULL DEFAULT 0,
    model_calls INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    status TEXT,
    error TEXT,
    result TEXT,
    title TEXT,
    regulator TEXT,
    reference TEXT,
    version_id INTEGER,
    archived_at TEXT,
    archived_by TEXT,
    step TEXT,
    progress_done INTEGER,
    progress_total INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_regulation ON jobs (regulation_id, state);
CREATE TABLE IF NOT EXISTS spend (caller TEXT NOT NULL, day TEXT NOT NULL, cost_usd REAL NOT NULL DEFAULT 0,
                                  PRIMARY KEY (caller, day));
CREATE TABLE IF NOT EXISTS service (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

# An idempotency key is per caller and person (a gateway key serves many people). Built after _upgrade().
_INDEXES = """
DROP INDEX IF EXISTS jobs_idempotency;
CREATE UNIQUE INDEX IF NOT EXISTS jobs_idempotency_person
    ON jobs (caller, COALESCE(submitted_by, ''), idempotency_key)
    WHERE idempotency_key IS NOT NULL;
"""

_PUBLIC = ("job_id", "submitted_by", "kind", "state", "title", "regulator", "reference", "regulation_id",
           "version_id", "created_at", "started_at", "finished_at", "cost_usd", "model_calls", "status", "error")

# columns added after the first release, with their types: _upgrade() adds any an older job file lacks
_ADDED = {"submitted_by": "TEXT", "title": "TEXT", "regulator": "TEXT", "reference": "TEXT", "version_id": "INTEGER",
          "archived_at": "TEXT", "archived_by": "TEXT", "step": "TEXT", "progress_done": "INTEGER",
          "progress_total": "INTEGER", "summary": "TEXT"}
_LABELS = ("title", "regulator", "reference", "version_id")
# a job row without its result (the list never loads document text), and whether the result is still stored
_ROW = "caller, " + ", ".join(dict.fromkeys(_PUBLIC + tuple(_ADDED))) + ", result IS NOT NULL AS has_result"


def summarise(result: dict) -> dict:
    """A finished result's counts, as a person's job view and each row of the analyses list show them (saved with the
    result when the job finishes, so the list needs no result reads; plan item B2)."""
    requirements = result.get("requirements") or []
    return {"requirements": len(requirements),
            "by_disposition": dict(collections.Counter(r.get("disposition") for r in requirements)),
            "activities_needed": sum(1 for a in result.get("activities") or [] if a.get("activity_needed")),
            "needs_review": sum(1 for r in requirements if r.get("needs_manual_review")),
            "flagged_sections": len(result.get("flagged_sections") or []),
            "failed": len(result.get("failed") or [])}


def _summary_json(result: Optional[dict]) -> Optional[str]:
    return json.dumps(summarise(result), ensure_ascii=False, default=str) if result is not None else None


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


class JobStore:
    def __init__(self, data_dir: str):
        os.makedirs(data_dir, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(os.path.join(data_dir, "jobs.sqlite3"), check_same_thread=False,
                                   isolation_level=None)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
            self._upgrade()
            self._db.executescript(_INDEXES)

    def _upgrade(self) -> None:
        """A job file from before 2026-11-26 lacks the later columns (person, labels, archive): add them empty."""
        columns = {r["name"] for r in self._db.execute("PRAGMA table_info(jobs)").fetchall()}
        for name, kind in _ADDED.items():
            if name not in columns:
                self._db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind}")

    def _q(self, sql: str, args=()):
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _one(self, sql: str, args=()):
        rows = self._q(sql, args)
        return rows[0] if rows else None

    # ---- jobs ------------------------------------------------------------------------------------------------- #
    def create(self, caller: str, kind: str, input_sha256: str, idempotency_key: Optional[str],
               regulation_id: Optional[int], request_id: str, submitted_by: Optional[str] = None,
               labels: Optional[dict] = None):
        """(job, created): an existing job when this caller (and person) already used the idempotency key.
        `labels`: title, regulator, reference, version_id, for the list (labels only, never document text)."""
        labels = {k: (labels or {}).get(k) or None for k in _LABELS}
        with self._lock:
            if idempotency_key:
                row = self._db.execute("SELECT * FROM jobs WHERE caller = ? AND COALESCE(submitted_by, '') = ? "
                                       "AND idempotency_key = ?",
                                       (caller, submitted_by or "", idempotency_key)).fetchone()
                if row:
                    return dict(row), False
            job_id = secrets.token_hex(8)
            self._db.execute(
                "INSERT INTO jobs (job_id, caller, submitted_by, kind, state, idempotency_key, input_sha256, "
                "regulation_id, request_id, created_at, title, regulator, reference, version_id) "
                "VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, caller, submitted_by, kind, idempotency_key, input_sha256, regulation_id, request_id,
                 now(), *labels.values()))
            return dict(self._db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()), True

    def get(self, job_id: str) -> Optional[dict]:
        row = self._one("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        return dict(row) if row else None

    @staticmethod
    def public(job: dict) -> dict:
        """The job as callers see it, with its progress in UC-108's shape: {step, of, name, done, total} (None
        before it starts) and the names of its kind's steps."""
        out = {k: job[k] for k in _PUBLIC}
        steps = REQUIREMENT_STEPS if job["kind"] == "requirements" else STEPS
        name = job.get("step")
        out["progress"] = {"step": steps.index(name) + 1 if name in steps else None, "of": len(steps),
                           "name": name, "done": job.get("progress_done") or 0,
                           "total": job.get("progress_total") or 0} if name else None
        out["steps"] = list(steps)
        return out

    def set_progress(self, job_id: str, step: str, done: int, total: int) -> None:
        self._q("UPDATE jobs SET step = ?, progress_done = ?, progress_total = ? WHERE job_id = ?",
                (step, done, total, job_id))

    def owned(self, caller: str, submitted_by: Optional[str], archived: bool) -> list:
        """The caller's (and person's) jobs, newest first, without their results."""
        rows = self._q(f"SELECT {_ROW} FROM jobs WHERE caller = ? AND COALESCE(submitted_by, '') = ? "
                       f"AND (archived_at IS NOT NULL) = ? ORDER BY created_at DESC, rowid DESC",
                       (caller, submitted_by or "", int(archived)))
        return [dict(r) for r in rows]

    def ended_since(self, caller: str, submitted_by: Optional[str], since: str, limit: int) -> list:
        """The caller's (and person's) jobs that ended at or after `since`, newest first; archived ones left out."""
        rows = self._q(f"SELECT {_ROW} FROM jobs WHERE caller = ? AND COALESCE(submitted_by, '') = ? "
                       f"AND archived_at IS NULL AND finished_at >= ? ORDER BY finished_at DESC, rowid DESC LIMIT ?",
                       (caller, submitted_by or "", since, limit))
        return [dict(r) for r in rows]

    def set_archived(self, job_id: str, by: Optional[str]) -> None:
        """Hides a job from the list (`by` = who), or shows it again (None). Archiving twice keeps the first time."""
        if by is None:
            self._q("UPDATE jobs SET archived_at = NULL, archived_by = NULL WHERE job_id = ?", (job_id,))
        else:
            self._q("UPDATE jobs SET archived_at = ?, archived_by = ? WHERE job_id = ? AND archived_at IS NULL",
                    (now(), by, job_id))

    def active_for_regulation(self, regulation_id: int) -> Optional[str]:
        row = self._one("SELECT job_id FROM jobs WHERE regulation_id = ? AND state IN ('queued', 'running')",
                        (regulation_id,))
        return row["job_id"] if row else None

    def start(self, job_id: str) -> bool:
        """queued -> running; False if it was cancelled meanwhile."""
        with self._lock:
            cur = self._db.execute("UPDATE jobs SET state = 'running', started_at = ? WHERE job_id = ? "
                                   "AND state = 'queued' AND cancel_requested = 0", (now(), job_id))
            return cur.rowcount == 1

    def finish(self, job_id: str, state: str, status: Optional[str] = None, error: Optional[str] = None,
               result: Optional[dict] = None) -> None:
        self._q("UPDATE jobs SET state = ?, status = ?, error = ?, result = ?, summary = ?, finished_at = ? "
                "WHERE job_id = ?",
                (state, status, error, json.dumps(result, ensure_ascii=False, default=str) if result is not None
                 else None, _summary_json(result), now(), job_id))

    def set_summary(self, job_id: str, summary: dict) -> None:
        """Counts for a job finished before they were saved with the result (filled in once, by the list)."""
        self._q("UPDATE jobs SET summary = ? WHERE job_id = ?", (json.dumps(summary, ensure_ascii=False), job_id))

    def request_cancel(self, job_id: str) -> str:
        """Marks the job; a queued one is cancelled at once, a running one stops before its next model call.
        Returns the job's state afterwards."""
        with self._lock:
            self._db.execute("UPDATE jobs SET cancel_requested = 1 WHERE job_id = ?", (job_id,))
            self._db.execute("UPDATE jobs SET state = 'cancelled', finished_at = ?, error = 'cancelled' "
                             "WHERE job_id = ? AND state = 'queued'", (now(), job_id))
            return self._db.execute("SELECT state FROM jobs WHERE job_id = ?", (job_id,)).fetchone()["state"]

    def cancel_requested(self, job_id: str) -> bool:
        row = self._one("SELECT cancel_requested FROM jobs WHERE job_id = ?", (job_id,))
        return bool(row and row["cancel_requested"])

    def result(self, job_id: str) -> Optional[dict]:
        row = self._one("SELECT result FROM jobs WHERE job_id = ?", (job_id,))
        return json.loads(row["result"]) if row and row["result"] else None

    def mark_collected(self, job_id: str) -> None:
        self._q("UPDATE jobs SET collected_at = ? WHERE job_id = ? AND collected_at IS NULL", (now(), job_id))

    def interrupt_unfinished(self) -> int:
        """At start-up: jobs a restart cut off. The caller sends them again."""
        with self._lock:
            return self._db.execute("UPDATE jobs SET state = 'interrupted', finished_at = ?, "
                                    "error = 'the service restarted; send the job again' "
                                    "WHERE state IN ('queued', 'running')", (now(),)).rowcount

    def purge(self, result_days: float, grace_minutes: float) -> int:
        """Deletes stored results past their time (the job rows stay, without the result): every result after
        `result_days`; a machine caller's also `grace_minutes` after first collected. A person's job (submitted_by)
        keeps its result for the whole period, however often it's read."""
        old = (datetime.now(timezone.utc) - timedelta(days=result_days)).isoformat(timespec="seconds")
        collected = (datetime.now(timezone.utc) - timedelta(minutes=grace_minutes)).isoformat(timespec="seconds")
        with self._lock:
            return self._db.execute("UPDATE jobs SET result = NULL WHERE result IS NOT NULL AND "
                                    "(finished_at < ? OR (submitted_by IS NULL AND collected_at IS NOT NULL "
                                    "AND collected_at < ?))", (old, collected)).rowcount

    # ---- spend ------------------------------------------------------------------------------------------------ #
    def add_call(self, job_id: str, caller: str, cost: float) -> None:
        with self._lock:
            self._db.execute("UPDATE jobs SET cost_usd = cost_usd + ?, model_calls = model_calls + 1 "
                             "WHERE job_id = ?", (cost, job_id))
            self._db.execute("INSERT INTO spend (caller, day, cost_usd) VALUES (?, ?, ?) ON CONFLICT (caller, day) "
                             "DO UPDATE SET cost_usd = cost_usd + excluded.cost_usd", (caller, today(), cost))

    def job_cost(self, job_id: str) -> float:
        row = self._one("SELECT cost_usd FROM jobs WHERE job_id = ?", (job_id,))
        return row["cost_usd"] if row else 0.0

    def daily_cost(self, caller: str) -> float:
        row = self._one("SELECT cost_usd FROM spend WHERE caller = ? AND day = ?", (caller, today()))
        return row["cost_usd"] if row else 0.0

    # ---- the kill switch -------------------------------------------------------------------------------------- #
    def paused(self) -> bool:
        row = self._one("SELECT value FROM service WHERE name = 'paused'")
        return bool(row and row["value"] == "1")

    def set_paused(self, paused: bool) -> None:
        self._q("INSERT INTO service (name, value) VALUES ('paused', ?) ON CONFLICT (name) DO UPDATE SET "
                "value = excluded.value", ("1" if paused else "0",))
