"""The database half of the model settings (CHG-006): the saved model and what the
analysis spent. The half that needs no database is processor/llm_models.py.

Two tables, made by storage/setup.sql (CHG-035), never by a run:

    llm_settings   key/value. One row today: key='model'.
    llm_usage      one row per answered LLM call made BY THIS APP, with the
                   call's record (CHG-005).

usage_summary reports this app's calls (llm_usage), counting from when it was
added; llm_models.openrouter_usage reports everything on the API key.

Lives beside mssql_repo rather than in it and takes the repo as an argument, so
processor/llm_client.py stays DB-free -- it reports each call through `on_usage`.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

from processor import llm_models

logger = logging.getLogger(__name__)

# Key in the on_usage dict = column in llm_usage.
_RECORD_COLUMNS = (("model_name", "NVARCHAR(100)"), ("provider_name", "NVARCHAR(50)"),
                   ("seconds", "FLOAT"), ("attempts", "INT"),
                   ("finish_reason", "NVARCHAR(30)"),
                   ("input_sha256", "CHAR(64)"), ("output_sha256", "CHAR(64)"))


# Every structure UC-15 reads or writes, made once by storage/setup.sql (CHG-035), never by a run: (table, column)
# with column None for the table itself.
SETUP_OBJECTS = (("llm_settings", None), ("llm_usage", None),
                 *(("llm_usage", name) for name, _ in _RECORD_COLUMNS),
                 ("Requirement", "review_reasons"), ("Activity", "review_reasons"), ("Requirement", "found_by"), ("Requirement", "pending_labels"),
                 ("RegulationReviewFlag", None), ("SentenceWithoutRequirement", None), ("RequirementFeedback", None),
                 ("RequirementFeedback", "comment_flag"))


class StorageNotReady(RuntimeError):
    """The database lacks what storage/setup.sql makes: a run never makes it itself."""


class SettingsError(RuntimeError):
    """The saved model couldn't be read: a run stops before any AI call rather than guess (CHG-035)."""


def check_setup(repo) -> list:
    """What storage/setup.sql makes that the database doesn't have yet ("table" or "table.column"); [] when ready.
    One SELECT, nothing written."""
    parts = [f"COL_LENGTH('dbo.{t}', '{c}')" if c else f"OBJECT_ID('dbo.{t}', 'U')" for t, c in SETUP_OBJECTS]
    with repo._get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT " + ", ".join(parts))
        row = cur.fetchone()
    return [f"{t}.{c}" if c else t for (t, c), v in zip(SETUP_OBJECTS, row) if v is None]


# ------------------------------------------------------------------ model --

def get_model_and_source(repo) -> tuple:
    """({'default': model}, source) for the analyzers: the saved model fills only the steps config/llm.yml leaves
    unset; source "saved". Nothing saved: the config's default (no file: LLM_MODEL, else DEFAULT_MODEL); source
    "config default". If the table can't be read, raises SettingsError: a run stops before any AI call rather than
    use a model nobody chose (CHG-035; it used to fall back quietly, OI-05)."""
    try:
        with repo._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT [value] FROM llm_settings WHERE [key] = 'model'")
            row = cur.fetchone()
    except Exception as e:
        raise SettingsError(f"the saved model couldn't be read from llm_settings: {e}") from e
    if row and row[0]:
        return {"default": row[0]}, "saved"
    return llm_models.default_models(), "config default"


def get_model(repo) -> dict:
    """{'default': model}: see get_model_and_source."""
    return get_model_and_source(repo)[0]


def set_model(repo, model: str) -> None:
    """Saves the model; with config/llm.yml, one not in its catalogue is refused."""
    llm_models.check_model(model)
    with repo._get_conn() as conn:
        cur = conn.cursor()
        cur.execute("UPDATE llm_settings SET [value]=?, updated_at=GETUTCDATE() "
                    "WHERE [key]='model'", (model,))
        if cur.rowcount == 0:
            cur.execute("INSERT INTO llm_settings ([key],[value]) VALUES ('model', ?)",
                        (model,))
        conn.commit()


# ------------------------------------------------------------------ usage --

def make_usage_recorder(repo, on_error: Optional[Callable[[Exception], None]] = None,
                        **context) -> Callable[[dict], None]:
    """A callback for LLMClient.on_usage. `context` (step, regulation_id,
    version_id, and job_id when given) is stamped on every row; `table` names the usage table (UC-15's own
    database: uc15.llm_usage). Swallows its own failures: losing a
    usage row is better than losing the analysis it describes; each one is passed to
    `on_error`, so the run can report it (CHG-035)."""
    def record(u: dict) -> None:
        try:
            with repo._get_conn() as conn:
                cur = conn.cursor()
                record_names = [name for name, _ in _RECORD_COLUMNS]
                table = context.get("table", "llm_usage")
                job = [context["job_id"]] if "job_id" in context else []
                cur.execute(
                    f"INSERT INTO {table} (model, provider, prompt_tokens, "
                    "completion_tokens, cached_tokens, cost_usd, step, "
                    "regulation_id, version_id, " + ", ".join(record_names) + (", job_id" if job else "") +
                    ") VALUES (" + ",".join("?" * (9 + len(record_names) + len(job))) + ")",
                    (u.get("model"), u.get("provider"),
                     int(u.get("prompt_tokens") or 0),
                     int(u.get("completion_tokens") or 0),
                     int(u.get("cached_tokens") or 0),
                     u.get("cost"), context.get("step"),
                     context.get("regulation_id"), context.get("version_id"),
                     *(u.get(name) for name in record_names), *job))
                conn.commit()
        except Exception as e:
            logger.error("could not record llm usage: %s", e)
            if on_error:
                on_error(e)
    return record


def usage_summary(repo, since: Optional[str] = None, until: Optional[str] = None,
                  group_by: str = "model") -> dict:
    """This app's calls, grouped by model, day, step or regulation. `since` and
    `until` are ISO dates; `until` is exclusive."""
    keys = {"model": "model",
            "day": "CONVERT(VARCHAR(10), created_at, 23)",
            "step": "step",
            "regulation": "CAST(regulation_id AS VARCHAR(20))"}
    if group_by not in keys:
        raise ValueError(f"group_by must be one of {sorted(keys)}")
    where, params = [], []
    if since:
        where.append("created_at >= ?"); params.append(since)
    if until:
        where.append("created_at < ?"); params.append(until)
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    with repo._get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            f"SELECT {keys[group_by]}, COUNT(*), SUM(prompt_tokens), "
            f"SUM(completion_tokens), SUM(cached_tokens), SUM(cost_usd), "
            f"MIN(created_at) FROM llm_usage {clause} "
            f"GROUP BY {keys[group_by]} ORDER BY 1", tuple(params))
        raw = cur.fetchall()
        cur.execute("SELECT MIN(created_at) FROM llm_usage")
        first = cur.fetchone()[0]
        conn.commit()
    rows = [{"group": r[0], "calls": r[1], "prompt_tokens": int(r[2] or 0),
             "completion_tokens": int(r[3] or 0), "cached_tokens": int(r[4] or 0),
             "cost_usd": float(r[5]) if r[5] is not None else None} for r in raw]
    total = {k: sum(r[k] for r in rows)
             for k in ("calls", "prompt_tokens", "completion_tokens", "cached_tokens")}
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    total["cost_usd"] = round(sum(costs), 6) if costs else None
    return {"group_by": group_by, "since": since, "until": until,
            "tracking_since": first.isoformat() if first else None,
            "rows": rows, "total": total}
