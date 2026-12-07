"""CHG-035 element 2, on UC-15's own database (tracker UC-15-T26): with storage on, a run checks the database has every
migration before any AI call, never changes structure itself, takes its models from config only, records each model
call with its job, and reports lost usage rows. Fakes only, no database."""
import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import analysis
from processor import llm_models as lc_models
from storage import db, llm_settings
from storage.mssql_storage import MSSQLStorage
from tests.test_output_checks import Provider

DOCS = [{"source_document": "main_body", "text": "Article 1. The bank shall report every breach."}]
CALLS = []


@pytest.fixture
def provider(monkeypatch):
    CALLS.clear()
    inner = Provider(gap=lambda p: {"g": []})

    def post(url, json=None, **kw):
        CALLS.append(json["model"])
        return inner(url, json=json, **kw)
    monkeypatch.setattr(lc.requests, "post", post)
    monkeypatch.setattr(lc.time, "sleep", lambda s: None)


def _repo(versions=None, usage_error=None, sql_log=None):
    """A repo whose database has applied `versions` (default: every migration); usage INSERTs can fail."""
    versions = [v for v, _, _ in db.migrations()] if versions is None else versions

    def conn():
        cur = MagicMock()
        state = {}

        def execute(sql, *params):
            state["sql"] = sql
            if sql_log is not None:
                sql_log.append((sql, params))
            if sql.startswith("INSERT INTO uc15.llm_usage") and usage_error:
                raise RuntimeError(usage_error)
        cur.execute.side_effect = execute
        cur.fetchone.side_effect = lambda: ((1 if versions else 0,) if "OBJECT_ID('uc15.schema_version'" in state["sql"]
                                            else None)
        cur.fetchall.side_effect = lambda: [(v,) for v in versions]
        c = MagicMock()
        c.cursor.return_value = cur
        c.__enter__.return_value = c
        return c
    repo = MagicMock()
    repo._get_conn.side_effect = lambda *a, **k: conn()
    repo.get_requirement_types.return_value = ["Reporting"]
    return repo


def test_the_migration_check_names_whats_missing():
    names = [name for _, name, _ in db.migrations()]
    assert names and names[0] == "001_own_database"
    cur = _repo(versions=[])._get_conn().cursor()
    assert db.missing_migrations(cur) == names
    cur = _repo()._get_conn().cursor()
    assert db.missing_migrations(cur) == []


def test_a_database_without_the_migrations_is_refused_before_any_ai_call(provider):
    storage = MSSQLStorage(_repo(versions=[]))
    with pytest.raises(llm_settings.StorageNotReady, match="storage.migrate --apply"):
        analysis.analyze(DOCS, storage=storage, regulation_id=1, version_id=1)
    with pytest.raises(llm_settings.StorageNotReady):
        analysis.analyze_requirements(DOCS, storage=storage, regulation_id=1, version_id=1)
    assert CALLS == []


def test_the_models_come_from_config_not_the_database(provider):
    log = []
    storage = MSSQLStorage(_repo(sql_log=log))
    assert storage.saved_model() == lc_models.default_models() and storage.model_source == "config"
    assert not any("llm_settings" in sql for sql, _ in log)        # the saved-model setting is retired


def test_the_setup_is_checked_once_per_storage():
    repo = _repo()
    storage = MSSQLStorage(repo)
    storage.ready()
    storage.ready()
    assert repo._get_conn.call_count == 1


def test_lost_usage_rows_and_the_models_source_are_reported(provider, monkeypatch):
    storage = MSSQLStorage(_repo(usage_error="Invalid column name 'model_name'"))
    monkeypatch.setattr(storage, "save", lambda *a, **k: {"complete": True})
    out = analysis.analyze(DOCS, storage=storage, regulation_id=1, version_id=1)
    assert out["storage"]["model_source"] == "config"
    assert out["storage"]["usage_not_recorded"] == len(CALLS) > 0
    assert out["storage"]["usage_errors"] == ["Invalid column name 'model_name'"]
    assert out["status"] == "completed"                  # the analysis is kept


def test_usage_rows_carry_the_api_job(provider, monkeypatch):
    log = []
    storage = MSSQLStorage(_repo(sql_log=log))
    monkeypatch.setattr(storage, "save", lambda *a, **k: {"complete": True})
    analysis.analyze(DOCS, storage=storage, regulation_id=1, version_id=1, hooks={"job_id": "abcdef0123456789"})
    inserts = [(sql, params) for sql, params in log if sql.startswith("INSERT INTO uc15.llm_usage")]
    assert inserts and all("job_id" in sql and params[0][-1] == "abcdef0123456789" for sql, params in inserts)


def test_storage_off_has_no_storage_report(provider):
    assert analysis.analyze(DOCS, ["Reporting"])["storage"] is None
