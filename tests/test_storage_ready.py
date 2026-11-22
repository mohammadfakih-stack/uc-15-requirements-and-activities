"""CHG-035 element 2: with storage on, a run checks the setup was applied and that the saved model can be read
before any AI call, never changes structure itself, and reports lost usage rows. Fakes only, no database."""
import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import analysis
from storage import llm_settings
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


def _repo(setup_row, model_row=("deepseek/deepseek-v3.2",), usage_error=None):
    """A repo whose first SELECT is the setup check, then the saved model; INSERTs (usage) can fail."""
    def conn():
        cur = MagicMock()
        state = {}

        def execute(sql, *params):
            state["sql"] = sql
            if sql.startswith("INSERT INTO llm_usage") and usage_error:
                raise RuntimeError(usage_error)
        cur.execute.side_effect = execute
        cur.fetchone.side_effect = lambda: (setup_row if "COL_LENGTH" in state["sql"] else model_row)
        c = MagicMock()
        c.cursor.return_value = cur
        c.__enter__.return_value = c
        return c
    repo = MagicMock()
    repo._get_conn.side_effect = lambda *a, **k: conn()
    repo.get_requirement_types.return_value = ["Reporting"]
    return repo


READY = tuple(1 for _ in llm_settings.SETUP_OBJECTS)


def test_the_setup_check_names_whats_missing():
    row = list(READY)
    row[llm_settings.SETUP_OBJECTS.index(("llm_usage", "model_name"))] = None
    row[llm_settings.SETUP_OBJECTS.index(("RequirementFeedback", None))] = None
    assert llm_settings.check_setup(_repo(tuple(row))) == ["llm_usage.model_name", "RequirementFeedback"]
    assert llm_settings.check_setup(_repo(READY)) == []


def test_a_database_without_the_setup_is_refused_before_any_ai_call(provider):
    storage = MSSQLStorage(_repo(tuple(None for _ in READY)))
    with pytest.raises(llm_settings.StorageNotReady, match="storage.setup --apply"):
        analysis.analyze(DOCS, storage=storage, regulation_id=1, version_id=1)
    with pytest.raises(llm_settings.StorageNotReady):
        analysis.analyze_requirements(DOCS, storage=storage, regulation_id=1, version_id=1)
    assert CALLS == []


def test_an_unreadable_saved_model_is_refused_before_any_ai_call(provider):
    repo = _repo(READY)
    real = repo._get_conn.side_effect
    calls = {"n": 0}

    def failing(*a, **k):                 # the setup check works, then the database drops
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("connection lost")
        return real()
    repo._get_conn.side_effect = failing
    with pytest.raises(llm_settings.SettingsError, match="connection lost"):
        analysis.analyze(DOCS, storage=MSSQLStorage(repo), regulation_id=1, version_id=1)
    assert CALLS == []


def test_the_setup_is_checked_once_per_storage():
    repo = _repo(READY)
    storage = MSSQLStorage(repo)
    storage.ready()
    storage.ready()
    assert repo._get_conn.call_count == 1


def test_lost_usage_rows_and_the_models_source_are_reported(provider, monkeypatch):
    storage = MSSQLStorage(_repo(READY, usage_error="Invalid column name 'model_name'"))
    monkeypatch.setattr(storage, "save", lambda *a, **k: {"complete": True})
    out = analysis.analyze(DOCS, storage=storage, regulation_id=1, version_id=1)
    assert out["storage"]["model_source"] == "saved"
    assert out["storage"]["usage_not_recorded"] == len(CALLS) > 0
    assert out["storage"]["usage_errors"] == ["Invalid column name 'model_name'"]
    assert out["status"] == "completed"                  # the analysis is kept


def test_storage_off_has_no_storage_report(provider):
    assert analysis.analyze(DOCS, ["Reporting"])["storage"] is None
