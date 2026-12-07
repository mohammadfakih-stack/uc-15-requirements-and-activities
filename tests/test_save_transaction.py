"""CHG-035 element 3: a save is one transaction on one connection, committed once or rolled back whole; a failed save
loses no analysis and can be retried without a model; usage rows are written on their own and survive a rolled-back
save. A fake pyodbc connection counts connections, commits and rollbacks. No database."""
import itertools
import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import analysis
from storage import db as db_module
from storage.mssql_repo import MSSQLRepository
from storage.mssql_storage import MSSQLStorage
from tests.test_feedback import _needed
from tests.test_output_checks import Provider

DOCS = [{"source_document": "main_body",
         "text": "Article 1. The bank shall report every breach. The bank shall keep records for five years."}]


class FakeCursor:
    def __init__(self, conn):
        self.conn, self._one, self._all = conn, None, []

    def execute(self, sql, *params):
        if self.conn.fail_on and self.conn.fail_on in sql:
            raise RuntimeError(f"refused: {self.conn.fail_on}")
        self.conn.log.append(sql.split()[0].upper())
        self._all, self._one, self.rowcount = [], None, 1
        if "OBJECT_ID('uc15.schema_version'" in sql:      # the migration check: up to date
            self._one = (1,)
        elif "FROM uc15.schema_version" in sql:
            self._all = [(v,) for v, _, _ in db_module.migrations()]
        elif "llm_settings" in sql:
            self._one = ("saved/model",)
        elif "OUTPUT INSERTED" in sql:
            self._one = (next(self.conn.db.ids),)
        elif "SELECT requirement_type_id" in sql:
            self._one = (1,)
        elif "SELECT name FROM uc15.RequirementType" in sql:
            self._all = [("Reporting",)]
        if sql.startswith("INSERT INTO uc15.llm_usage"):
            self.conn.db.usage_rows += 1
        return self

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._all


class FakeConn:
    def __init__(self, db):
        self.db, self.log, self.commits, self.rollbacks, self.fail_on = db, [], 0, 0, db.fail_on
        self.autocommit = False
        db.conns.append(self)

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.commit()
        return False


class FakeDB:
    def __init__(self, fail_on=None):
        self.conns, self.ids, self.usage_rows, self.fail_on = [], itertools.count(1), 0, fail_on


def _repo(db):
    repo = MSSQLRepository({"driver": "x", "server": "x", "database": "x"})
    repo._connect = lambda *a, **k: FakeConn(db)
    return repo


def test_a_save_is_one_connection_and_one_commit():
    db = FakeDB()
    repo = _repo(db)
    with repo.transaction():
        rid = repo.insert_requirement(regulation_id=1, version_id=1, ref_key="REQ-1-a", title="t", description="d",
                                      source_reference="Article 1", source_refs=[], requirement_type_name="Reporting")
        repo.insert_activity(requirement_id=rid, version_id=1, ref_key="ACT-1-a", title="t", description="d",
                                  suggested_department="Compliance", frequency="Annual", frequency_type="Recurring",
                                  priority="High", evidence_expected=[])
        repo.mark_requirement_superseded(7, 1)
    [conn] = db.conns
    assert conn.commits == 1 and conn.rollbacks == 0 and conn.log.count("INSERT") >= 3


def test_an_error_partway_rolls_the_whole_save_back():
    db = FakeDB(fail_on="INSERT INTO uc15.Activity")
    repo = _repo(db)
    with pytest.raises(RuntimeError):
        with repo.transaction():
            rid = repo.insert_requirement(regulation_id=1, version_id=1, ref_key="REQ-1-a", title="t",
                                          description="d", source_reference="", source_refs=[],
                                          requirement_type_name="Reporting")
            repo.insert_activity(requirement_id=rid, version_id=1, ref_key="ACT-1-a", title="t", description="d",
                                  suggested_department="Compliance", frequency="Annual", frequency_type="Recurring",
                                  priority="High", evidence_expected=[])
    [conn] = db.conns
    assert conn.commits == 0 and conn.rollbacks == 1          # the requirement insert went with it


def test_outside_a_transaction_each_method_commits_on_its_own_as_before():
    db = FakeDB()
    repo = _repo(db)
    repo.mark_requirement_superseded(7, 1)
    repo.mark_requirement_superseded(8, 1)
    assert len(db.conns) == 2 and all(c.commits >= 1 for c in db.conns)


def test_nested_transactions_join_the_outer_one():
    db = FakeDB()
    repo = _repo(db)
    with repo.transaction():
        with repo.transaction():
            repo.mark_requirement_superseded(7, 1)
        repo.mark_requirement_superseded(8, 1)
    assert len(db.conns) == 1 and db.conns[0].commits == 1


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(lc.requests, "post", Provider(gap=lambda p: {"g": []}, activity=_needed))
    monkeypatch.setattr(lc.time, "sleep", lambda s: None)


def test_a_failed_save_loses_no_analysis_writes_nothing_and_can_be_retried(provider):
    db = FakeDB(fail_on="INSERT INTO uc15.Activity")          # the save breaks partway, after the first requirement
    storage = MSSQLStorage(_repo(db))
    out = analysis.analyze(DOCS, storage=storage, regulation_id=1, version_id=1)
    assert len(out["requirements"]) == 2 and out["activities"]           # the analysis is all there
    assert out["save"]["saved"] is False and out["save"]["rolled_back"] is True
    assert "refused: INSERT INTO uc15.Activity" in out["save"]["error"]
    assert out["status"] == "completed_with_errors" and out["failed"][-1]["step"] == "save"
    save_conns = [c for c in db.conns if "INSERT" in c.log and c.rollbacks]
    assert len(save_conns) == 1 and save_conns[0].commits == 0
    assert db.usage_rows > 0                                             # usage rows were written on their own
    usage_conns = [c for c in db.conns if c.log[:1] == ["INSERT"] and c is not save_conns[0]]
    assert usage_conns and all(c.commits >= 1 and c.rollbacks == 0 for c in usage_conns)
    db.fail_on = None                                                    # the database is back: retry the save
    for c in db.conns:
        c.fail_on = None
    calls_before = len(db.conns)
    retried = analysis.save_result(storage, 1, 1, out)
    assert retried.get("saved") is not False and retried["requirements_inserted"] == 2
    new = db.conns[calls_before:]
    assert [c.commits for c in new if "INSERT" in c.log] == [1]


def test_a_retry_doesnt_pass_the_failed_save_back_as_an_extraction_failure(provider):
    seen = {}

    class Recording(MSSQLStorage):
        def save(self, *a, failed=None, **k):
            seen["failed"] = failed
            return {"complete": True}
    storage = Recording(_repo(FakeDB()))
    result = {"requirements": [], "activities": [], "sentence_keys": None,
              "failed": [{"step": "save", "reason": "x"}, {"step": "extraction", "reason": "y"}]}
    analysis.save_result(storage, 1, 1, result)
    assert [f["step"] for f in seen["failed"]] == ["extraction"]
