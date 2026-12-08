"""The register routes (suite plan B1, tracker UC-15-T28) with a fake reader and job store: who may read them, the
filters and paging bounds passed through, 503 with storage off, and `job_id` being the caller's own analysis only.
The SQL itself is checked against a real database in tests/test_sqlserver.py."""
import pytest

import uc15
from api import app as app_mod
from api import jobs_sqlserver
from api.audit import AuditLog
from api.jobs import JobStore
from storage import db as db_mod
from storage import register as register_mod
from tests.test_api import ANALYST, H, P, env  # noqa: F401  (env is a fixture)


class FakeReader:
    def __init__(self):
        self.calls = []

    def requirements(self, filters, page, size):
        self.calls.append(("requirements", filters, page, size))
        return {"total": 2, "page": page, "size": size,
                "items": [{"requirement_id": 1, "regulation_id": 10}, {"requirement_id": 2, "regulation_id": 20}]}

    def requirement(self, requirement_id):
        self.calls.append(("requirement", requirement_id))
        return {"requirement_id": 1, "regulation_id": 10, "activities": []} if requirement_id == 1 else None

    def activities(self, filters, page, size):
        self.calls.append(("activities", filters, page, size))
        return {"total": 1, "page": page, "size": size, "items": [{"activity_id": 5, "regulation_id": 20}]}

    def filter_values(self):
        return {"regulations": [{"regulation_id": 10}], "types": ["Reporting"]}


class FakeStore(JobStore):
    """The SQLite store plus latest_saved: regulation 10 has an analysis by person ali through the gateway key."""
    asked = []

    def latest_saved(self, caller, submitted_by, regulation_ids):
        self.asked.append((caller, submitted_by, set(regulation_ids)))
        return {10: "a" * 16} if (caller, submitted_by) == ("rn", "ali") else {}


@pytest.fixture
def on(env, monkeypatch, tmp_path):  # noqa: F811
    reader = FakeReader()
    FakeStore.asked = []
    monkeypatch.setattr(uc15, "storage_enabled", lambda: True)
    monkeypatch.setattr(db_mod, "params", lambda: {})
    monkeypatch.setattr(jobs_sqlserver, "SqlJobStore", lambda p: FakeStore(str(tmp_path / "data")))
    monkeypatch.setattr(app_mod, "AuditTable", lambda p: AuditLog(str(tmp_path / "audit.jsonl")))
    monkeypatch.setattr(register_mod, "RegisterReader", lambda p: reader)
    return {**env, "reader": reader, "client": env["make"](analysis_roles=[ANALYST])}


def test_with_storage_off_the_register_answers_503(env):  # noqa: F811
    c = env["make"]()
    for path in ("/v1/register/requirements", "/v1/register/requirements/1", "/v1/register/activities",
                 "/v1/register/filters"):
        r = c.get(path, headers=H(env, "uc2"))
        assert r.status_code == 503 and "needs storage on" in r.json()["error"], path


def test_filters_and_paging_reach_the_reader(on):
    c, reader = on["client"], on["reader"]
    r = c.get("/v1/register/requirements", headers=H(on, "uc2"),
              params={"page": 2, "size": 20, "regulation_id": 10, "regulator": "SBP", "source": "upload",
                      "type": "Reporting", "disposition": "OBL", "nature": "mandatory", "review": "true",
                      "q": "  report  "})
    assert r.status_code == 200, r.text
    assert reader.calls[-1] == ("requirements", {"regulation_id": 10, "regulator": "SBP", "source": "upload",
                                                 "type": "Reporting", "disposition": "OBL", "nature": "mandatory",
                                                 "review": True, "q": "report"}, 2, 20)
    r = c.get("/v1/register/activities", headers=H(on, "uc2"),
              params={"priority": "High", "frequency_type": "Recurring", "department": "Compliance", "q": " "})
    assert r.status_code == 200
    assert reader.calls[-1] == ("activities", {"regulation_id": None, "regulator": None, "source": None,
                                               "priority": "High", "frequency_type": "Recurring",
                                               "department": "Compliance", "q": None}, 1, 50)
    assert c.get("/v1/register/filters", headers=H(on, "uc2")).json()["types"] == ["Reporting"]


@pytest.mark.parametrize("params", [{"size": 201}, {"page": 0}, {"disposition": "MAYBE"}, {"source": "client"},
                                    {"frequency_type": "Daily"}, {"q": "x" * 201}, {"regulation_id": "ten"}])
def test_bad_values_are_refused_before_the_reader(on, params):
    path = "/v1/register/activities" if "frequency_type" in params else "/v1/register/requirements"
    r = on["client"].get(path, headers=H(on, "uc2"), params=params)
    assert r.status_code == 422 and not on["reader"].calls


def test_job_id_is_the_callers_own_analysis_only(on):
    c = on["client"]
    rows = c.get("/v1/register/requirements", headers=P(on, "ali")).json()["items"]
    assert [r["job_id"] for r in rows] == ["a" * 16, None]
    assert FakeStore.asked[-1] == ("rn", "ali", {10, 20})
    rows = c.get("/v1/register/requirements", headers=P(on, "sara")).json()["items"]
    assert [r["job_id"] for r in rows] == [None, None]                   # sara sees the rows, not ali's analysis
    assert c.get("/v1/register/requirements/1", headers=P(on, "ali")).json()["job_id"] == "a" * 16
    assert c.get("/v1/register/activities", headers=P(on, "ali")).json()["items"][0]["job_id"] is None
    assert c.get("/v1/register/requirements/2", headers=P(on, "ali")).status_code == 404


def test_who_may_read_the_register(on):
    c = on["client"]
    assert c.get("/v1/register/requirements").status_code == 401
    for name in ("bank-a", "lead", "ops"):                              # client, reviewer, admin keys: no
        assert c.get("/v1/register/requirements", headers=H(on, name)).status_code == 403, name
    assert c.get("/v1/register/requirements", headers=P(on, "ali", roles="viewer")).status_code == 403
    assert c.get("/v1/register/filters", headers=P(on, "ali")).status_code == 200
    closed = on["make"]()                                               # no analysis roles: people are refused
    assert closed.get("/v1/register/requirements", headers=P(on, "ali")).status_code == 403


def test_like_escapes_the_wildcards():
    assert register_mod.like("50%_[a]") == "%50[%][_][[]a]%"
