"""UC-15's own database (tracker UC-15-T26), against a real SQL Server test database. Skipped unless UC15_TEST_DB holds
an ODBC connection string to a database `python -m storage.migrate --database uc15_test --create-database` made:

    UC15_TEST_DB="DRIVER={ODBC Driver 18 for SQL Server};SERVER=localhost;DATABASE=uc15_test;Trusted_Connection=yes;TrustServerCertificate=yes;"

Checks: the migration re-runs harmlessly; both job stores give the same answers; results are kept (no purge); the
audit chain in uc15.audit_event and its append-only trigger; the regulation and version IDs for library records and
uploads; the register's save round trip and its reads (B1); a whole API run on SQL Server, and a restart. Fake model, no AI calls.
Each run uses its own callers and regulation IDs, so runs never see each other's rows."""
import json
import os
import random
import secrets
import time

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

CONN = os.environ.get("UC15_TEST_DB")
pytestmark = pytest.mark.skipif(not CONN, reason="UC15_TEST_DB is not set (a SQL Server test database)")

import processor.llm_client as lc
import uc15
from api import audit as audit_mod
from api import keys as keys_mod
from api.jobs import JobStore
from processor import analysis
from storage import db, migrate
from tests.test_feedback import _needed
from tests.test_output_checks import Provider

PARAMS = {"connection_string": CONN} if CONN else {}
TEXT = "Article 1. The bank shall report every breach. The bank shall keep records for five years."
DOCS = [{"source_document": "main_body", "text": TEXT}]


def _sql(query, args=(), fetch="all"):
    import pyodbc
    conn = pyodbc.connect(CONN, timeout=30)
    try:
        cur = conn.cursor()
        cur.execute(query, args)
        if fetch == "all":
            out = [tuple(r) for r in cur.fetchall()]
        elif fetch == "one":
            row = cur.fetchone()
            out = tuple(row) if row is not None else None
        else:
            out = None
        conn.commit()
        return out
    finally:
        conn.close()


def _reg_id() -> int:
    return random.randint(100_000_000, 900_000_000)


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(lc.requests, "post", Provider(gap=lambda p: {"g": []}, activity=_needed))
    monkeypatch.setattr(lc.time, "sleep", lambda s: None)


@pytest.fixture
def storage_on(tmp_path, monkeypatch):
    """config/uc15.yml with storage on, and UC15_DB pointing at the test database."""
    cfg = tmp_path / "uc15.yml"
    cfg.write_text("storage:\n  enabled: true\n", encoding="utf-8")
    monkeypatch.setattr(uc15, "CONFIG_PATH", str(cfg))
    monkeypatch.setenv("UC15_DB", CONN)


# ---------------------------------------------------------------------------------------------------- schema --
def test_the_database_is_up_to_date_and_the_migration_reruns_harmlessly():
    import pyodbc
    conn = pyodbc.connect(CONN, timeout=30)
    try:
        cur = conn.cursor()
        assert db.missing_migrations(cur) == []
        for _, _, path in db.migrations():           # every batch again: each checks first
            for b in migrate.batches(open(path, encoding="utf-8").read()):
                cur.execute(b)
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM uc15.RequirementType")
        assert cur.fetchone()[0] == 14
        cur.execute("SELECT is_read_committed_snapshot_on FROM sys.databases WHERE name = DB_NAME()")
        assert cur.fetchone()[0] == 1
    finally:
        conn.close()


# ---------------------------------------------------------------------------------------------------- jobs --
def _store_script(store, caller):
    """The same calls on either store; returns what the API would see."""
    a, created = store.create(caller, "full", "a" * 64, "key-1", 7, "r1", submitted_by="ana",
                              labels={"title": "Circular", "regulator": "Reg", "reference": "C-1", "version_id": 70})
    again, created_again = store.create(caller, "full", "a" * 64, "key-1", 7, "r2", submitted_by="ana")
    b, _ = store.create(caller, "requirements", "b" * 64, None, None, "r3", submitted_by="ana")
    c, _ = store.create(caller, "full", "c" * 64, None, 9, "r4", submitted_by="bo")
    out = {"created": (created, created_again, again["job_id"] == a["job_id"]),
           "active": store.active_for_regulation(7) == a["job_id"]}
    assert store.start(a["job_id"])
    store.set_progress(a["job_id"], "extraction", 3, 10)
    out["progress"] = store.public(store.get(a["job_id"]))["progress"]
    store.add_call(a["job_id"], caller, 0.25)
    store.add_call(a["job_id"], caller, 0.5)
    out["costs"] = (store.job_cost(a["job_id"]), store.daily_cost(caller))
    store.finish(a["job_id"], "done", status="completed", result={"requirements": [{"title": "R1"}], "ü": "é"})
    out["result"] = store.result(a["job_id"])
    out["summary"] = json.loads(store.get(a["job_id"])["summary"])
    store.set_summary(a["job_id"], {"requirements": 2})
    out["summary_set"] = json.loads(store.get(a["job_id"])["summary"])
    out["cancel_queued"] = store.request_cancel(b["job_id"])
    out["start_cancelled"] = store.start(b["job_id"])
    store.set_archived(c["job_id"], "bo")
    store.set_archived(c["job_id"], "someone else")              # archiving twice keeps the first
    out["archived_by"] = store.get(c["job_id"])["archived_by"]
    out["owned_ana"] = [(j["kind"], j["state"], bool(j["has_result"]), j["title"])
                        for j in store.owned(caller, "ana", False)]
    out["owned_bo_archived"] = [j["archived_by"] for j in store.owned(caller, "bo", True)]
    store.set_archived(c["job_id"], None)
    out["restored"] = [j["archived_at"] for j in store.owned(caller, "bo", False)]
    out["ended"] = sorted(j["state"] for j in store.ended_since(caller, "ana", "2000-01-01T00:00:00+00:00", 10))
    public = store.public(store.get(a["job_id"]))
    out["public"] = {k: public[k] for k in ("submitted_by", "kind", "state", "title", "regulator", "reference",
                                            "regulation_id", "version_id", "cost_usd", "model_calls", "status")}
    out["time_shape"] = all(isinstance(public[k], str) and public[k].endswith("+00:00")
                            for k in ("created_at", "started_at", "finished_at"))
    d, _ = store.create(caller, "full", "d" * 64, None, None, "r5")
    store.start(d["job_id"])
    return out, d["job_id"]


def test_both_job_stores_give_the_same_answers(tmp_path):
    from api.jobs_sqlserver import SqlJobStore
    caller = "t-" + secrets.token_hex(4)
    lite, _ = _store_script(JobStore(str(tmp_path)), caller)
    sql, running = _store_script(SqlJobStore(PARAMS), caller)
    assert sql == lite
    assert sql["created"] == (True, False, True) and sql["cancel_queued"] == "cancelled"
    assert sql["result"] == {"requirements": [{"title": "R1"}], "ü": "é"}


def test_results_are_kept_and_a_restart_marks_running_jobs_interrupted():
    from api.jobs_sqlserver import SqlJobStore
    store = SqlJobStore(PARAMS)
    caller = "t-" + secrets.token_hex(4)
    job, _ = store.create(caller, "full", "e" * 64, None, None, "r")
    store.start(job["job_id"])
    done, _ = store.create(caller, "full", "f" * 64, None, None, "r")
    store.finish(done["job_id"], "done", status="completed", result={"ok": True})
    _sql("UPDATE uc15.job SET finished_at = DATEADD(day, -400, finished_at) WHERE job_id = ?", (done["job_id"],), None)
    assert store.purge(7, 10) == 0 and store.result(done["job_id"]) == {"ok": True}     # a year on: still there
    assert store.interrupt_unfinished() >= 1
    assert store.get(job["job_id"])["state"] == "interrupted"


def test_the_pause_switch():
    from api.jobs_sqlserver import SqlJobStore
    store = SqlJobStore(PARAMS)
    store.set_paused(True)
    assert store.paused()
    store.set_paused(False)
    assert not store.paused()


# ---------------------------------------------------------------------------------------------------- audit --
def test_the_audit_chain_holds_and_the_table_refuses_changes():
    import pyodbc
    log = audit_mod.AuditTable(PARAMS)
    first = log.write("test_event", job_id="0123456789abcdef", caller="t", detail={"n": 1}, empty=None)
    second = log.write("test_event", caller="t", text="ü")
    assert second["prev"] == first["hash"] and "empty" not in first
    ok, rows, broken = audit_mod.verify_table(PARAMS)
    assert ok and rows >= 2 and broken is None
    for statement in ("UPDATE uc15.audit_event SET event = 'x'", "DELETE FROM uc15.audit_event"):
        with pytest.raises(pyodbc.Error, match="append-only"):
            _sql(statement, fetch=None)
    assert audit_mod.verify_table(PARAMS)[0]


# ---------------------------------------------------------------------------------------------------- sources --
def test_library_records_keep_their_ids_and_uploads_get_uc15s_own(storage_on):
    s = uc15.open_storage()
    reg, ver = _reg_id(), _reg_id()
    assert s.record_source(reg, ver, "1" * 64, title="Circular") == (reg, ver)
    assert s.record_source(reg, ver, "1" * 64, title="Circular, renamed") == (reg, ver)        # again: same row
    assert _sql("SELECT title, source FROM uc15.regulation WHERE regulation_id = ?", (reg,), "one") == \
        ("Circular, renamed", "library")
    no_version = s.record_source(reg, None, "2" * 64)                   # a library record sent without a version
    assert no_version[0] == reg and no_version[1] >= 1_000_000_000_000
    assert s.record_source(reg, None, "2" * 64) == no_version           # the same content again: the same version
    content = secrets.token_hex(32)
    upload = s.record_source(None, None, content, title="uploaded.pdf")
    assert upload[0] >= 1_000_000_000_000 and upload[1] >= 1_000_000_000_000
    assert s.record_source(None, None, content) == upload               # the same file again: one regulation
    with pytest.raises(ValueError, match="belongs to regulation"):
        s.record_source(_reg_id(), ver, "3" * 64)


# ---------------------------------------------------------------------------------------------------- register --
def test_a_saved_analysis_lands_in_the_register_with_its_usage(storage_on, provider):
    s = uc15.open_storage()
    reg, ver = s.record_source(_reg_id(), _reg_id(), "4" * 64, title="Register probe")
    out = uc15.analyze(DOCS, regulation_id=reg, version_id=ver, document_title="Register probe",
                       hooks={"job_id": "fedcba9876543210"})
    assert out["save"]["requirements_inserted"] == len(out["requirements"]) > 0
    rows = _sql("SELECT r.ref_key, s.introduced_in_version_id, s.superseded_in_version_id FROM uc15.Requirement r "
                "JOIN uc15.RequirementSpan s ON s.requirement_id = r.requirement_id WHERE r.regulation_id = ?", (reg,))
    assert len(rows) == len(out["requirements"]) and all(r[1] == ver and r[2] is None for r in rows)
    acts = _sql("SELECT COUNT(*) FROM uc15.Activity a JOIN uc15.Requirement r ON r.requirement_id = a.requirement_id "
                "WHERE r.regulation_id = ?", (reg,), "one")[0]
    assert acts == out["save"]["activities_inserted"] > 0
    usage = _sql("SELECT job_id, step, regulation_id FROM uc15.llm_usage WHERE regulation_id = ?", (reg,))
    assert usage and all(u[0] == "fedcba9876543210" and u[2] == reg for u in usage)
    again = uc15.analyze(DOCS, regulation_id=reg, version_id=ver, document_title="Register probe")
    assert again["save"]["requirements_inserted"] == 0                   # the same text: nothing new


def test_the_register_reads_current_rows_with_filters_and_paging(storage_on, provider):
    from storage.register import RegisterReader
    s = uc15.open_storage()
    tag = secrets.token_hex(4)
    reg, ver = s.record_source(_reg_id(), _reg_id(), secrets.token_hex(32), title=f"Register read {tag}",
                               regulator=f"Reg {tag}")
    docs = [{"source_document": "main_body", "text": TEXT + " The bank shall train its staff every year."}]
    out = uc15.analyze(docs, regulation_id=reg, version_id=ver, document_title="Register read")
    saved = _sql("SELECT r.requirement_id FROM uc15.Requirement r WHERE r.regulation_id = ? ORDER BY 1", (reg,))
    assert len(saved) == len(out["requirements"]) >= 3
    _, ver2 = s.record_source(reg, _reg_id(), secrets.token_hex(32), title=f"Register read {tag}")
    gone = saved[0][0]                                     # one requirement superseded by a later version
    _sql("UPDATE uc15.RequirementSpan SET superseded_in_version_id = ? WHERE requirement_id = ?", (ver2, gone), None)
    up, _ = s.record_source(None, None, secrets.token_hex(32), title=f"Upload read {tag}")

    reader = RegisterReader(PARAMS)
    page = reader.requirements({"regulation_id": reg}, 1, 50)
    ids = [r["requirement_id"] for r in page["items"]]
    assert page["total"] == len(saved) - 1 and gone not in ids and ids == sorted(ids)
    first = page["items"][0]
    assert first["regulation_title"] == f"Register read {tag}" and first["regulator"] == f"Reg {tag}"
    assert first["regulation_source"] == "library" and first["introduced_in_version_id"] == ver
    assert isinstance(first["review_reasons"], list) and first["needs_review"] == bool(first["review_reasons"])
    with_activity = [r for r in page["items"] if r["activity"]]
    assert with_activity and all(r["activity_count"] >= 1 for r in with_activity)
    assert reader.requirements({"regulation_id": reg}, 2, 1)["items"][0]["requirement_id"] == ids[1]
    assert reader.requirements({"regulator": f"Reg {tag}"}, 1, 50)["total"] == page["total"]
    assert reader.requirements({"regulation_id": reg, "source": "upload"}, 1, 50)["total"] == 0
    word = first["title"].split()[0]
    assert reader.requirements({"regulation_id": reg, "q": word}, 1, 50)["total"] >= 1
    assert reader.requirements({"regulation_id": reg, "q": "%"}, 1, 50)["total"] == 0   # a literal %, not "all"
    assert reader.requirements({"regulation_id": reg, "q": "_"}, 1, 50)["total"] == 0
    if first["type"]:
        assert all(r["type"] == first["type"] for r in
                   reader.requirements({"regulation_id": reg, "type": first["type"]}, 1, 50)["items"])
    flagged = reader.requirements({"regulation_id": reg, "review": True}, 1, 50)["total"]
    assert flagged + reader.requirements({"regulation_id": reg, "review": False}, 1, 50)["total"] == page["total"]

    old = reader.requirement(gone)
    assert old["current"] is False and old["superseded_in_version_id"] == ver2
    one = reader.requirement(ids[0])
    assert one["current"] is True and isinstance(one["cross_references"], list)
    assert reader.requirement(-1) is None

    acts = reader.activities({"regulation_id": reg}, 1, 50)
    assert acts["total"] == sum(r["activity_count"] for r in page["items"]) > 0
    assert all(a["requirement_id"] in ids for a in acts["items"])         # none under the superseded requirement
    a = acts["items"][0]
    if a["priority"]:
        assert reader.activities({"regulation_id": reg, "priority": a["priority"]}, 1, 50)["total"] >= 1

    values = reader.filter_values()
    mine = next(r for r in values["regulations"] if r["regulation_id"] == reg)
    assert mine["requirements"] == page["total"] and mine["activities"] == acts["total"]
    assert f"Reg {tag}" in values["regulators"]
    assert up not in {r["regulation_id"] for r in values["regulations"]}   # nothing saved under it yet

    rows, over = reader.export("requirements", {"regulation_id": reg}, 1000)  # the export: the same rows, unpaged
    assert not over and [r["requirement_id"] for r in rows] == ids and rows[0]["activity"] == first["activity"]
    assert reader.export("requirements", {"regulation_id": reg}, len(ids) - 1) == ([], True)
    assert reader.export("requirements", {"regulation_id": reg, "review": True}, 1000)[0].__len__() == flagged
    rows, over = reader.export("activities", {"regulation_id": reg}, 1000)
    assert not over and [x["activity_id"] for x in rows] == [x["activity_id"] for x in acts["items"]]


# ---------------------------------------------------------------------------------------------------- the API --
def test_an_api_run_on_sql_server_keeps_its_result_audit_and_register(storage_on, provider, tmp_path):
    from fastapi.testclient import TestClient
    from api.app import create_app
    keyfile = str(tmp_path / "keys.yml")
    name = "t" + secrets.token_hex(3)
    key = keys_mod.add(keyfile, name, "service", None)
    make = lambda: TestClient(create_app({"data_dir": str(tmp_path / "data"), "keys_file": keyfile, "max_jobs": 1,
                                          "requests_per_minute": 100000}))
    client = make()
    h = {"Authorization": f"Bearer {key}"}
    reg = _reg_id()
    started = client.post("/v1/analyses", headers=h, json={"documents": DOCS, "document_title": "API probe",
                                                            "regulation_id": reg, "version_id": reg + 1})
    assert started.status_code == 202, started.text
    upload = client.post("/v1/analyses", headers=h, json={"documents": [{"source_document": "upload.pdf",
                                                                          "text": TEXT + " " + secrets.token_hex(4)}],
                                                           "document_title": "Upload probe"})
    assert upload.status_code == 202, upload.text
    views = {}
    for job_id in (started.json()["job_id"], upload.json()["job_id"]):
        end = time.time() + 60
        while time.time() < end:
            views[job_id] = client.get(f"/v1/analyses/{job_id}", headers=h).json()
            if views[job_id]["state"] not in ("queued", "running"):
                break
            time.sleep(0.1)
        assert views[job_id]["state"] == "done", views[job_id]
    lib, up = started.json()["job_id"], upload.json()["job_id"]
    assert views[up]["regulation_id"] is None                          # the caller sees what it sent
    saved = dict((r[0].strip(), (r[1], r[2])) for r in _sql(
        "SELECT job_id, saved_regulation_id, saved_version_id FROM uc15.job WHERE job_id IN (?, ?)", (lib, up)))
    assert saved[lib] == (reg, reg + 1) and saved[up][0] >= 1_000_000_000_000
    for job_id, (r, _) in saved.items():
        assert _sql("SELECT COUNT(*) FROM uc15.Requirement WHERE regulation_id = ?", (r,), "one")[0] > 0
        assert _sql("SELECT COUNT(*) FROM uc15.llm_usage WHERE job_id = ?", (job_id,), "one")[0] > 0
    events = [r[0] for r in _sql("SELECT event FROM uc15.audit_event WHERE job_id = ? ORDER BY audit_id", (lib,))]
    assert events[0] == "job_submitted" and "model_call" in events and events[-1] == "job_finished"
    assert audit_mod.verify_table(PARAMS)[0]
    listed = client.get("/v1/analyses", headers=h).json()["analyses"]
    assert {r["job_id"] for r in listed} >= {lib, up} and all(r["result"] == "available" for r in listed)
    assert client.get(f"/v1/analyses/{lib}/requirements", headers=h).json()["total"] > 0
    assert client.post(f"/v1/analyses/{lib}/archive", headers=h).status_code == 200
    assert lib not in {r["job_id"] for r in client.get("/v1/analyses", headers=h).json()["analyses"]}
    assert client.post(f"/v1/analyses/{lib}/restore", headers=h).status_code == 200
    for job_id, (r, _) in saved.items():                                # the register links each to its analysis
        rows = client.get("/v1/register/requirements", headers=h, params={"regulation_id": r}).json()
        assert rows["total"] > 0 and all(i["job_id"] == job_id for i in rows["items"]), rows
    up_rows = client.get("/v1/register/requirements", headers=h,
                         params={"regulation_id": saved[up][0], "source": "upload"}).json()
    assert up_rows["total"] > 0 and up_rows["items"][0]["regulation_source"] == "upload"
    other = keys_mod.add(keyfile, name + "x", "service", None)           # another caller: rows yes, link no
    rows = client.get("/v1/register/requirements", headers={"Authorization": f"Bearer {other}"},
                      params={"regulation_id": reg}).json()
    assert rows["total"] > 0 and all(i["job_id"] is None for i in rows["items"])
    got = client.get("/v1/register/export", headers=h, params={"regulation_id": reg, "format": "csv"})
    assert got.status_code == 200 and got.content.decode("utf-8-sig").startswith("Produced by AI models")
    assert _sql("SELECT TOP 1 event FROM uc15.audit_event ORDER BY audit_id DESC", fetch="one")[0] == "register_exported"
    client.close()
    again = make()                                                     # a restart: the history is all still there
    assert {r["job_id"] for r in again.get("/v1/analyses", headers=h).json()["analyses"]} >= {lib, up}
    assert again.get(f"/v1/analyses/{lib}", headers=h).json()["state"] == "done"
    assert _sql("SELECT TOP 1 event FROM uc15.audit_event ORDER BY audit_id DESC", fetch="one")[0] == "service_started"
