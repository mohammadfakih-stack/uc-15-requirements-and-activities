"""CHG-016: a requirement whose classification or activity design failed is
neither saved nor retired, and the result says the run was incomplete.
Fakes only: no model, no database."""
import os

os.environ.setdefault("OPENROUTER_API_KEY", "test")

from processor.activity_analyzer import ActivityAnalyzer
from storage.requirement_activity_sync import sync_requirements_and_activities
from processor.requirement_analyzer import RequirementAnalyzer
from tests.test_requirement_activity_spans import FakeRepo, REGULATION_ID, _req

OK = {"activity_needed": False, "why_not": "informational"}
FAILED = {"activity_needed": False, "why_not": "no response from model", "design_failed": True}


def _acts(**decisions):
    return [{"requirement_local_id": rid, **d} for rid, d in decisions.items()]


def test_failed_classification_is_held_back_and_others_saved():
    repo = FakeRepo()
    reqs = [_req("R1", "one"), {**_req("R2", "two"), "classification_failed": True}]
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V1", reqs, _acts(R1=OK, R2=OK))
    assert out["requirements_inserted"] == 1 and out["requirements_held_back"] == 1
    assert out["complete"] is False
    assert out["held_back"] == [{"requirement_local_id": "R2", "source_reference": "Article 1",
                                 "reason": "classification failed"}]
    assert [r["description"] for r in repo.requirements.values()] == ["one"]


def test_failed_design_or_no_decision_is_held_back():
    repo = FakeRepo()
    reqs = [_req("R1", "one"), _req("R2", "two")]
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V1", reqs, _acts(R1=FAILED))
    assert {h["requirement_local_id"]: h["reason"] for h in out["held_back"]} == {
        "R1": "activity design failed", "R2": "no activity decision"}
    assert repo.requirements == {}


def test_held_back_requirement_is_new_on_the_next_run():
    repo = FakeRepo()
    sync_requirements_and_activities(repo, REGULATION_ID, "V1", [_req("R1", "one")], _acts(R1=FAILED))
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V2", [_req("R1", "one")], _acts(R1=OK))
    assert out["requirements_inserted"] == 1 and out["complete"] is True


def test_a_saved_requirement_is_not_retired_when_its_step_fails():
    repo = FakeRepo()
    sync_requirements_and_activities(repo, REGULATION_ID, "V1", [_req("R1", "one")], _acts(R1=OK))
    failed = {**_req("R1", "one"), "classification_failed": True}
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V2", [failed], _acts(R1=FAILED))
    assert out["requirements_unchanged"] == 1 and out["requirements_superseded"] == 0
    assert len(repo.open_requirement_ids()) == 1


def test_a_returning_requirement_stays_retired_when_its_step_fails():
    repo = FakeRepo()
    sync_requirements_and_activities(repo, REGULATION_ID, "V1", [_req("R1", "one")], _acts(R1=OK))
    sync_requirements_and_activities(repo, REGULATION_ID, "V2", [_req("R2", "two")], _acts(R2=OK))
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V3",
                                           [_req("R1", "one"), _req("R2", "two")],
                                           _acts(R1=FAILED, R2=OK))
    assert out["requirements_reactivated"] == 0 and out["held_back"][0]["requirement_local_id"] == "R1"
    assert len(repo.open_requirement_ids()) == 1


def test_classification_backfill_is_marked_failed():
    ra = RequirementAnalyzer()
    ra._classification_shard = lambda batch, types, language, **kw: []      # the call failed
    rows = ra._run_classification(
        [{"requirement_local_id": "R0001", "t": "text", "s": "Art 1", "n": "mandatory"}],
        ["Principle"])
    assert rows[0]["classification_failed"] is True
    assert [(f["step"], f["requirement"]) for f in ra.failed] == [("classification", "R0001")]


def test_missing_or_empty_activity_decisions_are_marked_failed():
    aa = ActivityAnalyzer()
    by_id = {"R1": {}, "R2": {}, "R3": {}}
    rows = aa._rehydrate([{"i": "R1", "n": False, "w": "info"}, {"i": "R2", "n": True, "acts": []}],
                         by_id)
    failed = {r["requirement_local_id"]: bool(r.get("design_failed")) for r in rows}
    assert failed == {"R1": False, "R2": True, "R3": True}
