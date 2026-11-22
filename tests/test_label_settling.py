"""CHG-034 (built 2026-11-22, the user's OI-06 option B): a stored requirement's label changes only when two runs in a
row agree on the new one. A first different label is pending and flagged; the same label again replaces the stored
one; going back to the stored label clears the pending one; an accepted correction is never overturned. In-memory
store."""
import json

from storage.requirement_activity_sync import sync_requirements_and_activities
from tests.test_requirement_activity_spans import REGULATION_ID, FakeRepo, _req

TEXT = "The bank shall not open a branch without SAMA's approval."


def _row(disposition, rtype="Approval", **extra):
    return dict(_req("R1", TEXT), disposition=disposition, requirement_type=rtype, **extra)


def _save(repo, version, row):
    return sync_requirements_and_activities(repo, REGULATION_ID, version, [row],
                                            [{"requirement_local_id": "R1", "activity_needed": False}])


def _stored(repo):
    [rid] = repo.requirements
    return rid, repo.requirements[rid]


def test_one_different_run_only_makes_the_label_pending_and_flags_it():
    repo = FakeRepo()
    _save(repo, 1, _row("COND"))
    out = _save(repo, 2, _row("OBL"))
    rid, row = _stored(repo)
    assert row["disposition"] == "COND" and json.loads(row["pending_labels"])["disposition"] == "OBL"
    assert out["labels_pending"] == 1 and out["labels_corrected"] == 0
    assert "it changes if the next run agrees" in repo.review_reasons[("requirement", rid)][-1]


def test_two_runs_in_a_row_agreeing_change_the_stored_label():
    repo = FakeRepo()
    _save(repo, 1, _row("COND"))
    _save(repo, 2, _row("OBL"))
    out = _save(repo, 3, _row("OBL"))
    rid, row = _stored(repo)
    assert row["disposition"] == "OBL" and row["pending_labels"] is None and out["labels_corrected"] == 1
    assert "label corrected: two runs agreed (COND / Approval -> OBL / Approval)" in \
        repo.review_reasons[("requirement", rid)]


def test_a_run_going_back_clears_the_pending_label():
    repo = FakeRepo()
    _save(repo, 1, _row("COND"))
    _save(repo, 2, _row("OBL"))
    out = _save(repo, 3, _row("COND"))
    _, row = _stored(repo)
    assert row["disposition"] == "COND" and row["pending_labels"] is None and out["labels_pending_cleared"] == 1


def test_a_wavering_label_never_changes_the_stored_one():
    repo = FakeRepo()
    _save(repo, 1, _row("COND"))
    for v, d in enumerate(["OBL", "REG", "OBL", "INFO"], start=2):
        _save(repo, v, _row(d))
    _, row = _stored(repo)
    assert row["disposition"] == "COND" and repo.label_updates == []


def test_a_type_change_counts_too():
    repo = FakeRepo()
    _save(repo, 1, _row("OBL", "Approval"))
    _save(repo, 2, _row("OBL", "Policy and Procedure"))
    _save(repo, 3, _row("OBL", "Policy and Procedure"))
    _, row = _stored(repo)
    assert row["requirement_type"] == "Policy and Procedure"


def test_an_accepted_correction_is_left_alone():
    repo = FakeRepo()
    _save(repo, 1, _row("COND"))
    corrected = _row("OBL", feedback=[{"kind": "wrong_label", "changes": [], "status": "accepted"}])
    out = _save(repo, 2, corrected)
    _, row = _stored(repo)
    assert row["disposition"] == "OBL" and row.get("pending_labels") is None
    assert out["corrections_applied"] == 1 and out["labels_pending"] == 0


def test_a_row_with_no_label_this_run_is_skipped():
    repo = FakeRepo()
    _save(repo, 1, _row("COND"))
    out = _save(repo, 2, _row(""))
    _, row = _stored(repo)
    assert row["disposition"] == "COND" and out["labels_pending"] == 0
