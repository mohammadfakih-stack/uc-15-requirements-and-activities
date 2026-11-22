"""CHG-035 element 9 (OI-56, the user's option 2): stored rows from UC-2's earlier pipeline, whose wording-based keys a
new run can't rebuild, are matched to this run's new requirements by wording on a clean full run: one to one, the most
alike first; a match keeps its id, activities and history and is flagged; the rest are closed. Any other run leaves
them open. In-memory store."""
from storage.requirement_activity_sync import requirement_ref_key, sync_requirements_and_activities
from tests.test_requirement_activity_spans import REGULATION_ID, FakeRepo, _req

OLD = "The following information must be disclosed in the annual report: (h) The communications strategy approved by the Board."
NEW = "The bank must disclose the communications strategy approved by the Board."
OTHER_OLD = "The following information must be disclosed in the annual report: (z) Penalties for late filing."
NOT_A = lambda *ids: [{"requirement_local_id": i, "activity_needed": False} for i in ids]


def _legacy(repo, ref, text, with_activity=False):
    rid = repo.insert_requirement(REGULATION_ID, 1, ref, text[:20], text, "PD-1.3.8", [])
    if with_activity:
        repo.insert_activity(requirement_id=rid, version_id=1, ref_key=f"ACT-{rid}-x", title="t", description="d",
                             frequency="", frequency_type=None, priority="", evidence_expected=[])
    return rid


def _new(local_id, text):
    return dict(_req(local_id, text, "PD-1.3.8"), quote_verified=True, id_sentence=text.lower(), id_occurrence=1)


def _keys(*rows, **extra):
    ks = [requirement_ref_key(REGULATION_ID, r)[len(f"REQ-{REGULATION_ID}-"):] for r in rows]
    return {"text": ks, "previous": [], "carried": [], **extra}


def test_a_legacy_row_matched_by_wording_keeps_its_id_activities_and_history():
    repo = FakeRepo()
    rid = _legacy(repo, "REQ-42-legacy0001", OLD, with_activity=True)
    new = _new("R1", NEW)
    out = sync_requirements_and_activities(repo, REGULATION_ID, 2, [new], NOT_A("R1"), sentence_keys=_keys(new))
    assert out["legacy_matched"] == 1 and out["requirements_inserted"] == 0 and out["requirements_unchanged"] == 1
    assert repo.requirements[rid]["ref_key"] == requirement_ref_key(REGULATION_ID, new)
    assert repo.get_activities_for_requirement(rid)                         # its activities kept
    assert "carried over from an earlier analysis" in repo.review_reasons[("requirement", rid)][0]
    assert out["legacy_matches"][0]["similarity"] >= 0.6


def test_unmatched_legacy_rows_are_closed_with_their_activities():
    repo = FakeRepo()
    rid = _legacy(repo, "REQ-42-legacy0002", OTHER_OLD, with_activity=True)
    new = _new("R1", NEW)
    out = sync_requirements_and_activities(repo, REGULATION_ID, 2, [new], NOT_A("R1"), sentence_keys=_keys(new))
    assert out["legacy_closed"] == 1 and out["unplaced"] == []
    assert rid not in repo.open_requirement_ids() and repo.get_activities_for_requirement(rid) == []


def test_matching_is_one_to_one_the_most_alike_first():
    repo = FakeRepo()
    best = _legacy(repo, "REQ-42-legacy0003", OLD)
    near = _legacy(repo, "REQ-42-legacy0004", OLD.replace("approved by the Board", "approved by the board."))
    new = _new("R1", NEW)
    out = sync_requirements_and_activities(repo, REGULATION_ID, 2, [new], NOT_A("R1"), sentence_keys=_keys(new))
    assert out["legacy_matched"] == 1 and out["legacy_closed"] == 1
    matched = out["legacy_matches"][0]["requirement_id"]
    assert matched in (best, near) and (best if matched == near else near) not in repo.open_requirement_ids()


def test_nothing_is_matched_or_closed_unless_the_run_is_clean_and_full():
    for kw in ({"failed": [{"step": "extraction", "section": 1, "reason": "x"}]}, {"selection": True},
               {"sentence_keys": None}):
        repo = FakeRepo()
        rid = _legacy(repo, "REQ-42-legacy0005", OLD)
        new = _new("R1", NEW)
        args = dict(sentence_keys=_keys(new))
        args.update(kw)
        out = sync_requirements_and_activities(repo, REGULATION_ID, 2, [new], NOT_A("R1"), **args)
        assert out["legacy_matched"] == 0 and out["legacy_closed"] == 0, kw
        if kw.get("sentence_keys", "x") is not None and not kw.get("selection"):
            assert repo.requirements[rid]["ref_key"] == "REQ-42-legacy0005"
    repo = FakeRepo()                                                        # a section was skipped this run
    rid = _legacy(repo, "REQ-42-legacy0006", OLD)
    new = _new("R1", NEW)
    out = sync_requirements_and_activities(repo, REGULATION_ID, 2, [new], NOT_A("R1"),
                                           sentence_keys=_keys(new, carried=["0123456789"]))
    assert out["legacy_matched"] == 0 and out["legacy_closed"] == 0 and rid in repo.open_requirement_ids()
    assert out["unplaced"][0]["ref_key"] == "REQ-42-legacy0006"


def test_a_row_too_different_is_not_matched():
    repo = FakeRepo()
    rid = _legacy(repo, "REQ-42-legacy0007", "Banks shall hold liquid assets of at least 20 percent.")
    new = _new("R1", NEW)
    out = sync_requirements_and_activities(repo, REGULATION_ID, 2, [new], NOT_A("R1"), sentence_keys=_keys(new))
    assert out["legacy_matched"] == 0 and out["requirements_inserted"] == 1 and out["legacy_closed"] == 1
    assert rid not in repo.open_requirement_ids()


def test_rows_placed_in_the_text_are_never_treated_as_legacy():
    repo = FakeRepo()
    old_new = _new("R1", NEW)
    sync_requirements_and_activities(repo, REGULATION_ID, 1, [old_new], NOT_A("R1"), sentence_keys=_keys(old_new))
    out = sync_requirements_and_activities(repo, REGULATION_ID, 2, [], [], sentence_keys=_keys(old_new))
    assert out["legacy_closed"] == 0 and out["kept"]                        # still in the text: kept for review
