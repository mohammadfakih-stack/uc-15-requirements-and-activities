"""CHG-030 / CHG-035 element 7 (a prototype): client corrections stored and reapplied. A received correction changes
only its client's returned results, never the shared register; one accepted as general changes the register on the
next run, through each kind; a rejected one changes nothing; a finding whose requirement isn't in this run is reported,
not lost; comments never reach a prompt or the register. In-memory store, fake model."""
import json
import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import analysis
from processor import feedback as fb
from storage.mssql_storage import MSSQLStorage
from tests.test_feedback import _needed
from tests.test_output_checks import Provider, _block
from tests.test_requirement_activity_spans import FakeRepo

TEXT = ("Article 1. The bank shall report every breach. Bank staff must produce all the required books. "
        "The bank shall keep records for five years.")
REPORT, BOOKS, RECORDS = ("The bank shall report every breach.", "Bank staff must produce all the required books.",
                          "The bank shall keep records for five years.")
TYPES = ["Reporting", "Data Retention", "Governance"]
REG = 7
PROMPTS = []


@pytest.fixture
def provider(monkeypatch):
    PROMPTS.clear()
    inner = Provider(extract=lambda p: {"r": [{"t": q, "s": "Article 1", "a": "the bank", "n": "mandatory", "c": "",
                                               "x": [], "p": "p", "q": q} for q in (REPORT, RECORDS)]},
                     gap=lambda p: {"g": []}, activity=_needed)

    def post(url, json=None, **kw):
        PROMPTS.append(json["messages"][-1]["content"])
        return inner(url, json=json, **kw)
    monkeypatch.setattr(lc.requests, "post", post)
    monkeypatch.setattr(lc.time, "sleep", lambda s: None)


class Store(MSSQLStorage):
    """MSSQLStorage's feedback and save code on the in-memory database."""

    def __init__(self):
        super().__init__(FakeRepo())

    def ready(self):
        pass

    def saved_model(self):
        return None

    def requirement_types(self):
        return TYPES

    def usage_recorder(self, *a):
        return lambda u: None


def _run(store, version=1, **kw):
    return analysis.analyze([{"source_document": "main_body", "text": TEXT}], TYPES, storage=store,
                            regulation_id=REG, version_id=version, **kw)


def _row(result, text):
    return next(r for r in result["requirements"] if r["description"] == text)


def _stored(store, text):
    return next(r for r in store.repo.requirements.values() if r["description"] == text)


def test_a_clients_label_is_normalised_so_spelling_variants_are_one_client():
    assert fb.client_key("Bank A") == fb.client_key(" bank-a ") == fb.client_key("BANK_A") == "bank a"
    assert fb.client_key("Bank B") != fb.client_key("Bank A")


def test_a_received_correction_changes_only_that_clients_result_never_the_register(provider):
    store = Store()
    first = _run(store)
    key = _row(first, REPORT)["sentence_key"]
    out = _run(store, 2, feedback=[{"kind": "wrong_label", "requirement": key, "value": {"disposition": "INFO"},
                                    "comment": "COMMENT-MARKER a heading"}], client="Bank A", person="ana")
    assert _row(out, REPORT)["disposition"] == "INFO"                       # the client's view
    assert _stored(store, REPORT)["disposition"] == "OBL"                    # the shared register: untouched
    assert out["feedback"]["saved"] is True and out["feedback"]["stored_ids"] == [1]
    assert store.repo.feedback[0]["client"] == "bank a" and store.repo.feedback[0]["status"] == "received"
    assert not any("COMMENT-MARKER" in p for p in PROMPTS)
    assert not any("COMMENT-MARKER" in json.dumps(r, default=str) for r in store.repo.requirements.values())


def test_it_is_reapplied_on_every_later_run_for_that_client_only(provider):
    store = Store()
    key = _row(_run(store), REPORT)["sentence_key"]
    _run(store, 2, feedback=[{"kind": "wrong_label", "requirement": key, "value": {"disposition": "INFO"}}],
         client="Bank A", person="ana")
    again = _run(store, 3, client="bank-a")                                 # no feedback= this time
    assert _row(again, REPORT)["disposition"] == "INFO"
    assert again["feedback"]["applied"][0]["index"] == "stored:1"
    other = _run(store, 4, client="Bank B")
    assert _row(other, REPORT)["disposition"] == "OBL" and "feedback" not in other


def test_accepted_as_general_a_label_correction_reaches_the_register(provider):
    store = Store()
    key = _row(_run(store), REPORT)["sentence_key"]
    _run(store, 2, feedback=[{"kind": "wrong_label", "requirement": key, "value": {"disposition": "INFO"}}],
         client="Bank A", person="ana")
    assert store.review_feedback(1, "accepted", "lead", scope="general")
    out = _run(store, 3)                                                    # any run, no client
    assert _stored(store, REPORT)["disposition"] == "INFO" and store.repo.label_updates
    assert out["feedback_general"]["applied"][0]["status"] == "accepted"
    assert out["save"]["corrections_applied"] == 1


def test_accepted_as_general_a_missed_duty_is_added_with_its_activity(provider):
    store = Store()
    _run(store)
    _run(store, 2, feedback=[{"kind": "missed", "value": {"quote": BOOKS, "disposition": "OBL",
                                                         "requirement_type": "Reporting"}}],
         client="Bank A", person="ana")
    store.review_feedback(1, "accepted", "lead", scope="general")
    PROMPTS.clear()
    _run(store, 3)
    assert _stored(store, BOOKS)["found_by"] == "client feedback"
    sent = [s["t"] for p in PROMPTS if "<decision_rules>" in p for s in json.loads(_block(p, "requirements"))]
    assert BOOKS in sent                                                    # its activity was designed


def test_accepted_as_general_not_a_requirement_removes_the_stored_rows_activities(provider):
    store = Store()
    key = _row(_run(store), REPORT)["sentence_key"]
    rid = next(i for i, r in store.repo.requirements.items() if r["description"] == REPORT)
    assert store.repo.get_activities_for_requirement(rid)
    _run(store, 2, feedback=[{"kind": "not_a_requirement", "requirement": key}], client="Bank A", person="ana")
    store.review_feedback(1, "accepted", "lead", scope="general")
    _run(store, 3)
    assert store.repo.get_activities_for_requirement(rid) == []
    assert "accepted client correction: not a requirement" in store.repo.review_reasons[("requirement", rid)]


def test_accepted_as_general_a_corrected_quote_keeps_the_rows_id(provider):
    # the row's quote moves to another sentence: its key changes, the stored row takes it (same id, history kept)
    store = Store()
    first = _run(store)
    rid = next(i for i, r in store.repo.requirements.items() if r["description"] == RECORDS)
    old_key = store.repo.requirements[rid]["ref_key"]
    _run(store, 2, feedback=[{"kind": "bad_quote", "requirement": _row(first, RECORDS)["sentence_key"],
                              "value": {"quote": BOOKS}}], client="Bank A", person="ana")
    assert store.repo.requirements[rid]["ref_key"] == old_key            # received: the register untouched
    store.review_feedback(1, "accepted", "lead", scope="general")
    out = _run(store, 3)
    assert out["save"]["requirements_rekeyed"] == 1
    assert store.repo.requirements[rid]["ref_key"] != old_key and store.repo.requirements[rid]["ref_key"] == (
        "REQ-7-" + _row(out, RECORDS)["sentence_key"])
    assert len([r for r in store.repo.requirements.values() if r["description"] == RECORDS]) == 1


def test_a_rejected_correction_changes_nothing(provider):
    store = Store()
    key = _row(_run(store), REPORT)["sentence_key"]
    _run(store, 2, feedback=[{"kind": "wrong_label", "requirement": key, "value": {"disposition": "INFO"}}],
         client="Bank A", person="ana")
    store.review_feedback(1, "rejected", "lead")
    out = _run(store, 3, client="Bank A")
    assert _row(out, REPORT)["disposition"] == "OBL" and _stored(store, REPORT)["disposition"] == "OBL"


def test_a_finding_whose_requirement_isnt_in_this_run_is_reported_not_lost(provider):
    store = Store()
    _run(store)
    store.repo.insert_feedback(REG, "REQ-7-0123456789", "bank a", "ana", "not_a_requirement", "{}", None)
    out = _run(store, 2, client="Bank A")
    assert out["feedback"]["not_applied"][0]["reason"] == "no requirement with that key in this result"
    assert store.repo.feedback[0]["status"] == "received"                  # still stored


def test_record_feedback_with_storage_on_stores_and_needs_the_regulation(provider, monkeypatch):
    import uc15
    store = Store()
    result = _run(store)
    monkeypatch.setattr(uc15, "open_storage", lambda: store)
    with pytest.raises(ValueError, match="regulation_id"):
        uc15.record_feedback([], result=result, client="Bank A", person="ana")
    out = uc15.record_feedback([{"kind": "not_a_requirement", "requirement": _row(result, REPORT)["sentence_key"]}],
                               result=result, client="Bank A", person="ana", regulation_id=REG)
    assert out["feedback"]["saved"] is True and out["feedback"]["stored_ids"] == [1]
    assert uc15.review_feedback(1, "accepted", "lead", scope="general") is True
    with pytest.raises(ValueError):
        uc15.review_feedback(1, "maybe", "lead")
