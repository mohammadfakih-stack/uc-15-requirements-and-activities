"""CHG-012: a failure is reported in failed[] with the run's status, never read as
"nothing found", and a failed extraction retires nothing. Fakes only: the real LLM
client runs against a fake HTTP provider; the database is an in-memory fake."""
import json
import os
import re

import pytest
import requests

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import analysis
from processor.requirement_analyzer import RequirementAnalyzer
from storage.requirement_activity_sync import sync_requirements_and_activities
from tests.test_requirement_activity_spans import FakeRepo, REGULATION_ID, _req

ART1 = "Article 1. The bank shall report every suspicious transaction within three days."
ART2 = ("Article 2. The bank shall keep a record of every customer it identifies. "
        + " ".join(f"Plain sentence number {n} adds nothing new here." for n in range(8)) + " "
        + "The bank shall notify the authority of every SENTINEL breach. "
        + " ".join(f"Filler sentence number {n} describes the SENTINEL record in more detail."
                   for n in range(34)))
TEXT = ART1 + "\n\n" + ART2
SENTENCES = {"report": ART1.split(". ", 1)[1],
             "record": "The bank shall keep a record of every customer it identifies.",
             "notify": "The bank shall notify the authority of every SENTINEL breach."}


def _block(prompt, name):
    """The text inside the prompt's <name...> block (fixed or fenced tag)."""
    m = re.search(rf"<{name}[^>]*>\n(.*?)\n</{name}", prompt, re.S)
    return m.group(1) if m else ""


class Provider:
    """Answers each step at the HTTP level. `fail` maps a step to how it fails:
    "length" (reply cut off), "garbage" (unreadable), "timeout", for every call
    of that step whose text matches `where` (default: all)."""

    def __init__(self, fail=None, where=None):
        self.fail, self.where = fail or {}, where

    def __call__(self, url, json=None, timeout=None, **kw):
        prompt = json["messages"][-1]["content"]
        step = ("extract" if "<extraction_rules>" in prompt else
                "classify" if "<classification_rules>" in prompt else
                "activity" if "<decision_rules>" in prompt else
                "dupcheck" if "<candidate_pairs" in prompt else "quote")
        how = self.fail.get(step)
        if how and (self.where is None or self.where in prompt):
            if how == "timeout":
                raise requests.exceptions.Timeout("read timed out")
            if how == "length":
                return _reply(json, '{"r":[', "length")
            return _reply(json, "this is not json", "stop")
        return _reply(json, _dumps(self.answer(step, prompt)), "stop")

    def answer(self, step, prompt):
        if step == "extract":
            doc = _block(prompt, "document")
            return {"r": [{"t": q, "s": "Article 1" if k == "report" else "Article 2",
                           "a": "the bank", "n": "mandatory", "c": "", "x": [], "p": "p", "q": q}
                          for k, q in SENTENCES.items() if q in doc]}
        if step == "classify":
            ids = [s["i"] for s in _loads(_block(prompt, "statements"))]
            return {"r": [{"i": i, "y": "Reporting", "h": "h", "d": "OBL", "w": ""} for i in ids]}
        if step == "activity":
            ids = [s["i"] for s in _loads(_block(prompt, "requirements"))]
            return {"a": [{"i": i, "n": False, "w": "none"} for i in ids]}
        return {"d": [], "q": []}


_dumps, _loads = json.dumps, json.loads


class _Response:
    status_code, text = 200, ""

    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


def _reply(request, content, finish):
    return _Response({"model": request["model"], "provider": "P",
                      "choices": [{"finish_reason": finish, "message": {"content": content}}],
                      "usage": {"prompt_tokens": 1, "completion_tokens": 1}})


@pytest.fixture
def provider(monkeypatch):
    def use(**kw):
        monkeypatch.setattr(lc.requests, "post", Provider(**kw))
        monkeypatch.setattr(lc.time, "sleep", lambda s: None)
    use()
    return use


def _analyze_requirements():
    return RequirementAnalyzer().extract_and_classify(text=TEXT, requirement_types=["Reporting"])


# -------------------------------------------------------------- the analyzers --

def test_a_clean_run_is_completed_with_nothing_failed(provider):
    out = analysis.analyze([{"source_document": "main_body", "text": TEXT}], ["Reporting"])
    assert out["status"] == "completed" and out["failed"] == []
    assert len(out["requirements"]) == 3


def test_an_unreadable_extraction_reply_is_a_failure_not_nothing_found(provider):
    provider(fail={"extract": "garbage"})
    out = _analyze_requirements()
    assert out["requirements"] == [] and out["status"] == "completed_with_errors"
    assert out["failed"] == [{"section": 0, "reference": "Article 1, Article 2",
                              "document": "main_body", "step": "extraction",
                              "reason": "unreadable reply", "attempts": 1}]


def test_a_piece_still_too_long_after_three_splits_names_its_article(provider):
    provider(fail={"extract": "length"}, where="SENTINEL")
    out = _analyze_requirements()
    lost = [f for f in out["failed"] if f["step"] == "extraction"]
    assert lost and all(f["reason"] == "reply too long after 3 splits" and f["attempts"] == 4
                        and f["reference"] == "Article 2" for f in lost)
    assert [r["description"] for r in out["requirements"]] == [SENTENCES["report"],
                                                               SENTENCES["record"]]


def test_a_timeout_reports_the_clients_tries(provider):
    provider(fail={"extract": "timeout"})
    out = _analyze_requirements()
    (f,) = out["failed"]
    assert (f["reason"], f["attempts"]) == ("timed out after 3 tries", 3)


def test_failed_classification_lists_each_requirement(provider):
    provider(fail={"classify": "timeout"})
    out = _analyze_requirements()
    assert sorted((f["step"], f["reference"], f["reason"]) for f in out["failed"]) == [
        ("classification", "Article 1", "timed out after 3 tries"),
        ("classification", "Article 2", "timed out after 3 tries"),
        ("classification", "Article 2", "timed out after 3 tries")]
    assert {f["requirement"] for f in out["failed"]} == {"R0001", "R0002", "R0003"}


def test_a_partial_duplicate_check_is_listed(provider, monkeypatch):
    provider(fail={"dupcheck": "garbage"})
    monkeypatch.setattr(RequirementAnalyzer, "_candidate_dup_pairs",
                        lambda self, rows: ([("R0001", "R0002")], "all_pairs"))
    out = _analyze_requirements()
    assert out["duplicate_check"]["status"] == "skipped"
    assert out["failed"] == [{"section": None, "reference": "", "document": "",
                              "step": "duplicate_check", "attempts": 1,
                              "reason": "unreadable reply: 1 of 1 pair(s) not judged"}]


def test_failed_activity_design_is_listed_per_requirement(provider):
    provider(fail={"activity": "garbage"})
    out = analysis.analyze([{"source_document": "main_body", "text": TEXT}], ["Reporting"])
    assert out["status"] == "completed_with_errors"
    assert sorted((f["step"], f["requirement"], f["reason"]) for f in out["failed"]) == [
        ("activity_design", "R0001", "unreadable reply"),
        ("activity_design", "R0002", "unreadable reply"),
        ("activity_design", "R0003", "unreadable reply")]


def test_the_language_reask_reports_the_failures_of_the_answer_kept():
    ra = RequirementAnalyzer()
    arabic = "يجب على البنك أن يبلغ الهيئة عن كل عملية مشبوهة خلال ثلاثة أيام من اكتشافها"
    chunk = ART2

    def complete(step, prompt, **kw):
        doc = _block(prompt, "document")
        if "previous answer" not in prompt:                  # first ask: wrong language
            return _dumps({"r": [{"t": arabic, "q": arabic}]})
        if doc == chunk:                                     # the re-ask is cut off
            raise lc.TruncatedResponseError("cut")
        if doc.startswith("[Continuing"):                    # and its second half unreadable
            return "not json"
        return _dumps({"r": [{"t": SENTENCES["record"], "q": SENTENCES["record"]}]})

    ra.llm.complete = complete
    reqs, lost = ra._extract_section(chunk, "en", "", "", "", "")
    assert [r["t"] for r in reqs] == [SENTENCES["record"]]
    assert [(reason, tries) for *_, reason, tries in lost] == [("unreadable reply", 2)]


def test_empty_input_is_refused():
    with pytest.raises(ValueError, match="no regulation text"):
        RequirementAnalyzer().extract_and_classify(text="  \n ", requirement_types=["Reporting"])


# ------------------------------------------------------------- the save step --

OK = {"activity_needed": False, "why_not": "informational"}
EXTRACTION_FAILED = [{"section": 1, "reference": "Article 9", "document": "main_body",
                      "step": "extraction", "reason": "reply too long after 3 splits",
                      "attempts": 4}]


def _acts(*ids):
    return [{"requirement_local_id": i, **OK} for i in ids]


def test_a_failed_extraction_retires_nothing_but_still_adds_new_ones():
    repo = FakeRepo()
    sync_requirements_and_activities(repo, REGULATION_ID, "V1",
                                     [_req("R1", "one"), _req("R2", "two")], _acts("R1", "R2"))
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V2", [_req("R1", "three")],
                                           _acts("R1"), failed=EXTRACTION_FAILED)
    assert out["requirements_superseded"] == 0 and out["requirements_inserted"] == 1
    assert out["retirement_skipped"] is True and out["requirements_not_retired"] == 2
    assert len(repo.open_requirement_ids()) == 3


@pytest.mark.parametrize("failed", [None, [], [{**EXTRACTION_FAILED[0], "step": "classification"}]])
def test_without_an_extraction_failure_retiring_works_as_before(failed):
    repo = FakeRepo()
    sync_requirements_and_activities(repo, REGULATION_ID, "V1",
                                     [_req("R1", "one"), _req("R2", "two")], _acts("R1", "R2"))
    out = sync_requirements_and_activities(repo, REGULATION_ID, "V2", [_req("R1", "one")],
                                           _acts("R1"), failed=failed)
    assert out["requirements_superseded"] == 1 and out["requirements_unchanged"] == 1
    assert out["retirement_skipped"] is False and out["requirements_not_retired"] == 0


class RepoStorage:
    """A storage layer whose save is the real save step on an in-memory database."""

    def __init__(self):
        self.repo = FakeRepo()

    def saved_model(self):
        return None

    def requirement_types(self):
        return ["Reporting"]

    def open_requirement_keys(self, regulation_id):
        return set(self.repo.get_current_requirements(regulation_id))

    def usage_recorder(self, step, regulation_id, version_id):
        return lambda u: None

    def save(self, regulation_id, version_id, requirements, activities, failed=None,
             sentence_keys=None, selection=False, flagged_sections=None,
             sentences_without_requirement=None):
        return sync_requirements_and_activities(self.repo, regulation_id, version_id,
                                                requirements, activities, failed=failed,
                                                sentence_keys=sentence_keys, selection=selection)


def test_the_2026_11_05_case_a_dropped_piece_no_longer_retires_its_requirements(provider):
    """e2e 2026-11-05: a piece of Article 9 kept truncating and was dropped, and its
    stored obligations were retired. Now the piece is listed and nothing is retired."""
    st, docs = RepoStorage(), [{"source_document": "main_body", "text": TEXT}]
    first = analysis.analyze(docs, ["Reporting"], storage=st, regulation_id=REGULATION_ID,
                             version_id="V1")
    assert first["save"]["requirements_inserted"] == 3

    provider(fail={"extract": "length"}, where="SENTINEL")
    second = analysis.analyze(docs, ["Reporting"], storage=st, regulation_id=REGULATION_ID,
                              version_id="V2")
    assert second["status"] == "completed_with_errors"
    assert {f["reference"] for f in second["failed"]} == {"Article 2"}
    assert second["save"]["requirements_superseded"] == 0
    assert second["save"]["retirement_skipped"] is True
    # Its sentence is still in the text, so it is kept for review (CHG-019) before the
    # extraction-failure rule is even needed.
    assert second["save"]["requirements_not_retired"] == 0
    assert [k["reason"] for k in second["save"]["kept"]] == [
        "not found again, but its sentence is still in the text"]
    assert len(st.repo.open_requirement_ids()) == 3
