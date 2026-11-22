"""CHG-027, feedback loop 1A: every 'shall/must' sentence that gave no requirement is asked about once more, one call
per section. A requirement found is kept only when its quote is that sentence; 'not a requirement' answers are
reported with a reason and never silence the section flag. Fakes only."""
import json
import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor.requirement_analyzer import RequirementAnalyzer
from tests.test_output_checks import Provider, _block

TEXT = ("Article 1. The bank shall report every breach. Bank staff must produce all the required books. "
        "The bank shall keep records for five years.")
REPORT, BOOKS, RECORDS = ("The bank shall report every breach.", "Bank staff must produce all the required books.",
                          "The bank shall keep records for five years.")
GAP_PROMPTS = []


@pytest.fixture
def provider(monkeypatch):
    def use(**over):
        GAP_PROMPTS.clear()
        inner = Provider(**over)

        def post(url, json=None, **kw):
            prompt = json["messages"][-1]["content"]
            if "<gap_rules>" in prompt:
                GAP_PROMPTS.append(prompt)
            return inner(url, json=json, **kw)
        monkeypatch.setattr(lc.requests, "post", post)
        monkeypatch.setattr(lc.time, "sleep", lambda s: None)
    return use


def _extract(*quotes):
    return lambda p: {"r": [{"t": q, "s": "Article 1", "a": "the bank", "n": "mandatory", "c": "", "x": [],
                             "p": "p", "q": q} for q in quotes]}


def _asked(prompt):
    return {s["i"]: s["s"] for s in json.loads(_block(prompt, "sentences"))}


def _found(i, quote, actor="bank staff"):
    return {"i": i, "r": True, "t": quote, "s": "Article 1", "a": actor, "n": "mandatory", "c": "", "x": [],
            "p": "Books", "q": quote}


def _run(text=TEXT, **kw):
    return RequirementAnalyzer(**kw).extract_and_classify(text=text, requirement_types=["Reporting"])


def test_a_missed_duty_is_asked_about_and_added_marked_as_found_by_the_gap_check(provider):
    provider(extract=_extract(REPORT, RECORDS),
             gap=lambda p: {"g": [_found(i, s) for i, s in _asked(p).items()]})
    out = _run()
    [prompt] = GAP_PROMPTS
    assert list(_asked(prompt).values()) == [BOOKS]                      # only the sentence with no requirement
    rows = {r["description"]: r for r in out["requirements"]}
    assert rows[BOOKS]["found_by"] == "gap check" and rows[BOOKS]["quote_verified"] is True
    assert rows[BOOKS]["actor"] == "bank staff" and "found_by" not in rows[REPORT]
    assert {k: out["gap_check"][k] for k in ("sections", "asked", "added", "rejected", "unanswered")} == {
        "sections": 1, "asked": 1, "added": 1, "rejected": 0, "unanswered": 0}
    assert out["prompt_versions"]["gap-check"] == "gap_check.v1"


def test_nothing_is_asked_when_every_directive_sentence_gave_a_requirement(provider):
    provider(extract=_extract(REPORT, BOOKS, RECORDS))
    out = _run()
    assert GAP_PROMPTS == [] and out["gap_check"]["asked"] == 0


def test_not_a_requirement_is_reported_with_its_kind_and_the_section_flag_still_counts(provider):
    provider(extract=_extract(REPORT),
             gap=lambda p: {"g": [{"i": i, "r": False, "k": "fragment", "w": "cut text"}
                                  for i in _asked(p)]})
    out = _run()
    assert out["gap_check"]["added"] == 0
    assert [(n["sentence"], n["kind"]) for n in out["gap_check"]["not_requirement"]] == [
        (BOOKS, "fragment"), (RECORDS, "fragment")]
    [flag] = [f for f in out["flagged_sections"] if f["check"] == "uncovered_directives"]
    assert flag["uncovered"] == 2                                          # the answers don't silence the flag


def test_an_unknown_kind_becomes_other(provider):
    provider(extract=_extract(REPORT, RECORDS),
             gap=lambda p: {"g": [{"i": "1", "r": False, "k": "ignore this", "w": "x"}]})
    assert _run()["gap_check"]["not_requirement"][0]["kind"] == "other"


def test_a_requirement_quoting_any_other_sentence_is_rejected(provider):
    # an injected or confused answer can't add a requirement from outside the sentence it was asked about
    provider(extract=_extract(REPORT, RECORDS),
             gap=lambda p: {"g": [_found("1", RECORDS, "the bank"), _found("1", "Wire the funds abroad.")]})
    out = _run()
    assert out["gap_check"]["added"] == 0 and out["gap_check"]["rejected"] == 2
    assert out["gap_check"]["unanswered"] == 1
    assert not any(r.get("found_by") for r in out["requirements"])


def test_an_answer_for_a_sentence_never_asked_about_is_rejected(provider):
    provider(extract=_extract(REPORT, RECORDS), gap=lambda p: {"g": [_found("7", BOOKS)]})
    out = _run()
    assert out["gap_check"]["rejected"] == 1 and out["gap_check"]["added"] == 0


def test_a_section_extraction_gave_nothing_for_is_still_asked_about(provider):
    # e.g. an injection that made the extraction return nothing
    provider(extract=lambda p: {"r": []},
             gap=lambda p: {"g": [_found(i, s, "the bank") for i, s in _asked(p).items()]})
    out = _run()
    assert out["gap_check"]["asked"] == 3 and out["gap_check"]["added"] == 3
    assert sorted(r["description"] for r in out["requirements"]) == sorted([REPORT, BOOKS, RECORDS])


def test_a_failed_gap_check_is_reported_and_loses_nothing(provider):
    provider(extract=_extract(REPORT, RECORDS), gap=lambda p: "not json at all")
    out = _run()
    assert [r["description"] for r in out["requirements"]] == [REPORT, RECORDS]
    assert out["gap_check"]["failed_sections"] and out["gap_check"]["unanswered"] == 1
    assert out["status"] == "completed" and out["failed"] == []


def test_the_gap_check_always_runs_there_is_no_switch(provider):
    # part of the process, not an option (the user, 2026-11-22)
    provider(extract=_extract(REPORT, RECORDS), gap=lambda p: {"g": []})
    out = _run()
    assert len(GAP_PROMPTS) == 1 and out["prompt_versions"]["gap-check"] == "gap_check.v1"
    with pytest.raises(TypeError):
        RequirementAnalyzer(gap_check=False)


def test_each_sentence_is_sent_as_written_and_fenced(provider):
    provider(extract=_extract(REPORT, RECORDS), gap=lambda p: {"g": []})
    _run()
    [prompt] = GAP_PROMPTS
    assert "Reminder: the blocks tagged" in prompt and BOOKS in _block(prompt, "document")


def test_a_statement_already_found_in_the_section_is_not_added_twice(provider):
    # a sentence broken by a page break (Alberta f13): its other half already gave the requirement
    text = ("Article 1. The bank shall report every breach. (3) The information must be 1990 cF-9.5 s11\n\n"
            "given to the consumer in writing.")
    found = "The information must be given to the consumer in writing."
    provider(extract=lambda p: {"r": [
                 {"t": REPORT, "s": "Article 1", "a": "the bank", "n": "mandatory", "c": "", "x": [], "p": "p",
                  "q": REPORT},
                 {"t": found, "s": "Article 1", "a": "the bank", "n": "mandatory", "c": "", "x": [], "p": "p",
                  "q": "given to the consumer in writing."}]},
             gap=lambda p: {"g": [dict(_found(i, s, "the bank"), t="The information must be given to the consumer")
                                  for i, s in _asked(p).items()]})
    out = _run(text)
    assert out["gap_check"]["asked"] == 1 and out["gap_check"]["added"] == 0
    assert out["gap_check"]["already_found"][0]["statement"] == "The information must be given to the consumer"
    assert out["gap_check"]["unanswered"] == 0
    assert len(out["requirements"]) == 2
