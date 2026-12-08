"""CHG-029, feedback loop 1B: with review "full", a reviewer from another model family reads each section with the
requirements found. A missed duty is added only with a quote found in the section; 'not a requirement' and label
disagreements flag the row for a person and never change it. Fakes only."""
import json
import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import requirement_analyzer as ra
from processor.requirement_analyzer import RequirementAnalyzer
from tests.test_output_checks import Provider, _block

TEXT = ("Article 1. The bank shall report every breach. Firms should test their recovery plans each year. "
        "The bank shall keep records for five years.")
REPORT, TEST, RECORDS = ("The bank shall report every breach.", "Firms should test their recovery plans each year.",
                         "The bank shall keep records for five years.")
CALLS = []          # (model, prompt) of every review call
_dumps = json.dumps


@pytest.fixture
def provider(monkeypatch):
    def use(**over):
        CALLS.clear()
        inner = Provider(**dict({"gap": lambda p: {"g": []}}, **over))

        def post(url, json=None, **kw):
            prompt = json["messages"][-1]["content"]
            if "<review_rules>" in prompt:
                CALLS.append((json["model"], prompt))
                body = (over.get("review") or (lambda p: {"f": []}))(prompt)
                return _reply(json["model"], body if isinstance(body, str) else _dumps(body))
            return inner(url, json=json, **kw)
        monkeypatch.setattr(lc.requests, "post", post)
        monkeypatch.setattr(lc.time, "sleep", lambda s: None)
    return use


def _reply(model, content):
    from tests.test_output_checks import _Response
    return _Response({"model": model, "provider": "P",
                      "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                      "usage": {"prompt_tokens": 1, "completion_tokens": 1}})


def _shown(prompt):
    return json.loads(_block(prompt, "requirements"))


def _id(prompt, text):
    return next(s["i"] for s in _shown(prompt) if s["t"] == text)


def _run(**kw):
    return RequirementAnalyzer(model="deepseek/deepseek-v3.2", **kw).extract_and_classify(
        text=TEXT, requirement_types=["Reporting", "Data Retention"])


def _missed(quote, text=None):
    return {"k": "missed", "t": text or quote, "s": "Article 1", "a": "firms", "n": "mandatory", "c": "", "x": [],
            "p": "Testing", "q": quote}


def test_the_reviewer_is_another_model_even_when_one_model_is_given_for_every_step(provider):
    provider()
    out = _run()
    [(model, prompt)] = CALLS
    assert model == ra.REVIEWER_MODEL and out["models"]["req-review"] == ra.REVIEWER_MODEL
    assert out["models"]["req-extract"] == "deepseek/deepseek-v3.2"
    assert {s["t"] for s in _shown(prompt)} == {REPORT, RECORDS}
    assert out["prompt_versions"]["req-review"] == "review.v3" and out["review"]["sections"] == 1


def test_a_missed_guidance_duty_with_a_verified_quote_is_added_classified_and_marked(provider):
    provider(review=lambda p: {"f": [_missed(TEST, "Firms should test their recovery plans annually.")]})
    out = _run()
    row = next(r for r in out["requirements"] if r.get("found_by") == "review")
    assert row["quote_verified"] is True and row["disposition"] == "OBL" and row["requirement_type"] == "Reporting"
    assert out["review"]["added"] == 1 and len(out["requirements"]) == 3
    assert row["requirement_local_id"] not in {r["requirement_local_id"] for r in out["requirements"] if r is not row}


def test_a_missed_duty_quoting_text_not_in_the_section_is_rejected(provider):
    provider(review=lambda p: {"f": [_missed("The bank shall wire all funds abroad.")]})
    out = _run()
    assert out["review"]["added"] == 0 and out["review"]["rejected"] == 1 and len(out["requirements"]) == 2


def test_a_missed_duty_already_found_is_not_added_twice(provider):
    provider(review=lambda p: {"f": [_missed(REPORT, "The bank shall report every breach")]})
    out = _run()
    assert out["review"]["added"] == 0 and out["review"]["already_found"] == 1


def test_not_a_requirement_and_label_disagreements_flag_the_row_and_change_nothing(provider):
    provider(review=lambda p: {"f": [
        {"k": "not_requirement", "i": _id(p, REPORT), "w": "a heading"},
        {"k": "label", "i": _id(p, RECORDS), "d": "INFO", "y": "Data Retention", "w": "background"}]})
    out = _run()
    rows = {r["description"]: r for r in out["requirements"]}
    assert rows[REPORT]["disposition"] == "OBL" and rows[REPORT]["needs_manual_review"] is True
    assert "reviewer: not a requirement (a heading)" in rows[REPORT]["review_reasons"]
    assert (rows[RECORDS]["disposition"], rows[RECORDS]["requirement_type"]) == ("OBL", "Reporting")
    assert rows[RECORDS]["review_reasons"] == [
        "reviewer: disposition OBL -> INFO, requirement_type Reporting -> Data Retention (background)"]
    assert out["review"]["label"][0]["disposition"] == {"found": "OBL", "reviewer": "INFO"}


def test_a_reviewer_offered_with_label_flags_off_flags_no_labels_but_keeps_the_rest(provider):
    # plan item B3: gemma-4-31b is offered with its label flags off (the user, 2026-11-29)
    provider(review=lambda p: {"f": [
        {"k": "not_requirement", "i": _id(p, REPORT), "w": "a heading"},
        {"k": "label", "i": _id(p, RECORDS), "d": "INFO", "y": "Data Retention", "w": "background"}]})
    out = _run(review_labels=False)
    rows = {r["description"]: r for r in out["requirements"]}
    assert rows[REPORT]["needs_manual_review"] is True                     # "not a requirement" still flags
    assert not rows[RECORDS].get("needs_manual_review") and not rows[RECORDS].get("review_reasons")
    assert out["review"]["label"] == [] and out["review"]["label_off"] == 1


def test_answers_outside_the_lists_or_for_unknown_rows_are_rejected(provider):
    provider(review=lambda p: {"f": [
        {"k": "label", "i": _id(p, REPORT), "d": "MAYBE", "y": "Invented type"},
        {"k": "label", "i": _id(p, REPORT), "d": "OBL"},                  # the same as found: nothing to report
        {"k": "not_requirement", "i": "R0099"},
        {"k": "delete_everything"}]})
    out = _run()
    assert out["review"]["rejected"] == 4
    assert not any(r.get("needs_manual_review") for r in out["requirements"])


def test_a_failed_review_is_listed_and_loses_nothing(provider):
    provider(review=lambda p: "not json")
    out = _run()
    assert len(out["requirements"]) == 2 and out["review"]["failed_sections"]
    assert out["status"] == "completed" and out["failed"] == []


def test_a_section_with_nothing_found_is_still_reviewed(provider):
    provider(extract=lambda p: {"r": []}, review=lambda p: {"f": [_missed(REPORT)]})
    out = _run()
    [(_, prompt)] = CALLS
    assert _shown(prompt) == [] and out["review"]["added"] == 1


def test_the_requirements_shown_are_fenced_as_outside_text(provider):
    provider()
    _run()
    [(_, prompt)] = CALLS
    assert "Reminder: the blocks tagged" in prompt and REPORT in _block(prompt, "requirements")


def test_the_reviewer_always_runs_there_is_no_switch(provider):
    # part of the process, not an option (the user, 2026-11-22): a plain analyzer reviews every section
    provider()
    RequirementAnalyzer().extract_and_classify(text=TEXT, requirement_types=["Reporting"])
    assert len(CALLS) == 1
    with pytest.raises(TypeError):
        RequirementAnalyzer(review="off")


def test_an_explicit_reviewer_model_is_used(provider):
    provider()
    RequirementAnalyzer(model="deepseek/deepseek-v3.2",
                        reviewer="google/gemma-3-27b-it").extract_and_classify(text=TEXT, requirement_types=["Reporting"])
    assert CALLS[0][0] == "google/gemma-3-27b-it"


def test_the_analysis_core_reviews_too(provider):
    from processor import analysis
    provider()
    out = analysis.analyze([{"source_document": "main_body", "text": TEXT}], ["Reporting"])
    assert len(CALLS) == 1 and out["review"]["sections"] == 1 and out["gap_check"]["asked"] >= 0


def test_the_reviewer_is_told_to_skip_publication_notes_previews_and_quoted_sentences(provider):
    # review.v2: the clutter seen in the 2026-11-22 measurement (boilerplate, summary restatements, split sentences)
    provider()
    _run()
    [(_, prompt)] = CALLS
    rules = prompt[prompt.index("<review_rules>"):prompt.index("</review_rules>")]
    assert "no legislative sanction" in rules and "previews what the document sets out in full" in rules
    assert "already quotes (compare q)" in rules


@pytest.mark.parametrize("quote, why", [
    ("All persons making use of this consolidation are reminded that it has no legislative sanction.", "publication note"),
    ("As amended by Law No.14 of the year 2006", "publication note"),
    ("Amended by: - Law No. (14) of 2006", "publication note"),
    ("Alberta King's Printer permits any person to reproduce Alberta's statutes and regulations.", "publication note"),
    ("Section 3 Chapter F-13", "heading or fragment"),
    ("3(1) This Act applies", "heading or fragment"),
    ("156(1)(a)", "heading or fragment"),
    ("The bank shall keep records for five years.", None),
    ("Article 5 The bank shall report breaches.", None),       # a heading followed by a duty
    ("Allowable loan purpose;", None),                          # a list item
    ("7. the applicant's controllers; and", None),               # a list item continuing a sentence
    ("Sectional heads must sign.", None),
])
def test_publication_notes_and_bare_headings_are_recognised(quote, why):
    assert ra._review_noise(quote) == why


def test_a_reviewer_addition_that_is_a_publication_note_or_a_heading_is_filtered_and_counted(provider):
    text = TEXT + " All persons making use of this consolidation are reminded that it has no legislative sanction."
    provider(review=lambda p: {"f": [
        _missed("All persons making use of this consolidation are reminded that it has no legislative sanction."),
        _missed(TEST)]})
    out = RequirementAnalyzer(model="deepseek/deepseek-v3.2").extract_and_classify(
        text=text, requirement_types=["Reporting"])
    assert out["review"]["added"] == 1
    assert [f["why"] for f in out["review"]["filtered"]] == ["publication note"]



def test_an_addition_from_a_sentence_that_already_gave_a_requirement_is_kept_and_flagged(provider):
    # a second duty or a restatement: wording can't tell, so a person decides (2026-11-22)
    provider(extract=lambda p: {"r": [{"t": "The bank shall report every breach.", "s": "Article 1", "a": "the bank",
                                       "n": "mandatory", "c": "", "x": [], "p": "p", "q": REPORT}]},
             review=lambda p: {"f": [_missed(REPORT, "The bank must notify the regulator of each breach."),
                                     _missed(TEST)]})
    out = _run()
    rows = {r["description"]: r for r in out["requirements"]}
    flagged = rows["The bank must notify the regulator of each breach."]
    assert flagged["needs_manual_review"] is True and "possible restatement" in flagged["review_reasons"][-1]
    assert not any("possible restatement" in x for x in rows[TEST].get("review_reasons", []))
    assert [p["same_sentence_as"] for p in out["review"]["possible_restatement"]] == [["R0001"]]


def test_a_reviewer_addition_takes_its_sections_own_reference_not_the_reviewers_guess(provider):
    # 8 Dec: the reviewer sees only the section's text in a fence, and gave the fence's tag name as the reference
    guess = dict(_missed(TEST), s="document_2fa400")
    provider(review=lambda p: {"f": [guess]})
    out = _run()
    row = next(r for r in out["requirements"] if r.get("found_by") == "review")
    assert row["source_reference"] == "Article 1" == row["source_refs"][0]["source_reference"]
    assert {r["source_reference"] for r in out["requirements"]} == {"Article 1"}      # as the extractor's rows
