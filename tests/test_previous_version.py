"""CHG-019: the caller sends the previous version; only new and changed sections are
analysed, and a stored requirement is retired only when its sentence has left the text.
Fakes only: the real client against a fake HTTP provider, an in-memory database."""
import json
import os
import re

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test")

import processor.llm_client as lc
from processor import analysis
from tests.test_failures import RepoStorage
from tests.test_output_checks import Provider, _block
from tests.test_requirement_activity_spans import REGULATION_ID

TYPES = ["Reporting"]


def article(n, duty=None, notes=5, end="."):
    duty = duty or f"The bank shall complete duty number {n} each quarter"
    filler = " ".join(f"Note {n}-{k} explains the background of duty {n} in plain words."
                      for k in range(notes))
    return f"Article {n}. {filler} {duty}{end}"


def law(*arts):
    return "\n\n".join(arts)


LAW = law(*(article(n) for n in range(1, 13)))   # three chunks: articles 1-5, 6-10, 11-12


class Counting(Provider):
    """Provider that also records the document of every extraction call."""

    def __init__(self, log, **over):
        super().__init__(**over)
        self.log = log

    def __call__(self, url, json=None, **kw):
        prompt = json["messages"][-1]["content"]
        if "<extraction_rules>" in prompt:
            self.log.append(_block(prompt, "document"))
        return super().__call__(url, json=json, **kw)


@pytest.fixture
def provider(monkeypatch):
    log = []

    def use(**over):
        monkeypatch.setattr(lc.requests, "post", Counting(log, **over))
        monkeypatch.setattr(lc.time, "sleep", lambda s: None)
    use()
    use.extractions = log
    return use


def _run(st, text, version, previous=None, **kw):
    docs = [{"source_document": "main_body", "text": text}]
    prev = [{"source_document": "main_body", "text": previous}] if previous is not None else None
    return analysis.analyze(docs, TYPES, storage=st, regulation_id=REGULATION_ID,
                            version_id=version, previous_documents=prev, **kw)


def _first(provider, text=LAW):
    st = RepoStorage()
    first = _run(st, text, "V1")
    assert first["save"]["requirements_inserted"] == 12
    provider.extractions.clear()
    return st


def test_without_a_previous_version_sections_are_not_compared(provider):
    out = _run(RepoStorage(), LAW, "V1")
    assert {(s["status"], s["analysed"]) for s in out["sections"]} == {("not_compared", True)}
    assert len(provider.extractions) == 3


def test_an_unchanged_regulation_is_not_analysed_again(provider):
    st = _first(provider)
    out = _run(st, LAW, "V2", previous=LAW)
    assert provider.extractions == [] and out["requirements"] == []
    assert {(s["status"], s["analysed"]) for s in out["sections"]} == {("unchanged", False)}
    assert out["save"]["requirements_carried"] == 12 and out["save"]["requirements_superseded"] == 0
    assert len(st.repo.open_requirement_ids()) == 12


def test_only_the_chunk_with_a_changed_article_is_analysed(provider):
    st = _first(provider)
    amended = law(*(article(n, "The bank shall complete duty number 7 within ten days" if n == 7 else None)
                    for n in range(1, 13)))
    out = _run(st, amended, "V2", previous=LAW)
    [doc] = provider.extractions
    assert "Article 6." in doc and "Article 10." in doc and "Article 5." not in doc
    status = {s["reference"]: (s["status"], s["analysed"]) for s in out["sections"]}
    assert status["Article 7"] == ("changed", True) and status["Article 6"] == ("unchanged", True)
    assert status["Article 1"] == ("unchanged", False) and status["Article 12"] == ("unchanged", False)
    save = out["save"]
    assert (save["requirements_inserted"], save["requirements_superseded"],
            save["requirements_unchanged"], save["requirements_carried"]) == (1, 1, 4, 7)
    assert len(st.repo.open_requirement_ids()) == 12


def test_a_chunk_sharing_a_sentence_with_a_changed_one_is_analysed_too(provider):
    # Articles 2 and 8 hold the same sentence; its requirements are numbered 1 and 2 in a
    # full run, so the chunk with article 2 is analysed with article 7's to keep that.
    same = "The bank shall keep the register up to date"
    arts = {2: same, 8: same}
    old = law(*(article(n, arts.get(n)) for n in range(1, 13)))

    def worded_per_chunk(prompt):   # a model words the two statements differently
        first = re.search(r"Article (\d+)\.", _block(prompt, "document")).group(1)
        return {"r": [dict(r, t=f"{r['t']} (from the chunk starting at article {first})")
                      for r in Provider.extract(prompt)["r"]]}
    provider(extract=worded_per_chunk)
    st = RepoStorage()
    assert _run(st, old, "V1")["save"]["requirements_inserted"] == 12
    provider.extractions.clear()
    arts[7] = "The bank shall complete duty number 7 within ten days"
    out = _run(st, law(*(article(n, arts.get(n)) for n in range(1, 13))), "V2", previous=old)
    assert len(provider.extractions) == 2 and "Article 2." in provider.extractions[0]
    save = out["save"]
    assert (save["requirements_inserted"], save["requirements_superseded"],
            save["requirements_carried"]) == (1, 1, 2)
    assert len(st.repo.open_requirement_ids()) == 12


def test_a_removed_article_retires_its_requirement(provider):
    st = _first(provider)
    out = _run(st, law(*(article(n) for n in range(1, 12))), "V2", previous=LAW)
    assert {"document": "main_body", "reference": "Article 12", "status": "removed",
            "analysed": False} in out["sections"]
    assert out["save"]["requirements_superseded"] == 1 and out["save"]["kept"] == []
    assert len(st.repo.open_requirement_ids()) == 11


def test_a_full_reanalysis_that_misses_a_requirement_keeps_it(provider):
    st = _first(provider)
    provider(extract=lambda p: {"r": [r for r in Provider.extract(p)["r"] if "number 3 " not in r["t"]]})
    out = _run(st, LAW, "V2", previous=LAW, reanalyse=True)
    assert len(provider.extractions) == 3
    assert out["save"]["requirements_superseded"] == 0
    assert [k["reason"] for k in out["save"]["kept"]] == [
        "not found again, but its sentence is still in the text"]
    assert len(st.repo.open_requirement_ids()) == 12


def test_a_requirement_on_an_old_wording_based_key_is_never_retired_automatically(provider):
    def unverified_five(prompt):   # an earlier model's wording, with a quote that isn't found
        rows = Provider.extract(prompt)["r"]
        return {"r": [dict(r, q="a sentence that is not in the text", t=r["t"] + " (earlier wording)")
                      if "number 5 " in r["t"] else r for r in rows]}
    provider(extract=unverified_five)
    st = _first(provider)
    provider()
    out = _run(st, LAW, "V2", previous=LAW)
    # No stored sentence key covers duty 5's sentence, so its chunk (articles 1-5) is analysed
    # again (OI-30): duty 5 is saved under its sentence key; the old row (worded differently, so
    # CHG-017's conversion can't match it) is listed, not retired.
    assert len(provider.extractions) == 1 and "Article 1." in provider.extractions[0]
    save = out["save"]
    assert (save["requirements_carried"], save["requirements_unchanged"], save["requirements_inserted"],
            save["requirements_superseded"]) == (7, 4, 1, 0)
    assert [u["reason"] for u in save["unplaced"]] == ["not placed in either version's text"]
    assert len(st.repo.open_requirement_ids()) == 13


def test_regrouped_chunks_are_analysed_so_no_requirement_is_lost(provider):
    # Duty sentences with no closing full stop run into the next article's heading, so a
    # sentence (and the ID built from it) depends on which articles share a chunk.
    old = law(*(article(n, end="") for n in range(1, 13)))
    st = _first(provider, old)
    new = law(*(article(n, notes=40 if n == 1 else 5, end="") for n in range(1, 13)))   # article 1 grows
    out = _run(st, new, "V2", previous=old)
    assert len(provider.extractions) > 1                   # regrouped chunks are re-analysed
    assert len(st.repo.open_requirement_ids()) == 12       # one per duty: nothing lost
    assert out["save"]["unplaced"] == [] and out["save"]["kept"] == []


# ------------------------------------------------- fixes after the e2e of 2026-11-10 --

def test_a_requirement_held_back_last_run_is_analysed_again_next_run(provider):
    """OI-30: CHG-016 holds back a requirement whose activity design failed; its chunk is
    unchanged next time, but no stored requirement covers its sentence, so it is analysed."""
    def leave_out_duty_3(prompt):
        reqs = Provider.activity(prompt)["a"]
        texts = {s["i"]: s["t"] for s in json.loads(_block(prompt, "requirements"))}
        return {"a": [a for a in reqs if "number 3 " not in texts[a["i"]]]}
    provider(activity=leave_out_duty_3)
    st = RepoStorage()
    first = _run(st, LAW, "V1")
    assert first["save"]["requirements_inserted"] == 11 and first["save"]["complete"] is False
    provider()
    provider.extractions.clear()
    out = _run(st, LAW, "V2", previous=LAW)
    assert len(provider.extractions) == 1 and "Article 3." in provider.extractions[0]
    assert out["save"]["requirements_inserted"] == 1 and out["save"]["complete"] is True
    assert len(st.repo.open_requirement_ids()) == 12


def test_with_storage_off_unchanged_chunks_are_skipped_without_a_stored_check(provider):
    docs = [{"source_document": "main_body", "text": LAW}]
    out = analysis.analyze(docs, TYPES, previous_documents=docs)
    assert provider.extractions == [] and out["save"] is None


def test_a_definitions_lead_in_with_no_requirement_does_not_reanalyse_its_chunk(provider):
    """OI-32: a "shall" sentence that only announces a list never gives a requirement of its
    own, so it isn't counted as uncovered and an unchanged regulation makes no calls."""
    terms = "The following terms shall have these meanings: a. Bank means a licensed bank"
    text = law(*(article(n, terms) if n == 1 else article(n) for n in range(1, 13)))
    provider(extract=lambda p: {"r": [r for r in Provider.extract(p)["r"]
                                      if "following terms" not in r["t"]]})
    st = RepoStorage()
    assert _run(st, text, "V1")["save"]["requirements_inserted"] == 11
    provider.extractions.clear()
    out = _run(st, text, "V2", previous=text)
    assert provider.extractions == []
    assert out["save"]["requirements_carried"] == 11 and out["save"]["kept"] == []


def test_a_quote_spanning_a_lead_in_and_all_its_items_is_placed(provider):
    """OI-31: a quote over more than 3 sentences is still carried over, not unplaced."""
    items = "The bank shall keep the following: a) the name. b) the address. c) the phone. d) the email."
    text = law(*(article(n, items, end="") if n == 4 else article(n) for n in range(1, 13)))

    def whole_list(prompt):
        rows = Provider.extract(prompt)["r"]
        if items in _block(prompt, "document"):
            rows = [r for r in rows if "keep the following" not in r["t"]] + [
                {"t": items, "s": "Article 4", "a": "the bank", "n": "mandatory", "c": "", "x": [],
                 "p": "p", "q": items}]
        return {"r": rows}
    provider(extract=whole_list)
    st = RepoStorage()
    assert _run(st, text, "V1")["save"]["requirements_inserted"] == 12
    provider.extractions.clear()
    out = _run(st, text, "V2", previous=text)
    assert provider.extractions == []
    assert out["save"]["requirements_carried"] == 12 and out["save"]["unplaced"] == []


# ------------------------------------------------------------------ OI-53: one article sent --

def test_a_selection_sent_with_the_full_previous_version_retires_nothing(provider):
    st = _first(provider)
    out = _run(st, article(9), "V2", previous=LAW, selection=True)
    save = out["save"]
    assert save["selection"] is True
    assert save["requirements_superseded"] == 0 and save["unplaced"] == []
    assert save["requirements_unchanged"] == 1 and save["requirements_outside_selection"] == 11
    assert len(st.repo.open_requirement_ids()) == 12


def test_without_the_flag_the_same_selection_is_detected_and_retires_nothing(provider):
    # CHG-033 (2026-11-22): sent as a new version, the articles not sent used to read as deleted (11 retired);
    # UC-15 now sees the text holds a small part of the previous version and treats it as a selection
    st = _first(provider)
    out = _run(st, article(9), "V2", previous=LAW)
    assert out["selection"]["detected"] is True and out["selection"]["explicit"] is False
    assert out["selection"]["coverage"] < 0.5 and out["selection"]["basis"] == "sentences of the previous version"
    assert out["save"]["requirements_superseded"] == 0 and out["save"]["requirements_outside_selection"] == 11
    assert len(st.repo.open_requirement_ids()) == 12
    assert any(f["check"] == "partial_document" for f in out["flagged_sections"])


def test_a_selection_missing_its_own_requirement_keeps_it_for_review(provider):
    st = _first(provider)
    provider(extract=lambda p: {"r": []})
    out = _run(st, article(9), "V2", previous=LAW, selection=True, reanalyse=True)
    save = out["save"]
    assert [k["reason"] for k in save["kept"]] == ["not found again, but its sentence is still in the text"]
    assert save["requirements_superseded"] == 0 and save["requirements_outside_selection"] == 11


# ------------------------------------------------- CHG-033: UC-15 detects a part of the regulation itself --
def test_a_part_sent_with_no_previous_version_is_detected_from_the_stored_requirements(provider):
    st = _first(provider)
    out = _run(st, article(9), "V2")
    sel = out["selection"]
    assert sel["detected"] is True and sel["basis"] == "stored open requirements" and sel["known"] == 12
    assert out["save"]["requirements_superseded"] == 0 and out["save"].get("legacy_closed", 0) == 0
    assert len(st.repo.open_requirement_ids()) == 12


def test_a_real_new_version_is_not_mistaken_for_a_part_and_retires_what_it_removed(provider):
    st = _first(provider)
    v2 = law(*(article(n) for n in range(1, 11)))                   # articles 11 and 12 repealed
    out = _run(st, v2, "V2", previous=LAW)
    assert out["selection"]["detected"] is False and out["selection"]["coverage"] > 0.5
    assert out["save"]["requirements_superseded"] == 2
    assert not any(f["check"] == "partial_document" for f in out["flagged_sections"])


def test_the_explicit_flag_skips_detection(provider):
    st = _first(provider)
    out = _run(st, article(9), "V2", previous=LAW, selection=True)
    assert out["selection"] == {"explicit": True, "detected": False, "treated_as_selection": True}


def test_storage_off_and_no_previous_version_means_nothing_to_compare(provider):
    out = analysis.analyze([{"source_document": "main_body", "text": article(9)}], TYPES)
    assert out["selection"] == {"explicit": False, "detected": False, "treated_as_selection": False}
